//  Ported from ACE Music v1 Flash's MLX code
//  (https://github.com/ACE-Music/ACE-Music-V1-Flash, Apache License 2.0).

import Foundation
import MLX
import MLXFast

/// The stack all of ACE Music V1 Flash's transformers share: Qwen3.5's
/// layers, three linear attention (a gated delta rule) and then one full
/// attention, 24 of them. The song writer, the renderer and the two text
/// readers differ only in width and in what goes on around the layers.
///
/// The width and the number of bits are read off the weights, which may
/// also be left unquantized.
struct FlashTower {
    static let layerCount = 24
    private static let eps: Float = 1e-6
    private static let heads = 8
    private static let keyValueHeads = 2
    private static let headDimension = 256
    private static let gatedHeads = 16
    private static let gatedDimension = 128
    private static let convolution = 4

    let weights: [String: MLXArray]
    /// Before every name in `weights`, so one file can hold two towers.
    var prefix = ""

    /// What a visit to a layer leaves for the next tokens. The song writer
    /// goes through some layers twice, each visit with its own.
    struct Cache {
        var offset = 0
        fileprivate var keys: [Int: MLXArray] = [:]
        fileprivate var values: [Int: MLXArray] = [:]
        fileprivate var convolution: [Int: MLXArray] = [:]
        fileprivate var state: [Int: MLXArray] = [:]

        /// Everything a step changed.
        var arrays: [MLXArray] {
            Array(keys.values) + Array(values.values) + Array(convolution.values) + Array(state.values)
        }
    }

    static func isLinear(_ layer: Int) -> Bool { (layer + 1) % 4 != 0 }

    func w(_ name: String) -> MLXArray {
        guard let weight = weights[prefix + name] else { preconditionFailure("missing weight \(prefix + name)") }
        return weight
    }

    /// The layer's own output, added to `x`: attention, then feed-forward.
    ///
    /// - Parameters:
    ///   - visit: which of the cache's places is this layer's.
    ///   - reversed: read the sequence from its end. The renderer hears the
    ///     whole song, so every other linear layer runs backwards.
    ///   - adjust: changes the attention's output, given its queries
    ///     (1, length, heads, dimension) in reading order.
    func layer(_ layer: Int, _ x: MLXArray, visit: Int = 0, cache: inout Cache?, causal: Bool,
               reversed: Bool = false, adjust: ((MLXArray, MLXArray) -> MLXArray)? = nil) -> MLXArray {
        let name = "layers.\(layer)"
        let normed = norm(x, w("\(name).input_layernorm.weight"))
        var update: MLXArray, queries: MLXArray
        if Self.isLinear(layer) {
            let order = reversed ? MLXArray(stride(from: Int32(x.dim(1) - 1), through: 0, by: -1)) : nil
            let input = order.map { take(normed, $0, axis: 1) } ?? normed
            (update, queries) = linearAttention(input, "\(name).linear_attn", visit: visit, cache: &cache)
            if let order {
                update = take(update, order, axis: 1)
                if adjust != nil { queries = take(queries, order, axis: 1) }
            }
        } else {
            (update, queries) = attention(normed, "\(name).self_attn", visit: visit, cache: &cache, causal: causal)
        }
        if let adjust { update = adjust(update, queries) }
        let h = x + update
        let fed = norm(h, w("\(name).post_attention_layernorm.weight"))
        let m = "\(name).mlp"
        return h + linear(silu(linear(fed, "\(m).gate_proj")) * linear(fed, "\(m).up_proj"), "\(m).down_proj")
    }

    /// The renderer's and readers' norms are kept in float32 and worked out
    /// in it, then rounded back; the song writer's are bfloat16 throughout.
    func norm(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        guard weight.dtype == .float32, x.dtype != .float32 else { return rmsNorm(x, weight: weight, eps: Self.eps) }
        return rmsNorm(x.asType(.float32), weight: weight, eps: Self.eps).asType(x.dtype)
    }

    func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        let key = "\(prefix)\(name).weight"
        guard let packed = weights["\(key).wq"], let scales = weights["\(key).scales"] else {
            return matmul(x, w("\(name).weight").T)
        }
        return quantizedMatmul(x, packed, scales: scales, biases: weights["\(key).biases"]!, transpose: true,
                               groupSize: 64, bits: packed.dim(-1) * 32 / (scales.dim(-1) * 64))
    }

    /// Only the rows asked for are unpacked.
    func embed(_ ids: MLXArray) -> MLXArray {
        let key = "\(prefix)embed_tokens.weight"
        let packed = take(weights["\(key).wq"]!, ids, axis: 0), scales = take(weights["\(key).scales"]!, ids, axis: 0)
        return dequantized(packed, scales: scales, biases: take(weights["\(key).biases"]!, ids, axis: 0),
                           groupSize: 64, bits: packed.dim(-1) * 32 / (scales.dim(-1) * 64)).asType(.bfloat16)
    }

    private func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

    // MARK: - Attention

    /// Grouped-query attention, rotary on a quarter of each head, the output
    /// gated by the second half of the query projection.
    private func attention(_ x: MLXArray, _ name: String, visit: Int, cache: inout Cache?,
                           causal: Bool) -> (MLXArray, MLXArray) {
        let length = x.dim(1), d = Self.headDimension, offset = cache?.offset ?? 0
        let projected = linear(x, "\(name).q_proj").reshaped(1, length, Self.heads, 2 * d)
        let gate = projected[.ellipsis, d...].reshaped(1, length, Self.heads * d)
        var q = norm(projected[.ellipsis, 0 ..< d], w("\(name).q_norm.weight")).transposed(0, 2, 1, 3)
        var k = norm(linear(x, "\(name).k_proj").reshaped(1, length, Self.keyValueHeads, d), w("\(name).k_norm.weight"))
            .transposed(0, 2, 1, 3)
        var v = linear(x, "\(name).v_proj").reshaped(1, length, Self.keyValueHeads, d).transposed(0, 2, 1, 3)
        q = RoPE(q, dimensions: d / 4, traditional: false, base: 10_000_000, scale: 1, offset: offset)
        k = RoPE(k, dimensions: d / 4, traditional: false, base: 10_000_000, scale: 1, offset: offset)
        if cache != nil { (k, v) = Self.extend(&cache!, visit: visit, keys: k, values: v) }
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = causal && length > 1 ? .causal : .none
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: pow(Float(d), -0.5), mask: mask)
            .transposed(0, 2, 1, 3).reshaped(1, length, Self.heads * d)
        return (linear(out * sigmoid(gate), "\(name).o_proj"), q.transposed(0, 2, 1, 3))
    }

    /// Keys and values go into room set aside 512 tokens at a time: joining
    /// one more token onto the end copied the whole song so far, every time.
    private static func extend(_ cache: inout Cache, visit: Int, keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let start = cache.offset, end = start + keys.dim(2)
        if (cache.keys[visit]?.dim(2) ?? 0) < end {
            // Room of its own for each: arrays are written into in place.
            func grown(_ old: MLXArray?) -> MLXArray {
                let room = MLXArray.zeros([1, keyValueHeads, (end - start + 511) / 512 * 512, headDimension], dtype: keys.dtype)
                return old.map { concatenated([$0[0..., 0..., 0 ..< start, 0...], room], axis: 2) } ?? room
            }
            (cache.keys[visit], cache.values[visit]) = (grown(cache.keys[visit]), grown(cache.values[visit]))
        }
        cache.keys[visit]![0..., 0..., start ..< end, 0...] = keys
        cache.values[visit]![0..., 0..., start ..< end, 0...] = values
        return (cache.keys[visit]![0..., 0..., 0 ..< end, 0...], cache.values[visit]![0..., 0..., 0 ..< end, 0...])
    }

    // MARK: - Linear attention

    /// Gated DeltaNet: a short causal convolution over the projected
    /// queries, keys and values, then the delta rule, an RMS norm, and a
    /// gate. The queries returned are those before they are scaled to 1.
    private func linearAttention(_ x: MLXArray, _ name: String, visit: Int,
                                 cache: inout Cache?) -> (MLXArray, MLXArray) {
        let length = x.dim(1), heads = Self.gatedHeads, d = Self.gatedDimension, width = heads * d
        let qkv = linear(x, "\(name).in_proj_qkv")
        let history = cache?.convolution[visit]
            ?? MLXArray.zeros([1, Self.convolution - 1, 3 * width], dtype: qkv.dtype)
        let input = concatenated([history, qkv], axis: 1)
        cache?.convolution[visit] = input[0..., length...]
        let kernel = w("\(name).conv1d.weight").reshaped(3 * width, Self.convolution)
        var mixed = input[0..., 0 ..< length] * kernel[0..., 0]
        for tap in 1 ..< Self.convolution {
            mixed = mixed + input[0..., tap ..< (tap + length)] * kernel[0..., tap]
        }
        mixed = silu(mixed)

        let queries = mixed[.ellipsis, 0 ..< width].reshaped(1, length, heads, d)
        let keys = mixed[.ellipsis, width ..< (2 * width)].reshaped(1, length, heads, d)
        let values = mixed[.ellipsis, (2 * width)...].reshaped(1, length, heads, d)
        // Scaled to length 1, the readout's scale folded into the queries.
        let inverse = pow(Float(d), -0.5)
        let ones = MLXArray.ones([d], dtype: .float32)
        let q = inverse * inverse * rmsNorm(queries.asType(.float32), weight: ones, eps: 1e-6 * inverse * inverse)
        let k = inverse * rmsNorm(keys.asType(.float32), weight: ones, eps: 1e-6 * inverse * inverse)

        let a = linear(x, "\(name).in_proj_a").asType(.float32) + w("\(name).dt_bias").asType(.float32)
        let decay = exp(-exp(w("\(name).A_log").asType(.float32)) * logAddExp(a, MLXArray(Float(0))))
        let beta = sigmoid(linear(x, "\(name).in_proj_b")).asType(.float32)
        let state = cache?.state[visit] ?? MLXArray.zeros([1, heads, d, d], dtype: .float32)
        let (y, next) = GatedDelta.update(q: q, k: k, v: values.asType(.float32), g: decay, beta: beta, state: state)
        cache?.state[visit] = next

        let normed = rmsNorm(y, weight: w("\(name).norm.weight").asType(.float32), eps: Self.eps)
        let gate = silu(linear(x, "\(name).in_proj_z").asType(.float32)).reshaped(1, length, heads, d)
        return (linear((normed * gate).asType(x.dtype).reshaped(1, length, width), "\(name).out_proj"), queries)
    }
}
