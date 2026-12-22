//  Vendored from mlx-audio-swift (https://github.com/Blaizzy/mlx-audio-swift, MIT, Copyright (c) 2025 Prince Canuma,
//  commit ea001a1) for the Live tab's "Your voice" (Qwen3-TTS);
//  its downloader, tokenizer and cache libraries are replaced by QwenSpeechSupport.swift.

import Foundation
import MLX
import MLXNN

// MARK: - Config

struct MimiTransformerConfig {
    let dModel: Int
    let numHeads: Int
    let numLayers: Int
    let causal: Bool
    let normFirst: Bool
    let biasFF: Bool
    let biasAttn: Bool
    let layerScale: Float?
    let positionalEmbedding: String
    let useConvBlock: Bool
    let crossAttention: Bool
    let convKernelSize: Int
    let useConvBias: Bool
    let gating: Bool
    let norm: String
    let context: Int
    let maxPeriod: Int
    let maxSeqLen: Int
    let kvRepeat: Int
    let dimFeedforward: Int
    let convLayout: Bool
    let gelu: String
    let ropeTraditional: Bool

    init(
        dModel: Int,
        numHeads: Int,
        numLayers: Int,
        causal: Bool,
        normFirst: Bool,
        biasFF: Bool,
        biasAttn: Bool,
        layerScale: Float?,
        positionalEmbedding: String,
        useConvBlock: Bool,
        crossAttention: Bool,
        convKernelSize: Int,
        useConvBias: Bool,
        gating: Bool,
        norm: String,
        context: Int,
        maxPeriod: Int,
        maxSeqLen: Int,
        kvRepeat: Int,
        dimFeedforward: Int,
        convLayout: Bool,
        gelu: String = "erf",
        ropeTraditional: Bool = true
    ) {
        self.dModel = dModel
        self.numHeads = numHeads
        self.numLayers = numLayers
        self.causal = causal
        self.normFirst = normFirst
        self.biasFF = biasFF
        self.biasAttn = biasAttn
        self.layerScale = layerScale
        self.positionalEmbedding = positionalEmbedding
        self.useConvBlock = useConvBlock
        self.crossAttention = crossAttention
        self.convKernelSize = convKernelSize
        self.useConvBias = useConvBias
        self.gating = gating
        self.norm = norm
        self.context = context
        self.maxPeriod = maxPeriod
        self.maxSeqLen = maxSeqLen
        self.kvRepeat = kvRepeat
        self.dimFeedforward = dimFeedforward
        self.convLayout = convLayout
        self.gelu = gelu
        self.ropeTraditional = ropeTraditional
    }

    var headDim: Int { dModel / numHeads }
}

// MARK: - Utilities

@inline(__always)
func MimiGeluApprox(_ x: MLXArray) -> MLXArray {
    // 0.5 * x * (1 + tanh( sqrt(2/pi)*(x + 0.044715*x^3) ))
    let c0 = MLXArray(0.7978845608028654) // sqrt(2/pi)
    let c1 = MLXArray(0.044715)
    let x3 = x * x * x
    return 0.5 * x * (1 + tanh(c0 * (x + c1 * x3)))
}

final class MimiId: Module {
    override public init() {}
    func callAsFunction(_ xs: MLXArray) -> MLXArray { xs }
}

final class MimiLayerScale: Module {
    var scale: MLXArray
    init(dim: Int) {
        self.scale = MLXArray.ones([dim])
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray {
        xs * scale
    }
}

// MARK: - MimiAttention

final class MimiAttention: Module {
    private let cfg: MimiTransformerConfig
    @ModuleInfo public var in_proj: Linear
    @ModuleInfo public var out_proj: Linear
    @ModuleInfo public var rope: RoPE?

    private let scale: Float

    init(cfg: MimiTransformerConfig) {
        self.cfg = cfg
        // Only kv_repeat == 1 supported (parity with python)
        precondition(cfg.kvRepeat == 1, "only kv_repeat == 1 is supported")

        let numKV = cfg.numHeads / cfg.kvRepeat
        let outDim = cfg.dModel + 2 * numKV * (cfg.dModel / cfg.numHeads) // => 3*dModel for kv_repeat=1
        self._in_proj = ModuleInfo(wrappedValue: Linear(cfg.dModel, outDim, bias: cfg.biasAttn))
        self._out_proj = ModuleInfo(wrappedValue: Linear(cfg.dModel, cfg.dModel, bias: cfg.biasAttn))
        self.scale = 1.0 / Float(Double(cfg.headDim).squareRoot())

        if cfg.positionalEmbedding == "rope" {
            self._rope = ModuleInfo(wrappedValue: RoPE(dimensions: cfg.headDim, traditional: cfg.ropeTraditional, base: Float(cfg.maxPeriod)))
        } else {
            self._rope = ModuleInfo(wrappedValue: nil)
        }
    }

    func callAsFunction(
        _ xs: MLXArray, // [B, T, D]
        cache: any KVCache,
        mask: MLXArray? = nil
    ) -> MLXArray {
        let b = xs.shape[0]
        let t = xs.shape[1]
        let hd = xs.shape[2] // d_model

        let qkv = in_proj(xs).reshaped([b, t, 3, cfg.numHeads, cfg.headDim])

        var q = swappedAxes(qkv[0..<qkv.shape[0], 0..<qkv.shape[1], 0, 0..<qkv.shape[3], 0..<qkv.shape[4]], 1, 2)
        var k = swappedAxes(qkv[0..<qkv.shape[0], 0..<qkv.shape[1], 1, 0..<qkv.shape[3], 0..<qkv.shape[4]], 1, 2)
        var v = swappedAxes(qkv[0..<qkv.shape[0], 0..<qkv.shape[1], 2, 0..<qkv.shape[3], 0..<qkv.shape[4]], 1, 2)

        if let rope {
            q = rope(q, offset: cache.offset)
            k = rope(k, offset: cache.offset)
        }

        (k, v) = cache.update(keys: k, values: v)

        let kLen = k.shape[2]
        let kTargetLen = cfg.context > 0 ? min(kLen, t - 1 + cfg.context) : t
        if kTargetLen < kLen {
            let start = kLen - kTargetLen
            k = split(k, indices: [start], axis: 2)[1]
            v = split(v, indices: [start], axis: 2)[1]
        }

        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = {
            if let mask { return .array(mask) }
            guard cfg.causal else { return .none }
            guard t > 1, cfg.context > 0, kTargetLen > cfg.context else {
                return createAttentionMask(h: xs, cache: cache)
            }
            let queries = MLXArray(Int32(kTargetLen - t) ..< Int32(kTargetLen))[0..., .newAxis]
            let keys = MLXArray(Int32(0) ..< Int32(kTargetLen))[.newAxis]
            return .array((queries .>= keys) .&& (queries .< keys + Int32(cfg.context)))
        }()

        var out = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: maskMode
        )
        out = swappedAxes(out, 1, 2).reshaped([b, t, hd])
        return out_proj(out)
    }
}

// MARK: - MLP

final class MimiMlpGating: Module {
    @ModuleInfo public var linear_in: Linear
    @ModuleInfo public var linear_out: Linear

    init(cfg: MimiTransformerConfig) {
        var hidden = 2 * cfg.dimFeedforward / 3
        if cfg.dimFeedforward == 4 * cfg.dModel {
            hidden = 11 * cfg.dModel / 4
        }
        self._linear_in = ModuleInfo(wrappedValue: Linear(cfg.dModel, 2 * hidden, bias: cfg.biasFF))
        self._linear_out = ModuleInfo(wrappedValue: Linear(hidden, cfg.dModel, bias: cfg.biasFF))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray {
        let b = xs.shape[0]
        let t = xs.shape[1]
        let doubled = linear_in(xs) // [B, T, 2*H]
        let hidden = doubled.shape[2] / 2
        let split2 = doubled.reshaped([b, t, 2, hidden])

        // split along axis=2 at 1 -> [B,T,1,H], [B,T,1,H]
        let parts = split(split2, indices: [1], axis: 2)
        let a = parts[0] // gate input
        let bpart = parts[1]

        // SiLU(a) * b -> [B,T,1,H] then reshape to [B,T,H]
        let gated = silu(a) * bpart
        let flat = gated.reshaped([b, t, hidden])

        return linear_out(flat)
    }
}

final class MimiMlpNoGating: Module {
    private let _useExactGELU: Bool
    @ModuleInfo public var linear1: Linear
    @ModuleInfo public var linear2: Linear

    init(cfg: MimiTransformerConfig) {
        precondition(["erf", "tanh"].contains(cfg.gelu), "Unsupported GELU activation: \(cfg.gelu)")
        self._useExactGELU = cfg.gelu == "erf"
        self._linear1 = ModuleInfo(wrappedValue: Linear(cfg.dModel, cfg.dimFeedforward, bias: cfg.biasFF))
        self._linear2 = ModuleInfo(wrappedValue: Linear(cfg.dimFeedforward, cfg.dModel, bias: cfg.biasFF))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray {
        let hidden = linear1(xs)
        return linear2(_useExactGELU ? gelu(hidden) : geluApproximate(hidden))
    }
}

// MARK: - MimiTransformer layer

final class MimiTransformerLayer: Module {
    @ModuleInfo public var gating: Module
    @ModuleInfo public var norm1: Module
    @ModuleInfo public var norm2: Module
    @ModuleInfo public var layer_scale_1: Module
    @ModuleInfo public var layer_scale_2: Module
    @ModuleInfo public var self_attn: MimiAttention

    init(cfg: MimiTransformerConfig) {
        precondition(!cfg.useConvBlock, "conv-block is not supported")
        precondition(!cfg.crossAttention, "cross-attn is not supported")

        if cfg.gating {
            self._gating = ModuleInfo(wrappedValue: MimiMlpGating(cfg: cfg))
        } else {
            self._gating = ModuleInfo(wrappedValue: MimiMlpNoGating(cfg: cfg))
        }

        switch cfg.norm {
        case "layer_norm":
            self._norm1 = ModuleInfo(wrappedValue: LayerNorm(dimensions: cfg.dModel, eps: 1e-5))
            self._norm2 = ModuleInfo(wrappedValue: LayerNorm(dimensions: cfg.dModel, eps: 1e-5))
        case "rms_norm":
            self._norm1 = ModuleInfo(wrappedValue: RMSNorm(dimensions: cfg.dModel, eps: 1e-8))
            self._norm2 = ModuleInfo(wrappedValue: RMSNorm(dimensions: cfg.dModel, eps: 1e-8))
        default:
            fatalError("unsupported norm type \(cfg.norm)")
        }

        if let _ = cfg.layerScale {
            self._layer_scale_1 = ModuleInfo(wrappedValue: MimiLayerScale(dim: cfg.dModel))
            self._layer_scale_2 = ModuleInfo(wrappedValue: MimiLayerScale(dim: cfg.dModel))
        } else {
            self._layer_scale_1 = ModuleInfo(wrappedValue: MimiId())
            self._layer_scale_2 = ModuleInfo(wrappedValue: MimiId())
        }

        self._self_attn = ModuleInfo(wrappedValue: MimiAttention(cfg: cfg))
    }

    func callAsFunction(
        _ xs: MLXArray,
        cache: any KVCache
    ) -> MLXArray {
        var x = xs
        var n1 = (norm1 as! UnaryLayer)(x)
        n1 = self_attn(n1, cache: cache)
        x = x + (layer_scale_1 as! MimiLayerScale)(n1)
        x = x + (layer_scale_2 as! MimiLayerScale)((gating as! MimiMlpNoGating)((norm2 as! LayerNorm)(x)))
        return x
    }
}

// MARK: - MimiTransformer

final class MimiTransformer: Module {
    private let cfg: MimiTransformerConfig
    @ModuleInfo public var layers: [MimiTransformerLayer]

    init(cfg: MimiTransformerConfig) {
        self.cfg = cfg
        self._layers = ModuleInfo(wrappedValue: (0..<cfg.numLayers).map { _ in MimiTransformerLayer(cfg: cfg) })
    }

    func callAsFunction(
        _ xs: MLXArray,
        cache: [KVCache]
    ) -> MLXArray {
        var x = xs
        for (layer, c) in zip(layers, cache) {
            x = layer(x, cache: c)
        }
        return x
    }

    func makeCache() -> [KVCacheSimple] {
        return (0..<cfg.numLayers).map { _ in KVCacheSimple() }
    }
}

// MARK: - MimiProjectedTransformer

final class MimiProjectedTransformer: Module {
    private let convLayout: Bool
    @ModuleInfo public var transformer: MimiTransformer
    @ModuleInfo public var input_proj: Linear?
    @ModuleInfo public var output_projs: [Linear?]

    init(cfg: MimiTransformerConfig, inputDim: Int, outputDims: [Int]) {
        self.convLayout = cfg.convLayout
        self._transformer = ModuleInfo(wrappedValue: MimiTransformer(cfg: cfg))

        if inputDim == cfg.dModel {
            self._input_proj = ModuleInfo(wrappedValue: nil)
        } else {
            self._input_proj = ModuleInfo(wrappedValue: Linear(inputDim, cfg.dModel, bias: false))
        }

        var outs: [Linear?] = []
        for od in outputDims {
            if od == cfg.dModel {
                outs.append(nil)
            } else {
                outs.append(Linear(cfg.dModel, od, bias: false))
            }
        }
        self._output_projs = ModuleInfo(wrappedValue: outs)
    }

    func callAsFunction(
        _ xsIn: MLXArray,
        cache: [KVCache]
    ) -> [MLXArray] {
        var xs = xsIn
        if convLayout { xs = swappedAxes(xs, 1, 2) } // [B,C,T] -> [B,T,C]

        if let ip = input_proj { xs = ip(xs) }

        xs = transformer(xs, cache: cache)

        if output_projs.compactMap({ $0 }).count == 0 {
            return [swappedAxes(xs, 1, 2)]
        } else {
            var outs: [MLXArray] = []
            for op in output_projs {
                guard let op else { continue }
                var out = op(xs)
                if convLayout { out = swappedAxes(out, 1, 2) } // back to [B,C,T] if needed
                outs.append(out)
            }
            return outs
        }
    }

    func makeCache() -> [KVCacheSimple] { transformer.makeCache() }
}
