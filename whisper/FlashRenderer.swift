//  Ported from ACE Music v1 Flash's MLX code
//  (https://github.com/ACE-Music/ACE-Music-V1-Flash, Apache License 2.0).

import Foundation
import MLX
import MLXFast
import MLXRandom

/// ACE Music V1 Flash's diffusion transformer: the music tokens, the
/// description and the lyrics to 128 numbers for each 25th of a second.
///
/// It goes over the whole song at once. The reference also renders in
/// overlapping windows, to play a song while it is still being written;
/// here nothing plays before the end, and one pass has no seams and does no
/// stretch twice.
struct FlashRenderer {
    static let channels = 128
    static let framesPerSecond = 25
    /// Steps of the solver; the first looks twice, so 16 passes in all.
    static let steps = 15

    private let tower: FlashTower
    private let weights: [String: MLXArray]

    init(weights: [String: MLXArray]) {
        self.weights = weights
        tower = FlashTower(weights: weights)
    }

    // MARK: - Reading the text

    /// The description and lyrics as the readers take them.
    static func prompts(caption: String, lyrics: String, language: String, seconds: Int, bpm: String?,
                        timeSignature: String?, keyscale: String?) -> (caption: String, lyrics: String) {
        func value(_ text: String?) -> String {
            let text = text?.trimmingCharacters(in: .whitespaces) ?? ""
            return ["", "-1", "None", "none", "null", "N/A"].contains(text) ? "N/A" : text
        }
        return ("""
                # Instruction
                Generate audio semantic tokens based on the given conditions:

                # Caption
                \(caption)

                # Metas
                - bpm: \(value(bpm))
                - timesignature: \(value(timeSignature))
                - keyscale: \(value(keyscale))
                - duration: \(seconds) seconds
                <|endoftext|>

                """,
                """
                # Languages
                \(language)

                # Lyric
                \(lyrics)<|endoftext|>

                """)
    }

    /// One of the two readers, `prompt` or `lyric`, over its text's tokens:
    /// (length, 1024).
    static func read(_ ids: [Int32], reader: String, weights: [String: MLXArray]) -> MLXArray {
        let tower = FlashTower(weights: weights, prefix: "\(reader).")
        var x = tower.embed(MLXArray(ids)).expandedDimensions(axis: 0)
        var cache: FlashTower.Cache?
        for layer in 0 ..< FlashTower.layerCount {
            x = tower.layer(layer, x, cache: &cache, causal: true)
            evalOnScreen(x)
        }
        let read = tower.norm(x, tower.w("norm.weight"))[0]
        evalOnScreen(read)
        return read
    }

    // MARK: - Rendering

    /// - Parameters:
    ///   - tokens: the song, a music token a frame.
    ///   - caption, lyrics: what the readers made of the text.
    ///   - noise: (frames, 128) to start from, for checking against the
    ///     reference.
    /// - Returns: (frames, 128) float32.
    func render(tokens: [Int32], caption: MLXArray, lyrics: MLXArray, seed: UInt64, noise: MLXArray? = nil,
                isCancelled: () -> Bool = { false }, progress: (Int, Int) -> Void = { _, _ in }) throws -> MLXArray {
        let frames = tokens.count
        // An odd frame out gets another beside it, of silence.
        let padded = frames + frames % 2
        let position = MLXArray(0 ..< Int32(padded))
        let bed = weights["silence"]!
        let silence = bed[position % Int32(bed.dim(0))]
        let real = position .< Int32(frames)
        // Every fifth frame carries the time, in fifths of a second.
        let marks = which(position % 5 .== 0, position / 5 + 1, MLXArray(Int32(0))).asType(.int32)
        let fixed = concatenated([linear(silence.asType(.bfloat16), "src_proj"),
                                  weights["embeddings.mask_embed.weight"]![real.asType(.int32)],
                                  weights["embeddings.time_embed.weight"]![marks]], axis: 1)
        let codes = MLXArray(tokens + Array(repeating: tokens[frames - 1], count: padded - frames))
        let music = matmul(weights["embeddings.ace_music_token_embed.weight"]![codes],
                           weights["embeddings.ace_music_token_proj.weight"]!.T)
        let text = concatenated([linear(caption, "prompt_proj"), linear(lyrics, "lyric_proj"),
                                 weights["vocal_ref_encoder.null_token"]!.reshaped(1, -1)])
        var start = noise ?? MLXRandom.normal([frames, Self.channels], key: MLXRandom.key(seed))
        if padded > frames { start = concatenated([start, silence[frames...].asType(start.dtype)]) }
        let valid = real.expandedDimensions(axis: 1).asType(.float32)
        evalOnScreen(fixed, music, text, start, valid)

        let passes = Self.steps + 1
        var done = 0
        return try Self.solve(from: start) { x, time in
            if isCancelled() { throw CancellationError() }
            let v = velocity(x, time: time, fixed: fixed, music: music, text: text).asType(.float32) * valid
            evalOnScreen(v)
            done += 1
            progress(done, passes)
            return v
        }[0 ..< frames]
    }

    /// Adams–Bashforth, third order, from noise (1) to music (0) in even
    /// steps; the first step by midpoint, having nothing behind it.
    private static func solve(from noise: MLXArray, velocity: (MLXArray, Float) throws -> MLXArray) rethrows -> MLXArray {
        var x = noise
        var older: [MLXArray] = []
        let h = 1 / Float(steps)
        for step in 0 ..< steps {
            let time = 1 - Float(step) * h
            var v = try velocity(x, time)
            older = [v] + older.prefix(2)
            switch older.count {
            case 1:  v = try velocity(x - h / 2 * v, time - h / 2)
            case 2:  v = 1.5 * older[0] - 0.5 * older[1]
            default: v = (23 * older[0] - 16 * older[1] + 5 * older[2]) / 12
            }
            x = x - h * v
            evalOnScreen(x)
        }
        return x
    }

    /// One pass of the transformer.
    func velocity(_ latent: MLXArray, time: Float, fixed: MLXArray, music: MLXArray, text: MLXArray) -> MLXArray {
        let audio = linear(concatenated([linear(latent.asType(.bfloat16), "target_proj"), fixed], axis: 1), "proj_in") + music
        let theta = time * exp(-log(Float(10_000)) * MLXArray(0 ..< 128).asType(.float32) / 128)
        let clock = concatenated([cos(theta), sin(theta)]).expandedDimensions(axis: 0).asType(.bfloat16)
        let hidden = linear(clock, "t_embed.mlp.0")
        let moment = linear(hidden * sigmoid(hidden), "t_embed.mlp.2")

        let audioStart = text.dim(0) + 1
        var x = concatenated([text, moment, audio]).expandedDimensions(axis: 0)
        var cache: FlashTower.Cache?
        for layer in 0 ..< FlashTower.layerCount {
            x = tower.layer(layer, x, cache: &cache, causal: false,
                            reversed: FlashTower.isLinear(layer) && layer % 2 == 1,
                            adjust: refiner(layer, audioStart: audioStart))
            evalOnScreen(x)
        }
        x = tower.norm(x, weights["norm.weight"]!)[0, audioStart...]
        // proj_out is written the other way around from the rest.
        return linear(matmul(x, weights["proj_out.weight"]!) + weights["proj_out.bias"]!, "flow_head")
    }

    /// The last six layers look up sixteen learned vectors with their
    /// queries, and add what they find to the music, not to the text.
    private func refiner(_ layer: Int, audioStart: Int) -> ((MLXArray, MLXArray) -> MLXArray)? {
        guard let key = weights["layers.\(layer).refiner_key"], let value = weights["layers.\(layer).refiner_value"],
              let scale = weights["layers.\(layer).refiner_scale"] else { return nil }
        return { output, queries in
            let heads = queries.dim(2), d = queries.dim(3)
            let q = queries[0..., audioStart...].transposed(0, 2, 1, 3)
            let k = key.reshaped(1, 16, heads, d).transposed(0, 2, 1, 3)
            let v = value.reshaped(1, 16, heads, d).transposed(0, 2, 1, 3)
            let found = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: pow(Float(d), -0.5), mask: .none)
                .transposed(0, 2, 1, 3).reshaped(1, -1, heads * d)
            let refined = output[0..., audioStart...] + (found.asType(.float32) * scale).asType(output.dtype)
            return concatenated([output[0..., 0 ..< audioStart], refined], axis: 1)
        }
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        matmul(x, weights["\(name).weight"]!.T) + weights["\(name).bias"]!
    }
}
