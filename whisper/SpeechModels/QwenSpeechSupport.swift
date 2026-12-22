import Foundation
import MLX
import MLXNN

// What the vendored Qwen3-ASR and Qwen3-TTS code needs from the libraries
// mlx-audio-swift builds on: attention caches (after mlx-swift-lm, MIT,
// Copyright (c) 2024 ml-explore) and the Qwen tokenizer.

// MARK: - Attention caches

/// Keys and values of the tokens already read.
protocol KVCache: AnyObject {
    /// How many tokens have been read.
    var offset: Int { get }
    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray)
    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode
    /// Forgets the last `n` tokens; returns how many it did.
    @discardableResult func trim(_ n: Int) -> Int
}

/// Keeps everything, growing in steps.
final class KVCacheSimple: KVCache {
    private(set) var offset = 0
    private var keys: MLXArray?
    private var values: MLXArray?
    private let step = 256

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let previous = offset
        if self.keys.map({ previous + keys.dim(2) > $0.dim(2) }) ?? true {
            let length = (step + keys.dim(2) - 1) / step * step
            let newKeys = MLXArray.zeros([keys.dim(0), keys.dim(1), length, keys.dim(3)], dtype: keys.dtype)
            let newValues = MLXArray.zeros([values.dim(0), values.dim(1), length, values.dim(3)], dtype: values.dtype)
            if let oldKeys = self.keys, let oldValues = self.values {
                self.keys = concatenated([oldKeys[.ellipsis, ..<previous, 0...], newKeys], axis: 2)
                self.values = concatenated([oldValues[.ellipsis, ..<previous, 0...], newValues], axis: 2)
            } else {
                self.keys = newKeys
                self.values = newValues
            }
        }
        offset += keys.dim(2)
        self.keys![.ellipsis, previous ..< offset, 0...] = keys
        self.values![.ellipsis, previous ..< offset, 0...] = values
        return (self.keys![.ellipsis, ..<offset, 0...], self.values![.ellipsis, ..<offset, 0...])
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    @discardableResult func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        offset -= trimmed
        return trimmed
    }
}

/// Keeps the last `maxSize` tokens, in order: the speech decoder's window.
final class SlidingKVCache: KVCache {
    private(set) var offset = 0
    private var keys: MLXArray?
    private var values: MLXArray?
    private let maxSize: Int

    init(maxSize: Int) { self.maxSize = maxSize }

    /// As many earlier tokens as the first of `n` new ones may look back at.
    private var kept: Int { min(keys?.dim(2) ?? 0, maxSize - 1) }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        if let oldKeys = self.keys, let oldValues = self.values {
            let start = oldKeys.dim(2) - kept
            self.keys = concatenated([oldKeys[.ellipsis, start..., 0...], keys], axis: 2)
            self.values = concatenated([oldValues[.ellipsis, start..., 0...], values], axis: 2)
        } else {
            self.keys = keys
            self.values = values
        }
        offset += keys.dim(2)
        return (self.keys!, self.values!)
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        return .array(createCausalMask(n: n, offset: kept, windowSize: windowSize ?? maxSize))
    }

    @discardableResult func trim(_ n: Int) -> Int { 0 }
}

/// Each token sees itself and those before it — the last `windowSize` of
/// them, when given.
func createCausalMask(n: Int, offset: Int, windowSize: Int? = nil) -> MLXArray {
    let columns = MLXArray(Int32(0) ..< Int32(offset + n))[.newAxis]
    let rows = MLXArray(Int32(offset) ..< Int32(offset + n))[0..., .newAxis]
    let mask = rows .>= columns
    guard let windowSize else { return mask }
    return mask .&& (rows .< columns + Int32(windowSize))
}

func createAttentionMask(h: MLXArray, cache: KVCache?, windowSize: Int? = nil,
                         returnArray: Bool = false) -> MLXFast.ScaledDotProductAttentionMaskMode {
    let n = h.dim(1)
    if let cache { return cache.makeMask(n: n, windowSize: windowSize, returnArray: returnArray) }
    if n == 1 { return .none }
    if returnArray || (windowSize.map { n > $0 } ?? false) {
        return .array(createCausalMask(n: n, offset: 0, windowSize: windowSize))
    }
    return .causal
}

func attentionWithCacheUpdate(queries: MLXArray, keys: MLXArray, values: MLXArray, cache: KVCache?,
                              scale: Float, mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
    let (keys, values) = cache?.update(keys: keys, values: values) ?? (keys, values)
    return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
}

// MARK: - Tokenizer

/// Qwen's tokenizer, with the few special tokens the speech prompts use.
final class QwenSpeechTokenizer {
    private let tokenizer: ACETokenizer
    private let specials: [Int32: String]

    init(directory: URL) throws {
        struct Config: Decodable {
            struct Token: Decodable { let content: String }
            let added_tokens_decoder: [String: Token]
        }
        let config = try JSONDecoder().decode(
            Config.self, from: Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json")))
        let used: Set<String> = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>",
                                 "<|audio_pad|>", "<asr_text>"]
        var ids: [String: Int32] = [:]
        for (id, token) in config.added_tokens_decoder where used.contains(token.content) {
            ids[token.content] = Int32(id)
        }
        specials = Dictionary(uniqueKeysWithValues: ids.map { ($1, $0) })
        tokenizer = try ACETokenizer(vocabularyURL: directory.appendingPathComponent("vocab.json"),
                                     mergesURL: directory.appendingPathComponent("merges.txt"), specials: ids)
    }

    func encode(text: String) -> [Int] {
        tokenizer.encode(text, appendEndOfText: false).map(Int.init)
    }

    /// `<asr_text>` stays in the text: it parts the language from the words.
    func decode(tokens: [Int]) -> String {
        var text = "", run: [Int32] = []
        for token in tokens.map(Int32.init) {
            if specials[token] == "<asr_text>" {
                text += tokenizer.decode(run) + "<asr_text>"
                run = []
            } else {
                run.append(token)
            }
        }
        return text + tokenizer.decode(run)
    }
}

// MARK: - Configuration

/// A value in a model's `rope_scaling`, which mixes types.
enum StringOrNumber: Codable, Equatable, Sendable {
    case string(String), int(Int), float(Float), ints([Int]), floats([Float]), bool(Bool)

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if let v = try? value.decode(Bool.self) { self = .bool(v) }
        else if let v = try? value.decode(Int.self) { self = .int(v) }
        else if let v = try? value.decode(Float.self) { self = .float(v) }
        else if let v = try? value.decode([Int].self) { self = .ints(v) }
        else if let v = try? value.decode([Float].self) { self = .floats(v) }
        else { self = .string(try value.decode(String.self)) }
    }

    func asInts() -> [Int]? {
        switch self {
        case .int(let v): return [v]
        case .ints(let v): return v
        default: return nil
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let v): try container.encode(v)
        case .int(let v): try container.encode(v)
        case .float(let v): try container.encode(v)
        case .ints(let v): try container.encode(v)
        case .floats(let v): try container.encode(v)
        case .bool(let v): try container.encode(v)
        }
    }
}
