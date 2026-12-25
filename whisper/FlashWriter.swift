//  Ported from ACE Music v1 Flash's MLX code
//  (https://github.com/ACE-Music/ACE-Music-V1-Flash, Apache License 2.0).

import Foundation
import MLX
import MLXRandom

/// ACE Music V1 Flash's language model: Qwen3.5 2B, its middle eight layers
/// gone through twice. It plans the song in a few lines of YAML (tempo, a
/// fuller description, length, key, language, meter), then writes it out as
/// 25 music tokens a second.
struct FlashWriter {
    /// `<|00000|>`, the first of the music tokens.
    static let firstMusicToken: Int32 = 248_077
    static let musicTokens = 32_768
    static let specials: [String: Int32] = [
        "<|endoftext|>": 248_044, "<|im_start|>": 248_045, "<|im_end|>": 248_046,
        "<think>": 248_068, "</think>": 248_069,
    ]
    private static let endOfText: Int32 = 248_044, endOfTurn: Int32 = 248_046, endOfThought: Int32 = 248_069

    private static let middle = 8 ..< 16
    private static let visits = 2
    /// The longest text and song the start state was made for.
    private static let context = 24_576

    private let tower: FlashTower
    private let tokenizer: ACETokenizer
    /// The state every position enters the first visit with: fixed noise.
    private let initial: MLXArray
    private let projection: MLXArray, scale: MLXArray, decay: MLXArray
    /// The output rows for the music tokens and the two that end the song,
    /// in the order of their ids.
    private let musicRows: (packed: MLXArray, scales: MLXArray, biases: MLXArray)
    private let stops: [Int32] = [Self.endOfText, Self.endOfTurn]

    init(weights: [String: MLXArray], tokenizer: ACETokenizer) {
        tower = FlashTower(weights: weights)
        self.tokenizer = tokenizer
        let width = weights["norm.weight"]!.dim(0)
        initial = MLXRandom.normal([Self.context, width], dtype: .bfloat16, key: MLXRandom.key(42))
            / MLXArray(Float(width).squareRoot()).asType(.bfloat16)
        let step = logAddExp(weights["loop.dt_bias"]!.asType(.float32), MLXArray(Float(0)))
        projection = weights["loop.projection.weight"]!
        scale = step.asType(.bfloat16)
        decay = exp(-step * exp(weights["loop.log_a"]!.asType(.float32))).asType(.bfloat16)
        let ids = MLXArray(stops + (0 ..< Int32(Self.musicTokens)).map { Self.firstMusicToken + $0 })
        musicRows = (take(weights["embed_tokens.weight.wq"]!, ids, axis: 0),
                     take(weights["embed_tokens.weight.scales"]!, ids, axis: 0),
                     take(weights["embed_tokens.weight.biases"]!, ids, axis: 0))
        eval(initial, scale, decay, musicRows.packed, musicRows.scales, musicRows.biases)
    }

    // MARK: - The network

    /// Runs `ids` (length,) after everything in `cache`; the last position's
    /// state, (1, 1, width).
    func run(_ ids: MLXArray, cache: inout FlashTower.Cache) -> MLXArray {
        let length = ids.dim(0), start = cache.offset
        var optional: FlashTower.Cache? = cache
        var x = tower.embed(ids).expandedDimensions(axis: 0)
        var visit = 0
        func pass(_ layers: Range<Int>) {
            for layer in layers {
                x = tower.layer(layer, x, visit: visit, cache: &optional, causal: true)
                visit += 1
                // A long prompt a layer at a time, to hold fewer
                // intermediates; one token as a single piece of work.
                if length > 1 { evalOnScreen(x) }
            }
        }
        pass(0 ..< Self.middle.lowerBound)
        // Each visit starts from the state faded, with its part along the
        // prelude's output taken out, and that output added.
        let write = matmul(x, projection.T) * scale
        let anchor = write.asType(.float32)
        let size = (anchor * anchor).sum(axis: -1, keepDims: true) + 1e-6
        for index in 0 ..< Self.visits {
            let state = index == 0 ? initial[start ..< start + length].expandedDimensions(axis: 0) : x
            let kept = (state * decay).asType(.float32)
            let along = (kept * anchor).sum(axis: -1, keepDims: true) / size
            x = (kept - along * anchor).asType(write.dtype) + write
            pass(Self.middle)
        }
        pass(Self.middle.upperBound ..< FlashTower.layerCount)
        cache = optional!
        cache.offset += length
        return tower.norm(x[0..., (length - 1)...], tower.w("norm.weight"))
    }

    /// Scores of every token, music tokens ruled out.
    func textScores(_ state: MLXArray) -> MLXArray {
        tower.linear(state, "embed_tokens").reshaped(-1)[0 ..< Int(Self.firstMusicToken)].asType(.float32)
    }

    /// Scores of the two ends, then the music tokens.
    func musicScores(_ state: MLXArray) -> MLXArray {
        quantizedMatmul(state, musicRows.packed, scales: musicRows.scales, biases: musicRows.biases,
                        transpose: true, groupSize: 64,
                        bits: musicRows.packed.dim(-1) * 32 / (musicRows.scales.dim(-1) * 64))
            .reshaped(-1).asType(.float32)
    }

    // MARK: - Sampling

    /// The `topK` likeliest, of those the likeliest up to `topP` of their
    /// total, then one of them by chance.
    static func sample(_ scores: MLXArray, topK: Int, topP: Float, key: MLXArray) -> MLXArray {
        let candidates = argPartition(-scores, kth: topK - 1)[0 ..< topK]
        let values = scores[candidates]
        let order = argSort(-values)
        let probabilities = softmax(values[order])
        let before = cumsum(probabilities) - probabilities
        let kept = which(before .< topP, log(probabilities), MLXArray(-Float.infinity))
        return candidates[order][MLXRandom.categorical(kept, key: key)]
    }

    /// Lowers the score of what was written lately, once for each time.
    static func penalized(_ scores: MLXArray, recent: MLXArray, by penalty: Float) -> MLXArray {
        let times = (recent.expandedDimensions(axis: 1) .== recent.expandedDimensions(axis: 0)).asType(.float32).sum(axis: 1)
        let factor = pow(MLXArray(penalty), times)
        let values = scores[recent]
        return putAlong(scores, recent, values: which(values .< 0, values * factor, values / factor), axis: 0)
    }

    // MARK: - The plan

    /// The song's plan, as text between its think marks and as values.
    struct Plan {
        var text: String
        var fields: [String: String]
        var caption: String? {
            fields["caption"].flatMap { ["", "n/a", "none", "null"].contains($0.lowercased()) ? nil : $0 }
        }
    }

    enum Failure: LocalizedError {
        case noPlan, noMusic
        var errorDescription: String? {
            switch self {
            case .noPlan:  return "The model could not plan this song. Try describing it another way."
            case .noMusic: return "The model wrote no music for this prompt. Try again, or describe it another way."
            }
        }
    }

    /// The plan's fields, in the order the model writes them.
    private static let order = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"]

    static func conversation(caption: String, lyrics: String) -> String {
        let words = lyrics.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            .components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.joined(separator: "\n")
        let request = "# Caption\n\(caption)\n\n# Lyric\n\(isInstrumental(words) ? "[Instrumental]" : words)\n"
        return "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
            + "<|im_start|>user\n\(request.prefix(4096))\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n"
            + "<|im_start|>assistant\n"
    }

    /// Nothing to sing: no lines but [section] tags.
    static func isInstrumental(_ lyrics: String) -> Bool {
        lyrics.replacingOccurrences(of: #"\[[^\]]*\]"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Writes the plan, holding it to `given`: where a value comes out
    /// otherwise, it is put right and the rest is written on from there.
    func plan(_ conversation: String, given: [String: String], seed: UInt64,
              isCancelled: () -> Bool = { false }) throws -> Plan {
        for attempt in 0 ..< 5 {
            var key = MLXRandom.key(seed &+ UInt64(attempt) * 1_000_003)
            var text = given["bpm"].map { "\nbpm: \($0)\n" } ?? ""
            var written = text.isEmpty ? "" : "<think>" + text
            for _ in 0 ... given.count {
                guard let whole = try continued(conversation + written, key: &key, isCancelled: isCancelled)
                    .map({ text + $0 }) else { break }
                if let corrected = Self.corrected(whole, given: given) {
                    (text, written) = (corrected, "<think>" + corrected)
                    continue
                }
                let fields = Self.fields(whole)
                guard fields["duration"].flatMap(Double.init) != nil else { break }
                return Plan(text: whole, fields: fields)
            }
        }
        throw Failure.noPlan
    }

    /// What the model adds to `prompt` before it closes the plan; nil when
    /// it never does.
    private func continued(_ prompt: String, key: inout MLXArray, isCancelled: () -> Bool) throws -> String? {
        var cache = FlashTower.Cache()
        var state = run(MLXArray(tokenizer.encode(prompt, appendEndOfText: false)), cache: &cache)
        var ids: [Int32] = []
        while ids.count < 1024 {
            if isCancelled() { throw CancellationError() }
            let (next, now) = MLXRandom.split(key: key)
            key = next
            let id = Self.sample(textScores(state), topK: 30, topP: 0.9, key: now).item(Int32.self)
            if id == Self.endOfThought { return tokenizer.decode(ids) }
            if stops.contains(id) { return nil }
            ids.append(id)
            state = run(MLXArray([id]), cache: &cache)
        }
        return nil
    }

    private static func fieldStarts(_ text: String) -> [(name: String, range: Range<String.Index>)] {
        let expression = try! NSRegularExpression(pattern: #"^([a-z_]+):"#, options: .anchorsMatchLines)
        return expression.matches(in: text, range: NSRange(text.startIndex..., in: text)).map {
            (String(text[Range($0.range(at: 1), in: text)!]), Range($0.range, in: text)!)
        }
    }

    /// The plan up to the first given value it lacks or has otherwise, with
    /// that value written in; nil when it has them all.
    static func corrected(_ text: String, given: [String: String]) -> String? {
        let starts = fieldStarts(text)
        for (place, name) in order.enumerated() {
            guard let value = given[name] else { continue }
            let cut: String.Index
            if let field = starts.first(where: { $0.name == name }) {
                let line = text[field.range.upperBound...].prefix { $0 != "\n" }
                if line.trimmingCharacters(in: .whitespaces) == value { continue }
                cut = field.range.lowerBound
            } else {
                cut = starts.filter { (order.firstIndex(of: $0.name) ?? -1) > place }.map(\.range.lowerBound).min()
                    ?? text.endIndex
            }
            let head = text[..<cut]
            return head + (head.hasSuffix("\n") ? "" : "\n") + "\(name): \(value)\n"
        }
        return nil
    }

    /// The plan's values. It is YAML, but only ever names with one value
    /// each: plain, or in single or double quotes, folded over lines.
    static func fields(_ text: String) -> [String: String] {
        let starts = fieldStarts(text)
        var fields: [String: String] = [:]
        for (index, field) in starts.enumerated() {
            let end = index + 1 < starts.count ? starts[index + 1].range.lowerBound : text.endIndex
            var value = text[field.range.upperBound ..< end].components(separatedBy: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }.joined(separator: " ")
            if value.count > 1, value.hasPrefix("'"), value.hasSuffix("'") {
                value = value.dropFirst().dropLast().replacingOccurrences(of: "''", with: "'")
            } else if value.count > 1, value.hasPrefix("\""), value.hasSuffix("\"") {
                // A line ended with \ joins the next with no space, and "\ "
                // is a space kept; the rest is as in JSON.
                let joined = value.replacingOccurrences(of: #"\\ (\\ )?"#, with: "$1", options: .regularExpression)
                    .replacingOccurrences(of: "\\ ", with: " ")
                value = (try? JSONDecoder().decode(String.self, from: Data(joined.utf8))) ?? String(joined.dropFirst().dropLast())
            }
            fields[field.name] = value
        }
        return fields
    }

    // MARK: - The song

    /// Writes the song after its plan: music tokens, 0 to 32,767, 25 a
    /// second, at most `limit`. `ended` tells whether the model closed the
    /// song itself.
    func write(_ conversation: String, plan: Plan, limit: Int, seed: UInt64, isCancelled: () -> Bool = { false },
               progress: (Int) -> Void = { _ in }) throws -> (tokens: [Int32], ended: Bool) {
        var cache = FlashTower.Cache()
        let prompt = tokenizer.encode(conversation + "<think>" + plan.text + "</think>\n\n", appendEndOfText: false)
        let limit = min(limit, Self.context - prompt.count)
        var state = run(MLXArray(prompt), cache: &cache)
        var key = MLXRandom.key(seed &+ 1)
        let ends = Int32(stops.count)
        var tokens: [Int32] = []
        var recent: MLXArray?

        /// The next token, still to be worked out: a row of `musicScores`.
        func choose() -> MLXArray {
            let (next, now) = MLXRandom.split(key: key)
            key = next
            var scores = musicScores(state)
            if let recent { scores = Self.penalized(scores, recent: recent, by: 1.2) }
            let row = Self.sample(scores, topK: 100, topP: 0.95, key: now).reshaped(1).asType(.int32)
            recent = recent.map { concatenated([$0, row])[max(0, $0.dim(0) - 49)...] } ?? row
            return row
        }

        // The GPU starts on a token while the one before is being read, so
        // neither waits for the other.
        var pending = choose()
        asyncEval(pending)
        while tokens.count < limit {
            if isCancelled() { throw CancellationError() }
            let id = MLX.which(pending .< ends, MLXArray(stops)[minimum(pending, MLXArray(ends - 1))],
                               pending - ends + Self.firstMusicToken)
            state = run(id, cache: &cache)
            let following = choose()
            asyncEval([following, state] + cache.arrays)
            let row = pending.item(Int32.self)
            if row < ends {
                if tokens.isEmpty { throw Failure.noMusic }
                return (tokens, true)
            }
            tokens.append(row - ends)
            if tokens.count % 10 == 0 { progress(tokens.count) }
            pending = following
        }
        return (tokens, false)
    }
}
