import Foundation
import MLX

/// ACE Music V1 Flash, a prompt and lyrics to 48 kHz stereo: the song is
/// planned and written as music tokens, the two readers take in the
/// description and lyrics, the renderer turns it all into an outline of the
/// sound, and the decoder into the sound. One stage is in memory at a time.
struct FlashGenerator {
    enum Stage {
        case planning
        case writing(Int, Int)
        case reading
        case step(Int, Int)
        case decoding(Double)
    }

    enum File {
        static let writer = "flash_lm_q4.safetensors"
        static let readers = "flash_text_q4.safetensors"
        static let renderer = "flash_dit_q8.safetensors"
        static let decoder = "flash_decoder_f16.safetensors"
        static let vocabulary = "flash_vocab.json"
        static let merges = "flash_merges.txt"
    }

    let directory: URL
    /// Sees the plan; for diagnostics.
    var onPlan: ((FlashWriter.Plan, [Int32]) -> Void)?

    /// The languages the renderer learned to sing, by the app's codes where
    /// they differ. Anything else is left for the model to tell.
    private static let languages: Set<String> = [
        "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi", "ar", "he",
        "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca", "ro", "ms", "fa", "sr", "pa", "bn",
        "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg", "lt", "kk", "is", "ur", "la",
    ]

    static func language(_ code: String) -> String? {
        let code = ["no": "nb", "yue": "zh", "fil": "tl"][code] ?? code
        return languages.contains(code) ? code : nil
    }

    private func load(_ name: String) throws -> [String: MLXArray] {
        let url = directory.appendingPathComponent(name)
        let bytes = Int64((try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
        // Read in where there is room, used from the file where there is
        // not; see ACEGenerator.
        guard StageMemory.canHold(bytes) else { return try MappedWeights.load(url: url) }
        let weights = try loadArrays(url: url, stream: .cpu)
        eval(Array(weights.values))
        return weights
    }

    /// - Returns: how long the song came out, in seconds.
    @discardableResult
    func generate(caption: String, lyrics: String, language: String, seconds: Double, seed: UInt64,
                  to destination: URL, known: PromptMetadata? = nil,
                  isCancelled: () -> Bool = { false }, progress: (Stage) -> Void = { _ in }) throws -> Double {
        func checkCancellation() throws {
            if isCancelled() { throw CancellationError() }
        }
        let previousCacheLimit = MLX.Memory.cacheLimit
        MLX.Memory.cacheLimit = 256 << 20
        defer {
            MLX.Memory.cacheLimit = previousCacheLimit
            StageMemory.release()
        }
        let seconds = max(5, Int(seconds.rounded()))
        let instrumental = FlashWriter.isInstrumental(lyrics)
        let words = instrumental ? "" : ACEPipeline.sectioned(lyrics).trimmingCharacters(in: .whitespacesAndNewlines)
        let sung = instrumental ? nil : Self.language(language)
        // Lyrics alone will do; the model needs something to plan from.
        let described = caption.trimmingCharacters(in: .whitespacesAndNewlines)
        let caption = described.isEmpty ? "A song in the style that suits its lyrics" : described
        let tokenizer = try ACETokenizer(vocabularyURL: directory.appendingPathComponent(File.vocabulary),
                                         mergesURL: directory.appendingPathComponent(File.merges),
                                         specials: FlashWriter.specials, pattern: ACETokenizer.qwen35Pattern)

        // 1. The plan, then the song as music tokens.
        progress(.planning)
        var given = ["duration": String(seconds)]
        given["language"] = sung
        given["bpm"] = known?.bpm.map(String.init)
        given["keyscale"] = known?.keyscale
        given["timesignature"] = known?.timeSignature.map(String.init)
        let limit = seconds * FlashRenderer.framesPerSecond
        let (plan, song): (FlashWriter.Plan, (tokens: [Int32], ended: Bool)) = try {
            let writer = FlashWriter(weights: try load(File.writer), tokenizer: tokenizer)
            let conversation = FlashWriter.conversation(caption: caption, lyrics: words)
            let plan = try writer.plan(conversation, given: given, seed: seed, isCancelled: isCancelled)
            progress(.writing(0, limit))
            return (plan, try writer.write(conversation, plan: plan, limit: limit, seed: seed,
                                           isCancelled: isCancelled) { progress(.writing($0, limit)) })
        }()
        onPlan?(plan, song.tokens)
        StageMemory.release()

        // 2. The description and the lyrics.
        try checkCancellation()
        progress(.reading)
        let prompts = FlashRenderer.prompts(
            caption: plan.caption ?? caption, lyrics: words,
            language: instrumental ? "zxx" : (sung ?? plan.fields["language"].flatMap(Self.language) ?? "en"),
            seconds: seconds, bpm: plan.fields["bpm"], timeSignature: plan.fields["timesignature"],
            keyscale: plan.fields["keyscale"])
        let (description, lines): (MLXArray, MLXArray) = try {
            let weights = try load(File.readers)
            func read(_ text: String, _ reader: String, _ most: Int) -> MLXArray {
                FlashRenderer.read(Array(tokenizer.encode(text, appendEndOfText: false).prefix(most)),
                                   reader: reader, weights: weights)
            }
            return (read(prompts.caption, "prompt", 512), read(prompts.lyrics, "lyric", 2048))
        }()
        StageMemory.release()

        // 3. The outline of the sound.
        try checkCancellation()
        let latent: MLXArray = try {
            let renderer = FlashRenderer(weights: try load(File.renderer))
            return try renderer.render(tokens: song.tokens, caption: description, lyrics: lines, seed: seed,
                                       isCancelled: isCancelled) { progress(.step($0, $1)) }
        }()
        StageMemory.release()

        // 4. The sound, a piece at a time, straight to disk.
        try checkCancellation()
        progress(.decoding(0))
        let decoder = FlashDecoder(weights: try load(File.decoder))
        let total = song.tokens.count * FlashDecoder.samplesPerFrame
        let writer = try StreamingWAVWriter(url: destination, frames: total, sampleRate: 48000)
        // The model ends songs itself, near the length it was given. One it
        // had not finished is faded out.
        let fade = song.ended ? 0 : min(total, Int(ACEGenerator.fadeSeconds * 48000))
        var written = 0
        try decoder.decode(latent) { audio, fraction in
            try checkCancellation()
            let count = audio.dim(1)
            var chunk = audio
            if written + count > total - fade {
                let positions = MLXArray((written ..< written + count).map { Float($0) })
                chunk = audio * clip((Float(total) - positions) / Float(max(fade, 1)), min: 0, max: 1).reshaped(1, count, 1)
            }
            try writer.append(chunk)
            written += count
            progress(.decoding(fraction))
        }
        try writer.finish()
        return Double(total) / 48000
    }
}
