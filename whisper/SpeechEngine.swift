import Foundation
import MLX
import WhisperKit

/// What the Transcribe tab transcribes with: Whisper (WhisperKit, Core ML),
/// or Alibaba's and NVIDIA's models, run on the GPU with MLX by the code in
/// SpeechModels/ (from mlx-audio-swift, MIT).
///
/// Measured on FLEURS, 100 clips a language: Qwen3-ASR 1.7B (4-bit) makes
/// the fewest errors in Chinese (8.1% of characters against Whisper Turbo's
/// 13.4%) and Japanese (6.7% against 11.1%), and as few in English as Canary
/// (4.4% of words against Turbo's 6.6%). Canary 1B v2 knows only English and
/// 24 other European languages. Nemotron 3.5 ASR is a streaming
/// model, so it can write while someone is still speaking; on files it is
/// about Whisper Small's accuracy (Chinese 19% of characters against Turbo's
/// 13%).
enum SpeechEngine: String, CaseIterable, Identifiable {
    case whisper
    case qwen = "qwen3-asr-1.7b"
    case canary = "canary-1b-v2"
    case nemotron = "nemotron-3.5-asr"

    var id: String { rawValue }
    /// In the Transcribe tab's model picker, beside Whisper. Nemotron has
    /// the Live tab.
    static let forFiles: [SpeechEngine] = [.qwen, .canary]

    var displayName: String {
        switch self {
        case .whisper:  return "Whisper"
        case .qwen:     return "Qwen3-ASR 1.7B"
        case .canary:   return "Canary 1B v2"
        case .nemotron: return "Nemotron 3.5 ASR"
        }
    }

    var tagline: String {
        switch self {
        case .whisper:  return ""
        case .qwen:     return "Most accurate for Chinese & Japanese"
        case .canary:   return "English & European languages"
        case .nemotron: return "Live transcription · text as you speak"
        }
    }

    var detail: String {
        switch self {
        case .whisper:
            return ""
        case .qwen:
            return "30 languages and Chinese dialects, Cantonese included. About a third fewer mistakes than Whisper Turbo in English, Chinese and Japanese."
        case .canary:
            return "The most accurate English here, and 24 other European languages. Not for Chinese, Japanese or Korean."
        case .nemotron:
            return "Writes while you record, in 30-odd languages. Less accurate than Whisper Turbo on files, so best for live notes."
        }
    }

    /// The badge on its card.
    var badge: String? {
        switch self {
        case .whisper:  return nil
        case .qwen:     return "New"
        case .canary:   return "English"
        case .nemotron: return "Live"
        }
    }

    // MARK: - Weights

    private static let release = "speech-v1"

    /// Published on this repository's `speech-v1` release, unchanged from
    /// the MLX conversions on Hugging Face, each under its own prefix there.
    var files: [WeightFile] {
        func file(_ prefix: String, _ name: String, _ bytes: Int64) -> WeightFile {
            WeightFile(path: name, bytes: bytes, release: Self.release,
                       source: URL(string: "\(WeightFile.releaseRoot)/\(Self.release)/\(prefix)_\(name)"))
        }
        switch self {
        case .whisper:
            return []
        case .qwen:
            // mlx-community/Qwen3-ASR-1.7B-4bit, its tensors aligned for MappedWeights.
            return [file("qwen3asr", "config.json", 7_188),
                    file("qwen3asr", "model.safetensors", 1_603_082_496),
                    file("qwen3asr", "tokenizer_config.json", 12_487),
                    file("qwen3asr", "vocab.json", 2_776_833),
                    file("qwen3asr", "merges.txt", 1_671_853),
                    file("qwen3asr", "LICENSE.txt", 10_651)]
        case .canary:
            // Mediform/canary-1b-v2-mlx-q8: 8-bit; the tokenizer rides in the config.
            return [file("canary", "config.json", 673_039),
                    file("canary", "model.safetensors", 1_136_436_574),
                    file("canary", "NOTICE.txt", 380)]
        case .nemotron:
            // mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit; the vocabulary rides in the config.
            return [file("nemotron", "config.json", 159_605),
                    file("nemotron", "model.safetensors", 755_598_923),
                    file("nemotron", "LICENSE.txt", 3_164)]
        }
    }

    /// Where the models are kept, one folder each; tests point it elsewhere.
    nonisolated(unsafe) static var root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("SpeechModels", isDirectory: true)

    var directory: URL { Self.root.appendingPathComponent(rawValue, isDirectory: true) }

    var isDownloaded: Bool { !files.isEmpty && files.allSatisfy { $0.isPresent(in: directory) } }

    var sizeLabel: String {
        let bytes = Double(files.reduce(0) { $0 + $1.bytes })
        return bytes >= 1e9 ? String(format: "%.1f GB", bytes / 1e9) : String(format: "%.0f MB", bytes / 1e6)
    }

    /// For the help page.
    var licence: String {
        switch self {
        case .whisper:  return "Whisper (OpenAI): MIT."
        case .qwen:     return "Qwen3-ASR 1.7B (Alibaba Cloud): Apache 2.0, converted to MLX by mlx-community."
        case .canary:   return "Canary 1B v2 (NVIDIA): CC BY 4.0, converted to MLX by Mediform."
        case .nemotron: return "Nemotron 3.5 ASR (NVIDIA): OpenMDW 1.1, converted to MLX by mlx-community."
        }
    }

    // MARK: - Languages

    /// Qwen3-ASR's languages: Whisper's codes, and the names its prompt uses.
    private static let qwenLanguages: [String: String] = [
        "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
        "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
        "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
        "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
        "tl": "Filipino", "fa": "Persian", "el": "Greek", "hu": "Hungarian", "mk": "Macedonian", "ro": "Romanian",
    ]

    /// The language to have Qwen write, from how likely it finds each one.
    ///
    /// Left to itself it took two of 100 Chinese clips for English and
    /// translated them; told a language that isn't being spoken, it half
    /// translates and loses words. But it was never sure when it was wrong:
    /// over FLEURS, 100 clips a language, every other language was under
    /// 0.0001 for real English, and Chinese at least 0.004 for real Chinese.
    /// So the picked language is used if it's plausible at all, and a
    /// plausible other language is preferred to English.
    static func qwenChoice(picked: String, likelihoods: [String: Float]) -> String {
        let plausible: Float = 0.002
        if let name = qwenLanguages[picked], likelihoods[name] ?? 0 >= plausible { return name }
        let likeliest = likelihoods.max { $0.value < $1.value }?.key ?? "English"
        guard likeliest == "English",
              let other = likelihoods.filter({ $0.key != "English" }).max(by: { $0.value < $1.value }),
              other.value >= plausible else { return likeliest }
        return other.key
    }

    static func qwenCode(_ name: String) -> String? { qwenLanguages.first { $0.value == name }?.key }

    /// Canary's languages, by Whisper's codes (the language picker's).
    private static let canaryLanguages: Set<String> = [
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu",
        "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
    ]

    /// Whether Canary translates speech in `source` into `target`: it was
    /// trained to between English and each of its other languages.
    static func canaryTranslates(from source: String, to target: String) -> Bool {
        source != target && (source == "en" || target == "en")
            && canaryLanguages.contains(source) && canaryLanguages.contains(target)
    }

    /// The same where Canary is on this device to do it.
    static func canaryCanTranslate(from source: String, to target: String) -> Bool {
        canaryTranslates(from: source, to: target) && canary.isDownloaded
    }

    /// Nemotron's prompt for each language it was trained to write, by
    /// Whisper's codes; anything else is left to its own detection.
    private static let nemotronLocales: [String: String] = [
        "en": "en-US", "es": "es-US", "fr": "fr-FR", "it": "it-IT", "pt": "pt-BR", "nl": "nl-NL",
        "de": "de-DE", "tr": "tr-TR", "ru": "ru-RU", "ar": "ar-AR", "hi": "hi-IN", "ja": "ja-JP",
        "ko": "ko-KR", "vi": "vi-VN", "uk": "uk-UA", "pl": "pl-PL", "sv": "sv-SE", "cs": "cs-CZ",
        "no": "nb-NO", "da": "da-DK", "bg": "bg-BG", "fi": "fi-FI", "hr": "hr-HR", "sk": "sk-SK",
        "zh": "zh-CN", "hu": "hu-HU", "ro": "ro-RO", "et": "et-EE",
    ]

    /// The Live tab's choices: detection, Nemotron's languages by Whisper's
    /// codes, Chinese in Traditional characters, and a few more iOS
    /// translates into (TranscriptTranslator).
    static var liveLanguages: [String] {
        ["auto"] + (Array(nemotronLocales.keys) + [Languages.traditionalChinese, "th", "id", "ms", "he"])
            .sorted { Languages.displayName($0) < Languages.displayName($1) }
    }

    /// What to ask the model for, given the language picker's choice (a
    /// Whisper code, "auto", or Traditional Chinese's own code).
    func modelLanguage(for picked: String) -> String {
        let code = picked == Languages.traditionalChinese ? "zh" : picked
        switch self {
        case .whisper:  return code
        // A wish, not an order: see qwenChoice.
        case .qwen:     return Self.qwenLanguages[code] == nil ? "auto" : code
        case .canary:   return Self.canaryLanguages.contains(code) ? code : "en"
        case .nemotron: return Self.nemotronLocales[code] ?? "auto"
        }
    }

    /// Languages written without spaces between words.
    static func joinsWithoutSpaces(_ code: String) -> Bool {
        ["zh", "ja", "th", "yue"].contains(code.split(separator: "-").first.map(String.init) ?? code)
    }
}

/// Runs the MLX speech models: one resident at a time, on one actor —
/// MLX isn't safe to drive from two threads at once.
actor SpeechRunner {
    static let shared = SpeechRunner()

    private var engine: SpeechEngine?
    private var qwen: Qwen3ASRModel?
    private var canary: CanaryModel?
    private var nemotron: NemotronASRModel?

    /// Loads `engine`'s model, letting go of the other. Not while Live is
    /// recording: what it has heard would go too.
    func load(_ engine: SpeechEngine) async throws {
        guard self.engine != engine else { return }
        guard live == nil else { throw LiveIsRecording() }
        unload()
        switch engine {
        case .whisper:
            return
        case .qwen:
            qwen = try Qwen3ASRModel.fromModelDirectory(engine.directory)
        case .canary:
            canary = try await CanaryModel.fromModelDirectory(engine.directory)
        case .nemotron:
            nemotron = try NemotronASRModel.fromDirectory(engine.directory)
        }
        self.engine = engine
    }

    /// Lets go of the models, unless Live is recording with one.
    func unload() {
        // With nothing loaded there's nothing to hand back, and asking would start MLX up.
        guard live == nil, speaker != nil || qwen != nil || canary != nil || nemotron != nil else { return }
        speaker = nil
        voice = nil
        qwen = nil
        canary = nil
        nemotron = nil
        engine = nil
        Memory.clearCache()
    }

    private struct LiveIsRecording: LocalizedError {
        let errorDescription: String? = "The Live tab is recording. Stop it there, then try again."
    }

    /// One stretch of speech, in seconds from the start.
    struct Line {
        var start: Double
        var end: Double
        var text: String
    }

    /// Transcribes 16 kHz mono audio in pieces cut at pauses, so the work
    /// can report its progress, stop when asked, and give each piece its
    /// time.
    ///
    /// - Parameters:
    ///   - progress: fraction done, and the text so far.
    func transcribe(_ engine: SpeechEngine, samples: [Float], language: String,
                    progress: @escaping @Sendable (Double, String) -> Void,
                    isCancelled: @escaping @Sendable () -> Bool) async throws -> TranscriptionResult {
        try await load(engine)
        let rate = 16_000
        // Canary reads up to 40 s at a time; pieces of 10 to 20 s also make
        // subtitle-sized lines, and give Qwen's text, which has no times
        // either, its place. Nemotron's alignment times its own sentences, so
        // it takes longer pieces.
        let pieces = engine == .nemotron
            ? PauseChunker.chunks(samples, sampleRate: rate, target: 45, maximum: 60)
            : PauseChunker.chunks(samples, sampleRate: rate, target: 10, maximum: 20)
        /// Characters Qwen heard in each language.
        var heard: [String: Int] = [:]
        var language = language
        let asked = language
        let parameters = STTGenerateParameters(language: asked)
        var lines: [Line] = []
        for (index, piece) in pieces.enumerated() {
            if isCancelled() { throw CancellationError() }
            let offset = Double(piece.lowerBound) / Double(rate)
            let audio = MLXArray(Array(samples[piece]))
            switch engine {
            case .qwen:
                guard let qwen, !PauseChunker.isSilent(samples[piece]) else { break }
                let output = qwen.generate(audio: audio, maxTokens: Self.mostTokens(piece.count),
                                           chooseLanguage: { SpeechEngine.qwenChoice(picked: asked, likelihoods: $0) })
                let text = Self.withoutLoops(output.text).trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty, let code = output.language.flatMap(SpeechEngine.qwenCode) {
                    heard[code, default: 0] += text.count
                    language = heard.max { $0.value < $1.value }?.key ?? asked
                }
                lines += Self.sentences(text, from: offset, to: Double(piece.upperBound) / Double(rate))
            case .canary:
                guard let canary else { break }
                let capped = STTGenerateParameters(maxTokens: Self.mostTokens(piece.count), language: asked)
                let text = canary.generate(audio: audio, generationParameters: capped).text
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                lines += Self.sentences(text, from: offset, to: Double(piece.upperBound) / Double(rate))
            case .nemotron:
                guard let nemotron else { break }
                let output = nemotron.generate(audio: audio, generationParameters: parameters)
                lines += Self.lines(output.segments ?? [], offset: offset)
            case .whisper:
                break
            }
            Memory.clearCache()
            progress(Double(index + 1) / Double(pieces.count), Self.text(lines, language: language))
        }
        return Self.result(lines, language: language)
    }

    /// More tokens than anyone says in that many 16 kHz samples: noise can
    /// set a model repeating itself, and it would go on for minutes.
    private static func mostTokens(_ samples: Int) -> Int { 32 + 20 * samples / 16_000 }

    /// Without a phrase said over and over, which is what Qwen makes of noise;
    /// nothing at all if that's nearly all of the text.
    static func withoutLoops(_ text: String) -> String {
        let all = Array(text)
        var kept: [Character] = [], looped = 0, at = 0
        scan: while at < all.count {
            for length in 1 ... 60 where at + 6 * length <= all.count {
                var end = at + length
                while end < all.count, all[end] == all[end - length] { end += 1 }
                if end - at >= max(6 * length, 24) {
                    kept += all[at ..< at + length]
                    looped += end - at
                    at = end
                    if at < all.count, all[at].isLetter, all[at - 1] == " ", kept.last != " " { kept.append(" ") }
                    continue scan
                }
            }
            kept.append(all[at])
            at += 1
        }
        return looped > all.count * 4 / 5 ? "" : String(kept)
    }

    // MARK: - Translating speech

    /// A recording in `source` written in `target` and as spoken, line for
    /// line: Canary, for the pairs iOS can't translate (Czech, Croatian…).
    ///
    /// It listens rather than reads, and to whole stretches between pauses:
    /// given one of Live's lines at a time it lost the words at the cuts.
    func translate(_ samples: [Float], from source: String, to target: String,
                   progress: @escaping @Sendable (Double) -> Void = { _ in },
                   isCancelled: @escaping @Sendable () -> Bool = { false })
        async throws -> (translated: TranscriptionResult, spoken: TranscriptionResult) {
        try await load(.canary)
        let rate = 16_000
        let pieces = PauseChunker.chunks(samples, sampleRate: rate, target: 10, maximum: 20)
        var translated: [Line] = [], spoken: [Line] = []
        for (index, piece) in pieces.enumerated() {
            if isCancelled() { throw CancellationError() }
            GPUGate.waitUntilOpen()
            guard let canary, !PauseChunker.isSilent(samples[piece]) else { continue }
            let heard = canary.listen(to: MLXArray(Array(samples[piece])))
            let parameters = STTGenerateParameters(maxTokens: Self.mostTokens(piece.count), language: source)
            let start = Double(piece.lowerBound) / Double(rate), end = Double(piece.upperBound) / Double(rate)
            func write(in language: String) -> [Line] {
                let text = canary.write(heard, generationParameters: parameters, targetLanguage: language).text
                return Self.sentences(Self.withoutLoops(text).trimmingCharacters(in: .whitespacesAndNewlines), from: start, to: end)
            }
            var said = write(in: source), meant = write(in: target)
            // Sentence beside sentence where they match up, the piece whole
            // where they don't.
            if said.count == meant.count {
                for i in meant.indices { meant[i].start = said[i].start; meant[i].end = said[i].end }
            } else {
                let whole = { (lines: [Line], language: String) in [Line(start: start, end: end, text: Self.text(lines, language: language))] }
                (said, meant) = (whole(said, source), whole(meant, target))
            }
            spoken += said
            translated += meant
            Memory.clearCache()
            progress(Double(index + 1) / Double(pieces.count))
        }
        return (Self.result(translated, language: target, shortening: false), Self.result(spoken, language: source, shortening: false))
    }

    // MARK: - Speaking in the user's voice

    private var speaker: Qwen3TTSModel?
    private var voice: (sample: VoiceSample, learnt: Qwen3TTSModel.Voice)?

    /// Says `text` in the voice of `sample`, a sentence or two at a time.
    ///
    /// - Parameters:
    ///   - language: a VoiceModel language, or nil to tell from the text.
    ///   - starts: when to say each line, in seconds; empty to say them one after another.
    ///   - onAudio: 24 kHz audio as it's made, about a second at a time, or a line with `starts`.
    func speak(_ text: String, language: String?, starts: [Double] = [], sample: VoiceSample, isCancelled: @escaping @Sendable () -> Bool,
               onAudio: @escaping @Sendable ([Float]) -> Void) throws {
        // Freed buffers are given back rather than kept: speaking peaked at
        // 1.0 GB of the app's own memory this way.
        let cacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 64 << 20
        defer { Memory.cacheLimit = cacheLimit }

        if speaker == nil {
            unload()
            speaker = try Qwen3TTSModel(directory: VoiceModel.directory)
        }
        guard let speaker else { return }
        if voice?.sample != sample {
            voice = (sample, speaker.voice(samples: try sample.audio(), transcript: sample.transcript))
        }
        guard let learnt = voice?.learnt else { return }
        func say(_ text: String, usual: String? = nil, onAudio: ([Float]) -> Void) throws {
            for (index, piece) in VoiceModel.pieces(of: text, language: language, usual: usual).enumerated() {
                if index > 0 { onAudio([Float](repeating: 0, count: Qwen3TTSModel.sampleRate / 5)) }
                try speaker.speak(piece.text, voice: learnt, language: piece.language,
                                  beforeFrame: { if isCancelled() { throw CancellationError() } }, onAudio: onAudio)
            }
        }
        let lines = SpokenText.lines(text)
        guard !starts.isEmpty, starts.count == lines.count else { return try say(text, onAudio: onAudio) }
        let usual = VoiceModel.detect(text)
        var timeline = SpokenTimeline()
        for (index, line) in lines.enumerated() {
            var speech: [Float] = []
            try say(line, usual: usual) { speech += $0 }
            timeline.place(speech, at: starts[index], next: index + 1 < starts.count ? starts[index + 1] : nil, onAudio: onAudio)
        }
    }

    // MARK: - Live

    /// Nemotron's streaming session, restarted at a pause every half minute
    /// or so: the session re-reads all the audio it was given at each step,
    /// and the model only looks 4.5 s back anyway.
    private struct Live {
        var session: NemotronASRStreamSession
        var language: String
        /// Where the current session starts, in seconds.
        var offset: Double = 0
        var sessionSamples = 0
        var finished: [Line] = []
    }
    private var live: Live?

    func startLive(language: String) async throws {
        try await load(.nemotron)
        guard let nemotron else { return }
        live = Live(session: nemotron.makeStreamSession(language: language, chunkMs: 560), language: language)
    }

    /// Ends a session whose microphone wouldn't start.
    func dropLive() { live = nil }

    /// Feeds 16 kHz samples; returns the whole transcript so far.
    func feed(_ samples: [Float]) -> LiveText {
        guard var state = live, let nemotron, !samples.isEmpty else { return LiveText() }
        state.session.step(samples)
        state.sessionSamples += samples.count
        let seconds = Double(state.sessionSamples) / 16_000
        if seconds > 60 || (seconds > 25 && PauseChunker.isQuiet(samples)) {
            state.session.finish()
            state.finished += Self.lines(state.session.segments, offset: state.offset)
            state.offset += seconds
            state.sessionSamples = 0
            state.session = nemotron.makeStreamSession(language: state.language, chunkMs: 560)
        }
        live = state
        Memory.clearCache()
        // The session's last sentence is still being said unless it has
        // reached its full stop.
        var current = Self.lines(state.session.segments, offset: 0).map(\.text)
        var pending = current.popLast() ?? ""
        if let last = pending.last, Self.sentenceEnds.contains(last) {
            current.append(pending)
            pending = ""
        }
        return LiveText(done: state.finished.map(\.text) + current, pending: pending, language: state.language)
    }

    private static let sentenceEnds = ".!?。！？"

    /// Flushes the session and returns everything heard.
    func finishLive() -> TranscriptionResult {
        guard let state = live else { return Self.result([], language: "auto") }
        GPUGate.waitUntilOpen()
        state.session.finish()
        let lines = state.finished + Self.lines(state.session.segments, offset: state.offset)
        live = nil
        return Self.result(lines, language: state.language)
    }

    // MARK: - Pieces

    private static func lines(_ segments: [[String: Any]], offset: Double) -> [Line] {
        segments.compactMap { segment in
            guard let text = (segment["text"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !text.isEmpty else { return nil }
            let start = (segment["start"] as? Double) ?? Double(segment["start"] as? Float ?? 0)
            let end = (segment["end"] as? Double) ?? Double(segment["end"] as? Float ?? 0)
            return Line(start: offset + start, end: offset + max(start, end), text: text)
        }
    }

    /// A piece's text cut into sentences, its time shared out by length:
    /// Canary gives text without times.
    private static func sentences(_ text: String, from start: Double, to end: Double) -> [Line] {
        guard !text.isEmpty else { return [] }
        var parts: [String] = []
        var current = ""
        for character in text {
            current.append(character)
            if sentenceEnds.contains(character) {
                parts.append(current.trimmingCharacters(in: .whitespaces))
                current = ""
            }
        }
        if !current.trimmingCharacters(in: .whitespaces).isEmpty { parts.append(current.trimmingCharacters(in: .whitespaces)) }
        let total = Double(parts.reduce(0) { $0 + $1.count })
        var cursor = start
        return parts.map { part in
            let length = (end - start) * Double(part.count) / max(total, 1)
            defer { cursor += length }
            return Line(start: cursor, end: cursor + length, text: part)
        }
    }

    private static func text(_ lines: [Line], language: String) -> String {
        lines.map(\.text).joined(separator: SpeechEngine.joinsWithoutSpaces(language) ? "" : " ")
    }

    /// A line longer than a subtitle should be, cut at commas, else spaces,
    /// into parts of about `seconds` each, the time shared out by length.
    /// Nemotron's sentences can run half a minute where speech has no full
    /// stops.
    private static func shortened(_ line: Line, seconds: Double = 10) -> [Line] {
        let duration = line.end - line.start
        guard duration > seconds * 1.4 else { return [line] }
        let parts = Int((duration / seconds).rounded(.up))
        let target = Double(line.text.count) / Double(parts)
        let commas = ",，、;；:："
        var pieces: [String] = [], current = "", lastBreak: String.Index?
        for character in line.text {
            current.append(character)
            if commas.contains(character) || character == " " { lastBreak = current.endIndex }
            if Double(current.count) >= target, pieces.count < parts - 1 {
                let cut = lastBreak ?? current.endIndex
                pieces.append(String(current[..<cut]).trimmingCharacters(in: .whitespaces))
                current = String(current[cut...])
                lastBreak = nil
            }
        }
        pieces.append(current.trimmingCharacters(in: .whitespaces))
        pieces = pieces.filter { !$0.isEmpty }
        let total = Double(pieces.reduce(0) { $0 + $1.count })
        var cursor = line.start
        return pieces.map { piece in
            let length = duration * Double(piece.count) / max(total, 1)
            defer { cursor += length }
            return Line(start: cursor, end: cursor + length, text: piece)
        }
    }

    /// In WhisperKit's shape, so saving, subtitles and playback treat it as
    /// they treat Whisper's.
    private static func result(_ lines: [Line], language: String, shortening: Bool = true) -> TranscriptionResult {
        let lines = shortening ? lines.flatMap { shortened($0) } : lines
        let segments = lines.enumerated().map { index, line in
            TranscriptionSegment(id: index, start: Float(line.start), end: Float(line.end), text: line.text)
        }
        let code = language == "auto" ? "" : String(language.split(separator: "-").first ?? "")
        return TranscriptionResult(text: text(lines, language: language), segments: segments,
                                   language: code, timings: TranscriptionTimings())
    }
}

/// Cuts audio at pauses.
enum PauseChunker {
    private static let frame = 400            // 25 ms at 16 kHz
    private static let quietFrames = 8         // 200 ms

    /// Pieces of about `target` seconds, never over `maximum`: each cut at
    /// the quietest 200 ms between the two.
    static func chunks(_ samples: [Float], sampleRate: Int, target: Double, maximum: Double) -> [Range<Int>] {
        let energy = frameEnergy(samples)
        var pieces: [Range<Int>] = []
        var start = 0
        let longest = Int(maximum * Double(sampleRate))
        let shortest = Int(target * Double(sampleRate))
        while start < samples.count {
            if samples.count - start <= longest {
                pieces.append(start ..< samples.count)
                break
            }
            let first = (start + shortest) / frame, last = (start + longest) / frame - quietFrames
            var best = first, bestEnergy = Float.greatestFiniteMagnitude
            if last > first {
                for f in first ..< last {
                    let window = energy[f ..< min(f + quietFrames, energy.count)].reduce(0, +)
                    if window < bestEnergy { bestEnergy = window; best = f }
                }
            }
            let cut = min(samples.count, (best + quietFrames / 2) * frame)
            pieces.append(start ..< cut)
            start = cut
        }
        return pieces
    }

    /// Whether a stretch of microphone audio is below speech, about −40 dBFS
    /// — a pause to restart at.
    static func isQuiet(_ samples: [Float]) -> Bool {
        !samples.isEmpty && rms(samples[...]) < 0.01
    }

    /// Whether nothing at all is said: Qwen can make words up for silence.
    static func isSilent(_ samples: ArraySlice<Float>) -> Bool {
        (frameEnergy(Array(samples)).max() ?? 0) < 0.001
    }

    private static func frameEnergy(_ samples: [Float]) -> [Float] {
        stride(from: 0, to: samples.count, by: frame).map { start in
            rms(samples[start ..< min(start + frame, samples.count)])
        }
    }

    private static func rms(_ slice: ArraySlice<Float>) -> Float {
        guard !slice.isEmpty else { return 0 }
        return (slice.reduce(0) { $0 + $1 * $1 } / Float(slice.count)).squareRoot()
    }
}

/// One big job at a time gets the memory.
///
/// Music and pictures need every gigabyte they can get — they check what's
/// free before starting (GenerationSupport) — so as they start, the
/// transcription models let go: the MLX engines here, and Whisper in the
/// Transcribe tab, which loads it again when next shown.
enum ModelMemory {
    static let releaseTranscription = Notification.Name("ModelMemory.releaseTranscription")

    @MainActor static func makeRoomForGeneration() {
        Task { await SpeechRunner.shared.unload() }
        NotificationCenter.default.post(name: releaseTranscription, object: nil)
    }
}

/// What Live has heard so far: the sentences that are finished, and the
/// one still being said.
struct LiveText: Sendable {
    var done: [String] = []
    var pending = ""
    var language = "auto"

    var joined: String {
        let parts = (done + [pending]).filter { !$0.isEmpty }
        // Listening for any language, the text says which it is.
        let written = language == "auto" ? parts.last.flatMap(TranscriptTranslator.detect) ?? language : language
        return parts.joined(separator: SpeechEngine.joinsWithoutSpaces(written) ? "" : " ")
    }
}
