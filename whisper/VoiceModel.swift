import Accelerate
import AVFoundation
import Foundation
import NaturalLanguage

/// What the Live tab's Speak mode speaks with: Alibaba's Qwen3-TTS 0.6B
/// Base, which continues in the voice of a short recording, run on the GPU
/// by SpeechModels/Qwen3TTS.swift.
enum VoiceModel {
    static let displayName = "Qwen3-TTS 0.6B"

    /// Published on this repository's `speech-v1` release:
    /// mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit, its tensors aligned for
    /// MappedWeights and its `speech_tokenizer` folder named "codec" here.
    static let files: [WeightFile] = [
        ("config.json", 5_522), ("model.safetensors", 1_304_460_608),
        ("codec_config.json", 2_336), ("codec.safetensors", 682_293_124),
        ("tokenizer_config.json", 7_344), ("vocab.json", 2_776_833), ("merges.txt", 1_671_839),
        ("LICENSE.txt", 10_708),
    ].map { name, bytes in
        WeightFile(path: name, bytes: bytes, release: "speech-v1",
                   source: URL(string: "\(WeightFile.releaseRoot)/speech-v1/qwen3tts_\(name)"))
    }

    static var directory: URL { SpeechEngine.root.appendingPathComponent("qwen3-tts-0.6b", isDirectory: true) }
    static var isDownloaded: Bool { files.allSatisfy { $0.isPresent(in: directory) } }
    static var sizeLabel: String { String(format: "%.1f GB", Double(files.reduce(0) { $0 + $1.bytes }) / 1e9) }

    // MARK: - Languages

    /// The languages it speaks: the model's names, and iOS's codes.
    static let languages: [(name: String, code: String)] = [
        ("chinese", "zh"), ("english", "en"), ("french", "fr"), ("german", "de"), ("italian", "it"),
        ("japanese", "ja"), ("korean", "ko"), ("portuguese", "pt"), ("russian", "ru"), ("spanish", "es"),
    ]

    /// The language `text` is in, if it's one of them.
    static func detect(_ text: String, confidence: Double = 0) -> String? {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)
        guard let (language, probability) = recognizer.languageHypotheses(withMaximum: 1).first,
              probability >= confidence else { return nil }
        let code = language.rawValue.split(separator: "-")[0]
        return languages.first { $0.code == code }?.name
    }

    // MARK: - Pieces

    /// About how long `text` takes to say, in seconds: characters of Chinese,
    /// Japanese and Korean are syllables, other letters a third of one.
    static func seconds(_ text: String) -> Double {
        text.unicodeScalars.reduce(0) { $0 + ($1.value >= 0x2E80 ? 0.22 : 0.07) }
    }

    /// `text` in pieces of a sentence or more, up to about 12 seconds each:
    /// the model keeps a voice steadiest over short stretches.
    ///
    /// - Parameter usual: the language of what `text` is part of, for when it's too short to tell.
    static func pieces(of text: String, language: String?, usual: String? = nil) -> [(text: String, language: String?)] {
        let whole = language ?? usual ?? detect(text)
        var pieces: [String] = []
        for paragraph in text.components(separatedBy: .newlines) {
            var current = ""
            for sentence in sentences(paragraph) {
                if !current.isEmpty, seconds(current) + seconds(sentence) > 12 {
                    pieces.append(current)
                    current = ""
                }
                current += sentence
            }
            pieces.append(current)
        }
        return pieces.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { $0.contains { $0.isLetter || $0.isNumber } }
            .map { ($0, language ?? detect($0, confidence: 0.9) ?? whole) }
    }

    /// Sentences, spaces kept; one far too long is cut at commas or spaces.
    private static func sentences(_ paragraph: String) -> [String] {
        let tokenizer = NLTokenizer(unit: .sentence)
        tokenizer.string = paragraph
        return tokenizer.tokens(for: paragraph.startIndex ..< paragraph.endIndex).flatMap { range -> [String] in
            var parts: [String] = [], current = ""
            for character in paragraph[range] {
                current.append(character)
                let length = seconds(current)
                if (length > 8 && ",，、;；:：".contains(character)) || (length > 14 && character == " ") || length > 18 {
                    parts.append(current)
                    current = ""
                }
            }
            return current.isEmpty ? parts : parts + [current]
        }
    }
}

/// How a recording is read. The model copies the way of speaking along with
/// the voice, and takes no instructions, so each tone is its own recording.
enum VoiceTone: String, CaseIterable, Identifiable, Sendable {
    case usual, happy, serious, angry, gentle
    var id: String { rawValue }

    var name: String { rawValue.capitalized }
    /// What to do while reading the sentence.
    var direction: String {
        switch self {
        case .usual: "Read this aloud in your normal voice, somewhere quiet."
        case .happy: "Read this aloud as if you had wonderful news: smile, and let your voice go up."
        case .serious: "Read this aloud as if it were important: slowly, firmly and evenly."
        case .angry: "Read this aloud as if you'd had enough: hard and sharp, but without shouting."
        case .gentle: "Read this aloud as if to someone falling asleep: softly and slowly, but not in a whisper."
        }
    }
}

/// The user's voice: a recording of them reading a sentence shown on
/// screen, and that sentence — the model needs the words with the sound.
///
/// Kept in the app's own folder, out of the Files app and out of backups.
struct VoiceSample: Equatable, Sendable {
    let tone: VoiceTone
    let transcript: String
    /// Tells one recording from the next.
    let recorded: Date

    private static let folder = URL.applicationSupportDirectory.appendingPathComponent("Voice", isDirectory: true)
    /// "sample" is from before there were tones.
    private static func file(_ tone: VoiceTone, _ type: String) -> URL {
        folder.appendingPathComponent("\(tone == .usual ? "sample" : tone.rawValue).\(type)")
    }
    var audioURL: URL { Self.file(tone, "wav") }

    static func load(_ tone: VoiceTone) -> VoiceSample? {
        guard let text = try? String(contentsOf: file(tone, "txt"), encoding: .utf8),
              let date = (try? FileManager.default.attributesOfItem(atPath: file(tone, "wav").path))?[.modificationDate] as? Date
        else { return nil }
        return VoiceSample(tone: tone, transcript: text, recorded: date)
    }

    static func save(_ samples: [Float], transcript: String, tone: VoiceTone) throws -> VoiceSample? {
        var folder = Self.folder
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
        try SpokenAudio.wav(samples).write(to: file(tone, "wav"), options: .atomic)
        try transcript.write(to: file(tone, "txt"), atomically: true, encoding: .utf8)
        return load(tone)
    }

    static func delete(_ tone: VoiceTone) {
        for type in ["wav", "txt"] { try? FileManager.default.removeItem(at: file(tone, type)) }
    }

    /// 24 kHz mono, as saved.
    func audio() throws -> [Float] { try SpokenAudio.samples(of: audioURL) }

    // MARK: - What to read

    /// What the user reads out, by iOS's language codes: it says whose voice
    /// it is and what for, so the recording is also their agreement.
    static let scripts: [(code: String, text: String)] = [
        ("en", "This is my own voice. I'm recording it so this app can read aloud what I type. The morning was quiet, the coffee was warm, and a light rain was falling outside."),
        ("zh-Hans", "这是我自己的声音，我录下它，是为了让这个应用朗读我输入的文字。清晨很安静，咖啡还是热的，窗外下着小雨。"),
        ("zh-Hant", "這是我自己的聲音，我錄下它，是為了讓這個應用程式朗讀我輸入的文字。清晨很安靜，咖啡還是熱的，窗外下著小雨。"),
        ("ja", "これは私自身の声です。入力した文章をこのアプリに読み上げてもらうために録音しています。朝は静かで、コーヒーは温かく、外では小雨が降っていました。"),
        ("ko", "이것은 제 목소리입니다. 제가 입력한 글을 이 앱이 소리 내어 읽을 수 있도록 녹음하고 있습니다. 아침은 조용했고, 커피는 따뜻했으며, 밖에는 가랑비가 내리고 있었습니다."),
        ("de", "Das ist meine eigene Stimme. Ich nehme sie auf, damit diese App vorlesen kann, was ich schreibe. Der Morgen war ruhig, der Kaffee war warm, und draußen fiel leichter Regen."),
        ("fr", "Ceci est ma propre voix. Je l'enregistre pour que cette application puisse lire à voix haute ce que j'écris. Le matin était calme, le café était chaud et une pluie légère tombait dehors."),
        ("es", "Esta es mi propia voz. La grabo para que esta aplicación pueda leer en voz alta lo que escribo. La mañana estaba tranquila, el café estaba caliente y afuera caía una lluvia ligera."),
        ("it", "Questa è la mia voce. La registro perché questa app possa leggere ad alta voce ciò che scrivo. La mattina era tranquilla, il caffè era caldo e fuori cadeva una pioggia leggera."),
        ("pt", "Esta é a minha própria voz. Estou gravando para que este aplicativo possa ler em voz alta o que eu escrevo. A manhã estava calma, o café estava quente e caía uma chuva leve lá fora."),
        ("ru", "Это мой собственный голос. Я записываю его, чтобы это приложение могло читать вслух то, что я пишу. Утро было тихим, кофе был тёплым, а на улице шёл лёгкий дождь."),
    ]

    /// The script in the first of the user's languages that has one.
    static var preferredScript: String {
        for language in Locale.preferredLanguages {
            if let match = scripts.first(where: { language.hasPrefix($0.code) }) { return match.code }
            if language.hasPrefix("zh") { return language.contains("TW") || language.contains("HK") ? "zh-Hant" : "zh-Hans" }
        }
        return "en"
    }
}

/// 24 kHz mono speech, to and from files.
enum SpokenAudio {
    static let rate = 24_000

    /// A 16-bit WAV file.
    /// - Parameter comment: goes in the file's own information, where other
    ///   apps can read it.
    static func wav(_ samples: [Float], comment: String? = nil) -> Data {
        func little<T: FixedWidthInteger>(_ value: T) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }
        func chunk(_ id: String, _ body: Data) -> Data {
            Data(id.utf8) + little(UInt32(body.count)) + body + (body.count % 2 == 0 ? Data() : Data([0]))
        }
        var body = Data("WAVE".utf8)
        body += chunk("fmt ", little(UInt16(1)) + little(UInt16(1)) + little(UInt32(rate)) + little(UInt32(rate * 2))
                      + little(UInt16(2)) + little(UInt16(16)))
        if let comment { body += chunk("LIST", Data("INFO".utf8) + chunk("ICMT", Data(comment.utf8) + Data([0]))) }
        body += chunk("data", sixteenBit(samples))
        return chunk("RIFF", body)
    }

    static func sixteenBit(_ samples: [Float]) -> Data {
        samples.map { Int16(max(-1, min(1, $0)) * 32_767).littleEndian }.withUnsafeBytes { Data($0) }
    }

    static func samples(of url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        guard file.length > 0, let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                                             frameCapacity: AVAudioFrameCount(file.length)) else { return [] }
        try file.read(into: buffer)
        return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    }

    /// Without the silence before and after the words, but for a moment of it.
    /// Empty if nothing was said.
    static func withoutSilence(_ samples: [Float]) -> ArraySlice<Float> {
        let frame = rate / 50
        let levels = stride(from: 0, to: samples.count, by: frame).map { start in
            let part = samples[start ..< min(start + frame, samples.count)]
            return (part.reduce(0) { $0 + $1 * $1 } / Float(part.count)).squareRoot()
        }
        // Speech is well above the room it's in, however softly it's said.
        let loudest = levels.max() ?? 0
        guard loudest > 0.002,
              let first = levels.firstIndex(where: { $0 > loudest / 10 }),
              let last = levels.lastIndex(where: { $0 > loudest / 10 }) else { return [] }
        return samples[max(0, first * frame - rate / 10) ..< min(samples.count, (last + 1) * frame + rate / 5)]
    }

    /// `withoutSilence`, and with a soft recording made louder: the voice made
    /// from it is as loud as it is.
    static func trimmed(_ samples: [Float]) -> [Float] {
        let words = withoutSilence(samples)
        let peak = words.reduce(0) { max($0, abs($1)) }
        let gain = peak < 0.5 && peak > 0 ? min(20, 0.5 / peak) : 1
        return words.map { $0 * gain }
    }

    /// The same speech in less time and at the same pitch (WSOLA): windows of
    /// it are laid closer together, each moved a little to where its waves
    /// line up with those before.
    static func faster(_ samples: [Float], by speed: Double) -> [Float] {
        let hop = rate / 80, window = hop * 2, reach = rate / 100
        guard speed > 1.01, samples.count > window * 2 + reach else { return samples }
        let fade = (0 ..< hop).map { Float(0.5 - 0.5 * cos(Double.pi * (Double($0) + 0.5) / Double(hop))) }
        let length = Int(Double(samples.count) / speed)
        var out = Array(samples[0 ..< hop])
        out.reserveCapacity(length + window)
        // Where the sound just written would carry on.
        var onward = hop
        samples.withUnsafeBufferPointer { sound in
            while out.count + hop <= length {
                let aim = Int(Double(out.count) * speed)
                let last = sound.count - window
                guard onward <= last else { break }
                var best = min(aim, last), most = -Float.infinity
                for start in stride(from: max(0, aim - reach), through: min(last, aim + reach), by: 1) {
                    var match: Float = 0, energy: Float = 0
                    vDSP_dotpr(sound.baseAddress! + start, 1, sound.baseAddress! + onward, 1, &match, vDSP_Length(hop))
                    vDSP_svesq(sound.baseAddress! + start, 1, &energy, vDSP_Length(hop))
                    let likeness = match / (energy + 1e-6).squareRoot()
                    if likeness > most { (best, most) = (start, likeness) }
                }
                for index in 0 ..< hop {
                    out.append(sound[onward + index] * (1 - fade[index]) + sound[best + index] * fade[index])
                }
                onward = best + hop
            }
        }
        return out
    }
}
