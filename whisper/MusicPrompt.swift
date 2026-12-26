import Foundation

/// The parts of a good music description, from the makers' own prompting
/// guides (ACE-Step 1.5's Tutorial and ACE Music V1 Flash's PROMPTING.md):
/// what each is for, words to pick from, and how to tell that a
/// description already has it.
///
/// Everything stays plain words in the prompt box. Tapping a word writes it
/// there, and typing it ticks the part just the same.
enum MusicPart: String, CaseIterable, Identifiable {
    case style, voice, instruments, mood, sound, build, tempo, length

    var id: String { rawValue }

    var name: String {
        switch self {
        case .style:       return "Style"
        case .voice:       return "Voice"
        case .instruments: return "Instruments"
        case .mood:        return "Mood"
        case .sound:       return "Sound"
        case .build:       return "Build"
        case .tempo:       return "Tempo"
        case .length:      return "Length"
        }
    }

    var advice: String {
        switch self {
        case .style:       return "Matters most. Be exact: “synthwave” says more than “electronic”. An era helps too."
        case .voice:       return "Who sings, and how. The words to sing go under Lyrics."
        case .instruments: return "Two to four that carry the song."
        case .mood:        return "One or two that go together."
        case .sound:       return "How the recording itself sounds."
        case .build:       return "How the song changes from start to end."
        case .tempo:       return "Leave it out and the model picks one that suits the style."
        case .length:      return "30 seconds unless you say. Songs with lyrics need more."
        }
    }

    var words: [String] {
        switch self {
        case .style:
            return ["pop", "rock", "lo-fi hip hop", "R&B", "jazz", "acoustic folk", "synthwave", "house", "trap",
                    "orchestral", "ambient", "bossa nova", "country", "metal", "80s synth-pop", "90s grunge"]
        case .voice:
            return ["female vocal", "male vocal", "breathy vocal", "powerful vocal", "raspy vocal", "falsetto",
                    "rap", "choir", "vocal harmonies", "instrumental"]
        case .instruments:
            return ["piano", "acoustic guitar", "electric guitar", "bass guitar", "drums", "808 bass", "synth pads",
                    "strings", "violin", "saxophone", "brass", "flute", "erhu", "guzheng"]
        case .mood:
            return ["uplifting", "melancholic", "energetic", "dreamy", "nostalgic", "romantic", "dark", "calm",
                    "intimate", "euphoric"]
        case .sound:
            return ["warm", "bright", "airy", "punchy", "lush", "raw", "polished studio mix", "live recording",
                    "bedroom recording", "vinyl crackle"]
        case .build:
            return ["soft intro", "builds gradually", "catchy chorus", "dramatic bridge", "big final chorus",
                    "steady groove", "fade-out ending"]
        case .tempo:
            return ["slow tempo", "mid-tempo", "fast tempo", "70 BPM", "100 BPM", "128 BPM"]
        case .length:
            return ["30 seconds", "1 minute", "1 minute 30 seconds", "2 minutes", "3 minutes", "4 minutes"]
        }
    }

    /// A song has one tempo and one length: a new one takes the old one's
    /// place.
    var takesOne: Bool { self == .tempo || self == .length }

    /// Whether `description` says anything about this part.
    func isCovered(by description: String, settings: PromptMetadata) -> Bool {
        if self == .length { return settings.seconds != nil }
        if self == .tempo, settings.bpm != nil { return true }
        return MusicPrompt.has(anyOf: words + otherWords, in: description, key: rawValue)
    }

    /// Words that count besides the ones offered. "guitar" finds
    /// "guitars" too.
    private var otherWords: [String] {
        switch self {
        case .style:
            return ["hip hop", "hip-hop", "lofi", "lo-fi", "folk", "electronic", "edm", "techno", "trance", "dubstep",
                    "drum and bass", "classical", "cinematic", "soundtrack", "score", "underscore", "ballad", "blues",
                    "soul", "funk", "disco", "punk", "grunge", "indie", "reggae", "latin", "salsa", "gospel", "opera",
                    "waltz", "k-pop", "j-pop", "c-pop", "mandopop", "cantopop", "city pop", "retrowave", "chiptune",
                    "phonk", "lullaby", "anthem", "march", "new age", "world music", "afrobeat", "drill", "garage",
                    "流行", "摇滚", "搖滾", "爵士", "民谣", "民謠", "电子", "電子", "古典", "嘻哈", "说唱", "說唱",
                    "中国风", "中國風", "古风", "古風", "抒情", "金属", "金屬", "蓝调", "藍調", "乡村", "鄉村", "交响", "交響"]
        case .voice:
            return ["vocal", "voice", "singer", "sung", "singing", "rapper", "rapping", "soprano", "tenor", "baritone",
                    "duet", "whisper", "belt", "no vocals", "女声", "女聲", "男声", "男聲", "女歌手", "男歌手", "人声",
                    "人聲", "合唱", "对唱", "對唱", "纯音乐", "純音樂", "伴奏"]
        case .instruments:
            return ["guitar", "bass", "drum", "percussion", "percussive", "synth", "keys", "keyboard", "organ", "rhodes", "cello",
                    "string", "orchestra", "horn", "trumpet", "trombone", "sax", "clarinet", "oboe", "harp", "ukulele",
                    "banjo", "mandolin", "fiddle", "harmonica", "accordion", "bell", "marimba", "vibraphone", "sitar",
                    "tabla", "pipa", "koto", "oud", "808", "钢琴", "鋼琴", "吉他", "贝斯", "貝斯", "鼓", "弦乐", "弦樂",
                    "提琴", "合成器", "萨克斯", "薩克斯", "笛", "二胡", "古筝", "古箏", "琵琶"]
        case .mood:
            return ["happy", "sad", "joyful", "cheerful", "upbeat", "gentle", "peaceful", "relax", "mellow", "chill",
                    "tense", "epic", "hopeful", "moody", "mysterious", "playful", "tender", "angry", "aggressive",
                    "bittersweet", "lonely", "triumphant", "confident", "heartfelt", "emotional", "soothing", "haunting",
                    "快乐", "快樂", "欢快", "歡快", "悲伤", "悲傷", "忧伤", "憂傷", "伤感", "傷感", "温柔", "溫柔", "浪漫",
                    "平静", "平靜", "治愈", "治癒", "激昂", "孤独", "孤獨", "怀旧", "懷舊", "梦幻", "夢幻", "感人"]
        case .sound:
            return ["crisp", "muddy", "polished", "clean", "lo-fi", "lofi", "high-fidelity", "hi-fi", "live", "studio",
                    "spacious", "wide", "reverb", "distort", "gritty", "saturated", "analog", "tape", "vinyl", "bedroom",
                    "smooth", "rich", "温暖", "溫暖", "明亮", "清脆", "混响", "混響", "现场", "現場", "录音室", "錄音室"]
        case .build:
            return ["build", "intro", "chorus", "bridge", "outro", "drop", "climax", "crescendo", "fade", "fading", "ending",
                    "gradual", "evolving", "loop", "then", "groove", "starts", "ends", "前奏", "副歌", "高潮", "渐强",
                    "漸強", "尾奏", "逐渐", "逐漸"]
        case .tempo:
            return ["slow", "fast", "tempo", "mid-tempo", "uptempo", "up-tempo", "downtempo", "laid-back", "driving",
                    "groovy", "慢", "快节奏", "快節奏", "中速"]
        case .length:
            return []
        }
    }
}

/// Writes words into the prompt box and takes them out, and reads a prompt
/// for what the makers' guides warn about.
enum MusicPrompt {
    /// Whole prompts to start from: each has every part.
    static let examples: [(name: String, prompt: String)] = [
        ("Lo-fi", "Lo-fi hip hop instrumental, nostalgic and calm, with mellow electric piano, soft bass and dusty drums, warm with vinyl crackle, steady groove, slow tempo, 1 minute 30 seconds"),
        ("Pop song", "Modern pop with a bright female vocal, uplifting, with synth pads, bass guitar and punchy drums, polished studio mix, soft intro and a catchy chorus, mid-tempo, 2 minutes"),
        ("Piano ballad", "Piano ballad with a breathy female vocal, melancholic and intimate, with piano and strings, warm live recording, builds gradually to a big final chorus, slow tempo, 2 minutes"),
        ("Cinematic", "Cinematic orchestral instrumental, dark then triumphant, with strings, brass and big drums, lush and spacious, soft intro that builds to a powerful ending, slow tempo, 1 minute 30 seconds"),
        ("Acoustic", "Acoustic folk instrumental, tender and hopeful, with fingerpicked acoustic guitar, violin and soft percussion, warm and raw, builds gradually, mid-tempo, 1 minute 30 seconds"),
        ("Rock", "Energetic rock anthem with a powerful male vocal, driving electric guitars, bass guitar and big drums, raw and punchy, big final chorus, fast tempo, 2 minutes"),
        ("Jazz", "Smooth jazz trio instrumental, romantic and relaxed, with piano, upright bass and brushed drums, warm live recording, soft intro and a piano solo in the middle, slow tempo, 2 minutes"),
        ("Dance", "Festival house instrumental, euphoric, with bright synth leads, pulsing bass and punchy drums, polished studio mix, builds to a big drop, 128 BPM, 2 minutes"),
    ]

    // MARK: - Words

    /// `word` as a pattern: as a word of its own, or anywhere for scripts
    /// that don't put spaces between words. Unless `whole`, common endings
    /// count too: "drums" and "distorted", but "synthwave" and "synth-pop"
    /// are styles, not a synth.
    private static func pattern(_ word: String, whole: Bool) -> String {
        let escaped = NSRegularExpression.escapedPattern(for: word)
        guard word.unicodeScalars.allSatisfy(\.isASCII) else { return escaped }
        return #"(?<![A-Za-z0-9-])"# + escaped + (whole ? "" : "(?:s|es|d|ed|ing|ion|y|ly|al)?") + #"(?![A-Za-z0-9]|-pop)"#
    }

    private static var partPatterns: [String: NSRegularExpression] = [:]

    static func has(anyOf words: [String], in text: String, key: String) -> Bool {
        let regex: NSRegularExpression
        if let hit = partPatterns[key] { regex = hit } else {
            let all = words.map { pattern($0, whole: false) }.joined(separator: "|")
            guard let made = try? NSRegularExpression(pattern: all, options: .caseInsensitive) else { return false }
            partPatterns[key] = made
            regex = made
        }
        return regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    static func contains(_ word: String, in text: String) -> Bool {
        range(of: word, in: text) != nil
    }

    private static func range(of word: String, in text: String) -> Range<String.Index>? {
        PromptRegex.cached(pattern(word, whole: true), .caseInsensitive)?
            .firstMatch(in: text, range: NSRange(text.startIndex..., in: text))
            .flatMap { Range($0.range, in: text) }
    }

    /// Whether `word`, one of `part`'s, is what the description says.
    static func isChosen(_ word: String, of part: MusicPart, in description: String) -> Bool {
        if part == .length {
            guard let stated = PromptMetadata.duration(in: description) else { return false }
            return stated == PromptMetadata.duration(in: word)
        }
        return contains(word, in: description)
    }

    /// `prompt` with `word` added to its description, or taken out if it is
    /// there. Lyrics in the same box stay as they are.
    static func toggling(_ word: String, of part: MusicPart, in prompt: String, request: MusicRequest) -> String {
        let chosen = isChosen(word, of: part, in: request.description)
        return editingDescription(of: prompt, request: request) { description in
            var text = description
            if part.takesOne {
                text = PromptMetadata.removing(part == .length ? .length : .tempo, from: text)
                if part == .tempo { for other in part.words { text = removing(other, from: text) } }
            } else if chosen {
                text = removing(word, from: text)
            }
            return chosen ? text : adding(word, to: text)
        }
    }

    /// `prompt` made `seconds` long.
    static func settingLength(_ seconds: Int, in prompt: String, request: MusicRequest) -> String {
        editingDescription(of: prompt, request: request) {
            adding(lengthInWords(seconds), to: PromptMetadata.removing(.length, from: $0))
        }
    }

    static func lengthInWords(_ seconds: Int) -> String {
        let minutes = seconds / 60, rest = seconds % 60
        var parts: [String] = []
        if minutes > 0 { parts.append("\(minutes) minute\(minutes == 1 ? "" : "s")") }
        if rest > 0 || minutes == 0 { parts.append("\(rest) seconds") }
        return parts.joined(separator: " ")
    }

    private static func adding(_ word: String, to text: String) -> String {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = text.last else { return word.prefix(1).uppercased() + word.dropFirst() }
        if ",，;；:：".contains(last) { return "\(text) \(word)" }
        // After a full stop it is still the same list of what to hear.
        return ".。".contains(last) ? "\(text.dropLast()), \(word)" : "\(text), \(word)"
    }

    private static func removing(_ word: String, from text: String) -> String {
        guard let found = range(of: word, in: text) else { return text }
        var text = text
        text.removeSubrange(found)
        return MusicRequest.tidy(text)
    }

    /// Changes only the description's part of the box: all of it, or, with
    /// lyrics below, what is above the first blank line or heading.
    private static func editingDescription(of prompt: String, request: MusicRequest,
                                           _ change: (String) -> String) -> String {
        guard request.lyricLinesFromPrompt > 0 else { return change(prompt) }
        guard !request.description.isEmpty else { return change("") + "\n\n" + prompt }
        let lines = prompt.components(separatedBy: .newlines)
        let start = lines.firstIndex { !$0.trimmingCharacters(in: .whitespaces).isEmpty } ?? 0
        let end = lines[start...].firstIndex {
            $0.trimmingCharacters(in: .whitespaces).isEmpty || MusicRequest.isHeading($0)
                || $0.range(of: #"^\s*(?i:lyrics?|歌词|歌詞)\s*[:：]"#, options: .regularExpression) != nil
        } ?? lines.count
        guard end > start else { return change("") + "\n\n" + prompt }
        let above = change(lines[start ..< end].joined(separator: "\n"))
        return ([above] + lines[end...]).joined(separator: "\n")
    }

    // MARK: - Tips

    /// Something in the prompt the guides say costs quality. Advice only:
    /// nothing is held back for it.
    struct Tip: Equatable, Identifiable {
        var text: String
        /// A length, in seconds, that a tap can set.
        var length: Int?
        var id: String { text }
    }

    /// The most useful tips first; at most two, so they get read.
    static func tips(description: String, lyrics: String, settings: PromptMetadata, seconds: Int,
                     isFlash: Bool) -> [Tip] {
        var tips: [Tip] = []
        func says(_ words: [String]) -> Bool { words.contains { contains($0, in: description) } }
        let hasLyrics = !lyrics.isEmpty
        let instrumental = says(["instrumental", "no vocals", "no vocal", "without vocals", "纯音乐", "純音樂"])
        let voiced = !instrumental && MusicPart.voice.isCovered(by: description, settings: settings)

        // Voice and lyrics, one without the other.
        if hasLyrics && instrumental {
            tips.append(Tip(text: "The description says instrumental, but there are lyrics to sing. Keep one of the two."))
        } else if voiced && !hasLyrics {
            tips.append(Tip(text: "You named a voice, but there are no lyrics, so this will be an instrumental. Add words under Lyrics to hear it sung."))
        }

        // More words than the length has room for.
        let lines = lyrics.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !MusicRequest.isHeading($0) }
        if hasLyrics {
            let total = lines.map(syllables).reduce(0, +)
            let quick = says(["rap", "rapper", "hip hop", "hip-hop", "trap", "drill", "说唱", "說唱"])
            if Double(total) / Double(max(seconds, 1)) > (quick ? 7 : 4) {
                let wanted = Int((Double(total) / (quick ? 4.5 : 2.5) / 30).rounded(.up)) * 30
                let length = min(wanted, PromptMetadata.secondsRange.upperBound)
                if length > seconds {
                    tips.append(Tip(text: "These lyrics are long for \(lengthInWords(seconds)), so they would be rushed or cut off.", length: length))
                }
            }
        }

        // Words that pull against each other.
        let changes = says(["then", "into", "build", "builds", "building", "gradually", "becomes", "transition", "from"])
        let slow = ["slow", "slow tempo", "slow-paced", "ballad"], fast = ["fast", "fast tempo", "fast-paced", "uptempo", "up-tempo"]
        if let bpm = settings.bpm, bpm >= 130, let word = slow.first(where: { contains($0, in: description) }) {
            tips.append(Tip(text: "“\(word)” and \(bpm) BPM pull against each other. Slow songs are about 60 to 80 BPM."))
        } else if let bpm = settings.bpm, bpm <= 80, let word = fast.first(where: { contains($0, in: description) }) {
            tips.append(Tip(text: "“\(word)” and \(bpm) BPM pull against each other. Fast songs are about 130 to 180 BPM."))
        } else if !changes {
            let opposites: [([String], [String])] = [
                (["slow", "slow tempo"], fast + ["high-energy", "high energy"]),
                (["calm", "peaceful", "relaxing", "soothing"], ["aggressive", "energetic", "explosive", "angry"]),
                (["sad", "melancholic"], ["happy", "cheerful", "euphoric", "joyful"]),
                (["raw", "lo-fi", "bedroom recording"], ["polished studio mix", "high-fidelity"]),
            ]
            for (one, other) in opposites {
                if let a = one.first(where: { contains($0, in: description) }),
                   let b = other.first(where: { contains($0, in: description) }) {
                    tips.append(Tip(text: "“\(a)” and “\(b)” pull against each other. Keep one, or put them in order: “\(a) at first, then \(b)”."))
                    break
                }
            }
        }

        // Lines nobody could sing in one breath.
        if let long = lines.first(where: { syllables($0) > 18 }) {
            let start = long.count > 24 ? long.prefix(24).trimmingCharacters(in: .whitespaces) + "…" : long
            tips.append(Tip(text: "“\(start)” is a long line to sing. Split it in two; 6 to 10 syllables a line works best."))
        }

        // ACE-Step may sing a tag with a lot in it. Flash was trained on
        // tags with several notes.
        if !isFlash, lyrics.range(of: #"\[[^\]\n]*(?:-[^\]\n]*[-,]|,)[^\]\n]*\]"#, options: .regularExpression) != nil {
            tips.append(Tip(text: "Keep one short note in a [tag], such as [Chorus - powerful]. More than that may be sung out loud."))
        }

        if hasLyrics && !instrumental && !voiced && !description.isEmpty {
            tips.append(Tip(text: "Say who sings, such as “soft female vocal”; otherwise the model chooses."))
        }
        return Array(tips.prefix(2))
    }

    /// About how many syllables a line has: groups of vowels, or one for
    /// each Chinese, Japanese or Korean character.
    static func syllables(_ line: String) -> Int {
        var count = 0, inVowels = false
        for scalar in line.lowercased().decomposedStringWithCanonicalMapping.unicodeScalars {
            switch scalar.value {
            case 0x3040 ... 0x30FF, 0x3400 ... 0x9FFF, 0xAC00 ... 0xD7AF:
                count += 1; inVowels = false
            case 0x1100 ... 0x1112:                       // a Hangul syllable's first letter
                count += 1; inVowels = false
            case 0x0300 ... 0x036F, 0x1113 ... 0x11FF:    // accents, the rest of a Hangul syllable
                break
            default:
                let vowel = "aeiouyаеиоуыэюяіїєαεηιουω".unicodeScalars.contains(scalar)
                if vowel && !inVowels { count += 1 }
                inVowels = vowel
            }
        }
        return count
    }
}
