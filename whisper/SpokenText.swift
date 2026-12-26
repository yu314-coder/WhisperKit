import Foundation
import UniformTypeIdentifiers

/// The words of a subtitle or text file, for Speak in my voice to say.
///
/// Subtitles lose what isn't said: numbers, times, styling, speaker names in
/// `<v>` tags, and descriptions of sounds. Their lines are joined back into
/// sentences, since a subtitle breaks one wherever the screen is full.
enum SpokenText {
    struct Words: Equatable, Sendable {
        var text: String
        /// When each line of `text` is said, in seconds; empty for plain text.
        var starts: [Double] = []
    }

    /// The lines `starts` goes with.
    static func lines(_ text: String) -> [String] {
        text.components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    /// iOS has no type of its own for .srt, so Info.plist declares one; other
    /// apps may have declared theirs, and then a file can be of that type.
    static let types: [UTType] = [.plainText] + ["srt", "vtt"].flatMap { type in
        UTType.types(tag: type, tagClass: .filenameExtension, conformingTo: nil) + [UTType(filenameExtension: type)].compactMap { $0 }
    }

    enum Failure: LocalizedError {
        case tooBig, unreadable, empty
        var errorDescription: String? {
            switch self {
            case .tooBig: "That file is too big to be subtitles or plain text."
            case .unreadable: "That file isn't text this app can read. SRT, VTT and TXT files work."
            case .empty: "There are no words to say in that file."
            }
        }
    }

    static func read(_ url: URL) throws -> Words {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        if let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size > 4_000_000 { throw Failure.tooBig }
        guard let text = decode(try Data(contentsOf: url)) else { throw Failure.unreadable }
        let words = words(of: text)
        guard words.text.contains(where: { $0.isLetter || $0.isNumber }) else { throw Failure.empty }
        return words
    }

    /// UTF-8 or, for older subtitles, whatever the bytes look like.
    static func decode(_ data: Data) -> String? {
        var text = String(data: data, encoding: .utf8)
        if text == nil || text!.contains("\0") {
            var found: NSString?
            let encoding = NSString.stringEncoding(for: data, encodingOptions: [.allowLossyKey: false],
                                                   convertedString: &found, usedLossyConversion: nil)
            text = encoding == 0 ? nil : found as String?
        }
        guard let text, !text.contains("\0") else { return nil }
        return text.hasPrefix("\u{FEFF}") ? String(text.dropFirst()) : text
    }

    static func words(of file: String) -> Words {
        let text = file.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
        let lines = text.components(separatedBy: "\n")
        // Told by what's in it, not by its name: subtitles are often saved as .txt.
        guard lines.contains(where: { times($0) != nil }) else {
            return Words(text: text.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return joined(cues(lines))
    }

    // MARK: - Subtitles

    /// Compiled once: a regex literal is compiled anew each time it's used,
    /// which took minutes over a long file.
    private struct Pattern: @unchecked Sendable {
        private let regex: NSRegularExpression
        init(_ pattern: String) { regex = try! NSRegularExpression(pattern: pattern) }

        func found(in text: String) -> Bool { regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil }
        func removed(from text: String) -> String {
            regex.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "")
        }
        func groups(in text: String) -> [Substring]? {
            guard let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) else { return nil }
            return (1 ..< match.numberOfRanges).compactMap { Range(match.range(at: $0), in: text).map { text[$0] } }
        }
    }

    private static let timing = Pattern(#"^\s*([0-9:]+[.,]?[0-9]*)\s*-->\s*([0-9:]+[.,]?[0-9]*)"#)
    private static let wordTime = Pattern(#"<[0-9]+:[0-9]{2}[:.][0-9]"#)
    /// Tags, and SRT's position codes.
    private static let unsaid = Pattern(#"<[^<>]*>|\{\\[^{}]*\}"#)
    /// Sounds described in brackets, and the notes put round lyrics.
    private static let described = Pattern(#"\[[^\[\]]*\]|【[^【】]*】|[♪♫]"#)
    /// "(laughs)" alone; brackets within a sentence are part of it.
    private static let onlyBrackets = Pattern(#"^[-–]?\s*[(（][^()（）]*[)）]$"#)
    private static let dash = Pattern(#"^[-–]\s*(?=\S)"#)

    private struct Cue { var start: Double, end: Double, lines: [String] = [] }

    private static func cues(_ lines: [String]) -> [Cue] {
        var cues: [Cue] = [], inside = false
        for line in lines {
            if let (start, end) = times(line) {
                // No blank line before this cue: its number went to the one above.
                if inside, let last = cues.last?.lines.last, last.allSatisfy(\.isNumber) { cues[cues.count - 1].lines.removeLast() }
                cues.append(Cue(start: start, end: end))
                inside = true
            } else if line.allSatisfy(\.isWhitespace) {
                inside = false   // what follows is a number, a name, or a NOTE or STYLE block
            } else if inside {
                cues[cues.count - 1].lines.append(line.trimmingCharacters(in: .whitespaces))
            }
        }
        // YouTube's captions roll: each cue shows the line before it again.
        let rolls = lines.contains { $0.contains("<") && wordTime.found(in: $0) }
        var before: [String] = []
        return cues.map { cue in
            var cue = cue
            cue.lines = cue.lines.map(plain).filter { !$0.isEmpty }
            if rolls {
                let shown = cue.lines
                cue.lines.removeAll { before.contains($0) }
                if !shown.isEmpty { before = shown }
            }
            return cue
        }
    }

    /// "00:01:02,500 --> 00:01:04,000", hours optional, in seconds.
    private static func times(_ line: String) -> (Double, Double)? {
        guard line.contains("-->"), let stamps = timing.groups(in: line), stamps.count == 2 else { return nil }
        func seconds(_ stamp: Substring) -> Double {
            stamp.replacingOccurrences(of: ",", with: ".").split(separator: ":").reduce(0) { $0 * 60 + (Double($1) ?? 0) }
        }
        return (seconds(stamps[0]), seconds(stamps[1]))
    }

    /// A line without its tags, and without what's only described.
    private static func plain(_ line: String) -> String {
        var line = unsaid.removed(from: line)
        for (code, character) in [("&nbsp;", " "), ("&lrm;", ""), ("&rlm;", ""), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")] {
            line = line.replacingOccurrences(of: code, with: character)
        }
        line = described.removed(from: line).trimmingCharacters(in: .whitespaces)
        return onlyBrackets.found(in: line) ? "" : line
    }

    /// Cues as sentences: a new line after a full stop or a pause, or, where
    /// there are no full stops, ten seconds.
    private static func joined(_ cues: [Cue]) -> Words {
        var lines: [String] = [], starts: [Double] = [], end = 0.0
        for cue in cues {
            let length = Double(cue.lines.reduce(0) { $0 + $1.count })
            var before = 0.0
            for (index, line) in cue.lines.enumerated() {
                let words = dash.removed(from: line)
                // Two people in one subtitle: the second starts part of the way in.
                let start = cue.start + max(0, cue.end - cue.start) * before / length
                before += Double(line.count)
                if let last = lines.last?.last, let since = starts.last {
                    let pause = index == 0 && cue.start - end > 1.5
                    let sentenceOver = ".!?…。！？".contains(lines.last?.last { !"\"'”’」』)）".contains($0) } ?? last)
                    if !pause, !sentenceOver, start - since < 10, !dash.found(in: line) {
                        lines[lines.count - 1] += (isUnspaced(last) && words.first.map(isUnspaced) == true ? "" : " ") + words
                        continue
                    }
                }
                lines.append(words)
                starts.append(start)
            }
            if !cue.lines.isEmpty { end = cue.end }
        }
        // Broadcast subtitles count from 01:00:00.
        let hours = ((starts.first ?? 0) / 3600).rounded(.down) * 3600
        starts = starts.map { $0 - hours }
        // Times that go backwards, or on for ever, aren't a video's.
        let usable = zip(starts, starts.dropFirst()).allSatisfy { $0 <= $1 } && (starts.last ?? 0) < 5 * 3600
        return Words(text: lines.joined(separator: "\n"), starts: usable ? starts : [])
    }

    /// Chinese and Japanese are written without spaces; Korean isn't.
    private static func isUnspaced(_ character: Character) -> Bool {
        guard let value = character.unicodeScalars.first?.value else { return false }
        return (0x2E80 ... 0x9FFF).contains(value) || (0xF900 ... 0xFAFF).contains(value) || (0xFF00 ... 0xFFEF).contains(value)
    }
}

/// Lines of speech put at the times they belong to.
///
/// One that's longer than the time until the next is said faster, up to half
/// as fast again. If that isn't enough the next starts late, and the ones
/// after it catch up.
struct SpokenTimeline {
    static let fastest = 1.5
    /// Samples placed so far, silence included.
    private(set) var position = 0

    /// - Parameter next: when the line after this one starts, if there is one.
    mutating func place(_ speech: [Float], at start: Double, next: Double?, onAudio: ([Float]) -> Void) {
        var words = Array(SpokenAudio.withoutSilence(speech))
        guard !words.isEmpty else { return }
        let begin = max(position, Int(start * Double(SpokenAudio.rate)))
        if let next {
            let room = Int(next * Double(SpokenAudio.rate)) - begin
            if words.count > room {
                words = SpokenAudio.faster(words, by: min(Self.fastest, Double(words.count) / Double(max(room, 1))))
            }
        }
        // Silence a little at a time: there can be minutes of it.
        while position < begin {
            let count = min(begin - position, SpokenAudio.rate * 10)
            onAudio([Float](repeating: 0, count: count))
            position += count
        }
        onAudio(words)
        position += words.count
    }
}
