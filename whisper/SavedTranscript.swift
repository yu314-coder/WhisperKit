import Foundation
import SwiftData

@Model
final class SavedTranscript {
    var id: UUID
    var title: String
    var createdAt: Date
    var duration: Double           // seconds
    var languageCode: String?      // detected (or selected) ISO code, e.g. "ja"
    var modelName: String?
    var fullText: String
    var audioFilePath: String?     // relative path under app sandbox

    /// Downsampled peak envelope of the audio, normalised 0...1.
    ///
    /// Computed once when the transcript is saved so the library can draw a
    /// waveform per row without re-decoding every file. Optional because
    /// transcripts saved before this existed have none — draw a flat line, or
    /// backfill from `audioFilePath`.
    var waveform: [Float]?

    /// Set when the speech was in another language and translated into
    /// `languageCode`: the language it was spoken in ("auto" where that
    /// varied, as it can in Live), and the transcript as spoken. Optional,
    /// so stores from before them migrate untouched.
    var originalLanguageCode: String?
    var originalFullText: String?

    @Relationship(deleteRule: .cascade, inverse: \SavedSegment.transcript)
    var segments: [SavedSegment] = []

    init(
        id: UUID = UUID(),
        title: String,
        createdAt: Date = Date(),
        duration: Double,
        languageCode: String? = nil,
        modelName: String? = nil,
        fullText: String,
        audioFilePath: String? = nil,
        waveform: [Float]? = nil
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.duration = duration
        self.languageCode = languageCode
        self.modelName = modelName
        self.fullText = fullText
        self.audioFilePath = audioFilePath
        self.waveform = waveform
    }
}

extension SavedTranscript {
    /// The segments from first to last. Each start is read once: read through
    /// SwiftData at every comparison, an hour's took twenty times as long.
    var orderedSegments: [SavedSegment] {
        segments.map { ($0.startTime, $0) }.sorted { $0.0 < $1.0 }.map(\.1)
    }

    /// Removes what is kept beside the record, the recording and its speech
    /// analysis, before the record itself is deleted. Every delete goes
    /// through here: the transcript screen's own used to leave the
    /// recording behind, where nothing in the app could reach it again.
    func removeKeptFiles() {
        if let audioFilePath { AudioFiles.deleteAudio(relativePath: audioFilePath) }
        AudioAnalysisCache.remove(for: id)
    }
}

@Model
final class SavedSegment {
    var id: UUID
    var startTime: Double          // seconds
    var endTime: Double            // seconds
    var text: String
    var speaker: String?           // user-editable label
    /// The words as spoken, where `text` is their translation.
    var originalText: String?
    var transcript: SavedTranscript?

    init(
        id: UUID = UUID(),
        startTime: Double,
        endTime: Double,
        text: String,
        speaker: String? = nil,
        originalText: String? = nil
    ) {
        self.id = id
        self.startTime = startTime
        self.endTime = endTime
        self.text = text
        self.speaker = speaker
        self.originalText = originalText
    }
}

// MARK: - Segment text sanitising

enum WhisperText {
    /// Strips Whisper's special tokens from decoded segment text.
    ///
    /// `TranscriptionResult.text` arrives already cleaned, but
    /// `TranscriptionResult.segments[].text` does not — WhisperKit only drops
    /// them when `DecodingOptions.skipSpecialTokens` is set, and that defaults
    /// to false. Segments feed both the detail view and every export format, so
    /// unsanitised text meant SRT/VTT subtitles shipped with
    /// `<|startoftranscript|><|en|><|transcribe|><|0.00|>` baked in.
    ///
    /// Applied defensively even with `skipSpecialTokens: true`, so old records
    /// and any future decoder change are both covered.
    static func stripSpecialTokens(_ raw: String) -> String {
        guard raw.contains("<|") else {
            return raw.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let cleaned = raw.replacingOccurrences(
            of: "<\\|[^|]*\\|>",
            with: "",
            options: .regularExpression
        )
        // Collapse the runs of whitespace the removals leave behind.
        return cleaned
            .replacingOccurrences(of: "[ \\t]{2,}", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Raised when loading a model outlives its deadline. Distinct from a generic
/// failure so the retry can respond to it specifically.
struct ModelLoadTimeout: Error, LocalizedError {
    var errorDescription: String? {
        "The model took too long to load."
    }
}
