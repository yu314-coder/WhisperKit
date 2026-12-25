import AVFoundation
import SwiftData
import SwiftUI
import WhisperKit

/// The Live tab: speak, and the words appear as you say them — NVIDIA's
/// Nemotron 3.5 ASR, a streaming model (LiveTranscriber, SpeechRunner). Its
/// Speak mode goes the other way: type, and hear it in your voice (SpeakView).
///
/// A tab of its own because it works unlike the Transcribe tab: nothing to
/// import and no waiting at the end. What it hears is kept like any other
/// transcript, recording included, in the library the two tabs share.
struct LiveView: View {
    @AppStorage("liveLanguage") private var language = "auto"
    @AppStorage("liveSpeaks") private var speaks = false
    @State private var availability = GenerationAvailability.shared
    @State private var studio = VoiceStudio.shared
    @Environment(\.modelContext) private var modelContext
    @Environment(\.scenePhase) private var scenePhase

    @State private var transcriber: LiveTranscriber?
    @State private var text = ""
    /// Heard but not yet in the picked language — the sentence still being
    /// said, and any waiting for translation — shown fainter after `text`.
    @State private var tail = ""
    @State private var heard = LiveText()
    /// The language this recording is written in, where that means
    /// translating (TranscriptTranslator); nil writes what is said as said.
    @State private var translateInto: String?
    @State private var translations: [String: String] = [:]
    /// Translated lines in the picked script (Traditional Chinese).
    @State private var written: [String: String] = [:]
    /// The translated sentences beside what was said, and everything as
    /// said, for the translation switch.
    @State private var pairs: [(translated: String, spoken: String)] = []
    @State private var spoken = ""
    @AppStorage(TranslationDisplay.storageKey) private var displayRaw = TranslationDisplay.both.rawValue
    private var display: TranslationDisplay {
        translateInto == nil ? .translation : TranslationDisplay(rawValue: displayRaw) ?? .both
    }
    @State private var translating: Task<Void, Never>?
    /// Finished sentences that couldn't be translated, and the language they
    /// are in once there are enough of them to say so.
    @State private var left: Set<String> = []
    @State private var untranslated: String?
    @State private var problem = ""
    /// Whether Canary is on this device; kept, as asking the disk at every
    /// redraw while recording would be about three times a second.
    @State private var canaryHere = false
    /// Canary on its way, to translate what iOS can't.
    @State private var canaryProgress: Double?
    @State private var canaryTranslating = false
    @State private var startedAt: Date?
    @State private var finishing = false
    @State private var downloading = false
    @State private var downloadProgress: Double?
    @State private var downloaded = SpeechEngine.nemotron.isDownloaded
    @State private var message: String?
    @State private var saved: SavedTranscript?
    @State private var copied = false
    @State private var showLanguages = false
    @State private var showLibrary = false
    @State private var showAnalysis = false
    private static let bottom = "bottom"

    private var engine: SpeechEngine { .nemotron }
    private var isRecording: Bool { transcriber != nil }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            Rectangle().fill(Studio.rule).frame(height: 1)
            // Speech in a cloned voice is generated content.
            if availability.offersGeneration { modeSwitch }
            if showsSpeak { SpeakView() } else { listening }
        }
        .background(Studio.bg.ignoresSafeArea())
        .sheet(isPresented: $showLanguages) { languageSheet }
        .sheet(isPresented: $showLibrary) { TranscriptLibraryView().presentationSizing(.page) }
        .sheet(isPresented: $showAnalysis) {
            if let saved { SpeechAnalysisView(transcript: saved).presentationSizing(.page) }
        }
        .onAppear {
            downloaded = engine.isDownloaded
            canaryHere = SpeechEngine.canary.isDownloaded
        }
        .onReceive(NotificationCenter.default.publisher(for: StoredModels.changed)) { _ in
            downloaded = engine.isDownloaded
            canaryHere = SpeechEngine.canary.isDownloaded
            VoiceStudio.shared.refreshModel()
        }
    }

    private var showsSpeak: Bool { speaks && availability.offersGeneration }

    private var modeSwitch: some View {
        Picker("Mode", selection: $speaks) {
            Text("Listen").tag(false)
            Text("Speak in my voice").tag(true)
        }
        .pickerStyle(.segmented)
        .disabled(isRecording || finishing || studio.phase == .recording || studio.phase == .speaking)
        .frame(maxWidth: 724)
        .padding(.horizontal, 18)
        .padding(.top, 14)
    }

    private var listening: some View {
        VStack(spacing: 0) {
            ScrollViewReader { scroller in
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        if !downloaded { setupCard }
                        transcriptCard
                        if let message { note(message, icon: "exclamationmark.circle") }
                        Color.clear.frame(height: 1).id(Self.bottom)
                    }
                    .padding(18)
                    .frame(maxWidth: 760)
                    .frame(maxWidth: .infinity)
                }
                .onChange(of: text) { _, _ in
                    if isRecording { scroller.scrollTo(Self.bottom, anchor: .bottom) }
                }
            }
            recordBar
        }
    }

    // MARK: - Top bar

    private var topBar: some View {
        HStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "captions.bubble")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundColor(Studio.accent)
                Text("live")
                    .font(Studio.mono(13, weight: .semibold))
                    .foregroundColor(Studio.ink)
            }
            Spacer()
            if !showsSpeak { languageButton }

            Button { showLibrary = true } label: {
                Image(systemName: "books.vertical")
                    .font(.system(size: 16))
                    .foregroundColor(Studio.ink.opacity(0.75))
                    .frame(width: 32, height: 32)
                    .overlay(Circle().strokeBorder(Studio.rule, lineWidth: 0.5))
            }
            .buttonStyle(PressableButtonStyle())
            .padding(.leading, 8)
            .accessibilityLabel("Library")

            StorageIconButton()
                .padding(.leading, 6)

            HelpButton(topic: .live)
                .padding(.leading, 6)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
    }

    private var languageButton: some View {
        Button { showLanguages = true } label: {
            HStack(spacing: 5) {
                Image(systemName: "globe").font(.system(size: 11))
                Text(languageName(language))
                    .font(Studio.mono(11))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            .foregroundColor(Studio.ink.opacity(0.82))
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .overlay(Capsule().strokeBorder(Studio.rule, lineWidth: 0.5))
        }
        .buttonStyle(PressableButtonStyle())
        .disabled(isRecording || finishing)
        .accessibilityLabel("Language, \(languageName(language))")
    }

    // MARK: - Cards

    private func card<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 12, content: content)
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Studio.panel))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(Studio.rule, lineWidth: 0.5))
    }

    private var setupCard: some View {
        card {
            StudioLabel(text: engine.displayName)
            Text("Live transcription uses NVIDIA's Nemotron 3.5 ASR, which writes while you speak, on the GPU. It downloads once (\(engine.sizeLabel)), then works offline. It is less accurate than Whisper Turbo, especially in Chinese: for recordings where every word matters, use the Transcribe tab.")
                .font(Studio.text(13))
                .foregroundColor(Studio.ink.opacity(0.75))
                .fixedSize(horizontal: false, vertical: true)
            if downloading {
                ProgressView(value: downloadProgress ?? 0).tint(Studio.accent)
                Text(downloadProgress.map { "\(Int($0 * 100))% of \(engine.sizeLabel)" } ?? "Starting…")
                    .font(Studio.mono(10))
                    .foregroundColor(Studio.mute)
            } else {
                Button(action: download) {
                    Label("Download \(engine.sizeLabel)", systemImage: "arrow.down")
                        .font(Studio.text(14, weight: .semibold))
                        .foregroundColor(Studio.onAccent)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Studio.accent))
                }
                .buttonStyle(PressableButtonStyle())
            }
        }
    }

    private var transcriptCard: some View {
        card {
            HStack(spacing: 8) {
                if isRecording {
                    Circle().fill(Studio.hot).frame(width: 7, height: 7)
                    StudioLabel(text: "Listening")
                } else {
                    StudioLabel(text: saved == nil ? "Transcript" : "Saved")
                }
                Spacer()
                if !text.isEmpty, !isRecording {
                    Button {
                        UIPasteboard.general.string = copyText
                        copied = true
                    } label: {
                        Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
                            .font(Studio.mono(10, weight: .semibold))
                            .foregroundColor(Studio.accent)
                    }
                }
            }
            if translateInto != nil, untranslated == nil || pairs.contains(where: { $0.translated != $0.spoken }) {
                TranslationDisplayPicker(translatedInto: translateInto, spokenIn: nil)
            }
            if text.isEmpty && tail.isEmpty {
                Text(isRecording ? "Start speaking…" : "Tap Start and speak. The words appear as you say them, and the recording is kept with its transcript in the library.")
                    .font(Studio.text(15))
                    .foregroundColor(Studio.mute)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                words
            }
            if let untranslated, let translateInto, !canaryTranslating {
                untranslatedNote(from: untranslated, to: translateInto)
            }
            if finishing {
                HStack(spacing: 8) {
                    ProgressView()
                    Text(canaryTranslating ? "Translating with Canary…" : "Finishing…").font(Studio.mono(10)).foregroundColor(Studio.mute)
                }
            } else if saved != nil, !isRecording {
                HStack {
                    Text("Kept in the library, with the recording.")
                        .font(Studio.mono(10))
                        .foregroundColor(Studio.mute)
                    Spacer()
                    Button { showAnalysis = true } label: {
                        Label("Speech analysis", systemImage: "waveform.badge.magnifyingglass")
                            .font(Studio.mono(10, weight: .semibold))
                            .foregroundColor(Studio.accent)
                    }
                }
            }
        }
    }

    /// Says the words are as spoken, and offers what can be done about it.
    private func untranslatedNote(from source: String, to target: String) -> some View {
        let canary = SpeechEngine.canary
        let possible = SpeechEngine.canaryTranslates(from: source, to: target)
        let more = !possible ? ""
            : isRecording && canaryHere ? " Canary will translate it when you tap Stop."
            : isRecording ? " When you tap Stop, another model can."
            : " NVIDIA's Canary, another model on this device, can: roughly, by listening to the recording again."
        return VStack(alignment: .leading, spacing: 10) {
            Label(problem + more, systemImage: "info.circle")
                .font(Studio.text(13))
                .foregroundColor(Studio.ink.opacity(0.75))
                .fixedSize(horizontal: false, vertical: true)
            if let canaryProgress {
                ProgressView(value: canaryProgress).tint(Studio.accent)
                Text("\(Int(canaryProgress * 100))% of \(canary.sizeLabel)")
                    .font(Studio.mono(10))
                    .foregroundColor(Studio.mute)
            } else if possible, saved != nil, !isRecording, !finishing {
                Button { translateSavedWithCanary(from: source, to: target) } label: {
                    Label(canaryHere ? "Translate" : "Download Canary (\(canary.sizeLabel)) and translate",
                          systemImage: canaryHere ? "globe" : "arrow.down")
                        .font(Studio.mono(11, weight: .semibold))
                        .foregroundColor(Studio.accent)
                }
            }
        }
    }

    /// What has been heard, as the translation switch asks.
    @ViewBuilder private var words: some View {
        switch display {
        case .translation:
            ParagraphText(text: text, tail: tail)
                .font(Studio.text(18))
                .foregroundColor(Studio.ink)
                .lineSpacing(6)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        case .original:
            ParagraphText(text: spoken)
                .font(Studio.text(18))
                .foregroundColor(Studio.ink)
                .lineSpacing(6)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        case .both:
            VStack(alignment: .leading, spacing: 12) {
                ForEach(Array(pairs.enumerated()), id: \.offset) { _, pair in
                    SegmentWords(text: pair.translated, original: pair.spoken, display: .both, size: 18)
                        .lineSpacing(4)
                }
                if !tail.isEmpty {
                    Text(tail)
                        .font(Studio.text(16))
                        .foregroundColor(Studio.mute)
                }
            }
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var copyText: String {
        switch display {
        case .translation: return text
        case .original:    return spoken
        case .both:        return pairs.map { $0.translated == $0.spoken ? $0.translated : "\($0.translated)\n\($0.spoken)" }
                                       .joined(separator: "\n")
        }
    }

    private func note(_ text: String, icon: String) -> some View {
        Label(text, systemImage: icon)
            .font(Studio.text(13))
            .foregroundColor(Studio.hot)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 4)
    }

    // MARK: - Record

    private var recordBar: some View {
        VStack(spacing: 0) {
            Rectangle().fill(Studio.rule).frame(height: 1)
            Button(action: isRecording ? stop : start) {
                HStack(spacing: 8) {
                    Image(systemName: isRecording ? "stop.fill" : "mic.fill")
                    if isRecording, let startedAt {
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            Text("Stop · \(Self.clock(context.date.timeIntervalSince(startedAt)))")
                                .monospacedDigit()
                        }
                    } else {
                        Text("Start")
                    }
                }
                .font(Studio.text(15, weight: .semibold))
                .foregroundColor(canStart || isRecording ? Studio.onAccent : Studio.mute)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 15)
                .background(
                    RoundedRectangle(cornerRadius: 13, style: .continuous)
                        .fill(isRecording ? Studio.hot : (canStart ? Studio.accent : Studio.sunk))
                )
            }
            .buttonStyle(PressableButtonStyle())
            .disabled(!canStart && !isRecording)
            .padding(16)
        }
        .background(Studio.bg)
    }

    private var canStart: Bool { downloaded && !finishing && !downloading }

    private static func clock(_ seconds: TimeInterval) -> String {
        let s = Int(seconds)
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
                         : String(format: "%d:%02d", s / 60, s % 60)
    }

    // MARK: - Actions

    private func download() {
        downloading = true
        downloadProgress = 0
        message = nil
        Task {
            do {
                try await WeightFetcher.fetch(engine.files, into: engine.directory,
                                              expected: WeightFile.topLevelNames(engine.files),
                                              progress: { downloadProgress = $0.fraction },
                                              note: { _ in })
                downloaded = engine.isDownloaded
            } catch is CancellationError {
            } catch {
                message = "The download stopped: \(error.localizedDescription) Tap Download to carry on."
            }
            downloading = false
        }
    }

    private func start() {
        message = nil
        AVAudioApplication.requestRecordPermission { granted in
            Task { @MainActor in
                guard granted else {
                    message = "Microphone access is off. Enable it in Settings › Whisper."
                    return
                }
                let session = AVAudioSession.sharedInstance()
                do {
                    #if targetEnvironment(simulator)
                    throw SimulatorUnsupported()
                    #endif
                    #if targetEnvironment(macCatalyst)
                    try? session.setCategory(.playAndRecord, mode: .default, options: [])
                    #else
                    try? session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothHFP])
                    #endif
                    try session.setActive(true)
                    text = ""
                    tail = ""
                    saved = nil
                    copied = false
                    translations = [:]
                    written = [:]
                    pairs = []
                    spoken = ""
                    left = []
                    untranslated = nil
                    let live = LiveTranscriber()
                    // A language iOS translates into is the one to write in:
                    // Nemotron listens for whatever is spoken — told one
                    // language and hearing another it writes nothing — and
                    // each finished sentence in another is translated.
                    // Measured on FLEURS, listening this way costs nothing.
                    let picked = language
                    // Canary, where it's here, writes a few that iOS doesn't.
                    let translatable = picked == "auto" ? false
                        : SpeechEngine.canaryCanTranslate(from: "en", to: picked) ? true
                        : await TranscriptTranslator.canTranslate(into: picked)
                    translateInto = translatable ? picked : nil
                    try await live.start(language: translateInto == nil ? engine.modelLanguage(for: picked) : "auto") { heard in
                        self.heard = heard
                        show(heard)
                        translateFinished()
                    }
                    transcriber = live
                    startedAt = Date()
                    ScreenAwake.set(.live, true)   // off screen the text waits, though the recording doesn't
                } catch {
                    message = "Couldn't start: \(error.localizedDescription)"
                }
            }
        }
    }

    /// What has been heard, in the picked language as far as it goes: the
    /// sentences translated so far, then the rest as said.
    private func show(_ heard: LiveText) {
        let convert: (String) -> String = { language == Languages.traditionalChinese ? Languages.traditional($0) : $0 }
        guard let into = translateInto else {
            text = convert(heard.joined)
            tail = ""
            return
        }
        spoken = heard.joined
        /// Each line once: at half an hour, converting all of them at every
        /// step made scrolling hitch.
        func convertOnce(_ line: String) -> String {
            if let done = written[line] { return done }
            let new = convert(line)
            written[line] = new
            return new
        }
        var shown: [String] = [], waiting: [String] = [], paired: [(translated: String, spoken: String)] = []
        for line in heard.done {
            if waiting.isEmpty, let translated = translations[line] {
                let text = convertOnce(translated)
                shown.append(text)
                // Kept as it was when it was already in the picked language.
                paired.append((text, translated == line ? text : line))
            } else {
                waiting.append(line)
            }
        }
        pairs = paired
        if !heard.pending.isEmpty { waiting.append(heard.pending) }
        text = shown.joined(separator: SpeechEngine.joinsWithoutSpaces(Languages.whisperCode(into)) ? "" : " ")
        let spoken = waiting.first.flatMap(TranscriptTranslator.detect) ?? heard.language
        tail = waiting.joined(separator: SpeechEngine.joinsWithoutSpaces(spoken) ? "" : " ")
    }

    /// Translates the finished sentences not yet done, one batch at a time.
    private func translateFinished() {
        guard let into = translateInto, translating == nil else { return }
        let lines = heard.done.filter { translations[$0] == nil }
        guard !lines.isEmpty else { return }
        translating = Task {
            let done = await TranscriptTranslator.shared.intoLanguage(lines, target: into)
            guard !Task.isCancelled else { return }
            for (line, text) in zip(lines, done.texts) { translations[line] = text }
            left.formUnion(done.left.map { lines[$0] })
            await noteUntranslated(heard.done.filter(left.contains), of: heard.done, into: into)
            guard !Task.isCancelled else { return }
            translating = nil
            show(heard)
            translateFinished()
        }
    }

    private func noteUntranslated(_ left: [String], of texts: [String], into: String) async {
        let source = TranscriptTranslator.untranslated(left, of: texts)
        if let source { problem = await TranscriptTranslator.problem(from: source, to: into) }
        untranslated = source
    }

    /// The recording as Canary translates it; nil where it can't, or
    /// heard nothing.
    private func byCanary(_ url: URL, from source: String, to target: String) async
        -> (translated: TranscriptionResult, spoken: TranscriptionResult)? {
        canaryTranslating = true
        defer { canaryTranslating = false }
        guard let samples = try? await AudioConverter.samples(of: url),
              let both = try? await SpeechRunner.shared.translate(samples, from: source, to: target),
              !both.translated.text.isEmpty else { return nil }
        return both
    }

    /// Fetches Canary if need be, then translates the transcript just saved.
    private func translateSavedWithCanary(from source: String, to target: String) {
        guard let record = saved, let path = record.audioFilePath else { return }
        let canary = SpeechEngine.canary
        message = nil
        Task {
            if !canary.isDownloaded {
                canaryProgress = 0
                do {
                    try await WeightFetcher.fetch(canary.files, into: canary.directory,
                                                  expected: WeightFile.topLevelNames(canary.files),
                                                  progress: { canaryProgress = $0.fraction }, note: { _ in })
                } catch {
                    canaryProgress = nil
                    if !(error is CancellationError) {
                        message = "The download stopped: \(error.localizedDescription) Tap Download to carry on."
                    }
                    return
                }
                canaryProgress = nil
                canaryHere = canary.isDownloaded
            }
            // Something else may have been recorded, or this deleted, meanwhile.
            guard !isRecording, !finishing, saved === record, !record.isDeleted, record.modelContext != nil else { return }
            finishing = true
            let both = await byCanary(AudioFiles.urlForRelativePath(path), from: source, to: target)
            await SpeechRunner.shared.unload()
            if let both, !record.isDeleted, record.modelContext != nil {
                show(both)
                fill(record, with: both.translated, spoken: both.spoken, text: both.translated.text, convert: { $0 })
                record.title = Self.title(of: both.translated.text)
                record.modelName = Self.canaryName
                try? modelContext.save()
            } else {
                message = "Canary couldn't translate this recording. The transcript is kept as it was spoken."
            }
            finishing = false
        }
    }

    /// Puts Canary's translation on screen in place of what was there.
    private func show(_ both: (translated: TranscriptionResult, spoken: TranscriptionResult)) {
        untranslated = nil
        text = both.translated.text
        spoken = both.spoken.text
        pairs = zip(both.translated.segments, both.spoken.segments).map { ($0.text, $1.text) }
    }

    private static let canaryName = "\(SpeechEngine.nemotron.displayName) · live · translated by Canary"

    private func stop() {
        guard let live = transcriber else { return }
        transcriber = nil
        startedAt = nil
        finishing = true
        let script = language
        let into = translateInto
        Task {
            var (url, result) = await live.stop()
            translating?.cancel()
            translating = nil
            // The whole recording in the picked language, cut into lines as
            // it is saved.
            var asSpoken: TranscriptionResult?
            var byOther: String?
            if let into {
                let texts = result.segments.map(\.text)
                // Nearly all were translated while recording. Estonian is told
                // from the whole transcript, so that goes through whole.
                let done = translations, failed = self.left
                let rest = await Task.detached(priority: .userInitiated) {
                    let all = TranscriptTranslator.detect(texts.joined(separator: " ")) == "et"
                    return texts.indices.filter { all || done[texts[$0]] == nil || failed.contains(texts[$0]) }
                }.value
                let (now, stillLeft) = await TranscriptTranslator.shared.intoLanguage(rest.map { texts[$0] }, target: into)
                var out = texts.map { done[$0] ?? $0 }
                for (index, text) in zip(rest, now) { out[index] = text }
                let left = stillLeft.map { rest[$0] }
                await noteUntranslated(left.map { texts[$0] }, of: texts, into: into)
                if let source = untranslated, SpeechEngine.canaryCanTranslate(from: source, to: into),
                   let both = await byCanary(url, from: source, to: into) {
                    show(both)
                    (result, asSpoken, byOther) = (both.translated, both.spoken, Self.canaryName)
                } else if out != texts {
                    asSpoken = result
                    result = TranscriptTranslator.result(result, texts: out, language: into)
                }
            }
            tail = ""
            // 0.76 GB the other tabs may want; a second takes it back.
            await SpeechRunner.shared.unload()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            let convert: (String) -> String = { script == Languages.traditionalChinese ? Languages.traditional($0) : $0 }
            let full = convert(result.text.trimmingCharacters(in: .whitespacesAndNewlines))
            if full.isEmpty {
                try? FileManager.default.removeItem(at: url)
                message = "Nothing was heard. Check that the microphone isn't muted, and speak a little closer."
                // Told one language and hearing another, Nemotron writes nothing.
                if into == nil, script != "auto" {
                    message! += " If you weren't speaking \(languageName(script)), choose Auto-detect."
                }
            } else {
                text = full
                if let asSpoken {
                    spoken = asSpoken.text
                    pairs = zip(result.segments, asSpoken.segments).map { line, said in
                        (convert(line.text), line.text == said.text ? convert(said.text) : said.text)
                    }
                }
                let envelope = await Task.detached(priority: .userInitiated) { AudioConverter.peakEnvelope(of: url)?.buckets }.value
                save(url: url, result: result, text: full, envelope: envelope, convert: convert, spoken: asSpoken, modelName: byOther)
            }
            finishing = false
            ScreenAwake.set(.live, false)
        }
    }

    /// Into the library, as the Transcribe tab keeps a recording.
    /// - Parameter spoken: where `result` is a translation, the result as
    ///   spoken, line for line; kept beside it.
    private func save(url: URL, result: TranscriptionResult, text: String, envelope: [Float]?,
                      convert: (String) -> String, spoken: TranscriptionResult?, modelName: String?) {
        let stamp = Self.stampFormatter.string(from: Date())
        let audio = try? AudioFiles.saveAudio(from: url, suggestedName: "Live_\(stamp)", movingSource: true)
        let record = SavedTranscript(
            title: Self.title(of: text),
            duration: Double(result.segments.last?.end ?? 0),
            languageCode: language == "auto" ? nil : language,
            modelName: modelName ?? "\(engine.displayName) · live\(spoken != nil ? " · translated" : "")",
            fullText: text,
            audioFilePath: audio,
            waveform: envelope
        )
        modelContext.insert(record)   // before its segments: saving them is much quicker
        fill(record, with: result, spoken: spoken, text: text, convert: convert)
        try? modelContext.save()
        saved = record
    }

    private static func title(of text: String) -> String {
        let firstLine = text.components(separatedBy: .newlines).first ?? ""
        return firstLine.count > 50 ? String(firstLine.prefix(50)) + "…" : firstLine
    }

    /// The transcript's words, and those spoken beside them where `result`
    /// is a translation; in place of any it has.
    private func fill(_ record: SavedTranscript, with result: TranscriptionResult, spoken: TranscriptionResult?,
                      text: String, convert: (String) -> String) {
        record.fullText = text
        for old in record.segments { modelContext.delete(old) }
        if let spoken {
            // Live can follow a switch between languages; one detected for
            // the whole is only a guess, so "auto" unless the text agrees.
            record.originalLanguageCode = TranscriptTranslator.detect(spoken.text) ?? "auto"
            record.originalFullText = spoken.text
        }
        record.segments = result.segments.enumerated().map { index, line in
            let said = spoken.flatMap { index < $0.segments.count ? $0.segments[index].text : nil }
            return SavedSegment(startTime: Double(line.start), endTime: Double(line.end), text: convert(line.text),
                                originalText: said == line.text ? nil : said)
        }
    }

    private static let stampFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HHmm"
        return formatter
    }()

    private struct SimulatorUnsupported: LocalizedError {
        var errorDescription: String? { "Live transcription needs a real device: the Simulator's GPU can't run it." }
    }

    // MARK: - Language

    private func languageName(_ code: String) -> String {
        code == "auto" ? "Auto-detect" : Languages.displayName(code)
    }

    private var languageSheet: some View {
        NavigationStack {
            List(SpeechEngine.liveLanguages, id: \.self) { code in
                Button {
                    language = code
                    showLanguages = false
                } label: {
                    HStack {
                        Text(languageName(code)).foregroundColor(Studio.ink)
                        Spacer()
                        if code == language { Image(systemName: "checkmark").foregroundColor(Studio.accent) }
                    }
                }
            }
            .safeAreaInset(edge: .top) {
                Text("The language to write in. Speak another and each sentence is translated into it, on this device. iOS can't translate Czech, Slovak, Hungarian, Romanian, Bulgarian, Croatian or Estonian; for those, the Canary model can write English after you tap Stop. Auto-detect writes what you say as you say it.")
                    .font(Studio.text(13))
                    .foregroundColor(Studio.mute)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.bar)
            }
            .navigationTitle("Language")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) { Button("Done") { showLanguages = false } }
            }
        }
        .presentationDetents([.medium, .large])
    }
}
