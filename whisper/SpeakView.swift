import SwiftUI

/// The Live tab's other half: type something, or import subtitles or a text
/// file (SpokenText), and hear it in your own voice,
/// in any of ten languages (VoiceStudio, VoiceModel).
struct SpeakView: View {
    @State private var studio = VoiceStudio.shared
    @AppStorage("speakText") private var text = ""
    /// When each line of `text` is said, from the subtitles it came from: seconds, with commas.
    @AppStorage("speakStarts") private var savedStarts = ""
    @AppStorage("speakFollowsTimes") private var followsTimes = true
    @AppStorage("speakLanguage") private var language = "auto"
    @AppStorage("voiceScript") private var scriptCode = VoiceSample.preferredScript
    @State private var recordingAgain = false
    @State private var confirmsDelete = false
    @State private var importing = false
    /// Words from a file, waiting to be told whether to replace what's typed.
    @State private var imported: SpokenText.Words?
    @State private var importProblem: String?
    @FocusState private var typing: Bool

    private var script: String { (VoiceSample.scripts.first { $0.code == scriptCode } ?? VoiceSample.scripts[0]).text }
    private var words: String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var showsRecorder: Bool { studio.sample == nil || recordingAgain }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if !studio.downloaded { setupCard }
                    voiceCard
                    textCard
                    if let message = studio.message {
                        Label(message, systemImage: "exclamationmark.circle")
                            .font(Studio.text(13))
                            .foregroundColor(Studio.hot)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, 4)
                    }
                }
                .padding(18)
                .frame(maxWidth: 760)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            speakBar
        }
        .onAppear { studio.appear() }
        .onDisappear { studio.disappear() }
        .onChange(of: words.isEmpty) { _, empty in if empty { savedStarts = "" } }
        .onChange(of: studio.sample) { _, _ in recordingAgain = false }
        .onChange(of: studio.tone) { _, _ in recordingAgain = false }
        .confirmationDialog("Delete your voice?", isPresented: $confirmsDelete, titleVisibility: .visible) {
            if studio.samples.count > 1 {
                Button("Delete \(studio.tone.name)", role: .destructive) { studio.deleteSamples([studio.tone]) }
                Button("Delete all \(studio.samples.count) recordings", role: .destructive) { studio.deleteSamples(VoiceTone.allCases) }
            } else {
                Button("Delete", role: .destructive) { studio.deleteSamples([studio.tone]) }
            }
        } message: {
            Text("The recording is removed from this device. You can record it again.")
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: SpokenText.types) { read($0) }
        .alert("Replace what's there?", isPresented: Binding(get: { imported != nil }, set: { if !$0 { imported = nil } }),
               presenting: imported) { new in
            Button("Replace") { use(new) }
            Button("Add to the end") {
                text = words + "\n" + new.text
                savedStarts = ""
            }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("What to say already has words in it.")
        }
    }

    private func use(_ new: SpokenText.Words) {
        text = new.text
        savedStarts = new.starts.map { String(format: "%.3f", $0) }.joined(separator: ",")
    }

    private func read(_ picked: Result<URL, Error>) {
        importProblem = nil
        Task {
            do {
                let url = try picked.get()
                let new = try await Task.detached { try SpokenText.read(url) }.value
                if words.isEmpty { use(new) } else { imported = new }
            } catch {
                importProblem = error.localizedDescription
            }
        }
    }

    // MARK: - Cards

    private func card<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 12, content: content)
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Studio.panel))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Studio.rule, lineWidth: 0.5))
    }

    private func explanation(_ text: String) -> some View {
        Text(text)
            .font(Studio.text(13))
            .foregroundColor(Studio.ink.opacity(0.75))
            .fixedSize(horizontal: false, vertical: true)
    }

    private func wideButton(_ title: String, icon: String, fill: Color = Studio.accent, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(Studio.text(14, weight: .semibold))
                .monospacedDigit()
                .foregroundColor(Studio.onAccent)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
                .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(fill))
        }
        .buttonStyle(PressableButtonStyle())
    }

    private func smallButton(_ title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(Studio.mono(11, weight: .semibold))
                .foregroundColor(Studio.accent)
        }
    }

    private var setupCard: some View {
        card {
            StudioLabel(text: VoiceModel.displayName)
            explanation("Speaking uses Alibaba's Qwen3-TTS, on the GPU. It downloads once (\(VoiceModel.sizeLabel)), then works offline: your voice and your words never leave this device.")
            if studio.phase == .downloading {
                ProgressView(value: studio.downloadProgress ?? 0).tint(Studio.accent)
                Text("\(Int((studio.downloadProgress ?? 0) * 100))% of \(VoiceModel.sizeLabel)")
                    .font(Studio.mono(10))
                    .foregroundColor(Studio.mute)
            } else {
                wideButton("Download \(VoiceModel.sizeLabel)", icon: "arrow.down", action: studio.download)
            }
        }
    }

    private var voiceCard: some View {
        card {
            HStack {
                StudioLabel(text: "Your voice")
                Spacer()
                if showsRecorder, studio.phase != .recording {
                    Menu {
                        Picker("Read in", selection: $scriptCode) {
                            ForEach(VoiceSample.scripts, id: \.code) { script in
                                Text(Self.nativeName(script.code)).tag(script.code)
                            }
                        }
                    } label: {
                        Label(Self.nativeName(scriptCode), systemImage: "globe")
                            .font(Studio.mono(10, weight: .semibold))
                            .foregroundColor(Studio.accent)
                    }
                }
            }
            tones
            if showsRecorder {
                recorder
            } else {
                Label("\(studio.tone.name) recorded", systemImage: "checkmark.circle.fill")
                    .font(Studio.text(15))
                    .foregroundColor(Studio.ok)
                HStack(spacing: 18) {
                    smallButton("Listen", icon: "play.fill") { if let sample = studio.sample { studio.play(sample.audioURL) } }
                    smallButton("Record again", icon: "mic") { recordingAgain = true }
                    smallButton("Delete", icon: "trash") { confirmsDelete = true }
                }
                .disabled(studio.phase != .idle)
            }
        }
    }

    /// Each tone is a recording of its own; a tick marks those made.
    private var tones: some View {
        VStack(alignment: .leading, spacing: 8) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(VoiceTone.allCases) { tone in
                        let chosen = tone == studio.tone, recorded = studio.samples[tone] != nil
                        Button { studio.tone = tone } label: {
                            Label(tone.name, systemImage: recorded ? "checkmark" : "mic")
                                .font(Studio.text(13, weight: .semibold))
                                .foregroundColor(chosen ? Studio.onAccent : Studio.ink)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(Capsule().fill(chosen ? Studio.accent : Studio.sunk))
                        }
                        .buttonStyle(PressableButtonStyle())
                        .accessibilityLabel("\(tone.name), \(recorded ? "recorded" : "not recorded")")
                        .accessibilityAddTraits(chosen ? .isSelected : [])
                    }
                }
            }
            .disabled(studio.phase == .recording || studio.phase == .speaking)
            note("Speech takes the tone chosen here. Each one is a short recording of you.")
        }
    }

    @ViewBuilder private var recorder: some View {
        explanation(studio.tone.direction + " Read it exactly: the model learns from the words and the sound together.")
        Text(script)
            .font(Studio.text(18))
            .foregroundColor(Studio.ink)
            .lineSpacing(5)
            .fixedSize(horizontal: false, vertical: true)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Studio.sunk))
        if studio.phase == .recording {
            ProgressView(value: min(1, studio.level)).tint(Studio.hot)
                .accessibilityLabel("Microphone level")
            wideButton("Done · \(Int(studio.recordedSeconds)) s", icon: "stop.fill", fill: Studio.hot) {
                studio.finishRecording(script: script)
            }
        } else {
            wideButton("Record", icon: "mic.fill") { studio.record(script: script) }
                .disabled(studio.phase == .speaking)
            if recordingAgain {
                smallButton("Keep the one I have", icon: "arrow.uturn.backward") { recordingAgain = false }
            }
        }
        Text("Record only your own voice. It is kept in this app, on this device, until you delete it.")
            .font(Studio.text(11))
            .foregroundColor(Studio.mute)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var textCard: some View {
        card {
            HStack {
                StudioLabel(text: "What to say")
                Spacer()
                Menu {
                    Picker("Language", selection: $language) {
                        Text("Auto-detect").tag("auto")
                        ForEach(VoiceModel.languages, id: \.name) { Text(Languages.displayName($0.code)).tag($0.name) }
                    }
                } label: {
                    Label(languageName, systemImage: "globe")
                        .font(Studio.mono(10, weight: .semibold))
                        .foregroundColor(Studio.accent)
                }
            }
            TextField("Type or import anything, in any of ten languages…", text: $text, axis: .vertical)
                .font(Studio.text(17))
                .foregroundColor(Studio.ink)
                .lineLimit(4...14)
                .focused($typing)
                .toolbar {
                    ToolbarItemGroup(placement: .keyboard) {
                        Spacer()
                        Button("Done") { typing = false }
                    }
                }
            HStack {
                smallButton("Import SRT, VTT or TXT", icon: "doc.badge.plus") {
                    typing = false
                    importing = true
                }
                .disabled(studio.phase == .speaking)
                Spacer()
                if let length {
                    Text(length).font(Studio.mono(10)).foregroundColor(Studio.mute)
                }
            }
            if !savedStarts.isEmpty {
                if linesMatch {
                    Toggle("Follow the subtitle times", isOn: $followsTimes)
                        .font(Studio.text(14))
                        .tint(Studio.accent)
                        .disabled(studio.phase == .speaking)
                    if followsTimes {
                        note("Each line starts at its own time, and is said faster if it has to be. Keep one line for each time.")
                    }
                } else {
                    note("The number of lines has changed, so the subtitle times can't be followed. Import the file again to use them.")
                }
            }
            if let importProblem {
                Text(importProblem)
                    .font(Studio.text(13))
                    .foregroundColor(Studio.hot)
                    .fixedSize(horizontal: false, vertical: true)
            }
            // The start is enough to tell, and a file can be long.
            if language == "auto", words.count > 12, VoiceModel.detect(String(words.prefix(1000))) == nil {
                Text("This doesn't look like one of the ten languages the model speaks, so it may come out wrong.")
                    .font(Studio.text(11))
                    .foregroundColor(Studio.mute)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if studio.phase == .speaking {
                HStack(spacing: 8) {
                    ProgressView()
                    Text(progressLine).font(Studio.mono(10)).foregroundColor(Studio.mute)
                }
            } else if let result = studio.result {
                HStack(spacing: 18) {
                    if studio.isPlaying {
                        smallButton("Stop", icon: "stop.fill", action: studio.stopPlaying)
                    } else {
                        smallButton("Play", icon: "play.fill") { studio.play(result) }
                    }
                    ShareLink(item: result) {
                        Label("Share", systemImage: "square.and.arrow.up")
                            .font(Studio.mono(11, weight: .semibold))
                            .foregroundColor(Studio.accent)
                    }
                    Spacer()
                }
                Text("AI-generated speech. Say so when you share it.")
                    .font(Studio.text(11))
                    .foregroundColor(Studio.mute)
            }
        }
    }

    private func note(_ text: String) -> some View {
        Text(text)
            .font(Studio.text(11))
            .foregroundColor(Studio.mute)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var starts: [Double] { savedStarts.split(separator: ",").compactMap { Double($0) } }
    private var linesMatch: Bool { starts.count == SpokenText.lines(words).count }
    private var startsToFollow: [Double] { followsTimes && linesMatch ? starts : [] }

    /// How long the words take to say, once that's a minute or more.
    private var length: String? {
        let seconds = VoiceStudio.seconds(words, starts: startsToFollow)
        return seconds < 60 ? nil : "About \(Int((seconds / 60).rounded())) min"
    }

    private var progressLine: String {
        guard studio.spokenSeconds > 0 else { return "Getting your voice ready…" }
        if studio.playsWhenDone {
            return "\(TranscriptExporter.formatTimestamp(studio.spokenSeconds)) of about \(TranscriptExporter.formatTimestamp(studio.expectedSeconds)) made · plays when done"
        }
        return String(format: studio.isPlaying ? "Speaking… %.0f s made" : "Preparing… %.0f s made", studio.spokenSeconds)
    }

    // MARK: - Speak

    private var canSpeak: Bool {
        studio.downloaded && studio.sample != nil && studio.phase == .idle && !words.isEmpty
    }

    private var speakBar: some View {
        let speaking = studio.phase == .speaking
        return VStack(spacing: 0) {
            Rectangle().fill(Studio.rule).frame(height: 1)
            Button {
                typing = false
                if speaking { studio.stopSpeaking() } else { studio.speak(words, language: language == "auto" ? nil : language, starts: startsToFollow) }
            } label: {
                Label(speaking ? "Stop" : "Speak", systemImage: speaking ? "stop.fill" : "waveform")
                    .font(Studio.text(15, weight: .semibold))
                    .foregroundColor(canSpeak || speaking ? Studio.onAccent : Studio.mute)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 15)
                    .background(RoundedRectangle(cornerRadius: 13, style: .continuous)
                        .fill(speaking ? Studio.hot : (canSpeak ? Studio.accent : Studio.sunk)))
            }
            .buttonStyle(PressableButtonStyle())
            .disabled(!canSpeak && !speaking)
            .padding(16)
        }
        .background(Studio.bg)
    }

    // MARK: - Names

    private var languageName: String {
        VoiceModel.languages.first { $0.name == language }.map { Languages.displayName($0.code) } ?? "Auto-detect"
    }

    private static func nativeName(_ code: String) -> String {
        Locale(identifier: code).localizedString(forIdentifier: code)?.localizedCapitalized ?? code
    }
}
