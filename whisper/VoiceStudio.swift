import AVFoundation
import Foundation
import Observation

/// The Live tab's Speak mode: the user's recorded voice, and speech made
/// with it (VoiceModel, SpeechRunner.speak).
@MainActor @Observable
final class VoiceStudio {
    static let shared = VoiceStudio()

    enum Phase: Equatable { case idle, downloading, recording, speaking }
    private(set) var phase = Phase.idle {
        didSet { ScreenAwake.set(.speaking, phase == .speaking) }
    }
    private(set) var downloaded = VoiceModel.isDownloaded
    private(set) var downloadProgress: Double?
    private(set) var samples = Dictionary(uniqueKeysWithValues: VoiceTone.allCases.compactMap { tone in
        VoiceSample.load(tone).map { (tone, $0) }
    })
    /// The tone to speak in, and to record.
    var tone = VoiceTone(rawValue: UserDefaults.standard.string(forKey: "voiceTone") ?? "") ?? .usual {
        didSet { UserDefaults.standard.set(tone.rawValue, forKey: "voiceTone") }
    }
    var sample: VoiceSample? { samples[tone] }
    /// Of the recording being made: seconds, and loudness from 0 to 1.
    private(set) var recordedSeconds = 0.0
    private(set) var level = 0.0
    /// Seconds of speech made so far.
    private(set) var spokenSeconds = 0.0
    /// About how long the whole will be, in seconds.
    private(set) var expectedSeconds = 0.0
    /// Rather than while it's made: it's long, or its lines wait for their times.
    private(set) var playsWhenDone = false
    /// The last speech made, for playing again and sharing.
    private(set) var result: URL?
    private(set) var isPlaying = false
    var message: String?

    /// The recording stops by itself here; the sentence takes about ten seconds.
    static let longestSample = 25.0
    private static let shortestSample = 4.0
    /// Longer than this, speech plays from its file once made: kept ready to
    /// play as it's made, an hour of it would take 350 MB of memory.
    static let longestStream = 600.0

    @ObservationIgnored private var recorder: AVAudioRecorder?
    @ObservationIgnored private var work: Task<Void, Never>?
    @ObservationIgnored private var player: AVAudioPlayer?
    @ObservationIgnored private var playerDone: PlayerDelegate?
    @ObservationIgnored private var stream: SpeechStream?
    @ObservationIgnored private var visible = false

    // MARK: - Coming and going

    func appear() {
        visible = true
        downloaded = VoiceModel.isDownloaded
    }

    /// Hands the memory back once nothing is being said.
    func disappear() {
        visible = false
        if phase == .recording { cancelRecording() }
        stopPlaying()
        if phase == .idle { Task { await SpeechRunner.shared.unload() } }
    }

    // MARK: - The model

    func download() {
        guard phase == .idle else { return }
        phase = .downloading
        downloadProgress = 0
        message = nil
        work = Task {
            do {
                try await WeightFetcher.fetch(VoiceModel.files, into: VoiceModel.directory,
                                              expected: WeightFile.topLevelNames(VoiceModel.files),
                                              progress: { self.downloadProgress = $0.fraction }, note: { _ in })
            } catch is CancellationError {
            } catch {
                message = "The download stopped: \(error.localizedDescription) Tap Download to carry on."
            }
            downloaded = VoiceModel.isDownloaded
            phase = .idle
        }
    }

    func refreshModel() { downloaded = VoiceModel.isDownloaded }

    func deleteModel() {
        guard phase == .idle else { return }
        Task { await SpeechRunner.shared.unload() }
        try? FileManager.default.removeItem(at: VoiceModel.directory)
        downloaded = false
    }

    // MARK: - The sample

    private static let recordingURL = FileManager.default.temporaryDirectory.appendingPathComponent("voice_sample.wav")

    func record(script: String) {
        guard phase == .idle else { return }
        message = nil
        stopPlaying()
        AVAudioApplication.requestRecordPermission { granted in
            Task { @MainActor in
                guard granted else {
                    self.message = "Microphone access is off. Enable it in Settings › Whisper."
                    return
                }
                self.startRecording(script: script)
            }
        }
    }

    private func startRecording(script: String) {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
            try session.setActive(true)
            let recorder = try AVAudioRecorder(url: Self.recordingURL, settings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: SpokenAudio.rate, AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
            ])
            recorder.isMeteringEnabled = true
            guard recorder.record() else { throw CocoaError(.fileWriteUnknown) }
            self.recorder = recorder
            recordedSeconds = 0
            phase = .recording
        } catch {
            message = "Couldn't record: \(error.localizedDescription)"
            return
        }
        work = Task {
            while !Task.isCancelled, let recorder, recorder.isRecording {
                recorder.updateMeters()
                level = pow(10, Double(recorder.averagePower(forChannel: 0)) / 40)
                recordedSeconds = recorder.currentTime
                if recordedSeconds >= Self.longestSample { finishRecording(script: script); return }
                try? await Task.sleep(for: .milliseconds(80))
            }
        }
    }

    func finishRecording(script: String) {
        guard phase == .recording else { return }
        endRecording()
        do {
            let words = SpokenAudio.trimmed(try SpokenAudio.samples(of: Self.recordingURL))
            guard Double(words.count) / Double(SpokenAudio.rate) >= Self.shortestSample else {
                message = "That was too short or too quiet. Hold the device a little closer and read the whole sentence."
                return
            }
            samples[tone] = try VoiceSample.save(words, transcript: script, tone: tone)
        } catch {
            message = "The recording couldn't be kept: \(error.localizedDescription)"
        }
        try? FileManager.default.removeItem(at: Self.recordingURL)
    }

    func cancelRecording() {
        endRecording()
        try? FileManager.default.removeItem(at: Self.recordingURL)
    }

    private func endRecording() {
        recorder?.stop()
        recorder = nil
        work?.cancel()
        level = 0
        phase = .idle
        releaseAudio()
    }

    func deleteSamples(_ tones: [VoiceTone]) {
        stopPlaying()
        for tone in tones {
            VoiceSample.delete(tone)
            samples[tone] = nil
        }
        Task { await SpeechRunner.shared.unload() }
    }

    // MARK: - Speaking

    /// - Parameter starts: when to say each line, in seconds; empty to say them one after another.
    func speak(_ text: String, language: String?, starts: [Double] = []) {
        guard phase == .idle, let sample else { return }
        #if targetEnvironment(simulator)
        message = "Speaking needs a real device: the Simulator's GPU can't run it."
        #else
        message = nil
        stopPlaying()
        result = nil
        spokenSeconds = 0
        phase = .speaking
        // Whisper, if it's loaded in the Transcribe tab, lets go of its memory.
        NotificationCenter.default.post(name: ModelMemory.releaseTranscription, object: nil)
        expectedSeconds = Self.seconds(text, starts: starts)
        playsWhenDone = !starts.isEmpty || expectedSeconds > Self.longestStream
        let stream = playsWhenDone ? nil : SpeechStream(expected: expectedSeconds)
        if stream != nil { activatePlayback() }
        stream?.onFinish = { [weak self] in self?.streamEnded() }
        self.stream = stream
        work = Task {
            var made: SpokenFile?
            do {
                let file = try SpokenFile(Self.newFile())
                made = file
                try await SpeechRunner.shared.speak(text, language: language, starts: starts, sample: sample,
                                                    isCancelled: { GPUGate.waitUntilOpen(); return Task.isCancelled }) { audio in
                    file.append(audio)
                    Task { @MainActor in
                        guard self.stream === stream else { return }
                        self.spokenSeconds += Double(audio.count) / Double(SpokenAudio.rate)
                        guard let stream else { return }
                        stream.add(audio)
                        self.isPlaying = stream.isPlaying
                    }
                }
            } catch is CancellationError {
            } catch {
                message = "Couldn't speak: \(error.localizedDescription)"
            }
            do { result = try made?.finish() } catch {
                message = "The speech couldn't be saved: \(error.localizedDescription)"
            }
            phase = .idle
            if let stream, self.stream === stream {
                stream.end()
                isPlaying = stream.isPlaying
            }
            if stream == nil, visible, !Task.isCancelled, let result { play(result) }
            if !visible { await SpeechRunner.shared.unload() }
        }
        #endif
    }

    /// About how long `text` takes to say, in seconds.
    static func seconds(_ text: String, starts: [Double]) -> Double {
        guard let last = starts.last else { return VoiceModel.seconds(text) }
        return last + VoiceModel.seconds(SpokenText.lines(text).last ?? "")
    }

    /// Stops making speech; what was made is kept.
    func stopSpeaking() {
        work?.cancel()
        stream?.stop()
        stream = nil
        isPlaying = false
    }

    private static func newFile() -> URL {
        let stamp = Date().formatted(.verbatim("\(year: .defaultDigits)-\(month: .twoDigits)-\(day: .twoDigits) \(hour: .twoDigits(clock: .twentyFourHour, hourCycle: .zeroBased)).\(minute: .twoDigits)",
                                               timeZone: .current, calendar: .current))
        return FileManager.default.temporaryDirectory.appendingPathComponent("Spoken \(stamp).wav")
    }

    // MARK: - Playing

    func play(_ url: URL) {
        stopPlaying()
        activatePlayback()
        guard let player = try? AVAudioPlayer(contentsOf: url) else { return }
        let done = PlayerDelegate { [weak self] in self?.stopPlaying() }
        player.delegate = done
        (self.player, playerDone) = (player, done)
        player.play()
        isPlaying = true
    }

    func stopPlaying() {
        guard isPlaying || stream != nil else { return }
        player?.stop()
        player = nil
        stream?.stop()
        stream = nil
        isPlaying = false
        releaseAudio()
    }

    private func streamEnded() {
        stream = nil
        isPlaying = false
        releaseAudio()
    }

    private func activatePlayback() {
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
        try? AVAudioSession.sharedInstance().setActive(true)
    }

    private func releaseAudio() {
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}

private final class PlayerDelegate: NSObject, AVAudioPlayerDelegate {
    private let done: @MainActor () -> Void
    init(done: @escaping @MainActor () -> Void) { self.done = done }
    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in done() }
    }
}

/// The audio made so far, written to its WAV file as it comes, off the main actor.
final class SpokenFile: @unchecked Sendable {
    private let url: URL
    private let handle: FileHandle
    private let headerBytes: Int
    private var soundBytes = 0
    private var failure: Error?
    private let lock = NSLock()

    init(_ url: URL) throws {
        let header = SpokenAudio.wav([], comment: "AI-generated speech, made with \(VoiceModel.displayName) in Whisperkit")
        try header.write(to: url)
        (self.url, headerBytes) = (url, header.count)
        handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
    }

    func append(_ samples: [Float]) {
        lock.withLock {
            guard failure == nil else { return }
            let sound = SpokenAudio.sixteenBit(samples)
            do {
                try handle.write(contentsOf: sound)
                soundBytes += sound.count
            } catch { failure = error }
        }
    }

    /// Fills in the lengths the header left open. Nil, and no file, if nothing was made.
    func finish() throws -> URL? {
        try lock.withLock {
            defer { try? handle.close() }
            guard soundBytes > 0 else {
                try? FileManager.default.removeItem(at: url)
                if let failure { throw failure }
                return nil
            }
            // The file's length without "RIFF" and this number; then the sound's, last in the header.
            for (offset, length) in [(4, headerBytes - 8 + soundBytes), (headerBytes - 4, soundBytes)] {
                try handle.seek(toOffset: UInt64(offset))
                try handle.write(contentsOf: withUnsafeBytes(of: UInt32(length).littleEndian) { Data($0) })
            }
            if let failure { throw failure }
            return url
        }
    }
}

/// Plays speech while it is still being made.
///
/// Where the device makes it slower than it is said, playing from the first
/// second would stutter. So it waits until, at the speed seen so far, the
/// rest will be ready before it's needed.
@MainActor
final class SpeechStream {
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: Double(SpokenAudio.rate), channels: 1)!
    /// About how long the whole will be, in seconds.
    private let expected: Double
    private var made = 0.0
    private var firstAt: Date?
    private var firstSeconds = 0.0
    private var queued = 0
    private var ended = false
    private(set) var isPlaying = false
    var onFinish: (() -> Void)?

    init(expected: Double) {
        self.expected = expected
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: format)
    }

    func add(_ samples: [Float]) {
        guard !samples.isEmpty, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buffer.frameLength = buffer.frameCapacity
        samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        queued += 1
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor in self?.played() }
        }
        let seconds = Double(samples.count) / format.sampleRate
        made += seconds
        if let firstAt {
            if !isPlaying, Self.canStart(made: made, sinceFirst: made - firstSeconds, took: Date().timeIntervalSince(firstAt), expected: expected) {
                start()
            }
        } else {
            firstAt = Date()
            firstSeconds = seconds
        }
    }

    /// - Parameters:
    ///   - sinceFirst: seconds of speech made after the first piece, in `took` seconds.
    nonisolated static func canStart(made: Double, sinceFirst: Double, took: Double, expected: Double) -> Bool {
        guard sinceFirst > 0, took > 0 else { return false }
        // A little slower than seen, since the speed varies.
        let speed = sinceFirst / took / 1.15
        let left = max(expected - made, 0)
        return left / speed <= made + left
    }

    /// Nothing more is coming.
    func end() {
        ended = true
        if queued == 0 { finish() } else if !isPlaying { start() }
    }

    func stop() {
        onFinish = nil
        node.stop()
        engine.stop()
        isPlaying = false
    }

    private func start() {
        do {
            try engine.start()
            node.play()
            isPlaying = true
        } catch { finish() }
    }

    private func played() {
        queued -= 1
        if ended, queued == 0 { finish() }
    }

    private func finish() {
        let done = onFinish
        stop()
        done?()
    }
}
