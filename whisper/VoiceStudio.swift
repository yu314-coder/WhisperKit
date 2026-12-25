import AVFoundation
import Foundation
import Observation

/// The Live tab's Speak mode: the user's recorded voice, and speech made
/// with it (VoiceModel, SpeechRunner.speak).
@MainActor @Observable
final class VoiceStudio {
    static let shared = VoiceStudio()

    enum Phase: Equatable { case idle, downloading, recording, speaking }
    private(set) var phase = Phase.idle
    private(set) var downloaded = VoiceModel.isDownloaded
    private(set) var downloadProgress: Double?
    private(set) var sample = VoiceSample.load()
    /// Of the recording being made: seconds, and loudness from 0 to 1.
    private(set) var recordedSeconds = 0.0
    private(set) var level = 0.0
    /// Seconds of speech made so far.
    private(set) var spokenSeconds = 0.0
    /// The last speech made, for playing again and sharing.
    private(set) var result: URL?
    private(set) var isPlaying = false
    var message: String?

    /// The recording stops by itself here; the sentence takes about ten seconds.
    static let longestSample = 25.0
    private static let shortestSample = 4.0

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
            sample = try VoiceSample.save(words, transcript: script)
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

    func deleteSample() {
        stopPlaying()
        VoiceSample.delete()
        sample = nil
        Task { await SpeechRunner.shared.unload() }
    }

    // MARK: - Speaking

    func speak(_ text: String, language: String?) {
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
        activatePlayback()
        let stream = SpeechStream(expected: VoiceModel.seconds(text))
        stream.onFinish = { [weak self] in self?.streamEnded() }
        self.stream = stream
        work = Task {
            let made = SpokenPieces()
            do {
                try await SpeechRunner.shared.speak(text, language: language, sample: sample,
                                                    isCancelled: { GPUGate.waitUntilOpen(); return Task.isCancelled }) { audio in
                    made.append(audio)
                    Task { @MainActor in
                        guard self.stream === stream else { return }
                        self.spokenSeconds += Double(audio.count) / Double(SpokenAudio.rate)
                        stream.add(audio)
                        self.isPlaying = stream.isPlaying
                    }
                }
            } catch is CancellationError {
            } catch {
                message = "Couldn't speak: \(error.localizedDescription)"
            }
            let all = made.all
            if !all.isEmpty { result = Self.keep(all) }
            phase = .idle
            if self.stream === stream {
                stream.end()
                isPlaying = stream.isPlaying
            }
            if !visible { await SpeechRunner.shared.unload() }
        }
        #endif
    }

    /// Stops making speech; what was made is kept.
    func stopSpeaking() {
        work?.cancel()
        stream?.stop()
        stream = nil
        isPlaying = false
    }

    private static func keep(_ samples: [Float]) -> URL? {
        let stamp = Date().formatted(.verbatim("\(year: .defaultDigits)-\(month: .twoDigits)-\(day: .twoDigits) \(hour: .twoDigits(clock: .twentyFourHour, hourCycle: .zeroBased)).\(minute: .twoDigits)",
                                               timeZone: .current, calendar: .current))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("Spoken \(stamp).wav")
        do {
            try SpokenAudio.wav(samples, comment: "AI-generated speech, made with \(VoiceModel.displayName) in Whisperkit").write(to: url)
            return url
        } catch { return nil }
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

/// The audio made so far, gathered off the main actor.
private final class SpokenPieces: @unchecked Sendable {
    private var samples: [Float] = []
    private let lock = NSLock()
    func append(_ more: [Float]) { lock.withLock { samples += more } }
    var all: [Float] { lock.withLock { samples } }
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
