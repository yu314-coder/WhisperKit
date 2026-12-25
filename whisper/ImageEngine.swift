import Foundation
import Observation
import SwiftData
import UIKit
import UserNotifications
import CoreGraphics

/// A picture's size, as the models are built for it.
struct ImageSize: Hashable, Identifiable {
    let width: Int
    let height: Int
    var id: String { "\(width)x\(height)" }
    var label: String { "\(width) × \(height)" }
    var shapeName: String { width == height ? "Square" : (width > height ? "Wide" : "Tall") }
    var symbol: String { width == height ? "square" : (width > height ? "rectangle" : "rectangle.portrait") }
    /// Width to height in lowest terms, such as "3:4".
    var ratio: String {
        var (a, b) = (width, height)
        while b != 0 { (a, b) = (b, a % b) }
        return "\(width / a):\(height / a)"
    }
}

extension ImageModel {
    /// The sizes each model makes. DreamShaper and SANA-Sprint are built
    /// for one size each; FLUX.2 klein, Z-Image and Qwen-Image take any
    /// multiple of 16 (32 for Z-Image's patches), and these are the ones
    /// offered.
    var sizes: [ImageSize] {
        switch self {
        case .dreamShaper: return [ImageSize(width: 512, height: 512)]
        case .sanaSprint, .sanaSprintLarge: return [ImageSize(width: 1024, height: 1024)]
        case .fluxKlein, .zImage, .qwenImage, .qwenImageSmall, .ming:
                           return [ImageSize(width: 768, height: 768), ImageSize(width: 1024, height: 1024),
                                   ImageSize(width: 768, height: 1024), ImageSize(width: 1024, height: 768),
                                   ImageSize(width: 512, height: 512)]
        }
    }
}

/// Fetches an image model's weights and makes pictures with it.
@Observable
@MainActor
final class ImageEngine {
    enum Phase: Equatable {
        case idle
        case downloading(file: String, completed: Int, total: Int,
                         fraction: Double, received: Int64, expected: Int64)
        /// `progress` runs 0 to 1 over the whole run.
        case generating(stage: String, progress: Double = 0)
        case failed(String)
        /// The picture was made but looked sexually explicit, so it was
        /// neither shown nor saved (SafetyChecker).
        case withheld
    }

    /// Thrown by `render` for a picture the safety check keeps back.
    private struct Withheld: Error {}

    private struct SimulatorUnsupported: LocalizedError {
        let model: String
        var errorDescription: String? {
            "\(model) needs a real device: the Simulator's Metal device cannot run MLX. DreamShaper works here."
        }
    }

    private(set) var phase: Phase = .idle {
        didSet {
            reportProgressToSystem()
            if case .generating = phase { ScreenAwake.set(.picture, true) } else { ScreenAwake.set(.picture, false) }
        }
    }
    /// The picture just made, until the next run starts.
    private(set) var lastImage: SavedImage?
    /// When the picture itself started — after any download, so the timer
    /// counts the making, not the fetching.
    private(set) var startedAt: Date?
    private(set) var downloadNote: String?
    /// The rewriter's description, once written, while its picture is made.
    private(set) var rewrittenPrompt: String?

    private var work: Task<Void, Never>?
    private var backgroundJob: BackgroundWork.Job?
    private var endedInBackground = false
    /// The run whose results may still change the phase: a cancelled run's
    /// task keeps winding down for a moment, and must not touch the next.
    private var runID = UUID()
    /// Enhance prompt's last answer: making another take of the same prompt
    /// at the same shape reuses it instead of rewriting for half a minute.
    private var lastRewrite: (prompt: String, ratio: String, result: String)?

    var modelContext: ModelContext?

    var failureMessage: String? {
        if case .failed(let message) = phase { return message }
        return nil
    }

    var isBusy: Bool {
        switch phase {
        case .idle, .failed, .withheld: return false
        case .downloading, .generating: return true
        }
    }

    /// A download stops at once; a generation at its next step.
    func cancel() {
        work?.cancel()
        if case .generating(_, let progress) = phase {
            phase = .generating(stage: "Stopping", progress: progress)
        } else {
            runID = UUID()
            phase = .idle
        }
    }

    /// Clears a failure or a withheld picture's card.
    func dismissMessage() {
        if !isBusy { phase = .idle }
    }

    /// Forgets the picture on show once it has been deleted.
    func forget(_ image: SavedImage) {
        if lastImage?.id == image.id { lastImage = nil }
    }

    /// - Parameter enhance: have the prompt rewriter (PromptRewriter) turn
    ///   the prompt into a detailed description first.
    func generate(model: ImageModel, prompt: String, size: ImageSize, seed: UInt64? = nil, enhance: Bool = false) {
        guard !isBusy else { return }
        startedAt = nil
        endedInBackground = false
        lastImage = nil
        rewrittenPrompt = nil
        // A model brought as a GGUF, run with the rest of this one.
        let custom = YourModels.shared.image(for: model)
        let customRewriter = enhance ? YourModels.shared.rewriter : nil
        let id = UUID()
        runID = id
        phase = .generating(stage: "Starting", progress: 0)
        ModelMemory.makeRoomForGeneration()
        let job = BackgroundWork.shared.begin(title: "Making a picture", subtitle: Self.shortened(prompt),
                                              usesGPU: model.usesGPU || enhance, models: .pictures)
        job.onExpire = { [weak self] in
            guard let self, self.runID == id else { return }
            // A download carries on in the background session after the app
            // is suspended, and the run picks up when it's back; only the
            // making itself has to stop.
            if case .downloading = self.phase { return }
            self.endedInBackground = true
            self.cancel()
        }
        backgroundJob = job
        // One run at a time: a cancelled run may still be unpacking an
        // archive the next one would unpack too.
        let previous = work
        work = Task { [weak self] in
            await previous?.value
            guard let self else { return }
            defer { if self.runID == id { self.backgroundJob = nil } }
            var lastReport = Date.distantPast
            do {
                // The model, any files it reads from another model's folder,
                // and the picture check every model shares, as one download:
                // every file in flight at once, so all of it arrives even if
                // the app is closed partway.
                var batches: [WeightFetcher.Batch] = [
                    .init(files: model.weightFiles, directory: model.weightsDirectory,
                          expected: WeightFile.topLevelNames(model.folderFiles)),
                    .init(files: ImageModel.safetyFiles, directory: ImageModel.safetyDirectory,
                          expected: WeightFile.topLevelNames(ImageModel.safetyFiles)),
                ]
                if let borrowed = model.borrowedFiles {
                    batches.append(.init(files: borrowed.files, directory: borrowed.model.weightsDirectory,
                                         expected: WeightFile.topLevelNames(borrowed.model.folderFiles)))
                }
                if enhance {
                    // The system prompt's state, saved there on first use, stays.
                    batches.append(.init(files: ImageModel.rewriterFiles, directory: ImageModel.rewriterDirectory,
                                         expected: WeightFile.topLevelNames(ImageModel.rewriterFiles)
                                            .union([PromptRewriter.File.systemState])))
                }
                try Task.checkCancellation()
                try await WeightFetcher.fetch(batches, progress: { [weak self] update in
                    // Several times a second per file otherwise, each
                    // redrawing the tab: four a second is plenty for a bar.
                    guard let self, self.runID == id else { return }
                    let now = Date()
                    guard now.timeIntervalSince(lastReport) >= 0.25 || update.completed == update.total else { return }
                    lastReport = now
                    self.phase = .downloading(file: update.file, completed: update.completed, total: update.total,
                                              fraction: update.fraction, received: update.received,
                                              expected: update.expected)
                }, note: { [weak self] line in
                    self?.downloadNote = line
                })
                try Task.checkCancellation()
                try await self.run(model: model, prompt: prompt, size: size,
                                   seed: seed ?? UInt64.random(in: 0 ... UInt64(UInt32.max)), enhance: enhance, id: id,
                                   custom: custom, customRewriter: customRewriter)
                job.finish(success: true)
                self.notifyIfAway(title: "Your picture is ready", body: Self.shortened(prompt))
            } catch is CancellationError {
                job.finish(success: false)
                guard self.runID == id else { return }
                if self.endedInBackground {
                    self.phase = .failed("Stopped in the background — iOS needed the device's resources. Try again with the app open.")
                    self.notifyIfAway(title: "Picture stopped", body: "iOS stopped it in the background. Open Whisper to try again.")
                } else {
                    self.phase = .idle
                }
            } catch is Withheld {
                job.finish(success: true)
                guard self.runID == id else { return }
                self.phase = .withheld
                self.notifyIfAway(title: "Picture not shown", body: "It looked sexually explicit. Open Whisper to try another.")
            } catch {
                job.finish(success: false)
                guard self.runID == id else { return }
                self.phase = .failed(error.localizedDescription)
                self.notifyIfAway(title: "The picture couldn't be made", body: error.localizedDescription)
            }
        }
    }

    // MARK: - Generation

    private func run(model: ImageModel, prompt: String, size: ImageSize, seed: UInt64, enhance: Bool,
                     id: UUID, custom: ImportedModel? = nil, customRewriter: ImportedModel? = nil) async throws {
        // MLX crashes on the Simulator's Metal device (see MusicEngine);
        // DreamShaper is Core ML only and runs there, slowly.
        #if targetEnvironment(simulator)
        if model.usesGPU || enhance { throw SimulatorUnsupported(model: enhance ? "Enhance prompt" : model.displayName) }
        #endif
        phase = .generating(stage: "Starting", progress: 0.01)
        let started = Date()
        startedAt = started
        let directory = custom?.directory ?? model.weightsDirectory
        let rewriterDirectory = customRewriter?.directory ?? ImageModel.rewriterDirectory
        let flag = CancellationFlag()
        let report: @Sendable (String, Double) -> Void = { [weak self] label, progress in
            Task { @MainActor [weak self] in
                guard let self, !flag.isCancelled, self.runID == id else { return }
                self.phase = .generating(stage: label, progress: progress)
            }
        }
        // With Enhance the rewrite takes the first 7%, and the picture's own
        // stages share the rest, so the bar never runs backwards.
        let rewriteShare = enhance ? 0.07 : 0
        let imageReport: @Sendable (String, Double) -> Void = { label, progress in
            report(label, rewriteShare + (1 - rewriteShare) * progress)
        }
        let cachedRewrite = lastRewrite.flatMap { $0.prompt == prompt && $0.ratio == size.ratio ? $0.result : nil }
        let shown: @Sendable (String) -> Void = { [weak self] text in
            Task { @MainActor [weak self] in self?.rewrittenPrompt = text }
        }
        let (image, used): (CGImage, String) = try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) {
                var used = prompt
                if enhance, let cachedRewrite {
                    used = cachedRewrite
                    shown(used)
                } else if enhance {
                    // On the GPU: off screen without background GPU time it
                    // waits between tokens.
                    report("Writing a detailed prompt", 0.01)
                    used = try PromptRewriter(directory: rewriterDirectory)
                        .rewrite(prompt, ratio: size.ratio,
                                 isCancelled: { GPUGate.waitUntilOpen(); return flag.isCancelled },
                                 progress: { count in
                                     if count % 8 == 0 {
                                         report("Writing a detailed prompt · \(count) tokens", 0.01 + 0.06 * min(1, Double(count) / 450))
                                     }
                                 }).prompt
                    shown(used)
                }
                let image = try Self.render(model: model, prompt: used, size: size, seed: seed, directory: directory,
                                            isCancelled: { flag.isCancelled }, report: imageReport)
                report("Checking the picture", 0.97)
                if try SafetyChecker(directory: ImageModel.safetyDirectory).isExplicit(image) { throw Withheld() }
                return (image, used)
            }.value
        } onCancel: {
            flag.cancel()
        }
        if enhance { lastRewrite = (prompt, size.ratio, used) }
        // Saved under the prompt that made it — the rewriter's, when used —
        // so making it again gives the same picture.
        try await save(image, model: model, prompt: used, size: size, seed: seed,
                       seconds: Date().timeIntervalSince(started), name: custom?.name)
        if runID == id { phase = .idle }
    }

    /// Runs the model off the main actor and returns the picture.
    nonisolated private static func render(model: ImageModel, prompt: String, size: ImageSize, seed: UInt64,
                                           directory: URL, isCancelled: @escaping () -> Bool,
                                           report: @escaping (String, Double) -> Void) throws -> CGImage {
        let stage: (SDPipeline.Stage) -> Void = { stage in
            switch stage {
            case .loading:
                report("Loading the model — slow the first time, while iOS prepares the Neural Engine", 0.03)
            case .readingPrompt:
                report("Reading the prompt", 0.08)
            case .step(let step, let of):
                report("Painting, step \(step) of \(of)", 0.12 + 0.72 * Double(step - 1) / Double(of))
            case .decoding:
                report("Finishing the picture", 0.88)
            }
        }
        switch model {
        case .dreamShaper:
            return try SDPipeline(directory: directory).generate(prompt: prompt, seed: seed,
                                                                 isCancelled: isCancelled, progress: stage)
        case .sanaSprint, .sanaSprintLarge:
            // Gemma and the decoder's first half run on the GPU. Off screen
            // without background GPU time they wait between layers: MLX
            // would crash on a refused command buffer.
            return try SanaPipeline(directory: directory, large: model == .sanaSprintLarge).generate(prompt: prompt, seed: seed,
                                                                   isCancelled: { GPUGate.waitUntilOpen(); return isCancelled() },
                                                                   progress: stage)
        case .fluxKlein:
            // All on the GPU: off screen without background GPU time it
            // waits between blocks.
            return try FluxPipeline(directory: directory, textDirectory: ImageModel.zImage.weightsDirectory).generate(prompt: prompt, width: size.width, height: size.height,
                                                                   seed: seed,
                                                                   isCancelled: { GPUGate.waitUntilOpen(); return isCancelled() },
                                                                   progress: stage)
        case .zImage:
            return try ZImagePipeline(directory: directory).generate(prompt: prompt, width: size.width, height: size.height,
                                                                     seed: seed,
                                                                     isCancelled: { GPUGate.waitUntilOpen(); return isCancelled() },
                                                                     progress: stage)
        case .ming:
            return try MingPipeline(directory: directory).generate(prompt: prompt, width: size.width, height: size.height,
                                                                   seed: seed,
                                                                   isCancelled: { GPUGate.waitUntilOpen(); return isCancelled() },
                                                                   progress: stage)
        case .qwenImage, .qwenImageSmall:
            return try QwenImagePipeline(directory: directory, bits: model == .qwenImageSmall ? 4 : 8).generate(prompt: prompt, width: size.width,
                                                                        height: size.height, seed: seed,
                                                                        isCancelled: { GPUGate.waitUntilOpen(); return isCancelled() },
                                                                        progress: stage)
        }
    }

    private func save(_ image: CGImage, model: ImageModel, prompt: String, size: ImageSize,
                      seed: UInt64, seconds: Double, name customName: String? = nil) async throws {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = customName ?? model.displayName
        // PNG encoding takes a moment at 1024 px: off the main thread.
        let path = try await Task.detached(priority: .userInitiated) {
            try ImageFiles.save(image, prompt: trimmed, model: name)
        }.value
        let saved = SavedImage(prompt: trimmed.isEmpty ? "Untitled" : trimmed, modelName: name,
                               filePath: path, width: image.width, height: image.height,
                               seed: Int64(seed), seconds: seconds)
        if let modelContext {
            modelContext.insert(saved)
            try? modelContext.save()
        }
        lastImage = saved
    }

    // MARK: - Background

    private func reportProgressToSystem() {
        guard let backgroundJob else { return }
        switch phase {
        case .downloading(_, _, _, let fraction, _, _):
            backgroundJob.update(fraction, "Downloading the image model")
        case .generating(let stage, let progress):
            backgroundJob.update(progress, stage)
        case .idle, .failed, .withheld:
            break
        }
    }

    private func notifyIfAway(title: String, body: String) {
        guard UIApplication.shared.applicationState != .active else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil))
    }

    private static func shortened(_ text: String) -> String {
        let line = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? text
        return line.count > 60 ? String(line.prefix(57)) + "…" : line
    }
}
