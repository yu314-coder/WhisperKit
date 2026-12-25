import SwiftUI
import SwiftData
import WhisperKit
import UniformTypeIdentifiers
import PhotosUI
import Charts
import Metal
import AVFoundation
import UserNotifications
import ActivityKit
import BackgroundTasks

struct ContentView: View {
    // MARK: - State Properties
    @Environment(\.modelContext) private var modelContext
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass

    /// Recent work, surfaced on the idle page. On iPad the single column left
    /// most of the screen empty; showing the library's most recent entries
    /// gives the page something to be.
    /// Only the 14 the rail shows: the whole library, full text and
    /// waveforms included, used to load here for a count.
    @Query(ContentView.recentFetch) private var recentTranscripts: [SavedTranscript]
    @State private var transcriptCount = 0
    @AppStorage("didBackfillWaveforms") private var didBackfillWaveforms = false

    private static var recentFetch: FetchDescriptor<SavedTranscript> {
        var fetch = FetchDescriptor<SavedTranscript>(sortBy: [SortDescriptor(\.createdAt, order: .reverse)])
        fetch.fetchLimit = 14
        return fetch
    }
    @State private var quickOpenTranscript: SavedTranscript?
    /// The finished transcript open in Speech analysis.
    @State private var analysisRecord: SavedTranscript?

    /// Sampling model. Isolated from ContentView's own state so its 1 Hz tick
    /// redraws only the meter, not the whole screen.
    @State private var monitor = SystemMonitor()

    /// In-flight model download/load. Held so selecting another model can
    /// cancel it instead of leaving two WhisperKit inits racing for the same
    /// `whisperKit` slot.
    @State private var modelPrepTask: Task<Void, Never>?
    @State private var isPreparingModel = false
    /// Which variant the in-flight preparation is for, so tapping the same
    /// model again doesn't cancel and restart a download that's already going.
    @State private var preparingVariant: WhisperModel?
    /// Guards the one-shot launch work in `.onAppear`, which SwiftUI calls
    /// again every time a sheet closes.
    @State private var didRunLaunchSetup = false
    /// 0...1 while downloading; nil once we're loading into the Neural Engine
    /// (that phase reports no progress).
    @State private var downloadProgress: Double?
    /// True while Core ML is specialising the model for this chip — the
    /// one-time cost that used to land on the user's first recording.
    @State private var isOptimizingModel = false

    /// Variants already specialised on this device. Core ML caches the
    /// specialised model outside the app and evicts that cache on OS updates,
    /// so the record is keyed by OS build as well as variant.
    @AppStorage("prewarmedVariants") private var prewarmedVariantsRaw: String = ""
    /// Guards the one-time repair of segments written by 1.1 (1)–(4).
    @AppStorage("didSanitiseStoredSegments") private var didSanitiseStoredSegments = false

    /// Which processor Core ML runs the model on. Defaults to Automatic: the
    /// GPU skips the Neural Engine's one-time "specialisation" compile, which
    /// made the first load take minutes even on an M3, but rebuilds its graph
    /// on every launch; Automatic starts there and moves to the Neural Engine
    /// once that compile is done. (Before Automatic the default was the GPU,
    /// and anyone who never chose kept no stored value, so they move too.)
    @AppStorage("computeMode") private var computeModeRaw: String = ComputeMode.automatic.rawValue
    private var computeMode: ComputeMode {
        get { ComputeMode(rawValue: computeModeRaw) ?? .automatic }
        nonmutating set { computeModeRaw = newValue.rawValue }
    }
    /// What the loaded model runs on, and what the load in progress will:
    /// under Automatic they can differ from what `effectiveMode` says now.
    @State private var loadedComputeMode: ComputeMode = .gpu
    @State private var preparingMode: ComputeMode = .gpu

    /// Set across a model load and cleared when it settles. Finding it still
    /// set at launch means the previous load never finished — the app was
    /// killed part-way, which on iOS almost always means it was jetsammed for
    /// memory while Core ML specialised the model.
    @AppStorage("modelLoadInFlight") private var modelLoadInFlight = false
    /// Which model `modelLoadInFlight` refers to. Empty on installs that set
    /// the flag before this existed; those are read as the selected model.
    @AppStorage("modelLoadInFlightVariant") private var modelLoadInFlightVariant = ""
    /// A model the app was terminated while loading. It is not loaded again
    /// automatically until a load of it completes — see `checkModelStatus()`.
    @AppStorage("crashedModelVariant") private var crashedModelVariant = ""
    /// Models whose folder is known to be complete, so they may load
    /// straight from it; see `attemptModelPreparation`.
    @AppStorage("verifiedWhisperModels") private var verifiedModels = ""
    /// How long the last model load took, and where the time went — shown in
    /// the model sheet, to find what makes opening the app slow on a device.
    @AppStorage("lastModelLoadReport") private var lastLoadReport = ""
    /// A load that was in flight when the app went to the background. The
    /// persisted flag is lowered for as long as the app is away and raised
    /// again on return if the load is still going; see
    /// `handleScenePhaseChange`.
    @State private var loadAwayFromScreen: String?
    // Previous tick counters for instantaneous CPU & task time deltas.
    // Without this baseline the sampler returns the cumulative since-boot
    // average, which is nearly constant — making the chart look frozen.
    @State private var showLibrary: Bool = false
    @State private var showModelPicker: Bool = false
    @State private var showLanguagePicker: Bool = false
    @State private var lastTranscriptionResults: [TranscriptionResult] = []
    @State private var showModelDetails: Bool = false
    @State private var detectedLanguageCode: String? = nil
    /// The transcript body only — clean text, no decoration. Metadata lives in
    /// `transcriptMeta` and failures in `errorMessage`, so this is always
    /// exactly what the user would want to copy or export.
    @State private var transcript: String = ""
    @State private var transcriptMeta: TranscriptMeta? = nil
    /// Envelope of the audio just transcribed, so the result screen shows the
    /// same waveform the library will.
    @State private var transcriptWaveform: [Float]? = nil
    /// 0...1 while the source file is being decoded to PCM. The decode is the
    /// longest phase for a big import and the only one that can say how far
    /// along it is.
    @State private var conversionProgress: Double? = nil
    /// The record just written for this run. Held so the result screen can show
    /// real segments and play the audio back, rather than only flat text.
    @State private var currentTranscript: SavedTranscript?
    /// Held, not observed: its playhead moves ten times a second, and only
    /// the transport and the segment list (ResultTransport,
    /// ResultSegmentList) need to redraw for it — not this whole screen.
    @State private var resultPlayer = TranscriptPlayer()
    /// Whisper was let go for music or a picture; load it again when shown.
    @State private var releasedForGeneration = false
    @State private var errorMessage: String? = nil
    @State private var streamingTranscript: String = ""
    @State private var isProcessing = false
    @State private var isModelLoaded = false
    @AppStorage("selectedModel") private var selectedModelRaw: String = WhisperModel.turbo.rawValue
    private var selectedModel: WhisperModel {
        get { WhisperModel.migrating(selectedModelRaw) ?? .turbo }
        nonmutating set { selectedModelRaw = newValue.rawValue }
    }
    @State private var downloadStatus: [WhisperModel: Bool] = [:]
    /// Whisper, or one of the other engines (SpeechEngine); for Whisper,
    /// `selectedModel` says which.
    @AppStorage("speechEngine") private var speechEngineRaw: String = SpeechEngine.whisper.rawValue
    private var speechEngine: SpeechEngine {
        // Nemotron moved to the Live tab; a choice of it from before stays Whisper here.
        let engine = SpeechEngine(rawValue: speechEngineRaw) ?? .whisper
        return SpeechEngine.forFiles.contains(engine) ? engine : .whisper
    }
    /// What transcribes, by name: the Whisper model, or the engine.
    private var engineName: String { speechEngine == .whisper ? selectedModel.displayName : speechEngine.displayName }
    private var engineSizeLabel: String { speechEngine == .whisper ? selectedModel.sizeLabel : speechEngine.sizeLabel }
    private var engineDownloaded: Bool {
        speechEngine == .whisper ? (downloadStatus[selectedModel] ?? false) : (engineOnDevice[speechEngine] ?? false)
    }
    /// Whether each of those engines' files are in place: read from disk on
    /// changes, not on every redraw.
    @State private var engineOnDevice: [SpeechEngine: Bool] = [:]

    private func refreshEngines() {
        for engine in SpeechEngine.forFiles { engineOnDevice[engine] = engine.isDownloaded }
    }
    @State private var showingFilePicker = false
    @State private var showLinkSheet = false
    /// Files shared to the app from elsewhere; see `takeIncomingFile`.
    @State private var incoming = IncomingMedia.shared
    @State private var statusMessage = ""
    @State private var selectedPhotoItem: PhotosPickerItem?
    @AppStorage("selectedLanguage") private var selectedLanguage: String = "auto"
    @State private var languageQuery = ""
    @State private var transcriptionProgress: Double = 0.0
    @State private var currentSegment: Int = 0
    @State private var totalSegments: Int = 0
    @State private var showCopySuccess = false
    
    // TQDM-style progress tracking
    @State private var processStartTime: Date?
    @State private var estimatedTotalTime: TimeInterval = 0
    @State private var segmentsPerSecond: Double = 0
    @State private var lastProgressUpdate: Date?
    
    // MARK: - WhisperKit
    @State private var whisperKit: WhisperKit?
    
    // Real-time monitoring
    
    // Background handling
    @Environment(\.scenePhase) private var scenePhase
    /// Keeps a transcription going when the app is left; see `BackgroundWork`.
    @State private var transcriptionJob: BackgroundWork.Job?
    
    // Live Activity
    @State private var currentActivity: Activity<TranscriptionAttributes>?
    @State private var activeTranscriptionID: String?

    // Audio recording
    @State private var micRecorder: MicRecorder?
    @AppStorage(TranslationDisplay.storageKey) private var translationDisplayRaw = TranslationDisplay.both.rawValue
    private var translationDisplay: TranslationDisplay { TranslationDisplay(rawValue: translationDisplayRaw) ?? .both }
    @State private var isRecording = false
    @State private var recordingURL: URL?
    @State private var recordingStartTime: Date?
    
    // MARK: - Transcript Result Metadata

    /// Structured stats for a finished run. These used to be interpolated into
    /// the transcript string itself, which made the on-screen text impossible
    /// to copy or restyle without the decoration coming along.
    struct TranscriptMeta {
        var detectedLanguage: String?
        var selectedLanguageName: String
        var audioDuration: Double
        var processingTime: Double
        var modelName: String
        var segmentCount: Int

        /// Seconds of audio handled per second of wall clock.
        var realtimeFactor: Double? {
            guard processingTime > 0, audioDuration > 0 else { return nil }
            return audioDuration / processingTime
        }
    }

    // MARK: - Models
    //
    // All four are Argmax's quantized CoreML builds. The previous lineup used
    // unquantized variants whose advertised sizes were badly wrong — "Large V3
    // Turbo • ~950MB" actually pulled 3.2 GB, and "Medium • ~750MB" pulled
    // 1.5 GB. Sizes below are measured from the model repo.
    //
    // Base and Medium are gone. Small-quantized beats base outright at a
    // similar size (base is close to unusable for Chinese), and the quantized
    // large-v3-turbo beats medium at *less than half* medium's download.
    enum WhisperModel: String, CaseIterable {
        case small        = "openai_whisper-small_216MB"
        case turbo        = "openai_whisper-large-v3-v20240930_turbo_632MB"
        case largeV3      = "openai_whisper-large-v3_947MB"
        case largeV3Turbo = "openai_whisper-large-v3_turbo_954MB"

        var displayName: String {
            switch self {
            case .small:        return "Small"
            case .turbo:        return "Turbo"
            case .largeV3:      return "Large V3"
            case .largeV3Turbo: return "Large V3 Turbo"
            }
        }

        /// Measured download size of the model folder, in megabytes.
        var sizeMB: Int {
            switch self {
            case .small:        return 217
            case .turbo:        return 646
            case .largeV3:      return 948
            case .largeV3Turbo: return 1053
            }
        }

        /// Whether this model's audio encoder is too big for a phone GPU.
        ///
        /// Turbo (646 MB) and up terminate the app on iPhone when Core ML is
        /// asked to host them on the GPU; the same models run on the Neural
        /// Engine on iPhone, and on the GPU on iPad. Small is fine either way.
        var exceedsPhoneGPU: Bool { sizeMB >= 600 }

        var sizeLabel: String {
            sizeMB >= 1000
                ? String(format: "%.1f GB", Double(sizeMB) / 1000)
                : "\(sizeMB) MB"
        }

        var tagline: String {
            switch self {
            case .small:        return "Fastest"
            case .turbo:        return "Recommended"
            case .largeV3:      return "Best quality"
            case .largeV3Turbo: return "Best overall"
            }
        }

        var description: String { "\(tagline) • \(sizeLabel)" }

        /// Maps a previously stored raw value onto the current lineup, so an
        /// upgrade doesn't silently reset the user to the default.
        static func migrating(_ raw: String) -> WhisperModel? {
            if let exact = WhisperModel(rawValue: raw) { return exact }
            switch raw {
            case "openai_whisper-base", "openai_whisper-tiny",
                 "openai_whisper-small":                       return .small
            case "openai_whisper-medium":                      return .turbo
            case "openai_whisper-large-v3":                    return .largeV3
            case "openai_whisper-large-v3_turbo":              return .largeV3Turbo
            default:                                           return nil
            }
        }
    }

    // MARK: - Languages
    /// Auto-detect, then all of Whisper's languages by English name. Eleven
    /// were offered before, under a heading promising 99; the model itself
    /// always knew the rest.
    ///
    /// Static because resolving a hundred native names through `Locale` is
    /// not free, and SwiftUI re-creates this view far more often than the
    /// list changes.
    private static let languageOptions: [(code: String, name: String)] =
        [("auto", "🌍 Auto Detect")]
        + Languages.sortedByName(Languages.whisperCodes + [Languages.traditionalChinese])
            // Whisper writes Chinese in simplified characters; with the
            // traditional choice beside it, this one says so.
            .map { ($0, $0 == "zh" ? "Chinese (Simplified) (简体中文)" : Languages.displayName($0)) }

    /// Whether finished text is converted to traditional characters.
    private var writesTraditionalChinese: Bool { selectedLanguage == Languages.traditionalChinese }

    /// Transcribed text in the script the user chose.
    private func inChosenScript(_ text: String) -> String {
        writesTraditionalChinese ? Languages.traditional(text) : text
    }

    var supportedLanguages: [(code: String, name: String)] { Self.languageOptions }
    
    var body: some View {
        editorialLayout
            // A loaded model is several hundred megabytes that nothing is using
            // between transcriptions. Handing it back when iOS asks is the
            // difference between reloading it later and being killed now; it
            // reloads on the next transcription anyway.
            .onReceive(NotificationCenter.default.publisher(
                for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                guard !isProcessing, !isRecording, !isPreparingModel else { return }
                if speechEngine != .whisper {
                    // Its runner loads it again by itself, in seconds, when next used.
                    Task { await SpeechRunner.shared.unload() }
                    return
                }
                whisperKit = nil
                isModelLoaded = false
            }
            .animation(.spring(response: 0.45, dampingFraction: 0.85), value: isProcessing)
            .animation(.spring(response: 0.45, dampingFraction: 0.85), value: isModelLoaded)
            .animation(.spring(response: 0.45, dampingFraction: 0.85), value: isRecording)
            // .page rather than the default form sheet: on a 13" iPad the
            // default is a small panel marooned in a dimmed screen, which
            // wastes most of the display for content that wants the room.
            // No effect in compact width, where sheets are already full width.
            .sheet(isPresented: $showLibrary) {
                TranscriptLibraryView()
                    .presentationSizing(.page)
            }
            // "Transcribe" on audio waiting in the Library.
            .onChange(of: PendingAudio.shared.retryRequest) { _, url in
                guard let url else { return }
                PendingAudio.shared.retryRequest = nil
                guard !isProcessing, !isRecording else { return }
                Task { await importAndTranscribeFile(from: url) }
            }
            .sheet(item: $quickOpenTranscript) { t in
                NavigationStack {
                    TranscriptDetailView(transcript: t)
                }
                .presentationSizing(.page)
            }
            .sheet(item: $analysisRecord) { record in
                // A moment tapped there closes it and plays from that moment.
                SpeechAnalysisView(transcript: record, onSeek: resultPlayer.duration > 0 ? { seconds in
                    analysisRecord = nil
                    resultPlayer.seek(to: seconds)
                    resultPlayer.play()
                } : nil)
                .presentationSizing(.page)
            }
        .fileImporter(
            isPresented: $showingFilePicker,
            allowedContentTypes: [.audio, .movie, .mpeg4Movie, .quickTimeMovie, .mpeg4Audio],
            allowsMultipleSelection: false
        ) { result in
            handleFileImport(result)
        }
        .sheet(isPresented: $showLinkSheet) {
            LinkImportSheet { file in
                Task {
                    await importAndTranscribeFile(from: file)
                    try? FileManager.default.removeItem(at: file)
                }
            }
            .presentationDetents([.medium, .large])
        }
        .onChange(of: incoming.file) { _, _ in takeIncomingFile() }
        .onChange(of: isModelLoaded) { _, _ in takeIncomingFile() }
        .onChange(of: isProcessing) { _, processing in
            if !processing {
                transcriptionJob?.finish(success: errorMessage == nil)
                transcriptionJob = nil
            }
            takeIncomingFile()
        }
        .onReceive(NotificationCenter.default.publisher(for: ModelMemory.releaseTranscription)) { _ in
            guard speechEngine == .whisper, whisperKit != nil,
                  !isProcessing, !isRecording, !isPreparingModel else { return }
            whisperKit = nil
            isModelLoaded = false
            releasedForGeneration = true
        }
        .onReceive(NotificationCenter.default.publisher(for: StoredModels.changed)) { _ in forgetDeletedModels() }
        .onAppear {
            // Fires again whenever a sheet is dismissed, so everything here
            // must be safe to repeat.
            transcriptCount = (try? modelContext.fetchCount(FetchDescriptor<SavedTranscript>())) ?? recentTranscripts.count
            if releasedForGeneration {
                releasedForGeneration = false
                checkModelStatus()
            }
            guard !didRunLaunchSetup else { return }
            didRunLaunchSetup = true

            // Start the model loading first — it is the long pole on launch.
            // The one-time maintenance below walks every stored segment, which
            // on a large library is slow enough to visibly delay it.
            checkModelStatus()
            #if DEBUG
            // Testing downloads unattended: `-DebugDownloadModel <variant>`.
            if let raw = UserDefaults.standard.string(forKey: "DebugDownloadModel"),
               let model = WhisperModel(rawValue: raw) {
                selectedModel = model
                prepareModel(model)
                // With `-DebugTranscribeFile <path>`: that file through Whisper
                // once the model is in (screenshots in the Simulator).
                if UserDefaults.standard.string(forKey: "DebugSpeechEngine") == nil,
                   let path = UserDefaults.standard.string(forKey: "DebugTranscribeFile") {
                    Task {
                        _ = await modelPrepTask?.value
                        let copy = FileManager.default.temporaryDirectory.appendingPathComponent(URL(fileURLWithPath: path).lastPathComponent)
                        try? FileManager.default.removeItem(at: copy)
                        try? FileManager.default.copyItem(at: URL(fileURLWithPath: path), to: copy)
                        await importAndTranscribeFile(from: copy)
                        print("DebugTranscribeFile: \(currentTranscript?.segments.count ?? -1) segments; error: \(errorMessage ?? "none")")
                        // `-DebugOpenAnalysis YES`: then Speech analysis, for screenshots.
                        if UserDefaults.standard.bool(forKey: "DebugOpenAnalysis") { analysisRecord = currentTranscript }
                    }
                }
            }
            // `-DebugSpeechEngine canary-1b-v2`, then
            // `-DebugTranscribeFile <path>` once it's loaded: an MLX engine
            // end to end, download included.
            if let raw = UserDefaults.standard.string(forKey: "DebugSpeechEngine"),
               let engine = SpeechEngine(rawValue: raw), SpeechEngine.forFiles.contains(engine) {
                selectEngine(engine)
                if let path = UserDefaults.standard.string(forKey: "DebugTranscribeFile") {
                    Task {
                        _ = await modelPrepTask?.value
                        print("DebugSpeechEngine: \(engine.displayName) loaded: \(isModelLoaded)")
                        let copy = FileManager.default.temporaryDirectory.appendingPathComponent(URL(fileURLWithPath: path).lastPathComponent)
                        try? FileManager.default.removeItem(at: copy)
                        try? FileManager.default.copyItem(at: URL(fileURLWithPath: path), to: copy)
                        await importAndTranscribeFile(from: copy)
                        print("DebugTranscribeFile: \(currentTranscript?.segments.count ?? -1) segments; error: \(errorMessage ?? "none")")
                        for segment in (currentTranscript?.segments ?? []).sorted(by: { $0.startTime < $1.startTime }).prefix(3) {
                            print(String(format: "  %.2f-%.2f %@", segment.startTime, segment.endTime, segment.text))
                        }
                    }
                }
            }
            // `-DebugOpenAnalysis YES` alone: the newest transcript's Speech analysis.
            if UserDefaults.standard.bool(forKey: "DebugOpenAnalysis"),
               UserDefaults.standard.string(forKey: "DebugTranscribeFile") == nil {
                Task {
                    try? await Task.sleep(for: .seconds(1))
                    analysisRecord = recentTranscripts.first
                }
            }
            // `-DebugOpenLibrary YES`: the Library, for screenshots.
            if UserDefaults.standard.bool(forKey: "DebugOpenLibrary") {
                Task {
                    try? await Task.sleep(for: .seconds(1))
                    showLibrary = true
                }
            }
            // `-DebugRetryPending YES`: what the Library's Transcribe button
            // does, on the newest audio waiting there, once the model is in.
            if UserDefaults.standard.bool(forKey: "DebugRetryPending") {
                Task {
                    _ = await modelPrepTask?.value
                    PendingAudio.shared.refresh()
                    print("DebugRetryPending: \(PendingAudio.shared.items.map(\.name))")
                    PendingAudio.shared.retryRequest = PendingAudio.shared.items.first?.url
                }
            }
            // `-DebugImportLink <https URL>`: what the link sheet does.
            if let raw = UserDefaults.standard.string(forKey: "DebugImportLink"), let link = URL(string: raw) {
                Task {
                    do {
                        let file = try await MediaLink.download(link) { _ in }
                        let size = (try? file.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
                        print("DebugImportLink: \(file.lastPathComponent), \(size) bytes")
                        await importAndTranscribeFile(from: file)
                        try? FileManager.default.removeItem(at: file)
                    } catch {
                        print("DebugImportLink failed: \(error.localizedDescription)")
                    }
                }
            }
            #endif
            Task { @MainActor in
                removeRetiredModelDownloads()
                sanitiseStoredSegmentsIfNeeded()
                PendingAudio.recoverLeftovers(imports: getImportsDirectory())
                PendingAudio.shared.refresh()
                #if DEBUG
                createDebugFiles()
                #endif
                await backfillWaveformsIfNeeded()
            }
            #if DEBUG
            monitor.initializeGPUMonitoring()   // only names the GPU in the debug file
            #endif
            monitor.onSample = {
                if isProcessing && scenePhase == .background {
                    updateLiveActivity()
                }
            }
            cleanupStaleActivities()
        }
        .onDisappear {
            monitor.stopSystemMonitoring()
            endLiveActivity()

            // Clean up all activities when view disappears
            if #available(iOS 16.2, *) {
                Task {
                    for activity in Activity<TranscriptionAttributes>.activities {
                        await activity.end(nil, dismissalPolicy: .immediate)
                    }
                }
            }
        }
        .onChange(of: scenePhase) { oldPhase, newPhase in
            handleScenePhaseChange(oldPhase: oldPhase, newPhase: newPhase)
        }
    }

    // MARK: - Palette
    //
    // The warm-paper tokens now resolve to the Studio system (StudioTheme.swift).
    // Kept as `paper*` aliases rather than renamed at 100+ call sites: the roles
    // map one-to-one, and a mechanical rename would have buried the actual
    // design changes in the diff.

    static let paperBG = Studio.bg
    static let paperInk = Studio.ink
    static let paperMute = Studio.mute
    static let paperRule = Studio.rule
    static let paperAccent = Studio.accent
    /// Was a pale terracotta wash; now a tint of the blue accent.
    static let paperAccentSoft = Studio.accent.opacity(0.16)
    static let paperCard = Studio.panel

    // MARK: - Adaptive metrics (compact iPhone vs regular iPad)

    /// True on iPad and in wide multitasking splits. Driven by size class, not
    /// idiom, so a Slide Over pane correctly gets the compact layout.
    private var isRegularWidth: Bool { horizontalSizeClass == .regular }

    /// Measure cap for the reading column. Serif body text gets hard to track
    /// past ~75 characters a line, so on iPad the page stays a centered column
    /// instead of stretching to a 13" bezel.
    private var contentMeasure: CGFloat { isRegularWidth ? 720 : .infinity }

    /// Outer gutter — wider on iPad to keep the column off the edges.
    private var gutter: CGFloat { isRegularWidth ? 40 : 22 }

    /// Body type scales up slightly on the larger canvas.
    private var bodyTextSize: CGFloat { isRegularWidth ? 21 : 19 }

    /// Capturing audio needs no model — only transcribing does. Loading a model
    /// takes real time on every launch (the weights live in memory, so it can't
    /// be skipped), and gating the record button on it made the app unusable
    /// for that whole window. Record now, transcribe when the model arrives.
    private var canCapture: Bool { isModelLoaded || isPreparingModel }

    // MARK: - Editorial / Paper Layout
    var editorialLayout: some View {
        ZStack {
            Self.paperBG.ignoresSafeArea()
            HStack(spacing: 0) {
                // The rail is the point of the iPad layout: past sessions stay
                // one tap away instead of behind a sheet. Compact width has no
                // room for it and keeps the library button.
                if isRegularWidth {
                    sessionsRail
                    Rectangle().fill(Self.paperRule).frame(width: 1)
                }
                VStack(spacing: 0) {
                    editorialTopBar
                    editorialTranscriptCanvas
                    editorialControlBar
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .sheet(isPresented: $showModelPicker) {
            modelPickerSheet
                .presentationSizing(.page)
        }
        .sheet(isPresented: $showLanguagePicker) {
            languagePickerSheet
                .presentationSizing(.page)
        }
    }

    /// Persistent session list, iPad only.
    var sessionsRail: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "waveform")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundColor(Studio.accent)
                Text("whisper")
                    .font(Studio.mono(13, weight: .semibold))
                    .foregroundColor(Studio.ink)
                Spacer()
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 15)
            .overlay(alignment: .bottom) { Rectangle().fill(Self.paperRule).frame(height: 1) }

            HStack {
                StudioLabel(text: "Sessions")
                Spacer()
                if !recentTranscripts.isEmpty {
                    Button { showLibrary = true } label: {
                        Text("All \(transcriptCount)")
                            .font(Studio.mono(9, weight: .semibold))
                            .foregroundColor(Studio.accent)
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.top, 14)
            .padding(.bottom, 7)

            ScrollView {
                LazyVStack(spacing: 1) {
                    ForEach(recentTranscripts.prefix(14)) { t in
                        Button { quickOpenTranscript = t } label: { railRow(t) }
                            .buttonStyle(PressableButtonStyle())
                    }
                }
                .padding(.horizontal, 8)
            }

            Spacer(minLength: 0)

            VStack(alignment: .leading, spacing: 7) {
                StudioLabel(text: "Engine")
                HStack(spacing: 7) {
                    Circle()
                        .fill(isModelLoaded ? Studio.ok : Studio.mute.opacity(0.5))
                        .frame(width: 6, height: 6)
                    Text(speechEngine == .whisper ? "\(selectedModel.displayName) · \(shownMode.shortName)" : "\(engineName) · GPU")
                        .font(Studio.mono(11))
                        .foregroundColor(Studio.ink.opacity(0.82))
                }
                Text(isModelLoaded ? "\(engineSizeLabel) · ready" : (isPreparingModel ? "loading…" : "not loaded"))
                    .font(Studio.mono(10))
                    .foregroundColor(Studio.mute)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .overlay(alignment: .top) { Rectangle().fill(Self.paperRule).frame(height: 1) }
        }
        .frame(width: Studio.railWidth)
        .background(Studio.panel)
    }

    private func railRow(_ t: SavedTranscript) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(t.title)
                .font(Studio.text(12))
                .foregroundColor(Studio.ink.opacity(0.85))
                .lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .leading)

            if let env = t.envelope(limit: 26) {
                WaveformView(buckets: env, progress: nil, idleColor: Studio.mute.opacity(0.5))
                    .frame(height: 15)
            }

            Text("\(TranscriptExporter.formatTimestamp(t.duration)) · \((t.languageCode ?? "—").uppercased())")
                .font(Studio.mono(10))
                .foregroundColor(Studio.mute)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 9)
        .contentShape(Rectangle())
    }

    // Clean top bar — serif wordmark left, model chip + library right
    var editorialTopBar: some View {
        HStack(alignment: .center, spacing: 0) {
            if !isRegularWidth {
                // Same wordmark as the iPad rail header. This used to be a 28pt
                // system-font "Whisper." left over from the pre-Studio design,
                // which made the two idioms look like different apps.
                HStack(spacing: 8) {
                    Image(systemName: "waveform")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundColor(Studio.accent)
                    Text("whisper")
                        .font(Studio.mono(13, weight: .semibold))
                        .foregroundColor(Studio.ink)
                }
            } else if let record = currentTranscript {
                Text(record.title)
                    .font(Studio.text(17, weight: .semibold))
                    .foregroundColor(Self.paperInk)
                    .lineLimit(1)
            } else {
                Text(todayPaperDate())
                    .font(Studio.mono(11, weight: .medium))
                    .tracking(2)
                    .foregroundColor(Studio.mute)
            }

            Spacer()

            HStack(spacing: 8) {
                Button {
                    showModelPicker = true
                } label: {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(isModelLoaded ? Studio.ok : Studio.mute.opacity(0.5))
                            .frame(width: 6, height: 6)
                        Text(engineName)
                            .font(Studio.mono(11))
                            .foregroundColor(Studio.ink.opacity(0.82))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .overlay(Capsule().strokeBorder(Self.paperRule, lineWidth: 0.5))
                }
                .buttonStyle(PressableButtonStyle())

                Button {
                    showLibrary = true
                } label: {
                    Image(systemName: "books.vertical")
                        .font(.system(size: 16, weight: .regular))
                        .foregroundColor(Self.paperInk.opacity(0.75))
                        .frame(width: 32, height: 32)
                        .overlay(Circle().strokeBorder(Self.paperRule, lineWidth: 0.5))
                }
                .buttonStyle(PressableButtonStyle())

                StorageIconButton()

                HelpButton(topic: .transcribe)
            }
        }
        .padding(.horizontal, gutter)
        // Content tracks the reading column; the hairline rule still spans the
        // full width so the page reads as one sheet on iPad.
        .frame(maxWidth: contentMeasure)
        .frame(maxWidth: .infinity)
        .padding(.top, 8)
        .padding(.bottom, 14)
        .overlay(alignment: .bottom) {
            Rectangle().fill(Self.paperRule).frame(height: 0.5)
        }
    }

    // Transcript canvas — large serif body text on warm paper
    var editorialTranscriptCanvas: some View {
        GeometryReader { geo in
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    if isProcessing {
                        if !streamingTranscript.isEmpty {
                            liveTranscriptView
                        } else {
                            editorialProcessingState
                        }
                    } else if let errorMessage {
                        editorialErrorState(errorMessage)
                    } else if !transcript.isEmpty {
                        finishedTranscriptView
                    } else {
                        editorialEmptyState
                    }
                }
                .padding(.horizontal, isRegularWidth ? gutter : 26)
                .padding(.top, isRegularWidth ? 44 : 32)
                .padding(.bottom, 28)
                .frame(maxWidth: contentMeasure, alignment: .leading)
                .frame(maxWidth: .infinity)
                // Short states used to sit in the top-left corner of a mostly
                // empty iPad screen. Centre them in the available height so the
                // page reads as composed rather than unfinished.
                .frame(minHeight: geo.size.height, alignment: shortFormCanvas ? .center : .top)
            }
        }
        .frame(maxHeight: .infinity)
    }

    /// True when the canvas is showing something too small to fill the screen.
    private var shortFormCanvas: Bool {
        guard !isProcessing, transcript.isEmpty else { return false }
        if errorMessage != nil { return true }
        return recentTranscripts.isEmpty
    }

    var editorialEmptyState: some View {
        VStack(alignment: .leading, spacing: 22) {
            // Date — gives the page a sense of "today"
            Text(todayPaperDate())
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .tracking(2)
                .foregroundColor(Self.paperMute)

            Text("A quiet place\nfor your voice.")
                .font(.system(size: isRegularWidth ? 44 : 36, weight: .semibold))
                .foregroundColor(Self.paperInk)
                .lineSpacing(2)
                // Both lines, always: on the 6.9" iPhone, where the page is
                // centred in a taller screen, it was cut to "A quiet place…".
                .fixedSize(horizontal: false, vertical: true)

            Text(emptyStateBlurb)
                .font(.system(size: 16))
                .foregroundColor(Self.paperInk.opacity(0.65))
                .lineSpacing(4)

            if isModelLoaded {
                HStack(spacing: 8) {
                    editorialChip(icon: "globe", text: "99 languages")
                    editorialChip(icon: "lock.fill", text: "On-device")
                    editorialChip(icon: "books.vertical", text: "Library")
                }
                .padding(.top, 4)
            } else if isReloadingKnownModel {
                // The model is already on disk and simply loading. Showing the
                // whole "choose a model" grid here implied a decision the user
                // had already made, and hid the fact that they can just record.
                waitingFileNote
                modelPreparationStatus
                    .padding(.top, 4)
            } else {
                waitingFileNote
                inlineModelPicker
                    .padding(.top, 8)
            }

            recentSection
        }
    }

    /// A shared file waiting for a model, named above the model picker.
    @ViewBuilder
    var waitingFileNote: some View {
        if let file = incoming.file {
            Label {
                Text("\(file.lastPathComponent) is ready to transcribe. It starts as soon as a model is loaded — choose one below if you haven't yet.")
                    .fixedSize(horizontal: false, vertical: true)
            } icon: {
                Image(systemName: "waveform.badge.plus")
                    .foregroundColor(Studio.accent)
            }
            .font(Studio.text(14))
            .foregroundColor(Studio.ink)
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Studio.accent.opacity(0.08)))
        }
    }

    /// True when the selected model is already downloaded and is merely being
    /// loaded — as opposed to the user not having chosen one yet.
    private var isReloadingKnownModel: Bool {
        isPreparingModel && engineDownloaded
    }

    private var emptyStateBlurb: String {
        if isModelLoaded {
            return "Press the round button below to start a new recording, or pull in an audio file. Everything you transcribe stays on this device — every page is kept in your library."
        }
        if isReloadingKnownModel {
            return "\(engineName) is loading onto the \(speechEngine == .whisper ? shownMode.shortName : "GPU") — this happens once each time you open the app. Go ahead and record; it will transcribe as soon as the model is ready."
        }
        return "First, choose a transcription model. It downloads once and runs entirely on this device. Larger models are slower but more accurate."
    }

    /// The most recent transcripts, inline on the idle page.
    @ViewBuilder
    var recentSection: some View {
        // On regular width the sessions rail already lists these; showing them
        // twice on one screen is just noise.
        let items = isRegularWidth ? [] : Array(recentTranscripts.prefix(3))
        if !items.isEmpty {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 8) {
                    Rectangle()
                        .fill(Self.paperInk.opacity(0.20))
                        .frame(width: 18, height: 1)
                    Text("Recent")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .tracking(2)
                        .foregroundColor(Self.paperMute)
                    Spacer()
                    Button {
                        showLibrary = true
                    } label: {
                        Text("All \(transcriptCount) →")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundColor(Self.paperAccent)
                    }
                    .buttonStyle(PressableButtonStyle())
                }
                .padding(.bottom, 10)

                ForEach(items) { t in
                    Button {
                        quickOpenTranscript = t
                    } label: {
                        recentRow(t)
                    }
                    .buttonStyle(PressableButtonStyle())

                    if t.id != items.last?.id {
                        Rectangle()
                            .fill(Self.paperRule)
                            .frame(height: 0.5)
                    }
                }
            }
            .padding(.top, 26)
        }
    }

    func recentRow(_ t: SavedTranscript) -> some View {
        HStack(alignment: .center, spacing: 12) {
            if let env = t.envelope(limit: 22) {
                WaveformView(buckets: env, progress: nil, idleColor: Studio.mute.opacity(0.5))
                    .frame(width: 54, height: 24)
            }

            VStack(alignment: .leading, spacing: 3) {
                Text(t.title)
                    .font(.system(size: 15, weight: .medium))
                    .foregroundColor(Self.paperInk)
                    .lineLimit(1)
                    .multilineTextAlignment(.leading)

                HStack(spacing: 10) {
                    Text(TranscriptExporter.formatTimestamp(t.duration))
                    if let lang = t.languageCode, !lang.isEmpty {
                        Text(lang.uppercased())
                    }
                    if let model = t.modelName {
                        Text(model)
                    }
                }
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundColor(Self.paperMute)
            }

            Spacer(minLength: 8)

            Image(systemName: "chevron.right")
                .font(.system(size: 10, weight: .semibold))
                .foregroundColor(Self.paperMute.opacity(0.6))
        }
        .padding(.vertical, 11)
        .contentShape(Rectangle())
    }

    // Compact inline model picker shown on the empty state when nothing's loaded yet.
    var inlineModelPicker: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Rectangle()
                    .fill(Self.paperInk.opacity(0.20))
                    .frame(width: 18, height: 1)
                Text("Choose a model")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .tracking(2)
                    .foregroundColor(Self.paperMute)
            }

            LazyVGrid(
                columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
                spacing: 10
            ) {
                ForEach(WhisperModel.allCases, id: \.self) { model in
                    paperModelCard(model)
                }
            }

            engineCards

            modelPreparationStatus

            Button {
                if isPreparingModel {
                    modelPrepTask?.cancel()
                    isPreparingModel = false
                    statusMessage = ""
                } else if speechEngine == .whisper {
                    prepareModel(selectedModel)
                } else {
                    selectEngine(speechEngine)
                }
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: isPreparingModel
                          ? "xmark"
                          : (engineDownloaded ? "arrow.clockwise" : "arrow.down"))
                        .font(.system(size: 13, weight: .bold))
                    Text(isPreparingModel
                         ? "Cancel"
                         : (engineDownloaded
                            ? "Reload \(engineName)"
                            : "Download \(engineName) · \(engineSizeLabel)"))
                        .font(.system(size: 14, weight: .semibold))
                }
                .foregroundColor(Self.paperBG)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 13)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Self.paperInk)
                        .shadow(color: Self.paperInk.opacity(0.18), radius: 10, y: 4)
                )
            }
            .buttonStyle(PressableButtonStyle())
            .disabled(isProcessing && !isPreparingModel)
            .opacity((isProcessing && !isPreparingModel) ? 0.5 : 1)
        }
    }

    /// Preparation progress. Shown in both the inline picker (first launch)
    /// and the model sheet, so a long first load is never unexplained.
    @ViewBuilder
    var modelPreparationStatus: some View {
        if isPreparingModel {
            VStack(alignment: .leading, spacing: 7) {
                if let p = downloadProgress {
                    ProgressView(value: p)
                        .progressViewStyle(.linear)
                        .tint(Self.paperAccent)
                    Text("\(Int(p * 100))% of \(selectedModel.sizeLabel)")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundColor(Self.paperMute)
                } else {
                    ProgressView()
                        .progressViewStyle(.linear)
                        .tint(Self.paperAccent)
                    Text(statusMessage.isEmpty ? "Preparing…" : statusMessage)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundColor(Self.paperMute)
                    if isOptimizingModel {
                        Text("iOS compiles each model for this specific chip the first time it runs. This happens once per model — afterwards it loads in a moment.")
                            .font(.system(size: 11))
                            .foregroundColor(Self.paperMute)
                            .lineSpacing(2)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }

    func editorialChip(icon: String, text: String) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10, weight: .semibold))
            Text(text)
                .font(.system(size: 11, weight: .medium))
        }
        .foregroundColor(Self.paperInk.opacity(0.55))
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .overlay(Capsule().strokeBorder(Self.paperRule, lineWidth: 0.5))
    }

    /// Classifies what kind of "processing" is happening so the UI label
    /// can match the actual phase (downloading a model vs. transcribing
    /// audio vs. importing a file).
    enum ProcessingPhase {
        case downloading
        case loadingModel
        case importingAudio
        case transcribing

        var heading: String {
            switch self {
            case .downloading:    return "Downloading the model…"
            case .loadingModel:   return "Warming up the model…"
            case .importingAudio: return "Decoding the audio…"
            case .transcribing:   return "Listening to the words…"
            }
        }
    }

    var currentProcessingPhase: ProcessingPhase {
        let s = statusMessage.lowercased()
        if s.contains("download")     { return .downloading }
        if s.contains("load") && s.contains("model") { return .loadingModel }
        if s.contains("import") || s.contains("read") || s.contains("photo")
            || s.contains("convert") || s.contains("decod") {
            return .importingAudio
        }
        // Default: anything else with non-empty progress or status implies transcribing.
        return .transcribing
    }

    var editorialProcessingState: some View {
        let phase = currentProcessingPhase
        return VStack(alignment: .leading, spacing: 16) {
            Text(todayPaperDate())
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .tracking(2)
                .foregroundColor(Self.paperMute)

            HStack(spacing: 10) {
                ProgressView()
                    .tint(Self.paperInk.opacity(0.5))
                Text(phase.heading)
                    .font(.system(size: 22, weight: .regular).italic())
                    .foregroundColor(Self.paperInk.opacity(0.75))
            }

            if let decode = conversionProgress {
                VStack(alignment: .leading, spacing: 5) {
                    ProgressView(value: decode)
                        .progressViewStyle(.linear)
                        .tint(Self.paperAccent)
                    Text("\(Int(decode * 100))% decoded — transcription starts when this finishes")
                        .font(Studio.mono(10))
                        .foregroundColor(Studio.mute)
                }
                .padding(.top, 2)
            } else if transcriptionProgress > 0 {
                ProgressView(value: transcriptionProgress)
                    .progressViewStyle(.linear)
                    .tint(Self.paperAccent)
                    .padding(.top, 2)
            }

            if !statusMessage.isEmpty {
                Text(statusMessage)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(Self.paperMute.opacity(0.7))
            }

            // Live CPU / Memory / Neural-Engine sparklines run for ALL phases
            // (download, model warm-up, audio convert, transcription) so the
            // user can see the app actually working.
            PaperPerfMonitor(monitor: monitor)
                .padding(.top, 12)
        }
    }

    // MARK: - Performance monitor (CPU / Memory / Neural Engine)
    //
    // Card lives below the "Listening / Downloading…" heading during any
    // background phase. Each row: colored channel dot, full label, current
    // value as the visual hero (big monospace), peak chip, smooth Bezier
    // sparkline below, peak dotted line.

    // Channel accent colors — pulled from the warm-paper palette
    static let perfCPU    = Studio.hot
    static let perfMem    = Studio.mute
    static let perfNPU    = Studio.accent


    // Catmull-Rom-ish smooth path through points (with optional fill close)

    var liveTranscriptView: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 6) {
                Circle()
                    .fill(Self.paperAccent)
                    .frame(width: 7, height: 7)
                Text("LIVE")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .tracking(2)
                    .foregroundColor(Self.paperAccent)
            }

            ParagraphText(text: streamingTranscript)
                .font(.system(size: bodyTextSize + 1, weight: .regular))
                .foregroundColor(Self.paperInk)
                .lineSpacing(7)

            if transcriptionProgress > 0 {
                ProgressView(value: transcriptionProgress)
                    .progressViewStyle(.linear)
                    .tint(Self.paperAccent)
                    .padding(.top, 4)
            }

            PaperPerfMonitor(monitor: monitor)
                .padding(.top, 6)
        }
    }

    var finishedTranscriptView: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 8) {
                Text(todayPaperDate())
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .tracking(2)
                    .foregroundColor(Self.paperMute)

                Spacer()

                if let code = detectedLanguageCode, !code.isEmpty {
                    HStack(spacing: 4) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 9, weight: .bold))
                        Text(displayName(forLanguageCode: code))
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .foregroundColor(Self.paperAccent)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Capsule().fill(Self.paperAccentSoft.opacity(0.6)))
                }

                Button(action: copyTranscript) {
                    Image(systemName: showCopySuccess ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(showCopySuccess ? Studio.ok : Self.paperInk.opacity(0.55))
                        .frame(width: 28, height: 28)
                        .overlay(Circle().strokeBorder(Self.paperRule, lineWidth: 0.5))
                }
                .accessibilityLabel(showCopySuccess ? "Transcript copied" : "Copy transcript")
            }

            if let env = transcriptWaveform, !env.isEmpty {
                resultWaveform(env)
            }

            if let meta = transcriptMeta {
                transcriptMetaStrip(meta)
            }

            if let record = currentTranscript {
                Button { analysisRecord = record } label: {
                    Label("Speech analysis", systemImage: "waveform.badge.magnifyingglass")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(Self.paperAccent)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .overlay(Capsule().strokeBorder(Self.paperRule, lineWidth: 0.5))
                }
                .buttonStyle(PressableButtonStyle())
            }

            if let record = currentTranscript, record.isTranslation {
                TranslationDisplayPicker(translatedInto: record.languageCode, spokenIn: record.originalLanguageCode)
            }

            if let record = currentTranscript, !record.segments.isEmpty {
                resultSegments(record)
            } else {
                // No segments (or the record failed to save) — the flat text is
                // still the transcript, so show that rather than nothing.
                ParagraphText(text: transcript)
                    .font(.system(size: bodyTextSize, weight: .regular))
                    .foregroundColor(Self.paperInk)
                    .lineSpacing(8)
                    .textSelection(.enabled)
            }
        }
    }

    /// Waveform plus transport for the run just finished. Scrubbing seeks, and
    /// the highlighted row below follows the playhead.
    func resultWaveform(_ env: [Float]) -> some View {
        ResultTransport(player: resultPlayer, buckets: env, height: isRegularWidth ? 68 : 54)
    }

    /// Timestamped rows rather than one flowing block: the transcript becomes
    /// navigable, and each line is a seek target.
    func resultSegments(_ record: SavedTranscript) -> some View {
        ResultSegmentList(player: resultPlayer,
                          record: record,
                          textSize: bodyTextSize - 3,
                          display: translationDisplay)
    }

    /// Run stats as a quiet rule-bounded strip, so the transcript body below
    /// stays pure text that copies and exports cleanly.
    func transcriptMetaStrip(_ meta: TranscriptMeta) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Rectangle().fill(Self.paperRule).frame(height: 0.5)

            HStack(spacing: 14) {
                ForEach(metaItems(meta), id: \.label) { item in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.label)
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .tracking(1.2)
                            .foregroundColor(Self.paperMute)
                        Text(item.value)
                            .font(.system(size: 12, weight: .medium, design: .monospaced))
                            .foregroundColor(Self.paperInk.opacity(0.8))
                    }
                }
                Spacer(minLength: 0)
            }

            Rectangle().fill(Self.paperRule).frame(height: 0.5)
        }
    }

    private func metaItems(_ meta: TranscriptMeta) -> [(label: String, value: String)] {
        var items: [(label: String, value: String)] = []
        if meta.audioDuration > 0 {
            items.append(("LENGTH", formatDuration(meta.audioDuration)))
        }
        items.append(("MODEL", meta.modelName))
        items.append(("SEGMENTS", "\(meta.segmentCount)"))
        if let factor = meta.realtimeFactor {
            items.append(("SPEED", String(format: "%.1f×", factor)))
        }
        items.append(("TOOK", formatDuration(meta.processingTime)))
        return items
    }

    /// Failures get their own presentation instead of being written into the
    /// transcript text, where they used to be copyable and exportable as if
    /// they were speech.
    func editorialErrorState(_ message: String) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle")
                    .font(.system(size: 11, weight: .bold))
                Text("SOMETHING WENT WRONG")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .tracking(2)
            }
            .foregroundColor(Self.paperAccent)

            Text(message)
                .font(.system(size: 16))
                .foregroundColor(Self.paperInk.opacity(0.8))
                .lineSpacing(4)
                .fixedSize(horizontal: false, vertical: true)

            Button {
                errorMessage = nil
            } label: {
                Text("Dismiss")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(Self.paperInk.opacity(0.75))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .overlay(Capsule().strokeBorder(Self.paperRule, lineWidth: 0.5))
            }
            .buttonStyle(PressableButtonStyle())
        }
        .padding(isRegularWidth ? 24 : 18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Self.paperAccentSoft.opacity(0.35))
        )
    }

    // Stamp like "MAY 19, 2026"
    private static let paperDateFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "MMM d, yyyy"
        return f
    }()

    func todayPaperDate() -> String {
        Self.paperDateFormatter.string(from: Date()).uppercased()
    }

    // Bottom control bar — paper aesthetic, hero round record button
    var editorialControlBar: some View {
        VStack(spacing: 0) {
            // Recording timer pill — only when capturing
            if isRecording {
                HStack(spacing: 6) {
                    Circle().fill(Studio.hot).frame(width: 6, height: 6)
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        Text(formatDuration(context.date.timeIntervalSince(recordingStartTime ?? context.date)))
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundColor(Studio.hot)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Capsule().fill(Studio.hot.opacity(0.14)))
                .padding(.bottom, 10)
                .transition(.opacity.combined(with: .scale(scale: 0.9)))
            }

            HStack(spacing: 18) {
                editorialIconButton(icon: "folder", disabled: !canCapture || isProcessing) {
                    showingFilePicker = true
                }

                PhotosPicker(selection: $selectedPhotoItem, matching: .videos) {
                    editorialIconButtonLabel(icon: "photo.on.rectangle.angled")
                }
                .disabled(!canCapture || isProcessing)
                .opacity((isModelLoaded && !isProcessing) ? 1.0 : 0.35)
                .onChange(of: selectedPhotoItem) { _, newItem in
                    if let newItem = newItem { handlePhotoSelection(newItem) }
                }

                Button(action: toggleRecording) {
                    ZStack {
                        // Outer hairline ring (always visible)
                        Circle()
                            .strokeBorder(Self.paperInk.opacity(0.15), lineWidth: 1)
                            .frame(width: 76, height: 76)

                        Circle()
                            .fill(Studio.hot)
                            .frame(width: 64, height: 64)
                            .shadow(color: Studio.hot.opacity(0.30), radius: 16, y: 6)

                        if isRecording {
                            RecordPulse()

                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(Color.white)
                                .frame(width: 18, height: 18)
                        } else {
                            Image(systemName: "mic.fill")
                                .font(.system(size: 22, weight: .bold))
                                .foregroundColor(.white)
                        }
                    }
                }
                .buttonStyle(PressableButtonStyle())
                .disabled(!canCapture || (isProcessing && !isRecording))
                .opacity((isModelLoaded && (!isProcessing || isRecording)) ? 1.0 : 0.4)

                Button {
                    showLanguagePicker = true
                } label: {
                    languageIndicatorLabel
                }
                .buttonStyle(PressableButtonStyle())
                .disabled(isProcessing && !isRecording)

                // Was a second library button; the library is in the top bar.
                editorialIconButton(icon: "link", disabled: !canCapture || isProcessing) {
                    showLinkSheet = true
                }
                .accessibilityLabel("Transcribe a link")
            }
        }
        .padding(.horizontal, gutter)
        .frame(maxWidth: contentMeasure)
        .frame(maxWidth: .infinity)
        .padding(.top, 16)
        .padding(.bottom, 18)
        .background(
            Self.paperBG
                .overlay(Rectangle().fill(Self.paperRule).frame(height: 0.5), alignment: .top)
        )
    }

    func editorialIconButton(icon: String, disabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            editorialIconButtonLabel(icon: icon)
        }
        .buttonStyle(PressableButtonStyle())
        .disabled(disabled)
        .opacity(disabled ? 0.35 : 1.0)
    }

    func editorialIconButtonLabel(icon: String) -> some View {
        Image(systemName: icon)
            .font(.system(size: 17, weight: .regular))
            .foregroundColor(Self.paperInk.opacity(0.70))
            .frame(width: 44, height: 44)
            .background(Circle().fill(Studio.panel))
            .overlay(Circle().strokeBorder(Self.paperRule, lineWidth: 0.5))
    }

    // Language button shows the 2-letter code so users see which language is active
    var languageIndicatorLabel: some View {
        let display: String = {
            if selectedLanguage == "auto" { return "AUTO" }
            if selectedLanguage == Languages.traditionalChinese { return "ZH 繁" }
            return selectedLanguage.uppercased()
        }()
        return Text(display)
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .tracking(1)
            .foregroundColor(Self.paperInk.opacity(0.70))
            .frame(width: 44, height: 44)
            .background(Circle().fill(Studio.panel))
            .overlay(Circle().strokeBorder(Self.paperRule, lineWidth: 0.5))
    }

    var modelPickerSheet: some View {
        NavigationStack {
            ScrollView {
                paperModelPicker
            }
            .background(Self.paperBG.ignoresSafeArea())
            .navigationTitle("Transcription Model")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { StorageButton() }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { showModelPicker = false }
                        .foregroundColor(Self.paperAccent)
                }
            }
        }
    }

    // Paper-style model picker — replaces the old glass card grid
    var paperModelPicker: some View {
        VStack(alignment: .leading, spacing: 18) {
            // Status row
            HStack(spacing: 8) {
                Circle()
                    .fill(isModelLoaded ? Studio.ok : Self.paperMute.opacity(0.4))
                    .frame(width: 7, height: 7)
                Text(isPreparingModel
                     ? (downloadProgress != nil ? "Downloading"
                        : (isOptimizingModel ? "Optimising" : "Loading"))
                     : (isModelLoaded ? "Ready" : "Choose a model to begin"))
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .tracking(1.5)
                    .textCase(.uppercase)
                    .foregroundColor(Self.paperMute)
                Spacer()
                Button(action: checkModelStatus) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(Self.paperMute)
                        .frame(width: 26, height: 26)
                        .overlay(Circle().strokeBorder(Self.paperRule, lineWidth: 0.5))
                }
                .buttonStyle(PressableButtonStyle())
            }

            // Where the last load's time went, to see what makes opening
            // slow on this device.
            if !lastLoadReport.isEmpty && !isPreparingModel {
                Label(lastLoadReport, systemImage: "stopwatch")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(Self.paperMute)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }

            modelPreparationStatus

            Text("Each model is downloaded once and runs entirely on this device, on the GPU or the Neural Engine — your choice below. Larger models are slower but more accurate, especially across languages.")
                .font(.system(size: 13))
                .foregroundColor(Self.paperInk.opacity(0.6))
                .lineSpacing(3)

            // 2-column paper card grid
            LazyVGrid(
                columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)],
                spacing: 12
            ) {
                ForEach(WhisperModel.allCases, id: \.self) { model in
                    paperModelCard(model)
                }
            }

            engineCards

            // Action button
            Button {
                if isPreparingModel {
                    modelPrepTask?.cancel()
                    isPreparingModel = false
                    statusMessage = ""
                } else if speechEngine == .whisper {
                    prepareModel(selectedModel)
                } else {
                    selectEngine(speechEngine)
                }
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: isPreparingModel
                          ? "xmark"
                          : (engineDownloaded ? "arrow.clockwise" : "arrow.down"))
                        .font(.system(size: 14, weight: .bold))
                    Text(isPreparingModel
                         ? "Cancel"
                         : (engineDownloaded
                            ? "Reload \(engineName)"
                            : "Download \(engineName) · \(engineSizeLabel)"))
                        .font(.system(size: 15, weight: .semibold))
                }
                .foregroundColor(Self.paperBG)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 15)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Self.paperInk)
                        .shadow(color: Self.paperInk.opacity(0.18), radius: 12, y: 5)
                )
            }
            .buttonStyle(PressableButtonStyle())
            .disabled(isProcessing && !isPreparingModel)
            .opacity((isProcessing && !isPreparingModel) ? 0.5 : 1)
            .padding(.top, 6)

            if speechEngine == .whisper { computeModePicker }

            // Privacy footnote — reinforces that this is differentiated
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "lock.fill")
                    .font(.system(size: 10))
                    .foregroundColor(Self.paperMute)
                    .padding(.top, 2)
                Text("Models are fetched from Hugging Face once and cached on this device. Your audio never leaves the phone.")
                    .font(.system(size: 11).italic())
                    .foregroundColor(Self.paperMute)
                    .lineSpacing(2)
            }
            .padding(.top, 4)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 22)
        .frame(maxWidth: 620)
        .frame(maxWidth: .infinity)
    }

    /// Processor selector. Exposed because the trade-off is real and personal:
    /// the Neural Engine saves battery but makes the first load after every
    /// model or OS change take minutes, which reads as a hang.
    var computeModePicker: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Rectangle()
                    .fill(Self.paperInk.opacity(0.20))
                    .frame(width: 18, height: 1)
                Text("Run on")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .tracking(2)
                    .foregroundColor(Self.paperMute)
            }

            ForEach(ComputeMode.allCases) { mode in
                Button {
                    selectComputeMode(mode)
                } label: {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: mode == computeMode ? "largecircle.fill.circle" : "circle")
                            .font(.system(size: 15))
                            .foregroundColor(mode == computeMode ? Self.paperAccent : Self.paperMute.opacity(0.6))
                            .padding(.top, 1)

                        VStack(alignment: .leading, spacing: 2) {
                            Text(mode.displayName)
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundColor(Self.paperInk)
                            Text(mode.detail)
                                .font(.system(size: 11))
                                .foregroundColor(Self.paperInk.opacity(0.55))
                                .multilineTextAlignment(.leading)
                                .fixedSize(horizontal: false, vertical: true)

                            if mode == .automatic, computeMode == .automatic, speechEngine == .whisper,
                               let note = automaticNote {
                                Text(note)
                                    .font(.system(size: 11))
                                    .foregroundColor(Self.paperInk.opacity(0.55))
                                    .multilineTextAlignment(.leading)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .padding(.top, 2)
                            }

                            // A note, not a verdict: the GPU stays the user's
                            // call. Worded as a warning in red, it read as
                            // "not allowed".
                            if mode == .gpu,
                               ComputeMode.gpuMayFail(for: selectedModel, requested: .gpu) {
                                Text("\(selectedModel.displayName) runs on the GPU too. It's a big model for an iPhone GPU, so if the app closes while it loads, try the Neural Engine.")
                                    .font(.system(size: 11))
                                    .foregroundColor(Self.paperInk.opacity(0.55))
                                    .multilineTextAlignment(.leading)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .padding(.top, 2)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.vertical, 7)
                    .contentShape(Rectangle())
                }
                .buttonStyle(PressableButtonStyle())
                // Locked while a model loads or runs: a second Core ML load
                // would start before the first lets go of its memory. Only
                // the other option fades, so the one chosen doesn't look
                // refused.
                .disabled(isPreparingModel || isProcessing)
                .opacity((isPreparingModel || isProcessing) && mode != computeMode ? 0.5 : 1)
            }
        }
        .padding(.top, 6)
    }

    /// Where Automatic stands with the selected model.
    private var automaticNote: String? {
        let aneReady = hasBeenPrewarmed(selectedModel, on: .neuralEngine)
        if isModelLoaded {
            if loadedComputeMode == .neuralEngine { return "Now on the Neural Engine." }
            return aneReady ? "The Neural Engine is ready; the next load uses it."
                            : "On the GPU for now while the Neural Engine is prepared in the background."
        }
        if !aneReady, ComputeMode.gpuMayFail(for: selectedModel, requested: .gpu) {
            return "\(selectedModel.displayName) is big for an iPhone GPU, so it is prepared for the Neural Engine first: a few minutes, once."
        }
        return nil
    }

    func paperModelCard(_ model: WhisperModel) -> some View {
        let isSelected = (speechEngine == .whisper && selectedModel == model)
        let isDownloaded = downloadStatus[model] ?? false
        let isActive = isLoaded(model)

        return Button {
            selectModel(model)
        } label: {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 6) {
                    Text(model.displayName)
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(Self.paperInk)
                    Spacer()
                    if isActive {
                        Image(systemName: "waveform")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(Self.paperAccent)
                    } else if isDownloaded {
                        Image(systemName: "checkmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(Studio.ok)
                    }
                }

                Text(model.tagline)
                    .font(.system(size: 12))
                    .foregroundColor(Self.paperInk.opacity(0.55))
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)

                HStack(spacing: 6) {
                    paperBadge(model.sizeLabel,
                               tint: isDownloaded ? Studio.ok : Self.paperMute)
                    if isActive {
                        paperBadge("Loaded", tint: Self.paperAccent)
                    } else if isDownloaded {
                        paperBadge("On device", tint: Studio.ok)
                    }
                }

                // Per-card progress, so it's obvious which model is downloading.
                if isSelected, isPreparingModel, let p = downloadProgress {
                    ProgressView(value: p)
                        .progressViewStyle(.linear)
                        .tint(Self.paperAccent)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(isSelected ? Self.paperAccentSoft.opacity(0.45) : Self.paperCard)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(
                        isSelected ? Self.paperAccent : Self.paperRule,
                        lineWidth: isSelected ? 1.5 : 0.5
                    )
            )
        }
        .buttonStyle(PressableButtonStyle())
        .contextMenu {
            if isDownloaded {
                Button(role: .destructive) {
                    deleteModel(model)
                } label: {
                    Label("Delete download (\(model.sizeLabel))", systemImage: "trash")
                }
            }
        }
    }

    /// The other engines (SpeechEngine), under the Whisper models.
    var engineCards: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Rectangle()
                    .fill(Self.paperInk.opacity(0.20))
                    .frame(width: 18, height: 1)
                Text("MORE MODELS · GPU")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .tracking(2)
                    .foregroundColor(Self.paperMute)
            }
            .padding(.top, 4)
            LazyVGrid(
                columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
                spacing: 10
            ) {
                ForEach(SpeechEngine.forFiles) { engine in
                    engineCard(engine)
                }
            }
        }
    }

    func engineCard(_ engine: SpeechEngine) -> some View {
        let isSelected = speechEngine == engine
        let isDownloaded = engineOnDevice[engine] ?? false
        let isActive = isSelected && isModelLoaded
        let green = Studio.ok

        return Button {
            selectEngine(engine)
        } label: {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 6) {
                    Text(engine.displayName)
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(Self.paperInk)
                    Spacer()
                    if isActive {
                        Image(systemName: "waveform")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(Self.paperAccent)
                    } else if isDownloaded {
                        Image(systemName: "checkmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(green)
                    }
                }

                Text(engine.tagline)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundColor(Self.paperInk.opacity(0.75))
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text(engine.detail)
                    .font(.system(size: 11))
                    .foregroundColor(Self.paperInk.opacity(0.55))
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)

                HStack(spacing: 6) {
                    paperBadge(engine.sizeLabel, tint: isDownloaded ? green : Self.paperMute)
                    if let badge = engine.badge { paperBadge(badge, tint: Self.paperAccent) }
                    if isActive {
                        paperBadge("Loaded", tint: Self.paperAccent)
                    } else if isDownloaded {
                        paperBadge("On device", tint: green)
                    }
                }

                if isSelected, isPreparingModel, let p = downloadProgress {
                    ProgressView(value: p)
                        .progressViewStyle(.linear)
                        .tint(Self.paperAccent)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(isSelected ? Self.paperAccentSoft.opacity(0.45) : Self.paperCard)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(isSelected ? Self.paperAccent : Self.paperRule, lineWidth: isSelected ? 1.5 : 0.5)
            )
        }
        .buttonStyle(PressableButtonStyle())
        .disabled(isProcessing || isRecording)
        .contextMenu {
            if isDownloaded {
                Button(role: .destructive) {
                    deleteEngine(engine)
                } label: {
                    Label("Delete download (\(engine.sizeLabel))", systemImage: "trash")
                }
            }
        }
    }

    func paperBadge(_ text: String, tint: Color) -> some View {
        Text(text.uppercased())
            .font(.system(size: 9, weight: .bold, design: .monospaced))
            .tracking(1)
            .foregroundColor(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .background(Capsule().fill(tint.opacity(0.10)))
    }

    func isLoaded(_ model: WhisperModel) -> Bool {
        return isModelLoaded && speechEngine == .whisper && selectedModel == model
    }

    /// Matches English or native name, or the code itself.
    var filteredLanguages: [(code: String, name: String)] {
        let query = languageQuery.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty else { return supportedLanguages }
        return supportedLanguages.filter {
            $0.name.localizedCaseInsensitiveContains(query) || $0.code.caseInsensitiveCompare(query) == .orderedSame
        }
    }

    var languagePickerSheet: some View {
        NavigationStack {
            List {
                if languageQuery.isEmpty {
                    Section {
                        Text("The language to write in. Speech in another is transcribed and then translated into it, on this device, where iOS translates into that language. Auto-detect writes what is said as it is said.")
                            .font(.system(size: 13))
                            .foregroundColor(Self.paperMute)
                            .listRowBackground(Color.clear)
                    }
                }
                ForEach(filteredLanguages, id: \.code) { lang in
                    Button {
                        selectedLanguage = lang.code
                        showLanguagePicker = false
                    } label: {
                        HStack {
                            Text(lang.name)
                                .foregroundColor(Self.paperInk)
                            Spacer()
                            if selectedLanguage == lang.code {
                                Image(systemName: "checkmark")
                                    .foregroundColor(Self.paperAccent)
                            }
                        }
                    }
                }
            }
            .frame(maxWidth: 620)
            .frame(maxWidth: .infinity)
            .background(Self.paperBG.ignoresSafeArea())
            .searchable(text: $languageQuery, placement: .navigationBarDrawer(displayMode: .always),
                        prompt: "Search \(supportedLanguages.count - 1) languages")
            .onDisappear { languageQuery = "" }
            .navigationTitle("Language")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { showLanguagePicker = false }
                }
            }
        }
    }
    
    // MARK: - Transcript Section
    // Friendly display for a detected ISO language code from Whisper.
    func displayName(forLanguageCode code: String) -> String {
        if let match = supportedLanguages.first(where: { $0.code == code }) {
            return match.name
        }
        // Fallback: use Locale to resolve language name
        let locale = Locale(identifier: "en")
        if let name = locale.localizedString(forLanguageCode: code) {
            return name.prefix(1).uppercased() + name.dropFirst()
        }
        return code.uppercased()
    }
    
    // MARK: - Live Activity Functions

    func cleanupStaleActivities() {
        // Remove any stale activities from previous sessions
        if #available(iOS 16.2, *) {
            Task {
                let activities = Activity<TranscriptionAttributes>.activities
                if activities.count > 0 {
                    for activity in activities {
                        await activity.end(nil, dismissalPolicy: .immediate)
                    }
                }
            }
        }
    }

    func startLiveActivity() {
        // Only create if we don't already have an active one
        guard currentActivity == nil else {
            updateLiveActivity()
            return
        }

        if #available(iOS 16.2, *) {
            // End any existing activities first
            Task {
                for activity in Activity<TranscriptionAttributes>.activities {
                    await activity.end(nil, dismissalPolicy: .immediate)
                }

                // Now create new one
                await MainActor.run {
                    let attributes = TranscriptionAttributes(fileName: "Audio File")
                    let initialState = TranscriptionAttributes.ContentState(
                        progress: transcriptionProgress,
                        currentSegment: currentSegment,
                        totalSegments: totalSegments,
                        status: "Starting transcription..."
                    )

                    do {
                        currentActivity = try Activity.request(
                            attributes: attributes,
                            content: .init(state: initialState, staleDate: nil),
                            pushType: nil
                        )
                    } catch {
                        print("Failed to start Live Activity: \(error)")
                    }
                }
            }
        }
    }
    
    func updateLiveActivity() {
        guard let activity = currentActivity else { return }

        if #available(iOS 16.2, *) {
            Task {
                let updatedState = TranscriptionAttributes.ContentState(
                    progress: transcriptionProgress,
                    currentSegment: currentSegment,
                    totalSegments: totalSegments,
                    status: statusMessage.isEmpty ? "Processing..." : statusMessage
                )

                await activity.update(.init(state: updatedState, staleDate: nil))
            }
        }
    }
    
    func endLiveActivity() {
        if #available(iOS 16.2, *) {
            Task {
                if let activity = currentActivity {
                    // Update with final state before ending
                    let finalState = TranscriptionAttributes.ContentState(
                        progress: 1.0,
                        currentSegment: totalSegments,
                        totalSegments: totalSegments,
                        status: "Complete"
                    )

                    await activity.update(.init(state: finalState, staleDate: nil))

                    // End after a short delay to show completion
                    try? await Task.sleep(nanoseconds: 1_000_000_000) // 1 second
                    await activity.end(nil, dismissalPolicy: .default)

                    await MainActor.run {
                        currentActivity = nil
                    }
                }
            }
        }
    }
    
    // MARK: - Background Processing


    func requestNotificationPermissions() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge]) { granted, error in
            if let error = error {
                print("Notification permission error: \(error)")
            }
        }
    }
    
    func handleScenePhaseChange(oldPhase: ScenePhase, newPhase: ScenePhase) {
        if newPhase != .inactive { NeuralEngineWarmup.setOnScreen(newPhase == .active) }
        switch newPhase {
        case .background:
            // Only a death on screen is the memory kill the in-flight flag
            // exists to catch. Once the app is in the background, iOS may
            // suspend or end it for reasons of its own — the user swiping it
            // away, a TestFlight update, a first Neural Engine load running
            // long — and each of those used to greet the next launch with
            // "Whisper closed while Turbo was loading".
            if modelLoadInFlight {
                loadAwayFromScreen = modelLoadInFlightVariant
                modelLoadInFlight = false
            }
            // A transcription carries on by itself (`BackgroundWork`); on iOS
            // 26 the system shows its progress, earlier the Live Activity does.
            if isProcessing && !isRecording && !BackgroundWork.shared.systemShowsProgress {
                startLiveActivity()

                // Before iOS 26 the app only gets a short time in the
                // background; say so, once.
                if !UserDefaults.standard.bool(forKey: "hasSeenBackgroundWarning") {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                        let content = UNMutableNotificationContent()
                        content.title = "Processing in Background"
                        content.body = "Transcription pauses soon after you leave the app on this version of iOS, and continues when you come back."
                        content.sound = .default

                        let request = UNNotificationRequest(identifier: "bg-warning", content: content, trigger: nil)
                        UNUserNotificationCenter.current().add(request)

                        UserDefaults.standard.set(true, forKey: "hasSeenBackgroundWarning")
                    }
                }
            }
        case .active:
            if let variant = loadAwayFromScreen {
                loadAwayFromScreen = nil
                modelLoadInFlight = true
                modelLoadInFlightVariant = variant
            }
        case .inactive:
            break
        @unknown default:
            break
        }
    }
    
    func sendCompletionNotification() {
        guard scenePhase == .background else { return }

        let content = UNMutableNotificationContent()
        content.title = "Transcription Complete"
        content.body = "Your audio transcription has finished"
        content.sound = .default

        let request = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(request)
    }
    
    // MARK: - Helper Functions
    
    func copyTranscript() {
        // A translation copies what the switch shows.
        if let record = currentTranscript, record.isTranslation {
            UIPasteboard.general.string = record.text(for: translationDisplay)
        } else {
            UIPasteboard.general.string = transcript
        }
        showCopySuccess = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
            showCopySuccess = false
        }
    }

    /// Clears any previous result and error so a new run starts from a blank page.
    func resetResult() {
        transcript = ""
        transcriptMeta = nil
        transcriptWaveform = nil
        conversionProgress = nil
        currentTranscript = nil
        resultPlayer.stop()
        errorMessage = nil
    }

    /// Surfaces a failure in the dedicated error channel rather than smuggling
    /// it into the transcript text.
    func showError(_ message: String) {
        transcript = ""
        transcriptMeta = nil
        transcriptWaveform = nil
        conversionProgress = nil
        currentTranscript = nil
        resultPlayer.stop()
        errorMessage = message
    }

    /// Explains an empty result in terms of what actually happened, rather than
    /// the flat "no speech detected" that gave the user nothing to act on.
    func reportEmptyTranscript(peak: Float?) {
        // -46 dBFS. Room tone and mic self-noise sit below this; anything
        // audible sits well above it.
        let silenceFloor: Float = 0.005

        if let peak, peak < silenceFloor {
            showError("""
            This recording is essentially silent — nothing reached the microphone.

            If you were capturing sound from another device's speaker, move the \
            two closer together and turn the source volume up. Also check that \
            Whisper has microphone access in Settings.
            """)
            return
        }

        let modelHint = selectedModel == .small
            ? "\n\nThe Small model struggles with quiet or accented speech — try Turbo for a much better result."
            : ""
        let languageHint = selectedLanguage == "auto"
            ? "\n\nAuto-detect can pick the wrong language on a short or noisy clip. Setting the language explicitly usually fixes it."
            : ""

        showError("The audio came through, but no speech could be transcribed from it.\(modelHint)\(languageHint)")
    }
    
    /// Switching models used to only do something when the model was already
    /// on disk — otherwise it silently changed the label while `whisperKit`
    /// kept holding the *previous* model, so the chip lied about what was
    /// actually transcribing. Now selecting always (re)prepares.
    func selectModel(_ model: WhisperModel) {
        let wasWhisper = speechEngine == .whisper
        let alreadyReady = (wasWhisper && model == selectedModel && isModelLoaded && !isPreparingModel)
        speechEngineRaw = SpeechEngine.whisper.rawValue
        if !wasWhisper { Task { await SpeechRunner.shared.unload() } }
        selectedModel = model
        guard !alreadyReady else { return }
        prepareModel(model)
    }

    /// Downloads the model if needed, then loads it.
    ///
    /// Restarting a preparation that is already running for the same model is
    /// not free: cancelling mid-download leaves Hugging Face's partial
    /// `<name>.<sha>.incomplete` temp file behind, and the next attempt then
    /// fails trying to move a file the cancelled one had already cleaned up.
    /// That is the "couldn't be moved to whisper-large-v3" error. So a repeat
    /// request for the model already being prepared is a no-op.
    ///
    /// `atLaunch`, nobody has asked for it yet, so it gives way to the screen:
    /// a GPU load writes over 1 GB in about 2 s, and at the priority of a tap
    /// it froze the app for as long on an iPad Air. Once something waits for
    /// the model, the task takes on that priority.
    func prepareModel(_ model: WhisperModel, force: Bool = false, atLaunch: Bool = false) {
        if !force, isPreparingModel, preparingVariant == model { return }
        modelPrepTask?.cancel()
        isModelLoaded = false
        whisperKit = nil
        preparingVariant = model
        modelPrepTask = Task(priority: atLaunch ? .utility : nil) { await performModelPreparation(model) }
    }

    /// Switches to one of the other engines: lets go of Whisper, downloads
    /// what's missing, then loads it onto the GPU.
    func selectEngine(_ engine: SpeechEngine) {
        guard engine != .whisper else { return }
        if speechEngine == engine, isPreparingModel { return }
        speechEngineRaw = engine.rawValue
        modelPrepTask?.cancel()
        whisperKit = nil
        isModelLoaded = false
        isPreparingModel = true
        downloadProgress = engine.isDownloaded ? nil : 0
        statusMessage = engine.isDownloaded ? "Loading \(engine.displayName)…" : ""
        modelPrepTask = Task {
            do {
                try await WeightFetcher.fetch(engine.files, into: engine.directory,
                                              expected: WeightFile.topLevelNames(engine.files),
                                              progress: { downloadProgress = $0.fraction },
                                              note: { statusMessage = $0 ?? "" })
                try Task.checkCancellation()
                refreshEngines()
                downloadProgress = nil
                statusMessage = "Loading \(engine.displayName)…"
                StoredModels.startReading(engine.displayName)
                defer { StoredModels.stopReading(engine.displayName) }
                try await SpeechRunner.shared.load(engine)
                try Task.checkCancellation()
                isModelLoaded = true
            } catch is CancellationError {
            } catch {
                showError("\(engine.displayName) couldn't be prepared: \(error.localizedDescription)")
            }
            isPreparingModel = false
            downloadProgress = nil
            statusMessage = ""
        }
    }

    func deleteEngine(_ engine: SpeechEngine) {
        if speechEngine == engine {
            Task { await SpeechRunner.shared.unload() }
            isModelLoaded = false
        }
        try? FileManager.default.removeItem(at: engine.directory)
        refreshEngines()
    }

    /// Clears *empty* partial-download placeholders.
    ///
    /// Deliberately narrow: a non-empty `.incomplete` file is resume state —
    /// the downloader measures it and continues with `Range: bytes=N-`, so
    /// deleting one would throw away real progress on a 646 MB model. Only the
    /// zero-byte placeholders the downloader writes up front are debris worth
    /// removing before a retry.
    func clearEmptyIncompleteDownloads() {
        let root = getModelsDirectory()
        guard let e = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return }
        for case let url as URL in e where url.pathExtension == "incomplete" {
            let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
            if size == 0 {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }

    /// Core ML specialises per compute-unit configuration, so a model prewarmed
    /// for the Neural Engine is *not* warm for the GPU. The mode belongs in the
    /// key, or switching would skip a prewarm that had never actually happened.
    /// What `model` will load on. A chosen GPU or Neural Engine is kept (an
    /// iPhone GPU too small for the model is a warning, not a switch).
    /// Automatic is the GPU until the Neural Engine's compile of this model
    /// is known to be cached — then the Neural Engine — except for a model
    /// too big for an iPhone's GPU, which waits out that compile instead.
    func effectiveMode(for model: WhisperModel) -> ComputeMode {
        guard computeMode == .automatic else { return computeMode }
        if hasBeenPrewarmed(model, on: .neuralEngine)
            || ComputeMode.gpuMayFail(for: model, requested: .gpu) {
            return .neuralEngine
        }
        return .gpu
    }

    /// The processor shown beside the model: the one it is on once loaded.
    private var shownMode: ComputeMode {
        isModelLoaded ? loadedComputeMode : effectiveMode(for: selectedModel)
    }

    private func prewarmKey(_ model: WhisperModel, on mode: ComputeMode) -> String {
        "\(model.rawValue)@\(ProcessInfo.processInfo.operatingSystemVersionString)#\(mode.rawValue)"
    }

    private func hasBeenPrewarmed(_ model: WhisperModel, on mode: ComputeMode) -> Bool {
        prewarmedVariantsRaw.split(separator: "\n").contains(Substring(prewarmKey(model, on: mode)))
    }

    /// Drops a variant's prewarm marker. Core ML evicts its specialised-model
    /// cache on OS updates *and* after a model goes unused for a while, and
    /// there is no API to ask whether the cache is still warm. When a load
    /// stalls we assume it went cold and re-arm prewarming for next time.
    private func clearPrewarmed(_ model: WhisperModel, on mode: ComputeMode) {
        let key = prewarmKey(model, on: mode)
        prewarmedVariantsRaw = prewarmedVariantsRaw
            .split(separator: "\n")
            .filter { $0 != Substring(key) }
            .joined(separator: "\n")
    }

    private func markPrewarmed(_ model: WhisperModel, on mode: ComputeMode) {
        guard !hasBeenPrewarmed(model, on: mode) else { return }
        let key = prewarmKey(model, on: mode)
        prewarmedVariantsRaw = prewarmedVariantsRaw.isEmpty ? key : prewarmedVariantsRaw + "\n" + key
    }

    @MainActor
    func performModelPreparation(_ model: WhisperModel) async {
        isPreparingModel = true
        downloadProgress = nil
        isOptimizingModel = false
        errorMessage = nil
        monitor.startSystemMonitoring()
        defer {
            isPreparingModel = false
            downloadProgress = nil
            isOptimizingModel = false
            preparingVariant = nil
            monitor.stopSystemMonitoring()
        }

        do {
            try await attemptModelPreparation(model)
        } catch is CancellationError {
            // Superseded by another selection — leave state to the newer task.
        } catch {
            if Task.isCancelled { return }

            // An interrupted transfer leaves a partial file behind and the next
            // attempt trips over it. Clear the debris and try once more before
            // bothering the user — this class of failure is transient, and the
            // retry is what they would have done by hand anyway.
            clearEmptyIncompleteDownloads()

            // A stall almost always means Core ML has to re-specialise the
            // model and did it the memory-hungry way, because we believed our
            // own "already prewarmed" note. Forget it so the retry prewarms —
            // that loads one sub-model at a time and keeps peak memory down.
            if error is ModelLoadTimeout {
                clearPrewarmed(model, on: preparingMode)
            }
            do {
                statusMessage = "Retrying \(model.displayName)…"
                try await attemptModelPreparation(model)
                return
            } catch is CancellationError {
                return
            } catch let retryError {
                if Task.isCancelled { return }
                // If something else finished the job while we were failing,
                // there is nothing to report.
                if whisperKit != nil, isModelLoaded { return }
                isModelLoaded = false
                statusMessage = ""
                showError("""
                Couldn't prepare \(model.displayName). This is usually a network \
                hiccup part-way through the download.

                Tap Download to try again — finished parts are kept, so it \
                resumes rather than starting over.

                \(retryError.localizedDescription)
                """)
            }
        }
    }

    @MainActor
    private func attemptModelPreparation(_ model: WhisperModel) async throws {
        let modelsDir = getModelsDirectory()
        try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        do {

            // A missing model is downloaded; a folder not known to be complete
            // — a download cut short, or one from before builds kept track — is
            // checked file by file against Hugging Face and finished. Either
            // way through the background downloader, so it carries on while
            // the app is away (WhisperModelDownload).
            let existing = findModelDirectory(for: model)
            if existing == nil || !isVerified(model) {
                statusMessage = existing == nil
                    ? "Downloading \(model.displayName) — \(model.sizeLabel)"
                    : "Checking \(model.displayName)…"
                setVerified(model, false)
                // The job, and the bar, only once there is something to fetch.
                var job: BackgroundWork.Job?
                do {
                    try await WhisperModelDownload.fetch(variant: model.rawValue, base: modelsDir) { fraction in
                        if job == nil {
                            job = BackgroundWork.shared.begin(title: "Downloading \(model.displayName)",
                                                              subtitle: model.sizeLabel)
                            self.statusMessage = "Downloading \(model.displayName) — \(model.sizeLabel)"
                        }
                        self.downloadProgress = fraction
                        job?.update(fraction)
                    }
                    job?.finish(success: true)
                    // Every file fetched or found whole, by Hugging Face's sizes.
                    setVerified(model, true)
                } catch {
                    job?.finish(success: false)
                    // A folder that couldn't be checked — offline, say — still
                    // loads the way it always did, through WhisperKit's own
                    // checks. A missing one can't.
                    if existing == nil || error is CancellationError || Task.isCancelled { throw error }
                }
                try Task.checkCancellation()
                downloadStatus[model] = true
            }

            // Loading reports no progress, so drop the bar.
            downloadProgress = nil

            // Two things used to be deferred to the user's first recording:
            //
            // 1. WhisperKit's `load` parameter resolves to
            //    `config.load ?? (config.modelFolder != nil)`. We pass `model:`
            //    rather than `modelFolder:`, so it defaulted to FALSE and the
            //    init never actually loaded anything — `runTranscribeTask` hit
            //    `modelState != .loaded` and loaded the whole model mid-recording,
            //    while `isModelLoaded` had already been showing "Ready".
            //
            // 2. Core ML specialises an .mlmodelc for the specific chip the
            //    first time it is loaded, caching the result outside the app.
            //    On a large model that alone is tens of seconds.
            //
            // Both now happen here, behind the progress UI. Prewarm runs only
            // for a variant this device hasn't specialised yet: it costs a
            // load-unload-load cycle, so paying it on every launch would make
            // the common case slower.
            // If the last load never settled, the app died during it. Prewarm
            // this time regardless of what our notes say: it loads one
            // sub-model at a time instead of all at once, which is the
            // difference between fitting in memory and being killed again.
            let crashedLastLoad = (crashedModelVariant == model.rawValue)
            let mode = effectiveMode(for: model)
            preparingMode = mode
            if crashedLastLoad {
                clearPrewarmed(model, on: mode)
            }

            let needsPrewarm = crashedLastLoad || !hasBeenPrewarmed(model, on: mode)
            isOptimizingModel = needsPrewarm
            modelLoadInFlight = true
            modelLoadInFlightVariant = model.rawValue
            statusMessage = needsPrewarm
                ? "Optimising \(model.displayName) for the \(mode.shortName)…"
                : "Loading \(model.displayName)…"

            // A compile Core ML had cached can still be gone — after a
            // storage clean-up, say — and then a few seconds become minutes.
            // Say so rather than sit on "Loading".
            let slowNote: Task<Void, Error>? = needsPrewarm || mode != .neuralEngine ? nil : Task {
                try await Task.sleep(for: .seconds(12))
                statusMessage = "Preparing \(model.displayName) for the Neural Engine again — iOS cleared its copy. This takes a few minutes, once."
            }
            defer { slowNote?.cancel() }

            // A load that never returns used to leave the UI on "Loading"
            // forever with no way forward. Race it against a deadline so a
            // stall becomes a recoverable error instead of a dead end.
            // Generous, because a cold Core ML specialisation of a large model
            // genuinely can take minutes on older hardware.
            // Straight from the downloaded folder. Given only the model's
            // name, WhisperKit first asked Hugging Face about every one of its
            // files (44 for Turbo) on every launch: timed on the Mac with the
            // model already cached, 11.5 s on the GPU and 6.9 s on the Neural
            // Engine, against 1.3 s for either from the folder — the check
            // alone was 5 s of network. But Core ML doesn't report a missing
            // weights file, it crashes the process, so only a folder known to
            // be complete takes this path: one that a finished download or a
            // load through the checking path has confirmed.
            let loadStart = Date()
            StoredModels.startReading("Whisper \(model.displayName)")
            defer { StoredModels.stopReading("Whisper \(model.displayName)") }
            let folder = findModelDirectory(for: model).flatMap { isVerified(model) && Self.hasWeights($0) ? $0 : nil }
            let options = mode.computeOptions(for: model)
            let (kit, fromFolder) = try await withModelLoadTimeout(seconds: needsPrewarm ? 420 : 180) {
                if let folder {
                    do {
                        return (try await WhisperKit(
                            downloadBase: modelsDir,
                            modelFolder: folder.path,
                            computeOptions: options,
                            verbose: false,
                            logLevel: .error,
                            prewarm: needsPrewarm,
                            load: true,
                            download: false
                        ), true)
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        // Damaged after all: let the download path repair it.
                        await MainActor.run { setVerified(model, false) }
                    }
                }
                return (try await WhisperKit(
                    model: model.rawValue,
                    downloadBase: modelsDir,
                    computeOptions: options,
                    verbose: false,
                    logLevel: .error,
                    prewarm: needsPrewarm,
                    load: true
                ), false)
            }
            try Task.checkCancellation()
            slowNote?.cancel()
            lastLoadReport = Self.loadReport(model: model, mode: mode, prewarmed: needsPrewarm,
                                             fromFolder: fromFolder, total: Date().timeIntervalSince(loadStart),
                                             timings: kit.currentTimings)
            setVerified(model, true)
            modelLoadInFlight = false
            modelLoadInFlightVariant = ""
            loadAwayFromScreen = nil
            if crashedModelVariant == model.rawValue { crashedModelVariant = "" }
            markPrewarmed(model, on: mode)
            isOptimizingModel = false

            whisperKit = kit
            loadedComputeMode = mode
            isModelLoaded = true
            if computeMode == .automatic, mode == .gpu { warmNeuralEngine(for: model) }
            downloadStatus[model] = true
            statusMessage = ""
            resetResult()
        } catch {
            isOptimizingModel = false
            downloadProgress = nil
            // Cleared on failure too — only an outright kill should leave it set.
            modelLoadInFlight = false
            modelLoadInFlightVariant = ""
            loadAwayFromScreen = nil
            throw error
        }
    }

    /// Automatic's background half: while the GPU serves this session, the
    /// Neural Engine's copy is compiled, and the next load takes that — a few
    /// seconds instead of a GPU graph rebuild every launch. Only from a folder
    /// known to be complete: Core ML crashes on missing weights.
    private func warmNeuralEngine(for model: WhisperModel) {
        guard let folder = findModelDirectory(for: model), isVerified(model), Self.hasWeights(folder) else { return }
        let key = prewarmKey(model, on: .neuralEngine)
        guard NeuralEngineWarmup.claim(key) else { return }
        Task(priority: .utility) {
            // Let a first transcription get going before the compiler
            // competes with it for the CPU.
            try? await Task.sleep(for: .seconds(5))
            var succeeded = false
            // Deleted in Storage meanwhile: Core ML crashes on missing weights.
            guard Self.hasWeights(folder) else { return NeuralEngineWarmup.release(key, succeeded: false) }
            StoredModels.startReading("Whisper \(model.displayName)")
            defer { StoredModels.stopReading("Whisper \(model.displayName)") }
            do {
                try await NeuralEngineWarmup.compile(folder: folder)
                markPrewarmed(model, on: .neuralEngine)
                succeeded = true
            } catch {
                print("Neural Engine warm-up for \(model.displayName) failed: \(error)")
            }
            NeuralEngineWarmup.release(key, succeeded: succeeded)
        }
    }

    /// Variants shipped by earlier versions. Anyone who had downloaded Medium
    /// or the unquantized Large builds is sitting on up to 7.8 GB of weights
    /// that nothing can load or delete any more, so retire them on launch.
    static let retiredModelVariants = [
        "openai_whisper-base",
        "openai_whisper-base.en",
        "openai_whisper-tiny",
        "openai_whisper-medium",
        "openai_whisper-large-v3",
        "openai_whisper-large-v3_turbo",
    ]

    func removeRetiredModelDownloads() {
        let root = getModelsDirectory()
            .appendingPathComponent("models/argmaxinc/whisperkit-coreml", isDirectory: true)
        let live = Set(WhisperModel.allCases.map(\.rawValue))

        for variant in Self.retiredModelVariants where !live.contains(variant) {
            let dir = root.appendingPathComponent(variant, isDirectory: true)
            guard FileManager.default.fileExists(atPath: dir.path) else { continue }
            do {
                try FileManager.default.removeItem(at: dir)
                print("Removed retired model download: \(variant)")
            } catch {
                print("Could not remove retired model \(variant): \(error)")
            }
        }
    }

    /// Runs `work`, cancelling it and failing with `ModelLoadTimeout` if it
    /// outlives `seconds`.
    ///
    /// Stays on the main actor throughout — `WhisperKit` is not `Sendable`, and
    /// keeping the result inside one isolation domain avoids passing it across
    /// one. Best-effort: it can only interrupt a load that honours
    /// cancellation, but that is the difference between an error the user can
    /// act on and a spinner that never ends.
    @MainActor
    private func withModelLoadTimeout<T>(
        seconds: Double,
        _ work: @escaping @MainActor () async throws -> T
    ) async throws -> T {
        let workTask = Task { @MainActor in try await work() }
        let watchdog = Task { @MainActor in
            try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
            if !Task.isCancelled { workTask.cancel() }
        }
        defer { watchdog.cancel() }

        do {
            return try await workTask.value
        } catch is CancellationError {
            // Ours if the watchdog fired; the caller's otherwise.
            if Task.isCancelled { throw CancellationError() }
            throw ModelLoadTimeout()
        }
    }

    /// Fills in envelopes for transcripts saved before waveforms existed.
    ///
    /// Without this the library shows one recording with a shape and the rest
    /// blank, which reads as broken rather than as history. Each file is a
    /// single decode — ~18 ms for a short clip — done off the main actor and
    /// yielding between items so a large library never blocks the UI.
    func backfillWaveformsIfNeeded() async {
        // Once: every transcript saved since has its waveform, so this pass
        // only ever had old ones to fill, and walked the whole library on
        // every launch to find none.
        guard !didBackfillWaveforms else { return }
        defer { didBackfillWaveforms = true }
        let candidates = (try? modelContext.fetch(FetchDescriptor<SavedTranscript>()))?
            .filter { $0.waveform == nil && $0.audioFilePath != nil } ?? []
        guard !candidates.isEmpty else { return }

        var filled = 0
        for transcript in candidates {
            guard let relative = transcript.audioFilePath else { continue }
            let url = AudioFiles.urlForRelativePath(relative)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }

            let buckets = await Task.detached(priority: .utility) {
                AudioConverter.peakEnvelope(of: url)?.buckets
            }.value

            guard let buckets, !buckets.isEmpty else { continue }
            transcript.waveform = buckets
            filled += 1
            await Task.yield()
        }

        if filled > 0 {
            try? modelContext.save()
            print("Backfilled \(filled) waveform(s)")
        }
    }

    /// Repairs transcripts saved by 1.1 (1)–(4), whose segments were stored
    /// with Whisper's special tokens still embedded. Without this, existing
    /// library entries keep showing `<|startoftranscript|>` and keep exporting
    /// broken subtitles even after the decoder fix.
    func sanitiseStoredSegmentsIfNeeded() {
        guard !didSanitiseStoredSegments else { return }
        guard let segments = try? modelContext.fetch(FetchDescriptor<SavedSegment>()) else { return }

        var repaired = 0
        for segment in segments where segment.text.contains("<|") {
            let cleaned = WhisperText.stripSpecialTokens(segment.text)
            if cleaned != segment.text {
                segment.text = cleaned
                repaired += 1
            }
        }
        if repaired > 0 {
            try? modelContext.save()
            print("Repaired \(repaired) segment(s) containing special tokens")
        }
        didSanitiseStoredSegments = true
    }

    /// Switching processor requires a fresh load — Core ML bakes the compute
    /// units into the loaded model.
    func selectComputeMode(_ mode: ComputeMode) {
        guard mode != computeMode else { return }
        computeMode = mode
        prepareModel(selectedModel, force: true)
    }

    /// Frees a downloaded model's files. The full lineup runs to ~2.9 GB, so
    /// reclaiming space needs to be possible in-app.
    /// "Turbo on the GPU: ready in 58.2 s — encoder 51.0 s, decoder 4.1 s…"
    private static func loadReport(model: WhisperModel, mode: ComputeMode, prewarmed: Bool, fromFolder: Bool,
                                   total: TimeInterval, timings: TranscriptionTimings) -> String {
        func s(_ t: TimeInterval) -> String { String(format: "%.1f s", t) }
        var parts = ["encoder \(s(timings.encoderLoadTime))", "decoder \(s(timings.decoderLoadTime))",
                     "tokenizer \(s(timings.tokenizerLoadTime))"]
        if prewarmed {
            parts.append("first-time preparation \(s(timings.prewarmLoadTime))")
        }
        let source = fromFolder ? "from the downloaded folder" : "after checking the files with Hugging Face"
        let when = Date().formatted(date: .abbreviated, time: .shortened)
        return "\(model.displayName) on the \(mode.shortName): ready in \(s(total)) — \(parts.joined(separator: ", ")). Loaded \(source). (\(when))"
    }

    /// Whether `model`'s folder is known complete (see `attemptModelPreparation`).
    private func isVerified(_ model: WhisperModel) -> Bool {
        verifiedModels.split(separator: ",").contains { $0 == model.rawValue }
    }

    private func setVerified(_ model: WhisperModel, _ verified: Bool) {
        var set = Set(verifiedModels.split(separator: ",").map(String.init))
        if verified { set.insert(model.rawValue) } else { set.remove(model.rawValue) }
        verifiedModels = set.sorted().joined(separator: ",")
    }

    /// The three models' weights are all there and not empty — a last check
    /// before a load that would crash on a missing file.
    private static func hasWeights(_ folder: URL) -> Bool {
        ["MelSpectrogram", "AudioEncoder", "TextDecoder"].allSatisfy { name in
            let compiled = folder.appendingPathComponent("\(name).mlmodelc")
            let weights = compiled.appendingPathComponent("weights/weight.bin")
            let size = (try? FileManager.default.attributesOfItem(atPath: weights.path)[.size] as? Int) ?? 0
            // The mel spectrogram model may carry no weights file at all.
            return size > 0 || (name == "MelSpectrogram"
                && FileManager.default.fileExists(atPath: compiled.appendingPathComponent("coremldata.bin").path))
        }
    }

    /// After the Storage screen deleted a model: lets go of it if it was
    /// the one in use.
    private func forgetDeletedModels() {
        refreshEngines()
        for model in WhisperModel.allCases {
            let present = findModelDirectory(for: model) != nil
            downloadStatus[model] = present
            if !present { setVerified(model, false) }
        }
        guard !engineDownloaded, !isProcessing, !isRecording, !isPreparingModel else { return }
        whisperKit = nil
        isModelLoaded = false
    }

    func deleteModel(_ model: WhisperModel) {
        setVerified(model, false)
        if let dir = findModelDirectory(for: model) {
            try? FileManager.default.removeItem(at: dir)
        }
        downloadStatus[model] = false
        if model == selectedModel {
            modelPrepTask?.cancel()
            whisperKit = nil
            isModelLoaded = false
        }
    }
    
    func getElapsedTime() -> TimeInterval {
        guard let startTime = processStartTime else { return 0 }
        return Date().timeIntervalSince(startTime)
    }
    
    func getRemainingTime() -> TimeInterval {
        guard transcriptionProgress > 0.05 else { return 0 }
        let elapsed = getElapsedTime()
        let total = elapsed / transcriptionProgress
        return max(0, total - elapsed)
    }
    
    func formatDuration(_ duration: TimeInterval) -> String {
        let minutes = Int(duration) / 60
        let seconds = Int(duration) % 60
        if minutes > 0 {
            return String(format: "%02d:%02d", minutes, seconds)
        }
        return String(format: "%ds", seconds)
    }
    
    func getProcessorInfo() -> String {
        var size = 0
        sysctlbyname("hw.machine", nil, &size, nil, 0)
        var machine = [CChar](repeating: 0, count: size)
        sysctlbyname("hw.machine", &machine, &size, nil, 0)
        return String(cString: machine)
    }
    
    func getTotalMemoryGB() -> String {
        let totalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        return String(format: "%.1f", totalGB)
    }
    
    // MARK: - File Management
    
    func getDocumentsDirectory() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    
    func getApplicationSupportDirectory() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    }
    
    func getModelsDirectory() -> URL {
        getDocumentsDirectory().appendingPathComponent("Models")
    }
    
    func getImportsDirectory() -> URL {
        getApplicationSupportDirectory().appendingPathComponent("Imports")
    }
    
    func createDebugFiles() {
        let appSupport = getApplicationSupportDirectory()
        let debugFile = appSupport.appendingPathComponent("debug_info.txt")
        
        try? FileManager.default.createDirectory(at: appSupport, withIntermediateDirectories: true)
        
        let debugInfo = """
        Whisper iOS App - Debug Information
        ====================================
        Launch Time: \(Date())
        Documents: \(getDocumentsDirectory().path)
        App Support: \(appSupport.path)
        Models Dir: \(getModelsDirectory().path)
        Imports Dir: \(getImportsDirectory().path)
        Processor: \(getProcessorInfo())
        Total Memory: \(getTotalMemoryGB()) GB
        GPU Device: \(monitor.metalDevice?.name ?? "Unknown")
        """
        
        try? debugInfo.write(to: debugFile, atomically: true, encoding: .utf8)
    }
    
    // MARK: - Model Management
    
    /// WhisperKit lays models out at <base>/models/<owner>/<repo>/<variant>.
    /// This used to enumerate the entire tree — every file of every downloaded
    /// model — once per model at launch, which is thousands of stat() calls
    /// against gigabytes of weights just to answer "is it there?". Probe the
    /// known layout first, and only fall back to a walk if that misses.
    func findModelDirectory(for model: WhisperModel) -> URL? {
        let modelsDir = getModelsDirectory()

        let direct = modelsDir
            .appendingPathComponent("models/argmaxinc/whisperkit-coreml", isDirectory: true)
            .appendingPathComponent(model.rawValue, isDirectory: true)
        if let contents = try? FileManager.default.contentsOfDirectory(atPath: direct.path),
           !contents.isEmpty {
            return direct
        }

        guard let enumerator = FileManager.default.enumerator(
            at: modelsDir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return nil }

        for case let url as URL in enumerator where url.lastPathComponent == model.rawValue {
            if let contents = try? FileManager.default.contentsOfDirectory(atPath: url.path),
               !contents.isEmpty {
                return url
            }
        }
        return nil
    }

    func checkModelStatus() {
        refreshEngines()
        for model in WhisperModel.allCases {
            downloadStatus[model] = findModelDirectory(for: model) != nil
        }

        // A load still marked in flight never finished: iOS terminated the app
        // part-way through it. This used to be answered by loading the same
        // model again at launch, which on a device that cannot hold it meant
        // being terminated at the same point on every single open, with no
        // chance to pick something smaller first.
        //
        // Unless music was being generated at the same moment: that is the
        // far larger job, so it, not the transcription model, is the likely
        // cause — and the Music tab says so instead.
        if modelLoadInFlight {
            if !MusicRunMarker.wasInterrupted {
                crashedModelVariant = (WhisperModel(rawValue: modelLoadInFlightVariant) ?? selectedModel).rawValue
            }
            modelLoadInFlight = false
            modelLoadInFlightVariant = ""
        }

        if speechEngine != .whisper {
            if speechEngine.isDownloaded, !isModelLoaded, !isProcessing, !isPreparingModel { selectEngine(speechEngine) }
            return
        }
        guard downloadStatus[selectedModel] == true, !isModelLoaded, !isProcessing, !isPreparingModel else { return }

        // Loading it is still one tap away; it just is not automatic any more.
        if selectedModel.rawValue == crashedModelVariant {
            showError(loadTerminatedNotice(for: selectedModel))
            return
        }
        prepareModel(selectedModel, atLaunch: true)
    }

    private func loadTerminatedNotice(for model: WhisperModel) -> String {
        let intro = "Whisper closed while \(model.displayName) was loading last time, so it hasn't been loaded automatically."
        if model == .small {
            return intro + "\n\nClosing other apps and then tapping Load usually gives it enough room."
        }
        return intro + """


        \(model.displayName) can need more memory than iOS allows on some devices. \
        Small (\(WhisperModel.small.sizeLabel)) is far lighter — choose it from the model menu, \
        or tap Load to try \(model.displayName) again.
        """
    }
    
    // MARK: - File Import
    
    /// A file shared to the app or opened with it: transcribed once a model
    /// is loaded and nothing else is running. Until then it waits — and if
    /// no model is loaded yet, the model picker says so (`waitingFileNote`).
    func takeIncomingFile() {
        guard let url = incoming.file else { return }
        guard isModelLoaded, !isProcessing else { return }
        incoming.file = nil
        Task {
            await importFileDirectly(from: url)
            IncomingMedia.removeIfCopied(url)
        }
    }

    func handleFileImport(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let sourceURL = urls.first else { return }
            Task {
                await importFileDirectly(from: sourceURL)
            }
        case .failure(let error):
            showError("File selection failed: \(error.localizedDescription)")
        }
    }
    
    func importFileDirectly(from sourceURL: URL) async {
        let accessing = sourceURL.startAccessingSecurityScopedResource()
        defer {
            if accessing {
                sourceURL.stopAccessingSecurityScopedResource()
            }
        }
        
        await MainActor.run {
            statusMessage = "Reading file..."
        }
        
        if FileManager.default.fileExists(atPath: sourceURL.path) {
            await importAndTranscribeFile(from: sourceURL)
            return
        }
        
        let coordinationResult: Result<URL, Error> = await withCheckedContinuation { continuation in
            var error: NSError?
            var coordinatedURL: URL?
            
            NSFileCoordinator().coordinate(
                readingItemAt: sourceURL,
                options: [.withoutChanges],
                error: &error
            ) { actualURL in
                coordinatedURL = actualURL
            }
            
            if let error = error {
                continuation.resume(returning: .failure(error))
            } else if let url = coordinatedURL {
                continuation.resume(returning: .success(url))
            } else {
                continuation.resume(returning: .failure(NSError(
                    domain: "FileCoordination",
                    code: -1,
                    userInfo: [NSLocalizedDescriptionKey: "Failed to coordinate file access"]
                )))
            }
        }
        
        switch coordinationResult {
        case .success(let coordinatedURL):
            await importAndTranscribeFile(from: coordinatedURL)
            
        case .failure(let error):
            await MainActor.run {
                showError("Couldn't open that file: \(error.localizedDescription)\n\nIf it lives in iCloud, download it first, or import the video from Photos instead.")
                isProcessing = false
                statusMessage = ""
            }
        }
    }
    
    func handlePhotoSelection(_ item: PhotosPickerItem) {
        isProcessing = true
        statusMessage = "Copying from Photos…"
        monitor.startSystemMonitoring()

        Task {
            do {
                // MovieFile transfers a URL, so this is a filesystem copy rather
                // than loading the whole video into memory as Data first.
                guard let movie = try await item.loadTransferable(type: MovieFile.self) else {
                    await MainActor.run {
                        showError("Couldn't load that video from Photos.")
                        isProcessing = false
                        monitor.stopSystemMonitoring()
                        selectedPhotoItem = nil
                    }
                    return
                }

                await importAndTranscribeFile(from: movie.url)
                try? FileManager.default.removeItem(at: movie.url)

                await MainActor.run {
                    selectedPhotoItem = nil
                }
            } catch {
                await MainActor.run {
                    showError("Photo import failed: \(error.localizedDescription)")
                    isProcessing = false
                    monitor.stopSystemMonitoring()
                    selectedPhotoItem = nil
                }
            }
        }
    }
    
    func importAndTranscribeFile(from sourceURL: URL) async {
        // End any existing activity before starting new one
        endLiveActivity()

        await MainActor.run {
            statusMessage = "Reading file…"
            isProcessing = true
            // Everything from here — reading the file, transcribing it —
            // keeps going if the app is left. GPU mode needs background GPU
            // time; where the device has none, decoding pauses until return.
            if transcriptionJob == nil {
                transcriptionJob = BackgroundWork.shared.begin(
                    title: "Transcribing", subtitle: sourceURL.lastPathComponent, usesGPU: loadedComputeMode == .gpu, models: .speech)
            }
            streamingTranscript = ""
            resetResult()
            // Start sampling here rather than in transcribeAudio: copying and
            // decoding a large file is most of the wait, and the meters were
            // flat for all of it.
            monitor.startSystemMonitoring()
            transcriptionProgress = 0.0
            currentSegment = 0
            totalSegments = 0
            processStartTime = Date()
            lastProgressUpdate = Date()
            segmentsPerSecond = 0.0
            currentActivity = nil // Reset activity
        }
        
        do {
            guard FileManager.default.fileExists(atPath: sourceURL.path) else {
                throw NSError(domain: "FileNotFound", code: 404)
            }
            
            // Kept in Pending until its transcript is saved, so an
            // interrupted or failed run leaves it for the Library to retry.
            let destinationURL: URL
            if PendingAudio.contains(sourceURL) {
                destinationURL = sourceURL
            } else {
                destinationURL = try PendingAudio.destination(for: sourceURL.lastPathComponent)
                try FileManager.default.copyItem(at: sourceURL, to: destinationURL)
            }
            await MainActor.run { PendingAudio.shared.active = destinationURL }
            
            await MainActor.run {
                statusMessage = "Transcribing audio..."
            }
            
            try await transcribeAudio(at: destinationURL)
            
        } catch {
            await MainActor.run {
                let detail = error.localizedDescription

                // iOS denies Neural Engine / GPU access to backgrounded apps, so
                // this failure needs a different explanation than a generic one.
                if detail.contains("ML Programs") || detail.contains("asynchronous prediction") {
                    showError("""
                    Background processing is limited. iOS restricts Neural Engine \
                    access while the app is in the background — keep Whisper in the \
                    foreground during transcription.

                    Details: \(detail)
                    """)
                } else {
                    showError("Import failed: \(detail)")
                }

                isProcessing = false
                statusMessage = ""
                monitor.stopSystemMonitoring()
                endLiveActivity()
                transcriptionJob?.finish(success: false)
                transcriptionJob = nil
                PendingAudio.shared.active = nil
                PendingAudio.shared.refresh()
            }
        }
    }
    
    // MARK: - Audio Recording

    func toggleRecording() {
        if isRecording {
            stopRecordingAndTranscribe()
        } else {
            startRecording()
        }
    }

    func startRecording() {
        let session = AVAudioSession.sharedInstance()
        AVAudioApplication.requestRecordPermission { granted in
            DispatchQueue.main.async {
                guard granted else {
                    showError("Microphone access is off. Enable it in Settings › Whisper.")
                    return
                }
                do {
                    // Mac Catalyst / Designed-for-iPad-on-Mac doesn't support
                    // .defaultToSpeaker; configure category defensively.
                    #if targetEnvironment(macCatalyst)
                    try? session.setCategory(.playAndRecord, mode: .default, options: [])
                    #else
                    try? session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothHFP])
                    #endif
                    try session.setActive(true)

                    // Record in Linear PCM / WAV. AAC on Designed-for-iPad-on-Mac
                    // fails AVAudioFile open (error 1685348671 = 'dta?'). LPCM
                    // is universally readable and is what Whisper consumes
                    // internally anyway, so no quality loss.
                    // Straight into Pending, so the audio outlives the app
                    // being closed — even mid-recording.
                    let url = try PendingAudio.destination(for: PendingAudio.recordingName(Date()))
                    let recorder: MicRecorder
                    do {
                        recorder = try MicRecorder(url: url)
                        try recorder.start()
                    } catch {
                        try? FileManager.default.removeItem(at: url)
                        throw error
                    }
                    PendingAudio.shared.active = url

                    micRecorder = recorder
                    recordingURL = url
                    isRecording = true
                    recordingStartTime = Date()
                    resetResult()
                    streamingTranscript = ""
                } catch {
                    showError("Couldn't start recording: \(error.localizedDescription)")
                }
            }
        }
    }

    func stopRecordingAndTranscribe() {
        // Finalize recorder
        micRecorder?.stop()
        micRecorder = nil
        recordingStartTime = nil
        isRecording = false

        guard let url = recordingURL else { return }
        recordingURL = nil

        // Release the .playAndRecord session so transcription has full Neural Engine + audio I/O
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setActive(false, options: .notifyOthersOnDeactivation)
        } catch {
            // Non-fatal — log but continue.
            print("⚠️ Audio session deactivation warning: \(error)")
        }

        Task {
            // Wait until the AAC encoder has fully flushed the file to disk.
            // AVAudioRecorder.stop() is documented as synchronous, but in practice
            // the file can be momentarily unreadable / 0 bytes right after.
            let ready = await waitForRecordingFile(at: url)
            guard ready else {
                try? FileManager.default.removeItem(at: url)
                await MainActor.run {
                    PendingAudio.shared.active = nil
                    PendingAudio.shared.refresh()
                    showError("That recording was too short to save. Record at least one second of audio.")
                    isProcessing = false
                    statusMessage = ""
                }
                return
            }

            await importAndTranscribeFile(from: url)
        }
    }

    /// Transcribes a converted 16 kHz WAV with one of the other engines.
    func transcribeWithEngine(_ engine: SpeechEngine, at url: URL) async throws -> TranscriptionResult {
        let samples = try await AudioConverter.samples(of: url)
        await MainActor.run { statusMessage = "Transcribing with \(engine.displayName)…" }
        return try await SpeechRunner.shared.transcribe(
            engine, samples: samples, language: engine.modelLanguage(for: selectedLanguage),
            progress: { fraction, text in
                Task { @MainActor in
                    transcriptionProgress = min(0.99, fraction)
                    transcriptionJob?.update(transcriptionProgress)
                    if !text.isEmpty { streamingTranscript = inChosenScript(text) }
                    statusMessage = String(format: "Processing: %.0f%% · %@", fraction * 100, engine.displayName)
                }
            },
            isCancelled: { GPUGate.waitUntilOpen(); return Task.isCancelled })
    }

    /// Polls the recording file until it has a usable size (or times out).
    /// Returns false if the file never reached a viable state.
    func waitForRecordingFile(at url: URL, timeout: TimeInterval = 3.0) async -> Bool {
        let start = Date()
        // LPCM 16 kHz mono 16-bit ≈ 32 KB / second. 4 KB ≈ 125 ms of real audio
        // plus the WAV header — anything less is a misclick.
        let minBytes: Int64 = 4_000
        var lastSize: Int64 = -1
        var stableHits = 0

        while Date().timeIntervalSince(start) < timeout {
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            let size = (attrs?[.size] as? Int64) ?? 0

            if size >= minBytes {
                // Wait for size to stop changing for two consecutive polls (encoder flushed).
                if size == lastSize {
                    stableHits += 1
                    if stableHits >= 2 { return true }
                } else {
                    stableHits = 0
                }
                lastSize = size
            }

            try? await Task.sleep(nanoseconds: 80_000_000) // 80 ms
        }
        return lastSize >= minBytes
    }

    // MARK: - SwiftData Library Persistence

    /// - Parameter originals: where `results` are a translation, the results
    ///   as spoken, segment for segment; kept beside the translation.
    func saveTranscriptToLibrary(audioURL: URL, results: [TranscriptionResult], fullText: String, waveform: [Float]? = nil,
                                 translatedFrom: String? = nil, originals: [TranscriptionResult]? = nil) {
        // Move audio file into the durable SavedAudio folder so the user can
        // still play it back even after temp gets cleaned.
        var savedRelativePath: String? = nil
        let stampFormatter = DateFormatter()
        stampFormatter.dateFormat = "yyyy-MM-dd_HHmm"
        let stamp = stampFormatter.string(from: Date())
        do {
            // The file at audioURL lives in our own Imports folder and is not
            // needed afterwards, so hand it over rather than duplicating it.
            savedRelativePath = try AudioFiles.saveAudio(
                from: audioURL,
                suggestedName: "Recording_\(stamp)",
                movingSource: true
            )
        } catch {
            print("⚠️ Could not persist audio file: \(error)")
        }

        // Compute total duration from the furthest segment end across all results.
        var duration: Double = 0
        for r in results {
            if let last = r.segments.last { duration = max(duration, Double(last.end)) }
        }

        // Detected language from first result, or fall back to the user's selected language.
        let detectedCode = results.first?.language
        let langForRecord: String? = (selectedLanguage == "auto") ? detectedCode : selectedLanguage

        // Title — short snippet of the transcript, or timestamp.
        let snippet = fullText
            .components(separatedBy: .newlines)
            .first?
            .trimmingCharacters(in: .whitespaces) ?? ""
        let title: String
        if !snippet.isEmpty {
            let trimmed = snippet.count > 50 ? String(snippet.prefix(50)) + "…" : snippet
            title = trimmed
        } else {
            title = "Transcript \(stamp)"
        }

        let record = SavedTranscript(
            title: title,
            duration: duration,
            languageCode: langForRecord,
            // A translation says what it was translated from.
            modelName: translatedFrom.map { "\(engineName) · from \(Languages.englishName($0))" } ?? engineName,
            fullText: fullText,
            audioFilePath: savedRelativePath,
            waveform: waveform
        )
        // Before its segments: SwiftData takes two and a half times as long
        // to save them given the other way round.
        modelContext.insert(record)

        if let originals, let translatedFrom {
            record.originalLanguageCode = translatedFrom
            record.originalFullText = originals.map(\.text).joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        // Flatten WhisperKit segments across all results into our SavedSegment rows.
        var segs: [SavedSegment] = []
        for (r, result) in results.enumerated() {
            let spoken = originals.flatMap { r < $0.count ? $0[r].segments : nil }
            for (i, s) in result.segments.enumerated() {
                let cleaned = inChosenScript(WhisperText.stripSpecialTokens(s.text))
                guard !cleaned.isEmpty else { continue }
                segs.append(SavedSegment(
                    startTime: Double(s.start),
                    endTime: Double(s.end),
                    text: cleaned,
                    originalText: spoken.flatMap { i < $0.count ? WhisperText.stripSpecialTokens($0[i].text) : nil }
                ))
            }
        }
        record.segments = segs

        currentTranscript = record
        transcriptCount += 1
        if let relative = savedRelativePath {
            let audio = AudioFiles.urlForRelativePath(relative)
            if FileManager.default.fileExists(atPath: audio.path) {
                resultPlayer.load(audioURL: audio)
            }
        }
        do {
            try modelContext.save()
        } catch {
            print("⚠️ Failed to save transcript: \(error)")
        }
    }
    
    // MARK: - Transcription
    
    func transcribeAudio(at url: URL) async throws {
        await MainActor.run {
            transcriptionProgress = 0.0
            streamingTranscript = ""
            processStartTime = Date()
            lastProgressUpdate = Date()
            monitor.startSystemMonitoring()

            // Only start Live Activity if in background, and only where iOS
            // isn't already showing the progress itself.
            if scenePhase == .background && !BackgroundWork.shared.systemShowsProgress {
                startLiveActivity()
            }
        }

        // The capture buttons stay live while the model loads, so by the time
        // we get here the load may still be running. Join it rather than
        // failing — the user's audio is already recorded and waiting.
        let engine = speechEngine
        if (engine == .whisper ? whisperKit == nil : !isModelLoaded), let prep = modelPrepTask {
            await MainActor.run {
                statusMessage = "Waiting for \(engineName) to finish loading…"
            }
            _ = await prep.value
        }

        let whisper = whisperKit
        guard engine == .whisper ? whisper != nil : engine.isDownloaded else {
            throw NSError(
                domain: "Whisper",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey:
                    "The transcription model isn't loaded. Open the model picker and tap Reload, then try again."]
            )
        }

        // Convert any input to 16 kHz mono 16-bit PCM WAV. This avoids
        // ExtAudioFile's broken AAC decoder on Designed-for-iPad-on-Mac
        // (error 1685348671 = 'dta?') and is what Whisper consumes
        // internally anyway, so no quality loss and faster startup.
        await MainActor.run {
            statusMessage = "Decoding audio…"
            conversionProgress = 0
        }

        let workURL: URL
        do {
            workURL = try await AudioConverter.convertToWhisperReadableWAV(url) { p in
                Task { @MainActor in conversionProgress = p }
            }
            await MainActor.run { conversionProgress = nil }
        } catch {
            await MainActor.run { conversionProgress = nil }
            await MainActor.run {
                statusMessage = "Audio conversion failed: \(error.localizedDescription)"
            }
            throw error
        }

        // The converted copy is scratch: it exists only to feed Whisper, and
        // the original is what gets kept for playback. Without this the WAVs
        // piled up in tmp — one per transcription, never reclaimed.
        defer { try? FileManager.default.removeItem(at: workURL) }

        // The envelope is measured from the ORIGINAL file, because that is what
        // gets kept for playback and what the backfill pass reads — computing it
        // from the converted 16 kHz mono copy would give the same recording two
        // slightly different shapes depending on which path produced it.
        // Falls back to the converted WAV, which is always readable, if the
        // source turns out to be a container AVAudioFile will not open.
        let envelope = await Task.detached(priority: .userInitiated) {
            AudioConverter.peakEnvelope(of: url) ?? AudioConverter.peakEnvelope(of: workURL)
        }.value
        let peakLevel = envelope?.peak

        var languageCode = selectedLanguage == "auto" ? nil : Languages.whisperCode(selectedLanguage)
        // The picked language is the one to write in. Speech in another is
        // transcribed in its own and translated afterwards: made to write
        // the picked one, Whisper translates roughly at best (Turbo was never
        // trained to). Only on a confident detection, where iOS translates.
        var translateFrom: String?
        if engine == .whisper, let wanted = languageCode, let whisper {
            await MainActor.run { statusMessage = "Listening for the language…" }
            if let spoken = try? await whisper.detectLanguage(audioPath: workURL.path),
               exp(spoken.langProbs[spoken.language] ?? -.infinity) >= 0.5,
               !TranscriptTranslator.reads(spoken.language, as: wanted),
               SpeechEngine.canaryCanTranslate(from: spoken.language, to: selectedLanguage)
                   ? true : await TranscriptTranslator.canTranslate(from: spoken.language, to: selectedLanguage) {
                languageCode = spoken.language
                translateFrom = spoken.language
            }
        }
        // Cantonese arrived with large-v3; Small's tokenizer has no <|yue|>,
        // and WhisperKit answers an unknown language token by decoding as
        // English. Written Chinese is the nearest thing Small can produce.
        if languageCode == "yue" && selectedModel == .small { languageCode = "zh" }
        let shouldDetectLanguage = (languageCode == nil)

        // Whisper's compression-ratio check exists to catch repetition loops.
        // It is computed over the UTF-8 bytes of the decoded text, and CJK
        // characters are three bytes each and compress extremely well — so
        // perfectly good Chinese, Japanese and Korean routinely score above the
        // 2.4 default, get treated as failed decodes, exhaust the temperature
        // fallbacks and end up dropped. That is why Chinese came back as
        // "no speech detected". Disable the check for those scripts and lean on
        // the log-prob and no-speech gates instead.
        let isCJK = ["zh", "ja", "ko"].contains(languageCode ?? "")

        // Audio captured off another device's speaker is quiet and reverberant,
        // which pushes average log-prob down and no-speech probability up. Both
        // gates are loosened so far-field recordings aren't silently discarded.
        let options = DecodingOptions(
            verbose: false,
            task: .transcribe,
            language: languageCode,
            temperature: 0.0,
            temperatureFallbackCount: 5,
            detectLanguage: shouldDetectLanguage,
            skipSpecialTokens: true,
            compressionRatioThreshold: isCJK ? nil : 2.8,
            logProbThreshold: -1.5,
            noSpeechThreshold: 0.8
        )

        let audioFile = try? AVAudioFile(forReading: workURL)
        let duration = Double(audioFile?.length ?? 0) / (audioFile?.fileFormat.sampleRate ?? 1.0)
        
        await MainActor.run {
            totalSegments = max(1, Int(ceil(duration / 30.0)))
        }
        
        var lastReportedProgress = 0.0
        // WhisperKit invokes this callback for every decoded token. Hopping to
        // the main actor that often — to format a status string and republish a
        // growing transcript — is what made the UI stutter while transcribing.
        // Coalesce to 10 Hz; the final state is written after transcribe()
        // returns, so dropping trailing intermediate frames costs nothing.
        // Four a second: each push redraws this screen.
        let throttle = ProgressThrottle(interval: 0.25)
        let stream = StreamingTranscriptBuffer()
        // Core ML on the GPU can't run off screen without background GPU
        // time: wait between tokens until it can.
        let usesGPU = await MainActor.run { loadedComputeMode == .gpu }

        var heard: [TranscriptionResult]
        if engine != .whisper {
            heard = [try await transcribeWithEngine(engine, at: workURL)]
        } else if let whisper {
          heard = try await whisper.transcribe(
            audioArray: AudioConverter.samples(of: workURL),
            decodeOptions: options,
            callback: { progress in
                if usesGPU { GPUGate.waitUntilOpen() }
                guard throttle.shouldPush() else { return nil }
                let windowId = progress.windowId
                let text = progress.text

                Task { @MainActor in
                    let currentTime = Date()

                    // Update segment counter
                    self.currentSegment = windowId + 1  // +1 for 1-based counting
                    
                    // Calculate precise progress
                    if self.totalSegments > 0 {
                        let rawProgress = Double(windowId + 1) / Double(self.totalSegments)
                        // Clamp between 0 and 0.99 (never show 100% until complete)
                        self.transcriptionProgress = min(0.99, max(0.0, rawProgress))

                        // Mirror it into the system's background banner.
                        self.transcriptionJob?.update(self.transcriptionProgress)
                    }
                    
                    // Update streaming text. Merged across windows so the live
                    // view accumulates rather than resetting each window.
                    if !text.isEmpty {
                        self.streamingTranscript = self.inChosenScript(stream.update(window: windowId, text: text))
                    }

                    // Segments per second, measured on actual decode windows
                    // rather than callback count.
                    let totalElapsed = currentTime.timeIntervalSince(self.processStartTime ?? currentTime)
                    if totalElapsed > 0 {
                        self.segmentsPerSecond = Double(self.currentSegment) / totalElapsed
                    }
                    
                    // Update status message
                    let elapsed = self.getElapsedTime()
                    let remaining = self.getRemainingTime()
                    self.statusMessage = String(format: "Processing: %.0f%% | %d/%d segments | %.1f seg/s | %@ elapsed | %@ remaining",
                                               self.transcriptionProgress * 100,
                                               self.currentSegment,
                                               self.totalSegments,
                                               self.segmentsPerSecond,
                                               self.formatDuration(elapsed),
                                               self.formatDuration(remaining))
                    
                    // Update Live Activity every 5% progress change (only if in background)
                    if self.scenePhase == .background && abs(self.transcriptionProgress - lastReportedProgress) >= 0.05 {
                        self.updateLiveActivity()
                        lastReportedProgress = self.transcriptionProgress
                    }
                }
                return nil
            }
        )
        } else {
            heard = []
        }

        // Into the picked language. Whisper's source was found above; the
        // other engines' is read off their text (Canary told German turns
        // English speech into German itself, so there may be nothing to do).
        var translatedFrom: String?
        var spoken: [TranscriptionResult]?
        var translationProblem: String?
        let wanted = selectedLanguage
        if wanted != "auto", !heard.isEmpty,
           let source = translateFrom ?? (engine == .whisper ? nil
               : TranscriptTranslator.detect(heard.map(\.text).joined(separator: " "))),
           !TranscriptTranslator.reads(source, as: wanted) {
            await MainActor.run { statusMessage = "Translating into \(Languages.englishName(wanted))…" }
            do {
                if await TranscriptTranslator.canTranslate(from: source, to: wanted) {
                    let asSpoken = heard
                    heard = try await TranscriptTranslator.shared.translate(heard, from: source, to: wanted)
                    translatedFrom = source
                    spoken = asSpoken
                } else if SpeechEngine.canaryCanTranslate(from: source, to: wanted) {
                    // Canary listens to the recording again, and writes both.
                    let both = try await SpeechRunner.shared.translate(
                        AudioConverter.samples(of: workURL), from: source, to: wanted,
                        progress: { done in
                            Task { @MainActor in
                                statusMessage = String(format: "Translating into %@: %.0f%%", Languages.englishName(wanted), done * 100)
                            }
                        },
                        isCancelled: { GPUGate.waitUntilOpen(); return Task.isCancelled })
                    if engine == .whisper { await SpeechRunner.shared.unload() }
                    if !both.translated.text.isEmpty {
                        heard = [both.translated]
                        translatedFrom = source
                        spoken = [both.spoken]
                    }
                }
            } catch {
                if engine == .whisper { await SpeechRunner.shared.unload() }
                translationProblem = "It couldn't be translated into \(Languages.englishName(wanted)), so the transcript is in \(Languages.englishName(source)). \(error.localizedDescription)"
            }
        }

        // Still in another language, and nothing said so: say it.
        if wanted != "auto", translatedFrom == nil, translationProblem == nil {
            let text = heard.map(\.text).joined(separator: " ")
            if TranscriptTranslator.isPlainlyNot(text, in: wanted), let source = TranscriptTranslator.detect(text) {
                translationProblem = await TranscriptTranslator.problem(from: source, to: wanted)
                if SpeechEngine.canaryTranslates(from: source, to: wanted), !SpeechEngine.canary.isDownloaded {
                    translationProblem! += " The Canary model can: download it from the model list (\(SpeechEngine.canary.sizeLabel)), then transcribe this again."
                }
            }
        }

        let results = heard, translatedFromSource = translatedFrom, problem = translationProblem, originals = spoken
        await MainActor.run {
            transcriptionProgress = 1.0
            
            if scenePhase == .background {
                sendCompletionNotification()
            }
            
            if !results.isEmpty {
                // Trim before testing — a result made only of whitespace used to
                // sail through this check and land an empty transcript in the
                // library.
                let fullText = inChosenScript(results
                    .map { $0.text }
                    .joined(separator: "\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines))

                if !fullText.isEmpty {
                    let detectedLanguage = translatedFromSource ?? results.first?.language ?? "Unknown"
                    if selectedLanguage == "auto" {
                        self.detectedLanguageCode = results.first?.language
                    } else {
                        self.detectedLanguageCode = nil
                    }

                    // Persist to SwiftData library
                    self.lastTranscriptionResults = results
                    self.saveTranscriptToLibrary(audioURL: url, results: results, fullText: fullText, waveform: envelope?.buckets,
                                                 translatedFrom: translatedFromSource, originals: originals)
                    
                    var totalDuration: Double = 0.0
                    for result in results {
                        if !result.segments.isEmpty, let lastSegment = result.segments.last {
                            totalDuration = max(totalDuration, Double(lastSegment.end))
                        }
                    }
                    
                    let selectedLangName = supportedLanguages.first(where: { $0.code == selectedLanguage })?.name ?? "Auto Detect"

                    transcript = fullText
                    transcriptWaveform = envelope?.buckets
                    transcriptMeta = TranscriptMeta(
                        detectedLanguage: detectedLanguage == "Unknown" ? nil : detectedLanguage,
                        selectedLanguageName: selectedLangName,
                        audioDuration: totalDuration,
                        processingTime: getElapsedTime(),
                        modelName: translatedFromSource.map { "\(engineName) · from \(Languages.englishName($0))" } ?? engineName,
                        // Actual speech segments, not the number of
                        // TranscriptionResults — WhisperKit returns one result
                        // per file, so this read "SEGMENTS 1" for every
                        // transcript regardless of length.
                        segmentCount: results.reduce(0) { $0 + $1.segments.count }
                    )
                    // A translation that failed is said beside the transcript.
                    errorMessage = problem
                } else {
                    reportEmptyTranscript(peak: peakLevel)
                }
            } else {
                reportEmptyTranscript(peak: peakLevel)
            }

            streamingTranscript = ""
            isProcessing = false
            statusMessage = ""
            transcriptionProgress = 0.0
            monitor.stopSystemMonitoring()
            endLiveActivity()
            transcriptionJob?.finish(success: errorMessage == nil)
            transcriptionJob = nil
            PendingAudio.shared.active = nil
            PendingAudio.shared.refresh()
        }
    }
}



// MARK: - Progress Throttle

/// Coalesces a high-frequency callback down to a fixed rate.
///
/// WhisperKit reports progress per decoded token. Forwarding each one to the
/// main actor meant hundreds of view invalidations a second while a
/// transcription ran. Accessed only from WhisperKit's serial decode thread, so
/// the unsynchronised state is safe.
final class ProgressThrottle: @unchecked Sendable {
    private let interval: TimeInterval
    private var lastPush: Date = .distantPast

    init(interval: TimeInterval) {
        self.interval = interval
    }

    /// True at most once per `interval`.
    func shouldPush() -> Bool {
        let now = Date()
        guard now.timeIntervalSince(lastPush) >= interval else { return false }
        lastPush = now
        return true
    }
}

// MARK: - Streaming Transcript Buffer

/// Accumulates decode windows so the live view grows as the audio is read.
///
/// `TranscriptionProgress.text` carries only the CURRENT window's tokens, so
/// assigning it straight to the view replaced everything every 30 seconds — on
/// a long recording you only ever saw the last half-minute. Keyed by
/// `windowId`, because later callbacks refine a window already seen and
/// windows can complete out of order when several workers run at once.
final class StreamingTranscriptBuffer: @unchecked Sendable {
    private var windows: [Int: String] = [:]

    func update(window: Int, text: String) -> String {
        windows[window] = text
        return windows
            .sorted { $0.key < $1.key }
            .map(\.value)
            .joined(separator: " ")
            .replacingOccurrences(of: "  ", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - Pressable Button Style
struct PressableButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.97 : 1.0)
            .brightness(configuration.isPressed ? -0.04 : 0)
            .animation(.spring(response: 0.25, dampingFraction: 0.7), value: configuration.isPressed)
    }
}

// MARK: - Live Activity Attributes (For Main App)
@available(iOS 16.2, *)
struct TranscriptionAttributes: ActivityAttributes {
    public struct ContentState: Codable, Hashable {
        var progress: Double
        var currentSegment: Int
        var totalSegments: Int
        var status: String
    }
    
    var fileName: String
}

struct ContentView_Previews: PreviewProvider {
    static var previews: some View {
        ContentView()
    }
}


// MARK: - Result playback

/// The finished run's waveform and transport. Observes the player itself,
/// so the playhead redraws this and not the Transcribe screen.
private struct ResultTransport: View {
    @ObservedObject var player: TranscriptPlayer
    let buckets: [Float]
    let height: CGFloat

    var body: some View {
        let playable = player.duration > 0
        VStack(spacing: 10) {
            WaveformView(
                buckets: buckets,
                progress: playable ? player.currentTime / player.duration : nil,
                idleColor: Studio.mute.opacity(0.55),
                onScrub: playable ? { f in player.seek(to: f * player.duration) } : nil
            )
            .frame(height: height)

            if playable {
                HStack(spacing: 14) {
                    Button { player.seek(to: max(0, player.currentTime - 10)) } label: {
                        Image(systemName: "gobackward.10")
                            .font(.system(size: 15))
                            .foregroundColor(Studio.ink.opacity(0.62))
                    }
                    .accessibilityLabel("Back 10 seconds")
                    Button { player.togglePlayPause() } label: {
                        Image(systemName: player.isPlaying ? "pause.fill" : "play.fill")
                            .font(.system(size: 13))
                            .foregroundColor(Studio.onAccent)
                            .frame(width: 32, height: 32)
                            .background(Circle().fill(Studio.accent))
                    }
                    .accessibilityLabel(player.isPlaying ? "Pause" : "Play")
                    Button { player.seek(to: min(player.duration, player.currentTime + 10)) } label: {
                        Image(systemName: "goforward.10")
                            .font(.system(size: 15))
                            .foregroundColor(Studio.ink.opacity(0.62))
                    }
                    .accessibilityLabel("Forward 10 seconds")
                    Spacer()
                    Text("\(TranscriptExporter.formatTimestamp(player.currentTime)) / \(TranscriptExporter.formatTimestamp(player.duration))")
                        .font(Studio.mono(11))
                        .foregroundColor(Studio.mute)
                        .monospacedDigit()
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(RoundedRectangle(cornerRadius: Studio.corner).fill(Studio.sunk))
    }
}

/// The finished run's segments, the one under the playhead highlighted;
/// each row seeks there. Lazy, so a long transcript lays out only what
/// shows, and the playhead finds its row by binary search.
///
/// The player is held, not observed, as in TranscriptDetailView: its
/// playhead moves ten times a second, and observing it redrew the whole
/// list each time. Only a change of row is kept, and the segments are
/// sorted once rather than on every redraw of the Transcribe screen.
private struct ResultSegmentList: View {
    let player: TranscriptPlayer
    let record: SavedTranscript
    let textSize: CGFloat
    let display: TranslationDisplay

    @State private var segments: [SavedSegment] = []
    @State private var active: Int?

    private func index(at now: Double) -> Int? {
        guard player.duration > 0 else { return nil }
        var low = 0, high = segments.count - 1
        while low <= high {
            let mid = (low + high) / 2
            if segments[mid].startTime <= now { low = mid + 1 } else { high = mid - 1 }
        }
        guard high >= 0, now < segments[high].endTime else { return nil }
        return high
    }

    var body: some View {
        LazyVStack(spacing: 1) {
            ForEach(segments.indices, id: \.self) { index in
                let segment = segments[index]
                ResultSegmentRow(segment: segment, active: index == active, textSize: textSize, display: display) {
                    player.seek(to: segment.startTime)
                }
                .equatable()
            }
        }
        .onAppear(perform: sort)
        .onChange(of: record.id) { _, _ in sort() }
        .onReceive(player.$currentTime) { now in
            let row = index(at: now)
            if row != active { active = row }
        }
    }

    private func sort() {
        segments = record.orderedSegments
        active = index(at: player.currentTime)
    }
}

private struct ResultSegmentRow: View, Equatable {
    let segment: SavedSegment
    let active: Bool
    let textSize: CGFloat
    let display: TranslationDisplay
    let seek: () -> Void

    static func == (a: Self, b: Self) -> Bool {
        a.segment.id == b.segment.id && a.active == b.active && a.textSize == b.textSize && a.display == b.display
    }

    var body: some View {
        Button(action: seek) {
            HStack(alignment: .top, spacing: 12) {
                Text(TranscriptExporter.formatTimestamp(segment.startTime))
                    .font(Studio.mono(11))
                    .foregroundColor(active ? Studio.accent : Studio.mute)
                    .frame(width: 44, alignment: .leading)
                    .padding(.top, 2)

                if let speaker = segment.speaker, !speaker.isEmpty {
                    Text(speaker)
                        .font(Studio.mono(11))
                        .foregroundColor(Studio.accent)
                        .frame(width: 76, alignment: .leading)
                        .padding(.top, 2)
                }

                SegmentWords(text: segment.text, original: segment.originalText, display: display, size: textSize)
                    .lineSpacing(5)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .multilineTextAlignment(.leading)
                    .textSelection(.enabled)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 10)
            .background(
                RoundedRectangle(cornerRadius: 6)
                    .fill(active ? Studio.accent.opacity(0.10) : Color.clear)
            )
            .overlay(alignment: .leading) {
                Rectangle()
                    .fill(active ? Studio.accent : Color.clear)
                    .frame(width: 2)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}


/// The ring that keeps expanding from the record button while it records.
/// Its own view, so it starts animating as it appears — inside the button
/// the value it animated never changed while it was on screen.
private struct RecordPulse: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var expanded = false

    var body: some View {
        Circle()
            .stroke(Studio.hot.opacity(0.5), lineWidth: 2)
            .frame(width: 84, height: 84)
            .scaleEffect(expanded ? 1.18 : 1.0)
            .opacity(expanded ? 0 : 1)
            .onAppear {
                guard !reduceMotion else { return }
                withAnimation(.easeOut(duration: 1.2).repeatForever(autoreverses: false)) { expanded = true }
            }
    }
}
