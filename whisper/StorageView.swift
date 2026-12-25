import SwiftData
import SwiftUI

/// The downloaded models, listed and deleted by the Storage screen.
///
/// The Music and Image tabs have their own delete buttons, but on the China
/// mainland App Store those tabs are hidden, and the models downloaded
/// before that stayed on the device with no way in the app to remove them.
enum StoredModels {
    /// Posted after a model is deleted here, for the screens that show
    /// whether theirs is on the device.
    static let changed = Notification.Name("StoredModels.changed")

    /// The transcription models being loaded or compiled, by the name shown
    /// here. Counted: a load that was cancelled can overlap the next one.
    @MainActor private static var reading: [String: Int] = [:]
    @MainActor static func startReading(_ name: String) { reading[name, default: 0] += 1 }
    @MainActor static func stopReading(_ name: String) {
        let left = (reading[name] ?? 0) - 1
        reading[name] = left > 0 ? left : nil
    }

    /// What is reading or writing this model's files, to tell the user, or
    /// nil if it can go. Only work that uses the model counts: a
    /// transcription model loads at every launch, and that is no reason to
    /// keep a picture model.
    @MainActor static func blocker(_ item: Item) -> String? {
        if case .speech = item.group {
            if reading[item.name] != nil { return "\(item.name) is being loaded. Try again when it's ready." }
            // Deleting one of these unloads whichever of them is in memory.
            if case .speech = item.removal,
               let other = reading.keys.first(where: { name in SpeechEngine.allCases.contains { $0 != .whisper && $0.displayName == name } }) {
                return "\(other) is being loaded. Try again when it's ready."
            }
        }
        switch item.removal {
        case .folder(let url), .speech(let url): return blocker(item.group, folder: url)
        case .picture: return blocker(.pictures, folder: pictureFolder)
        case .song: return blocker(.music, folder: musicFolder)
        case .imported: return blocker(.yours, folder: YourModels.folder)
        }
    }

    @MainActor static func blocker(_ group: Group, folder: URL? = nil) -> String? {
        if let folder = folder ?? (group == .pictures ? pictureFolder : group == .music ? musicFolder : nil),
           WeightFetcher.isFetching(in: folder) {
            return "A model is still downloading there. Wait for it to finish, or stop it, then delete."
        }
        let work = BackgroundWork.shared
        switch group {
        case .speech:
            if ScreenAwake.holds(.live) { return "Live is listening. Stop it, then delete the model." }
            if work.isUsing(.speech) || PendingAudio.shared.active != nil {
                return "A recording is being transcribed. Wait for it to finish, or stop it, then delete the model."
            }
            if VoiceStudio.shared.phase != .idle { return "Speak in my voice is busy. Wait for it to finish, then delete the model." }
        case .pictures, .music, .yours:
            if group != .music, work.isUsing(.pictures) || ScreenAwake.holds(.picture) {
                return "A picture is being made. Wait for it to finish, or stop it, then delete the model."
            }
            if group != .pictures, work.isUsing(.music) || ScreenAwake.holds(.song) {
                return "A song is being made. Wait for it to finish, or stop it, then delete the model."
            }
            if ScreenAwake.holds(.modelImport) { return "One of your models is being converted. Wait for it to finish, then delete." }
        }
        return nil
    }

    enum Group: String, CaseIterable, Sendable {
        case speech = "Transcription and Live"
        case pictures = "Picture models"
        case music = "Music models"
        case yours = "Your models"
    }

    struct Item: Identifiable, Sendable {
        enum Removal: Sendable {
            case folder(URL)
            /// A folder whose model `SpeechRunner` may have loaded.
            case speech(URL)
            case picture(ImageModel)
            case song(MusicModel)
            case imported(ImportedModel)
        }
        let group: Group
        let name: String
        let detail: String
        let bytes: Int64
        let removal: Removal
        var id: String { "\(group.rawValue)/\(name)" }
    }

    struct Contents: Sendable {
        var items: [Item] = []
        /// What each group takes on disk, unfinished downloads and parts
        /// that models share included, so it can be more than its items.
        var totals: [Group: Int64] = [:]
    }

    static let documents = URL.documentsDirectory
    static let pictureFolder = documents.appendingPathComponent("ImageModels", isDirectory: true)
    static let musicFolder = documents.appendingPathComponent("MusicModels", isDirectory: true)

    /// Reads the disk: call it off the main thread.
    static func read(imported: [ImportedModel]) -> Contents {
        var contents = Contents()
        func add(_ name: String, _ detail: String, _ folder: URL, _ removal: Item.Removal) {
            let bytes = size(of: folder)
            guard bytes > 0 else { return }
            contents.items.append(Item(group: .speech, name: name, detail: detail, bytes: bytes, removal: removal))
            contents.totals[.speech, default: 0] += bytes
        }

        let whisper = documents.appendingPathComponent("Models/models/argmaxinc/whisperkit-coreml", isDirectory: true)
        for model in ContentView.WhisperModel.allCases {
            let folder = whisper.appendingPathComponent(model.rawValue, isDirectory: true)
            add("Whisper \(model.displayName)", "Transcribe", folder, .folder(folder))
        }
        for engine in SpeechEngine.allCases where engine != .whisper {
            add(engine.displayName, engine == .nemotron ? "Live" : "Transcribe", engine.directory, .speech(engine.directory))
        }
        add("Qwen3-TTS", "Speak in my voice", VoiceModel.directory, .speech(VoiceModel.directory))

        for model in ImageModel.allCases {
            let files = model.removableFiles
            guard !files.isEmpty, model.isDownloaded || files.contains(where: { file in
                !ImageModel.allCases.contains { $0 != model && $0.ownFiles.contains { same($0, file) } }
            }) else { continue }
            contents.items.append(Item(group: .pictures, name: model.displayName,
                                       detail: model.isDownloaded ? "Image" : "Image · download not finished",
                                       bytes: files.reduce(0) { $0 + $1.file.installedBytes }, removal: .picture(model)))
        }
        let rewriter = size(of: ImageModel.rewriterDirectory)
        if rewriter > 0 {
            contents.items.append(Item(group: .pictures, name: "Enhance prompt", detail: "Image", bytes: rewriter,
                                       removal: .folder(ImageModel.rewriterDirectory)))
        }
        contents.totals[.pictures] = size(of: pictureFolder)

        for model in MusicModel.allCases {
            let files = model.removableFiles
            guard !files.isEmpty, model.isDownloaded || files.contains(where: { file in
                !MusicModel.allCases.contains { $0 != model && $0.ownFiles.contains { same($0, file) } }
            }) else { continue }
            contents.items.append(Item(group: .music, name: model.displayName,
                                       detail: model.isDownloaded ? "Music" : "Music · download not finished",
                                       bytes: files.reduce(0) { $0 + $1.file.installedBytes }, removal: .song(model)))
        }
        contents.totals[.music] = size(of: musicFolder)

        for model in imported {
            contents.items.append(Item(group: .yours, name: model.name, detail: "Converted, runs with \(model.baseName)",
                                       bytes: model.bytes, removal: .imported(model)))
        }
        let originals = (try? FileManager.default.contentsOfDirectory(at: YourModels.folder, includingPropertiesForKeys: nil)) ?? []
        for file in originals where file.pathExtension.lowercased() == "gguf" {
            contents.items.append(Item(group: .yours, name: file.lastPathComponent, detail: "The file you added",
                                       bytes: size(of: file), removal: .folder(file)))
        }
        contents.totals[.yours] = contents.items.filter { $0.group == .yours }.reduce(0) { $0 + $1.bytes }
        return contents
    }

    private static func same(_ a: ImageModel.Placed, _ b: ImageModel.Placed) -> Bool {
        a.file.path == b.file.path && a.directory == b.directory
    }

    /// Bytes on disk of a file, or of everything in a folder.
    static func size(of url: URL) -> Int64 {
        let keys: Set<URLResourceKey> = [.isDirectoryKey, .fileSizeKey]
        guard let values = try? url.resourceValues(forKeys: keys) else { return 0 }
        guard values.isDirectory == true else { return Int64(values.fileSize ?? 0) }
        guard let all = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys)) else { return 0 }
        var bytes: Int64 = 0
        for case let file as URL in all { bytes += Int64((try? file.resourceValues(forKeys: keys))?.fileSize ?? 0) }
        return bytes
    }

    @MainActor static func delete(_ item: Item) async {
        switch item.removal {
        case .folder(let url): try? FileManager.default.removeItem(at: url)
        case .speech(let url):
            await SpeechRunner.shared.unload()
            try? FileManager.default.removeItem(at: url)
        case .picture(let model): model.deleteDownload()
        case .song(let model): model.deleteDownload()
        case .imported(let model): YourModels.shared.delete(model)
        }
        NotificationCenter.default.post(name: changed, object: nil)
    }

    /// Every picture or music model, with whatever unfinished downloads and
    /// earlier versions left behind. What was made with them stays.
    @MainActor static func deleteAll(_ group: Group) {
        switch group {
        case .pictures: try? FileManager.default.removeItem(at: pictureFolder)
        case .music: try? FileManager.default.removeItem(at: musicFolder)
        case .speech, .yours: return
        }
        NotificationCenter.default.post(name: changed, object: nil)
    }
}

/// As `ImageModel`'s in ImageStorage: ACE-Step's versions share most files.
extension MusicModel {
    var ownFiles: [ImageModel.Placed] { weightFiles.map { ($0, weightsDirectory) } }
    var isDownloaded: Bool { ownFiles.allSatisfy { $0.file.isPresent(in: $0.directory) } }

    /// Those in place that no other fully downloaded version reads.
    var removableFiles: [ImageModel.Placed] {
        let others = MusicModel.allCases.filter { $0 != self && $0.isDownloaded }
        return ownFiles.filter { item in
            item.file.isPresent(in: item.directory) && !others.contains { other in
                other.ownFiles.contains { $0.file.path == item.file.path && $0.directory == item.directory }
            }
        }
    }

    func deleteDownload() {
        for item in removableFiles {
            for name in WeightFile.topLevelNames([item.file]) {
                try? FileManager.default.removeItem(at: item.directory.appendingPathComponent(name))
            }
        }
    }
}

/// The user's own files, by where they come from.
enum StoredFileKind: String, CaseIterable, Hashable {
    case recordings, waiting, pictures, songs, unlisted

    var title: String {
        switch self {
        case .recordings: return "Recordings"
        case .waiting:    return "Not transcribed yet"
        case .pictures:   return "Pictures"
        case .songs:      return "Songs"
        case .unlisted:   return "Not in the library"
        }
    }

    var icon: String {
        switch self {
        case .recordings: return "waveform"
        case .waiting:    return "clock"
        case .pictures:   return "photo"
        case .songs:      return "music.note"
        case .unlisted:   return "questionmark.folder"
        }
    }

    var note: String {
        switch self {
        case .recordings: return "Deleting a recording here keeps its transcript in the library, without the sound."
        case .waiting:    return "Audio whose transcription didn't finish. It has no transcript yet, so deleting it loses it."
        case .pictures:   return "Pictures you made. Deleting one removes it from the Image tab's history too."
        case .songs:      return "Songs you made. Deleting one removes it from the Music tab's history too."
        case .unlisted:   return "Sound and picture files in the app's folder that nothing in the library uses. Open or share one to see what it is."
        }
    }
}

struct StoredFile: Identifiable, Hashable {
    let kind: StoredFileKind
    let url: URL
    let title: String
    let date: Date
    let bytes: Int64
    var record: PersistentIdentifier?
    var id: URL { url }
}

@MainActor
enum StoredFiles {
    static func read(_ context: ModelContext) -> [StoredFile] {
        var files: [StoredFile] = []
        func add(_ kind: StoredFileKind, _ url: URL, _ title: String, _ date: Date, _ record: PersistentIdentifier?) {
            guard FileManager.default.fileExists(atPath: url.path) else { return }
            files.append(StoredFile(kind: kind, url: url, title: title, date: date,
                                    bytes: StoredModels.size(of: url), record: record))
        }
        // Without the full text, which can be long.
        var kept = FetchDescriptor<SavedTranscript>()
        kept.propertiesToFetch = [\.title, \.createdAt, \.audioFilePath]
        let transcripts = try? context.fetch(kept)
        let songs = try? context.fetch(FetchDescriptor<SavedMusic>())
        let pictures = try? context.fetch(FetchDescriptor<SavedImage>())
        for item in transcripts ?? [] {
            if let path = item.audioFilePath {
                add(.recordings, AudioFiles.urlForRelativePath(path), item.title, item.createdAt, item.persistentModelID)
            }
        }
        for item in songs ?? [] {
            if let url = item.audioURL { add(.songs, url, item.prompt, item.createdAt, item.persistentModelID) }
        }
        for item in pictures ?? [] { add(.pictures, item.fileURL, item.prompt, item.createdAt, item.persistentModelID) }

        PendingAudio.shared.refresh()
        for item in PendingAudio.shared.items where item.url != PendingAudio.shared.active {
            add(.waiting, item.url, item.name, item.added, nil)
        }

        // Only when the whole library could be read: with the stand-in store
        // the app opens on when its own won't, every file would be listed.
        let real = context.container.configurations.allSatisfy { !$0.isStoredInMemoryOnly }
        if real, transcripts != nil, songs != nil, pictures != nil {
            // By folder and name: iOS spells the path to a container two ways.
            func key(_ url: URL) -> String { url.pathComponents.suffix(2).joined(separator: "/") }
            let used = Set(files.map { key($0.url) })
            for folder in [AudioFiles.folderURL, ImageFiles.folderURL] {
                let present = (try? FileManager.default.contentsOfDirectory(
                    at: folder, includingPropertiesForKeys: [.creationDateKey], options: [.skipsHiddenFiles])) ?? []
                for url in present where !used.contains(key(url)) {
                    let date = (try? url.resourceValues(forKeys: [.creationDateKey]))?.creationDate ?? .distantPast
                    add(.unlisted, url, url.lastPathComponent, date, nil)
                }
            }
        }
        return files
    }

    static func delete(_ files: [StoredFile], in context: ModelContext) {
        for file in files {
            switch file.kind {
            case .recordings:
                if let id = file.record, let item = context.model(for: id) as? SavedTranscript { item.audioFilePath = nil }
            case .pictures:
                ImageThumbnails.forget(file.url)
                if let id = file.record { context.delete(context.model(for: id)) }
            case .songs:
                if let id = file.record { context.delete(context.model(for: id)) }
            case .waiting, .unlisted:
                break
            }
            try? FileManager.default.removeItem(at: file.url)
        }
        try? context.save()
        PendingAudio.shared.refresh()
    }
}

/// What the app keeps on the device, with a delete button for each: the
/// models it downloaded and the files the user made.
struct StorageView: View {
    @Environment(\.modelContext) private var modelContext
    @Environment(\.dismiss) private var dismiss
    @State private var models: StoredModels.Contents?
    @State private var files: [StoredFile] = []
    @State private var free: Int64?
    @State private var deleting: StoredModels.Item?
    @State private var deletingAll: StoredModels.Group?
    @State private var blocked: String?
    private let offersGeneration = GenerationAvailability.shared.offersGeneration

    private var total: Int64 {
        (models?.totals.values.reduce(0, +) ?? 0) + files.reduce(0) { $0 + $1.bytes }
    }

    var body: some View {
        NavigationStack {
            List {
                summary
                ForEach(StoredModels.Group.allCases, id: \.self) { section($0) }
                fileSection
            }
            .scrollContentBackground(.hidden)
            .background(Studio.bg.ignoresSafeArea())
            .navigationTitle("Storage")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } }
            }
            .navigationDestination(for: StoredFileKind.self) { kind in
                StoredFilesView(kind: kind, files: files.filter { $0.kind == kind }) { chosen in
                    StoredFiles.delete(chosen, in: modelContext)
                    Task { await refresh() }
                }
            }
            .task { await refresh() }
            .confirmationDialog(deleting.map { "Delete \($0.name)?" } ?? "", isPresented: Binding(
                get: { deleting != nil }, set: { if !$0 { deleting = nil } }), titleVisibility: .visible) {
                if let item = deleting {
                    Button("Delete \(ImageModel.formatBytes(item.bytes))", role: .destructive) {
                        delete(unless: StoredModels.blocker(item)) { await StoredModels.delete(item) }
                    }
                }
            } message: {
                Text(deleting.map(explanation) ?? "")
            }
            .confirmationDialog(deletingAll.map { "Delete all \($0.rawValue.lowercased())?" } ?? "", isPresented: Binding(
                get: { deletingAll != nil }, set: { if !$0 { deletingAll = nil } }), titleVisibility: .visible) {
                if let group = deletingAll {
                    Button("Delete \(ImageModel.formatBytes(models?.totals[group] ?? 0))", role: .destructive) {
                        delete(unless: StoredModels.blocker(group)) { StoredModels.deleteAll(group) }
                    }
                }
            } message: {
                Text(deletingAll == .music ? "The songs you made stay." : "The pictures you made stay.")
            }
            .alert("Can't delete it yet", isPresented: Binding(
                get: { blocked != nil }, set: { if !$0 { blocked = nil } })) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(blocked ?? "")
            }
        }
    }

    private var summary: some View {
        Section {
            VStack(alignment: .leading, spacing: 4) {
                Text(models == nil ? "Measuring…" : "\(ImageModel.formatBytes(total)) used")
                    .font(Studio.text(20, weight: .semibold))
                    .foregroundColor(Studio.ink)
                if let free {
                    Text("\(ImageModel.formatBytes(free)) free on this \(UIDevice.current.model)")
                        .font(Studio.text(13))
                        .foregroundColor(Studio.mute)
                }
            }
            .listRowBackground(Studio.panel)
        }
    }

    @ViewBuilder private func section(_ group: StoredModels.Group) -> some View {
        let items = models?.items.filter { $0.group == group } ?? []
        let bytes = models?.totals[group] ?? 0
        let hasAll = group == .pictures || group == .music
        if bytes > 0 {
            Section {
                ForEach(items) { item in
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.name).font(Studio.text(15, weight: .medium)).foregroundColor(Studio.ink)
                            Text(item.detail).font(Studio.text(12)).foregroundColor(Studio.mute)
                        }
                        Spacer(minLength: 8)
                        Text(ImageModel.formatBytes(item.bytes)).font(Studio.mono(12)).foregroundColor(Studio.mute)
                        Button { deleting = item } label: { Image(systemName: "trash").foregroundColor(Studio.hot) }
                            .buttonStyle(.borderless)
                            .accessibilityLabel("Delete \(item.name)")
                    }
                    .listRowBackground(Studio.panel)
                }
                if hasAll {
                    Button(role: .destructive) { deletingAll = group } label: {
                        Text("Delete all \(group.rawValue.lowercased()) (\(ImageModel.formatBytes(bytes)))")
                            .font(Studio.text(14, weight: .medium))
                            .foregroundColor(Studio.hot)
                    }
                    .listRowBackground(Studio.panel)
                }
            } header: {
                Text(group.rawValue)
            } footer: {
                if hasAll, !offersGeneration {
                    Text("Making \(group == .music ? "music" : "pictures") isn't offered on your App Store, so nothing in the app uses these.")
                }
            }
        }
    }

    @ViewBuilder private var fileSection: some View {
        if !files.isEmpty {
            Section("Your files") {
                ForEach(StoredFileKind.allCases, id: \.self) { kind in
                    let own = files.filter { $0.kind == kind }
                    if !own.isEmpty {
                        NavigationLink(value: kind) {
                            HStack {
                                Label(kind.title, systemImage: kind.icon)
                                    .font(Studio.text(15, weight: .medium))
                                    .foregroundColor(Studio.ink)
                                Spacer()
                                Text("\(own.count) · \(ImageModel.formatBytes(own.reduce(0) { $0 + $1.bytes }))")
                                    .font(Studio.mono(12))
                                    .foregroundColor(Studio.mute)
                            }
                        }
                        .listRowBackground(Studio.panel)
                    }
                }
            }
        }
    }

    private func explanation(_ item: StoredModels.Item) -> String {
        switch item.removal {
        case .imported:
            return "The converted model leaves this device. If its .gguf is still in Your Models, it's converted again."
        case .folder where item.group == .yours:
            return "The .gguf leaves this device. A model already converted from it keeps working."
        case .picture, .song, .folder, .speech:
            return !offersGeneration && item.group != .speech
                ? "Its files leave this device."
                : "Its files leave this device. It downloads again the next time you use it."
        }
    }

    /// Asked when the button is pressed: work may have started meanwhile.
    private func delete(unless blocker: String?, _ delete: @escaping @MainActor () async -> Void) {
        if let blocker {
            blocked = blocker
            return
        }
        Task {
            await delete()
            await refresh()
        }
    }

    private func refresh() async {
        let imported = YourModels.shared.models
        files = StoredFiles.read(modelContext)
        (models, free) = await Task.detached(priority: .userInitiated) {
            let values = try? StoredModels.documents.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            return (StoredModels.read(imported: imported), values?.volumeAvailableCapacityForImportantUsage)
        }.value
    }
}

/// One kind of the user's files, biggest or newest first, to share or delete.
struct StoredFilesView: View {
    let kind: StoredFileKind
    let files: [StoredFile]
    let onDelete: ([StoredFile]) -> Void

    @AppStorage("storageSortsBySize") private var bySize = true
    @State private var selection: Set<URL> = []
    @State private var editMode = EditMode.inactive
    @State private var deleting: [StoredFile] = []

    private var shown: [StoredFile] {
        files.sorted { bySize ? $0.bytes > $1.bytes : $0.date > $1.date }
    }

    var body: some View {
        List(selection: $selection) {
            Section {
                ForEach(shown) { file in
                    row(file)
                        .listRowBackground(Studio.panel)
                        .swipeActions {
                            // Not the destructive role: the row would go before the question is answered.
                            Button { deleting = [file] } label: { Label("Delete", systemImage: "trash") }
                                .tint(Studio.hot)
                        }
                }
            } footer: {
                Text(kind.note)
            }
        }
        .scrollContentBackground(.hidden)
        .background(Studio.bg.ignoresSafeArea())
        .navigationTitle(kind.title)
        .navigationBarTitleDisplayMode(.inline)
        .environment(\.editMode, $editMode)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                Menu {
                    Picker("Sort", selection: $bySize) {
                        Text("Biggest first").tag(true)
                        Text("Newest first").tag(false)
                    }
                } label: { Label("Sort", systemImage: "arrow.up.arrow.down") }
                Button(editMode.isEditing ? "Cancel" : "Select") {
                    withAnimation { editMode = editMode.isEditing ? .inactive : .active }
                    selection = []
                }
            }
            ToolbarItemGroup(placement: .bottomBar) {
                if editMode.isEditing {
                    let all = selection.count == files.count
                    Button(all ? "Select none" : "Select all") { selection = all ? [] : Set(files.map(\.id)) }
                    Spacer()
                    Button("Delete (\(selection.count))") { deleting = files.filter { selection.contains($0.id) } }
                        .tint(Studio.hot)
                        .disabled(selection.isEmpty)
                }
            }
        }
        .confirmationDialog(deleting.count == 1 ? "Delete this file?" : "Delete \(deleting.count) files?", isPresented: Binding(
            get: { !deleting.isEmpty }, set: { if !$0 { deleting = [] } }), titleVisibility: .visible) {
            let chosen = deleting
            Button("Delete \(ImageModel.formatBytes(chosen.reduce(0) { $0 + $1.bytes }))", role: .destructive) {
                onDelete(chosen)
                selection = []
                editMode = .inactive
            }
        } message: {
            Text(kind == .recordings ? "The transcript stays in the library, without its sound. This can't be undone."
                                     : "This can't be undone.")
        }
    }

    private func row(_ file: StoredFile) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(file.title).font(Studio.text(15, weight: .medium)).foregroundColor(Studio.ink).lineLimit(2)
                Text(file.date.formatted(date: .abbreviated, time: .shortened))
                    .font(Studio.text(12)).foregroundColor(Studio.mute)
            }
            Spacer(minLength: 8)
            Text(ImageModel.formatBytes(file.bytes)).font(Studio.mono(12)).foregroundColor(Studio.mute)
            if !editMode.isEditing {
                ShareLink(item: file.url) { Image(systemName: "square.and.arrow.up") }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .accessibilityLabel("Share \(file.title)")
            }
        }
    }
}

/// Opens the Storage screen from another sheet's toolbar.
struct StorageButton: View {
    @State private var shown = false

    var body: some View {
        Button("Storage") { shown = true }
            .sheet(isPresented: $shown) { StorageView().presentationSizing(.page) }
    }
}

/// Opens the Storage screen from a tab's top bar.
struct StorageIconButton: View {
    @State private var shown = false

    var body: some View {
        Button { shown = true } label: {
            Image(systemName: "internaldrive")
                .font(.system(size: 14, weight: .medium))
                .foregroundColor(Studio.ink.opacity(0.75))
                .frame(width: 32, height: 32)
                .overlay(Circle().strokeBorder(Studio.rule, lineWidth: 0.5))
        }
        .buttonStyle(PressableButtonStyle())
        .accessibilityLabel("Storage")
        .sheet(isPresented: $shown) { StorageView().presentationSizing(.page) }
    }
}
