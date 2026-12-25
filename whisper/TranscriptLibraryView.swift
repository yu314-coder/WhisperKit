import SwiftUI
import SwiftData

struct TranscriptLibraryView: View {
    @Environment(\.modelContext) private var modelContext
    @Environment(\.dismiss) private var dismiss
    @Query(sort: \SavedTranscript.createdAt, order: .reverse)
    private var transcripts: [SavedTranscript]

    @State private var searchText: String = ""
    /// What the search found; nil when nothing is being searched for.
    @State private var found: Set<PersistentIdentifier>?
    private var pending: PendingAudio { PendingAudio.shared }
    /// Waiting audio, less whatever is being recorded or transcribed now.
    private var waiting: [PendingAudio.Item] {
        pending.items.filter { $0.url != pending.active }
    }

    /// One shared formatter. Allocating a RelativeDateTimeFormatter is
    /// expensive and this used to happen once per row, on every render.
    private static let relativeFormatter: RelativeDateTimeFormatter = {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .abbreviated
        return f
    }()

    var filtered: [SavedTranscript] {
        guard let found else { return transcripts }
        return transcripts.filter { found.contains($0.persistentModelID) }
    }

    /// Reads every transcript's whole text (half a second for 300 long ones),
    /// so off the main thread, and once per search rather than per redraw.
    private func search() async {
        let term = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !term.isEmpty else {
            found = nil
            return
        }
        let container = modelContext.container
        let matches = await Task.detached(priority: .userInitiated) {
            func has(_ text: String) -> Bool { text.range(of: term, options: .caseInsensitive) != nil }
            var all = FetchDescriptor<SavedTranscript>()
            all.propertiesToFetch = [\.title, \.fullText, \.languageCode]
            let context = ModelContext(container)
            let transcripts = (try? context.fetch(all)) ?? []
            return Set(transcripts.filter {
                has($0.title) || has($0.fullText) || ($0.languageCode.map(has) ?? false)
            }.map(\.persistentModelID))
        }.value
        // Something else may have been typed meanwhile.
        guard term == searchText.trimmingCharacters(in: .whitespacesAndNewlines) else { return }
        found = matches
    }

    var body: some View {
        NavigationStack {
            Group {
                if transcripts.isEmpty && waiting.isEmpty {
                    emptyState
                } else {
                    list
                }
            }
            .background(Studio.bg.ignoresSafeArea())
            .navigationTitle("Library")
            .navigationBarTitleDisplayMode(.large)
            .searchable(text: $searchText, prompt: "Search transcripts and text")
            .task(id: searchText) {
                try? await Task.sleep(for: .milliseconds(200))
                guard !Task.isCancelled else { return }
                await search()
            }
            .onChange(of: transcripts.count) { Task { await search() } }
            .onAppear { pending.refresh() }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Done") { dismiss() }
                }
                ToolbarItem(placement: .topBarTrailing) { StorageButton() }
            }
        }
    }

    private var list: some View {
        List {
            if !waiting.isEmpty {
                Section {
                    ForEach(waiting) { item in
                        pendingRow(item)
                            .listRowInsets(EdgeInsets(top: 10, leading: 14, bottom: 10, trailing: 14))
                            .listRowBackground(Studio.bg)
                            .listRowSeparatorTint(Studio.rule)
                    }
                    .onDelete { offsets in
                        offsets.map { waiting[$0] }.forEach(pending.delete)
                    }
                    Text("Transcription was interrupted or didn't finish. The audio is kept until you transcribe it or swipe to delete it.")
                        .font(Studio.text(12))
                        .foregroundColor(Studio.mute)
                        .listRowInsets(EdgeInsets(top: 4, leading: 14, bottom: 14, trailing: 14))
                        .listRowBackground(Studio.bg)
                        .listRowSeparator(.hidden)
                } header: {
                    Text("NOT TRANSCRIBED YET")
                        .font(Studio.mono(10, weight: .semibold))
                        .foregroundColor(Studio.mute)
                }
            }
            ForEach(filtered) { t in
                ZStack {
                    NavigationLink {
                        TranscriptDetailView(transcript: t)
                    } label: { EmptyView() }
                    .opacity(0)

                    row(t)
                }
                .listRowInsets(EdgeInsets(top: 10, leading: 14, bottom: 10, trailing: 14))
                .listRowBackground(Studio.bg)
                .listRowSeparatorTint(Studio.rule)
            }
            .onDelete(perform: delete)
        }
        .listStyle(.plain)
        .scrollContentBackground(.hidden)
        .background(Studio.bg)
    }

    /// Each row carries its own measured envelope, so the library reads as a
    /// set of recordings with distinct shapes rather than a wall of text. The
    /// envelope is stored on the transcript, so nothing is decoded here.
    private func row(_ t: SavedTranscript) -> some View {
        HStack(spacing: 14) {
            Group {
                if let env = t.envelope(limit: 34) {
                    WaveformView(buckets: env, progress: nil, idleColor: Studio.mute.opacity(0.55))
                } else {
                    WaveformPlaceholder()
                }
            }
            .frame(width: 96, height: 34)

            VStack(alignment: .leading, spacing: 4) {
                Text(t.title)
                    .font(Studio.text(15, weight: .medium))
                    .foregroundColor(Studio.ink)
                    .lineLimit(1)
                // One line shows, but a Text lays out all it is given: an
                // hour's transcript cost ~28 ms a row as rows scrolled in.
                Text(t.fullText.prefix(200))
                    .font(Studio.text(12))
                    .foregroundColor(Studio.mute)
                    .lineLimit(1)
                HStack(spacing: 8) {
                    Text(TranscriptExporter.formatTimestamp(t.duration))
                    if let lang = t.languageCode, !lang.isEmpty {
                        Text(lang.uppercased())
                    }
                    if let model = t.modelName {
                        Text(model)
                    }
                    Text(relativeDate(t.createdAt))
                }
                .font(Studio.mono(9))
                .foregroundColor(Studio.mute)
            }

            Spacer(minLength: 4)

            Image(systemName: "chevron.right")
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(Studio.mute.opacity(0.7))
        }
        .contentShape(Rectangle())
    }

    private func pendingRow(_ item: PendingAudio.Item) -> some View {
        HStack(spacing: 14) {
            Image(systemName: "waveform.badge.exclamationmark")
                .font(.system(size: 22, weight: .light))
                .foregroundColor(Studio.mute)
                .frame(width: 96, height: 34)
            VStack(alignment: .leading, spacing: 4) {
                Text(item.name)
                    .font(Studio.text(15, weight: .medium))
                    .foregroundColor(Studio.ink)
                    .lineLimit(2)
                HStack(spacing: 8) {
                    if let duration = item.duration {
                        Text(TranscriptExporter.formatTimestamp(duration))
                    }
                    Text(ImageModel.formatBytes(Int64(item.bytes)))
                    Text(relativeDate(item.added))
                }
                .font(Studio.mono(9))
                .foregroundColor(Studio.mute)
            }
            Spacer(minLength: 4)
            Button("Transcribe") {
                pending.retryRequest = item.url
                dismiss()
            }
            .font(Studio.text(13, weight: .semibold))
            .buttonStyle(.bordered)
            .tint(Studio.accent)
            .disabled(pending.active != nil)
        }
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: "waveform")
                .font(.system(size: 40, weight: .light))
                .foregroundColor(Studio.mute)
            Text("No sessions yet")
                .font(Studio.text(17, weight: .semibold))
                .foregroundColor(Studio.ink)
            Text("Record audio or import a file from the main screen. Everything you transcribe is kept here.")
                .font(Studio.text(13))
                .foregroundColor(Studio.mute)
                .multilineTextAlignment(.center)
                .padding(.horizontal)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding()
    }

    private func delete(at offsets: IndexSet) {
        let shown = filtered
        for t in offsets.map({ shown[$0] }) {
            t.removeKeptFiles()
            modelContext.delete(t)
        }
        try? modelContext.save()
    }

    private func relativeDate(_ d: Date) -> String {
        Self.relativeFormatter.localizedString(for: d, relativeTo: Date())
    }
}
