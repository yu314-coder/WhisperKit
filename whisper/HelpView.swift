import SwiftUI

/// How to use a tab, behind the "?" in its top bar.
struct HelpView: View {
    enum Topic { case transcribe, live, music, image }
    let topic: Topic

    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    ForEach(Array(sections.enumerated()), id: \.offset) { _, section in
                        HStack(alignment: .top, spacing: 14) {
                            Image(systemName: section.icon)
                                .font(.system(size: 17, weight: .medium))
                                .foregroundColor(Studio.accent)
                                .frame(width: 26)
                            VStack(alignment: .leading, spacing: 5) {
                                Text(section.title)
                                    .font(Studio.text(15, weight: .semibold))
                                    .foregroundColor(Studio.ink)
                                Text(section.body)
                                    .font(Studio.text(14))
                                    .foregroundColor(Studio.ink.opacity(0.75))
                                    .lineSpacing(2)
                                    .fixedSize(horizontal: false, vertical: true)
                                if let link = section.link {
                                    Link(destination: link.url) { Text(link.name).underline() }
                                        .font(Studio.text(14, weight: .medium))
                                        .foregroundColor(Studio.accent)
                                }
                            }
                        }
                    }
                    FeedbackCard()
                }
                .padding(20)
                .frame(maxWidth: 640, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .background(Studio.bg.ignoresSafeArea())
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        Link(destination: Feedback.issueURL) {
                            Label("Report an issue on GitHub", systemImage: "exclamationmark.bubble")
                        }
                        Link(destination: Feedback.emailURL) {
                            Label("Email the developer", systemImage: "envelope")
                        }
                    } label: {
                        Label("Feedback", systemImage: "bubble.left.and.text.bubble.right")
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }

    private var title: String {
        switch topic {
        case .transcribe: return "How to Transcribe"
        case .live:       return "Live Transcription"
        case .music:      return "How to Make Music"
        case .image:      return "How to Make Pictures"
        }
    }

    private struct Section {
        let icon: String
        let title: String
        let body: String
        var link: (name: String, url: URL)?
    }

    private var sections: [Section] {
        switch topic {
        case .transcribe:
            return [
                Section(icon: "square.grid.2x2", title: "Choose a model",
                        body: "Tap the model name at the top. Small is fastest, Turbo is the best balance, and the Large models are the most accurate. A model downloads once, then works offline."),
                Section(icon: "character.bubble", title: "Qwen3-ASR 1.7B",
                        body: "Under the Whisper models: Alibaba's model for 30 languages and Chinese dialects, Cantonese included. In our tests it made about a third fewer mistakes than Whisper Turbo in English, Chinese and Japanese. It downloads once (1.6 GB) and runs on the GPU. Its line times are estimates: each stretch of 10 to 20 seconds is timed, and the lines within it are placed by length. Licence: Apache 2.0 (Alibaba Cloud; converted to MLX by mlx-community)."),
                Section(icon: "bolt.horizontal", title: "Canary 1B v2",
                        body: "Also under the Whisper models: NVIDIA's model for English and 24 other European languages, which makes the fewest mistakes in English. It doesn't know Chinese, Japanese or Korean. It also translates between English and the European languages iOS can't. It runs on the GPU. Licence: CC BY 4.0 (NVIDIA; converted to MLX by Mediform)."),
                Section(icon: "captions.bubble", title: "Live",
                        body: "To see the words while you speak, use the Live tab."),
                Section(icon: "cpu", title: "GPU or Neural Engine",
                        body: "In the same menu, under Run on. Automatic, the default, starts on the GPU and prepares the Neural Engine in the background; after that the model loads in a few seconds and uses less battery. You can also pick either one. The GPU rebuilds the model each time the app opens. The Neural Engine's first load after an update takes a few minutes. Big models can be too large for an iPhone's GPU; if the app closes while loading, switch to the Neural Engine."),
                Section(icon: "mic.fill", title: "Record",
                        body: "Tap the red button to start, and again to stop. The recording is transcribed right away."),
                Section(icon: "folder", title: "Import a file or video",
                        body: "The folder button opens Files; the photo button picks a video from Photos. Audio and video both work."),
                Section(icon: "square.and.arrow.up", title: "Share to Whisper",
                        body: "In another app — Voice Memos, Files, Mail — share an audio or video file and choose Whisperkit. It opens here and starts transcribing."),
                Section(icon: "link", title: "Transcribe a link",
                        body: "The link button takes a web address that leads to an audio or video file (.mp3, .m4a, .mp4…) and downloads it. YouTube, Instagram, Facebook and similar sites can't be downloaded; save your own videos to Photos or Files first."),
                Section(icon: "globe", title: "Language",
                        body: "The language button chooses the language to write in. If the speech is in another, it is transcribed and then translated into the one chosen, on this device; iOS downloads a language the first time, after asking. iOS can't translate Czech, Slovak, Hungarian, Romanian, Bulgarian, Croatian, Estonian and some others; between those seven and English, Canary does it, roughly, once you have downloaded it. Auto-detect writes what is said as it is said. A translated transcript has a switch at the top: Both shows each line with the words as spoken under it, or pick either language alone; copying and exporting follow it. For Chinese, choose Traditional to get traditional characters."),
                Section(icon: "rectangle.on.rectangle", title: "Leave the app while it works",
                        body: "Transcriptions and downloads keep going when you switch to another app, and iOS shows their progress. You get a notification when a transcription is done. (Before iOS 26, work pauses soon after you leave and continues when you come back.)"),
                Section(icon: "books.vertical", title: "Library",
                        body: "Every transcript is kept in the library, where you can search them. Open one to read it, rename it, or export it as text, subtitles (SRT, VTT), Markdown or JSON."),
                Section(icon: "internaldrive", title: "Storage",
                        body: "Tap the drive button at the top of any tab to see how much space each downloaded model and each of your files takes, and to delete what you don't need. Deleting a recording there keeps its transcript."),
                Section(icon: "waveform.badge.magnifyingglass", title: "Speech analysis",
                        body: "Under a finished transcript, or at the top of one in the library, Speech analysis shows how it was said: the pace and how it changed, the pauses, the voice's pitch and intonation, its loudness against the background noise, a spectrogram, who spoke for how long, hesitations, and the words used most. Tap the spectrogram or a pause to listen from there. It's all measured on this device."),
                Section(icon: "lock.fill", title: "Private",
                        body: "Transcription happens entirely on this device. Your audio never leaves it."),
            ]
        case .live:
            return [
                Section(icon: "captions.bubble", title: "Speak and read along",
                        body: "Tap Start and talk: the words appear as you say them, about half a second behind. Tap Stop to finish. The transcript and the recording are kept in the library, the same one the Transcribe tab uses."),
                Section(icon: "square.and.arrow.down", title: "The model",
                        body: "Live uses NVIDIA's Nemotron 3.5 ASR, made for transcribing as speech happens. It downloads once (0.76 GB) and runs on the GPU. It is less accurate than Whisper Turbo, especially in Chinese, so for recordings where every word matters, record in the Transcribe tab instead."),
                Section(icon: "globe", title: "Language",
                        body: "The globe button sets the language to write in. Speak another and each sentence is translated into it as you finish it, on this device; the words still being said show fainter until then. iOS can't translate Czech, Slovak, Hungarian, Romanian, Bulgarian, Croatian or Estonian: those stay as spoken until you tap Stop, and then the Canary model (1.1 GB, downloaded once) can translate them into English, roughly. The switch above the transcript shows both languages, line by line, or either alone. Auto-detect writes what you say as you say it, and follows a switch from one language to another. Choose Chinese (Traditional) for traditional characters."),
                Section(icon: "rectangle.on.rectangle", title: "Leaving the app",
                        body: "The screen stays on while Live is recording. The recording carries on if you switch apps or lock the phone; the words catch up when you come back."),
                Section(icon: "doc.text", title: "Licence",
                        body: "Nemotron 3.5 ASR: NVIDIA, OpenMDW 1.1; converted to MLX by mlx-community. Its licence text downloads with it."),
            ] + (GenerationAvailability.shared.offersGeneration ? [
                Section(icon: "waveform", title: "Speak in my voice",
                        body: "Switch to Speak in my voice at the top. Record yourself once, reading the sentence shown, then type anything and tap Speak. It speaks Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian and Spanish, whichever language you recorded in. It uses Alibaba's Qwen3-TTS, which downloads once (2.0 GB). Making speech can take longer than saying it; playing starts once the rest will be ready in time."),
                Section(icon: "theatermasks", title: "Tones",
                        body: "Speech copies how you read as well as your voice. Choose Happy, Serious, Angry or Gentle under Your voice and read the sentence that way; from then on, choosing that tone speaks in it. Overdo it a little: a tone you can barely hear in the recording won't be heard in the speech. The words and punctuation matter too."),
                Section(icon: "doc.badge.plus", title: "Speak a file",
                        body: "Import SRT, VTT or TXT puts a file's words in the box, where you can change them before tapping Speak. Subtitles are read as ordinary speech: times, styling and descriptions such as [music] are left out. With Follow the subtitle times on, each line starts when its subtitle does, so the sound fits the video; a line too long for its time is said up to 1.5 times as fast, and if that isn't enough the next starts a little late. Turn it off to hear the words straight through. Speech that follows the times, or is over about ten minutes, plays once it's all made. Keep the app open until then; Stop keeps what was made."),
                Section(icon: "person.wave.2", title: "Your voice only",
                        body: "Record only yourself. Don't use it to pass as someone else or to mislead anyone, and say that the speech is AI-generated when you share it; the files say so in their information too. Delete under Your voice removes the recording. If the voice doesn't sound like you, record again somewhere quieter, reading the sentence exactly."),
                Section(icon: "doc.text", title: "Voice model licence",
                        body: "Qwen3-TTS 0.6B: Alibaba Cloud, Apache 2.0; converted to MLX by mlx-community. Its licence text downloads with it."),
            ] : []) + [
                Section(icon: "lock.fill", title: "Private",
                        body: "Everything happens on this device. Your voice never leaves it."),
            ]
        case .music:
            return [
                Section(icon: "flask", title: "Music is in beta",
                        body: "It works, and it keeps improving. Results vary from take to take — generate again for a different one."),
                Section(icon: "text.cursor", title: "1. Describe the music",
                        body: "Under the box are the parts of a good description, from the model makers' own guides: Style, Voice, Instruments, Mood, Sound, Build, Tempo and Length. Tap one for words to add, or just type; a part gets a tick once you've described it. You don't need them all: name what matters to you, and the model decides the rest. Examples, over an empty box, fills in a whole description to change. Without a length it makes 30 seconds; you can also type \"90 seconds\", \"2:30\", \"120 BPM\" or \"in C minor\"."),
                Section(icon: "lightbulb", title: "Descriptions that work",
                        body: "Be exact: \"piano ballad with a breathy female vocal\" beats \"a sad song\". Don't mix opposites such as calm and aggressive; if you want both, put them in order: \"calm at first, then aggressive\". Describe the sound you want rather than naming an artist. English descriptions work best, with lyrics in any language. A light bulb under the box points out what may go wrong; you can generate anyway. If a song is nearly right, try New take before changing the words."),
                Section(icon: "music.mic", title: "2. Add lyrics, or don't",
                        body: "Type the words in the Lyrics box, or right in the description (lyric is \"…\" works). Put a blank line between verses; a verse you repeat word for word is sung as the chorus, so write it out each time. Keep to one short phrase per line, about 6 to 10 syllables, with lines of similar length. Words in (brackets) are backing vocals, and with ACE-Step, CAPITALS are sung with more force. Section tags are added for you; to shape a part yourself, write one, such as [Chorus - powerful] or [Guitar Solo], on its own line, and then tag every part. A minute has room for roughly 20 short lines. No lyrics makes an instrumental. The sung language follows the lyrics, or pick one."),
                Section(icon: "sparkles", title: "Fuller arrangement",
                        body: "For the ACE-Step models, on by default: adds bass, drums, pads and a build after your words, so a short prompt still sounds full. Turn it off to use your words alone."),
                Section(icon: "wand.and.stars", title: "3. Generate",
                        body: "The first time, the model downloads (several GB). The first song at a new length also prepares the Neural Engine, which takes longer; after that it's quicker."),
                Section(icon: "rectangle.on.rectangle", title: "Leave the app while it works",
                        body: "Music keeps being made when you switch apps, on iPhones and iPads that let apps use the graphics chip in the background; iOS shows the progress and you get a notification when it's ready. On other devices it pauses while you're away and carries on when you come back. With the app open, the screen stays on until the song is done."),
                Section(icon: "square.stack.3d.up", title: "Models",
                        body: "Tap the model name at the top. ACE-Step 1.5 runs on the Neural Engine and is the fastest. XL sounds richer and needs more memory. XL Full is the largest; on devices with less memory it is slower. ACE Music V1 Flash is by the same makers and newer: the smallest download, the least memory, and it keeps closely to your description. It runs on the GPU, and always writes your words out into a full description first, so Fuller arrangement isn't shown for it."),
                Section(icon: "square.and.arrow.down", title: "Your own model",
                        body: "Have a GGUF of ACE-Step 1.5 XL, such as a fine-tune? In the Files app, put the .gguf in On My iPhone (or iPad) › Whisperkit › Your Models. Open the model menu and it's converted, once, which takes a few minutes with the app open; then it's listed under Your Models. It runs with XL's own lyric and text readers, so XL downloads first. Once it's listed, the .gguf can be deleted to save space. You're responsible for having the right to use it, under its licence."),
                Section(icon: "clock.arrow.circlepath", title: "History",
                        body: "Every song is kept with its prompt and lyrics. Tap one to play it, read everything, share it, or use its prompt again."),
                Section(icon: "checkmark.shield", title: "Licences, and what you may not make",
                        body: "ACE-Step 1.5: MIT. ACE Music V1 Flash: the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved; its text downloads with it. It was changed to run here (converted and made smaller). By using Flash you agree not to use it or its songs to break the law or infringe others' rights; to imitate a real singer or artist without their consent, or pass a song off as theirs; to sexually exploit or harm minors; to promote terrorism, violent extremism, violence or hatred, or to harass, threaten or defame; to deceive people about elections or public health; to misuse personal data; or for weapons or military purposes; nor to help anyone else do so.",
                        link: ("ACE Music", MusicModel.aceMusicLink)),
                Section(icon: "lock.fill", title: "Private",
                        body: "Music is made entirely on this device. Nothing you type leaves it."),
            ]
        case .image:
            return [
                Section(icon: "flask", title: "Pictures are in beta",
                        body: "It works, and it keeps improving. Every picture is different — generate again for another take."),
                Section(icon: "text.cursor", title: "1. Describe the picture",
                        body: "Say what is in it and how it looks: \"a lighthouse on a cliff at sunset, oil painting\". The style buttons add a look. Real people, places and news events all work — the app doesn't filter topics."),
                Section(icon: "wand.and.stars", title: "2. Generate",
                        body: "The first time, the model downloads (1 to 16 GB, shown in the model menu), and the first picture also prepares the chip it runs on, which takes longer. After that DreamShaper takes a few seconds, SANA-Sprint a little longer, FLUX.2 klein and Z-Image Turbo a minute or more, and Qwen-Image 2.1 Turbo and Ming-Image a few minutes."),
                Section(icon: "square.stack.3d.up", title: "Models",
                        body: "Tap the model name at the top. DreamShaper is the fastest and smallest, at 512 × 512. SANA-Sprint makes sharp 1024 × 1024 pictures in two steps; its 1.6B version makes better ones, still in seconds, and shares most of its download. FLUX.2 klein follows long, detailed prompts closely and offers several shapes. Z-Image Turbo makes the most lifelike pictures. The two read prompts with the same reader, which has had its refusals removed, so whichever you download second needs less. Qwen-Image 2.1 Turbo draws the finest detail and lettering, also with a prompt reader that has had its refusals removed; it is the slowest and largest download, then Z-Image and FLUX. Its 4-bit build makes nearly the same pictures from about half the download, and suits devices with less memory. Ming-Image 0.2 Design is made for designs: posters, web and app pages, product shots and slides, with clear lettering. Its prompt reader is a large mixture of experts, of which only a few are read for each word; it is as big a download as Qwen-Image and about as slow. With Enhance prompt on, Qwen-Image's own prompt writer, a Qwen3.5 model with its refusals removed, first turns your words into a detailed description, keeping your names, any text to show and counts, and the picture is made from that; it works with every model, adds about half a minute, and downloads once the first time."),
                Section(icon: "square.and.arrow.down", title: "Your own model",
                        body: "Have a GGUF of Z-Image-Turbo, FLUX.2 [klein] 4B or Qwen-Image 2.1, such as a fine-tune, or of Qwen3.5 9B for Enhance prompt? In the Files app, put the .gguf in On My iPhone (or iPad) › Whisperkit › Your Models. Open the model menu and it's converted, once, which takes a few minutes with the app open; then it's listed under Your Models. It runs with the built-in model's prompt reader and decoder, so that model downloads first. Once it's listed, the .gguf can be deleted to save space. The same picture check applies, and you're responsible for having the right to use the model, under its licence."),
                Section(icon: "photo.stack", title: "History",
                        body: "Every picture is kept with its prompt. Open one to share it, save it to Photos, or use its prompt again."),
                Section(icon: "tag", title: "Marked as AI-made",
                        body: "Each picture's file says it was made by AI (the IPTC \"trained algorithmic media\" tag that Photos, news desks and social networks read). Nothing is drawn on the picture."),
                Section(icon: "checkmark.shield", title: "What you may not make",
                        body: "The models' licences, which you agree to by using them, forbid using them to break the law; to harm, exploit or sexualise minors; to defame or harass people; to make false information meant to harm others, or to pass AI pictures off as real in order to deceive; and to sexualise real people without consent. Every finished picture passes a check on this device, and one that looks sexually explicit isn't shown or saved; prompts themselves are never filtered. Licences: DreamShaper 8 and Stable Diffusion 1.5, CreativeML OpenRAIL-M; Hyper-SD, CreativeML OpenRAIL++-M; SANA-Sprint, FLUX.2 klein, Z-Image-Turbo, Qwen3 (and its abliterated build) and the picture check (Falconsai), Apache 2.0; Gemma (an abliterated build, its refusals removed), the Gemma Terms of Use (ai.google.dev/gemma/terms) and its Prohibited Use Policy; Qwen-Image 2.1 Turbo, the Qwen RESEARCH LICENSE AGREEMENT, for non-commercial research and evaluation only (its text downloads with the model) — Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved. Its prompt reader, Qwen3-VL (abliterated build), Apache 2.0. Ming-Image-0.2-Design and its Ling-lite prompt reader (inclusionAI, Ant Group), MIT. The Enhance prompt writer, Qwen-Image 2.1 PE-T2I (abliterated build), the same Qwen RESEARCH LICENSE AGREEMENT."),
                Section(icon: "lock.fill", title: "Private",
                        body: "Pictures are made entirely on this device. Nothing you type leaves it."),
            ]
        }
    }
}

/// The "?" button in a tab's top bar.
struct HelpButton: View {
    let topic: HelpView.Topic
    @State private var showing = false

    var body: some View {
        Button { showing = true } label: {
            Image(systemName: "questionmark")
                .font(.system(size: 14, weight: .semibold))
                .foregroundColor(Studio.ink.opacity(0.75))
                .frame(width: 32, height: 32)
                .overlay(Circle().strokeBorder(Studio.rule, lineWidth: 0.5))
        }
        .buttonStyle(PressableButtonStyle())
        .accessibilityLabel("Help")
        .sheet(isPresented: $showing) {
            HelpView(topic: topic).presentationSizing(.page)
        }
    }
}

/// Where to send a problem or an idea: an issue on the app's GitHub page,
/// or an email. Both start with the app's version, iOS and the device
/// filled in, which is the first thing needed to look into anything.
enum Feedback {
    static let repository = "https://github.com/yu314-coder/WhisperKit"
    static let email = "euler.yu@gmail.com"

    /// "Whisperkit 1.3.1 (60) · iOS 27.0 · iPhone17,1".
    static var about: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "?"
        let build = info?["CFBundleVersion"] as? String ?? "?"
        var system = utsname()
        uname(&system)
        let model = withUnsafeBytes(of: &system.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        return "Whisperkit \(version) (\(build)) · iOS \(UIDevice.current.systemVersion) · \(model)"
    }

    static var issueURL: URL {
        var components = URLComponents(string: repository + "/issues/new")!
        components.queryItems = [
            URLQueryItem(name: "body", value: "**What happened, and what did you expect?**\n\n\n**Steps to make it happen again:**\n1. \n\n---\n\(about)"),
        ]
        return components.url!
    }

    static var emailURL: URL {
        var components = URLComponents()
        components.scheme = "mailto"
        components.path = email
        components.queryItems = [
            URLQueryItem(name: "subject", value: "Whisperkit feedback"),
            URLQueryItem(name: "body", value: "\n\n\n---\n\(about)"),
        ]
        return components.url!
    }
}

/// The last thing in every help page: how to report a problem or suggest
/// something.
private struct FeedbackCard: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: "bubble.left.and.text.bubble.right")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundColor(Studio.accent)
                    .frame(width: 26)
                VStack(alignment: .leading, spacing: 5) {
                    Text("Feedback")
                        .font(Studio.text(15, weight: .semibold))
                        .foregroundColor(Studio.ink)
                    Text("Found a problem, or have an idea? Report it on GitHub, where you can follow what happens to it, or send an email. Both start with the app's version and your device filled in.")
                        .font(Studio.text(14))
                        .foregroundColor(Studio.ink.opacity(0.75))
                        .lineSpacing(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack(spacing: 10) {
                Link(destination: Feedback.issueURL) {
                    Label("GitHub", systemImage: "exclamationmark.bubble")
                        .lineLimit(1)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                Link(destination: Feedback.emailURL) {
                    Label("Email", systemImage: "envelope")
                        .lineLimit(1)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }
            .font(Studio.text(14, weight: .semibold))
            .tint(Studio.accent)
            .padding(.leading, 40)
        }
        .padding(.top, 8)
    }
}
