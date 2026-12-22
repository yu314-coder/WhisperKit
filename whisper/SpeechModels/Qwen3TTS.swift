//  After mlx-audio-swift's Qwen3TTS.swift (https://github.com/Blaizzy/mlx-audio-swift, MIT, Copyright (c) 2025 Prince
//  Canuma, commit ea001a1), cut down to the one thing the Live tab's "Your voice" does: speak text in the voice of a
//  recorded sample.

import Foundation
import MLX
import MLXNN

final class Qwen3TTSModel {
    static let sampleRate = 24_000
    /// Codec frames a second.
    static let frameRate = 12.5

    private let config: Qwen3TTSModelConfig
    private let talkerConfig: Qwen3TTSTalkerConfig
    private let talker: Qwen3TTSTalkerForConditionalGeneration
    private let speakerEncoder: Qwen3TTSSpeakerEncoder
    private let codec: Qwen3TTSSpeechTokenizer
    private let tokenizer: QwenSpeechTokenizer

    /// What the model keeps of a voice sample.
    struct Voice {
        /// The sample in codec frames, [1, codebooks, frames].
        let codes: MLXArray
        let speaker: MLXArray
        /// The words said in the sample.
        let textIds: MLXArray
    }

    // MARK: - Loading

    /// `directory` as VoiceModel.files lays it out: the codec beside the model, not in a folder of its own.
    init(directory: URL) throws {
        let config = try JSONDecoder().decode(
            Qwen3TTSModelConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        guard let talkerConfig = config.talkerConfig else { throw Failure.badConfig }
        self.config = config
        self.talkerConfig = talkerConfig
        tokenizer = try QwenSpeechTokenizer(directory: directory)

        let weights = try MappedWeights.load(url: directory.appendingPathComponent("model.safetensors"))
        let talkerWeights = Qwen3TTSTalkerForConditionalGeneration.sanitize(weights: weights)
        talker = Qwen3TTSTalkerForConditionalGeneration(config: talkerConfig)
        quantize(model: talker) { path, _ in
            guard talkerWeights["\(path).scales"] != nil else { return nil }
            return (config.perLayerQuantization?.quantization(layer: path) ?? config.quantization)?.asTuple
        }
        try talker.update(parameters: ModuleParameters.unflattened(talkerWeights), verify: .all)

        speakerEncoder = Qwen3TTSSpeakerEncoder(config: config.speakerEncoderConfig)
        try speakerEncoder.update(
            parameters: ModuleParameters.unflattened(Qwen3TTSSpeakerEncoder.sanitize(weights: weights)), verify: .all)

        codec = Qwen3TTSSpeechTokenizer(config: try JSONDecoder().decode(
            Qwen3TTSTokenizerConfig.self, from: Data(contentsOf: directory.appendingPathComponent("codec_config.json"))))
        let codecWeights = try MappedWeights.load(url: directory.appendingPathComponent("codec.safetensors"))
        try codec.update(parameters: ModuleParameters.unflattened(Qwen3TTSSpeechTokenizer.sanitize(weights: codecWeights)),
                         verify: .all)
        guard codec.hasEncoder else { throw Failure.badConfig }
        eval(talker, speakerEncoder, codec)
    }

    enum Failure: LocalizedError {
        case badConfig
        var errorDescription: String? { "The voice model's files are not what this app expects." }
    }

    // MARK: - Voice

    /// - Parameters:
    ///   - samples: the recording, 24 kHz mono.
    ///   - transcript: the words said in it. They must match: the model continues from them.
    func voice(samples: [Float], transcript: String) -> Voice {
        let audio = MLXArray(samples)
        let codes = codec.encode(audio.reshaped(1, 1, samples.count))
        let mel = speakerEncoderMelSpectrogram(audio, sampleRate: speakerEncoder.config.sampleRate)
        let speaker = speakerEncoder(stacked([mel], axis: 0))
        let ids = tokenizer.encode(text: "<|im_start|>assistant\n\(transcript)<|im_end|>\n").map { Int32($0) }
        // Without the turn's opening (3 tokens) and closing (2).
        let textIds = MLXArray(Array(ids.dropFirst(3).dropLast(2))).reshaped(1, -1)
        eval(codes, speaker, textIds)
        return Voice(codes: codes, speaker: speaker, textIds: textIds)
    }

    /// The languages it speaks, as its configuration names them ("english").
    var languages: [String] { (talkerConfig.codecLanguageId ?? [:]).keys.sorted() }

    // MARK: - Speaking

    /// Speaks `text` in `voice`, handing over 24 kHz audio about every `interval` seconds of it.
    ///
    /// - Parameters:
    ///   - language: a name in `languages`; nil leaves it to the text.
    ///   - repetitionPenalty: 1.5, as mlx-audio's Python has it for cloning. A sentence in each of the ten languages,
    ///     transcribed back, had 0.3% of its characters wrong, against 5.6% at the model's own 1.05.
    ///   - beforeFrame: called before each frame is made; throws to stop.
    func speak(_ text: String, voice: Voice, language: String?, temperature: Float = 0.9, topK: Int = 50,
               repetitionPenalty: Float = 1.5, interval: Double = 1.0,
               beforeFrame: () throws -> Void = {}, onAudio: ([Float]) -> Void) throws {
        var (inputEmbeds, padEmbed) = prompt(text, voice: voice, language: language)
        // Runaway guard, as upstream: speech takes under 6 frames a token.
        let maximumFrames = min(4096, max(75, tokenizer.encode(text: text).count * 6))
        let endId = talkerConfig.codecEosTokenId
        let suppressed = MLXArray((talkerConfig.vocabSize - 1024 ..< talkerConfig.vocabSize)
            .filter { $0 != endId }.map { Int32($0) }).reshaped(1, -1)

        let cache = talker.makeCache()
        let codeCache = talker.codePredictor.makeCache()
        var pending: [MLXArray] = [], history: Set<Int32> = []
        let framesPerPiece = max(1, Int(interval * Self.frameRate))

        codec.decoder.resetStreamingState()
        // The end of the sample as left context, its sound discarded, as upstream.
        _ = sound(voice.codes[0..., 0..., max(0, voice.codes.dim(2) - 25)...])
        defer { codec.decoder.resetStreamingState() }

        func flush() {
            guard !pending.isEmpty else { return }
            let codes = stacked(pending, axis: 1).transposed(0, 2, 1)
            pending = []
            onAudio(sound(codes))
        }

        for frame in 0 ..< maximumFrames {
            try beforeFrame()
            let (logits, hidden) = talker(inputEmbeds, cache: cache)
            let first = sample(logits, temperature: temperature, topK: topK, repetitionPenalty: repetitionPenalty,
                               history: history, suppressed: suppressed, endId: endId)

            // The frame's other codes, each from those before it.
            var codes = [first]
            let lastHidden = hidden[0..., (-1)..., 0...]
            for layer in codeCache { layer.trim(layer.offset) }
            var sum = talker.getInputEmbeddings()(first)
            for index in 0 ..< talkerConfig.numCodeGroups - 1 {
                let input = index == 0
                    ? concatenated([lastHidden, sum], axis: 1)
                    : talker.codePredictor.codecEmbedding[index - 1](codes[index])
                let (codeLogits, _, _) = talker.codePredictor(input, cache: codeCache, generationStep: index)
                codes.append(sample(codeLogits, temperature: temperature, topK: topK))
            }
            for (index, code) in codes.dropFirst().enumerated() {
                sum = sum + talker.codePredictor.codecEmbedding[index](code)
            }
            inputEmbeds = padEmbed + sum
            let all = concatenated(codes, axis: 1)
            eval(inputEmbeds, all)

            let id = first.item(Int32.self)
            if Int(id) == endId { break }
            history.insert(id)
            pending.append(all)
            // The first piece comes early, so playing can start.
            if pending.count >= (frame < framesPerPiece ? min(framesPerPiece, 6) : framesPerPiece) {
                flush()
            }
            if frame % 50 == 49 { Memory.clearCache() }
        }
        flush()
        Memory.clearCache()
    }

    /// Codec frames to audio, carrying on from the last call: a few frames at a time, since 25 at once took 2 GB.
    private func sound(_ codes: MLXArray) -> [Float] {
        stride(from: 0, to: codes.dim(2), by: 4).flatMap { start in
            codec.decoder.streamingStep(codes[0..., 0..., start ..< min(start + 4, codes.dim(2))])
                .reshaped(-1).asType(.float32).asArray(Float.self)
        }
    }

    /// The sample's words and codes, then the words to say: the model carries on in the same voice.
    private func prompt(_ text: String, voice: Voice, language: String?) -> (MLXArray, MLXArray) {
        func textEmbed(_ ids: MLXArray) -> MLXArray { talker.textProjection(talker.getTextEmbeddings()(ids)) }
        func codecEmbed(_ ids: [Int]) -> MLXArray {
            talker.getInputEmbeddings()(MLXArray(ids.map { Int32($0) }).reshaped(1, -1))
        }

        let ids = tokenizer.encode(text: "<|im_start|>assistant\n\(text)<|im_end|>\n").map { Int32($0) }
        let role = MLXArray(Array(ids.prefix(3))).reshaped(1, -1)
        let words = MLXArray(Array(ids.dropFirst(3).dropLast(2))).reshaped(1, -1)
        let marks = textEmbed(MLXArray([Int32(config.ttsBosTokenId), Int32(config.ttsEosTokenId),
                                        Int32(config.ttsPadTokenId)]).reshaped(1, 3))
        let begin = marks[0..., 0 ..< 1, 0...], end = marks[0..., 1 ..< 2, 0...], pad = marks[0..., 2 ..< 3, 0...]

        let allWords = concatenated([textEmbed(concatenated([voice.textIds, words], axis: 1)), end], axis: 1)
            + codecEmbed([talkerConfig.codecPadId])

        var sampleEmbed = talker.getInputEmbeddings()(voice.codes[0..., 0, 0...])
        for index in 1 ..< min(talkerConfig.numCodeGroups, voice.codes.dim(1)) {
            sampleEmbed = sampleEmbed + talker.codePredictor.codecEmbedding[index - 1](voice.codes[0..., index, 0...])
        }
        let speech = concatenated([codecEmbed([talkerConfig.codecBosId]), sampleEmbed], axis: 1) + pad

        let languageId = language.flatMap { talkerConfig.codecLanguageId?[$0] }
        let opening = languageId.map { [talkerConfig.codecThinkId, talkerConfig.codecThinkBosId, $0, talkerConfig.codecThinkEosId] }
            ?? [talkerConfig.codecNothinkId, talkerConfig.codecThinkBosId, talkerConfig.codecThinkEosId]
        let openingEmbed = codecEmbed(opening)
        let codecPrefix = concatenated([openingEmbed, voice.speaker.reshaped(1, 1, -1).asType(openingEmbed.dtype),
                                        codecEmbed([talkerConfig.codecPadId])], axis: 1)
        let textPrefix = concatenated([broadcast(pad, to: [1, codecPrefix.dim(1) - 1, pad.dim(-1)]), begin], axis: 1)

        return (concatenated([textEmbed(role), textPrefix + codecPrefix, allWords, speech], axis: 1), pad)
    }

    private func sample(_ logits: MLXArray, temperature: Float, topK: Int, repetitionPenalty: Float = 1,
                        history: Set<Int32> = [], suppressed: MLXArray? = nil, endId: Int? = nil) -> MLXArray {
        var scores = logits[0..., -1, 0...].asType(.float32)
        let never = MLXArray(-Float.infinity)
        if let suppressed {
            scores = putAlong(scores, suppressed, values: broadcast(never, to: suppressed.shape), axis: -1)
        }
        if repetitionPenalty != 1, !history.isEmpty {
            let ids = MLXArray(Array(history)).reshaped(1, -1)
            let seen = takeAlong(scores, ids, axis: -1)
            scores = putAlong(scores, ids, values: which(seen .< 0, seen * repetitionPenalty, seen / repetitionPenalty), axis: -1)
        }
        guard temperature > 0 else { return argMax(scores, axis: -1, keepDims: true) }
        // Top k, except that stopping is always possible.
        let endScore = endId.map { scores[0..., $0 ..< $0 + 1] }
        if topK > 0, topK < scores.dim(-1) {
            let rest = argPartition(-scores, kth: topK - 1, axis: -1)[0..., topK...]
            scores = putAlong(scores, rest, values: broadcast(never, to: rest.shape), axis: -1)
        }
        if let endId, let endScore {
            scores = putAlong(scores, MLXArray([Int32(endId)]).reshaped(1, 1), values: endScore, axis: -1)
        }
        return categorical(scores / temperature).reshaped(1, 1)
    }
}
