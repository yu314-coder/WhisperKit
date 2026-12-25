//  Ported from ACE Music v1 Flash's MLX code
//  (https://github.com/ACE-Music/ACE-Music-V1-Flash, Apache License 2.0).

import Foundation
import MLX

/// ACE Music V1 Flash's audio decoder: the renderer's 128 channels to
/// 48 kHz stereo, by way of a spectrum. Convolutions grow a small picture
/// of time by frequency into four spectra a frame, 2,048 frequencies each,
/// which an inverse Fourier transform turns into sound.
struct FlashDecoder {
    static let samplesPerFrame = 1920
    private static let fftSize = 4096
    private static let hop = 480
    /// The song is decoded in pieces of 128 frames, each sharing 32 with
    /// the next and giving up half of those.
    private static let chunk = 128
    private static let overlap = 32
    private static let strides = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]
    /// From here on blocks grow only the frequencies.
    private static let firstWide = 2
    /// How far a row of the spectrum sees along time through those blocks:
    /// two rows in each of five, and three in the last convolution.
    private static let reach = 13
    /// Rows of time worked on together there: a kept stretch in three.
    var rows = 132

    private let weights: [String: MLXArray]
    private let window: [Float]

    init(weights: [String: MLXArray]) {
        self.weights = weights
        window = (0 ..< Self.fftSize).map { 0.5 - 0.5 * cos(2 * .pi * Float($0) / Float(Self.fftSize)) }
    }

    /// - Parameters:
    ///   - latent: (frames, 128).
    ///   - body: given each piece in order, (1, samples, 2), and how much of
    ///     the song is done.
    func decode(_ latent: MLXArray, body: (MLXArray, Double) throws -> Void) throws {
        let total = latent.dim(0), spf = Self.samplesPerFrame
        var starts = Array(stride(from: 0, through: total - Self.chunk, by: Self.chunk - Self.overlap))
        if starts.last.map({ $0 + Self.chunk != total }) ?? true { starts.append(max(0, total - Self.chunk)) }
        var position = 0
        for (index, start) in starts.enumerated() {
            let piece = latent[start ..< min(start + Self.chunk, total)]
            let isLast = index == starts.count - 1
            let end = (start + piece.dim(0) - (isLast ? 0 : Self.overlap / 2)) * spf
            let count = end - position
            let kept = position - start * spf ..< end - start * spf
            let left = sound(piece, side: 0, samples: kept), right = sound(piece, side: 1, samples: kept)
            var interleaved = [Float](repeating: 0, count: count * 2)
            for i in 0 ..< count {
                interleaved[2 * i] = left[i]
                interleaved[2 * i + 1] = right[i]
            }
            position = end
            try body(MLXArray(interleaved, [1, count, 2]), Double(index + 1) / Double(starts.count))
        }
    }

    // MARK: - The network

    /// One side of the stereo, over the `samples` asked for. The last
    /// blocks, nearly all of the work, go only over the rows those need.
    private func sound(_ latent: MLXArray, side: Int, samples: Range<Int>) -> [Float] {
        let frames = latent.dim(0)
        let x = latent.asType(.float16).expandedDimensions(axis: 0)
        let name = "bottleneck_block"
        var h = linear(snake(x, "\(name).act"), "\(name).conv1")
        h = linear(snake(h, "\(name).act2"), "\(name).conv2") + linear(x, "\(name).shortcut")
        // Channels hold eight frequencies each: (1, time, frequency, channels).
        h = h.reshaped(1, frames, -1, 8).transposed(0, 1, 3, 2)
        h = block(h, "pre_split_block", (1, 1))
        // Half the channels are the left side, half the right; every later
        // weight serves both, so they go through one after the other.
        h = split(h, parts: 2, axis: -1)[side]
        for index in 0 ..< Self.firstWide { h = block(h, "decoder_stream.\(index)", Self.strides[index]) }

        // The picture is now as long as it will be, and grows 64 times in
        // frequency. In one piece that took gigabytes; a strip of time with
        // the rows it can see on each side comes out the same.
        // A row's wave reaches half its length to either side.
        let length = h.dim(1), half = Self.fftSize / 2
        let needed = max(0, (samples.lowerBound - half) / Self.hop) ..< min(length, (samples.upperBound + half) / Self.hop + 1)
        var strips: [MLXArray] = []
        for start in stride(from: needed.lowerBound, to: needed.upperBound, by: rows) {
            let end = min(start + rows, needed.upperBound)
            let low = max(0, start - Self.reach), high = min(length, end + Self.reach)
            var strip = h[0..., low ..< high]
            for index in Self.firstWide ..< Self.strides.count {
                strip = block(strip, "decoder_stream.\(index)", Self.strides[index])
            }
            strip = conv2d(strip, weights["output_conv.weight"]!, padding: 3) + weights["output_conv.bias"]!
            let parts = strip[0, (start - low) ..< (end - low)].asType(.float32)
            // With the highest frequency, which the model leaves out.
            let bins = MLX.padded(parts[.ellipsis, 0] + parts[.ellipsis, 1].asImaginary(), widths: [[0, 0], [0, 1]])
            let waves = MLXFFT.irfft(bins, n: Self.fftSize, axis: -1)
            evalOnScreen(waves)
            strips.append(waves)
        }
        return overlapAdd(concatenated(strips), from: needed.lowerBound, samples: samples)
    }

    /// A residual block that makes time and frequency `stride` times finer.
    private func block(_ x: MLXArray, _ name: String, _ stride: (Int, Int)) -> MLXArray {
        let shortcut = linear(x, "\(name).projection") + weights["\(name).transposed_conv.bias"]!
        var h = snake(x, "\(name).act")
        h = conv2d(h, weights["\(name).conv1.weight"]!, padding: 1) + weights["\(name).conv1.bias"]!
        h = snake(h, "\(name).act")
        evalOnScreen(shortcut, h)
        let (batch, time, frequency, channels) = (h.dim(0), h.dim(1), h.dim(2), shortcut.dim(3))
        let weight = weights["\(name).transposed_conv.weight"]!     // (out, time, frequency, in)
        // A transposed convolution is an ordinary one for each place between
        // the input's points; those with the same padding go together.
        let timePhases = Self.phases(kernel: weight.dim(1), stride: stride.0)
        let frequencyPhases = Self.phases(kernel: weight.dim(2), stride: stride.1)
        let grown = concatenated(timePhases.map { t in
            concatenated(frequencyPhases.map { f in
                let kernels = t.taps.flatMap { along in
                    f.taps.map { across in take(take(weight, MLXArray(along), axis: 1), MLXArray(across), axis: 2) }
                }
                let input = MLX.padded(h, widths: [[0, 0], IntOrPair(t.padding), IntOrPair(f.padding), [0, 0]])
                return conv2d(input, concatenated(kernels))
                    .reshaped(batch, time, frequency, t.taps.count, f.taps.count, channels)
            }, axis: 4)
        }, axis: 3) + shortcut.expandedDimensions(axes: [3, 4])
        let out = grown.transposed(0, 1, 3, 2, 4, 5).reshaped(batch, time * stride.0, frequency * stride.1, channels)
        evalOnScreen(out)
        return out
    }

    /// Which taps of a transposed convolution reach each of the `stride`
    /// output places, grouped by the padding the input then needs.
    private static func phases(kernel: Int, stride: Int) -> [(taps: [[Int32]], padding: (Int, Int))] {
        let padding = (kernel - stride) / 2, count = kernel / stride
        var groups: [(taps: [[Int32]], padding: (Int, Int))] = []
        for phase in 0 ..< stride {
            let shift = (phase + padding) / stride, first = (phase + padding) % stride
            let taps = (0 ..< count).map { Int32(stride * (count - 1 - $0) + first) }
            if let last = groups.last, last.padding == (count - 1 - shift, shift) {
                groups[groups.count - 1].taps.append(taps)
            } else {
                groups.append(([taps], (count - 1 - shift, shift)))
            }
        }
        return groups
    }

    /// x + sin²(αx)/β, with an α and β for each channel, or in the picture
    /// for each frequency.
    private func snake(_ x: MLXArray, _ name: String) -> MLXArray {
        var alpha = weights["\(name).alpha"]!, inverse = weights["\(name).inverse_beta"]!
        if x.ndim == 4 { (alpha, inverse) = (alpha.reshaped(-1, 1), inverse.reshaped(-1, 1)) }
        return Self.wave([x, alpha, inverse])[0]
    }

    private static let wave: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { inputs in
        [inputs[0] + inputs[2] * square(sin(inputs[0] * inputs[1]))]
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        matmul(x, weights["\(name).weight"]!.T) + weights["\(name).bias"]!
    }

    // MARK: - Sound

    /// Adds the waves where they overlap, 480 samples apart, and divides by
    /// the windows' share at each sample. The first wave is centred on
    /// sample `row` × 480.
    private func overlapAdd(_ waves: MLXArray, from row: Int, samples: Range<Int>) -> [Float] {
        let count = waves.dim(0), size = Self.fftSize, hop = Self.hop
        let values = waves.asArray(Float.self)
        var sum = [Float](repeating: 0, count: size + (count - 1) * hop), share = sum
        values.withUnsafeBufferPointer { values in
            window.withUnsafeBufferPointer { window in
                sum.withUnsafeMutableBufferPointer { sum in
                    share.withUnsafeMutableBufferPointer { share in
                        for frame in 0 ..< count {
                            let from = frame * size, to = frame * hop
                            for i in 0 ..< size {
                                sum[to + i] += values[from + i] * window[i]
                                share[to + i] += window[i] * window[i]
                            }
                        }
                    }
                }
            }
        }
        let origin = size / 2 - row * hop
        return samples.map { sum[$0 + origin] / share[$0 + origin] }
    }
}
