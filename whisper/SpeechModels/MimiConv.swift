//  Vendored from mlx-audio-swift (https://github.com/Blaizzy/mlx-audio-swift, MIT, Copyright (c) 2025 Prince Canuma,
//  commit ea001a1) for the Live tab's "Your voice" (Qwen3-TTS);
//  its downloader, tokenizer and cache libraries are replaced by QwenSpeechSupport.swift.

import Foundation
import MLX
import MLXNN

// MARK: - MimiConv1d (NCL adapter over MLXNN.Conv1d)

final class MimiConv1d: MLXNN.Conv1d {

    init(
        inChannels: Int,
        outChannels: Int,
        ksize: Int,
        stride: Int = 1,
        padding: Int = 0,
        groups: Int = 1,
        dilation: Int = 1,
        bias: Bool = true
    ) {
        super.init(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: ksize,
            stride: stride,
            padding: padding,
            dilation: dilation,
            groups: groups,
            bias: bias
        )
    }

    // NCL -> NLC -> conv1d -> NCL
    override func callAsFunction(_ xsNCL: MLXArray) -> MLXArray {
        let xsNLC = swappedAxes(xsNCL, 1, 2)
        let y = super.callAsFunction(xsNLC)
        return swappedAxes(y, 1, 2)
    }
}

// MARK: - MimiConvTransposed1d (NCL adapter over MLXNN.ConvTransposed1d)

final class MimiConvTransposed1d: MLXNN.ConvTransposed1d {

    private let ksize: Int
    private let inChannels: Int
    private let outChannels: Int

    init(
        inChannels: Int,
        outChannels: Int,
        ksize: Int,
        stride: Int = 1,
        padding: Int = 0,
        groups: Int = 1,
        bias: Bool = true
    ) {
        self.ksize = ksize
        self.inChannels = inChannels
        self.outChannels = outChannels
        super.init(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: ksize,
            stride: stride,
            padding: padding,
            groups: groups,
            bias: bias
        )
    }

    // Expand weight as needed to emulate grouped depthwise transposed conv like the Python version
    private func expandedWeightAndGroups() -> (MLXArray, Int) {
        if groups == inChannels && groups == outChannels {
            var w = weight
            if w.shape.count == 3
                && w.shape[0] == outChannels
                && w.shape[1] == ksize
                && w.shape[2] == 1 {
                // Legacy depthwise layout: (C, k, 1) -> (1, k, C)
                w = swappedAxes(w, 0, 2)
            }
            var eyeW = eye(outChannels)
                .asType(weight.dtype)
                .reshaped([outChannels, 1, outChannels])
            eyeW = repeated(eyeW, count: ksize, axis: 1) // repeat along kernel dim
            let wRep = repeated(w, count: groups, axis: 0)
            return (wRep * eyeW, 1)
        } else if groups > 1 {
            fatalError("groups > 1 (non-depthwise) not supported in MimiConvTransposed1d")
        } else {
            return (weight, groups)
        }
    }

    override func callAsFunction(_ xsNCL: MLXArray) -> MLXArray {
        let xsNLC = swappedAxes(xsNCL, 1, 2)
        let (wEff, gEff) = expandedWeightAndGroups()
        var y = convTransposed1d(
            xsNLC,
            wEff,
            stride: stride,
            padding: padding,
            dilation: dilation,
            outputPadding: outputPadding,
            groups: gEff
        )
        if let b = bias { y = y + b }
        return swappedAxes(y, 1, 2)
    }
}

// MARK: - Normalized wrappers (kept as simple pass-through like Python)

final class MimiNormConv1d: Module {
    @ModuleInfo public var conv: MimiConv1d

    init(
        inChannels: Int, outChannels: Int, ksize: Int,
        stride: Int = 1, padding: Int = 0,
        groups: Int = 1, dilation: Int = 1, bias: Bool = true
    ) {
        self._conv = ModuleInfo(wrappedValue: MimiConv1d(
            inChannels: inChannels, outChannels: outChannels, ksize: ksize,
            stride: stride, padding: padding, groups: groups, dilation: dilation, bias: bias
        ))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray { conv(xs) }
}

final class MimiNormConvTranspose1d: Module {
    @ModuleInfo public var convtr: MimiConvTransposed1d

    init(
        inChannels: Int, outChannels: Int, ksize: Int,
        stride: Int = 1, padding: Int = 0,
        groups: Int = 1, bias: Bool = true
    ) {
        self._convtr = ModuleInfo(wrappedValue: MimiConvTransposed1d(
            inChannels: inChannels, outChannels: outChannels, ksize: ksize,
            stride: stride, padding: padding, groups: groups, bias: bias
        ))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray { convtr(xs) }
}

// MARK: - Helpers

@inline(__always)
func MimiGetExtraPaddingForConv1d(xs: MLXArray, ksize: Int, stride: Int, paddingTotal: Int) -> Int {
    let len = xs.shape[2]
    let nframes = max(len + paddingTotal - ksize, 0)
    let nf = Double(nframes) / Double(stride) + 1.0
    let idealLen = (Int(ceil(nf)) - 1) * stride + ksize - paddingTotal
    return max(0, idealLen - len)
}

// Unpad along last axis using split (avoids relying on slicing syntax)
@inline(__always)
func MimiUnpad1d(_ xs: MLXArray, unpadL: Int, unpadR: Int) -> MLXArray {
    let L = xs.shape[2]
    let parts = split(xs, indices: [unpadL, L - unpadR], axis: 2)
    return parts[1] // middle segment
}

// MARK: - MimiStreamableConv1d

final class MimiStreamableConv1d: Module {
    private let causal: Bool
    private let padMode: MLX.PadMode
    private let ksizeBase: Int
    @ModuleInfo public var conv: MimiNormConv1d

    private var prevXs: MLXArray? = nil
    private var leftPadApplied = false
    private let outChannels: Int

    init(
        inChannels: Int,
        outChannels: Int,
        ksize: Int,
        stride: Int,
        dilation: Int,
        groups: Int,
        bias: Bool,
        causal: Bool,
        padMode: MLX.PadMode
    ) {
        self.causal = causal
        self.padMode = padMode
        self.ksizeBase = ksize
        self._conv = ModuleInfo(wrappedValue: MimiNormConv1d(
            inChannels: inChannels, outChannels: outChannels, ksize: ksize,
            stride: stride, padding: 0, groups: groups, dilation: dilation, bias: bias
        ))
        self.outChannels = outChannels
    }

    func resetState() {
        prevXs = nil
        leftPadApplied = false
    }

    func callAsFunction(_ xsNCL: MLXArray) -> MLXArray {
        // Effective kernel size with dilation
        let dil = conv.conv.dilation
        let kEff = (ksizeBase - 1) * dil + 1
        let paddingTotal = kEff - conv.conv.stride
        let extra = MimiGetExtraPaddingForConv1d(
            xs: xsNCL, ksize: kEff, stride: conv.conv.stride, paddingTotal: paddingTotal
        )
        let z = IntOrPair(0)
        let pad: (Int, Int) = {
            if causal { return (paddingTotal, 0) }
            let pr = paddingTotal / 2
            return (paddingTotal - pr, pr)
        }()
        let (padL, padR) = pad
        let widths: [IntOrPair] = [z, z, IntOrPair((padL, padR + extra))]
        let xPad = padded(xsNCL, widths: widths, mode: padMode)
        return conv(xPad)
    }

    // Streaming step; input/output are NCL
    func step(_ xsNCL: MLXArray) -> MLXArray {
        let b = xsNCL.shape[0]
        let len = xsNCL.shape[2]
        if len == 0 { return MLXArray.zeros([b, outChannels, 0]) }

        let stride = conv.conv.stride
        let dilation = conv.conv.dilation
        let kEff = (ksizeBase - 1) * dilation + 1

        var x = xsNCL
        if !leftPadApplied {
            leftPadApplied = true
            let padTotal = kEff - stride
            x = padded(x, widths: [IntOrPair(0), IntOrPair(0), IntOrPair((padTotal, 0))], mode: padMode)
        }

        if let prev = prevXs {
            x = concatenated([prev, x], axis: 2)
        }

        let L = x.shape[2]
        let nframes = max(L + stride - kEff, 0) / stride
        if nframes > 0 {
            let offset = nframes * stride
            // stash tail for next call: x[..., offset:]
            let tailSplit = split(x, indices: [offset], axis: 2)
            prevXs = tailSplit.count > 1 ? tailSplit[1] : nil
            
            let inLen = (nframes - 1) * stride + kEff
            let keep = split(x, indices: [inLen], axis: 2)[0]
            return conv(keep)
        } else {
            prevXs = x
            return MLXArray.zeros([b, outChannels, 0])
        }
    }
}

// MARK: - MimiStreamableConvTranspose1d

final class MimiStreamableConvTranspose1d: Module {
    private let causal: Bool
    private let ksize: Int
    @ModuleInfo public var convtr: MimiNormConvTranspose1d

    private var prevYs: MLXArray? = nil
    private let outChannels: Int

    init(
        inChannels: Int,
        outChannels: Int,
        ksize: Int,
        stride: Int,
        groups: Int,
        bias: Bool,
        causal: Bool
    ) {
        self.causal = causal
        self.ksize = ksize
        self._convtr = ModuleInfo(wrappedValue: MimiNormConvTranspose1d(
            inChannels: inChannels, outChannels: outChannels, ksize: ksize,
            stride: stride, padding: 0, groups: groups, bias: bias
        ))
        self.outChannels = outChannels
    }

    func resetState() { prevYs = nil }

    func callAsFunction(_ xsNCL: MLXArray) -> MLXArray {
        let stride = convtr.convtr.stride
        let paddingTotal = max(ksize - stride, 0)
        let y = convtr(xsNCL)
        let (unL, unR): (Int, Int) = {
            if causal { return (0, paddingTotal) }
            let r = paddingTotal / 2
            return (paddingTotal - r, r)
        }()
        return MimiUnpad1d(y, unpadL: unL, unpadR: unR)
    }

    func step(_ xsNCL: MLXArray) -> MLXArray {
        let b = xsNCL.shape[0]
        let len = xsNCL.shape[2]
        if len == 0 { return MLXArray.zeros([b, outChannels, 0]) }

        let stride = convtr.convtr.stride
        var y = convtr(xsNCL)
        let ot = y.shape[2]

        if var prev = prevYs {
            let pt = prev.shape[2]
            if let b = convtr.convtr.bias { prev = prev - b.reshaped([1, b.shape[0], 1]) }
            // overlap-add
            let head = split(y, indices: [pt], axis: 2)
            let combined = head[0] + prev
            y = concatenated([combined, head[1]], axis: 2)
        }

        let invalid = ksize - stride
        let parts = split(y, indices: [max(ot - invalid, 0)], axis: 2)
        let valid = parts[0]
        prevYs = parts.count > 1 ? parts[1] : nil
        return valid
    }
}

// MARK: - Upsample/Downsample wrappers

final class MimiConvDownsample1d: Module {
    @ModuleInfo public var conv: MimiStreamableConv1d

    init(stride: Int, dim: Int, causal: Bool) {
        self._conv = ModuleInfo(wrappedValue: MimiStreamableConv1d(
            inChannels: dim, outChannels: dim, ksize: 2*stride,
            stride: stride, dilation: 1, groups: 1, bias: false,
            causal: causal, padMode: .edge
        ))
    }

    func resetState() { conv.resetState() }
    func callAsFunction(_ xs: MLXArray) -> MLXArray { conv(xs) }
    func step(_ xs: MLXArray) -> MLXArray { conv.step(xs) }
}

final class MimiConvTrUpsample1d: Module {
    @ModuleInfo public var convtr: MimiStreamableConvTranspose1d

    init(stride: Int, dim: Int, causal: Bool) {
        self._convtr = ModuleInfo(wrappedValue: MimiStreamableConvTranspose1d(
            inChannels: dim, outChannels: dim, ksize: 2*stride,
            stride: stride, groups: dim, bias: false, causal: causal
        ))
    }

    func resetState() { convtr.resetState() }
    func callAsFunction(_ xs: MLXArray) -> MLXArray { convtr(xs) }
    func step(_ xs: MLXArray) -> MLXArray { convtr.step(xs) }
}
