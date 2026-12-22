using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// The band-split separators' loss: the mean absolute error of the separated recordings, plus that of their complex
/// spectrograms at several window lengths (RoFormers, Lu et al. 2023) or of the predicted real and imaginary parts
/// (band-split RNN, Luo and Yu 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Predictions and targets are complex spectrograms <c>[B, 2 x rows, F, T]</c>. The inverse transform is linear, so
/// the recordings' error is the inverse transform of the spectrograms' difference.</para>
/// <para><b>For Beginners:</b> The model is graded on how the separated sound itself differs from the real one, and on how
/// its pitches differ when looked at both closely in time and closely in frequency.</para>
/// </remarks>
internal sealed class BandRoFormerLoss<T> : RecordingLoss<T>
{
    private readonly int[] _windows;
    private readonly int _resolutionHop;
    private readonly bool _parts;
    private readonly Lazy<Tensor<T>>[] _analyses;

    /// <summary>Initializes the loss.</summary>
    /// <param name="fft">Length of the spectrograms' transform.</param>
    /// <param name="hop">Samples between the spectrograms' frames.</param>
    /// <param name="windows">Window lengths the recordings are compared at.</param>
    /// <param name="resolutionHop">Samples between those windows.</param>
    /// <param name="parts">Whether the real and the imaginary parts' mean absolute errors are added.</param>
    internal BandRoFormerLoss(int fft, int hop, int[] windows, int resolutionHop, bool parts = false)
        : base(fft, hop, fft)
    {
        if (windows is null || windows.Any(w => w <= 1)) throw new ArgumentException("Every window needs more than one sample.", nameof(windows));
        if (resolutionHop <= 0) throw new ArgumentOutOfRangeException(nameof(resolutionHop));
        _windows = (int[])windows.Clone();
        _resolutionHop = resolutionHop;
        _parts = parts;
        _analyses = _windows.Select(w => new Lazy<Tensor<T>>(() => Analysis(w, Math.Max(w, fft)))).ToArray();
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var (p, t) = Rows(predicted, target);
        var error = Engine.TensorSubtract(p, t);
        // One frame has no samples between frames, so it has no recording: only its spectrum can be compared.
        if (error.Shape[2] == 1) return Mean(Engine.TensorAbs(error));

        var signal = Recording(error);
        var loss = Mean(Engine.TensorAbs(signal));
        // The mean over both parts is half the sum of their means.
        if (_parts) loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Mean(Engine.TensorAbs(error)), NumOps.FromDouble(2)));
        foreach (var analysis in _analyses)
        {
            var (real, imaginary) = Transform(signal, analysis.Value, _resolutionHop);
            loss = Engine.TensorAdd(loss, Mean(Engine.TensorSqrt(Power(real, imaginary, 1e-16))));
        }

        return loss;
    }
}
