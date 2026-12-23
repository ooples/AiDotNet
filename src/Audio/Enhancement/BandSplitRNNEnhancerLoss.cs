using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// The multi-resolution loss band-split RNN enhancement trains with (Yu et al. 2023, Eq. 3): at every window length, the mean
/// absolute error of the magnitudes raised to 0.3 plus the mean magnitude of the complex error.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The paper gives windows of 10, 20, 30 and 40 ms and no distance between them; they overlap by half here. Its later
/// fine-tuning against learned judges of quality is not part of this loss.</para>
/// <para><b>For Beginners:</b> Raising loudness to a small power makes quiet sounds count, much as they do to our ears.</para>
/// </remarks>
internal sealed class BandSplitRNNEnhancerLoss<T> : RecordingLoss<T>
{
    private const double Compression = 0.3;
    private const double Floor = 1e-8;
    private readonly int[] _windows;
    private readonly Lazy<Tensor<T>>[] _analyses;

    /// <summary>Initializes the loss.</summary>
    /// <param name="fft">Length of the spectrograms' transform.</param>
    /// <param name="hop">Samples between the spectrograms' frames.</param>
    /// <param name="window">Samples in the spectrograms' window.</param>
    /// <param name="sampleRate">Samples per second.</param>
    internal BandSplitRNNEnhancerLoss(int fft, int hop, int window, int sampleRate)
        : base(fft, hop, window)
    {
        _windows = new[] { 10, 20, 30, 40 }.Select(ms => Math.Max(2, ms * sampleRate / 1000)).ToArray();
        _analyses = _windows.Select(w => new Lazy<Tensor<T>>(() => Analysis(w, w))).ToArray();
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var (p, t) = Rows(predicted, target);
        // One frame has no samples between frames, so it has no recording: only its spectrum can be compared.
        if (p.Shape[2] == 1) return Mean(Engine.TensorAbs(Engine.TensorSubtract(p, t)));

        Tensor<T> enhanced = Recording(p), clean = Recording(t);
        Tensor<T>? loss = null;
        for (int i = 0; i < _windows.Length; i++)
        {
            int hop = _windows[i] / 2;
            var (er, ei) = Transform(enhanced, _analyses[i].Value, hop);
            var (cr, ci) = Transform(clean, _analyses[i].Value, hop);
            Tensor<T> Compressed(Tensor<T> real, Tensor<T> imaginary) => Engine.TensorPower(Power(real, imaginary, Floor), NumOps.FromDouble(Compression / 2));
            var term = Engine.TensorAdd(
                Mean(Engine.TensorAbs(Engine.TensorSubtract(Compressed(er, ei), Compressed(cr, ci)))),
                Mean(Engine.TensorSqrt(Power(Engine.TensorSubtract(er, cr), Engine.TensorSubtract(ei, ci), 1e-16))));
            loss = loss is null ? term : Engine.TensorAdd(loss, term);
        }

        return Engine.TensorMultiplyScalar(loss!, NumOps.FromDouble(1.0 / _windows.Length));
    }
}
