using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// VGGish's log-mel front end (torchvggish / TF models research <c>mel_features.log_mel_spectrogram</c> with
/// <c>vggish_params</c>): unpadded 400-sample (25 ms) frames every 160 samples (10 ms) at 16 kHz, a periodic Hann
/// window, the magnitude of a 512-point FFT (2^ceil(log2 400)), the HTK mel matrix of
/// <c>spectrogram_to_mel_matrix</c> (64 triangles uniform in 1127·ln(1 + f/700) over 125-7500 Hz, evaluated at each
/// bin's mel value, DC bin zeroed, no area normalization) and <c>log(mel + 0.01)</c>.
/// </summary>
/// <remarks>
/// The generic <see cref="AiDotNet.Diffusion.Audio.MelSpectrogram{T}"/> is librosa's recipe instead (centered
/// frames, the FFT size as frame length, power, Hz-domain triangles), so on VGGish's settings it produced more frames
/// on a different scale than the VGGish-shaped encoder was defined against. The FFT is evaluated as two fixed
/// [400, 257] matrices with the window folded in, which is exact for the zero padding from 400 to 512 samples.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class VGGishLogMelSpectrogram<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>The FFT size, 2^ceil(log2(window length)).</summary>
    internal const int FftLength = 512;

    private readonly Tensor<T> _windowedCos;
    private readonly Tensor<T> _windowedSin;
    private readonly Tensor<T> _melMatrix;

    public VGGishLogMelSpectrogram()
    {
        int window = VGGishMelSpectrogramDefaults.WindowLengthSamples;
        int bins = FftLength / 2 + 1;
        var cos = new double[window * bins];
        var sin = new double[window * bins];
        for (int n = 0; n < window; n++)
        {
            // periodic_hann: 0.5 - 0.5 cos(2 pi n / N)
            double w = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / window);
            for (int k = 0; k < bins; k++)
            {
                double angle = 2.0 * Math.PI * ((long)n * k % FftLength) / FftLength;
                cos[n * bins + k] = w * Math.Cos(angle);
                sin[n * bins + k] = w * Math.Sin(angle);
            }
        }

        _windowedCos = FromDoubles(new[] { window, bins }, cos);
        _windowedSin = FromDoubles(new[] { window, bins }, sin);
        _melMatrix = FromDoubles(new[] { bins, VGGishMelSpectrogramDefaults.MelBins }, MelMatrix(bins));
    }

    /// <summary>
    /// <c>spectrogram_to_mel_matrix(64, 257, 16000, 125, 7500)</c>, [257, 64].
    /// </summary>
    internal static double[] MelMatrix(int bins)
    {
        int mels = VGGishMelSpectrogramDefaults.MelBins;
        double nyquist = VGGishMelSpectrogramDefaults.SampleRate / 2.0;
        double lowMel = HertzToMel(VGGishMelSpectrogramDefaults.MinFrequencyHz);
        double highMel = HertzToMel(VGGishMelSpectrogramDefaults.MaxFrequencyHz);
        var edges = new double[mels + 2];
        for (int i = 0; i < edges.Length; i++) edges[i] = lowMel + (highMel - lowMel) * i / (mels + 1);

        var weights = new double[bins * mels];
        for (int b = 1; b < bins; b++) // row 0 (DC) stays zero
        {
            double binMel = HertzToMel(nyquist * b / (bins - 1));
            for (int m = 0; m < mels; m++)
            {
                double lower = (binMel - edges[m]) / (edges[m + 1] - edges[m]);
                double upper = (edges[m + 2] - binMel) / (edges[m + 2] - edges[m + 1]);
                weights[b * mels + m] = Math.Max(0.0, Math.Min(lower, upper));
            }
        }

        return weights;
    }

    private static double HertzToMel(double hertz) => 1127.0 * Math.Log(1.0 + hertz / 700.0);

    private static Tensor<T> FromDoubles(int[] shape, double[] values)
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        return new Tensor<T>(shape, new Vector<T>(ConversionsHelper.FromDoubles<T>(values)));
    }

    /// <summary>
    /// The [frames, 64] log-mel of a 16 kHz waveform (any shape; read as one signal), with 1 + (length - 400) / 160
    /// frames. A waveform shorter than one window is zero-padded to one frame.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> waveform)
    {
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        var engine = AiDotNetEngine.Current;
        int window = VGGishMelSpectrogramDefaults.WindowLengthSamples;
        int hop = VGGishMelSpectrogramDefaults.HopLengthSamples;

        var signal = engine.Reshape(waveform.Contiguous(), new[] { waveform.Length });
        if (signal.Length < window)
        {
            signal = engine.TensorConcatenate(new[] { signal, new Tensor<T>(new[] { window - signal.Length }) }, 0);
        }

        int frames = 1 + (signal.Length - window) / hop;
        var framed = engine.TensorUnfold(signal, 0, window, hop);
        if (framed.Shape[0] != frames) framed = engine.TensorNarrow(framed, 0, 0, frames);
        framed = framed.Contiguous();

        var real = engine.TensorMatMul(framed, _windowedCos);
        var imag = engine.TensorMatMul(framed, _windowedSin);
        var magnitude = engine.TensorSqrt(engine.TensorAdd(engine.TensorSquare(real), engine.TensorSquare(imag)));
        var mel = engine.TensorMatMul(magnitude, _melMatrix);
        return engine.TensorLog(engine.TensorAddScalar(mel, NumOps.FromDouble(VGGishMelSpectrogramDefaults.LogOffset)));
    }
}
