namespace AiDotNet.WaveletFunctions;

/// <summary>
/// The Meyer wavelet, an orthogonal wavelet with a compactly supported spectrum.
/// </summary>
/// <remarks>
/// <para>
/// The wavelet and its scaling function are defined by their Fourier transforms (Meyer, 1985; Daubechies, 1992, section 5.2)
/// with the auxiliary function <c>v^4 (35 - 84v + 70v^2 - 20v^3)</c>. Their filters are infinitely long.
/// <see cref="Decompose"/> and <see cref="Reconstruct"/> apply the whole filters in the frequency domain, so they are inverses
/// of each other. PyWavelets' <c>dmey</c> is another thing, a filter of 62 values that approximates this wavelet and
/// rebuilds a signal to about three digits only.
/// </para>
/// <para><b>For Beginners:</b> This wavelet splits a signal into slow and fast changes with a clean separation of the
/// frequencies: it is very smooth, and each part contains only a limited range of frequencies. In exchange, each coefficient
/// depends a little on the whole signal and not only on the values nearby.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
public class MeyerWavelet<T> : WaveletFunctionBase<T>
{
    private readonly FastFourierTransform<T> _fft;

    /// <summary>
    /// Initializes a new instance of the <see cref="MeyerWavelet{T}"/> class.
    /// </summary>
    public MeyerWavelet()
    {
        _fft = new FastFourierTransform<T>();
    }

    /// <summary>
    /// Calculates the value of the Meyer wavelet at point x.
    /// </summary>
    /// <param name="x">The point at which to evaluate the wavelet function.</param>
    /// <returns>The value of the wavelet, which is symmetric around x = 0.5, where it has its maximum.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This gives the height of the wavelet at one point, for example to draw it. The wavelet
    /// never ends, but it falls quickly with the distance from 0.5.</para>
    /// </remarks>
    public override T Calculate(T x) => NumOps.FromDouble(MeyerFunctions.Wavelet(Convert.ToDouble(x)));

    /// <summary>
    /// Splits a signal into its approximation (the slow changes) and its detail coefficients.
    /// </summary>
    /// <param name="input">
    /// The signal, continued periodically. One of odd length is first continued by its last value. It is not changed.
    /// </param>
    /// <returns>The two parts, each half as long as the signal. Together they have the same sum of squares.</returns>
    /// <exception cref="ArgumentException">The signal is empty.</exception>
    public override (Vector<T> approximation, Vector<T> detail) Decompose(Vector<T> input)
    {
        if (input.Length == 0) throw new ArgumentException("The signal is empty.", nameof(input));

        var engine = AiDotNetEngine.Current;
        if (input.Length % 2 != 0)
        {
            var signal = Tensor<T>.FromVector(input);
            var last = engine.TensorSlice(signal, new[] { input.Length - 1 }, new[] { 1 });
            input = engine.TensorConcatenate(new[] { signal, last }, 0).ToVector();
        }

        // a[i] = sum_k h[k] x[2i + k] and d[i] = sum_k g[k] x[2i + k]. The filter h is symmetric around 0, and
        // g[k] = (-1)^(k + 1) h[1 - k] is the same filter around 1 with its spectrum moved by half the sampling frequency.
        int half = input.Length / 2;
        return (engine.StridedGather(Apply(input, highPass: false), 0, 2, half),
            engine.StridedGather(Apply(input, highPass: true), 1, 2, half));
    }

    /// <summary>
    /// Rebuilds the signal from the two parts that <see cref="Decompose"/> returned.
    /// </summary>
    /// <param name="approximation">The approximation coefficients.</param>
    /// <param name="detail">The detail coefficients.</param>
    /// <returns>The signal. When its length was odd, the result has one more value at the end.</returns>
    /// <exception cref="ArgumentException">The parts are empty or have different lengths.</exception>
    public Vector<T> Reconstruct(Vector<T> approximation, Vector<T> detail)
    {
        if (approximation.Length != detail.Length)
            throw new ArgumentException("Approximation and detail lengths must match.", nameof(detail));
        if (approximation.Length == 0) throw new ArgumentException("There are no coefficients.", nameof(approximation));

        var engine = AiDotNetEngine.Current;
        var low = new Vector<T>(2 * approximation.Length);
        var high = new Vector<T>(2 * approximation.Length);
        engine.StridedScatter(low, approximation, 0, 2);
        engine.StridedScatter(high, detail, 1, 2);
        return engine.Add(Apply(low, highPass: false), Apply(high, highPass: true));
    }

    /// <summary>
    /// Gets the low-pass filter from index -127 to 128. It is symmetric around index 0.
    /// </summary>
    /// <returns>A copy of the filter.</returns>
    /// <remarks>
    /// <para>
    /// The filter has no end; the values that are left out are below 2e-8. The filter that PyWavelets calls <c>dmey</c> has
    /// the indices -30 to 31 and differs from this one by at most 1e-3.
    /// </para>
    /// </remarks>
    public override Vector<T> GetScalingCoefficients() => HostDoubles.ToVector<T>(MeyerFunctions.Filter());

    /// <summary>
    /// Gets the high-pass filter that belongs to <see cref="GetScalingCoefficients"/>.
    /// </summary>
    /// <returns>A copy of the filter.</returns>
    public override Vector<T> GetWaveletCoefficients() => WaveletEngineOps<T>.QuadratureMirror(GetScalingCoefficients());

    /// <summary>
    /// Multiplies the spectrum of a signal by the response of the low-pass filter, or by the same moved by half the sampling frequency.
    /// </summary>
    private Vector<T> Apply(Vector<T> signal, bool highPass)
    {
        var engine = AiDotNetEngine.Current;
        int n = signal.Length;
        var gains = new double[n];
        for (int i = 0; i < n; i++)
        {
            double frequency = 2.0 * Math.PI * Math.Min(i, n - i) / n;
            gains[i] = MeyerFunctions.Response(highPass ? Math.PI - frequency : frequency);
        }

        var gain = new Tensor<double>(gains, new[] { n }).Cast<T>();
        var spectrum = Tensor<Complex<T>>.FromVector(_fft.Forward(signal));
        var filtered = engine.TensorComplex(
            engine.TensorMultiply(engine.TensorReal(spectrum), gain), engine.TensorMultiply(engine.TensorImag(spectrum), gain));
        return _fft.Inverse(filtered.ToVector());
    }
}
