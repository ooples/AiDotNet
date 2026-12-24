using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a time series into parts of different time scales with a wavelet transform.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The trend is the approximation, turned back into a series. Of the details, the coarser half (rounded down) makes up the
/// seasonal part and the finer ones the residual. The three parts always add up to the series.
/// </para>
/// <para>
/// <b>For Beginners:</b> A wavelet transform looks at the series through glasses of different sharpness. What is still visible
/// through the most blurred ones is the trend; what only the sharpest ones show is mostly noise.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("A Wavelet Tour of Signal Processing", "https://doi.org/10.1016/B978-0-12-374370-1.X0001-8")]
public class WaveletDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly WaveletDecompositionOptions<T> _options;
    private readonly Filters _filters;
    private Vector<T>[] _details = Array.Empty<Vector<T>>();

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, at least 2 observations without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults.</param>
    /// <exception cref="ArgumentException">A setting does not fit the series, a value is missing or infinite, or the wavelet has
    /// no transform that can be inverted.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read the parts with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>.</para>
    /// </remarks>
    public WaveletDecomposition(Vector<T> timeSeries, WaveletDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new WaveletDecompositionOptions<T>() : new WaveletDecompositionOptions<T>(options);
        _options.Validate();
        _filters = Filters.Of(_options.Wavelet ?? new HaarWavelet<T>());
        Decompose();
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new WaveletDecomposition<T>(series, _options);

    /// <summary>
    /// Gets the coefficients of the details, the finest level first.
    /// </summary>
    /// <value>One vector for each level. With the DWT each is about half as long as the one before; with the other transforms all
    /// are as long as the series.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> To remove noise, set small coefficients to zero and call <see cref="Reconstruct"/>.</para>
    /// </remarks>
    public IReadOnlyList<Vector<T>> DetailCoefficients => _details;

    /// <summary>
    /// Gets the coefficients of the approximation at the last level.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These numbers describe the trend.</para>
    /// </remarks>
    public Vector<T> ApproximationCoefficients { get; private set; } = Vector<T>.Empty();

    /// <summary>
    /// Turns the coefficients, with any change made to them, back into a series.
    /// </summary>
    /// <returns>A series as long as the original one, and equal to it if no coefficient was changed.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is how a series is cleaned: change <see cref="DetailCoefficients"/>, then call this.</para>
    /// </remarks>
    public Vector<T> Reconstruct()
        => ArimaEstimation.ToVector<T>(Inverse(ArimaEstimation.ToDoubles(ApproximationCoefficients), _details.Select(ArimaEstimation.ToDoubles).ToArray()));

    /// <inheritdoc/>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(0), approximation = series;
        int n = series.Length;
        CheckLevels(n);
        var details = new List<double[]>();
        for (int level = 1; level <= _options.Levels; level++)
        {
            double[] detail;
            (approximation, detail) = Forward(approximation, level);
            details.Add(detail);
            if (_options.Algorithm == WaveletAlgorithmType.DWT && approximation.Length <= _options.MinimumDecompositionLength) break;
        }

        // One part at a time through the inverse: the parts have the length of the series and add up to it.
        double[][] zeros = details.Select(d => new double[d.Length]).ToArray();
        double[] trend = Inverse(approximation, zeros);
        int fine = details.Count - details.Count / 2;
        double[] seasonal = Inverse(new double[approximation.Length], details.Select((d, i) => i < fine ? zeros[i] : d).ToArray());
        AddComponents(trend, seasonal, series.Select((y, t) => y - trend[t] - seasonal[t]).ToArray());
        ApproximationCoefficients = ArimaEstimation.ToVector<T>(approximation);
        _details = details.Select(ArimaEstimation.ToVector<T>).ToArray();
    }

    private void CheckLevels(int n)
    {
        if (n < 2)
        {
            throw new ArgumentException($"A wavelet decomposition needs at least 2 observations, but the series has {n}.");
        }

        int levels = _options.Levels, most = 0;
        while (n >> (most + 1) > 0) most++;
        if (_options.Algorithm == WaveletAlgorithmType.MODWT && levels > most)
        {
            throw new ArgumentException($"A series of {n} observations allows at most {most} levels, not {levels}.");
        }

        if (_options.Algorithm == WaveletAlgorithmType.SWT && (levels > most || n % (1 << levels) != 0))
        {
            throw new ArgumentException(
                $"The SWT with {levels} levels needs a series whose length is a multiple of 2^{levels}, not {n}. The MODWT takes any length.");
        }
    }

    /// <summary>One level: the approximation and the detail.</summary>
    private (double[] Approximation, double[] Detail) Forward(double[] x, int level)
    {
        int taps = _filters.AnalysisLow.Length;
        if (_options.Algorithm == WaveletAlgorithmType.DWT)
        {
            return (Halve(x, _filters.AnalysisLow), Halve(x, _filters.AnalysisHigh));
        }

        int step = 1 << (level - 1);
        if (_options.Algorithm == WaveletAlgorithmType.SWT)
        {
            return (Circular(x, _filters.AnalysisLow, step, step * (taps / 2), 1.0), Circular(x, _filters.AnalysisHigh, step, step * (taps / 2), 1.0));
        }

        // Percival and Walden (2000): the time-reversed analysis filters, divided by the root of 2, over the past values.
        double scale = Math.Sqrt(0.5);
        return (Circular(x, Reversed(_filters.AnalysisLow), step, 0, scale), Circular(x, Reversed(_filters.AnalysisHigh), step, 0, scale));
    }

    private double[] Inverse(double[] approximation, double[][] details)
    {
        int taps = _filters.SynthesisLow.Length;
        for (int level = details.Length; level >= 1; level--)
        {
            double[] detail = details[level - 1];
            if (_options.Algorithm == WaveletAlgorithmType.DWT)
            {
                // An odd length grows by one on the way back.
                double[] low = Double(approximation, _filters.SynthesisLow, detail.Length), high = Double(detail, _filters.SynthesisHigh, detail.Length);
                approximation = low.Zip(high, (a, d) => a + d).ToArray();
                continue;
            }

            int step = 1 << (level - 1);
            bool stationary = _options.Algorithm == WaveletAlgorithmType.SWT;
            double[] Back(double[] x, double[] filter) => stationary
                ? Circular(x, filter, step, step * (taps / 2 - 1), 0.5)
                : Circular(x, Reversed(filter), step, step * (taps - 1), Math.Sqrt(0.5));
            approximation = Back(approximation, _filters.SynthesisLow).Zip(Back(detail, _filters.SynthesisHigh), (a, d) => a + d).ToArray();
        }

        return approximation.Take(TimeSeries.Length).ToArray();
    }

    private static double[] Reversed(double[] filter)
    {
        var reversed = (double[])filter.Clone();
        Array.Reverse(reversed);
        return reversed;
    }

    /// <summary>Filters and keeps every second value, with the series mirrored at both ends (including the end values).</summary>
    private static double[] Halve(double[] x, double[] filter)
    {
        int n = x.Length, period = 2 * n;
        var result = new double[(n + filter.Length - 1) / 2];
        for (int i = 0; i < result.Length; i++)
        {
            double sum = 0.0;
            for (int k = 0; k < filter.Length; k++)
            {
                int at = ((2 * i + 1 - k) % period + period) % period;
                sum += filter[k] * x[at < n ? at : period - 1 - at];
            }

            result[i] = sum;
        }

        return result;
    }

    /// <summary>The inverse of <see cref="Halve"/> for one of the two filters.</summary>
    private static double[] Double(double[] x, double[] filter, int count)
    {
        int taps = filter.Length;
        var result = new double[2 * count - taps + 2];
        for (int t = 0; t < result.Length; t++)
        {
            int position = t + taps - 2;
            double sum = 0.0;
            for (int i = Math.Max(0, (position - taps + 2) / 2); i < count && 2 * i <= position; i++) sum += filter[position - 2 * i] * x[i];
            result[t] = sum;
        }

        return result;
    }

    /// <summary>scale * sum over k of filter[k] * x[t + shift - step * k], with x repeated in a circle.</summary>
    private static double[] Circular(double[] x, double[] filter, int step, int shift, double scale)
    {
        int n = x.Length;
        var result = new double[n];
        for (int k = 0; k < filter.Length; k++)
        {
            double weight = scale * filter[k];
            int at = (int)((((long)shift - (long)step * k) % n + n) % n);
            for (int t = 0; t < n; t++)
            {
                result[t] += weight * x[at];
                if (++at == n) at = 0;
            }
        }

        return result;
    }

    /// <summary>The two filters that split a series and the two that put it together again.</summary>
    private sealed record Filters(double[] AnalysisLow, double[] AnalysisHigh, double[] SynthesisLow, double[] SynthesisHigh)
    {
        public static Filters Of(IWaveletFunction<T> wavelet)
        {
            double[] low = ArimaEstimation.ToDoubles(wavelet.GetScalingCoefficients());
            double[] high = ArimaEstimation.ToDoubles(wavelet.GetWaveletCoefficients());
            int taps = low.Length;
            bool usable = taps >= 2 && taps % 2 == 0 && high.Length == taps;
            if (usable)
            {
                // Each analysis filter is the other synthesis filter with every second sign changed. The two low-pass filters
                // together must leave a single value at the odd distances; only then does the transform have an inverse.
                double[] analysisLow = high.Select((v, k) => k % 2 == 0 ? v : -v).ToArray();
                double[] analysisHigh = low.Select((v, k) => k % 2 == 0 ? -v : v).ToArray();
                for (int m = 1; m < 2 * taps - 1 && usable; m += 2)
                {
                    double sum = 0.0;
                    for (int k = Math.Max(0, m - taps + 1); k <= Math.Min(m, taps - 1); k++) sum += low[k] * analysisLow[m - k];
                    usable = Math.Abs(sum - (m == taps - 1 ? 1.0 : 0.0)) < 1e-6;
                }

                if (usable) return new Filters(analysisLow, analysisHigh, low, high);
            }

            throw new ArgumentException(
                $"{wavelet.GetType().Name.Split('`')[0]} has no discrete transform that can be inverted. Use for example a Haar, Daubechies, "
                + "Symlet, Coiflet, Fejer-Korovkin or biorthogonal wavelet.");
        }
    }
}
