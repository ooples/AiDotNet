using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Implements Singular Spectrum Analysis (SSA) for time series decomposition.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SSA is a technique that helps break down a time series (sequence of data points) into 
/// meaningful components like trends, seasonal patterns, and noise. Think of it like separating the 
/// ingredients of a mixed smoothie - you can identify the fruits, yogurt, and other components that were 
/// blended together.
/// </para>
/// <para>
/// SSA works by transforming your time series into a matrix, analyzing patterns using mathematical 
/// techniques, and then reconstructing the important components.
/// </para>
/// <para>The trend, the seasonal part and the residual always add up to the series.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("Analysis of Time Series Structure: SSA and Related Techniques", "https://doi.org/10.1201/9781420035841")]
public class SSADecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly SSADecompositionOptions<T> _options;
    private Spectrum _spectrum = new(Array.Empty<double>(), Array.Empty<double[]>(), Array.Empty<double[]>(), 0.0);

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, at least 3 observations without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults.</param>
    /// <exception cref="ArgumentException">A setting does not fit the series, or a value is missing or infinite.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read the parts with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>, or single patterns with <see cref="Reconstruct"/>.</para>
    /// </remarks>
    public SSADecomposition(Vector<T> timeSeries, SSADecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new SSADecompositionOptions<T>() : new SSADecompositionOptions<T>(options);
        _options.Validate();
        Decompose();
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new SSADecomposition<T>(series, _options);

    /// <summary>
    /// Gets how strong each kept component is, the strongest first.
    /// </summary>
    /// <value>The singular values of the trajectory matrix; for the Toeplitz variant, the lengths of the principal components.
    /// The Sequential variant gives those of the series without its trend.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Two neighbours of nearly the same size are usually one seasonal wave. Where the values level
    /// off, the noise begins.</para>
    /// </remarks>
    public Vector<T> SingularValues => ArimaEstimation.ToVector<T>(_spectrum.Values);

    /// <summary>
    /// Gives the part of the series that some components make up together.
    /// </summary>
    /// <param name="components">Their indexes, 0 for the strongest.</param>
    /// <returns>A series as long as the original one.</returns>
    /// <exception cref="ArgumentException">An index is given twice or does not exist.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> <c>Reconstruct(0, 1)</c> shows what the two strongest patterns look like together. The
    /// Sequential variant numbers the components of the series without its trend.</para>
    /// </remarks>
    public Vector<T> Reconstruct(params int[] components)
    {
        if (components is null)
        {
            throw new ArgumentNullException(nameof(components));
        }

        if (components.Distinct().Count() != components.Length)
        {
            throw new ArgumentException("Each component can be given once.", nameof(components));
        }

        return ArimaEstimation.ToVector<T>(Sum(_spectrum, components, nameof(components)));
    }

    /// <inheritdoc/>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(0);
        int n = series.Length;
        if (n < 3)
        {
            throw new ArgumentException($"SSA needs at least 3 observations, but the series has {n}.");
        }

        int window = _options.WindowSize ?? n / 2;
        window = Math.Max(window, 2);
        if (window >= n)
        {
            throw new ArgumentException($"The window of {window} observations must be shorter than the series, which has {n}.");
        }

        _spectrum = Analyse(series, window);
        int[] trendParts = _options.TrendComponents ?? Leading(_spectrum, slow: true);
        double[] trend = Sum(_spectrum, trendParts, nameof(_options.TrendComponents));
        if (_options.Algorithm == SSAAlgorithmType.Sequential)
        {
            // Golyandina and Zhigljavsky (2013), section 2.5.5: the season comes from a second analysis, of the series without
            // its trend and with the longest useful window.
            _spectrum = Analyse(series.Zip(trend, (y, level) => y - level).ToArray(), Math.Max(n / 2, 2));
            trendParts = Array.Empty<int>();
        }

        int[] seasonalParts = _options.SeasonalComponents ?? Leading(_spectrum, slow: false).Except(trendParts).ToArray();
        if (_options.TrendComponents is null)
        {
            // A listed seasonal component is not part of the trend.
            int[] claimed = seasonalParts.Intersect(trendParts).ToArray();
            if (claimed.Length > 0) trend = Sum(_spectrum, trendParts.Except(claimed).ToArray(), nameof(_options.TrendComponents));
        }

        double[] seasonal = Sum(_spectrum, seasonalParts, nameof(_options.SeasonalComponents));
        AddComponents(trend, seasonal, series.Select((y, t) => y - trend[t] - seasonal[t]).ToArray());
    }

    /// <summary>The leading components: strength, pattern within the window, course over time scaled by the strength, and the
    /// strength that noise alone hardly exceeds.</summary>
    private sealed record Spectrum(double[] Values, double[][] Patterns, double[][] Courses, double Noise);

    private Spectrum Analyse(double[] series, int window)
    {
        int columns = series.Length - window + 1;
        int all = _options.Algorithm == SSAAlgorithmType.Toeplitz ? window : Math.Min(window, columns);
        int kept = _options.NumberOfComponents ?? Math.Min(50, all);
        if (kept > all)
        {
            throw new ArgumentException($"A window of {window} on {series.Length} observations gives {all} components, not {kept}.");
        }

        double[] values;
        double[][] patterns, courses;
        if (_options.Algorithm == SSAAlgorithmType.Toeplitz)
        {
            (values, patterns, courses) = Toeplitz(series, window);
        }
        else
        {
            var trajectory = new double[window, columns];
            for (int i = 0; i < window; i++)
            {
                for (int j = 0; j < columns; j++) trajectory[i, j] = series[i + j];
            }

            var svd = new SvdDecomposition<double>(new Matrix<double>(trajectory));
            values = svd.S.ToArray();
            patterns = Enumerable.Range(0, kept).Select(k => svd.U.GetColumn(k).ToArray()).ToArray();
            courses = Enumerable.Range(0, kept).Select(k => svd.Vt.GetRow(k).ToArray().Select(v => v * values[k]).ToArray()).ToArray();
        }

        // For white noise the squared strengths behave like independent exponential values. Their median gives the scale, and
        // the largest of m exceeds scale * ln(m / 0.01) in 1 of 100 series. Rounding sets the floor for a series without noise.
        // With just two strengths the median includes the leading signal, so only use the rounding floor.
        double noise = values[0] * 1e-12 * Math.Max(window, columns);
        if (all > 2)
        {
            double[] squares = values.Take(all).Select(s => s * s).OrderBy(s => s).ToArray();
            double median = 0.5 * (squares[(all - 1) / 2] + squares[all / 2]);
            noise = Math.Max(noise, Math.Sqrt(median / Math.Log(2.0) * Math.Log(100.0 * all)));
        }
        return new Spectrum(values.Take(kept).ToArray(), patterns.Take(kept).ToArray(), courses.Take(kept).ToArray(), noise);
    }

    /// <summary>
    /// Vautard and Ghil (1989): the patterns are the eigenvectors of the Toeplitz matrix of the lagged products, and the courses
    /// are the series projected on them.
    /// </summary>
    private static (double[] Values, double[][] Patterns, double[][] Courses) Toeplitz(double[] series, int window)
    {
        int n = series.Length, columns = n - window + 1;
        var lagged = new double[window];
        for (int lag = 0; lag < window; lag++)
        {
            double sum = 0.0;
            for (int t = 0; t + lag < n; t++) sum += series[t] * series[t + lag];
            lagged[lag] = sum / (n - lag);
        }

        var products = new double[window, window];
        for (int i = 0; i < window; i++)
        {
            for (int j = 0; j < window; j++) products[i, j] = lagged[Math.Abs(i - j)];
        }

        Matrix<double> vectors = new EigenDecomposition<double>(new Matrix<double>(products)).EigenVectors;
        var parts = Enumerable.Range(0, window).Select(k =>
        {
            double[] pattern = vectors.GetColumn(k).ToArray();
            var course = new double[columns];
            for (int j = 0; j < columns; j++)
            {
                for (int i = 0; i < window; i++) course[j] += pattern[i] * series[i + j];
            }

            return (Value: Math.Sqrt(course.Sum(v => v * v)), Pattern: pattern, Course: course);
        }).OrderByDescending(part => part.Value).ToArray();
        return (parts.Select(p => p.Value).ToArray(), parts.Select(p => p.Pattern).ToArray(), parts.Select(p => p.Course).ToArray());
    }

    /// <summary>The components above the noise that vary more slowly (or not more slowly) than once per window.</summary>
    private int[] Leading(Spectrum spectrum, bool slow)
        => Enumerable.Range(0, spectrum.Values.Length)
            .Where(k => spectrum.Values[k] > spectrum.Noise
                && IsSlow(Sum(spectrum, new[] { k }, nameof(spectrum)), spectrum.Patterns[k].Length) == slow)
            .ToArray();

    /// <summary>
    /// Whether at least half the power of a component lies below three quarters of the frequency once per window. A season as
    /// long as the window itself stays above that limit, also when it does not fit the series a whole number of times.
    /// </summary>
    private static bool IsSlow(double[] component, int window)
    {
        int n = component.Length, highest = Math.Max(1, (int)(0.75 * n / window));
        double slow = 0.0;
        for (int k = 0; k <= highest; k++)
        {
            double cosine = 0.0, sine = 0.0;
            for (int t = 0; t < n; t++)
            {
                double angle = 2.0 * Math.PI * k * t / n;
                cosine += component[t] * Math.Cos(angle);
                sine += component[t] * Math.Sin(angle);
            }

            // Every frequency but 0 and the highest possible one occurs twice in the spectrum.
            slow += (k == 0 || 2 * k == n ? 1.0 : 2.0) * (cosine * cosine + sine * sine);
        }

        return slow >= 0.5 * n * component.Sum(v => v * v);
    }

    /// <summary>The sum of components, each turned back into a series by averaging the anti-diagonals of its matrix.</summary>
    private double[] Sum(Spectrum spectrum, int[] components, string name)
    {
        int count = spectrum.Values.Length;
        if (components.Any(k => k < 0 || k >= count))
        {
            throw new ArgumentException($"There are {count} components, with the indexes 0 to {count - 1}, but {name} is {string.Join(", ", components)}.");
        }

        int n = TimeSeries.Length;
        var sum = new double[n];
        foreach (int k in components)
        {
            double[] pattern = spectrum.Patterns[k], course = spectrum.Courses[k];
            for (int i = 0; i < pattern.Length; i++)
            {
                for (int j = 0; j < course.Length; j++) sum[i + j] += pattern[i] * course[j];
            }
        }

        int shorter = Math.Min(spectrum.Patterns[0].Length, spectrum.Courses[0].Length);
        return sum.Select((value, t) => value / Math.Min(Math.Min(t + 1, n - t), shorter)).ToArray();
    }
}
