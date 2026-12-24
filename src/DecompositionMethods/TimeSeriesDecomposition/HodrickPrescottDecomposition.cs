using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a time series into a smooth trend and a cycle with the Hodrick-Prescott filter.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The trend minimizes the sum of squared distances to the series plus lambda times the sum of squared changes of the trend's
/// slope. The cycle is the rest, so the two add up to the series. The time needed grows linearly with the length of the series.
/// </para>
/// <para>
/// <b>For Beginners:</b> The filter draws a smooth line through the series. The trend is that line and the cycle is the
/// distance of the series from it, for example the ups and downs of an economy around its long-term growth.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("Postwar U.S. Business Cycles: An Empirical Investigation", "https://doi.org/10.2307/2953682", Year = 1997, Authors = "Robert J. Hodrick, Edward C. Prescott")]
public class HodrickPrescottDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly HodrickPrescottDecompositionOptions<T> _options;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, at least 3 observations without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults, which suit quarterly data.</param>
    /// <exception cref="ArgumentException">The series is too short, or a value is missing or infinite.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read the trend and the cycle with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>.</para>
    /// </remarks>
    public HodrickPrescottDecomposition(Vector<T> timeSeries, HodrickPrescottDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new HodrickPrescottDecompositionOptions<T>() : new HodrickPrescottDecompositionOptions<T>(options);
        _options.Validate();
        Decompose();
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new HodrickPrescottDecomposition<T>(series, _options);

    /// <inheritdoc/>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(0);
        if (series.Length < 3)
        {
            throw new ArgumentException($"The Hodrick-Prescott filter needs at least 3 observations, but the series has {series.Length}.");
        }

        // Both filters are linear. Near the largest double their sums would overflow, so they then see a smaller unit; a power of
        // two loses no digits.
        double unit = series.Max(Math.Abs) > 1e290 ? Math.Pow(2.0, 100) : 1.0;
        double[] input = series.Select(y => y / unit).ToArray();
        double[] cycle = _options.Algorithm == HodrickPrescottAlgorithmType.OneSided
            ? OneSidedCycle(input, _options.Lambda)
            : TwoSidedCycle(input, _options.Lambda);
        for (int t = 0; t < cycle.Length; t++) cycle[t] *= unit;
        AddComponent(DecompositionComponentType.Trend, ArimaEstimation.ToVector<T>(series.Select((y, t) => y - cycle[t]).ToArray()));
        AddComponent(DecompositionComponentType.Cycle, ArimaEstimation.ToVector<T>(cycle));
    }

    /// <summary>
    /// The cycle D'z with (I / lambda + D D') z = D y, where D takes second differences.
    /// </summary>
    /// <remarks>
    /// This is the solution of (I + lambda D'D) trend = y, but a straight line has a cycle of exactly zero for every lambda.
    /// The matrix has two diagonals on each side: 1 / lambda + 6, -4, 1. It is factored as L G L'.
    /// </remarks>
    private static double[] TwoSidedCycle(double[] y, double lambda)
    {
        int m = y.Length - 2;
        var pivots = new double[m];
        var first = new double[m];
        var second = new double[m];
        var z = new double[m];
        for (int i = 0; i < m; i++)
        {
            // The element next to the diagonal, times the pivot of its column.
            double beside = i > 0 ? -4.0 - (i > 1 ? second[i] * first[i - 1] : 0.0) : 0.0;
            pivots[i] = 1.0 / lambda + 6.0;
            z[i] = y[i] - 2.0 * y[i + 1] + y[i + 2];
            if (i > 0)
            {
                first[i] = beside / pivots[i - 1];
                pivots[i] -= first[i] * beside;
                z[i] -= first[i] * z[i - 1];
            }

            if (i > 1)
            {
                double factor = second[i] / pivots[i - 2];
                pivots[i] -= factor * second[i];
                z[i] -= factor * z[i - 2];
                second[i] = factor;
            }

            if (i + 2 < m) second[i + 2] = 1.0;
        }

        for (int i = m - 1; i >= 0; i--)
        {
            z[i] /= pivots[i];
            if (i + 1 < m) z[i] -= first[i + 1] * z[i + 1];
            if (i + 2 < m) z[i] -= second[i + 2] * z[i + 2];
        }

        var cycle = new double[y.Length];
        for (int i = 0; i < m; i++)
        {
            cycle[i] += z[i];
            cycle[i + 1] -= 2.0 * z[i];
            cycle[i + 2] += z[i];
        }

        return cycle;
    }

    /// <summary>
    /// The last value of the two-sided cycle of every beginning of the series, by the Kalman filter.
    /// </summary>
    /// <remarks>
    /// The state is the trend and the trend one step before. The noise of the series has variance 1, and the slope of the
    /// trend changes by noise of variance 1 / lambda. Nothing is known in advance, so the first two observations are the
    /// first two trend values, with variance 1 each.
    /// </remarks>
    private static double[] OneSidedCycle(double[] y, double lambda)
    {
        var cycle = new double[y.Length];
        double now = y[1], before = y[0];
        // Scale both noise variances together. This keeps the process variance
        // finite even for the smallest positive smoothing parameter.
        double measurement = Math.Min(lambda, 1.0);
        double process = measurement / lambda;
        double varianceNow = measurement, covariance = 0.0, varianceBefore = measurement;
        for (int t = 2; t < y.Length; t++)
        {
            // Predict: the trend goes on with its slope.
            double predicted = 2.0 * now - before;
            double variance = 4.0 * varianceNow - 4.0 * covariance + varianceBefore + process;
            double shared = 2.0 * varianceNow - covariance;

            // Correct by the part of the error that the trend takes on.
            double error = y[t] - predicted, total = variance + measurement;
            cycle[t] = error * (measurement / total);
            before = now + shared / total * error;
            now = y[t] - cycle[t];
            varianceBefore = varianceNow - shared * shared / total;
            varianceNow = measurement * (variance / total);
            covariance = measurement * (shared / total);
        }

        return cycle;
    }
}
