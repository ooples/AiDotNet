using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a time series that wanders without a fixed level into a permanent and a passing part, after Beveridge and Nelson.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A model of the changes from one time to the next is fitted. The trend at a time is the forecast for the far future that the
/// model makes at that time, less the average growth until then. The cycle is the rest, so the two add up to the series. The
/// trend uses only the past, apart from the coefficients of the model. The far future is summed exactly, not step by step.
/// </para>
/// <para>
/// <b>For Beginners:</b> Some changes of a series stay, others fade away. The trend holds the changes that stay. The cycle shows
/// how far the series is above or below the level it is heading for.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("A New Approach to Decomposition of Economic Time Series into Permanent and Transitory Components", "https://doi.org/10.1016/0304-3932(81)90040-4", Year = 1981, Authors = "Stephen Beveridge, Charles R. Nelson")]
public class BeveridgeNelsonDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly BeveridgeNelsonDecompositionOptions<T> _options;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults.</param>
    /// <exception cref="ArgumentException">A setting does not fit the series, a value is missing or infinite, or the changes of the
    /// series do not settle around an average, so that there is no forecast for the far future.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read the trend and the cycle with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>. Remove a regular season from the series first.</para>
    /// </remarks>
    public BeveridgeNelsonDecomposition(Vector<T> timeSeries, BeveridgeNelsonDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new BeveridgeNelsonDecompositionOptions<T>() : new BeveridgeNelsonDecompositionOptions<T>(options);
        _options.Validate();
        MultivariateTrend = MultivariateCycle = new Matrix<T>(0, 0);
        Decompose();
    }

    // The other series of the multivariate variant belong to the times of the configured series, so another length is refused.
    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new BeveridgeNelsonDecomposition<T>(series, _options);

    /// <summary>
    /// Gets the permanent parts of all series, for the multivariate variant.
    /// </summary>
    /// <value>One row for each time. The first column belongs to the main series, the others to
    /// <see cref="BeveridgeNelsonDecompositionOptions{T}.MultivariateSeries"/>. Empty for the other variants.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each column is the level that one of the series is heading for.</para>
    /// </remarks>
    public Matrix<T> MultivariateTrend { get; private set; }

    /// <summary>
    /// Gets the passing parts of all series, for the multivariate variant.
    /// </summary>
    /// <value>Arranged as <see cref="MultivariateTrend"/>; the two add up to the series. Empty for the other variants.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each column shows how far one of the series is from the level it is heading for.</para>
    /// </remarks>
    public Matrix<T> MultivariateCycle { get; private set; }

    /// <inheritdoc/>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(0);
        double[] cycle;
        if (_options.Algorithm == BeveridgeNelsonAlgorithmType.Multivariate)
        {
            double[][] all = AllSeries(series);
            double[][] cycles = AutoregressiveCycles(all);
            MultivariateTrend = Columns(all.Select((values, c) => Less(values, cycles[c])));
            MultivariateCycle = Columns(cycles);
            cycle = cycles[0];
        }
        else
        {
            cycle = _options.Algorithm == BeveridgeNelsonAlgorithmType.ARIMA ? ArimaCycle(series) : AutoregressiveCycles(new[] { series })[0];
        }

        AddComponent(DecompositionComponentType.Trend, ArimaEstimation.ToVector<T>(Less(series, cycle)));
        AddComponent(DecompositionComponentType.Cycle, ArimaEstimation.ToVector<T>(cycle));
    }

    private double[][] AllSeries(double[] series)
    {
        Matrix<T> others = _options.MultivariateSeries ?? throw new InvalidOperationException("The multivariate variant has no other series.");
        if (others.Rows != series.Length || others.Columns == 0)
        {
            throw new ArgumentException($"MultivariateSeries must have one row for each of the {series.Length} observations and at least one column, but is {others.Rows} x {others.Columns}.");
        }

        double[][] all = new[] { series }.Concat(Enumerable.Range(0, others.Columns).Select(c => ArimaEstimation.ToDoubles(others.GetColumn(c)))).ToArray();
        if (all.Any(values => values.Any(v => double.IsNaN(v) || double.IsInfinity(v))))
        {
            throw new ArgumentException("MultivariateSeries has a missing or infinite value.");
        }

        return all;
    }

    private static Matrix<T> Columns(IEnumerable<double[]> columns) => Matrix<T>.FromColumns(columns.Select(ArimaEstimation.ToVector<T>).ToArray());

    private static double[] Less(double[] a, double[] b) => a.Zip(b, (x, y) => x - y).ToArray();

    /// <summary>Whether the changes differ only by the rounding of the series, so that nothing passes.</summary>
    private static bool GrowsEvenly(double[] series, double[] changes)
        => changes.Length == 0 || changes.Max() - changes.Min() <= 1e-15 * series.Max(Math.Abs) * 4;

    /// <summary>The cycle under an ARIMA model fitted by exact maximum likelihood.</summary>
    private double[] ArimaCycle(double[] series)
    {
        ARIMAOptions<T> o = _options.ArimaOptions ?? new ARIMAOptions<T>();
        double[] changes = ArimaEstimation.Difference(series, 1);
        if (GrowsEvenly(series, changes)) return new double[series.Length];
        (int period, _, _) = ArimaEstimation.ResolveOrders(series, o.SeasonalPeriod, o.AutoDetectSeasonality, 1, false, 0, false);
        int needed = o.P + o.Q + (period >= 2 ? period * Math.Max(o.SeasonalP, o.SeasonalQ) : 0) + 3;
        if (series.Length < needed)
        {
            throw new ArgumentException($"The ARIMA model needs at least {needed} observations, but the series has {series.Length}.");
        }

        ArmaFit fit = ArimaMaximumLikelihood.FitSeasonal(
            changes, o.P, o.Q, o.SeasonalP, o.SeasonalQ, period, o.FitIntercept, o.MaxIterations, o.Tolerance).Recursion;
        double[] ahead = ArimaMaximumLikelihood.SumsAhead(fit, changes) ?? throw NoFarFuture();
        return new[] { 0.0 }.Concat(ahead.Select(sum => -sum)).ToArray();
    }

    /// <summary>
    /// The cycles under an autoregression of the changes of all series together, by least squares. Changes from before the
    /// start count as the average change.
    /// </summary>
    /// <remarks>
    /// With x the changes less their average and A1, A2, ... the coefficients, the sum S of all later forecasts obeys
    /// (I - A1 - A2 - ...) S = (A1 + A2 + ...) x[t] + (A2 + A3 + ...) x[t-1] + ..., and the cycle is -S.
    /// </remarks>
    private static double[][] AutoregressiveCycles(double[][] series)
    {
        int count = series.Length, n = series[0].Length - 1;
        double[][] cycles = series.Select(values => new double[values.Length]).ToArray();
        double[][] changes = series.Select(values => ArimaEstimation.Difference(values, 1)).ToArray();
        if (series.Zip(changes, GrowsEvenly).All(even => even)) return cycles;

        int order = ChooseOrder(changes);
        if (order == 0) return cycles;
        double[][] fit = FitAutoregression(changes, order, order).Coefficients;
        if (!Settles(fit, order)) throw NoFarFuture();

        // The matrix I - A1 - A2 - ..., by columns.
        double[][] rest = Enumerable.Range(0, count).Select(c => Enumerable.Range(0, count)
            .Select(r => (r == c ? 1.0 : 0.0) - Enumerable.Range(0, order).Sum(lag => fit[r][1 + lag * count + c])).ToArray()).ToArray();
        double[] average = ArimaEstimation.LeastSquares(rest, fit.Select(row => row[0]).ToArray());
        for (int t = 0; t < n; t++)
        {
            var known = new double[count];
            for (int r = 0; r < count; r++)
            {
                for (int c = 0; c < count; c++)
                {
                    double tail = 0.0;
                    for (int lag = order - 1; lag >= 0; lag--)
                    {
                        tail += fit[r][1 + lag * count + c];
                        if (t >= lag) known[r] += tail * (changes[c][t - lag] - average[c]);
                    }
                }
            }

            double[] ahead = ArimaEstimation.LeastSquares(rest, known);
            for (int c = 0; c < count; c++) cycles[c][t + 1] = -ahead[c];
        }

        return cycles;
    }

    /// <summary>The number of lags with the smallest BIC; all are compared on the same times, as statsmodels does.</summary>
    private static int ChooseOrder(double[][] changes)
    {
        int count = changes.Length, n = changes[0].Length;
        int most = Math.Min((int)Math.Round(12.0 * Math.Pow(n / 100.0, 0.25)), (n - count - 1) / (1 + count));
        int best = 0;
        double lowest = double.PositiveInfinity, none = 0.0;
        for (int order = 0; order <= most; order++)
        {
            double spread = LogDeterminant(FitAutoregression(changes, order, most).Residuals);
            if (order == 0) none = spread;
            // Nothing is left to explain, so more lags would only fit rounding errors.
            if (spread < none - 60.0 * count) return order;
            double score = spread + Math.Log(n - most) / (n - most) * count * (1 + order * count);
            if (score < lowest) (lowest, best) = (score, order);
        }

        return best;
    }

    /// <summary>One row of coefficients for each series: the constant, then for each lag one for each series.</summary>
    private static (double[][] Coefficients, double[][] Residuals) FitAutoregression(double[][] changes, int order, int first)
    {
        int n = changes[0].Length;
        var columns = new List<double[]> { Enumerable.Repeat(1.0, n - first).ToArray() };
        for (int lag = 1; lag <= order; lag++)
        {
            foreach (double[] values in changes) columns.Add(values.Skip(first - lag).Take(n - first).ToArray());
        }

        double[][] regressors = columns.ToArray();
        double[][] targets = changes.Select(values => values.Skip(first).ToArray()).ToArray();
        double[][] coefficients = targets.Select(target => ArimaEstimation.LeastSquares(regressors, target)).ToArray();
        double[][] residuals = targets.Select((target, r) => target
            .Select((value, t) => value - regressors.Select((column, k) => coefficients[r][k] * column[t]).Sum()).ToArray()).ToArray();
        return (coefficients, residuals);
    }

    /// <summary>The logarithm of the determinant of the covariance matrix, by orthogonalising the rows.</summary>
    private static double LogDeterminant(double[][] residuals)
    {
        double sum = 0.0;
        var done = new List<double[]>();
        foreach (double[] row in residuals)
        {
            double[] left = (double[])row.Clone();
            foreach (double[] other in done)
            {
                double share = left.Zip(other, (a, b) => a * b).Sum() / other.Sum(v => v * v);
                left = left.Zip(other, (a, b) => a - share * b).ToArray();
            }

            double square = left.Sum(v => v * v);
            if (square == 0.0) return double.NegativeInfinity;
            sum += Math.Log(square / row.Length);
            done.Add(left);
        }

        return sum;
    }

    /// <summary>Whether the effect of a change fades: the largest eigenvalue of the companion matrix is below 1, by repeated squaring.</summary>
    private static bool Settles(double[][] fit, int order)
    {
        int count = fit.Length, size = count * order;
        var power = new double[size, size];
        for (int r = 0; r < count; r++)
        {
            for (int c = 0; c < size; c++) power[r, c] = fit[r][1 + c];
        }

        for (int r = count; r < size; r++) power[r, r - count] = 1.0;
        double growth = 0.0, weight = 1.0;
        for (int step = 0; step < 30; step++)
        {
            double largest = power.Cast<double>().Max(v => Math.Abs(v));
            if (largest == 0.0) return true;
            growth += weight * Math.Log(largest);
            weight /= 2.0;
            var square = new double[size, size];
            for (int i = 0; i < size; i++)
            {
                for (int k = 0; k < size; k++)
                {
                    double value = power[i, k] / largest;
                    if (value == 0.0) continue;
                    for (int j = 0; j < size; j++) square[i, j] += value * (power[k, j] / largest);
                }
            }

            power = square;
        }

        return growth < -1e-6;
    }

    private static ArgumentException NoFarFuture() => new(
        "The changes of the series do not settle around an average, so it has no forecast for the far future to use as the trend. " +
        "Remove a regular season first, take logarithms if the growth speeds up, or ask for fewer lags.");
}
