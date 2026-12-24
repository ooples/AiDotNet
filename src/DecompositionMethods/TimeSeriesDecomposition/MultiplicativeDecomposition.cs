using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Performs multiplicative decomposition of time series data into trend, seasonal, and residual components.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> Multiplicative decomposition is used when the seasonal variations in your data increase 
/// or decrease proportionally with the level of the time series. In this model, the components are multiplied 
/// together (Original = Trend × Seasonal × Residual) rather than added. This is often appropriate for economic 
/// or financial data where percentage changes are more meaningful than absolute changes.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193")]
public class MultiplicativeDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly MultiplicativeDecompositionOptions<T> _options;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series. It must be complete, positive, and cover at least two seasonal cycles.</param>
    /// <param name="options">The settings. Null uses the defaults, for monthly data.</param>
    /// <exception cref="ArgumentException">A setting does not fit the series, a value is missing, infinite, zero or negative, or
    /// the trend of the MovingAverage algorithm is zero or negative somewhere.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. A seasonal value of 1.2 means 20% above
    /// the trend. With the default settings the trend and the residual are NaN for the first and last half cycle;
    /// <see cref="MultiplicativeDecompositionOptions{T}.ExtrapolateTrend"/> fills them.</para>
    /// </remarks>
    public MultiplicativeDecomposition(Vector<T> timeSeries, MultiplicativeDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new MultiplicativeDecompositionOptions<T>() : new MultiplicativeDecompositionOptions<T>(options);
        _options.Validate();
        Decompose();
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new MultiplicativeDecomposition<T>(series, _options);

    internal override bool IsMultiplicative => true;

    /// <summary>
    /// Performs the time series decomposition using the selected algorithm.
    /// </summary>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(_options.SeasonalPeriod);
        int low = Array.FindIndex(series, value => value <= 0.0);
        if (low >= 0)
        {
            throw new ArgumentException(
                $"A multiplicative decomposition needs positive values, but the value at index {low} is {series[low]}. Use AdditiveDecomposition for this series.");
        }

        switch (_options.Algorithm)
        {
            case MultiplicativeAlgorithmType.MovingAverage:
                (double[] trend, double[] seasonal, double[] residual) = MovingAverageDecomposition.Split(
                    series, _options.SeasonalPeriod, _options.Filter is { } filter ? ArimaEstimation.ToDoubles(filter) : null,
                    _options.TwoSided, _options.ExtrapolateTrend, multiplicative: true);
                AddComponents(trend, seasonal, residual);
                break;
            case MultiplicativeAlgorithmType.MultiplicativeExponentialSmoothing:
                DecomposeMultiplicativeExponentialSmoothing();
                break;
            case MultiplicativeAlgorithmType.LogTransformedSTL:
                DecomposeLogTransformedSTL(series);
                break;
            default:
                throw new ArgumentException("Unsupported Multiplicative decomposition algorithm.");
        }
    }

    /// <summary>
    /// Decomposes the time series using multiplicative exponential smoothing.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Exponential smoothing is like calculating a weighted average where recent values 
    /// have more influence than older values. The "multiplicative" part means we're working with ratios 
    /// and products rather than differences and sums. This method uses three smoothing factors (alpha, beta, gamma) 
    /// that control how quickly the model adapts to changes in level, trend, and seasonality.
    /// </remarks>
    private void DecomposeMultiplicativeExponentialSmoothing()
    {
        int n = TimeSeries.Length;
        Vector<T> trend = new Vector<T>(n);
        Vector<T> seasonal = new Vector<T>(n);
        Vector<T> residual = new Vector<T>(n);

        T alpha = NumOps.FromDouble(0.2); // Smoothing factor for level
        T beta = NumOps.FromDouble(0.1);  // Smoothing factor for trend
        T gamma = NumOps.FromDouble(0.3); // Smoothing factor for seasonal

        T level = TimeSeries[0];
        T trendComponent = NumOps.One;

        // Use a separate rotating buffer for seasonal factors
        T[] seasonalFactors = new T[_options.SeasonalPeriod];
        for (int i = 0; i < _options.SeasonalPeriod; i++)
        {
            seasonalFactors[i] = NumOps.Divide(TimeSeries[i], level);
        }

        for (int t = 0; t < n; t++)
        {
            T value = TimeSeries[t];
            T lastLevel = level;
            T lastTrend = trendComponent;
            T lastSeasonal = seasonalFactors[t % _options.SeasonalPeriod];

            // Update level
            level = NumOps.Add(
                NumOps.Multiply(alpha, NumOps.Divide(value, lastSeasonal)),
                NumOps.Multiply(NumOps.Subtract(NumOps.One, alpha), NumOps.Multiply(lastLevel, lastTrend))
            );

            // Update trend
            trendComponent = NumOps.Add(
                NumOps.Multiply(beta, NumOps.Divide(level, lastLevel)),
                NumOps.Multiply(NumOps.Subtract(NumOps.One, beta), lastTrend)
            );

            // Update seasonal factor
            seasonalFactors[t % _options.SeasonalPeriod] = NumOps.Add(
                NumOps.Multiply(gamma, NumOps.Divide(value, level)),
                NumOps.Multiply(NumOps.Subtract(NumOps.One, gamma), lastSeasonal)
            );

            // Store per-timestep seasonal for correct reconstruction: data = trend * seasonal * residual
            trend[t] = NumOps.Multiply(level, trendComponent);
            seasonal[t] = seasonalFactors[t % _options.SeasonalPeriod];
            residual[t] = NumOps.Divide(value, NumOps.Multiply(trend[t], seasonal[t]));
        }

        AddComponent(DecompositionComponentType.Trend, trend);
        AddComponent(DecompositionComponentType.Seasonal, seasonal);
        AddComponent(DecompositionComponentType.Residual, residual);
    }

    /// <summary>
    /// Decomposes the time series using a log-transformed STL (Seasonal-Trend decomposition using LOESS) approach.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This method transforms multiplicative relationships into additive ones by taking 
    /// the logarithm of the data. After this transformation, we can use STL (Seasonal-Trend decomposition 
    /// using LOESS), which is a powerful technique that works well with additive patterns. LOESS stands for 
    /// "LOcally Estimated Scatterplot Smoothing" - it's a way to find patterns in data by looking at small, 
    /// overlapping chunks. After decomposition, we transform the components back to the original scale using 
    /// the exponential function (the opposite of logarithm).
    /// </remarks>
    private void DecomposeLogTransformedSTL(double[] series)
    {
        double[] logs = Array.ConvertAll(series, Math.Log);
        var model = new STLDecomposition<double>(new STLDecompositionOptions<double> { SeasonalPeriod = _options.SeasonalPeriod });
        model.Train(new Matrix<double>(logs.Length, 1), new Vector<double>(logs));
        AddComponents(
            Array.ConvertAll(model.GetTrend().ToArray(), Math.Exp),
            Array.ConvertAll(model.GetSeasonal().ToArray(), Math.Exp),
            Array.ConvertAll(model.GetResidual().ToArray(), Math.Exp));
    }
}
