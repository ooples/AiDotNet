using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Implements additive time series decomposition, breaking a time series into trend, seasonal, and residual components.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Time series decomposition is like breaking down a complex signal (like sales data over time) 
/// into simpler parts that are easier to understand. The additive model assumes these components add up to form 
/// the original data: Original = Trend + Seasonal + Residual.
/// </para>
/// <para>
/// - Trend: The long-term progression (going up, down, or staying flat over time)
/// - Seasonal: Repeating patterns at fixed intervals (like higher sales every December)
/// - Residual: What's left over after removing trend and seasonal components (the "noise")
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193")]
public class AdditiveDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly AdditiveDecompositionOptions<T> _options;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series. It must be complete and cover at least two seasonal cycles.</param>
    /// <param name="options">The settings. Null uses the defaults, for monthly data.</param>
    /// <exception cref="ArgumentException">A setting does not fit the series, or a value is missing or infinite.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read the parts with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>. With the default settings the trend and the residual
    /// are NaN for the first and last half cycle; <see cref="AdditiveDecompositionOptions{T}.ExtrapolateTrend"/> fills them.</para>
    /// </remarks>
    public AdditiveDecomposition(Vector<T> timeSeries, AdditiveDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new AdditiveDecompositionOptions<T>() : new AdditiveDecompositionOptions<T>(options);
        _options.Validate();
        Decompose();
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new AdditiveDecomposition<T>(series, _options);

    /// <summary>
    /// Performs the decomposition based on the selected algorithm
    /// </summary>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(_options.SeasonalPeriod);
        switch (_options.Algorithm)
        {
            case AdditiveDecompositionAlgorithmType.MovingAverage:
                (double[] trend, double[] seasonal, double[] residual) = MovingAverageDecomposition.Split(
                    series, _options.SeasonalPeriod, _options.Filter is { } filter ? ArimaEstimation.ToDoubles(filter) : null,
                    _options.TwoSided, _options.ExtrapolateTrend, multiplicative: false);
                AddComponents(trend, seasonal, residual);
                break;
            case AdditiveDecompositionAlgorithmType.ExponentialSmoothing:
                DecomposeExponentialSmoothing();
                break;
            case AdditiveDecompositionAlgorithmType.STL:
                DecomposeSTL();
                break;
            default:
                throw new ArgumentException("Unsupported Additive decomposition algorithm.");
        }
    }

    /// <summary>
    /// Decomposes the time series using the Exponential Smoothing method
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Exponential Smoothing gives more weight to recent observations and less weight
    /// to older observations. It's like having a better memory of recent events compared to distant ones.
    /// </remarks>
    private void DecomposeExponentialSmoothing()
    {
        // Implementation of Exponential Smoothing decomposition
        Vector<T> trend = CalculateTrendExponentialSmoothing();
        Vector<T> seasonal = CalculateSeasonalExponentialSmoothing(trend);
        Vector<T> residual = CalculateResidual(trend, seasonal);

        AddComponent(DecompositionComponentType.Trend, trend);
        AddComponent(DecompositionComponentType.Seasonal, seasonal);
        AddComponent(DecompositionComponentType.Residual, residual);
    }

    /// <summary>
    /// Decomposes the series with STL, at its defaults for the seasonal period.
    /// </summary>
    private void DecomposeSTL()
    {
        var model = new STLDecomposition<T>(new STLDecompositionOptions<T> { SeasonalPeriod = _options.SeasonalPeriod });
        model.Train(new Matrix<T>(TimeSeries.Length, 1), TimeSeries);
        AddComponent(DecompositionComponentType.Trend, model.GetTrend());
        AddComponent(DecompositionComponentType.Seasonal, model.GetSeasonal());
        AddComponent(DecompositionComponentType.Residual, model.GetResidual());
    }

    /// <summary>
    /// Calculates the trend component using exponential smoothing
    /// </summary>
    /// <returns>A vector containing the trend component of the time series</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Exponential smoothing calculates a trend by giving more weight to recent
    /// observations and less weight to older ones. It's like having a better memory of recent events.
    /// 
    /// The alpha parameter (between 0 and 1) controls how quickly the influence of past observations
    /// decreases - higher values make the trend respond more quickly to recent changes.
    /// </remarks>
    private Vector<T> CalculateTrendExponentialSmoothing()
    {
        T _alpha = NumOps.FromDouble(0.2); // Smoothing factor
        Vector<T> trend = new Vector<T>(TimeSeries.Length);
        trend[0] = TimeSeries[0];

        for (int i = 1; i < TimeSeries.Length; i++)
        {
            T prevSmoothed = trend[i - 1];
            T observation = TimeSeries[i];
            trend[i] = NumOps.Add(
                NumOps.Multiply(_alpha, observation),
                NumOps.Multiply(NumOps.Subtract(NumOps.One, _alpha), prevSmoothed)
            );
        }

        return trend;
    }

    /// <summary>
    /// Calculates the seasonal component using exponential smoothing
    /// </summary>
    /// <param name="trend">The trend component previously calculated</param>
    /// <returns>A vector containing the seasonal component of the time series</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method identifies repeating patterns in your data (like higher sales in December)
    /// using exponential smoothing. It works by:
    /// 
    /// 1. First calculating initial seasonal values by subtracting the trend from the original data
    /// 2. Then updating these seasonal values over time, giving more weight to recent observations
    /// 
    /// The gamma parameter (between 0 and 1) controls how quickly the seasonal pattern can change:
    /// - Higher gamma (closer to 1): Seasonal patterns adapt quickly to changes
    /// - Lower gamma (closer to 0): Seasonal patterns change slowly over time
    /// 
    /// This is useful for data where seasonal patterns might gradually evolve rather than
    /// staying exactly the same each year.
    /// </remarks>
    private Vector<T> CalculateSeasonalExponentialSmoothing(Vector<T> trend)
    {
        T _gamma = NumOps.FromDouble(0.3); // Seasonal smoothing factor
        int _seasonalPeriod = _options.SeasonalPeriod;
        Vector<T> seasonal = new Vector<T>(TimeSeries.Length);

        // Initialize seasonal components
        for (int i = 0; i < _seasonalPeriod; i++)
        {
            seasonal[i] = NumOps.Subtract(TimeSeries[i], trend[i]);
        }

        for (int i = _seasonalPeriod; i < TimeSeries.Length; i++)
        {
            int seasonIndex = i % _seasonalPeriod;
            T observation = TimeSeries[i];
            T levelTrend = trend[i];
            T prevSeasonal = seasonal[i - _seasonalPeriod];

            seasonal[i] = NumOps.Add(
                NumOps.Multiply(_gamma, NumOps.Subtract(observation, levelTrend)),
                NumOps.Multiply(NumOps.Subtract(NumOps.One, _gamma), prevSeasonal)
            );
        }

        return seasonal;
    }
}
