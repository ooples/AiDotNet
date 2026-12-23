using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Implements the Seasonal-Trend decomposition using LOESS (STL) algorithm for time series analysis.
/// </summary>
/// <remarks>
/// <para>
/// STL decomposition breaks down a time series into three components:
/// trend (long-term progression), seasonal (recurring patterns), and residual (remaining noise).
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of this like breaking down your monthly expenses into:
/// - A trend (are you spending more or less over time?)
/// - Seasonal patterns (do you spend more during holidays?)
/// - Unexpected expenses (random costs that don't fit the patterns)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("STL: A Seasonal-Trend Decomposition Procedure Based on Loess", "https://doi.org/10.6028/jres.095.015", Year = 1990, Authors = "Robert B. Cleveland, William S. Cleveland, Jean E. McRae, Irma Terpenning")]
public class STLTimeSeriesDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly STLDecompositionOptions<T> _options;
    private STLDecomposition<T>? _calendarFit;

    internal override double ToObservedScale(int position, double value)
        => value * (_calendarFit?.CalendarFactorAt(position) ?? 1.0);

    /// <summary>
    /// Initializes a new instance of the STL time series decomposition algorithm.
    /// </summary>
    /// <param name="timeSeries">The time series data to decompose.</param>
    /// <param name="options">The settings. Null uses the defaults, which are statsmodels' for monthly data.</param>
    public STLTimeSeriesDecomposition(Vector<T> timeSeries, STLDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new STLDecompositionOptions<T>() : new STLDecompositionOptions<T>(options);
        Decompose();
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new STLTimeSeriesDecomposition<T>(series, _options);

    /// <summary>
    /// Performs the STL decomposition on the time series data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes your time series data and splits it into three parts:
    /// trend, seasonal patterns, and residuals (unexplained variations).
    /// </para>
    /// </remarks>
    protected override void Decompose()
    {
        var stlDecomposition = new STLDecomposition<T>(_options);
        stlDecomposition.Train(new Matrix<T>(TimeSeries.Length, 1), TimeSeries);

        if (_options.AdjustForDayOfWeek || _options.AdjustForMonthOfYear || _options.AdjustForHolidays)
            _calendarFit = stlDecomposition;
        Vector<T> trend = stlDecomposition.GetTrend();
        Vector<T> seasonal = stlDecomposition.GetSeasonal();
        Vector<T> residual = stlDecomposition.GetResidual();

        AddComponent(DecompositionComponentType.Trend, trend);
        AddComponent(DecompositionComponentType.Seasonal, seasonal);
        AddComponent(DecompositionComponentType.Residual, residual);
    }
}
