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
    private readonly STLAlgorithmType _algorithmType;

    /// <summary>
    /// Initializes a new instance of the STL time series decomposition algorithm.
    /// </summary>
    /// <param name="timeSeries">The time series data to decompose.</param>
    /// <param name="options">Configuration options for the STL algorithm.</param>
    /// <param name="algorithmType">The STL algorithm to use. Standard, the default, leaves the choice to the AlgorithmType of the options.</param>
    public STLTimeSeriesDecomposition(Vector<T> timeSeries, STLDecompositionOptions<T> options, STLAlgorithmType algorithmType = STLAlgorithmType.Standard)
        : base(timeSeries)
    {
        _options = options;
        _algorithmType = algorithmType;
        Decompose();
    }

    /// <summary>
    /// Performs the STL decomposition on the time series data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes your time series data and splits it into three parts:
    /// trend, seasonal patterns, and residuals (unexplained variations). The algorithm type
    /// determines how this splitting is done - Standard is balanced, Robust handles outliers better,
    /// and Fast prioritizes speed over precision.
    /// </para>
    /// </remarks>
    protected override void Decompose()
    {
        // The caller's options stay as they are.
        var options = new STLDecompositionOptions<T>(_options);
        if (_algorithmType != STLAlgorithmType.Standard) options.AlgorithmType = _algorithmType;

        var stlDecomposition = new STLDecomposition<T>(options);
        stlDecomposition.Train(new Matrix<T>(TimeSeries.Length, 1), TimeSeries);

        Vector<T> trend = stlDecomposition.GetTrend();
        Vector<T> seasonal = stlDecomposition.GetSeasonal();
        Vector<T> residual = stlDecomposition.GetResidual();

        AddComponent(DecompositionComponentType.Trend, trend);
        AddComponent(DecompositionComponentType.Seasonal, seasonal);
        AddComponent(DecompositionComponentType.Residual, residual);
    }
}
