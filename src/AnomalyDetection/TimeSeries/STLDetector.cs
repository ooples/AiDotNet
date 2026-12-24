using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies using STL (Seasonal and Trend decomposition using Loess).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> STL decomposes a time series into three components: trend, seasonal,
/// and residual. The residual component contains the irregular variations. Large residuals
/// indicate anomalies that don't fit the expected trend and seasonal patterns.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Apply STL decomposition to extract trend, seasonal, and residual
/// 2. Standardize the residual component
/// 3. Large standardized residuals indicate anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Time series with clear trend and/or seasonal patterns
/// - When anomalies disrupt expected patterns
/// - Sales, weather, sensor data with periodicity
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Season length: 7 (weekly pattern)
/// - Trend smoothness: 15
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Cleveland, R.B., et al. (1990). "STL: A Seasonal-Trend Decomposition Procedure
/// Based on Loess." Journal of Official Statistics.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("STL: A Seasonal-Trend Decomposition Procedure Based on Loess", "https://doi.org/10.6028/jres.095.015", Year = 1990, Authors = "Robert B. Cleveland, William S. Cleveland, Jean E. McRae, Irma Terpenning")]
public partial class STLDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _seasonLength;
    private readonly int _trendSmoothness;
    [Buffer]
    private Vector<T>? _trend;
    [Buffer]
    private Vector<T>? _seasonal;

    private T _residualStd;


    /// <summary>
    /// Gets the season length.
    /// </summary>
    public int SeasonLength => _seasonLength;

    /// <summary>
    /// Gets the trend smoothness parameter.
    /// </summary>
    public int TrendSmoothness => _trendSmoothness;

    /// <summary>
    /// Creates a new STL anomaly detector.
    /// </summary>
    /// <param name="seasonLength">Length of seasonal period. Default is 7.</param>
    /// <param name="trendSmoothness">Smoothness of trend component. Default is 15.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public STLDetector(int seasonLength = 7, int trendSmoothness = 15,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (seasonLength < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(seasonLength),
                "SeasonLength must be at least 2. Recommended is 7.");
        }

        if (trendSmoothness < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(trendSmoothness),
                "TrendSmoothness must be at least 1. Recommended is 15.");
        }

        _seasonLength = seasonLength;
        _trendSmoothness = trendSmoothness;
        _residualStd = NumOps.Zero;
    }

    /// <inheritdoc/>
    private protected override string? SettingsAnOldFileCannotShow => "the seasonLength";

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "STL expects univariate time series (1 column).",
                nameof(X));
        }

        int n = X.Rows;

        // Validate that series length is at least the season length
        if (n < _seasonLength)
        {
            throw new ArgumentException(
                $"Time series length ({n}) must be at least the season length ({_seasonLength}). " +
                "Either provide more data or use a smaller season length.",
                nameof(X));
        }

        var values = Engine.Reshape(AnomalyTensorOps.ToTensor(X), new[] { n });

        // Perform STL decomposition
        DecomposeSTL(values);

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    private void DecomposeSTL(Tensor<T> values)
    {
        // STL (Cleveland et al. 1990) with statsmodels' defaults for the period: seasonal window 7, the trend window
        // the trend smoothness (made odd; 15, the default, is statsmodels' own choice for period 7), the low-pass
        // window the smallest odd integer above the period, local-linear loess, every jump 1, five inner passes and
        // no robustness passes.
        double[] y = values.ToVector().AsTensor().Cast<double>().ToArray();
        int n = y.Length;
        int lowPass = _seasonLength + 1;
        if (lowPass % 2 == 0) lowPass++;
        var (trend, seasonal) = AiDotNet.TimeSeries.StlLoess.Decompose(
            y, _seasonLength, seasonalWindow: 7, trendWindow: _trendSmoothness, lowPassWindow: lowPass,
            seasonalDegree: 1, trendDegree: 1, lowPassDegree: 1, seasonalJump: 1, trendJump: 1, lowPassJump: 1,
            innerPasses: 5, robustPasses: 0, robustCutoff: 0.001);

        _trend = new Vector<double>(trend).AsTensor().Cast<T>().ToVector();
        _seasonal = new Vector<double>(seasonal).AsTensor().Cast<T>().ToVector();

        // The residuals' root mean square sqrt(mean(residual^2)), floored at 1e-10
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            double r = y[i] - trend[i] - seasonal[i];
            sum += r * r;
        }

        double residualStd = Math.Sqrt(sum / n);
        _residualStd = NumOps.FromDouble(residualStd < 1e-10 ? 1e-10 : residualStd);
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "STL expects univariate time series (1 column).",
                nameof(X));
        }

        var trend = _trend;
        var seasonal = _seasonal;

        if (trend == null || seasonal == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Position i of the series reads the components at i; past the training span the trend stays at its last
        // value and the seasonal component repeats the last cycle at the same phase.
        int m = X.Rows;
        int n = trend.Length;
        var trendIndex = new int[m];
        var seasonIndex = new int[m];
        for (int i = 0; i < m; i++)
        {
            trendIndex[i] = Math.Min(i, n - 1);
            int j = i;
            if (j >= n) j -= _seasonLength * ((j - n) / _seasonLength + 1);
            seasonIndex[i] = Math.Max(0, j);
        }

        var engine = Engine;
        var values = engine.Reshape(AnomalyTensorOps.ToTensor(X), new[] { m });
        var residual = engine.TensorSubtract(
            engine.TensorSubtract(values, engine.TensorGather(trend.AsTensor(), Tensor<int>.FromVector(Vector<int>.Wrap(trendIndex), new[] { m }), 0)),
            engine.TensorGather(seasonal.AsTensor(), Tensor<int>.FromVector(Vector<int>.Wrap(seasonIndex), new[] { m }), 0));
        return engine.TensorDivideScalar(engine.TensorAbs(residual), _residualStd).ToVector();
    }
}
