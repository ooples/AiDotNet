using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies using moving average deviation in time series.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This detector computes a moving average and identifies points that
/// deviate significantly from their local average. It's one of the simplest and most intuitive
/// time series anomaly detection methods.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point x_t, compute the mean and sample standard deviation of the PREVIOUS window values
///    x[t - w .. t - 1] (pandas <c>rolling(w).mean().shift(1)</c> and <c>rolling(w).std().shift(1)</c>)
/// 2. Score the point as |x_t - mean| / std, its deviation from that history in standard deviations
/// 3. Flag the point when the score is above <see cref="StdThreshold"/>
/// </para>
/// <para>
/// The scored point is not part of its own window: including it would bound every score by sqrt(w - 1)
/// (one outlier among w values), so a spike of any size could never score above 4.36 at w = 20. The first w
/// points have no full history and score 0.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Simple time series without complex patterns
/// - As a baseline method
/// </para>
/// <para>
/// <b>Limitation (streaming):</b> scoring is per call. Each <c>ScoreAnomalies</c> call scores only the rows it
/// receives, with windows drawn from those rows alone, so a call with at most <c>windowSize</c> rows always scores
/// every row 0 and flags nothing. To score a stream, pass each new point together with at least the
/// <c>windowSize</c> points before it, and read the scores of the new points.
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Window size: 20
/// - Threshold: 3 standard deviations (<see cref="StdThreshold"/>)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193")]
public partial class MovingAverageDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: a file of version 0 can come from a release that counted a point in its own window.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The releases compared a point with a window that ends at that point, and their threshold belongs to that.</remarks>
    private protected override void AdoptOldFile(int savedVersion) => _windowHasPoint = LoadedFromRelease;

    // True for a file of a release up to 0.237.1
    private bool _windowHasPoint;

    private readonly int _windowSize;
    private readonly double _stdThreshold;

    /// <summary>
    /// Gets the window size.
    /// </summary>
    public int WindowSize => _windowSize;

    /// <summary>
    /// Gets the standard deviation threshold.
    /// </summary>
    public double StdThreshold => _stdThreshold;

    /// <summary>
    /// Creates a new Moving Average anomaly detector.
    /// </summary>
    /// <param name="windowSize">Size of the moving window. Default is 20.</param>
    /// <param name="stdThreshold">Number of standard deviations above which a point is an anomaly: the detector's
    /// threshold. Default is 3.</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <remarks>
    /// There is no contamination parameter: the threshold is <paramref name="stdThreshold"/>, not a quantile of
    /// the training scores.
    /// </remarks>
    public MovingAverageDetector(int windowSize = 20, double stdThreshold = 3, int randomSeed = 42)
        : base(randomSeed: randomSeed)
    {
        if (windowSize < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(windowSize),
                "WindowSize must be at least 2. Recommended is 20.");
        }

        if (!(stdThreshold > 0) || double.IsInfinity(stdThreshold))
        {
            throw new ArgumentOutOfRangeException(nameof(stdThreshold),
                "StdThreshold must be positive. Recommended is 3.");
        }

        _windowSize = windowSize;
        _stdThreshold = stdThreshold;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "Moving Average expects univariate time series (1 column).",
                nameof(X));
        }

        // A point is an anomaly when it lies more than StdThreshold standard deviations from its window's mean.
        _threshold = UsableThreshold(_stdThreshold);
        _windowHasPoint = false;
        SetTrainingScores(ScoreAnomaliesInternal(X));

        _isFitted = true;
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
                "Moving Average expects univariate time series (1 column).",
                nameof(X));
        }

        int n = X.Rows;
        if (_windowHasPoint) return ScoreAsReleased(X.GetColumn(0).AsTensor(), Math.Min(_windowSize, n));

        int w = _windowSize;
        if (n <= w)
        {
            // No point has w previous values.
            return new Vector<T>(n);
        }

        var engine = Engine;
        var column = X.GetColumn(0);

        // Row j of the windows is x[j .. j + w - 1], the history of the point x[j + w]: only the n - w points with a
        // full previous window are scored, as pandas rolling(w) (min_periods = w) shifted by one leaves the rest NaN.
        var history = column.GetSubVector(0, n - 1).AsTensor();
        var windows = engine.TensorUnfold(history, 0, w, 1);
        var scored = column.GetSubVector(w, n - w).AsTensor();

        // Mean and sample (ddof = 1, pandas' default) standard deviation of each window, two-pass.
        var mean = engine.TensorDivideScalar(engine.ReduceSum(windows, new[] { 1 }, false), NumOps.FromDouble(w));
        var centered = engine.TensorSubtract(windows, AnomalyTensorOps.BroadcastColumn(mean, w));
        var std = engine.TensorSqrt(engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorSquare(centered), new[] { 1 }, false), NumOps.FromDouble(w - 1)));
        std = engine.TensorMax(std, NumOps.FromDouble(1e-10));

        // Score: |x_t - mean of x[t-w..t-1]| / std of x[t-w..t-1]; the first w points score 0.
        var deviation = engine.TensorAbs(engine.TensorSubtract(scored, mean));
        var scores = engine.TensorConcatenate(new[] { Tensor<T>.CreateZeros(new[] { w }), engine.TensorDivide(deviation, std) }, 0);
        return scores.ToVector();
    }

    // The score up to 0.237.1: the distance from the mean of the window that ends at the point, in its standard deviations
    private Vector<T> ScoreAsReleased(Tensor<T> series, int window)
    {
        var engine = Engine;
        var windows = AnomalyTensorOps.TrailingWindows(series, window, out var mask);
        var counts = engine.ReduceSum(mask, new[] { 1 }, false);
        var mean = engine.TensorDivide(engine.ReduceSum(windows, new[] { 1 }, false), counts);
        var centered = engine.TensorMultiply(engine.TensorSubtract(windows, AnomalyTensorOps.BroadcastColumn(mean, window)), mask);
        var std = engine.TensorSqrt(engine.TensorDivide(engine.ReduceSum(engine.TensorSquare(centered), new[] { 1 }, false), counts));
        std = engine.TensorMax(std, NumOps.FromDouble(1e-10));
        return engine.TensorDivide(engine.TensorAbs(engine.TensorSubtract(series, mean)), std).ToVector();
    }
}
