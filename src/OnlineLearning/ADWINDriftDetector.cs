using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.OnlineLearning;

/// <summary>
/// ADWIN (ADaptive WINdowing) drift detector for concept drift detection in data streams.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// ADWIN maintains a variable-length window of recent data and automatically shrinks it
/// when a significant change in the mean is detected. It provides theoretical guarantees
/// on false positive/negative rates.
/// </para>
/// <para>
/// <b>For Beginners:</b> ADWIN is like a smart sliding window that automatically
/// adjusts its size based on whether the data is stable or changing:
///
/// When data is stable:
/// - Window grows to include more history
/// - More data = more accurate estimates
///
/// When drift occurs:
/// - Window shrinks to forget old (now irrelevant) data
/// - Model adapts quickly to new patterns
///
/// How it works:
/// 1. Maintains a window W of recent values
/// 2. For each new value, checks if there's a "cut point" where:
///    - W₁ = data before cut, W₂ = data after cut
///    - If |mean(W₁) - mean(W₂)| > threshold, drift is detected
/// 3. When drift detected, discards W₁ (old data)
///
/// The threshold is based on the Hoeffding bound, providing statistical guarantees:
/// - P(false alarm) bounded by δ
/// - P(missing real drift) bounded by δ
///
/// Key advantage: No need to set window size manually - ADWIN adapts!
///
/// Usage:
/// <code>
/// var detector = new ADWINDriftDetector&lt;double&gt;(delta: 0.002);
/// foreach (var error in modelErrors)
/// {
///     var status = detector.Update(error);
///     if (status == DriftStatus.Drift)
///     {
///         Console.WriteLine("Drift detected! Retrain model.");
///         model.Reset();
///     }
/// }
/// </code>
///
/// References:
/// - Bifet &amp; Gavaldà (2007). "Learning from Time-Changing Data with Adaptive Windowing"
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("Learning from Time-Changing Data with Adaptive Windowing", "https://doi.org/10.1137/1.9781611972771.42", Year = 2007, Authors = "Albert Bifet, Ricard Gavaldà")]
public class ADWINDriftDetector<T> : IDriftDetector<T>
{
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The corrected ADWIN implementation this detector delegates to, so the library has a single
    /// ADWIN (variance-aware Bifet &amp; Gavaldà bound, minimum sub-window of 5, cuts checked every
    /// 32 observations, as in MOA and river).
    /// </summary>
    private readonly AiDotNet.DriftDetection.ADWIN<T> _adwin;

    /// <summary>
    /// Index of the sample at which the last drift was detected (-1 if none).
    /// </summary>
    private long _changePoint;

    /// <summary>
    /// 64-bit lifetime count of observations (one-based numbering of samples).
    /// </summary>
    private long _sampleCount;

    /// <summary>
    /// Whether drift was detected on the last update.
    /// </summary>
    private bool _driftDetected;

    /// <summary>
    /// Gets whether drift was detected on the last update.
    /// </summary>
    public bool IsDriftDetected => _driftDetected;

    /// <summary>
    /// Gets whether the detector is in warning state.
    /// ADWIN doesn't have a separate warning state, so this returns the same as IsDriftDetected.
    /// </summary>
    public bool IsWarning => _driftDetected;

    /// <summary>
    /// Initializes a new instance of the ADWINDriftDetector class.
    /// </summary>
    /// <param name="delta">Confidence parameter - lower values = higher confidence but slower detection. Default is 0.002.</param>
    /// <param name="maxBucketsPerLevel">Maximum buckets per level in exponential histogram. Default is 5.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Parameters:
    ///
    /// - delta: Controls sensitivity to drift
    ///   - Lower (e.g., 0.001): More confident but may miss subtle drifts
    ///   - Higher (e.g., 0.01): More sensitive but may have false alarms
    ///   - Default (0.002): Good balance for most applications
    ///
    /// - maxBucketsPerLevel: Memory/speed tradeoff
    ///   - Higher: More accurate but uses more memory
    ///   - Default (5): Works well for most cases
    /// </para>
    /// </remarks>
    public ADWINDriftDetector(double delta = 0.002, int maxBucketsPerLevel = 5)
    {
        // The wrapper has always accepted one bucket per level; the direct ADWIN constructor requires two.
        _adwin = new AiDotNet.DriftDetection.ADWIN<T>(delta, maxBucketsPerLevel, minimumMaxBuckets: 1);
        Reset();
    }

    /// <summary>
    /// Updates the detector with a new observation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For each new value:
    /// 1. Add it to the window
    /// 2. Check if any "cut point" shows significant mean difference
    /// 3. If yes, declare drift and shrink window
    /// 4. Return current drift status
    /// </para>
    /// </remarks>
    public DriftStatus Update(T value)
    {
        _driftDetected = _adwin.AddObservation(value);
        _sampleCount++;

        if (_driftDetected)
        {
            _changePoint = _sampleCount;
        }

        return _driftDetected ? DriftStatus.Drift : DriftStatus.NoDrift;
    }

    /// <summary>
    /// Resets the detector to initial state.
    /// </summary>
    public void Reset()
    {
        _adwin.Reset();
        _changePoint = -1;
        _sampleCount = 0;
        _driftDetected = false;
    }

    /// <summary>
    /// Gets the sample index where the last drift was detected.
    /// </summary>
    public long GetChangePoint() => _changePoint;

    /// <summary>
    /// Gets current statistics about the detector state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns useful information like:
    /// - Current window size (how much history is being used)
    /// - Window mean (average of recent values)
    /// - Window variance (spread of recent values)
    /// - Number of samples processed
    /// </para>
    /// </remarks>
    public Dictionary<string, T> GetStatistics()
    {
        return new Dictionary<string, T>
        {
            { "WindowSize", _numOps.FromDouble(_adwin.LongWindowSize) },
            { "WindowMean", _numOps.FromDouble(WindowMean()) },
            { "WindowVariance", _numOps.FromDouble(WindowVariance()) },
            { "SampleCount", _numOps.FromDouble(_sampleCount) },
            { "NumBuckets", _numOps.FromDouble(_adwin.BucketCount) },
            { "ChangePoint", _numOps.FromDouble(_changePoint) }
        };
    }

    /// <summary>
    /// Gets the current window size.
    /// </summary>
    public long GetWindowSize() => _adwin.LongWindowSize;

    /// <summary>
    /// Gets the current window mean.
    /// </summary>
    public T GetWindowMean()
    {
        return _numOps.FromDouble(WindowMean());
    }

    /// <summary>
    /// Gets the current window variance (sample variance, n - 1 denominator).
    /// </summary>
    public T GetWindowVariance()
    {
        return _numOps.FromDouble(WindowVariance());
    }

    private double WindowMean()
    {
        long width = _adwin.LongWindowSize;
        return width > 0 ? _adwin.WindowTotal / width : 0;
    }

    private double WindowVariance()
    {
        long width = _adwin.LongWindowSize;
        return width > 1 ? _adwin.WindowSumSquaredDeviations / (width - 1) : 0;
    }
}
