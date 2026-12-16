namespace AiDotNet.DriftDetection;

/// <summary>
/// Implements ADWIN (ADaptive WINdowing) for concept drift detection.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> ADWIN is a popular drift detector that maintains a variable-size
/// window of recent observations. It automatically adjusts window size based on detected changes,
/// shrinking when drift occurs and growing when the data is stable.</para>
///
/// <para><b>How ADWIN works:</b>
/// <list type="number">
/// <item>Maintains a sliding window of observations with efficient compression</item>
/// <item>For each new observation, checks if the window can be split into two sub-windows
///   with significantly different means</item>
/// <item>If a significant difference is found, drops the older portion (drift detected)</item>
/// <item>Uses the variance-aware (Bernstein-type) bound of Bifet &amp; Gavaldà, as in MOA and river,
///   to determine statistical significance; cuts are checked every 32 observations</item>
/// </list>
/// </para>
///
/// <para><b>Key Features:</b>
/// <list type="bullet">
/// <item>Adapts window size automatically - no manual tuning needed</item>
/// <item>Provides theoretical guarantees on false positive/negative rates</item>
/// <item>Efficient O(log W) memory and time per observation (W = window size)</item>
/// </list>
/// </para>
///
/// <para><b>The delta parameter:</b> Controls sensitivity to drift. Smaller values mean:
/// <list type="bullet">
/// <item>Fewer false positives (the false-alarm rate is bounded by delta)</item>
/// <item>Larger changes (or more data) needed before a drift is signaled</item>
/// </list>
/// Typical values: 0.001 (conservative) to 0.2 (sensitive). Default: 0.002.
/// </para>
///
/// <para><b>Reference:</b> Bifet &amp; Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing" (2007)</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class ADWIN<T> : DriftDetectorBase<T>
{
    private readonly double _delta;
    private readonly List<Bucket> _buckets;
    // 64-bit so a long stationary stream cannot wrap the window width and disable the cut checks.
    private long _windowSize;
    private double _total;
    // Sum of squared deviations from the window mean (M2); the window variance is M2 / W.
    private double _variance;
    private readonly int _maxBuckets;

    // MOA / river defaults: cuts are only evaluated every Clock observations, once the window
    // holds more than GracePeriod observations, and each sub-window must hold at least
    // MinSubWindowLength observations.
    private const int Clock = 32;
    private const int GracePeriod = 10;
    private const int MinSubWindowLength = 5;

    /// <summary>
    /// Represents a bucket in ADWIN's exponential histogram structure.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> ADWIN uses buckets to efficiently compress the observation
    /// history. Each bucket stores the sum and variance of multiple consecutive observations,
    /// allowing O(log W) memory instead of O(W).</para>
    /// </remarks>
    private class Bucket
    {
        public long Count { get; set; }
        public double Total { get; set; }
        public double Variance { get; set; }
    }

    /// <summary>
    /// Gets the delta parameter (confidence level for drift detection).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Delta controls the trade-off between detecting real drifts
    /// and avoiding false alarms. Smaller delta = fewer false alarms but slower detection.</para>
    /// </remarks>
    public double Delta => _delta;

    /// <summary>
    /// Gets the current window size (number of observations in memory).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This grows when data is stable and shrinks when drift
    /// is detected. A larger window provides better estimates but slower reaction to drift.</para>
    /// </remarks>
    public int WindowSize => _windowSize > int.MaxValue ? int.MaxValue : (int)_windowSize;

    /// <summary>
    /// Gets the current window width as a 64-bit count (the public <see cref="WindowSize"/> saturates at
    /// <see cref="int.MaxValue"/>).
    /// </summary>
    internal long LongWindowSize => _windowSize;

    /// <summary>
    /// Creates a new ADWIN drift detector.
    /// </summary>
    /// <param name="delta">Confidence parameter for drift detection (default: 0.002).</param>
    /// <param name="maxBuckets">Maximum number of buckets per level (default: 5).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use default parameters for most cases. Increase delta
    /// if you want faster drift detection (more sensitive). Decrease it if you get too many
    /// false alarms.</para>
    /// </remarks>
    public ADWIN(double delta = 0.002, int maxBuckets = 5)
        : this(delta, maxBuckets, minimumMaxBuckets: 2)
    {
    }

    /// <summary>
    /// Internal construction path that lets wrappers keep a wider <paramref name="maxBuckets"/> range
    /// (the online-learning ADWIN wrapper has always accepted one bucket per level).
    /// </summary>
    internal ADWIN(double delta, int maxBuckets, int minimumMaxBuckets)
    {
        if (delta <= 0 || delta >= 1)
        {
            throw new ArgumentOutOfRangeException(nameof(delta), "Delta must be in range (0, 1).");
        }

        if (maxBuckets < minimumMaxBuckets)
        {
            throw new ArgumentOutOfRangeException(nameof(maxBuckets), $"Max buckets must be at least {minimumMaxBuckets}.");
        }

        _delta = delta;
        _maxBuckets = maxBuckets;
        _buckets = new List<Bucket>();
        Reset();
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        _buckets.Clear();
        _windowSize = 0;
        _total = 0;
        _variance = 0;
    }

    /// <summary>
    /// Adds a new observation and checks for drift.
    /// </summary>
    /// <param name="value">The new observation (often a 0/1 error indicator).</param>
    /// <returns>True if drift was detected.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Feed this method with your model's predictions or errors.
    /// For classification, pass 1 for errors and 0 for correct predictions. ADWIN will
    /// detect when the error rate changes significantly.</para>
    /// </remarks>
    public override bool AddObservation(T value)
    {
        double val = ToDouble(value);
        ObservationCount++;

        // Add new observation
        InsertElement(val);

        // Check for drift by trying to cut the window
        bool driftDetected = CheckDrift();

        if (driftDetected)
        {
            IsInDrift = true;
            DriftProbability = 1.0;
        }
        else
        {
            IsInDrift = false;
            // Estimate drift probability based on how close we are to the threshold
            DriftProbability = EstimateDriftProbability();
        }

        // Update estimated mean
        EstimatedMean = _windowSize > 0 ? _total / _windowSize : 0;

        return driftDetected;
    }

    /// <summary>
    /// Inserts a new element into the bucket structure.
    /// </summary>
    /// <param name="value">The value to insert.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds the value to the most recent bucket and
    /// compresses old buckets to maintain efficient storage.</para>
    /// </remarks>
    private void InsertElement(double value)
    {
        // Welford update of the window's sum of squared deviations (M2), as in MOA / river:
        // M2 += (x - oldMean) * (x - newMean).
        double oldMean = _windowSize > 0 ? _total / _windowSize : 0;
        _windowSize++;
        _total += value;
        double newMean = _total / _windowSize;
        _variance += (value - oldMean) * (value - newMean);

        // Create a new bucket for this element
        var newBucket = new Bucket
        {
            Count = 1,
            Total = value,
            Variance = 0
        };

        // Insert at the beginning (most recent)
        _buckets.Insert(0, newBucket);

        // Compress buckets if needed
        CompressBuckets();
    }

    /// <summary>
    /// Compresses buckets when there are too many at a given level.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This merging ensures memory stays at O(log W) by
    /// combining older buckets into larger ones. This is the key to ADWIN's efficiency.</para>
    /// </remarks>
    private void CompressBuckets()
    {
        int i = 0;
        int sameCountRun = 0;

        while (i < _buckets.Count)
        {
            // Count consecutive buckets of the same size
            long currentCount = _buckets[i].Count;
            sameCountRun = 0;

            while (i + sameCountRun < _buckets.Count &&
                   _buckets[i + sameCountRun].Count == currentCount)
            {
                sameCountRun++;
            }

            // If too many buckets of the same size, merge the oldest two
            if (sameCountRun > _maxBuckets)
            {
                int mergeIdx = i + sameCountRun - 2;
                MergeBuckets(mergeIdx, mergeIdx + 1);
                // Continue checking from the merged bucket
            }
            else
            {
                i += sameCountRun;
            }
        }
    }

    /// <summary>
    /// Merges two adjacent buckets.
    /// </summary>
    /// <param name="idx1">Index of first bucket.</param>
    /// <param name="idx2">Index of second bucket.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> When merging, we combine the counts and totals, and
    /// use Welford's algorithm to correctly combine variances.</para>
    /// </remarks>
    private void MergeBuckets(int idx1, int idx2)
    {
        if (idx1 >= _buckets.Count || idx2 >= _buckets.Count)
            return;

        var b1 = _buckets[idx1];
        var b2 = _buckets[idx2];

        // Combined statistics using Welford's method
        long newCount = b1.Count + b2.Count;
        double newTotal = b1.Total + b2.Total;

        double mean1 = b1.Count > 0 ? b1.Total / b1.Count : 0;
        double mean2 = b2.Count > 0 ? b2.Total / b2.Count : 0;
        double newMean = newCount > 0 ? newTotal / newCount : 0;

        double newVariance = b1.Variance + b2.Variance +
                            b1.Count * Math.Pow(mean1 - newMean, 2) +
                            b2.Count * Math.Pow(mean2 - newMean, 2);

        b1.Count = newCount;
        b1.Total = newTotal;
        b1.Variance = newVariance;

        _buckets.RemoveAt(idx2);
    }

    /// <summary>
    /// Checks if drift has occurred by finding a significant cut point.
    /// </summary>
    /// <returns>True if drift was detected.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is ADWIN's core algorithm. It tries different
    /// ways to split the window into two parts and checks if their means are significantly
    /// different. While a significant cut exists, the oldest bucket is dropped (as in MOA and
    /// river), so the window shrinks until the remaining data is consistent again.</para>
    /// <para>Cuts are evaluated every <c>Clock</c> (32) observations once the window holds more
    /// than <c>GracePeriod</c> (10) observations, matching the reference implementations.</para>
    /// </remarks>
    private bool CheckDrift()
    {
        if (ObservationCount % Clock != 0 || _windowSize <= GracePeriod)
        {
            return false;
        }

        bool driftDetected = false;
        while (_buckets.Count > 1 && HasSignificantCut())
        {
            RemoveOldestBucket();

            // The downdate subtracts nearly equal large numbers when the dropped data dominated M2, which can
            // leave a large rounding remainder; rebuild M2 from the retained buckets before the next cut test.
            RecomputeWindowStatistics();
            driftDetected = true;
        }

        return driftDetected;
    }

    /// <summary>
    /// Returns true when some bucket boundary splits the window into an older sub-window W0 and a
    /// newer sub-window W1, each with at least <c>MinSubWindowLength</c> observations, whose means
    /// differ by more than the cut threshold.
    /// </summary>
    private bool HasSignificantCut()
    {
        double oldTotal = 0;
        long oldCount = 0;

        // Buckets are stored newest-first; walk from the oldest bucket towards the newest.
        for (int i = _buckets.Count - 1; i > 0; i--)
        {
            var bucket = _buckets[i];
            oldTotal += bucket.Total;
            oldCount += bucket.Count;

            long newCount = _windowSize - oldCount;
            if (newCount < MinSubWindowLength)
            {
                break;
            }

            if (oldCount < MinSubWindowLength)
            {
                continue;
            }

            double oldMean = oldTotal / oldCount;
            double newMean = (_total - oldTotal) / newCount;

            if (Math.Abs(oldMean - newMean) > CalculateEpsilon(oldCount, newCount))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Drops the oldest bucket and downdates the window total and sum of squared deviations.
    /// </summary>
    private void RemoveOldestBucket()
    {
        int idx = _buckets.Count - 1;
        var bucket = _buckets[idx];
        _buckets.RemoveAt(idx);

        long remaining = _windowSize - bucket.Count;
        if (remaining <= 0)
        {
            _windowSize = 0;
            _total = 0;
            _variance = 0;
            return;
        }

        double bucketMean = bucket.Total / bucket.Count;
        double remainingTotal = _total - bucket.Total;
        double remainingMean = remainingTotal / remaining;

        // Inverse of the parallel-variance merge: M2_W = M2_rest + M2_b + n_rest*n_b/n_W * (mean_rest - mean_b)^2.
        double diff = remainingMean - bucketMean;
        _variance -= bucket.Variance + (double)remaining * bucket.Count / _windowSize * diff * diff;
        if (_variance < 0)
        {
            _variance = 0;
        }

        _total = remainingTotal;
        _windowSize = remaining;
    }

    /// <summary>
    /// Rebuilds the window total and sum of squared deviations from the retained buckets with the
    /// parallel-variance combination (Chan et al.), which does not suffer the cancellation of a downdate.
    /// </summary>
    private void RecomputeWindowStatistics()
    {
        long count = 0;
        double mean = 0;
        double m2 = 0;
        double total = 0;
        for (int i = _buckets.Count - 1; i >= 0; i--)
        {
            var bucket = _buckets[i];
            if (bucket.Count <= 0)
            {
                continue;
            }

            double bucketMean = bucket.Total / bucket.Count;
            long combined = count + bucket.Count;
            double diff = bucketMean - mean;
            m2 += bucket.Variance + diff * diff * ((double)count * bucket.Count / combined);
            mean += diff * bucket.Count / combined;
            total += bucket.Total;
            count = combined;
        }

        _windowSize = count;
        _total = total;
        _variance = m2;
    }

    /// <summary>
    /// Calculates the cut threshold epsilon for sub-windows of sizes n0 and n1.
    /// </summary>
    /// <param name="n0">Size of the older sub-window.</param>
    /// <param name="n1">Size of the newer sub-window.</param>
    /// <returns>The epsilon threshold.</returns>
    /// <remarks>
    /// <para>Uses the variance-aware bound of Bifet &amp; Gavaldà (2007), exactly as implemented in
    /// MOA and river:
    /// <c>eps = sqrt(2 m var_W d) + (2/3) d m</c>, with <c>d = ln(2 ln(W) / delta)</c> (i.e.
    /// <c>delta' = delta / ln W</c>), <c>m = 1/(n0 - L + 1) + 1/(n1 - L + 1)</c> (L = minimum
    /// sub-window length 5) and <c>var_W</c> the variance of the whole window.</para>
    /// <para><b>For Beginners:</b> This tells us how different two sample means need to be before
    /// we can confidently say they come from different distributions, so that a stationary stream
    /// raises a false alarm with probability at most about delta.</para>
    /// </remarks>
    private double CalculateEpsilon(long n0, long n1)
    {
        double n = _windowSize;
        double variance = n > 0 ? _variance / n : 0;
        double d = Math.Log(2.0 * Math.Log(n) / _delta);
        double m = 1.0 / (n0 - MinSubWindowLength + 1) + 1.0 / (n1 - MinSubWindowLength + 1);

        return Math.Sqrt(2.0 * m * variance * d) + 2.0 / 3.0 * d * m;
    }

    /// <summary>
    /// Gets the window total (sum of all observations in the window).
    /// </summary>
    internal double WindowTotal => _total;

    /// <summary>
    /// Gets the window's sum of squared deviations from its mean (M2).
    /// </summary>
    internal double WindowSumSquaredDeviations => _variance;

    /// <summary>
    /// Gets the number of buckets in the exponential histogram.
    /// </summary>
    internal int BucketCount => _buckets.Count;

    /// <summary>
    /// Estimates the probability of drift based on current window statistics.
    /// </summary>
    /// <returns>Estimated drift probability (0 to 1).</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This provides a continuous measure of drift likelihood,
    /// useful for monitoring even when the binary drift detection hasn't triggered.</para>
    /// </remarks>
    private double EstimateDriftProbability()
    {
        if (_buckets.Count < 2 || _windowSize <= GracePeriod)
            return 0;

        double maxRatio = 0;

        double oldTotal = 0;
        long oldCount = 0;

        for (int i = _buckets.Count - 1; i > 0; i--)
        {
            var bucket = _buckets[i];
            oldTotal += bucket.Total;
            oldCount += bucket.Count;

            long newCount = _windowSize - oldCount;
            if (newCount < MinSubWindowLength)
                break;
            if (oldCount < MinSubWindowLength)
                continue;

            double oldMean = oldTotal / oldCount;
            double newMean = (_total - oldTotal) / newCount;
            double epsilon = CalculateEpsilon(oldCount, newCount);

            if (epsilon > 0)
            {
                double ratio = Math.Abs(oldMean - newMean) / epsilon;
                maxRatio = Math.Max(maxRatio, ratio);
            }
        }

        // Convert ratio to probability (approaches 1 as ratio approaches 1)
        return Math.Min(maxRatio, 1.0);
    }
}
