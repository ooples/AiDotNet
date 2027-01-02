using System.Globalization;

namespace AiDotNet.LearningRateSchedulers;

/// <summary>
/// Reduces learning rate when a metric has stopped improving.
/// </summary>
/// <remarks>
/// <para>
/// ReduceOnPlateau monitors a quantity (usually validation loss) and reduces the learning rate
/// when no improvement is seen for a 'patience' number of evaluations. This is a reactive
/// scheduler that adapts based on training progress rather than a fixed schedule.
/// </para>
/// <para><b>For Beginners:</b> Unlike other schedulers that follow a fixed schedule, this one
/// watches your model's performance and only reduces the learning rate when training gets "stuck"
/// (plateaus). If the model keeps improving, it keeps the learning rate the same. If improvement
/// stops for a while (patience epochs), it reduces the learning rate to allow finer adjustments.
/// Think of it like slowing down only when you notice you're not making progress.
/// </para>
/// <para>
/// This scheduler requires you to call the Step(metric) overload with the monitored value.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var scheduler = new ReduceOnPlateauScheduler(
///     baseLearningRate: 0.1,
///     factor: 0.1,
///     patience: 10,
///     mode: ReduceOnPlateauScheduler.Mode.Min
/// );
///
/// for (int epoch = 0; epoch &lt; 100; epoch++)
/// {
///     double lr = scheduler.CurrentLearningRate;   // hand this to your optimizer for the epoch
///     double valLoss = 1.0 / (epoch + 1);          // stand-in for your own validation metric
///     scheduler.Step(valLoss);                     // scheduler decides whether to reduce LR
/// }
/// </code>
/// </example>
public class ReduceOnPlateauScheduler : LearningRateSchedulerBase
{
    private readonly double _factor;
    private readonly int _patience;
    private readonly double _threshold;
    private readonly ThresholdMode _thresholdMode;
    private readonly int _cooldown;
    private readonly Mode _mode;

    private double _bestValue;
    private int _badEpochs;
    private int _cooldownCounter;
    private int _numBadEpochs;

    /// <summary>
    /// Optimization mode.
    /// </summary>
    public enum Mode
    {
        /// <summary>Reduce LR when metric stops decreasing (for losses)</summary>
        Min,
        /// <summary>Reduce LR when metric stops increasing (for accuracies)</summary>
        Max
    }

    /// <summary>
    /// Threshold comparison mode.
    /// </summary>
    public enum ThresholdMode
    {
        /// <summary>Dynamic threshold: best * (1 + threshold) for max, best * (1 - threshold) for min</summary>
        Relative,
        /// <summary>Static threshold: best + threshold for max, best - threshold for min</summary>
        Absolute
    }

    /// <summary>
    /// Initializes a new instance of the ReduceOnPlateauScheduler class.
    /// </summary>
    /// <param name="baseLearningRate">The initial learning rate.</param>
    /// <param name="factor">Factor by which the learning rate is reduced. Default: 0.1</param>
    /// <param name="patience">Number of epochs with no improvement after which LR is reduced. Default: 10</param>
    /// <param name="threshold">Threshold for measuring improvement. Default: 1e-4</param>
    /// <param name="thresholdMode">How to compare with threshold. Default: Relative</param>
    /// <param name="cooldown">Number of epochs to wait before resuming normal operation after LR reduction. Default: 0</param>
    /// <param name="mode">Optimization mode (min or max). Default: Min</param>
    /// <param name="minLearningRate">Minimum learning rate floor. Default: 0</param>
    public ReduceOnPlateauScheduler(
        double baseLearningRate,
        double factor = 0.1,
        int patience = 10,
        double threshold = 1e-4,
        ThresholdMode thresholdMode = ThresholdMode.Relative,
        int cooldown = 0,
        Mode mode = Mode.Min,
        double minLearningRate = 0.0)
        : base(baseLearningRate, minLearningRate)
    {
        if (factor >= 1.0 || factor <= 0)
            throw new ArgumentException("Factor must be in (0, 1).", nameof(factor));
        if (patience < 0)
            throw new ArgumentException("Patience must be non-negative.", nameof(patience));
        if (cooldown < 0)
            throw new ArgumentException("Cooldown must be non-negative.", nameof(cooldown));

        _factor = factor;
        _patience = patience;
        _threshold = threshold;
        _thresholdMode = thresholdMode;
        _cooldown = cooldown;
        _mode = mode;

        _bestValue = mode == Mode.Min ? double.MaxValue : double.MinValue;
        _badEpochs = 0;
        _cooldownCounter = 0;
        _numBadEpochs = 0;
    }

    /// <summary>
    /// Gets the reduction factor.
    /// </summary>
    public double Factor => _factor;

    /// <summary>
    /// Gets the patience value.
    /// </summary>
    public int Patience => _patience;

    /// <summary>
    /// Gets the current number of bad epochs.
    /// </summary>
    public int NumBadEpochs => _numBadEpochs;

    /// <summary>
    /// Gets the best metric value seen so far.
    /// </summary>
    public double BestValue => _bestValue;

    /// <summary>
    /// Steps the scheduler with a metric value.
    /// </summary>
    /// <param name="metric">The monitored metric value (e.g., validation loss).</param>
    /// <returns>The current learning rate.</returns>
    /// <remarks>
    /// This is the real schedule: reductions are driven entirely by the metric. It overrides the
    /// base so that anything driving schedulers through <see cref="ILearningRateScheduler"/> reaches
    /// this logic rather than the metric-less overload.
    /// </remarks>
    public override double Step(double metric)
    {
        _currentStep++;

        // torch ReduceLROnPlateau.step: the metric always updates best / num_bad_epochs first, and only then does
        // the cooldown apply (resetting num_bad_epochs), so an improvement seen during cooldown still becomes the best.
        // A non-finite metric (NaN or +/-Infinity) is a diverged/invalid observation: it counts as a bad epoch but
        // never becomes the best value (-Infinity would otherwise read as an improvement).
        if (IsFiniteValue(metric) && IsBetter(metric))
        {
            _bestValue = metric;
            _numBadEpochs = 0;
        }
        else
        {
            _numBadEpochs++;
        }

        if (_cooldownCounter > 0)
        {
            _cooldownCounter--;
            _numBadEpochs = 0;
        }

        if (_numBadEpochs > _patience)
        {
            ReduceLearningRate();
            _cooldownCounter = _cooldown;
            _numBadEpochs = 0;
        }

        return _currentLearningRate;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// This schedule reduces the learning rate only in response to a metric, so a metric-less step
    /// cannot do anything: it advances the counter and returns the rate unchanged.
    /// </para>
    /// <para>
    /// That silence is a trap — a caller stepping this scheduler through the parameterless overload
    /// gets a plateau schedule that never plateaus, with no indication anything is wrong. Use
    /// <see cref="Step(double)"/>, which every caller inside the library now does. A warning is
    /// emitted once here rather than an exception, since external code may already drive it this
    /// way.
    /// </para>
    /// </remarks>
    public override double Step()
    {
        if (!_warnedAboutMetriclessStep)
        {
            _warnedAboutMetriclessStep = true;
            System.Diagnostics.Trace.TraceWarning(
                "ReduceOnPlateauScheduler.Step() was called without a metric, so the learning rate " +
                "will never be reduced. Call Step(double metric) with the monitored value " +
                "(typically validation loss).");
        }

        _currentStep++;
        return _currentLearningRate;
    }

    /// <summary>Ensures the metric-less warning is emitted once per scheduler, not per epoch.</summary>
    private bool _warnedAboutMetriclessStep;

    private bool IsBetter(double current)
    {
        if (_mode == Mode.Min)
        {
            if (_thresholdMode == ThresholdMode.Relative)
            {
                return current < _bestValue * (1 - _threshold);
            }
            else
            {
                return current < _bestValue - _threshold;
            }
        }
        else
        {
            if (_thresholdMode == ThresholdMode.Relative)
            {
                return current > _bestValue * (1 + _threshold);
            }
            else
            {
                return current > _bestValue + _threshold;
            }
        }
    }

    private void ReduceLearningRate()
    {
        double newLr = _currentLearningRate * _factor;
        _currentLearningRate = Math.Max(_minLearningRate, newLr);
    }

    /// <inheritdoc/>
    protected override double ComputeLearningRate(int step)
    {
        // ReduceOnPlateau doesn't compute LR based on step
        // It's reactive based on metric values
        return _currentLearningRate;
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _bestValue = _mode == Mode.Min ? double.MaxValue : double.MinValue;
        _badEpochs = 0;
        _cooldownCounter = 0;
        _numBadEpochs = 0;
    }

    /// <inheritdoc/>
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["factor"] = _factor;
        state["patience"] = _patience;
        state["threshold"] = _threshold;
        state["threshold_mode"] = _thresholdMode.ToString();
        state["cooldown"] = _cooldown;
        state["mode"] = _mode.ToString();
        state["best_value"] = _bestValue;
        state["bad_epochs"] = _badEpochs;
        state["cooldown_counter"] = _cooldownCounter;
        state["num_bad_epochs"] = _numBadEpochs;
        return state;
    }

    /// <inheritdoc/>
    public override void LoadState(Dictionary<string, object> state)
    {
        base.LoadState(state);
        if (state.TryGetValue("best_value", out var best))
            _bestValue = Convert.ToDouble(best, CultureInfo.InvariantCulture);
        if (state.TryGetValue("bad_epochs", out var bad))
            _badEpochs = Convert.ToInt32(bad, CultureInfo.InvariantCulture);
        if (state.TryGetValue("cooldown_counter", out var cool))
            _cooldownCounter = Convert.ToInt32(cool, CultureInfo.InvariantCulture);
        if (state.TryGetValue("num_bad_epochs", out var numBad))
            _numBadEpochs = Convert.ToInt32(numBad, CultureInfo.InvariantCulture);
    }

    private static bool IsFiniteValue(double v) => !double.IsNaN(v) && !double.IsInfinity(v);
}
