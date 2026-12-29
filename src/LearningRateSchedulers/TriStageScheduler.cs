namespace AiDotNet.LearningRateSchedulers;

/// <summary>
/// Implements the tri-stage schedule: linear warmup, then a constant hold, then linear, polynomial or exponential decay.
/// </summary>
/// <remarks>
/// <para>
/// For total steps <c>N</c>, warmup fraction <c>w</c>, hold fraction <c>h</c>, peak rate <c>p</c>
/// and floor <c>m</c>, with <c>W = wN</c> and <c>H = hN</c>:
/// <code>
/// m + (p - m) * t / W                     when t &lt; W          (linear warmup)
/// p                                       when W &lt;= t &lt; W + H  (hold)
/// p - (p - m) * (t - W - H) / (N - W - H) otherwise            (linear decay)
/// </code>
/// </para>
/// <para>
/// This is the schedule wav2vec 2.0 fine-tunes with — "a tri-state rate schedule where the
/// learning rate is warmed up for the first 10% of updates, held constant for the next 40% and
/// then linearly decayed for the remainder" (Baevski et al. 2020, Sec. 4.3) — and it is shared by
/// much of the speech literature that followed it.
/// </para>
/// <para>
/// The released fairseq fine-tuning recipe uses separate initial and final rates and exponential
/// decay. Its phase lengths are truncated to whole updates. The first update uses the initial rate.
/// The original linear and polynomial schedules retain their existing first update and rounding.
/// </para>
/// <para><b>For Beginners:</b> Three phases. The rate climbs from near zero so early, noisy
/// gradients cannot wreck the weights; it then sits at its peak for the bulk of training, where
/// most of the learning happens; and it finally falls back towards zero so the model settles
/// instead of bouncing around a minimum.
/// </para>
/// </remarks>
public class TriStageScheduler : LearningRateSchedulerBase
{
    private readonly int _warmupSteps;
    private readonly int _holdSteps;
    private readonly int _totalSteps;
    private readonly double _decayPower;
    private readonly double? _initialScale;
    private readonly double _finalScale;
    private readonly bool _exponentialDecay;
    internal bool HasSeparateScales => _initialScale.HasValue;

    /// <summary>Creates a tri-stage schedule from explicit step counts.</summary>
    /// <param name="baseLearningRate">The peak rate, reached at the end of warmup.</param>
    /// <param name="warmupSteps">Steps spent ramping up to the peak.</param>
    /// <param name="holdSteps">Steps spent at the peak.</param>
    /// <param name="totalSteps">The whole run; decay fills whatever remains.</param>
    /// <param name="minLearningRate">The floor the decay ends at, and the rate warmup starts from.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// When any count is negative, or warmup and hold together exceed the run — a schedule whose
    /// decay phase has negative length is not a schedule, and silently clamping it would hide a
    /// mis-transcribed paper value rather than surface it.
    /// </exception>
    public TriStageScheduler(
        double baseLearningRate,
        int warmupSteps,
        int holdSteps,
        int totalSteps,
        double minLearningRate = 0.0,
        double decayPower = 1.0)
        : base(baseLearningRate, minLearningRate)
    {
        if (warmupSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(warmupSteps), warmupSteps, "Warmup steps cannot be negative.");
        if (holdSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(holdSteps), holdSteps, "Hold steps cannot be negative.");
        if (totalSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(totalSteps), totalSteps, "Total steps must be positive.");
        if (warmupSteps + holdSteps > totalSteps)
        {
            throw new ArgumentOutOfRangeException(
                nameof(holdSteps), warmupSteps + holdSteps,
                $"Warmup ({warmupSteps}) and hold ({holdSteps}) together exceed the run ({totalSteps}), "
                + "leaving no room to decay.");
        }

        _warmupSteps = warmupSteps;
        _holdSteps = holdSteps;
        if (decayPower <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(decayPower), decayPower, "Decay power must be positive.");

        _totalSteps = totalSteps;
        _decayPower = decayPower;
        // The first batch runs at the ramp's first point, as every later batch follows the formula; the base
        // class's default start (the peak) put the first update at the full rate and then dropped it.
        _currentLearningRate = Math.Max(_minLearningRate, RateAt(0));
    }

    internal int WarmupSteps => _warmupSteps;
    internal int HoldSteps => _holdSteps;
    internal int TotalSteps => _totalSteps;
    internal double DecayPower => _decayPower;

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _currentLearningRate = Math.Max(_minLearningRate, RateAt(0));
    }

    /// <summary>Creates a tri-stage schedule from the fractions a paper usually states.</summary>
    /// <remarks>
    /// Papers give these as proportions of the run ("the first 10% of updates"), which stays
    /// correct at any run length where a transcribed step count is correct at exactly one.
    /// </remarks>
    public static TriStageScheduler FromFractions(
        double baseLearningRate,
        int totalSteps,
        double warmupFraction,
        double holdFraction,
        double minLearningRate = 0.0,
        double decayPower = 1.0)
        => new(baseLearningRate,
               (int)Math.Round(totalSteps * warmupFraction),
               (int)Math.Round(totalSteps * holdFraction),
               totalSteps,
               minLearningRate,
               decayPower);

    // fairseq uses the final rate as the end of decay, not a lower bound on warmup.
    // Keep this overload separate so the original API and its step numbering remain unchanged.
    internal static TriStageScheduler FromFractions(double baseLearningRate, int totalSteps,
        double warmupFraction, double holdFraction, double initialScale, double finalScale, bool exponentialDecay)
    {
        if (!(warmupFraction >= 0 && warmupFraction <= 1)) throw new ArgumentOutOfRangeException(nameof(warmupFraction));
        if (!(holdFraction >= 0 && holdFraction <= 1 - warmupFraction)) throw new ArgumentOutOfRangeException(nameof(holdFraction));
        if (!(initialScale >= 0 && initialScale <= 1)) throw new ArgumentOutOfRangeException(nameof(initialScale));
        if (!(finalScale >= 0 && finalScale <= 1) || (exponentialDecay && finalScale == 0))
            throw new ArgumentOutOfRangeException(nameof(finalScale));
        return new TriStageScheduler(baseLearningRate, (int)(totalSteps * warmupFraction), (int)(totalSteps * holdFraction),
            totalSteps, initialScale, finalScale, exponentialDecay);
    }

    internal TriStageScheduler(double peak, int warmup, int hold, int total, double initialScale, double finalScale, bool exponentialDecay)
        : this(peak, warmup, hold, total)
    {
        if (!(initialScale >= 0 && initialScale <= 1))
            throw new ArgumentOutOfRangeException(nameof(initialScale));
        if (!(finalScale >= 0 && finalScale <= 1) || (exponentialDecay && finalScale == 0))
            throw new ArgumentOutOfRangeException(nameof(finalScale));

        _initialScale = initialScale;
        _finalScale = finalScale;
        _exponentialDecay = exponentialDecay;
        _currentLearningRate = RateAt(0);
    }

    /// <inheritdoc/>
    protected override double ComputeLearningRate(int step) => RateAt(step);

    // Non-virtual so the constructor can compute the starting rate without calling an overridable member.
    private double RateAt(int step)
    {
        if (step < _warmupSteps)
        {
            if (_initialScale is double start)
                return _baseLearningRate * (start + (1 - start) * step / _warmupSteps);
            // Starts at the floor rather than at zero so a declared floor is honoured in every
            // phase; with the usual floor of zero this is the plain linear ramp the papers describe.
            return _minLearningRate
                + (_baseLearningRate - _minLearningRate) * (step + 1) / _warmupSteps;
        }

        int decayStart = _warmupSteps + _holdSteps;
        if (step < decayStart) return _baseLearningRate;

        int decaySteps = _totalSteps - decayStart;
        double final = HasSeparateScales ? _baseLearningRate * _finalScale : _minLearningRate;
        if (decaySteps <= 0 || step >= _totalSteps) return final;

        double progress = (double)(step - decayStart) / decaySteps;

        if (_exponentialDecay)
            return _baseLearningRate * Math.Exp(Math.Log(_finalScale) * progress);

        // Power 1 is the linear decay of wav2vec 2.0. NeMo's Warmup-Hold-Decay uses a 2nd-order
        // polynomial, which holds the rate higher for longer and then drops it faster; treating
        // the two as interchangeable would substitute a visibly different curve.
        double remaining = Math.Pow(1.0 - progress, _decayPower);
        return final + (_baseLearningRate - final) * remaining;
    }

    /// <inheritdoc/>
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["warmup_steps"] = _warmupSteps;
        state["hold_steps"] = _holdSteps;
        state["total_steps"] = _totalSteps;
        state["decay_power"] = _decayPower;
        if (_initialScale is double start)
        {
            state["initial_scale"] = start;
            state["final_scale"] = _finalScale;
            state["exponential_decay"] = _exponentialDecay;
        }
        return state;
    }
}
