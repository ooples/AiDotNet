namespace AiDotNet.LearningRateSchedulers;

/// <summary>
/// Base class for learning rate schedulers providing common functionality.
/// </summary>
/// <remarks>
/// <para>
/// This abstract base class implements the common behavior for all learning rate schedulers,
/// including state management, step tracking, and serialization support.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation that all learning rate schedulers build upon.
/// It handles the common tasks like keeping track of what step we're on and saving/loading state
/// so that training can be resumed from a checkpoint.
/// </para>
/// </remarks>
public abstract class LearningRateSchedulerBase : ILearningRateScheduler
{
    /// <summary>
    /// The base (initial) learning rate.
    /// </summary>
    protected double _baseLearningRate;

    /// <summary>
    /// The current learning rate.
    /// </summary>
    protected double _currentLearningRate;

    /// <summary>
    /// The current step count.
    /// </summary>
    protected int _currentStep;

    /// <summary>
    /// The minimum learning rate (floor).
    /// </summary>
    protected double _minLearningRate;

    /// <summary>
    /// Initializes a new instance of the LearningRateSchedulerBase class.
    /// </summary>
    /// <param name="baseLearningRate">The initial learning rate.</param>
    /// <param name="minLearningRate">The minimum learning rate (floor). Default is 0.</param>
    protected LearningRateSchedulerBase(double baseLearningRate, double minLearningRate = 0.0)
    {
        if (baseLearningRate <= 0)
            throw new ArgumentException("Base learning rate must be positive.", nameof(baseLearningRate));
        if (minLearningRate < 0)
            throw new ArgumentException("Minimum learning rate cannot be negative.", nameof(minLearningRate));

        _baseLearningRate = baseLearningRate;
        _currentLearningRate = baseLearningRate;
        _minLearningRate = minLearningRate;
        _currentStep = 0;
    }

    /// <inheritdoc/>
    public double CurrentLearningRate => _currentLearningRate;

    /// <inheritdoc/>
    public double BaseLearningRate => _baseLearningRate;

    /// <summary>The floor every stepped rate is held at or above.</summary>
    internal double MinLearningRate => _minLearningRate;

    /// <inheritdoc/>
    public int CurrentStep => _currentStep;

    /// <inheritdoc/>
    public virtual double Step()
    {
        _currentStep++;
        _currentLearningRate = Math.Max(_minLearningRate, ComputeLearningRate(_currentStep));
        return _currentLearningRate;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Step-driven schedules ignore the metric, so the default defers to <see cref="Step()"/>.
    /// Metric-driven schedules (reduce-on-plateau, adaptive) override this; overriding
    /// <see cref="Step()"/> alone would leave them unable to react, which is the failure this
    /// overload exists to prevent.
    /// </remarks>
    public virtual double Step(double metric) => Step();

    /// <inheritdoc/>
    public virtual double GetLearningRateAtStep(int step)
    {
        if (step < 0)
            throw new ArgumentException("Step cannot be negative.", nameof(step));
        return Math.Max(_minLearningRate, ComputeLearningRate(step));
    }

    /// <inheritdoc/>
    public virtual void Reset()
    {
        _currentStep = 0;
        _currentLearningRate = _baseLearningRate;
    }

    /// <summary>
    /// Copies this schedule, back at its first step, with another base rate.
    /// </summary>
    /// <returns>The copy, or <c>null</c> when the schedule's rates do not depend on its base rate.</returns>
    internal LearningRateSchedulerBase? WithBaseLearningRate(double baseLearningRate)
    {
        if (baseLearningRate <= 0)
            throw new ArgumentException("Base learning rate must be positive.", nameof(baseLearningRate));

        var copy = (LearningRateSchedulerBase)MemberwiseClone();
        copy._baseLearningRate = baseLearningRate;
        copy.Reset();
        if (baseLearningRate == _baseLearningRate) return copy;

        // A schedule made of others, or one with its own peak rate, would ignore the new base.
        int[] steps = { 1, 2, 10, 100, 1000 };
        return steps.Any(step => copy.GetLearningRateAtStep(step) != GetLearningRateAtStep(step)) ? copy : null;
    }

    /// <summary>
    /// Computes the learning rate for a given step.
    /// </summary>
    /// <param name="step">The step number.</param>
    /// <returns>The computed learning rate.</returns>
    protected abstract double ComputeLearningRate(int step);

    /// <inheritdoc/>
    public virtual Dictionary<string, object> GetState()
    {
        return new Dictionary<string, object>
        {
            ["base_lr"] = _baseLearningRate,
            ["current_lr"] = _currentLearningRate,
            ["current_step"] = _currentStep,
            ["min_lr"] = _minLearningRate
        };
    }

    /// <inheritdoc/>
    public virtual void LoadState(Dictionary<string, object> state)
    {
        if (state.TryGetValue("base_lr", out var baseLr))
            _baseLearningRate = Convert.ToDouble(baseLr);
        if (state.TryGetValue("current_lr", out var currentLr))
            _currentLearningRate = Convert.ToDouble(currentLr);
        if (state.TryGetValue("current_step", out var step))
            _currentStep = Convert.ToInt32(step);
        if (state.TryGetValue("min_lr", out var minLr))
            _minLearningRate = Convert.ToDouble(minLr);
    }
}
