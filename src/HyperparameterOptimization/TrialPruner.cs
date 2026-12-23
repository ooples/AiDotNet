using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;

namespace AiDotNet.HyperparameterOptimization;

/// <summary>
/// Provides trial pruning functionality for hyperparameter optimization.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> Trial pruning allows early termination of unpromising trials:
/// - During training, periodically report intermediate results
/// - Pruner compares against historical data from other trials
/// - If the current trial is clearly worse, it gets pruned (stopped early)
/// - This saves computational resources for more promising trials
///
/// Key concepts:
/// - Intermediate Value: A performance metric reported during training
/// - Step: The training progress when the value was reported
/// - Pruning: Terminating a trial that's unlikely to improve
///
/// Set it as <c>HyperparameterSearchOptions.Pruner</c> for grid, random and Bayesian search. ASHA and Hyperband stop weak
/// trials by themselves.
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
public class TrialPruner<T> : ITrialPruner<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly PruningStrategy _strategy;
    private readonly double _percentile;
    private readonly int _warmupSteps;
    private readonly int _checkInterval;
    private readonly double? _threshold;

    // Track intermediate values from all trials
    private readonly Dictionary<string, List<(int step, double value)>> _trialHistory;
    private readonly object _lock = new();

    /// <summary>
    /// Initializes a new instance of the TrialPruner class.
    /// </summary>
    /// <param name="maximize">Whether higher values are better (true) or lower (false).</param>
    /// <param name="strategy">Pruning strategy to use.</param>
    /// <param name="percentile">
    /// The share of trials to keep with <see cref="PruningStrategy.PercentilePruning"/>, above 0 and up to 100.
    /// </param>
    /// <param name="warmupSteps">The first step at which a trial can be pruned.</param>
    /// <param name="checkInterval">Steps between pruning checks.</param>
    /// <param name="threshold">
    /// The value a trial must reach with <see cref="PruningStrategy.ThresholdPruning"/>, which needs one. No other strategy
    /// takes it.
    /// </param>
    public TrialPruner(
        bool maximize = true,
        PruningStrategy strategy = PruningStrategy.MedianPruning,
        double percentile = 50.0,
        int warmupSteps = 3,
        int checkInterval = 1,
        double? threshold = null)
    {
        if (percentile <= 0 || percentile > 100)
            throw new ArgumentException("Percentile must be in (0, 100].", nameof(percentile));
        if (warmupSteps < 0)
            throw new ArgumentException("warmupSteps must be non-negative.", nameof(warmupSteps));
        if (checkInterval < 1)
            throw new ArgumentException("checkInterval must be at least 1.", nameof(checkInterval));
        if (strategy == PruningStrategy.ThresholdPruning && (threshold is not { } limit || double.IsNaN(limit)))
            throw new ArgumentException($"{nameof(PruningStrategy.ThresholdPruning)} needs a threshold.", nameof(threshold));
        if (strategy != PruningStrategy.ThresholdPruning && threshold is not null)
            throw new ArgumentException($"{strategy} does not use a threshold.", nameof(threshold));

        _numOps = MathHelper.GetNumericOperations<T>();
        Maximize = maximize;
        _threshold = threshold;
        _strategy = strategy;
        _percentile = percentile;
        _warmupSteps = warmupSteps;
        _checkInterval = checkInterval;
        _trialHistory = new Dictionary<string, List<(int, double)>>();
    }

    /// <summary>
    /// Gets whether higher values are better.
    /// </summary>
    public bool Maximize { get; }

    /// <summary>
    /// Reports an intermediate value and checks if the trial should be pruned.
    /// </summary>
    /// <param name="trial">The trial being evaluated.</param>
    /// <param name="step">The current training step.</param>
    /// <param name="value">The intermediate value to report.</param>
    /// <returns>True if the trial should be pruned, false to continue.</returns>
    public bool ReportAndCheckPrune(HyperparameterTrial<T> trial, int step, T value)
    {
        if (trial == null)
            throw new ArgumentNullException(nameof(trial));

        double doubleValue = _numOps.ToDouble(value);
        return ReportAndCheckPrune(trial.TrialId, step, doubleValue);
    }

    /// <summary>
    /// Reports an intermediate value and checks if the trial should be pruned.
    /// </summary>
    /// <param name="trialId">The trial ID.</param>
    /// <param name="step">The current training step.</param>
    /// <param name="value">The intermediate value to report.</param>
    /// <returns>True if the trial should be pruned, false to continue.</returns>
    public bool ReportAndCheckPrune(string trialId, int step, double value)
    {
        if (trialId == null)
            throw new ArgumentNullException(nameof(trialId));

        lock (_lock)
        {
            // Record the intermediate value
            if (!_trialHistory.ContainsKey(trialId))
            {
                _trialHistory[trialId] = new List<(int, double)>();
            }
            _trialHistory[trialId].Add((step, value));

            // Check if we should prune
            if (step < _warmupSteps)
                return false;

            if (step % _checkInterval != 0)
                return false;

            return ShouldPrune(trialId, step, value);
        }
    }

    /// <summary>
    /// Determines if a trial should be pruned based on its intermediate value.
    /// </summary>
    private bool ShouldPrune(string trialId, int step, double value)
    {
        // Nothing good comes after a value that isn't a number.
        if (double.IsNaN(value)) return true;

        return _strategy switch
        {
            PruningStrategy.MedianPruning => MedianPruningCheck(trialId, step, value),
            PruningStrategy.PercentilePruning => PercentilePruningCheck(trialId, step, value),
            PruningStrategy.SuccessiveHalving => SuccessiveHalvingCheck(trialId, step, value),
            PruningStrategy.ThresholdPruning => _threshold is { } threshold && CheckThreshold(value, threshold),
            _ => throw new NotSupportedException($"Unknown pruning strategy {_strategy}.")
        };
    }

    /// <summary>
    /// Median pruning: prune if worse than the median of the other trials at this step.
    /// </summary>
    private bool MedianPruningCheck(string trialId, int step, double value)
    {
        var valuesAtStep = GetValuesAtStep(trialId, step);

        if (valuesAtStep.Count < 2)
            return false; // Not enough data

        double median = GetPercentile(valuesAtStep, 50);

        return Maximize ? value < median : value > median;
    }

    /// <summary>
    /// Percentile pruning: prune unless among the best trials, whose share is the percentile.
    /// </summary>
    private bool PercentilePruningCheck(string trialId, int step, double value)
    {
        var valuesAtStep = GetValuesAtStep(trialId, step);

        if (valuesAtStep.Count < 2)
            return false;

        double threshold = GetPercentile(valuesAtStep, Maximize ? 100 - _percentile : _percentile);

        return Maximize ? value < threshold : value > threshold;
    }

    /// <summary>
    /// Successive halving check: compare with top half of trials.
    /// </summary>
    private bool SuccessiveHalvingCheck(string trialId, int step, double value)
    {
        var valuesAtStep = GetValuesAtStep(trialId, step);

        if (valuesAtStep.Count < 4)
            return false;

        // Get top half threshold
        var sorted = Maximize
            ? valuesAtStep.OrderByDescending(v => v).ToList()
            : valuesAtStep.OrderBy(v => v).ToList();

        int topHalfCount = valuesAtStep.Count / 2;
        double threshold = sorted[topHalfCount];

        return Maximize ? value < threshold : value > threshold;
    }

    /// <summary>
    /// Gets the values other trials had at a step: the latest one reported by then. A trial that ended before the step does
    /// not count, because a value from less training doesn't compare.
    /// </summary>
    private List<double> GetValuesAtStep(string excludeTrialId, int step)
    {
        var values = new List<double>();

        foreach (var kvp in _trialHistory)
        {
            if (kvp.Key == excludeTrialId || kvp.Value.All(h => h.step < step))
                continue;

            // Find value at or near this step
            var matchingValues = kvp.Value
                .Where(h => h.step <= step)
                .OrderByDescending(h => h.step)
                .ToList();

            // Check if we found any matching values (handles step 0 with value 0.0 correctly)
            if (matchingValues.Count > 0 && !double.IsNaN(matchingValues[0].value))
            {
                values.Add(matchingValues[0].value);
            }
        }

        return values;
    }

    /// <summary>
    /// Gets the percentile value from a list.
    /// </summary>
    private static double GetPercentile(List<double> values, double percentile)
    {
        if (values.Count == 0)
            return 0;

        var sorted = values.OrderBy(v => v).ToList();
        double index = (percentile / 100.0) * (sorted.Count - 1);

        int lower = (int)Math.Floor(index);
        int upper = (int)Math.Ceiling(index);

        if (lower == upper)
            return sorted[lower];

        double fraction = index - lower;
        return sorted[lower] * (1 - fraction) + sorted[upper] * fraction;
    }

    /// <summary>
    /// Checks if a trial should be pruned based on a threshold.
    /// </summary>
    /// <param name="value">The current value.</param>
    /// <param name="threshold">The threshold to compare against.</param>
    /// <returns>True if the trial should be pruned.</returns>
    public bool CheckThreshold(double value, double threshold)
    {
        return Maximize ? value < threshold : value > threshold;
    }

    /// <summary>
    /// Resets the pruner state.
    /// </summary>
    public void Reset()
    {
        lock (_lock)
        {
            _trialHistory.Clear();
        }
    }

    /// <summary>
    /// Gets statistics about pruning decisions.
    /// </summary>
    public TrialPrunerStatistics GetStatistics()
    {
        lock (_lock)
        {
            int totalTrials = _trialHistory.Count;
            var stepCounts = _trialHistory.Values.Select(v => v.Count).ToList();

            return new TrialPrunerStatistics(
                totalTrials,
                stepCounts.Count > 0 ? stepCounts.Average() : 0,
                stepCounts.Count > 0 ? stepCounts.Max() : 0
            );
        }
    }
}

/// <summary>
/// Strategy for pruning trials.
/// </summary>
public enum PruningStrategy
{
    /// <summary>
    /// Prune trials that are worse than the median of the others at a step.
    /// </summary>
    MedianPruning,

    /// <summary>
    /// Keep the best trials at each step. The percentile is the share to keep.
    /// </summary>
    PercentilePruning,

    /// <summary>
    /// Successive halving: keep only the top half at each step.
    /// </summary>
    SuccessiveHalving,

    /// <summary>
    /// Prune trials that are worse than a fixed threshold.
    /// </summary>
    ThresholdPruning
}

/// <summary>
/// Statistics about trial pruning.
/// </summary>
public class TrialPrunerStatistics
{
    /// <summary>
    /// Total number of trials tracked.
    /// </summary>
    public int TotalTrials { get; }

    /// <summary>
    /// Average number of steps per trial.
    /// </summary>
    public double AverageSteps { get; }

    /// <summary>
    /// Maximum steps in any trial.
    /// </summary>
    public int MaxSteps { get; }

    /// <summary>
    /// Initializes a new TrialPrunerStatistics.
    /// </summary>
    public TrialPrunerStatistics(int totalTrials, double averageSteps, int maxSteps)
    {
        TotalTrials = totalTrials;
        AverageSteps = averageSteps;
        MaxSteps = maxSteps;
    }

    /// <inheritdoc />
    public override string ToString()
    {
        return $"Trials: {TotalTrials}, Avg steps: {AverageSteps:F1}, Max steps: {MaxSteps}";
    }
}
