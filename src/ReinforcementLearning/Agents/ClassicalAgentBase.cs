using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Training;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base of the agents without a neural network: tables, linear functions and bandits. They learn while experience is
/// stored, and <see cref="Train()"/> reports how large their errors were. The least-squares agents solve for their
/// weights in <see cref="Train()"/> and report by how much those changed.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// An episode that ends in the environment (terminated) has no value after its last step. One that a time limit cuts
/// off (truncated) would have gone on, so the value of its last state still counts.
/// </para>
/// <para>
/// The greedy action is the one with the highest value. Equal values are decided at random while training (Sutton &amp;
/// Barto 2018, Section 2.4) and by the lowest index in <see cref="ReinforcementLearningAgentBase{T}.Predict"/>, so that
/// a prediction is repeatable.
/// </para>
/// </remarks>
public abstract partial class ClassicalAgentBase<T> : ReinforcementLearningAgentBase<T>
{
    private const int HistoryLength = 100;

    private readonly int _stateSize, _actionSize;
    private readonly bool _isEpsilonGreedy;

    private double _epsilon, _epsilonEnd, _epsilonDecay;

    // An exploration schedule of the training run: epsilon as a function of the steps taken since it was set.
    private double _scheduleStart;
    private int _scheduleSteps, _scheduleType;
    private long _stepsInSchedule;

    private double _errorSum, _episodeReward;
    private long _errorCount, _updates;

    private protected ClassicalAgentBase(
        RLAgentOptions<T> options, int stateSize, int actionSize, (double Start, double End, double Decay)? epsilon = null)
        : base(options)
    {
        _stateSize = Positive(stateSize, "The state or feature size");
        _actionSize = Positive(actionSize, "The number of actions");
        if (epsilon is not { } exploration) return;
        if (!(exploration.Start >= 0.0 && exploration.Start <= 1.0) || !(exploration.End >= 0.0 && exploration.End <= exploration.Start))
            throw new ArgumentOutOfRangeException(
                nameof(options), $"Epsilon must fall within [0, 1]; got {exploration.Start} to {exploration.End}.");
        if (!(exploration.Decay > 0.0 && exploration.Decay <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), exploration.Decay, "EpsilonDecay must be above 0 and at most 1.");
        _isEpsilonGreedy = true;
        (_epsilon, _epsilonEnd, _epsilonDecay) = exploration;
    }

    /// <summary>The number of actions.</summary>
    private protected int Actions => _actionSize;

    /// <summary>The probability of a random action during training at the moment.</summary>
    internal double Epsilon => _scheduleSteps == 0
        ? _epsilon
        : ExplorationSchedule.Epsilon(
            (ExplorationDecayType)_scheduleType, _scheduleStart, _epsilonEnd, Math.Min(1.0, _stepsInSchedule / (double)_scheduleSteps));

    /// <inheritdoc/>
    public override int FeatureCount => _stateSize;

    /// <inheritdoc/>
    public override int ActionDimension => _actionSize;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new() { FeatureCount = FeatureCount, Complexity = (int)Math.Min(int.MaxValue, ParameterCount) };

    // 2: the tables, traces and models of these agents are saved differently from the string-keyed tables before.
    private protected override int SavedLayoutVersion => 2;

    internal override long? WeightUpdates => _updates;

    /// <inheritdoc/>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        CheckState(state);
        int action = training && _isEpsilonGreedy && Random.NextDouble() < Epsilon
            ? Random.Next(_actionSize)
            : ChooseAction(state, training);
        return RLTensorOps.OneHot<T>(_actionSize, action);
    }

    /// <summary>The agent's own choice in <paramref name="state"/>, before epsilon-greedy exploration.</summary>
    private protected abstract int ChooseAction(Vector<T> state, bool training);

    /// <summary>The index of the highest value; equal ones are decided at random while training.</summary>
    private protected int Best(ReadOnlySpan<double> values, bool training)
    {
        int best = 0, ties = 1;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) (best, ties) = (i, 1);
            else if (training && values[i] == values[best] && Random.Next(++ties) == 0) best = i;
        }

        return best;
    }

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, terminated: done, truncated: false);

    /// <inheritdoc/>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        CheckState(state);
        CheckState(nextState);
        int index = ActionIndex(action);
        double value = NumOps.ToDouble(reward);
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException("The reward must be a finite number.", nameof(reward));

        Learn(state, index, value, nextState, terminated, truncated && !terminated);

        _episodeReward += value;
        if (_scheduleSteps > 0) _stepsInSchedule++;
        if (!terminated && !truncated) return;
        Episodes++;
        Remember(RewardHistory, _episodeReward);
        _episodeReward = 0.0;
        _epsilon = Math.Max(_epsilonEnd, _epsilon * _epsilonDecay);
    }

    /// <summary>Learns from one transition. At most one of the two flags is set.</summary>
    private protected abstract void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated);

    /// <summary>Rejects a state of another length than the agent was set up for.</summary>
    private protected virtual void CheckState(Vector<T> state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (state.Length != _stateSize)
            throw new ArgumentException($"{GetType().Name} is set up for states of {_stateSize} values; got {state.Length}.", nameof(state));
    }

    /// <summary>The action an action vector stands for: the position of its largest value, which must be above zero.</summary>
    private protected virtual int ActionIndex(Vector<T> action)
    {
        if (action is null) throw new ArgumentNullException(nameof(action));
        if (action.Length != _actionSize)
            throw new ArgumentException($"Action length {action.Length} does not match the number of actions, {_actionSize}.", nameof(action));
        int index = RLTensorOps.ArgMax(action);
        if (!NumOps.GreaterThan(action[index], NumOps.Zero))
            throw new ArgumentException("The action vector selects no action: none of its values is above zero.", nameof(action));
        return index;
    }

    /// <summary>Counts one update and the error it corrected.</summary>
    private protected void RecordUpdate(double error)
    {
        _errorSum += Math.Abs(error);
        _errorCount++;
        _updates++;
        TrainingSteps++;
    }

    /// <summary>Work that is done when training is asked for rather than as experience arrives.</summary>
    private protected virtual void Plan()
    {
    }

    /// <inheritdoc/>
    /// <returns>The mean absolute error of the updates made since the last call, or zero if there were none.</returns>
    public override T Train()
    {
        Plan();
        if (_errorCount == 0) return NumOps.Zero;
        double error = _errorSum / _errorCount;
        (_errorSum, _errorCount) = (0.0, 0);
        Remember(LossHistory, error);
        return NumOps.FromDouble(error);
    }

    private void Remember(List<T> history, double value)
    {
        if (history.Count == HistoryLength) history.RemoveAt(0);
        history.Add(NumOps.FromDouble(value));
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        _episodeReward = 0.0;
    }

    /// <inheritdoc/>
    internal override void ApplyTrainingOptions(RLTrainingOptions<T> options)
    {
        RejectAgentTrainingOptions(options, GetType().Name, exploration: _isEpsilonGreedy, trainFrequency: AcceptsTrainFrequency);
        if (options.TrainFrequency is int frequency) ApplyTrainFrequency(Positive(frequency, nameof(options.TrainFrequency)));
        if (options.ExplorationSchedule is not { } schedule) return;
        double start = NumOps.ToDouble(schedule.InitialEpsilon), end = NumOps.ToDouble(schedule.FinalEpsilon);
        ExplorationSchedule.Validate(schedule.DecayType, start, end, schedule.DecaySteps);
        (_scheduleStart, _epsilonEnd, _scheduleSteps, _scheduleType, _stepsInSchedule) =
            (start, end, schedule.DecaySteps, (int)schedule.DecayType, 0);
    }

    /// <summary>Whether the agent plans at intervals, so that the training run can set the interval.</summary>
    private protected virtual bool AcceptsTrainFrequency => false;

    private protected virtual void ApplyTrainFrequency(int steps)
    {
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        if (_isEpsilonGreedy) metrics["epsilon"] = NumOps.FromDouble(Epsilon);
        return metrics;
    }

    /// <summary>Predicts the action for a state.</summary>
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));

    /// <summary>Runs <see cref="Train()"/>.</summary>
    public Task TrainAsync()
    {
        Train();
        return Task.CompletedTask;
    }

    private protected static int Positive(int value, string name)
        => value > 0 ? value : throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");

    private protected static double Fraction(double value, string name)
        => value >= 0.0 && value <= 1.0 ? value : throw new ArgumentOutOfRangeException(name, value, $"{name} must fall within [0, 1].");

    private protected static double Rate(double value, string name)
        => value > 0.0 && value <= 1.0 ? value : throw new ArgumentOutOfRangeException(name, value, $"{name} must be above 0 and at most 1.");
}
