using AiDotNet.Attributes;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;
using AiDotNet.ReinforcementLearning.Training;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base of the agents that learn the environment's probabilities and rewards from experience and compute the values of
/// the states from them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Only actions that have been tried in a state are compared there: nothing is known about the others. While training,
/// the epsilon-greedy policy tries them.
/// </para>
/// <para>
/// A training run plans after every episode; <c>RLTrainingOptions.TrainFrequency</c> sets a number of steps instead.
/// </para>
/// </remarks>
public abstract partial class DynamicProgrammingAgentBase<T> : TabularAgentBase<T>
{
    [ExternalState]
    private readonly EmpiricalTransitionModel _model;
    private bool _isPlanned;
    private bool _converged;
    private int _trainFrequency;

    private protected DynamicProgrammingAgentBase(EpsilonGreedyTabularOptions<T> options, double theta)
        : base(options, values: 1, extras: 1, Exploration(options))
    {
        Theta = theta > 0.0 ? theta : throw new ArgumentOutOfRangeException(nameof(theta), theta, "Theta must be positive.");
        _model = new EmpiricalTransitionModel(options.ActionSize);
    }

    /// <summary>Values that change by less than this count as settled.</summary>
    private protected double Theta { get; }

    internal override LearningSchedule Learning
        => _trainFrequency > 0 ? new LearningSchedule(LearningUnit.Rollout, _trainFrequency) : LearningSchedule.EveryEpisode;

    private protected override bool AcceptsTrainFrequency => true;

    private protected override void ApplyTrainFrequency(int steps) => _trainFrequency = steps;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareDoubleVector(
            "DynamicProgrammingAgentBase.model",
            () => _model.PairCount == 0 ? null : new Vector<double>(_model.Save()), saved => _model.Load(saved?.ToArray() ?? []));
    }

    /// <summary>The value of a state; zero if it has not been seen.</summary>
    internal double StateValue(Vector<T> state) => Table.Find(state) is >= 0 and int row ? Table.Values(row)[0] : 0.0;

    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        _model.Add(row, action, reward, terminated ? -1 : Table.GetOrAdd(nextState));
        _isPlanned = false;
    }

    private protected override void Plan()
    {
        if (_isPlanned) return;
        _converged = Solve();
        _isPlanned = _converged;
    }

    /// <summary>Computes the values from the model. False if a limit was reached before they settled.</summary>
    private protected abstract bool Solve();

    /// <summary>The value the model gives an action, or null if it has not been tried in the state.</summary>
    private protected double? ModelValue(int row, int action)
        => _model.IsTried(row, action) ? _model.Value(row, action, Table, Gamma) : null;

    /// <summary>The best action that has been tried in a state and its value, or action -1 if there is none.</summary>
    private protected (int Action, double Value) BestTried(int row, bool training = false)
    {
        int best = -1, ties = 1;
        double value = double.NegativeInfinity;
        for (int action = 0; action < Actions; action++)
        {
            if (ModelValue(row, action) is not double candidate) continue;
            if (best < 0 || candidate > value) (best, value, ties) = (action, candidate, 1);
            else if (training && candidate == value && Random.Next(++ties) == 0) best = action;
        }

        return (best, value);
    }

    /// <summary>
    /// Sets the value of every state to <paramref name="target"/> of its row, in place, and returns the largest change. A
    /// value that is not a number counts as an infinite change, so that it never passes for settled.
    /// </summary>
    private protected double Sweep(Func<int, double?> target, bool record)
    {
        double largest = 0.0;
        for (int row = 0; row < Table.Count; row++)
        {
            if (target(row) is not double value) continue;
            double change = Math.Abs(value - Table.Values(row)[0]);
            Table.Store(row, 0, value);
            if (record) RecordUpdate(change);
            largest = double.IsNaN(change) ? double.PositiveInfinity : Math.Max(largest, change);
        }

        return largest;
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["model_transitions"] = NumOps.FromDouble(_model.PairCount);
        metrics["converged"] = _converged ? NumOps.One : NumOps.Zero;
        return metrics;
    }
}
