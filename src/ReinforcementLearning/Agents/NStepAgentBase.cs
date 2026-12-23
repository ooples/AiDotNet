using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base of the tabular agents that learn from the rewards of the next n steps and the value of the state after them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// When an episode ends or is cut off, every step still waiting is updated with the rewards there are, oldest first.
/// </remarks>
public abstract partial class NStepAgentBase<T> : QTableAgentBase<T>
{
    private readonly int _n;
    private List<int> _rows = new();
    private List<int> _actions = new();
    private List<double> _rewards = new();
    private int _nextRow = -1; // the state after the last waiting step

    private protected NStepAgentBase(TabularControlOptions<T> options, int steps)
        : base(options, Exploration(options), options.LearningRate)
        => _n = Positive(steps, "NSteps");

    /// <summary>
    /// Whether the value after n steps is that of the action taken there, which the next transition brings, rather than
    /// that of the best action, which is known at once.
    /// </summary>
    private protected abstract bool UsesActionTaken { get; }

    /// <summary>The value of the state after the last step when the action taken there is unknown.</summary>
    private double NextValue => UsesActionTaken ? ExpectedValue(_nextRow) : MaxValue(_nextRow);

    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        if (_rows.Count > 0 && row != _nextRow) UpdateAll(); // these steps belong to another episode
        if (UsesActionTaken && _rows.Count == _n) UpdateOldest(Table.Values(row)[action]);

        _rows.Add(row);
        _actions.Add(action);
        _rewards.Add(reward);
        _nextRow = NextRow(nextState, terminated);

        if (terminated || truncated) UpdateAll();
        else if (!UsesActionTaken && _rows.Count == _n) UpdateOldest(NextValue);
    }

    private void UpdateAll()
    {
        while (_rows.Count > 0) UpdateOldest(NextValue);
        _nextRow = -1;
    }

    private void UpdateOldest(double nextValue)
    {
        double target = nextValue;
        for (int i = _rewards.Count - 1; i >= 0; i--) target = _rewards[i] + Gamma * target;
        MoveTowards(_rows[0], _actions[0], target);
        _rows.RemoveAt(0);
        _actions.RemoveAt(0);
        _rewards.RemoveAt(0);
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        UpdateAll();
    }
}
