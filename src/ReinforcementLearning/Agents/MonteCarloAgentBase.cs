using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>Base of the tabular agents that learn from the returns of whole episodes.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// An episode is learned from when its last step is stored. <see cref="ResetEpisode"/> drops an unfinished one.
/// </remarks>
public abstract partial class MonteCarloAgentBase<T> : QTableAgentBase<T>
{
    private readonly bool _bootstraps;
    private List<int> _rows = new();
    private List<int> _actions = new();
    private List<double> _rewards = new();
    private int _discarded;

    private protected MonteCarloAgentBase(
        TabularOptions<T> options, (double Start, double End, double Decay)? epsilon, TruncatedEpisodeHandling truncated)
        : base(options, epsilon, extrasPerAction: 1)
        => _bootstraps = truncated == TruncatedEpisodeHandling.Bootstrap;

    /// <summary>The length of the episode so far.</summary>
    private protected int EpisodeLength => _rows.Count;

    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        _rows.Add(row);
        _actions.Add(action);
        _rewards.Add(reward);
        OnStep(row, action);
        if (!terminated && !truncated) return;

        if (terminated || _bootstraps) LearnEpisode(_rows, _actions, _rewards, terminated ? 0.0 : ValueAfterCut(Table.Find(nextState)));
        else _discarded++;
        Clear();
    }

    /// <summary>The value that stands in for the rewards after a time limit.</summary>
    private protected virtual double ValueAfterCut(int row) => ExpectedValue(row);

    /// <summary>Called for every step, before anything is learned from the episode.</summary>
    private protected virtual void OnStep(int row, int action)
    {
    }

    /// <summary>Learns from a finished episode.</summary>
    private protected abstract void LearnEpisode(List<int> rows, List<int> actions, List<double> rewards, double valueAfter);

    /// <summary>Averages the returns, over the first visit of a pair in the episode or over every visit.</summary>
    private protected void AverageReturns(
        List<int> rows, List<int> actions, List<double> rewards, double valueAfter, bool firstVisitOnly)
    {
        var first = new Dictionary<(int Row, int Action), int>();
        for (int t = rows.Count - 1; firstVisitOnly && t >= 0; t--) first[(rows[t], actions[t])] = t;

        double value = valueAfter;
        for (int t = rows.Count - 1; t >= 0; t--)
        {
            value = rewards[t] + Gamma * value;
            if (firstVisitOnly && first[(rows[t], actions[t])] != t) continue;
            double visits = ++Table.Extras(rows[t])[actions[t]];
            MoveTowards(rows[t], actions[t], value, 1.0 / visits);
        }
    }

    private protected virtual void Clear()
    {
        _rows.Clear();
        _actions.Clear();
        _rewards.Clear();
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        Clear();
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["discarded_episodes"] = NumOps.FromDouble(_discarded);
        return metrics;
    }
}
