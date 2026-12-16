using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;

/// <summary>
/// The maximum-likelihood (count-based) tabular model that the dynamic-programming agents plan with.
/// </summary>
/// <remarks>
/// <para>
/// Every observed transition (s, a, r, s', done) is tallied under (s, a, s', done). The model then gives
/// p(s', done | s, a) = n(s, a, s', done) / n(s, a) and the mean reward of each outcome, so the one-step
/// look-ahead of Sutton &amp; Barto (2018, Eq. 4.6) on the empirical MDP is
/// </para>
/// <para>
/// Q(s, a) = (1 / n(s, a)) * [ sum of observed rewards + gamma * sum over outcomes of n(s, a, s', done) * (done ? 0 : V(s')) ].
/// </para>
/// <para>
/// Probabilities always sum to one, so the Bellman operator stays a gamma-contraction on stochastic MDPs, and a
/// terminal transition never bootstraps, even when its observation equals a non-terminal state.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class EmpiricalTransitionModel<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private sealed class Outcome
    {
        public T Count = NumOps.Zero;
    }

    private sealed class ActionStats
    {
        public T Count = NumOps.Zero;
        public T RewardSum = NumOps.Zero;
        public readonly Dictionary<(string NextState, bool Done), Outcome> Outcomes = new();
    }

    private readonly Dictionary<string, Dictionary<int, ActionStats>> _stats = new();

    /// <summary>Number of distinct states with at least one stored transition.</summary>
    public int StateCount => _stats.Count;

    /// <summary>Tallies one observed transition.</summary>
    public void Add(string stateKey, int action, T reward, string nextStateKey, bool done)
    {
        if (!_stats.TryGetValue(stateKey, out var perAction))
        {
            perAction = new Dictionary<int, ActionStats>();
            _stats[stateKey] = perAction;
        }

        if (!perAction.TryGetValue(action, out var stats))
        {
            stats = new ActionStats();
            perAction[action] = stats;
        }

        var key = (nextStateKey, done);
        if (!stats.Outcomes.TryGetValue(key, out var outcome))
        {
            outcome = new Outcome();
            stats.Outcomes[key] = outcome;
        }

        outcome.Count = NumOps.Add(outcome.Count, NumOps.One);
        stats.Count = NumOps.Add(stats.Count, NumOps.One);
        stats.RewardSum = NumOps.Add(stats.RewardSum, reward);
    }

    /// <summary>
    /// The expected one-step return E[r + gamma * (1 - done) * V(s')] of (s, a) under the empirical model,
    /// or zero when (s, a) was never observed. States without a value count as zero.
    /// </summary>
    public T ActionValue(string stateKey, int action, IReadOnlyDictionary<string, T> values, T gamma)
    {
        if (!_stats.TryGetValue(stateKey, out var perAction) || !perAction.TryGetValue(action, out var stats)
            || stats.Outcomes.Count == 0)
        {
            return NumOps.Zero;
        }

        var zero = NumOps.Zero;
        var outcomes = stats.Outcomes.ToList();
        var counts = Vector<T>.FromEnumerable(outcomes.Select(o => o.Value.Count));
        var nextValues = Vector<T>.FromEnumerable(outcomes.Select(
            o => !o.Key.Done && values.TryGetValue(o.Key.NextState, out var v) ? v : zero));

        var engine = AiDotNetEngine.Current;
        T bootstrap = engine.DotProduct(counts, nextValues);
        T total = NumOps.Add(stats.RewardSum, NumOps.Multiply(gamma, bootstrap));
        return NumOps.Divide(total, stats.Count);
    }
}
