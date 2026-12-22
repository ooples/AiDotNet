using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Interfaces;
using Newtonsoft.Json;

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
/// <para>
/// Counts are integers and reward sums are accumulated in double, independent of T: a low-precision T (Half) stops
/// counting at 2048 and loses small rewards added to a large sum. The tallies are saved with the agent through
/// <see cref="Transitions"/>, a list of plain records, so a restored agent plans on the same empirical model.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class EmpiricalTransitionModel<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private sealed class ActionStats
    {
        public long Count;
        public double RewardSum;
        public readonly Dictionary<(string NextState, bool Done), long> Outcomes = new();
    }

    private readonly Dictionary<string, Dictionary<int, ActionStats>> _stats = new();

    /// <summary>Number of distinct states with at least one stored transition.</summary>
    [JsonIgnore]
    public int StateCount => _stats.Count;

    /// <summary>One successor outcome of a state-action pair and how often it was observed.</summary>
    public sealed class OutcomeRecord
    {
        public string NextState { get; set; } = string.Empty;
        public bool Done { get; set; }
        public long Count { get; set; }
    }

    /// <summary>The tallies of one state-action pair: visits, reward sum and successor outcomes.</summary>
    public sealed class ActionRecord
    {
        public string State { get; set; } = string.Empty;
        public int Action { get; set; }
        public long Count { get; set; }
        public double RewardSum { get; set; }
        public List<OutcomeRecord> Outcomes { get; set; } = new();
    }

    /// <summary>
    /// The model as plain records, for saving with the agent; setting it replaces every tally.
    /// </summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public List<ActionRecord> Transitions
    {
        get => _stats.SelectMany(state => state.Value.Select(action => new ActionRecord
            {
                State = state.Key,
                Action = action.Key,
                Count = action.Value.Count,
                RewardSum = action.Value.RewardSum,
                Outcomes = action.Value.Outcomes
                    .Select(o => new OutcomeRecord { NextState = o.Key.NextState, Done = o.Key.Done, Count = o.Value })
                    .ToList()
            }))
            .ToList();
        set
        {
            _stats.Clear();
            if (value is null) return;
            foreach (var record in value)
            {
                if (record is null || record.State is null || record.Outcomes is null)
                    throw new InvalidOperationException("A saved transition record is incomplete.");
                long outcomeTotal = 0;
                var stats = new ActionStats { Count = record.Count, RewardSum = record.RewardSum };
                foreach (var outcome in record.Outcomes)
                {
                    if (outcome is null || outcome.NextState is null || outcome.Count <= 0)
                        throw new InvalidOperationException("A saved transition outcome is incomplete.");
                    stats.Outcomes[(outcome.NextState, outcome.Done)] = outcome.Count;
                    outcomeTotal += outcome.Count;
                }

                if (record.Count <= 0 || outcomeTotal != record.Count)
                    throw new InvalidOperationException(
                        $"Saved transition counts for state '{record.State}', action {record.Action} do not add up.");

                if (!_stats.TryGetValue(record.State, out var perAction))
                {
                    perAction = new Dictionary<int, ActionStats>();
                    _stats[record.State] = perAction;
                }

                perAction[record.Action] = stats;
            }
        }
    }

    /// <summary>
    /// Adds every state with a stored transition to the planner's tables (value 0 and, when a policy is given,
    /// action 0, the planners' initial policy), so a sweep plans over the whole empirical MDP rather than only the
    /// states an action was selected in. States already present keep their values.
    /// </summary>
    public void SeedPlanningStates(IDictionary<string, T> values, IDictionary<string, int>? policy = null)
    {
        foreach (var state in _stats.Keys)
        {
            if (!values.ContainsKey(state)) values[state] = NumOps.Zero;
            if (policy is not null && !policy.ContainsKey(state)) policy[state] = 0;
        }
    }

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
        stats.Outcomes[key] = stats.Outcomes.TryGetValue(key, out long count) ? count + 1 : 1;
        stats.Count++;
        stats.RewardSum += NumOps.ToDouble(reward);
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

        double bootstrap = stats.Outcomes.Sum(o =>
            !o.Key.Done && values.TryGetValue(o.Key.NextState, out var v) ? Weighted(o.Value, v) : 0.0);
        double total = stats.RewardSum + NumOps.ToDouble(gamma) * bootstrap;
        return NumOps.FromDouble(total / stats.Count);
    }

    /// <summary>count * value, in double.</summary>
    private static double Weighted(long count, T value) => count * NumOps.ToDouble(value);
}
