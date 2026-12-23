using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.Planning;

/// <summary>
/// Prioritized Sweeping agent that focuses planning on high-priority state-actions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Prioritized Sweeping is like Dyna-Q but smarter about which
/// simulated updates to do. Instead of replaying random past experiences, it prioritizes
/// updates where the biggest changes happened. Think of it like studying: focus on the
/// topics where you got the most wrong. A priority queue tracks which state-actions need
/// the most urgent updates, making planning much more efficient.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Prioritized Sweeping agent for efficient planning
/// var options = new PrioritizedSweepingOptions&lt;double&gt; { PlanningSteps = 10, StateSize = 4, ActionSize = 2 };
/// var agent = new PrioritizedSweepingAgent&lt;double&gt;(options);
///
/// // Select an action and update priorities based on TD error
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Prioritized Sweeping: Reinforcement Learning with Less Data and Less Time",
    "https://doi.org/10.1023/A:1022635613229",
    Year = 1993,
    Authors = "Moore, A. W. & Atkeson, C. G.")]
public partial class PrioritizedSweepingAgent<T> : PlanningAgentBase<T>
{
    private const int PriorityColumn = ModelColumns;

    private readonly double _threshold;

    // Both are rebuilt from the table when an agent is loaded.
    [ExternalState]
    private readonly SortedSet<(double Priority, int Pair)> _queue =
        new(Comparer<(double Priority, int Pair)>.Create((x, y) =>
            x.Priority != y.Priority ? y.Priority.CompareTo(x.Priority) : x.Pair.CompareTo(y.Pair)));
    [ExternalState]
    private readonly Dictionary<int, HashSet<int>> _predecessors = new();

    /// <summary>Creates an agent with default options.</summary>
    public PrioritizedSweepingAgent() : this(new PrioritizedSweepingOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public PrioritizedSweepingAgent(PrioritizedSweepingOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).PlanningSteps, extrasPerAction: 1)
        => _threshold = options.PriorityThreshold >= 0.0
            ? options.PriorityThreshold
            : throw new ArgumentOutOfRangeException(nameof(options), options.PriorityThreshold, "PriorityThreshold cannot be negative.");

    // Sutton & Barto (2018), Section 8.4: the pair whose value would change most is updated first, and then the pairs that
    // lead to its state are looked at again. A pair is queued once, with the highest priority it was given.
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state), next = NextRow(nextState, terminated), pair = row * Actions + action;
        if (IsTried(row, action) && Successor(row, action) != next && _predecessors.TryGetValue(Successor(row, action), out var former))
            former.Remove(pair);
        SetOutcome(row, action, reward, next);
        AddPredecessor(next, pair);
        Enqueue(pair);

        for (int step = 0; step < PlanningSteps && _queue.Count > 0; step++)
        {
            var first = _queue.Min;
            _queue.Remove(first);
            int updated = first.Pair / Actions, choice = first.Pair % Actions;
            Column(updated, PriorityColumn)[choice] = 0.0;
            MoveTowards(updated, choice, ModelValue(updated, choice));
            if (!_predecessors.TryGetValue(updated, out var leadingHere)) continue;
            foreach (int predecessor in leadingHere) Enqueue(predecessor);
        }
    }

    private void AddPredecessor(int next, int pair)
    {
        if (next < 0) return;
        if (!_predecessors.TryGetValue(next, out var pairs)) _predecessors[next] = pairs = new HashSet<int>();
        pairs.Add(pair);
    }

    private void Enqueue(int pair)
    {
        int row = pair / Actions, action = pair % Actions;
        double priority = Math.Abs(ModelValue(row, action) - Table.Values(row)[action]);
        ref double queued = ref Column(row, PriorityColumn)[action];
        if (!(priority > _threshold) || priority <= queued) return;
        if (queued > 0.0) _queue.Remove((queued, pair));
        queued = priority;
        _queue.Add((priority, pair));
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareAfterRestore("PrioritizedSweepingAgent.queue", RebuildQueue);
    }

    private void RebuildQueue()
    {
        _queue.Clear();
        _predecessors.Clear();
        for (int pair = 0; pair < Table.Count * Actions; pair++)
        {
            int row = pair / Actions, action = pair % Actions;
            if (!IsTried(row, action)) continue;
            AddPredecessor(Successor(row, action), pair);
            double priority = Column(row, PriorityColumn)[action];
            if (priority > 0.0) _queue.Add((priority, pair));
        }
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["queue_size"] = NumOps.FromDouble(_queue.Count);
        return metrics;
    }
}
