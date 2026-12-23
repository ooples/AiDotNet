using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>Base of the agents that keep one table row per state.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class TabularAgentBase<T> : ClassicalAgentBase<T>
{
    [ExternalState]
    private readonly StateTable<T> _table;

    private protected TabularAgentBase(
        TabularOptions<T> options, int values, int extras, (double Start, double End, double Decay)? epsilon = null)
        : base(options ?? throw new ArgumentNullException(nameof(options)), options.StateSize, options.ActionSize, epsilon)
    {
        Gamma = Fraction(options.DiscountFactor, nameof(options.DiscountFactor));
        DiscountFactor = NumOps.FromDouble(Gamma);
        _table = new StateTable<T>(options.StateSize, options.StateDecimals, values, extras);
    }

    /// <summary>The table: a state's parameters, and what the agent keeps beside them.</summary>
    private protected StateTable<T> Table => _table;

    /// <summary>The discount factor.</summary>
    private protected double Gamma { get; }

    /// <inheritdoc/>
    protected override void RegisterComponents() => RegisterParameterComponent("TabularAgentBase.table", _table);

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        _table.Declare(state, "TabularAgentBase.table");
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["states_visited"] = NumOps.FromDouble(_table.Count);
        return metrics;
    }

    private protected static (double Start, double End, double Decay) Exploration(EpsilonGreedyTabularOptions<T> options)
        => options is null ? throw new ArgumentNullException(nameof(options)) : (options.EpsilonStart, options.EpsilonEnd, options.EpsilonDecay);
}

/// <summary>Base of the agents whose table holds the value of every action in every state. Unknown states are worth zero.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class QTableAgentBase<T> : TabularAgentBase<T>, IActionValueProvider<T>
{
    private protected QTableAgentBase(
        TabularOptions<T> options, (double Start, double End, double Decay)? epsilon,
        double learningRate = 1.0, int valuesPerAction = 1, int extrasPerAction = 0)
        : base(options, valuesPerAction * (options?.ActionSize ?? 0), extrasPerAction * (options?.ActionSize ?? 0), epsilon)
    {
        StepSize = Rate(learningRate, "LearningRate");
        LearningRate = NumOps.FromDouble(StepSize);
    }

    /// <summary>The step size alpha.</summary>
    private protected double StepSize { get; }

    /// <summary>The value of an action, or zero for a state the agent has not seen.</summary>
    internal double QValue(Vector<T> state, int action)
    {
        var values = new double[Actions];
        ReadValues(Table.Find(state), values);
        return values[action];
    }

    /// <summary>The value of every action in a row; zeros for row -1, a state never seen.</summary>
    private protected virtual void ReadValues(int row, Span<double> values)
    {
        if (row < 0) values.Clear();
        else Table.Values(row).Slice(0, values.Length).CopyTo(values);
    }

    private protected override int ChooseAction(Vector<T> state, bool training)
    {
        var values = new double[Actions];
        ReadValues(Table.Find(state), values);
        return Best(values, training);
    }

    Vector<T> IActionValueProvider<T>.GetActionValues(Vector<T> state)
    {
        CheckState(state);
        var values = new double[Actions];
        ReadValues(Table.Find(state), values);
        return new Vector<double>(values).AsTensor().Cast<T>().ToVector();
    }

    /// <summary>The row of the state after a step, or -1 when the episode ended there and it has no value.</summary>
    private protected int NextRow(Vector<T> nextState, bool terminated) => terminated ? -1 : Table.GetOrAdd(nextState);

    /// <summary>The highest action value of a row; zero for row -1.</summary>
    private protected double MaxValue(int row)
    {
        if (row < 0) return 0.0;
        var values = Table.Values(row).Slice(0, Actions);
        double best = values[0];
        foreach (double value in values) best = Math.Max(best, value);
        return best;
    }

    /// <summary>The value the epsilon-greedy policy expects in a row; zero for row -1.</summary>
    private protected double ExpectedValue(int row)
    {
        if (row < 0) return 0.0;
        double sum = 0.0;
        foreach (double value in Table.Values(row).Slice(0, Actions)) sum += value;
        double epsilon = Epsilon;
        return epsilon * sum / Actions + (1.0 - epsilon) * MaxValue(row);
    }

    /// <summary>Moves an action value a step towards <paramref name="target"/>.</summary>
    private protected void MoveTowards(int row, int action, double target) => MoveTowards(row, action, target, StepSize);

    private protected void MoveTowards(int row, int action, double target, double stepSize)
    {
        double current = Table.Values(row)[action], error = target - current;
        Table.Store(row, action, current + stepSize * error);
        RecordUpdate(error);
    }
}
