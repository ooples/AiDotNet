using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base of the multi-armed bandits. There is one state, so the state vector is not looked at, and what an agent has
/// learned about the arms stays when an episode ends.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class BanditAgentBase<T> : ClassicalAgentBase<T>
{
    private protected BanditAgentBase(BanditOptions<T> options, double? epsilon = null)
        : base(options ?? throw new ArgumentNullException(nameof(options)), 1, options.NumArms,
            epsilon is double probability ? (probability, probability, 1.0) : null)
    {
    }

    private protected override void CheckState(Vector<T> state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
    }

    /// <summary>Learns the reward of an arm.</summary>
    private protected abstract void Learn(int arm, double reward);

    private protected sealed override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated) => Learn(action, reward);

    /// <summary>One value per arm as a vector of T.</summary>
    private protected static Vector<T> ToVector(double[] values) => new Vector<double>(values).AsTensor().Cast<T>().ToVector();

    /// <summary>The values as T stores them, so that saving them as parameters loses nothing.</summary>
    private protected static double[] Rounded(double[] values)
    {
        var rounded = new double[values.Length];
        StateTable<T>.CopyToDouble(ToVector(values), rounded);
        return rounded;
    }
}

/// <summary>Base of the bandits that estimate an arm's value by the mean of its rewards.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class SampleAverageBanditAgentBase<T> : BanditAgentBase<T>, IActionValueProvider<T>
{
    [ExternalState]
    private readonly StateTable<T> _arms;

    private protected SampleAverageBanditAgentBase(BanditOptions<T> options, double? epsilon = null) : base(options, epsilon)
    {
        // One row, for the only state: the mean reward of every arm, and how often it was pulled.
        _arms = new StateTable<T>(1, null, Actions, Actions);
        _arms.GetOrAdd(new Vector<T>(1));
    }

    /// <summary>The mean reward of every arm.</summary>
    private protected ReadOnlySpan<double> Means => _arms.Values(0);

    /// <summary>How often every arm was pulled.</summary>
    private protected ReadOnlySpan<double> Pulls => _arms.Extras(0);

    /// <inheritdoc/>
    protected override void RegisterComponents() => RegisterParameterComponent("SampleAverageBanditAgentBase.arms", _arms);

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        _arms.Declare(state, "SampleAverageBanditAgentBase.arms");
    }

    private protected override void Learn(int arm, double reward)
    {
        double pulls = ++_arms.Extras(0)[arm], mean = Means[arm];
        _arms.Store(0, arm, mean + (reward - mean) / pulls);
        RecordUpdate(reward - mean);
    }

    private protected override int ChooseAction(Vector<T> state, bool training) => Best(Means, training);

    Vector<T> IActionValueProvider<T>.GetActionValues(Vector<T> state) => ToVector(Means.ToArray());

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        RLTensorOps.AddIndexedMetrics(metrics, Actions, ("q_arm_", ToVector(Means.ToArray())), ("count_arm_", ToVector(Pulls.ToArray())));
        return metrics;
    }
}
