namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>Collected steps laid out for training, with what the networks said when the steps were taken.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class PolicyRollout<T>
{
    internal PolicyRollout(
        Tensor<T> states, Tensor<T> actions, Vector<T> advantages, Vector<T> returns, Vector<T> logProbabilities, Vector<T> values,
        int episodes)
    {
        Count = advantages.Length;
        States = states;
        Actions = actions;
        Advantages = advantages;
        Returns = returns;
        LogProbabilities = logProbabilities;
        Values = values;
        Episodes = episodes;
        StateRows = RLTensorOps.Rows(states, Count);
        ActionRows = RLTensorOps.Rows(actions, Count);
    }

    internal int Count { get; }

    /// <summary>The number of episodes the steps belong to, whole or in part.</summary>
    internal int Episodes { get; }

    /// <summary>One state per row.</summary>
    internal Tensor<T> States { get; }

    /// <summary>One action per row; one-hot for discrete actions.</summary>
    internal Tensor<T> Actions { get; }

    internal IReadOnlyList<Vector<T>> StateRows { get; }

    internal IReadOnlyList<Vector<T>> ActionRows { get; }

    /// <summary>The advantage of every action, not normalized.</summary>
    internal Vector<T> Advantages { get; }

    /// <summary>The value targets: advantage plus predicted value.</summary>
    internal Vector<T> Returns { get; }

    internal Vector<T> LogProbabilities { get; }

    internal Vector<T> Values { get; }
}
