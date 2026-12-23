using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>A batch drawn from a replay buffer, laid out for the networks.</summary>
internal sealed class ReplaySample<T>
{
    internal ReplaySample(
        IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, Vector<T>? weights, int stateSize, int actionSize, T gamma)
    {
        Entries = entries;
        Weights = weights;
        foreach (var entry in entries)
            if (entry.State.Length != stateSize || entry.NextState.Length != stateSize || entry.Action.Length != actionSize)
                throw new InvalidOperationException(
                    $"A stored experience has a state of {entry.State.Length}, a next state of {entry.NextState.Length} and an " +
                    $"action of {entry.Action.Length} values; {stateSize}, {stateSize} and {actionSize} were expected.");

        States = RLTensorOps.Batch(entries.Select(entry => entry.State), stateSize);
        Actions = RLTensorOps.Batch(entries.Select(entry => entry.Action), actionSize);
        NextStates = RLTensorOps.Batch(entries.Select(entry => entry.NextState), stateSize);
        Rewards = Vector<T>.FromEnumerable(entries.Select(entry => entry.Reward));
        var powers = RLTensorOps.DiscountPowers(gamma, entries.Max(entry => entry.Steps) + 1).ToArray();
        T zero = MathHelper.GetNumericOperations<T>().Zero;
        Discounts = Vector<T>.FromEnumerable(entries.Select(entry => entry.Done ? zero : powers[entry.Steps]));
    }

    internal IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> Entries { get; }

    internal int Count => Entries.Count;

    internal Tensor<T> States { get; }

    internal Tensor<T> Actions { get; }

    internal Tensor<T> NextStates { get; }

    internal Vector<T> Rewards { get; }

    /// <summary>What the value of the next state is multiplied by: gamma^n, or 0 after a terminal transition.</summary>
    internal Vector<T> Discounts { get; }

    /// <summary>The importance weights of a prioritized batch, or null.</summary>
    internal Vector<T>? Weights { get; }

    /// <summary>The new priority of every entry before the constant is added; set by the agent when it can.</summary>
    internal List<double>? Priorities { get; set; }

    /// <summary>The buffer slot of every experience, when the buffer tells.</summary>
    internal IReadOnlyList<int>? Slots { get; init; }

    /// <summary>Which of the update's batches this is, from 0.</summary>
    internal int Batch { get; init; }

    /// <summary>The index of the taken action, for one-hot actions.</summary>
    internal IReadOnlyList<int> TakenActions => Entries.Select(entry => RLTensorOps.ArgMax(entry.Action)).ToList();

    /// <summary>The bootstrapped targets r + discount * <paramref name="nextValues"/>.</summary>
    internal Vector<T> Targets(Vector<T> nextValues)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Add(Rewards, engine.Multiply(Discounts, nextValues));
    }
}
