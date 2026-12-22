using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>A streaming optimizer that can train parameters at their own learning rate and without weight decay.</summary>
internal interface IStreamingParameterGroups<T>
{
    /// <summary>Sets the groups of the coming updates; null means every parameter trains alike.</summary>
    /// <param name="rateFactors">What multiplies the learning rate, by parameter. A parameter not listed has factor 1.</param>
    /// <param name="decayExempt">The parameters without weight decay.</param>
    void SetParameterGroups(Dictionary<Tensor<T>, double>? rateFactors, HashSet<Tensor<T>>? decayExempt);
}

/// <summary>The parameter groups of a streaming optimizer, and the group of the parameter it is updating.</summary>
internal sealed class StreamingParameterGroups<T>
{
    private Dictionary<Tensor<T>, double>? _rateFactors;
    private HashSet<Tensor<T>>? _decayExempt;

    /// <summary>What multiplies the learning rate of the parameter being updated.</summary>
    internal double RateFactor { get; private set; } = 1.0;

    /// <summary>Whether the parameter being updated takes weight decay.</summary>
    internal bool Decays { get; private set; } = true;

    internal void Set(Dictionary<Tensor<T>, double>? rateFactors, HashSet<Tensor<T>>? decayExempt)
    {
        _rateFactors = rateFactors;
        _decayExempt = decayExempt is { Count: > 0 } ? decayExempt : null;
        RateFactor = 1.0;
        Decays = true;
    }

    /// <summary>Makes <paramref name="parameter"/>'s group the current one.</summary>
    internal void Enter(Tensor<T> parameter) => (RateFactor, Decays) = GroupOf(parameter);

    /// <summary>Runs <paramref name="apply"/> once per group present in the batch, with that group current.</summary>
    internal void ForEachGroup(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> gradients,
        Action<IReadOnlyList<Tensor<T>>, IReadOnlyList<Tensor<T>>> apply)
    {
        if (_rateFactors is null && _decayExempt is null)
        {
            apply(parameters, gradients);
            return;
        }

        var groups = new Dictionary<(double, bool), (List<Tensor<T>> Parameters, List<Tensor<T>> Gradients)>();
        for (int i = 0; i < parameters.Count; i++)
        {
            var key = GroupOf(parameters[i]);
            if (!groups.TryGetValue(key, out var group))
                groups[key] = group = (new List<Tensor<T>>(), new List<Tensor<T>>());
            group.Parameters.Add(parameters[i]);
            group.Gradients.Add(gradients[i]);
        }

        foreach (var entry in groups)
        {
            (RateFactor, Decays) = entry.Key;
            apply(entry.Value.Parameters, entry.Value.Gradients);
        }
    }

    private (double RateFactor, bool Decays) GroupOf(Tensor<T> parameter)
        => (_rateFactors is not null && _rateFactors.TryGetValue(parameter, out double factor) ? factor : 1.0,
            _decayExempt?.Contains(parameter) != true);
}
