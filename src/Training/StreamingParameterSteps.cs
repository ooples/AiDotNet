using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Counts, for each parameter of a streaming optimizer, the logical steps that updated it. Bias correction uses this
/// count, as torch.optim keeps <c>state["step"]</c> per parameter: a step in which a parameter received no gradient
/// leaves its count, like its moments, unchanged.
/// </summary>
internal sealed class StreamingParameterSteps<T>
{
    private readonly Dictionary<Tensor<T>, (int Updates, long LastStep)> _updates =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private long _step;

    /// <summary>
    /// Whether all parameters share the count of logical steps, for an optimizer whose reference keeps one count per
    /// parameter group (LAMB): a parameter that misses a step then still advances with the others.
    /// </summary>
    public bool SharedCount { get; init; }

    /// <summary>Starts the next logical step.</summary>
    public void BeginStep() => _step++;

    /// <summary>
    /// The number of this step's update for <paramref name="parameter"/>: 1 the first time it is updated. Asking again
    /// within one logical step returns the same number.
    /// </summary>
    public int UpdateNumber(Tensor<T> parameter)
    {
        if (SharedCount) return checked((int)Math.Max(1L, _step));
        if (_updates.TryGetValue(parameter, out var entry) && entry.LastStep == _step) return entry.Updates;
        int updates = checked(entry.Updates + 1);
        _updates[parameter] = (updates, _step);
        return updates;
    }

    /// <summary>
    /// Runs <paramref name="apply"/> over the batch, split so that every call holds parameters with one update number.
    /// Parameters that were updated on every step so far share one, so the batch is normally passed through whole.
    /// </summary>
    public void ForEachUpdateNumber(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> gradients,
        Action<int, IReadOnlyList<Tensor<T>>, IReadOnlyList<Tensor<T>>> apply)
    {
        if (parameters.Count == 0) return;
        int first = UpdateNumber(parameters[0]);
        bool uniform = true;
        for (int i = 1; i < parameters.Count; i++) uniform &= UpdateNumber(parameters[i]) == first;
        if (uniform)
        {
            apply(first, parameters, gradients);
            return;
        }

        var groups = new SortedDictionary<int, (List<Tensor<T>> Parameters, List<Tensor<T>> Gradients)>();
        for (int i = 0; i < parameters.Count; i++)
        {
            int number = UpdateNumber(parameters[i]);
            if (!groups.TryGetValue(number, out var group))
                groups[number] = group = (new List<Tensor<T>>(), new List<Tensor<T>>());
            group.Parameters.Add(parameters[i]);
            group.Gradients.Add(gradients[i]);
        }

        foreach (var group in groups) apply(group.Key, group.Value.Parameters, group.Value.Gradients);
    }
}
