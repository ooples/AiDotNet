using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>Several <see cref="IDistillationAuxiliaryObjective{T}"/> terms added together.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class CompositeDistillationObjective<T> : IDistillationAuxiliaryObjective<T>
{
    private readonly IDistillationAuxiliaryObjective<T>[] _parts;

    private CompositeDistillationObjective(IDistillationAuxiliaryObjective<T>[] parts) => _parts = parts;

    /// <summary>The objectives that are set, combined: null for none, the objective itself for one.</summary>
    internal static IDistillationAuxiliaryObjective<T>? Combine(params IDistillationAuxiliaryObjective<T>?[] objectives)
    {
        var parts = objectives.OfType<IDistillationAuxiliaryObjective<T>>().ToArray();
        return parts.Length switch
        {
            0 => null,
            1 => parts[0],
            _ => new CompositeDistillationObjective<T>(parts),
        };
    }

    /// <inheritdoc />
    public double MainLossWeight => _parts.Aggregate(1.0, (weight, part) => weight * part.MainLossWeight);

    /// <inheritdoc />
    public void BeginStep(Tensor<T> input, Tensor<T>? labels)
    {
        foreach (var part in _parts) part.BeginStep(input, labels);
    }

    /// <inheritdoc />
    public Tensor<T>? ComputeTapeLoss(Tensor<T> mainPrediction)
    {
        var engine = AiDotNetEngine.Current;
        Tensor<T>? total = null;
        foreach (var part in _parts)
        {
            if (part.ComputeTapeLoss(mainPrediction) is not { } term) continue;
            total = total is null ? term : engine.TensorAdd(total, engine.Reshape(term, total.Shape.ToArray()));
        }
        return total;
    }

    /// <inheritdoc />
    public void EndStep()
    {
        List<Exception>? errors = null;
        foreach (var part in _parts)
        {
            try { part.EndStep(); }
            catch (Exception e) { (errors ??= new List<Exception>()).Add(e); }
        }
        if (errors is not null) throw new AggregateException(errors);
    }
}
