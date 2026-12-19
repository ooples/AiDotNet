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
    public void CaptureMainForward()
    {
        foreach (var part in _parts) part.CaptureMainForward();
    }

    /// <inheritdoc />
    /// <remarks>Every part captures the main forward's features first: a part's term can run further forwards of the
    /// student (multi-token prediction's heads), which must not be read as the main forward by a later part.</remarks>
    public Tensor<T>? ComputeTapeLoss(Tensor<T> mainPrediction)
    {
        CaptureMainForward();
        var engine = AiDotNetEngine.Current;
        Tensor<T>? total = null;
        // Feature terms read the layer calls of the step's forward, so they are scored before any other term runs the
        // student's layers again (multi-token prediction's heads and output head, prompt-in-the-loop's mask decoder):
        // otherwise a later call of a layer would stand in for the main forward's.
        foreach (var part in _parts.Where(p => p is FeatureDistillationObjective<T>)
            .Concat(_parts.Where(p => p is not FeatureDistillationObjective<T>)))
        {
            if (part.ComputeTapeLoss(mainPrediction) is not { } term) continue;
            total = total is null ? term : engine.TensorAdd(total, engine.Reshape(term, total.Shape.ToArray()));
        }
        return total;
    }

    /// <inheritdoc />
    /// <remarks>The parts end in the reverse of the order they began: each may have opened a feature capture scope
    /// inside the previous part's, and nested scopes close innermost first.</remarks>
    public void EndStep()
    {
        List<Exception>? errors = null;
        // In the reverse of BeginStep's order, so the scopes the parts opened (feature taps, observers) close innermost first.
        for (int i = _parts.Length - 1; i >= 0; i--)
        {
            var part = _parts[i];
            try { part.EndStep(); }
            catch (Exception e) { (errors ??= new List<Exception>()).Add(e); }
        }
        if (errors is not null) throw new AggregateException(errors);
    }
}
