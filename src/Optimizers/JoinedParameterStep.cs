using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Optimizers;

/// <summary>
/// Runs an optimizer's tape step for a caller that holds all its parameters joined in one vector (a regression, a
/// meta-learner, a rank's shard of a ZeRO model) and has already computed their gradient.
/// </summary>
/// <remarks>
/// The vector becomes the step's one parameter tensor, or one tensor per layer. The optimizer keeps its state per
/// parameter tensor, so the tensors are kept per optimizer and refilled at every step; a vector of another length
/// starts over with fresh state.
/// </remarks>
/// <typeparam name="T">The numeric element type.</typeparam>
internal static class JoinedParameterStep<T>
{
    private static readonly ConditionalWeakTable<object, Tensor<T>[]> Parameters = new();

    /// <summary>Returns <paramref name="parameters"/> after one step on <paramref name="gradient"/>; neither is changed.</summary>
    /// <remarks>
    /// The gradient is stepped as given. These callers never ran the optimizer's own gradient clipping, and for a rank's
    /// shard it would be wrong: the clip needs the norm over all shards.
    /// </remarks>
    public static Vector<T> Run<TInput, TOutput>(
        IGradientBasedOptimizer<T, TInput, TOutput> optimizer, Vector<T> parameters, Vector<T> gradient,
        int[]? layerEnds = null)
    {
        if (optimizer is null) throw new ArgumentNullException(nameof(optimizer));
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradient is null) throw new ArgumentNullException(nameof(gradient));
        if (parameters.Length != gradient.Length)
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        if (parameters.Length == 0) return new Vector<T>(0);

        var stepping = optimizer as GradientBasedOptimizerBase<T, TInput, TOutput>;
        int[] sizes = LayerSizes(parameters.Length, layerEnds);
        bool known = Parameters.TryGetValue(optimizer, out var step);
        if (!known || step is null || !step.Select(layer => layer.Length).SequenceEqual(sizes))
        {
            // Other parameters start over. Without a step before this one, the state may have come from a checkpoint.
            if (known) stepping?.RestartJoinedState();
            Parameters.Remove(optimizer);
            step = Array.ConvertAll(sizes, size => new Tensor<T>(new T[size], new[] { size }));
            Parameters.Add(optimizer, step);
        }

        var gradients = new Dictionary<Tensor<T>, Tensor<T>>(step.Length);
        var gpu = AiDotNetEngine.Current as DirectGpuTensorEngine;
        int start = 0;
        foreach (var layer in step)
        {
            parameters.AsSpan().Slice(start, layer.Length).CopyTo(layer.AsWritableSpan());
            // A GPU engine may still hold the previous step's copy of this tensor.
            layer.IncrementVersion();
            gpu?.InvalidateResidentWeightBuffer(layer);
            gradients[layer] = new Tensor<T>(gradient.AsSpan().Slice(start, layer.Length).ToArray(), new[] { layer.Length });
            start += layer.Length;
        }

        var context = new TapeStepContext<T>(step, gradients, MathHelper.GetNumericOperations<T>().Zero);
        if (stepping is not null) stepping.StepJoinedParameters(context);
        else optimizer.Step(context);

        var updated = parameters.Clone();
        start = 0;
        foreach (var layer in step)
        {
            layer.ToArray().AsSpan().CopyTo(updated.AsWritableSpan().Slice(start, layer.Length));
            start += layer.Length;
        }

        return updated;
    }

    /// <summary>The tensors <paramref name="optimizer"/> last stepped the joined parameters as, or null.</summary>
    public static IReadOnlyList<Tensor<T>>? Current(object optimizer) =>
        Parameters.TryGetValue(optimizer, out var step) ? step : null;

    /// <summary>Gives <paramref name="optimizer"/> new tensors, and with them new state, at its next joined step.</summary>
    public static void Forget(object optimizer) => Parameters.Remove(optimizer);

    // A layer that ends where the one before it ended is empty and keeps its place in the numbering.
    private static int[] LayerSizes(int length, int[]? layerEnds)
    {
        if (layerEnds is null) return new[] { length };

        var sizes = new int[layerEnds.Length];
        int start = 0;
        for (int i = 0; i < layerEnds.Length; i++)
        {
            if (layerEnds[i] <= start) continue;
            if (layerEnds[i] > length)
                throw new ArgumentException($"A layer ends at {layerEnds[i]}, past the {length} parameters.", nameof(layerEnds));
            sizes[i] = layerEnds[i] - start;
            start = layerEnds[i];
        }

        return sizes;
    }
}
