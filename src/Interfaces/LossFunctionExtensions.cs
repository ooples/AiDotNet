using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Interfaces;

/// <summary>
/// Tensor-shaped conveniences over <see cref="ILossFunction{T}"/>, including the library's single
/// implementation of "gradient of a loss with respect to a prediction".
/// </summary>
/// <remarks>
/// <para>
/// Every loss gradient in the library is produced by differentiating
/// <see cref="ILossFunction{T}.ComputeTapeLoss"/> on a <see cref="GradientTape{T}"/>. Loss functions
/// no longer carry a hand-written derivative, so a backward can no longer disagree with the forward
/// it belongs to — the two are the same expression.
/// </para>
/// <para>
/// <b>Prefer your own tape when you have one.</b> <see cref="ComputeGradient{T}(ILossFunction{T}, Tensor{T}, Tensor{T})"/> opens a tape,
/// records one loss, and discards it. If you are already running a forward pass under a tape, record
/// <c>ComputeTapeLoss</c> on <i>that</i> tape instead: one tape then spans forward and loss, you get
/// parameter gradients directly, and the intermediate prediction-space gradient never has to be
/// materialized. These helpers are for callers holding nothing but two finished tensors.
/// </para>
/// </remarks>
public static class LossFunctionExtensions
{
    /// <summary>
    /// Evaluates the loss for tensor-shaped predictions and targets.
    /// </summary>
    /// <param name="lossFunction">The loss function to evaluate.</param>
    /// <param name="predicted">The predicted values.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The scalar loss value.</returns>
    /// <exception cref="ArgumentNullException">Thrown when any argument is null.</exception>
    public static T ComputeLoss<T>(
        this ILossFunction<T> lossFunction,
        Tensor<T> predicted,
        Tensor<T> actual)
    {
        if (lossFunction == null)
        {
            throw new ArgumentNullException(nameof(lossFunction));
        }
        if (predicted == null)
        {
            throw new ArgumentNullException(nameof(predicted));
        }
        if (actual == null)
        {
            throw new ArgumentNullException(nameof(actual));
        }

        return lossFunction.CalculateLoss(predicted.ToVector(), actual.ToVector());
    }

    /// <summary>
    /// Computes the gradient of the loss with respect to <paramref name="predicted"/> by
    /// differentiating <see cref="ILossFunction{T}.ComputeTapeLoss"/> on a gradient tape.
    /// </summary>
    /// <param name="lossFunction">The loss function to differentiate.</param>
    /// <param name="predicted">The predicted values; the gradient is taken with respect to these.</param>
    /// <param name="actual">The actual (target) values, treated as a constant.</param>
    /// <returns>A tensor shaped like <paramref name="predicted"/> holding d(loss)/d(predicted).</returns>
    /// <exception cref="ArgumentNullException">Thrown when any argument is null.</exception>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the loss does not actually depend on <paramref name="predicted"/> through
    /// tape-recorded operations, which would otherwise return a silently-zero gradient.
    /// </exception>
    public static Tensor<T> ComputeGradient<T>(
        this ILossFunction<T> lossFunction,
        Tensor<T> predicted,
        Tensor<T> actual)
    {
        return ComputeLossAndGradient(lossFunction, predicted, actual).Gradient;
    }

    /// <summary>
    /// Computes the gradient of the loss with respect to <paramref name="predicted"/> for callers
    /// working in vector shape.
    /// </summary>
    /// <param name="lossFunction">The loss function to differentiate.</param>
    /// <param name="predicted">The predicted values; the gradient is taken with respect to these.</param>
    /// <param name="actual">The actual (target) values, treated as a constant.</param>
    /// <returns>A vector holding d(loss)/d(predicted), the same length as <paramref name="predicted"/>.</returns>
    /// <exception cref="ArgumentNullException">Thrown when any argument is null.</exception>
    /// <remarks>
    /// A shape adapter over <see cref="ComputeGradient{T}(ILossFunction{T}, Tensor{T}, Tensor{T})"/>,
    /// not a second implementation — the gradient still comes from differentiating
    /// <see cref="ILossFunction{T}.ComputeTapeLoss"/>. This exists for the hand-rolled backward chains
    /// that consume the loss gradient as a vector and propagate it through layers themselves.
    /// </remarks>
    public static Vector<T> ComputeGradient<T>(
        this ILossFunction<T> lossFunction,
        Vector<T> predicted,
        Vector<T> actual)
    {
        if (predicted == null)
        {
            throw new ArgumentNullException(nameof(predicted));
        }
        if (actual == null)
        {
            throw new ArgumentNullException(nameof(actual));
        }

        var gradient = ComputeGradient(
            lossFunction,
            Tensor<T>.FromVector(predicted),
            Tensor<T>.FromVector(actual));

        return gradient.ToVector();
    }

    /// <summary>
    /// Each sample's own loss gradient for a batch of single-output samples: element i is what
    /// <see cref="ComputeGradient{T}(ILossFunction{T}, Vector{T}, Vector{T})"/> returns for sample i alone.
    /// </summary>
    /// <remarks>
    /// For a loss marked <see cref="AiDotNet.LossFunctions.ElementwiseMeanLossAttribute"/> (a mean of per-element terms)
    /// one tape over the batch gives the mean's gradient, (1/n) l'(p_i, t_i); dividing by the same 1/n the mean's
    /// backward multiplied by recovers l'(p_i, t_i). Every other loss is differentiated one sample at a time, because
    /// its batch gradient need not decompose. One tape per batch instead of per sample is what keeps hand-rolled
    /// per-sample backward chains (multilayer perceptron, neural network regression) from allocating a tape for every
    /// training sample.
    /// </remarks>
    internal static Vector<T> ComputePerSampleGradients<T>(
        this ILossFunction<T> lossFunction,
        Vector<T> predicted,
        Vector<T> actual)
    {
        if (lossFunction == null)
        {
            throw new ArgumentNullException(nameof(lossFunction));
        }
        if (predicted == null)
        {
            throw new ArgumentNullException(nameof(predicted));
        }
        if (actual == null)
        {
            throw new ArgumentNullException(nameof(actual));
        }
        if (predicted.Length != actual.Length)
        {
            throw new ArgumentException(
                $"One target per prediction is required: got {predicted.Length} predictions and {actual.Length} targets.",
                nameof(actual));
        }

        int n = predicted.Length;
        if (n > 1 && lossFunction.IsElementwiseMean())
        {
            var meanGradient = ComputeGradient(lossFunction, predicted, actual);
            var numOps = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
            return AiDotNet.Tensors.Engines.AiDotNetEngine.Current.Divide(meanGradient, numOps.FromDouble(1.0 / n));
        }

        return PerSampleGradients(lossFunction, predicted, actual);
    }

    /// <summary>
    /// Whether <paramref name="lossFunction"/> (exactly its type, not a subclass) is a mean of per-element terms.
    /// </summary>
    internal static bool IsElementwiseMean<T>(this ILossFunction<T> lossFunction)
        => lossFunction != null
            && lossFunction.GetType().IsDefined(typeof(AiDotNet.LossFunctions.ElementwiseMeanLossAttribute), inherit: false);

    [AiDotNet.Attributes.ScalarKernel("A loss with no per-element decomposition is differentiated one sample at a time; each iteration is a whole tape pass.")]
    private static Vector<T> PerSampleGradients<T>(ILossFunction<T> lossFunction, Vector<T> predicted, Vector<T> actual)
    {
        var result = new Vector<T>(predicted.Length);
        for (int i = 0; i < predicted.Length; i++)
        {
            result[i] = ComputeGradient(lossFunction, predicted.GetSubVector(i, 1), actual.GetSubVector(i, 1))[0];
        }

        return result;
    }

    /// <summary>
    /// Computes the loss value and its gradient with respect to <paramref name="predicted"/> from a
    /// <b>single</b> tape recording.
    /// </summary>
    /// <param name="lossFunction">The loss function to evaluate and differentiate.</param>
    /// <param name="predicted">The predicted values; the gradient is taken with respect to these.</param>
    /// <param name="actual">The actual (target) values, treated as a constant.</param>
    /// <returns>The loss value and d(loss)/d(predicted).</returns>
    /// <exception cref="ArgumentNullException">Thrown when any argument is null.</exception>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the loss does not actually depend on <paramref name="predicted"/> through
    /// tape-recorded operations.
    /// </exception>
    /// <remarks>
    /// Reading both from one recording is why this overload exists: computing them separately would
    /// evaluate the forward twice, and — before loss gradients came from the tape — allowed the value
    /// and the gradient to come from two expressions that were not required to agree.
    /// </remarks>
    public static (T Loss, Tensor<T> Gradient) ComputeLossAndGradient<T>(
        this ILossFunction<T> lossFunction,
        Tensor<T> predicted,
        Tensor<T> actual)
    {
        if (lossFunction == null)
        {
            throw new ArgumentNullException(nameof(lossFunction));
        }
        if (predicted == null)
        {
            throw new ArgumentNullException(nameof(predicted));
        }
        if (actual == null)
        {
            throw new ArgumentNullException(nameof(actual));
        }

        // A self-contained tape: it must not open (and, on Dispose, return to the shared pool) a tensor arena of its own,
        // nor Reset an arena the caller has active. A top-level tape does both by default, which made every call --
        // hand-rolled backward chains call this once per sample -- create and dispose an arena: about 15 KB of pooled
        // buffers per call, kept alive by the cross-arena pool long enough to be promoted, so the old generation filled
        // with them and every young-generation collection slowed down (a multilayer perceptron's fit grew from 0.4 s
        // to 1.4 s over 20 fits in one process, with 60% of the time in GC). It would also have reset a caller's arena
        // under tensors the caller still holds. Its temporaries are left to the GC rather than to a caller's arena:
        // with no Reset per call, a caller's arena would otherwise keep every call's tape temporaries until it ends.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var tape = new GradientTape<T>(new GradientTapeOptions { SuppressArenaScope = true });

        var lossTensor = lossFunction.ComputeTapeLoss(predicted, actual);
        if (lossTensor is null || lossTensor.Length == 0)
        {
            throw new InvalidOperationException(
                $"{lossFunction.GetType().Name}.ComputeTapeLoss returned no value. It must return a "
                + "rank-0 scalar tensor.");
        }

        var lossValue = lossTensor[0];

        // A loss whose forward never routes the prediction through a recorded operation cannot be
        // differentiated with respect to it. The tape reports that as "no recorded operations";
        // translated here because the bare tape message does not name the loss that caused it.
        if (tape.EntryCount == 0)
        {
            throw new InvalidOperationException(
                $"{lossFunction.GetType().Name}.ComputeTapeLoss recorded no operations on the gradient "
                + "tape, so no gradient with respect to the prediction exists. Build the loss from "
                + "engine operations on the supplied tensors rather than computing it element-wise "
                + "outside the tape.");
        }

        var gradients = tape.ComputeGradients(lossTensor, new List<Tensor<T>> { predicted });

        if (!gradients.TryGetValue(predicted, out var gradient) || gradient is null)
        {
            throw new InvalidOperationException(
                $"{lossFunction.GetType().Name}.ComputeTapeLoss produced a loss that does not depend on "
                + "the prediction, so its gradient is undefined. Check that the forward uses the "
                + "'predicted' tensor it was given rather than a copy of it.");
        }

        return (lossValue, gradient);
    }
}
