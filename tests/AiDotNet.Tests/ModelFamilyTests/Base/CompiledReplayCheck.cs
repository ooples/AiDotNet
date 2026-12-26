using System;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// A training step compiled on one batch must compute the next batch from that batch's values.
/// </summary>
/// <remarks>
/// A layer that computes ids, masks or an order from its input in plain code leaves the first batch's result in the plan as
/// a constant, and every later step trains on it: FastText trained on the first batch's words with each new batch's labels.
/// A trace that notes such a read (LazyTensorScope.HostReadOp) passes, because the training step refuses it and trains
/// uncompiled.
/// </remarks>
internal static class CompiledReplayCheck
{
    /// <summary>Compiles a step on <paramref name="first"/>, runs it on <paramref name="second"/> and compares the loss.</summary>
    internal static void FollowsTheSecondBatch<T>(
        ILayer<T> layer, Tensor<T>[] first, Tensor<T>[] second, Func<Tensor<T>[], Tensor<T>> forward)
    {
        // The plan outlives a step, so its tensors must not come from the caller's arena.
        using var _ = TensorArena.Suspend();
        var ops = MathHelper.GetNumericOperations<T>();
        var one = new Tensor<T>(new[] { ops.One }, new[] { 1 });
        // Clone shares storage until a write, and a plan refuses an input whose storage changed.
        Tensor<T>[] Copy(Tensor<T>[] batch) => batch.Select(t => new Tensor<T>(t.ToArray(), t.Shape.ToArray())).ToArray();
        Tensor<T> Loss(Tensor<T> output)
        {
            var engine = AiDotNetEngine.Current;
            var weights = new Tensor<T>(
                Enumerable.Range(0, output.Length).Select(i => ops.FromDouble(Math.Cos(i + 1.0))).ToArray(), output.Shape.ToArray());
            var sum = engine.ReduceSum(engine.TensorMultiply(output, weights), null);
            return engine.TensorMultiply(engine.Reshape(sum, new[] { 1 }), one);
        }

        // Both batches in order, because a recurrent or spiking layer carries its state on.
        (double First, double Second) Uncompiled()
        {
            layer.ResetState();
            double a = Convert.ToDouble(Loss(forward(Copy(first)))[0]);
            return (a, Convert.ToDouble(Loss(forward(Copy(second)))[0]));
        }

        layer.SetTrainingMode(true);
        forward(Copy(first));
        var expected = Uncompiled();
        if (!expected.Equals(Uncompiled()))
        {
            // Dropout and noise: compare the answers instead.
            layer.SetTrainingMode(false);
            expected = Uncompiled();
        }

        if (double.IsNaN(expected.Second) || double.IsInfinity(expected.Second)) return;   // causal masks

        var parameters = TapeTrainingStep<T>.CollectParameters(new[] { layer }, structureVersion: -1).Append(one).ToArray();
        var input = Copy(first);
        CompiledTrainingPlan<T> plan;
        layer.ResetState();
        try
        {
            using var scope = GraphMode.EnableTraining(parameters);
            // Behind recorded nodes, as the training step hands the batch over.
            var loss = Loss(forward(input.Select(t => CompiledStepInput<T>.Record(t, "StepInput")).ToArray()));
            if (scope.HostReadOp is not null) return;
            plan = scope.CompileTraining(parameters, loss);
        }
        catch (GraphCaptureNotSupportedException)
        {
            return;   // the step trains uncompiled
        }

        using (plan)
        {
            try
            {
                plan.Step();
            }
            catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
            {
                return;   // a plan whose first step throws is dropped, and the step trains uncompiled
            }

            for (int t = 0; t < input.Length; t++)
                for (int i = 0; i < input[t].Length; i++) input[t].SetFlat(i, second[t].GetFlat(i));
            double actual = Convert.ToDouble(plan.Step()[0]);
            double allowed = 1e-3 * Math.Abs(expected.Second - expected.First)
                + (typeof(T) == typeof(float) ? 1e-4 : 1e-9) * (1 + Math.Abs(expected.Second));
            Assert.True(Math.Abs(actual - expected.Second) <= allowed,
                $"The compiled step gave {actual:R} on the second batch; uncompiled it is {expected.Second:R}, and "
                + $"{expected.First:R} on the first batch.");
        }
    }
}
