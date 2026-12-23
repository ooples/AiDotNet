using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Training;

/// <summary>
/// A differentiable loss term whose structure depends on the step's predictions (which anchors an object takes, which
/// queries a matching pairs), declared so that a compiled training plan evaluates it again on every replay.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="CompiledStepHostValue{T}"/> covers a host choice whose result has a fixed shape. A detection loss gathers
/// one row per positive, and the number of positives changes with the predictions, so no fixed graph holds it. Here the
/// network, its backward pass and the optimizer stay compiled, and only this last term runs as written: each replay
/// evaluates it on that step's predictions under its own gradient tape and hands the plan the loss and its gradients
/// with respect to them. Nothing is padded or cut to a maximum.
/// </para>
/// <para>
/// Without a trace the term is evaluated directly on the caller's tape. The objective must be a static function of its
/// two tensor lists and of captured numbers or strings: a plan compares captured state between steps, and per-step data
/// has to arrive as tensors to be rebound (<see cref="Pack"/> carries host numbers without rounding them to
/// <typeparamref name="T"/>).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type of the tensors.</typeparam>
internal static class CompiledStepHostObjective<T>
{
    // Rows of a packed value: its rounding to T, then the rounding of what is left, and so on.
    private const int PackedTerms = 4;

    /// <summary>The scalar <c>[1]</c> loss <paramref name="objective"/> gives for the predictions and data.</summary>
    /// <param name="name">Names the nodes in a compiled plan.</param>
    /// <param name="predictions">The tensors the loss is differentiated with respect to.</param>
    /// <param name="data">The step's data (targets), which receives no gradient.</param>
    /// <param name="objective">The loss, from the predictions and the data in the order given.</param>
    internal static Tensor<T> Compute(string name, Tensor<T>[] predictions, Tensor<T>[] data,
        Func<Tensor<T>[], Tensor<T>[], Tensor<T>> objective)
    {
        Guard.NotNull(name);
        Guard.NotNull(predictions);
        Guard.NotNull(data);
        Guard.NotNull(objective);
        if (predictions.Length == 0)
            throw new ArgumentException("A loss term needs at least one prediction.", nameof(predictions));
        if (GraphMode.Current is not { } scope)
            return AiDotNetEngine.Current.Reshape(objective(predictions, data), new[] { 1 });

        scope.BindEngineIfUnset(AiDotNetEngine.Current);
        int count = predictions.Length;
        // Where each prediction's gradient starts after the loss.
        var offsets = new int[count];
        int length = 1;
        for (int i = 0; i < count; i++)
        {
            offsets[i] = length;
            length = checked(length + predictions[i].Length);
        }

        var inputs = predictions.Concat(data).ToArray();
        var evaluated = scope.RecordVariadic(LazyNodeType.Custom, name + "Gradients", inputs, new[] { length },
            (replayEngine, result) =>
            {
                var value = new Tensor<T>(result._shape);
                Evaluate(inputs, count, offsets, objective, value);
                DirectGpuTensorEngine.CopyResultInto(replayEngine, value, result);
            },
            static (_, _, _, _, _, _) => { });

        return Loss(scope, name, new[] { evaluated }.Concat(predictions).ToArray(), offsets);
    }

    // The loss the evaluation wrote, whose gradient is the slice it wrote for each prediction. A method of its own: a
    // plan compares what each node's delegates capture, and the evaluation must not capture its own output.
    private static Tensor<T> Loss(LazyTensorScope scope, string name, Tensor<T>[] inputs, int[] offsets)
        => scope.RecordVariadic(LazyNodeType.Custom, name, inputs, new[] { 1 },
            (replayEngine, result) =>
            {
                using var noGrad = new NoGradScope<T>();
                DirectGpuTensorEngine.CopyResultInto(replayEngine,
                    replayEngine.TensorSlice(inputs[0], new[] { 0 }, new[] { 1 }), result);
            },
            (gradOutput, nodeInputs, _, _, engine, grads) =>
            {
                var scale = gradOutput.GetFlat(0);
                for (int i = 0; i < offsets.Length; i++)
                {
                    var prediction = nodeInputs[i + 1];
                    var gradient = engine.TensorSlice(nodeInputs[0], new[] { offsets[i] }, new[] { prediction.Length });
                    DifferentiableOps.AccumulateGrad(grads, prediction,
                        engine.TensorMultiplyScalar(engine.Reshape(gradient, prediction.Shape.ToArray()), scale), engine);
                }
            });

    // Writes the loss and then every prediction's gradient into result.
    private static void Evaluate(Tensor<T>[] inputs, int count, int[] offsets,
        Func<Tensor<T>[], Tensor<T>[], Tensor<T>> objective, Tensor<T> result)
    {
        if (NoGradScope<T>.IsSuppressed)
            throw new InvalidOperationException("A compiled loss term was replayed without gradients.");
        using var recording = GraphMode.SuspendRecording();
        using var arena = AiDotNet.Tensors.Helpers.TensorArena.Create();
        var leaves = new Tensor<T>[count];
        for (int i = 0; i < count; i++) leaves[i] = new Tensor<T>(inputs[i].Shape.ToArray(), inputs[i].ToVector());
        using var tape = new GradientTape<T>();
        var loss = objective(leaves, inputs.Skip(count).ToArray());
        if (loss.Length != 1) throw new InvalidOperationException("A loss term must be a scalar.");
        var gradients = tape.ComputeGradients(loss, leaves);
        var output = result.AsWritableSpan();
        output.Clear();
        output[0] = loss.GetFlat(0);
        for (int i = 0; i < count; i++)
            if (gradients.TryGetValue(leaves[i], out var gradient))
                gradient.ToVector().AsSpan().CopyTo(output.Slice(offsets[i], leaves[i].Length));
    }

    /// <summary>
    /// Host numbers as a tensor <c>[4, n]</c> a plan can rebind: each number is a sum of four values of
    /// <typeparamref name="T"/>, so a pixel coordinate survives a narrow <typeparamref name="T"/>.
    /// </summary>
    internal static Tensor<T> Pack(IReadOnlyList<double> values)
    {
        Guard.NotNull(values);
        int n = values.Count;
        var left = values.ToArray();
        var rows = new List<T>(PackedTerms * n);
        for (int term = 0; term < PackedTerms; term++)
        {
            var rounded = new Tensor<double>((double[])left.Clone(), new[] { n }).Cast<T>();
            rows.AddRange(rounded.ToArray());
            var back = rounded.Cast<double>().ToArray();
            for (int i = 0; i < n; i++) left[i] -= back[i];
        }

        return new Tensor<T>(new[] { PackedTerms, n }, new Vector<T>(rows.ToArray()));
    }

    /// <summary>The numbers <see cref="Pack"/> packed.</summary>
    internal static double[] Unpack(Tensor<T> packed)
    {
        Guard.NotNull(packed);
        var terms = packed.Cast<double>().ToArray();
        int n = packed.Shape[1];
        var values = new double[n];
        for (int term = PackedTerms - 1; term >= 0; term--)
            for (int i = 0; i < n; i++) values[i] += terms[term * n + i];
        return values;
    }
}
