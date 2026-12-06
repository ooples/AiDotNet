using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Layers;

/// <summary>
/// Central-difference gradient check of a layer's taped gradients, for every trainable tensor (recursively,
/// through sub-layers) and for selected inputs. The loss is <c>sum(output ⊙ P)</c> with a fixed random P.
/// </summary>
internal static class LayerGradientCheck
{
    internal static Tensor<double> Random(int[] shape, int seed, double scale = 1.0)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        return t;
    }

    /// <param name="layer">The layer, already in the mode to check (eval for deterministic layers).</param>
    /// <param name="forward">The forward under test, reading the inputs it is given.</param>
    /// <param name="inputs">All inputs of the forward.</param>
    /// <param name="differentiableInputs">Indices of <paramref name="inputs"/> to check (continuous ones).</param>
    /// <param name="maxSamplesPerTensor">Coordinates sampled per tensor.</param>
    internal static void Check(
        LayerBase<double> layer,
        Func<Tensor<double>[], Tensor<double>> forward,
        Tensor<double>[] inputs,
        int[] differentiableInputs,
        int maxSamplesPerTensor = 6,
        double tolerance = 1e-4)
    {
        var engine = AiDotNetEngine.Current;
        Tensor<double>? projection = null;

        double Loss()
        {
            var output = forward(inputs);
            projection ??= Random(output.Shape.ToArray(), 4242);
            double sum = 0;
            for (int i = 0; i < output.Length; i++) sum += output[i] * projection[i];
            return sum;
        }

        _ = Loss();
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(new[] { layer }, structureVersion: -1);
        Assert.NotEmpty(parameters);

        var sources = new List<Tensor<double>>(parameters);
        foreach (int i in differentiableInputs) sources.Add(inputs[i]);

        IReadOnlyDictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var output = forward(inputs);
            var weighted = engine.TensorMultiply(output, projection ?? throw new InvalidOperationException("no projection"));
            var axes = Enumerable.Range(0, weighted.Shape.Length).ToArray();
            var loss = engine.ReduceSum(weighted, axes, keepDims: false);
            grads = tape.ComputeGradients(loss, sources);
        }

        var rng = RandomHelper.CreateSeededRandom(99);
        const double eps = 1e-5;
        int checkedCount = 0;
        for (int s = 0; s < sources.Count; s++)
        {
            var tensor = sources[s];
            if (tensor.Length == 0) continue;
            grads.TryGetValue(tensor, out var grad);
            int samples = Math.Min(maxSamplesPerTensor, tensor.Length);
            for (int k = 0; k < samples; k++)
            {
                int idx = tensor.Length <= maxSamplesPerTensor ? k : rng.Next(tensor.Length);
                double original = tensor[idx];
                tensor[idx] = original + eps;
                engine.InvalidatePersistentTensor(tensor);
                double plus = Loss();
                tensor[idx] = original - eps;
                engine.InvalidatePersistentTensor(tensor);
                double minus = Loss();
                tensor[idx] = original;
                engine.InvalidatePersistentTensor(tensor);

                double numeric = (plus - minus) / (2 * eps);
                double analytic = grad is null ? 0.0 : grad[idx];
                double scale = Math.Max(1.0, Math.Max(Math.Abs(numeric), Math.Abs(analytic)));
                Assert.True(Math.Abs(numeric - analytic) / scale < tolerance,
                    $"Gradient mismatch on source {s} (shape [{string.Join(",", tensor.Shape.ToArray())}]) index {idx}: " +
                    $"numeric {numeric:R}, taped {analytic:R}.");
                checkedCount++;
            }
        }

        Assert.True(checkedCount > 0);
    }
}
