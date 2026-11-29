using System;
using System.Linq;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers.SSM;

/// <summary>
/// The per-head query/key L2 normalization of <see cref="GatedDeltaNetLayer{T}"/> is computed as one RMSNorm (unit gain,
/// epsilon divided by the head width) and a scale. These pin that it is the same function and gradient as the direct
/// x / sqrt(sum x^2 + eps): the forward against the paper recurrence is covered by GatedDeltaNetPaperRuleTests, and
/// here the tape gradients against central finite differences, for the input and for the query and key weights.
/// </summary>
public class GatedDeltaNetQueryKeyNormTests
{
    private const int Batch = 2, SeqLen = 5, ModelDim = 12, Heads = 3, Kernel = 4;

    [Fact]
    public void InputGradient_MatchesFiniteDifferences()
    {
        var (layer, input, projection) = Setup();
        Tensor<double> gradient;
        using (var tape = new GradientTape<double>())
        {
            gradient = tape.ComputeGradients(Objective(layer, input, projection), new[] { input })[input];
        }

        foreach (int i in Probes(input.Length))
        {
            double fd = CentralDifference(() => Value(layer, input, projection), input, i);
            Assert.True(Math.Abs(fd - gradient[i]) <= 1e-6 * (1 + Math.Abs(fd)),
                $"input[{i}]: finite difference {fd:R}, tape {gradient[i]:R}");
        }
    }

    [Fact]
    public void ParameterGradient_MatchesFiniteDifferences()
    {
        var (layer, input, projection) = Setup();
        var trainable = layer.GetTrainableParameters();
        Assert.NotEmpty(trainable);
        System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            grads = tape.ComputeGradients(Objective(layer, input, projection), trainable);
        }

        // Every trainable tensor, probed at a few spread elements. A perturbation is written into the live tensor and
        // pushed through SetParameters, so anything the layer derives from its weights is rebuilt.
        foreach (var tensor in trainable)
        {
            Assert.True(grads.TryGetValue(tensor, out var gradient), "a trainable tensor received no gradient");
            foreach (int i in Probes(tensor.Length).Distinct())
            {
                double Loss(double value)
                {
                    tensor[i] = value;
                    layer.SetParameters(layer.GetParameters());
                    return Value(layer, input, projection);
                }
                const double h = 1e-5;
                double saved = tensor[i];
                double fd = (Loss(saved + h) - Loss(saved - h)) / (2 * h);
                Loss(saved);
                Assert.True(Math.Abs(fd - gradient[i]) <= 1e-6 * (1 + Math.Abs(fd)),
                    $"element {i} of a [{string.Join(",", tensor.Shape.ToArray())}] parameter: finite difference {fd:R}, tape {gradient[i]:R}");
            }
        }
    }

    [Fact]
    public void ZeroHead_StaysFinite()
    {
        // x = 0 normalizes to 0 (the epsilon keeps the denominator positive), as in the direct form.
        var layer = new GatedDeltaNetLayer<double>(SeqLen, ModelDim, Heads, Kernel);
        var output = layer.Forward(new Tensor<double>(new[] { Batch, SeqLen, ModelDim }));
        Assert.All(output.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    private static (GatedDeltaNetLayer<double> Layer, Tensor<double> Input, Tensor<double> Projection) Setup()
    {
        var layer = new GatedDeltaNetLayer<double>(SeqLen, ModelDim, Heads, Kernel);
        var rng = new Random(11);
        var p = new double[layer.ParameterCount];
        for (int i = 0; i < p.Length; i++) p[i] = rng.NextDouble() * 1.2 - 0.6;
        layer.SetParameters(new Vector<double>(p));
        var input = new Tensor<double>(new[] { Batch, SeqLen, ModelDim });
        for (int i = 0; i < input.Length; i++) input[i] = rng.NextDouble() * 4 - 2;
        var projection = new Tensor<double>(new[] { Batch, SeqLen, ModelDim });
        for (int i = 0; i < projection.Length; i++) projection[i] = rng.NextDouble() * 2 - 1;
        layer.Forward(input);
        return (layer, input, projection);
    }

    private static Tensor<double> Objective(GatedDeltaNetLayer<double> layer, Tensor<double> input, Tensor<double> projection)
    {
        var engine = AiDotNetEngine.Current;
        var output = layer.Forward(input);
        var axes = Enumerable.Range(0, output.Shape.Length).ToArray();
        return engine.ReduceSum(engine.TensorMultiply(output, projection), axes, keepDims: false);
    }

    private static double Value(GatedDeltaNetLayer<double> layer, Tensor<double> input, Tensor<double> projection)
    {
        var output = layer.Forward(input);
        double sum = 0;
        for (int i = 0; i < output.Length; i++) sum += output[i] * projection[i];
        return sum;
    }

    private static double CentralDifference(Func<double> loss, Tensor<double> x, int i)
    {
        const double h = 1e-5;
        double saved = x[i];
        x[i] = saved + h;
        double up = loss();
        x[i] = saved - h;
        double down = loss();
        x[i] = saved;
        return (up - down) / (2 * h);
    }

    /// <summary>Up to thirteen spread indices: enough to cover a tensor without probing every element.</summary>
    private static System.Collections.Generic.IEnumerable<int> Probes(int length)
    {
        int count = Math.Min(13, length);
        for (int k = 0; k < count; k++) yield return count == 1 ? 0 : (int)((long)k * (length - 1) / (count - 1));
    }
}
