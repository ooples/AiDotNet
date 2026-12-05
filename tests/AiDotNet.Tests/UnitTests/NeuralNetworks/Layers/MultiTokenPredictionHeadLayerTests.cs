using System;
using System.Linq;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// The DeepSeek-V3 multi-token prediction module: shapes, the two input forms, causality, and a finite-difference check
/// of the tape gradient with respect to both inputs and the parameters.
/// </summary>
public sealed class MultiTokenPredictionHeadLayerTests
{
    private const int D = 8;

    private static Tensor<double> Random(int seed, params int[] shape)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = rng.NextDouble() * 2 - 1;
        return t;
    }

    [Fact]
    public void Forward_gives_model_width_for_batched_and_unbatched_inputs()
    {
        var layer = new MultiTokenPredictionHeadLayer<double>(D, numHeads: 2);
        var batched = layer.Forward(Random(1, 2, 5, D), Random(2, 2, 5, D));
        Assert.Equal(new[] { 2, 5, D }, batched.Shape.ToArray());

        var unbatched = layer.Forward(Random(1, 5, D), Random(2, 5, D));
        Assert.Equal(new[] { 5, D }, unbatched.Shape.ToArray());
    }

    [Fact]
    public void Concatenated_input_equals_the_two_input_form()
    {
        var layer = new MultiTokenPredictionHeadLayer<double>(D, numHeads: 2);
        var h = Random(3, 2, 4, D);
        var e = Random(4, 2, 4, D);
        var twoInputs = layer.Forward(h, e);
        var concatenated = layer.Forward(AiDotNetEngine.Current.TensorConcatenate(new[] { h, e }, 2));
        Assert.Equal(twoInputs.ToArray(), concatenated.ToArray());
    }

    [Fact]
    public void Output_at_a_position_never_depends_on_later_positions()
    {
        var layer = new MultiTokenPredictionHeadLayer<double>(D, numHeads: 2);
        var h = Random(5, 1, 6, D);
        var e = Random(6, 1, 6, D);
        var baseline = layer.Forward(h, e).ToArray();

        var h2 = Random(5, 1, 6, D);
        var e2 = Random(6, 1, 6, D);
        h2[0, 5, 0] += 3.0;
        e2[0, 4, 1] -= 2.0;
        var changed = layer.Forward(h2, e2).ToArray();
        for (int i = 0; i < 4 * D; i++)
            Assert.Equal(baseline[i], changed[i], 12);
        Assert.Contains(Enumerable.Range(4 * D, 2 * D), i => Math.Abs(baseline[i] - changed[i]) > 1e-9);
    }

    [Fact]
    public void Tape_gradient_matches_finite_differences()
    {
        var layer = new MultiTokenPredictionHeadLayer<double>(D, numHeads: 2, feedForwardDimension: 12);
        var h = Random(7, 1, 3, D);
        var e = Random(8, 1, 3, D);
        var weights = Random(9, 1, 3, D);
        var engine = AiDotNetEngine.Current;

        double Objective()
        {
            using var _ = new NoGradScope<double>();
            var output = layer.Forward(h, e);
            return engine.TensorSum(engine.TensorMultiply(output, weights));
        }

        // The module's parameters live in its registered sub-layers (RMSNorm scales, M_k, attention, feed-forward).
        var parameters = layer.GetSubLayers()
            .OfType<LayerBase<double>>()
            .SelectMany(sub => sub.GetTrainableParameters())
            .ToList();
        System.Collections.Generic.IReadOnlyDictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var output = layer.Forward(h, e);
            var loss = engine.ReduceSum(engine.TensorMultiply(output, weights), new[] { 0, 1, 2 }, keepDims: false);
            grads = tape.ComputeGradients(loss, new[] { h, e }.Concat(parameters).ToList());
        }

        void Check(Tensor<double> source, string name)
        {
            Assert.True(grads.TryGetValue(source, out var g), $"no gradient for {name}");
            var span = source.AsWritableSpan();
            var gSpan = g.AsSpan();
            int stride = Math.Max(1, span.Length / 12);
            for (int i = 0; i < span.Length; i += stride)
            {
                double original = span[i];
                const double step = 1e-6;
                span[i] = original + step;
                engine.InvalidatePersistentTensor(source);
                double plus = Objective();
                span[i] = original - step;
                engine.InvalidatePersistentTensor(source);
                double minus = Objective();
                span[i] = original;
                engine.InvalidatePersistentTensor(source);
                double numeric = (plus - minus) / (2 * step);
                Assert.True(Math.Abs(numeric - gSpan[i]) <= 1e-5 * Math.Max(1.0, Math.Abs(numeric)),
                    $"{name}[{i}]: analytic {gSpan[i]} vs numeric {numeric}");
            }
        }

        Check(h, "hidden");
        Check(e, "embedding");
        Assert.NotEmpty(parameters);
        for (int p = 0; p < parameters.Count; p++)
            Check(parameters[p], $"parameter {p}");
    }

    [Fact]
    public void Constructor_validates_its_arguments()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new MultiTokenPredictionHeadLayer<double>(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new MultiTokenPredictionHeadLayer<double>(8, numHeads: 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new MultiTokenPredictionHeadLayer<double>(8, feedForwardDimension: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new MultiTokenPredictionHeadLayer<double>(8, epsilon: 0));
    }
}
