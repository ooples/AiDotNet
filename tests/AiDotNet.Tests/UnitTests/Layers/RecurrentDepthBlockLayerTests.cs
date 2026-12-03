using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Layers;

/// <summary>Unit tests for <see cref="RecurrentDepthBlockLayer{T}"/> (Huginn, arXiv:2502.05171).</summary>
public class RecurrentDepthBlockLayerTests
{
    private const int D = 8;

    private static Tensor<double> R(int[] shape, int seed) => LayerGradientCheck.Random(shape, seed);

    private static RecurrentDepthBlockLayer<double> Create(
        int meanIterations = 3, int backprop = 2, bool sample = true, int seed = 5)
    {
        LayerInitializationSeedScope.ResetForModelConstruction(seed);
        try
        {
            return new RecurrentDepthBlockLayer<double>(D, headCount: 2, feedForwardDimension: 16,
                meanIterations: meanIterations, coreLayerCount: 1, backpropIterations: backprop,
                sampleIterationsDuringTraining: sample);
        }
        finally
        {
            LayerInitializationSeedScope.ResetForModelConstruction(null);
        }
    }

    [Fact]
    public void Forward_PreservesShape_ForBatchedAndUnbatched()
    {
        var layer = Create();
        layer.SetTrainingMode(false);
        Assert.Equal(new[] { 2, 5, D }, layer.Forward(R(new[] { 2, 5, D }, 1)).Shape.ToArray());
        Assert.Equal(new[] { 5, D }, layer.Forward(R(new[] { 5, D }, 2)).Shape.ToArray());
    }

    [Fact]
    public void Inference_IsDeterministic_AndRunsTheConfiguredIterationCount()
    {
        var layer = Create(meanIterations: 5);
        layer.SetTrainingMode(false);
        var input = R(new[] { 1, 4, D }, 3);
        var a = layer.Forward(input);
        Assert.Equal(5, layer.LastIterationCount);
        Assert.Equal(5, layer.LastDifferentiatedIterationCount);
        var initialA = layer.LastInitialState?.ToArray();
        var b = layer.Forward(input);
        Assert.Equal(a.ToArray(), b.ToArray());
        Assert.Equal(initialA, layer.LastInitialState?.ToArray());
    }

    [Fact]
    public void Inference_SamplePrediction_DoesNotDependOnBatchPosition()
    {
        // PredictInBatches may run a sample alone, first, or last in a chunk: its prediction must not change.
        var layer = Create(meanIterations: 3);
        layer.SetTrainingMode(false);
        var batch = R(new[] { 3, 4, D }, 7);
        var together = layer.Forward(batch).ToArray();
        int per = 4 * D;
        var reversed = new Tensor<double>(new[] { 3, 4, D });
        var src = batch.ToArray();
        var dst = reversed.AsWritableSpan();
        for (int b = 0; b < 3; b++) src.AsSpan(b * per, per).CopyTo(dst.Slice((2 - b) * per, per));
        var swapped = layer.Forward(reversed).ToArray();
        for (int b = 0; b < 3; b++)
        {
            var single = new Tensor<double>(new[] { 1, 4, D });
            src.AsSpan(b * per, per).CopyTo(single.AsWritableSpan());
            var alone = layer.Forward(single).ToArray();
            for (int i = 0; i < per; i++)
            {
                Assert.Equal(together[b * per + i], alone[i], 12);
                Assert.Equal(together[b * per + i], swapped[(2 - b) * per + i], 12);
            }
        }
    }

    [Fact]
    public void InitialStateNoise_IsFreshOnlyInTraining()
    {
        var layer = Create(sample: false);
        var input = R(new[] { 1, 4, D }, 4);

        layer.SetTrainingMode(true);
        layer.Forward(input);
        var s1 = layer.LastInitialState?.ToArray() ?? throw new InvalidOperationException("no state");
        layer.Forward(input);
        var s2 = layer.LastInitialState?.ToArray() ?? throw new InvalidOperationException("no state");
        Assert.NotEqual(s1, s2);
        Assert.Contains(s1, v => v != 0.0);
        // Truncated normal: every draw within 3σ.
        double sigma = Math.Sqrt(0.4);
        Assert.All(s1, v => Assert.True(Math.Abs(v) <= 3 * sigma + 1e-12));

        layer.SetTrainingMode(false);
        layer.Forward(input);
        var e1 = layer.LastInitialState?.ToArray();
        layer.Forward(input);
        Assert.Equal(e1, layer.LastInitialState?.ToArray());
    }

    [Fact]
    public void Training_WithoutSampling_UsesExactlyTheConfiguredIterations_AndTruncatesBackprop()
    {
        var layer = Create(meanIterations: 4, backprop: 2, sample: false);
        layer.SetTrainingMode(true);
        layer.Forward(R(new[] { 1, 3, D }, 5));
        Assert.Equal(4, layer.LastIterationCount);
        Assert.Equal(2, layer.LastDifferentiatedIterationCount);
    }

    [Fact]
    public void Training_SampledIterations_FollowTheLogNormalPoissonSchedule()
    {
        var layer = Create(meanIterations: 4, backprop: 1, sample: true);
        layer.SetTrainingMode(true);
        var input = R(new[] { 1, 2, D }, 6);
        var counts = new List<int>();
        for (int i = 0; i < 60; i++)
        {
            layer.Forward(input);
            counts.Add(layer.LastIterationCount);
            Assert.Equal(1, layer.LastDifferentiatedIterationCount);
        }

        Assert.All(counts, c => Assert.InRange(c, 1, 16));
        Assert.True(counts.Distinct().Count() > 1, "The training iteration count never varied.");
        double mean = counts.Average();
        Assert.InRange(mean, 2.5, 5.5); // E[r] = r̄ + 1 = 4
    }

    [Fact]
    public void TruncatedBackprop_OnlyTheLastIterationsReachTheParameters()
    {
        // With k = 1 of 3 iterations differentiated, the input still receives a gradient through the
        // re-injected embedding of the last iteration, and the parameters receive gradients.
        var layer = Create(meanIterations: 3, backprop: 1, sample: false);
        layer.SetTrainingMode(true);
        var input = R(new[] { 1, 3, D }, 7);
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(new[] { layer }, structureVersion: -1);
        using var tape = new GradientTape<double>();
        var output = layer.Forward(input);
        var loss = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.ReduceSum(output, new[] { 0, 1, 2 }, keepDims: false);
        var sources = new List<Tensor<double>>(parameters) { input };
        var grads = tape.ComputeGradients(loss, sources);
        Assert.True(grads.TryGetValue(input, out var gi) && gi.ToArray().Any(v => v != 0.0));
        Assert.Contains(parameters, p => grads.TryGetValue(p, out var g) && g.ToArray().Any(v => v != 0.0));
    }

    [Fact]
    public void Gradients_MatchFiniteDifferences_InEvalMode()
    {
        var layer = Create(meanIterations: 2, backprop: 2, sample: false);
        layer.SetTrainingMode(false);
        var inputs = new[] { R(new[] { 1, 3, D }, 8) };
        LayerGradientCheck.Check(layer, x => layer.Forward(x[0]), inputs, new[] { 0 }, maxSamplesPerTensor: 3, tolerance: 1e-4);
    }
}
