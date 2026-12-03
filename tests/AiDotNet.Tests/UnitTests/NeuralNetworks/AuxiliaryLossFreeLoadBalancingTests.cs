using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Auxiliary-loss-free load balancing (DeepSeek-V3, arXiv:2412.19437, Section 2.1.2) on
/// <see cref="MixtureOfExpertsLayer{T}"/>: the routing bias moves a skewed router toward balance, it only affects
/// which experts are selected (never the gating weights), it is persistent state that rides the parameter vector,
/// and the options validate the update rate.
/// </summary>
public class AuxiliaryLossFreeLoadBalancingTests
{
    private const int InputSize = 6;
    private const int OutputSize = 3;

    private static IEngine Engine => AiDotNetEngine.Current;

    private static Tensor<double> RandomTensor(int[] shape, int seed, double scale = 1.0)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        return t;
    }

    private static (MixtureOfExpertsLayer<double> Layer, DenseLayer<double> Router, List<DenseLayer<double>> Experts)
        CreateMoe(int numExperts, int topK, int seed)
    {
        var experts = new List<DenseLayer<double>>();
        for (int e = 0; e < numExperts; e++)
            experts.Add(new DenseLayer<double>(OutputSize, new IdentityActivation<double>() as IActivationFunction<double>));
        var router = new DenseLayer<double>(numExperts, new IdentityActivation<double>() as IActivationFunction<double>);
        var layer = new MixtureOfExpertsLayer<double>(
            experts.Cast<ILayer<double>>().ToList(), router, new[] { InputSize }, new[] { OutputSize }, topK);

        var p = layer.GetParameters();
        var rng = RandomHelper.CreateSeededRandom(seed);
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.3;
        layer.SetParameters(p);
        return (layer, router, experts);
    }

    /// <summary>Skews the router so expert 0 wins every token: router bias +6 on expert 0, small weights.</summary>
    private static void SkewRouterTowardExpertZero(DenseLayer<double> router, int numExperts)
    {
        var p = router.GetParameters();
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length - numExperts; i++) span[i] *= 0.5;
        for (int e = 0; e < numExperts; e++) span[span.Length - numExperts + e] = e == 0 ? 6.0 : 0.0;
        router.SetParameters(p);
    }

    private static double[] TokenCounts(MixtureOfExpertsLayer<double> layer, int numExperts)
    {
        var diagnostics = layer.GetAuxiliaryLossDiagnostics();
        return Enumerable.Range(0, numExperts)
            .Select(e => double.Parse(diagnostics[$"expert_{e}_tokens"], CultureInfo.InvariantCulture))
            .ToArray();
    }

    [Fact]
    public void RoutingBias_MovesASkewedRouterTowardBalance()
    {
        const int numExperts = 4;
        const int batch = 32;
        var (layer, router, _) = CreateMoe(numExperts, topK: 1, seed: 5);
        SkewRouterTowardExpertZero(router, numExperts);
        layer.ConfigureAuxiliaryLossFreeLoadBalancing(0.05);
        layer.SetTrainingMode(true);
        var x = RandomTensor(new[] { batch, InputSize }, 7);

        _ = layer.Forward(x);
        var first = TokenCounts(layer, numExperts);
        Assert.True(first[0] >= batch * 0.75, $"Precondition: the router should favour expert 0, got [{string.Join(", ", first)}].");

        // Every token here prefers the same expert, so the whole batch moves together and each single step stays
        // lopsided; the balance the routing bias produces is over steps (DeepSeek-V3 balances load across training).
        var cumulative = new double[numExperts];
        for (int step = 0; step < 60; step++)
        {
            _ = layer.Forward(x);
            var counts = TokenCounts(layer, numExperts);
            if (step >= 20)
                for (int e = 0; e < numExperts; e++) cumulative[e] += counts[e];
        }

        double total = cumulative.Sum();
        double initialShare = first.Max() / batch;
        double lateShare = cumulative.Max() / total;
        Assert.True(lateShare < 0.5 * initialShare + 0.25,
            $"Load did not move toward balance: busiest expert's share {initialShare:F2} initially, {lateShare:F2} late "
            + $"(cumulative [{string.Join(", ", cumulative)}]).");
        Assert.All(cumulative, c => Assert.True(c > 0, "an expert was never selected"));

        var bias = layer.RouterBias;
        Assert.NotNull(bias);
        if (bias is null) return;
        Assert.Contains(Enumerable.Range(0, numExperts).Select(bias.GetFlat), v => v != 0.0);
    }

    [Fact]
    public void RoutingBias_UpdateFollowsTheSignRule()
    {
        var bias = new Tensor<double>(new[] { 3 });
        // Loads 3, 1, 2 (mean 2): expert 0 down, expert 1 up, expert 2 unchanged.
        var mask = new Tensor<double>(new double[]
        {
            1, 0, 0,
            1, 0, 0,
            1, 0, 0,
            0, 1, 0,
            0, 0, 1,
            0, 0, 1,
        }, new[] { 6, 3 });

        AuxiliaryLossFreeLoadBalancer.UpdateBias(Engine, bias, mask, 0.25);

        Assert.Equal(-0.25, bias.GetFlat(0), 12);
        Assert.Equal(0.25, bias.GetFlat(1), 12);
        Assert.Equal(0.0, bias.GetFlat(2), 12);
    }

    [Fact]
    public void RoutingBias_ChangesSelectionButNotTheGatingWeights()
    {
        const int numExperts = 3;
        var (layer, router, _) = CreateMoe(numExperts, topK: 2, seed: 11);
        layer.ConfigureAuxiliaryLossFreeLoadBalancing(0.001);
        layer.SetTrainingMode(false);
        var bias = layer.RouterBias;
        Assert.NotNull(bias);
        if (bias is null) return;
        var biasSpan = bias.AsWritableSpan();
        biasSpan[0] = -10.0; // expert 0 can never be selected; experts 1 and 2 always are
        bias.IncrementVersion();
        Engine.InvalidatePersistentTensor(bias);

        var x = RandomTensor(new[] { 8, InputSize }, 13);
        _ = layer.Forward(x);
        var weights = (Tensor<double>?)typeof(MixtureOfExpertsLayer<double>)
            .GetField("_lastRoutingWeights", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(layer);
        Assert.NotNull(weights);
        if (weights is null) return;

        router.SetTrainingMode(false);
        var logits = router.Forward(x);
        for (int r = 0; r < 8; r++)
        {
            var row = Enumerable.Range(0, numExperts).Select(e => logits.GetFlat(r * numExperts + e)).ToArray();
            double max = row.Max();
            var exp = row.Select(v => Math.Exp(v - max)).ToArray();
            double sum = exp.Sum();
            var probs = exp.Select(v => v / sum).ToArray();
            double kept = probs[1] + probs[2] + 1e-10;

            Assert.Equal(0.0, weights.GetFlat(r * numExperts), 12);
            Assert.Equal(probs[1] / kept, weights.GetFlat(r * numExperts + 1), 9);
            Assert.Equal(probs[2] / kept, weights.GetFlat(r * numExperts + 2), 9);
        }

        // Inference never moves the bias.
        Assert.Equal(new[] { -10.0, 0.0, 0.0 }, Enumerable.Range(0, numExperts).Select(bias.GetFlat).ToArray());
    }

    [Fact]
    public void RoutingBias_WhenEveryExpertIsSelected_LeavesTheOutputUnchanged()
    {
        const int numExperts = 3;
        var (reference, _, _) = CreateMoe(numExperts, topK: numExperts, seed: 19);
        var (biased, _, _) = CreateMoe(numExperts, topK: numExperts, seed: 19);
        biased.ConfigureAuxiliaryLossFreeLoadBalancing(0.001);
        var bias = biased.RouterBias;
        Assert.NotNull(bias);
        if (bias is null) return;
        var span = bias.AsWritableSpan();
        span[0] = 0.7; span[1] = -0.4; span[2] = 0.2;
        bias.IncrementVersion();
        reference.SetTrainingMode(false);
        biased.SetTrainingMode(false);

        var x = RandomTensor(new[] { 5, InputSize }, 23);
        var a = reference.Forward(x);
        var b = biased.Forward(x);
        for (int i = 0; i < a.Length; i++) Assert.Equal(a.GetFlat(i), b.GetFlat(i));
    }

    [Fact]
    public void Configure_AddsTheBiasToTheParameterVector_AndTurnsOffTheAuxiliaryLoss()
    {
        const int numExperts = 4;
        var experts = Enumerable.Range(0, numExperts)
            .Select(_ => (ILayer<double>)new DenseLayer<double>(OutputSize, new IdentityActivation<double>() as IActivationFunction<double>))
            .ToList();
        var router = new DenseLayer<double>(numExperts, new IdentityActivation<double>() as IActivationFunction<double>);
        var layer = new MixtureOfExpertsLayer<double>(experts, router, new[] { InputSize }, new[] { OutputSize }, topK: 2,
            useLoadBalancing: true);
        long before = layer.ParameterCount;
        Assert.True(layer.UseAuxiliaryLoss);
        Assert.False(layer.UsesAuxiliaryLossFreeLoadBalancing);
        Assert.False(layer.GetMetadata().ContainsKey("RouterBiasUpdateRate"));

        layer.ConfigureAuxiliaryLossFreeLoadBalancing(0.002);

        Assert.True(layer.UsesAuxiliaryLossFreeLoadBalancing);
        Assert.False(layer.UseAuxiliaryLoss);
        Assert.Equal(before + numExperts, layer.ParameterCount);
        Assert.Equal(layer.ParameterCount, layer.GetParameters().Length);
        Assert.Equal(0.002, double.Parse(layer.GetMetadata()["RouterBiasUpdateRate"], CultureInfo.InvariantCulture));
        Assert.Throws<ArgumentOutOfRangeException>(() => layer.ConfigureAuxiliaryLossFreeLoadBalancing(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => layer.ConfigureAuxiliaryLossFreeLoadBalancing(-1));
    }

    [Fact]
    public void TrainedBias_SurvivesLayerClone()
    {
        const int numExperts = 4;
        var (layer, router, _) = CreateMoe(numExperts, topK: 1, seed: 29);
        SkewRouterTowardExpertZero(router, numExperts);
        layer.ConfigureAuxiliaryLossFreeLoadBalancing(0.05);
        layer.SetTrainingMode(true);
        var x = RandomTensor(new[] { 16, InputSize }, 31);
        for (int i = 0; i < 5; i++) _ = layer.Forward(x);
        var bias = layer.RouterBias;
        Assert.NotNull(bias);
        if (bias is null) return;
        var trained = Enumerable.Range(0, numExperts).Select(bias.GetFlat).ToArray();
        Assert.Contains(trained, v => v != 0.0);

        var clone = (MixtureOfExpertsLayer<double>)layer.Clone();
        var cloneBias = clone.RouterBias;
        Assert.NotNull(cloneBias);
        if (cloneBias is null) return;
        Assert.Equal(trained, Enumerable.Range(0, numExperts).Select(cloneBias.GetFlat).ToArray());
        Assert.Equal(layer.ParameterCount, clone.ParameterCount);
    }

    [Theory]
    [InlineData(-0.001)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Options_Validate_RejectsAnInvalidRouterBiasUpdateRate(double rate)
    {
        var options = new MixtureOfExpertsOptions<double> { UseAuxiliaryLossFreeLoadBalancing = true, RouterBiasUpdateRate = rate };
        Assert.Throws<ArgumentOutOfRangeException>(() => options.Validate());
    }

    [Fact]
    public void Options_Defaults_MatchDeepSeekV3()
    {
        var options = new MixtureOfExpertsOptions<double>();
        Assert.False(options.UseAuxiliaryLossFreeLoadBalancing);
        Assert.Equal(0.001, options.RouterBiasUpdateRate);
        options.RouterBiasUpdateRate = 0.0;
        options.Validate();
    }
}
