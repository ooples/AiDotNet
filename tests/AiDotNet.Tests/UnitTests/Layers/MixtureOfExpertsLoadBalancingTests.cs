using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Layers;

/// <summary>
/// Regression tests for the Switch Transformer / GShard load-balancing loss of the mixture-of-experts layer
/// (issue #2944): P_i must come from the full router softmax, and the loss must reach the training objective.
/// </summary>
public class MixtureOfExpertsLoadBalancingTests
{
    private static Tensor<double> Input(int rows, int cols, double phase)
    {
        var x = new Tensor<double>(new[] { rows, cols });
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = 0.6 + 0.5 * Math.Sin(1.7 * i + phase);
        }

        return x;
    }

    [Theory(Timeout = 60000)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task ComputeAuxiliaryLoss_UsesFullRouterSoftmaxForP(int topK)
    {
        await Task.Yield();
        const int tokens = 6, features = 5, experts = 4;
        var expertLayers = Enumerable.Range(0, experts)
            .Select(_ => (ILayer<double>)new DenseLayer<double>(3, (IActivationFunction<double>)new TanhActivation<double>()))
            .ToList();
        var router = new DenseLayer<double>(experts, (IActivationFunction<double>)new IdentityActivation<double>());
        var moe = new MixtureOfExpertsLayer<double>(
            expertLayers, router, new[] { features }, new[] { 3 }, topK: topK, useLoadBalancing: true);
        moe.SetTrainingMode(false); // no gating noise: routing is the deterministic router softmax

        var x = Input(tokens, features, 0.3);
        moe.Forward(x);
        double actual = moe.ComputeAuxiliaryLoss();

        // Reference: N * sum_i f_i * P_i, f_i = (top-K assignments to i) / (T * K), P_i = mean_x softmax(router(x))_i.
        var logits = router.Forward(x);
        var f = new double[experts];
        var p = new double[experts];
        for (int t = 0; t < tokens; t++)
        {
            var row = Enumerable.Range(0, experts).Select(e => logits[t, e]).ToArray();
            double max = row.Max();
            var exp = row.Select(v => Math.Exp(v - max)).ToArray();
            double sum = exp.Sum();
            for (int e = 0; e < experts; e++) p[e] += exp[e] / sum / tokens;
            foreach (int e in Enumerable.Range(0, experts).OrderByDescending(e => row[e]).Take(topK))
            {
                f[e] += 1.0 / (tokens * topK);
            }
        }

        double expected = experts * Enumerable.Range(0, experts).Sum(e => f[e] * p[e]);
        Assert.Equal(expected, actual, 10);
    }

    private static MixtureOfExpertsNeuralNetwork<double> Make(bool loadBalancing, double weight) => new(
        new MixtureOfExpertsOptions<double>
        {
            InputDim = 6,
            OutputDim = 6,
            NumExperts = 4,
            TopK = 1,
            UseLoadBalancing = loadBalancing,
            LoadBalancingWeight = weight,
            Seed = 3,
        },
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 2));

    private static double MaxParameterDifference(bool lbA, double weightA, bool lbB, double weightB)
    {
        var a = Make(lbA, weightA);
        var b = Make(lbB, weightB);
        b.SetParameters(a.GetParameters());

        var x = Input(16, 6, 0.1);
        var y = new Tensor<double>(new[] { 16, 2 });
        for (int i = 0; i < y.Length; i++) y[i] = Math.Cos(0.9 * i);

        for (int step = 0; step < 3; step++)
        {
            a.Train(x, y);
            b.Train(x, y);
        }

        var pa = a.GetParameters();
        var pb = b.GetParameters();
        double maxDiff = 0;
        for (int i = 0; i < pa.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(pa[i] - pb[i]));
        return maxDiff;
    }

    [Fact(Timeout = 120000)]
    public async Task LoadBalancingLoss_ReachesTheTrainingObjective()
    {
        await Task.Yield();

        // Control: a zero weight must train exactly like load balancing off (same seed, same draws).
        Assert.Equal(0.0, MaxParameterDifference(true, 0.0, false, 0.0), 12);

        // A large weight must change training; before the fix the Switch loss never reached the objective.
        Assert.True(MaxParameterDifference(true, 1000.0, false, 0.0) > 1e-8);
    }

    [Fact(Timeout = 120000)]
    public async Task CompiledTraining_FollowsAChangedBalanceWeight()
    {
        await Task.Yield();
        var model = Make(loadBalancing: true, weight: 0.0);
        var layer = model.Layers.OfType<MixtureOfExpertsLayer<double>>().Single();
        var x = Input(16, 6, 0.1);
        var y = new Tensor<double>(new[] { 16, 2 });
        for (int i = 0; i < y.Length; i++) y[i] = Math.Cos(0.9 * i);

        for (int step = 0; step < 3; step++) model.Train(x, y);
        Assert.InRange(model.GetLastLoss(), 0.0, 1e3);

        // The balance loss is at least 0.1 for any routing of these rows; its weight now dominates the objective.
        layer.AuxiliaryLossWeight = 1e8;
        model.Train(x, y);
        Assert.True(model.GetLastLoss() > 1e7, $"loss {model.GetLastLoss()} does not contain the new weight");

        layer.UseAuxiliaryLoss = false;
        model.Train(x, y);
        Assert.InRange(model.GetLastLoss(), 0.0, 1e3);
        Assert.True(AiDotNet.Training.CompiledTapeTrainingStep<double>.GetFusedStepCount() > 0, "no compiled step ran");
    }
}
