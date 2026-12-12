using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diagnostics;

/// <summary>
/// The network-level loss-attribution probes against independent recomputations: a perturbation reaches the forward,
/// ignored targets are masked as the loss masks them, probability heads are scored as the loss scores them, sequence
/// outputs are stratified by position, double precision is kept, and the network is left exactly as it was.
/// </summary>
public class LossAttributionNetworkTests
{
    private const int In = 4;
    private const int Hidden = 6;
    private const int V = 3;

    private static FeedForwardNeuralNetwork<TNum> Net<TNum>(ILossFunction<TNum> loss, IActivationFunction<TNum> head)
    {
        var layers = new List<ILayer<TNum>>
        {
            new InputLayer<TNum>(In),
            new DenseLayer<TNum>(Hidden, activationFunction: new TanhActivation<TNum>()),
            new DenseLayer<TNum>(V, activationFunction: head),
        };
        var arch = new NeuralNetworkArchitecture<TNum>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: In, outputSize: V, layers: layers);
        return new FeedForwardNeuralNetwork<TNum>(arch, lossFunction: loss);
    }

    private static Tensor<float> Inputs(int n, int seed)
    {
        var rng = new Random(seed);
        var x = new Tensor<float>(new[] { n, In });
        for (int i = 0; i < n * In; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    private static Tensor<float> IndexTargets(int n, Func<int, float> value)
    {
        var y = new Tensor<float>(new[] { n });
        for (int i = 0; i < n; i++) y[i] = value(i);
        return y;
    }

    private static double LogSoftmaxNll(float[] row, int target)
    {
        double max = row.Max();
        double sum = row.Sum(v => Math.Exp(v - max));
        return max + Math.Log(sum) - row[target];
    }

    private static LossAttributionRequest Request(bool bitPlanes = false, int maxSamples = 64) => new()
    {
        TokenMetrics = true,
        WeightBitEntropy = true,
        BitPlaneSensitivity = bitPlanes,
        MaxLayers = 8,
        MaxEvalSamples = maxSamples,
        Seed = 3,
    };

    private static int Bits(float v) => BitConverter.ToInt32(BitConverter.GetBytes(v), 0);

    [Fact]
    public void Perturbation_ReachesTheForward_AndAnIrrelevantParameterChangesNothing()
    {
        using var net = Net<float>(new CrossEntropyWithLogitsLoss<float>(), new IdentityActivation<float>());
        var x = Inputs(24, seed: 1);
        _ = net.Predict(x);
        // Hidden layer all zero: tanh(0) = 0, so the output layer's weights see zero activations and only its bias
        // reaches the logits. Zeroing the hidden layer again, or flipping the sign of its +0 weights, is irrelevant.
        var p = net.GetParameters().ToArray();
        int hiddenCount = In * Hidden + Hidden;
        for (int i = 0; i < hiddenCount; i++) p[i] = 0f;
        p[p.Length - 3] = 1.5f;
        p[p.Length - 2] = -0.75f;
        p[p.Length - 1] = 0.25f;
        net.SetParameters(new Vector<float>(p));
        var y = IndexTargets(24, i => i % V);

        var report = net.ComputeLossAttribution(x, y, Request(bitPlanes: true));

        Assert.Null(report.Error);
        var ablations = Assert.IsAssignableFrom<IReadOnlyList<LayerAblationEntry>>(report.LayerAblations);
        var hidden = Assert.Single(ablations, a => a.LayerIndex == 1);
        var output = Assert.Single(ablations, a => a.LayerIndex == 2);
        Assert.Equal(0.0, hidden.DeltaNllNats);
        // The output layer zeroed: every logit is 0, so the NLL is exactly ln V; the baseline is not.
        Assert.Equal(Math.Log(V), output.AblatedNllNats, 6);
        Assert.NotEqual(Math.Log(V), output.BaselineNllNats, 3);

        var planes = Assert.IsAssignableFrom<IReadOnlyList<LayerBitPlaneSensitivity>>(report.BitPlaneSensitivities);
        var hiddenSign = Assert.Single(planes, l => l.LayerIndex == 1).Bits[15];
        var outputSign = Assert.Single(planes, l => l.LayerIndex == 2).Bits[15];
        Assert.Equal(0.0, hiddenSign.DeltaNllNats);
        Assert.NotEqual(0.0, outputSign.DeltaNllNats);

        var after = net.GetParameters().ToArray();
        for (int i = 0; i < p.Length; i++) Assert.Equal(Bits(p[i]), Bits(after[i]));
    }

    [Fact]
    public void PaddedAndOutOfRangeTargets_AreIgnoredAsTheLossIgnoresThem()
    {
        using var net = Net<float>(new CrossEntropyWithLogitsLoss<float>(), new IdentityActivation<float>());
        const int N = 20;
        var x = Inputs(N, seed: 2);
        // -1 padding, an index == V, and NaN are ignored; 1.4 rounds to class 1 as the loss rounds it.
        var y = IndexTargets(N, i => i % 5 == 0 ? -1f : i % 7 == 0 ? V : i == 3 ? float.NaN : i == 4 ? 1.4f : i % V);
        var logits = net.Predict(x).ToArray();

        var report = net.ComputeLossAttribution(x, y, Request());

        var tokens = Assert.IsType<TokenNllSummary>(report.TokenNll);
        int ignored = 0;
        double total = 0.0;
        for (int i = 0; i < N; i++)
        {
            float t = y[i];
            if (float.IsNaN(t) || Math.Round(t) < 0 || Math.Round(t) >= V) { ignored++; continue; }
            total += LogSoftmaxNll(logits.Skip(i * V).Take(V).ToArray(), (int)Math.Round(t));
        }

        Assert.Equal(ignored, tokens.IgnoredTokens);
        Assert.Equal(N - ignored, tokens.ScoredTokens);
        Assert.Equal(total / (N - ignored), tokens.MeanNllNats, 5);
        Assert.NotNull(report.LayerAblations);
        Assert.Contains(report.Notes, n => n.Contains("ignores"));

        // One-hot targets: an all-zero row is the ignored row.
        var oneHot = new Tensor<float>(new[] { N, V });
        for (int i = 0; i < N; i++)
            if (i % 4 != 0) oneHot[i * V + i % V] = 1f;
        var hotReport = net.ComputeLossAttribution(x, oneHot, Request());
        var hot = Assert.IsType<TokenNllSummary>(hotReport.TokenNll);
        Assert.Equal(5, hot.IgnoredTokens);
        Assert.Equal(15, hot.ScoredTokens);
    }

    [Fact]
    public void ProbabilityHead_IsScoredWithTheLossClamp_AndANonDistributionHeadIsRejectedWithoutNaN()
    {
        using var net = Net<float>(new CategoricalCrossEntropyLoss<float>(), new SoftmaxActivation<float>());
        const int N = 16;
        var x = Inputs(N, seed: 3);
        var y = IndexTargets(N, i => i % V);
        var probs = net.Predict(x).ToArray();

        var report = net.ComputeLossAttribution(x, y, Request(bitPlanes: true));

        var tokens = Assert.IsType<TokenNllSummary>(report.TokenNll);
        double expected = Enumerable.Range(0, N).Average(i => -Math.Log(Math.Max(1e-15, probs[i * V + i % V])));
        Assert.Equal(expected, tokens.MeanNllNats, 5);
        Assert.False(double.IsNaN(tokens.MeanNllNats));
        Assert.All(report.LayerAblations ?? Array.Empty<LayerAblationEntry>(), a => Assert.False(double.IsNaN(a.AblatedNllNats)));
        Assert.All(report.BitPlaneSensitivities ?? Array.Empty<LayerBitPlaneSensitivity>(),
            l => Assert.All(l.Bits, b => Assert.False(double.IsNaN(b.ProbedNllNats) || double.IsNaN(b.RefitNllNats))));

        // A probability loss on an identity head: rows are not distributions (negative values, sums != 1).
        using var raw = Net<float>(new CategoricalCrossEntropyLoss<float>(), new IdentityActivation<float>());
        var rawReport = raw.ComputeLossAttribution(x, y, Request());
        Assert.Null(rawReport.TokenNll);
        Assert.Null(rawReport.Error);
        Assert.Contains(rawReport.Notes, n => n.Contains("not probability distributions"));
    }

    [Fact]
    public void SequenceOutput_IsScoredPerPosition()
    {
        const int B = 5, S = 20, D = 4;
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(8, activationFunction: new TanhActivation<float>()),
            new DenseLayer<float>(V, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: S, inputWidth: D, outputSize: V, layers: layers);
        using var net = new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        var rng = new Random(4);
        var x = new Tensor<float>(new[] { B, S, D });
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var y = new Tensor<float>(new[] { B, S });
        for (int i = 0; i < y.Length; i++) y[i] = i % S == S - 1 ? -1f : (i * 7) % V; // last position padded
        var output = net.Predict(x);
        Assert.Equal(new[] { B, S, V }, output.Shape.ToArray());

        var report = net.ComputeLossAttribution(x, y, Request());

        var tokens = Assert.IsType<TokenNllSummary>(report.TokenNll);
        Assert.Equal(B, tokens.IgnoredTokens);
        Assert.Equal(B * (S - 1), tokens.ScoredTokens);
        var positions = Assert.IsAssignableFrom<IReadOnlyList<TokenStratificationEntry>>(report.ContextPositionBuckets);
        Assert.Equal(new[] { "position 0-15", "position 16-63" }, positions.Select(p => p.BucketLabel).ToArray());
        Assert.Equal(B * 16, positions[0].TokenCount);
        Assert.Equal(B * 3, positions[1].TokenCount);
        Assert.Equal(tokens.TotalNllNats, positions.Sum(p => p.MeanNll * p.TokenCount), 4);
    }

    [Fact]
    public void ModelState_IsUnchanged_ParametersModesAndPredictions()
    {
        var bn = new BatchNormalizationLayer<float>();
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(In),
            new DenseLayer<float>(Hidden, activationFunction: new ReLUActivation<float>()),
            bn,
            new DropoutLayer<float>(0.5),
            new DenseLayer<float>(V, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: In, outputSize: V, layers: layers);
        using var net = new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        var x = Inputs(12, seed: 5);
        var fixedInput = Inputs(3, seed: 6);
        var y = IndexTargets(12, i => i % V);
        var before = net.Predict(fixedInput).ToArray();
        var paramsBefore = net.GetParameters().ToArray();

        // Training mode with the batch norm deliberately frozen in eval mode.
        net.SetTrainingMode(true);
        bn.SetTrainingMode(false);
        var modesBefore = net.Layers.Select(l => ((LayerBase<float>)l).InTrainingMode).ToArray();
        bool netModeBefore = net.IsTrainingMode;

        var report = net.ComputeLossAttribution(x, y, Request(bitPlanes: true));

        Assert.Null(report.Error);
        Assert.Equal(netModeBefore, net.IsTrainingMode);
        Assert.Equal(modesBefore, net.Layers.Select(l => ((LayerBase<float>)l).InTrainingMode).ToArray());
        var paramsAfter = net.GetParameters().ToArray();
        Assert.Equal(paramsBefore.Select(Bits), paramsAfter.Select(Bits));
        var after = net.Predict(fixedInput).ToArray();
        Assert.Equal(before.Select(Bits), after.Select(Bits));
    }

    [Fact]
    public void AFailingProbe_IsRecorded_NotThrown_AndTheModelIsRestored()
    {
        using var net = Net<float>(new CrossEntropyWithLogitsLoss<float>(), new IdentityActivation<float>());
        var good = Inputs(4, seed: 7);
        _ = net.Predict(good);
        var paramsBefore = net.GetParameters().ToArray();
        var wrongWidth = new Tensor<float>(new[] { 4, In + 3 });

        var report = net.ComputeLossAttribution(wrongWidth, IndexTargets(4, i => i % V), Request());

        Assert.NotNull(report.Error);
        Assert.Null(report.TokenNll);
        Assert.NotNull(report.WeightBitEntropies);
        Assert.Equal(paramsBefore.Select(Bits), net.GetParameters().ToArray().Select(Bits));
    }

    [Fact]
    public void DoublePrecision_IsKeptEndToEnd()
    {
        using var net = Net<double>(new CrossEntropyWithLogitsLoss<double>(), new IdentityActivation<double>());
        const int N = 12;
        var rng = new Random(8);
        var x = new Tensor<double>(new[] { N, In });
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        var y = new Tensor<double>(new[] { N });
        for (int i = 0; i < N; i++) y[i] = i % V;
        var logits = net.Predict(x).ToArray();
        var paramsBefore = net.GetParameters().ToArray();

        var report = net.ComputeLossAttribution(x, y, Request(bitPlanes: true));

        var tokens = Assert.IsType<TokenNllSummary>(report.TokenNll);
        double expected = 0.0;
        for (int i = 0; i < N; i++)
        {
            var row = logits.Skip(i * V).Take(V).ToArray();
            double max = row.Max();
            expected += max + Math.Log(row.Sum(v => Math.Exp(v - max))) - row[i % V];
        }

        Assert.Equal(expected / N, tokens.MeanNllNats, 12);
        Assert.Equal(paramsBefore, net.GetParameters().ToArray());
        var entropies = Assert.IsAssignableFrom<IReadOnlyList<WeightBitEntropy>>(report.WeightBitEntropies);
        Assert.Equal(paramsBefore.Length, entropies.Sum(e => e.ParameterCount));
        Assert.Equal(2, report.BitPlaneSensitivities?.Count);
    }

    [Fact]
    public void LogitBudget_BoundsTheScoredRows()
    {
        using var net = Net<float>(new CrossEntropyWithLogitsLoss<float>(), new IdentityActivation<float>());
        var x = Inputs(40, seed: 9);
        var y = IndexTargets(40, i => i % V);
        var request = Request();
        request.MaxScoredLogits = 10 * V;
        request.BatchSize = 4;

        var report = net.ComputeLossAttribution(x, y, request);

        Assert.Equal(10, report.EvaluatedSamples);
        Assert.Equal(10, report.TokenNll?.ScoredTokens);
        Assert.Contains(report.Notes, n => n.Contains("budget"));
    }
}
