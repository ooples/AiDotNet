using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// End-to-end <see cref="AiModelBuilder{T, TInput, TOutput}"/> tests for the attention-sink-free sigmoid gate
/// (<c>UseAttentionSinkFreeSigmoidGate</c> on <see cref="AttentionLayer{T}"/>, <see cref="GroupedQueryAttentionLayer{T}"/>
/// and <see cref="GatedDeltaProductLayer{T}"/>) and for auxiliary-loss-free load balancing on
/// <see cref="MixtureOfExpertsNeuralNetwork{T}"/>, through both the in-memory build pipeline and the streaming
/// training path, including a serialization round trip of the trained state.
/// </summary>
public class AttentionSinkFreeGateAndLossFreeBalancingFacadeTests
{
    private const int Seq = 3;
    private const int Dim = 8;
    private const int OutputDim = 2;
    private const int Samples = 16;
    private const int BatchSize = 4;

    public enum Kind { Attention, GroupedQuery, GatedDeltaProduct }

    private static ILayer<float> CreateGatedLayer(Kind kind) => CreateLayer(kind, gate: true);

    private static ILayer<float> CreateLayer(Kind kind, bool gate)
    {
        LayerBase<float> layer = kind switch
        {
            Kind.Attention => new AttentionLayer<float>(4, (IActivationFunction<float>?)null),
            Kind.GroupedQuery => new GroupedQueryAttentionLayer<float>(Seq, Dim, numHeads: 4, numKVHeads: 2),
            _ => new GatedDeltaProductLayer<float>(Seq, modelDimension: Dim, numHeads: 2, numHouseholders: 2),
        };
        ((IAttentionSinkFreeGatedLayer)layer).UseAttentionSinkFreeSigmoidGate = gate;
        // Resolve the layer from one [Seq, Dim] sample so its declared input shape is per-sample (24 features),
        // matching the network architecture, rather than whatever batched tensor first reaches it.
        _ = layer.Forward(new Tensor<float>(new[] { Seq, Dim }));
        return layer;
    }

    private static FeedForwardNeuralNetwork<float> CreateGatedNetwork(Kind kind) => CreateNetwork(kind, gate: true);

    private static FeedForwardNeuralNetwork<float> CreateNetwork(Kind kind, bool gate)
    {
        var layers = new List<ILayer<float>>
        {
            CreateLayer(kind, gate),
            new FlattenLayer<float>(),
            new DenseLayer<float>(OutputDim, new IdentityActivation<float>() as IActivationFunction<float>),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: Seq,
            inputWidth: Dim,
            outputSize: OutputDim,
            layers: layers);
        var model = new FeedForwardNeuralNetwork<float>(
            arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions());
        return model;
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> CreateAdam(int epochs) =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
        });

    private static (Tensor<float>[] X, Tensor<float>[] Y, Tensor<float> StackedX, Tensor<float> StackedY) SequenceData(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var xs = new Tensor<float>[Samples];
        var ys = new Tensor<float>[Samples];
        var sx = new Tensor<float>(new[] { Samples, Seq, Dim });
        var sy = new Tensor<float>(new[] { Samples, OutputDim });
        for (int n = 0; n < Samples; n++)
        {
            xs[n] = new Tensor<float>(new[] { Seq, Dim });
            ys[n] = new Tensor<float>(new[] { OutputDim });
            for (int s = 0; s < Seq; s++)
            {
                for (int d = 0; d < Dim; d++)
                {
                    float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                    xs[n][new[] { s, d }] = v;
                    sx[new[] { n, s, d }] = v;
                }
            }
            for (int o = 0; o < OutputDim; o++)
            {
                float t = (float)Math.Tanh(xs[n][new[] { 0, o }] + 0.5 * xs[n][new[] { Seq - 1, o + 1 }]) * 0.8f;
                ys[n][o] = t;
                sy[new[] { n, o }] = t;
            }
        }
        return (xs, ys, sx, sy);
    }

    private static double Mse(Tensor<float> pred, Tensor<float> target)
    {
        Assert.Equal(target.Length, pred.Length);
        double s = 0;
        for (int i = 0; i < pred.Length; i++)
        {
            double v = pred.GetFlat(i);
            Assert.False(double.IsNaN(v) || double.IsInfinity(v), "prediction is not finite");
            double d = v - target.GetFlat(i);
            s += d * d;
        }
        return s / pred.Length;
    }

    private static IAttentionSinkFreeGatedLayer GatedLayerOf(NeuralNetworkBase<float> model) =>
        model.Layers.OfType<IAttentionSinkFreeGatedLayer>().Single();

    // The weights training must move to show the gate itself trains (not only the downstream Dense layer). Attention
    // and GroupedQuery declare W_theta after every other parameter, so it is the tail of the layer's parameter vector
    // (its length is the parameter-count difference to an ungated layer). GatedDeltaProduct does not guarantee that
    // layout, so for it the gated layer's whole parameter vector is used.
    private static float[] GateWeightsOf(NeuralNetworkBase<float> model, Kind kind)
    {
        var layer = (ILayer<float>)GatedLayerOf(model);
        var all = layer.GetParameters().ToArray();
        if (kind == Kind.GatedDeltaProduct) return all;
        int gateCount = checked((int)(layer.ParameterCount - CreateLayer(kind, gate: false).ParameterCount));
        Assert.True(gateCount > 0, $"{kind}: the gate adds no parameters.");
        return all.Skip(all.Length - gateCount).ToArray();
    }

    private static void AssertChanged(float[] before, float[] after, string what)
    {
        Assert.Equal(before.Length, after.Length);
        double delta = 0;
        for (int i = 0; i < before.Length; i++) delta += Math.Abs(after[i] - before[i]);
        Assert.True(delta > 0, $"{what} did not change during training.");
    }

    [Theory(Timeout = 180000)]
    [InlineData(Kind.Attention)]
    [InlineData(Kind.GroupedQuery)]
    [InlineData(Kind.GatedDeltaProduct)]
    public async Task GatedLayer_InMemoryBuild_TrainsAndSurvivesSerialization(Kind kind)
    {
        var (_, _, sx, sy) = SequenceData(seed: 3);
        using var model = CreateGatedNetwork(kind);
        double before = Mse(model.Predict(sx), sy);
        var parametersBefore = model.GetParameters().ToArray();
        var gateBefore = GateWeightsOf(model, kind);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(CreateAdam(epochs: 40))
            .BuildAsync(sx, sy);

        var prediction = result.Predict(sx);
        double after = Mse(prediction, sy);
        Assert.True(after < before, $"{kind}: training did not reduce the MSE ({before:G6} -> {after:G6}).");
        Assert.True(GatedLayerOf(model).UseAttentionSinkFreeSigmoidGate);
        Assert.NotEqual(parametersBefore, model.GetParameters().ToArray());
        AssertChanged(gateBefore, GateWeightsOf(model, kind), $"{kind} gate weights");

        // Serialize and restore: the gate flag and its trained weights come back from the payload. For Attention and
        // GroupedQuery the destination starts with the gate OFF, so the flag must be restored from the payload rather
        // than inherited from the destination. (GatedDeltaProduct keeps the destination flag - a documented existing
        // limitation - so it restores into a gated destination.)
        var bytes = model.Serialize();
        using var restored = CreateNetwork(kind, gate: kind == Kind.GatedDeltaProduct);
        restored.Deserialize(bytes);
        Assert.True(GatedLayerOf(restored).UseAttentionSinkFreeSigmoidGate);
        Assert.Equal(model.GetParameterCount(), restored.GetParameterCount());
        var a = model.Predict(sx);
        var b = restored.Predict(sx);
        for (int i = 0; i < a.Length; i++) Assert.Equal(a.GetFlat(i), b.GetFlat(i), 5);
    }

    [Theory(Timeout = 180000)]
    [InlineData(Kind.Attention)]
    [InlineData(Kind.GroupedQuery)]
    [InlineData(Kind.GatedDeltaProduct)]
    public async Task GatedLayer_StreamingBuild_TrainsWithTheGate(Kind kind)
    {
        var (xs, ys, sx, sy) = SequenceData(seed: 5);
        using var model = CreateGatedNetwork(kind);
        double before = Mse(model.Predict(sx), sy);
        var gateBefore = GateWeightsOf(model, kind);
        model.StreamingTraining = StreamingTrainingMode.ForceOn;

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(CreateAdam(epochs: 25))
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                    Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7 })
            .BuildAsync();

        Assert.NotNull(result);
        Assert.Equal(StreamingTrainingMode.ForceOn, model.StreamingTraining);
        Assert.True(GatedLayerOf(model).UseAttentionSinkFreeSigmoidGate);
        double after = Mse(model.Predict(sx), sy);
        Assert.True(after < before, $"{kind}: streaming training did not reduce the MSE ({before:G6} -> {after:G6}).");
        AssertChanged(gateBefore, GateWeightsOf(model, kind), $"{kind} gate weights (streaming)");
    }

    // ── Auxiliary-loss-free load balancing on MixtureOfExpertsNeuralNetwork ─────────────────────────────

    private const int MoeInput = 6;
    private const int MoeOutput = 3;

    private static MixtureOfExpertsOptions<float> MoeOptions() => new()
    {
        NumExperts = 4,
        TopK = 1,
        InputDim = MoeInput,
        OutputDim = MoeOutput,
        HiddenExpansion = 2,
        UseLoadBalancing = true,
        UseAuxiliaryLossFreeLoadBalancing = true,
        RouterBiasUpdateRate = 0.01,
        Seed = 42,
    };

    private static MixtureOfExpertsNeuralNetwork<float> CreateMoe(MixtureOfExpertsOptions<float> options) =>
        new(options, new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: MoeInput,
            outputSize: MoeOutput),
            lossFunction: new MeanSquaredErrorLoss<float>());

    private static (Tensor<float>[] X, Tensor<float>[] Y, Tensor<float> StackedX, Tensor<float> StackedY) VectorData(int seed)
    {
        const int n = 32;
        var rng = RandomHelper.CreateSeededRandom(seed);
        var xs = new Tensor<float>[n];
        var ys = new Tensor<float>[n];
        var sx = new Tensor<float>(new[] { n, MoeInput });
        var sy = new Tensor<float>(new[] { n, MoeOutput });
        for (int i = 0; i < n; i++)
        {
            xs[i] = new Tensor<float>(new[] { MoeInput });
            ys[i] = new Tensor<float>(new[] { MoeOutput });
            for (int d = 0; d < MoeInput; d++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                xs[i][d] = v;
                sx[new[] { i, d }] = v;
            }
            for (int o = 0; o < MoeOutput; o++)
            {
                float t = (float)Math.Sin(xs[i][o] * 2.0 + xs[i][o + 3]) * 0.7f;
                ys[i][o] = t;
                sy[new[] { i, o }] = t;
            }
        }
        return (xs, ys, sx, sy);
    }

    /// <summary>MixtureOfExpertsNeuralNetwork predicts one [InputDim] sample at a time.</summary>
    private static double MoeMse(Func<Tensor<float>, Tensor<float>> predict, Tensor<float>[] xs, Tensor<float>[] ys)
    {
        double total = 0;
        for (int i = 0; i < xs.Length; i++) total += Mse(predict(xs[i]), ys[i]);
        return total / xs.Length;
    }

    private static MixtureOfExpertsLayer<float> MoeLayerOf(NeuralNetworkBase<float> model) =>
        model.Layers.OfType<MixtureOfExpertsLayer<float>>().Single();

    private static float[] BiasOf(MixtureOfExpertsLayer<float> layer)
    {
        var bias = layer.RouterBias;
        Assert.NotNull(bias);
        return bias is null ? Array.Empty<float>() : Enumerable.Range(0, bias.Length).Select(bias.GetFlat).ToArray();
    }

    [Fact]
    public void MoeNetwork_Options_ConfigureTheRoutingBiasAndTheSequenceWiseLoss()
    {
        using var model = CreateMoe(MoeOptions());
        var moe = MoeLayerOf(model);
        Assert.True(moe.UsesAuxiliaryLossFreeLoadBalancing);
        Assert.True(moe.UseAuxiliaryLoss); // the sequence-wise balance loss replaces the Switch-style one
        Assert.Equal(1e-4f, moe.AuxiliaryLossWeight, 6);
        Assert.Equal(0.01, moe.RouterBiasUpdateRate);
        Assert.All(BiasOf(moe), v => Assert.Equal(0f, v));

        var off = MoeOptions();
        off.UseAuxiliaryLossFreeLoadBalancing = false;
        using var plain = CreateMoe(off);
        Assert.False(MoeLayerOf(plain).UsesAuxiliaryLossFreeLoadBalancing);
        Assert.True(MoeLayerOf(plain).UseAuxiliaryLoss);
        Assert.Equal(plain.GetParameterCount() + off.NumExperts, model.GetParameterCount());
    }

    [Fact(Timeout = 180000)]
    public async Task MoeNetwork_InMemoryBuild_TrainsMovesTheBiasAndSerializesIt()
    {
        var (xs, ys, sx, sy) = VectorData(seed: 9);
        using var model = CreateMoe(MoeOptions());
        double before = MoeMse(model.Predict, xs, ys);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(CreateAdam(epochs: 30))
            .BuildAsync(sx, sy);

        double after = MoeMse(result.Predict, xs, ys);
        Assert.True(after < before, $"MoE training did not reduce the MSE ({before:G6} -> {after:G6}).");
        var trainedBias = BiasOf(MoeLayerOf(model));
        Assert.Contains(trainedBias, v => v != 0f);

        var bytes = model.Serialize();
        using var restored = CreateMoe(MoeOptions());
        restored.Deserialize(bytes);
        Assert.Equal(trainedBias, BiasOf(MoeLayerOf(restored)));
        Assert.Equal(MoeLayerOf(model).RouterBiasUpdateRate, MoeLayerOf(restored).RouterBiasUpdateRate);
        for (int n = 0; n < xs.Length; n++)
        {
            var a = model.Predict(xs[n]);
            var b = restored.Predict(xs[n]);
            for (int i = 0; i < a.Length; i++) Assert.Equal(a.GetFlat(i), b.GetFlat(i), 5);
        }
    }

    [Fact(Timeout = 180000)]
    public async Task MoeNetwork_StreamingBuild_TrainsAndMovesTheBias()
    {
        var (xs, ys, _, _) = VectorData(seed: 15);
        using var model = CreateMoe(MoeOptions());
        double before = MoeMse(model.Predict, xs, ys);
        model.StreamingTraining = StreamingTrainingMode.ForceOn;

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(CreateAdam(epochs: 20))
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                    xs.Length, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 3 })
            .BuildAsync();

        Assert.NotNull(result);
        Assert.Contains(BiasOf(MoeLayerOf(model)), v => v != 0f);
        double after = MoeMse(model.Predict, xs, ys);
        Assert.True(after < before, $"Streaming MoE training did not reduce the MSE ({before:G6} -> {after:G6}).");
    }
}
