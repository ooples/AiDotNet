using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// End-to-end facade tests for <see cref="ValueResidualLayer{T}"/>, <see cref="EngramConditionalMemoryLayer{T}"/> and
/// <see cref="RecurrentDepthBlockLayer{T}"/>: each is placed in a neural network that is trained through
/// <c>new AiModelBuilder&lt;...&gt;().ConfigureModel(...).ConfigureOptimizer(...).BuildAsync()</c> on a tiny sequence
/// task, once through the in-memory pipeline and once through the streaming data-loader pipeline, and the training
/// loss must be finite and go down.
/// </summary>
[Collection("NonParallelIntegration")]
public class LatentAndMemoryLayersFacadeTests
{
    private const int Samples = 24;
    private const int SeqLen = 6;

    private static GpuAccelerationConfig CpuOnly() => new GpuAccelerationConfig
    {
        DeviceType = GpuDeviceType.CPU,
        UsageLevel = GpuUsageLevel.AlwaysCpu,
    };

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Adam(double lr, int iterations) =>
        new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = lr,
                MaxIterations = iterations,
                BatchSize = 8,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                Tolerance = 0.0,
            });

    private static FeedForwardNeuralNetwork<float> Network(
        List<ILayer<float>> layers, int features, int outputs,
        IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: SeqLen,
            inputWidth: features,
            outputSize: outputs,
            layers: layers);
        var network = new FeedForwardNeuralNetwork<float>(architecture, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>());
        _ = network.Predict(new Tensor<float>(new[] { 1, SeqLen, features }));
        return network;
    }

    private static double Mse(FeedForwardNeuralNetwork<float> model, Tensor<float> x, Tensor<float> y)
    {
        var prediction = model.Predict(x);
        Assert.Equal(y.Length, prediction.Length);
        double sum = 0;
        for (int i = 0; i < y.Length; i++)
        {
            double d = prediction[i] - y[i];
            Assert.False(double.IsNaN(d) || double.IsInfinity(d), $"Non-finite prediction at {i}.");
            sum += d * d;
        }

        return sum / y.Length;
    }

    private static Tensor<float> Row(Tensor<float> stacked, int index)
    {
        int per = stacked.Length / stacked.Shape[0];
        var shape = stacked.Shape.ToArray().Skip(1).ToArray();
        var row = new Tensor<float>(shape);
        for (int i = 0; i < per; i++) row[i] = stacked[index * per + i];
        return row;
    }

    private static async Task<(double Before, double After)> TrainAsync(
        Func<List<ILayer<float>>> layers, int features, Tensor<float> x, Tensor<float> y, bool streaming, double lr, int steps)
    {
        var optimizer = Adam(lr, steps);
        var model = Network(layers(), features, y.Shape[y.Shape.Length - 1], optimizer);
        double before = Mse(model, x, y);

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureGpuAcceleration(CpuOnly());
        if (streaming)
        {
            var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                sampleCount: Samples,
                sampleReader: (idx, _) => Task.FromResult((Row(x, idx), Row(y, idx))),
                batchSize: 8,
                prefetchCount: 1,
                numWorkers: 1);
            builder = builder.ConfigureDataLoader(loader,
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7, MaxSteps = steps });
        }
        else
        {
            builder = builder.ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y));
        }

        var result = await builder.BuildAsync();
        Assert.NotNull(result);
        double after = Mse(model, x, y);
        return (before, after);
    }

    // ---------------------------------------------------------------------------------------------
    // ValueResidualLayer: learn y = 0.2 · current + 1.3 · first from the packed [current ‖ first] input.
    // ---------------------------------------------------------------------------------------------

    private static (Tensor<float> X, Tensor<float> Y) ValueResidualData()
    {
        const int width = 4;
        var rng = new Random(11);
        var x = new Tensor<float>(new[] { Samples, SeqLen, 2 * width });
        var y = new Tensor<float>(new[] { Samples, SeqLen, width });
        for (int n = 0; n < Samples; n++)
            for (int t = 0; t < SeqLen; t++)
                for (int d = 0; d < width; d++)
                {
                    float current = (float)(rng.NextDouble() * 2 - 1);
                    float first = (float)(rng.NextDouble() * 2 - 1);
                    x[n, t, d] = current;
                    x[n, t, width + d] = first;
                    y[n, t, d] = 0.2f * current + 1.3f * first;
                }

        return (x, y);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ValueResidualLayer_TrainsThroughTheFacade(bool streaming)
    {
        var (x, y) = ValueResidualData();
        var (before, after) = await TrainAsync(
            () => new List<ILayer<float>> { new ValueResidualLayer<float>(4) }, 8, x, y, streaming, lr: 0.05, steps: 30);
        Assert.True(after < before, $"Loss did not go down: {before:R} -> {after:R} (streaming={streaming}).");
    }

    // ---------------------------------------------------------------------------------------------
    // Engram: predict whether the current token repeats the previous one, a pure bigram fact that the
    // hashed 2-gram memory can store directly. Packed input: 8 hidden features then the token id.
    // ---------------------------------------------------------------------------------------------

    private static (Tensor<float> X, Tensor<float> Y) EngramData()
    {
        const int hidden = 8;
        var rng = new Random(12);
        var x = new Tensor<float>(new[] { Samples, SeqLen, hidden + 1 });
        var y = new Tensor<float>(new[] { Samples, SeqLen, 1 });
        for (int n = 0; n < Samples; n++)
        {
            int previous = -1;
            for (int t = 0; t < SeqLen; t++)
            {
                int token = rng.Next(4);
                for (int d = 0; d < hidden; d++) x[n, t, d] = (float)(rng.NextDouble() * 0.2 - 0.1);
                x[n, t, hidden] = token;
                y[n, t, 0] = token == previous ? 1f : 0f;
                previous = token;
            }
        }

        return (x, y);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task EngramConditionalMemoryLayer_TrainsThroughTheFacade(bool streaming)
    {
        var (x, y) = EngramData();
        var (before, after) = await TrainAsync(
            () => new List<ILayer<float>>
            {
                new EngramConditionalMemoryLayer<float>(8, tableSize: 31, embeddingDimensionPerHead: 4),
                new DenseLayer<float>(outputSize: 1),
            },
            9, x, y, streaming, lr: 0.02, steps: 30);
        Assert.True(after < before, $"Loss did not go down: {before:R} -> {after:R} (streaming={streaming}).");
    }

    [Fact(Timeout = 120000)]
    public async Task EngramConditionalMemoryLayer_CompiledInference_UsesEachInputsOwnTokenIds()
    {
        await Task.Yield();
        // The hashed indices come from the token-id values on the host: a traced plan replayed for different token
        // ids of the same shape would return the traced batch's lookups. Compiled prediction must stay eager.
        var (x, _) = EngramData();
        var network = Network(
            new List<ILayer<float>>
            {
                new EngramConditionalMemoryLayer<float>(8, tableSize: 31, embeddingDimensionPerHead: 4),
                new DenseLayer<float>(outputSize: 1),
            },
            9, 1, Adam(0.01, 1));
        var first = Row(x, 0).Reshape(new[] { 1, SeqLen, 9 });
        var second = first.Clone();
        for (int t = 0; t < SeqLen; t++) second[0, t, 8] = (first[0, t, 8] + 1) % 4;

        Assert.False(network.CompileForward(first));
        var eagerFirst = network.Predict(first).ToArray();
        var eagerSecond = network.Predict(second).ToArray();
        Assert.NotEqual(eagerFirst, eagerSecond);
        Assert.Equal(eagerFirst, network.PredictCompiled(first).ToArray());
        Assert.Equal(eagerSecond, network.PredictCompiled(second).ToArray());
    }

    // ---------------------------------------------------------------------------------------------
    // RecurrentDepthBlockLayer: predict the causal running mean of the first feature.
    // ---------------------------------------------------------------------------------------------

    private static (Tensor<float> X, Tensor<float> Y) RecurrentDepthData()
    {
        const int width = 8;
        var rng = new Random(13);
        var x = new Tensor<float>(new[] { Samples, SeqLen, width });
        var y = new Tensor<float>(new[] { Samples, SeqLen, 1 });
        for (int n = 0; n < Samples; n++)
        {
            double running = 0;
            for (int t = 0; t < SeqLen; t++)
            {
                for (int d = 0; d < width; d++) x[n, t, d] = (float)(rng.NextDouble() * 2 - 1);
                running += x[n, t, 0];
                y[n, t, 0] = (float)(running / (t + 1));
            }
        }

        return (x, y);
    }

    [Theory(Timeout = 180000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RecurrentDepthBlockLayer_TrainsThroughTheFacade(bool streaming)
    {
        var (x, y) = RecurrentDepthData();
        var (before, after) = await TrainAsync(
            () => new List<ILayer<float>>
            {
                new RecurrentDepthBlockLayer<float>(8, headCount: 2, feedForwardDimension: 16,
                    meanIterations: 2, coreLayerCount: 1, backpropIterations: 2),
                new DenseLayer<float>(outputSize: 1),
            },
            8, x, y, streaming, lr: 0.01, steps: 30);
        Assert.True(after < before, $"Loss did not go down: {before:R} -> {after:R} (streaming={streaming}).");
    }
}
