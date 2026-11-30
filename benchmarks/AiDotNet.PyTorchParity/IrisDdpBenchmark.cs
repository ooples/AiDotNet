using System.Diagnostics;
using System.Text.Json;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.PyTorchParity;

internal static class IrisDdpBenchmark
{
    private sealed record Fixture(float[][] Features, int[] Labels, int[] Train, int[] Test, float[] Weights);
    private sealed record RankResult(int[] Rows, float[] Weights, float[] Logits,
        long TrainStartTicks, long TrainEndTicks, long TicksPerSecond);

    internal static async Task RunAsync(string fixturePath, string outputPath)
    {
        var fixture = JsonSerializer.Deserialize<Fixture>(File.ReadAllText(fixturePath))
            ?? throw new InvalidDataException("Empty Iris fixture.");
        string session = Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2)
            .Select(rank => new InMemoryCommunicationBackend<float>(rank, 2, session)).ToArray();
        using var ready = new Barrier(backends.Length);
        try
        {
            var ranks = await Task.WhenAll(backends.Select(backend => Task.Run(() => RunRankAsync(backend, fixture, ready))));
            File.WriteAllText(outputPath, JsonSerializer.Serialize(ranks));
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }
    }

    private static async Task<RankResult> RunRankAsync(InMemoryCommunicationBackend<float> backend, Fixture fixture, Barrier ready)
    {
        const int localBatch = 6;
        var optimizer = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.05,
                InitialMomentum = 0,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                EnableGradientClipping = false,
                MaxIterations = 1,
                BatchSize = localBatch,
            });
        var architecture = new NeuralNetworkArchitecture<float>(inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification, inputSize: 4, outputSize: 3,
            layers: new List<ILayer<float>> {
                new InputLayer<float>(4),
                new DenseLayer<float>(16, activationFunction: new ReLUActivation<float>()),
                new DenseLayer<float>(16, activationFunction: new ReLUActivation<float>()),
                new DenseLayer<float>(3, activationFunction: new IdentityActivation<float>()),
            });
        using var model = new FeedForwardNeuralNetwork<float>(architecture, optimizer: optimizer,
            lossFunction: new CrossEntropyWithLogitsLoss<float>());
        _ = model.Predict(new Tensor<float>(new[] { 1, 4 }));
        model.SetParameters(new Vector<float>(fixture.Weights));
        var rows = new List<int>();
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            fixture.Train.Length, (index, _) =>
            {
                int row = fixture.Train[index];
                rows.Add(row);
                var target = new Tensor<float>(new[] { 3 });
                target[fixture.Labels[row]] = 1f;
                return Task.FromResult((new Tensor<float>(new[] { 4 }, new Vector<float>(fixture.Features[row])), target));
            }, batchSize: localBatch, prefetchCount: 1, numWorkers: 1);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model).ConfigureOptimizer(optimizer).ConfigureDataLoader(loader)
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu })
            .ConfigureDistributedTraining(backend, DistributedStrategy.DDP)
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1369, MaxSteps = 10 });
        if (!ready.SignalAndWait(TimeSpan.FromSeconds(30)))
            throw new TimeoutException("The two Iris training workers did not reach the starting barrier.");
        long start = Stopwatch.GetTimestamp();
        await builder.BuildAsync();
        long end = Stopwatch.GetTimestamp();
        var evaluation = fixture.Test.SelectMany(row => fixture.Features[row]).ToArray();
        var logits = model.Predict(new Tensor<float>(new[] { fixture.Test.Length, 4 }, new Vector<float>(evaluation)));
        return new RankResult(rows.ToArray(), model.GetParameters().ToArray(), logits.ToArray(), start, end, Stopwatch.Frequency);
    }
}
