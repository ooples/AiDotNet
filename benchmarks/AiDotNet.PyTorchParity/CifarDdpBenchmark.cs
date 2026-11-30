using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.PyTorchParity;

internal static class CifarDdpBenchmark
{
    private const int Pixels = 3 * 32 * 32;
    private sealed record Fixture(int LocalBatch, int Steps, int HeldOut, float LearningRate);

    internal static async Task RunAsync(string directory)
    {
        var fixture = JsonSerializer.Deserialize<Fixture>(File.ReadAllText(Path.Combine(directory, "fixture.json")))
                      ?? throw new InvalidDataException("Empty CIFAR-10 fixture.");
        var train = File.ReadAllBytes(Path.Combine(directory, "train.bin"));
        var test = File.ReadAllBytes(Path.Combine(directory, "test.bin"));
        int samples = checked(2 * fixture.LocalBatch * fixture.Steps);
        if (fixture.LocalBatch < 2 || fixture.Steps < 1 || fixture.HeldOut < 1 ||
            train.Length != samples * (Pixels + 1) || test.Length != fixture.HeldOut * (Pixels + 1))
            throw new InvalidDataException("CIFAR-10 data does not match the declared schedule.");
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("The checkpoint uses FP32-LE.");
        var training = new (Tensor<float> Image, Tensor<float> Label)[samples];
        for (int index = 0; index < samples; index++)
        {
            var label = new Tensor<float>(new[] { 10 });
            label[train[index * (Pixels + 1)]] = 1f;
            var image = new Tensor<float>(new[] { 3, 32, 32 }, new Vector<float>(Image(train, index)));
            training[index] = (image, label);
        }
        var session = Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2).Select(rank =>
            new InMemoryCommunicationBackend<float>(rank, 2, session)).ToArray();
        using var ready = new Barrier(2);
        try
        {
            await Task.WhenAll(backends.Select((backend, rank) => Task.Run(async () =>
            {
                var optimizer = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
                    new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                    {
                        InitialLearningRate = fixture.LearningRate, InitialMomentum = 0,
                        UseAdaptiveLearningRate = false, UseEarlyStopping = false, EnableGradientClipping = false,
                        MaxIterations = 1, BatchSize = fixture.LocalBatch,
                    });
                var architecture = new NeuralNetworkArchitecture<float>(inputType: InputType.ThreeDimensional,
                    taskType: NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 32,
                    inputDepth: 3, outputSize: 10);
                using var model = new ResNetNetwork<float>(architecture,
                    new ResNetConfiguration(ResNetVariant.ResNet18, 10, 32, 32), optimizer,
                    new CrossEntropyWithLogitsLoss<float>(), new ResNetOptions { Seed = 1369, MaxGradNorm = 0 });
                var initial = model.GetParameters().ToArray();
                string initialSha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(initial.AsSpan()))).ToLowerInvariant();
                if (rank == 0) WriteFloats(Path.Combine(directory, "initial.f32"), initial);
                var rows = new List<int>();
                var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(samples, (index, _) =>
                {
                    rows.Add(index);
                    return Task.FromResult(training[index]);
                }, batchSize: fixture.LocalBatch, prefetchCount: 1, numWorkers: 1);
                var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model).ConfigureOptimizer(optimizer).ConfigureDataLoader(loader)
                    .ConfigureGpuAcceleration(new GpuAccelerationConfig { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu })
                    .ConfigureDistributedTraining(backend, DistributedStrategy.DDP)
                    .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                        { Seed = 1369, MaxSteps = fixture.Steps });
                if (!ready.SignalAndWait(TimeSpan.FromMinutes(2))) throw new TimeoutException("ResNet-18 rank startup timed out.");
                long start = Stopwatch.GetTimestamp();
                await builder.BuildAsync();
                long end = Stopwatch.GetTimestamp();
                var prefix = Path.Combine(directory, $"aidotnet-{rank}");
                var weights = model.GetParameters().ToArray();
                string finalSha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(weights.AsSpan()))).ToLowerInvariant();
                if (rank == 0) WriteFloats(prefix + "-weights.f32", weights);
                var stats = model.Layers.OfType<BatchNormalizationLayer<float>>()
                    .SelectMany(bn => bn.GetRunningMean().ToArray().Concat(bn.GetRunningVariance().ToArray())).ToArray();
                WriteFloats(prefix + "-batchnorm.f32", stats);
                var images = Enumerable.Range(0, fixture.HeldOut).SelectMany(row => Image(test, row)).ToArray();
                var output = model.Predict(new Tensor<float>(new[] { fixture.HeldOut, 3, 32, 32 }, new Vector<float>(images)));
                WriteFloats(prefix + "-logits.f32", output.ToArray());
                File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(new { Rows = rows, TrainStartTicks = start,
                    TrainEndTicks = end, TicksPerSecond = Stopwatch.Frequency, InitialSha256 = initialSha256, FinalSha256 = finalSha256 }));
            })));
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }
    }

    private static float[] Image(byte[] records, int row)
    {
        var image = new float[Pixels];
        int offset = checked(row * (Pixels + 1) + 1);
        for (int i = 0; i < image.Length; i++) image[i] = records[offset + i] / 255f;
        return image;
    }

    private static void WriteFloats(string path, float[] values)
    {
        using var file = File.Create(path);
        file.Write(MemoryMarshal.AsBytes(values.AsSpan()));
    }
}
