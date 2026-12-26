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
    // Seed (the held-out quality runs) fixes the initial weights and the data order; without it the runs keep the
    // architecture's default initialization and order seed 1369.
    private sealed record Fixture(int LocalBatch, int Steps, int HeldOut, float LearningRate, int? Seed = null);

    /// <summary>Held-out images per prediction call: 10,000 at once would hold several GB of activations. Inference
    /// outputs are per image, so this (like ddp_cifar.py's EVAL_CHUNK) bounds memory only; the two need not match.</summary>
    private const int PredictChunk = 500;

    internal static Task RunAsync(string directory) => TrainAsync(directory, probeStep: null);

    /// <summary>
    /// Measures one DDP update per scheduled step on the real training path, starting each step from the
    /// reference state the comparison supplies. Errors are measured on gradients rather than updated weights:
    /// an update is far smaller than one FP32 unit in the last place of most weights, so weight deltas would
    /// mostly record rounding of the stored weights.
    /// </summary>
    internal static async Task ProbeAsync(string directory)
    {
        var fixture = ReadFixture(directory);
        for (int step = 0; step < fixture.Steps; step++) await TrainAsync(directory, step);
    }

    private static Fixture ReadFixture(string directory) =>
        JsonSerializer.Deserialize<Fixture>(File.ReadAllText(Path.Combine(directory, "fixture.json")))
        ?? throw new InvalidDataException("Empty CIFAR-10 fixture.");

    private static async Task TrainAsync(string directory, int? probeStep)
    {
        var fixture = ReadFixture(directory);
        var train = File.ReadAllBytes(Path.Combine(directory, "train.bin"));
        var test = File.ReadAllBytes(Path.Combine(directory, "test.bin"));
        int total = checked(2 * fixture.LocalBatch * fixture.Steps);
        if (fixture.LocalBatch < 2 || fixture.Steps < 1 || fixture.HeldOut < 1 ||
            train.Length != total * (Pixels + 1) || test.Length != fixture.HeldOut * (Pixels + 1))
            throw new InvalidDataException("CIFAR-10 data does not match the declared schedule.");
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("The checkpoint uses FP32-LE.");
        // A probe trains one update, from the supplied state, on exactly the images the free run used for that step.
        int[] rowsInUse = Enumerable.Range(0, total).ToArray();
        float[]? state = null;
        if (probeStep is int k)
        {
            var schedule = JsonSerializer.Deserialize<int[][]>(File.ReadAllText(Path.Combine(directory, "schedule.json")))
                           ?? throw new InvalidDataException("Empty CIFAR-10 schedule.");
            rowsInUse = schedule.SelectMany(rank => rank.Skip(k * fixture.LocalBatch).Take(fixture.LocalBatch))
                .OrderBy(row => row).ToArray();
            state = ReadFloats(Path.Combine(directory, $"probe-state-{k}.f32"));
        }
        int samples = rowsInUse.Length;
        // Decoded before the timed region, so training time excludes image decoding.
        var training = new (Tensor<float> Image, Tensor<float> Label)[samples];
        for (int index = 0; index < samples; index++)
        {
            int row = rowsInUse[index];
            var label = new Tensor<float>(new[] { 10 });
            label[train[row * (Pixels + 1)]] = 1f;
            training[index] = (new Tensor<float>(new[] { 3, 32, 32 }, new Vector<float>(Image(train, row))), label);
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
                        InitialLearningRate = fixture.LearningRate,
                        InitialMomentum = 0,
                        UseAdaptiveLearningRate = false,
                        UseEarlyStopping = false,
                        EnableGradientClipping = false,
                        MaxIterations = 1,
                        BatchSize = fixture.LocalBatch,
                    });
                var architecture = new NeuralNetworkArchitecture<float>(inputType: InputType.ThreeDimensional,
                    taskType: NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 32,
                    inputDepth: 3, outputSize: 10);
                if (fixture.Seed is int seeded) architecture.RandomSeed = seeded;
                int seed = fixture.Seed ?? 1369;
                using var model = new GradientRetainingResNet(architecture, optimizer, seed);
                if (state is not null)
                {
                    if (state.Length != model.ParameterCount)
                        throw new InvalidDataException($"Probe state has {state.Length} values; the model has {model.ParameterCount}.");
                    model.SetParameters(new Vector<float>(state));
                }
                var initial = model.GetParameters().ToArray();
                string initialSha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(initial.AsSpan()))).ToLowerInvariant();
                if (rank == 0 && probeStep is null) WriteFloats(Path.Combine(directory, "initial.f32"), initial);
                var rows = new List<int>();
                var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(samples, (index, _) =>
                {
                    rows.Add(rowsInUse[index]);
                    return Task.FromResult(training[index]);
                }, batchSize: fixture.LocalBatch, prefetchCount: 1, numWorkers: 1);
                var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model).ConfigureOptimizer(optimizer).ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    { Seed = seed, MaxSteps = probeStep is null ? fixture.Steps : 1 })
                    .ConfigureGpuAcceleration(new GpuAccelerationConfig { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu })
                    .ConfigureDistributedTraining(backend, DistributedStrategy.DDP);
                if (!ready.SignalAndWait(TimeSpan.FromMinutes(2))) throw new TimeoutException("ResNet-18 rank startup timed out.");
                long start = Stopwatch.GetTimestamp();
                await builder.BuildAsync();
                long end = Stopwatch.GetTimestamp();
                if (probeStep is int step)
                {
                    var probe = Path.Combine(directory, $"aidotnet-probe-{step}-{rank}");
                    WriteFloats(probe + "-gradients.f32", model.GetParameterGradients().ToArray());
                    File.WriteAllText(probe + ".json", JsonSerializer.Serialize(new { Rows = rows, InitialSha256 = initialSha256 }));
                    // The comparison's FP64 reference replays this rank's own discrete decisions (ReLU signs and
                    // max-pool winners), which follow from its FP32 BatchNorm outputs; a near-tie that rounding
                    // resolves the other way is then not counted as arithmetic error.
                    model.SetParameters(new Vector<float>(state!));
                    model.SetTrainingMode(true);
                    var batch = new Tensor<float>(new[] { rows.Count, 3, 32, 32 },
                        new Vector<float>(rows.SelectMany(row => Image(train, row)).ToArray()));
                    using var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<float>();
                    model.ForwardForTraining(batch);
                    WriteFloats(probe + "-batchnorm-outputs.f32", trace.Calls
                        .Where(call => call.Layer is BatchNormalizationLayer<float> && call.Output is not null)
                        .SelectMany(call => call.Output!.ToArray()).ToArray());
                    return;
                }
                var prefix = Path.Combine(directory, $"aidotnet-{rank}");
                var weights = model.GetParameters().ToArray();
                string finalSha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(weights.AsSpan()))).ToLowerInvariant();
                if (rank == 0) WriteFloats(prefix + "-weights.f32", weights);
                var stats = model.Layers.OfType<BatchNormalizationLayer<float>>()
                    .SelectMany(bn => bn.GetRunningMean().ToArray().Concat(bn.GetRunningVariance().ToArray())).ToArray();
                WriteFloats(prefix + "-batchnorm.f32", stats);
                var logits = new float[fixture.HeldOut * 10];
                for (int first = 0; first < fixture.HeldOut; first += PredictChunk)
                {
                    int count = Math.Min(PredictChunk, fixture.HeldOut - first);
                    // A fresh array per chunk: the tensor may keep the one it is given.
                    var images = new float[count * Pixels];
                    for (int row = 0; row < count; row++) FillImage(test, first + row, images.AsSpan(row * Pixels, Pixels));
                    var output = model.Predict(new Tensor<float>(new[] { count, 3, 32, 32 }, new Vector<float>(images)));
                    if (output.Length != count * 10)
                        throw new InvalidDataException($"Rank {rank}: prediction for held-out images {first}..{first + count - 1} " +
                            $"gave {output.Length} logits; expected {count * 10} ({prefix}).");
                    output.CopyTo(logits.AsSpan(first * 10, count * 10));
                }
                WriteFloats(prefix + "-logits.f32", logits);
                File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(new
                {
                    Rows = rows,
                    TrainStartTicks = start,
                    TrainEndTicks = end,
                    TicksPerSecond = Stopwatch.Frequency,
                    InitialSha256 = initialSha256,
                    FinalSha256 = finalSha256
                }));
            })));
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }
    }

    /// <summary>ResNet-18 that keeps the last step's averaged gradients, which the default size cap drops at 11M parameters.</summary>
    private sealed class GradientRetainingResNet : ResNetNetwork<float>
    {
        public GradientRetainingResNet(NeuralNetworkArchitecture<float> architecture,
            StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>> optimizer, int seed)
            : base(architecture, optimizer, new CrossEntropyWithLogitsLoss<float>(),
                new ResNetOptions { Variant = ResNetVariant.ResNet18, NumClasses = 10, InputHeight = 32, InputWidth = 32, Seed = seed, MaxGradNorm = 0 })
        {
        }

        protected override long MaxRetainedGradientScalars => long.MaxValue;
    }

    private static float[] Image(byte[] records, int row)
    {
        var image = new float[Pixels];
        FillImage(records, row, image);
        return image;
    }

    private static void FillImage(byte[] records, int row, Span<float> image)
    {
        int offset = checked(row * (Pixels + 1) + 1);
        for (int i = 0; i < image.Length; i++) image[i] = records[offset + i] / 255f;
    }

    private static float[] ReadFloats(string path)
    {
        var bytes = File.ReadAllBytes(path);
        if (bytes.Length % sizeof(float) != 0) throw new InvalidDataException($"{path} is not an FP32 array.");
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    private static void WriteFloats(string path, float[] values)
    {
        using var file = File.Create(path);
        file.Write(MemoryMarshal.AsBytes(values.AsSpan()));
    }
}
