using System.Diagnostics;
using System.Runtime.InteropServices;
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
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.PyTorchParity;

internal static class LanguageModelDdpBenchmark
{
    private sealed record Fixture(int Vocabulary, int Hidden, int Sequence, int LocalBatch, int Steps,
        int[] TrainTokens, int[] ValidationTokens, float LearningRate);

    internal static async Task RunAsync(string directory, bool transformer, int? processRank = null, int masterPort = 0, bool useCuda = false)
    {
        var fixture = JsonSerializer.Deserialize<Fixture>(File.ReadAllText(Path.Combine(directory, "fixture.json")))
            ?? throw new InvalidDataException("Empty language model fixture.");
        int samples = checked(fixture.LocalBatch * 2 * fixture.Steps);
        if (fixture.TrainTokens.Length != checked(samples * fixture.Sequence + 1) ||
            fixture.ValidationTokens.Length < fixture.Sequence + 1 ||
            (fixture.ValidationTokens.Length - 1) % fixture.Sequence != 0)
            throw new InvalidDataException("Invalid language model window count.");
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Expected little-endian FP32.");
        var initial = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(directory, "initial.f32"))).ToArray();
        var tokens = Array.ConvertAll(fixture.TrainTokens, token => (float)token);
        Tensor<float> Window(int offset) => new(new[] { fixture.Sequence },
            new Vector<float>(tokens[offset..(offset + fixture.Sequence)]));
        var training = new (Tensor<float> Input, Tensor<float> Target)[samples];
        for (int index = 0; index < samples; index++)
        {
            int start = index * fixture.Sequence;
            training[index] = (Window(start), Window(start + 1));
        }
        var session = Guid.NewGuid().ToString("N");
        ICommunicationBackend<float>[] backends = processRank is int workerRank
            ? new ICommunicationBackend<float>[] { new GlooCommunicationBackend<float>(workerRank, 2)
                { MasterAddress = "127.0.0.1", MasterPort = masterPort } }
            : Enumerable.Range(0, 2).Select(rank => new InMemoryCommunicationBackend<float>(rank, 2, session)).ToArray();
        using var ready = new Barrier(2);
        try
        {
            await Task.WhenAll(backends.Select(backend => Task.Run(async () =>
            {
                int rank = backend.Rank;
                var cuda = useCuda ? new CudaTrainingDevice() : null;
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
                var architecture = new NeuralNetworkArchitecture<float>(inputType: InputType.OneDimensional,
                    taskType: NeuralNetworkTaskType.MultiClassClassification, inputSize: fixture.Sequence,
                    outputSize: fixture.Vocabulary, layers: Layers(fixture, transformer));
                using var model = new FeedForwardNeuralNetwork<float>(architecture, optimizer: optimizer,
                    lossFunction: new CrossEntropyWithLogitsLoss<float>(classAxis: -1),
                    options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = 0 });
                _ = model.Predict(new Tensor<float>(new[] { 1, fixture.Sequence }));
                model.SetParameters(new Vector<float>(initial));
                var rows = new List<int>();
                var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(samples, (index, _) =>
                {
                    rows.Add(index);
                    return Task.FromResult(training[index]);
                }, batchSize: fixture.LocalBatch, prefetchCount: 1, numWorkers: 1);
                var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model).ConfigureOptimizer(optimizer).ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    { Seed = 1369, MaxSteps = fixture.Steps })
                    .ConfigureGpuAcceleration(cuda is null
                        ? new GpuAccelerationConfig { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu }
                        : new GpuAccelerationConfig { DeviceType = GpuDeviceType.CUDA, UsageLevel = GpuUsageLevel.AlwaysGpu, EnableGpuPersistence = true })
                    .ConfigureDistributedTraining(backend, DistributedStrategy.DDP);
                if (processRank.HasValue)
                {
                    backend.Initialize();
                    if (cuda is not null) BenchStats.SynchronizeDevice();
                    backend.Barrier();
                }
                else if (!ready.SignalAndWait(TimeSpan.FromSeconds(45))) throw new TimeoutException("Language model rank startup timed out.");
                long initialLaunches = cuda?.LaunchCount ?? 0;
                long start = Stopwatch.GetTimestamp();
                await builder.BuildAsync();
                if (cuda is not null) BenchStats.SynchronizeDevice();
                long end = Stopwatch.GetTimestamp();
                long trainingLaunches = (cuda?.LaunchCount ?? 0) - initialLaunches;
                if (cuda is not null && trainingLaunches <= 0)
                    throw new InvalidOperationException("The training interval dispatched no CUDA kernels.");
                var inputs = Array.ConvertAll(fixture.ValidationTokens[..^1], x => (float)x);
                var output = model.Predict(new Tensor<float>(new[] { inputs.Length / fixture.Sequence, fixture.Sequence },
                    new Vector<float>(inputs)));
                bool deviceOutput = output.IsGpuResident || output.HasPendingGpuData;
                if (cuda is not null && !deviceOutput)
                    throw new InvalidOperationException("Held-out logits have no device storage or pending device result.");
                var logits = output.ToArray();
                if (transformer)
                {
                    var altered = (float[])inputs.Clone();
                    for (int last = fixture.Sequence - 1; last < altered.Length; last += fixture.Sequence)
                        altered[last] = ((int)altered[last] + 1) % fixture.Vocabulary;
                    var changed = model.Predict(new Tensor<float>(new[] { inputs.Length / fixture.Sequence, fixture.Sequence },
                        new Vector<float>(altered))).ToArray();
                    for (int row = 0; row < inputs.Length; row += fixture.Sequence)
                    {
                        int offset = row * fixture.Vocabulary;
                        int length = (fixture.Sequence - 1) * fixture.Vocabulary;
                        if (!logits.AsSpan(offset, length).SequenceEqual(changed.AsSpan(offset, length)))
                            throw new InvalidDataException("A future token changed earlier Transformer predictions.");
                    }
                }
                var prefix = Path.Combine(directory, $"aidotnet-{rank}");
                File.WriteAllBytes(prefix + "-weights.f32", MemoryMarshal.AsBytes(model.GetParameters().ToArray().AsSpan()).ToArray());
                File.WriteAllBytes(prefix + "-logits.f32", MemoryMarshal.AsBytes(logits.AsSpan()).ToArray());
                File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(new
                {
                    Rows = rows,
                    TrainStartTicks = start,
                    TrainEndTicks = end,
                    TicksPerSecond = Stopwatch.Frequency,
                    Rank = rank,
                    ProcessId = Environment.ProcessId,
                    CudaUuid = cuda?.Uuid,
                    TrainingKernelLaunches = trainingLaunches,
                    DeviceOutput = deviceOutput
                }));
            })));
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }
    }
    private static List<ILayer<float>> Layers(Fixture fixture, bool transformer)
    {
        int hidden = fixture.Hidden;
        var layers = new List<ILayer<float>> { new EmbeddingLayer<float>(fixture.Vocabulary, hidden) };
        if (transformer)
        {
            const int heads = 2;
            if (hidden % heads != 0) throw new InvalidDataException("The transformer width must be divisible by two.");
            layers.Add(new PositionalEncodingLayer<float>(fixture.Sequence, hidden));
            for (int i = 0; i < 6; i++)
            {
                var attention = new MultiHeadAttentionLayer<float>(heads, hidden / heads) { UseCausalMask = true };
                layers.Add(new PreLNTransformerBlock<float>(hidden, 2 * hidden, attention, new ReLUActivation<float>()));
            }
        }
        else
        {
            layers.Add(new LSTMLayer<float>(hidden));
            layers.Add(new LSTMLayer<float>(hidden));
        }
        layers.Add(new DenseLayer<float>(fixture.Vocabulary, activationFunction: new IdentityActivation<float>()));
        return layers;
    }
}
