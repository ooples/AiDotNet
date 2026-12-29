using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A fused-plan optimizer state too large for one array (AdamW's two moments pass 2 GB at about 268M parameters) is
/// checkpointed beside the optimizer payload and resumed exactly. The inline limit is lowered for the test's own flow so
/// a small model takes the same path without allocating gigabytes.
/// </summary>
public class LargeFusedOptimizerCheckpointTests : IDisposable
{
    private const int InDim = 4;
    private const int N = 40;
    private const int BatchSize = 4;
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidotnet-large-fused-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact(Timeout = 180000)]
    public async Task FusedStateOverTheInlineLimit_GoesToItsOwnSidecar_AndResumesExactly()
    {
        await Task.Yield();
        var init = InitialWeights();
        var straight = await Train(25, resume: false, Checkpoints("straight", saveEvery: 1000), init);

        using (OutOfBandFusedPlanState.OverrideInlineLimit(1))
        {
            var stopped = await Train(13, resume: true, Checkpoints("resumed", saveEvery: 4), init);
            Assert.True(MaxAbsDiff(stopped.Model.GetParameters(), straight.Model.GetParameters()) > 1e-3,
                "the stop point must differ from the end point, or the equality below proves nothing");

            // The state left the optimizer payload: every checkpoint has its fused sidecar, and the JSON records its length.
            var dir = Path.Combine(_root, "resumed");
            var jsons = Directory.GetFiles(dir, "checkpoint_*.json");
            Assert.NotEmpty(jsons);
            foreach (var json in jsons)
            {
                var fused = json + ".optfused";
                Assert.True(File.Exists(fused), $"no fused-state sidecar beside {Path.GetFileName(json)}");
                var recorded = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(json))
                    .SelectToken("OptimizerState.OutOfBandFusedStateLengthBytes");
                Assert.NotNull(recorded);
                Assert.Equal(new FileInfo(fused).Length, recorded?.ToObject<long>());
            }

            var scrambled = new Vector<float>(Enumerable.Repeat(0.123f, init.Length).ToArray());
            var resumed = await Train(25, resume: true, Checkpoints("resumed", saveEvery: 4), scrambled);
            Assert.True(MaxAbsDiff(resumed.Model.GetParameters(), straight.Model.GetParameters()) == 0.0,
                "resumed run diverged from the uninterrupted run by " +
                $"{MaxAbsDiff(resumed.Model.GetParameters(), straight.Model.GetParameters())}");
        }
    }

    [Fact(Timeout = 180000)]
    public async Task FusedStateUnderTheInlineLimit_StaysInsideTheOptimizerPayload()
    {
        await Task.Yield();
        await Train(5, resume: false, Checkpoints("inline", saveEvery: 4), InitialWeights());
        var dir = Path.Combine(_root, "inline");
        Assert.NotEmpty(Directory.GetFiles(dir, "checkpoint_*.json"));
        Assert.Empty(Directory.GetFiles(dir, "*.optfused"));
    }

    [Fact(Timeout = 180000)]
    public async Task FusedAndMomentBlocks_BothOverTheLimit_ShareOneSidecar_AndRestore()
    {
        await Task.Yield();
        using (OutOfBandFusedPlanState.OverrideInlineLimit(1))
            await Train(5, resume: false, Checkpoints("two-blocks", saveEvery: 4), InitialWeights());

        var dir = Path.Combine(_root, "two-blocks");
        var json = Directory.GetFiles(dir, "checkpoint_*.json").OrderBy(File.GetLastWriteTimeUtc).Last();
        var state = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(json)).SelectToken("OptimizerState");
        Assert.NotNull(state);
        var lengths = (state?.Value<string>("OutOfBandStateBlockLengthsBytes") ?? string.Empty)
            .Split(',').Select(long.Parse).ToArray();
        // The moment table goes first (block 0), then the fused-plan state (block 1); together they are the sidecar.
        Assert.Equal(2, lengths.Length);
        Assert.Equal(new FileInfo(json + ".optfused").Length, lengths.Sum());
        Assert.Equal(lengths.Sum(), state?.Value<long>("OutOfBandFusedStateLengthBytes"));

        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var latest = manager.LoadLatestCheckpoint();
        Assert.NotNull(latest);
        Assert.Equal(lengths, latest.OutOfBandOptimizerBlocks?.Select(block => block.Length).ToArray());
        Assert.True(latest.TryRestoreOptimizer(Optimizer(epochs: 100)));
    }

    [Fact(Timeout = 180000)]
    public async Task OnlyTheFusedStateOverTheLimit_IsWrittenAsTheSingleBlockSidecarEarlierVersionsRead()
    {
        await Task.Yield();
        // Between the (empty) eager moment table and the fused state: only the fused state leaves the payload, as the
        // one block it was before blocks could be several, with no block list in the JSON.
        using (OutOfBandFusedPlanState.OverrideInlineLimit(256))
            await Train(5, resume: false, Checkpoints("one-block", saveEvery: 4), InitialWeights());

        var dir = Path.Combine(_root, "one-block");
        var json = Directory.GetFiles(dir, "checkpoint_*.json").OrderBy(File.GetLastWriteTimeUtc).Last();
        var state = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(json)).SelectToken("OptimizerState");
        Assert.NotNull(state);
        Assert.Null(state?["OutOfBandStateBlockLengthsBytes"]);
        Assert.Equal(new FileInfo(json + ".optfused").Length, state?.Value<long>("OutOfBandFusedStateLengthBytes"));

        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var latest = manager.LoadLatestCheckpoint();
        Assert.NotNull(latest);
        Assert.Single(latest.OutOfBandOptimizerBlocks ?? Array.Empty<FusedPlanStateBuffer>());
        Assert.True(latest.TryRestoreOptimizer(Optimizer(epochs: 100)));
    }

    [Fact(Timeout = 180000)]
    public async Task CheckpointMissingItsFusedSidecar_FailsToLoad_NamingTheFile()
    {
        await Task.Yield();
        using (OutOfBandFusedPlanState.OverrideInlineLimit(1))
            await Train(5, resume: false, Checkpoints("missing", saveEvery: 4), InitialWeights());

        var dir = Path.Combine(_root, "missing");
        foreach (var fused in Directory.GetFiles(dir, "*.optfused")) File.Delete(fused);
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var ex = Assert.Throws<FileNotFoundException>(() => manager.LoadLatestCheckpoint());
        Assert.Contains(".optfused", ex.Message);
    }

    [Fact(Timeout = 180000)]
    public async Task DeletingTheCheckpoint_RemovesItsFusedSidecar()
    {
        await Task.Yield();
        using (OutOfBandFusedPlanState.OverrideInlineLimit(1))
            await Train(5, resume: false, Checkpoints("delete", saveEvery: 4), InitialWeights());

        var dir = Path.Combine(_root, "delete");
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(dir);
        var latest = manager.LoadLatestCheckpoint();
        Assert.NotNull(latest);
        manager.DeleteCheckpoint(latest.CheckpointId);
        Assert.False(File.Exists(Path.Combine(dir, $"checkpoint_{latest.CheckpointId}.json.optfused")),
            "deleting the checkpoint left its fused-state sidecar");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(65535)]
    [InlineData(65536)]
    [InlineData(65537)]
    [InlineData(FusedPlanStateBuffer.ChunkSize - 1)]
    [InlineData(FusedPlanStateBuffer.ChunkSize)]
    [InlineData(FusedPlanStateBuffer.ChunkSize + 3)]
    public void StateBuffer_RoundTripsAcrossChunkBoundaries(int length)
    {
        var bytes = new byte[length];
        for (int i = 0; i < length; i++) bytes[i] = (byte)(i * 31 + 7);

        var buffer = FusedPlanStateBuffer.FromBytes(bytes);
        Assert.Equal(length, buffer.Length);
        Assert.Equal(bytes, buffer.ToArray());

        using var copy = new MemoryStream();
        buffer.CopyTo(copy);
        Assert.Equal(bytes, copy.ToArray());

        using var source = new MemoryStream(bytes);
        Assert.Equal(bytes, FusedPlanStateBuffer.ReadFrom(source, length).ToArray());

        if (length > 2)
        {
            using var view = buffer.OpenRead();
            view.Seek(-2, SeekOrigin.End);
            var tail = new byte[4];
            Assert.Equal(2, view.Read(tail, 0, tail.Length));
            Assert.Equal(bytes[length - 2], tail[0]);
            Assert.Equal(bytes[length - 1], tail[1]);
        }
    }

    [Fact]
    public void StateBuffer_MixedWritesAndIndependentReadsPreserveBytesAcrossPagesAndChunks()
    {
        var bytes = new byte[FusedPlanStateBuffer.ChunkSize + 19];
        new Random(1729).NextBytes(bytes);
        var state = FusedPlanStateBuffer.Capture(destination =>
        {
            destination.WriteByte(bytes[0]);
            destination.Write(bytes, 1, 5000);
#if NET5_0_OR_GREATER
            destination.Write(bytes.AsSpan(5001, bytes.Length - 5002));
#else
            destination.Write(bytes, 5001, bytes.Length - 5002);
#endif
            destination.WriteByte(bytes[bytes.Length - 1]);
            return true;
        });
        Assert.NotNull(state);
        using var first = state.OpenRead();
        using var second = state.OpenRead();
        foreach (int start in new[] { 0, 65534, 65536, FusedPlanStateBuffer.ChunkSize - 4 })
        {
            first.Seek(start, SeekOrigin.Begin);
            var actual = new byte[29];
#if NET5_0_OR_GREATER
            int n = first.Read(actual.AsSpan());
#else
            int n = first.Read(actual, 0, actual.Length);
#endif
            Assert.Equal(Math.Min(bytes.Length - start, actual.Length), n);
            Assert.True(bytes.AsSpan(start, n).SequenceEqual(actual.AsSpan(0, n)));
        }
        Assert.Equal(0, second.Position);
        Assert.Equal(bytes[0], second.ReadByte());
        using var copy = new MemoryStream();
        state.CopyTo(copy);
        Assert.True(bytes.AsSpan().SequenceEqual(copy.ToArray()));
    }

    [Fact]
    public void StateBuffer_ReadFromAShortSource_Throws()
    {
        using var source = new MemoryStream(new byte[10]);
        Assert.Throws<InvalidDataException>(() => FusedPlanStateBuffer.ReadFrom(source, 11));
    }

    [Fact]
    public void OutOfBandSupplyScope_WithNoState_DoesNotCapture()
    {
        var state = FusedPlanStateBuffer.FromBytes(new byte[16]);
        using (OutOfBandFusedPlanState.OverrideInlineLimit(1))
        using (OutOfBandFusedPlanState.BeginSupply(null))
        {
            Assert.False(OutOfBandFusedPlanState.TryDivert(state));
            Assert.Null(OutOfBandFusedPlanState.TakeSupplied());
        }
    }

    private static (Tensor<float>[] x, Tensor<float>[] y) Data(int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>[N];
        var y = new Tensor<float>[N];
        for (int i = 0; i < N; i++)
        {
            var xi = new Tensor<float>(new[] { InDim });
            float target = 0.05f;
            for (int d = 0; d < InDim; d++)
            {
                float v = (float)(rng.NextDouble() * 2 - 1);
                xi[d] = v;
                target += (d % 2 == 0 ? 0.5f : -0.3f) * v;
            }
            x[i] = xi;
            y[i] = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { target }));
        }
        return (x, y);
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader(int seed)
    {
        var (x, y) = Data(seed);
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            N, (i, _) => Task.FromResult((x[i], y[i])), BatchSize);
    }

    private static AdamWOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(int epochs)
    {
        var options = new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.02,
            MaxIterations = epochs,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>()
        };
        return new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null, options);
    }

    private static FeedForwardNeuralNetwork<float> Model(AdamWOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim, outputSize: 1, layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>());
    }

    private static Vector<float> InitialWeights()
    {
        var probe = Model(Optimizer(1));
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var w = new float[probe.GetParameters().Length];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
        return new Vector<float>(w);
    }

    private CheckpointManager<float, Tensor<float>, Tensor<float>> Checkpoints(string name, int saveEvery)
    {
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(Path.Combine(_root, name));
        manager.ConfigureAutoCheckpointing(saveFrequency: saveEvery, keepLast: 3, saveOnImprovement: false);
        return manager;
    }

    private static async Task<(FeedForwardNeuralNetwork<float> Model, AdamWOptimizer<float, Tensor<float>, Tensor<float>> Opt)> Train(
        long maxSteps,
        bool resume,
        CheckpointManager<float, Tensor<float>, Tensor<float>> checkpoints,
        Vector<float> init)
    {
        var optimizer = Optimizer(epochs: 100);
        var model = Model(optimizer);
        model.SetParameters(init.Clone());
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 1234,
                MaxSteps = maxSteps,
                ResumeFromLatestCheckpoint = resume,
            })
            .ConfigureCheckpointManager(checkpoints);
        await builder.BuildAsync();
        return (model, optimizer);
    }

    private static double MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }
}
