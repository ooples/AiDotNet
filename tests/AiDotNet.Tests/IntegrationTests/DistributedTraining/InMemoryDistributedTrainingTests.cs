using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// Training in-memory data on N processes gives the model that one process trains with a batch N times as large.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class InMemoryDistributedTrainingTests : IDisposable
{
    // Not a multiple of the batch, so the last batch of an epoch is divided unevenly.
    private const int Rows = 83;
    private const int GlobalBatch = 12;

    private readonly IEngine _savedEngine = AiDotNetEngine.Current;

    public InMemoryDistributedTrainingTests() => AiDotNetEngine.Current = new CpuEngine();

    public void Dispose() => AiDotNetEngine.Current = _savedEngine;

    private static double[] Row(int row) => new[] { Math.Sin(row), Math.Cos(2.3 * row), Math.Sin((0.7 * row) + 1) };

    private static double Target(int row)
    {
        double[] x = Row(row);
        return 0.25 + (0.5 * x[0]) + x[1] - (1.5 * x[2]) + (0.1 * Math.Sin(31 * row));
    }

    private static (Tensor<double> X, Tensor<double> Y) Tensors(IReadOnlyCollection<int> rows) =>
        (new Tensor<double>(rows.SelectMany(Row).ToArray(), new[] { rows.Count, 3 }),
         new Tensor<double>(rows.Select(Target).ToArray(), new[] { rows.Count, 1 }));

    private static (Matrix<double> X, Vector<double> Y) Matrices(IReadOnlyList<int> rows)
    {
        var x = new Matrix<double>(rows.Count, 3);
        var y = new Vector<double>(rows.Count);
        for (int i = 0; i < rows.Count; i++)
        {
            double[] row = Row(rows[i]);
            for (int j = 0; j < 3; j++) x[i, j] = row[j];
            y[i] = Target(rows[i]);
        }

        return (x, y);
    }

    private static int[] AllRows => Enumerable.Range(0, Rows).ToArray();

    private static FeedForwardNeuralNetwork<double> Network(int seed = 1)
    {
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1)
        {
            RandomSeed = seed,
        });
        network.MaterializeParameters();
        return network;
    }

    private static GradientBasedOptimizerBase<double, TIn, TOut> Optimizer<TIn, TOut>(
        string name, IFullModel<double, TIn, TOut> model, int processes)
    {
        int batch = GlobalBatch / processes;
        switch (name)
        {
            case "Adam":
                return new AdamOptimizer<double, TIn, TOut>(model, new AdamOptimizerOptions<double, TIn, TOut>
                {
                    InitialLearningRate = 0.01, MaxIterations = 4, BatchSize = batch, UseEarlyStopping = false, Seed = 5,
                });
            case "Clipping":
                return new MomentumOptimizer<double, TIn, TOut>(model, new MomentumOptimizerOptions<double, TIn, TOut>
                {
                    InitialLearningRate = 0.02, MaxIterations = 4, BatchSize = batch, UseEarlyStopping = false, Seed = 5,
                    EnableGradientClipping = true, MaxGradientNorm = 0.05,
                });
            case "Schedule":
                return new AdamOptimizer<double, TIn, TOut>(model, new AdamOptimizerOptions<double, TIn, TOut>
                {
                    InitialLearningRate = 0.02, MaxIterations = 6, BatchSize = batch, UseEarlyStopping = false, Seed = 5,
                    LearningRateScheduler = new StepLRScheduler(0.02, stepSize: 2, gamma: 0.3),
                });
            case "EarlyStopping":
                return new AdamOptimizer<double, TIn, TOut>(model, new AdamOptimizerOptions<double, TIn, TOut>
                {
                    InitialLearningRate = 0.5, MaxIterations = 60, BatchSize = batch, UseEarlyStopping = true,
                    EarlyStoppingPatience = 2, Seed = 5,
                });
            default:
                throw new ArgumentOutOfRangeException(nameof(name), name, null);
        }
    }

    private sealed record Trained(double[] Weights, int Iterations, string? Note);

    private static async Task<Trained> TrainAsync<TIn, TOut>(
        string optimizer, IFullModel<double, TIn, TOut> model, TIn x, TOut y, int processes = 1,
        ICommunicationBackend<double>? backend = null, DistributedStrategy strategy = DistributedStrategy.DDP,
        Action<ShardingConfiguration<double>>? configure = null)
    {
        var builder = new AiModelBuilder<double, TIn, TOut>();
        IAiModelBuilder<double, TIn, TOut> configured = builder
            .ConfigureModel(model)
            .ConfigureOptimizer(Optimizer(optimizer, model, processes))
            .ConfigureDataLoader(new InMemoryDataLoader<double, TIn, TOut>(x, y));
        if (backend is not null)
        {
            var configuration = new ShardingConfiguration<double>(backend);
            configure?.Invoke(configuration);
            configured = configured.ConfigureDistributedTraining(backend, strategy, configuration);
        }

        var result = await configured.BuildAsync();
        var trained = Assert.IsAssignableFrom<IParameterizable<double, TIn, TOut>>(result.Model);
        return new Trained(
            trained.GetParameters().ToArray(), result.OptimizationResult.Iterations, builder.InMemoryDistributionNote);
    }

    private static Task<TResult[]> OnProcessesAsync<TResult>(
        int processes, Func<int, ICommunicationBackend<double>, Task<TResult>> run)
    {
        string group = Guid.NewGuid().ToString("N");
        return Task.WhenAll(Enumerable.Range(0, processes).Select(rank => Task.Run(async () =>
        {
            var backend = new InMemoryCommunicationBackend<double>(rank, processes, group);
            backend.Initialize();
            try
            {
                return await run(rank, backend);
            }
            finally
            {
                backend.Shutdown();
            }
        })));
    }

    private static void AssertSameWeights(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 8);
    }

    [Theory(Timeout = 300000)]
    [InlineData("Adam", 1)]
    [InlineData("Adam", 2)]
    [InlineData("Adam", 3)]
    [InlineData("Clipping", 2)]
    [InlineData("Clipping", 3)]
    [InlineData("Schedule", 2)]
    [InlineData("EarlyStopping", 2)]
    [InlineData("EarlyStopping", 3)]
    public async Task Network_EqualsOneProcess(string optimizer, int processes)
    {
        var (x, y) = Tensors(AllRows);
        double[] start = Network().GetParameters().ToArray();
        var alone = await TrainAsync(optimizer, Network(), x, y);
        Assert.NotEqual(start, alone.Weights);

        // Each process starts from other weights: process 0's count.
        var together = await OnProcessesAsync(processes, (rank, backend) =>
        {
            var (ownX, ownY) = Tensors(AllRows);
            return TrainAsync(optimizer, Network(1 + rank), ownX, ownY, processes, backend);
        });

        foreach (var trained in together)
        {
            Assert.Equal(alone.Iterations, trained.Iterations);
            AssertSameWeights(alone.Weights, trained.Weights);
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData("Adam", 2)]
    [InlineData("Adam", 3)]
    [InlineData("Clipping", 2)]
    [InlineData("Schedule", 2)]
    [InlineData("EarlyStopping", 2)]
    public async Task OtherModel_EqualsOneProcess(string optimizer, int processes)
    {
        var (x, y) = Matrices(AllRows);
        var alone = await TrainAsync(optimizer, new LinearVectorModel(3), x, y);
        Assert.NotEqual(new LinearVectorModel(3).GetParameters().ToArray(), alone.Weights);
        var together = await OnProcessesAsync(processes, (_, backend) =>
        {
            var (ownX, ownY) = Matrices(AllRows);
            return TrainAsync(optimizer, new LinearVectorModel(3), ownX, ownY, processes, backend);
        });
        foreach (var trained in together)
        {
            Assert.Equal(alone.Iterations, trained.Iterations);
            AssertSameWeights(alone.Weights, trained.Weights);
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(DistributedStrategy.FSDP)]
    [InlineData(DistributedStrategy.ZeRO1)]
    [InlineData(DistributedStrategy.ZeRO2)]
    [InlineData(DistributedStrategy.ZeRO3)]
    [InlineData(DistributedStrategy.Hybrid)]
    public async Task EveryStrategy_EqualsOneProcess(DistributedStrategy strategy)
    {
        var (x, y) = Tensors(AllRows);
        var alone = await TrainAsync("Adam", Network(), x, y);
        var together = await OnProcessesAsync(2, (_, backend) =>
        {
            var (ownX, ownY) = Tensors(AllRows);
            return TrainAsync("Adam", Network(), ownX, ownY, 2, backend, strategy);
        });
        foreach (var trained in together) AssertSameWeights(alone.Weights, trained.Weights);
    }

    [Theory(Timeout = 300000)]
    [InlineData(40)]
    [InlineData(61)]
    public async Task DifferentRows_AreJoinedInTheOrderOfTheProcesses(int first)
    {
        var (x, y) = Tensors(AllRows);
        var alone = await TrainAsync("Adam", Network(), x, y);
        var together = await OnProcessesAsync(2, (rank, backend) =>
        {
            var (ownX, ownY) = Tensors(AllRows.Where(row => row < first == (rank == 0)).ToArray());
            return TrainAsync("Adam", Network(), ownX, ownY, 2, backend);
        });
        foreach (var trained in together)
        {
            AssertSameWeights(alone.Weights, trained.Weights);
            Assert.Contains($"{first}, {Rows - first}", trained.Note);
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RowsThatOnlyPartlyMatch_AreRefusedOnEveryProcess(bool reordered)
    {
        // Two processes with the same rows and one with others, or the same rows in another order.
        int processes = reordered ? 2 : 3;
        var errors = await OnProcessesAsync(processes, async (rank, backend) =>
        {
            int[] rows = rank < processes - 1 ? AllRows : reordered ? AllRows.Reverse().ToArray() : AllRows.Take(30).ToArray();
            var (x, y) = Tensors(rows);
            return await Assert.ThrowsAsync<InvalidOperationException>(
                () => TrainAsync("Adam", Network(), x, y, processes, backend));
        });
        Assert.All(errors, error => Assert.Contains("Rows per process", error.Message));
    }

    [Theory(Timeout = 120000)]
    [InlineData("Pipeline")]
    [InlineData("Tensor")]
    [InlineData("NoSync")]
    [InlineData("Compression")]
    [InlineData("GroupSize")]
    [InlineData("LearningRate")]
    [InlineData("CpuOffload")]
    public async Task ASettingThatWouldBeIgnored_IsRefused(string setting)
    {
        var strategy = setting switch
        {
            "Pipeline" => DistributedStrategy.PipelineParallel,
            "Tensor" => DistributedStrategy.TensorParallel,
            _ => DistributedStrategy.DDP,
        };
        void Configure(ShardingConfiguration<double> settings)
        {
            switch (setting)
            {
                case "NoSync": settings.AutoSyncGradients = false; break;
                case "Compression": settings.EnableGradientCompression = true; break;
                case "GroupSize": settings.MinimumParameterGroupSize = 7; break;
                case "LearningRate": settings.LearningRate = 0.5; break;
                case "CpuOffload": settings.CpuOffloadOptimizer = true; break;
            }
        }

        var network = Network();
        double[] before = network.GetParameters().ToArray();
        await OnProcessesAsync(1, async (_, backend) =>
        {
            var (x, y) = Tensors(AllRows);
            return await Assert.ThrowsAsync<NotSupportedException>(
                () => TrainAsync("Adam", network, x, y, 1, backend, strategy, Configure));
        });
        Assert.Equal(before, network.GetParameters().ToArray());
    }
}
