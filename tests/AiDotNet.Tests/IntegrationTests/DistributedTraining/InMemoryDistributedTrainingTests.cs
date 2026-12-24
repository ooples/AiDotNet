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
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Regularization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using AiDotNet.Training;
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
        string name, IFullModel<double, TIn, TOut> model, int processes, int globalBatch = GlobalBatch)
    {
        int batch = globalBatch / processes;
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

    private static GradientBasedOptimizerOptions<double, TIn, TOut> Options<TIn, TOut>(
        GradientBasedOptimizerBase<double, TIn, TOut> optimizer) =>
        Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, TIn, TOut>>(optimizer.GetOptions());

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

    [Fact(Timeout = 120000)]
    public async Task DropLast_UsesTheCompleteGlobalBatchEvenWhenThereAreFewerRows()
    {
        await OnProcessesAsync(3, (_, backend) =>
        {
            using var run = new DataParallelRun<double, Tensor<double>, Tensor<double>>(backend, DistributedStrategy.DDP, null);
            var (x, y) = Tensors(Enumerable.Range(0, 10).ToArray());
            var data = new AiDotNet.Models.Inputs.OptimizationInputData<double, Tensor<double>, Tensor<double>>
                { XTrain = x, YTrain = y };
            var dropped = new OptimizationDataBatcher<double, Tensor<double>, Tensor<double>>(
                data, run.GlobalBatchSize(4, 10, dropLast: true), dropLast: true);
            Assert.Equal(12, dropped.BatchSize);
            Assert.Equal(0, dropped.NumBatches);
            Assert.Equal(10, run.GlobalBatchSize(4, 10));
            return Task.FromResult(true);
        });
    }

    [Fact(Timeout = 120000)]
    public async Task PairwiseLoss_IsRefusedBeforeSplittingRows()
    {
        var errors = await OnProcessesAsync(2, async (_, backend) =>
        {
            var (x, y) = Tensors(AllRows);
            using var network = Network();
            return await Assert.ThrowsAsync<NotSupportedException>(() =>
                new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                    .ConfigureModel(network)
                    .ConfigureOptimizer(Optimizer("Adam", network, 2))
                    .ConfigureLossFunction(new AiDotNet.LossFunctions.PairwiseRankingLoss<double>())
                    .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
                    .ConfigureDistributedTraining(backend)
                    .BuildAsync());
        });
        Assert.All(errors, error => Assert.Contains("PairwiseRankingLoss", error.Message));
    }

    [Fact(Timeout = 120000)]
    public async Task SlotTransferFailure_StopsAllRanksAtTheSameExchange()
    {
        var errors = await OnProcessesAsync(3, (rank, backend) =>
        {
            var sharing = new FailureSharingBackend<double>(backend);
            try
            {
                var error = Assert.Throws<InvalidOperationException>(() =>
                    sharing.CompleteSlotTransfers(rank == 1 ? new InvalidOperationException("download failed") : null));
                sharing.Resume();
                sharing.Check();
                return Task.FromResult(error);
            }
            finally
            {
                sharing.Shutdown();
            }
        });
        Assert.All(errors, error =>
        {
            Assert.Contains("Process 1 failed", error.Message);
            Assert.Contains("download failed", error.Message);
        });
    }

    private static void AssertSameWeights(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);

        // The difference itself: equal rounded values would fail for two numbers just either side of a rounding step.
        for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 5e-9);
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
            int[] rows = rank < processes - 1 ? AllRows : reordered ? AllRows.AsEnumerable().Reverse().ToArray() : AllRows.Take(30).ToArray();
            var (x, y) = Tensors(rows);
            return await Assert.ThrowsAsync<InvalidOperationException>(
                () => TrainAsync("Adam", Network(), x, y, processes, backend));
        });
        Assert.All(errors, error => Assert.Contains("Rows per process", error.Message));
    }

    // Every batch holds the whole training set, so the two paths take the same steps whatever order they read it in.
    [Theory(Timeout = 300000)]
    [InlineData("Adam", 1)]
    [InlineData("Adam", 2)]
    [InlineData("Clipping", 1)]
    [InlineData("Clipping", 2)]
    public async Task InMemoryTraining_EqualsStreamingTheSameRows(string optimizer, int streamingProcesses)
    {
        const int Steps = 4; // The optimizers train four epochs of one batch each.
        var (x, y) = Tensors(AllRows);
        var (trainX, trainY, _, _, _, _) = DataSplitter.Split<double, Tensor<double>, Tensor<double>>(
            x, y, trainRatio: 0.7, validationRatio: 0.15, shuffle: true);
        int rows = trainX.Shape[0];
        Assert.Equal(0, rows % 2);

        async Task<double[]> TrainAsyncOn(int processes, bool streaming)
        {
            var weights = await OnProcessesAsync(processes, async (_, backend) =>
            {
                var network = Network();
                var configured = Optimizer(optimizer, network, processes, rows);

                // In memory the momentum follows the score after every epoch; a stream has no epoch scores.
                Options(configured).UseAdaptiveMomentum = false;
                IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder =
                    new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                        .ConfigureModel(network)
                        .ConfigureOptimizer(configured)
                        .ConfigureRegularization(new NoRegularization<double, Tensor<double>, Tensor<double>>());
                builder = streaming
                    ? builder.ConfigureDataLoader(
                        new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                            sampleCount: rows,
                            sampleReader: (row, _) => Task.FromResult(
                                (new Tensor<double>(Enumerable.Range(0, 3).Select(j => trainX[row, j]).ToArray(), new[] { 3 }),
                                 new Tensor<double>(new[] { trainY[row, 0] }, new[] { 1 }))),
                            batchSize: rows / processes, prefetchCount: 1, numWorkers: 1),
                        new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { Seed = 5, MaxSteps = Steps })
                    : builder.ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y));
                if (processes > 1) builder = builder.ConfigureDistributedTraining(backend);

                var result = await builder.BuildAsync();
                return Assert.IsAssignableFrom<IParameterizable<double, Tensor<double>, Tensor<double>>>(result.Model)
                    .GetParameters().ToArray();
            });
            return weights[0];
        }

        double[] inMemory = await TrainAsyncOn(2, streaming: false);

        Assert.NotEqual(Network().GetParameters().ToArray(), inMemory);
        AssertSameWeights(await TrainAsyncOn(streamingProcesses, streaming: true), inMemory);
    }

    // By-value clipping takes the exchange of whole gradients in place of the network's own step.
    [Theory(Timeout = 120000)]
    [InlineData("rule", false)]
    [InlineData("rule", true)]
    [InlineData("objective", false)]
    [InlineData("objective", true)]
    [InlineData("Train", false)]
    [InlineData("Train", true)]
    public async Task ANetworkWithATrainingStepOfItsOwn_IsRefusedOnEveryProcess(string step, bool clipByValue)
    {
        var errors = await OnProcessesAsync(2, async (_, backend) =>
        {
            var (x, y) = Tensors(AllRows);
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1);
            FeedForwardNeuralNetwork<double> network = step switch
            {
                "rule" => new NetworkWithRule(architecture),
                "objective" => new NetworkWithObjective(architecture),
                _ => new NetworkWithTrain(architecture),
            };
            var optimizer = Optimizer("Adam", network, 2);
            Options(optimizer).EnableGradientClipping = clipByValue;
            Options(optimizer).GradientClippingMethod = GradientClippingMethod.ByValue;
            return await Assert.ThrowsAsync<NotSupportedException>(() =>
                new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                    .ConfigureModel(network)
                    .ConfigureOptimizer(optimizer)
                    .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
                    .ConfigureDistributedTraining(backend)
                    .BuildAsync());
        });
        Assert.All(errors, error => Assert.Contains("cannot be divided between processes", error.Message));
    }

    private sealed class NetworkWithRule : FeedForwardNeuralNetwork<double>
    {
        public NetworkWithRule(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        protected override bool TryApplyLearningRule(Tensor<double> input, Tensor<double> target) => true;
    }

    private sealed class NetworkWithObjective : FeedForwardNeuralNetwork<double>
    {
        public NetworkWithObjective(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        protected override IReadOnlyList<TrainingObjective<double>>? DefineTrainingObjectives(
            Tensor<double> input, Tensor<double> target) => Array.Empty<TrainingObjective<double>>();
    }

    private sealed class NetworkWithTrain : FeedForwardNeuralNetwork<double>
    {
        public NetworkWithTrain(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
        }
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
