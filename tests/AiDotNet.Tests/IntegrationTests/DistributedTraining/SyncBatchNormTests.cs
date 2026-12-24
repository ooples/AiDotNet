using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// With SyncBatchNorm, batch normalization on N processes gives what one process computes over all their rows.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class SyncBatchNormTests : IDisposable
{
    private readonly IEngine _savedEngine = AiDotNetEngine.Current;

    public SyncBatchNormTests() => AiDotNetEngine.Current = new CpuEngine();

    public void Dispose() => AiDotNetEngine.Current = _savedEngine;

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

    private static void AssertClose(IReadOnlyList<double> expected, IReadOnlyList<double> actual, double tolerance)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, tolerance);
    }

    private sealed record Pass(double[] Output, double[] InputGradient, double[] Scale, double[] Shift, double[] Mean, double[] Variance);

    // torch 2.16.0 on the CPU: nn.BatchNorm2d(3, eps=1e-5, momentum=0.1) in float64 over all 12 rows, weight
    // [1.1, 0.8, 1.3], bias [0.2, -0.1, 0.05], loss mean((y - t)^2). nn.SyncBatchNorm itself needs a GPU.
    private static readonly double[] TorchScaleGradient = { 0.7658457223817973, 0.5608023800842948, 0.8952247126289202 };
    private static readonly double[] TorchShiftGradient = { 0.14031857615167653, -0.06473896633022037, 0.02815441000478304 };
    private static readonly double[] TorchMean = { 0.10921027680271399, 0.10181080223124972, 0.08818585119137251 };
    private static readonly double[] TorchVariance = { 1.0653559102796768, 1.0767259912859766, 1.0666975057199894 };

    // Every 13th value.
    private static readonly double[] TorchOutput =
    {
        -0.39830655188334296, 1.8298921945823572, -0.6091505758695808, -0.6586565403172948, 0.5157578064641942, 0.23381344240705182,
        -0.7854480043033244, -0.7253472009346786, 2.4487321127925257, 0.35202340685823297, -2.1672541916801746, 0.8535889666898814,
    };

    private static readonly double[] TorchInputGradient =
    {
        -0.011813934095404044, 0.0034462474846256256, 0.009028240971415247, -0.010559610120836564, -0.0007630152439987676,
        0.00784007907088335, -0.005178996694474634, -0.003729579650974849, 0.013037371716387866, -0.0037628674836657485,
        -0.01014235676020671, 0.01181300975384258,
    };

    [Theory(Timeout = 120000)]
    [InlineData(12)]
    [InlineData(7, 5)]
    [InlineData(5, 1, 4, 2)]
    [InlineData(5, 0, 7)]
    public async Task Layer_MatchesPyTorchOverAllRows(params int[] shares)
    {
        var passes = await OnProcessesAsync(shares.Length, (rank, backend) => Task.FromResult(RunLayer(shares, rank, backend)));

        AssertClose(TorchOutput, EveryThirteenth(passes.SelectMany(pass => pass.Output)), 1e-12);
        AssertClose(TorchInputGradient, EveryThirteenth(passes.SelectMany(pass => pass.InputGradient)), 1e-12);
        AssertClose(TorchScaleGradient, Sum(passes.Select(pass => pass.Scale)), 1e-12);
        AssertClose(TorchShiftGradient, Sum(passes.Select(pass => pass.Shift)), 1e-12);
        foreach (var pass in passes.Where((_, rank) => shares[rank] > 0))
        {
            AssertClose(TorchMean, pass.Mean, 1e-12);
            AssertClose(TorchVariance, pass.Variance, 1e-12);
        }
    }

    private static double[] EveryThirteenth(IEnumerable<double> values) => values.Where((_, i) => i % 13 == 0).ToArray();

    private static double[] Sum(IEnumerable<double[]> values)
        => values.Aggregate(new double[3], (total, part) => total.Zip(part, (a, b) => a + b).ToArray());

    // One forward and backward pass over this process's rows; the gradients are weighted by its share, as a step does.
    private static Pass RunLayer(int[] shares, int rank, ICommunicationBackend<double> backend)
    {
        const int rowSize = 12;
        int start = shares.Take(rank).Sum() * rowSize, length = shares[rank] * rowSize;
        double[] all = Enumerable.Range(0, 144).Select(i => (Math.Sin(1.1 * i) * 1.7) + 0.4 + (0.3 * (i % 5))).ToArray();
        double[] targets = Enumerable.Range(0, 144).Select(i => Math.Cos(1.3 * i)).ToArray();
        using var coordinator = new DistributedTapeCoordinator<double>(
            backend, DistributedStrategy.DDP, new ShardingConfiguration<double>(backend) { SyncBatchNorm = true });
        using var step = SyncBatchNormStep<double>.Begin(coordinator, length > 0 ? 1 : 0);
        Assert.Equal(shares.Length > 1, step is not null);
        if (length == 0)
        {
            step?.FinishPass();
            step?.Finish();
            return new Pass(Array.Empty<double>(), Array.Empty<double>(), new double[3], new double[3], new double[3], new double[3]);
        }

        var layer = new BatchNormalizationLayer<double>(3, 1e-5, 0.9);
        new[] { 1.1, 0.8, 1.3 }.CopyTo(layer.GetGamma().Data.Span);
        new[] { 0.2, -0.1, 0.05 }.CopyTo(layer.GetBeta().Data.Span);
        layer.SetTrainingMode(true);
        int[] shape = { shares[rank], 3, 2, 2 };
        var x = new Tensor<double>(all.Skip(start).Take(length).ToArray(), shape);
        var t = new Tensor<double>(targets.Skip(start).Take(length).ToArray(), shape);

        var engine = AiDotNetEngine.Current;
        using var tape = new GradientTape<double>();
        var y = layer.Forward(x);
        double[] output = y.ToArray();
        var difference = engine.TensorSubtract(y, t);
        var loss = engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1, 2, 3 }, keepDims: false);
        step?.FinishPass();
        step?.SetScoredTargets(shares[rank]);
        var gradients = tape.ComputeGradients(loss, new[] { x, layer.GetGamma(), layer.GetBeta() });
        step?.Finish();
        double[] Weighted(Tensor<double> source) => gradients[source].ToArray().Select(value => value * shares[rank] / 12).ToArray();
        return new Pass(output, Weighted(x), Weighted(layer.GetGamma()), Weighted(layer.GetBeta()),
            layer.GetRunningMean().ToArray(), layer.GetRunningVariance().ToArray());
    }

    private static FeedForwardNeuralNetwork<double> Network(int seed = 1)
    {
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
            layers: new List<ILayer<double>>
            {
                new InputLayer<double>(3),
                new DenseLayer<double>(6),
                new BatchNormalizationLayer<double>(6),
                new DenseLayer<double>(1),
            })
        {
            RandomSeed = seed,
        });
        network.Predict(Inputs(2));
        return network;
    }

    private static Tensor<double> Inputs(int rows) => new(
        Enumerable.Range(0, rows).SelectMany(row => new[] { Math.Sin(row), Math.Cos(2.3 * row), Math.Sin((0.7 * row) + 1) }).ToArray(),
        new[] { rows, 3 });

    private static Tensor<double> Targets(int rows) => new(
        Enumerable.Range(0, rows).Select(row => 0.25 + (0.5 * Math.Sin(row)) + Math.Cos(2.3 * row)).ToArray(), new[] { rows, 1 });

    private static async Task<(double[] Weights, double[] Predictions)> TrainAsync(
        int rows, int processes = 1, ICommunicationBackend<double>? backend = null, bool sync = true, int seed = 1,
        bool clipByValue = false)
    {
        var model = Network(seed);
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            model, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01, MaxIterations = 4, BatchSize = 12 / processes, UseEarlyStopping = false, Seed = 5,
                EnableGradientClipping = clipByValue, GradientClippingMethod = GradientClippingMethod.ByValue,
            });
        IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder =
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(Inputs(rows), Targets(rows)));
        if (backend is not null)
        {
            builder = builder.ConfigureDistributedTraining(
                backend, DistributedStrategy.DDP, new ShardingConfiguration<double>(backend) { SyncBatchNorm = sync });
        }

        var result = await builder.BuildAsync();
        var trained = Assert.IsAssignableFrom<IParameterizable<double, Tensor<double>, Tensor<double>>>(result.Model);

        // The predictions also depend on the running statistics.
        return (trained.GetParameters().ToArray(), result.Predict(Inputs(9)).ToArray());
    }

    [Theory(Timeout = 300000)]
    [InlineData(2, 83)]
    [InlineData(3, 83)]
    [InlineData(4, 83)]
    [InlineData(4, 84)]
    [InlineData(4, 86)]
    [InlineData(4, 88)]
    public async Task Builder_EqualsOneProcess(int processes, int rows)
    {
        double[] start = Network().GetParameters().ToArray();
        var alone = await TrainAsync(rows);
        Assert.NotEqual(start, alone.Weights);

        var together = await OnProcessesAsync(
            processes, (rank, backend) => TrainAsync(rows, processes, backend, seed: 1 + rank));

        foreach (var trained in together)
        {
            AssertClose(alone.Weights, trained.Weights, 5e-9);
            AssertClose(alone.Predictions, trained.Predictions, 5e-9);
        }
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_WithoutTheOption_NormalizesEachShareAlone()
    {
        Assert.False(new ShardingConfiguration<double>(new InMemoryCommunicationBackend<double>(0, 1)).SyncBatchNorm);
        var alone = await TrainAsync(83);
        var together = await OnProcessesAsync(2, (_, backend) => TrainAsync(83, 2, backend, sync: false));
        Assert.Contains(alone.Weights.Zip(together[0].Weights, (a, b) => Math.Abs(a - b)), difference => difference > 1e-6);
    }

    /// <summary>Clipping by value takes the gradient outside the network's step, where the option had no effect.</summary>
    [Fact(Timeout = 300000)]
    public async Task Builder_WhereTheNetworksOwnStepIsNotTaken_IsRefusedOnEveryProcess()
    {
        var errors = await OnProcessesAsync(2, async (_, backend) =>
            (await Assert.ThrowsAsync<NotSupportedException>(() => TrainAsync(83, 2, backend, clipByValue: true))).Message);
        Assert.All(errors, message => Assert.Contains("SyncBatchNorm on several processes needs", message));

        // The same training runs without the option, and with it on one process.
        double[] start = Network().GetParameters().ToArray();
        var without = await OnProcessesAsync(2, (_, backend) => TrainAsync(83, 2, backend, sync: false, clipByValue: true));
        var alone = await OnProcessesAsync(1, (_, backend) => TrainAsync(83, 1, backend, clipByValue: true));
        Assert.All(without.Concat(alone), trained => Assert.NotEqual(start, trained.Weights));
    }

    private static double[] TrainAccumulated(ICommunicationBackend<double>? backend, params int[][] batches)
    {
        var network = Network();
        using var coordinator = backend is null ? null : new DistributedTapeCoordinator<double>(
            backend, DistributedStrategy.DDP, new ShardingConfiguration<double>(backend) { SyncBatchNorm = true });
        network.DistributedCoordinator = coordinator;

        // Not Adam: batch normalization makes the first layer's bias gradients zero, and Adam scales up their rounding.
        var optimizer = new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
            network, new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05 });
        Tensor<double> Pick(Tensor<double> all, int[] rows, int width) => new(
            rows.SelectMany(row => all.ToArray().Skip(row * width).Take(width)).ToArray(), new[] { rows.Length, width });
        var pairs = batches.Select(rows => (Pick(Inputs(12), rows, 3), Pick(Targets(12), rows, 1))).ToList();
        for (int step = 0; step < 3; step++) network.TrainWithTapeAccumulated(pairs, optimizer: optimizer);
        return network.GetParameters().ToArray().Concat(network.Predict(Inputs(5)).ToArray()).ToArray();
    }

    [Theory(Timeout = 120000)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task AccumulatedBatches_EqualOneProcess(int processes)
    {
        // Process 0 has rows 0-3 and 6-7, process 1 rows 4-5 and 8-11, process 2 none.
        double[] start = Network().GetParameters().ToArray();
        double[] alone = TrainAccumulated(null, new[] { 0, 1, 2, 3, 4, 5 }, new[] { 6, 7, 8, 9, 10, 11 });
        int[][][] shares =
        {
            new[] { new[] { 0, 1, 2, 3 }, new[] { 6, 7 } }, new[] { new[] { 4, 5 }, new[] { 8, 9, 10, 11 } }, Array.Empty<int[]>(),
        };
        var together = await OnProcessesAsync(
            processes, (rank, backend) => Task.FromResult(TrainAccumulated(backend, shares[rank])));
        Assert.All(together, trained => AssertClose(alone, trained, 1e-13));
        Assert.Contains(start.Zip(alone, (before, after) => Math.Abs(before - after)), change => change > 1e-3);
    }

    [Fact(Timeout = 120000)]
    public async Task AccumulatedBatches_DifferentCounts_AreRefused()
    {
        int[][][] shares = { new[] { new[] { 0, 1 }, new[] { 2, 3 } }, new[] { new[] { 4, 5 } } };
        var errors = await OnProcessesAsync(2, (rank, backend) => Task.FromResult(
            Assert.Throws<NotSupportedException>(() => TrainAccumulated(backend, shares[rank])).Message));
        Assert.All(errors, message => Assert.Contains("same number of accumulated batches", message));
    }

    private static Task<(SelfSupervisedLearningResult<double> Result, double[] Weights)[]> PretrainAsync(
        Func<int, IEnumerable<Tensor<double>>> batches, bool? sync = true)
        => Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
        {
            var config = new SelfSupervisedLearningConfig<double>
            {
                PretrainingEpochs = 2, BatchSize = 6, WarmupEpochs = 0, LearningRate = 0.5, Seed = 3 + rank,
                Distributed = new SelfSupervisedLearningDistributedConfig
                {
                    Enabled = true, WorldSize = 2, Rank = rank, SyncBatchNorm = sync,
                },
            };
            var method = new SimCLR<double>(Network(1 + rank), new MLPProjector<double>(1, 8, 4, seed: 10 + rank), config);
            var session = new SelfSupervisedLearningSession<double>(method, config);
            var result = session.Train(() => batches(rank));
            return (result, ((IParameterizable<double, Tensor<double>, Tensor<double>>)method).GetParameters().ToArray());
        })));

    private static IEnumerable<Tensor<double>> Batches(int count)
        => Enumerable.Range(1, count).Select(i => Inputs(6 * i)).Select(x => AiDotNetEngine.Current.TensorSlice(x, new[] { x.Shape[0] - 6, 0 }, new[] { 6, 3 }));

    [Fact(Timeout = 300000)]
    public async Task Pretraining_KeepsEveryProcessOnTheSameWeights()
    {
        // Process 1 has one batch more, which it cannot train alone.
        var synchronized = await PretrainAsync(rank => Batches(3 + rank));
        var separate = await PretrainAsync(rank => Batches(3 + rank), sync: false);

        foreach (var trained in new[] { synchronized, separate })
        {
            Assert.All(trained, process => Assert.True(process.Result.IsSuccess, process.Result.ErrorMessage));
            Assert.Equal(trained[0].Weights, trained[1].Weights);
        }

        Assert.NotEqual(synchronized[0].Weights, separate[0].Weights);
    }

    [Fact(Timeout = 300000)]
    public async Task Pretraining_FailureOnOneProcess_EndsAll()
    {
        IEnumerable<Tensor<double>> Failing()
        {
            yield return Inputs(6);
            throw new InvalidOperationException("The disk is gone.");
        }

        var training = PretrainAsync(rank => rank == 1 ? Failing() : Batches(3));
        await Assert.ThrowsAsync<InvalidOperationException>(() => training);
        var errors = training.Exception?.Flatten().InnerExceptions;
        Assert.NotNull(errors);
        Assert.Equal(2, errors.Count);
        Assert.All(errors, error => Assert.Contains("The disk is gone.", error.Message));
    }

    [Fact(Timeout = 300000)]
    public async Task Pretraining_WithoutASetting_FollowsThePublishedCode()
    {
        var published = await PretrainAsync(_ => Batches(2), sync: null);
        var synchronized = await PretrainAsync(_ => Batches(2));
        Assert.Equal(synchronized[0].Weights, published[0].Weights);
    }
}
