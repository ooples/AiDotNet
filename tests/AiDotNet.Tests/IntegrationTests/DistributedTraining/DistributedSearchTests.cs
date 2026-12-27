using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>A hyperparameter search on several processes finds what it finds in one, and every process trains with it.</summary>
[Collection("EngineCurrentGlobalState")]
public class DistributedSearchTests : IDisposable
{
    private const int Rows = 60;
    private const int GlobalBatch = 12;

    // One that learns, one that hardly moves and one that overshoots. A much larger rate ends at an error of 1e9, where
    // the rounding of the last digit already changes the sixth.
    private static readonly object[] Rates = { 0.03, 1e-6, 1.0 };

    private readonly IEngine _savedEngine = AiDotNetEngine.Current;

    public DistributedSearchTests() => AiDotNetEngine.Current = new CpuEngine();

    public void Dispose() => AiDotNetEngine.Current = _savedEngine;

    [Fact]
    public void DisconnectingATrial_LeavesFinalTrainingConnected()
    {
        var backend = new InMemoryCommunicationBackend<double>(0, 1, Guid.NewGuid().ToString("N"));
        backend.Initialize();
        try
        {
            using var model = Network(1);
            var final = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model, Options(1));
            var trial = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model, Options(1));
            using (var run = new DataParallelRun<double, Tensor<double>, Tensor<double>>(backend, DistributedStrategy.DDP, null))
            {
                run.Connect(final);
                run.Connect(trial);
                run.Disconnect(trial);
                Assert.Null(trial.DataParallel);
                Assert.Same(run, final.DataParallel);
            }
            Assert.Null(final.DataParallel);
        }
        finally
        {
            backend.Shutdown();
        }
    }

    [Theory]
    [InlineData(2.0)]
    [InlineData(1.0)]
    public void RepeatedValuesIdentifyTheWinningEvaluationEvenWhenScoresTie(double firstError)
    {
        HyperparameterTrial<double> Trial(int index, double error)
        {
            var trial = new HyperparameterTrial<double>(index);
            trial.Parameters["learning_rate"] = 0.03;
            trial.Complete(error);
            return trial;
        }

        var winner = Trial(1, 1.0);
        var result = new HyperparameterOptimizationResult<double>
        {
            AllTrials = new() { Trial(0, firstError), winner },
            BestTrial = winner,
            BestParameters = winner.Parameters,
        };
        var evaluations = new List<HyperparameterTrial<double>> { Trial(0, firstError), Trial(1, 1.0) };
        Assert.Equal(1, AiModelBuilder<double, Tensor<double>, Tensor<double>>.WinningEvaluationIndex(result, evaluations));
    }

    private static (Tensor<double> X, Tensor<double> Y) Data()
    {
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i, 0] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        return (x, y);
    }

    private static FeedForwardNeuralNetwork<double> Network(int seed)
    {
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1)
        {
            RandomSeed = seed,
        });
        network.MaterializeParameters();
        return network;
    }

    private static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> Options(int processes) => new()
    {
        InitialLearningRate = 0.01, MaxIterations = 6, BatchSize = GlobalBatch / processes, UseEarlyStopping = false, Seed = 5,
    };

    private static async Task<(Recording Search, double[] Weights)> SearchAsync(
        int rank, int processes, ICommunicationBackend<double>? backend, bool maximize,
        Func<FeedForwardNeuralNetwork<double>, IOptimizer<double, Tensor<double>, Tensor<double>>>? optimizer = null)
    {
        var (x, y) = Data();
        var network = Network(1 + rank);
        var search = new Recording(maximize);
        var space = new HyperparameterSearchSpace();
        space.AddCategorical("learning_rate", Rates);
        IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder =
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(network)
                .ConfigureOptimizer(optimizer?.Invoke(network)
                    ?? new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network, Options(processes)))
                .ConfigureHyperparameterOptimizer(search, space, Rates.Length)
                .ConfigureDataLoader(new AiDotNet.Data.Loaders.InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y));
        if (backend is not null) builder = builder.ConfigureDistributedTraining(backend, DistributedStrategy.DDP);
        var result = await builder.BuildAsync();
        var trained = Assert.IsAssignableFrom<IParameterizable<double, Tensor<double>, Tensor<double>>>(result.Model);
        return (search, trained.GetParameters().ToArray());
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TwoProcesses_FindWhatOneFinds(bool maximize)
    {
        var alone = await SearchAsync(0, 1, null, maximize);
        string group = Guid.NewGuid().ToString("N");
        var together = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
        {
            var backend = new InMemoryCommunicationBackend<double>(rank, 2, group);
            backend.Initialize();
            try
            {
                return await SearchAsync(rank, 2, backend, maximize);
            }
            finally
            {
                backend.Shutdown();
            }
        })));

        // Only process 0 searches.
        Assert.Empty(together[1].Search.Ran);
        Assert.Equal(Rates.Length, together[0].Search.Ran.Count);
        for (int i = 0; i < Rates.Length; i++)
        {
            Assert.Equal(TrialStatus.Complete, together[0].Search.Ran[i].Status);
            double expected = alone.Search.Ran[i].ObjectiveValue, actual = together[0].Search.Ran[i].ObjectiveValue;
            Assert.Equal(1.0, actual / expected, 6);
        }

        foreach (var (_, weights) in together)
        {
            Assert.Equal(alone.Weights.Length, weights.Length);
            for (int i = 0; i < weights.Length; i++) Assert.InRange(Math.Abs(alone.Weights[i] - weights[i]), 0, 5e-9);
        }
    }

    [Fact(Timeout = 300000)]
    public async Task ATrialWithoutAScore_Fails()
    {
        var (search, _) = await SearchAsync(
            0, 1, null, maximize: false, network => new SometimesNoResult(network, Options(1)));
        Assert.Equal(
            new[] { TrialStatus.Complete, TrialStatus.Failed, TrialStatus.Complete }, search.Ran.Select(trial => trial.Status));
    }

    private sealed class Recording : GridSearchOptimizer<double, Tensor<double>, Tensor<double>>
    {
        public Recording(bool maximize)
            : base(maximize)
        {
        }

        public List<HyperparameterTrial<double>> Ran { get; private set; } = new();

        public override HyperparameterOptimizationResult<double> Optimize(
            Func<Dictionary<string, object>, double> objectiveFunction, HyperparameterSearchSpace searchSpace, int nTrials)
        {
            var result = base.Optimize(objectiveFunction, searchSpace, nTrials);
            Ran = result.AllTrials;
            return result;
        }
    }

    private sealed class SometimesNoResult : AdamOptimizer<double, Tensor<double>, Tensor<double>>
    {
        private readonly AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> _options;

        public SometimesNoResult(
            IFullModel<double, Tensor<double>, Tensor<double>> model,
            AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> options)
            : base(model, options) => _options = options;

        public override OptimizationResult<double, Tensor<double>, Tensor<double>> Optimize(
            OptimizationInputData<double, Tensor<double>, Tensor<double>> inputData)
            => _options.InitialLearningRate < 1e-5
                ? new OptimizationResult<double, Tensor<double>, Tensor<double>>()
                : base.Optimize(inputData);
    }
}
