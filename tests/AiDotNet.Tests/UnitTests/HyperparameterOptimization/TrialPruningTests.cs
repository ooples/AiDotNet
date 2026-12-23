using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Search = AiDotNet.Interfaces.IHyperparameterOptimizer<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using SearchOptions = AiDotNet.Models.Options.HyperparameterSearchOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>A pruner stops weak trials of a grid, random or Bayesian search while they train.</summary>
public class TrialPruningTests
{
    private const int Rows = 40;
    private const int Epochs = 6;

    /// <summary>Stops trials where it is told to, and notes what it was asked.</summary>
    private sealed class ScriptedPruner : ITrialPruner<double>
    {
        private readonly Func<int, int, bool> _stop;

        public ScriptedPruner(bool maximize, Func<int, int, bool> stop) => (Maximize, _stop) = (maximize, stop);

        public bool Maximize { get; }

        public int Resets { get; private set; }

        public List<(int Trial, int Step, double Value)> Reports { get; } = new();

        public bool ReportAndCheckPrune(HyperparameterTrial<double> trial, int step, double value)
        {
            Reports.Add((trial.TrialNumber, step, value));
            return _stop(trial.TrialNumber, step);
        }

        public void Reset() => Resets++;
    }

    private static FeedForwardNeuralNetwork<double> Network() => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        }));

    private static async Task<HyperparameterOptimizationResult<double>> Run(
        Search search, SearchOptions options, FeedForwardNeuralNetwork<double>? network = null, params object[] rates)
    {
        network ??= Network();
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i, 0] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        var space = new HyperparameterSearchSpace();
        space.AddCategorical("learningrate", rates.Length == 0 ? new object[] { 0.1, 0.05, 0.0001 } : rates);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new() { MaxIterations = Epochs, BatchSize = Rows, UseEarlyStopping = false }))
            .ConfigureHyperparameterOptimizer(search, space, Math.Max(3, rates.Length), options)
            .BuildAsync(x, y);
        return result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("The search left no result.");
    }

    private static GridSearchOptimizer<double, Tensor<double>, Tensor<double>> Grid(bool maximize = false) => new(maximize);

    [Fact(Timeout = 120000)]
    public async Task AWeakTrial_IsStopped_AndCountsAsPruned()
    {
        var pruner = new TrialPruner<double>(maximize: false, warmupSteps: 2);
        var result = await Run(Grid(), new SearchOptions { Pruner = pruner });

        // The third rate hardly learns, so it is behind the median of the first two when the warm-up ends.
        Assert.Equal((2, 1, 0), (result.CompletedTrials, result.PrunedTrials, result.FailedTrials));
        var stopped = result.AllTrials.Single(trial => trial.Status == TrialStatus.Pruned);
        Assert.Equal(0.0001, stopped.Parameters["learningrate"]);
        Assert.Equal(new[] { 1, 2 }, stopped.IntermediateValues.Keys.OrderBy(epoch => epoch));
        Assert.False(stopped.UserAttributes.ContainsKey("error"));
        Assert.Equal(TrialStatus.Complete, result.BestTrial?.Status);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task ScoresKeepTheMetricsDirection_AndThePrunerGetsItsOwn(bool searchMaximizes, bool prunerMaximizes)
    {
        var pruner = new ScriptedPruner(prunerMaximizes, (trial, step) => trial == 1 && step == 4);
        var result = await Run(Grid(searchMaximizes), new SearchOptions { Pruner = pruner });

        Assert.Equal(1, pruner.Resets);
        Assert.Equal((2, 1), (result.CompletedTrials, result.PrunedTrials));
        Assert.Equal(Epochs + 4 + Epochs, pruner.Reports.Count);
        foreach (var (number, step, value) in pruner.Reports)
        {
            double score = result.AllTrials.Single(trial => trial.TrialNumber == number).IntermediateValues[step];
            Assert.True(score > 0.0, "An RMSE is positive.");
            Assert.Equal(prunerMaximizes ? -score : score, value);
        }

        Assert.Equal(
            result.AllTrials.Where(trial => trial.Status == TrialStatus.Complete).Min(trial => trial.ObjectiveValue),
            result.BestObjectiveValue);
    }

    /// <summary>Training one epoch at a time with a score after each doesn't change what is learned.</summary>
    [Fact(Timeout = 120000)]
    public async Task ATrialThatIsNotStopped_EndsWhereItEndsWithoutAPruner()
    {
        var network = Network();
        var copy = (FeedForwardNeuralNetwork<double>)network.DeepCopy();
        var pruner = new ScriptedPruner(maximize: false, (_, step) => step == Epochs);
        var watched = await Run(Grid(), new SearchOptions { Pruner = pruner }, network, 0.05);
        var plain = await Run(Grid(), new SearchOptions(), copy, 0.05);

        // The answer after the last epoch comes too late to stop anything.
        Assert.Equal(0, watched.PrunedTrials);
        Assert.Equal(plain.BestObjectiveValue, watched.BestObjectiveValue, 10);
    }

    [Fact(Timeout = 120000)]
    public async Task RandomAndBayesianSearch_ArePrunedToo()
    {
        foreach (Search search in new Search[]
        {
            new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, seed: 1),
            new BayesianOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, nInitialPoints: 1, seed: 1),
        })
        {
            var pruner = new ScriptedPruner(maximize: false, (trial, _) => trial == 1);
            var result = await Run(search, new SearchOptions { Pruner = pruner });
            Assert.Equal((2, 1, 0), (result.CompletedTrials, result.PrunedTrials, result.FailedTrials));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task WhenEveryTrialIsStopped_TheErrorNamesThePruner()
    {
        var error = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Run(Grid(), new SearchOptions { Pruner = new ScriptedPruner(false, (_, _) => true) }));
        Assert.Contains("Pruner", error.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task ACrossValidatorOrASearchThatStopsTrialsItself_IsRefused()
    {
        SearchOptions Options() => new() { Pruner = new TrialPruner<double>(maximize: false) };
        var folds = Options();
        folds.CrossValidator = new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(
            new CrossValidationOptions { NumberOfFolds = 2 });
        await Assert.ThrowsAsync<InvalidOperationException>(() => Run(Grid(), folds));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Run(new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), Options()));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Run(new HyperbandOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), Options()));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Run(new PopulationBasedTrainingOptimizer<double, Tensor<double>, Tensor<double>>(), Options()));
    }

    [Fact(Timeout = 120000)]
    public async Task AModelWithoutEpochs_IsRefused()
    {
        var x = new Matrix<double>(Rows, 1);
        for (int i = 0; i < Rows; i++) x[i, 0] = i;
        var y = new Vector<double>(Enumerable.Range(0, Rows).Select(i => 2.0 * i).ToArray());
        var space = new HyperparameterSearchSpace();
        space.AddCategorical("alpha", 0.1, 1.0);
        var error = await Assert.ThrowsAsync<NotSupportedException>(
            () => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new RidgeRegression<double>())
                .ConfigureHyperparameterOptimizer(
                    new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: false), space, 2,
                    new HyperparameterSearchOptions<double, Matrix<double>, Vector<double>>
                    {
                        Pruner = new TrialPruner<double>(maximize: false),
                    })
                .BuildAsync(x, y));
        Assert.Contains("epoch", error.Message);
    }

    /// <summary>A value from less training doesn't compare with one from more.</summary>
    [Fact]
    public void ATrialThatEndedEarlier_DoesNotCountAtLaterSteps()
    {
        var pruner = new TrialPruner<double>(maximize: true, warmupSteps: 0);
        for (int trial = 0; trial < 3; trial++) pruner.ReportAndCheckPrune($"short {trial}", 1, 0.9);
        Assert.True(pruner.ReportAndCheckPrune("long", 1, 0.5));
        Assert.False(pruner.ReportAndCheckPrune("long", 2, 0.5));
    }

    [Fact]
    public void AThreshold_BelongsToThresholdPruning()
    {
        Assert.Throws<ArgumentException>(() => new TrialPruner<double>(strategy: PruningStrategy.ThresholdPruning));
        Assert.Throws<ArgumentException>(() => new TrialPruner<double>(threshold: 0.5));
        var errors = new TrialPruner<double>(false, PruningStrategy.ThresholdPruning, warmupSteps: 0, threshold: 2.0);
        Assert.False(errors.ReportAndCheckPrune("trial", 1, 1.9));
        Assert.True(errors.ReportAndCheckPrune("trial", 2, 2.1));
        Assert.True(errors.ReportAndCheckPrune("trial", 3, double.NaN));
    }
}
