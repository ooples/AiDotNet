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
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Search = AiDotNet.Interfaces.IHyperparameterOptimizer<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using SearchOptions = AiDotNet.Models.Options.HyperparameterSearchOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>
/// ASHA and Hyperband give each trial a share of the configured epochs, a network goes on from where it stopped, and the
/// winner is one that was trained fully.
/// </summary>
public class TrialBudgetTests
{
    private const int Rows = 40;
    private const int Epochs = 18;

    private static HyperparameterSearchSpace Space(params object[] rates)
    {
        var space = new HyperparameterSearchSpace();
        space.AddCategorical("learningrate", rates);
        return space;
    }

    private static int ResourceOf(IReadOnlyDictionary<string, object> values) => (int)values["resource"];

    /// <summary>
    /// Worked out by hand from algorithm 2 of Li et al., "A System for Massively Parallel Hyperparameter Tuning": trial
    /// after trial is worse than the one before.
    /// </summary>
    [Fact]
    public void Asha_PromotesTheBestShareOfEachRung()
    {
        var search = new ASHAOptimizer<double, double[], double>(maximize: false, maxResource: 9, seed: 1);
        int order = 0;
        var values = new HyperparameterSearchSpace();
        values.AddContinuous("x", 0.0, 1.0);
        var firstSeen = new Dictionary<double, double>();
        double Objective(Dictionary<string, object> trial)
        {
            double x = (double)trial["x"];
            if (!firstSeen.TryGetValue(x, out double score)) firstSeen[x] = score = order++;
            return score;
        }

        var result = search.Optimize(Objective, values, 9);

        Assert.Equal(new[] { 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 9 }, result.AllTrials.Select(t => ResourceOf(t.Parameters)));
        Assert.Equal(new double[] { 0, 1, 2, 0, 3, 4, 5, 1, 6, 7, 8, 2, 0 }, result.AllTrials.Select(t => t.ObjectiveValue));
        Assert.Equal(9, ResourceOf(result.BestParameters));
    }

    [Fact]
    public void Asha_WithFewTrials_StillTrainsOneFully()
    {
        var search = new ASHAOptimizer<double, double[], double>(maximize: false, maxResource: 9, seed: 1);
        var result = search.Optimize(trial => (double)trial["learningrate"], Space(0.1, 0.2), 2);
        Assert.Equal(new[] { 1, 1, 3, 9 }, result.AllTrials.Select(t => ResourceOf(t.Parameters)));
    }

    [Theory]
    [InlineData(81, 5)]
    [InlineData(243, 6)]
    [InlineData(80, 4)]
    public void Hyperband_EveryBracketEndsWithTheFullBudget(int maxResource, int brackets)
    {
        var search = new HyperbandOptimizer<double, double[], double>(maxResource: maxResource);
        Assert.Equal(brackets, search.NumBrackets);
        Assert.All(search.GetBracketInfo(), bracket => Assert.Equal(maxResource, bracket.Rounds.Last().Resource));
    }

    [Fact]
    public void TheWinner_IsFullyTrained_EvenWhenAShorterTrialScoredBetter()
    {
        double Overfits(Dictionary<string, object> trial) => ResourceOf(trial);
        var hyperband = new HyperbandOptimizer<double, double[], double>(maximize: false, maxResource: 9, seed: 1)
            .Optimize(Overfits, Space(0.1, 0.2), 12);
        var asha = new ASHAOptimizer<double, double[], double>(maximize: false, maxResource: 9, seed: 1)
            .Optimize(Overfits, Space(0.1, 0.2), 12);
        Assert.Equal(9.0, hyperband.BestObjectiveValue);
        Assert.Equal(9.0, asha.BestObjectiveValue);
    }

    /// <summary>Counts training steps over all copies the search makes. Every epoch here is one step.</summary>
    private sealed class CountingNetwork : FeedForwardNeuralNetwork<double>
    {
        public CountingNetwork(NeuralNetworkArchitecture<double> architecture) : base(architecture)
            => SetBaseTrainOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(this, Adam()));

        public static int Steps { get; set; }

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            Steps++;
            base.Train(input, expectedOutput);
        }
    }

    private static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> Adam()
        => new() { MaxIterations = Epochs, BatchSize = Rows, UseEarlyStopping = false };

    private static CountingNetwork Network() => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        }));

    private static Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Run(
        IFullModel<double, Tensor<double>, Tensor<double>> network, Search search, int trials, SearchOptions? options = null,
        HyperparameterSearchSpace? space = null, bool configureOptimizer = false, int? rowsPerQueryGroup = null)
    {
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i, 0] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        CountingNetwork.Steps = 0;
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureHyperparameterOptimizer(search, space ?? Space(0.05), trials, options);
        if (configureOptimizer)
        {
            builder.ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network, Adam()));
        }

        return rowsPerQueryGroup is not { } size
            ? builder.BuildAsync(x, y)
            : builder.BuildAsync(x, y, new TrainingRowData<double, Tensor<double>, Tensor<double>>
            {
                QueryGroups = Enumerable.Range(0, Rows).Select(row => row / size).ToArray(),
            });
    }

    private static HyperparameterOptimizationResult<double> SearchOf(
        AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("The search left no result.");

    [Fact(Timeout = 120000)]
    public async Task APromotedNetwork_GoesOnTraining_AndEndsWhereOneRunEnds()
    {
        var network = Network();
        var copy = network.DeepCopy();
        var asha = SearchOf(await Run(
            network, new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), trials: 2));

        // Two trials of 2 epochs; the better one goes on to 6 and then 18. The final fit takes 18 more. Trained again at
        // each rung, the search alone would take 2 + 2 + 6 + 18.
        Assert.Equal(new[] { 1, 1, 3, 9 }, asha.AllTrials.Select(t => ResourceOf(t.Parameters)));
        Assert.Equal(2 + 2 + 4 + 12 + Epochs, CountingNetwork.Steps);

        var grid = SearchOf(await Run(copy, new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(), trials: 1));
        Assert.Equal(grid.BestObjectiveValue, asha.BestObjectiveValue, 10);
    }

    /// <summary>A configured optimizer runs its own loop, which goes on as well.</summary>
    [Fact(Timeout = 120000)]
    public async Task WithAConfiguredOptimizer_APromotedTrialEndsWhereOneRunEnds()
    {
        var network = Network();
        var copy = network.DeepCopy();
        var asha = SearchOf(await Run(
            network, new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), trials: 2,
            configureOptimizer: true));
        Assert.Equal(new[] { 1, 1, 3, 9 }, asha.AllTrials.Select(t => ResourceOf(t.Parameters)));
        Assert.Equal(4, asha.CompletedTrials);

        var grid = SearchOf(await Run(
            copy, new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(), trials: 1, configureOptimizer: true));
        Assert.Equal(grid.BestObjectiveValue, asha.BestObjectiveValue, 10);
    }

    [Fact(Timeout = 120000)]
    public async Task RestartPromotedTrials_TrainsEveryStageFromTheStart()
    {
        var options = new SearchOptions { RestartPromotedTrials = true };
        var asha = SearchOf(await Run(
            Network(), new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), trials: 2, options));
        Assert.Equal(4, asha.CompletedTrials);
        Assert.Equal(2 + 2 + 6 + 18 + Epochs, CountingNetwork.Steps);
    }

    [Fact(Timeout = 120000)]
    public async Task RestartPromotedTrials_IsRefusedByASearchThatPromotesNothing()
    {
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(
            Network(), new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(), trials: 1,
            new SearchOptions { RestartPromotedTrials = true }));
        Assert.Contains("RestartPromotedTrials", error.Message);
    }

    /// <summary>A network that trains one query group at a time goes on as well.</summary>
    [Fact(Timeout = 120000)]
    public async Task WithQueryGroups_APromotedTrialEndsWhereOneRunEnds()
    {
        var network = Network();
        var copy = network.DeepCopy();
        var asha = SearchOf(await Run(
            network, new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), trials: 2,
            rowsPerQueryGroup: 5));
        int steps = CountingNetwork.Steps;
        var grid = SearchOf(await Run(
            copy, new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(), trials: 1, rowsPerQueryGroup: 5));

        // Epochs, each of one step per group: 2 + 2 + 4 + 12 in the search, and 18 in the grid search's only trial. Both
        // builds end with 18 more.
        Assert.Equal((2 + 2 + 4 + 12 + Epochs) * CountingNetwork.Steps, (Epochs + Epochs) * steps);
        Assert.Equal(grid.BestObjectiveValue, asha.BestObjectiveValue, 10);
    }

    private static KFoldCrossValidator<double, Tensor<double>, Tensor<double>> TwoFolds()
        => new(new CrossValidationOptions { NumberOfFolds = 2, ShuffleData = false });

    /// <summary>A cross-validator of the user's own, which hides how its folds are trained.</summary>
    private sealed class OwnValidator : ICrossValidator<double, Tensor<double>, Tensor<double>>
    {
        public List<int> Epochs { get; } = new();

        public CrossValidationResult<double, Tensor<double>, Tensor<double>> Validate(
            IFullModel<double, Tensor<double>, Tensor<double>> model, Tensor<double> X, Tensor<double> y,
            IOptimizer<double, Tensor<double>, Tensor<double>> optimizer,
            TrainingRowData<double, Tensor<double>, Tensor<double>>? rowData = null)
        {
            Epochs.Add(optimizer.GetOptions().MaxIterations);
            return TwoFolds().Validate(model, X, y, optimizer, rowData);
        }
    }

    /// <summary>Every fold goes on, so the score is the one of folds that were trained in one go.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ACrossValidatedTrial_EndsWhereOneRunOfItsFoldsEnds(bool configureOptimizer)
    {
        var network = Network();
        var copy = network.DeepCopy();
        var asha = SearchOf(await Run(
            network, new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), trials: 2,
            new SearchOptions { CrossValidator = TwoFolds() }, configureOptimizer: configureOptimizer));
        Assert.Equal(new[] { 1, 1, 3, 9 }, asha.AllTrials.Select(t => ResourceOf(t.Parameters)));
        Assert.Equal(4, asha.CompletedTrials);

        var grid = SearchOf(await Run(
            copy, new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(), trials: 1,
            new SearchOptions { CrossValidator = TwoFolds() }, configureOptimizer: configureOptimizer));
        Assert.Equal(grid.BestObjectiveValue, asha.BestObjectiveValue, 10);
    }

    /// <summary>Folds that cannot be paused start again, each time for the epochs of their stage.</summary>
    [Fact(Timeout = 120000)]
    public async Task ACrossValidatorOfTheUsersOwn_StartsAgain()
    {
        var validator = new OwnValidator();
        var asha = SearchOf(await Run(
            Network(), new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maxResource: 9, seed: 1), trials: 2,
            new SearchOptions { CrossValidator = validator }));
        Assert.Equal(4, asha.CompletedTrials);
        Assert.Equal(new[] { 2, 2, 6, 18 }, validator.Epochs);
    }

    [Fact(Timeout = 120000)]
    public async Task TheBudgetsName_CannotBeSearched()
    {
        var space = Space(0.05);
        space.AddCategorical("resource", 1, 2);
        var error = await Assert.ThrowsAsync<ArgumentException>(() => Run(
            Network(), new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(), trials: 2, space: space));
        Assert.Contains("resource", error.Message);
    }
}
