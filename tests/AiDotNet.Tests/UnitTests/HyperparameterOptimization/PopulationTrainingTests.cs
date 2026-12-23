using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Population = AiDotNet.HyperparameterOptimization.PopulationBasedTrainingOptimizer<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using SearchOptions = AiDotNet.Models.Options.HyperparameterSearchOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>Population-based training as in Jaderberg et al. (2017), arXiv:1711.09846.</summary>
public class PopulationTrainingTests
{
    private const int Rows = 40;
    private const int Epochs = 12;

    private static HyperparameterSearchSpace Numbers()
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("x", 0.0, 1000.0);
        return space;
    }

    /// <summary>Truncation: the weakest fifth copies the strongest fifth, and each number becomes 1.2 or 0.8 times as large.</summary>
    [Fact]
    public void WeakMembers_CopyTheStrongest_AndPerturbTheirSettings()
    {
        var steps = new List<Dictionary<string, object>>();
        var search = new PopulationBasedTrainingOptimizer<double, double[], double>(
            maximize: true, populationSize: 10, readyInterval: 2, seed: 3);
        search.Optimize(
            values =>
            {
                steps.Add(new Dictionary<string, object>(values));
                return (int)values["member_id"];
            },
            Numbers(), 30);

        Assert.All(steps.Take(20), step => Assert.False(step.ContainsKey("source_member_id")));
        var copies = steps.Skip(20).Where(step => step.ContainsKey("source_member_id")).ToList();
        Assert.Equal(new[] { 0, 1 }, copies.Select(step => (int)step["member_id"]).OrderBy(id => id));
        foreach (var copy in copies)
        {
            int source = (int)copy["source_member_id"];
            Assert.InRange(source, 8, 9);
            double before = (double)steps.Single(step => (int)step["member_id"] == source && (int)step["step"] == 2)["x"];
            double after = (double)copy["x"];
            Assert.True(
                Math.Abs(after - Math.Min(1000.0, before * 1.2)) < 1e-9 || Math.Abs(after - (before * 0.8)) < 1e-9,
                $"{before} became {after}.");
        }
    }

    /// <summary>Binary tournament: a member only ever copies a better one, and the best copies nobody.</summary>
    [Fact]
    public void ABinaryTournament_CopiesOnlyBetterMembers()
    {
        var copies = new List<(int Source, int Copy)>();
        var search = new PopulationBasedTrainingOptimizer<double, double[], double>(
            maximize: false, populationSize: 6, readyInterval: 1, exploitStrategy: ExploitStrategy.Binary, seed: 1);
        search.Optimize(
            values =>
            {
                if (values.TryGetValue("source_member_id", out object? source)) copies.Add(((int)source, (int)values["member_id"]));
                return (int)values["member_id"];
            },
            Numbers(), 60);
        Assert.NotEmpty(copies);
        Assert.All(copies, pair => Assert.True(pair.Source < pair.Copy));
        Assert.True(copies.Select(pair => pair.Source).Distinct().Count() > 1);
    }

    /// <summary>A member whose step failed is the first to be replaced, and an earlier better score doesn't win.</summary>
    [Fact]
    public void AFailedMember_CopiesAnother_AndOnlyTheLastStepCanWin()
    {
        var replaced = new List<int>();
        var search = new PopulationBasedTrainingOptimizer<double, double[], double>(
            maximize: true, populationSize: 5, readyInterval: 1, seed: 2);
        var result = search.Optimize(
            values =>
            {
                int member = (int)values["member_id"];
                if (values.ContainsKey("source_member_id")) replaced.Add(member);
                if ((int)values["step"] == 1) return member == 4 ? throw new InvalidOperationException("Diverged.") : 100.0 + member;
                return member;
            },
            Numbers(), 10);
        Assert.Equal(new[] { 4 }, replaced);
        Assert.Equal(1, result.FailedTrials);
        Assert.Equal(4.0, result.BestObjectiveValue);
        Assert.Equal(2, result.BestParameters["step"]);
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

    private static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> Adam(ILearningRateScheduler? schedule = null)
        => new() { MaxIterations = Epochs, BatchSize = Rows, UseEarlyStopping = false, LearningRateScheduler = schedule };

    private static CountingNetwork Network() => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        }));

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

    private static HyperparameterSearchSpace Rates(params object[] rates)
    {
        var space = new HyperparameterSearchSpace();
        if (rates.Length > 0) space.AddCategorical("learningrate", rates);
        else space.AddContinuous("learningrate", 0.001, 0.2, logScale: true);
        return space;
    }

    private static Population Members(int size = 4, int readyInterval = 1)
        => new(maximize: false, populationSize: size, readyInterval: readyInterval, seed: 1);

    private static Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Run(
        IFullModel<double, Tensor<double>, Tensor<double>> network, IHyperparameterOptimizer<double, Tensor<double>, Tensor<double>> search,
        HyperparameterSearchSpace space, int trials, SearchOptions? options = null, bool configureOptimizer = false,
        ILearningRateScheduler? schedule = null)
    {
        var (x, y) = Data();
        CountingNetwork.Steps = 0;
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureHyperparameterOptimizer(search, space, trials, options);
        if (configureOptimizer)
        {
            builder.ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network, Adam(schedule)));
        }

        return builder.BuildAsync(x, y);
    }

    private static HyperparameterOptimizationResult<double> SearchOf(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("The search left no result.");

    /// <summary>
    /// With one learning rate to choose from, every member, copied or not, must end exactly where one uninterrupted
    /// training ends. That needs the weights as well as the optimizer's state.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ACopiedMember_GoesOnWithTheWeightsAndTheOptimizerState(bool configureOptimizer)
    {
        var network = Network();
        var copy = network.DeepCopy();
        var population = SearchOf(await Run(network, Members(), Rates(0.05), trials: 16, configureOptimizer: configureOptimizer));
        Assert.Equal(16, population.CompletedTrials);
        Assert.Contains(population.AllTrials, trial => trial.Parameters.ContainsKey("source_member_id"));

        var grid = SearchOf(await Run(
            copy, new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false), Rates(0.05), trials: 1,
            configureOptimizer: configureOptimizer));
        Assert.All(
            population.AllTrials.Where(trial => (int)trial.Parameters["step"] == 4),
            trial => Assert.Equal(grid.BestObjectiveValue, trial.ObjectiveValue, 10));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheBestMember_IsTheFinalModel_WithoutMoreTraining(bool configureOptimizer)
    {
        var (x, _) = Data();
        var predictions = new List<double[]>();
        double Score(Tensor<double> actual, Tensor<double> predicted)
        {
            predictions.Add(predicted.ToArray());
            return actual.ToArray().Zip(predicted.ToArray(), (a, p) => (a - p) * (a - p)).Average();
        }

        var result = await Run(
            Network(), Members(), Rates(), trials: 17, new SearchOptions { Scorer = Score, ScorerGreaterIsBetter = false },
            configureOptimizer);
        var search = SearchOf(result);

        // Four members in four parts; the seventeenth trial would not fill a generation.
        Assert.Equal(16, search.AllTrials.Count);
        if (!configureOptimizer) Assert.Equal(4 * Epochs, CountingNetwork.Steps);
        Assert.Equal(4, search.BestParameters["step"]);
        double lowest = search.AllTrials.Where(trial => (int)trial.Parameters["step"] == 4).Min(trial => trial.ObjectiveValue);
        Assert.Equal(lowest, search.BestObjectiveValue);

        // The returned model gives the predictions the best trial was scored with.
        double[] scored = predictions[search.BestTrial?.TrialNumber ?? -1];
        double[] final = result.Predict(x).ToArray();
        Assert.All(scored, value => Assert.Contains(final, other => Math.Abs(other - value) < 1e-9));
    }

    [Fact(Timeout = 120000)]
    public async Task WhatCannotChangeDuringTraining_IsRefused()
    {
        async Task<string> Refused<TException>(
            HyperparameterSearchSpace space, int trials = 16, SearchOptions? options = null, ILearningRateScheduler? schedule = null)
            where TException : Exception
            => (await Assert.ThrowsAnyAsync<TException>(
                () => Run(Network(), Members(), space, trials, options, configureOptimizer: true, schedule))).Message;

        var epochs = Rates();
        epochs.AddInteger("epochs", 1, 5);
        Assert.Contains("epochs", await Refused<NotSupportedException>(epochs));
        var ownName = Rates();
        ownName.AddInteger("step", 1, 5);
        Assert.Contains("step", await Refused<ArgumentException>(ownName));
        Assert.Contains("schedule", await Refused<NotSupportedException>(Rates(), schedule: new StepLRScheduler(0.1, 5)));
        Assert.Contains("Cross-validation", await Refused<NotSupportedException>(Rates(), options: new SearchOptions
        {
            CrossValidator = new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(
                new CrossValidationOptions { NumberOfFolds = 2 }),
        }));

        // One generation: nobody would ever copy. Thirteen: more parts than epochs.
        Assert.Contains("copy", await Refused<InvalidOperationException>(Rates(), trials: 4));
        Assert.Contains("epochs", await Refused<InvalidOperationException>(Rates(), trials: 52));
    }
}
