using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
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

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A build with a hyperparameter search trains the final model with the winning values, picks the lowest error whichever
/// way the search class ranks, and starts every trial from the configured weights.
/// </summary>
public class SearchedTrainingTests
{
    private const int Rows = 40;

    // One that learns, one that hardly moves and one that overshoots.
    private static readonly double[] Rates = { 0.03, 1e-6, 30.0 };

    private static (Tensor<double> X, Tensor<double> Y) Data()
    {
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            double a = Math.Sin(i), b = Math.Cos(2.3 * i);
            (x[i, 0], x[i, 1], y[i, 0]) = (a, b, (2.0 * a) - b + 0.5);
        }

        return (x, y);
    }

    private static FeedForwardNeuralNetwork<double> Network()
    {
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
            layers: new List<ILayer<double>>
            {
                new InputLayer<double>(2),
                new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
            }));
        network.Predict(Data().X);
        var weights = new Vector<double>(network.GetParameters().Length);
        for (int i = 0; i < weights.Length; i++) weights[i] = 0.4 * Math.Sin(i + 1);
        network.SetParameters(weights);
        return network;
    }

    private static (IAiModelBuilder<double, Tensor<double>, Tensor<double>> Builder, FeedForwardNeuralNetwork<double> Network)
        Configured(double rate)
    {
        var network = Network();
        return (new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = rate, MaxIterations = 15, BatchSize = 8, Seed = 5,
                })), network);
    }

    private static async Task<(HyperparameterOptimizationResult<double> Search, double[] Weights)> SearchAsync(
        bool maximize, IEnumerable<double> rates, bool direct = false)
    {
        var (x, y) = Data();
        var space = new HyperparameterSearchSpace();
        object[] values = rates.Select(rate => (object)rate).ToArray();
        space.AddCategorical("learning_rate", values);
        var (builder, network) = Configured(0.001);
        if (direct) builder.ConfigureMemoryManagement(new AiDotNet.Training.Memory.TrainingMemoryConfig());
        var result = await builder.ConfigureHyperparameterOptimizer(
            new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize), space, values.Length).BuildAsync(x, y);
        return (result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("No search result."),
            network.GetParameters().ToArray());
    }

    private static Dictionary<double, double> ErrorOfRate(HyperparameterOptimizationResult<double> search)
        => search.AllTrials.ToDictionary(trial => (double)trial.Parameters["learning_rate"], trial => trial.ObjectiveValue);

    /// <summary>The winner comes first, so that the last trial's values are not the best ones.</summary>
    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheFinalTraining_UsesTheLowestErrorsValues(bool maximize)
    {
        var (search, weights) = await SearchAsync(maximize, Rates);
        var errors = ErrorOfRate(search);
        Assert.Equal(3, errors.Count);
        Assert.All(errors.Values, error => Assert.True(error >= 0.0, $"An error is reported as {error}."));
        Assert.Equal(0.03, errors.OrderBy(entry => entry.Value).First().Key);
        Assert.Equal(0.03, search.BestParameters["learning_rate"]);
        Assert.Equal(errors[0.03], search.BestObjectiveValue);

        // The same as training with that rate and no search.
        var (x, y) = Data();
        var (builder, network) = Configured(0.03);
        await builder.BuildAsync(x, y);
        double[] expected = network.GetParameters().ToArray();
        Assert.Equal(expected.Length, weights.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], weights[i], 10);
    }

    [Fact(Timeout = 300000)]
    public async Task DirectTraining_InstallsTheWinnerWithItsLiveLearningRate()
    {
        var (_, searched) = await SearchAsync(false, new[] { 0.03 }, direct: true);
        var (x, y) = Data();
        var (builder, network) = Configured(0.03);
        builder.ConfigureMemoryManagement(new AiDotNet.Training.Memory.TrainingMemoryConfig());
        await builder.BuildAsync(x, y);

        var expected = network.GetParameters().ToArray();
        Assert.Equal(expected.Length, searched.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], searched[i], 10);
    }

    [Fact(Timeout = 300000)]
    public async Task ATrialsError_DoesNotDependOnTheTrialsBeforeIt()
    {
        var forwards = ErrorOfRate((await SearchAsync(maximize: false, Rates)).Search);
        var backwards = ErrorOfRate((await SearchAsync(maximize: false, Rates.AsEnumerable().Reverse())).Search);
        foreach (double rate in Rates) Assert.Equal(forwards[rate], backwards[rate], 10);
    }

    /// <summary>
    /// The default optimizer of a build stayed in the builder after a search, so the next build took it for one the caller
    /// had configured.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task ASearchWithoutAConfiguredOptimizer_LeavesNoneForTheNextBuild()
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        var space = new HyperparameterSearchSpace();
        space.AddCategorical("max_iterations", 2, 3);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureHyperparameterOptimizer(
            new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: false), space, 2);
        var view = (IConfiguredView<double, Matrix<double>, Vector<double>>)builder;

        foreach (var model in new IFullModel<double, Matrix<double>, Vector<double>>[]
        {
            new MultipleRegression<double>(),
            new RandomForestRegression<double>(new RandomForestRegressionOptions { Seed = 7 }),
        })
        {
            var result = await builder.ConfigureModel(model)
                .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y))
                .BuildAsync();

            // A failed search is only reported as a warning, and it would leave no optimizer either.
            Assert.NotNull(result.HyperparameterOptimizationResult?.BestTrial);
            Assert.Null(view.ConfiguredOptimizer);
        }
    }

    /// <summary>The ensembles that train their member trees on shared columns, with their default options and a seed.</summary>
    private static IFullModel<double, Matrix<double>, Vector<double>> ColumnTrainedEnsemble(string name, int? seed) => name switch
    {
        "RandomForestRegression" => new RandomForestRegression<double>(new RandomForestRegressionOptions { Seed = seed }),
        "GradientBoostingRegression" => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { Seed = seed }),
        "QuantileRegressionForests" => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { Seed = seed }),
        "GradientBoostingClassifier" => new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { Seed = seed }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model.")
    };

    /// <summary>
    /// A member tree drew its features from a random generator that only the matrix path created, so these models failed
    /// with a NullReferenceException on every dataset.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("RandomForestRegression", null)]
    [InlineData("RandomForestRegression", 7)]
    [InlineData("GradientBoostingRegression", null)]
    [InlineData("GradientBoostingRegression", 7)]
    [InlineData("QuantileRegressionForests", null)]
    [InlineData("QuantileRegressionForests", 7)]
    [InlineData("GradientBoostingClassifier", null)]
    [InlineData("GradientBoostingClassifier", 7)]
    public async Task Ensembles_TrainThroughTheBuilder_AndRepeatWithASeed(string name, int? seed)
    {
        var x = new Matrix<double>(120, 2);
        var y = new Vector<double>(120);
        for (int i = 0; i < 120; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i] = 50 + (20 * x[i, 0]) - (10 * x[i, 1]);
        }

        if (name.EndsWith("Classifier", StringComparison.Ordinal)) y = new Vector<double>(y.Select(value => value > 50 ? 1.0 : 0.0));

        async Task<double[]> Predictions()
        {
            var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(ColumnTrainedEnsemble(name, seed))
                .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y))
                .BuildAsync();
            return result.Predict(x).ToArray();
        }

        double[] first = await Predictions();
        Assert.True(first.Distinct().Count() > 1, "The model learned nothing.");
        Assert.All(first, value => Assert.False(double.IsNaN(value)));
        if (seed is not null) Assert.Equal(first, await Predictions());
    }
}
