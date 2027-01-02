using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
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

    [Fact(Timeout = 120000)]
    public async Task FailingHyperparameterSearch_SurfacesTrialFailureInsteadOfSwallowing()
    {
        var (x, y) = Data();
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("learning_rate", 1e-3, 1e-2);
        var network = Network();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new ThrowingTrialOptimizer(network));

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            builder.ConfigureHyperparameterOptimizer(
                new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, seed: 7),
                space,
                nTrials: 2).BuildAsync(x, y));

        Assert.Contains("The hyperparameter search failed", ex.Message, StringComparison.Ordinal);
        Assert.Contains("simulated trial failure", ex.Message, StringComparison.Ordinal);
        var inner = Assert.IsType<FormatException>(ex.InnerException);
        Assert.Contains("simulated trial failure", inner.Message, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task FailingHyperparameterOptimizer_PropagatesDirectException()
    {
        var (x, y) = Data();
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("learning_rate", 1e-3, 1e-2);
        var (builder, _) = Configured(0.01);

        var failingSearch = new DirectlyThrowingSearch();
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            builder.ConfigureHyperparameterOptimizer(failingSearch, space, nTrials: 1).BuildAsync(x, y));

        Assert.Equal("direct search failure", ex.Message);
    }

    private sealed class ThrowingTrialOptimizer : AdamOptimizer<double, Tensor<double>, Tensor<double>>
    {
        public ThrowingTrialOptimizer(IFullModel<double, Tensor<double>, Tensor<double>> model)
            : base(model, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01,
                MaxIterations = 2,
                BatchSize = 8,
                Seed = 5,
            })
        {
        }

        public override OptimizationResult<double, Tensor<double>, Tensor<double>> Optimize(
            AiDotNet.Models.Inputs.OptimizationInputData<double, Tensor<double>, Tensor<double>> inputData)
        {
            throw new FormatException("simulated trial failure");
        }
    }

    private sealed class DirectlyThrowingSearch : RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>
    {
        public DirectlyThrowingSearch() : base(maximize: false, seed: 7) { }

        public override HyperparameterOptimizationResult<double> Optimize(
            Func<Dictionary<string, object>, double> objectiveFunction,
            HyperparameterSearchSpace searchSpace,
            int nTrials)
        {
            throw new InvalidOperationException("direct search failure");
        }
    }
}
