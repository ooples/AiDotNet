using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Model = AiDotNet.Interfaces.IFullModel<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;
using SearchOptions = AiDotNet.Models.Options.HyperparameterSearchOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>A hyperparameter search whose models come from a factory.</summary>
public class ModelFactorySearchTests
{
    private const int Rows = 60;
    private static readonly object[] Alphas = { 1e-3, 1.0, 100.0, 1e5 };

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3);
        var x = new Matrix<double>(Rows, 4);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = random.NextDouble() * 2 - 1;
            y[i] = 3 * x[i, 0] - 2 * x[i, 1] + (random.NextDouble() - 0.5) * 2;
        }

        return (x, y);
    }

    private static HyperparameterSearchSpace Space(string name, params object[] choices)
    {
        var space = new HyperparameterSearchSpace();
        space.AddCategorical(name, choices);
        return space;
    }

    private static AiModelBuilder<double, Matrix<double>, Vector<double>> Builder(
        HyperparameterSearchSpace space, Func<HyperparameterValues, Model>? factory)
    {
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureHyperparameterOptimizer(
            new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(), space, 20,
            new SearchOptions { ModelFactory = factory });
        return builder;
    }

    private static Task<AiModelResult<double, Matrix<double>, Vector<double>>> Build(
        IAiModelBuilder<double, Matrix<double>, Vector<double>> builder)
    {
        var (x, y) = Data();
        return builder.BuildAsync(x, y);
    }

    private static List<double> Scores(AiModelResult<double, Matrix<double>, Vector<double>> result)
        => (result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("The search left no result."))
            .AllTrials.Select(trial => trial.ObjectiveValue).ToList();

    private static Model Ridge(HyperparameterValues values)
        => new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = values.Get<double>("alpha") });

    [Fact]
    public async Task AFactory_GivesTheSameSearchAsTheModelsOwnOption_AndTheBuilderCanBeUsedAgain()
    {
        var expected = await Build(Builder(Space("Alpha", Alphas), null).ConfigureModel(new RidgeRegression<double>()));
        var builder = Builder(Space("alpha", Alphas), Ridge);
        var (x, _) = Data();
        for (int run = 0; run < 2; run++)
        {
            var actual = await Build(builder);
            Assert.Equal(Scores(expected), Scores(actual));
            Assert.Equal(expected.Predict(x).ToArray(), actual.Predict(x).ToArray());
        }
    }

    [Fact]
    public async Task ANameTheFactoryDoesNotRead_SetsTheModelsOption()
    {
        var expected = await Build(Builder(Space("alpha", Alphas), Ridge));
        var actual = await Build(Builder(Space("alpha", Alphas), _ => new RidgeRegression<double>()));
        Assert.Equal(Scores(expected), Scores(actual));
        Assert.True(Scores(actual).Distinct().Count() > 1);
    }

    [Fact]
    public async Task TheKindOfModel_CanBeSearched()
    {
        var space = Space("kind", "ridge", "polynomial");
        space.AddCategorical("alpha", 0.5, 5.0);
        var kinds = new List<string>();
        var result = await Build(Builder(space, values =>
        {
            string kind = values.Get<string>("kind");
            kinds.Add(kind);
            return kind == "ridge" ? Ridge(values) : new PolynomialRegression<double>();
        }));

        Assert.Contains("ridge", kinds);
        Assert.Contains("polynomial", kinds);
        Assert.Equal(4, result.HyperparameterOptimizationResult?.CompletedTrials);
    }

    [Fact]
    public async Task AnUnusedName_Throws_UnlessItsPrefixSaysTheFactoryUsesIt()
    {
        var space = Space("alpha", Alphas);
        space.AddCategorical("rare", 1, 2);
        int calls = 0;
        var error = await Assert.ThrowsAsync<ArgumentException>(() => Build(Builder(space, values =>
        {
            calls++;
            return Ridge(values);
        })));
        Assert.Contains("factory.rare", error.Message);
        Assert.Equal(20, calls);

        space = Space("alpha", Alphas);
        space.AddCategorical("factory.rare", 1, 2);
        calls = 0;
        await Build(Builder(space, values =>
        {
            calls++;
            Assert.True(values.Contains("rare"));
            Assert.False(values.Contains("missing"));
            return Ridge(values);
        }));

        // One probe, the eight combinations and the winner.
        Assert.Equal(10, calls);
    }

    [Fact]
    public async Task AWrongFactory_IsRefused()
    {
        var both = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Build(Builder(Space("alpha", Alphas), Ridge).ConfigureModel(new RidgeRegression<double>())));
        Assert.Contains("ConfigureModel", both.Message);

        var single = new RidgeRegression<double>();
        var same = await Assert.ThrowsAnyAsync<InvalidOperationException>(
            () => Build(Builder(Space("alpha", Alphas), _ => single)));
        Assert.Contains("same model twice", same.Message);

        var unknown = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Build(Builder(Space("alpha", Alphas), values =>
            {
                values.Get<double>("alhpa");
                return new RidgeRegression<double>();
            })));
        Assert.Contains("alhpa", unknown.Message);
        Assert.Contains("alpha", unknown.Message);
    }

    [Fact]
    public async Task ANetworksWidth_CanBeSearched_WithTheConfiguredLossAndOptimizer()
    {
        var (matrix, targets) = Data();
        var x = new Tensor<float>(new[] { Rows, 4 });
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = (float)matrix[i, j];
            y[i, 0] = (float)targets[i];
        }

        var loss = new MeanAbsoluteErrorLoss<float>();
        var built = new List<FeedForwardNeuralNetwork<float>>();
        var space = new HyperparameterSearchSpace();
        space.AddCategorical("width", 1, 16);
        space.AddCategorical("optimizer.InitialLearningRate", 0.02, 1e-6);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    MaxIterations = 30, BatchSize = 8, Seed = 11, UseAdaptiveLearningRate = false, UseEarlyStopping = false,
                }))
            .ConfigureLossFunction(loss)
            .ConfigureHyperparameterOptimizer(
                new GridSearchOptimizer<float, Tensor<float>, Tensor<float>>(), space, 20,
                new HyperparameterSearchOptions<float, Tensor<float>, Tensor<float>>
                {
                    ModelFactory = values =>
                    {
                        var network = new FeedForwardNeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
                            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1,
                            layers: new List<ILayer<float>>
                            {
                                new InputLayer<float>(4),
                                new DenseLayer<float>(values.Get<int>("width"), activationFunction: new ReLUActivation<float>()),
                                new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
                            }));
                        built.Add(network);
                        return network;
                    },
                })
            .BuildAsync(x, y);

        var search = result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("No search result.");
        Assert.Equal(4, search.CompletedTrials);
        Assert.Equal(0.02, search.BestParameters["optimizer.InitialLearningRate"]);
        Assert.Equal(6, built.Count);

        // The first is the probe; the others are trained.
        Assert.All(built.Skip(1), network => Assert.Same(loss, network.DefaultLossFunction));
    }
}
