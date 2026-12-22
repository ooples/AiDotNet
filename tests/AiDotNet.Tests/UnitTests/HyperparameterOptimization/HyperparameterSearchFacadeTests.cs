using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Classification.Neighbors;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Search = AiDotNet.Interfaces.IHyperparameterOptimizer<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;
using SearchOptions = AiDotNet.Models.Options.HyperparameterSearchOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;
using TabularAdam = AiDotNet.Models.Options.AdamOptimizerOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>
/// Hyperparameter search through the builder: trials really differ, the best one wins whichever direction the search
/// optimizer was built for, and its values train the final model.
/// </summary>
public class HyperparameterSearchFacadeTests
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

    private static GridSearchOptimizer<double, Matrix<double>, Vector<double>> Grid(bool maximize = true) => new(maximize);

    private static HyperparameterSearchSpace AlphaSpace(string name = "Alpha")
    {
        var space = new HyperparameterSearchSpace();
        space.AddCategorical(name, Alphas);
        return space;
    }

    private static Task<AiModelResult<double, Matrix<double>, Vector<double>>> Run(
        Search search, HyperparameterSearchSpace space, SearchOptions? options = null,
        IFullModel<double, Matrix<double>, Vector<double>>? model = null, int trials = 10)
    {
        var (x, y) = Data();
        return new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model ?? new RidgeRegression<double>())
            .ConfigureHyperparameterOptimizer(search, space, trials, options)
            .BuildAsync(x, y);
    }

    private static HyperparameterOptimizationResult<double> ResultOf(
        AiModelResult<double, Matrix<double>, Vector<double>> result)
        => result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("The search left no result.");

    private static double Rmse(Vector<double> actual, Vector<double> predicted)
        => Math.Sqrt(Enumerable.Range(0, actual.Length).Average(i => Math.Pow(actual[i] - predicted[i], 2)));

    private static RidgeRegression<double> Ridge(double alpha, Matrix<double> x, Vector<double> y, Vector<double>? weights = null)
    {
        var model = new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = alpha });
        if (weights is null) model.Train(x, y);
        else model.Train(x, y, weights);
        return model;
    }

    private static void AssertSamePredictions(Vector<double> expected, Vector<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);
    }

    public static IEnumerable<object[]> DefaultConstructed()
    {
        yield return new object[] { "grid" };
        yield return new object[] { "random" };
        yield return new object[] { "bayesian" };
        yield return new object[] { "population" };
    }

    private static Search Create(string name) => name switch
    {
        "grid" => new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(),
        "random" => new RandomSearchOptimizer<double, Matrix<double>, Vector<double>>(),
        "bayesian" => new BayesianOptimizer<double, Matrix<double>, Vector<double>>(),
        "hyperband" => new HyperbandOptimizer<double, Matrix<double>, Vector<double>>(),
        "asha" => new ASHAOptimizer<double, Matrix<double>, Vector<double>>(),
        "population" => new PopulationBasedTrainingOptimizer<double, Matrix<double>, Vector<double>>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    /// <summary>Every search class maximizes by default, and the default score of a regression is an error.</summary>
    [Theory]
    [MemberData(nameof(DefaultConstructed))]
    public async Task ADefaultConstructedSearch_KeepsTheTrialWithTheLowestError(string name)
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("Alpha", 1e-3, 1e5, logScale: true);
        var result = ResultOf(await Run(Create(name), space, trials: 8));

        var scores = result.AllTrials.Where(t => t.Status == TrialStatus.Complete).Select(t => t.ObjectiveValue).ToList();
        Assert.True(scores.Count > 1);
        Assert.All(scores, score => Assert.True(score > 0, "A root mean squared error was reported negated."));
        Assert.True(scores.Max() > scores.Min(), "The trials did not differ.");
        Assert.Equal(scores.Min(), result.BestObjectiveValue);
        Assert.Equal(scores.Min(), result.BestTrial?.ObjectiveValue);
    }

    [Theory]
    [InlineData("hyperband")]
    [InlineData("asha")]
    public async Task ASearchThatSharesOutEpochs_RefusesAModelWithoutThem(string name)
    {
        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => Run(Create(name), AlphaSpace()));
        Assert.Contains("RidgeRegression", refused.Message);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task RidgeAlphaVaries_AndTheWinnerIsRefitted(bool maximize)
    {
        var (x, y) = Data();
        var split = DataSplitter.Split<double, Matrix<double>, Vector<double>>(x, y);
        var expected = Alphas.Cast<double>()
            .Select(a => (Alpha: a, Score: Rmse(split.yVal, Ridge(a, split.XTrain, split.yTrain).Predict(split.XVal))))
            .ToList();
        var best = expected.OrderBy(e => e.Score).First();

        var built = await Run(Grid(maximize), AlphaSpace());
        var result = ResultOf(built);

        for (int i = 0; i < expected.Count; i++) Assert.Equal(expected[i].Score, result.AllTrials[i].ObjectiveValue, 10);
        Assert.Equal(best.Alpha, result.BestParameters["Alpha"]);
        AssertSamePredictions(Ridge(best.Alpha, split.XTrain, split.yTrain).Predict(x), built.Predict(x));
        Assert.NotEqual(expected[expected.Count - 1].Alpha, best.Alpha);
    }

    [Fact]
    public async Task TheConfiguredModel_IsLeftUntrained()
    {
        var model = new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = 7.0 });

        await Run(Grid(), AlphaSpace(), model: model);

        Assert.Equal(7.0, ((RidgeRegressionOptions<double>)model.GetOptions()).Alpha);
        Assert.Equal(0, model.Coefficients.Length);
    }

    [Fact]
    public async Task SampleWeights_ReachTheTrialsAndTheWinner()
    {
        var (x, y) = Data();
        var weights = new Vector<double>(Enumerable.Range(0, Rows).Select(i => 1.0 + i % 7 * 3).ToArray());
        var split = DataSplitter.Split<double, Matrix<double>, Vector<double>>(x, y);
        var weightOf = Enumerable.Range(0, Rows).ToDictionary(i => x[i, 0], i => weights[i]);
        var trainWeights = new Vector<double>(
            Enumerable.Range(0, split.XTrain.Rows).Select(i => weightOf[split.XTrain[i, 0]]).ToArray());
        var expected = Alphas.Cast<double>()
            .Select(a => (Alpha: a, Model: Ridge(a, split.XTrain, split.yTrain, trainWeights)))
            .Select(e => (e.Model, Score: Rmse(split.yVal, e.Model.Predict(split.XVal)))).ToList();

        var built = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureHyperparameterOptimizer(Grid(), AlphaSpace())
            .BuildAsync(x, y, new TrainingRowData<double, Matrix<double>, Vector<double>> { SampleWeights = weights });

        var trials = ResultOf(built).AllTrials;
        for (int i = 0; i < expected.Count; i++) Assert.Equal(expected[i].Score, trials[i].ObjectiveValue, 10);
        AssertSamePredictions(expected.OrderBy(e => e.Score).First().Model.Predict(x), built.Predict(x));
    }

    [Fact]
    public async Task ClassLabels_AreScoredByAccuracy()
    {
        var (x, numeric) = Data();
        var y = new Vector<double>(numeric.Select(v => v > 0 ? 1.0 : 0.0).ToArray());
        var space = new HyperparameterSearchSpace();
        space.AddCategorical("n_neighbors", 1, 5, 41);
        var split = DataSplitter.Split<double, Matrix<double>, Vector<double>>(x, y);

        var built = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KNeighborsClassifier<double>())
            .ConfigureHyperparameterOptimizer(Grid(maximize: false), space)
            .BuildAsync(x, y);

        var result = ResultOf(built);
        int[] neighbors = { 1, 5, 41 };
        for (int k = 0; k < neighbors.Length; k++)
        {
            var own = new KNeighborsClassifier<double>(new KNeighborsOptions<double> { NNeighbors = neighbors[k] });
            own.Train(split.XTrain, split.yTrain);
            var predicted = own.Predict(split.XVal);
            double accuracy = Enumerable.Range(0, predicted.Length).Average(i => predicted[i] == split.yVal[i] ? 1.0 : 0.0);
            Assert.Equal(accuracy, result.AllTrials[k].ObjectiveValue, 10);
        }

        Assert.Equal(result.AllTrials.Max(t => t.ObjectiveValue), result.BestObjectiveValue);
    }

    [Theory]
    [InlineData("alhpa")]
    [InlineData("model.LearningRate")]
    [InlineData("optimizer.InitialLearningRate")]
    public async Task ANameThatMatchesNothing_ThrowsBeforeAnyTrial_AndListsTheOptions(string name)
    {
        int scored = 0;
        var options = new SearchOptions { Scorer = (_, _) => scored++ };

        var error = await Assert.ThrowsAsync<ArgumentException>(() => Run(Grid(), AlphaSpace(name), options));

        Assert.Contains($"'{name}'", error.Message);
        Assert.Contains("model.Alpha", error.Message);
        Assert.Equal(0, scored);
    }

    [Fact]
    public void ANameOnBoth_NeedsAPrefix()
    {
        var ridge = new RidgeRegressionOptions<double>();
        var adam = new TabularAdam();
        var space = new HyperparameterSearchSpace();
        space.AddInteger("seed", 1, 3);

        var error = Assert.Throws<ArgumentException>(() => new HyperparameterAssignment(space, ridge, adam));
        Assert.Contains("model.Seed", error.Message);
        Assert.Contains("optimizer.Seed", error.Message);

        var prefixed = new HyperparameterSearchSpace();
        prefixed.AddInteger("optimizer.seed", 1, 3);
        prefixed.AddInteger("Model.Seed", 1, 3);
        var assignment = new HyperparameterAssignment(prefixed, ridge, adam);
        var values = new Dictionary<string, object> { ["optimizer.seed"] = 2, ["Model.Seed"] = 3 };
        assignment.ApplyToOptimizer(adam, values);
        assignment.ApplyToModel(ridge, values);

        Assert.Equal(2, adam.Seed);
        Assert.Equal(3, ridge.Seed);
    }

    [Fact]
    public void ValuesThatDoNotConvert_AreRejectedUpFront()
    {
        void Rejects(Action<HyperparameterSearchSpace> add, string expected)
        {
            var space = new HyperparameterSearchSpace();
            add(space);
            var error = Assert.Throws<ArgumentException>(
                () => new HyperparameterAssignment(space, new RidgeRegressionOptions<double>(), new TabularAdam()));
            Assert.Contains(expected, error.Message);
        }

        Rejects(s => s.AddCategorical("Alpha", 1.0, "large"), "'Alpha'");
        Rejects(s => s.AddCategorical("BatchSize", 8, 16.5), "'BatchSize'");
        Rejects(s => s.AddContinuous("BatchSize", 8, 64), nameof(HyperparameterSearchSpace.AddInteger));
        Rejects(s => s.AddCategorical("DecompositionType", "Colesky"), nameof(MatrixDecompositionType.Cholesky));
        Rejects(s => { s.AddContinuous("lr", 0.1, 0.2); s.AddContinuous("LearningRate", 0.1, 0.2); }, "Remove one");
    }

    /// <summary>A schedule keeps the rate it was built with, and the optimizer takes its rate from the schedule.</summary>
    [Fact]
    public void ALearningRate_AlsoReachesTheSchedule()
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("lr", 0.001, 0.1);
        var values = new Dictionary<string, object> { ["lr"] = 0.05 };
        var schedule = new StepLRScheduler(0.01, stepSize: 2, gamma: 0.5);
        var options = new TabularAdam { InitialLearningRate = 0.01, LearningRateScheduler = schedule };

        new HyperparameterAssignment(space, null, options).ApplyToOptimizer(options, values);

        Assert.Equal(0.05, options.InitialLearningRate);
        Assert.Equal(0.05, options.LearningRateScheduler?.CurrentLearningRate);
        Assert.Equal(0.025, options.LearningRateScheduler?.GetLearningRateAtStep(2));
        Assert.Equal(0.01, schedule.BaseLearningRate);

        var ownRates = new TabularAdam { LearningRateScheduler = new OneCycleLRScheduler(0.1, totalSteps: 100) };
        Assert.Throws<NotSupportedException>(
            () => new HyperparameterAssignment(space, null, ownRates).ApplyToOptimizer(ownRates, values));
    }

    [Fact]
    public async Task ACustomScore_RanksInItsOwnDirection()
    {
        double MeanAbsoluteError(Vector<double> actual, Vector<double> predicted)
            => Enumerable.Range(0, actual.Length).Average(i => Math.Abs(actual[i] - predicted[i]));

        var lowest = ResultOf(await Run(Grid(), AlphaSpace(),
            new SearchOptions { Scorer = MeanAbsoluteError, ScorerGreaterIsBetter = false }));
        var highest = ResultOf(await Run(Grid(), AlphaSpace(), new SearchOptions { Scorer = MeanAbsoluteError }));

        Assert.Equal(lowest.AllTrials.Min(t => t.ObjectiveValue), lowest.BestObjectiveValue);
        Assert.Equal(lowest.AllTrials.Max(t => t.ObjectiveValue), highest.BestObjectiveValue);
        Assert.NotEqual(lowest.BestObjectiveValue, highest.BestObjectiveValue);
    }

    [Fact]
    public async Task AMetric_CanBeChosen()
    {
        var result = ResultOf(await Run(Grid(), AlphaSpace(), new SearchOptions { Metric = MetricType.R2 }));
        Assert.Equal(result.AllTrials.Max(t => t.ObjectiveValue), result.BestObjectiveValue);

        var error = ResultOf(await Run(Grid(), AlphaSpace(), new SearchOptions { Metric = MetricType.MaxError }));
        Assert.Equal(error.AllTrials.Min(t => t.ObjectiveValue), error.BestObjectiveValue);

        await Assert.ThrowsAsync<NotSupportedException>(
            () => Run(Grid(), AlphaSpace(), new SearchOptions { Metric = MetricType.MeanBiasError }));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Run(Grid(), AlphaSpace(), new SearchOptions { Metric = MetricType.MAE, Scorer = (_, _) => 1.0 }));
    }

    [Fact]
    public async Task ACrossValidator_ScoresEveryTrialOnItsFolds()
    {
        var foldScores = new List<double>();
        double Scorer(Vector<double> actual, Vector<double> predicted)
        {
            double score = Rmse(actual, predicted);
            foldScores.Add(score);
            return score;
        }

        var result = ResultOf(await Run(Grid(), AlphaSpace(), new SearchOptions
        {
            Scorer = Scorer,
            ScorerGreaterIsBetter = false,
            CrossValidator = new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
                new CrossValidationOptions { NumberOfFolds = 4, ShuffleData = false }),
        }));

        Assert.Equal(4 * Alphas.Length, foldScores.Count);
        for (int trial = 0; trial < Alphas.Length; trial++)
        {
            Assert.Equal(foldScores.Skip(4 * trial).Take(4).Average(), result.AllTrials[trial].ObjectiveValue, 10);
        }

        Assert.Equal(result.AllTrials.Min(t => t.ObjectiveValue), result.BestObjectiveValue);
    }

    [Fact]
    public async Task FailedTrials_AreRecorded_OrStopTheSearch()
    {
        int calls = 0;
        double FailsFirst(Vector<double> actual, Vector<double> predicted)
            => calls++ == 0 ? throw new InvalidOperationException("first one") : Rmse(actual, predicted);

        var result = ResultOf(await Run(Grid(), AlphaSpace(),
            new SearchOptions { Scorer = FailsFirst, ScorerGreaterIsBetter = false }));
        Assert.Equal(1, result.FailedTrials);
        Assert.Equal(Alphas.Length - 1, result.CompletedTrials);

        calls = 0;
        var stopped = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(Grid(), AlphaSpace(),
            new SearchOptions { Scorer = FailsFirst, ThrowOnTrialFailure = true }));
        Assert.Equal("first one", stopped.Message);
        Assert.Equal(1, calls);

        var none = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(Grid(), AlphaSpace(),
            new SearchOptions { Scorer = (_, _) => double.NaN }));
        Assert.Contains("NaN", none.Message);
    }

    /// <summary>Two trials with the same settings must score the same: the second must not continue from the first.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task EveryTrialOfANetwork_StartsFromTheConfiguredWeights(bool configureOptimizer)
    {
        AiDotNet.Optimizers.AdamOptimizer<float, Tensor<float>, Tensor<float>> Adam() => new(null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.02, MaxIterations = 5, BatchSize = 7, Seed = 11,
                UseAdaptiveLearningRate = false, UseEarlyStopping = false,
            });
        var network = new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1,
                layers: new List<ILayer<float>>
                {
                    new InputLayer<float>(4),
                    new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
                    new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
                }),
            optimizer: Adam(), lossFunction: new MeanSquaredErrorLoss<float>());
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var weights = network.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(random.NextDouble() * 0.6 - 0.3);
        network.SetParameters(weights);
        var (matrix, targets) = Data();
        var x = new Tensor<float>(new[] { Rows, 4 });
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = (float)matrix[i, j];
            y[i, 0] = (float)targets[i];
        }

        var space = new HyperparameterSearchSpace();
        space.AddCategorical("optimizer.InitialLearningRate", 0.02, 0.02, 0.0001);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>().ConfigureModel(network);
        if (configureOptimizer) builder.ConfigureOptimizer(Adam());
        var built = await builder
            .ConfigureHyperparameterOptimizer(new GridSearchOptimizer<float, Tensor<float>, Tensor<float>>(), space)
            .BuildAsync(x, y);

        var trials = built.HyperparameterOptimizationResult?.AllTrials
            ?? throw new InvalidOperationException("The search left no result.");
        Assert.Equal(trials[0].ObjectiveValue, trials[1].ObjectiveValue);
        Assert.True(trials[2].ObjectiveValue > trials[0].ObjectiveValue, "The learning rate did not reach the trial.");
        Assert.Equal(0.02, built.HyperparameterOptimizationResult?.BestParameters["optimizer.InitialLearningRate"]);
        Assert.Equal(weights.ToArray(), network.GetParameters().ToArray());
    }

    [Fact]
    public async Task TrainingTheTrialsCannotFollow_IsRefused()
    {
        var (x, y) = Data();
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureHyperparameterOptimizer(Grid(), AlphaSpace())
            .ConfigureFederatedLearning(new FederatedLearningOptions());

        var error = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync(x, y));

        Assert.Contains("ConfigureFederatedLearning", error.Message);
    }
}
