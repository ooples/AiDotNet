using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NER.SpanBased;
using AiDotNet.NER.TransformerBased;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using InputData = AiDotNet.Models.Inputs.OptimizationInputData<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// The best epoch of a network, early stopping and hyperparameter trials follow the validation loss it trains on, unless
/// the user chose a fitness calculator. They used to follow R-squared, for classifiers too: that is 0 for every epoch
/// when the targets are class indices, and lower for confident correct class scores than for untrained ones.
/// </summary>
public sealed class BestEpochScoreTests
{
    private const int Classes = 3;
    private const int Rows = 30;

    [Fact]
    public void HeldOutRmse_PoolsSquaredErrorsAcrossUnevenChunks()
    {
        var loss = new RootMeanSquaredErrorLoss<float>();
        using var network = Linear(1, NeuralNetworkTaskType.Regression, loss);
        var x = new Tensor<float>(new[] { 257, Classes });
        var y = new Tensor<float>(new[] { 257, 1 });
        network.Predict(x);
        network.SetParameters(new Vector<float>(new float[Classes + 1]));
        y[256, 0] = 10;
        var optimizer = Optimizer();
        float whole = network.EvaluateHeldOutLoss(x, y, loss);
        Assert.InRange(whole, 0.62f, 0.63f);
        foreach (int chunk in new[] { 256, 128, 13 })
            Assert.Equal(whole, optimizer.MeanHeldOutLoss(network, loss, x, y, 257, chunk), 5);
    }

    [Fact]
    public void HeldOutCrossEntropy_WeightsSupervisedTargetsOnly()
    {
        var loss = new CrossEntropyWithLogitsLoss<float>();
        using var network = Classifier();
        var (x, y) = Labelled(indices: true);
        network.Predict(x);
        SetScale(network, 2);
        for (int i = 1; i < Rows - 5; i++) y[i] = -1;
        y[0] = 1;
        var optimizer = Optimizer();
        float whole = network.EvaluateHeldOutLoss(x, y, loss);
        foreach (int chunk in new[] { 5, 7, 16 })
            Assert.Equal(whole, optimizer.MeanHeldOutLoss(network, loss, x, y, Rows, chunk), 5);
    }

    private sealed class RetainingLoss : MeanSquaredErrorLoss<float>
    {
        public bool ObservedDetachedCall { get; private set; }

        public override Tensor<float> ComputeTapeLoss(Tensor<float> predicted, Tensor<float> target)
        {
            ObservedDetachedCall = AiDotNet.Tensors.Engines.TensorScope.Current is null;
            return base.ComputeTapeLoss(predicted, target);
        }
    }

    [Fact]
    public void RetainingLoss_IsolatedFromAnOuterTensorScope()
    {
        var loss = new RetainingLoss();
        using var network = Linear(1, NeuralNetworkTaskType.Regression, loss);
        var (x, _) = Labelled(indices: true);
        var y = new Tensor<float>(new[] { Rows, 1 });
        using var scope = AiDotNet.Tensors.Engines.TensorScope.Begin();
        _ = network.EvaluateHeldOutLoss(x, y, loss);
        Assert.True(loss.ObservedDetachedCall);
        Assert.Same(scope, AiDotNet.Tensors.Engines.TensorScope.Current);
    }

    private sealed class ObservedAdam(AdamOptions options) : Adam(null, options)
    {
        public void Observe(float metric) => OnFitnessObserved(metric);
        public float Rate => CurrentLearningRate;
        public bool Converged(double tolerance) => FitnessChangeBelow(0, 0, tolerance);
    }

    [AiDotNet.Attributes.TensorLayout(TensorAxis.Batch, TensorAxis.Features,
        Direction = AiDotNet.Attributes.TensorLayoutDirection.Input, BatchOptional = true)]
    private sealed class DeclaredRows { }

    [Fact]
    public void HeldOutLoss_RequiresAnExplicitBatchAxis()
    {
        Assert.True(Adam.DeclaresLeadingBatch(typeof(DeclaredRows), 2));
        Assert.False(Adam.DeclaresLeadingBatch(typeof(DeclaredRows), 1));
        Assert.False(Adam.DeclaresLeadingBatch(typeof(object), 2));
        using var tagger = Tagger("SpERT");
        Assert.False(Adam.DeclaresLeadingBatch(tagger.GetType(), 2));
    }

    [Fact]
    public void ScoreOverride_ResetsHistoryWhenTwoDifferentMetricsBothMinimize()
    {
        var optimizer = new ObservedAdam(new AdamOptions { UseAdaptiveLearningRate = true });
        var scheduler = Assert.IsType<AiDotNet.LearningRateSchedulers.AdaptiveFitnessScheduler>(optimizer.LearningRateScheduler);
        var first = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>();
        var restoreFirst = optimizer.UseFitnessCalculator(first);
        optimizer.Observe(1);
        double before = optimizer.GetCurrentLearningRate();
        var restoreSecond = optimizer.UseFitnessCalculator(
            new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>());
        optimizer.Observe(5);
        double advanced = optimizer.GetCurrentLearningRate();
        Assert.True(advanced < before);
        restoreSecond();
        Assert.Equal(advanced, optimizer.GetCurrentLearningRate());
        var restoreSame = optimizer.UseFitnessCalculator(first);
        optimizer.Observe(2);
        Assert.True(optimizer.GetCurrentLearningRate() > advanced);
        restoreSame();
        restoreFirst();
        Assert.Equal(3, scheduler.CurrentStep);
    }

    [Fact]
    public void ScoreOverride_PreservesTheAdvancedRateAndStep()
    {
        var optimizer = new ObservedAdam(new AdamOptions { UseAdaptiveLearningRate = true });
        var scheduler = Assert.IsType<AiDotNet.LearningRateSchedulers.AdaptiveFitnessScheduler>(optimizer.LearningRateScheduler);
        optimizer.Observe(1);
        var restore = optimizer.UseFitnessCalculator(new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>());
        optimizer.Observe(5);
        optimizer.Observe(4);
        double rate = optimizer.GetCurrentLearningRate();
        restore();

        Assert.Same(scheduler, optimizer.LearningRateScheduler);
        Assert.Equal(3, scheduler.CurrentStep);
        Assert.Equal(rate, scheduler.CurrentLearningRate);
        Assert.Equal((float)rate, optimizer.Rate);
        optimizer.Observe(2);
        Assert.Equal(4, scheduler.CurrentStep);
        Assert.True(optimizer.GetCurrentLearningRate() < rate);
    }

    [Fact]
    public void UnchangedZeroLoss_RequiresAPositiveTolerance()
    {
        var optimizer = new ObservedAdam(new AdamOptions());
        using var network = Classifier();
        var (x, y) = Labelled(indices: true);
        Score(network, optimizer, Splits(x, y), 1f);
        Assert.True(optimizer.Converged(1e-5));
        Assert.False(optimizer.Converged(0));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AntDeposits_RewardTheBetterSignedScore(bool higher)
    {
        var options = new AntColonyOptimizationOptions<float, Tensor<float>, Tensor<float>>();
        if (!higher) options.FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>();
        var ants = new AiDotNet.Optimizers.AntColonyOptimizer<float, Tensor<float>, Tensor<float>>(null, options);
        var scores = new[] { -2f, -1f, 1f };
        var amounts = ants.DepositAmounts(scores);
        Assert.All(amounts, a => Assert.InRange(a, 0.01f, 1f));
        Assert.Equal(higher, amounts[2] > amounts[1]);
        Assert.Equal(higher, amounts[1] > amounts[0]);
        var mixed = ants.DepositAmounts(new[] { -2f, -1f, 1f, float.NaN, float.PositiveInfinity, float.NegativeInfinity });
        Assert.Equal(amounts, mixed.Take(3));
        Assert.All(mixed.Skip(3), a => Assert.Equal(0f, a));
        var tied = ants.DepositAmounts(new[] { -2f, -2f, 1f });
        Assert.Equal(tied[0], tied[1]);
    }

    [Fact]
    public void GeneticSearch_ScoresTheTestingSplitWhenRequested()
    {
        var calculator = new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>(DataSetType.Testing);
        var algorithm = new AiDotNet.Genetics.StandardGeneticAlgorithm<double, Matrix<double>, Vector<double>>(
            () => new AiDotNet.Regression.SimpleRegression<double>(), calculator);
        var parameters = algorithm.GetGeneticParameters();
        parameters.PopulationSize = 4;
        algorithm.ConfigureGeneticParameters(parameters);
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        var test = new Vector<double>(Rows);
        for (int row = 0; row < Rows; row++)
        {
            x[row, 0] = row;
            x[row, 1] = row % 2;
            y[row] = row * 0.5;
            test[row] = 1000 + row;
        }
        algorithm.Evolve(0, new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = test,
        });
        var best = algorithm.GetBestIndividual();
        var prediction = algorithm.IndividualToModel(best).Predict(x);
        double mse = Enumerable.Range(0, Rows).Average(i => Math.Pow(test[i] - prediction[i], 2));
        Assert.InRange(Math.Abs(best.GetFitness() - mse), 0.0, 1e-6);
    }

    [Fact]
    public void GeneticSearch_UsesTheExplicitScoreDirectionForTrials()
    {
        var options = new GeneticAlgorithmOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            FitnessCalculator = new RSquaredFitnessCalculator<float, Tensor<float>, Tensor<float>>()
        };
        var calculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>();
        var search = new AiDotNet.Optimizers.GeneticAlgorithmOptimizer<float, Tensor<float>, Tensor<float>>(
            null, options, fitnessCalculator: calculator);
        var result = new AiDotNet.Models.Results.OptimizationResult<float, Tensor<float>, Tensor<float>> { BestFitnessScore = 0.1f };
        Assert.True(search.TryGetRunError(result, out float error));
        Assert.Equal(0.1f, error);
    }


    /// <summary>One linear layer that gives a score per class.</summary>
    private static NeuralNetwork<float> Linear(int outputs, NeuralNetworkTaskType task, ILossFunction<float> loss, Adam? own = null)
        => new(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, task, inputSize: Classes, outputSize: outputs,
                layers: new List<ILayer<float>> { new DenseLayer<float>(outputs, activationFunction: new IdentityActivation<float>()) }),
            optimizer: own, lossFunction: loss);

    private static NeuralNetwork<float> Classifier(Adam? own = null)
        => Linear(Classes, NeuralNetworkTaskType.MultiClassClassification, new CrossEntropyWithLogitsLoss<float>(), own);

    /// <summary>Row r has a one in column r % 3, plus a little noise, and belongs to that class.</summary>
    private static (Tensor<float> X, Tensor<float> Y) Labelled(bool indices, double noise = 0.0)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3);
        var x = new Tensor<float>(new[] { Rows, Classes });
        var y = indices ? new Tensor<float>(new[] { Rows }) : new Tensor<float>(new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++)
        {
            for (int c = 0; c < Classes; c++) x[r, c] = (float)(noise * (random.NextDouble() - 0.5));
            x[r, r % Classes] += 1f;
            if (indices) y[r] = r % Classes;
            else y[r, r % Classes] = 1f;
        }

        return (x, y);
    }

    private static InputData Splits(Tensor<float> x, Tensor<float> y) => new()
    {
        XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
    };

    /// <summary>Makes the class scores of <see cref="Labelled"/> <paramref name="scale"/> for the right class, else 0.</summary>
    private static void SetScale(NeuralNetwork<float> network, float scale)
    {
        var parameters = new float[Classes * Classes + Classes];
        for (int c = 0; c < Classes; c++) parameters[c * Classes + c] = scale;
        network.SetParameters(new Vector<float>(parameters));
    }

    /// <summary>Scores one epoch per scale and returns the best one, and after how many the rule stops (0: never).</summary>
    private static (int Best, int Stopped) Score(NeuralNetwork<float> network, Adam optimizer, InputData data, params float[] scales)
    {
        network.Predict(data.XTrain);
        int best = -1, stopped = 0;
        for (int epoch = 0; epoch < scales.Length && stopped == 0; epoch++)
        {
            SetScale(network, scales[epoch]);
            int current = epoch;
            if (optimizer.RecordEpochAndCheckEarlyStopping(epoch, network, data, () => best = current)) stopped = epoch + 1;
        }

        return (best, stopped);
    }

    private static Adam Optimizer(IFitnessCalculator<float, Tensor<float>, Tensor<float>>? calculator = null, int patience = 10)
    {
        var options = new AdamOptions { UseEarlyStopping = true, EarlyStoppingPatience = patience, UseAdaptiveLearningRate = false };
        if (calculator is not null) options.FitnessCalculator = calculator;
        return new Adam(null, options);
    }

    /// <summary>Untrained, then confident and right, then confident and wrong.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Classifier_TheEpochWithTheLowestLossIsBest(bool indices)
    {
        var (x, y) = Labelled(indices);
        Assert.Equal(1, Score(Classifier(), Optimizer(), Splits(x, y), 0.01f, 8f, -8f).Best);
    }

    /// <summary>With R-squared nothing improved after the first epoch, so a patience of 2 ended the run at the third.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Classifier_EarlyStoppingWaitsWhileTheLossFalls(bool indices)
    {
        var (x, y) = Labelled(indices);
        Assert.Equal((4, 0), Score(Classifier(), Optimizer(patience: 2), Splits(x, y), 0.01f, 2f, 4f, 6f, 8f));
        Assert.Equal((1, 4), Score(Classifier(), Optimizer(patience: 2), Splits(x, y), 0.01f, 8f, 4f, 2f, 1f));
    }

    [Fact]
    public void AChosenCalculatorWins_WithItsOwnDirection()
    {
        var (x, y) = Labelled(indices: false);
        // Chosen R-squared prefers the scores nearest to the one-hot targets, although the loss of the last is lower.
        Assert.Equal(1, Score(Classifier(), Optimizer(new RSquaredFitnessCalculator<float, Tensor<float>, Tensor<float>>()),
            Splits(x, y), 0.01f, 1f, 8f).Best);
        // Mean squared error is better when lower.
        Assert.Equal(1, Score(Classifier(), Optimizer(new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>()),
            Splits(x, y), 0.01f, 1f, 8f).Best);
    }

    [Fact]
    public void CopiedOptions_KeepWhetherACalculatorWasChosen()
    {
        Assert.IsType<DefaultFitnessCalculator<float, Tensor<float>, Tensor<float>>>(new AdamOptions(new AdamOptions()).FitnessCalculator);
        var chosen = new RSquaredFitnessCalculator<float, Tensor<float>, Tensor<float>>();
        Assert.Same(chosen, new AdamOptions(new AdamOptions { FitnessCalculator = chosen }).FitnessCalculator);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TrainingLossTrials_ScoreTheReturnedModelOnTheRequestedSplit(bool useTesting)
    {
        await Task.Yield();
        var (x, _) = Labelled(indices: true, noise: 0.25);
        var data = Splits(x, new Tensor<float>(new[] { Rows, 1 }));
        var validation = new Tensor<float>(new[] { Rows, 1 });
        var test = new Tensor<float>(new[] { Rows, 1 });
        for (int row = 0; row < Rows; row++)
        {
            validation[row, 0] = 5 + x[row, 0];
            test[row, 0] = 9 + x[row, 1];
        }
        data.YValidation = validation;
        data.YTest = test;
        using var network = Linear(1, NeuralNetworkTaskType.Regression, new MeanSquaredErrorLoss<float>());
        var options = new AdamOptions { UseTrainingLossAsFitness = true, MaxIterations = 2, BatchSize = 10 };
        if (useTesting)
            options.FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(DataSetType.Testing);
        var optimizer = new Adam(network, options);
        var result = optimizer.Optimize(data);
        var returned = result.BestSolution ?? throw new InvalidOperationException("No model was returned.");
        var prediction = returned.Predict(x).ToArray();
        double expected = prediction.Zip((useTesting ? test : validation).ToArray(), (p, y) => (double)(p - y) * (p - y)).Average();

        Assert.False(optimizer.TryGetRunError(result, out _));
        bool wasTraining = network.IsTrainingMode;
        Assert.True(optimizer.TryGetRunError(result, out float error, data));
        Assert.Equal(expected, error, 4);
        Assert.Equal(wasTraining, network.IsTrainingMode);
    }

    /// <summary>A regression is scored by its mean squared error; the sign says that higher scores are better.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Regression_IsScoredByItsLossOnTheValidationData_OrTheTrainingDataWithoutAny(bool validates)
    {
        await Task.Yield();
        var (x, _) = Labelled(indices: true, noise: 0.5);
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++) y[r, 0] = 0.5f * x[r, 0] - 0.3f * x[r, 1] + 0.1f;
        var (heldOutX, _) = Labelled(indices: true, noise: 1.5);
        var heldOutY = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++) heldOutY[r, 0] = 0.4f * heldOutX[r, 0];

        var network = Linear(1, NeuralNetworkTaskType.Regression, new MeanSquaredErrorLoss<float>());
        var optimizer = new Adam(network, new AdamOptions { InitialLearningRate = 0.02, MaxIterations = 5, BatchSize = 10 });
        var data = Splits(x, y);
        data.XValidation = validates ? heldOutX : new Tensor<float>(new[] { 0, Classes });
        data.YValidation = validates ? heldOutY : new Tensor<float>(new[] { 0, 1 });
        var reported = new List<float>();
        optimizer.SetEpochProgressCallback((_, loss) => { reported.Add(loss); return true; });

        var result = optimizer.Optimize(data);

        var best = result.BestSolution ?? throw new InvalidOperationException("No model was returned.");
        float[] predicted = best.Predict(validates ? heldOutX : x).ToArray();
        float[] expected = (validates ? heldOutY : y).ToArray();
        double loss = predicted.Zip(expected, (p, e) => (double)(p - e) * (p - e)).Average();
        Assert.Equal(-loss, result.BestFitnessScore, 4);
        Assert.NotEmpty(reported);
        Assert.All(reported, value => Assert.True(value >= 0f, $"A loss was reported as {value}."));
        Assert.True(optimizer.TryGetRunError(result, out float error));
        Assert.Equal(loss, error, 4);
    }

    /// <summary>The data are separable, so the validation loss falls in every epoch and the last one is the best.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public async Task ABuiltClassifier_LearnsUntilItsLastEpoch(bool indices, bool configuresOptimizer)
    {
        const int epochs = 12;
        var optimizer = new Adam(null, new AdamOptions
        {
            InitialLearningRate = 0.05, MaxIterations = epochs, BatchSize = 7, UseAdaptiveLearningRate = false,
            UseEarlyStopping = true, EarlyStoppingPatience = 2,
        });
        var (x, y) = Labelled(indices, noise: 0.1);
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new Builder()
            .ConfigureModel(configuresOptimizer ? Classifier() : Classifier(optimizer));
        if (configuresOptimizer) builder = builder.ConfigureOptimizer(optimizer);

        var result = await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.Equal(epochs, result.ReturnedEpoch);
        var scores = result.Predict(x);
        for (int r = 0; r < Rows; r++)
        {
            int highest = Enumerable.Range(0, Classes).OrderByDescending(c => scores[r, c]).First();
            Assert.Equal(r % Classes, highest);
        }
    }

    /// <summary>
    /// R-squared is 0 for class indices in every epoch, which counted as converged after two epochs even with early
    /// stopping off. The tolerance ends a run only with early stopping on, and the run then says so.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ARunWithoutEarlyStopping_TakesAllItsEpochs_UnlessTheToleranceEndsIt(bool converges)
    {
        await Task.Yield();
        var (x, y) = Labelled(indices: true, noise: 0.5);
        var network = Classifier();
        var options = new AdamOptions { InitialLearningRate = 0.02, MaxIterations = 15, BatchSize = 10, UseEarlyStopping = converges };
        if (converges) options.Tolerance = 1e6;
        var optimizer = new Adam(network, options);
        int epochs = 0;
        optimizer.SetEpochProgressCallback((_, _) => { epochs++; return true; });

        optimizer.Optimize(Splits(x, y));

        Assert.Equal(converges ? 2 : 15, epochs);
        Assert.Equal(converges ? (int?)2 : null, optimizer.ToleranceStopEpoch);
    }

    /// <summary>
    /// The case in which default options stopped a build after ten epochs at 0.41 accuracy, where training the network
    /// directly reached 0.95: R-squared fell while the classifier learned.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("Adam", false)]
    [InlineData("Adam", true)]
    [InlineData("SGD", false)]
    [InlineData("SGD", true)]
    public async Task ABuildWithDefaultScoring_LearnsAsFarAsTrainingDirectly(string optimizer, bool indices)
    {
        const int rows = 150;
        var x = new Tensor<double>(new[] { rows, 3 });
        var y = indices ? new Tensor<double>(new[] { rows }) : new Tensor<double>(new[] { rows, 3 });
        for (int i = 0; i < rows; i++)
        {
            int label = i % 3;
            double[] shifts = { 1.5 * label, -1.0 * label, 0.2 * label };
            for (int j = 0; j < 3; j++) x[i, j] = Math.Sin(1.7 * i + 2.1 * j) + shifts[j];
            if (indices) y[i] = label;
            else y[i, label] = 1.0;
        }

        var network = new FeedForwardNeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputSize: 3, outputSize: 3, layers: new List<ILayer<double>>
                {
                    new DenseLayer<double>(16, activationFunction: new TanhActivation<double>()),
                    new DenseLayer<double>(3, activationFunction: new IdentityActivation<double>()),
                }) { RandomSeed = 11 },
            lossFunction: new CrossEntropyWithLogitsLoss<double>());
        IOptimizer<double, Tensor<double>, Tensor<double>> configured = optimizer == "Adam"
            ? new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 60, BatchSize = 32 })
            : new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.3, MaxIterations = 60, BatchSize = 32 });

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network).ConfigureOptimizer(configured)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        var scores = result.Predict(x);
        double accuracy = Enumerable.Range(0, rows)
            .Count(i => Enumerable.Range(0, 3).OrderByDescending(c => scores[i, c]).First() == i % 3) / (double)rows;
        Assert.True(accuracy >= 0.95, $"{optimizer} reached an accuracy of {accuracy:F3}.");
    }

    private static NeuralNetworkBase<double> Tagger(string name, int tokens = 6)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 8, outputSize: 4);
        return name switch
        {
            "BiLSTMCRF" => new BiLSTMCRF<double>(architecture, new BiLSTMCRFOptions
            {
                EmbeddingDimension = 8, HiddenDimension = 8, NumLSTMLayers = 1, NumLabels = 4, MaxSequenceLength = tokens,
                LabelNames = new[] { "O", "B-PER", "I-PER", "B-LOC" }, DropoutRate = 0.0, UseCRF = true,
            }),
            "BERT" => new BERTNER<double>(architecture, new TransformerNEROptions
            {
                LabelNames = new[] { "O", "B-PER", "I-PER", "B-LOC" },
                HiddenDimension = 8, NumAttentionHeads = 2, NumTransformerLayers = 1, IntermediateDimension = 16,
                NumLabels = 4, MaxSequenceLength = tokens, DropoutRate = 0.0,
            }),
            _ => new SpERTNER<double>(architecture, new SpanBasedNEROptions
            {
                LabelNames = new[] { "O", "B-PER", "I-PER", "B-LOC" },
                HiddenDimension = 8, NumAttentionHeads = 2, NumTransformerLayers = 1, IntermediateDimension = 16, NumLabels = 4,
                MaxSequenceLength = tokens, MaxSpanLength = 3, SpanEmbeddingDimension = 8, DropoutRate = 0.0,
            }),
        };
    }

    /// <summary>
    /// A tagger predicts label ids, on which its loss is not defined. Its score is the loss a training step reports for
    /// the same weights, and scoring changes neither the mode nor the predictions.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("BiLSTMCRF")]
    [InlineData("BERT")]
    [InlineData("SpERT")]
    public async Task ATagger_IsScoredByTheLossOfItsTrainingStep(string name)
    {
        await Task.Yield();
        using var network = Tagger(name);
        var x = new Tensor<double>(new[] { 6, 8 });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, Math.Sin(i + 1));
        var y = new Tensor<double>(new[] { 6 });
        for (int i = 0; i < 6; i++) y[i] = i % 4;
        var before = network.Predict(x).ToArray();
        network.SetTrainingMode(true);

        double heldOut = network.EvaluateHeldOutLoss(x, y, network.DefaultLossFunction);
        double streamed = AiModelBuilder<double, Tensor<double>, Tensor<double>>.SampleLoss(network, network.DefaultLossFunction, x, y);

        Assert.True(network.IsTrainingMode);
        network.SetTrainingMode(false);
        Assert.Equal(before, network.Predict(x).ToArray());
        network.Train(x, y);
        Assert.Equal(network.GetLastLoss(), heldOut, 6);
        Assert.Equal(heldOut, streamed, 12);
        Assert.NotEqual(0.0, heldOut);
    }

    private static (Tensor<double> X, Tensor<double> Y) Sentence(int tokens)
    {
        var x = new Tensor<double>(new[] { tokens, 8 });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, Math.Sin(i + 1));
        var y = new Tensor<double>(new[] { tokens });
        for (int i = 0; i < tokens; i++) y[i] = i % 4;
        return (x, y);
    }

    private sealed class BatchingAdam<T>(int batchSize) : AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(
        null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            BatchSize = batchSize, MaxIterations = 2, InitialLearningRate = 0.01, UseAdaptiveLearningRate = false,
        })
    {
        public (Tensor<T> X, Tensor<T> Y)[] Batches(NeuralNetworkBase<T> model, Tensor<T> x, Tensor<T> y)
        {
            SetModel(model);
            return CreateBatcher(new OptimizationInputData<T, Tensor<T>, Tensor<T>> { XTrain = x, YTrain = y }, batchSize)
                .GetBatches().Select(batch => (batch.XBatch, batch.YBatch)).ToArray();
        }
    }

    /// <summary>A sentence longer than a scoring chunk or a training batch is still one sentence, with its tokens in order.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("BiLSTMCRF")]
    [InlineData("BERT")]
    [InlineData("SpERT")]
    public async Task OneLongSentence_IsNeitherScoredNorTrainedInPieces(string name)
    {
        await Task.Yield();
        const int tokens = 300;
        using var network = Tagger(name, tokens);
        var (x, y) = Sentence(tokens);
        var optimizer = new BatchingAdam<double>(batchSize: 32);

        double whole = network.EvaluateHeldOutLoss(x, y, network.DefaultLossFunction);
        Assert.Equal(whole, optimizer.MeanHeldOutLoss(network, network.DefaultLossFunction, x, y), 12);
        Assert.Equal(network.Predict(x).ToArray(), network.PredictInBatches(x, 32).ToArray());

        var (batchX, batchY) = Assert.Single(optimizer.Batches(network, x, y));
        Assert.Equal(new[] { 1, tokens, 8 }, batchX.Shape.ToArray());
        Assert.Equal(new[] { 1, tokens }, batchY.Shape.ToArray());
        Assert.Equal(x.ToArray(), batchX.ToArray());
        Assert.Equal(y.ToArray(), batchY.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task OneSentence_TrainsThroughTheOptimizer()
    {
        await Task.Yield();
        using var network = Tagger("BiLSTMCRF", 40);
        var (x, y) = Sentence(40);
        double before = network.EvaluateHeldOutLoss(x, y, network.DefaultLossFunction);
        var optimizer = new BatchingAdam<double>(batchSize: 8);
        optimizer.SetModel(network);
        optimizer.Optimize(new OptimizationInputData<double, Tensor<double>, Tensor<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        Assert.True(network.EvaluateHeldOutLoss(x, y, network.DefaultLossFunction) < before);
    }

    /// <summary>Rows that are samples of their own, and several sentences, still come in batches.</summary>
    [Fact]
    public void IndependentSamples_KeepTheirBatches()
    {
        using var classifier = Classifier();
        var (x, y) = Labelled(indices: true);
        var rows = new BatchingAdam<float>(batchSize: 7).Batches(classifier, x, y);
        Assert.Equal(new[] { 7, 7, 7, 7, 2 }, rows.Select(batch => batch.X.Shape[0]).ToArray());

        using var tagger = Tagger("BiLSTMCRF");
        var sentences = new Tensor<double>(new[] { 5, 6, 8 });
        var labels = new Tensor<double>(new[] { 5, 6 });
        var batches = new BatchingAdam<double>(batchSize: 2).Batches(tagger, sentences, labels);
        Assert.Equal(new[] { 2, 2, 1 }, batches.Select(batch => batch.X.Shape[0]).ToArray());
    }

    private sealed class ChunkedAdam(int chunk) : Adam(null, new AdamOptions())
    {
        protected override int EvaluationBatchSize => chunk;
    }

    /// <summary>A plain network that records how many rows a forward takes and has memory for <c>limit</c> of them.</summary>
    private sealed class LimitedNetwork(int limit) : NeuralNetwork<float>(
        new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: Classes, outputSize: Classes, layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(Classes, activationFunction: new SigmoidActivation<float>()),
            }) { RandomSeed = 5 },
        lossFunction: new CrossEntropyWithLogitsLoss<float>())
    {
        public List<int> ForwardRows { get; } = new();

        public override Tensor<float> ForwardForTraining(Tensor<float> input)
        {
            ForwardRows.Add(input.Shape[0]);
            if (input.Shape[0] > limit) throw new OutOfMemoryException();
            return base.ForwardForTraining(input);
        }
    }

    public static TheoryData<string> HeldOutLosses => new()
    {
        "MeanSquaredError", "MeanAbsoluteError", "RootMeanSquaredError", "CrossEntropyWithLogits", "KullbackLeibler",
        "CosineSimilarity", "Dice", "ElasticNet", "CrossEntropyAndDice",
    };

    private static LossFunctionBase<float> HeldOutLoss(string name) => name switch
    {
        "MeanSquaredError" => new MeanSquaredErrorLoss<float>(),
        "MeanAbsoluteError" => new MeanAbsoluteErrorLoss<float>(),
        "RootMeanSquaredError" => new RootMeanSquaredErrorLoss<float>(),
        "CrossEntropyWithLogits" => new CrossEntropyWithLogitsLoss<float>(),
        "KullbackLeibler" => new KullbackLeiblerDivergence<float>(),
        "CosineSimilarity" => new CosineSimilarityLoss<float>(),
        "Dice" => new DiceLoss<float>(),
        "ElasticNet" => new ElasticNetLoss<float>(),
        "CrossEntropyAndDice" => new CompositeLoss<float>((new CrossEntropyWithLogitsLoss<float>(), 1.0), (new DiceLoss<float>(), 1.0)),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    /// <summary>
    /// A score taken in chunks is that of the whole set: also with a last chunk of another size, and for a loss that is a
    /// sum, a root, a ratio of sums or couples the samples in another way.
    /// </summary>
    [Theory]
    [MemberData(nameof(HeldOutLosses))]
    public void HeldOutLoss_IsThatOfTheWholeSet_WhateverTheChunk(string name)
    {
        var loss = HeldOutLoss(name);
        using var network = new LimitedNetwork(limit: Rows);
        var (x, y) = Labelled(indices: false, noise: 0.5);
        float whole = network.EvaluateHeldOutLoss(x, y, loss);
        Assert.False(float.IsNaN(whole));
        foreach (int chunk in new[] { 1, 7, Rows })
        {
            network.ForwardRows.Clear();
            float score = new ChunkedAdam(chunk).MeanHeldOutLoss(network, loss, x, y);
            Assert.InRange(score, whole - (1e-5f * (1 + Math.Abs(whole))), whole + (1e-5f * (1 + Math.Abs(whole))));
            Assert.All(network.ForwardRows, rows => Assert.InRange(rows, 1, chunk));
        }
    }

    /// <summary>Held-out data that do not fit in memory at once are scored in smaller chunks, now and in later epochs.</summary>
    [Theory]
    [InlineData("CrossEntropyWithLogits")]
    [InlineData("RootMeanSquaredError")]
    public void HeldOutLoss_RetriesWithSmallerChunks_WhenMemoryRunsOut(string name)
    {
        var loss = HeldOutLoss(name);
        var (x, y) = Labelled(indices: false, noise: 0.5);
        using var enough = new LimitedNetwork(limit: Rows);
        using var little = new LimitedNetwork(limit: 8);
        enough.Predict(x);
        little.Predict(x);
        little.SetParameters(enough.GetParameters());
        var optimizer = new ChunkedAdam(256);

        float score = optimizer.MeanHeldOutLoss(little, loss, x, y);
        Assert.Equal(enough.EvaluateHeldOutLoss(x, y, loss), score, 5);
        Assert.Contains(Rows, little.ForwardRows);

        little.ForwardRows.Clear();
        Assert.Equal(score, optimizer.MeanHeldOutLoss(little, loss, x, y), 6);
        Assert.All(little.ForwardRows, rows => Assert.InRange(rows, 1, 8));
    }

    /// <summary>An LSTM whose architecture describes single rows reads one sequence as [1, time, features].</summary>
    [Fact]
    public void OneSequenceWithItsBatchAxis_IsOneSample_ForAnLstmOfSingleRows()
    {
        using var network = new LSTMNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1), new MeanSquaredErrorLoss<double>(),
            outputActivation: (IActivationFunction<double>?)null);
        var sequence = new Tensor<double>(new[] { 1, 20, 2 });
        for (int i = 0; i < sequence.Length; i++) sequence.SetFlat(i, i);

        var (x, _) = Assert.Single(new BatchingAdam<double>(batchSize: 4).Batches(network, sequence, new Tensor<double>(new[] { 1, 1 })));
        Assert.Equal(sequence.Shape.ToArray(), x.Shape.ToArray());
        Assert.Equal(sequence.ToArray(), x.ToArray());

        // Without that axis they are twenty rows.
        var rows = new BatchingAdam<double>(batchSize: 4).Batches(network, new Tensor<double>(new[] { 20, 2 }), new Tensor<double>(new[] { 20, 1 }));
        Assert.Equal(5, rows.Length);
    }

    /// <summary>Notes the targets it scores.</summary>
    private sealed class TargetLog : MeanSquaredErrorLoss<float>
    {
        private static readonly System.Collections.Concurrent.ConcurrentQueue<float[]> Seen = new();

        public static float[][] Take()
        {
            var seen = new List<float[]>();
            while (Seen.TryDequeue(out var target)) seen.Add(target);
            return seen.ToArray();
        }

        public override Tensor<float> ComputeTapeLoss(Tensor<float> predicted, Tensor<float> target)
        {
            Seen.Enqueue(target.ToArray());
            return base.ComputeTapeLoss(predicted, target);
        }
    }

    private static NeuralNetwork<float> SequenceNetwork(int declaredSteps, params ILayer<float>[] layers)
        => new(new NeuralNetworkArchitecture<float>(InputType.TwoDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: declaredSteps, inputWidth: 2, outputSize: 1, layers: layers.ToList()),
            lossFunction: new TargetLog());

    private static NeuralNetwork<float> RecurrentNetwork()
        => SequenceNetwork(40, new LSTMLayer<float>(4), new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()));

    // The target of a step is its number.
    private static (Tensor<float> X, Tensor<float> Y) OneSequence(int steps)
    {
        var x = new Tensor<float>(new[] { steps, 2 });
        var y = new Tensor<float>(new[] { steps, 1 });
        for (int t = 0; t < steps; t++)
        {
            x[t, 0] = (float)Math.Sin(t);
            x[t, 1] = 1f;
            y[t, 0] = t;
        }

        return (x, y);
    }

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> SequenceBuild(NeuralNetwork<float> network, int steps)
    {
        var (x, y) = OneSequence(steps);
        return new Builder().ConfigureModel(network)
            .ConfigureOptimizer(new Adam(network, new AdamOptions { MaxIterations = 2, BatchSize = 8 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y));
    }

    /// <summary>One sequence is cut in time order by a build: no part is shuffled, and training sees the earliest steps.</summary>
    [Fact(Timeout = 120000)]
    public async Task ABuildOnOneSequence_KeepsItsOrder()
    {
        TargetLog.Take();
        await SequenceBuild(RecurrentNetwork(), 40).BuildAsync();

        AssertRunsOfSteps(TargetLog.Take());
    }

    private static void AssertRunsOfSteps(float[][] seen)
    {
        Assert.NotEmpty(seen);
        Assert.All(seen, part => Assert.Equal(Enumerable.Range(0, part.Length).Select(i => part[0] + i), part));
        Assert.Contains(seen, part => part[0] == 0f && part.Length > 20);
        Assert.Contains(seen, part => part[0] > 20f);
    }

    /// <summary>A part shorter than the window of a model that reads one length only is refused with the reason.</summary>
    [Fact(Timeout = 120000)]
    public async Task ABuildOnOneSequence_RefusesPartsShorterThanTheWindow()
    {
        var network = SequenceNetwork(12, new FlattenLayer<float>(), new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()));
        var error = await Assert.ThrowsAsync<ArgumentException>(() => SequenceBuild(network, 12).BuildAsync());
        Assert.Contains("windows of 12 steps", error.Message);
    }

    /// <summary>Hands its data over unchecked, as a loader of the caller's own can.</summary>
    private sealed class UncheckedLoader(Tensor<float> x, Tensor<float> y) : InputOutputDataLoaderBase<float, Tensor<float>, Tensor<float>>
    {
        public override string Name => "UncheckedLoader";
        public override int TotalCount => x.Shape[0];
        public override int FeatureCount => x.Shape[1];
        public override int OutputDimension => 1;

        protected override Task LoadDataCoreAsync(System.Threading.CancellationToken cancellationToken)
        {
            LoadedFeatures = x;
            LoadedLabels = y;
            InitializeIndices(x.Shape[0]);
            return Task.CompletedTask;
        }

        protected override void UnloadDataCore() { }

        public override (IInputOutputDataLoader<float, Tensor<float>, Tensor<float>> Train,
            IInputOutputDataLoader<float, Tensor<float>, Tensor<float>> Validation,
            IInputOutputDataLoader<float, Tensor<float>, Tensor<float>> Test) Split(
            double trainRatio = 0.7, double validationRatio = 0.15, int? seed = null) => throw new NotSupportedException();

        protected override (Tensor<float> Features, Tensor<float> Labels) ExtractBatch(int[] indices) => throw new NotSupportedException();
    }

    /// <summary>One target for a whole sequence cannot be divided between its parts.</summary>
    [Fact(Timeout = 120000)]
    public async Task ABuildOnOneSequence_RefusesATargetWithoutAnEntryPerStep()
    {
        var (x, _) = OneSequence(40);
        var network = RecurrentNetwork();
        var error = await Assert.ThrowsAsync<ArgumentException>(() => new Builder().ConfigureModel(network)
            .ConfigureOptimizer(new Adam(network, new AdamOptions { MaxIterations = 2 }))
            .ConfigureDataLoader(new UncheckedLoader(x, new Tensor<float>(new[] { 1, 1 }))).BuildAsync());
        Assert.Contains("one entry per step", error.Message);
    }

    /// <summary>A splitter that shuffles is refused for one sequence; one that keeps the time order is used.</summary>
    [Fact(Timeout = 120000)]
    public async Task ABuildOnOneSequence_TakesOnlySplittersInTimeOrder()
    {
        TargetLog.Take();
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => SequenceBuild(RecurrentNetwork(), 40)
            .ConfigureDataSplitter(new AiDotNet.Preprocessing.DataPreparation.Splitting.Basic.TrainTestSplitter<float>()).BuildAsync());
        Assert.Contains("WalkForwardSplitter", error.Message);
        Assert.Empty(TargetLog.Take());

        await SequenceBuild(RecurrentNetwork(), 40).ConfigureDataSplitter(
            new AiDotNet.Preprocessing.DataPreparation.Splitting.Basic.TrainTestSplitter<float>(testSize: 0.2, shuffle: false)).BuildAsync();
        AssertRunsOfSteps(TargetLog.Take());
    }

    /// <summary>Folds around a held-out middle are refused for one sequence before training; time-ordered folds run.</summary>
    [Fact(Timeout = 120000)]
    public async Task ABuildOnOneSequence_TakesOnlyFoldsInTimeOrder()
    {
        foreach (bool shuffle in new[] { true, false })
        {
            TargetLog.Take();
            var error = await Assert.ThrowsAsync<InvalidOperationException>(() => SequenceBuild(RecurrentNetwork(), 40)
                .ConfigureCrossValidation(new AiDotNet.CrossValidators.KFoldCrossValidator<float, Tensor<float>, Tensor<float>>(
                    new CrossValidationOptions { NumberOfFolds = 4, ShuffleData = shuffle })).BuildAsync());
            Assert.Contains("TimeSeriesCrossValidator", error.Message);
            Assert.Empty(TargetLog.Take());
        }

        var result = await SequenceBuild(RecurrentNetwork(), 40).ConfigureCrossValidation(
            new AiDotNet.CrossValidators.TimeSeriesCrossValidator<float, Tensor<float>, Tensor<float>>(20, 8, 8)).BuildAsync();
        Assert.Equal(2, result.CrossValidationResult?.FoldResults.Count);
        AssertRunsOfSteps(TargetLog.Take());
    }

    /// <summary>A search over one network that notes the targets it is given.</summary>
    private sealed class NetworkSearch : AiDotNet.AutoML.AutoMLModelBase<float, Tensor<float>, Tensor<float>>
    {
        public List<(float[] Training, float[] Validation)> Given { get; } = new();

        public override async Task<IFullModel<float, Tensor<float>, Tensor<float>>> SearchAsync(
            Tensor<float> inputs, Tensor<float> targets, Tensor<float> validationInputs, Tensor<float> validationTargets,
            TimeSpan timeLimit, System.Threading.CancellationToken cancellationToken = default)
        {
            Given.Add((targets.ToArray(), validationTargets.ToArray()));
            var model = await CreateModelWithHookAsync(typeof(NeuralNetwork<float>), new Dictionary<string, object>());
            cancellationToken.ThrowIfCancellationRequested();
            BestModel = model;
            return model;
        }

        public override Task<Dictionary<string, object>> SuggestNextTrialAsync() => Task.FromResult(new Dictionary<string, object>());

        protected override Task<IFullModel<float, Tensor<float>, Tensor<float>>> CreateModelAsync(Type modelType, Dictionary<string, object> parameters)
            => Task.FromResult<IFullModel<float, Tensor<float>, Tensor<float>>>(RecurrentNetwork());

        protected override Dictionary<string, AiDotNet.AutoML.ParameterRange> GetDefaultSearchSpace(Type modelType) => new();
    }

    /// <summary>A search whose candidate reads the data as one sequence starts again on parts in time order.</summary>
    [Fact(Timeout = 120000)]
    public async Task ASearchOnOneSequence_GetsPartsInTimeOrder()
    {
        var (x, y) = OneSequence(40);
        var search = new NetworkSearch();
        await new Builder().ConfigureAutoML(search).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.Equal(2, search.Given.Count);
        var (training, validation) = search.Given[1];
        Assert.Equal(Enumerable.Range(0, training.Length).Select(t => (float)t), training);
        Assert.Equal(Enumerable.Range(training.Length, validation.Length).Select(t => (float)t), validation);
    }

    private static readonly List<double> WarmupRates = new();

    private sealed class RateLoggingLamb(LAMBOptimizerOptions<double, Matrix<double>, Vector<double>> options)
        : AiDotNet.Optimizers.LAMBOptimizer<double, Matrix<double>, Vector<double>>(new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(2), options)
    {
        protected override IFullModel<double, Matrix<double>, Vector<double>> UpdateSolution(
            IFullModel<double, Matrix<double>, Vector<double>> solution, Vector<double> gradient)
        {
            WarmupRates.Add(GetWarmupLearningRate());
            return base.UpdateSolution(solution, gradient);
        }
    }

    private sealed class RateLoggingLars(LARSOptimizerOptions<double, Matrix<double>, Vector<double>> options)
        : AiDotNet.Optimizers.LARSOptimizer<double, Matrix<double>, Vector<double>>(new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(2), options)
    {
        protected override IFullModel<double, Matrix<double>, Vector<double>> UpdateSolution(
            IFullModel<double, Matrix<double>, Vector<double>> solution, Vector<double> gradient)
        {
            WarmupRates.Add(GetWarmupLearningRate());
            return base.UpdateSolution(solution, gradient);
        }
    }

    /// <summary>
    /// The warm-up of LAMB (Google's BERT optimizer) and LARS (Barlow Twins): step / (epochs * batches per epoch), with
    /// steps counted from zero. Ten rows in batches of four are three steps, or two without the last batch.
    /// </summary>
    [Theory]
    [InlineData("LAMB", false)]
    [InlineData("LAMB", true)]
    [InlineData("LARS", false)]
    [InlineData("LARS", true)]
    public void Warmup_CountsTheStepsTaken(string name, bool dropLast)
    {
        var x = new Matrix<double>(10, 2);
        var y = new Vector<double>(10);
        for (int i = 0; i < 10; i++) (x[i, 0], x[i, 1], y[i]) = (Math.Sin(i), Math.Cos(i), Math.Sin(i) + 0.1 * i);
        var data = new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        };
        WarmupRates.Clear();
        if (name == "LAMB")
            new RateLoggingLamb(new() { BatchSize = 4, DropLastBatch = dropLast, WarmupEpochs = 2, MaxIterations = 3, InitialLearningRate = 0.6, UseEarlyStopping = false }).Optimize(data);
        else
            new RateLoggingLars(new() { BatchSize = 4, DropLastBatch = dropLast, WarmupEpochs = 2, MaxIterations = 3, InitialLearningRate = 0.6, UseEarlyStopping = false }).Optimize(data);

        int perEpoch = dropLast ? 2 : 3, warmup = 2 * perEpoch;
        Assert.Equal(3 * perEpoch, WarmupRates.Count);
        for (int step = 0; step < WarmupRates.Count; step++)
            Assert.Equal(step < warmup ? 0.6 * step / warmup : 0.6, WarmupRates[step], 12);
    }

    /// <summary>A run whose only step is the first of the warm-up, at rate zero, would return the model untrained.</summary>
    [Theory]
    [InlineData("LAMB")]
    [InlineData("LARS")]
    public void Warmup_OfARunWithASingleStep_IsRefused(string name)
    {
        var x = new Matrix<double>(4, 2);
        for (int i = 0; i < 4; i++) (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(i));
        var y = new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 });
        var data = new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        };
        void Run(int epochs, int warmupEpochs)
        {
            if (name == "LAMB") new RateLoggingLamb(new() { BatchSize = 4, WarmupEpochs = warmupEpochs, MaxIterations = epochs }).Optimize(data);
            else new RateLoggingLars(new() { BatchSize = 4, WarmupEpochs = warmupEpochs, MaxIterations = epochs }).Optimize(data);
        }

        Assert.Contains("WarmupEpochs", Assert.Throws<InvalidOperationException>(() => Run(1, 1)).Message);
        Run(1, 0);
        Run(2, 1);
    }

    /// <summary>A classifier with dropout and batch norm, whose training a stray forward would change.</summary>
    private sealed class WatchedNetwork(Adam own) : NeuralNetwork<float>(
        new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: Classes, outputSize: Classes, layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(8, activationFunction: new TanhActivation<float>()),
                new BatchNormalizationLayer<float>(8),
                new DropoutLayer<float>(0.3),
                new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
            }) { RandomSeed = 11 },
        optimizer: own, lossFunction: new CrossEntropyWithLogitsLoss<float>())
    {
        public int Predictions { get; private set; }

        public override Tensor<float> Predict(Tensor<float> input)
        {
            Predictions++;
            return base.Predict(input);
        }
    }

    /// <summary>
    /// Scoring the epochs and reporting them leave training as it is without either: same weights, same running
    /// statistics, same dropout. They call Predict for no epoch, so the training data are not run through again.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ScoringAndCallbacks_DoNotChangeTraining_NorPredictTheTrainingData()
    {
        var (x, y) = Labelled(indices: true, noise: 0.5);
        var (probe, _) = Labelled(indices: true, noise: 1.0);

        async Task<(float[] Last, int[] Predictions)> Train(bool scores)
        {
            var network = new WatchedNetwork(new Adam(null, new AdamOptions
            {
                InitialLearningRate = 0.02, MaxIterations = 4, BatchSize = 7, UseAdaptiveLearningRate = false,
                UseEarlyStopping = scores, RestoreBestModel = scores,
            }));
            var last = Array.Empty<float>();
            var predictions = new List<int>();
            IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new Builder().ConfigureModel(network);
            if (scores)
            {
                builder = ((Builder)builder).ConfigureTrainingCallback(_ =>
                {
                    predictions.Add(network.Predictions);
                    if (predictions.Count < 4) return true;
                    network.SetTrainingMode(false);
                    last = network.Predict(probe).ToArray();
                    return true;
                });
            }

            await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
            return (scores ? last : network.Predict(probe).ToArray(), predictions.ToArray());
        }

        var scored = await Train(scores: true);
        var plain = await Train(scores: false);

        Assert.Equal(plain.Last, scored.Last);
        Assert.Equal(4, scored.Predictions.Length);
        Assert.Single(scored.Predictions.Distinct());
    }

    private sealed class CountingCalculator()
        : FitnessCalculatorBase<float, Tensor<float>, Tensor<float>>(isHigherScoreBetter: true)
    {
        public int Calls { get; private set; }

        // Later epochs score lower, so the first one is the best.
        protected override float GetFitnessScore(DataSetStats<float, Tensor<float>, Tensor<float>> dataSet) => -(++Calls);
    }

    /// <summary>The builder kept the configured calculator and never gave it to the optimizer.</summary>
    [Fact(Timeout = 120000)]
    public async Task TheBuildersFitnessCalculator_ChoosesTheEpoch_AndLeavesTheOptimizerAsItWas()
    {
        var optimizer = new Adam(null, new AdamOptions
        {
            InitialLearningRate = 0.05, MaxIterations = 4, BatchSize = 7, UseAdaptiveLearningRate = false, UseEarlyStopping = false,
        });
        var before = optimizer.GetOptions().FitnessCalculator;
        var calculator = new CountingCalculator();
        var (x, y) = Labelled(indices: true, noise: 0.1);

        var result = await new Builder().ConfigureModel(Classifier(optimizer)).ConfigureFitnessCalculator(calculator)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.True(calculator.Calls >= 4, $"{calculator.Calls} calls");
        Assert.Equal(1, result.ReturnedEpoch);
        Assert.Same(before, optimizer.GetOptions().FitnessCalculator);
    }
}

/// <summary>Builds of tabular models: what a search leaves in the builder, and ensembles that train on shared columns.</summary>
public class TabularBuildTests
{
    private const int Rows = 40;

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
