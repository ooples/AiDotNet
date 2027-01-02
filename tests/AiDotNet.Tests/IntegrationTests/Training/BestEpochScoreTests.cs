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

    /// <summary>
    /// A variational autoencoder's decoder takes a latent sample, not the encoder's output. Scoring an epoch ran the layers
    /// one after the other all the same: the decoder's trained weights were made anew for the encoder's width, and the next
    /// epoch stopped with an error.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ScoringAModelWithItsOwnLearningRule_KeepsItsWeights()
    {
        await Task.Yield();
        var columns = Enumerable.Range(0, 6)
            .Select(i => new AiDotNet.NeuralNetworks.SyntheticData.ColumnMetadata(
                $"c{i}", AiDotNet.NeuralNetworks.SyntheticData.ColumnDataType.Continuous, columnIndex: i)).ToArray();
        AiDotNet.NeuralNetworks.SyntheticData.TVAEGenerator<float> Create() => new(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 6),
            new TVAEOptions<float>
            {
                LatentDimension = 8,
                EncoderDimensions = new[] { 12 },
                DecoderDimensions = new[] { 12 },
                Columns = columns
            });
        var x = new Tensor<float>(new[] { 20, 6 }, new Vector<float>(Enumerable.Range(0, 120).Select(i => (float)Math.Sin(i)).ToArray()));

        using var network = Create();
        var prediction = network.Predict(x);
        var weights = network.GetParameters().ToArray();
        var loss = new MeanSquaredErrorLoss<float>();
        float score = network.EvaluateHeldOutLoss(x, x, loss);
        Assert.Equal(weights, network.GetParameters().ToArray());
        Assert.Equal(prediction.ToArray().Zip(x.ToArray(), (p, t) => (p - t) * (p - t)).Average(), score, 4);

        using var trained = Create();
        trained.Predict(x);
        var optimizer = new Adam(trained, new AdamOptions { MaxIterations = 3 });
        await new Builder().ConfigureModel(trained).ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, x)).BuildAsync();
        Assert.True(trained.IsFitted);
        Assert.True(trained.GetParameters().Length > 0);
        // Scoring must retain the same encoded width as an independent fit on the same columns.
        using var direct = Create();
        var table = new Matrix<float>(20, 6);
        x.AsSpan().CopyTo(table.AsWritableSpan());
        direct.Fit(table, columns, 1);
        Assert.Equal(direct.GetParameters().Length, trained.GetParameters().Length);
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


    /// <summary>The loss of a step that a line search only tried was averaged into the epoch's training loss.</summary>
    [Fact(Timeout = 120000)]
    public async Task ALineSearch_ReportsTheLossOfTheBatchAndNotOfItsTrials()
    {
        await Task.Yield();
        var (x, _) = Labelled(indices: true, noise: 0.5);
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++) y[r, 0] = 0.5f * x[r, 0] - 0.3f * x[r, 1] + 0.1f;
        var loss = new MeanSquaredErrorLoss<float>();
        using var network = Linear(1, NeuralNetworkTaskType.Regression, loss);
        network.Predict(x);
        float before = network.EvaluateHeldOutLoss(x, y, loss);
        var optimizer = new AiDotNet.Optimizers.BFGSOptimizer<float, Tensor<float>, Tensor<float>>(network,
            new BFGSOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 1,
                FitnessCalculator = new RSquaredFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            });
        var reported = new List<float>();
        optimizer.SetEpochProgressCallback((_, value) => { reported.Add(value); return true; });

        optimizer.Optimize(Splits(x, y));

        Assert.Equal(before, Assert.Single(reported), 5);
    }

    private sealed class ObservedHalfAdam()
        : AiDotNet.Optimizers.AdamOptimizer<Half, Tensor<Half>, Tensor<Half>>(null, new AdamOptimizerOptions<Half, Tensor<Half>, Tensor<Half>>())
    {
        public void ObserveBatch(NeuralNetwork<Half> network, Half loss)
        {
            long before = RecordedLosses(network);
            network.SetLastLossFromStepper(loss);
            ObserveBatchLoss(network, before);
        }

        public void EndEpoch() => ObserveEpoch(0, default);
    }

    /// <summary>
    /// The batch losses were added up in the model's own type. Two losses of 40000 pass Half's largest value, 65504, so the
    /// epoch's loss was infinite although their mean fits.
    /// </summary>
    [Fact]
    public void EpochLoss_InHalf_IsTheMeanWhenTheSumDoesNotFit()
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>();
        using var network = new NeuralNetwork<Half>(
            new NeuralNetworkArchitecture<Half>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Classes, outputSize: 1,
                layers: new List<ILayer<Half>> { new DenseLayer<Half>(1, activationFunction: new IdentityActivation<Half>()) }),
            lossFunction: new MeanSquaredErrorLoss<Half>());
        var optimizer = new ObservedHalfAdam();
        var reported = new List<Half>();
        optimizer.SetEpochProgressCallback((_, value) => { reported.Add(value); return true; });

        optimizer.ObserveBatch(network, ops.FromDouble(40000));
        optimizer.ObserveBatch(network, ops.FromDouble(40000));
        optimizer.EndEpoch();

        Assert.Equal(40000.0, ops.ToDouble(Assert.Single(reported)));
    }

    /// <summary>
    /// Class indices against class scores have no residuals. The score was that of empty statistics, the same for every
    /// prediction. A calculator that reads the arrays themselves still scores them.
    /// </summary>
    [Fact]
    public void ScoreOfPredictionsThatDoNotPairWithTheirTargets_IsRefused()
    {
        var (x, y) = Labelled(indices: true);
        using var network = Classifier();
        var predictions = network.Predict(x);
        Assert.Equal(new[] { Rows, Classes }, predictions.Shape.ToArray());

        // The refusal is an InvalidOperationException; its exact type is the internal UnavailableScoreException that
        // held-out scoring catches to tell a score that cannot exist from a failure.
        var refusal = Assert.ThrowsAny<InvalidOperationException>(() => Optimizer().ScorePredictions(
            new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(), network, x, y, predictions));

        Assert.Contains("do not match the targets", refusal.Message);
        Assert.Equal(Rows, Optimizer().ScorePredictions(new RowCountingCalculator(), network, x, y, predictions));
    }

    private sealed class RowCountingCalculator()
        : FitnessCalculatorBase<float, Tensor<float>, Tensor<float>>(isHigherScoreBetter: true, DataSetType.Validation)
    {
        protected override float GetFitnessScore(DataSetStats<float, Tensor<float>, Tensor<float>> dataSet) => dataSet.Actual.Shape[0];
    }

    /// <summary>The squared distance of class labels was reported as the loss, so that taking class 100 for 0 looked like divergence.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DistancesOfClassLabels_AreNoLoss(bool labels)
    {
        var actual = new Vector<float>(new[] { 0f, 1f, 100f });
        var predicted = new Vector<float>(new[] { 100f, 1f, 100f });
        var stats = new DataSetStats<float, Tensor<float>, Tensor<float>>
        {
            ErrorStats = new AiDotNet.Statistics.ErrorStats<float>(new ErrorStatsInputs<float>
                { Actual = actual, Predicted = predicted, FeatureCount = 1, PredictionType = PredictionType.Regression }),
            PredictionStats = new AiDotNet.Statistics.PredictionStats<float>(new PredictionStatsInputs<float>
                { Actual = actual, Predicted = predicted, NumberOfParameters = 1, ConfidenceLevel = 0.95, LearningCurveSteps = 2, PredictionType = PredictionType.Regression }),
            IsDataProvided = true,
            HoldsClassLabels = labels,
        };

        Assert.Equal(!labels, Adam.TryErrorOf(stats, out float error));
        Assert.Equal(labels ? 0f : 10000f / 3f, error, 1);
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

    /// <summary>The share of rows whose highest class score is that of the label.</summary>
    private sealed class HighestScoreAccuracy()
        : FitnessCalculatorBase<float, Tensor<float>, Tensor<float>>(isHigherScoreBetter: true)
    {
        public int Calls { get; private set; }

        protected override float GetFitnessScore(DataSetStats<float, Tensor<float>, Tensor<float>> dataSet)
        {
            Calls++;
            return ShareOfRightLabels(dataSet.Predicted, dataSet.Actual);
        }
    }

    private static float ShareOfRightLabels(Tensor<float> scores, Tensor<float> labels)
    {
        int rows = scores.Shape[0];
        int right = Enumerable.Range(0, rows).Count(
            r => Enumerable.Range(0, Classes).OrderByDescending(c => scores[r, c]).First() == (int)labels[r]);
        return (float)right / rows;
    }

    /// <summary>Rows around one point per class, with room between the classes.</summary>
    private static (Tensor<float> X, Tensor<float> Y) Clusters(int rows, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>(new[] { rows, Classes });
        var y = new Tensor<float>(new[] { rows });
        for (int r = 0; r < rows; r++)
        {
            int label = random.Next(Classes);
            y[r] = label;
            for (int c = 0; c < Classes; c++) x[r, c] = (float)(0.8 * (random.NextDouble() - 0.5)) + (c == label ? 1f : 0f);
        }

        return (x, y);
    }

    /// <summary>
    /// A small classifier with a configured optimizer came back nearly untrained: its epochs were judged by R-squared, a
    /// calculator given to the builder was ignored, and callbacks read the score as the loss.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ASmallClassifier_Learns_HonoursTheCalculator_AndReportsItsLoss(bool choosesCalculator)
    {
        var loss = new CrossEntropyWithLogitsLoss<float>();
        var network = new NeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(
                InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Classes, outputSize: Classes,
                layers: new List<ILayer<float>>
                {
                    new DenseLayer<float>(16, activationFunction: new ReLUActivation<float>()),
                    new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
                }) { RandomSeed = 5 },
            lossFunction: loss);
        var (x, y) = Clusters(600, seed: 5);
        var calculator = new HighestScoreAccuracy();
        var seen = new List<TrainingProgress<float>>();
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new Builder()
            .ConfigureTrainingCallback(progress => { seen.Add(progress); return true; });
        // The optimizer keeps its default settings.
        builder = builder.ConfigureModel(network).ConfigureOptimizer(new Adam(null, new AdamOptions()));
        if (choosesCalculator) builder = builder.ConfigureFitnessCalculator(calculator);

        var result = await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        // It learned: rows it never saw get the right label.
        var (newX, newY) = Clusters(300, seed: 6);
        Assert.InRange(ShareOfRightLabels(result.Predict(newX), newY), 0.95f, 1f);

        // The returned epoch is the best by the validation loss, or by the calculator.
        string judgedBy = choosesCalculator ? "score" : "validation_loss";
        float[] judged = seen.Select(progress => progress.Metrics[judgedBy]).ToArray();
        Assert.Equal(1 + Array.IndexOf(judged, choosesCalculator ? judged.Max() : judged.Min()), result.ReturnedEpoch);
        if (choosesCalculator)
        {
            Assert.True(calculator.Calls >= seen.Count, $"{calculator.Calls} calls in {seen.Count} epochs");
            Assert.All(judged, score => Assert.InRange(score, 0f, 1f));
        }

        // The reported loss is the cross-entropy: that of guessing at first, and that of the returned model at its epoch.
        Assert.All(seen, progress => Assert.Null(progress.NoLossReason));
        Assert.InRange(seen[0].Loss, 0.5f, 2.5f);
        int returned = result.ReturnedEpoch ?? throw new InvalidOperationException("No epoch was returned.");
        var scores = result.Predict(x);
        double expected = Enumerable.Range(0, x.Shape[0]).Average(r =>
            Math.Log(Enumerable.Range(0, Classes).Sum(c => Math.Exp(scores[r, c]))) - scores[r, (int)y[r]]);
        Assert.InRange(seen[returned - 1].Loss, 0.7 * expected, 1.5 * expected);
    }

    /// <summary>
    /// Accuracy often stays the same for some epochs while the loss falls. One such epoch ended the training, whatever the
    /// patience was.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(4)]
    public async Task AFlatScore_StopsTrainingOnlyAfterThePatience(int patience)
    {
        var (x, y) = Clusters(120, seed: 5);
        int epochs = 0;
        var result = await new Builder()
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .ConfigureModel(Linear(Classes, NeuralNetworkTaskType.MultiClassClassification, new CrossEntropyWithLogitsLoss<float>()))
            .ConfigureOptimizer(new Adam(null, new AdamOptions { MaxIterations = 20, EarlyStoppingPatience = patience }))
            .ConfigureFitnessCalculator(new SameScore())
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.Equal(1 + patience, epochs);
        Assert.Equal(1, result.ReturnedEpoch);
    }

    private sealed class SameScore() : FitnessCalculatorBase<float, Tensor<float>, Tensor<float>>(isHigherScoreBetter: true)
    {
        protected override float GetFitnessScore(DataSetStats<float, Tensor<float>, Tensor<float>> dataSet) => 0.5f;
    }

    /// <summary>
    /// A genetic search that only compares scores has no loss. A callback that stops on a loss that is not finite must still
    /// let it finish, so the loss it sees is the finite score, with the reason beside it.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ASearchWithoutALoss_DoesNotLookDivergedToACallback()
    {
        const int generations = 3;
        var (x, _) = Labelled(indices: true, noise: 0.5);
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++) y[r, 0] = 0.5f * x[r, 0] - 0.3f * x[r, 1] + 0.1f;
        var network = Linear(1, NeuralNetworkTaskType.Regression, new MeanSquaredErrorLoss<float>());
        network.Predict(x);
        var search = new AiDotNet.Optimizers.GeneticAlgorithmOptimizer<float, Tensor<float>, Tensor<float>>(
            network, new GeneticAlgorithmOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxGenerations = generations, MaxGenerationsWithoutImprovement = generations, PopulationSize = 10, Seed = 5,
            });
        var seen = new List<TrainingProgress<float>>();

        await new Builder()
            .ConfigureTrainingCallback(progress =>
            {
                seen.Add(progress);
                return !float.IsNaN(progress.Loss) && !float.IsInfinity(progress.Loss);
            })
            .ConfigureModel(network).ConfigureOptimizer(search)
            .ConfigureFitnessCalculator(new RSquaredFitnessCalculator<float, Tensor<float>, Tensor<float>>())
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.Equal(generations, seen.Count);
        Assert.All(seen, progress =>
        {
            Assert.Contains("measures no loss", progress.NoLossReason ?? string.Empty);
            Assert.Equal(progress.Metrics["score"], progress.Loss);
            Assert.False(progress.Metrics.ContainsKey("loss"));
        });
    }

    /// <summary>The builder's calculator wins over the one on the optimizer's options, and the result says so.</summary>
    [Fact(Timeout = 120000)]
    public async Task TheBuildersFitnessCalculator_ReplacesTheOptimizersOwn_AndSaysSo()
    {
        var replaced = new CountingCalculator();
        var optimizer = new Adam(null, new AdamOptions
        {
            InitialLearningRate = 0.05, MaxIterations = 2, BatchSize = 7, UseAdaptiveLearningRate = false,
            UseEarlyStopping = false, FitnessCalculator = replaced,
        });
        var chosen = new CountingCalculator();
        var (x, y) = Labelled(indices: true, noise: 0.1);

        var result = await new Builder().ConfigureModel(Classifier()).ConfigureOptimizer(optimizer)
            .ConfigureFitnessCalculator(chosen).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.True(chosen.Calls >= 2, $"{chosen.Calls} calls");
        Assert.Equal(0, replaced.Calls);
        Assert.Contains(result.TrainingNotices, notice => notice.Contains("optimizer's options was not used"));
        Assert.Same(replaced, optimizer.GetOptions().FitnessCalculator);
    }

    /// <summary>
    /// A callback read the fitness calculator's score as the loss. The score here falls below zero and gets worse, while the
    /// loss of the training batches is positive and falls. The optimizer's own loss sends training down the other path.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public async Task ACallback_GetsTheTrainingLoss_AndTheScoreAsAMetric(bool choosesCalculator, bool optimizersLoss)
    {
        const int epochs = 6;
        var options = new AdamOptions
        {
            InitialLearningRate = 0.05, MaxIterations = epochs, BatchSize = 7, UseAdaptiveLearningRate = false,
            UseEarlyStopping = false, Tolerance = 0.0,
        };
        if (optimizersLoss) options.LossFunction = new CrossEntropyWithLogitsLoss<float>();
        var (x, y) = Labelled(indices: true, noise: 0.1);
        var seen = new List<TrainingProgress<float>>();
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new Builder()
            .ConfigureTrainingCallback(progress => { seen.Add(progress); return true; });
        builder = builder.ConfigureModel(Classifier()).ConfigureOptimizer(new Adam(null, options));
        if (choosesCalculator) builder = builder.ConfigureFitnessCalculator(new CountingCalculator());

        await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.Equal(epochs, seen.Count);
        Assert.All(seen, progress =>
        {
            Assert.Null(progress.NoLossReason);
            Assert.True(progress.Loss > 0f, $"The loss of epoch {progress.Epoch} was {progress.Loss}.");
            Assert.Equal(progress.Loss, progress.Metrics["loss"]);
        });
        Assert.True(seen[epochs - 1].Loss < seen[0].Loss, $"The loss went from {seen[0].Loss} to {seen[epochs - 1].Loss}.");
        if (choosesCalculator)
        {
            Assert.All(seen, progress => Assert.True(progress.Metrics["score"] < 0f));
            Assert.True(seen[epochs - 1].Metrics["score"] < seen[0].Metrics["score"]);
        }
        else
        {
            Assert.All(seen, progress => Assert.True(progress.Metrics["validation_loss"] > 0f));
            Assert.All(seen, progress => Assert.NotEqual(progress.Loss, progress.Metrics["validation_loss"]));
        }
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

    /// <summary>
    /// Trials of a classifier were compared by the squared difference of class labels, so that taking class 9 for class 0
    /// counted 81 times as much as taking 1 for 0. The labels have nothing to do with the inputs, so there are errors.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ASearch_JudgesAClassifierByItsWrongLabels_UnlessACalculatorIsChosen(bool choosesCalculator)
    {
        const int rows = 200;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(11);
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            (x[i, 0], x[i, 1]) = (random.NextDouble(), random.NextDouble());
            y[i] = random.Next(3) switch { 0 => 0.0, 1 => 1.0, _ => 9.0 };
        }

        var space = new HyperparameterSearchSpace();
        space.AddCategorical("max_iterations", 2, 3);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureHyperparameterOptimizer(
            new GridSearchOptimizer<double, Matrix<double>, Vector<double>>(maximize: false), space, 2);
        if (choosesCalculator)
            builder.ConfigureFitnessCalculator(new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>());

        var result = await builder
            .ConfigureModel(new RandomForestClassifier<double>(new RandomForestClassifierOptions<double> { Seed = 7 }))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y))
            .BuildAsync();

        var best = result.HyperparameterOptimizationResult?.BestTrial ?? throw new InvalidOperationException("No trial finished.");
        if (choosesCalculator) Assert.True(best.ObjectiveValue > 1.0, $"The squared error was {best.ObjectiveValue}.");
        else Assert.InRange(best.ObjectiveValue, 0.01, 1.0);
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

    /// <summary>
    /// The model's own epoch loop threw on the token, so the model trained so far was lost.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ACancelledForecaster_ReturnsTheModelTrainedSoFar()
    {
        var x = new Matrix<double>(96, 8);
        var y = new Vector<double>(96);
        for (int i = 0; i < 96; i++)
        {
            for (int lag = 0; lag < 8; lag++) x[i, lag] = Math.Sin(0.3 * (i + lag));
            y[i] = Math.Sin(0.3 * (i + 8));
        }

        using var source = new System.Threading.CancellationTokenSource();
        int epochs = 0;
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new AiDotNet.TimeSeries.DLinearModel<double>(new DLinearOptions<double>
            {
                LookbackWindow = 8, MovingAverageKernel = 3, Epochs = 1000, Seed = 42,
            }))
            .ConfigureTrainingCallback(_ =>
            {
                if (++epochs == 3) source.Cancel();
                return true;
            })
            .BuildAsync(x, y, source.Token);

        Assert.Equal(3, epochs);
        Assert.True(result.EarlyStopTriggered);
        Assert.Contains("cancellation requested", result.StopReason ?? string.Empty, StringComparison.Ordinal);
        Assert.All(result.Predict(x).ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    /// <summary>
    /// Before the first epoch is done there is no trained model to return.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task AForecasterCancelledInItsFirstEpoch_Throws()
    {
        var x = new Matrix<double>(40, 4);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++) y[i] = x[i, i % 4] = Math.Sin(i);
        using var source = new System.Threading.CancellationTokenSource();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CancelledBeforeItsFirstEpoch(source)).BuildAsync(x, y, source.Token));
    }

    private sealed class CancelledBeforeItsFirstEpoch(System.Threading.CancellationTokenSource source)
        : AiDotNet.TimeSeries.DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = 4, MovingAverageKernel = 3, Epochs = 5 })
    {
        // The builder may train a copy first.
        protected override IFullModel<double, Matrix<double>, Vector<double>> CreateInstance() => new CancelledBeforeItsFirstEpoch(source);

        protected override void TrainCore(Matrix<double> x, Vector<double> y)
        {
            source.Cancel();
            base.TrainCore(x, y);
        }
    }
}
