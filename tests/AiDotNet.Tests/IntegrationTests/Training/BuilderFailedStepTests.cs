using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Regression;
using AiDotNet.RetrievalAugmentedGeneration.VectorSearch;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TrainingMonitoring;
using Moq;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// What <see cref="AiModelBuilder{T, TInput, TOutput}"/> does when a configured step fails: a step that changes the
/// model or its scores fails the build with its own exception (as the inner one for cross-validation), a report that fails is named in
/// <see cref="AiModelResult{T, TInput, TOutput}.TrainingNotices"/>, and a cancellation always passes through.
/// </summary>
public partial class BuilderFailedStepTests
{
    private const string Reason = "the step's own error";

    private static (Matrix<double> X, Vector<double> Y) Data(int rows = 60)
    {
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            x[i, 1] = Math.Cos(1.7 * i);
            y[i] = (2 * x[i, 0]) - x[i, 1] + 0.5;
        }

        return (x, y);
    }

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder()
    {
        var (x, y) = Data();
        return new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y));
    }

    private static Mock<IQuantizer<T, TInput, TOutput>> FailingQuantizer<T, TInput, TOutput>(Exception failure)
    {
        var quantizer = new Mock<IQuantizer<T, TInput, TOutput>>();
        quantizer.Setup(q => q.Configuration).Returns(new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            CalibrationMethod = CalibrationMethod.None,
        });
        quantizer.Setup(q => q.Mode).Returns(QuantizationMode.Int8);
        quantizer.Setup(q => q.BitWidth).Returns(8);
        quantizer.Setup(q => q.Quantize(It.IsAny<IFullModel<T, TInput, TOutput>>(), It.IsAny<QuantizationConfiguration>()))
            .Throws(failure);
        return quantizer;
    }

    private static Mock<ISimilarityMetric<double>> FailingMetric(Exception failure)
    {
        var metric = new Mock<ISimilarityMetric<double>>();
        metric.Setup(m => m.Calculate(It.IsAny<Vector<double>>(), It.IsAny<Vector<double>>())).Throws(failure);
        return metric;
    }

    /// <summary>Splits off a test partition, and fails (or not) when its own training partition is split again.</summary>
    private sealed class OuterOnlySplitter : DataSplitterBase<double>
    {
        private readonly Exception? _failure;
        private readonly int _trainRows;
        private bool _split;

        public OuterOnlySplitter(Exception? failure, int trainRows)
        {
            _failure = failure;
            _trainRows = trainRows;
        }

        public override int NumSplits => 1;

        public override bool RequiresLabels => false;

        public override bool SupportsValidation => false;

        public override string Description => "outer-only";

        public override DataSplitResult<double> Split(Matrix<double> X, Vector<double>? y = null)
        {
            if (_split && _failure is not null) throw _failure;
            _split = true;
            var rows = Enumerable.Range(0, X.Rows).ToArray();
            return BuildResult(X, y, trainIndices: rows.Take(_trainRows).ToArray(), testIndices: rows.Skip(_trainRows).ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task FailedQuantization_FailsTheBuildWithItsOwnException()
    {
        var failure = new InvalidOperationException(Reason);

        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() => Builder()
            .ConfigureQuantization(FailingQuantizer<double, Matrix<double>, Vector<double>>(failure).Object)
            .BuildAsync());

        Assert.Same(failure, thrown);
    }

    [Fact(Timeout = 120000)]
    public async Task FailedQuantization_OnTheStreamingPath_FailsTheBuildWithItsOwnException()
    {
        var failure = new InvalidOperationException(Reason);
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(2),
            new DenseLayer<float>(2, activationFunction: new IdentityActivation<float>()),
        };
        using var model = new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
                inputSize: 2, outputSize: 2, layers: layers),
            lossFunction: new CrossEntropyWithLogitsLoss<float>());
        model.StreamingTraining = StreamingTrainingMode.ForceOn;

        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
                    null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { MaxIterations = 1, BatchSize = 4 }))
                .ConfigureQuantization(FailingQuantizer<float, Tensor<float>, Tensor<float>>(failure).Object)
                .ConfigureDataLoader(
                    new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(16, (i, _) => Task.FromResult(Sample(i)), 4),
                    new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7, MaxSteps = 2 })
                .BuildAsync());

        Assert.Same(failure, thrown);

        static (Tensor<float>, Tensor<float>) Sample(int i)
        {
            var x = new Tensor<float>(new[] { 2 });
            x[i % 2] = 1f;
            var y = new Tensor<float>(new[] { 2 });
            y[i % 2] = 1f;
            return (x, y);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task FailedCrossValidation_FailsTheBuildAndSaysHowToGoOnWithoutIt()
    {
        var failure = new InvalidOperationException(Reason);
        var validator = new Mock<ICrossValidator<double, Matrix<double>, Vector<double>>>();
        validator.Setup(v => v.Validate(
                It.IsAny<IFullModel<double, Matrix<double>, Vector<double>>>(), It.IsAny<Matrix<double>>(),
                It.IsAny<Vector<double>>(), It.IsAny<IOptimizer<double, Matrix<double>, Vector<double>>>()))
            .Throws(failure);

        var model = new RidgeRegression<double>();
        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() => Builder()
            .ConfigureModel(model)
            .ConfigureOptimizer(new NormalOptimizer<double, Matrix<double>, Vector<double>>(model))
            .ConfigureCrossValidation(validator.Object)
            .BuildAsync());

        Assert.Same(failure, thrown.InnerException);
        Assert.Contains(Reason, thrown.Message);
        Assert.Contains("remove ConfigureCrossValidation", thrown.Message);
    }

    // Two folds, the second training on a row that does not exist.
    private sealed class BrokenSecondFold : CrossValidatorBase<double, Matrix<double>, Vector<double>>
    {
        public BrokenSecondFold() : base(new CrossValidationOptions()) { }

        public override CrossValidationResult<double, Matrix<double>, Vector<double>> Validate(
            IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> X, Vector<double> y,
            IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
            TrainingRowData<double, Matrix<double>, Vector<double>>? rowData = null)
        {
            int held = X.Rows / 3;
            return PerformCrossValidation(model, X, y, new[]
            {
                (Enumerable.Range(held, X.Rows - held).ToArray(), Enumerable.Range(0, held).ToArray()),
                (new[] { -1 }, Enumerable.Range(0, held).ToArray()),
            }, optimizer, rowData);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, "BrokenSecondFold failed in fold 2:")]
    [InlineData(true, "NestedCrossValidator failed in outer fold 1, inner fold 2:")]
    public async Task FailedFold_IsNamed(bool nested, string expected)
    {
        ICrossValidator<double, Matrix<double>, Vector<double>> validator = new BrokenSecondFold();
        if (nested)
        {
            validator = new NestedCrossValidator<double, Matrix<double>, Vector<double>>(
                new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(new CrossValidationOptions { NumberOfFolds = 2 }),
                validator,
                inner => inner.FoldResults[0].Model ?? throw new InvalidOperationException("No model."));
        }

        var model = new RidgeRegression<double>();
        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() => Builder()
            .ConfigureModel(model)
            .ConfigureOptimizer(new NormalOptimizer<double, Matrix<double>, Vector<double>>(model))
            .ConfigureCrossValidation(validator)
            .BuildAsync());

        Assert.Contains(expected, thrown.Message);
        Assert.NotNull(thrown.InnerException);
    }

    [Theory(Timeout = 120000)]
    [InlineData(typeof(InvalidOperationException))]
    [InlineData(typeof(ArgumentException))]
    [InlineData(typeof(System.IO.IOException))]
    public async Task FailedInnerSplit_FailsTheBuild_InsteadOfValidatingOnTheTestRows(Type exceptionType)
    {
        var failure = (Exception)Activator.CreateInstance(exceptionType, Reason)!;
        var thrown = await Assert.ThrowsAsync(exceptionType, () => Builder()
            .ConfigureDataSplitter(new OuterOnlySplitter(failure, trainRows: 40))
            .BuildAsync());

        Assert.Same(failure, thrown);
    }

    private sealed partial class PartitionProbe : NormalOptimizer<double, Matrix<double>, Vector<double>>
    {
        public PartitionProbe(IFullModel<double, Matrix<double>, Vector<double>> model) : base(model) { }

        public (int Train, int Validation, int Test) Counts { get; private set; }

        public override OptimizationResult<double, Matrix<double>, Vector<double>> Optimize(
            OptimizationInputData<double, Matrix<double>, Vector<double>> inputData)
        {
            Counts = (inputData.XTrain.Rows, inputData.XValidation.Rows, inputData.XTest.Rows);
            Assert.Equal(inputData.XTrain.Columns, inputData.XValidation.Columns);
            Assert.Equal(inputData.XTrain.Columns, inputData.XTest.Columns);
            Assert.Equal(0, inputData.YValidation.Length);
            Assert.Equal(Counts.Test, inputData.YTest.Length);
            return base.Optimize(inputData);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, 3, 57)]
    [InlineData(true, 40, 20)]
    public async Task CannotSplitAgain_ReportsMissingValidationAndPreservesTestRows(bool grouped, int train, int test)
    {
        // The groups describe the full data. They cannot be reused as labels for its 40-row training subset.
        IDataSplitter<double> splitter = grouped
            ? new AiDotNet.Preprocessing.DataPreparation.Splitting.GroupBased.GroupKFoldSplitter<double>(
                Enumerable.Range(0, 60).Select(i => i / 10).ToArray(), k: 3, shuffle: false)
            : new OuterOnlySplitter(null, trainRows: 3);
        var (x, y) = Data();
        var model = new RidgeRegression<double>();
        var optimizer = new PartitionProbe(model);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataSplitter(splitter)
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .BuildAsync();

        Assert.Equal((train, 0, test), optimizer.Counts);
        Assert.Contains(result.TrainingNotices, n => n.StartsWith("Validation unavailable", StringComparison.Ordinal));
        Assert.NotNull(result.OptimizationResult.ValidationResult.NoScoreReason);
        Assert.Null(result.OptimizationResult.TrainingResult.NoScoreReason);
    }

    [Fact(Timeout = 120000)]
    public async Task EmptyValidation_MatchesTheExpandedTrainingFeatures()
    {
        var (x, y) = Data();
        var model = new RidgeRegression<double>();
        var optimizer = new PartitionProbe(model);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataSplitter(new OuterOnlySplitter(null, trainRows: 40))
            .ConfigurePreprocessing(new AiDotNet.Preprocessing.FeatureGeneration.PolynomialFeatures<double>(
                degree: 2, includeBias: false))
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .BuildAsync();

        Assert.Equal((40, 0, 20), optimizer.Counts);
        Assert.Equal(5, result.OptimizationResult.TrainingResult.X.Columns);
        Assert.NotNull(result.OptimizationResult.ValidationResult.NoScoreReason);
    }

    [Fact(Timeout = 120000)]
    public async Task RowWeights_CannotSplitAgain_OnlyScoresTrainingAndTest()
    {
        var (x, y) = Data();
        var weights = new TrainingRowData<double, Matrix<double>, Vector<double>>
        {
            SampleWeights = new Vector<double>(Enumerable.Repeat(1.0, x.Rows).ToArray())
        };
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureDataSplitter(new OuterOnlySplitter(null, trainRows: 40))
            .BuildAsync(x, y, weights);

        Assert.Contains(result.TrainingNotices, n => n.StartsWith("Validation unavailable", StringComparison.Ordinal));
        Assert.Equal(40, result.OptimizationResult.TrainingResult.X.Rows);
        Assert.Equal(20, result.OptimizationResult.TestResult.X.Rows);
        Assert.NotNull(result.OptimizationResult.ValidationResult.NoScoreReason);
    }

    [Fact(Timeout = 120000)]
    public async Task TensorInnerSplit_PropagatesCustomSplitterFailures()
    {
        var failure = new InvalidOperationException(Reason);
        var x = new Tensor<double>(new[] { 60, 2 });
        using var network = new FeedForwardNeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2,
                layers: new List<ILayer<double>>
                {
                    new InputLayer<double>(2),
                    new DenseLayer<double>(2, activationFunction: new IdentityActivation<double>())
                }));
        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(network)
                .ConfigureDataSplitter(new OuterOnlySplitter(failure, trainRows: 40))
                .ConfigureDataLoader(DataLoaders.FromTensors(x, x))
                .BuildAsync());
        Assert.Same(failure, thrown);
    }

    [Fact(Timeout = 120000)]
    public async Task PretrainingThatCannotRun_FailsTheBuild()
    {
        // The built-in pretraining needs tensors; the matrix model used to be trained without it and without a word.
        var method = new Mock<ISelfSupervisedLearningMethod<double>>();

        var thrown = await Assert.ThrowsAsync<NotSupportedException>(() => Builder()
            .ConfigureSelfSupervisedLearningMethod(method.Object)
            .BuildAsync());

        Assert.Contains("requires Tensor inputs", thrown.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task FailedReport_IsNamedInTheNotices_AndTheModelWorks()
    {
        var result = await Builder()
            .ConfigureSimilarityMetric(FailingMetric(new InvalidOperationException(Reason)).Object)
            .BuildAsync();

        string notice = Assert.Single(result.TrainingNotices, n => n.StartsWith("The configured metric is missing", StringComparison.Ordinal));
        Assert.Contains(nameof(InvalidOperationException), notice);
        Assert.Contains(Reason, notice);
        var (x, y) = Data();
        Assert.InRange(result.Predict(x)[5], y[5] - 0.5, y[5] + 0.5);
    }

    [Fact(Timeout = 120000)]
    public async Task SecondBuild_DoesNotRepeatTheNoticesOfTheFirst()
    {
        bool fail = true;
        var metric = new Mock<ISimilarityMetric<double>>();
        metric.Setup(m => m.Calculate(It.IsAny<Vector<double>>(), It.IsAny<Vector<double>>()))
            .Returns(() => fail ? throw new InvalidOperationException(Reason) : 1.0);
        var builder = Builder().ConfigureSimilarityMetric(metric.Object);

        var first = await builder.BuildAsync();
        fail = false;
        var second = await builder.BuildAsync();

        Assert.Contains(first.TrainingNotices, n => n.Contains(Reason));
        Assert.DoesNotContain(second.TrainingNotices, n => n.Contains(Reason));
    }

    /// <summary>A monitor whose check for issues fails every time.</summary>
    private sealed class FailingCheckMonitor : TrainingMonitor<double>
    {
        public int Checks { get; private set; }

        public override List<string> CheckForIssues(string sessionId)
        {
            Checks++;
            throw new InvalidOperationException(Reason);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task FailedMonitorCheck_IsReportedOnce_HoweverManyEpochsRan()
    {
        var monitor = new FailingCheckMonitor();
        var model = new RidgeRegression<double>();

        var result = await Builder()
            .ConfigureModel(model)
            .ConfigureOptimizer(new NormalOptimizer<double, Matrix<double>, Vector<double>>(
                model, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 3 }))
            .ConfigureTrainingMonitor(monitor)
            .BuildAsync();

        Assert.True(monitor.Checks > 0, "the monitor was never asked");
        Assert.Single(result.TrainingNotices, n => n.Contains("check for issues is missing"));
    }

    [Fact(Timeout = 120000)]
    public async Task CancellationInAReport_PassesThrough()
    {
        await Assert.ThrowsAsync<OperationCanceledException>(() => Builder()
            .ConfigureSimilarityMetric(FailingMetric(new OperationCanceledException()).Object)
            .BuildAsync());
    }

    [Fact(Timeout = 120000)]
    public async Task CancellationInAStep_PassesThrough()
    {
        await Assert.ThrowsAsync<OperationCanceledException>(() => Builder()
            .ConfigureQuantization(
                FailingQuantizer<double, Matrix<double>, Vector<double>>(new OperationCanceledException()).Object)
            .BuildAsync());
    }
}
