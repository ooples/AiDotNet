using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.ActiveLearning.Interfaces;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.DriftDetection;
using AiDotNet.Enums;
using AiDotNet.Finance.Evaluation;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability;
using AiDotNet.LoRA;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Moq;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Training;

/// <content>Steps and reports that fail inside the library, one of each kind.</content>
public partial class BuilderFailedStepTests
{
    /// <summary>The library method inside which the failing models below throw; null when they work.</summary>
    private static string? s_failInside;

    private static void ThrowInsideTheChosenMethod()
    {
        if (s_failInside is { } method && Environment.StackTrace.Contains(method)) throw new InvalidOperationException(Reason);
    }

    private static async Task<TResult> FailingInside<TResult>(string method, Func<Task<TResult>> build)
    {
        s_failInside = method;
        try
        {
            return await build();
        }
        finally
        {
            s_failInside = null;
        }
    }

    private sealed partial class FailingRidge : RidgeRegression<double>
    {
        public override Vector<double> Predict(Matrix<double> input)
        {
            ThrowInsideTheChosenMethod();
            return base.Predict(input);
        }

        public override Vector<double> GetParameters()
        {
            ThrowInsideTheChosenMethod();
            return base.GetParameters();
        }

        public override Vector<double> ComputeGradients(
            Matrix<double> input, Vector<double> target, ILossFunction<double>? lossFunction = null)
            => throw new InvalidOperationException(Reason);
    }

    private sealed partial class FailingNetwork : NeuralNetwork<double>
    {
        public FailingNetwork(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        public override Tensor<double> Predict(Tensor<double> input)
        {
            ThrowInsideTheChosenMethod();
            return base.Predict(input);
        }
    }

    /// <summary>A layer that learns its input size from its first input, and never gets that far.</summary>
    private sealed class FailingLazyDense : DenseLayer<double>
    {
        public FailingLazyDense() : base(1) { }

        internal override bool TryDeclareShape() => false;

        protected override Tensor<double> ForwardTraced(Tensor<double> input)
        {
            ThrowInsideTheChosenMethod();
            return base.ForwardTraced(input);
        }
    }

    private static NeuralNetworkArchitecture<double> Architecture(params ILayer<double>[] layers) => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>(layers));

    private static (Tensor<double> X, Tensor<double> Y) TensorData()
    {
        var (x, y) = Data(20);
        var targets = new Tensor<double>(new[] { 20, 1 });
        for (int i = 0; i < 20; i++) targets[i, 0] = y[i];
        return (Tensor<double>.FromMatrix(x), targets);
    }

    private static void AssertNamed<TInput, TOutput>(AiModelResult<double, TInput, TOutput> result, string part)
        => Assert.Contains(result.TrainingNotices, n => n.StartsWith(part, StringComparison.Ordinal) && n.Contains(Reason));

    [Theory(Timeout = 120000)]
    [InlineData(UncertaintyQuantificationMethod.LaplaceApproximation)]
    [InlineData(UncertaintyQuantificationMethod.Swag)]
    public async Task FailedPosteriorFit_FailsTheBuildWithItsOwnException(UncertaintyQuantificationMethod method)
    {
        var (x, y) = Data(12);

        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() => Builder()
            .ConfigureModel(new FailingRidge())
            .ConfigureUncertaintyQuantification(
                new UncertaintyQuantificationOptions { Method = method, RandomSeed = 1 },
                UncertaintyCalibrationData<Matrix<double>, Vector<double>>.ForRegression(x, y))
            .BuildAsync());

        Assert.Equal(Reason, thrown.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task FailedCalibration_FailsTheBuildWithItsOwnException()
    {
        var failure = new InvalidOperationException(Reason);
        var quantizer = new Mock<IQuantizer<double, Matrix<double>, Vector<double>>>();
        quantizer.Setup(q => q.Configuration).Returns(new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            CalibrationMethod = CalibrationMethod.MinMax,
        });
        quantizer.Setup(q => q.BitWidth).Returns(8);
        quantizer.Setup(q => q.Calibrate(
                It.IsAny<IFullModel<double, Matrix<double>, Vector<double>>>(), It.IsAny<IEnumerable<Matrix<double>>>()))
            .Throws(failure);

        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Builder().ConfigureQuantization(quantizer.Object).BuildAsync());

        Assert.Same(failure, thrown);
    }

    [Fact(Timeout = 120000)]
    public async Task LoRATargetWithoutAKnownShape_FailsTheBuild_InsteadOfGettingNoAdapter()
    {
        var (x, y) = TensorData();
        var model = new NeuralNetwork<double>(Architecture(new FailingLazyDense()));

        var thrown = await Assert.ThrowsAnyAsync<Exception>(() => FailingInside("LoRA", () =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureLoRA(new DefaultLoRAConfiguration<double>(rank: 1))
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .BuildAsync()));

        // The network may add its own context around a layer's error.
        Assert.Contains(Reason, thrown.ToString());
    }

    [Fact(Timeout = 120000)]
    public async Task FailedClusteringEvaluation_IsReported()
    {
        var metric = new Mock<IClusterMetric<double>>();
        metric.Setup(m => m.Name).Returns("failing");
        metric.Setup(m => m.Compute(It.IsAny<Matrix<double>>(), It.IsAny<Vector<double>>()))
            .Throws(new InvalidOperationException(Reason));

        var result = await Builder()
            .ConfigureModel(new KMeans<double>(new KMeansOptions<double> { NumClusters = 2, Seed = 42 }))
            .ConfigureClusterMetric(metric.Object)
            .BuildAsync();

        AssertNamed(result, "The clustering evaluation");
    }

    [Theory(Timeout = 120000)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public async Task OneFailingClusterMetric_StopsTheBuild_UnlessTryingAgainHelps(int failures, bool succeeds)
    {
        int calls = 0;
        var metric = new Mock<IClusterMetric<double>>();
        metric.Setup(m => m.Name).Returns("failing");
        metric.Setup(m => m.Compute(It.IsAny<Matrix<double>>(), It.IsAny<Vector<double>>()))
            .Returns(() => ++calls <= failures ? throw new InvalidOperationException(Reason) : 0.25);
        var builder = Builder()
            .ConfigureModel(new KMeans<double>(new KMeansOptions<double> { NumClusters = 2, Seed = 42 }))
            .ConfigureClusterMetric(metric.Object)
            .ConfigureReportFailures(new ReportFailureOptions { Handler = new Handler(_ => ReportFailureAction.Retry), MaxRetries = 1 });

        if (succeeds)
        {
            var result = await builder.BuildAsync();
            Assert.Equal(0.25, result.ConfiguredMetrics["failing"]);
            Assert.DoesNotContain(result.TrainingNotices, notice => notice.Contains(Reason));
            return;
        }

        var thrown = await Stopped(builder);
        Assert.Equal(BuildReport.ClusteringEvaluation, thrown.Report);
        Assert.Equal(Reason, thrown.InnerException?.Message);
        Assert.NotNull(thrown.Result?.ClusteringEvaluation); // the metrics that work are kept
    }

    [Fact(Timeout = 120000)]
    public async Task FailedFinancialEvaluation_IsReported()
    {
        var metric = new Mock<IFinancialMetric<double>>();
        metric.Setup(m => m.Name).Returns("failing");
        metric.Setup(m => m.Compute(It.IsAny<IReadOnlyList<double>>(), It.IsAny<IReadOnlyList<double>>()))
            .Throws(new InvalidOperationException(Reason));
        var (x, y) = Data(120);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new ARModel<double>(new ARModelOptions<double> { AROrder = 3 }))
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureFinancialMetric(metric.Object)
            .BuildAsync();

        AssertNamed(result, "The financial evaluation");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedDriftReport_IsReported()
    {
        var detector = new Mock<AiDotNet.DriftDetection.IDriftDetector<double>>();
        detector.Setup(d => d.AddObservation(It.IsAny<double>())).Throws(new InvalidOperationException(Reason));

        AssertNamed(await Builder().ConfigureDriftDetection(detector.Object).BuildAsync(), "The drift report");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedActiveLearningSelection_IsReported()
    {
        var strategy = new Mock<IActiveLearningStrategy<double>>();
        strategy.Setup(s => s.ComputeInformativenessScores(
                It.IsAny<IFullModel<double, Tensor<double>, Tensor<double>>>(), It.IsAny<Tensor<double>>()))
            .Throws(new InvalidOperationException(Reason));
        var (x, y) = TensorData();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new NeuralNetwork<double>(Architecture(new DenseLayer<double>(1))))
            .ConfigureActiveLearning(strategy.Object, unlabeledPool: x, batchSize: 2)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        AssertNamed(result, "The active-learning selection");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedQueryStrategySelection_IsReported()
    {
        var strategy = new Mock<IQueryStrategy<double, Matrix<double>, Vector<double>>>();
        strategy.Setup(s => s.ComputeScores(
                It.IsAny<IFullModel<double, Matrix<double>, Vector<double>>>(),
                It.IsAny<IDataset<double, Matrix<double>, Vector<double>>>()))
            .Throws(new InvalidOperationException(Reason));
        var pool = new[] { Data(1).X, Data(1).X };

        AssertNamed(
            await Builder().ConfigureQueryStrategy(strategy.Object, pool, batchSize: 1).BuildAsync(),
            "The query-strategy selection");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedCompressionPoint_IsReported()
    {
        var strategy = new Mock<IModelCompressionStrategy<double>>();
        strategy.Setup(s => s.Compress(It.IsAny<Vector<double>>())).Throws(new InvalidOperationException(Reason));

        AssertNamed(
            await Builder().ConfigureModelCompressionStrategy(strategy.Object).BuildAsync(),
            "The point for 100 % of the weights");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedDecompositionReport_IsReported()
    {
        var decomposition = new Mock<ITimeSeriesDecomposition<double>>();
        decomposition.Setup(d => d.TimeSeries).Throws(new InvalidOperationException(Reason));

        AssertNamed(
            await Builder().ConfigureTimeSeriesDecomposition(decomposition.Object).BuildAsync(),
            "The time-series decomposition report");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedExplanationReport_IsReported()
    {
        var explainer = new Mock<IModelExplainer<double>>();
        explainer.Setup(e => e.MethodName).Returns("failing");
        explainer.As<IGlobalAttributionExplainer<double>>()
            .Setup(e => e.ComputeGlobalAttributions(It.IsAny<Matrix<double>>()))
            .Throws(new InvalidOperationException(Reason));

        AssertNamed(
            await Builder().ConfigureModelExplainer(explainer.Object).BuildAsync(),
            "The explanation faithfulness report");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedAttack_IsReported()
    {
        var attack = new Mock<IAdversarialAttack<double, Matrix<double>, Vector<double>>>();
        attack.Setup(a => a.GetOptions()).Returns(new AdversarialAttackOptions<double> { Epsilon = 0.1 });
        attack.Setup(a => a.GenerateAdversarialBatch(
                It.IsAny<Matrix<double>[]>(), It.IsAny<Vector<double>[]>(),
                It.IsAny<IFullModel<double, Matrix<double>, Vector<double>>>()))
            .Throws(new InvalidOperationException(Reason));

        AssertNamed(await Builder().ConfigureAdversarialAttack(attack.Object).BuildAsync(), "The attack ");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedCertification_IsReported()
    {
        var defense = new Mock<ICertifiedDefense<double, Matrix<double>, Vector<double>>>();
        defense.Setup(d => d.GetOptions()).Returns(new CertifiedDefenseOptions<double>());
        defense.Setup(d => d.EvaluateCertifiedAccuracy(
                It.IsAny<Matrix<double>[]>(), It.IsAny<Vector<double>[]>(),
                It.IsAny<IFullModel<double, Matrix<double>, Vector<double>>>(), It.IsAny<double>()))
            .Throws(new InvalidOperationException(Reason));

        AssertNamed(
            await Builder().ConfigureCertifiedDefense(defense.Object).BuildAsync(), "The certified robustness report");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedContinualRetentionReport_IsReported()
    {
        var (x, y) = TensorData();

        var result = await FailingInside("EvaluateAllTasks", () =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(new FailingNetwork(Architecture(new DenseLayer<double>(1))))
                .ConfigureContinualLearning()
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .BuildAsync());

        AssertNamed(result, "The continual-learning retention report");
        Assert.NotNull(result.ContinualLearningResult);
    }

    [Fact(Timeout = 120000)]
    public async Task FailedLossAttribution_IsReported()
    {
        var result = await FailingInside("ComputeLossAttribution", () => Builder()
            .ConfigureModel(new FailingRidge())
            .ConfigureProfiling(new ProfilingConfig
            {
                Enabled = true,
                EnableLossAttribution = true,
                EnableWeightEntropyCalorimeter = true,
            })
            .BuildAsync());

        AssertNamed(result, "The loss attribution");
    }

    [Fact(Timeout = 120000)]
    public async Task FailedQuantizationRetentionReport_IsReported_AndTheQuantizedModelStays()
    {
        var quantizer = new Mock<IQuantizer<double, Matrix<double>, Vector<double>>>();
        quantizer.Setup(q => q.Configuration).Returns(new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            CalibrationMethod = CalibrationMethod.None,
            EnableRetentionDiagnostics = true,
        });
        double[]? converted = null;
        quantizer.Setup(q => q.BitWidth).Returns(8);
        quantizer.Setup(q => q.Quantize(
                It.IsAny<IFullModel<double, Matrix<double>, Vector<double>>>(), It.IsAny<QuantizationConfiguration>()))
            .Returns((IFullModel<double, Matrix<double>, Vector<double>> model, QuantizationConfiguration _) =>
            {
                // Coefficients of its own, so a build that kept the trained model would show.
                var parameters = model.GetParameters();
                converted = new double[parameters.Length];
                for (int i = 0; i < parameters.Length; i++) converted[i] = Math.Round(parameters[i] * 4) / 4 + 0.5;
                // In place: the converted model stays a FailingRidge, so the report after it still fails.
                model.SetParameters(new Vector<double>(converted));
                return model;
            });

        var result = await FailingInside("QuantizationRetentionAnalyzer", () => Builder()
            .ConfigureModel(new FailingRidge())
            .ConfigureQuantization(quantizer.Object)
            .BuildAsync());

        AssertNamed(result, "The quantization retention report");
        Assert.NotNull(result.QuantizationInfo);
        var returned = Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(result.Model);
        Assert.Equal(Assert.IsType<double[]>(converted), returned.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task FailedDataVersionLink_IsReported()
    {
        var versions = new Mock<IDataVersionControl<double>>();
        versions.Setup(v => v.LinkDatasetToRun(
                It.IsAny<string>(), It.IsAny<string>(), It.IsAny<string>(), It.IsAny<string?>()))
            .Throws(new InvalidOperationException(Reason));
        var run = new Mock<IExperimentRun<double>>();
        run.Setup(r => r.RunId).Returns("run-1");
        var tracker = new Mock<IExperimentTracker<double>>();
        tracker.Setup(t => t.CreateExperiment(It.IsAny<string>(), It.IsAny<string?>(), It.IsAny<Dictionary<string, string>?>()))
            .Returns("experiment-1");
        tracker.Setup(t => t.StartRun(It.IsAny<string>(), It.IsAny<string?>(), It.IsAny<Dictionary<string, string>?>()))
            .Returns(run.Object);

        AssertNamed(
            await Builder().ConfigureDataVersionControl(versions.Object).ConfigureExperimentTracker(tracker.Object).BuildAsync(),
            "The link from the data version to the experiment run");
    }
}
