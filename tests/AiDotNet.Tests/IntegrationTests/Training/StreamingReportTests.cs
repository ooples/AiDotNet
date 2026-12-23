using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.AdversarialRobustness.Attacks;
using AiDotNet.AdversarialRobustness.CertifiedRobustness;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.DistributedTraining;
using AiDotNet.DriftDetection;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.RetrievalAugmentedGeneration.VectorSearch;
using AiDotNet.Tensors.LinearAlgebra;
using Moq;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>The reports of a streaming build, which are made from a sample of rows.</summary>
public class StreamingReportTests
{
    private const int TrainingRows = 120, ValidationRows = 50;

    /// <summary>
    /// Row i has the features i / 1000 and 1 and the target i, so a target names its row; validation rows start at 1000.
    /// </summary>
    private static StreamingDataLoader<double, Matrix<double>, Vector<double>> Loader(int rows, int first) => new(
        rows,
        (i, _) =>
        {
            var x = new Matrix<double>(1, 2);
            x[0, 0] = (first + i) / 1000.0;
            x[0, 1] = 1;
            return Task.FromResult((x, new Vector<double>(new[] { first + i + 0.0 })));
        },
        batchSize: 8);

    private static IAiModelBuilder<double, Matrix<double>, Vector<double>> Builder(
        bool validates, Action<StreamingTrainingOptions<double, Matrix<double>, Vector<double>>>? configure = null)
    {
        var options = new StreamingTrainingOptions<double, Matrix<double>, Vector<double>> { Seed = 3, MaxSteps = 15 };
        if (validates) options.ValidationLoader = Loader(ValidationRows, 1000);
        configure?.Invoke(options);
        var model = new MultipleRegression<double>();
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.1 }));
        return new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(Loader(TrainingRows, 0), options);
    }

    /// <summary>A metric that records the targets it was given.</summary>
    private static Mock<ISimilarityMetric<double>> Metric(List<double[]> targets)
    {
        var metric = new Mock<ISimilarityMetric<double>>();
        metric.Setup(m => m.Calculate(It.IsAny<Vector<double>>(), It.IsAny<Vector<double>>()))
            .Returns((Vector<double> _, Vector<double> actual) =>
            {
                targets.Add(actual.ToArray());
                return 0.5;
            });
        return metric;
    }

    private static string[] NoticesAbout(AiModelResult<double, Matrix<double>, Vector<double>> result, string text)
        => result.TrainingNotices.Where(notice => notice.Contains(text)).ToArray();

    [Theory(Timeout = 120000)]
    [InlineData(1000, null, 50)]
    [InlineData(20, null, 20)]
    [InlineData(20, 7, 7)]
    [InlineData(0, 7, 7)]
    [InlineData(5, 30, 30)]
    public async Task Metrics_UseTheFirstValidationRows(int samples, int? ownSamples, int expected)
    {
        var targets = new List<double[]>();

        var result = await Builder(true, options =>
        {
            options.ReportSamples = samples;
            if (ownSamples is int own) options.ReportSamplesPerReport[BuildReport.Metrics] = own;
        }).ConfigureSimilarityMetric(Metric(targets).Object).BuildAsync();

        Assert.Equal(Enumerable.Range(1000, expected).Select(i => (double)i), Assert.Single(targets));
        Assert.Equal(0.5, Assert.Single(result.ConfiguredMetrics).Value);
        Assert.Empty(NoticesAbout(result, "eport"));
    }

    [Fact(Timeout = 120000)]
    public async Task WithoutValidation_AMetricUsesRandomTrainingRows_AndSaysSo()
    {
        List<double[]> first = new(), second = new();
        var result = await Builder(false, options => options.ReportSamples = 10)
            .ConfigureSimilarityMetric(Metric(first).Object).BuildAsync();
        await Builder(false, options => options.ReportSamples = 10).ConfigureSimilarityMetric(Metric(second).Object).BuildAsync();

        var rows = Assert.Single(first);
        Assert.Equal(10, rows.Distinct().Count());
        Assert.All(rows, row => Assert.InRange(row, 0, TrainingRows - 1));
        Assert.True(rows.Max() > 40, "ten random rows of 120 are not all among the first 40");
        Assert.Equal(rows, Assert.Single(second)); // the seed decides
        Assert.Contains("training rows", Assert.Single(NoticesAbout(result, "ValidationLoader")));
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ZeroRows_TurnAReportOff_WithANotice(bool forThisReportOnly)
    {
        var targets = new List<double[]>();

        var result = await Builder(true, options =>
        {
            if (forThisReportOnly) options.ReportSamplesPerReport[BuildReport.Metrics] = 0;
            else options.ReportSamples = 0;
        }).ConfigureSimilarityMetric(Metric(targets).Object).BuildAsync();

        Assert.Empty(targets);
        Assert.Empty(result.ConfiguredMetrics);
        Assert.Contains("number of rows is 0", Assert.Single(NoticesAbout(result, "Metrics")));
    }

    [Fact(Timeout = 120000)]
    public async Task Drift_ComparesValidationRowsWithTrainingRows()
    {
        var result = await Builder(true).ConfigureDriftDetection(new DDMDriftDetector<double>()).BuildAsync();
        Assert.NotNull(result.DriftReport);

        var without = await Builder(false).ConfigureDriftDetection(new DDMDriftDetector<double>()).BuildAsync();
        Assert.Null(without.DriftReport);
        Assert.Contains("ValidationLoader", Assert.Single(NoticesAbout(without, "Drift")));
    }

    private sealed class FixedExplainer : IModelExplainer<double>, IGlobalAttributionExplainer<double>
    {
        public int Rows { get; private set; }
        public string MethodName => "fixed";
        public bool SupportsLocalExplanations => false;
        public bool SupportsGlobalExplanations => true;

        public Vector<double> ComputeGlobalAttributions(Matrix<double> data)
        {
            Rows = data.Rows;
            return new Vector<double>(new[] { 1.0, 0.0 });
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheOtherReports_AreMadeFromTheSampleToo(bool validates)
    {
        var explainer = new FixedExplainer();
        var result = await Builder(validates, options =>
            {
                options.ReportSamples = 40;
                options.ReportSamplesPerReport[BuildReport.Explanation] = 25;
            })
            .ConfigureModelExplainer(explainer)
            .ConfigureTimeSeriesDecomposition(new AdditiveDecomposition<double>(new Vector<double>(new double[8])))
            .ConfigureAdversarialAttack(new FGSMAttack<double, Matrix<double>, Vector<double>>(
                new AdversarialAttackOptions<double> { Epsilon = 0.1 }))
            .ConfigureCertifiedDefense(new RandomizedSmoothing<double, Matrix<double>, Vector<double>>(
                new CertifiedDefenseOptions<double> { NumSamples = 20 }))
            .BuildAsync();

        Assert.Equal(25, explainer.Rows);
        Assert.NotNull(result.ExplanationFaithfulness);
        Assert.NotNull(result.AdversarialRobustness);
        Assert.NotNull(result.CertifiedRobustness);
        Assert.Equal(validates, result.TimeSeriesDecomposition is not null);
        if (validates) Assert.Equal(DecompositionAnalysisSource.TargetSeries, result.TimeSeriesDecomposition?.AnalyzedSeries);
        else Assert.Contains("consecutive rows", Assert.Single(NoticesAbout(result, "TimeSeriesDecomposition")));
    }

    [Fact(Timeout = 120000)]
    public async Task AFailedReport_StopsTheBuild_WhenAsked()
    {
        var metric = new Mock<ISimilarityMetric<double>>();
        metric.Setup(m => m.Calculate(It.IsAny<Vector<double>>(), It.IsAny<Vector<double>>()))
            .Throws(new InvalidOperationException("no metric today"));

        var thrown = await Assert.ThrowsAsync<ReportFailedException<double, Matrix<double>, Vector<double>>>(
            () => Builder(true).ConfigureSimilarityMetric(metric.Object).ConfigureReportFailures().BuildAsync());

        Assert.Equal(BuildReport.Metrics, thrown.Report);
        Assert.NotNull(thrown.Result);
    }

    [Theory(Timeout = 120000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.FSDP)]
    public async Task InADistributedRun_TheFirstProcessMakesTheReports(DistributedStrategy strategy)
    {
        string session = "stream_reports_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2).Select(rank => new InMemoryCommunicationBackend<double>(rank, 2, session)).ToArray();
        var targets = new[] { new List<double[]>(), new List<double[]>() };
        try
        {
            var results = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() => Builder(true)
                .ConfigureSimilarityMetric(Metric(targets[rank]).Object)
                .ConfigureGpuAcceleration(new GpuAccelerationConfig
                {
                    DeviceType = GpuDeviceType.CPU,
                    UsageLevel = GpuUsageLevel.AlwaysCpu,
                })
                .ConfigureDistributedTraining(backends[rank], strategy)
                .BuildAsync())));

            Assert.Equal(ValidationRows, Assert.Single(targets[0]).Length);
            Assert.Empty(targets[1]);
            Assert.NotEmpty(results[0].ConfiguredMetrics);
            Assert.Contains("first process", Assert.Single(NoticesAbout(results[1], "Metrics")));
        }
        finally
        {
            foreach (var backend in backends)
                if (backend.IsInitialized) backend.Shutdown();
        }
    }

    [Fact]
    public void Options_AreCheckedAndCopied()
    {
        var options = new StreamingTrainingOptions<double, Matrix<double>, Vector<double>> { ReportSamples = 12 };
        Assert.Equal(1000, new StreamingTrainingOptions<double, Matrix<double>, Vector<double>>().ReportSamples);
        options.ReportSamplesPerReport[BuildReport.Drift] = 3;
        options.Validate();
        var copy = new StreamingTrainingOptions<double, Matrix<double>, Vector<double>>(options);
        options.ReportSamplesPerReport.Clear();
        Assert.Equal(12, copy.ReportSamples);
        Assert.Equal(3, copy.ReportSamplesPerReport[BuildReport.Drift]);

        options.ReportSamples = -1;
        Assert.Throws<ArgumentException>(options.Validate);
        options.ReportSamples = 1;
        foreach (var (report, rows) in new[]
        {
            (BuildReport.Drift, -1), (BuildReport.None, 1), (BuildReport.Drift | BuildReport.Metrics, 1),
            (BuildReport.All, 1), (BuildReport.ClusteringEvaluation, 1), (BuildReport.LossAttribution, 1),
        })
        {
            options.ReportSamplesPerReport = new Dictionary<BuildReport, int> { [report] = rows };
            Assert.Throws<ArgumentException>(options.Validate);
        }
    }
}
