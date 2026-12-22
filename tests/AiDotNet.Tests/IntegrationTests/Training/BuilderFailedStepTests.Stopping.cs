using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.RetrievalAugmentedGeneration.VectorSearch;
using AiDotNet.Tensors.LinearAlgebra;
using Moq;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Training;

/// <content>Builds that <c>ConfigureReportFailures</c> stops.</content>
public partial class BuilderFailedStepTests
{
    private sealed class Handler : IReportFailureHandler
    {
        private readonly Func<int, ReportFailureAction> _answer;

        public Handler(Func<int, ReportFailureAction> answer) => _answer = answer;

        public List<(BuildReport Report, Exception Exception, int Attempts)> Calls { get; } = new();

        public ReportFailureAction OnReportFailed(BuildReport report, Exception exception, int attempts)
        {
            Calls.Add((report, exception, attempts));
            return _answer(attempts);
        }
    }

    private static Task<ReportFailedException<double, Matrix<double>, Vector<double>>> Stopped(
        IAiModelBuilder<double, Matrix<double>, Vector<double>> builder)
        => Assert.ThrowsAsync<ReportFailedException<double, Matrix<double>, Vector<double>>>(() => builder.BuildAsync());

    [Fact(Timeout = 120000)]
    public async Task StoppingOnAReport_KeepsTheTrainedModel_WhichCanBeSaved()
    {
        var failure = new InvalidOperationException(Reason);

        var thrown = await Stopped(Builder()
            .ConfigureSimilarityMetric(FailingMetric(failure).Object)
            .ConfigureReportFailures());

        Assert.Same(failure, thrown.InnerException);
        Assert.Equal(BuildReport.Metrics, thrown.Report);
        Assert.Equal(1, thrown.Attempts);
        Assert.Null(thrown.HandlerException);
        Assert.Null(thrown.FailedRank);
        Assert.True(thrown.TrainingCompleted);
        var result = thrown.Result ?? throw new InvalidOperationException("the result is lost");
        AssertNamed(result, "The configured metric");
        var x = Data().X;
        var expected = (await Builder().BuildAsync()).Predict(x);
        Assert.Equal(expected.ToArray(), result.Predict(x).ToArray());

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aidn");
        try
        {
            result.SaveModel(path);
            Assert.True(new FileInfo(path).Length > 0);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AReportThatIsNotNamed_OnlyGivesANotice_AndTheHandlerIsNotAsked()
    {
        var handler = new Handler(_ => ReportFailureAction.Stop);
        var detector = new Mock<AiDotNet.DriftDetection.IDriftDetector<double>>();

        var result = await Builder()
            .ConfigureSimilarityMetric(FailingMetric(new InvalidOperationException(Reason)).Object)
            .ConfigureDriftDetection(detector.Object)
            .ConfigureReportFailures(new ReportFailureOptions { StopOn = BuildReport.Drift, Handler = handler })
            .BuildAsync();

        AssertNamed(result, "The configured metric");
        Assert.DoesNotContain(handler.Calls, call => call.Report != BuildReport.Drift);
    }

    [Fact(Timeout = 120000)]
    public async Task NamingAReportThatIsNotConfigured_ThrowsBeforeTraining()
    {
        var thrown = await Assert.ThrowsAsync<InvalidOperationException>(() => Builder()
            .ConfigureReportFailures(new ReportFailureOptions { StopOn = BuildReport.Drift })
            .BuildAsync());

        Assert.Contains(nameof(BuildReport.Drift), thrown.Message);
        Assert.NotNull(await Builder().ConfigureReportFailures().BuildAsync()); // All asks for nothing by name
    }

    [Fact(Timeout = 120000)]
    public async Task Continue_GivesTheNotice()
    {
        var failure = new InvalidOperationException(Reason);
        var handler = new Handler(_ => ReportFailureAction.Continue);

        var result = await Builder()
            .ConfigureSimilarityMetric(FailingMetric(failure).Object)
            .ConfigureReportFailures(new ReportFailureOptions { Handler = handler })
            .BuildAsync();

        AssertNamed(result, "The configured metric");
        Assert.Equal((BuildReport.Metrics, failure, 1), Assert.Single(handler.Calls));
    }

    [Theory(Timeout = 120000)]
    [InlineData(2, true)]
    [InlineData(1, false)]
    [InlineData(0, false)]
    public async Task Retry_RunsTheReportAgain_UpToTheLimit(int maxRetries, bool succeeds)
    {
        int calls = 0;
        var metric = new Mock<ISimilarityMetric<double>>();
        metric.Setup(m => m.Calculate(It.IsAny<Vector<double>>(), It.IsAny<Vector<double>>()))
            .Returns(() => ++calls <= 2 ? throw new InvalidOperationException(Reason) : 1.0);
        var handler = new Handler(_ => ReportFailureAction.Retry);
        var builder = Builder().ConfigureSimilarityMetric(metric.Object)
            .ConfigureReportFailures(new ReportFailureOptions { Handler = handler, MaxRetries = maxRetries });

        if (succeeds)
        {
            var result = await builder.BuildAsync();
            Assert.DoesNotContain(result.TrainingNotices, n => n.Contains(Reason));
            Assert.NotEmpty(result.ConfiguredMetrics);
        }
        else
        {
            var thrown = await Stopped(builder);
            Assert.Equal(maxRetries + 1, thrown.Attempts);
        }

        Assert.Equal(succeeds ? new[] { 1, 2 } : Enumerable.Range(1, maxRetries + 1), handler.Calls.Select(c => c.Attempts));
    }

    [Fact(Timeout = 120000)]
    public async Task AHandlerThatThrows_DoesNotHideTheReportsError()
    {
        var failure = new InvalidOperationException(Reason);
        var own = new FormatException("the handler's error");

        var thrown = await Stopped(Builder()
            .ConfigureSimilarityMetric(FailingMetric(failure).Object)
            .ConfigureReportFailures(new ReportFailureOptions { Handler = new Handler(_ => throw own) }));

        Assert.Same(failure, thrown.InnerException);
        Assert.Same(own, thrown.HandlerException);
        Assert.NotNull(thrown.Result);
    }

    [Fact(Timeout = 120000)]
    public async Task ACancellationInTheHandler_PassesThrough()
        => await Assert.ThrowsAsync<OperationCanceledException>(() => Builder()
            .ConfigureSimilarityMetric(FailingMetric(new InvalidOperationException(Reason)).Object)
            .ConfigureReportFailures(new ReportFailureOptions
            {
                Handler = new Handler(_ => throw new OperationCanceledException()),
            })
            .BuildAsync());

    [Theory(Timeout = 120000)]
    [InlineData(ReportFailureAction.Stop, true)]
    [InlineData(ReportFailureAction.StopNow, false)]
    public async Task AfterTraining_StopNowSkipsTheRemainingReports_AndStopRunsThem(
        ReportFailureAction action, bool runsTheRest)
    {
        bool asked = false;
        var detector = new Mock<AiDotNet.DriftDetection.IDriftDetector<double>>();
        detector.Setup(d => d.AddObservation(It.IsAny<double>())).Callback(() => asked = true);

        var thrown = await Stopped(Builder()
            .ConfigureSimilarityMetric(FailingMetric(new InvalidOperationException(Reason)).Object)
            .ConfigureDriftDetection(detector.Object)
            .ConfigureReportFailures(new ReportFailureOptions { Handler = new Handler(_ => action) }));

        Assert.Equal(runsTheRest, asked);
        Assert.True(thrown.TrainingCompleted);
        Assert.Equal(
            !runsTheRest,
            thrown.Result?.TrainingNotices.Any(n => n.StartsWith("The drift report is missing: skipped", StringComparison.Ordinal)));
    }

    [Theory(Timeout = 120000)]
    [InlineData(ReportFailureAction.Stop, true)]
    [InlineData(ReportFailureAction.StopNow, false)]
    public async Task BeforeTraining_StopNowThrowsAtOnce_AndStopTrainsFirst(ReportFailureAction action, bool trains)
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

        var thrown = await Stopped(Builder()
            .ConfigureDataVersionControl(versions.Object)
            .ConfigureExperimentTracker(tracker.Object)
            .ConfigureReportFailures(new ReportFailureOptions { Handler = new Handler(_ => action) }));

        Assert.Equal(BuildReport.ExperimentRecord, thrown.Report);
        Assert.Equal(trains, thrown.TrainingCompleted);
        Assert.Equal(trains, thrown.Result is not null);
    }

    [Fact]
    public void WrongOptions_ThrowWhenTheyAreConfigured()
    {
        foreach (var options in new[]
        {
            new ReportFailureOptions { MaxRetries = -1 },
            new ReportFailureOptions { MonitorCheckEveryNSteps = -1 },
            new ReportFailureOptions { StopOn = (BuildReport)(1 << 20) },
        })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => Builder().ConfigureReportFailures(options));
        }
    }
}
