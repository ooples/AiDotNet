using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TrainingMonitoring;
using Xunit;
using Stopped = AiDotNet.Exceptions.ReportFailedException<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <content>What is returned when a report ends training early.</content>
public sealed partial class ReturnedEpochTests
{
    /// <summary>A monitor that does what the test says when it is asked for issues.</summary>
    private sealed class ScriptedMonitor : TrainingMonitor<float>
    {
        private readonly Func<List<string>> _check;

        public ScriptedMonitor(Func<List<string>> check) => _check = check;

        public override List<string> CheckForIssues(string sessionId) => _check();
    }

    private sealed class StopNow : IReportFailureHandler
    {
        public ReportFailureAction OnReportFailed(BuildReport report, Exception exception, int attempts)
            => ReportFailureAction.StopNow;
    }

    /// <param name="everyNSteps">0 checks at the end of an epoch only.</param>
    [Theory(Timeout = 120000)]
    [InlineData(false, 0)]
    [InlineData(false, 2)]
    [InlineData(true, 0)]
    [InlineData(true, 2)]
    public async Task StopNowInAWorseEpoch_ReturnsTheBestOne(bool streaming, int everyNSteps)
    {
        const int before = GoodEpochs + 1; // the last epochs before the failure are already ruined
        int stepsPerEpoch = streaming ? Rows / 8 : TrainRows / BatchSize;
        var own = Optimizer(Epochs, diverges: true);
        var network = new PlainNetwork(own);
        var outputs = new List<float[]>();
        var monitor = new ScriptedMonitor(() =>
            (everyNSteps == 0 ? outputs.Count >= before : own.CurrentStep > before * stepsPerEpoch)
            ? throw new InvalidOperationException("the check failed")
            : new List<string>());

        var thrown = await Assert.ThrowsAsync<Stopped>(() => Build(((Builder)new Builder().ConfigureModel(network))
            .ConfigureTrainingMonitor(monitor)
            .ConfigureTrainingCallback(_ => { outputs.Add(Outputs(network)); return true; })
            .ConfigureReportFailures(new ReportFailureOptions
            {
                Handler = new StopNow(),
                MonitorCheckEveryNSteps = everyNSteps,
            }), streaming));

        Assert.Equal(BuildReport.TrainingMonitorCheck, thrown.Report);
        Assert.False(thrown.TrainingCompleted);
        var result = thrown.Result ?? throw new InvalidOperationException("the result is lost");
        int returned = result.ReturnedEpoch ?? 0;
        Assert.InRange(returned, 1, GoodEpochs);
        Assert.Equal(outputs[returned - 1], Outputs(network));
        Assert.Contains(result.TrainingNotices, n => n.StartsWith("Training ended", StringComparison.Ordinal));
        if (everyNSteps == 0)
        {
            // The callback runs before the monitor's check, so the check of the epoch that fills the list fails.
            Assert.Equal(before * stepsPerEpoch, own.CurrentStep);
        }
        else
        {
            // Inside the next epoch: the first check after more than the finished epochs' steps.
            Assert.InRange(own.CurrentStep, before * stepsPerEpoch + 1, (before + 1) * stepsPerEpoch - 1);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnIssueFoundBetweenTwoSteps_CutsTheEpochShort(bool streaming)
    {
        var own = Optimizer(epochs: 1);
        var network = new PlainNetwork(own);
        int checks = 0;
        var monitor = new ScriptedMonitor(() => ++checks == 2 ? new List<string> { "loss is stuck" } : new List<string>());

        var result = await Build(((Builder)new Builder().ConfigureModel(network))
            .ConfigureTrainingMonitor(monitor)
            .ConfigureReportFailures(new ReportFailureOptions { MonitorCheckEveryNSteps = 1 }), streaming);

        Assert.Equal(2, own.CurrentStep);
        Assert.Equal(2, checks);
        Assert.Contains(result.TrainingNotices, n => n.StartsWith("Training ended at step 2", StringComparison.Ordinal) && n.Contains("loss is stuck"));
    }

    [Theory(Timeout = 180000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task InDistributedStreaming_EveryProcessStopsAtTheSameEpoch_AndTheOthersThrowWhenAsked(bool allRanksThrow)
    {
        const int failing = 1;
        string environment = "stop-now-" + Guid.NewGuid().ToString("N");
        var epochs = new int[2];
        var backends = Enumerable.Range(0, 2)
            .Select(rank => new InMemoryCommunicationBackend<float>(rank, 2, environment)).ToArray();
        try
        {
            var errors = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() => Record.ExceptionAsync(() =>
            {
                var monitor = new ScriptedMonitor(() => rank == failing && epochs[rank] >= 2
                    ? throw new FormatException("the check failed")
                    : new List<string>());
                return Build(((Builder)new Builder().ConfigureModel(new PlainNetwork(Optimizer(Epochs))))
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .ConfigureTrainingMonitor(monitor)
                    .ConfigureTrainingCallback(_ => { epochs[rank]++; return true; })
                    .ConfigureReportFailures(new ReportFailureOptions
                    {
                        Handler = new StopNow(),
                        AllRanksThrow = allRanksThrow,
                    }), streaming: true);
            }))));

            Assert.Equal(new[] { 2, 2 }, epochs);
            var own = Assert.IsType<Stopped>(errors[failing]);
            Assert.IsType<FormatException>(own.InnerException);
            Assert.Equal(failing, own.FailedRank);
            if (!allRanksThrow)
            {
                Assert.Null(errors[0]);
                return;
            }

            var other = Assert.IsType<Stopped>(errors[0]);
            Assert.Equal(failing, other.FailedRank);
            Assert.Equal(BuildReport.TrainingMonitorCheck, other.Report);
            Assert.Equal("FormatException: the check failed", Assert.IsType<InvalidOperationException>(other.InnerException).Message);
            Assert.NotNull(other.Result);
        }
        finally
        {
            foreach (var backend in backends) backend.Shutdown();
        }
    }
}
