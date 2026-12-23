using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.ExceptionServices;
using System.Text;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;

namespace AiDotNet;

// What a build does when a report or audit fails. A step that changes the model or its scores isn't one of these: it
// fails the build with its own exception.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private ReportFailureOptions? _reportFailureOptions;

    // The state of the build in progress. The options are only in force during a build: loading a model attaches
    // diagnostics too, and has nobody to stop.
    private ReportFailureOptions? _activeReportOptions;
    private BuildReport _reportsRun;
    private ReportFailure? _reportFailure;
    private bool _skipsReports;
    private bool _trainingCutShort;
    private string? _stepStopReason;
    private DistributedTraining.ICommunicationBackend<T>? _reportBackend;

    private sealed record ReportFailure(
        BuildReport Report, Exception Exception, int Attempts, Exception? HandlerException, int? Rank);

    /// <summary>A report that doesn't cover the data or the model of this build.</summary>
    private sealed class ReportNotCoveredException : NotSupportedException
    {
        public ReportNotCoveredException(string message, Exception? innerException = null) : base(message, innerException) { }
    }

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureReportFailures(ReportFailureOptions? options = null)
    {
        options ??= new ReportFailureOptions();
        options.Validate();
        _reportFailureOptions = options;
        return this;
    }

    private void ResetReportFailures()
    {
        _reportsRun = BuildReport.None;
        _reportFailure = null;
        _skipsReports = false;
        _trainingCutShort = false;
        _stepStopReason = null;
    }

    private void StartReportFailures()
    {
        _reportBackend = null;
        if (_reportFailureOptions is not { } options) return;

        // The object stays the caller's, so it may have changed since it was configured.
        options.Validate();
        _activeReportOptions = options;
        if (options.StopOn == BuildReport.All) return;
        var missing = options.StopOn & ~(ConfiguredReports() | AutomaticReports());
        if (missing != BuildReport.None)
        {
            throw new InvalidOperationException(
                $"{nameof(ReportFailureOptions)}.{nameof(ReportFailureOptions.StopOn)} names {missing}, which this build doesn't " +
                "make: nothing is configured for it.");
        }
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildAndCheckReportsAsync(CancellationToken cancellationToken)
    {
        try
        {
            var result = await BuildCoreAsync(cancellationToken).ConfigureAwait(false);
            ReportWhatWasNotMade(result);
            if (_activeReportOptions is { AllRanksThrow: true }) ShareReportFailure();
            if (_reportFailure is { } failure) throw FailureOf(failure, result);
            return result;
        }
        finally
        {
            _activeReportOptions = null;
            _reportBackend = null;
        }
    }

    private ReportFailedException<T, TInput, TOutput> FailureOf(
        ReportFailure failure, AiModelResult<T, TInput, TOutput>? result)
        => new(failure.Report, failure.Exception, failure.Attempts, failure.HandlerException, failure.Rank, result,
            trainingCompleted: result is not null && !_trainingCutShort);

    /// <summary>The reports something was configured for.</summary>
    private BuildReport ConfiguredReports()
    {
        var reports = BuildReport.None;
        void Add(BuildReport report, bool configured)
        {
            if (configured) reports |= report;
        }

        Add(BuildReport.Metrics, _configuredRegressionMetric is not null || _configuredClassificationMetric is not null
            || _configuredDistanceMetric is not null || _configuredSimilarityMetric is not null);
        Add(BuildReport.ClusteringEvaluation, _configuredClusterMetric is not null || _configuredExternalClusterMetric is not null);
        Add(BuildReport.FinancialEvaluation, _configuredFinancialMetric is not null);
        Add(BuildReport.Drift, _configuredDriftDetector is not null);
        Add(BuildReport.ActiveLearning, _configuredActiveLearningStrategy is not null);
        Add(BuildReport.QueryStrategy, _configuredQueryStrategy is not null);
        Add(BuildReport.ModelCompression, _configuredModelCompressionStrategy is not null);
        Add(BuildReport.TimeSeriesDecomposition, _configuredTimeSeriesDecomposition is not null);
        Add(BuildReport.Explanation, _configuredModelExplainer is not null);
        Add(BuildReport.AdversarialRobustness, RobustnessAuditAttacks().Count > 0);
        Add(BuildReport.CertifiedRobustness, _configuredCertifiedDefense is not null);
        Add(BuildReport.ContinualRetention, _continualLearningEnabled);
        Add(BuildReport.LossAttribution, IsLossAttributionRequested);
        Add(BuildReport.QuantizationRetention, _quantizer is { Configuration: { EnableRetentionDiagnostics: true } config }
            && config.Mode is not (QuantizationMode.None or QuantizationMode.Float32));
        Add(BuildReport.TrainingMonitorCheck, _trainingMonitor is not null);
        Add(BuildReport.ExperimentRecord, _experimentTracker is not null && _dataVersionControl is not null);
        return reports;
    }

    /// <summary>The reports a build makes for its kind of model without being asked.</summary>
    private BuildReport AutomaticReports()
    {
        var reports = BuildReport.ExperimentRecord; // the hyperparameter record
        if (_model is Clustering.Base.ClusteringBase<T>) reports |= BuildReport.ClusteringEvaluation;
        if (_model is Finance.Interfaces.IFinancialModel<T> or ITimeSeriesModel<T>) reports |= BuildReport.FinancialEvaluation;
        if (ActiveRobustnessConfiguration is { IncludeRobustnessInEvaluation: true }) reports |= BuildReport.CertifiedRobustness;
        return reports;
    }

    /// <summary>
    /// Not every kind of training makes every report: a streaming build, for one, doesn't evaluate clusters. Whoever
    /// configured it is told.
    /// </summary>
    private void ReportWhatWasNotMade(AiModelResult<T, TInput, TOutput> result)
    {
        var missing = ConfiguredReports() & ~_reportsRun;
        for (int flag = 1; flag <= (int)BuildReport.ExperimentRecord; flag <<= 1)
        {
            var report = (BuildReport)flag;
            if ((missing & report) == 0) continue;
            RunReport(report, $"The report {report}", result,
                () => throw new ReportNotCoveredException("this kind of build doesn't make it"));
        }
    }

    /// <summary>
    /// Runs a report or audit. A failure doesn't pass through, unless it is a cancellation: it is named in the notices,
    /// and the options decide whether it stops the build.
    /// </summary>
    /// <param name="report">The report.</param>
    /// <param name="part">What is missing when it fails, as the subject of a sentence.</param>
    /// <param name="result">The result, when it was already made and its notices were copied.</param>
    /// <param name="compute">The report's work, which may run more than once.</param>
    /// <returns>Whether it succeeded.</returns>
    private bool RunReport(
        BuildReport report, string part, AiModelResult<T, TInput, TOutput>? result, Action compute)
        => TryReportPart(report, part, result, () =>
        {
            compute();
            return true;
        }, out _);

    /// <summary>
    /// Runs a report made of several metrics. The metrics that work are kept, and every other one is a failure of its own:
    /// trying it again computes the report again.
    /// </summary>
    /// <param name="report">The report.</param>
    /// <param name="part">What is missing when it fails, as the subject of a sentence.</param>
    /// <param name="result">The result that gets the metrics.</param>
    /// <param name="compute">Computes the metrics and returns those that failed, by name.</param>
    private void RunMetricsReport(
        BuildReport report, string part, AiModelResult<T, TInput, TOutput> result, Func<IReadOnlyDictionary<string, Exception>?> compute)
    {
        if (!TryReportPart(report, part, result, compute, out var failures) || failures is null) return;
        foreach (var failure in failures.ToArray())
        {
            Exception? known = failure.Value;
            RunReport(report, $"{part}'s metric {failure.Key}", result, () =>
            {
                var current = known;
                known = null;
                if (current is null && compute() is { } again) again.TryGetValue(failure.Key, out current);
                if (current is not null) ExceptionDispatchInfo.Capture(current).Throw();
            });
        }
    }

    private bool TryReportPart<TValue>(
        BuildReport report, string part, AiModelResult<T, TInput, TOutput>? result, Func<TValue> compute,
        [MaybeNullWhen(false)] out TValue value)
    {
        value = default;
        _reportsRun |= report;
        if (_skipsReports)
        {
            ReportMissing(part, $"skipped, because {_reportFailure?.Report} failed and stopped the build", result);
            return false;
        }

        for (int attempts = 1; ; attempts++)
        {
            try
            {
                value = compute();
                return true;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                if (!RetryAfterFailure(report, part, ex, attempts, result)) return false;
            }
        }
    }

    /// <summary>Handles one failure; returns whether the report should run again.</summary>
    private bool RetryAfterFailure(
        BuildReport report, string part, Exception ex, int attempts, AiModelResult<T, TInput, TOutput>? result = null)
    {
        _reportsRun |= report;
        var action = ReportFailureAction.Continue;
        Exception? handlerFailure = null;
        if (_activeReportOptions is { } options && (options.StopOn & report) != 0)
        {
            action = ReportFailureAction.Stop;
            if (options.Handler is { } handler)
            {
                try
                {
                    action = handler.OnReportFailed(report, ex, attempts);
                    if (!Enum.IsDefined(typeof(ReportFailureAction), action))
                        throw new InvalidOperationException($"The handler answered {action}, which is no {nameof(ReportFailureAction)}.");
                }
                catch (Exception failure) when (failure is not OperationCanceledException)
                {
                    handlerFailure = failure;
                    action = ReportFailureAction.Stop;
                }
            }

            if (action == ReportFailureAction.Retry)
            {
                if (attempts <= options.MaxRetries) return true;
                action = ReportFailureAction.Stop;
            }
        }

        ReportMissing(part, ex, result);
        if (action is ReportFailureAction.Stop or ReportFailureAction.StopNow)
        {
            _reportFailure ??= new ReportFailure(report, ex, attempts, handlerFailure, _reportBackend?.Rank);
            _skipsReports |= action == ReportFailureAction.StopNow;
        }

        return false;
    }

    private void ReportMissing(string part, Exception ex, AiModelResult<T, TInput, TOutput>? result = null)
    {
        Trace.TraceWarning($"[AiDotNet] {part} failed: {ex}");
        ReportMissing(part, ex is ReportNotCoveredException ? ex.Message : $"{ex.GetType().Name}: {ex.Message}", result);
    }

    private void ReportMissing(string part, string reason, AiModelResult<T, TInput, TOutput>? result = null)
    {
        // The first reason is the cause; a later one about the same part only follows from it.
        string start = $"{part} is missing: ";
        if (!_trainingNotices.Any(notice => notice.StartsWith(start, StringComparison.Ordinal)))
            _trainingNotices.Add(start + reason);
        if (result is not null) result.TrainingNotices = _trainingNotices.ToArray();
    }

    /// <summary>Throws when a report has already failed for good and there is no model yet.</summary>
    private void ThrowIfStoppedBeforeTraining()
    {
        if (_activeReportOptions is null || !SynchronizeDistributedStopSignal(_reportBackend, _skipsReports)) return;

        // Every process stops here: the others would wait for this one in their first training step.
        ShareReportFailure();
        if (_reportFailure is { } failure) throw FailureOf(failure, null);
    }

    private List<string> CheckMonitorForIssues(string sessionId)
        => _trainingMonitor is { } monitor
            && TryReportPart(BuildReport.TrainingMonitorCheck, "The training monitor's check for issues", null,
                () => monitor.CheckForIssues(sessionId), out var issues)
                ? issues
                : new List<string>();

    /// <summary>
    /// Asks the monitor for issues when <see cref="ReportFailureOptions.MonitorCheckEveryNSteps"/> says so.
    /// </summary>
    /// <param name="sessionId">The monitor's session, or null without one.</param>
    /// <param name="step">The optimizer steps taken so far.</param>
    /// <param name="advanced">How many of them were taken since the last call.</param>
    /// <param name="backend">The processes that train together, which must all stop at the same step.</param>
    /// <returns>False when training should end at this step.</returns>
    private bool ContinuesAfterStep(
        string? sessionId, long step, long advanced, DistributedTraining.ICommunicationBackend<T>? backend)
    {
        bool together = backend is { WorldSize: > 1 };
        if (_activeReportOptions is not { MonitorCheckEveryNSteps: > 0 and int every } || (sessionId is null && !together))
            return true;
        if (step / every == (step - advanced) / every) return true;

        string? reason = null;
        var issues = sessionId is null ? new List<string>() : CheckMonitorForIssues(sessionId);
        if (issues.Count > 0) reason = $"training monitor reported issue(s) at step {step}: {string.Join("; ", issues)}";
        else if (_skipsReports) reason = $"the report {_reportFailure?.Report} failed at step {step}";

        if (!SynchronizeDistributedStopSignal(backend, reason is not null)) return true;
        _stepStopReason = reason ?? $"another process asked to stop at step {step}";
        if (issues.Count == 0) _trainingCutShort = true;
        _trainingNotices.Add($"Training ended at step {step}: {_stepStopReason}.");
        return false;
    }

    /// <summary>Why training must end after this epoch, or null when it needn't.</summary>
    private string? StopsAfterEpoch(int epoch, int totalEpochs)
    {
        if (_stepStopReason is not null) return _stepStopReason;
        if (_activeReportOptions is null || !SynchronizeDistributedStopSignal(_reportBackend, _skipsReports)) return null;

        string reason = _reportFailure is { } failure
            ? $"the report {failure.Report} failed at epoch {epoch}"
            : $"another process asked to stop at epoch {epoch}";
        if (totalEpochs <= 0 || epoch + 1 < totalEpochs)
        {
            _trainingCutShort = true;
            _trainingNotices.Add($"Training ended after epoch {epoch}: {reason}.");
        }

        return reason;
    }

    /// <summary>
    /// Tells every process about the failure of the lowest-ranked one that has any. Only text goes over the wire: the
    /// report, the attempts, and the exception's type name and message.
    /// </summary>
    private void ShareReportFailure()
    {
        if (_reportBackend is not { WorldSize: > 1 } backend) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var lowest = new Vector<T>(1) { [0] = numOps.FromDouble(_reportFailure is null ? backend.WorldSize : backend.Rank) };
        backend.AllReduce(lowest, DistributedTraining.ReductionOperation.Min);
        int failedRank = (int)Math.Round(numOps.ToDouble(lowest[0]));
        if (failedRank >= backend.WorldSize) return;

        byte[]? message = backend.Rank == failedRank && _reportFailure is { } own
            ? Encoding.UTF8.GetBytes($"{(int)own.Report}\n{own.Attempts}\n{own.Exception.GetType().Name}: {own.Exception.Message}")
            : null;
        string[] parts = Encoding.UTF8.GetString(BroadcastByteArray(backend, message, failedRank)).Split(new[] { '\n' }, 3);
        _reportFailure ??= new ReportFailure(
            (BuildReport)int.Parse(parts[0], System.Globalization.CultureInfo.InvariantCulture),
            new InvalidOperationException(parts[2]),
            int.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture),
            HandlerException: null,
            failedRank);
    }
}
