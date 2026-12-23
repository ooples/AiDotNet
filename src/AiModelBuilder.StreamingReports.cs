using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;

namespace AiDotNet;

// The reports after a streaming build. A stream has no test partition, so they are made from a sample of rows
// (StreamingTrainingOptions.ReportSamples).
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>The rows predicted at once.</summary>
    private const int ReportBatchRows = 256;

    /// <summary>
    /// The model the reports of a distributed run ask, with all of its weights: the wrapper that is returned exchanges data with
    /// the other processes in its Predict, and only one process makes reports.
    /// </summary>
    private IFullModel<T, TInput, TOutput>? _streamingReportModel;

    /// <summary>A uniform random sample of the rows that pass by, of fixed size (Vitter 1985, algorithm R).</summary>
    private sealed class RowSample
    {
        private readonly int _size;
        private readonly Random _random;
        private readonly List<(TInput X, TOutput Y)> _rows = new();
        private long _seen;

        public RowSample(int size, Random random)
        {
            _size = size;
            _random = random;
        }

        public void Add(TInput[] inputs, TOutput[] outputs)
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                _seen++;
                if (_rows.Count < _size)
                {
                    _rows.Add((inputs[i], outputs[i]));
                    continue;
                }

                double slot = Math.Floor(_random.NextDouble() * _seen);
                if (slot < _size) _rows[(int)slot] = (inputs[i], outputs[i]);
            }
        }

        /// <summary>The rows in random order, so that the first of them are a random sample too.</summary>
        public List<(TInput X, TOutput Y)> Shuffled()
        {
            var rows = new List<(TInput, TOutput)>(_rows);
            for (int i = rows.Count - 1; i > 0; i--)
            {
                int other = _random.Next(i + 1);
                (rows[i], rows[other]) = (rows[other], rows[i]);
            }

            return rows;
        }
    }

    /// <summary>The rows this build uses for a report.</summary>
    private int StreamingReportRows(BuildReport report)
    {
        var options = _streamingTrainingOptions ?? new StreamingTrainingOptions<T, TInput, TOutput>();
        return options.ReportSamplesPerReport.TryGetValue(report, out int rows) ? rows : options.ReportSamples;
    }

    /// <summary>The reports to make from a sample: those configured, and those made for the kind of model.</summary>
    private BuildReport SampledStreamingReports()
        => (ConfiguredReports() | AutomaticReports()) & StreamingTrainingOptions<T, TInput, TOutput>.SampledReports;

    private static IEnumerable<BuildReport> Each(BuildReport reports)
    {
        for (int flag = 1; flag <= (int)BuildReport.ExperimentRecord; flag <<= 1)
            if (((int)reports & flag) != 0) yield return (BuildReport)flag;
    }

    /// <summary>
    /// Starts to sample training rows, when a report needs them: drift compares with them, and the others use them when there is
    /// no validation data.
    /// </summary>
    private RowSample? StartStreamingReportSample(DistributedTraining.ICommunicationBackend<T>? backend)
    {
        if (backend is { Rank: > 0 }) return null;
        var reports = SampledStreamingReports();
        reports &= _streamingTrainingOptions?.ValidationLoader is null
            ? ~(BuildReport.Drift | BuildReport.TimeSeriesDecomposition | BuildReport.FinancialEvaluation)
            : BuildReport.Drift;
        if (_activeLearningPool is not null) reports &= ~BuildReport.ActiveLearning;
        int rows = Each(reports).Select(StreamingReportRows).DefaultIfEmpty(0).Max();

        // Its own generator: sampling must not change what the training draws.
        var random = _streamingTrainingOptions?.Seed is int seed
            ? RandomHelper.CreateSeededRandom(unchecked(seed ^ 0x5bd1e995))
            : RandomHelper.CreateSecureRandom();
        return rows > 0 ? new RowSample(rows, random) : null;
    }

    private async Task MakeStreamingReportsAsync(
        AiModelResult<T, TInput, TOutput> result,
        IFullModel<T, TInput, TOutput> model,
        IStreamingDataLoader<T, TInput, TOutput> trainingLoader,
        RowSample? sample,
        DistributedTraining.ICommunicationBackend<T>? backend,
        CancellationToken cancellationToken)
    {
        // A query strategy brings its own rows.
        bool first = backend is not { Rank: > 0 };
        if (first) ComputeQueryStrategySelection(result);

        var reports = SampledStreamingReports();
        var configured = ConfiguredReports() & (reports | BuildReport.QueryStrategy);
        if (configured == BuildReport.None && reports == BuildReport.None) return;

        if (backend is { WorldSize: > 1 } && model is DistributedTraining.IShardedModel<T, TInput, TOutput> sharded)
        {
            // Every process takes part in collecting the weights; the reports then need no other process.
            var weights = sharded.GatherFullParameters();
            if (first)
            {
                InterfaceGuard.Parameterizable(sharded.WrappedModel).SetParameters(weights);
                model = sharded.WrappedModel;
            }
        }

        if (!first)
        {
            _reportsRun |= reports | configured;
            if (configured != BuildReport.None)
            {
                _trainingNotices.Add($"The first process makes the reports from rows ({configured}); this result has none of them.");
                result.TrainingNotices = _trainingNotices.ToArray();
            }

            return;
        }

        bool validates = _streamingTrainingOptions?.ValidationLoader is not null;
        foreach (var report in Each(reports))
        {
            string? reason = StreamingReportRows(report) == 0
                ? "its number of rows is 0 (StreamingTrainingOptions.ReportSamples or ReportSamplesPerReport)"
                : !validates && report == BuildReport.Drift
                    ? "it compares held-out rows with training rows, and there is no StreamingTrainingOptions.ValidationLoader"
                    : !validates && report == BuildReport.TimeSeriesDecomposition
                        ? "it needs consecutive rows, and there is no StreamingTrainingOptions.ValidationLoader"
                        : null;
            if (reason is null) continue;
            reports &= ~report;
            if ((configured & report) != 0)
                RunReport(report, $"The report {report}", result, () => throw new ReportNotCoveredException(reason));
        }

        if (reports == BuildReport.None) return;
        var training = sample?.Shuffled() ?? new List<(TInput X, TOutput Y)>();
        List<(TInput X, TOutput Y)> ordered;
        for (int attempts = 1; ; attempts++)
        {
            try
            {
                // Validation rows in their order; without them only the financial evaluation reads rows here, because it scores
                // changes from one row to the next.
                int rows = Each(validates ? reports : reports & BuildReport.FinancialEvaluation)
                    .Select(StreamingReportRows).DefaultIfEmpty(0).Max();
                ordered = await FirstRowsAsync(
                    _streamingTrainingOptions?.ValidationLoader ?? trainingLoader, rows, cancellationToken).ConfigureAwait(false);
                break;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                var one = Each(reports).First();
                if (RetryAfterFailure(one, $"The report {one}", ex, attempts, result)) continue;
                foreach (var other in Each(reports & ~one))
                {
                    RunReport(other, $"The report {other}", result,
                        () => throw new InvalidOperationException($"reading its rows failed: {ex.Message}", ex));
                }

                return;
            }
        }

        var seen = _activeLearningPool is null ? reports : reports & ~BuildReport.ActiveLearning;
        if (!validates && seen != BuildReport.None)
        {
            _trainingNotices.Add(
                "There is no StreamingTrainingOptions.ValidationLoader, so these reports use training rows and look better than on new "
                + $"data: {seen}.");
            result.TrainingNotices = _trainingNotices.ToArray();
        }

        bool wasTraining = model is NeuralNetworks.NeuralNetworkBase<T> { IsTrainingMode: true };
        _streamingReportModel = ReferenceEquals(model, result.Model) ? null : model;
        try
        {
            foreach (var report in Each(reports))
                MakeStreamingReport(report, result, model, validates || report == BuildReport.FinancialEvaluation ? ordered : training, training);
        }
        finally
        {
            _streamingReportModel = null;
            if (wasTraining && model is NeuralNetworks.NeuralNetworkBase<T> network) network.SetTrainingMode(true);
        }
    }

    private void MakeStreamingReport(
        BuildReport report,
        AiModelResult<T, TInput, TOutput> result,
        IFullModel<T, TInput, TOutput> model,
        List<(TInput X, TOutput Y)> rows,
        List<(TInput X, TOutput Y)> trainingRows)
    {
        int count = StreamingReportRows(report);
        var data = new OptimizationResult<T, TInput, TOutput> { BestSolution = model };

        // An active-learning strategy with a pool of its own needs no rows.
        if (report != BuildReport.ActiveLearning || _activeLearningPool is null)
        {
            bool predicts = report is BuildReport.Metrics or BuildReport.FinancialEvaluation or BuildReport.Drift;
            if (!TryReportPart(report, $"The report {report}", result, () => Score(rows, predicts), out var tested)) return;
            data.TestResult = tested;
            if (report == BuildReport.Drift)
            {
                if (!TryReportPart(report, $"The report {report}", result, () => Score(trainingRows, true), out var trained)) return;
                data.TrainingResult = trained;
            }
        }

        switch (report)
        {
            case BuildReport.Metrics: ComputeConfiguredMetrics(result, data.TestResult); break;
            case BuildReport.FinancialEvaluation: ComputeFinancialEvaluation(result, data.TestResult); break;
            case BuildReport.Drift: ComputeDriftMonitoring(result, data); break;
            case BuildReport.ActiveLearning: ComputeActiveLearningSelection(result, data); break;
            case BuildReport.Explanation: ComputeExplanationFaithfulness(result, data.TestResult.X, data); break;
            case BuildReport.AdversarialRobustness:
                ComputeAdversarialRobustness(result, data.TestResult.X, data.TestResult.Y, data);
                break;
            case BuildReport.CertifiedRobustness:
                ComputeCertifiedRobustness(result, data.TestResult.X, data.TestResult.Y, data);
                break;
            case BuildReport.ModelCompression: ComputeModelCompression(result, data.TestResult.X, data.TestResult.Y, data); break;
            case BuildReport.TimeSeriesDecomposition: ComputeTimeSeriesDecomposition(result, data.TestResult.Y); break;
        }

        OptimizationResult<T, TInput, TOutput>.DatasetResult Score(List<(TInput X, TOutput Y)> all, bool predicts)
        {
            var used = all.Take(count).ToList();
            if (used.Count == 0) throw new ReportNotCoveredException("there are no rows");
            var dataset = new OptimizationResult<T, TInput, TOutput>.DatasetResult
            {
                X = Join(used.Select(row => row.X).ToArray(), stack: true),
                Y = Join(used.Select(row => row.Y).ToArray(), stack: true),
            };
            if (predicts)
            {
                var parts = new List<TOutput>();
                for (int start = 0; start < used.Count; start += ReportBatchRows)
                    parts.Add(model.Predict(Join(used.Skip(start).Take(ReportBatchRows).Select(row => row.X).ToArray(), stack: true)));
                dataset.Predictions = parts.Count == 1 ? parts[0] : Join(parts.ToArray(), stack: false);
            }

            return dataset;
        }
    }

    /// <summary>The first rows of a loader in its own order, prepared as the training prepares them.</summary>
    private async Task<List<(TInput X, TOutput Y)>> FirstRowsAsync(
        IStreamingDataLoader<T, TInput, TOutput> loader, int count, CancellationToken cancellationToken)
    {
        var rows = new List<(TInput X, TOutput Y)>();
        if (count == 0) return rows;
        if (!loader.IsLoaded) await loader.LoadAsync(cancellationToken).ConfigureAwait(false);
        await foreach (var (inputs, outputs) in loader.GetBatchesAsync(shuffle: false, cancellationToken: cancellationToken)
            .ConfigureAwait(false))
        {
            for (int i = 0; i < inputs.Length && rows.Count < count; i++)
            {
                var input = _preprocessingPipeline is { IsFitted: true } pipeline
                    && pipeline.Transform(inputs[i]) is TInput transformed ? transformed : inputs[i];
                rows.Add((input, _targetPipeline is { IsFitted: true } targets ? targets.Transform(outputs[i]) : outputs[i]));
            }

            if (rows.Count >= count) break;
        }

        return rows;
    }

    /// <summary>
    /// Rows or batches as one: tensors get a new first dimension for rows and are joined along the first one for batches; matrices
    /// go below one another and vectors after one another.
    /// </summary>
    private static TData Join<TData>(TData[] parts, bool stack)
    {
        object? joined = null;
        if (parts is Tensor<T>[] tensors)
        {
            if (!stack) joined = AiDotNetEngine.Current.TensorConcatenate(tensors, 0);
            else if (TryStackTensorBatch(tensors, out var stacked)) joined = stacked;
        }
        else if (parts is Matrix<T>[] matrices && matrices.All(matrix => matrix.Columns == matrices[0].Columns))
        {
            joined = AiDotNetEngine.Current.TensorConcatenate(matrices.Select(Tensor<T>.FromMatrix).ToArray(), 0).ToMatrix();
        }
        else if (parts is Vector<T>[] vectors)
        {
            joined = AiDotNetEngine.Current.TensorConcatenate(vectors.Select(vector => vector.AsTensor()).ToArray(), 0).ToVector();
        }

        return joined is TData data
            ? data
            : throw new ReportNotCoveredException($"its rows ({typeof(TData).Name}) don't have the same shape, so they don't form one batch");
    }
}
