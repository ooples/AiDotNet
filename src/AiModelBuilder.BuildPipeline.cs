using AiDotNet.Augmentation;
using AiDotNet.AutoML.NAS;
using AiDotNet.RetrievalAugmentedGeneration.Graph.Communities;
using AiDotNet.RetrievalAugmentedGeneration.Graph.Embeddings;
using AiDotNet.AutoML.Policies;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Postprocessing;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

using Microsoft.Extensions.Logging;
using LogLevel = AiDotNet.Interfaces.LogLevel;

namespace AiDotNet;

/// <summary>
/// Build-pipeline orchestration partial of <see cref="AiModelBuilder{T, TInput, TOutput}"/>:
/// the streaming and standard supervised build/optimize paths. Split out of the main file
/// (audit-2026-05 finding #12) to keep AiModelBuilder.cs reviewable; no behaviour change.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Adapts the optimizer's per-epoch seam (and the direct-training path's single pass) to the
    /// facade's shared per-epoch callback/monitor logic, tracking the abort state for the result
    /// surface. Allocated only when a monitor or training callback is configured, so the default
    /// training path never constructs one.
    /// </summary>
    private sealed class EpochProgressBridge
    {
        private readonly AiModelBuilder<T, TInput, TOutput> _owner;
        private readonly string? _monitorSessionId;
        private readonly CancellationToken _cancellationToken;
        private readonly int _totalEpochs;
        private readonly DateTime _start;

        /// <summary>Zero-based index of the last epoch observed.</summary>
        public int LastEpoch { get; private set; }

        /// <summary>
        /// How many epochs have been reported. Lets the direct-training path tell whether the model
        /// reported its own epochs (see <see cref="ITrainingEpochReporter{T}"/>) or trained opaquely
        /// and still needs its single synthetic epoch.
        /// </summary>
        public int EpochsObserved { get; private set; }

        /// <summary>The planned number of epochs the callbacks were last told, both fits of a forecaster included.</summary>
        public int PlannedEpochs { get; private set; }

        /// <summary>Loss reported for the last epoch observed.</summary>
        public T LastLoss { get; private set; }

        /// <summary>Whether an observer requested an abort.</summary>
        public bool EarlyStopTriggered { get; private set; }

        /// <summary>Human-readable reason for an abort, or null.</summary>
        public string? StopReason { get; private set; }

        /// <summary>Wall-clock time elapsed since this bridge was created (training start).</summary>
        public TimeSpan Elapsed => DateTime.UtcNow - _start;

        public EpochProgressBridge(
            AiModelBuilder<T, TInput, TOutput> owner,
            string? monitorSessionId,
            CancellationToken cancellationToken,
            int totalEpochs,
            T zeroLoss)
        {
            _owner = owner;
            _monitorSessionId = monitorSessionId;
            _cancellationToken = cancellationToken;
            _totalEpochs = totalEpochs;
            PlannedEpochs = totalEpochs;
            _start = DateTime.UtcNow;
            LastLoss = zeroLoss;
        }

        /// <summary>
        /// Drives one completed epoch. Returns true to continue, false to request an abort.
        /// Suitable as the delegate passed to <c>OptimizerBase.SetEpochProgressCallback</c>.
        /// </summary>
        public bool OnEpoch(int epoch, T epochLoss) => OnEpoch(epoch, 0, epochLoss);

        public void RecordModelStop(int epoch)
        {
            EarlyStopTriggered = true;
            StopReason ??= $"model training callback requested abort at epoch {epoch}";
        }

        /// <summary>
        /// Drives one completed epoch, using the reporter's own epoch budget. A real epoch reporter knows its
        /// total (e.g. a time-series model's configured <c>Epochs</c>); the optimizer-derived <c>_totalEpochs</c>
        /// is meaningless on the direct-training path, so forward the reporter's value when it supplies one.
        /// </summary>
        /// <param name="epoch">The completed epoch index.</param>
        /// <param name="totalEpochs">The reporter's epoch budget, or 0 when unknown (falls back to the seeded total).</param>
        /// <param name="epochLoss">The epoch's monitored loss.</param>
        public bool OnEpoch(int epoch, int totalEpochs, T epochLoss) => OnEpoch(epoch, totalEpochs, epochLoss, null);

        /// <summary>
        /// Drives one completed epoch that also reports metrics beyond the loss (for distillation: the soft KL, hard
        /// cross-entropy, teacher entropy and top-1 agreement), streamed to the monitor and passed to callbacks.
        /// </summary>
        public bool OnEpoch(int epoch, int totalEpochs, T epochLoss, IReadOnlyDictionary<string, T>? extraMetrics)
        {
            return OnEpoch(epoch, totalEpochs, epochLoss, extraMetrics, noLossReason: null);
        }

        /// <summary>
        /// Drives one completed epoch of an optimizer's own loop, with what it compares its epochs by as a metric, and the
        /// reason when it measures no loss. The loss is then the score: a callback that takes a value that is not finite for
        /// a diverged training must not stop a sound search.
        /// </summary>
        public bool OnOptimizerEpoch(int epoch, T loss, IReadOnlyDictionary<string, T>? metrics, string? noLossReason)
        {
            NoLossReason = noLossReason;
            return OnEpoch(epoch, 0, loss, metrics, noLossReason);
        }

        /// <summary>Why the training had no loss, or null when it had one.</summary>
        public string? NoLossReason { get; private set; }

        /// <summary>
        /// Reports the training of a model without scores as one epoch. No loss is logged, and the callbacks get the reason.
        /// </summary>
        public bool OnTrainedWithoutScores(string reason)
        {
            NoLossReason = reason;
            return OnEpoch(0, 1, NoLoss(), null, reason);
        }

        // Not a number, and the largest value of types that don't have it, such as decimal: never the best loss.
        private static T NoLoss()
        {
            var ops = MathHelper.GetNumericOperations<T>();
            try
            {
                var value = ops.FromDouble(double.NaN);
                if (double.IsNaN(ops.ToDouble(value))) return value;
            }
            catch (OverflowException)
            {
                // The type has no such value.
            }

            return ops.MaxValue;
        }

        /// <summary>Drives one completed epoch of a model that has no loss to report for it.</summary>
        public bool OnEpochWithoutLoss(int epoch, int totalEpochs, string reason)
        {
            NoLossReason = reason;
            return OnEpoch(epoch, totalEpochs, NoLoss(), null, reason);
        }

        private int _firstFitEpochs;
        private int _finalFitEpochs;

        /// <summary>
        /// Counts the epochs from here on after those already reported: the model starts over on all rows, for
        /// <paramref name="epochs"/> epochs, or 0 when the model knows how many.
        /// </summary>
        public void StartFinalFit(int epochs)
        {
            _firstFitEpochs = EpochsObserved > 0 ? LastEpoch + 1 : 0;
            _finalFitEpochs = epochs;
            // A criterion compares the losses of one fit.
            _owner._stoppingLossHistory.Clear();
        }

        private bool OnEpoch(
            int epoch, int totalEpochs, T epochLoss, IReadOnlyDictionary<string, T>? extraMetrics, string? noLossReason)
        {
            epoch += _firstFitEpochs;
            if (_finalFitEpochs > 0) totalEpochs = _firstFitEpochs + _finalFitEpochs;
            else if (_firstFitEpochs > 0 && totalEpochs > 0) totalEpochs += _firstFitEpochs;
            LastEpoch = epoch;
            LastLoss = epochLoss;
            // An epoch with a loss may follow ones without, such as those of a search before the fit.
            NoLossReason = noLossReason;
            EpochsObserved++;
            int effectiveTotal = totalEpochs > 0 ? totalEpochs : _totalEpochs;
            PlannedEpochs = effectiveTotal;
            bool shouldContinue = _owner.InvokeTrainingEpoch(
                epoch, effectiveTotal, epochLoss, _monitorSessionId, Elapsed, _cancellationToken, out var reason,
                extraMetrics: extraMetrics, noLossReason: noLossReason);
            if (!shouldContinue)
            {
                EarlyStopTriggered = true;
                StopReason ??= reason;
            }
            return shouldContinue;
        }
    }

    /// <summary>
    /// Per-epoch losses accumulated for a configured <c>IStoppingCriterion</c>, which decides from
    /// history rather than a single value.
    /// </summary>
    private readonly List<T> _stoppingLossHistory = new();

    /// <summary>
    /// Computes the metrics supplied to <c>ConfigureRegressionMetric</c> /
    /// <c>ConfigureClassificationMetric</c> and records them on the result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Evaluated on the TEST partition. A configured metric read off the training data would measure
    /// memorization rather than the generalization the caller asked about, and would quietly
    /// disagree with the model's reported test error.
    /// </para>
    /// <para>
    /// Uses the predictions the optimizer already produced for the test partition rather than
    /// re-running Predict on the raw test matrix. Feature selection means the trained model expects
    /// only the selected columns, so re-predicting on the full matrix fails outright ("Number of
    /// columns in the matrix must equal the length of the vector") — and were the shapes ever to
    /// line up by accident, the metric would describe a different input than the model's own
    /// reported error.
    /// </para>
    /// <para>
    /// Both metric interfaces take <c>ReadOnlySpan&lt;T&gt;</c> of predictions and actuals, so this
    /// only applies where predictions and targets flatten to a vector.
    /// </para>
    /// </remarks>
    private void ComputeConfiguredMetrics(
        AiModelResult<T, TInput, TOutput> result,
        OptimizationResult<T, TInput, TOutput>.DatasetResult testResult)
    {
        if (_configuredRegressionMetric is null && _configuredClassificationMetric is null
            && _configuredDistanceMetric is null && _configuredSimilarityMetric is null)
        {
            return;
        }

        if (testResult.NoScoreReason is { } noScoreReason)
        {
            ReportMissing("The configured metric", noScoreReason, result);
            return;
        }

        try
        {
            var predicted = ConversionsHelper.ConvertToVector<T, TOutput>(testResult.Predictions);
            var actual = ConversionsHelper.ConvertToVector<T, TOutput>(testResult.Y);

            if (predicted.Length == 0 || predicted.Length != actual.Length)
            {
                throw new InvalidOperationException(
                    $"predictions ({predicted.Length}) and targets ({actual.Length}) do not line up.");
            }

            var p = predicted.ToArray().AsSpan();
            var a = actual.ToArray().AsSpan();

            if (_configuredRegressionMetric is not null)
            {
                result.SetConfiguredMetric(
                    _configuredRegressionMetric.Name,
                    _configuredRegressionMetric.Compute(p, a));
            }

            if (_configuredClassificationMetric is not null)
            {
                result.SetConfiguredMetric(
                    _configuredClassificationMetric.Name,
                    _configuredClassificationMetric.Compute(p, a));
            }

            // A distance/similarity metric reports how far predictions sit from targets under that
            // metric — the configured distance between the prediction and target vectors. Auto-computed
            // whenever one is configured, alongside the regression/classification metrics.
            if (_configuredDistanceMetric is not null)
            {
                result.SetConfiguredMetric(
                    _configuredDistanceMetric.Name,
                    _configuredDistanceMetric.Compute(predicted, actual));
            }

            if (_configuredSimilarityMetric is not null)
            {
                result.SetConfiguredMetric(
                    _configuredSimilarityMetric.GetType().Name,
                    _configuredSimilarityMetric.Calculate(predicted, actual));
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The configured metric", ex, result);
        }
    }

    /// <summary>
    /// Auto-evaluates a clustering model's result with cluster-validity indices and attaches them to
    /// <see cref="AiModelResult{T, TInput, TOutput}.ClusteringEvaluation"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every clustering model is evaluated: the standard internal indices (Silhouette, Davies-Bouldin,
    /// Calinski-Harabasz, Dunn, Connectivity) run without any configuration, computed on the fitted data
    /// and the model's learned cluster assignments. Cluster validity is intrinsically in-sample — it
    /// scores the geometry of the assignments the model produced — so this uses the training data, not a
    /// held-out partition. Non-clustering models are skipped.
    /// </para>
    /// <para>
    /// <c>ConfigureClusterMetric</c> / <c>ConfigureExternalClusterMetric</c> add a custom index to the
    /// default set rather than replacing it. External indices (Adjusted Rand, NMI, V-Measure,
    /// Fowlkes-Mallows) compare assignments to ground-truth labels; they run only when the build carries
    /// one integer-valued label per row. Continuous targets are treated as "no ground truth" so an
    /// external index is never computed against values that are not class labels.
    /// </para>
    /// <para>
    /// Each index is also mirrored, by name, into <see cref="AiModelResult{T, TInput,
    /// TOutput}.ConfiguredMetrics"/>. Like the supervised metrics, a failure here is surfaced as a
    /// warning and never discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeClusterEvaluation(
        AiModelResult<T, TInput, TOutput> result,
        TInput preparedX, TOutput preparedY)
    {
        if (_model is not Clustering.Base.ClusteringBase<T> clustering)
        {
            return;
        }

        try
        {
            var data = ConversionsHelper.ConvertToMatrix<T, TInput>(preparedX);
            var labels = clustering.Labels ?? clustering.Predict(data);
            if (labels is null || labels.Length != data.Rows)
            {
                throw new InvalidOperationException(
                    $"cluster labels ({labels?.Length ?? 0}) do not line up with data rows ({data.Rows}).");
            }

            var evaluator = new Clustering.Evaluation.ClusteringEvaluator<T>();
            if (_configuredClusterMetric is not null)
            {
                evaluator.AddInternalMetric(_configuredClusterMetric);
            }

            if (_configuredExternalClusterMetric is not null)
            {
                evaluator.AddExternalMetric(_configuredExternalClusterMetric);
            }

            var trueLabels = TryExtractClusterGroundTruth(preparedY, data.Rows);
            var evaluation = evaluator.EvaluateAll(data, labels, trueLabels);

            var engine = AiDotNetEngine.Current;
            var metricEntries = new List<KeyValuePair<string, double>>(
                evaluation.InternalMetrics.Count + evaluation.ExternalMetrics.Count);
            metricEntries.AddRange(evaluation.InternalMetrics);
            metricEntries.AddRange(evaluation.ExternalMetrics);
            if (metricEntries.Count > 0)
            {
                var rawMetrics = new double[metricEntries.Count];
                for (int i = 0; i < metricEntries.Count; i++) rawMetrics[i] = metricEntries[i].Value;
                var convertedMetrics = engine.TensorCast<double, T>(
                    new Tensor<double>(rawMetrics, new[] { rawMetrics.Length })).AsSpan();
                for (int i = 0; i < metricEntries.Count; i++)
                {
                    result.SetConfiguredMetric(metricEntries[i].Key, convertedMetrics[i]);
                }
            }

            result.SetClusteringEvaluation(evaluation);
            foreach (var failure in evaluator.Failures)
                ReportMissing($"The clustering evaluation's metric {failure.Key}", failure.Value, result);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The clustering evaluation", ex, result);
        }
    }

    /// <summary>
    /// Auto-evaluates a financial or time-series forecasting model with financial-performance metrics — the
    /// money-side analogue of <see cref="ComputeClusterEvaluation"/>. Runs whenever the trained model is a
    /// financial/forecasting family (<see cref="Finance.Interfaces.IFinancialModel{T}"/> or
    /// <see cref="Interfaces.ITimeSeriesModel{T}"/>), scoring its held-out predictions as a trading signal and mirroring
    /// the metric values into <see cref="AiModelResult{T,TInput,TOutput}.ConfiguredMetrics"/>.
    /// </summary>
    /// <remarks>
    /// The model's level forecasts are differenced against the previous realized value to per-step changes
    /// (<c>predictedChange[i] = predicted[i] - actual[i-1]</c>, <c>realizedChange[i] = actual[i] - actual[i-1]</c>),
    /// so the strategy goes long when the model forecasts a rise above the last realized value. Computed on the
    /// held-out test partition when one is available, otherwise on the training partition the direct-training path
    /// falls back to — so it is out-of-sample only when a held-out split exists. Any metric added via
    /// <c>ConfigureFinancialMetric</c> extends the default set. Failures are swallowed with a trace warning —
    /// the trained model is unaffected and <see cref="AiModelResult{T,TInput,TOutput}.FinancialEvaluation"/>
    /// is left null.
    /// </remarks>
    private void ComputeFinancialEvaluation(
        AiModelResult<T, TInput, TOutput> result,
        OptimizationResult<T, TInput, TOutput>.DatasetResult testResult)
    {
        if (_model is not (Finance.Interfaces.IFinancialModel<T> or Interfaces.ITimeSeriesModel<T>))
        {
            return;
        }

        try
        {
            var predicted = ConversionsHelper.ConvertToVector<T, TOutput>(testResult.Predictions);
            var actual = ConversionsHelper.ConvertToVector<T, TOutput>(testResult.Y);

            int n = Math.Min(predicted.Length, actual.Length);
            if (n < 3)
            {
                // Need at least two return steps (differencing drops one) for the metrics to be defined.
                return;
            }

            // Difference the level forecasts to per-step CHANGES: at step i the model forecasts predicted[i]
            // against the last realized value actual[i-1], and the realized change is actual[i]-actual[i-1].
            // sign(predictedChange) is then the long/short signal the financial metrics score.
            var engine = AiDotNetEngine.Current;
            var predDoubles = engine.TensorCast<T, double>(engine.TensorNarrow(predicted.AsTensor(), 0, 0, n)).AsSpan();
            var actDoubles = engine.TensorCast<T, double>(engine.TensorNarrow(actual.AsTensor(), 0, 0, n)).AsSpan();
            var predictedChange = new double[n - 1];
            var realizedChange = new double[n - 1];
            for (int i = 1; i < n; i++)
            {
                double prevActual = actDoubles[i - 1];
                predictedChange[i - 1] = predDoubles[i] - prevActual;
                realizedChange[i - 1] = actDoubles[i] - prevActual;
            }

            var evaluator = new Finance.Evaluation.FinancialEvaluator<T>();
            var configuredFinancialMetric = ((_model as IConfigurableModel<T>)?.GetOptions() as TimeSeriesRegressionOptions<T>)?.FinancialMetric;
            if (configuredFinancialMetric is not null)
            {
                evaluator.AddMetric(configuredFinancialMetric);
            }

            var evaluation = evaluator.Evaluate(predictedChange, realizedChange);

            var validMetrics = new List<KeyValuePair<string, double>>(evaluation.Metrics.Count);
            foreach (var kv in evaluation.Metrics)
            {
                if (!double.IsNaN(kv.Value) && !double.IsInfinity(kv.Value))
                {
                    validMetrics.Add(kv);
                }
            }

            if (validMetrics.Count > 0)
            {
                var rawMetrics = new double[validMetrics.Count];
                for (int i = 0; i < validMetrics.Count; i++) rawMetrics[i] = validMetrics[i].Value;
                var convertedMetrics = engine.TensorCast<double, T>(
                    new Tensor<double>(rawMetrics, new[] { rawMetrics.Length })).AsSpan();
                for (int i = 0; i < validMetrics.Count; i++)
                {
                    result.SetConfiguredMetric(validMetrics[i].Key, convertedMetrics[i]);
                }
            }

            result.SetFinancialEvaluation(evaluation);
            foreach (var failure in evaluator.Failures)
                ReportMissing($"The financial evaluation's metric {failure.Key}", failure.Value, result);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The financial evaluation", ex, result);
        }
    }

    /// <summary>
    /// Calibrates the configured drift detector on the training residuals, checks it against the test
    /// residuals, and attaches the attributed <see cref="DriftDetection.DriftReport"/> plus the live
    /// <see cref="DriftDetection.DriftMonitor{T}"/> to the result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The monitor watches two lenses in one pass: the configured detector on the error stream
    /// (<c>|predicted - actual|</c>) for concept drift, and a windowed mean-shift test on the predictions
    /// for covariate drift. It is primed on the training predictions/targets so "normal" is the model's
    /// own training behaviour, then the held-out test stream is checked through it — reporting whether the
    /// held-out data already drifts and attributing it to concept vs covariate shift. The calibrated
    /// monitor is surfaced so production can keep streaming live pairs through the same instance.
    /// </para>
    /// <para>
    /// Skipped when no detector was configured or when train/test predictions are unavailable. Like the
    /// metric reports, a failure here is surfaced as a warning and never discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeDriftMonitoring(
        AiModelResult<T, TInput, TOutput> result,
        OptimizationResult<T, TInput, TOutput> optimizationResult)
    {
        if (_configuredDriftDetector is null)
        {
            return;
        }

        // The detector watches the errors, which a model without scores doesn't have.
        if (optimizationResult.TrainingResult.NoScoreReason is { } noScoreReason)
        {
            ReportMissing("The drift monitoring", noScoreReason, result);
            return;
        }

        try
        {
            var trainPredicted = ConversionsHelper.ConvertToVector<T, TOutput>(optimizationResult.TrainingResult.Predictions);
            var trainActual = ConversionsHelper.ConvertToVector<T, TOutput>(optimizationResult.TrainingResult.Y);
            var testPredicted = ConversionsHelper.ConvertToVector<T, TOutput>(optimizationResult.TestResult.Predictions);
            var testActual = ConversionsHelper.ConvertToVector<T, TOutput>(optimizationResult.TestResult.Y);

            if (trainPredicted.Length == 0 || testPredicted.Length == 0
                || trainPredicted.Length != trainActual.Length || testPredicted.Length != testActual.Length)
            {
                throw new InvalidOperationException(
                    "train/test predictions and targets are unavailable or do not line up.");
            }

            var monitor = new DriftDetection.DriftMonitor<T>(_configuredDriftDetector);
            monitor.Prime(trainPredicted, trainActual);
            var report = monitor.Check(testPredicted, testActual);
            result.SetDriftMonitoring(report, monitor);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The drift report", ex, result);
        }
    }

    /// <summary>
    /// Runs the configured active-learning strategy over the unlabeled pool (or the held-out test
    /// partition) and attaches a diversity-aware selection to the result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The strategy scores each pool sample's informativeness; the batch is then chosen with a diversity
    /// penalty (see <see cref="ActiveLearning.BatchActiveLearner{T}"/>) in the strongest representation
    /// space available (BADGE gradient embeddings, a model representation, or input features) so it covers
    /// the pool instead of collecting redundant uncertain samples. Applies only when the model is an
    /// <c>IFullModel&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;</c> — the strategy interface's constraint.
    /// A failure is surfaced as a warning and never discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeActiveLearningSelection(
        AiModelResult<T, TInput, TOutput> result,
        OptimizationResult<T, TInput, TOutput> optimizationResult)
    {
        if (_configuredActiveLearningStrategy is null)
        {
            return;
        }

        try
        {
            if (_model is not IFullModel<T, Tensor<T>, Tensor<T>> tensorModel)
            {
                throw new NotSupportedException(
                    "active learning requires a Tensor-typed model (IFullModel<T, Tensor<T>, Tensor<T>>).");
            }

            var pool = _activeLearningPool
                ?? (optimizationResult.TestResult.X as Tensor<T>)
                ?? throw new InvalidOperationException(
                    "no unlabeled pool was configured and the held-out test partition is not a Tensor.");

            if (pool.Shape.Length < 1 || pool.Shape[0] == 0)
            {
                throw new InvalidOperationException("the unlabeled pool is empty.");
            }

            var scores = _configuredActiveLearningStrategy.ComputeInformativenessScores(tensorModel, pool);
            var (representation, space) = ActiveLearning.ActiveLearningRepresentation.Build(tensorModel, pool);
            var selection = new ActiveLearning.BatchActiveLearner<T>(_activeLearningDiversityWeight)
                .Select(scores, representation, _activeLearningBatchSize, _configuredActiveLearningStrategy.Name, space);
            result.SetActiveLearningSelection(selection);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The active-learning selection", ex, result);
        }
    }

    /// <summary>
    /// Runs the configured (generic) query strategy over its unlabeled pool and attaches a diversity-aware
    /// selection to the result — the input-type-generic twin of <see cref="ComputeActiveLearningSelection"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The strategy's <c>ComputeScores</c> supplies per-sample informativeness; the same
    /// <see cref="ActiveLearning.BatchActiveLearner{T}"/> then chooses a diverse batch, with redundancy
    /// measured via the generic three-tier representation cascade. Requires an explicit per-sample pool
    /// (query strategies are generic over the input type, so the pool cannot be split from the batched
    /// training data). Skipped when <see cref="ComputeActiveLearningSelection"/> already produced a
    /// selection, so the two do not overwrite each other. A failure is surfaced as a warning.
    /// </para>
    /// </remarks>
    private void ComputeQueryStrategySelection(AiModelResult<T, TInput, TOutput> result)
    {
        if (_configuredQueryStrategy is null || _queryStrategyPool is null || _model is null
            || result.ActiveLearningSelection is not null)
        {
            return;
        }

        try
        {
            if (_queryStrategyPool.Count == 0)
            {
                throw new InvalidOperationException("the unlabeled pool is empty.");
            }

            var model = _model;
            var inputs = new TInput[_queryStrategyPool.Count];
            for (int i = 0; i < inputs.Length; i++) inputs[i] = _queryStrategyPool[i];
            var dataset = new ActiveLearning.Data.InMemoryDataset<T, TInput, TOutput>(
                inputs, new TOutput[inputs.Length], hasLabels: false);

            var scores = _configuredQueryStrategy.ComputeScores(model, dataset);
            var (representation, space) = ActiveLearning.ActiveLearningRepresentation.BuildForSamples<T, TInput, TOutput>(
                model, _queryStrategyPool, s => ConversionsHelper.ConvertToVector<T, TInput>(s));
            var selection = new ActiveLearning.BatchActiveLearner<T>(_queryStrategyDiversityWeight)
                .Select(scores, representation, _queryStrategyBatchSize, _configuredQueryStrategy.Name, space);
            result.SetActiveLearningSelection(selection);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The query-strategy selection", ex, result);
        }
    }

    /// <summary>
    /// Extracts one ground-truth label per row from the target, or <c>null</c> when the target is not a
    /// per-row integer label set suitable for external cluster metrics.
    /// </summary>
    /// <remarks>
    /// External cluster metrics treat their inputs as categorical class labels, so only a target that
    /// flattens to exactly <paramref name="rows"/> integer-valued entries qualifies. A continuous or
    /// wrong-length target returns <c>null</c>, which suppresses external metrics rather than scoring
    /// against values that are not labels.
    /// </remarks>
    private static Vector<T>? TryExtractClusterGroundTruth(TOutput target, int rows)
    {
        Vector<T> vector;
        switch (target)
        {
            case Vector<T> v:
                vector = v;
                break;
            case Tensor<T> t:
                if (t.Length != rows)
                {
                    return null;
                }

                vector = t.ToVector();
                break;
            default:
                return null;
        }

        if (vector.Length != rows)
        {
            return null;
        }

        if (vector.Length == 0)
        {
            return vector;
        }

        var values = AiDotNetEngine.Current.TensorCast<T, double>(vector.AsTensor()).AsSpan();
        for (int i = 0; i < values.Length; i++)
        {
            double value = values[i];
            if (Math.Abs(value - Math.Round(value)) > 1e-9)
            {
                return null;
            }
        }

        return vector;
    }

    /// <summary>
    /// Trains a student in place by knowledge distillation against the configured teacher.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Distillation cannot go through the optimizer's supervised loop: its loss combines a soft term
    /// against the teacher's logits with a hard term against the true label, and the optimizer's
    /// (predicted, actual) loss contract carries no teacher. So this drives the student's own
    /// gradient surface directly. Each epoch, for each sample: run the teacher to get its logits, ask
    /// the configured <see cref="IDistillationStrategy{T}"/> for the gradient of the combined loss
    /// with respect to the student output (via <see cref="DistillationLossAdapter{T}"/>), and
    /// backpropagate it through the student with <c>ComputeGradients</c> and one optimizer step.
    /// </para>
    /// <para>
    /// The teacher is fixed during student training, so its logits are computed per step from
    /// whichever teacher the options supply (an explicit forward delegate, an <c>IFullModel</c>
    /// teacher, or an <c>ITeacherModel</c>). The strategy defaults to response-based distillation
    /// built from the options' temperature and alpha when none is configured.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Splits the last <paramref name="privilegedCount"/> columns off a <c>[rows, features]</c> tensor input.
    /// </summary>
    private static (TInput Observable, Tensor<T>? Privileged) SplitPrivilegedColumns(
        TInput input, int privilegedCount, bool keepPrivileged)
    {
        if (input is not Tensor<T> { Rank: 2 } table)
            throw new NotSupportedException(
                "Privileged distillation needs [rows, features] Tensor<T> inputs whose last PrivilegedFeatureCount "
                + $"columns are the privileged features; this build supplied {typeof(TInput).Name}.");
        int columns = table.Shape[1];
        if (privilegedCount >= columns)
            throw new ArgumentException(
                $"PrivilegedFeatureCount ({privilegedCount}) must leave at least one observable column of {columns}.");
        var engine = AiDotNetEngine.Current;
        var observable = engine.TensorNarrow(table, 1, 0, columns - privilegedCount).Contiguous();
        var privileged = keepPrivileged
            ? engine.TensorNarrow(table, 1, columns - privilegedCount, privilegedCount).Contiguous()
            : null;
        return ((TInput)(object)observable, privileged);
    }

    /// <summary>
    /// Trains the privileged teacher on the training rows and distills it into the student with the imitation-gap
    /// weighted strategy (ADVISOR), reading the privileged columns this build split off the input.
    /// </summary>
    private void RunPrivilegedDistillation(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd,
        IImitationGapWeightedDistillationStrategy<T> strategy,
        IGradientComputable<T, TInput, TOutput> student,
        Tensor<T> observable,
        Tensor<T> targets,
        IOptimizer<T, TInput, TOutput> optimizer)
    {
        var teacher = kd.PrivilegedTeacher ?? throw new InvalidOperationException(
            $"{strategy.GetType().Name} weights imitation of a privileged teacher: set KnowledgeDistillationOptions."
            + "PrivilegedTeacher and PrivilegedFeatureCount (the privileged features are the input's last columns).");
        var privileged = _privilegedTrainFeatures ?? throw new NotSupportedException(
            "Privileged distillation reads its privileged columns from the standard train/validation/test split; this "
            + "build's data path (a data loader with its own partitions, or federated data) does not provide them.");
        if (student is not NeuralNetworks.NeuralNetworkBase<T> network)
            throw new NotSupportedException(
                $"Privileged distillation needs a neural-network student; got '{student.GetType().Name}'.");
        if (kd.UseLabelSmoothing)
            throw new NotSupportedException(
                "UseLabelSmoothing is not supported with a privileged teacher: its strategy owns the task loss.");
        if (kd.UseEMA)
            throw new NotSupportedException("UseEMA is not supported with a privileged teacher.");
        if (kd.AttentionLayers is { Length: > 0 })
            throw new NotSupportedException("AttentionLayers is not supported with a privileged teacher.");
        if (privileged.Shape[0] != observable.Shape[0])
            throw new InvalidOperationException(
                $"{privileged.Shape[0]} privileged rows do not match {observable.Shape[0]} training rows.");
        var gradientOptimizer = (object)optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>;
        var trainer = new KnowledgeDistillation.Privileged.PrivilegedDistillationTrainer<T>(
            teacher, strategy, kd.PrivilegedDistillation);
        trainer.FitTeacher(observable, privileged, targets);
        var numOps = MathHelper.GetNumericOperations<T>();
        var heldOut = PrepareDistillationValidation(kd, observable.Rank, targets.Rank);
        trainer.DistillStudent(network, observable, privileged, targets, gradientOptimizer,
            (epoch, loss) => OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(
                optimizer,
                epoch,
                () => numOps.FromDouble(heldOut is { Privileged: { } heldOutPrivileged } held
                    ? trainer.EvaluateStudent(network, held.Inputs, heldOutPrivileged, held.Labels)
                    : loss),
                DistillationEarlyStopping(kd)));
        _privilegedTrainFeatures = null; // not kept alive past the build
    }

    /// <summary>
    /// The distillation options' validation data as one batch, prepared like the training data (fitted preprocessing and
    /// target scaling, privileged columns split off), or null when there is none or validation is off.
    /// </summary>
    /// <param name="kd">The distillation options.</param>
    /// <param name="inputRank">The rank of the training inputs, batch axis included.</param>
    /// <param name="labelRank">The rank of the training targets, batch axis included.</param>
    private (Tensor<T> Inputs, Tensor<T>? Privileged, Tensor<T> Labels)? PrepareDistillationValidation(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd, int inputRank, int labelRank)
    {
        kd.ValidateValidationData();
        if (!kd.ValidateAfterEpoch || kd.ValidationInputs is not { } rawInputs || kd.ValidationLabels is not { } rawLabels)
        {
            return null;
        }

        var inputs = (TInput)(object)StackValidationEntries(rawInputs, inputRank, nameof(kd.ValidationInputs));
        var labels = (TOutput)(object)StackValidationEntries(rawLabels, labelRank, nameof(kd.ValidationLabels));
        Tensor<T>? privileged = null;
        if (kd.PrivilegedFeatureCount > 0)
        {
            (inputs, privileged) = SplitPrivilegedColumns(inputs, kd.PrivilegedFeatureCount, keepPrivileged: true);
        }

        if (_preprocessingPipeline is { IsFitted: true } preprocessing) inputs = preprocessing.Transform(inputs);
        if (_targetPipeline is { IsFitted: true } targetScaling) labels = targetScaling.Transform(labels);
        if (inputs is not Tensor<T> x || labels is not Tensor<T> y)
        {
            throw new NotSupportedException("Preprocessing must keep distillation validation data as tensors.");
        }

        if (x.Shape[0] != y.Shape[0])
        {
            throw new ArgumentException(
                $"ValidationInputs hold {x.Shape[0]} rows and ValidationLabels {y.Shape[0]}; they must match.", nameof(kd));
        }

        return (x, privileged, y);
    }

    /// <summary>Joins validation entries, each one sample or a batch of <paramref name="batchRank"/>, along the batch axis.</summary>
    private static Tensor<T> StackValidationEntries<TEntry>(TEntry[] entries, int batchRank, string name)
    {
        var engine = AiDotNetEngine.Current;
        var batches = new Tensor<T>[entries.Length];
        for (int i = 0; i < entries.Length; i++)
        {
            if (entries[i] is not Tensor<T> entry || (entry.Rank != batchRank && entry.Rank != batchRank - 1))
            {
                throw new ArgumentException(
                    $"{name}[{i}] must be a tensor holding one sample or a batch laid out like the training data "
                    + $"(rank {batchRank - 1} or {batchRank}).", name);
            }

            var contiguous = entry.IsContiguous ? entry : entry.Contiguous();
            batches[i] = entry.Rank == batchRank
                ? contiguous
                : engine.Reshape(contiguous, new[] { 1 }.Concat(entry.Shape.ToArray()).ToArray());
        }

        return batches.Length == 1 ? batches[0] : engine.TensorConcatenate(batches, 0);
    }

    /// <summary>The early-stopping options of a distillation run, or null when none is configured.</summary>
    private static (bool Enabled, int Patience, double MinDelta)? DistillationEarlyStopping(
        KnowledgeDistillationOptions<T, TInput, TOutput>? kd)
        => kd is null ? null : (kd.UseEarlyStopping, kd.EarlyStoppingPatience, kd.EarlyStoppingMinDelta);

    /// <summary>
    /// Trains the student by distillation, <c>SelfDistillationGenerations</c> times: each generation after the first
    /// starts from newly drawn weights and learns from the one before.
    /// </summary>

    /// <summary>One optimizer step on a student that is not a neural network, written back into the student.</summary>
    private static void StepDistilledModel(
        IGradientBasedOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> student, Vector<T> gradients)
    {
        var parameterized = InterfaceGuard.Parameterizable(student);
        parameterized.SetParameters(JoinedParameterStep<T>.Run(optimizer, parameterized.GetParameters(), gradients));
    }

    private void RunKnowledgeDistillationTraining(
        IGradientComputable<T, TInput, TOutput> student,
        TInput xTrain, TOutput yTrain,
        IOptimizer<T, TInput, TOutput> optimizer,
        EpochProgressBridge? epochBridge = null,
        string? monitorSessionId = null)
    {
        var kd = _knowledgeDistillationOptions ?? throw new InvalidOperationException("kd is null where it is required.");
        int generations = kd.ResolveGenerations();
        long optimizerSteps = 0L;
        if (generations == 1)
        {
            RunDistillationGeneration(kd, 0, 1, ref optimizerSteps, student, xTrain, yTrain, optimizer, epochBridge, monitorSessionId);
            return;
        }

        var network = GenerationStudent(student);
        var options = kd.ForFirstGeneration(
            ((IFullModel<T, TInput, TOutput>)(object)network).Predict);
        var inputs = xTrain as Tensor<T> ?? throw new NotSupportedException(
            "Knowledge distillation requires tensor-shaped training data (Tensor<T> inputs).");
        var sample = SliceLeadingBatch(AiDotNetEngine.Current, inputs, 0, 1);
        var start = CaptureGenerationStart(network, sample);
        for (int generation = 0; generation < generations; generation++)
        {
            if (generation > 0)
                options = kd.ForNextGeneration(BeginNextGeneration(network, optimizer, sample, start, generation));

            if (!RunDistillationGeneration(
                options, generation, generations, ref optimizerSteps, student, xTrain, yTrain, optimizer, epochBridge, monitorSessionId))
            {
                return;
            }
        }
    }

    /// <summary>One training run of the student. Returns false when a callback or the monitor asked training to stop.</summary>
    private bool RunDistillationGeneration(
        KnowledgeDistillationOptions<T, TInput, TOutput> validatedKd,
        int generation,
        int generations,
        ref long totalOptimizerSteps,
        IGradientComputable<T, TInput, TOutput> student,
        TInput xTrain, TOutput yTrain,
        IOptimizer<T, TInput, TOutput> optimizer,
        EpochProgressBridge? epochBridge,
        string? monitorSessionId)
    {
        if (xTrain is not Tensor<T> studentInputs || yTrain is not Tensor<T> studentTargets)
        {
            throw new NotSupportedException(
                "Knowledge distillation requires tensor-shaped training data (Tensor<T> inputs and " +
                $"targets); this build supplied {typeof(TInput).Name}/{typeof(TOutput).Name}.");
        }

        validatedKd.ValidateTeacherSources();
        if (validatedKd.Strategy is IImitationGapWeightedDistillationStrategy<T> imitationStrategy)
        {
            RunPrivilegedDistillation(validatedKd, imitationStrategy, student, studentInputs, studentTargets, optimizer);
            return true;
        }
        var sparseTeacherForward = validatedKd.SparseTeacherForward;
        var (teacherForward, scopedTeacherForward, teacherUsesCompiledPlan) = sparseTeacherForward is null
            ? ResolveTeacherForward(validatedKd)
            : (new Func<Tensor<T>, Tensor<T>>(NoFullWidthTeacher), (Action<Tensor<T>, Action<Tensor<T>>>?)null, false);
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;

        // Observed runs report the distillation loss components: per epoch to the monitor and callbacks, and every
        // monitor interval of optimizer steps to the monitor. The steps add them into one engine tensor (on the device
        // for a GPU engine), so only those reads synchronize.
        bool monitored = _trainingMonitor is not null && monitorSessionId is not null;
        int monitorEveryNSteps = monitored ? ResolveMonitorEveryNSteps() : 0;
        var componentMetrics = epochBridge is not null || monitorEveryNSteps > 0
            ? new KnowledgeDistillation.DistillationTrainingMetrics<T>(engine)
            : null;

        double labelSmoothing = validatedKd.ResolveLabelSmoothing();
        KnowledgeDistillation.DistillationLossAdapter<T>? lossAdapterSlot = null;
        KnowledgeDistillation.DistillationLossAdapter<T> AdapterForClasses(int outputClasses)
            => lossAdapterSlot ??= new KnowledgeDistillation.DistillationLossAdapter<T>(
                KnowledgeDistillation.DistillationStrategyFactory<T>.ResolveStrategyForOutputWidth(
                    validatedKd.Strategy, validatedKd.Temperature, validatedKd.Alpha,
                    outputClasses: outputClasses,
                    validatedKd.SparseTopK, validatedKd.SparseTopKMinimumClasses))
            {
                ComponentAccumulator = componentMetrics?.Accumulator,
                LabelSmoothing = labelSmoothing,
            };
        int rows = studentInputs.Shape.Length > 0 ? studentInputs.Shape[0] : 0;
        int targetRows = studentTargets.Shape.Length > 0 ? studentTargets.Shape[0] : 0;
        int batchSize = DistillationBatchSize(validatedKd);
        // Without an optimizer to configure them, the distillation options are where epochs and rate are set.
        bool optimizerSetsTraining = _optimizer is not null;
        int epochs = (optimizerSetsTraining ? null : validatedKd.ConfiguredEpochs)
            ?? optimizer.GetOptions()?.MaxIterations ?? validatedKd.Epochs;
        // Epochs are reported counting through the generations; early stopping counts within one.
        int firstEpoch = checked(generation * epochs);
        int totalEpochs = checked(generations * epochs);
        double effectiveLr = (optimizerSetsTraining ? null : validatedKd.ConfiguredLearningRate)
            ?? optimizer.GetOptions()?.InitialLearningRate ?? validatedKd.LearningRate;
        T lr = numOps.FromDouble(effectiveLr);

        var nnStudent = student as NeuralNetworks.NeuralNetworkBase<T>;
        var tensorGradOptimizer = (object?)optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>;
        var typedGradOptimizer = optimizer as IGradientBasedOptimizer<T, TInput, TOutput>;
        var fullStudent = student as IFullModel<T, TInput, TOutput>;
        bool allowSparsePreExtraction = validatedKd.FreezeTeacher && nnStudent is not null && tensorGradOptimizer is not null;
        bool teacherWarmedUp = false;
        if (sparseTeacherForward is not null && (nnStudent is null || tensorGradOptimizer is null))
            throw new NotSupportedException(
                "SparseTeacherForward needs a neural-network student trained by a gradient-based optimizer.");
        var heldOut = PrepareDistillationValidation(validatedKd, studentInputs.Rank, studentTargets.Rank);
        if (heldOut is not null && fullStudent is null)
            throw new NotSupportedException("Distillation validation needs a student that can predict (an IFullModel).");
        var weightAverage = CreateStudentWeightAverage(validatedKd, fullStudent);
        var featureObjective = AttachFeatureDistillation(validatedKd, student, nnStudent is not null && tensorGradOptimizer is not null);
        var promptObjective = AttachPromptInTheLoop(validatedKd, student, nnStudent is not null && tensorGradOptimizer is not null);
        var rollout = validatedKd.EnableOnPolicyRollouts
            ? new KnowledgeDistillation.OnPolicyRollout<T>(validatedKd.OnPolicyRolloutInterval, validatedKd.OnPolicyRolloutTokens, seed: null)
            : null;
        if (rollout is not null && fullStudent is null)
            throw new NotSupportedException("On-policy rollouts need a student that can predict (an IFullModel).");
        // The multi-token heads are attached last, after every check that can refuse the configuration: attaching them
        // adds layers and forward taps to the caller's student, which only the training loop's finally removes again.
        var multiTokenObjective = AttachMultiTokenPrediction(validatedKd, student, tensorGradOptimizer is not null);
        KnowledgeDistillation.IDistillationAuxiliaryObjective<T>? auxiliaryObjective;
        try
        {
            auxiliaryObjective = KnowledgeDistillation.CompositeDistillationObjective<T>.Combine(
                multiTokenObjective, featureObjective, promptObjective);
        }
        catch
        {
            // The multi-token heads are already on the student; a failed setup must not leave them (and their taps)
            // attached to the caller's model.
            multiTokenObjective?.Finish(discard: true);
            throw;
        }
        bool stopsEarly = validatedKd.UseEarlyStopping && optimizer.GetOptions()?.UseEarlyStopping != false;
        var heldOutCalculator = HeldOutCalculator(optimizer.GetOptions(), heldOut is not null && fullStudent is not null);
        string? lastEpochReason = NoBestEpochReason(optimizer.GetOptions(), heldOut is not null && fullStudent is not null);
        var bestEpoch = lastEpochReason is null && fullStudent is not null ? new BestEpoch(fullStudent) : null;
        int trainedEpoch = 0;
        bool validates = heldOut is not null && (stopsEarly || epochBridge is not null || bestEpoch is not null);
        bool reportEpochLoss = validatedKd.OnEpochComplete is not null || epochBridge is not null || (stopsEarly && !validates);
        // ComputeGradients leaves its loss on a network trained by backpropagation. Any other student's gradients carry
        // no loss, so reporting one costs a prediction per batch.
        bool gradientsLeaveLoss = nnStudent is { ActiveCreditRule: null or { IsExactBackprop: true } };
        // Its own adapter, so that held-out labels and targets never reach the training step's state.
        KnowledgeDistillation.DistillationLossAdapter<T>? validationAdapterSlot = null;
        KnowledgeDistillation.DistillationLossAdapter<T> ValidationAdapter(int outputClasses)
            => validationAdapterSlot ??= new KnowledgeDistillation.DistillationLossAdapter<T>(
                AdapterForClasses(outputClasses).Strategy);

        // The student's mean distillation loss over the held-out rows, in inference mode.
        T HeldOutLoss(IFullModel<T, TInput, TOutput> model, Tensor<T> inputs, Tensor<T> labels)
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            int heldOutRows = inputs.Shape[0];
            double sum = 0.0;
            for (int start = 0; start < heldOutRows; start += batchSize)
            {
                int count = Math.Min(batchSize, heldOutRows - start);
                var batch = SliceLeadingBatch(engine, inputs, start, count);
                var (teacherTarget, adapter, disposeTarget, topIndices) = sparseTeacherForward is not null
                    ? ExecuteSparseTeacherForward(sparseTeacherForward, ValidationAdapter, batch, StudentOutputClasses(nnStudent))
                    : ExecuteTeacherForDistillationBatch(
                        teacherForward,
                        scopedTeacherForward,
                        teacherUsesCompiledPlan,
                        ValidationAdapter,
                        batch,
                        validatedKd.FreezeTeacher,
                        allowSparsePreExtraction,
                        ref teacherWarmedUp,
                        StudentOutputClasses(nnStudent));
                try
                {
                    adapter.CurrentTrueLabelBatch = SliceLeadingBatch(engine, labels, start, count);
                    var target = AsConstantSparseTeacherTargets(teacherTarget, adapter);
                    sum += numOps.ToDouble(adapter.CalculateBatchLoss(PredictTensor(model, batch), target)) * count;
                }
                finally
                {
                    if (topIndices is not null)
                    {
                        adapter.ClearPreExtractedSparseTeacherTargets();
                        topIndices.Dispose();
                    }

                    if (disposeTarget && !ReferenceEquals(teacherTarget, batch)) teacherTarget.Dispose();
                }
            }

            return numOps.FromDouble(sum / heldOutRows);
        }

        // The epoch's component metrics, with the held-out loss or calculator score when there is one, or null when nothing reports them.
        Dictionary<string, T>? TakeEpochMetrics(T monitoredLoss, bool hasHeldOutScore, T heldOutScore)
        {
            var metrics = epochBridge is null ? null : (componentMetrics?.TakeEpoch() ?? new Dictionary<string, T>());
            if (validates && metrics is not null)
            {
                if (hasHeldOutScore)
                {
                    metrics = WithScore(metrics, heldOutScore);
                }
                else
                {
                    metrics["validation_loss"] = monitoredLoss;
                }
            }
            return metrics;
        }

        long optimizerSteps = totalOptimizerSteps;
        bool stopRequested = false;
        T lastStepLoss = numOps.Zero;
        double intervalLossSum = 0.0;
        int intervalLossCount = 0;

        // Logs the component metrics (and the mean step loss) of the steps since the previous report, at the optimizer
        // step. Step-level names carry the "train_" prefix, as the streaming loop's step reporter does, so they never
        // share a history with the epoch-indexed metrics.
        void ReportInterval(int epoch)
        {
            var intervalMetrics = new Dictionary<string, T>();
            foreach (var metric in componentMetrics!.TakeInterval())
                intervalMetrics["train_" + metric.Key] = metric.Value;
            if (intervalLossCount > 0)
                intervalMetrics["train_loss_avg"] = numOps.FromDouble(intervalLossSum / intervalLossCount);
            intervalLossSum = 0.0;
            intervalLossCount = 0;
            int step = optimizerSteps > int.MaxValue ? int.MaxValue : (int)optimizerSteps;
            _trainingMonitor!.LogMetrics(monitorSessionId!, intervalMetrics, step);
            _trainingMonitor.UpdateProgress(monitorSessionId!, step, 0, epoch + 1, totalEpochs);
        }

        try
        {
            (optimizer as Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput>)?.BeginTrainingRun(
                StepsPerEpoch(rows, batchSize) * epochs, epochs);
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                T epochLossSum = numOps.Zero;
                int batchCount = 0;
                if (featureObjective is not null) featureObjective.AttentionWeight = validatedKd.AttentionWeightAt(epoch);

                // A frozen sequential teacher with sparse targets runs over many batches at once, layer by layer; the
                // batches then train in order on their slices of the targets (see TryLayerMajorTeacherTargets).
                (Tensor<T> TopProbs, Tensor<int> TopIndices, DistillationLossAdapter<T> Adapter, int TargetClasses)? layerMajor = null;
                int layerMajorStart = 0, layerMajorRows = 0;
                try
                {
                    for (int start = 0; start < rows; start += batchSize)
                    {
                        int count = Math.Min(batchSize, rows - start);
                        Tensor<T> inputBatch = SliceLeadingBatch(engine, studentInputs, start, count);
                        bool onPolicy = rollout?.NextBatchIsRollout() == true;
                        if (onPolicy)
                            inputBatch = rollout!.RollOut(x => PredictTensor(fullStudent!, x), inputBatch);
                        if (validatedKd.TeacherForward is null && sparseTeacherForward is null
                            && start >= layerMajorStart + layerMajorRows)
                        {
                            if (layerMajor is { } spent)
                            {
                                spent.TopProbs.Dispose();
                                spent.TopIndices.Dispose();
                                layerMajor = null;
                            }
                            int groupRows = Math.Min(rows - start, LayerMajorGroupBatches * batchSize);
                            int groupStart = start;
                            layerMajor = TryLayerMajorTeacherTargets(
                                validatedKd.TeacherModel, validatedKd.FreezeTeacher, allowSparsePreExtraction, AdapterForClasses,
                                () => SliceLeadingBatch(engine, studentInputs, groupStart, groupRows),
                                batchSize, StudentOutputClasses(nnStudent));
                            layerMajorStart = start;
                            layerMajorRows = layerMajor is null ? rows - start : groupRows;
                        }
                        var (effectiveTeacherOutput, lossAdapter, disposeEffectiveTarget, disposableTopIndices) =
                            layerMajor is { } lm && !onPolicy
                            ? SliceLayerMajorTargets(lm, start - layerMajorStart, count)
                            : sparseTeacherForward is not null
                            ? ExecuteSparseTeacherForward(sparseTeacherForward, AdapterForClasses, inputBatch, StudentOutputClasses(nnStudent))
                            : ExecuteTeacherForDistillationBatch(
                                teacherForward,
                                scopedTeacherForward,
                                teacherUsesCompiledPlan,
                                AdapterForClasses,
                                inputBatch,
                                validatedKd.FreezeTeacher,
                                allowSparsePreExtraction,
                                ref teacherWarmedUp,
                                StudentOutputClasses(nnStudent));

                        try
                        {
                            lossAdapter.CurrentTrueLabel = null;
                            lossAdapter.CurrentTrueLabelIndices = null;
                            // A rollout batch is the student's own text: it has no ground-truth labels.
                            lossAdapter.CurrentTrueLabelBatch = targetRows == rows && !onPolicy
                                ? SliceLeadingBatch(engine, studentTargets, start, count)
                                : null;
                            var lossTeacherTarget = AsConstantSparseTeacherTargets(effectiveTeacherOutput, lossAdapter);

                            if (nnStudent is not null && tensorGradOptimizer is not null)
                            {
                                // The student's distillation step binds the auxiliary objective to this batch's input.
                                lossAdapter.AuxiliaryObjective = auxiliaryObjective;

                                T stepLoss = nnStudent.TrainDistillationBatch(
                                    inputBatch,
                                    lossTeacherTarget,
                                    lossAdapter,
                                    tensorGradOptimizer);
                                lastStepLoss = stepLoss;
                                if (reportEpochLoss)
                                {
                                    epochLossSum = AddLossScalars(epochLossSum, stepLoss);
                                    batchCount++;
                                }
                                if (monitorEveryNSteps > 0)
                                {
                                    intervalLossSum += numOps.ToDouble(stepLoss);
                                    intervalLossCount++;
                                }
                            }
                            else
                            {
                                if (reportEpochLoss && !gradientsLeaveLoss && fullStudent is not null)
                                {
                                    if (fullStudent.Predict((TInput)(object)inputBatch) is Tensor<T> predTensor)
                                    {
                                        lastStepLoss = lossAdapter.CalculateBatchLoss(predTensor, lossTeacherTarget);
                                        epochLossSum = AddLossScalars(epochLossSum, lastStepLoss);
                                        batchCount++;
                                    }
                                }

                                var gradients = student.ComputeGradients(
                                    (TInput)(object)inputBatch, (TOutput)(object)lossTeacherTarget, lossAdapter);
                                if (reportEpochLoss && gradientsLeaveLoss && nnStudent is not null)
                                {
                                    lastStepLoss = nnStudent.GetLastLoss();
                                    epochLossSum = AddLossScalars(epochLossSum, lastStepLoss);
                                    batchCount++;
                                }

                                if (typedGradOptimizer is not null && fullStudent is not null)
                                {
                                    StepDistilledModel(typedGradOptimizer, fullStudent, gradients);
                                }
                                else
                                {
                                    student.ApplyGradients(gradients, lr);
                                }
                            }
                        }
                        finally
                        {
                            if (disposableTopIndices is not null)
                            {
                                lossAdapter.ClearPreExtractedSparseTeacherTargets();
                                disposableTopIndices.Dispose();
                            }

                            if (disposeEffectiveTarget && !ReferenceEquals(effectiveTeacherOutput, inputBatch))
                            {
                                effectiveTeacherOutput.Dispose();
                            }
                        }

                        optimizerSteps++;
                        weightAverage?.Update();
                        if (monitorEveryNSteps > 0 && optimizerSteps % monitorEveryNSteps == 0)
                            ReportInterval(firstEpoch + epoch);
                        AutoSaveDistillationCheckpoint(optimizer, firstEpoch + epoch, optimizerSteps, lastStepLoss);
                    }
                }
                finally
                {
                    if (layerMajor is { } last)
                    {
                        last.TopProbs.Dispose();
                        last.TopIndices.Dispose();
                    }
                }

                trainedEpoch = firstEpoch + epoch + 1;
                if (nnStudent is not null && optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> { LearningRateScheduler: not null } scheduled)
                {
                    scheduled.OnEpochEnd(numOps.ToDouble(ResolveEpochDistillationLoss(numOps, epochLossSum, batchCount, nnStudent)));
                }

                if (reportEpochLoss || validates)
                {
                    T epochLoss = ResolveEpochDistillationLoss(numOps, epochLossSum, batchCount, nnStudent);
                    T monitoredLoss = epochLoss;
                    T heldOutScore = numOps.Zero;
                    bool hasHeldOutScore = false;
                    if (validates && heldOut is { } held && fullStudent is not null)
                    {
                        if (heldOutCalculator is not null && held.Inputs is TInput typedHeldIn && held.Labels is TOutput typedHeldOut)
                        {
                            (bool Scored, T Score, T Error) EvalCalculator()
                            {
                                var rows = new HeldOutRows(heldOutCalculator);
                                rows.Predict(fullStudent, typedHeldIn, typedHeldOut, oneSample: false);
                                if (TryScoreHeldOut(fullStudent, rows, null, out var score, out var error))
                                    return (true, score, error);
                                T fallbackLoss = HeldOutLoss(fullStudent, held.Inputs, held.Labels);
                                return (false, numOps.Zero, fallbackLoss);
                            }

                            var evaluated = weightAverage is null ? EvalCalculator() : weightAverage.Run(EvalCalculator);
                            if (evaluated.Scored)
                            {
                                heldOutScore = evaluated.Score;
                                hasHeldOutScore = true;
                            }
                            monitoredLoss = evaluated.Error;
                        }
                        else
                        {
                            monitoredLoss = weightAverage is null
                                ? HeldOutLoss(fullStudent, held.Inputs, held.Labels)
                                : weightAverage.Run(() => HeldOutLoss(fullStudent, held.Inputs, held.Labels));
                        }
                    }

                    if (fullStudent is not null)
                    {
                        bestEpoch?.Offer(firstEpoch + epoch + 1, numOps.ToDouble(monitoredLoss), fullStudent, weightAverage);
                    }

                    validatedKd.OnEpochComplete?.Invoke(firstEpoch + epoch, epochLoss);
                    var epochMetrics = TakeEpochMetrics(monitoredLoss, hasHeldOutScore, heldOutScore);
                    if (epochBridge is not null && !epochBridge.OnEpoch(firstEpoch + epoch, totalEpochs, epochLoss, epochMetrics))
                    {
                        // A callback, stopping criterion, cancellation or monitor issue asked to stop.
                        stopRequested = true;
                        break;
                    }

                    if (stopsEarly && OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(
                        optimizer, epoch, () => monitoredLoss, DistillationEarlyStopping(validatedKd)))
                    {
                        break;
                    }
                }
            }

            // The averaged weights are the result. Written before the auxiliary heads are removed: they were averaged too.
            if (optimizerSteps > totalOptimizerSteps) weightAverage?.SwapIn();
            totalOptimizerSteps = optimizerSteps;
        }
        finally
        {
            // Detaching the auxiliary heads must happen even when ending the session throws; otherwise the returned
            // student keeps the extra trainable heads (changing its parameter count and serialization).
            try
            {
                nnStudent?.EndDistillationTrainingSession();
            }
            finally
            {
                if (lossAdapterSlot is not null) lossAdapterSlot.AuxiliaryObjective = null;
                // A later generation attaches heads of its own, so only the last one's may stay.
                bool last = stopRequested || generation + 1 == generations;
                multiTokenObjective?.Finish(validatedKd.DiscardAuxiliaryHeadsOnExport || !last);
            }
        }

        if (bestEpoch is { Epoch: > 0 } && fullStudent is not null)
        {
            bestEpoch.Restore(trainedEpoch);
            _returnedEpoch = bestEpoch.Epoch;
        }
        else if (trainedEpoch > 0 && (stopRequested || generation + 1 == generations))
        {
            ReportLastEpoch(trainedEpoch, lastEpochReason ?? "no epoch had a finite validation score.");
        }

        return !stopRequested;
    }

    /// <summary>
    /// Saves a checkpoint of the in-memory distillation run through the configured checkpoint manager when its
    /// auto-save policy (<c>ConfigureAutoCheckpointing</c>: every N steps, a wall-clock interval, or on improvement of
    /// the step loss) says this optimizer step should be kept. Without a checkpoint manager it does nothing.
    /// </summary>
    private void AutoSaveDistillationCheckpoint(IOptimizer<T, TInput, TOutput> optimizer, int epoch, long optimizerSteps, T stepLoss)
    {
        if (_checkpointManager is not { } manager || _model is not { } model) return;
        int step = optimizerSteps > int.MaxValue ? int.MaxValue : (int)optimizerSteps;
        // Most steps save nothing; a frequency or interval policy decides that without reading the loss.
        if (manager is CheckpointManagement.CheckpointManagerBase<T, TInput, TOutput> { AutoSaveDependsOnMetric: false } policy
            && !policy.ShouldAutoSaveCheckpoint(step))
        {
            return;
        }

        var metrics = new Dictionary<string, T> { ["loss"] = stepLoss };
        var (metricValue, minimizeMetric) = ResolveAutoCheckpointMetric(metrics);
        manager.TryAutoSaveCheckpoint(model, optimizer, epoch, step, metrics, metricValue: metricValue, shouldMinimize: minimizeMetric);
    }

    private static Tensor<T> PredictTensor(IFullModel<T, TInput, TOutput> model, Tensor<T> input)
        => model.Predict((TInput)(object)input) as Tensor<T>
           ?? throw new NotSupportedException("On-policy rollouts need a student whose predictions are tensors.");

    /// <summary>
    /// The monitor's step-reporting interval (optimizer steps between step-level reports; 0 turns them off): the same
    /// setting the streaming loop's step reporter uses.
    /// </summary>
    private int ResolveMonitorEveryNSteps()
        => (_streamingTrainingOptions ?? new StreamingTrainingOptions<T, TInput, TOutput>()).MonitorEveryNSteps;

    private static T ResolveEpochDistillationLoss(
        INumericOperations<T> numOps,
        T epochLossSum,
        int batchCount,
        NeuralNetworks.NeuralNetworkBase<T>? nnStudent)
        => batchCount > 0
            ? numOps.Divide(epochLossSum, numOps.FromDouble(batchCount))
            : (nnStudent is not null ? nnStudent.GetLastLoss() : numOps.Zero);

    internal static Tensor<T> SliceLeadingBatch(IEngine engine, Tensor<T> tensor, int start, int count)
    {
        if (tensor.Shape.Length == 1)
        {
            var sliced1D = engine.TensorNarrow(tensor, 0, start, count);
            return engine.Reshape(sliced1D.IsContiguous ? sliced1D : sliced1D.Contiguous(), [count, 1]);
        }

        if (start == 0 && count == tensor.Shape[0])
        {
            return tensor;
        }

        var narrowed = engine.TensorNarrow(tensor, 0, start, count);
        return narrowed.IsContiguous ? narrowed : narrowed.Contiguous();
    }

    /// <summary>
    /// Resolves the teacher into a single forward function, whichever way the options express it, that returns one
    /// row of logits per input row.
    /// </summary>
    /// <remarks>
    /// The distillation loops hand the teacher a batch of rows. A teacher written for one sample at a time (it returns
    /// a single row whatever the batch) is run once per row and its rows stacked, so it distills against each row's
    /// own output instead of failing the batch-size check (with one warning, since that costs a teacher call per row);
    /// any other row-count mismatch is an error. A neural-network teacher is put in evaluation mode and, when frozen,
    /// runs with no gradient tape recording (through a compiled plan with borrowed device output when compilation is on).
    /// </remarks>
    private (Func<Tensor<T>, Tensor<T>> Forward, Action<Tensor<T>, Action<Tensor<T>>>? ScopedForward, bool UsesCompiledPlan) ResolveTeacherForward(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd)
    {
        var (forward, rawScopedForward, usesCompiledPlan) = ResolveRawTeacherForward(kd);
        var engine = AiDotNetEngine.Current;
        bool warnedPerRow = false;

        Tensor<T> StackSingleRowTeacher(Tensor<T> input, int rows)
        {
            if (!warnedPerRow)
            {
                warnedPerRow = true;
                System.Diagnostics.Trace.TraceWarning(
                    "[AiDotNet] The distillation teacher returned one row of logits for a batch of " + rows +
                    " rows, so it is run once per row (" + rows + " teacher calls per batch). Return one row per " +
                    "input row to distill a batch in a single teacher call.");
            }

            var perRow = new Tensor<T>[rows];
            var rawPerRow = usesCompiledPlan ? new Tensor<T>[rows] : null;
            try
            {
                for (int r = 0; r < rows; r++)
                {
                    var rowInput = SliceLeadingBatch(engine, input, r, 1);
                    var rowLogits = forward(rowInput);
                    if (rawPerRow is not null && !ReferenceEquals(rowLogits, rowInput) && !ReferenceEquals(rowLogits, input))
                    {
                        rawPerRow[r] = rowLogits;
                    }

                    perRow[r] = rowLogits.Shape.Length > 1
                        ? rowLogits
                        : engine.Reshape(rowLogits, [1, rowLogits.Length]);
                    if (perRow[r].Shape[0] != 1)
                    {
                        throw new InvalidOperationException(
                            $"The distillation teacher returned {perRow[r].Shape[0]} rows of logits for a single input row.");
                    }
                }

                return engine.TensorConcatenate(perRow, 0);
            }
            finally
            {
                if (rawPerRow is not null)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        var reshaped = perRow[r];
                        var raw = rawPerRow[r];
                        if (reshaped is not null && !ReferenceEquals(reshaped, raw) && !ReferenceEquals(reshaped, input))
                        {
                            reshaped.Dispose();
                        }

                        raw?.Dispose();
                    }
                }
            }
        }

        Func<Tensor<T>, Tensor<T>> wrappedForward = input =>
        {
            var logits = forward(input);
            int rows = input.Shape.Length > 1 ? input.Shape[0] : 1;
            int logitRows = logits.Shape.Length > 1 ? logits.Shape[0] : 1;
            if (logitRows == rows)
            {
                return logits;
            }

            if (usesCompiledPlan && !ReferenceEquals(logits, input))
            {
                logits.Dispose();
            }

            if (logitRows != 1 || rows == 0)
            {
                throw new InvalidOperationException(
                    $"The distillation teacher returned {logitRows} rows of logits for a batch of {rows} rows; " +
                    "it must return one row per input row (or a single row for a single-sample input).");
            }

            return StackSingleRowTeacher(input, rows);
        };

        Action<Tensor<T>, Action<Tensor<T>>>? wrappedScopedForward = rawScopedForward is null
            ? null
            : (input, consumer) =>
            {
                int rows = input.Shape.Length > 1 ? input.Shape[0] : 1;
                bool fallbackPerRow = false;
                rawScopedForward(input, logits =>
                {
                    int logitRows = logits.Shape.Length > 1 ? logits.Shape[0] : 1;
                    if (logitRows == rows)
                    {
                        consumer(logits);
                        return;
                    }

                    if (logitRows != 1 || rows == 0)
                    {
                        throw new InvalidOperationException(
                            $"The distillation teacher returned {logitRows} rows of logits for a batch of {rows} rows; " +
                            "it must return one row per input row (or a single row for a single-sample input).");
                    }

                    fallbackPerRow = true;
                });

                if (fallbackPerRow)
                {
                    // The stacked tensor is created here and only borrowed by the consumer (the dense path clones it,
                    // the sparse path extracts its own top-K tensors), so release it once the consumer returns.
                    using var stacked = StackSingleRowTeacher(input, rows);
                    consumer(stacked);
                }
            };

        return (wrappedForward, wrappedScopedForward, usesCompiledPlan);
    }

    private (Func<Tensor<T>, Tensor<T>> Forward, Action<Tensor<T>, Action<Tensor<T>>>? ScopedForward, bool UsesCompiledPlan) ResolveRawTeacherForward(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd)
    {
        bool freeze = kd.FreezeTeacher;
        if (kd.TeacherForward is not null)
        {
            var forwardFn = kd.TeacherForward;
            return (input =>
            {
                using var _ = freeze ? new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>() : null;
                return forwardFn((TInput)(object)input) is Tensor<T> logits
                    ? logits
                    : throw new InvalidOperationException("The distillation TeacherForward did not return a Tensor<T>.");
            }, null, false);
        }

        if (kd.TeacherModel is NeuralNetworks.NeuralNetworkBase<T> nnTeacher)
        {
            if (freeze)
            {
                if (_compilationOptions.Mode != Enums.ExecutionMode.Eager
                    && (_jitCompilationConfig?.Enabled ?? true))
                {
                    var teacherJitConfig = _jitCompilationConfig ?? Configuration.JitCompilationConfig.Default;
                    var compiledTeacher = new Inference.CompiledNeuralPredictor<T>(nnTeacher, teacherJitConfig);
                    bool teacherEvalInitialized = false;
                    Func<Tensor<T>, Tensor<T>> ownedForward = input =>
                    {
                        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                        bool priorTrainingMode = nnTeacher.IsTrainingMode;
                        try
                        {
                            if (priorTrainingMode || !teacherEvalInitialized)
                            {
                                nnTeacher.SetTrainingMode(false);
                                teacherEvalInitialized = true;
                            }
                            var compiledOut = compiledTeacher.Predict(new[] { input });
                            return compiledOut.Length > 0 ? compiledOut[0] : nnTeacher.Predict(input);
                        }
                        finally
                        {
                            if (priorTrainingMode)
                            {
                                nnTeacher.SetTrainingMode(true);
                            }
                        }
                    };
                    Action<Tensor<T>, Action<Tensor<T>>> scopedForward = (input, consumer) =>
                    {
                        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                        bool priorTrainingMode = nnTeacher.IsTrainingMode;
                        try
                        {
                            if (priorTrainingMode || !teacherEvalInitialized)
                            {
                                nnTeacher.SetTrainingMode(false);
                                teacherEvalInitialized = true;
                            }
                            compiledTeacher.PredictWithScopedOutput(input, consumer);
                        }
                        finally
                        {
                            if (priorTrainingMode)
                            {
                                nnTeacher.SetTrainingMode(true);
                            }
                        }
                    };
                    return (ownedForward, scopedForward, true);
                }

                return (input =>
                {
                    using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                    bool priorTrainingMode = nnTeacher.IsTrainingMode;
                    try
                    {
                        nnTeacher.SetTrainingMode(false);
                        return nnTeacher.Predict(input);
                    }
                    finally
                    {
                        nnTeacher.SetTrainingMode(priorTrainingMode);
                    }
                }, null, false);
            }

            return (input => nnTeacher.PredictWithGradients(input), null, false);
        }

        if (kd.TeacherModel is not null)
        {
            var teacherModel = kd.TeacherModel;
            return (input =>
            {
                using var _ = freeze ? new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>() : null;
                return teacherModel.Predict((TInput)(object)input) is Tensor<T> logits
                    ? logits
                    : throw new InvalidOperationException("The distillation TeacherModel did not predict a Tensor<T>.");
            }, null, false);
        }

        if (kd.Teacher is not null)
        {
            var teacher = kd.Teacher;
            return (input =>
            {
                using var _ = freeze ? new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>() : null;
                return teacher.GetLogits((TInput)(object)input) is Tensor<T> logits
                    ? logits
                    : throw new InvalidOperationException("The distillation Teacher did not return Tensor<T> logits.");
            }, null, false);
        }

        if (kd.Teachers is { Length: > 0 } ensemble)
        {
            var teachers = ensemble.ToArray();
            var weights = KnowledgeDistillation.Teachers.EnsembleTeacherModel<T>.ResolveWeights(
                teachers.Length, kd.EnsembleWeights?.ToArray());
            return (input => EnsembleLogits(teachers, weights, input, freeze), null, false);
        }

        throw new InvalidOperationException(
            "ConfigureKnowledgeDistillation requires a teacher. Set one of KnowledgeDistillationOptions." +
            "Teacher, .TeacherModel, .TeacherForward, or .Teachers.");
    }

    /// <summary>The weighted average of the teachers' logits, as <c>EnsembleTeacherModel</c> combines them.</summary>
    private static Tensor<T> EnsembleLogits(
        ITeacherModel<TInput, TOutput>[] teachers, double[] weights, Tensor<T> input, bool freeze)
    {
        using var _ = freeze ? new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>() : null;
        var engine = AiDotNetEngine.Current;
        var factors = ConversionsHelper.FromDoubles<T>(weights);
        Tensor<T>? combined = null;
        for (int i = 0; i < teachers.Length; i++)
        {
            if (teachers[i].GetLogits((TInput)(object)input) is not Tensor<T> logits)
                throw new InvalidOperationException($"Distillation teacher {i} did not return Tensor<T> logits.");
            if (combined is not null && !combined.Shape.ToArray().SequenceEqual(logits.Shape.ToArray()))
                throw new InvalidOperationException(
                    $"Distillation teacher {i} returned logits of shape [{string.Join(", ", logits.Shape.ToArray())}]; the "
                    + $"teachers before it returned [{string.Join(", ", combined.Shape.ToArray())}].");
            var weighted = engine.TensorMultiplyScalar(logits, factors[i]);
            combined = combined is null ? weighted : engine.TensorAdd(combined, weighted);
        }

        return combined ?? throw new InvalidOperationException("The distillation ensemble has no teachers.");
    }

    /// <summary>
    /// Runs the default self-supervised pretraining loop when a method was configured without an explicit
    /// pretrain action: pretrains over the unlabeled inputs, watches for representation collapse, and
    /// probes representation quality. Returns the report. A failure stops the build: the caller asked for
    /// a pretrained model.
    /// </summary>
    private SelfSupervisedLearning.SelfSupervisedLearningPretrainingResult<T>? RunDefaultSelfSupervisedLearningPretraining(
        SelfSupervisedLearning.SelfSupervisedLearningConfig<T> config, TInput x, TOutput y)
    {
        var method = config.Method;
        if (method is null)
        {
            // Only settings were stored, for a pretraining step the caller runs.
            return null;
        }

        if (x is not Tensor<T> data)
        {
            throw new NotSupportedException(
                $"default self-supervised pretraining requires Tensor inputs (got {typeof(TInput).Name}).");
        }

        // Targets feed the optional linear probe; only use them when they line up one-per-sample.
        Tensors.LinearAlgebra.Vector<T>? targets = null;
        try
        {
            var candidate = ConversionsHelper.ConvertToVector<T, TOutput>(y);
            if (candidate.Length == data.Shape[0]) targets = candidate;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The linear probe of the self-supervised pretraining", ex);
        }

        int epochs = config.PretrainingEpochs ?? 5;
        int batchSize = config.BatchSize ?? 32;
        return SelfSupervisedLearning.SelfSupervisedLearningPretrainer.Run(
            method, data, targets, epochs, batchSize);
    }

    /// <summary>
    /// Surfaces the configured model explainer on the result and auto-audits explanation faithfulness —
    /// whether the features the explanation highlights actually drive the model's output.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The audit (see <see cref="Interpretability.FaithfulnessAuditor{T}"/>) runs deletion/insertion and
    /// comprehensiveness/sufficiency perturbation tests against the TRAINED model, which mainstream
    /// explainability libraries omit. It covers tabular models (Matrix input, Vector output): the
    /// configured explainer's global attributions are audited when it implements
    /// <see cref="Interpretability.IGlobalAttributionExplainer{T}"/>, and the model's own feature
    /// importances are audited when they align to the inputs. A failure is surfaced as a warning and never
    /// discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeExplanationFaithfulness(
        AiModelResult<T, TInput, TOutput> result,
        TInput preparedX,
        OptimizationResult<T, TInput, TOutput> optimizationResult)
    {
        if (_configuredModelExplainer is null)
        {
            return;
        }

        try
        {
            // Full-feature training inputs are the audit data; the score function reduces each row to the
            // model's selected features before predicting (perturbing a dropped feature then correctly
            // shows no effect). The test partition (TestResult.X) is not always populated for tabular
            // models, so prepared training data is the reliable source.
            AiDotNet.Tensors.LinearAlgebra.Matrix<T>? testMatrix = null;
            try
            {
                testMatrix = ConversionsHelper.ConvertToMatrix<T, TInput>(preparedX);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                ReportMissing("The explanation faithfulness report", ex, result);
            }


            // Use the TRAINED model (the optimizer's best solution), not the possibly-untrained _model.
            if (optimizationResult.BestSolution is not IFullModel<T, AiDotNet.Tensors.LinearAlgebra.Matrix<T>, AiDotNet.Tensors.LinearAlgebra.Vector<T>> tabularModel
                || testMatrix is null || testMatrix.Rows == 0)
            {
                // Non-tabular models: surface the explainer for on-demand use; no uniform audit path.
                ReportMissing("The explanation faithfulness report", "it covers models with a feature matrix as input only", result);
                result.SetExplainability(_configuredModelExplainer, null);
                return;
            }

            var numOps = MathHelper.GetNumericOperations<T>();

            // Find the input width the model's Predict actually accepts (models differ in whether they
            // expect the raw features, a selected subset, or an intercept-augmented matrix). Probe widths
            // from the full column count downward using the first columns of a row; skip gracefully if
            // none work.
            int width = -1;
            var probeRow = GetRow(testMatrix, 0);
            var probeSpan = probeRow.AsSpan();
            for (int w = testMatrix.Columns; w >= 1; w--)
            {
                try
                {
                    var pm = new AiDotNet.Tensors.LinearAlgebra.Matrix<T>(1, w);
                    probeSpan.Slice(0, w).CopyTo(pm.AsWritableSpan());
                    _ = tabularModel.Predict(pm);
                    width = w;
                    break;
                }
                catch (Exception ex) when (ex is not OperationCanceledException) { /* try a narrower width */ }
            }

            if (width < 0)
            {
                ReportMissing("The explanation faithfulness report", "the model accepted no number of feature columns", result);
                result.SetExplainability(_configuredModelExplainer, null);
                return;
            }

            int scoreWidth = width;
            T Score(AiDotNet.Tensors.LinearAlgebra.Vector<T> row)
            {
                var m = new AiDotNet.Tensors.LinearAlgebra.Matrix<T>(1, scoreWidth);
                row.AsSpan().Slice(0, scoreWidth).CopyTo(m.AsWritableSpan());
                var output = tabularModel.Predict(m);
                return output.Length > 0 ? output[0] : numOps.Zero;
            }

            // Reduce the audit data and attributions to the model's accepted input width, so perturbations,
            // predictions, and attributions all live in the same feature space.
            var auditMatrix = FirstColumns(testMatrix, width);
            var auditor = new Interpretability.FaithfulnessAuditor<T>();

            Interpretability.FaithfulnessReport<T>? explainerFaithfulness = null;
            if (_configuredModelExplainer is Interpretability.IGlobalAttributionExplainer<T> globalExplainer)
            {
                var attributions = globalExplainer.ComputeGlobalAttributions(testMatrix);
                if (attributions.Length >= width)
                {
                    explainerFaithfulness = auditor.Audit(Score, auditMatrix, FirstElements(attributions, width, numOps));
                }
            }

            Interpretability.FaithfulnessReport<T>? modelImportanceFaithfulness = null;
            var importance = TryGetAlignedFeatureImportance(tabularModel, width, numOps);
            if (importance is not null)
            {
                modelImportanceFaithfulness = auditor.Audit(Score, auditMatrix, importance);
            }

            result.SetExplainability(_configuredModelExplainer, new Interpretability.ExplanationFaithfulnessReport<T>
            {
                ExplainerFaithfulness = explainerFaithfulness,
                ExplainerName = _configuredModelExplainer.GetType().Name,
                ModelImportanceFaithfulness = modelImportanceFaithfulness,
            });
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The explanation faithfulness report", ex, result);
            result.SetExplainability(_configuredModelExplainer, null);
        }
    }

    /// <summary>
    /// Builds a feature-importance vector aligned to the input columns from the model's built-in
    /// <c>GetFeatureImportance()</c>, or <c>null</c> when it does not line up.
    /// </summary>
    private static AiDotNet.Tensors.LinearAlgebra.Vector<T>? TryGetAlignedFeatureImportance(
        IFullModel<T, AiDotNet.Tensors.LinearAlgebra.Matrix<T>, AiDotNet.Tensors.LinearAlgebra.Vector<T>> model,
        int columns, INumericOperations<T> numOps)
    {
        try
        {
            var importance = model.GetFeatureImportance();
            if (importance is null || importance.Count != columns) return null;

            // Prefer "feature_i"/"i"-style names to place values in column order; otherwise use insertion order.
            var vecData = new T[columns];
            int idx = 0;
            bool placedByIndex = true;
            foreach (var kv in importance)
            {
                int col = ExtractTrailingIndex(kv.Key);
                if (col >= 0 && col < columns) vecData[col] = kv.Value;
                else { placedByIndex = false; break; }
            }

            if (placedByIndex) return new AiDotNet.Tensors.LinearAlgebra.Vector<T>(vecData);

            var fallbackData = new T[columns];
            foreach (var kv in importance)
            {
                if (idx >= columns) break;
                fallbackData[idx++] = kv.Value;
            }

            return new AiDotNet.Tensors.LinearAlgebra.Vector<T>(fallbackData);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return null;
        }
    }

    private static int ExtractTrailingIndex(string name)
    {
        int i = name.Length - 1;
        while (i >= 0 && char.IsDigit(name[i])) i--;
        return i < name.Length - 1 && int.TryParse(name.Substring(i + 1), out int idx) ? idx : -1;
    }

    /// <summary>
    /// Runs the configured adversarial attack against the trained model over a sweep of perturbation
    /// budgets and surfaces an empirical robustness report (accuracy-vs-budget curve + robustness margin).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Reports more than the single robust-accuracy number typical of robustness tooling: a robustness
    /// curve across budgets (falling back to a single point if the attack ignores live budget changes), the
    /// clean-vs-robust gap, the attack success rate, and the mean perturbation needed to fool the model.
    /// Covers tabular models; a failure (including attacks whose predict contract does not fit the model)
    /// is surfaced as a warning and never discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeAdversarialRobustness(
        AiModelResult<T, TInput, TOutput> result, TInput preparedX, TOutput preparedY,
        OptimizationResult<T, TInput, TOutput> optimizationResult)
    {
        var attacks = RobustnessAuditAttacks();
        if (attacks.Count == 0)
        {
            return;
        }

        try
        {
            AiDotNet.Tensors.LinearAlgebra.Matrix<T>? dataMatrix = null;
            AiDotNet.Tensors.LinearAlgebra.Vector<T>? labelVector = null;
            try
            {
                dataMatrix = ConversionsHelper.ConvertToMatrix<T, TInput>(preparedX);
                labelVector = ConversionsHelper.ConvertToVector<T, TOutput>(preparedY);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                RobustnessLogger.LogWarning(ex, "Robustness audit skipped: the data is not tabular.");
                ReportMissing("The adversarial robustness report", ex, result);
                dataMatrix = null;
            }

            // The audit measures the model the result predicts with: the defended model when adversarial training
            // replaced it at build.
            var auditedModel = result.Model ?? optimizationResult.BestSolution;
            if (auditedModel is not IFullModel<T, AiDotNet.Tensors.LinearAlgebra.Matrix<T>, AiDotNet.Tensors.LinearAlgebra.Vector<T>> tabularModel
                || dataMatrix is null || labelVector is null || dataMatrix.Rows == 0
                || labelVector.Length != dataMatrix.Rows)
            {
                ReportMissing("The adversarial robustness report", "it covers models with a feature matrix as input and one target per row only", result);
                return;
            }

            var numOps = MathHelper.GetNumericOperations<T>();

            // Probe the model's accepted input width (feature selection / intercept augmentation).
            int width = -1;
            var probeRow = GetRow(dataMatrix, 0);
            var probeSpan = probeRow.AsSpan();
            for (int w = dataMatrix.Columns; w >= 1; w--)
            {
                try
                {
                    var pm = new AiDotNet.Tensors.LinearAlgebra.Matrix<T>(1, w);
                    probeSpan.Slice(0, w).CopyTo(pm.AsWritableSpan());
                    _ = tabularModel.Predict(pm);
                    width = w;
                    break;
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    // Expected while probing: a width the model does not accept throws, and the next one is tried.
                    System.Diagnostics.Trace.TraceInformation(
                        $"Robustness audit: the model rejected a {w}-column probe ({ex.GetType().Name}: {ex.Message}).");
                }
            }

            if (width < 0)
            {
                ReportMissing("The adversarial robustness report", "the model accepted no number of feature columns", result);
                return;
            }

            // Correctness band for regression: within a fraction of the label standard deviation.
            var engine = AiDotNetEngine.Current;
            var labelDoubles = engine.TensorCast<T, double>(labelVector.AsTensor()).AsSpan();
            double labelMean = 0;
            for (int i = 0; i < labelDoubles.Length; i++) labelMean += labelDoubles[i];
            labelMean /= labelDoubles.Length;
            double labelVar = 0;
            for (int i = 0; i < labelDoubles.Length; i++) { double dv = labelDoubles[i] - labelMean; labelVar += dv * dv; }
            double tolerance = Math.Max(1e-9, 0.25 * Math.Sqrt(labelVar / Math.Max(1, labelDoubles.Length - 1)));

            double PredictScalar(AiDotNet.Tensors.LinearAlgebra.Matrix<T> sample)
            {
                var reduced = FirstColumns(sample, width);
                var outp = tabularModel.Predict(reduced);
                return outp.Length > 0 ? numOps.ToDouble(outp[0]) : 0.0;
            }

            // Build per-sample inputs/labels in the attack's (TInput, TOutput) space (Matrix row / Vector), over the
            // evaluation subset (RobustnessEvaluationSampleRatio).
            var sampleIndices = RobustnessEvaluationIndices(dataMatrix.Rows);
            int n = sampleIndices.Length;
            var inputs = new TInput[n];
            var labels = new TOutput[n];
            var targets = new double[n];
            var cleanCorrect = new bool[n];
            var dataSpan = dataMatrix.AsSpan();
            var labelSpan = labelVector.AsSpan();
            int dataCols = dataMatrix.Columns;
            for (int s = 0; s < n; s++)
            {
                int i = sampleIndices[s];
                var sample = new AiDotNet.Tensors.LinearAlgebra.Matrix<T>(1, dataCols);
                dataSpan.Slice(i * dataCols, dataCols).CopyTo(sample.AsWritableSpan());
                var lbl = new AiDotNet.Tensors.LinearAlgebra.Vector<T>(new[] { labelSpan[i] });
                inputs[s] = (TInput)(object)sample;
                labels[s] = (TOutput)(object)lbl;
                targets[s] = labelDoubles[i];
                cleanCorrect[s] = Math.Abs(PredictScalar(sample) - targets[s]) <= tolerance;
            }

            double cleanAccuracy = cleanCorrect.Count(c => c) / (double)n;
            var attackModel = (IFullModel<T, TInput, TOutput>)(object)tabularModel;
            var baseEpsilons = attacks.Select(a => a.GetOptions().Epsilon).ToArray();
            double baseEpsilon = baseEpsilons[0] > 0 ? baseEpsilons[0] : 0.1;
            var budgets = RobustnessCurveBudgets(baseEpsilon);
            double headline = budgets.OrderBy(b => Math.Abs(b - baseEpsilon)).First();
            LogRobustnessStep("Robustness audit: {Attacks} attack(s), {Samples} samples, {Budgets} budgets.", attacks.Count, n, budgets.Length);

            var curve = new List<AdversarialRobustness.RobustnessCurvePoint<T>>();
            double robustAtBase = cleanAccuracy;
            double successAtBase = 0;
            double perturbSum = 0; int perturbCount = 0;
            // Empirical robust accuracy is a worst-case measure: a sample must be correct on the clean input and
            // remain correct for every attack tried up to the current budget. Counting adversarial correctness alone
            // can incorrectly reward an attack that happens to repair a clean mistake.
            var robustThroughBudget = cleanCorrect.ToArray();

            try
            {
                foreach (double budget in budgets)
                {
                    bool atHeadline = Math.Abs(budget - headline) < 1e-12;
                    var foolPerturbation = new double?[n];
                    bool ran = false;
                    foreach (var attack in attacks)
                    {
                        attack.GetOptions().Epsilon = budget;
                        TInput[] adversarial;
                        try { adversarial = attack.GenerateAdversarialBatch(inputs, labels, attackModel); }
                        catch (Exception ex) when (ex is not OperationCanceledException)
                        {
                            // The attack could not run (e.g. its predict contract does not fit the model).
                            RobustnessLogger.LogWarning(ex, "Robustness audit: {Attack} failed at budget {Budget}.", attack.GetType().Name, budget);
                            ReportMissing($"The attack {attack.GetType().Name} in the adversarial robustness report", ex, result);
                            continue;
                        }

                        ran = true;
                        for (int i = 0; i < n; i++)
                        {
                            var advInput = adversarial[i];
                            if (advInput is null)
                            {
                                robustThroughBudget[i] = false;
                                continue;
                            }

                            var adv = (AiDotNet.Tensors.LinearAlgebra.Matrix<T>)(object)advInput;
                            bool advCorrect = Math.Abs(PredictScalar(adv) - targets[i]) <= tolerance;
                            robustThroughBudget[i] = robustThroughBudget[i] && advCorrect;
                            if (atHeadline && cleanCorrect[i] && !advCorrect && foolPerturbation[i] is null
                                && attack.CalculatePerturbation(inputs[i], advInput) is AiDotNet.Tensors.LinearAlgebra.Matrix<T> perturbation)
                            {
                                foolPerturbation[i] = FrobeniusNorm(perturbation, numOps);
                            }
                        }
                    }

                    if (!ran)
                    {
                        break; // no attack could run at this budget: stop the sweep.
                    }

                    double robustAcc = robustThroughBudget.Count(r => r) / (double)n;
                    curve.Add(new AdversarialRobustness.RobustnessCurvePoint<T> { Epsilon = budget, RobustAccuracy = robustAcc });
                    if (atHeadline)
                    {
                        robustAtBase = robustAcc;
                        int clean = cleanCorrect.Count(c => c);
                        int flipped = Enumerable.Range(0, n).Count(i => cleanCorrect[i] && !robustThroughBudget[i]);
                        successAtBase = clean > 0 ? flipped / (double)clean : 0;
                        foreach (var p in foolPerturbation)
                        {
                            if (p.HasValue) { perturbSum += p.Value; perturbCount++; }
                        }
                    }
                }
            }
            finally
            {
                for (int a = 0; a < attacks.Count; a++)
                {
                    attacks[a].GetOptions().Epsilon = baseEpsilons[a]; // restore
                }
            }

            if (curve.Count == 0)
            {
                return; // attack never ran successfully.
            }

            bool sweepAvailable = curve.Count > 1 && curve.Select(p => p.RobustAccuracy).Distinct().Count() > 1;
            double auc = curve.Average(p => p.RobustAccuracy);

            result.SetAdversarialRobustnessReport(new AdversarialRobustness.AdversarialRobustnessReport<T>
            {
                AttackName = string.Join("+", attacks.Select(a => a.GetType().Name)),
                CleanAccuracy = cleanAccuracy,
                RobustAccuracy = robustAtBase,
                CleanVsRobustGap = cleanAccuracy - robustAtBase,
                AttackSuccessRate = successAtBase,
                MeanPerturbationToFool = perturbCount > 0 ? perturbSum / perturbCount : 0,
                RobustnessCurve = curve,
                RobustAccuracyAuc = auc,
                SweepAvailable = sweepAvailable,
            });
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            RobustnessLogger.LogWarning(ex, "Adversarial robustness could not be computed; AiModelResult.AdversarialRobustness is null.");
            ReportMissing("The adversarial robustness report", ex, result);
        }
    }

    /// <summary>
    /// Runs the configured certified defense over the test data and surfaces certified accuracy plus, when
    /// an adversarial attack is also configured, the certified-vs-empirical robustness sandwich.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Certifies at the same perturbation budget the empirical attack uses (its epsilon), so certified
    /// accuracy (guaranteed lower bound) and empirical robust accuracy (attack upper bound) sandwich the
    /// true robustness like-for-like. Covers tabular models; a failure is surfaced as a warning and never
    /// discards the trained model. The defense is <c>ConfigureCertifiedDefense</c>, else the robustness
    /// configuration's <c>CustomCertifiedDefense</c> or <c>CertificationMethod</c> engine when
    /// <c>IncludeRobustnessInEvaluation</c> is on.
    /// </para>
    /// </remarks>
    private void ComputeCertifiedRobustness(
        AiModelResult<T, TInput, TOutput> result, TInput preparedX, TOutput preparedY,
        OptimizationResult<T, TInput, TOutput> optimizationResult)
    {
        var certifiedDefense = _configuredCertifiedDefense
            ?? (ActiveRobustnessConfiguration is { IncludeRobustnessInEvaluation: true } ? EffectiveCertifiedDefense() : null);
        if (certifiedDefense is null)
        {
            return;
        }

        try
        {
            AiDotNet.Tensors.LinearAlgebra.Matrix<T>? dataMatrix = null;
            AiDotNet.Tensors.LinearAlgebra.Vector<T>? labelVector = null;
            try
            {
                dataMatrix = ConversionsHelper.ConvertToMatrix<T, TInput>(preparedX);
                labelVector = ConversionsHelper.ConvertToVector<T, TOutput>(preparedY);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                RobustnessLogger.LogWarning(ex, "Certification skipped: the data is not tabular.");
                ReportMissing("The certified robustness report", ex, result);
                dataMatrix = null;
            }

            var certifiedModel = result.Model ?? optimizationResult.BestSolution;
            if (certifiedModel is not IFullModel<T, AiDotNet.Tensors.LinearAlgebra.Matrix<T>, AiDotNet.Tensors.LinearAlgebra.Vector<T>> tabularModel
                || dataMatrix is null || labelVector is null || dataMatrix.Rows == 0
                || labelVector.Length != dataMatrix.Rows)
            {
                ReportMissing("The certified robustness report", "it covers models with a feature matrix as input and one target per row only", result);
                return;
            }

            var sampleIndices = RobustnessEvaluationIndices(dataMatrix.Rows);
            int n = sampleIndices.Length;
            var inputs = new TInput[n];
            var labels = new TOutput[n];
            var dataSpan = dataMatrix.AsSpan();
            var labelSpan = labelVector.AsSpan();
            int dataCols = dataMatrix.Columns;
            for (int s = 0; s < n; s++)
            {
                int i = sampleIndices[s];
                var sample = new AiDotNet.Tensors.LinearAlgebra.Matrix<T>(1, dataCols);
                dataSpan.Slice(i * dataCols, dataCols).CopyTo(sample.AsWritableSpan());
                inputs[s] = (TInput)(object)sample;
                labels[s] = (TOutput)(object)new AiDotNet.Tensors.LinearAlgebra.Vector<T>(new[] { labelSpan[i] });
            }

            var numOps = MathHelper.GetNumericOperations<T>();
            // Certify at the empirical attack's budget so the two bounds are comparable; else a default.
            var auditAttack = RobustnessAuditAttacks().FirstOrDefault();
            double radius = auditAttack is not null && auditAttack.GetOptions().Epsilon > 0
                ? auditAttack.GetOptions().Epsilon
                : 0.1;

            LogRobustnessStep("Certification: {Defense} at radius {Radius} over {Samples} samples.", certifiedDefense.GetType().Name, radius, n);
            var certModel = (IFullModel<T, TInput, TOutput>)(object)tabularModel;
            var metrics = certifiedDefense.EvaluateCertifiedAccuracy(inputs, labels, certModel, numOps.FromDouble(radius));

            // Sandwich: certified accuracy (lower bound) vs the empirical robust accuracy (upper bound) at
            // the same budget, when the adversarial attack audit is available.
            double? empirical = result.AdversarialRobustness?.RobustAccuracy;
            bool sandwich = empirical.HasValue;

            result.SetCertifiedRobustnessReport(new AdversarialRobustness.CertifiedRobustnessReport<T>
            {
                DefenseName = certifiedDefense.GetType().Name,
                RadiusUsed = radius,
                Metrics = metrics,
                EmpiricalRobustAccuracy = empirical,
                CertifiedEmpiricalGap = empirical.HasValue ? empirical.Value - metrics.CertifiedAccuracy : (double?)null,
                SandwichAvailable = sandwich,
            });
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            RobustnessLogger.LogWarning(ex, "Certified robustness could not be computed; AiModelResult.CertifiedRobustness is null.");
            ReportMissing("The certified robustness report", ex, result);
        }
    }

    /// <summary>
    /// Applies the configured compression strategy to the trained weights and surfaces the true
    /// size-versus-accuracy trade-off: a magnitude-ranked Pareto frontier whose every point rebuilds the model
    /// from decompressed weights and re-evaluates it on the prepared data, plus reconstruction error and the
    /// knee (most compression within a retention tolerance).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The operating points come from compressing the smallest-magnitude fraction of weights first (the least
    /// important) and keeping the rest exact — a sensitivity-aware curve computed with only the strategy's
    /// <c>Compress</c>/<c>Decompress</c> contract, so it works uniformly for every strategy. Accuracy retention
    /// is measured by loading the decompressed weights back into a rebuilt model and re-running it, not by a
    /// weight-error proxy. Models with no compressible parameters (e.g. trees, clustering) are skipped, and any
    /// failure is surfaced as a warning that never discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeModelCompression(
        AiModelResult<T, TInput, TOutput> result, TInput preparedX, TOutput preparedY,
        OptimizationResult<T, TInput, TOutput> optimizationResult)
    {
        if (_configuredModelCompressionStrategy is null)
        {
            return;
        }

        try
        {
            if (optimizationResult.BestSolution is not IFullModel<T, TInput, TOutput> model
                || model is not IParameterizable<T, TInput, TOutput> parameterizable
                || parameterizable.ParameterCount <= 0)
            {
                return; // nothing to compress (e.g. trees / clustering expose no trainable weights).
            }

            var numOps = MathHelper.GetNumericOperations<T>();
            var original = parameterizable.GetParameters();
            int len = original.Length;
            if (len == 0)
            {
                return;
            }

            // Baseline predictive loss (RMSE on the prepared data) of the uncompressed, trained model.
            var targets = ConversionsHelper.ConvertToVector<T, TOutput>(preparedY);
            if (targets.Length == 0)
            {
                ReportMissing("The model compression report", "there are no targets to score the compressed model on", result);
                return;
            }

            double baselineLoss = PredictionRmse(model, preparedX, targets, numOps);
            if (double.IsNaN(baselineLoss))
            {
                return;
            }

            // Rank weights by magnitude ascending: compress the least important (smallest) first.
            var engine = AiDotNetEngine.Current;
            var origSpan = original.AsSpan();
            var origDoubles = engine.TensorCast<T, double>(original.AsTensor()).AsSpan();
            var order = new int[len];
            for (int i = 0; i < len; i++) order[i] = i;
            var magnitude = new double[len];
            for (int i = 0; i < len; i++) magnitude[i] = Math.Abs(origDoubles[i]);
            Array.Sort(order, (a, b) => magnitude[a].CompareTo(magnitude[b]));

            int bytesPerElement = typeof(T) == typeof(float) ? 4 : typeof(T) == typeof(decimal) ? 16 : 8;
            long originalBytes = (long)len * bytesPerElement;
            double retentionTolerance = 0.95;

            double[] fractions = { 0.25, 0.5, 0.75, 1.0 };
            var frontier = new List<AiDotNet.ModelCompression.CompressionFrontierPoint<T>>();
            CompressionOperatingPoint? fullPoint = null;

            foreach (double fraction in fractions)
            {
                int k = (int)Math.Round(fraction * len);
                if (k <= 0) continue;
                if (k > len) k = len;

                string point = $"The point for {fraction * 100:0} % of the weights in the model compression report";

                // Gather the k smallest-magnitude weights, compress + decompress just those.
                var subData = new T[k];
                for (int i = 0; i < k; i++) subData[i] = origSpan[order[i]];
                var sub = new AiDotNet.Tensors.LinearAlgebra.Vector<T>(subData);

                (AiDotNet.Tensors.LinearAlgebra.Vector<T> compressed, ICompressionMetadata<T> meta) packed;
                try { packed = _configuredModelCompressionStrategy.Compress(sub); }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    ReportMissing(point, ex, result);
                    continue;
                }

                AiDotNet.Tensors.LinearAlgebra.Vector<T> decompressed;
                try { decompressed = _configuredModelCompressionStrategy.Decompress(packed.compressed, packed.meta); }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    ReportMissing(point, ex, result);
                    continue;
                }
                if (decompressed.Length != k) continue;

                // Scatter the decompressed weights back over the compressed positions; keep the rest exact.
                var mixedData = origSpan.ToArray();
                var decompSpan = decompressed.AsSpan();
                var decompDoubles = engine.TensorCast<T, double>(decompressed.AsTensor()).AsSpan();
                double sqErr = 0;
                for (int i = 0; i < k; i++)
                {
                    int idx = order[i];
                    mixedData[idx] = decompSpan[i];
                    double d = origDoubles[idx] - decompDoubles[i];
                    sqErr += d * d;
                }
                var mixed = new AiDotNet.Tensors.LinearAlgebra.Vector<T>(mixedData);
                double reconstructionError = Math.Sqrt(sqErr / len);

                long compressedBytes;
                try { compressedBytes = _configuredModelCompressionStrategy.GetCompressedSize(packed.compressed, packed.meta); }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    ReportMissing(point, ex, result);
                    continue;
                }
                compressedBytes += (long)(len - k) * bytesPerElement; // the exact remainder still costs bytes.
                double ratio = _configuredModelCompressionStrategy.CalculateCompressionRatio(originalBytes, Math.Max(1, compressedBytes));

                // Rebuild the model from the (partially) compressed weights and re-evaluate for real.
                double compressedLoss;
                try { compressedLoss = PredictionRmse(parameterizable.WithParameters(mixed), preparedX, targets, numOps); }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    ReportMissing(point, ex, result);
                    continue;
                }

                if (double.IsNaN(compressedLoss)) continue;

                double retained = baselineLoss <= 1e-12
                    ? (compressedLoss <= 1e-12 ? 1.0 : 0.0)
                    : baselineLoss / Math.Max(compressedLoss, baselineLoss);

                frontier.Add(new AiDotNet.ModelCompression.CompressionFrontierPoint<T>
                {
                    Fraction = fraction,
                    CompressionRatio = ratio,
                    CompressedSizeBytes = compressedBytes,
                    AccuracyRetained = retained,
                    ReconstructionError = reconstructionError,
                });

                if (Math.Abs(fraction - 1.0) < 1e-9)
                {
                    fullPoint = new CompressionOperatingPoint
                    {
                        CompressedBytes = compressedBytes,
                        Ratio = ratio,
                        Retained = retained,
                        ReconstructionError = reconstructionError,
                        CompressedLoss = compressedLoss,
                    };
                }
            }

            if (frontier.Count == 0)
            {
                return; // strategy could not compress this model's weights.
            }

            // Include the uncompressed operating point. If every compressed point falls below the
            // retention tolerance, this is the only truthful knee: ratio 1 with full retention.
            // Adding it only after at least one strategy point succeeds preserves the "unavailable"
            // behavior for strategies that cannot compress this model at all.
            frontier.Insert(0, new AiDotNet.ModelCompression.CompressionFrontierPoint<T>
            {
                Fraction = 0.0,
                CompressionRatio = 1.0,
                CompressedSizeBytes = originalBytes,
                AccuracyRetained = 1.0,
                ReconstructionError = 0.0,
            });

            // Full-compression headline: prefer the p=1.0 point, else the most-compressed point measured.
            var headline = fullPoint ?? new CompressionOperatingPoint
            {
                CompressedBytes = frontier[frontier.Count - 1].CompressedSizeBytes,
                Ratio = frontier[frontier.Count - 1].CompressionRatio,
                Retained = frontier[frontier.Count - 1].AccuracyRetained,
                ReconstructionError = frontier[frontier.Count - 1].ReconstructionError,
                CompressedLoss = baselineLoss,
            };

            // Knee: the most compression (highest ratio) that still clears the retention tolerance; if none do,
            // fall back to the point that retains the most accuracy.
            AiDotNet.ModelCompression.CompressionFrontierPoint<T>? knee = null;
            foreach (var p in frontier)
            {
                if (p.AccuracyRetained >= retentionTolerance && (knee is null || p.CompressionRatio > knee.CompressionRatio))
                {
                    knee = p;
                }
            }
            if (knee is null)
            {
                foreach (var p in frontier)
                {
                    if (knee is null || p.AccuracyRetained > knee.AccuracyRetained) knee = p;
                }
            }

            result.SetModelCompressionReport(new AiDotNet.ModelCompression.ModelCompressionReport<T>
            {
                StrategyName = _configuredModelCompressionStrategy.GetType().Name,
                ParameterCount = parameterizable.ParameterCount,
                OriginalSizeBytes = originalBytes,
                CompressedSizeBytes = headline.CompressedBytes,
                CompressionRatio = headline.Ratio,
                AccuracyRetained = headline.Retained,
                ReconstructionError = headline.ReconstructionError,
                BaselineLoss = baselineLoss,
                CompressedLoss = headline.CompressedLoss,
                Frontier = frontier,
                KneeFraction = knee?.Fraction ?? 0,
                KneeCompressionRatio = knee?.CompressionRatio ?? 0,
                KneeAccuracyRetained = knee?.AccuracyRetained ?? 0,
                RetentionTolerance = retentionTolerance,
                SweepAvailable = frontier.Count > 1,
            });
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The model compression report", ex, result);
        }
    }

    /// <summary>A compressed model's headline metrics at one operating point.</summary>
    private sealed class CompressionOperatingPoint
    {
        public long CompressedBytes { get; init; }
        public double Ratio { get; init; }
        public double Retained { get; init; }
        public double ReconstructionError { get; init; }
        public double CompressedLoss { get; init; }
    }

    /// <summary>Root-mean-square error between a model's predictions on <paramref name="preparedX"/> and the targets.</summary>
    private static double PredictionRmse(
        IFullModel<T, TInput, TOutput> model, TInput preparedX,
        AiDotNet.Tensors.LinearAlgebra.Vector<T> targets, INumericOperations<T> numOps)
    {
        var predictions = model.Predict(preparedX);
        var predVector = ConversionsHelper.ConvertToVector<T, TOutput>(predictions);
        int m = Math.Min(predVector.Length, targets.Length);
        if (m == 0) return double.NaN;
        var engine = AiDotNetEngine.Current;
        var predSlice = engine.TensorCast<T, double>(engine.TensorNarrow(predVector.AsTensor(), 0, 0, m));
        var targetSlice = engine.TensorCast<T, double>(engine.TensorNarrow(targets.AsTensor(), 0, 0, m));
        var diff = engine.TensorSubtract(predSlice, targetSlice);
        double sum = engine.TensorSum(engine.TensorMultiply(diff, diff));
        return Math.Sqrt(sum / m);
    }

    /// <summary>
    /// Grades the configured time-series decomposition and surfaces it on <c>AiModelResult.TimeSeriesDecomposition</c>:
    /// trend/seasonal strength, residual whiteness, additive reconstruction fidelity, and a held-out forecast-skill
    /// comparison of decomposition-based forecasting against a random-walk baseline.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Re-decomposes the model's actual training target when the configured method can be re-instantiated on a new
    /// series; otherwise it grades the configured instance's own components and says so via the analyzed-series
    /// source. Any failure is surfaced as a warning and never discards the trained model.
    /// </para>
    /// </remarks>
    private void ComputeTimeSeriesDecomposition(
        AiModelResult<T, TInput, TOutput> result, TOutput preparedY)
    {
        var configuredDecomposition = ((_model as IConfigurableModel<T>)?.GetOptions() as TimeSeriesRegressionOptions<T>)?.TimeSeriesDecomposition;
        if (configuredDecomposition is null)
        {
            return;
        }

        try
        {
            var numOps = MathHelper.GetNumericOperations<T>();

            // Prefer re-decomposing the model's own target series; fall back to the configured instance.
            var source = DecompositionMethods.TimeSeriesDecomposition.DecompositionAnalysisSource.ConfiguredInstance;
            ITimeSeriesDecomposition<T> decomposition = configuredDecomposition;
            AiDotNet.Tensors.LinearAlgebra.Vector<T>? target = null;
            try { target = ConversionsHelper.ConvertToVector<T, TOutput>(preparedY); }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                ReportMissing("The decomposition of the training target", ex, result);
            }

            if (target is not null && target.Length >= 8)
            {
                var redecomposed = TryRedecompose(configuredDecomposition, target);
                if (redecomposed is not null)
                {
                    decomposition = redecomposed;
                    source = DecompositionMethods.TimeSeriesDecomposition.DecompositionAnalysisSource.TargetSeries;
                }
            }

            var series = ToDoubleArray(decomposition.TimeSeries, numOps);
            int n = series.Length;
            if (n < 4)
            {
                return;
            }

            var present = new List<DecompositionComponentType>();
            foreach (var kv in decomposition.GetComponents())
            {
                if (kv.Value is AiDotNet.Tensors.LinearAlgebra.Vector<T> cv && cv.Length == n) present.Add(kv.Key);
            }

            // A multiplicative split is graded on logarithms, where it is a sum too.
            (double[]? trend, double[]? seasonal, double[]? exposed, bool multiplicative) = AdditiveParts(decomposition, numOps, n);
            double[] level = multiplicative ? Array.ConvertAll(series, Math.Log) : series;

            // Derive a residual for the strength measures when the method did not expose one.
            double[] residual = exposed ?? level.Select((value, i) => value - (trend?[i] ?? 0) - (seasonal?[i] ?? 0)).ToArray();

            // A moving average has no trend near the ends of the series; only complete times are graded.
            var graded = new List<int>();
            for (int i = 0; i < n; i++)
            {
                double sum = (trend?[i] ?? 0) + (seasonal?[i] ?? 0) + residual[i];
                if (!double.IsNaN(sum) && !double.IsInfinity(sum)) graded.Add(i);
            }

            if (graded.Count < 4)
            {
                return;
            }

            double[] rest = graded.Select(i => residual[i]).ToArray();
            double varR = VarianceD(rest);
            double Strength(double[]? component)
            {
                if (component is null) return 0;
                double v = VarianceD(graded.Select(i => component[i] + residual[i]).ToArray());
                return v <= 1e-12 ? 0 : Math.Max(0, 1 - varR / v);
            }

            double trendStrength = Strength(trend), seasonalStrength = Strength(seasonal);
            double residualAcf1 = Acf1D(rest);
            double whiteBand = 2.0 / Math.Sqrt(rest.Length);
            bool residualHasStructure = Math.Abs(residualAcf1) > whiteBand;

            // Reconstruction fidelity only means something when the method exposed a real residual (else it is
            // tautologically exact because we derived the residual from the series).
            static double Observed(ITimeSeriesDecomposition<T> fit, int position, double value)
                => fit is DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionBase<T> known
                    ? known.ToObservedScale(position, value) : value;

            double reconstructionError = 0;
            bool reconstructionAvailable = exposed is not null && trend is not null;
            if (reconstructionAvailable && trend is not null)
            {
                double sq = 0;
                foreach (int i in graded)
                {
                    double sum = trend[i] + (seasonal?[i] ?? 0) + residual[i];
                    double d = series[i] - Observed(decomposition, i, multiplicative ? Math.Exp(sum) : sum);
                    sq += d * d;
                }
                reconstructionError = Math.Sqrt(sq / graded.Count);
            }

            // Held-out forecast value: decomposition-based forecast vs a random-walk baseline on a tail. The part before the
            // tail is decomposed on its own, so the forecast knows nothing about the values it is graded on.
            int horizon = Math.Max(1, Math.Min(n / 5, 24));
            int trainEnd = n - horizon;
            bool forecastEvaluated = false;
            double decompRmse = 0, naiveRmse = 0, forecastSkill = 0;
            if (trainEnd >= 4 && TryRedecompose(decomposition, decomposition.TimeSeries.GetSubVector(0, trainEnd)) is { } head)
            {
                (double[]? headTrend, double[]? headSeasonal, _, bool headMultiplicative) = AdditiveParts(head, numOps, trainEnd);
                double[] before = series.Take(trainEnd).ToArray();
                if (headMultiplicative) before = Array.ConvertAll(before, Math.Log);
                int period = DetectPeriod(headSeasonal ?? before, trainEnd);
                // Linear trend extrapolation from the last known trend values.
                double[] trendSource = headTrend ?? before;
                int known = Array.FindLastIndex(trendSource, value => !double.IsNaN(value) && !double.IsInfinity(value)) + 1;
                int first = known;
                while (first > 0 && known - first < Math.Max(2 * period, 10)
                    && !double.IsNaN(trendSource[first - 1]) && !double.IsInfinity(trendSource[first - 1])) first--;
                if (known - first >= 2)
                {
                    (double slope, double intercept) = FitLine(trendSource, first, known - first);
                    double sqD = 0, sqN = 0;
                    double lastTrain = series[trainEnd - 1];
                    for (int i = 0; i < horizon; i++)
                    {
                        double sum = slope * (trainEnd + i - first) + intercept;
                        if (headSeasonal is not null) sum += headSeasonal[trainEnd - period + (i % period)];
                        double predicted = Observed(head, trainEnd + i, headMultiplicative ? Math.Exp(sum) : sum);
                        double actual = series[trainEnd + i];
                        sqD += (actual - predicted) * (actual - predicted);
                        sqN += (actual - lastTrain) * (actual - lastTrain);
                    }
                    decompRmse = Math.Sqrt(sqD / horizon);
                    naiveRmse = Math.Sqrt(sqN / horizon);
                    forecastSkill = naiveRmse <= 1e-12 ? 0 : 1 - decompRmse / naiveRmse;
                    forecastEvaluated = true;
                }
            }

            result.SetTimeSeriesDecompositionReport(new DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionReport<T>
            {
                MethodName = configuredDecomposition.GetType().Name,
                SeriesLength = n,
                AnalyzedSeries = source,
                ComponentsPresent = present,
                TrendStrength = trendStrength,
                SeasonalStrength = seasonalStrength,
                ResidualAutocorrelation = residualAcf1,
                ResidualHasStructure = residualHasStructure,
                ReconstructionError = reconstructionError,
                ReconstructionAvailable = reconstructionAvailable,
                ForecastHorizon = forecastEvaluated ? horizon : 0,
                DecompositionForecastRmse = decompRmse,
                NaiveForecastRmse = naiveRmse,
                ForecastSkill = forecastSkill,
                ForecastEvaluated = forecastEvaluated,
            });
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The time-series decomposition report", ex, result);
        }
    }

    /// <summary>
    /// Decomposes a new series with the configured method and its settings, or returns null if that is not possible. The built-in
    /// methods know how; a method from outside the library is created again when its series is its only required argument.
    /// </summary>
    private static ITimeSeriesDecomposition<T>? TryRedecompose(
        ITimeSeriesDecomposition<T> template, AiDotNet.Tensors.LinearAlgebra.Vector<T> series)
    {
        var type = template.GetType();
        // OnSeries is internal. An external subclass inherits its base factory and cannot
        // override it, so recreate that subclass through its public vector constructor.
        if (type.Assembly == typeof(DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionBase<T>).Assembly
            && template is DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionBase<T> known)
        {
            try
            {
                if (known.OnSeries(series) is { } sameSettings && sameSettings.GetType() == type) return sameSettings;
            }
            catch (ArgumentException ex)
            {
                // The settings do not fit the target series, such as a period longer than half of it.
                System.Diagnostics.Trace.TraceWarning(
                    $"Time-series decomposition audit: {type.Name} could not decompose the target series with its settings, so the configured instance is graded: {ex.Message}");
                return null;
            }
        }

        var ctors = type.GetConstructors();
        Array.Sort(ctors, (a, b) => a.GetParameters().Length.CompareTo(b.GetParameters().Length));
        foreach (var ctor in ctors)
        {
            var ps = ctor.GetParameters();
            if (ps.Length == 0 || ps[0].ParameterType != typeof(AiDotNet.Tensors.LinearAlgebra.Vector<T>)) continue;

            var args = new object?[ps.Length];
            args[0] = series;
            bool ok = true;
            for (int i = 1; i < ps.Length; i++)
            {
                if (ps[i].HasDefaultValue) args[i] = ps[i].DefaultValue;
                else { ok = false; break; }
            }
            if (!ok) continue;
            try { return ctor.Invoke(args) as ITimeSeriesDecomposition<T>; }
            catch (Exception ex)
            {
                // A constructor that rejects this series leaves the next candidate to try.
                // Invoke wraps the constructor's own failure; log the whole chain so the cause is visible.
                System.Diagnostics.Trace.TraceInformation(
                    $"Time-series decomposition audit: {type.Name}({ps.Length} parameters) could not rebuild over the series: {ex}");
            }
        }

        return null;
    }

    /// <summary>The components as parts of a sum: those of a multiplicative split as logarithms.</summary>
    private static (double[]? Trend, double[]? Seasonal, double[]? Residual, bool Multiplicative) AdditiveParts(
        ITimeSeriesDecomposition<T> d, INumericOperations<T> numOps, int n)
    {
        bool multiplicative = d is DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionBase<T> { IsMultiplicative: true };
        double[]? Part(params DecompositionComponentType[] types)
        {
            double[]? values = GetComponentArray(d, numOps, n, types);
            return values is not null && multiplicative ? Array.ConvertAll(values, Math.Log) : values;
        }

        return (Part(DecompositionComponentType.Trend, DecompositionComponentType.TrendCycle), Part(DecompositionComponentType.Seasonal),
            Part(DecompositionComponentType.Residual, DecompositionComponentType.Irregular), multiplicative);
    }

    private static double[]? GetComponentArray(
        ITimeSeriesDecomposition<T> d, INumericOperations<T> numOps, int n, params DecompositionComponentType[] types)
    {
        foreach (var t in types)
        {
            if (d.GetComponent(t) is AiDotNet.Tensors.LinearAlgebra.Vector<T> v && v.Length == n)
                return ToDoubleArray(v, numOps);
        }

        return null;
    }

    private static double[] ToDoubleArray(AiDotNet.Tensors.LinearAlgebra.Vector<T> v, INumericOperations<T> numOps)
    {
        if (v.Length == 0) return Array.Empty<double>();
        return AiDotNetEngine.Current.TensorCast<T, double>(v.AsTensor()).ToArray();
    }

    private static double VarianceD(double[] x)
    {
        if (x.Length < 2) return 0;
        double mean = 0;
        for (int i = 0; i < x.Length; i++) mean += x[i];
        mean /= x.Length;
        double s = 0;
        for (int i = 0; i < x.Length; i++) { double d = x[i] - mean; s += d * d; }
        return s / (x.Length - 1);
    }

    private static double Acf1D(double[] x)
    {
        int n = x.Length;
        if (n < 2) return 0;
        double mean = 0;
        for (int i = 0; i < n; i++) mean += x[i];
        mean /= n;
        double num = 0, den = 0;
        for (int i = 0; i < n; i++) { double d = x[i] - mean; den += d * d; }
        for (int i = 1; i < n; i++) num += (x[i] - mean) * (x[i - 1] - mean);
        return den <= 1e-12 ? 0 : num / den;
    }

    private static double AcfLagD(double[] x, int lag, int count)
    {
        if (count <= lag + 1) return 0;
        double mean = 0;
        for (int i = 0; i < count; i++) mean += x[i];
        mean /= count;
        double num = 0, den = 0;
        for (int i = 0; i < count; i++) { double d = x[i] - mean; den += d * d; }
        for (int i = lag; i < count; i++) num += (x[i] - mean) * (x[i - lag] - mean);
        return den <= 1e-12 ? 0 : num / den;
    }

    /// <summary>Estimates the seasonal period as the lag (2..count/2) of strongest autocorrelation, else 1.</summary>
    private static int DetectPeriod(double[] x, int count)
    {
        int best = 1;
        double bestAcf = 0.2; // require meaningful periodicity to claim a season.
        int maxLag = count / 2;
        for (int lag = 2; lag <= maxLag; lag++)
        {
            double a = AcfLagD(x, lag, count);
            if (a > bestAcf) { bestAcf = a; best = lag; }
        }

        return best;
    }

    /// <summary>Least-squares line (slope, intercept) over <paramref name="len"/> points of <paramref name="x"/> from <paramref name="start"/>, with local index 0..len-1.</summary>
    private static (double slope, double intercept) FitLine(double[] x, int start, int len)
    {
        if (len < 2) return (0, len == 1 ? x[start] : 0);
        double sx = 0, sy = 0, sxy = 0, sxx = 0;
        for (int i = 0; i < len; i++)
        {
            double xi = i;
            double yi = x[start + i];
            sx += xi; sy += yi; sxy += xi * yi; sxx += xi * xi;
        }
        double denom = len * sxx - sx * sx;
        if (Math.Abs(denom) < 1e-12) return (0, sy / len);
        double slope = (len * sxy - sx * sy) / denom;
        double intercept = (sy - slope * sx) / len;
        return (slope, intercept);
    }

    private static double FrobeniusNorm(AiDotNet.Tensors.LinearAlgebra.Matrix<T> m, INumericOperations<T> numOps)
    {
        if (m.Rows == 0 || m.Columns == 0) return 0.0;
        var engine = AiDotNetEngine.Current;
        var d = engine.TensorCast<T, double>(Tensor<T>.FromMatrix(m));
        return Math.Sqrt(engine.TensorSum(engine.TensorMultiply(d, d)));
    }

    private static AiDotNet.Tensors.LinearAlgebra.Vector<T> GetRow(AiDotNet.Tensors.LinearAlgebra.Matrix<T> m, int row)
    {
        var v = new AiDotNet.Tensors.LinearAlgebra.Vector<T>(m.Columns);
        m.AsSpan().Slice(row * m.Columns, m.Columns).CopyTo(v.AsWritableSpan());
        return v;
    }

    private static AiDotNet.Tensors.LinearAlgebra.Matrix<T> FirstColumns(AiDotNet.Tensors.LinearAlgebra.Matrix<T> m, int width)
    {
        if (width >= m.Columns) return m;
        var reduced = new AiDotNet.Tensors.LinearAlgebra.Matrix<T>(m.Rows, width);
        var src = m.AsSpan();
        var dst = reduced.AsWritableSpan();
        int srcCols = m.Columns;
        for (int i = 0; i < m.Rows; i++)
            src.Slice(i * srcCols, width).CopyTo(dst.Slice(i * width, width));
        return reduced;
    }

    private static AiDotNet.Tensors.LinearAlgebra.Vector<T> FirstElements(
        AiDotNet.Tensors.LinearAlgebra.Vector<T> v, int width, INumericOperations<T> numOps)
    {
        if (v.Length == width) return v;
        var reduced = new AiDotNet.Tensors.LinearAlgebra.Vector<T>(width);
        int count = Math.Min(width, v.Length);
        v.AsSpan().Slice(0, count).CopyTo(reduced.AsWritableSpan().Slice(0, count));
        return reduced;
    }

    /// <summary>Extracts a single row of a 2-D tensor as a [1, features] tensor.</summary>
    private static Tensor<T> RowTensor(Tensor<T> matrix, int row)
    {
        return AiDotNetEngine.Current.TensorNarrow(matrix, 0, row, 1).Contiguous();
    }

    /// <summary>
    /// Trains the configured model on the current task through a continual learner (built around that same
    /// model), preserving prior tasks, and stashes the task result plus the all-tasks retention report.
    /// </summary>
    /// <remarks>
    /// <para>
    /// There is one model: the continual learner is constructed around <paramref name="model"/> (from
    /// ConfigureModel), so training this task updates that model in place with anti-forgetting. The
    /// strategy defaults to Elastic Weight Consolidation with experience replay (a regularization+rehearsal
    /// hybrid). After learning, all tasks seen so far are re-evaluated into a retention report.
    /// </para>
    /// </remarks>
    private void RunContinualLearningTraining(IFullModel<T, TInput, TOutput> model, TInput xTrain, TOutput yTrain)
    {
        var lossFunction = _configuredLossFunction ?? model.DefaultLossFunction;
        var config = _continualLearningConfig ?? new ContinualLearning.Config.ContinualLearnerConfig<T>();
        var learner = ContinualLearning.ContinualLearningTrainerFactory.Create(
            _continualLearningStrategy, model, lossFunction, config);

        var taskData = BuildContinualTaskDataset(xTrain, yTrain);
        _continualLearningTaskResult = learner.LearnTask(taskData);

        try
        {
            _continualLearningRetention = learner.EvaluateAllTasks();
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The continual-learning retention report", ex);
        }
    }

    /// <summary>
    /// Builds a per-sample dataset for the current continual-learning task from the batched training data.
    /// </summary>
    /// <remarks>
    /// Continual learners iterate per sample, so the batched <paramref name="xTrain"/>/<paramref
    /// name="yTrain"/> are split into individual rows. Supported for Tensor-shaped inputs/targets (the
    /// neural-network case); other shapes throw a clear error.
    /// </remarks>
    private ActiveLearning.Data.InMemoryDataset<T, TInput, TOutput> BuildContinualTaskDataset(TInput xTrain, TOutput yTrain)
    {
        if (xTrain is not Tensor<T> xTensor || yTrain is not Tensor<T> yTensor)
        {
            throw new NotSupportedException(
                "continual learning currently requires Tensor-shaped training inputs and targets " +
                $"(got {typeof(TInput).Name}/{typeof(TOutput).Name}).");
        }

        int rows = xTensor.Shape[0];
        var inputs = new TInput[rows];
        var outputs = new TOutput[rows];
        for (int i = 0; i < rows; i++)
        {
            inputs[i] = (TInput)(object)RowTensor(xTensor, i);
            outputs[i] = (TOutput)(object)RowTensor(yTensor, i);
        }

        return new ActiveLearning.Data.InMemoryDataset<T, TInput, TOutput>(inputs, outputs, hasLabels: true);
    }

    /// <summary>
    /// Runs a cross-validator supplied to <c>ConfigureCrossValidation</c> and attaches its result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Cross-validation runs on ALL the rows, not the train partition, and prepares them per fold: it does its own
    /// per-fold splitting, so handing it an already-split partition would nest one split inside
    /// another and shrink every fold. It runs after the main fit so the returned model is the one
    /// the caller asked for — the cross-validation reports how that configuration generalizes rather
    /// than replacing it.
    /// </para>
    /// <para>
    /// A cross-validator that fails fails the build, with its own exception as the inner one: its scores were asked for,
    /// and a null result reads as "not performed".
    /// </para>
    /// </remarks>
    private void RunConfiguredCrossValidation(
        AiModelResult<T, TInput, TOutput> result,
        TInput x, TOutput y,
        IOptimizer<T, TInput, TOutput>? optimizer,
        TrainingRowData<T, TInput, TOutput>? rowData)
    {
        var untrained = _untrainedForFolds ?? _model;
        var indicators = _indicatorsForFolds;
        _untrainedForFolds = null;
        _indicatorsForFolds = null;
        if (_crossValidator is null || untrained is null || optimizer is null)
        {
            return;
        }

        if (indicators is not null)
        {
            rowData = rowData is null ? new TrainingRowData<T, TInput, TOutput>() : TrainingRows.Copy(rowData);
            rowData.Indicators = indicators;
        }

        try
        {
            result.CrossValidationResult = CrossValidators.CrossValidatorBase<T, TInput, TOutput>.Validate(
                _crossValidator, untrained, x, y, CreateFoldOptimizer(untrained, optimizer), FoldPreparation(), rowData);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            string fold = (_crossValidator as CrossValidators.CrossValidatorBase<T, TInput, TOutput>)?.RunningFold is { } running
                ? $" in {running}"
                : string.Empty;
            throw new InvalidOperationException(
                $"Cross-validation with {ModelName(_crossValidator)} failed{fold}: {ex.Message} To build the model without " +
                $"cross-validation scores, remove {nameof(ConfigureCrossValidation)}.", ex);
        }
    }

    // The model as it was before a search or the final training, which see the rows that the folds are scored on. A model
    // that fits completely in Train starts over each time and needs no copy.
    private IFullModel<T, TInput, TOutput>? _untrainedForFolds;

    // Who was treated or whose event was observed. The final training uses them up, and copies of the model don't have them.
    private Vector<int>? _indicatorsForFolds;

    private void KeepUntrainedModelForFolds()
    {
        _untrainedForFolds = _crossValidator is not null && _model is not null and not IDirectFitModel { FitsInTrain: true }
            ? _model.DeepCopy()
            : null;
        _indicatorsForFolds = _crossValidator is not null && _model is IRowIndicatorModel receiver
            ? receiver.GetWaitingIndicators()
            : null;
    }

    /// <summary>
    /// A copy of the optimizer with a trial's values. They are set before it is built, because some optimizers read their
    /// options only then. An optimizer that cannot be copied gets them itself and starts over.
    /// </summary>
    private IOptimizer<T, TInput, TOutput> CreateSearchedOptimizer(
        IOptimizer<T, TInput, TOutput> configured, IFullModel<T, TInput, TOutput> model, Dictionary<string, object> values)
    {
        var draft = CreateFoldOptimizer(model, configured);
        ApplyTrialHyperparameters(draft.GetOptions(), values);
        var searched = ReferenceEquals(draft, configured) ? configured : CreateFoldOptimizer(model, draft);
        if (searched is OptimizerBase<T, TInput, TOutput> restarted) restarted.RestartWithItsOptions();
        else searched.Reset();
        searched.SetModel(model);
        if (!ReferenceEquals(searched, configured) && searched is OptimizerBase<T, TInput, TOutput> own
            && configured is OptimizerBase<T, TInput, TOutput> { DataParallel: { } processes })
        {
            processes.Connect(own);
        }

        return searched;
    }

    /// <summary>
    /// Copies a result with every score negated. The search optimizer keeps its own trials as it ranked them.
    /// </summary>
    private static HyperparameterOptimizationResult<T> WithNegatedScores(HyperparameterOptimizationResult<T> result)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var trials = result.AllTrials.ToDictionary(trial => trial, trial => trial.WithScores(ops.Negate));
        var best = result.BestTrial is null ? null
            : trials.TryGetValue(result.BestTrial, out var copy) ? copy : result.BestTrial.WithScores(ops.Negate);
        return new HyperparameterOptimizationResult<T>
        {
            BestTrial = best,
            AllTrials = result.AllTrials.Select(trial => trials[trial]).ToList(),
            BestParameters = result.BestParameters,
            BestObjectiveValue = best is null ? result.BestObjectiveValue : best.ObjectiveValue,
            SearchSpace = result.SearchSpace,
            TotalTrials = result.TotalTrials,
            CompletedTrials = result.CompletedTrials,
            PrunedTrials = result.PrunedTrials,
            FailedTrials = result.FailedTrials,
            TotalTime = result.TotalTime,
            StartTime = result.StartTime,
            EndTime = result.EndTime,
        };
    }

    /// <summary>
    /// A copy of the optimizer for the folds, so that the returned model's optimizer keeps the state of the final
    /// training. An optimizer that cannot be copied is lent to the folds.
    /// </summary>
    private IOptimizer<T, TInput, TOutput> CreateFoldOptimizer(
        IFullModel<T, TInput, TOutput> untrained, IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (optimizer is not GradientBasedOptimizerBase<T, TInput, TOutput> trained) return optimizer;
        GradientBasedOptimizerBase<T, TInput, TOutput> copy;
        try
        {
            copy = (GradientBasedOptimizerBase<T, TInput, TOutput>)CloneEngine.RebuildOptimizer(trained, untrained);
        }
        catch (InvalidOperationException ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] Could not rebuild {trained.GetType().FullName} for {untrained.GetType().FullName}. Reusing the original optimizer. {ex}");
            return optimizer;
        }

        copy.CallerChoseModelLoss = _configuredLossFunction is not null;
        if (_cacheConfig is not null) copy.ApplyCacheConfiguration(_cacheConfig);
        if (_regularization is not null) copy.SetRegularization(_regularization);
        if (_mixedPrecisionConfig is not null && trained.IsMixedPrecisionEnabled)
        {
            copy.EnableMixedPrecision(ResolveMixedPrecisionConfig(_mixedPrecisionConfig));
        }

        return copy;
    }

    /// <summary>
    /// Pushes a loss supplied to <c>ConfigureLossFunction</c> into the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The loss is set on the MODEL rather than kept in the facade, because the facade's own loss
    /// variable is only used to report an epoch metric — gradients come from the model's loss. Once
    /// the model's <c>DefaultLossFunction</c> reflects the caller's choice,
    /// <c>GradientBasedOptimizerBase.OnModelChanged</c> adopts it into the optimizer too, so the
    /// loss that is optimized and the loss that is reported are the same object.
    /// </para>
    /// <para>
    /// A model whose loss is intrinsic to its architecture throws from <c>SetLossFunction</c>; a
    /// model that does not implement <see cref="ISupportsLossFunction{T}"/> at all is reported here.
    /// Both are preferable to accepting the call and ignoring it.
    /// </para>
    /// </remarks>
    private void ApplyConfiguredLossFunction()
    {
        if (_configuredLossFunction is null || _model is null)
        {
            return;
        }

        if (_model is not ISupportsLossFunction<T> supportsLoss)
        {
            throw new NotSupportedException(
                $"ConfigureLossFunction was called, but model '{_model.GetType().Name}' does not support " +
                "replacing its loss function, so the configured loss would have been ignored. Remove the " +
                "call, or supply the loss through the model's own constructor/options.");
        }

        supportsLoss.SetLossFunction(_configuredLossFunction);
    }

    /// <summary>
    /// Pushes a scheduler supplied to <c>ConfigureLearningRateScheduler</c> into the optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gradient optimizers already own scheduler support — they read
    /// <c>GradientBasedOptimizerOptions.LearningRateScheduler</c> on construction and tick it from
    /// <c>OnEpochEnd</c>/<c>OnBatchEnd</c>. So the scheduler is handed to the optimizer's options
    /// rather than stepped from here. The facade deliberately does not touch the learning rate
    /// itself: an earlier version decayed a facade-local rate per epoch alongside the optimizer's
    /// own schedule and bypassed <c>Step()</c>, which is the duplicate-decay bug documented above
    /// the streaming loop.
    /// </para>
    /// <para>
    /// There is no conflict to arbitrate with <c>UseAdaptiveLearningRate</c>: that flag is itself a
    /// schedule (shrink while improving, grow while stalled), and the optimizer now expresses it as
    /// an <c>AdaptiveFitnessScheduler</c> rather than a second rule writing the same field. An
    /// explicitly configured scheduler simply replaces it, so nothing has to throw and nothing is
    /// silently overwritten.
    /// </para>
    /// </remarks>
    private void ApplyConfiguredLearningRateScheduler()
    {
        if (_configuredLearningRateScheduler is null)
        {
            return;
        }

        if (_optimizer is null)
        {
            throw new InvalidOperationException(
                "ConfigureLearningRateScheduler requires an optimizer; call ConfigureOptimizer with a " +
                "gradient-based optimizer, otherwise the scheduler would have no learning rate to drive.");
        }

        if (_optimizer.GetOptions() is not GradientBasedOptimizerOptions<T, TInput, TOutput> gradientOptions)
        {
            throw new NotSupportedException(
                $"ConfigureLearningRateScheduler requires a gradient-based optimizer; " +
                $"'{_optimizer.GetType().Name}' has no learning rate to schedule.");
        }

        gradientOptions.LearningRateScheduler = _configuredLearningRateScheduler;

        // The optimizer copied its scheduler out of the options when it was constructed, so the assignment
        // above alone never reached training. Install it on the live optimizer.
        if (_optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> gradientOptimizer)
        {
            gradientOptimizer.SetLearningRateScheduler(_configuredLearningRateScheduler);
            gradientOptimizer.ScheduleForRun = null;
        }
    }

    /// <summary>
    /// Embargo (row gap) for the DEFAULT chronological validation split, sized from the model's forecast
    /// horizon so a horizon-h label never straddles a train/val or val/test boundary (leaking future
    /// information across partitions). Returns 0 for non-time-series (i.i.d.) models — they get a shuffled
    /// stratified split with no temporal boundary to protect. Best-effort: reads a
    /// <c>ForecastHorizon</c>/<c>Horizon</c>/<c>OutputHorizon</c> int off the model's <c>Options</c> when
    /// present, else defaults to 1 (the minimal gap that blocks one-step-ahead leakage). An explicit
    /// <c>ConfigureDataSplitter</c> bypasses this entirely. No mainstream library embargoes by default.
    /// </summary>
    private int DefaultChronologicalEmbargo(bool isTimeSeriesModel)
    {
        if (!isTimeSeriesModel || _model is null)
        {
            return 0;
        }

        int horizon = 1;
        if (_model is Finance.Base.ForecastingModelBase<T> forecaster)
        {
            horizon = forecaster.PredictionHorizon;
        }
        else if (ReadMostDerivedProperty(_model, "Options") is { } options)
        {
            foreach (var name in new[] { "ForecastHorizon", "Horizon", "OutputHorizon" })
            {
                if (ReadMostDerivedProperty(options, name) is int value && value > 0)
                {
                    horizon = value;
                    break;
                }
            }
        }

        return Math.Max(1, horizon);
    }

    /// <summary>
    /// The value of a public property, or null when the object has none. Of a property that a derived class hides with
    /// <c>new</c> the derived one is read, where <see cref="Type.GetProperty(string)"/> can throw. A getter's own
    /// exception passes through.
    /// </summary>
    private static object? ReadMostDerivedProperty(object instance, string name)
    {
        for (var type = instance.GetType(); type is not null; type = type.BaseType)
        {
            var property = type.GetProperty(name, System.Reflection.BindingFlags.Public
                | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.DeclaredOnly);
            if (property is null || !property.CanRead || property.GetIndexParameters().Length > 0) continue;

            try
            {
                return property.GetValue(instance);
            }
            catch (System.Reflection.TargetInvocationException ex) when (ex.InnerException is not null)
            {
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }

        return null;
    }

    /// <summary>
    /// Splits the data with the splitter supplied to <c>ConfigureDataSplitter</c>, if there is one.
    /// </summary>
    /// <returns>
    /// <c>true</c> when a configured splitter produced the partitions; <c>false</c> when no splitter
    /// is configured, in which case the caller falls back to the built-in ratio split.
    /// </returns>
    /// <remarks>
    /// <para>
    /// Wiring this is what makes every implementation under
    /// <c>Preprocessing/DataPreparation/Splitting</c> reachable — walk-forward, purged k-fold,
    /// combinatorial purged, stratified, grouped — all of which already derive
    /// <c>DataSplitterBase&lt;T&gt;</c> and were simply unreachable while the configured value was
    /// dropped.
    /// </para>
    /// <para>
    /// <see cref="IDataSplitter{T}"/> covers both shapes: <c>Split</c> for Matrix/Vector and
    /// <c>SplitTensor</c> for Tensor/Tensor. Anything else (e.g. multi-output Matrix/Matrix) has no
    /// corresponding contract method, so it is reported rather than silently ignored.
    /// </para>
    /// <para>
    /// When the splitter yields no validation partition, one is produced by re-applying <b>the same
    /// splitter</b> to its own training partition. That keeps the caller's methodology at both
    /// levels: a purged outer split gets a purged inner split, so early stopping can never validate
    /// against a set built by a leakier rule than the one they chose. An impossible inner split
    /// leaves validation empty. The outer test rows remain reserved for evaluation.
    /// </para>
    /// </remarks>
    private bool TrySplitWithConfiguredSplitter(
        TInput preparedX, TOutput preparedY,
        [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TInput xTrain, [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TOutput yTrain,
        [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TInput xVal, [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TOutput yVal,
        [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TInput xTest, [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TOutput yTest)
    {
        xTrain = default; yTrain = default;
        xVal = default; yVal = default;
        xTest = default; yTest = default;

        var splitter = _configuredDataSplitter;
        if (splitter is null)
        {
            return false;
        }

        WarnIfOnlyTheFirstFoldIsUsed(splitter);

        if (preparedX is Matrix<T> x)
        {
            var y = preparedY as Vector<T>;
            if (splitter.RequiresLabels && y is null)
            {
                throw new InvalidOperationException(
                    $"Splitter '{splitter.Description}' requires labels, but the targets are " +
                    $"{typeof(TOutput).Name} rather than Vector<T>.");
            }

            var r = splitter.Split(x, y);
            xTrain = (TInput)(object)r.XTrain;
            xTest = (TInput)(object)r.XTest;
            yTrain = (TOutput)(object)(r.yTrain ?? Vector<T>.Empty());
            yTest = (TOutput)(object)(r.yTest ?? Vector<T>.Empty());

            if (r.XValidation is not null)
            {
                xVal = (TInput)(object)r.XValidation;
                yVal = (TOutput)(object)(r.yValidation ?? Vector<T>.Empty());
                return true;
            }

            // Nested inner split: same methodology, applied to the training partition.
            if (TryInnerSplit(splitter, r.XTrain, r.yTrain, out var innerX, out var innerY,
                    out var valX, out var valY))
            {
                xTrain = (TInput)(object)innerX;
                yTrain = (TOutput)(object)(innerY ?? Vector<T>.Empty());
                xVal = (TInput)(object)valX;
                yVal = (TOutput)(object)(valY ?? Vector<T>.Empty());
                return true;
            }

            xVal = SelectRows(xTrain, Array.Empty<int>());
            yVal = SelectRows(yTrain, Array.Empty<int>());
            return true;
        }

        if (preparedX is Tensor<T> xt)
        {
            var yt = preparedY as Tensor<T>;
            if (splitter.RequiresLabels && yt is null)
            {
                throw new InvalidOperationException(
                    $"Splitter '{splitter.Description}' requires labels, but the targets are " +
                    $"{typeof(TOutput).Name} rather than Tensor<T>.");
            }

            var r = splitter.SplitTensor(xt, yt);
            xTrain = (TInput)(object)r.XTrain;
            xTest = (TInput)(object)r.XTest;
            yTrain = r.yTrain is TOutput splitYTrain
                ? splitYTrain
                : throw new InvalidOperationException($"Splitter '{splitter.Description}' returned no training targets.");
            yTest = r.yTest is TOutput splitYTest
                ? splitYTest
                : throw new InvalidOperationException($"Splitter '{splitter.Description}' returned no test targets.");
            if (r.XValidation is not null)
            {
                xVal = (TInput)(object)r.XValidation;
                yVal = r.yValidation is TOutput validationTargets ? validationTargets
                    : throw new InvalidOperationException($"Splitter '{splitter.Description}' returned no validation targets.");
                return true;
            }

            // Nested inner split on the training partition (same splitter methodology) so validation never
            // reuses the test partition — the tensor equivalent of the Matrix branch's TryInnerSplit, so
            // purged/embargoed splitters keep their methodology instead of validating on the test set.
            if (TryInnerSplitTensor(splitter, r.XTrain, r.yTrain, out var innerTX, out var innerTY,
                    out var valTX, out var valTY))
            {
                xTrain = (TInput)(object)innerTX;
                yTrain = innerTY is TOutput trainingTargets ? trainingTargets
                    : throw new InvalidOperationException($"Splitter '{splitter.Description}' returned no inner training targets.");
                xVal = (TInput)(object)valTX;
                yVal = valTY is TOutput innerTargets ? innerTargets
                    : throw new InvalidOperationException($"Splitter '{splitter.Description}' returned no inner validation targets.");
                return true;
            }

            xVal = SelectRows(xTrain, Array.Empty<int>());
            yVal = SelectRows(yTrain, Array.Empty<int>());
            return true;
        }

        throw new NotSupportedException(
            $"ConfigureDataSplitter was given '{splitter.GetType().Name}', but IDataSplitter<T> only " +
            $"splits Matrix<T>/Vector<T> or Tensor<T>/Tensor<T>; this build uses " +
            $"{typeof(TInput).Name}/{typeof(TOutput).Name}, so the splitter could not be applied. " +
            "Remove it rather than have it silently ignored.");
    }

    /// <summary>
    /// Re-applies a splitter to its own training partition to carve out a validation set.
    /// </summary>
    /// <returns><c>false</c> when the inner split is not possible or degenerate.</returns>
    /// <remarks>
    /// Using the same splitter is the point: the validation set is then built by the same rule as
    /// the outer split (purged stays purged, stratified stays stratified), rather than by a generic
    /// tail carve-out that could leak across a label window — the flaw in the conventional
    /// "hold out the last x%" approach.
    /// </remarks>
    private static bool TryInnerSplit(
        IDataSplitter<T> splitter, Matrix<T> trainX, Vector<T>? trainY,
        out Matrix<T> innerX, out Vector<T>? innerY,
        out Matrix<T> valX, out Vector<T>? valY)
    {
        innerX = trainX; innerY = trainY;
        valX = trainX; valY = trainY;

        // Too little data to split again: two rows cannot yield a usable train and validation set.
        if (trainX.Rows < 4)
        {
            return false;
        }

        if (!TryInner(splitter, () => splitter.Split(trainX, trainY), out var inner)
            || inner.XTrain.Rows == 0 || (inner.XValidation ?? inner.XTest).Rows == 0)
        {
            return false;
        }

        innerX = inner.XTrain;
        innerY = inner.yTrain;
        valX = inner.XValidation is { } validationX ? validationX : inner.XTest;
        valY = inner.XValidation is null ? inner.yTest : inner.yValidation;
        return true;
    }

    /// <summary>
    /// Runs a splitter on its own training partition; false when its rule cannot be applied there, because
    /// too few rows are left for its folds or because its groups were given for all rows.
    /// </summary>
    private static bool TryInner<TSplit>(
        IDataSplitter<T> splitter, Func<TSplit> split,
        [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out TSplit result)
    {
        try
        {
            result = split();
            return true;
        }
        // Only library splitters have a known rejection contract for a smaller partition.
        // A user splitter's failure, even an ArgumentException, must keep its original stack.
        catch (Exception ex) when (splitter.GetType().Assembly == typeof(DataSplitterBase<T>).Assembly
            && ((ex.GetType() == typeof(ArgumentException) && ex is ArgumentException { ParamName: null })
                || ex is InvalidOperationException { Message: "No splits generated." }))
        {
            System.Diagnostics.Trace.TraceWarning(
                $"Splitter '{splitter.Description}' could not subdivide its training partition for a validation set " +
                $"({ex.Message}).");
            result = default;
            return false;
        }
    }

    /// <summary>
    /// Tensor counterpart of <see cref="TryInnerSplit"/>: re-applies the splitter to its own tensor training
    /// partition to carve out a validation set with the same methodology, so early stopping never validates
    /// against the outer test partition.
    /// </summary>
    /// <returns><c>false</c> when the inner split is not possible or degenerate.</returns>
    private static bool TryInnerSplitTensor(
        IDataSplitter<T> splitter, Tensor<T> trainX, Tensor<T>? trainY,
        out Tensor<T> innerX, out Tensor<T>? innerY,
        out Tensor<T> valX, out Tensor<T>? valY)
    {
        innerX = trainX; innerY = trainY;
        valX = trainX; valY = trainY;

        static int Rows(Tensor<T>? t) => t is null || t.Shape.Length == 0 ? 0 : t.Shape[0];

        // Too little data to split again.
        if (Rows(trainX) < 4)
        {
            return false;
        }

        if (!TryInner(splitter, () => splitter.SplitTensor(trainX, trainY), out var inner)
            || Rows(inner.XTrain) == 0 || Rows(inner.XValidation ?? inner.XTest) == 0)
        {
            return false;
        }

        innerX = inner.XTrain;
        innerY = inner.yTrain;
        valX = inner.XValidation is { } validationX ? validationX : inner.XTest;
        valY = inner.XValidation is null ? inner.yTest : inner.yValidation;
        return true;
    }

    /// <summary>
    /// Invokes <see cref="ITrainingCallback{T}.OnTrainBegin"/> on every registered training
    /// callback, once, before the first epoch of a supervised training run.
    /// </summary>
    /// <param name="totalEpochs">The number of epochs the loop plans to run (0 if unknown).</param>
    private void InvokeTrainingCallbacksBegin(int totalEpochs)
    {
        if (_trainingCallbacks.Count == 0)
        {
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var progress = new TrainingProgress<T>(
            epoch: 0,
            totalEpochs: totalEpochs,
            loss: numOps.Zero,
            metrics: null,
            elapsed: TimeSpan.Zero,
            stepsPerSecond: null);
        foreach (var callback in _trainingCallbacks)
        {
            callback.OnTrainBegin(progress);
        }
    }

    /// <summary>
    /// Invokes <see cref="ITrainingCallback{T}.OnTrainEnd"/> on every registered training
    /// callback, once, after a supervised training run finishes (completed or aborted).
    /// </summary>
    private void InvokeTrainingCallbacksEnd(
        int lastEpoch, int totalEpochs, T lastLoss, TimeSpan elapsed, string? noLossReason = null)
    {
        if (_trainingCallbacks.Count == 0)
        {
            return;
        }

        var progress = new TrainingProgress<T>(
            epoch: lastEpoch,
            totalEpochs: totalEpochs,
            loss: lastLoss,
            metrics: null,
            elapsed: elapsed,
            stepsPerSecond: null) { NoLossReason = noLossReason };
        foreach (var callback in _trainingCallbacks)
        {
            callback.OnTrainEnd(progress);
        }
    }

    /// <summary>
    /// Drives one completed training epoch across the training-observability surface: streams
    /// the epoch's loss to the configured monitor, invokes every registered training callback,
    /// and evaluates the abort signals (callback vetoes, cancellation, monitor issues).
    /// </summary>
    /// <param name="epoch">The zero-based index of the epoch that just completed.</param>
    /// <param name="totalEpochs">The total number of epochs planned (0 if unknown).</param>
    /// <param name="epochLoss">The aggregate loss for this epoch.</param>
    /// <param name="monitorSessionId">The active monitor session id, or null when unmonitored.</param>
    /// <param name="elapsed">Wall-clock time elapsed since training began.</param>
    /// <param name="cancellationToken">The caller's cancellation token.</param>
    /// <param name="stopReason">
    /// On return, a human-readable reason when training should stop; otherwise null.
    /// </param>
    /// <param name="stepProgressReported">True when a step reporter already published optimizer-step progress at this
    /// epoch boundary; the epoch-count progress write is then skipped so it does not overwrite the step counts.</param>
    /// <param name="extraMetrics">Metrics beyond the loss for this epoch, or null.</param>
    /// <param name="noLossReason">Why this epoch has no loss to report, or null when it has one.</param>
    /// <returns><c>true</c> to continue training; <c>false</c> to abort.</returns>
    private bool InvokeTrainingEpoch(
        int epoch,
        int totalEpochs,
        T epochLoss,
        string? monitorSessionId,
        TimeSpan elapsed,
        CancellationToken cancellationToken,
        out string? stopReason,
        bool stepProgressReported = false,
        IReadOnlyDictionary<string, T>? extraMetrics = null,
        string? noLossReason = null)
    {
        stopReason = null;
        double? stepsPerSecond = elapsed.TotalSeconds > 0 ? (epoch + 1) / elapsed.TotalSeconds : (double?)null;

        // (a) Stream this epoch's metrics to the monitor so a dashboard sees a genuine
        // per-epoch time-series (not just a single end-of-training snapshot).
        if (_trainingMonitor is not null && monitorSessionId is not null)
        {
            if (noLossReason is null) _trainingMonitor.LogMetric(monitorSessionId, "loss", epochLoss, epoch);
            if (extraMetrics is not null)
            {
                foreach (var metric in extraMetrics)
                    _trainingMonitor.LogMetric(monitorSessionId, metric.Key, metric.Value, epoch);
            }
            // A streaming run whose step reporter already published step progress at this epoch boundary keeps it:
            // writing epoch counts into the same current/total step fields would replace step 50/100 with 1/2.
            if (totalEpochs > 0 && !stepProgressReported)
            {
                _trainingMonitor.UpdateProgress(monitorSessionId, epoch + 1, totalEpochs, epoch + 1, totalEpochs);
            }
        }

        // (b) Invoke every user callback with a progress snapshot.
        bool shouldContinue = true;
        if (_trainingCallbacks.Count > 0)
        {
            var metrics = new Dictionary<string, T>();
            if (noLossReason is null) metrics["loss"] = epochLoss;
            if (extraMetrics is not null)
            {
                foreach (var metric in extraMetrics)
                    metrics[metric.Key] = metric.Value;
            }
            var progress = new TrainingProgress<T>(
                epoch: epoch,
                totalEpochs: totalEpochs,
                loss: epochLoss,
                metrics: metrics,
                elapsed: elapsed,
                stepsPerSecond: stepsPerSecond) { NoLossReason = noLossReason };

            foreach (var callback in _trainingCallbacks)
            {
                if (!callback.OnEpochEnd(progress))
                {
                    shouldContinue = false;
                    stopReason ??= $"training callback requested abort at epoch {epoch}";
                }
            }
        }

        // (c) Consult a configured stopping criterion, which decides from the losses. A search that only has scores still
        // goes on epoch by epoch, so a criterion of time or count applies to it.
        if (_configuredStoppingCriterion is not null && (noLossReason is null || extraMetrics is not null))
        {
            if (noLossReason is null) _stoppingLossHistory.Add(epochLoss);

            // IStoppingCriterion is defined over an active-learning context, whose labeling fields
            // (budget, unlabeled pool) have no meaning for a supervised epoch loop. The criteria
            // that read iteration/loss/elapsed — convergence, performance plateau, time budget —
            // work against exactly what is populated here; ones that key off the labeling fields
            // will read them as zero and are not meaningful on this path.
            var stoppingContext = new ActiveLearning.Interfaces.ActiveLearningContext<T>
            {
                CurrentIteration = epoch,
                LossHistory = _stoppingLossHistory,
                ElapsedTime = elapsed,
            };

            if (_configuredStoppingCriterion.ShouldStop(stoppingContext))
            {
                shouldContinue = false;
                stopReason ??=
                    $"stopping criterion '{_configuredStoppingCriterion.Name}' requested stop at epoch {epoch}";
            }
        }

        // (d) Honor the caller's cancellation token.
        if (cancellationToken.IsCancellationRequested)
        {
            shouldContinue = false;
            stopReason ??= $"cancellation requested at epoch {epoch}";
        }

        // (e) Consult the monitor's NaN/divergence/stall detector.
        if (_trainingMonitor is not null && monitorSessionId is not null)
        {
            List<string> issues;
            try { issues = _trainingMonitor.CheckForIssues(monitorSessionId); }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                issues = new List<string>();
                ReportMissing("The training monitor's check for issues", ex);
            }
            if (issues.Count > 0)
            {
                shouldContinue = false;
                stopReason ??= $"training monitor reported issue(s) at epoch {epoch}: {string.Join("; ", issues)}";
            }
        }

        return shouldContinue;
    }

    /// <summary>
    /// Wires the pluggable credit-assignment rule (ConfigureCreditRule) onto the neural network, for both the
    /// in-memory and the streaming build paths. When set, the network's training step routes the error to each
    /// layer through the rule (Feedback Alignment / Direct Feedback Alignment / Sign-Symmetric / a local-objective
    /// rule / a custom ICreditRule) instead of standard back-propagation. Null leaves the default path
    /// byte-for-byte unchanged. The streaming path previously skipped this, so a configured rule was silently
    /// replaced by back-propagation whenever a streaming loader was used.
    /// </summary>
    private void ApplyConfiguredCreditRule()
    {
        if (_creditRule is not null && _model is NeuralNetworks.NeuralNetworkBase<T> creditRuleNet)
        {
            creditRuleNet.SetCreditRule(_creditRule);
        }
    }

    /// <summary>
    /// Performs true streaming supervised training without materializing all data in memory.
    /// </summary>
    /// <param name="streamingLoader">The streaming data loader to train from.</param>
    /// <param name="cancellationToken">A token that cancels training.</param>
    /// <returns>The result of training including the trained model.</returns>
    /// <remarks>
    /// <para>
    /// This method implements true streaming training by iterating through the streaming loader's
    /// batches and training on each batch individually. This allows training on datasets that
    /// are too large to fit in memory.
    /// </para>
    /// <para><b>For Beginners:</b> Unlike the regular training path which loads all data into memory,
    /// this method processes one batch at a time, trains on it, then moves to the next batch.
    /// This is essential for large datasets like ImageNet or large text corpora.
    /// </para>
    /// </remarks>
    private async Task<AiModelResult<T, TInput, TOutput>> BuildStreamingSupervisedAsync(
        IStreamingDataLoader<T, TInput, TOutput> streamingLoader,
        CancellationToken cancellationToken = default)
    {
        var profilerSession = CreateProfilerSession();
        using var profilerScope = profilerSession?.Scope(nameof(BuildStreamingSupervisedAsync));
        ResetTrainingReport();
        ValidateLossAttributionConfiguration();
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.StreamingSupervised);
        RejectTrainingConfigurationUnsupportedOnStreaming();
        EnsureStreamingRegularizationCanBeApplied();

        // ConfigureAugmentation isn't wired into the streaming path —
        // BuildSupervisedInternalAsync's one-shot offline augmentation
        // applies to the materialised X tensor, which a streaming loader
        // doesn't produce. Fail loudly when the user configures EITHER
        // a custom augmenter OR a modality settings block (modality
        // factory dispatches the same offline apply path) — silently
        // dropping the augmentation here would reintroduce the stored-
        // but-not-consumed pattern this PR is trying to eliminate
        // (review #1368 C8eil: modality settings were unsupported on
        // streaming path but the gate only checked CustomAugmenter).
        if (_augmentationConfig is { IsEnabled: true } augCfg
            && (augCfg.CustomAugmenter is not null
                || augCfg.ImageSettings is not null
                || augCfg.TabularSettings is not null
                || augCfg.AudioSettings is not null
                || augCfg.TextSettings is not null
                || augCfg.VideoSettings is not null))
        {
            throw new NotSupportedException(
                "ConfigureAugmentation is not yet supported on the streaming data-loader path. " +
                "The augmentation hook is wired into BuildSupervisedInternalAsync's one-shot offline " +
                "augmentation against a materialised X tensor, which a streaming loader does not produce. " +
                "Either switch to an IInputOutputDataLoader (e.g. InMemoryDataLoader) or drop the " +
                "ConfigureAugmentation call (CustomAugmenter or any *Settings block) until streaming " +
                "augmentation is wired through the optimizer's per-batch hooks.");
        }

        // Apply memory management configuration (gradient checkpointing, etc.)
        ApplyMemoryConfiguration();

        // Ensure we have a model configured
        if (_model is null)
        {
            throw new InvalidOperationException(
                "Streaming training requires a model to be configured. Use ConfigureModel() before calling BuildAsync().");
        }

        // Push configured training components into the model/optimizer, exactly as the in-memory path does.
        // The streaming path previously skipped this, so ConfigureLossFunction / ConfigureLearningRateScheduler
        // were silently ignored whenever a streaming loader was used.
        AdoptModelOptimizer();
        PromoteStreamingOptimizerForRegularization();
        // The optimizer steps this model, as the in-memory path binds it (SetModel). An optimizer constructed without a
        // model was left unbound here, so whatever reads the model at step time saw none: Muon then orthogonalized the
        // embedding tables and the output head it routes to AdamW.
        if (_optimizer is not null && _model is { } streamingModel
            && !(_optimizer is Optimizers.OptimizerBase<T, TInput, TOutput> boundOptimizer && ReferenceEquals(boundOptimizer.Model, streamingModel)))
        {
            _optimizer.SetModel(streamingModel);
        }
        EnsureStreamingCheckpointsCanBeWritten();
        int distillationGenerations = _knowledgeDistillationOptions?.ResolveGenerations() ?? 1;
        bool averagesStudent = _knowledgeDistillationOptions?.UseEMA == true;
        bool severalGenerations = distillationGenerations > 1;
        if (_checkpointManager is not null && (averagesStudent || severalGenerations))
            RequireDistillationCheckpointManager();
        ApplyConfiguredLossFunction();
        ApplyConfiguredLearningRateScheduler();
        ApplyConfiguredCreditRule();
        ApplyStreamingRegularization();

        RejectUnappliedDistributedSettings();
        var distBackend = ResolveStreamingDistributedBackend();
        if (distBackend is not null && !distBackend.IsInitialized)
        {
            distBackend.Initialize();
        }

        IStreamingDataLoader<T, TInput, TOutput> rawLoader =
            (streamingLoader as Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>)?.InnerLoader
            ?? streamingLoader;
        // One rank reads the caller's loader directly, as a run with no backend does: wrapping it would re-cut the
        // batches of a loader that yields its own batch sizes.
        Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>? distLoader = distBackend is { WorldSize: > 1 }
            ? (streamingLoader as Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>
                ?? new Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>(rawLoader, distBackend))
            : (streamingLoader as Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>);

        // LoRA adapters go in before mixed precision and before any rank exchanges or restores parameters, as on
        // the in-memory path, so everything after this sees the adapted network. A lazy target is sized on a
        // preprocessed sample; when the pipelines are not fitted yet, the warm-up fits them through the training
        // loop's own fit plan, so the loop trains on exactly the fitted state the adapters were sized from.
        (int Seed, int BatchSize)? warmupFitPlan = null;
        await ApplyConfiguredLoRAAdaptersAsync(async () =>
        {
            if (_preprocessingPipeline is { IsFitted: false })
            {
                warmupFitPlan = await FitStreamingPipelinesForLoRAWarmupAsync(
                    _streamingTrainingOptions, rawLoader, distLoader, distBackend, cancellationToken).ConfigureAwait(false);
            }

            return await PeekStreamingLoRAWarmupSampleAsync(rawLoader, cancellationToken).ConfigureAwait(false);
        }, sampleIsModelInput: true).ConfigureAwait(false);

        var (mixedPrecisionEngaged, mixedPrecisionStatus) = ConfigureStreamingMixedPrecision();

        // Neural networks synchronize on the tape path (DistributedTapeCoordinator); every other model that exposes
        // its gradient and parameters takes one mean-gradient step per batch (AccumulateStreamingGradientModelStep),
        // summed across the ranks when there is more than one. One rank has nothing to exchange and trains exactly as it
        // does with no backend.
        EnsureStreamingModelSupportsDistributedTraining(distBackend);
        RejectUnsynchronizedTrainersOnMultipleRanks(distBackend);
        bool gradientModelDistributed = IsStreamingGradientModelDistributed(distBackend);

        // The coordinator exists only to exchange with other ranks. With one rank it would still weight and
        // re-normalize every gradient by the token count, which rounds differently from the plain step, so a
        // one-rank backend trains through the same code as no backend and lands on the same weights bit for bit.
        using DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator =
            distBackend is { WorldSize: > 1 } && _model is NeuralNetworks.NeuralNetworkBase<T>
                ? new DistributedTraining.DistributedTapeCoordinator<T>(
                    distBackend,
                    _distributedStrategy,
                    _distributedConfiguration)
                : null;
        if (distCoordinator is not null && _model is NeuralNetworks.NeuralNetworkBase<T> distNeuralNet)
        {
            distCoordinator.CompiledOptimizerUpdate = _streamingTrainingOptions?.DataParallelUpdateInCompiledPlan ?? false;
            distNeuralNet.DistributedCoordinator = distCoordinator;
        }

        var numOps = MathHelper.GetNumericOperations<T>();

        // Read epoch count from the optimizer's configured options.
        // Iterations / learning-rate / scheduler / weight-decay all live on
        // the optimizer itself — the facade does NOT shadow them. Previous
        // versions of this method maintained a separate `learningRate`
        // variable that decayed by 0.99 per epoch and was passed directly
        // to ApplyGradients(grad, lr). That created a duplicate decay
        // schedule running alongside whatever the optimizer's own scheduler
        // (Adam's bias correction, AdamW's decoupled weight decay, any
        // attached LearningRateScheduler) was doing — and bypassed the
        // optimizer's Step() entirely on the per-sample legacy path.
        // Now the facade only owns epoch-count and batch iteration; the
        // model's Train(batch) call dispatches through TrainWithTape →
        // Optimizer.Step(TapeStepContext), which is the supported path.
        var optimizerOptions = _optimizer?.GetOptions();
        long? recipeSteps = ApplyTrainingLength(
            optimizerOptions,
            StepsPerEpoch(
                StepsPerEpoch(rawLoader.SampleCount, rawLoader.BatchSize),
                Math.Max(1, _streamingTrainingOptions?.GradientAccumulationSteps ?? 1)),
            lengthSetElsewhere: _streamingTrainingOptions?.MaxSteps is not null);
        int epochs = optimizerOptions?.MaxIterations ?? _knowledgeDistillationOptions?.ConfiguredEpochs ?? 100;
        // Born-again distillation trains the student once per generation, for that many epochs each.
        int generationEpochs = Math.Max(1, epochs);
        epochs = checked(epochs * distillationGenerations);

        // Get loss function
        var lossFunction = _model.DefaultLossFunction;

        // Training metrics
        T totalLoss = numOps.Zero;
        int totalBatches = 0;
        bool pipelineFitted = _preprocessingPipeline?.IsFitted ?? true;
        // The optimizer minimizes an error; report the calculator's original score for the returned model.
        var scoredEpochs = new List<(int Epoch, T Score)>();
        int selectedFitnessEpoch = 0;
        bool streamingEarlyStopTriggered = false;
        string? streamingStopReason = null;
        IFullModel<T, TInput, TOutput> resultModel;
        StreamingQatSession? streamingQat = null;
        // Set when a post-training stage trains (or replaces) the stream-trained model after its QAT steps, so the
        // exported model no longer carries that QAT.
        bool postTrainingStageRanAfterQat = false;
        List<TInput>? streamingCalibrationSamples = null;
        AiDotNet.Pruning.NetworkPruningSchedule<T>? streamingPruning = null;

        try
        {
            var streamingOptions = _streamingTrainingOptions;
            if (recipeSteps is not null)
            {
                streamingOptions = streamingOptions is null
                    ? new StreamingTrainingOptions<T, TInput, TOutput>()
                    : new StreamingTrainingOptions<T, TInput, TOutput>(streamingOptions);
                streamingOptions.MaxSteps = recipeSteps;
            }

            // The chosen calculator compares the epochs. Without one the loss on the validation loader does.
            var epochCalculator = HeldOutCalculator(optimizerOptions, streamingOptions?.ValidationLoader is not null);
            string? lastEpochReason = NoBestEpochReason(optimizerOptions, streamingOptions?.ValidationLoader is not null);
            var bestEpoch = lastEpochReason is null ? new BestEpoch(_model) : null;
            int gradientAccumulationSteps = Math.Max(1, streamingOptions?.GradientAccumulationSteps ?? 1);
            bool rankInvariant = streamingOptions?.RankInvariantGradients == true;
            if (distCoordinator is not null && !distCoordinator.RanksAgree(rankInvariant ? 1 : 0))
                throw new InvalidOperationException("All ranks must use the same RankInvariantGradients policy.");
            bool unsupportedInvariantConfiguration = rankInvariant && (typeof(T) != typeof(float)
                || _model.GetType() != typeof(NeuralNetworks.FeedForwardNeuralNetwork<T>)
                || typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>)
                || gradientAccumulationSteps != 1 || streamingOptions?.DataParallelUpdateInCompiledPlan == true
                || distCoordinator is not null && distCoordinator.Strategy != DistributedStrategy.DDP
                || _preprocessingPipeline is not null || _targetPipeline is not null);
            if (rankInvariant && !(distCoordinator?.AllRanks(!unsupportedInvariantConfiguration) ?? !unsupportedInvariantConfiguration))
                throw new NotSupportedException(
                    "RankInvariantGradients requires FP32 feed-forward tensor training, one global batch per Adam update, "
                    + "and contiguous DDP shards without learned preprocessing or a compiled update.");
            // The compiled data-parallel update runs one micro-batch per step. Asked for together with accumulation it
            // would fall back to the eager accumulated step without a word, so the combination is refused up front.
            if (distCoordinator is { CompiledOptimizerUpdate: true } && gradientAccumulationSteps > 1)
                throw new NotSupportedException(
                    $"DataParallelUpdateInCompiledPlan runs one micro-batch per step and cannot be combined with "
                    + $"GradientAccumulationSteps = {gradientAccumulationSteps}; turn one of them off.");

            await InitializeStreamingLazyAndDistributedStateAsync(
                rawLoader,
                distBackend,
                distCoordinator,
                cancellationToken).ConfigureAwait(false);
            ConfigureStochasticStreams(distBackend, streamingOptions?.Seed);

            if (gradientModelDistributed && distBackend is not null)
            {
                SynchronizeStreamingGradientModelInitialParameters(distBackend);
            }

            // The pending update of a model the loop steps itself (anything that is not a tape-trained network).
            var gradientStepState = new StreamingGradientStepState(numOps.Zero);

            // Opened inside the guarded try below (with distillation setup and OnTrainBegin) so any setup failure
            // still closes opened sessions cleanly in finally without firing orphan OnTrainEnd callbacks.
            string? streamingMonitorSessionId = null;
            KnowledgeDistillation.DistillationTrainingMetrics<T>? streamingDistillationMetrics = null;
            Func<TInput[], TOutput[], long, (T Loss, int Updates)>? distillationStep = null;
            StreamingDistillationAccumulator? distillationAccumulator = null;
            Action? endStreamingDistillationSession = null;
            // A configured PruningCompressionStrategy prunes the network as it trains, on every streaming step.
            streamingPruning = AttachConfiguredPruning(_model);

            // Per-epoch callback + abort-tracking state for the streaming loop.
            var streamingStart = DateTime.UtcNow;
            int streamingLastEpoch = 0;
            int trainedEpoch = 0;
            T streamingLastLoss = numOps.Zero;

            // Step-level state (StreamingTrainingOptions from ConfigureDataLoader). A "step" is one optimizer update (across
            // GradientAccumulationSteps micro-batches). The sample cursor (epoch, samples-in-epoch) plus
            // the seeded shuffle make a resumed run consume the exact untrained samples even across world-size changes.
            long globalStep = 0;
            long lastValidatedStep = -1;
            long lastCheckpointStep = 0;
            int startEpoch = 0;
            int resumeSkipBatches = 0;
            long resumeSkipSamples = 0L;
            int? savedFitSeed = null;
            int? savedFitBatchSize = null;
            // A LoRA warm-up that fitted the pipelines records the plan it used, as the loop's own fit would.
            int? activeFitSeed = warmupFitPlan?.Seed ?? streamingOptions?.Seed;
            int? activeFitBatchSize = warmupFitPlan?.BatchSize;
            T? lastValidationLoss = default;
            bool hasValidationLoss = false;
            int cursorEpoch = 0;
            int cursorBatchInEpoch = 0;
            long cursorSamplesInEpoch = 0L;
            if (streamingOptions?.ResumeFromLatestCheckpoint == true)
            {
                (globalStep, startEpoch, resumeSkipBatches, resumeSkipSamples, savedFitSeed, savedFitBatchSize) =
                    ResumeStreamingFromLatestCheckpoint(streamingOptions, rawLoader, distBackend, distCoordinator);
                // A checkpoint records no pruning progress (prunings done, step counts, the channel groups' zeroed
                // channels), so a fresh schedule would let pruned channels regrow and restart the pruning timing (and,
                // on a slimmed checkpoint, prune the already-reduced width again). Resuming would not continue the run.
                if (streamingPruning is not null
                    && (globalStep > 0 || startEpoch > 0 || resumeSkipBatches > 0 || resumeSkipSamples > 0))
                {
                    throw new InvalidOperationException(
                        $"Cannot resume streaming training at step {globalStep} with a {nameof(ModelCompression.PruningCompressionStrategy<T>)} "
                        + "configured: checkpoints do not record structured-pruning progress, so the resumed run would not "
                        + "continue the pruning schedule. Restart the run without ResumeFromLatestCheckpoint.");
                }

                activeFitSeed = savedFitSeed ?? activeFitSeed;
                activeFitBatchSize = savedFitBatchSize;
                lastCheckpointStep = globalStep;
                cursorEpoch = startEpoch;
                cursorBatchInEpoch = resumeSkipBatches;
                cursorSamplesInEpoch = resumeSkipSamples;

                if (distLoader is not null)
                {
                    if (resumeSkipSamples > 0)
                    {
                        distLoader.SkipSamplesOnNextEnumeration(resumeSkipSamples);
                    }

                    resumeSkipBatches = 0;
                }
                else if (resumeSkipSamples > 0)
                {
                    if (rawLoader.BatchSize > 0 && resumeSkipSamples % rawLoader.BatchSize == 0)
                    {
                        resumeSkipBatches = checked((int)(resumeSkipSamples / rawLoader.BatchSize));
                    }
                    else
                    {
                        // Cross-world-size N -> 1 resume where saved samples_in_epoch is not an integer multiple
                        // of the single-rank BatchSize: wrap in a 1-rank DistributedStreamingDataLoader to slice at
                        // the exact global sample offset.
                        var localSliceBackend = new DistributedTraining.InMemoryCommunicationBackend<T>(rank: 0, worldSize: 1);
                        localSliceBackend.Initialize();
                        distLoader = new Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>(rawLoader, localSliceBackend);
                        distLoader.SkipSamplesOnNextEnumeration(resumeSkipSamples);
                        resumeSkipBatches = 0;
                    }
                }
            }

            bool stepBudgetReached = streamingOptions?.MaxSteps is long initialBudget && globalStep >= initialBudget;

            // First-batch fit of the feature and target pipelines, shared by the loop and the resume refit below.
            void FitStreamingPipelines(TInput[] inputs, TOutput[] outputs)
            {
                if (_preprocessingPipeline is not null && !pipelineFitted)
                {
                    if (inputs[0] is Tensor<T> && inputs.Length > 1
                        && TryStackTensorBatch(inputs.Cast<Tensor<T>>().ToArray(), out var batchedForFit)
                        && batchedForFit is TInput typedBatch)
                    {
                        _preprocessingPipeline.Fit(typedBatch);
                    }
                    else
                    {
                        // Fall back to fitting on a single sample when the
                        // batch isn't stackable (heterogeneous shapes — the
                        // loader chose not to override AggregateSamples to
                        // pad, which is fine but means we can't construct a
                        // [B, …] tensor for the scaler to compute statistics
                        // over). The single-sample fit is a degenerate case
                        // (mean = sample, var = 0) but matches the pre-#1264
                        // behavior and lets training proceed.
                        _preprocessingPipeline.Fit(inputs[0]);
                    }
                    pipelineFitted = true;
                }

                if (_targetPipeline is { IsFitted: false } && outputs.Length > 0)
                {
                    _targetPipeline.Fit(outputs[0] is Tensor<T> && outputs.Length > 1
                        && TryStackTensorBatch(outputs.Cast<Tensor<T>>().ToArray(), out var batchedY)
                        && batchedY is TOutput typedY
                            ? typedY
                            : outputs[0]);
                }
            }

            // Fit unfitted feature/target pipelines on one shared deterministic global batch across all distributed
            // ranks (and persist the fit seed + batch size in checkpoint metadata so resumed runs across any world
            // size reconstruct identical feature and target scaling statistics).
            bool resumedPastFirstBatch = startEpoch > 0 || resumeSkipBatches > 0 || resumeSkipSamples > 0;
            bool targetPipelineUnfitted = _targetPipeline is { IsFitted: false };
            bool anyPipelineUnfitted = !pipelineFitted || targetPipelineUnfitted;
            if (anyPipelineUnfitted && (resumedPastFirstBatch || distBackend is { WorldSize: > 1 } || streamingOptions is not null))
            {
                if (!rawLoader.IsLoaded)
                {
                    await rawLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
                }

                var (resolvedFitSeed, resolvedFitBatchSize) = ResolveStreamingPipelineFitPlan(
                    streamingOptions,
                    rawLoader,
                    distLoader,
                    distBackend,
                    savedFitSeed,
                    savedFitBatchSize);
                activeFitSeed = resolvedFitSeed;
                activeFitBatchSize = resolvedFitBatchSize;

                int savedRawBatchSize = rawLoader.BatchSize;
                if (resolvedFitBatchSize > 0 && savedRawBatchSize != resolvedFitBatchSize)
                {
                    rawLoader.BatchSize = resolvedFitBatchSize;
                }

                try
                {
                    await foreach (var (fitInputs, fitOutputs) in rawLoader.GetBatchesAsync(shuffle: true, seed: resolvedFitSeed, cancellationToken: cancellationToken).ConfigureAwait(false))
                    {
                        if (fitInputs.Length == 0) continue;
                        FitStreamingPipelines(fitInputs, fitOutputs);
                        break;
                    }
                }
                finally
                {
                    if (rawLoader.BatchSize != savedRawBatchSize)
                    {
                        rawLoader.BatchSize = savedRawBatchSize;
                    }
                }
            }

            // The data order: with no configured seed, a seed drawn once (rank 0, broadcast) and checkpointed as the fit
            // seed, so a resumed run -- at any world size -- skips exactly the samples it already trained on. Drawing a
            // fresh order each epoch on rank 0 left a resumed epoch shuffled differently from the one it continues.
            if (activeFitSeed is null && (distBackend is { WorldSize: > 1 } || streamingOptions is not null))
            {
                activeFitSeed = ResolveStreamingPipelineFitPlan(
                    streamingOptions, rawLoader, distLoader, distBackend, savedFitSeed, savedFitBatchSize).FitSeed;
            }
            int? shuffleBaseSeed = streamingOptions?.Seed ?? activeFitSeed;

            IStreamingDataLoader<T, TInput, TOutput> activeLoader =
                (IStreamingDataLoader<T, TInput, TOutput>?)distLoader ?? rawLoader;
            if (!activeLoader.IsLoaded)
            {
                await activeLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
            }

            int monitorEpochs = ResolveStreamingMonitorEpochCount(
                rawLoader,
                distBackend is not null,
                gradientAccumulationSteps,
                epochs,
                streamingOptions,
                startEpoch,
                cursorSamplesInEpoch,
                globalStep);
            TrainingMonitoring.StreamingStepMonitorReporter<T>? stepReporter = null;
            Action? restoreGradNormFlag = null;
            bool callbacksBegun = false;
            long monitorSamplesSeen = 0L;
            Optimizers.OptimizerBase<T, TInput, TOutput>? streamingPatience = null;

            // #1790: guarantee OnTrainEnd fires once OnTrainBegin has succeeded (and the monitor/distillation sessions
            // close even when setup throws before the loop) — symmetric with the non-streaming path.
            try
            {
                if (_trainingMonitor is not null)
                {
                    streamingMonitorSessionId = _trainingMonitor.StartSession(
                        sessionName: $"streaming-training-{_model.GetType().Name}",
                        metadata: new Dictionary<string, object>
                        {
                            ["model_type"] = _model.GetType().Name,
                            ["optimizer_type"] = _optimizer?.GetType().Name ?? "none",
                            ["start_time"] = DateTime.UtcNow
                        });
                }

                bool streamingDistillationRequested = _knowledgeDistillationOptions is not null || _configuredDistillationStrategy is not null;
                bool streamingMonitorOrCallbacksActive = (_trainingMonitor is not null && streamingMonitorSessionId is not null)
                    || _trainingCallbacks.Count > 0;
                if (streamingDistillationRequested && streamingMonitorOrCallbacksActive)
                {
                    streamingDistillationMetrics = new KnowledgeDistillation.DistillationTrainingMetrics<T>(AiDotNetEngine.Current);
                }

                // Real per-step STE QAT wraps each optimizer update, so it exists before the distillation step that
                // takes those updates. Each distillation generation has a session of its own.
                streamingQat = CreateStreamingQatSession(generationEpochs);
                if (streamingQat is not null && globalStep > 0)
                {
                    // The checkpoint's quantization state (ranges, scales, codes, stage, annealing factor) continues
                    // the quantized steps exactly; a checkpoint past quantized steps without it cannot be continued.
                    if (_resumedStreamingQatState is { Length: > 0 } qatState)
                    {
                        streamingQat.RestoreCheckpointState(qatState, $"step {globalStep}");
                    }
                    else if (streamingQat.ResumesPastQuantizedSteps(startEpoch % generationEpochs, cursorBatchInEpoch, cursorSamplesInEpoch))
                    {
                        throw new InvalidOperationException(
                            $"Cannot resume streaming quantization-aware training at step {globalStep}: the checkpoint was " +
                            "taken after quantized steps but records no QAT state, so the resumed steps would not match the " +
                            "run they continue. It was written without QAT configured; restart the run.");
                    }
                }

                _resumedStreamingQatState = null;
                _activeStreamingQat = streamingQat;
                DistillationRunState? resumedDistillation = null;
                if (globalStep > 0 && (averagesStudent || severalGenerations))
                {
                    Exception? readError = null;
                    if (distBackend is null || distBackend.Rank == 0)
                    {
                        try
                        {
                            resumedDistillation = ReadDistillationState(averagesStudent, severalGenerations);
                        }
                        catch (Exception ex) when (distBackend is not null)
                        {
                            readError = ex;
                        }
                    }

                    if (distBackend is not null) PropagateRank0CheckpointError(distBackend, readError);
                    if (severalGenerations && distCoordinator is not null)
                        resumedDistillation = ShareDistillationState(resumedDistillation, distCoordinator, averagesStudent);
                }

                Func<TInput[], TOutput[], long, (T Loss, int Updates)>? DistillationStepFor(
                    KnowledgeDistillationOptions<T, TInput, TOutput>? generationOptions)
                    => CreateStreamingDistillationStep(
                        streamingDistillationMetrics,
                        out endStreamingDistillationSession,
                        out distillationAccumulator,
                        rolloutSeed: activeFitSeed,
                        rolloutStartBatch: globalStep * gradientAccumulationSteps,
                        streamingQat: streamingQat,
                        generationOptions: generationOptions);

                NeuralNetworks.NeuralNetworkBase<T>? generationStudent = null;
                _distillationGeneration = 0;
                _generationTeacher = null;
                _generationSample = null;
                _generationStart = null;
                if (distillationGenerations > 1 && _knowledgeDistillationOptions is { } generationKd)
                {
                    generationStudent = GenerationStudent(_model);
                    if (resumedDistillation is { Generation: { } savedGeneration } resumed)
                    {
                        if (startEpoch / generationEpochs != savedGeneration)
                        {
                            throw new InvalidOperationException(
                                $"The checkpoint was written in generation {savedGeneration + 1}, but epoch {startEpoch} is in generation "
                                + $"{startEpoch / generationEpochs + 1} at {generationEpochs} epochs per generation. Resume with the epoch "
                                + "count the run was started with.");
                        }

                        _distillationGeneration = savedGeneration;
                        _generationSample = resumed.Sample;
                        _generationStart = resumed.Start is null ? null : new GenerationStart(resumed.Start, unpruned: null);
                        if (resumed.Teacher is { } teacherWeights)
                        {
                            var teacher = _model.DeepCopy();
                            // The restored student may carry multi-token heads; its teacher was saved without them.
                            var teacherNetwork = GenerationStudent(teacher);
                            teacherNetwork.DetachAuxiliaryTrainingHeads();
                            teacherNetwork.RestoreWeights(teacherWeights);
                            _generationTeacher = teacher;
                        }
                    }

                    distillationStep = DistillationStepFor(_generationTeacher is { } resumedTeacher
                        ? generationKd.ForNextGeneration(resumedTeacher)
                        : generationKd.ForFirstGeneration(_model.Predict));
                }
                else
                {
                    distillationStep = DistillationStepFor(null);
                }

                if (globalStep > 0) RestoreStudentWeightAverage(resumedDistillation, distBackend);
                Action<Stream>? writeTrainingState = averagesStudent || severalGenerations
                    ? stream => WriteDistillationState(stream, severalGenerations)
                    : null;

                InvokeTrainingCallbacksBegin(monitorEpochs);
                callbacksBegun = true;

                // Step-level monitor reporting (MonitorEveryNSteps). Defaults apply when no streaming options were set.
                (stepReporter, restoreGradNormFlag) = CreateStreamingStepReporter(
                    streamingOptions,
                    streamingMonitorSessionId,
                    rawLoader,
                    distBackend is not null,
                    gradientAccumulationSteps,
                    monitorEpochs,
                    globalStep,
                    streamingDistillationMetrics is not null ? () => streamingDistillationMetrics.TakeInterval() : null,
                    startEpoch,
                    cursorSamplesInEpoch);
                // Variance reduction (SVRG, GradientBasedOptimizerOptions.VarianceReduction): the network's eager tape step
                // applies the correction, so only the plain per-batch neural-network step supports it.
                // Detected through the options first: a Matrix/Vector optimizer with VarianceReduction set is not a
                // Tensor/Tensor optimizer, and treating it as unconfigured would train it without the correction.
                bool varianceReductionRequested =
                    _optimizer?.GetOptions() is GradientBasedOptimizerOptions<T, TInput, TOutput> { VarianceReduction: not null };
                var varianceReductionOptimizer = _optimizer as Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>;
                if (varianceReductionOptimizer is not { VarianceReductionConfigured: true })
                {
                    varianceReductionOptimizer = null;
                }
                var varianceReductionNetwork = _model as NeuralNetworks.NeuralNetworkBase<T>;
                // An update computed from each rank's own layer statistics (ExactWrite) differs between data-parallel
                // replicas even though their gradients are reduced.
                if ((distBackend is { WorldSize: > 1 } || distCoordinator is not null)
                    && _optimizer is Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> { UsesLayerStatistics: true } statisticsOptimizer)
                {
                    throw new NotSupportedException(
                        $"{statisticsOptimizer.GetType().Name} computes its update from each rank's own layer statistics, so "
                        + "data-parallel replicas would apply different updates; it does not support distributed training.");
                }
                if ((varianceReductionRequested || varianceReductionOptimizer is not null)
                    && (varianceReductionOptimizer is null || varianceReductionNetwork is null
                        || typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>)
                        || gradientAccumulationSteps > 1
                        || distBackend is { WorldSize: > 1 } || distCoordinator is not null
                        || distillationStep is not null || rankInvariant
                        // QAT installs fake-quantized weights for the live forward, while the anchor pass swaps in
                        // unconditioned anchor weights: the two gradients come from different objectives.
                        || streamingQat is not null))
                {
                    throw new NotSupportedException(
                        "Variance reduction on the streaming path needs a gradient-based Tensor optimizer and a NeuralNetworkBase "
                        + "model with Tensor inputs and targets, trained one batch per step: no gradient accumulation, data "
                        + "parallelism, distillation, rank-invariant gradients or quantization-aware training.");
                }

                if (_quantizer is not null
                    && _quantizer.Configuration.Mode != QuantizationMode.None
                    && _quantizer.Configuration.Mode != QuantizationMode.Float32
                    && _quantizer.Configuration.CalibrationMethod != CalibrationMethod.None)
                {
                    streamingCalibrationSamples = new List<TInput>();
                }

                // The updates the loop makes on the given samples of an epoch.
                long UpdatesFor(long samples)
                {
                    long batchSize = Math.Max(1, distLoader?.GlobalBatchSize ?? rawLoader.BatchSize);
                    if (distillationStep is null
                        || (distillationAccumulator is not null && (gradientAccumulationSteps > 1 || distCoordinator is not null)))
                        return StepsPerEpoch(StepsPerEpoch(samples, (int)batchSize), gradientAccumulationSteps);

                    // Each sub-batch of a distilled batch is an update of its own.
                    int rows = DistillationBatchSize(_knowledgeDistillationOptions
                        ?? throw new InvalidOperationException("Distillation has no options."));
                    return samples / batchSize * StepsPerEpoch(batchSize, rows) + StepsPerEpoch(samples % batchSize, rows);
                }

                // The training forwards of one epoch that move the running statistics, also those of a micro-batch whose
                // gradients only accumulate. A rank splits its own part of a distilled batch, and the ranks must agree on the
                // epoch, so there each batch counts as the one forward that every rank is sure to make.
                long ForwardsFor(long samples)
                {
                    long batchSize = Math.Max(1, distLoader?.GlobalBatchSize ?? rawLoader.BatchSize);
                    if (distillationStep is null || distLoader is not null) return SettlingSteps(samples, (int)batchSize);
                    int rows = DistillationBatchSize(_knowledgeDistillationOptions
                        ?? throw new InvalidOperationException("Distillation has no options."));
                    return samples / batchSize * SettlingSteps(batchSize, rows) + SettlingSteps(samples % batchSize, rows);
                }

                // Fits the schedule to the updates from this epoch on. Each distillation generation restarts the optimizer,
                // so it is a run of its own.
                bool updatesAreCounted = true, rateIsSettled = false;
                void BeginScheduledRun(int fromEpoch, long samplesDone)
                {
                    int end = Math.Min(epochs, (fromEpoch / generationEpochs + 1) * generationEpochs);
                    long samples = Math.Max(0, rawLoader.SampleCount);
                    var length = Training.TrainingRunLength.Of(
                        UpdatesFor(samples), end - fromEpoch, streamingOptions?.MaxSteps - globalStep,
                        UpdatesFor(Math.Max(0, samples - samplesDone)));
                    BeginStreamingRun(updatesAreCounted ? length.Updates : 0, length.Epochs);
                    // A new distillation generation can replace the optimizer.
                    if (streamingPatience is not null) streamingPatience.PatienceStartsAt = 0;
                    streamingPatience = UnwrapOptimizer(_optimizer);
                    if (streamingPatience is not null && _model is IOwnTrainingSetup<T> setup)
                    {
                        // Only an ordinary Train call repeats its batch; distilled and accumulated steps run it once.
                        bool callsTrain = distillationStep is null && gradientAccumulationSteps <= 1
                            && distCoordinator is null or { CompiledOptimizerUpdate: true };
                        streamingPatience.PatienceStartsAt = SettlingEpochs(setup, ForwardsFor(samples), callsTrain);
                    }
                }

                // A batch whose samples differ in shape takes one update per sample. How many such batches follow is not
                // known, so neither is the number of updates. From then on no rate falls towards an end that is not the run's.
                void HoldRateIfUpdatesAreUnknown()
                {
                    if (!updatesAreCounted && !rateIsSettled) rateIsSettled = HoldStreamingRate();
                }

                // A checkpoint written after its epoch ended has nothing left of that epoch, not even its end.
                bool firstEpochHasEnded = cursorSamplesInEpoch >= rawLoader.SampleCount && cursorSamplesInEpoch > 0
                    && _optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> resumedCounters
                    && resumedCounters.CurrentEpoch > startEpoch;
                int firstEpoch = firstEpochHasEnded ? startEpoch + 1 : startEpoch;
                if (!stepBudgetReached && firstEpoch < epochs)
                    BeginScheduledRun(firstEpoch, firstEpochHasEnded ? 0 : cursorSamplesInEpoch);

                // Train for the specified number of epochs
                for (int epoch = startEpoch; epoch < epochs && !stepBudgetReached; epoch++)
                {
                    if (generationStudent is not null && _generationSample is { } generationSample
                        && epoch > startEpoch && epoch % generationEpochs == 0
                        && _knowledgeDistillationOptions is { } nextKd)
                    {
                        // The generation that just ended is finished as the run's last one is, then teaches the next.
                        distillationAccumulator?.Discard();
                        _studentWeightAverage?.SwapIn();
                        endStreamingDistillationSession?.Invoke();
                        endStreamingDistillationSession = null;
                        generationStudent.DetachAuxiliaryTrainingHeads();
                        _distillationGeneration = epoch / generationEpochs;
                        var teacher = BeginNextGeneration(
                            generationStudent, _optimizer, generationSample, _generationStart, _distillationGeneration);
                        // New adapters need their dropout streams; redrawn weights leave the layers, and theirs, in place.
                        if (_loraConfiguration is not null) ConfigureStochasticStreams(distBackend, streamingOptions?.Seed);
                        if (streamingQat is not null)
                        {
                            // The student was trained to work with quantized weights, so those are what it teaches with.
                            streamingQat.QuantizeWeights(teacher);
                            streamingQat = CreateStreamingQatSession(generationEpochs);
                            _activeStreamingQat = streamingQat;
                        }

                        _generationTeacher = teacher;
                        distillationStep = DistillationStepFor(nextKd.ForNextGeneration(teacher));
                        BeginScheduledRun(epoch, samplesDone: 0);
                    }

                    _startDistillationEpoch?.Invoke(epoch % generationEpochs);
                    streamingQat?.OnEpochStart(epoch % generationEpochs);

                    if (varianceReductionOptimizer is not null && varianceReductionNetwork is not null
                        && varianceReductionOptimizer.BeginVarianceReductionEpoch(epoch))
                    {
                        // Anchor refresh: the full-training-set mean gradient at the current parameters, one unshuffled
                        // pass over the loader at its batch size with the training step's preprocessing, no step taken.
                        // The unwrapped loader: the full training set, never the resume wrapper whose pending sample skip
                        // belongs to the resumed training pass (the refresh would consume it and miss those samples).
                        if (!rawLoader.IsLoaded)
                            await rawLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
                        using var refresh = varianceReductionNetwork.BeginVarianceReductionRefresh(varianceReductionOptimizer);
                        await foreach (var (refreshInputs, refreshOutputs) in rawLoader.GetBatchesAsync(shuffle: false, seed: null, cancellationToken: cancellationToken).ConfigureAwait(false))
                        {
                            if (refreshInputs.Length == 0) continue;
                            using var refreshCompilation = new SuspendableCompilationScope(PushCompilationSettings);
                            FitStreamingPipelines(refreshInputs, refreshOutputs);
                            var refreshTargets = new Tensor<T>[refreshOutputs.Length];
                            var refreshFeatures = new Tensor<T>[refreshInputs.Length];
                            for (int i = 0; i < refreshInputs.Length; i++)
                            {
                                TInput sample = refreshInputs[i];
                                if (_preprocessingPipeline is not null && pipelineFitted
                                    && _preprocessingPipeline.Transform(sample) is TInput transformed)
                                {
                                    sample = transformed;
                                }
                                TOutput label = _targetPipeline is not null ? _targetPipeline.Transform(refreshOutputs[i]) : refreshOutputs[i];
                                refreshFeatures[i] = sample as Tensor<T>
                                    ?? throw new NotSupportedException("Variance reduction needs Tensor inputs.");
                                refreshTargets[i] = label as Tensor<T>
                                    ?? throw new NotSupportedException("Variance reduction needs Tensor targets.");
                            }
                            if (!TryStackTensorBatch(refreshFeatures, out var refreshBatchInput)
                                || !TryStackTensorBatch(refreshTargets, out var refreshBatchTarget)
                                || refreshBatchInput is null || refreshBatchTarget is null)
                            {
                                throw new NotSupportedException(
                                    "Variance reduction needs batches whose samples share one shape (they are stacked into one tensor).");
                            }
                            refresh.Accumulate(refreshBatchInput, refreshBatchTarget, refreshInputs.Length);
                        }
                        refresh.Complete();
                    }

                    T epochLoss = numOps.Zero;
                    // Step losses of this epoch still on the device (owned copies of compiled steps' losses), summed into
                    // epochLoss when something reads it. Reading each as its step finished made the host wait for the
                    // device every step, so the next step could not be prepared while the device ran this one.
                    Tensor<T>? deferredEpochLossSum = null;
                    void SettleDeferredEpochLosses() => epochLoss = SettleDeferredLoss(epochLoss, ref deferredEpochLossSum);
                    // Settlement clears the slot, so this releases only a sum an abnormal exit (a loader or step that
                    // throws, a cancellation) left unread; it never reads it.
                    using var unsettledEpochLoss = new DeferredLossRelease(() =>
                    {
                        deferredEpochLossSum?.Dispose();
                        deferredEpochLossSum = null;
                    });
                    int epochBatches = 0;
                    int batchInEpoch = 0;
                    long samplesInEpoch = (epoch == startEpoch && resumeSkipBatches == 0) ? resumeSkipSamples : 0L;
                    int? epochSeed = shuffleBaseSeed is int baseSeed ? unchecked(baseSeed + epoch) : null;
                    var microBatchBuffer = (gradientAccumulationSteps > 1 || distCoordinator is not null)
                        ? new List<(Tensor<T> Input, Tensor<T> Target)>(gradientAccumulationSteps)
                        : null;
                    int accumulatedMicroBatches = 0;

                    // Iterate through all batches in the streaming loader.
                    //
                    // BUG FIX (closes #1264 follow-up): the previous implementation
                    // unrolled each batch into a per-sample for-loop and called
                    // IGradientComputable.ComputeGradients/ApplyGradients on each
                    // single sample. That path is the LEGACY pre-tape SGD update —
                    // it bypassed the configured optimizer entirely (Adam's m/v
                    // moments, AdamW's decoupled weight decay, fused tape kernels)
                    // AND threw away the data loader's batching, so callers who
                    // configured AdamOptimizer at LR=1e-3 and a batch size of 32
                    // got vanilla SGD on a single sample at LR=1e-3 instead.
                    //
                    // The model's own Train(input, target) entry point dispatches
                    // through TrainWithTape → Optimizer.Step(TapeStepContext), which
                    // is the correct path. It also handles batched inputs natively
                    // via NormalizeBatchDim — passing [B, …] tensors trains on the
                    // batch in a single optimizer step. So we now stack each batch's
                    // samples along a new leading batch dim and call _model.Train
                    // ONCE per batch.
                    await foreach (var (inputs, outputs) in activeLoader.GetBatchesAsync(shuffle: true, seed: epochSeed, cancellationToken: cancellationToken).ConfigureAwait(false))
                    {
                        batchInEpoch++;
                        T stepLoss = streamingLastLoss;
                        // The step's loss when it is still on the device (an owned copy, handed to the reporter).
                        Tensor<T>? deferredStepLoss = null;
                        bool stepHasLoss = false;
                        // Optimizer updates this step applied: one, except when a batch that cannot be stacked is trained
                        // one sample at a time (each sample its own update); the reporter then works in update units.
                        int stepUpdates = 1;
                        // Global steps this loader batch advances: one, except a distillation batch split into sub-batches,
                        // each its own optimizer step, which advances one per sub-batch (budget, cadences and reports count
                        // optimizer steps).
                        int globalStepAdvance = 1;

                        // Resume: skip the batches of the resumed epoch that the checkpointed run already trained on.
                        if (epoch == startEpoch && batchInEpoch <= resumeSkipBatches)
                        {
                            samplesInEpoch += inputs.Length;
                            continue;
                        }

                        if (distLoader is not null)
                        {
                            long globalBatchSamples = distLoader.LastBatchGlobalSampleCount;
                            if (globalBatchSamples <= 0) continue;
                            samplesInEpoch += globalBatchSamples;
                            monitorSamplesSeen += globalBatchSamples;
                        }
                        else
                        {
                            if (inputs.Length == 0) continue;
                            samplesInEpoch += inputs.Length;
                            monitorSamplesSeen += inputs.Length;
                        }

                        // Apply this build's thread-local compilation & derived-weight caching settings on whichever
                        // ThreadPool thread resumed after awaiting the streaming batch iterator, for this batch only:
                        // the scope puts the thread back when the batch ends and before the batch awaits, so the pooled
                        // thread is not left with them for whatever runs on it next.
                        using var batchCompilation = new SuspendableCompilationScope(PushCompilationSettings);
                        HoldRateIfUpdatesAreUnknown();

                        TOutput[] processedOutputs = outputs;
                        TInput[] processedInputs = inputs;
                        if (inputs.Length > 0)
                        {
                            // Fit preprocessing pipeline on the FIRST FULL BATCH if not already
                            // fitted. The previous code fitted on `inputs[0]` (a single sample),
                            // which makes mean/variance scalers compute mean = that one sample's
                            // value and variance = 0 — turning the scaler into a no-op. Fitting
                            // on the stacked batch reflects the actual feature distribution
                            // across all samples seen in this batch.
                            //
                            // For TInput == Tensor<T>, stack into a [B, …] tensor before fitting.
                            // For other TInput types we currently fall back to single-sample fit
                            // since there's no generic batch-stack primitive on those types;
                            // tracked as a follow-up.
                            FitStreamingPipelines(inputs, outputs);

                            // TARGET scaling (ConfigureTargetScaling) on the streaming path: fit once on the first
                            // batch's targets (mirroring the feature pipeline's first-batch fit above), then transform
                            // every batch's targets so the model trains in scaled space. Predict inverse-transforms via
                            // PreprocessingInfo.InverseTransformPredictions.
                            if (_targetPipeline is not null)
                            {
                                processedOutputs = new TOutput[outputs.Length];
                                for (int i = 0; i < outputs.Length; i++)
                                {
                                    processedOutputs[i] = _targetPipeline.Transform(outputs[i]);
                                }
                            }

                            // Apply preprocessing to each sample BEFORE stacking so the
                            // batched tensor reflects the transformed features. Same
                            // pipeline-output handling as the previous code.
                            if (_preprocessingPipeline is not null && pipelineFitted)
                            {
                                processedInputs = new TInput[inputs.Length];
                                for (int i = 0; i < inputs.Length; i++)
                                {
                                    var transformed = _preprocessingPipeline.Transform(inputs[i]);
                                    processedInputs[i] = (transformed is TInput typed) ? typed : inputs[i];
                                }
                            }
                        }

                        CollectStreamingCalibrationSamples(streamingCalibrationSamples, processedInputs);
                        if (generationStudent is not null && _generationSample is null
                            && FirstRow(processedInputs, distCoordinator) is { } sampleBatch)
                        {
                            _generationSample = sampleBatch;
                            _generationStart = CaptureGenerationStart(generationStudent, sampleBatch);
                        }

                        // Neural network path: stack the batch into [B, …] tensors
                        // and dispatch through _model.Train (or TrainWithTapeAccumulated when
                        // GradientAccumulationSteps > 1 or when an uneven distributed tail step leaves
                        // this rank with 0 local samples while peer ranks train).
                        bool isIdleDistributedNeuralRank = distCoordinator is not null
                            && processedInputs.Length == 0
                            && _model is NeuralNetworks.NeuralNetworkBase<T>;
                        // A data-parallel step whose update runs in the compiled plan goes through Train, whose fused
                        // path runs it (one micro-batch per step); the accumulated step is the eager reference.
                        bool compiledDistributedStep = distCoordinator is { CompiledOptimizerUpdate: true }
                            && gradientAccumulationSteps <= 1
                            && _model is INeuralNetwork<T>;
                        // Agreed before any rank enters the plan's exchange, and before the batch's type is looked at (every
                        // rank reaches it, the idle one included): a rank that threw alone would leave the others waiting
                        // in the all-reduce until the collective timeout. It costs one one-element all-reduce per step. The
                        // flag cannot ride the gradient exchange: an idle rank has no batch to run the plan on, so it never
                        // reaches that exchange. Nor can each rank derive it locally from the loader's slicing: that holds
                        // only when every rank's inner loader yields the same global stream, which a pre-sharded loader, a
                        // growing source or an AggregateSamples that filters samples breaks, and one rank deciding alone is
                        // the hang this check exists to prevent.
                        if (compiledDistributedStep && !distCoordinator!.AllRanks(processedInputs.Length > 0))
                            throw new NotSupportedException(
                                "A rank received no samples this step; the data-parallel compiled update needs every rank to "
                                + "have a batch (size the dataset to a multiple of the global batch, or turn the compiled "
                                + "data-parallel update off).");
                        // QAT conditions each optimizer update (below), not the loader batch: a batch that only fills
                        // the accumulation buffer takes no update, and one that takes several starts each from freshly
                        // fake-quantized weights.
                        if (rankInvariant)
                        {
                            if (distillationStep is not null)
                                throw new NotSupportedException("RankInvariantGradients does not implement distillation.");
                            var network = (NeuralNetworks.NeuralNetworkBase<T>)(object)_model;
                            var tensorInputs = (Tensor<T>[])(object)processedInputs;
                            var tensorTargets = (Tensor<T>[])(object)processedOutputs;
                            var examples = new (Tensor<T> Input, Tensor<T> Target)[tensorInputs.Length];
                            for (int i = 0; i < examples.Length; i++)
                                examples[i] = (tensorInputs[i], tensorTargets[i]);
                            var rankInvariantQatStep = streamingQat?.BeginStep(_model);
                            try
                            {
                                network.TrainWithTapeAccumulated(examples,
                                    optimizer: _optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>,
                                    rankInvariant: true);
                            }
                            finally
                            {
                                streamingQat?.CommitStep(_model, rankInvariantQatStep);
                            }
                            stepLoss = network.GetLastLoss();
                            epochLoss = AddLossScalars(epochLoss, stepLoss);
                            stepHasLoss = true;
                            epochBatches++;
                        }
                        else if (distillationStep is not null
                            && distillationAccumulator is not null
                            && (gradientAccumulationSteps > 1 || distCoordinator is not null))
                        {
                            // Accumulated (or data-parallel) distillation: this loader batch's sub-batches join the
                            // micro-batches of the next optimizer step, which runs once every GradientAccumulationSteps
                            // batches over their token-weighted mean gradient (and the ranks' group update).
                            distillationAccumulator.Append(processedInputs, processedOutputs);
                            accumulatedMicroBatches++;
                            if (accumulatedMicroBatches < gradientAccumulationSteps)
                            {
                                continue;
                            }

                            T distillationLoss = distillationAccumulator.Step();
                            accumulatedMicroBatches = 0;
                            epochLoss = AddLossScalars(epochLoss, distillationLoss);
                            stepLoss = distillationLoss;
                            stepHasLoss = true;
                            epochBatches++;
                        }
                        else if (distillationStep is not null)
                        {
                            long stepsLeft = streamingOptions?.MaxSteps is long distillationBudget
                                ? distillationBudget - globalStep
                                : long.MaxValue;
                            var (distillationLoss, distillationUpdates) = distillationStep(processedInputs, processedOutputs, stepsLeft);
                            epochLoss = AddLossScalars(epochLoss, distillationLoss);
                            stepLoss = distillationLoss;
                            stepHasLoss = distillationUpdates > 0;
                            epochBatches++;
                            if (distillationUpdates > 1)
                            {
                                stepUpdates = distillationUpdates;
                                globalStepAdvance = distillationUpdates;
                            }
                        }
                        else if (((processedInputs.Length > 0 && processedInputs[0] is Tensor<T>
                            && processedOutputs.Length > 0 && processedOutputs[0] is Tensor<T>)
                            || isIdleDistributedNeuralRank)
                            && _model is INeuralNetwork<T> nn)
                        {
                            var gboTrain = _optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>;
                            if (gboTrain is not null && nn is NeuralNetworks.NeuralNetworkBase<T> nnBaseForOpt)
                            {
                                InstallTrainingOptimizer(nnBaseForOpt, gboTrain);
                            }

                            if ((gradientAccumulationSteps > 1 || (distCoordinator is not null && !compiledDistributedStep))
                                && nn is NeuralNetworks.NeuralNetworkBase<T> accumNn
                                && microBatchBuffer is not null)
                            {
                                AppendStreamingMicroBatches(processedInputs, processedOutputs, microBatchBuffer);
                                accumulatedMicroBatches++;
                                if (accumulatedMicroBatches < gradientAccumulationSteps)
                                {
                                    continue;
                                }

                                var accumulatedQatStep = streamingQat?.BeginStep(_model);
                                try
                                {
                                    ExecuteAccumulatedStreamingStep(accumNn, microBatchBuffer, gboTrain);
                                }
                                finally
                                {
                                    streamingQat?.CommitStep(_model, accumulatedQatStep);
                                }

                                accumulatedMicroBatches = 0;
                                var accumLoss = nn.GetLastLoss();
                                epochLoss = AddLossScalars(epochLoss, accumLoss);
                                stepLoss = accumLoss;
                                stepHasLoss = true;
                                epochBatches++;
                            }
                            else
                            {
                                var inputArray = processedInputs.Cast<Tensor<T>>().ToArray();
                                var outputArray = processedOutputs.Cast<Tensor<T>>().ToArray();
                                Tensor<T>? batchedTarget = null;
                                bool stacked = TryStackTensorBatch(inputArray, out var batchedInput) &&
                                    TryStackTensorBatch(outputArray, out batchedTarget);
                                if (compiledDistributedStep)
                                {
                                    // Every rank must take the same path: a rank that stacked makes one Train call (one
                                    // optimizer step, one in-plan exchange) while a rank that did not makes one per sample,
                                    // so the replicas would diverge or wait on each other's exchange. Agreed with a
                                    // collective, like the sample check above, so no rank decides alone. When any rank
                                    // cannot stack, all train per sample, which needs the same sample count on every rank.
                                    if (!distCoordinator!.AllRanks(stacked))
                                    {
                                        stacked = false;
                                        if (!distCoordinator.RanksAgree(inputArray.Length))
                                            throw new NotSupportedException(
                                                "A batch on some rank could not be stacked into one tensor, so every rank trains "
                                                + "its samples one at a time this step, but the ranks hold different numbers of "
                                                + "samples; the data-parallel compiled update needs the same number of updates "
                                                + "on every rank (give every sample the same shape, or turn the compiled "
                                                + "data-parallel update off).");
                                    }
                                }
                                if (stacked)
                                {
                                    var stackedQatStep = streamingQat?.BeginStep(_model);
                                    try
                                    {
                                        nn.Train((batchedInput ?? throw new InvalidOperationException("batchedInput is null where it is required.")), (batchedTarget ?? throw new InvalidOperationException("batchedTarget is null where it is required.")));
                                    }
                                    finally
                                    {
                                        streamingQat?.CommitStep(_model, stackedQatStep);
                                        batchedInput?.Dispose();
                                        batchedTarget?.Dispose();
                                    }

                                    stepHasLoss = true;
                                    if (nn is NeuralNetworks.NeuralNetworkBase<T> deferringNn)
                                    {
                                        // A compiled step leaves its loss on the device: keep it there (one copy each for
                                        // the epoch sum and the reporter) until something reads it.
                                        deferringNn.CaptureLastLoss(out var capturedLoss, out var epochCopy);
                                        if (epochCopy is not null)
                                        {
                                            deferredEpochLossSum = AddDeferredLoss(deferredEpochLossSum, epochCopy);
                                            if (stepReporter is not null)
                                            {
                                                // Only this extra copy belongs to monitoring. The epoch loss above
                                                // remains mandatory for training and checkpoint consistency.
                                                try
                                                {
                                                    deferringNn.CaptureLastLoss(out _, out deferredStepLoss);
                                                }
                                                catch (Exception ex)
                                                {
                                                    stepHasLoss = false;
                                                    System.Diagnostics.Trace.TraceWarning($"Training monitor could not copy the step loss: {ex}");
                                                }
                                            }
                                        }
                                        else
                                        {
                                            epochLoss = numOps.Add(epochLoss, capturedLoss);
                                            stepLoss = capturedLoss;
                                        }
                                    }
                                    else
                                    {
                                        var lastLoss = nn.GetLastLoss();
                                        epochLoss = numOps.Add(epochLoss, lastLoss);
                                        stepLoss = lastLoss;
                                    }
                                    epochBatches++;
                                }
                                else
                                {
                                    // Heterogeneous shapes — process each sample
                                    // independently. Each call still goes through
                                    // TrainWithTape → Optimizer.Step so the optimizer
                                    // (Adam moments, AdamW weight decay, schedulers)
                                    // is correctly engaged, just at a smaller per-
                                    // call batch dim.
                                    T sampleLossSum = numOps.Zero;
                                    updatesAreCounted &= inputArray.Length <= 1;
                                    for (int i = 0; i < inputArray.Length; i++)
                                    {
                                        HoldRateIfUpdatesAreUnknown();
                                        // Each sample is its own optimizer update, so each starts from freshly
                                        // fake-quantized weights.
                                        var sampleQatStep = streamingQat?.BeginStep(_model);
                                        try
                                        {
                                            nn.Train(inputArray[i], outputArray[i]);
                                        }
                                        finally
                                        {
                                            streamingQat?.CommitStep(_model, sampleQatStep);
                                        }

                                        var sampleLoss = nn.GetLastLoss();
                                        epochLoss = numOps.Add(epochLoss, sampleLoss);
                                        sampleLossSum = AddLossScalars(sampleLossSum, sampleLoss);
                                        stepHasLoss = true;
                                        epochBatches++;
                                    }
                                    if (inputArray.Length > 0)
                                    {
                                        // Each sample was its own optimizer update: report the step as that many updates,
                                        // at their mean loss, not as one update at the last sample's loss.
                                        stepUpdates = inputArray.Length;
                                        stepLoss = ComputeRunningMeanLoss(sampleLossSum, inputArray.Length);
                                    }
                                }
                            }
                        }
                        else if (_trainsWithModelOptimizer && distBackend is not { WorldSize: > 1 }
                            && gradientAccumulationSteps <= 1
                            && _model is IOwnTrainingSetup<T> ownSetup
                            && (object)processedInputs is Tensor<T>[] ownInputs && (object)processedOutputs is Tensor<T>[] ownTargets)
                        {
                            // A diffusion model or VAE outside NeuralNetworkBase: its Train takes the step.
                            var ownQatStep = streamingQat?.BeginStep(_model);
                            T ownLossSum = numOps.Zero;
                            int ownUpdates = 0;
                            void TrainOwn(Tensor<T> batchX, Tensor<T> batchY)
                            {
                                ownSetup.Train(batchX, batchY);
                                ownLossSum = AddLossScalars(ownLossSum, ownSetup.GetLastLoss());
                                ownUpdates++;
                            }

                            try
                            {
                                if (TryStackTensorBatch(ownInputs, out var ownBatchX) && ownBatchX is not null
                                    && TryStackTensorBatch(ownTargets, out var ownBatchY) && ownBatchY is not null)
                                {
                                    TrainOwn(ownBatchX, ownBatchY);
                                }
                                else
                                {
                                    updatesAreCounted &= ownInputs.Length <= 1;
                                    for (int i = 0; i < ownInputs.Length; i++)
                                    {
                                        HoldRateIfUpdatesAreUnknown();
                                        TrainOwn(ownInputs[i], ownTargets[i]);
                                    }
                                }
                            }
                            finally
                            {
                                streamingQat?.CommitStep(_model, ownQatStep);
                            }

                            if (ownUpdates > 0)
                            {
                                epochLoss = AddLossScalars(epochLoss, ownLossSum);
                                stepLoss = ComputeRunningMeanLoss(ownLossSum, ownUpdates);
                                stepHasLoss = true;
                                stepUpdates = ownUpdates;
                                epochBatches += ownUpdates;
                            }
                        }
                        else if (gradientModelDistributed && distBackend is not null && distLoader is not null)
                        {
                            // Several ranks training a gradient model: every rank applies the mean gradient of the
                            // whole global batch once per step, so the ranks stay identical. The batch's gradients are
                            // taken at the fake-quantized weights; only the batch that completes the step applies one.
                            bool appliedGlobalStep;
                            T globalBatchLoss;
                            var gradientQatStep = streamingQat?.BeginStep(_model);
                            try
                            {
                                appliedGlobalStep = AccumulateStreamingGradientModelStep(
                                    gradientStepState,
                                    processedInputs,
                                    processedOutputs,
                                    lossFunction,
                                    distBackend,
                                    distLoader.LastBatchGlobalSampleCount,
                                    gradientAccumulationSteps,
                                    out globalBatchLoss);
                            }
                            finally
                            {
                                streamingQat?.CommitStep(_model, gradientQatStep);
                            }

                            if (!appliedGlobalStep)
                            {
                                continue;
                            }

                            epochLoss = AddLossScalars(epochLoss, globalBatchLoss);
                            stepLoss = globalBatchLoss;
                            stepHasLoss = true;
                            epochBatches++;
                        }
                        else if (distBackend is { WorldSize: > 1 })
                        {
                            // Reaching the branch below with several ranks would train each rank on its own slice
                            // with no exchange and let the ranks drift apart.
                            throw new InvalidOperationException(
                                $"Distributed streaming training has no synchronized step for {_model.GetType().Name} with " +
                                $"{typeof(TInput).Name} inputs and {typeof(TOutput).Name} targets.");
                        }
                        else
                        {
                            // Non-neural-network model that exposes IGradientComputable (e.g. logistic regression /
                            // classical online learners), in one process: one update per batch with the mean gradient
                            // over the batch. This is the step several ranks take on a global batch, so a run on N
                            // ranks reproduces a one-process run at the same global batch, and the configured batch
                            // size means what it says.
                            bool appliedBatchStep;
                            T batchLoss;
                            var classicalQatStep = streamingQat?.BeginStep(_model);
                            try
                            {
                                appliedBatchStep = AccumulateStreamingGradientModelStep(
                                    gradientStepState,
                                    processedInputs,
                                    processedOutputs,
                                    lossFunction,
                                    distBackend: null,
                                    processedInputs.Length,
                                    gradientAccumulationSteps,
                                    out batchLoss);
                            }
                            finally
                            {
                                streamingQat?.CommitStep(_model, classicalQatStep);
                            }

                            if (!appliedBatchStep)
                            {
                                continue;
                            }

                            epochLoss = AddLossScalars(epochLoss, batchLoss);
                            stepLoss = batchLoss;   // one update per batch, at the batch's mean loss
                            stepHasLoss = true;
                            epochBatches++;
                        }

                        long stepBefore = globalStep;
                        globalStep += globalStepAdvance;
                        cursorEpoch = epoch;
                        cursorBatchInEpoch = batchInEpoch;
                        cursorSamplesInEpoch = samplesInEpoch;
                        stepReporter?.OnStep(
                            globalStep,
                            stepHasLoss,
                            stepLoss,
                            monitorSamplesSeen,
                            CurrentStreamingLearningRate(),
                            stepReporter.TotalSteps,
                            epoch + 1,
                            monitorEpochs,
                            stepUpdates,
                            deferredStepLoss);
                        // Only a checkpoint reads the running loss; without a checkpoint manager the step losses stay
                        // on the device until the epoch ends.
                        if (_checkpointManager is not null) SettleDeferredEpochLosses();
                        T runningEpochLoss = epochBatches > 0
                            ? numOps.Divide(epochLoss, numOps.FromDouble(epochBatches))
                            : numOps.Zero;

                        // A step that advanced several global steps validates when it passed a multiple of the interval.
                        if (streamingOptions?.ValidationLoader is not null && streamingOptions.ValidateEveryNSteps > 0
                            && globalStep / streamingOptions.ValidateEveryNSteps != stepBefore / streamingOptions.ValidateEveryNSteps)
                        {
                            lastValidatedStep = globalStep;
                            batchCompilation.Suspend();
                            lastValidationLoss = await EvaluateStreamingValidationAsync(
                                streamingOptions, globalStep, streamingMonitorSessionId).ConfigureAwait(false);
                            batchCompilation.Resume();
                            hasValidationLoss = true;
                        }

                        // A checkpoint records the optimizer the network now steps with.
                        if (_model is NeuralNetworks.NeuralNetworkBase<T> checkpointedNetwork) FollowModelOptimizer(checkpointedNetwork);
                        if (TryCoordinatedStreamingCheckpoint(
                            epoch,
                            batchInEpoch,
                            samplesInEpoch,
                            globalStep,
                            runningEpochLoss,
                            hasValidationLoss,
                            lastValidationLoss,
                            streamingOptions,
                            rawLoader,
                            distLoader,
                            distBackend,
                            distCoordinator,
                            gradientAccumulationSteps,
                            forceSave: false,
                            fitSeed: activeFitSeed,
                            fitBatchSize: activeFitBatchSize,
                            writeTrainingState: writeTrainingState))
                        {
                            lastCheckpointStep = globalStep;
                        }

                        if (streamingOptions?.MaxSteps is long budget && globalStep >= budget)
                        {
                            stepBudgetReached = true;
                            break;
                        }
                    }

                    // The epoch's step losses, left on the device as they ran, are read once here.
                    SettleDeferredEpochLosses();

                    // Flush any partial gradient-accumulation buffer collected at the tail of the epoch.
                    if (!stepBudgetReached
                        && accumulatedMicroBatches > 0
                        && (microBatchBuffer is not null || distillationAccumulator is not null)
                        && _model is NeuralNetworks.NeuralNetworkBase<T> flushNn)
                    {
                        // The batch loop's last await can resume on a different ThreadPool thread, so apply this
                        // build's thread-local compilation settings for the part of the tail step that runs here, and
                        // put the thread back before awaiting it.
                        long stepBeforeFlush = globalStep;
                        var flushCompilation = PushCompilationSettings();
                        var flushTask = FlushRemainingAccumulatedMicroBatchesAsync(
                                flushNn,
                                distillationAccumulator,
                                microBatchBuffer,
                                _optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>,
                                epoch,
                                batchInEpoch,
                                samplesInEpoch,
                                epochLoss,
                                epochBatches,
                                globalStep,
                                lastValidationLoss,
                                hasValidationLoss,
                                lastCheckpointStep,
                                streamingOptions,
                                streamingMonitorSessionId,
                                rawLoader,
                                distLoader,
                                distBackend,
                                distCoordinator,
                                gradientAccumulationSteps,
                                activeFitSeed,
                                activeFitBatchSize,
                                streamingQat,
                                writeTrainingState).ConfigureAwait(false);
                        flushCompilation.Dispose();
                        (epochLoss, epochBatches, globalStep, lastValidationLoss, hasValidationLoss, lastCheckpointStep, stepBudgetReached) =
                            await flushTask;
                        if (globalStep > stepBeforeFlush)
                        {
                            stepReporter?.OnStep(
                                globalStep,
                                true,
                                flushNn.GetLastLoss(),
                                monitorSamplesSeen,
                                CurrentStreamingLearningRate(),
                                stepReporter.TotalSteps,
                                epoch + 1,
                                monitorEpochs);
                        }
                        cursorEpoch = epoch;
                        cursorBatchInEpoch = batchInEpoch;
                        cursorSamplesInEpoch = samplesInEpoch;
                    }

                    // The same for a model the loop steps itself: the micro-batches left at the end of the epoch make
                    // one last, smaller update, which is a step like any other.
                    if (!stepBudgetReached && gradientStepState.MicroBatches > 0)
                    {
                        T tailLoss;
                        var tailQatStep = streamingQat?.BeginStep(_model);
                        try
                        {
                            tailLoss = ApplyAccumulatedStreamingGradientModelStep(gradientStepState);
                        }
                        finally
                        {
                            streamingQat?.CommitStep(_model, tailQatStep);
                        }

                        epochLoss = AddLossScalars(epochLoss, tailLoss);
                        epochBatches++;
                        globalStep++;
                        cursorEpoch = epoch;
                        cursorBatchInEpoch = batchInEpoch;
                        cursorSamplesInEpoch = samplesInEpoch;
                        if (streamingOptions?.ValidationLoader is not null && streamingOptions.ValidateEveryNSteps > 0
                            && globalStep % streamingOptions.ValidateEveryNSteps == 0)
                        {
                            lastValidationLoss = await EvaluateStreamingValidationAsync(
                                streamingOptions, globalStep, streamingMonitorSessionId).ConfigureAwait(false);
                            hasValidationLoss = true;
                        }

                        if (TryCoordinatedStreamingCheckpoint(
                            epoch,
                            batchInEpoch,
                            samplesInEpoch,
                            globalStep,
                            numOps.Divide(epochLoss, numOps.FromDouble(epochBatches)),
                            hasValidationLoss,
                            lastValidationLoss,
                            streamingOptions,
                            rawLoader,
                            distLoader,
                            distBackend,
                            distCoordinator,
                            gradientAccumulationSteps,
                            forceSave: false,
                            fitSeed: activeFitSeed,
                            fitBatchSize: activeFitBatchSize,
                            writeTrainingState: writeTrainingState))
                        {
                            lastCheckpointStep = globalStep;
                        }

                        if (streamingOptions?.MaxSteps is long tailBudget && globalStep >= tailBudget)
                        {
                            stepBudgetReached = true;
                        }
                    }

                    // A resumed epoch whose remaining batches were all skipped trained nothing; don't report it as an epoch.
                    if (epochBatches == 0 && epoch == startEpoch && (resumeSkipBatches > 0 || resumeSkipSamples > 0))
                    {
                        // A checkpoint written on the epoch's last step holds the state before the epoch ended.
                        if (_optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> resumedOptimizer
                            && resumedOptimizer.CurrentEpoch == epoch
                            && resumedOptimizer.LearningRateScheduler is not null)
                        {
                            EndStreamingEpoch(AverageAcrossRanks(
                                distBackend, hasValidationLoss && lastValidationLoss is { } resumedLoss ? resumedLoss : streamingLastLoss));
                        }

                        continue;
                    }

                    totalLoss = numOps.Add(totalLoss, epochLoss);
                    totalBatches += epochBatches;

                    // Per-epoch average loss for this epoch (mean over the epoch's batches).
                    T avgEpochLoss = epochBatches > 0
                        ? numOps.Divide(epochLoss, numOps.FromDouble(epochBatches))
                        : numOps.Zero;
                    // The epoch's mean training loss is the metric a metric-driven schedule (reduce-on-plateau) steps on.
                    streamingLastEpoch = epoch;
                    trainedEpoch = epoch + 1;
                    streamingLastLoss = avgEpochLoss;
                    bool hasEpochScore = false;
                    T epochScore = numOps.Zero;
                    T epochError = numOps.Zero;
                    if (streamingOptions is { ValidationLoader: not null })
                    {
                        // Each generation of born-again distillation trains a new student, so only its own epochs compete.
                        if (bestEpoch is not null && epoch % generationEpochs == 0 && _model is { } generation)
                            bestEpoch = new BestEpoch(generation);
                        if (lastValidatedStep != globalStep || epochCalculator is not null)
                        {
                            var scoredRows = epochCalculator is null ? null : new HeldOutRows(epochCalculator);
                            // The loss of this step may be logged already.
                            string? lossSession = lastValidatedStep != globalStep ? streamingMonitorSessionId : null;
                            lastValidatedStep = globalStep;
                            lastValidationLoss = await EvaluateStreamingValidationAsync(
                                streamingOptions, globalStep, lossSession, scoredRows).ConfigureAwait(false);
                            hasValidationLoss = true;
                            hasEpochScore = scoredRows is not null && _model is { } scoredModel
                                && TryScoreHeldOut(scoredModel, scoredRows, distBackend, out epochScore, out epochError);
                        }

                        if (bestEpoch is not null && lastValidationLoss is { } epochLossScore && _model is { } trained)
                        {
                            bestEpoch.Offer(
                                trainedEpoch, numOps.ToDouble(AverageAcrossRanks(distBackend, hasEpochScore ? epochError : epochLossScore)),
                                trained, _studentWeightAverage);
                        }
                    }

                    if (hasEpochScore) scoredEpochs.Add((trainedEpoch, epochScore));

                    // The held-out loss when training computes one. Every rank ends the epoch on the same value, so a
                    // plateau schedule cuts the rate on all of them.
                    EndStreamingEpoch(AverageAcrossRanks(
                        distBackend, hasValidationLoss && lastValidationLoss is { } epochValidationLoss ? epochValidationLoss : avgEpochLoss));
                    _knowledgeDistillationOptions?.OnEpochComplete?.Invoke(epoch, avgEpochLoss);
                    stepReporter?.OnEpochEnd(globalStep, epoch + 1, monitorEpochs);

                    var epochMetrics = streamingDistillationMetrics?.TakeEpoch();
                    if (hasEpochScore) epochMetrics = WithScore(epochMetrics, epochScore);

                    // Stream this epoch's metrics to the monitor, invoke user callbacks, and evaluate
                    // the abort signals (callback veto / cancellation / monitor issue).
                    bool continueTraining = InvokeTrainingEpoch(
                        epoch,
                        monitorEpochs,
                        avgEpochLoss,
                        streamingMonitorSessionId,
                        DateTime.UtcNow - streamingStart,
                        cancellationToken,
                        out var epochStopReason,
                        stepProgressReported: stepReporter is not null,
                        extraMetrics: epochMetrics);
                    if (SynchronizeDistributedStopSignal(distBackend, !continueTraining))
                    {
                        streamingEarlyStopTriggered = true;
                        streamingStopReason ??= epochStopReason ?? $"distributed peer requested stop at epoch {epoch}";
                        break;
                    }

                    // Check for early stopping if configured
                    // Judge the score of the chosen calculator or the validation loss the end of the epoch computed, or without
                    // validation data the epoch's training loss.
                    T monitoredLoss = hasEpochScore ? epochError : hasValidationLoss && lastValidationLoss is { } heldOutLoss ? heldOutLoss : avgEpochLoss;
                    // Every rank records the same mean, so a plateau learning-rate cut happens on all of them.
                    bool localOptimizerEarlyStop = OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(
                        _optimizer,
                        epoch % generationEpochs,
                        () => AverageAcrossRanks(distBackend, monitoredLoss),
                        DistillationEarlyStopping(_knowledgeDistillationOptions));

                    bool optimizerEarlyStop = SynchronizeDistributedStopSignal(distBackend, localOptimizerEarlyStop);
                    if (optimizerEarlyStop && generationStudent is not null && epoch / generationEpochs + 1 < distillationGenerations)
                    {
                        // Only this generation has stopped improving: go on with the next one's first epoch.
                        epoch += generationEpochs - 1 - epoch % generationEpochs;
                        continue;
                    }

                    if (optimizerEarlyStop)
                    {
                        streamingEarlyStopTriggered = true;
                        streamingStopReason ??= $"optimizer early-stopping criterion met at epoch {epoch}";
                        break;
                    }
                }

                if (stepBudgetReached)
                {
                    streamingStopReason ??= $"step budget of {(streamingOptions ?? throw new InvalidOperationException("streamingOptions is null where it is required.")).MaxSteps} reached";
                }

                // Final held-out evaluation, unless the last step was just evaluated.
                if (streamingOptions?.ValidationLoader is not null
                    && lastValidatedStep != globalStep
                    && (streamingOptions.ValidateEveryNSteps == 0
                    || globalStep % streamingOptions.ValidateEveryNSteps != 0))
                {
                    lastValidationLoss = await EvaluateStreamingValidationAsync(
                        streamingOptions, globalStep, streamingMonitorSessionId).ConfigureAwait(false);
                    hasValidationLoss = true;
                }

                // Always leave a checkpoint at the exact point training stopped (step budget, early stop or the last
                // epoch), independent of the auto-save cadence, so a later run can resume or extend from it.
                if (globalStep > lastCheckpointStep)
                {
                    TryCoordinatedStreamingCheckpoint(
                        cursorEpoch,
                        cursorBatchInEpoch,
                        cursorSamplesInEpoch,
                        globalStep,
                        streamingLastLoss,
                        hasValidationLoss,
                        lastValidationLoss,
                        streamingOptions,
                        rawLoader,
                        distLoader,
                        distBackend,
                        distCoordinator,
                        gradientAccumulationSteps,
                        forceSave: true,
                        fitSeed: activeFitSeed,
                        fitBatchSize: activeFitBatchSize,
                        writeTrainingState: writeTrainingState);
                }

                // The averaged weights are the result. Written after the last checkpoint, which holds the trained weights,
                // and before the session's end removes the auxiliary heads: they were averaged too.
                if (globalStep > 0) _studentWeightAverage?.SwapIn();
            }
            finally
            {
                if (streamingPatience is not null) streamingPatience.PatienceStartsAt = 0;
                // The network may have replaced that optimizer since, and the replacement took its wait over.
                if (UnwrapOptimizer(_optimizer) is { } lastOptimizer) lastOptimizer.PatienceStartsAt = 0;
                // Micro-batches buffered past the last step (a step budget reached mid-accumulation) are dropped.
                distillationAccumulator?.Discard();
                endStreamingDistillationSession?.Invoke();
                restoreGradNormFlag?.Invoke();
                // A window that had not reported when training stopped still holds device losses.
                stepReporter?.Dispose();

                // Notify callbacks that training has ended once OnTrainBegin succeeded, then close the monitor
                // session — always, even on throw. Isolate the two so a throwing OnTrainEnd can't leak the session.
                try
                {
                    if (callbacksBegun)
                    {
                        InvokeTrainingCallbacksEnd(streamingLastEpoch, monitorEpochs, streamingLastLoss, DateTime.UtcNow - streamingStart);
                    }
                }
                finally
                {
                    if (_trainingMonitor is not null && streamingMonitorSessionId is not null)
                    {
                        _trainingMonitor.EndSession(streamingMonitorSessionId);
                    }
                }
            }

            if (bestEpoch is { Epoch: > 0 })
            {
                bestEpoch.Restore(trainedEpoch);
                _returnedEpoch = bestEpoch.Epoch;
                selectedFitnessEpoch = bestEpoch.Epoch;
            }
            else if (trainedEpoch > 0)
            {
                ReportLastEpoch(trainedEpoch, lastEpochReason ?? "no epoch had a finite validation score.");
                selectedFitnessEpoch = trainedEpoch;
            }

            // Structured pruning ends with training, before any post-training stage.
            CompleteConfiguredPruning(streamingPruning, _model);
            streamingPruning = null;

            // Fine-tuning, the training pipeline and the curriculum pass train on data of their own, so they run on
            // the stream-trained model exactly as they run after the in-memory fit.
            if (HasConfiguredPostTrainingStage)
            {
                _model = await RunConfiguredPostTrainingStagesAsync(_model, cancellationToken).ConfigureAwait(false)
                    ?? throw new InvalidOperationException("A post-training stage returned no model.");
                postTrainingStageRanAfterQat = true;
            }

            // The finished model outlives the build, so it gets the caller's backend.
            resultModel = WrapStreamingModelForDistributed(_model, ResolveConfiguredBackend());
        }
        finally
        {
            streamingPruning?.Detach();
            _activeStreamingQat = null;
            _resumedStreamingQatState = null;
            _studentWeightAverage = null;
            _startDistillationEpoch = null;
            _generationTeacher = null;
            _generationSample = null;
            _generationStart = null;
            _resumedCheckpointId = null;
            if (_model is NeuralNetworks.NeuralNetworkBase<T> cleanupNet
                && ReferenceEquals(cleanupNet.DistributedCoordinator, distCoordinator))
            {
                cleanupNet.DistributedCoordinator = null;
            }
        }

        // Calculate average loss
        T avgLoss = totalBatches > 0
            ? numOps.Divide(totalLoss, numOps.FromDouble(totalBatches))
            : numOps.Zero;

        // Build the result
        // No score was computed for an unvalidated epoch. Keep the existing loss fallback in that case.
        int selectedScore = scoredEpochs.FindIndex(entry => entry.Epoch == selectedFitnessEpoch);
        var optimizationResult = new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = resultModel,
            BestFitnessScore = selectedScore >= 0 ? scoredEpochs[selectedScore].Score : avgLoss,
            FitnessHistory = new Vector<T>(scoredEpochs.Count > 0
                ? scoredEpochs.Select(entry => entry.Score).ToArray()
                : new[] { avgLoss }),
            Iterations = totalBatches
        };

        // Honor ConfigureQuantization on the streaming training & streaming distillation paths,
        // mirroring BuildSupervisedInternalAsync.
        var (streamingQuantizationInfo, streamingRetentionReport, streamingRooflineReport) = ApplyStreamingPostTrainingQuantization(
            optimizationResult,
            streamingCalibrationSamples,
            // The per-step QAT replaces the one-pass simulation only for the model it trained: a post-training stage
            // trains in full precision (or returns another model), so its output is conditioned by the simulation.
            skipPostTrainingQatSimulation: streamingQat is { AppliedStepCount: > 0 } && !postTrainingStageRanAfterQat);

        // Create deployment configuration from individual configs
        var deploymentConfig = DeploymentConfiguration.Create(
            _quantizer?.Configuration,
            _cacheConfig,
            _versioningConfig,
            _abTestingConfig,
            _telemetryConfig,
            _exportConfig,
            _gpuAccelerationConfig,
            _compressionConfig,
            _profilingConfig);

        // Fit postprocessing pipeline through the shared helper. Streaming
        // path has no materialised X tensor, so passing trainingInput=null
        // causes the helper to throw the "no training data" diagnostic
        // when the user did configure postprocessing — failing fast with
        // a clear redirect to the supervised batch path (review #1368 C6WJG).
        FitPostprocessingIfNeeded(optimizationResult.BestSolution, default, nameof(BuildStreamingSupervisedAsync));

        // Loss attribution on the stream-trained model with the streaming validation loader's held-out samples.
        if (IsLossAttributionRequested)
        {
            TInput? lossAttributionX = default;
            TOutput? lossAttributionY = default;
            string? lossAttributionReason;
            try
            {
                (lossAttributionX, lossAttributionY, lossAttributionReason) =
                    await CollectStreamingLossAttributionDataAsync().ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                // Diagnostics never fail the build: the stream-trained model is returned without the token sections.
                lossAttributionReason = $"Reading the streaming validation data failed ({ex.GetType().Name}: {ex.Message}); the token-level sections were not measured.";
                ReportMissing("The token sections of the loss attribution", ex);
            }

            MeasureLossAttribution(
                profilerSession,
                optimizationResult.BestSolution,
                lossAttributionX,
                lossAttributionY,
                lossAttributionReason is null ? "streaming-validation" : null,
                notes: lossAttributionReason is null ? null : new[] { lossAttributionReason });
        }

        // Build result using options pattern like other Build methods
        var options = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
            TextVectorizer = _configuredTextVectorizer,
            EmbeddingModel = _configuredEmbeddingModel,
            PreprocessingInfo = (_preprocessingPipeline is not null && pipelineFitted) || _targetPipeline is not null
                ? new PreprocessingInfo<T, TInput, TOutput>
                {
                    Pipeline = _preprocessingPipeline is not null && pipelineFitted ? _preprocessingPipeline : null,
                    TargetPipeline = _targetPipeline,
                }
                : null,
            PostprocessingPipeline = _postprocessingPipeline,
            Tokenizer = _tokenizer,
            GenerationStopTokenIds = _generationStopTokenIds,
            TokenizationConfig = _tokenizationConfig,
            ProgramSynthesisModel = _programSynthesisModel,
            ProgramSynthesisServingClient = _programSynthesisServingClient,
            ProgramSynthesisServingClientOptions = _programSynthesisServingClientOptions,
            CodeSyntaxProvider = _codeSyntaxProvider,
            InferenceOptimizationConfig = ResolveInferenceOptimizationConfig(),
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            AugmentationConfig = _augmentationConfig,
            SegmentationVisualization = ResolveSegmentationVisualizationConfig(),
            ReasoningConfig = ResolveReasoningConfig(),
            DeploymentConfiguration = deploymentConfig,
            QuantizationInfo = streamingQuantizationInfo,
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            ChunkingStrategy = _chunkingStrategy,
            ContextCompressor = _contextCompressor,
            DocumentStore = _ragDocumentStore,
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            LoRAConfiguration = _loraConfiguration,
            MemoryConfig = _memoryConfig,
            // Surface the CONFIGURED training-observability instances and abort status on the
            // result so callers get the same visibility here as on the in-memory path.
            CheckpointManager = _checkpointManager,
            TrainingMonitor = _trainingMonitor,
            EarlyStopTriggered = streamingEarlyStopTriggered,
            StopReason = streamingStopReason,
            MixedPrecisionEngaged = mixedPrecisionEngaged,
            MixedPrecisionStatus = mixedPrecisionStatus,
            // Weight-streaming telemetry — set on every result-build path
            // (supervised batch, AutoML, RL) so the streaming-data-loader
            // path doesn't silently miss the report when the
            // user trained a streaming-eligible model via the streaming
            // loader. Closes review-comment #1271.s-Nc.
            WeightStreamingReport = BuildWeightStreamingReport(),
            ProfilingReport = profilerSession?.GetReport()
        };

        var nnResult = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(options));
        nnResult.QuantizationRetentionReport = streamingRetentionReport;
        nnResult.QuantizationRooflineReport = streamingRooflineReport;
        ProcessKnowledgeGraphOptions(nnResult);
        AttachSafetyPipeline(nnResult);
        AttachAdversarialRobustness(nnResult);
        return nnResult;
    }

    /// <summary>
    /// Stops before training when a search optimizer would score a network that has a training objective of its own on its
    /// plain predictions. Gradient-based optimizers check each step themselves. A fitness calculator the caller configured
    /// is a chosen objective: it is used, and reported.
    /// </summary>
    private void RequireOptimizerTrainsObjective(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model, TInput xTrain, TOutput yTrain)
    {
        while (optimizer is DistributedTraining.IShardedOptimizer<T, TInput, TOutput> sharded) optimizer = sharded.WrappedOptimizer;
        if (optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> gradientBased)
            gradientBased.CallerChoseModelLoss = _configuredLossFunction is not null;
        if (optimizer is IGradientBasedOptimizer<T, TInput, TOutput>
            || model is not NeuralNetworks.NeuralNetworkBase<T> network
            || xTrain is not Tensor<T> || yTrain is not Tensor<T>
            || InputHelper<T, TInput>.GetBatch(xTrain, new[] { 0 }) is not Tensor<T> input
            || InputHelper<T, TOutput>.GetBatch(yTrain, new[] { 0 }) is not Tensor<T> target
            || network.DescribeIgnoredObjective(input, target,
                $"{optimizer.GetType().Name} compares predictions and takes no training step") is not { } refusal)
        {
            return;
        }

        if (_trainingCore.FitnessCalculator is not { } chosen) throw new NotSupportedException(refusal);
        System.Diagnostics.Trace.TraceWarning(
            $"{network.GetType().Name} has a training objective of its own. {optimizer.GetType().Name} selects it by "
            + $"{chosen.GetType().Name} instead, the configured fitness calculator.");
    }

    private bool ShouldUseDirectSupervisedNeuralTraining(IFullModel<T, TInput, TOutput> model)
    {
        // The direct loop (TrainTensorNeuralNetworkRows) calls the network's own Train on each batch. It runs:
        // - with no configured optimizer: the network trains with its own optimizer, schedule, epochs and batch size
        //   (AdoptModelOptimizer), and only its own Train steps every optimizer a model with several of them has;
        // - when mixed-precision or memory settings are configured, which the network's Train reads and an optimizer's
        //   Optimize loop does not;
        // - for a network with LoRA adapters or weights sized on its first forward, which an optimizer's Optimize loop
        //   cannot start from: the loop steps the configured gradient optimizer through Train.
        // - for an architecture with caller-defined layers. The optimizer's initial snapshot deep-copies the
        //   architecture, but a custom layer can own shared tensors without a constructor that can rebuild them.
        //   The direct loop checks restorability before training and restores the live tensors in place.
        // A configured gradient optimizer without those settings runs its own Optimize loop instead: mini-batches,
        // schedule, early stopping and best-epoch selection.
        if (typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>)
            || model is not IOwnTrainingSetup<T>)
        {
            return false;
        }

        if (!_trainsWithModelOptimizer
            && (model is not NeuralNetworks.NeuralNetworkBase<T> network
                || (_mixedPrecisionConfig is null && _memoryConfig is null && _loraConfiguration is null
                    && !network.Architecture.Layers.Exists(static layer =>
                        NeuralNetworks.Layers.LayerCloning.IsDeclaredOutsideAiDotNet(layer.GetType()))
                    && CanInitializeParameters(model))))
        {
            return false;
        }

        if (_optimizer is null || _optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>)
        {
            return true;
        }

        bool requiresDirectGradientLoop =
            _mixedPrecisionConfig is not null
            || (_memoryConfig is not null && (
                _memoryConfig.UseGradientCheckpointing
                || _memoryConfig.RetainLastStepGradients == true));
        if (requiresDirectGradientLoop)
        {
            throw new InvalidOperationException(
                $"Mixed-precision and gradient-checkpointing memory settings require a gradient-based tensor optimizer " +
                $"(IGradientBasedOptimizer<{typeof(T).Name}, Tensor<{typeof(T).Name}>, Tensor<{typeof(T).Name}>>), " +
                $"but '{_optimizer.GetType().Name}' was explicitly configured. Use a gradient-based optimizer or disable those features.");
        }

        return false;
    }

    /// <summary>
    /// Whether the build trains the network with its own optimizer because none was configured. The builder's
    /// optimizer field then holds the model's for the length of the build (<see cref="AdoptModelOptimizer"/>).
    /// </summary>
    private bool _trainsWithModelOptimizer;

    private Action? _restoreModelOptimizer;

    private IFullModel<T, TInput, TOutput>? _modelOptimizerOwner;

    /// <summary>
    /// The rows of one distillation step: the configured size, else the student's own when it trains with its own setup.
    /// </summary>
    private int DistillationBatchSize(KnowledgeDistillationOptions<T, TInput, TOutput> distillation)
        => Math.Max(1, distillation.ConfiguredBatchSize is null && _trainsWithModelOptimizer
            ? ResolveConfiguredDirectBatchSize(distillation.BatchSize)
            : distillation.BatchSize);

    /// <summary>
    /// With no configured optimizer, makes a neural network train as one network with its own setup: the optimizer,
    /// schedule, epochs and batch size its options or paper recipe declare. Every stage that reads the builder's
    /// optimizer (schedule, regularization, checkpoints, tuning, distributed training) then acts on that one.
    /// </summary>
    /// <remarks>
    /// Distillation's own epochs, batch size and rate win when they are set; federated clients train for the configured
    /// local epochs. A model that fits completely in its own Train has no epochs. Called again after a step that may
    /// replace the model (AutoML).
    /// </remarks>
    private void AdoptModelOptimizer()
    {
        if (_trainsWithModelOptimizer && ReferenceEquals(_modelOptimizerOwner, _model)) return;
        ReleaseModelOptimizer();
        if (_optimizer is not null
            || _model is IDirectFitModel { FitsInTrain: true }
            || _model is not IOwnTrainingSetup<T> network
            || typeof(TInput) != typeof(Tensor<T>)
            || typeof(TOutput) != typeof(Tensor<T>))
        {
            return;
        }

        bool declaresOptimizer = network.DeclaresTrainingOptimizer;
        if (network.ResolveTrainingOptimizer() is not IOptimizer<T, TInput, TOutput> own)
        {
            return;
        }

        // Values the build changes on the model's own options (federated training also sets them on the options its
        // clients share) go back when it ends.
        var options = own.GetOptions();
        int? maxIterations = options.ConfiguredMaxIterations;
        bool useEarlyStopping = options.UseEarlyStopping;
        double initialLearningRate = options.InitialLearningRate;
        var adam = options as AdamOptimizerOptions<T, TInput, TOutput>;
        int adamBatchSize = adam?.BatchSize ?? 0;
        Action? restoreLearningRate = null;
        _restoreModelOptimizer = () =>
        {
            restoreLearningRate?.Invoke();
            options.ConfiguredMaxIterations = maxIterations;
            options.UseEarlyStopping = useEarlyStopping;
            options.InitialLearningRate = initialLearningRate;
            if (adam is not null) adam.BatchSize = adamBatchSize;
        };

        // A model without an optimizer of its own declares no batch size either, so the data loader's applies.
        if (!declaresOptimizer && adam is not null && LoaderBatchSize() is int loaderBatch) adam.BatchSize = loaderBatch;

        if (_knowledgeDistillationOptions is { } distillation)
        {
            if (distillation.ConfiguredEpochs is int epochs) options.MaxIterations = epochs;
            if (distillation.ConfiguredLearningRate is double rate)
            {
                if (own is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> gradientOptimizer)
                    restoreLearningRate = gradientOptimizer.UseConstantLearningRate(rate);
                else
                    options.InitialLearningRate = rate;
            }
        }

        _optimizer = own;
        _modelOptimizerOwner = _model;
        _trainsWithModelOptimizer = true;
    }

    /// <summary>Clears an adopted optimizer: the next build may train another model.</summary>
    private void ReleaseModelOptimizer()
    {
        ReleaseTrainingLength();
        _restoreFitnessCalculator?.Invoke();
        _restoreFitnessCalculator = null;
        if (!_trainsWithModelOptimizer) return;
        _restoreModelOptimizer?.Invoke();
        _restoreModelOptimizer = null;
        _optimizer = null;
        _modelOptimizerOwner = null;
        _trainsWithModelOptimizer = false;
    }

    /// <summary>
    /// Makes <paramref name="network"/> train with <paramref name="optimizer"/>. Its own optimizer is left in place
    /// rather than marked as configured, so the network may still switch to a smaller one when memory runs out.
    /// </summary>
    private void InstallTrainingOptimizer(
        NeuralNetworks.NeuralNetworkBase<T> network, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        if (_trainsWithModelOptimizer) FollowModelOptimizer(network);
        else network.SetBaseTrainOptimizer(optimizer);
        network.ContinueTrainingOnCurrentEngine();
    }

    /// <summary>
    /// Keeps an adopted optimizer the one the network steps with. After running out of memory the network may rebuild
    /// its own optimizer smaller; reinstalling the old one would also mark it configured, so a second retry would fail.
    /// </summary>
    private void FollowModelOptimizer(NeuralNetworks.NeuralNetworkBase<T> network)
    {
        if (_trainsWithModelOptimizer && ReferenceEquals(_modelOptimizerOwner, network)
            && network.ResolveTrainingOptimizer() is IOptimizer<T, TInput, TOutput> current
            && !ReferenceEquals(current, _optimizer))
        {
            // Early stopping reads the wait from the optimizer in use, so the replacement takes it over.
            var replaced = UnwrapOptimizer(_optimizer);
            _optimizer = current;
            if (replaced is not null && UnwrapOptimizer(current) is { } successor && !ReferenceEquals(replaced, successor))
            {
                successor.PatienceStartsAt = replaced.PatienceStartsAt;
                replaced.PatienceStartsAt = 0;
            }
        }
    }

    private int ResolveConfiguredDirectBatchSize(int defaultBatchSize)
    {
        if (_optimizer?.GetOptions() is { } optOptions
            && optOptions.GetType().GetProperty("BatchSize")?.GetValue(optOptions) is int optBatch
            && optBatch > 0)
        {
            return optBatch;
        }

        return LoaderBatchSize() ?? defaultBatchSize;
    }

    private int? LoaderBatchSize()
    {
        if (_dataLoader is IStreamingDataLoader<T, TInput, TOutput> streamingLoader && streamingLoader.BatchSize > 0)
        {
            return streamingLoader.BatchSize;
        }

        if (_dataLoader is not null
            && _dataLoader.GetType().GetProperty("BatchSize")?.GetValue(_dataLoader) is int loaderBatch
            && loaderBatch > 0)
        {
            return loaderBatch;
        }

        return null;
    }

    private OptimizationResult<T, TInput, TOutput> TrainTensorNeuralNetworkRows(
        IFullModel<T, TInput, TOutput> model,
        IOwnTrainingSetup<T> neuralNetwork,
        Tensor<T> xTrain,
        Tensor<T> yTrain,
        int epochs,
        EpochProgressBridge? epochBridge = null,
        IOptimizer<T, TInput, TOutput>? resolvedOptimizer = null,
        OptimizationInputData<T, TInput, TOutput>? evaluationData = null,
        long? maxSteps = null,
        bool finalFit = false)
    {
        var effectiveOpt = (resolvedOptimizer ?? _optimizer) as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>;
        if (effectiveOpt is not null
            && neuralNetwork is NeuralNetworks.NeuralNetworkBase<T> neuralNetworkBase)
        {
            InstallTrainingOptimizer(neuralNetworkBase, effectiveOpt);
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        int rows = xTrain.Rank >= 1 ? xTrain.Shape[0] : 1;
        // Train in MINIBATCHES, not one row at a time. Per-row (batch=1) training was both
        // ineffective and unsafe: (1) batch-1 gradients are far too noisy to train a transformer
        // — its loss stayed flat / accuracy at chance — whereas batched Train learns; and (2) on a
        // realistic corpus it issued one Train call PER ROW (tens of thousands per epoch), whose
        // accumulated per-call state crashed the training host. Batching fixes both and matches how
        // the streaming path trains. `Train` handles a [B, …] batch natively via NormalizeBatchDim.
        int configuredBatchSize = ResolveConfiguredDirectBatchSize(defaultBatchSize: 32);
        int batchSize = Math.Min(Math.Max(1, configuredBatchSize), Math.Max(1, rows));
        int iterations = 0;
        var varianceReductionOptimizer = effectiveOpt as Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>;
        var processes = (effectiveOpt as OptimizerBase<T, TInput, TOutput>)?.DataParallel;
        if (processes is not null)
        {
            processes.Begin(model, (TInput)(object)xTrain, configuredSeed: null);
            batchSize = processes.GlobalBatchSize(Math.Max(1, configuredBatchSize), rows);
        }

        // The batches come from xTrain: a model whose objective is defined over the whole training set (GloVe's
        // corpus counts, Hopfield's Hebbian sums) reads it there, so its fit does not depend on the batch size.
        using var trainingSetScope = NeuralNetworks.NeuralNetworkBase<T>.ScopeTrainingSetExamples(rows, new object(), xTrain);
        using var run = new DirectTrainingRun(this, model, neuralNetwork, resolvedOptimizer, evaluationData, epochBridge, finalFit: finalFit);
        var length = Training.TrainingRunLength.Of(StepsPerEpoch(rows, batchSize), epochs, maxSteps);
        run.Begin(length.Updates, length.Epochs, SettlingSteps(rows, batchSize));
        for (int epoch = 0; epoch < epochs && !(iterations >= maxSteps); epoch++)
        {
            if (varianceReductionOptimizer is { VarianceReductionConfigured: true }
                && varianceReductionOptimizer.BeginVarianceReductionEpoch(epoch))
            {
                // Anchor refresh: the full-training-set mean gradient at the current parameters, at the training batch size.
                var refreshNetwork = neuralNetwork as NeuralNetworks.NeuralNetworkBase<T>
                    ?? throw new NotSupportedException("Variance reduction needs a NeuralNetworkBase model.");
                using var refresh = refreshNetwork.BeginVarianceReductionRefresh(varianceReductionOptimizer);
                for (int start = 0; start < rows; start += batchSize)
                {
                    int end = Math.Min(start + batchSize, rows);
                    var refreshRows = new int[end - start];
                    for (int j = 0; j < refreshRows.Length; j++) refreshRows[j] = start + j;
                    refresh.Accumulate(GatherRows(xTrain, refreshRows), GatherRows(yTrain, refreshRows), refreshRows.Length);
                }
                refresh.Complete();
            }

            T lossSum = numOps.Zero;
            int batches = 0;
            for (int start = 0; start < rows && !(iterations >= maxSteps); start += batchSize)
            {
                int end = Math.Min(start + batchSize, rows);
                var batchRows = new int[end - start];
                for (int j = 0; j < batchRows.Length; j++) batchRows[j] = start + j;
                if (processes is not null) TrainSharedBatch(processes, GatherRows(xTrain, batchRows), GatherRows(yTrain, batchRows));
                else neuralNetwork.Train(GatherRows(xTrain, batchRows), GatherRows(yTrain, batchRows));
                lossSum = AddLossScalars(lossSum, neuralNetwork.GetLastLoss());
                batches++;
                iterations++;
                // Processes that train together must all take the same number of batches.
                if (processes is null && BuildCancellation.Token.IsCancellationRequested) break;
            }

            T meanLoss = numOps.Divide(lossSum, numOps.FromDouble(Math.Max(1, batches)));
            bool stop = !run.EndEpoch(epoch, meanLoss);
            if (processes?.Any(stop) ?? stop)
            {
                break;
            }
        }

        run.Finish();

        return new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = model,
            Iterations = iterations,
        };

        void TrainSharedBatch(DistributedTraining.DataParallelRun<T, TInput, TOutput> shared, Tensor<T> x, Tensor<T> y)
        {
            if (effectiveOpt is null || neuralNetwork is not NeuralNetworks.NeuralNetworkBase<T> network)
            {
                throw new NotSupportedException(
                    $"{neuralNetwork.GetType().Name} cannot be trained on several processes together with mixed precision " +
                    "or memory settings. Remove those settings, or train in one process.");
            }

            shared.NetworkStep(network, x, y, effectiveOpt);
        }
    }

    /// <summary>Gathers the given leading-batch rows into a new tensor.</summary>
    /// <param name="source">The tensor to read rows from; axis 0 is the batch (row) axis.</param>
    /// <param name="rows">The row indices to copy, in output order.</param>
    /// <returns>A new tensor with <c>rows.Count</c> rows and the remaining dimensions of <paramref name="source"/>.</returns>
    private static Tensor<T> GatherRows(Tensor<T> source, IReadOnlyList<int> rows)
    {
        int sourceRows = source.Rank >= 1 ? source.Shape[0] : 1;
        int rowStride = sourceRows > 0 ? source.Length / sourceRows : source.Length;
        var data = new T[rows.Count * rowStride];
        var span = source.Data.Span;
        for (int r = 0; r < rows.Count; r++)
        {
            int sourceOffset = rows[r] * rowStride;
            int targetOffset = r * rowStride;
            for (int c = 0; c < rowStride; c++)
            {
                data[targetOffset + c] = span[sourceOffset + c];
            }
        }

        var shape = source.Rank <= 1
            ? new[] { rows.Count }
            : source.Shape.ToArray();
        if (source.Rank > 1)
        {
            shape[0] = rows.Count;
        }

        return new Tensor<T>(shape, new AiDotNet.Tensors.LinearAlgebra.Vector<T>(data));
    }

    /// <summary>
    /// Attempts to stack an array of single-sample tensors along a new
    /// leading batch dimension. Returns false (with <paramref name="stacked"/>
    /// set to null) when shapes are heterogeneous so callers can fall back
    /// to per-sample handling rather than throwing.
    /// </summary>
    /// <param name="samples">The single-sample tensors to stack.</param>
    /// <param name="stacked">The stacked <c>[samples.Length, *sampleShape]</c> tensor, or <c>null</c> on failure.</param>
    /// <returns><c>true</c> if <paramref name="samples"/> is non-empty and every sample is non-null with the same
    /// shape; otherwise <c>false</c>.</returns>
    /// <remarks>
    /// Even for samples.Length == 1 this still adds the leading batch dim,
    /// producing a [1, *sampleShape] tensor rather than passing the
    /// unbatched sample through. Subclass training overrides like
    /// Transformer.Train don't call NormalizeBatchDim, so a final batch of
    /// size 1 would otherwise reach the layer pipeline at rank-N while
    /// every other batch of the same epoch reaches it at rank-(N+1) —
    /// a class of bug that bites only when the loader's last batch
    /// happens to be unevenly-sized (review-comment #1265.hc8I).
    /// </remarks>
    private static bool TryStackTensorBatch(Tensor<T>[] samples, out Tensor<T>? stacked)
    {
        stacked = null;
        if (samples is null || samples.Length == 0) return false;
        if (samples[0] is null) return false;

        var sampleShape = samples[0]._shape;
        int sampleStride = samples[0].Length;

        // Validate every sample matches the first sample's shape AND length
        // before allocating output storage. A heterogeneous batch is a
        // legitimate runtime case (the loader's AggregateSamples override
        // is the documented place to pad / resize), so signal it via the
        // bool return rather than throwing — the caller can then route
        // through the per-sample fallback path.
        for (int b = 1; b < samples.Length; b++)
        {
            if (samples[b] is null) return false;
            var bShape = samples[b]._shape;
            if (bShape.Length != sampleShape.Length) return false;
            for (int d = 0; d < sampleShape.Length; d++)
            {
                if (bShape[d] != sampleShape[d]) return false;
            }
            if (samples[b].Length != sampleStride) return false;
        }

        var batchedShape = new int[sampleShape.Length + 1];
        batchedShape[0] = samples.Length;
        for (int d = 0; d < sampleShape.Length; d++) batchedShape[d + 1] = sampleShape[d];

        var result = new Tensor<T>(batchedShape);
        var dst = result.AsWritableSpan();
        for (int b = 0; b < samples.Length; b++)
        {
            samples[b].Contiguous().AsSpan().CopyTo(dst.Slice(b * sampleStride, sampleStride));
        }
        stacked = result;
        return true;
    }

    /// <summary>
    /// Collects all data from a streaming data loader into aggregated features and labels.
    /// </summary>
    /// <param name="streamingLoader">The streaming data loader to collect from.</param>
    /// <returns>A tuple containing the aggregated features and labels.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method reads all batches from a streaming data loader
    /// and combines them into single feature and label collections. This allows streaming
    /// loaders to work with the existing training infrastructure while preserving the
    /// benefit of on-demand data loading from files or other sources.
    /// </para>
    /// </remarks>
    private async Task<(TInput Features, TOutput Labels)> CollectStreamingDataAsync(
        IStreamingDataLoader<T, TInput, TOutput> streamingLoader)
    {
        var allInputs = new List<TInput>();
        var allOutputs = new List<TOutput>();

        // Collect all batches asynchronously
        await foreach (var (inputs, outputs) in streamingLoader.GetBatchesAsync(shuffle: false).ConfigureAwait(false))
        {
            foreach (var input in inputs)
            {
                allInputs.Add(input);
            }
            foreach (var output in outputs)
            {
                allOutputs.Add(output);
            }
        }

        if (allInputs.Count == 0)
        {
            throw new InvalidOperationException("Streaming data loader returned no data.");
        }

        // Aggregate the collected samples into single feature/label structures
        var aggregatedFeatures = AggregateStreamingInputs(allInputs);
        var aggregatedLabels = AggregateStreamingOutputs(allOutputs);

        return (aggregatedFeatures, aggregatedLabels);
    }

    /// <summary>
    /// Aggregates a list of input samples into a single TInput structure.
    /// </summary>
    private TInput AggregateStreamingInputs(List<TInput> inputs) =>
        DataAggregationHelper.Aggregate<T, TInput>(inputs, "input");

    /// <summary>
    /// Aggregates a list of output samples into a single TOutput structure.
    /// </summary>
    private TOutput AggregateStreamingOutputs(List<TOutput> outputs) =>
        DataAggregationHelper.Aggregate<T, TOutput>(outputs, "output");

    /// <summary>
    /// Image-only training path (#1834). Drives the image-space training loop when the caller
    /// configured an <c>IDataLoader&lt;ImageView&lt;T&gt;, PixelBatch&lt;T&gt;&gt;</c> and an
    /// <c>IImageTrainable</c> model with no standard X/y data. Skips the row-oriented
    /// preprocessing pipeline entirely — image-space training has fundamentally different
    /// tensor shapes than row-scalar supervised training and doesn't fit the split /
    /// standardize / feature-select pipeline downstream.
    /// </summary>
    private Task<AiModelResult<T, TInput, TOutput>> BuildImageOnlyInternalAsync(CancellationToken cancellationToken)
    {
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.ImageSpace);

        cancellationToken.ThrowIfCancellationRequested();

        if (_model is null)
        {
            throw new InvalidOperationException("Image-only build requires ConfigureModel(...) before BuildAsync.");
        }
        if (_imageDataLoader is null)
        {
            throw new InvalidOperationException("Image-only build requires ConfigureDataLoader(imageLoader) before BuildAsync.");
        }
        if (_model is not NeuralRadianceFields.Interfaces.IImageTrainable<T> imageTrainable)
        {
            throw new InvalidOperationException(
                $"Image-space training requires an IImageTrainable model (NeRF, InstantNGP, " +
                $"GaussianSplatting). Got '{_model.GetType().FullName}'.");
        }
        if (_imageDataLoader is not IDataLoader<NeuralRadianceFields.Data.ImageView<T>, NeuralRadianceFields.Data.PixelBatch<T>> typedLoader)
        {
            throw new InvalidOperationException(
                "Configured image data loader is not compatible with this builder's numeric type.");
        }

        // Optimizer options (for #1833 hyperparameter routing + rays-per-batch selection).
        var optimizerOptions = _optimizer?.GetOptions();

        // Apply hyperparameter routing so per-attribute LR schedules (GS position/scale/opacity)
        // fire before the first training iteration.
        if (optimizerOptions is not null && _model is IHyperparameterAware<T, TInput, TOutput> hpAware)
        {
            hpAware.ApplyOptimizerHyperparameters(optimizerOptions);
        }

        int imageEpochs = optimizerOptions?.MaxIterations > 0 ? optimizerOptions.MaxIterations : 100;
        const int PaperRaysPerBatch = 1024;
        const int AdamDefaultBatchSize = 32;
        int raysPerBatch =
            optimizerOptions is AdamOptimizerOptions<T, TInput, TOutput> adamOpts
                && adamOpts.BatchSize > 0
                && adamOpts.BatchSize != AdamDefaultBatchSize
                ? adamOpts.BatchSize
                : PaperRaysPerBatch;

        // Drive the configured training callbacks and monitor around this loop. The image-only path had no
        // observability at all: a caller who configured ConfigureTrainingCallback saw no epochs and could not
        // stop training, even though the facade itself owns the loop and knows every epoch boundary.
        EpochProgressBridge? epochBridge = null;
        _stoppingLossHistory.Clear();
        if (_trainingCallbacks.Count > 0 || _trainingMonitor is not null || _configuredStoppingCriterion is not null)
        {
            epochBridge = new EpochProgressBridge(
                this, monitorSessionId: null, cancellationToken, imageEpochs,
                MathHelper.GetNumericOperations<T>().Zero);
            InvokeTrainingCallbacksBegin(imageEpochs);
        }

        try
        {
            RunImageSpaceTrainingLoop(
                imageTrainable, typedLoader, raysPerBatch, imageEpochs, _optimizer, optimizerOptions,
                cancellationToken, epochBridge);
        }
        finally
        {
            // OnTrainEnd is contractually always called once OnTrainBegin has fired, including when the loop
            // throws or a callback vetoed it (#1790).
            if (epochBridge is not null)
            {
                InvokeTrainingCallbacksEnd(
                    epochBridge.LastEpoch, imageEpochs, epochBridge.LastLoss, epochBridge.Elapsed);
            }
        }

        var result = new AiModelResult<T, TInput, TOutput>
        {
            Model = _model,
            SegmentationVisualization = ResolveSegmentationVisualizationConfig(),
            EarlyStopTriggered = epochBridge?.EarlyStopTriggered ?? false,
            StopReason = epochBridge?.StopReason,
        };
        return Task.FromResult(result);
    }

    /// <summary>
    /// Shared image-space training loop used by both <see cref="BuildImageOnlyInternalAsync"/>
    /// and the image-space branch inside <see cref="BuildSupervisedInternalAsync"/>.
    /// Runs <paramref name="epochs"/> iterations of <c>TrainOnImageBatch</c> and, when the
    /// model is a <see cref="NeuralRadianceFields.Models.GaussianSplatting{T}"/> with
    /// <see cref="AiDotNet.Models.Options.GaussianSplattingOptions.CompressOnBuildComplete"/>
    /// set, runs the post-training compression pass exactly once at the end.
    /// </summary>
    private void RunImageSpaceTrainingLoop(
        NeuralRadianceFields.Interfaces.IImageTrainable<T> imageTrainable,
        IDataLoader<NeuralRadianceFields.Data.ImageView<T>, NeuralRadianceFields.Data.PixelBatch<T>> typedLoader,
        int raysPerBatch,
        int epochs,
        IOptimizer<T, TInput, TOutput>? optimizer,
        AiDotNet.Models.Options.OptimizationAlgorithmOptions<T, TInput, TOutput>? optimizerOptions,
        CancellationToken cancellationToken,
        EpochProgressBridge? epochBridge = null)
    {
        var imgOpts = optimizerOptions as AiDotNet.Models.Options.OptimizationAlgorithmOptions<
            T,
            AiDotNet.Tensors.LinearAlgebra.Tensor<T>,
            AiDotNet.Tensors.LinearAlgebra.Tensor<T>>;

        // The facade owns this epoch loop, so it is the only place that can drive the configured
        // ConfigureTrainingCallback / ConfigureTrainingMonitor for an image-space family. Without this the
        // callback contract — documented as "return false to request an early stop" — was unobservable here:
        // no epoch was ever reported and no veto could take effect, for every IImageTrainable model.
        // Each iteration reports the loss of its own ray batch, so a loss-based stopping criterion judges real values.
        var numOps = MathHelper.GetNumericOperations<T>();

        // One iteration sees a random handful of rays, so its loss is too noisy to judge progress by. Early stopping
        // judges the mean over as many iterations as it takes to draw every pixel once: an epoch in the usual sense.
        int iterationsPerPass = Math.Max(1, typedLoader.BatchCount);
        if (typedLoader is NeuralRadianceFields.Data.IViewSetProvider<T> viewSet)
        {
            long pixels = viewSet.Views.Sum(view => (long)view.Height * view.Width);
            long rays = Math.Max(1, raysPerBatch);
            iterationsPerPass = (int)Math.Min(int.MaxValue, Math.Max(1, (pixels + rays - 1) / rays));
        }

        T passLoss = numOps.Zero;
        int passIterations = 0;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            T batchLoss = imageTrainable.TrainOnImageBatch(typedLoader, raysPerBatch, imgOpts);
            passLoss = AddLossScalars(passLoss, batchLoss);
            passIterations++;

            if (epochBridge is not null && !epochBridge.OnEpoch(epoch + 1, epochs, batchLoss))
            {
                break;
            }

            if (passIterations == iterationsPerPass)
            {
                T meanLoss = numOps.Divide(passLoss, numOps.FromDouble(passIterations));
                passLoss = numOps.Zero;
                passIterations = 0;
                if (OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(optimizer, epoch, () => meanLoss))
                {
                    break;
                }
            }
        }

        if (_model is NeuralRadianceFields.Models.GaussianSplatting<T> gs
            && gs.GetOptions() is AiDotNet.Models.Options.GaussianSplattingOptions gsOpts
            && gsOpts.CompressOnBuildComplete)
        {
            gs.RunCompressionPass();
        }
    }

    /// <summary>
    /// Builds a <c>DatasetResult</c> by evaluating <paramref name="model"/> on the given partition, or
    /// <c>null</c> when the partition is empty (e.g. no held-out split was produced). Used to populate the
    /// direct-training branch's TestResult so configured test metrics have data to evaluate.
    /// </summary>
    /// <param name="model">The trained model to evaluate.</param>
    /// <param name="dataX">The partition's input features.</param>
    /// <param name="dataY">The partition's target values.</param>
    /// <param name="featureCount">The number of input features, used for the error and prediction statistics.</param>
    /// <returns>The populated dataset result, or <c>null</c> if the partition is empty, its inputs are training-only,
    /// or its predictions and targets differ in number.</returns>
    private OptimizationResult<T, TInput, TOutput>.DatasetResult? BuildDirectBranchDatasetResult(
        IFullModel<T, TInput, TOutput> model, TInput dataX, TOutput dataY, int featureCount)
    {
        if (!HasRows(dataX) || model is ITrainingInputContract { TrainsOnPredictInputs: false })
        {
            return null;
        }

        if (_model is ISyntheticTabularGenerator<T>) return null;

        if (model is ITrainingInputContract { TrainsOnPredictInputs: false })
        {
            ReportMissing("The error statistics of the trained model", "its training samples are not inputs it predicts from");
            return null;
        }

        var predictions = NeuralNetworks.NeuralBatchHelper.PredictMaybeBatched(model, dataX);
        if (SurvivalStats.TryScore(model, dataX, dataY, predictions) is { } survivalSet)
        {
            return SurvivalDatasetResult(survivalSet);
        }

        if ((MissingScores.ReasonFor(model) ?? MissingScores.ReasonFor(_model)) is { } noScoreReason)
        {
            return new OptimizationResult<T, TInput, TOutput>.DatasetResult
            {
                X = dataX,
                Y = dataY,
                Predictions = predictions,
                NoScoreReason = noScoreReason
            };
        }

        Vector<T> predictedVec;
        Vector<T> actualVec;
        try
        {
            predictedVec = ConversionsHelper.ConvertToVector<T, TOutput>(predictions);
            actualVec = ConversionsHelper.ConvertToVector<T, TOutput>(dataY);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            // An output type without numbers to compare; the model itself is trained and predicts.
            ReportMissing("The error statistics of the trained model", ex);
            return null;
        }

        if (predictedVec.Length != actualVec.Length)
        {
            // Class indices against one score per class, for example: no error statistics are defined.
            ReportMissing("The error statistics of the trained model",
                $"it predicts {predictedVec.Length} values for {actualVec.Length} targets");
            return null;
        }

        return new OptimizationResult<T, TInput, TOutput>.DatasetResult
        {
            X = dataX,
            Y = dataY,
            Predictions = predictions,
            ErrorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
            {
                Actual = actualVec,
                Predicted = predictedVec,
                FeatureCount = featureCount
            }),
            PredictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
            {
                Actual = actualVec,
                Predicted = predictedVec,
                NumberOfParameters = featureCount
            }),
        };
    }

    private static OptimizationResult<T, TInput, TOutput>.DatasetResult SurvivalDatasetResult(
        DataSetStats<T, TInput, TOutput> scores) => new()
    {
        X = scores.Features,
        Y = scores.Actual,
        Predictions = scores.Predicted,
        ErrorStats = scores.ErrorStats,
        PredictionStats = scores.PredictionStats,
        ActualBasicStats = scores.ActualBasicStats,
        SurvivalStats = scores.SurvivalStats
    };

    /// <summary>
    /// Adds the scores of one partition to the metrics of the run: the errors, or the survival scores the rows allow.
    /// </summary>
    private static void AddFinalMetrics(
        Dictionary<string, T> metrics, string partition, OptimizationResult<T, TInput, TOutput>.DatasetResult result)
    {
        if (result.SurvivalStats is { } survival)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            void Add(string name, double? value)
            {
                if (value is double score) metrics[$"{partition}_{name}"] = numOps.FromDouble(score);
            }

            Add("concordance_index", survival.ConcordanceIndex);
        }
        else if (result is { NoScoreReason: null, ErrorStats: { } errors })
        {
            metrics[$"{partition}_rmse"] = errors.RMSE;
            metrics[$"{partition}_mae"] = errors.MAE;
            metrics[$"{partition}_mse"] = errors.MSE;
        }
    }

    private static bool HasRows(TInput data) => data switch
    {
        AiDotNet.Tensors.LinearAlgebra.Matrix<T> m => m.Rows > 0,
        AiDotNet.Tensors.LinearAlgebra.Tensor<T> t => t.Length > 0,
        AiDotNet.Tensors.LinearAlgebra.Vector<T> v => v.Length > 0,
        _ => false,
    };

    /// <summary>
    /// Standard supervised training entry point. Runs the full data-preparation +
    /// optimizer.Optimize pipeline against the given training data; this contains all
    /// the core supervised learning logic.
    /// </summary>
    /// <param name="x">The input features.</param>
    /// <param name="y">The target values.</param>
    /// <param name="cancellationToken">A token that cancels training.</param>
    /// <returns>A task that represents the asynchronous operation, containing the trained model.</returns>
    private async Task<AiModelResult<T, TInput, TOutput>> BuildSupervisedInternalAsync(
        TInput x, TOutput y, CancellationToken cancellationToken)
    {
        // SUPERVISED TRAINING PATH

        // Reset per-run stopping state so a second BuildAsync() on the same builder does not evaluate a
        // configured stopping criterion against loss history left over from the previous run.
        _stoppingLossHistory.Clear();
        ResetTrainingReport();

        // Refuse an unsupported validation setup before starting any sessions.
        if (_crossValidator is not null) RefuseAugmentation();

        // Create profiler session if profiling is enabled
        var profilerSession = CreateProfilerSession();
        using var _ = profilerSession?.Scope("BuildSupervisedInternalAsync");
        ValidateLossAttributionConfiguration();

        // Push configured training components into the model/optimizer before anything trains.
        AdoptModelOptimizer();
        ApplyConfiguredLossFunction();
        ApplyConfiguredLearningRateScheduler();

        // ============================================================================
        // Training Infrastructure Initialization
        // ============================================================================

        // Variables to track training infrastructure state
        string? experimentRunId = null;
        string? experimentId = null;
        IExperimentRun<T>? experimentRun = null;
        string? monitorSessionId = null;
        string? checkpointPath = null;
        string? registeredModelName = null;
        int? modelVersion = null;
        string? dataVersionHash = null;
        var trainingStartTime = DateTime.UtcNow;

        // If a federated-aware data loader is configured, prefer its natural client partitions (e.g., LEAF users).
        // This keeps federated simulations faithful to benchmark/client boundaries and avoids leaking partitioning
        // concerns into the public facade API.
        List<(int ClientId, int StartRow, int SampleCount)>? federatedClientRanges = null;
        if (_federatedLearningOptions != null &&
            _dataLoader is IFederatedClientDataLoader<T, TInput, TOutput> federatedClientDataLoader)
        {
            var aggregated = BuildAggregatedDatasetFromClientData(federatedClientDataLoader.ClientData);
            x = aggregated.X;
            y = aggregated.Y;
            federatedClientRanges = aggregated.ClientRanges;
        }

        RejectUnappliedDistributedSettings();
        var processes = _inMemoryProcesses;
        RejectInMemoryTrainersOnMultipleProcesses(processes);
        (x, y) = ShareInMemoryRows(processes, x, y);

        // Convert and validate inputs
        int xSamples = ConversionsHelper.GetSampleCount<T, TInput>(x);
        int ySamples = ConversionsHelper.GetSampleCount<T, TOutput>(y);

        if (xSamples != ySamples)
            throw new ArgumentException("Number of rows in features must match length of actual values", nameof(x));

        var rowData = ConfiguredRowData();
        if (rowData is not null) ValidateRowData(rowData, xSamples, InputHelper<T, TInput>.GetInputSize(x));

        // Convert inputs to Matrix/Vector for internal processing
        var convertedX = ConversionsHelper.ConvertToMatrix<T, TInput>(x);
        var convertedY = ConversionsHelper.ConvertToVector<T, TOutput>(y);

        // AUTOML SEARCH (if configured and no model explicitly set)
        // AutoML finds the best model type and hyperparameters automatically
        AutoMLRunSummary? autoMLSummary = null;
        // AutoML is the DEFAULT whenever the user hasn't pinned a concrete trainable model:
        // either they configured no model at all, or they passed an IAutoMLModel via
        // ConfigureModel (an AutoML engine IS an IFullModel — no dedicated Configure needed).
        // Engine resolves to: the one from ConfigureAutoML(options), else the model if it's an
        // IAutoMLModel, else a built-in RandomSearch default.
        bool concreteModelPinned = _model != null && _model is not IAutoMLModel<T, TInput, TOutput>;

        // A configured loss can only be honoured on a concrete model (ApplyConfiguredLossFunction above set it
        // on the pinned model). AutoML constructs and trains its candidate models internally, so there is no
        // model here to receive the loss — fail loudly rather than silently training against the wrong loss.
        if (_configuredLossFunction is not null && !concreteModelPinned)
        {
            throw new NotSupportedException(
                "ConfigureLossFunction requires a concrete model pinned via ConfigureModel: it cannot be " +
                "applied to an AutoML search, which builds and trains candidate models internally. Pin a model, " +
                "or supply the loss through that model's constructor/options.");
        }

        if (!concreteModelPinned)
        {
            _autoMLModel ??= (_model as IAutoMLModel<T, TInput, TOutput>)
                ?? CreateBuiltInAutoMLModel((_autoMLOptions?.SearchStrategy).GetValueOrDefault(AutoMLSearchStrategy.RandomSearch));
            Console.WriteLine("AutoML configured - starting model search...");
            var searchStartedUtc = DateTimeOffset.UtcNow;

            // Expert search-space controls (all optional; null uses task-family defaults).
            // Candidate include/exclude rules are applied after the training split, where
            // we have the actual target data needed to infer the same default task family
            // the built-in AutoML engine would infer.
            var searchSpace = _autoMLOptions?.SearchSpace;
            if (searchSpace?.HyperparameterSpace is { Count: > 0 } hpSpace)
            {
                _autoMLModel.SetSearchSpace(hpSpace);
            }

            // Step 1: Split data FIRST to prevent data leakage
            TInput autoMLPreparedX = x;
            TOutput autoMLPreparedY = y;

            bool shuffleBeforeSplit = !(_autoMLOptions?.TaskFamilyOverride == AutoMLTaskFamily.TimeSeriesForecasting
                || _autoMLOptions?.TaskFamilyOverride == AutoMLTaskFamily.TimeSeriesAnomalyDetection);

            var splitResult = DataSplitter.Split<T, TInput, TOutput>(
                autoMLPreparedX, autoMLPreparedY, trainRatio: 0.7, validationRatio: 0.15, shuffle: shuffleBeforeSplit);
            var autoMLXTrain = splitResult.XTrain;
            var autoMLYTrain = splitResult.yTrain;
            var autoMLXVal = splitResult.XVal;
            var autoMLYVal = splitResult.yVal;

            // Step 2: Apply data preparation (SMOTE, outlier removal) to training data ONLY after split.
            // Applying before split would leak test/validation information via synthetic samples.
            if (_dataPreparationPipeline != null && _dataPreparationPipeline.Count > 0)
            {
                if (autoMLXTrain is Matrix<T> xMatrix && autoMLYTrain is Vector<T> yVector)
                {
                    var (prepX, prepY) = _dataPreparationPipeline.FitResample(xMatrix, yVector);
                    autoMLXTrain = (TInput)(object)prepX;
                    autoMLYTrain = (TOutput)(object)prepY;
                }
                else if (autoMLXTrain is Tensor<T> xTensor && autoMLYTrain is Tensor<T> yTensor)
                {
                    var (prepX, prepY) = _dataPreparationPipeline.FitResampleTensor(xTensor, yTensor);
                    autoMLXTrain = (TInput)(object)prepX;
                    autoMLYTrain = (TOutput)(object)prepY;
                }
            }

            // Step 3: Apply preprocessing pipeline (scaling, encoding, etc.) to training only
            if (_preprocessingPipeline != null)
            {
                autoMLXTrain = _preprocessingPipeline.FitTransform(autoMLXTrain);
                autoMLXVal = _preprocessingPipeline.Transform(autoMLXVal);
            }

            if (searchSpace is not null || _autoMLOptions?.TaskFamilyOverride is not null)
            {
                int featureCount = InputHelper<T, TInput>.GetInputSize(autoMLXTrain);
                var resolvedTaskFamily = _autoMLOptions?.TaskFamilyOverride
                    ?? AutoMLTaskFamilyInference.InferFromTargets<T, TOutput>(autoMLYTrain);
                var budgetPreset = _autoMLOptions?.Budget.Preset ?? AutoMLBudgetPreset.Standard;
                var defaultCandidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
                    resolvedTaskFamily,
                    featureCount,
                    budgetPreset,
                    InputHelper<T, TInput>.GetBatchSize(autoMLXTrain));
                var effectiveCandidates = searchSpace?.ResolveCandidates(defaultCandidates)
                    ?? defaultCandidates.ToList();
                if (effectiveCandidates.Count > 0)
                {
                    _autoMLModel.SetCandidateModels(effectiveCandidates);
                }
            }

            if (_autoMLOptions?.TaskFamilyOverride is AutoMLTaskFamily taskFamilyOverride)
            {
                if (!_autoMLOptions.OptimizationMetricOverride.HasValue)
                {
                    var (metric, maximize) = AutoMLDefaultMetricPolicy.GetDefault(taskFamilyOverride);
                    _autoMLModel.SetOptimizationMetric(metric, maximize);
                }
            }

            // Wire the per-candidate hook so the user's WeightStreamingConfig
            // (force-on, force-off, or threshold override) applies to every
            // candidate the search instantiates — not just the post-search
            // winner. Without this, large neural candidates run with the
            // env-var/default threshold during the search itself, so a 562B
            // model can OOM during candidate evaluation even though the
            // caller configured force-on streaming. Subscribe BEFORE
            // SearchAsync, unsubscribe AFTER (search-scoped) so the hook
            // doesn't leak into a follow-up SearchAsync on the same
            // _autoMLModel instance with a different builder's config.
            void OnAutoMLCandidate(IFullModel<T, TInput, TOutput> candidate)
            {
                if (candidate is NeuralNetworks.NeuralNetworkBase<T> nnCandidate)
                {
                    ApplyWeightStreamingConfigTo(nnCandidate);
                }
            }
            _autoMLModel.OnCandidateCreated += OnAutoMLCandidate;

            IFullModel<T, TInput, TOutput> bestModel;
            try
            {
                // Run AutoML search to find the best model
                bestModel = await _autoMLModel.SearchAsync(
                    autoMLXTrain,
                    autoMLYTrain,
                    autoMLXVal,
                    autoMLYVal,
                    _autoMLModel.TimeLimit,
                    cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                _autoMLModel.OnCandidateCreated -= OnAutoMLCandidate;
            }

            _model = bestModel;
            // Re-apply checkpointing config now that AutoML has selected the
            // model — the BuildAsync entry-point applied it once against the
            // pre-AutoML _model (often null), so the AutoML-chosen model would
            // otherwise miss the user's UseGradientCheckpointing=true setting.
            ApplyGradientCheckpointingFromMemoryConfig();
            // Same for weight-streaming config: BuildAsync's earlier call ran
            // against the pre-AutoML _model. After AutoML picks bestModel,
            // the user's WeightStreamingConfig (Enabled override or per-instance
            // ThresholdParameters) needs to flow through to the new model
            // instance or auto-detect on the first forward will use the
            // env-var / default threshold instead of the configured one.
            // Closes review-comment #1271.s-NU.
            ApplyWeightStreamingConfig();

            var searchEndedUtc = DateTimeOffset.UtcNow;
            autoMLSummary = CreateAutoMLRunSummary(searchStartedUtc, searchEndedUtc);

            Console.WriteLine("AutoML search complete.");
            Console.WriteLine($"Best score: {_autoMLModel.BestScore}");
            Console.WriteLine($"Trials completed: {_autoMLModel.GetTrialHistory().Count}");
        }

        // Validate model is set (either by user, agent, or AutoML)
        if (_model == null)
            throw new InvalidOperationException("Model implementation must be specified. Use ConfigureModel() to set a model, ConfigureAutoML() for automatic model selection, or enable agent assistance.");

        if (_hyperparameterOptimizer is not null && _hyperparameterSearchSpace is not null)
            MissingScores.RefuseRanking(_model, "The hyperparameter search");

        // ============================================================================
        // SELF-SUPERVISED LEARNING PRETRAINING (#1361 #4) — runs BEFORE main training.
        // ConfigureSelfSupervisedLearning(configure, pretrainAction) is the wire-up
        // entry point — the SSL subsystem requires an encoder-shaped INeuralNetwork
        // that can't be transparently extracted from arbitrary IFullModel<T, TInput,
        // TOutput>. The user-supplied action is responsible for running the SSL
        // method (SimCLR / MoCo / BYOL / DINO / MAE / Barlow Twins) over its
        // pretraining batches and returning the model that should feed into main
        // supervised training (typically the same model with its encoder updated).
        // The single-argument overload (Action<SelfSupervisedLearningConfig<T>>) stores configuration
        // without running any pretraining stage — that path is config-only.
        // ============================================================================
        if (_selfSupervisedLearningPretrainAction is not null)
        {
            if (_selfSupervisedLearningConfig is null)
                throw new InvalidOperationException(
                    "_selfSupervisedLearningPretrainAction was set without _selfSupervisedLearningConfig — internal builder invariant violated.");
            _model = await _selfSupervisedLearningPretrainAction(_model, _selfSupervisedLearningConfig, CancellationToken.None).ConfigureAwait(false);
            if (_model is null)
                throw new InvalidOperationException(
                    "ConfigureSelfSupervisedLearning's pretrainAction returned null. " +
                    "The hook must return a non-null IFullModel<T, TInput, TOutput> for main training to proceed.");
        }
        else if (_selfSupervisedLearningConfig?.Method is not null)
        {
            // An SSL method configured without an explicit pretrain action still runs: a default loop
            // pretrains the method on the unlabeled inputs, watching for representation collapse and
            // probing representation quality. If the method was built around the model's encoder, the
            // model is pretrained in place; otherwise the pretrained encoder is on the method
            // (GetEncoder). The result is surfaced on AiModelResult.SelfSupervisedLearningPretrainingResult.
            _selfSupervisedLearningPretrainingResult = RunDefaultSelfSupervisedLearningPretraining(_selfSupervisedLearningConfig, x, y);
        }

        // Wire instance-level preprocessing/postprocessing onto DocumentNeuralNetworkBase models.
        // This replaces the former static PreprocessingRegistry/PostprocessingRegistry approach,
        // which caused race conditions when multiple models were built concurrently.
        ConfigureDocumentTransformers(_model);

        ApplyConfiguredCreditRule();

        // AutoML may have chosen the model since the build started.
        AdoptModelOptimizer();

        // Use defaults for the optimizer if not set; a neural network's own was adopted above. ConfigureRegularization
        // and ConfigureDistributedTraining both require gradient semantics:
        // regularization is applied in GradientBasedOptimizerBase, and DDP
        // synchronizes gradients before applying an update. In those configured
        // paths, promote the default to AdamOptimizer instead of constructing
        // NormalOptimizer and failing later in the requested feature path.
        //
        // A model that fits completely in its own Train (IDirectFitModel: closed-form regression, trees and
        // ensembles, kernel models) is the exception. A gradient optimizer never calls Train: it steps its own
        // initial parameters along the gradient, which replaces the model's fit with a far worse one and reports no
        // error (#2759: ridge regression R2 -1097 under Adam against 0.979 from its closed form). Such a model is
        // trained through its Train whatever gradient optimizer was configured or would have been the default,
        // unless the build is federated or distilling, which are gradient methods by definition. On several processes each
        // one fits it on all rows, as one process does.
        IOptimizer<T, TInput, TOutput> optimizer;
        bool gradientTrainingRequired = _federatedLearningOptions is not null
            || _knowledgeDistillationOptions is not null
            || _configuredDistillationStrategy is not null;
        bool fitsInTrain = !gradientTrainingRequired
            && _model is IDirectFitModel { FitsInTrain: true };
        bool regularizationIgnoredForDirectFit = false;
        // Type names without the generic arity suffix ("RidgeRegression", not "RidgeRegression`1").
        static string DisplayName(object instance)
        {
            string name = instance.GetType().Name;
            int arity = name.IndexOf('`');
            return arity < 0 ? name : name.Substring(0, arity);
        }

        if (fitsInTrain && (_optimizer is null || _optimizer is IGradientBasedOptimizer<T, TInput, TOutput>))
        {
            if (_optimizer is not null)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"[AiDotNet] Warning: {DisplayName(_optimizer)} was configured for {DisplayName(_model)}, which fits " +
                    "completely in its own Train (closed form, tree induction or a kernel solver). A gradient optimizer " +
                    "would replace that fit, so it is ignored and the model is trained with its own method. Remove the " +
                    "ConfigureOptimizer call for this model to silence this warning.");
            }

            if (_regularization is not null)
            {
                // The builder's regularization is applied in the gradient step, which this model does not take.
                regularizationIgnoredForDirectFit = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"[AiDotNet] Warning: ConfigureRegularization has no effect on {DisplayName(_model)}, which fits " +
                    "completely in its own Train: the builder applies regularization in a gradient step this model does " +
                    "not take. Pass the regularization to the model itself (its constructor or options) instead.");
            }

            optimizer = new NormalOptimizer<T, TInput, TOutput>(_model);
        }
        else if (_optimizer is not null)
        {
            optimizer = _optimizer;
        }
        else if (_regularization is not null
            || _distributedBackend is not null
            || _distributedConfiguration is not null)
        {
            optimizer = new Optimizers.AdamOptimizer<T, TInput, TOutput>(_model);
        }
        else
        {
            optimizer = new NormalOptimizer<T, TInput, TOutput>(_model);
        }

        // Federated clients train for the configured local epochs.
        long? recipeSteps = ApplyTrainingLength(
            optimizer.GetOptions(),
            StepsPerEpoch((long)(InputHelper<T, TInput>.GetBatchSize(x) * 0.7), ResolveConfiguredDirectBatchSize(32)),
            lengthSetElsewhere: _federatedLearningOptions is not null);

        ApplyConfiguredFitnessCalculator(optimizer);

        // Wire ConfigureCaching through to the optimizer's in-training caches (gradient + model-eval).
        // ConfigureCaching stored a CacheConfig on the builder but nothing consumed it, so the bounded
        // gradient/model caches always ran at their built-in defaults. Apply the user's capacity /
        // eviction-policy / enabled choices here; ApplyCacheConfiguration swaps the caches at runtime so
        // an optimizer constructed before ConfigureCaching was called still honors the config.
        if (_cacheConfig is not null
            && optimizer is Optimizers.OptimizerBase<T, TInput, TOutput> optForCache)
        {
            optForCache.ApplyCacheConfiguration(_cacheConfig);
        }

        // Wire ConfigureRegularization through to the optimizer. Without
        // this, the user's regularization was stored on the builder
        // (_regularization) but the gradient-application loop inside
        // GradientBasedOptimizerBase read its own default L2 instead —
        // a stored-but-not-consumed bug discovered by AiDotNet#1345
        // Bucket7 ConfigureRegularization test. The setter on
        // GradientBasedOptimizerBase swaps the protected field at runtime
        // so optimizers constructed before ConfigureRegularization was
        // called still pick up the user's choice.
        if (_regularization is not null && !regularizationIgnoredForDirectFit)
        {
            if (optimizer is Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> gradOptForReg)
            {
                gradOptForReg.SetRegularization(_regularization);
            }
            else
            {
                // Non-gradient optimizers (NormalOptimizer, evolutionary,
                // any custom IOptimizer outside the GradientBasedOptimizerBase
                // family) don't have a Regularization slot. Fail fast here
                // so the misconfiguration surfaces at Build time rather than
                // as silently-dropped regularization at training time
                // (review #1368).
                throw new InvalidOperationException(
                    "ConfigureRegularization is only supported on gradient-based optimizers " +
                    $"(AdamOptimizer / SGDOptimizer / AdamWOptimizer / etc.); the active optimizer " +
                    $"is {optimizer.GetType().Name} which has no Regularization slot. " +
                    "Either switch to a GradientBasedOptimizerBase subclass or remove the " +
                    "ConfigureRegularization call.");
            }
        }

        // LORA ADAPTATION (if configured)
        // Apply LoRA adapters to neural network layers for parameter-efficient fine-tuning. The streaming path
        // calls the same helper with a sample peeked from its loader.
        // x is the raw input: a configured preprocessing pipeline is fitted and applied only further down, so the
        // probe is the model's input only when there is no pipeline.
        await ApplyConfiguredLoRAAdaptersAsync(
            () => Task.FromResult(TrySliceFirstSampleForLoRAWarmup(x)),
            sampleIsModelInput: _preprocessingPipeline is null).ConfigureAwait(false);


        // Wrap model and optimizer for distributed training if configured
        IFullModel<T, TInput, TOutput> model = _model;
        IOptimizer<T, TInput, TOutput> finalOptimizer = optimizer;

        // Enable mixed-precision training BEFORE distributed training wrapping (if configured)
        // This ensures mixed-precision is applied to the base model/optimizer before any wrapping.
        // Track whether FP16 actually engaged (and where) so the caller can inspect it on the
        // result surface rather than guessing whether their ConfigureMixedPrecision call took effect.
        bool mixedPrecisionEngaged = false;
        string mixedPrecisionStatus;
        if (_mixedPrecisionConfig != null)
        {
            // Verify T is float
            if (typeof(T) != typeof(float))
            {
                throw new InvalidOperationException(
                    $"Mixed-precision training requires T = float, got T = {typeof(T).Name}. " +
                    $"Use AiModelBuilder<float, ...> to enable mixed-precision training.");
            }

            var mixedPrecisionConfig = ResolveMixedPrecisionConfig(_mixedPrecisionConfig);
            var mixedPrecisionTargets = new List<string>();

            // Enable on neural network model if applicable
            if (_model is NeuralNetworkBase<T> neuralNet)
            {
                neuralNet.EnableMixedPrecision(mixedPrecisionConfig);
                mixedPrecisionTargets.Add("model");
            }

            // Enable on gradient-based optimizer if applicable
            if (optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> gradOptimizer)
            {
                gradOptimizer.EnableMixedPrecision(mixedPrecisionConfig);
                mixedPrecisionTargets.Add("optimizer");
            }

            mixedPrecisionEngaged = mixedPrecisionTargets.Count > 0;
            mixedPrecisionStatus = mixedPrecisionEngaged
                ? $"engaged: {mixedPrecisionConfig.PrecisionType} on {string.Join(" + ", mixedPrecisionTargets)}"
                : "ignored: neither the model nor the optimizer supports mixed precision";
        }
        else
        {
            mixedPrecisionStatus = "not requested";
        }

        // The optimizer runs its own loop on the plain model and shares its steps with the other processes, if there are
        // any. The trained model is wrapped for the configured strategy at the end.
        using var sharedTraining = ConnectOptimizer(processes, optimizer, fitsInTrain);

        bool usePartitionedFederatedData = _federatedLearningOptions != null && federatedClientRanges != null;
        int expectedFederatedSampleCount = 0;
        if (usePartitionedFederatedData)
        {
            foreach (var range in (federatedClientRanges ?? throw new InvalidOperationException("federatedClientRanges is null where it is required.")))
            {
                expectedFederatedSampleCount += range.SampleCount;
            }
        }

        // Preprocess the data in two stages:
        // 1. Data preparation (row-changing operations like outlier removal, augmentation)
        // 2. Preprocessing pipeline (transforms like scaling, encoding)
        TInput preparedX = x;
        TOutput preparedY = y;
        TInput preprocessedX;
        TOutput preprocessedY;
        PreprocessingInfo<T, TInput, TOutput>? preprocessingInfo = null;

        // Data preparation (outlier removal, augmentation via SMOTE, etc.) is applied AFTER
        // splitting to prevent data leakage. Applying FitResample before split would allow
        // synthetic samples derived from test/validation data to leak into the training set.
        // See the split paths below where FitResample is applied to training data only.

        // Step 1: Split and preprocess
        // CRITICAL: To prevent data leakage, the preprocessing pipeline must be fitted ONLY on
        // training data. Fitting on the full dataset (before splitting) leaks test/validation
        // statistics (mean, std dev, etc.) into the training pipeline, artificially inflating
        // metrics and producing overly-optimistic results.
        //
        // For federated learning with partitioned client data, ALL data is training data
        // (no split), so FitTransform on everything is correct.

        TInput XTrain;
        TOutput yTrain;
        // The split assigns all four. The partitioned federated path trains on every row and has no validation
        // or test set, so there they stay unset.
        TInput? XVal = default;
        TOutput? yVal = default;
        TInput? XTest = default;
        TOutput? yTest = default;
        bool validationUnavailable = false;
        // The row data as the model sees it: for the training rows, and for models that train on every row.
        int[] trainRows = Array.Empty<int>();
        TrainingRowData<T, TInput, TOutput>? trainRowData = null;
        TrainingRowData<T, TInput, TOutput>? fullRowData = null;

        if (usePartitionedFederatedData)
        {
            // Federated path: all data is training data — FitResample on everything is correct.
            if (_dataPreparationPipeline != null && _dataPreparationPipeline.Count > 0)
            {
                if (preparedX is Matrix<T> fedMatrix && preparedY is Vector<T> fedVector)
                {
                    var (prepX, prepY) = _dataPreparationPipeline.FitResample(fedMatrix, fedVector);
                    preparedX = (TInput)(object)prepX;
                    preparedY = (TOutput)(object)prepY;
                }
                else if (preparedX is Tensor<T> fedTensor && preparedY is Tensor<T> fedYTensor)
                {
                    var (prepX, prepY) = _dataPreparationPipeline.FitResampleTensor(fedTensor, fedYTensor);
                    preparedX = (TInput)(object)prepX;
                    preparedY = (TOutput)(object)prepY;
                }
            }

            // Federated path: all data is training data — FitTransform on everything is correct.
            if (_preprocessingPipeline is not null)
            {
                preprocessedX = _preprocessingPipeline.FitTransform(preparedX);
                preprocessedY = preparedY;

                preprocessingInfo = new PreprocessingInfo<T, TInput, TOutput>(
                    _preprocessingPipeline,
                    targetPipeline: _targetPipeline
                );
            }
            else
            {
                preprocessedX = preparedX;
                preprocessedY = preparedY;
            }

            var preprocessedMatrix = ConversionsHelper.ConvertToMatrix<T, TInput>(preprocessedX);
            var preprocessedVector = ConversionsHelper.ConvertToVector<T, TOutput>(preprocessedY);

            if (preprocessedMatrix.Rows != preprocessedVector.Length)
            {
                throw new InvalidOperationException(
                    "Federated learning with partitioned client data requires preprocessing to preserve X/y row alignment. " +
                    $"Got X rows={preprocessedMatrix.Rows} and y length={preprocessedVector.Length}.");
            }

            if (preprocessedMatrix.Rows != expectedFederatedSampleCount)
            {
                throw new InvalidOperationException(
                    "Federated learning with partitioned client data requires preprocessing to preserve the total number of samples and row ordering. " +
                    $"Expected {expectedFederatedSampleCount} samples from the data loader partitions but preprocessing produced {preprocessedMatrix.Rows}. " +
                    "If you are using outlier removal, filtering, or other preprocessing that drops/reorders rows, disable it for partitioned federated learning or " +
                    "apply preprocessing at the per-client level before aggregating client datasets.");
            }

            // For natural per-client datasets (e.g., LEAF), avoid re-splitting at the sample level so that we can
            // preserve the client boundaries through preprocessing.
            XTrain = preprocessedX;
            yTrain = preprocessedY;
        }
        else
        {
            // Standard supervised learning path: split FIRST, then fit preprocessing on training only.
            // This prevents data leakage from test/validation sets into the preprocessing pipeline.
            // Disable shuffling for time-series tasks to preserve chronological ordering.
            // Disable shuffling for time-series models to preserve chronological ordering.
            // Random shuffling destroys the sequential dependencies that TS models rely on.
            // A forecasting network's rows are windows that overlap their neighbours, so shuffled held-out rows would repeat
            // most of what it was trained on.
            bool isTimeSeriesModel = _model is TimeSeries.TimeSeriesModelBase<T> or Finance.Base.ForecastingModelBase<T>
                || _autoMLOptions?.TaskFamilyOverride == AutoMLTaskFamily.TimeSeriesForecasting
                || _autoMLOptions?.TaskFamilyOverride == AutoMLTaskFamily.TimeSeriesAnomalyDetection;
            bool shuffleBeforeSplit = !isTimeSeriesModel;

            // An explicitly configured splitter wins over the built-in ratio split. Without this,
            // ConfigureDataSplitter silently dropped its argument — which also left every splitter
            // under Preprocessing/DataPreparation/Splitting (walk-forward, purged k-fold,
            // combinatorial purged, ...) unreachable from the facade despite being implemented.
            if (rowData is not null)
            {
                // The row data has to follow its rows, so this path decides the rows first and then selects them.
                var split = SplitRows(
                    preparedX, preparedY, rowData, shuffleBeforeSplit, DefaultChronologicalEmbargo(isTimeSeriesModel));
                trainRows = split.Train;
                (XTrain, yTrain) = (SelectRows(preparedX, split.Train), SelectRows(preparedY, split.Train));

                // A given validation set takes the place of held-out rows, and goes through the same transforms below.
                (XVal, yVal) = rowData.ValidationFeatures is { } givenX && rowData.ValidationLabels is { } givenY
                    ? (givenX, givenY)
                    : (SelectRows(preparedX, split.Validation), SelectRows(preparedY, split.Validation));
                (XTest, yTest) = (SelectRows(preparedX, split.Test), SelectRows(preparedY, split.Test));
            }
            else if (TrySplitWithConfiguredSplitter(preparedX, preparedY,
                    out var splitXTrain, out var splitYTrain, out var splitXVal, out var splitYVal,
                    out var splitXTest, out var splitYTest))
            {
                (XTrain, yTrain, XVal, yVal, XTest, yTest) =
                    (splitXTrain, splitYTrain, splitXVal, splitYVal, splitXTest, splitYTest);
            }
            else
            {
                // One row leaves nothing to validate or test on, and a direct fit through it would be reported as trained.
                if (fitsInTrain && preparedX is Matrix<T> { Rows: 1 })
                    throw new InvalidOperationException(
                        "The data has only 1 sample, which cannot be split into training and test data. Provide at least 2 samples, "
                        + "or call Train on the model itself to fit it without an evaluation.");

                // Family-aware DEFAULT: forecast-horizon models get a purged/embargoed chronological split
                // (gap sized from the horizon so labels never straddle a boundary); i.i.d. families get the
                // shuffled stratified split (embargo is a no-op when shuffling).
                int splitEmbargo = DefaultChronologicalEmbargo(isTimeSeriesModel);
                (XTrain, yTrain, XVal, yVal, XTest, yTest) = DataSplitter.Split<T, TInput, TOutput>(
                    preparedX, preparedY, trainRatio: 0.7, validationRatio: 0.15, shuffle: shuffleBeforeSplit,
                    embargo: splitEmbargo);
            }

            validationUnavailable = _configuredDataSplitter is not null && XVal is not null && !HasRows(XVal);
            if (validationUnavailable)
            {
                _trainingNotices.Add(
                    $"Validation unavailable: the training partition of splitter '{_configuredDataSplitter!.Description}' cannot be split again. " +
                    "Training scores are in-sample. Test rows are reserved for evaluation.");
            }

            // Privileged features ride as the last columns, so the split kept them on their rows. They are removed
            // here, before preparation, preprocessing and every later reader: the student only ever sees x.
            _privilegedTrainFeatures = null;
            if (_knowledgeDistillationOptions is { PrivilegedFeatureCount: > 0 } privilegedKd)
            {
                if (_dataPreparationPipeline is { Count: > 0 })
                    throw new NotSupportedException(
                        "Privileged distillation cannot be combined with data preparation that adds or removes rows; "
                        + "the privileged features would no longer line up with their rows.");
                int privilegedCount = privilegedKd.PrivilegedFeatureCount;
                (XTrain, _privilegedTrainFeatures) = SplitPrivilegedColumns(XTrain, privilegedCount, keepPrivileged: true);
#pragma warning disable CS8604 // XVal and XTest are assigned by DataSplitter.Split above
                if (!validationUnavailable) XVal = SplitPrivilegedColumns(XVal, privilegedCount, keepPrivileged: false).Observable;
                XTest = SplitPrivilegedColumns(XTest, privilegedCount, keepPrivileged: false).Observable;
#pragma warning restore CS8604
            }

            // Apply data preparation (SMOTE, outlier removal, etc.) to training data ONLY after split.
            // Applying before split would leak test/validation information via synthetic samples.
            (XTrain, yTrain) = ResampleTrainingRows(XTrain, yTrain);

            // TARGET scaling (ConfigureTargetScaling): fit on TRAINING targets only, transform val/test
            // into the same scaled space so in-build metrics compare like-with-like. Predict inverse-
            // transforms outputs back to original units via PreprocessingInfo.InverseTransformPredictions.
            if (_targetPipeline is not null)
            {
                yTrain = _targetPipeline.FitTransform(yTrain);
#pragma warning disable CS8604 // yVal / yTest are assigned by DataSplitter.Split above
                if (!validationUnavailable) yVal = _targetPipeline.Transform(yVal);
                yTest = _targetPipeline.Transform(yTest);
#pragma warning restore CS8604
            }

            if (_preprocessingPipeline is not null)
            {
                // FitTransform on training data only — learns statistics from training set
                XTrain = _preprocessingPipeline.FitTransform(XTrain);

                // Transform (NOT FitTransform) validation and test data using training-fitted pipeline
#pragma warning disable CS8604 // XVal and XTest are assigned by DataSplitter.Split above
                if (!validationUnavailable) XVal = _preprocessingPipeline.Transform(XVal);
                XTest = _preprocessingPipeline.Transform(XTest);
#pragma warning restore CS8604

                preprocessingInfo = new PreprocessingInfo<T, TInput, TOutput>(
                    _preprocessingPipeline,
                    targetPipeline: _targetPipeline
                );

                preprocessedX = XTrain; // For downstream references
                preprocessedY = yTrain;
            }
            else
            {
                // No preprocessing pipeline configured - pass through, but keep any training-only data preparation
                preprocessedX = XTrain;
                preprocessedY = yTrain;
                if (_targetPipeline is not null)
                {
                    // Target-only scaling still needs a carrier so Predict can inverse-transform.
                    preprocessingInfo = new PreprocessingInfo<T, TInput, TOutput> { TargetPipeline = _targetPipeline };
                }
            }

            // An empty partition cannot be transformed, but optimizers still check its feature shape.
            // Match the final training shape after privileged columns are removed and features transformed.
            if (validationUnavailable)
            {
                XVal = SelectRows(XTrain, Array.Empty<int>());
                yVal = SelectRows(yTrain, Array.Empty<int>());
            }
        }

        if (rowData is not null)
        {
            fullRowData = TrainingRows.Copy(rowData);
            if (rowData.ValidationFeatures is not null)
            {
                (fullRowData.ValidationFeatures, fullRowData.ValidationLabels) = (XVal, yVal);
            }

            trainRowData = TrainingRows.Select(fullRowData, trainRows);
        }

        // Resolve the effective augmenter: explicit CustomAugmenter wins,
        // otherwise fall back to the modality factory which translates the
        // ImageSettings / TabularSettings / AudioSettings / TextSettings /
        // VideoSettings blocks into a pipeline of built-in augmenters
        // (review #1368 C6WKu). The factory returns null when no modality
        // settings are populated, leaving augmentation disabled — that
        // preserves the prior no-op behavior for callers who only set
        // IsEnabled without populating a settings block.
        object? effectiveAugmenter = null;
        if (_augmentationConfig is { IsEnabled: true } augCfg)
        {
            effectiveAugmenter = augCfg.CustomAugmenter ?? ResolveModalityAugmenter(augCfg);
        }
        // Apply ConfigureAugmentation if an augmenter (explicit or
        // modality-derived) resolved. Applied once before the optimizer
        // runs (offline data augmentation); per-batch / per-epoch (online)
        // augmentation would require deeper hooks into the optimizer's
        // batch loop. Discovered by AiDotNet#1345 Bucket8 ConfigureAugmentation
        // test.
        if (effectiveAugmenter is not null && _augmentationConfig is not null)
        {
            object customAug = effectiveAugmenter;
            // Split the cast check + the TInput cast into two separate
            // branches so the diagnostic can distinguish "augmenter type
            // mismatch" from "preprocessed input is not the expected
            // TInput at this point" (review #1368 C4TP1: a correctly-
            // typed augmenter with a TInput-changing preprocessor was
            // misleadingly blamed on the augmenter under the prior
            // combined-conditional).
            if (customAug is not AiDotNet.Augmentation.IAugmentation<T, TInput> typedAug)
            {
                throw new InvalidOperationException(
                    $"ConfigureAugmentation: CustomAugmenter of type {customAug.GetType().Name} is not " +
                    $"IAugmentation<{typeof(T).Name}, {typeof(TInput).Name}>. " +
                    "The augmenter's TData generic argument must match the AiModelBuilder's TInput. " +
                    "Use AugmentationConfig.SetCustomAugmenter<TNum, TData>(...) or the strongly-typed " +
                    "AugmentationConfig<T, TInput>.Augmenter property for a compile-time-checked " +
                    "setter that catches this at the call site.");
            }
            // `preprocessedX` is statically `TInput` (declared at L2799), so the
            // earlier `preprocessedX is not TInput` pattern-match was effectively
            // an always-false branch for non-null values — the reviewer (review
            // #1368 C6WKa) correctly flagged it as dead. Keep an explicit null
            // guard since TInput may be a reference type and a buggy upstream
            // preprocessing pipeline could legitimately produce null (caught
            // here at Build time instead of NRE-ing inside the augmenter).
            if (preprocessedX is null)
            {
                throw new InvalidOperationException(
                    "ConfigureAugmentation: the preprocessing pipeline output is null. " +
                    "ConfigurePreprocessing transformers must not return null for non-empty input. " +
                    "Check the configured pipeline's FitTransform implementation.");
            }

            var augContext = new AiDotNet.Augmentation.AugmentationContext<T>(
                isTraining: true,
                seed: _augmentationConfig.Seed);
            // typedAug is IAugmentation<T, TInput>, so Apply returns
            // TInput directly — no runtime cast needed (review #1368 C88R8:
            // prior `augmented is TInput` was trivially true for reference
            // types and a compile-time-known true for value types).
            TInput augmented = typedAug.Apply(preprocessedX, augContext);
            // Update the train-side X with the augmented data so the
            // optimizer sees the transformed inputs.
            preprocessedX = augmented;
            XTrain = augmented;
            // Emit the two ConfigureAugmentation constraint warnings
            // ONCE per process (not per Build) so multi-Build / CI
            // pipelines that exercise ConfigureAugmentation many times
            // don't get the same two lines in every trace (review
            // #1368 C4TPM). The flags are static so they're shared
            // across all AiModelBuilder<T, TInput, TOutput> instances —
            // the contract is process-wide informational.
            if (System.Threading.Interlocked.Exchange(ref AugmentationWarningLatch.OfflineEmitted, 1) == 0)
            {
                System.Diagnostics.Trace.TraceInformation(
                    "ConfigureAugmentation: applied a single offline pass to the training set before the optimizer runs. " +
                    "Per-epoch / per-batch stochastic augmentation is not yet wired into the optimizer batch loop; " +
                    "non-deterministic augmenters (random crop, noise, masking) will produce one fixed augmented " +
                    "copy reused every epoch. (This message logs once per process.)");
            }
            if (System.Threading.Interlocked.Exchange(ref AugmentationWarningLatch.XOnlyEmitted, 1) == 0)
            {
                System.Diagnostics.Trace.TraceInformation(
                    "ConfigureAugmentation: only transforms training X, not labels y. The configured augmenter " +
                    "must be 1:1 row-preserving on inputs (no row reorder / drop / N->M expansion). " +
                    "Non-1:1 augmenters will silently desynchronise X and y. (This message logs once per process.)");
            }
        }

        // Cross-validation can be performed using the new evaluation framework via AiModelResult.
        // Users can call CrossValidationEngine<T> directly for cross-validation needs.
        CrossValidationResult<T, TInput, TOutput>? cvResults = null;


        // ============================================================================
        // Start Training Infrastructure (before optimization)
        // ============================================================================

        // Track data version for reproducibility
        if (_dataVersionControl is not null)
        {
            // Compute a hash of the training data for lineage tracking
            // This enables reproducibility by recording exactly which data was used
            var dataVersionNumOps = MathHelper.GetNumericOperations<T>();
            dataVersionHash = ComputeDataVersionHash(convertedX, convertedY, dataVersionNumOps);

            // Note: For in-memory data, we cannot use CreateDatasetVersion (requires dataPath).
            // Instead, we track the data characteristics via the experiment run parameters below.
            // The data_version_hash is logged to experiment run parameters (line ~1122) and linked
            // via _dataVersionControl.LinkDatasetToRun (line ~1131) for full traceability.
            // Key metadata tracked: rows, columns, target_length, feature_count, training/validation/test samples.
        }

        // Folds must all start from the same synchronized, untrained model. A failure while
        // capturing that snapshot must not leave an experiment or monitoring session open.
        ShareStartingWeights(processes, model);
        KeepUntrainedModelForFolds();

        // Start experiment tracking run
        if (_experimentTracker is not null)
        {
            experimentId = _experimentTracker.CreateExperiment(
                name: "supervised-training",
                description: $"Supervised learning with {model.GetType().Name}",
                tags: new Dictionary<string, string>
                {
                    ["model_type"] = model.GetType().Name,
                    ["optimizer_type"] = finalOptimizer.GetType().Name,
                    ["framework"] = "AiDotNet"
                });

            experimentRun = _experimentTracker.StartRun(
                experimentId: experimentId,
                runName: $"run-{trainingStartTime:yyyyMMdd-HHmmss}",
                tags: new Dictionary<string, string>
                {
                    ["start_time"] = trainingStartTime.ToString("O")
                });

            experimentRunId = experimentRun.RunId;

            // Log hyperparameters from optimizer options
            var optimizerOptions = finalOptimizer.GetOptions();
            experimentRun.LogParameters(new Dictionary<string, object>
            {
                ["model_type"] = model.GetType() is { FullName: { } modelTypeName } ? modelTypeName : model.GetType().Name,
                ["optimizer_type"] = finalOptimizer.GetType() is { FullName: { } optimizerTypeName } ? optimizerTypeName : finalOptimizer.GetType().Name,
                ["max_iterations"] = optimizerOptions.MaxIterations,
                ["use_early_stopping"] = optimizerOptions.UseEarlyStopping,
                ["early_stopping_patience"] = optimizerOptions.EarlyStoppingPatience,
                ["training_samples"] = XTrain is Matrix<T> trainMatrix ? trainMatrix.Rows : 0,
                ["validation_samples"] = XVal is Matrix<T> valMatrix ? valMatrix.Rows : 0,
                ["test_samples"] = XTest is Matrix<T> testMatrix ? testMatrix.Rows : 0,
                ["feature_count"] = convertedX.Columns,
                ["target_length"] = convertedY.Length,
                ["data_version_hash"] = dataVersionHash ?? "not_tracked"
            });

            // Link data version to experiment run for full traceability
            if (_dataVersionControl is not null && dataVersionHash is not null)
            {
                try
                {
                    var datasetName = $"training-data-{model.GetType().Name}";
                    _dataVersionControl.LinkDatasetToRun(
                        datasetName: datasetName,
                        versionHash: dataVersionHash,
                        runId: experimentRunId,
                        modelId: null); // Model ID will be set after registry
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    ReportMissing("The link from the data version to the experiment run", ex);
                }
            }
        }

        RequireSamePreparedRows(processes, XTrain, yTrain, XVal, yVal);

        // Start training monitor session
        if (_trainingMonitor is not null)
        {
            monitorSessionId = _trainingMonitor.StartSession(
                sessionName: $"training-{model.GetType().Name}",
                metadata: new Dictionary<string, object>
                {
                    ["model_type"] = model.GetType().Name,
                    ["optimizer_type"] = finalOptimizer.GetType().Name,
                    ["experiment_run_id"] = experimentRunId ?? string.Empty,
                    ["start_time"] = trainingStartTime
                });
        }

        // ============================================================================
        // Hyperparameter Optimization (if configured)
        // ============================================================================

        HyperparameterOptimizationResult<T>? hyperparameterOptimizationResult = null;
        int? bestHyperparameterTrialId = null;
        Dictionary<string, object>? bestHyperparameters = null;

        if (_hyperparameterOptimizer is not null && _hyperparameterSearchSpace is not null)
        {
            var numOps = MathHelper.GetNumericOperations<T>();

            try
            {
                // Log hyperparameter optimization start
                if (_trainingMonitor is not null && monitorSessionId is not null)
                {
                    _trainingMonitor.LogMessage(monitorSessionId, LogLevel.Info, "Starting hyperparameter optimization...");
                }

                // The trials are scored with an error. A search that looks for the highest value gets it negated.
                bool negates = _hyperparameterOptimizer
                    is HyperparameterOptimization.HyperparameterOptimizerBase<T, TInput, TOutput> { LooksForHighest: true };
                T Score(T error)
                {
                    double value = Convert.ToDouble(error);
                    if (double.IsNaN(value) || double.IsInfinity(value)) error = numOps.MaxValue;
                    return negates ? numOps.Negate(error) : error;
                }

                // Create objective function that trains the model and returns validation loss
                T ObjectiveFunction(Dictionary<string, object> trialHyperparameters)
                {
                    // Every trial trains its own copy of the configured model, which stays as it is for the final training.
                    var trialModel = model.DeepCopy();
                    IOptimizer<T, TInput, TOutput>? trialOptimizer = null;
                    try
                    {
                        trialOptimizer = CreateSearchedOptimizer(finalOptimizer, trialModel, trialHyperparameters);

                        // Log hyperparameters for this trial to experiment tracker
                        if (experimentRun is not null)
                        {
                            foreach (var kvp in trialHyperparameters)
                            {
                                experimentRun.LogParameter($"hpo_trial_{kvp.Key}", kvp.Value);
                            }
                        }

                        // Train with current hyperparameters
                        RequireOptimizerTrainsObjective(trialOptimizer, trialModel, XTrain, yTrain);
#pragma warning disable CS8604 // XVal/yVal/XTest/yTest assigned by DataSplitter.Split
                        var trialData = OptimizerHelper<T, TInput, TOutput>.CreateOptimizationInputData(
                            XTrain, yTrain, XVal, yVal, XTest, yTest);
#pragma warning restore CS8604
                        OptimizationResult<T, TInput, TOutput> trialResult;
                        // Zero-alloc training scope (#1804): reuse Engine-op scratch across the trial's steps.
                        using (var __trainArena = AiDotNet.Tensors.Helpers.TensorArena.Create())
                        {
                            trialResult = trialOptimizer.Optimize(trialData);
                        }

                        // Only a score for the returned model is comparable across trials.
                        if (UnwrapOptimizer(trialOptimizer) is { } scoring
                            && scoring.TryGetRunError(trialResult, out var trialError, trialData))
                        {
                            return Score(trialError);
                        }

                        // The validation error, or the training error without validation rows. Neither is a failed trial.
                        return Score(TrialError(trialResult, XVal, yVal, XTrain, yTrain, convertedX.Columns));
                    }
                    finally
                    {
                        try
                        {
                            if (ReferenceEquals(trialOptimizer, finalOptimizer))
                            {
                                // A non-copyable optimizer is borrowed. Keep its original connection alive.
                                finalOptimizer.SetModel(model);
                            }
                            else
                            {
                                if (trialOptimizer is OptimizerBase<T, TInput, TOutput> own)
                                    own.DataParallel?.Disconnect(own);
                                if (trialOptimizer is IDisposable disposable) disposable.Dispose();
                                else if (trialOptimizer is IGradientBasedOptimizer<T, TInput, TOutput> gradient)
                                    gradient.DisposeGpuState();
                            }
                        }
                        finally
                        {
                            if (!ReferenceEquals(trialModel, model)) (trialModel as IDisposable)?.Dispose();
                        }
                    }
                }

                // Run hyperparameter optimization
                // No arena scope here (#1804): the HPO sampler runs no tensor ops of its own;
                // all actual training happens inside ObjectiveFunction -> trialOptimizer.Optimize,
                // which is already arena-scoped above. An outer arena here would only redundantly
                // enclose the per-trial arena.
                hyperparameterOptimizationResult = RunSearch(
                    _hyperparameterOptimizer, _hyperparameterSearchSpace, processes, ObjectiveFunction);
                if (negates) hyperparameterOptimizationResult = WithNegatedScores(hyperparameterOptimizationResult);

                // Extract best trial information
                if (hyperparameterOptimizationResult.BestTrial is not null)
                {
                    bestHyperparameterTrialId = hyperparameterOptimizationResult.BestTrial.TrialNumber;
                    bestHyperparameters = hyperparameterOptimizationResult.BestParameters;

                    // Log best hyperparameters to experiment tracker
                    if (experimentRun is not null && bestHyperparameters is not null)
                    {
                        foreach (var kvp in bestHyperparameters)
                        {
                            experimentRun.LogParameter($"best_{kvp.Key}", kvp.Value);
                        }

                        var bestValue = hyperparameterOptimizationResult.BestTrial.ObjectiveValue ?? numOps.Zero;
                        experimentRun.LogMetric("best_trial_objective", bestValue);
                    }

                    if (_trainingMonitor is not null && monitorSessionId is not null)
                    {
                        _trainingMonitor.LogMessage(monitorSessionId, LogLevel.Info,
                            $"HPO complete: best trial={bestHyperparameterTrialId}, completed={hyperparameterOptimizationResult.CompletedTrials}");
                    }
                }

                // The configured optimizer itself does the final training with the winning values, as it does without a
                // search. A copy would leave it, and a network that owns it, without the steps and moments of that training.
                if (bestHyperparameters is not null)
                {
                    ApplyTrialHyperparameters(finalOptimizer.GetOptions(), bestHyperparameters);
                    finalOptimizer = CreateSearchedOptimizer(finalOptimizer, model, bestHyperparameters);
                    // Direct steps, batch sizing and checkpoints must all see the same live optimizer.
                    // Leave the adopted optimizer's restore callback in place for ReleaseModelOptimizer.
                    // An optimizer the build chose itself is not kept: the next build would take it for the caller's.
                    if (ReferenceEquals(_optimizer, optimizer)) _optimizer = finalOptimizer;
                    if (_trainsWithModelOptimizer && !ReferenceEquals(optimizer, finalOptimizer)
                        && model is NeuralNetworks.NeuralNetworkBase<T> winningNetwork
                        && finalOptimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> winningOptimizer)
                    {
                        winningNetwork.SetBaseTrainOptimizer(winningOptimizer);
                    }
                }
                else
                {
                    finalOptimizer.Reset();
                    finalOptimizer.SetModel(model);
                }
            }
            catch (Exception ex) when (processes is null)
            {
                // Hyperparameter optimization is optional - log warning and continue
                if (_trainingMonitor is not null && monitorSessionId is not null)
                {
                    _trainingMonitor.LogMessage(monitorSessionId, LogLevel.Warning, $"HPO failed: {ex.Message}");
                }
            }
        }

        // Uncertainty quantification: create deep ensemble template before optimization
        var deepEnsembleTemplate = _uncertaintyQuantificationOptions is { Enabled: true, Method: UncertaintyQuantificationMethod.DeepEnsemble }
            ? _model.DeepCopy()
            : null;

        OptimizationResult<T, TInput, TOutput> optimizationResult;
        FederatedLearningMetadata? federatedLearningMetadata = null;
#pragma warning disable CS8604 // XVal/yVal/XTest/yTest assigned by DataSplitter.Split
        var optimizationInputData = OptimizerHelper<T, TInput, TOutput>.CreateOptimizationInputData(XTrain, yTrain, XVal, yVal, XTest, yTest);
#pragma warning restore CS8604

        // ============================================================================
        // Per-epoch training callbacks + per-epoch monitor streaming
        // ============================================================================
        // The in-memory supervised path delegates its epoch loop to the optimizer's
        // Optimize(...) call, so we hook the optimizer's per-epoch seam
        // (OptimizerBase.SetEpochProgressCallback) to (a) stream per-epoch metrics to the
        // configured training monitor, (b) invoke every user-registered ITrainingCallback,
        // and (c) abort when a callback returns false, the caller cancels, or the monitor
        // reports a critical issue. The direct-training path (model.Train) fires the same
        // driver once for its single training pass.
        // The per-epoch observability machinery only runs when something can watch or stop training: a
        // monitor, a callback, a stopping criterion or a token that can be cancelled. Without any the default
        // training path is left completely untouched: no bridge allocated, no hook registered,
        // no callbacks invoked, and no per-epoch work — so its behaviour and timing are
        // byte-for-byte identical to a build without this feature.
        bool trainingObservabilityEnabled = _trainingCallbacks.Count > 0 || _trainingMonitor is not null
            || _configuredStoppingCriterion is not null || cancellationToken.CanBeCanceled
            || model is ITrainingEpochReporter<T> { TrainingEpochCallback: not null };
        int totalPlannedEpochs = 0;
        EpochProgressBridge? epochBridge = null;
        if (trainingObservabilityEnabled)
        {
            try { totalPlannedEpochs = finalOptimizer.GetOptions().MaxIterations; }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                ReportMissing("The number of planned epochs in the training callbacks", ex);
            }
            epochBridge = new EpochProgressBridge(
                this, monitorSessionId, cancellationToken, totalPlannedEpochs,
                MathHelper.GetNumericOperations<T>().Zero);
            // Notify all callbacks that training is about to begin (once, before the loop).
            InvokeTrainingCallbacksBegin(totalPlannedEpochs);
        }

        // #1790: OnTrainEnd is contractually "always called" — callbacks release resources acquired in
        // OnTrainBegin there. Wrap the whole training dispatch so it fires in the finally below even if the
        // dispatch throws (federated trainer.Train, finalOptimizer.Optimize, a batch await foreach, etc.).
        bool earlyStopTriggered = false;
        string? stopReason = null;
        string? ownStopReason = null;
        string? firstFitStopReason = null;
        List<double>? rowGeneratorLosses = null;
        NetworkFinalFit? networkFinalFit = null;
        if (UnwrapOptimizer(finalOptimizer) is { } stoppingOptimizer) stoppingOptimizer.EarlyStopReason = null;
        // The non-streaming monitor session is normally closed (with final metrics) far below; if the
        // dispatch throws we never reach that, so track completion and close the session in the finally.
        bool trainingDispatchCompleted = false;
        // A configured PruningCompressionStrategy prunes the network as it trains, on every in-memory training path.
        // Attached inside the try, so the cleanup below detaches it on every failure; it stays attached only past a
        // completed dispatch and OnTrainEnd, for the pruning completion after the label below (which detaches it).
        AiDotNet.Pruning.NetworkPruningSchedule<T>? pruningSchedule = null;
        bool trainEndCallbacksCompleted = false;
        try
        {
            pruningSchedule = AttachConfiguredPruning(model, finalOptimizer);
            // A distillation strategy configured without ConfigureKnowledgeDistillation still expresses
            // intent to distill; engage the KD path (which fails clearly if no teacher was supplied) rather
            // than silently training as if the strategy were never configured.
            if (_configuredDistillationStrategy is not null && _knowledgeDistillationOptions is null)
            {
                _knowledgeDistillationOptions = new KnowledgeDistillationOptions<T, TInput, TOutput>
                {
                    Strategy = _configuredDistillationStrategy,
                };
            }

            // FEDERATED LEARNING PATH (facade-first: orchestration stays internal)
            if (_federatedLearningOptions != null)
            {
                if (_knowledgeDistillationOptions != null)
                {
                    throw new InvalidOperationException("Federated learning cannot be combined with knowledge distillation in the same Build() call.");
                }

                if (_distributedBackend != null || _distributedConfiguration != null)
                {
                    throw new InvalidOperationException("Federated learning is not currently compatible with distributed training configuration. Use either federated learning or distributed training per build.");
                }

                var flOptions = _federatedLearningOptions;

                Dictionary<int, FederatedClientDataset<TInput, TOutput>> clientPartitions;
                int effectiveClientCount;

                if (usePartitionedFederatedData)
                {
                    clientPartitions = CreateFederatedClientPartitionsFromClientRanges(
                        XTrain,
                        yTrain,
                        (federatedClientRanges ?? throw new InvalidOperationException("federatedClientRanges is null where it is required.")));

                    effectiveClientCount = clientPartitions.Count;

                    if (effectiveClientCount <= 0)
                    {
                        throw new InvalidOperationException("Federated client data resolved from the data loader is empty.");
                    }

                    if (flOptions.NumberOfClients != effectiveClientCount)
                    {
                        Console.WriteLine(
                            $"[AiDotNet] Warning: FederatedLearningOptions.NumberOfClients={flOptions.NumberOfClients} does not match the data loader client count {effectiveClientCount}. Using the data loader client count.");
                    }
                }
                else
                {
                    clientPartitions = CreateFederatedClientPartitions(XTrain, yTrain, flOptions.NumberOfClients, flOptions.Seed);
                    effectiveClientCount = clientPartitions.Count;
                }

                var advancedFederatedCapabilities = new AiDotNet.FederatedLearning.FederatedAdvancedCapabilities<T>(
                    contribution: _federatedContributionEvaluator,
                    fairness: _federatedFairnessConstraint,
                    drift: _federatedDriftDetector,
                    unlearner: _federatedUnlearner,
                    tee: _federatedTeeProvider,
                    zk: _federatedZkProofSystem,
                    mpc: _federatedSecureComputationProtocol,
                    psi: _federatedPrivateSetIntersection);

                var trainer = new AiDotNet.FederatedLearning.Trainers.InMemoryFederatedTrainer<T, TInput, TOutput>(
                    optimizerPrototype: finalOptimizer,
                    learningRateOverride: flOptions.LearningRate,
                    randomSeed: flOptions.Seed,
                    convergenceThreshold: flOptions.ConvergenceThreshold,
                    minRoundsBeforeConvergence: flOptions.MinRoundsBeforeConvergence,
                    federatedLearningOptions: flOptions,
                    clientSelectionStrategy: _federatedClientSelectionStrategy,
                    serverOptimizer: _federatedServerOptimizer,
                    heterogeneityCorrection: _federatedHeterogeneityCorrection,
                    homomorphicEncryptionProvider: _federatedHomomorphicEncryptionProvider,
                    advancedCapabilities: advancedFederatedCapabilities);

                var aggregationStrategy = _federatedAggregationStrategy ?? CreateDefaultFederatedAggregationStrategy(flOptions);
                trainer.SetAggregationStrategy(aggregationStrategy);
                trainer.Initialize(model, effectiveClientCount);

                federatedLearningMetadata = trainer.Train(
                    clientData: clientPartitions,
                    rounds: flOptions.MaxRounds,
                    clientSelectionFraction: flOptions.ClientSelectionFraction,
                    localEpochs: flOptions.LocalEpochs);

                optimizationResult = new OptimizationResult<T, TInput, TOutput>
                {
                    BestSolution = trainer.GetGlobalModel(),
                    Iterations = federatedLearningMetadata.RoundsCompleted
                };
            }
            else if (UseDirectTrainingPath(model))
            {
                // Branch rationale documented on UseDirectTrainingPath
                // (non-parametric models, ClusteringBase, NN + LoRA).
                if (_knowledgeDistillationOptions is not null)
                {
                    // A gradient-computable student on the direct path (e.g. a LoRA-wrapped neural
                    // network) can distill exactly as on the regular path. Genuinely non-parametric
                    // models (density clustering, most time-series) cannot: distillation is soft-label
                    // gradient matching, which those don't do.
                    if (model is IGradientComputable<T, TInput, TOutput> directDistillable)
                    {
                        RunKnowledgeDistillationTraining(directDistillable, XTrain, yTrain, finalOptimizer, epochBridge, monitorSessionId);
                        int distInputSize = InputHelper<T, TInput>.GetInputSize(XTrain);
                        optimizationResult = new OptimizationResult<T, TInput, TOutput>
                        {
                            BestSolution = model,
                            Iterations = 1,
                            SelectedFeatureIndices = Enumerable.Range(0, distInputSize).ToList(),
                            TrainingResult = new OptimizationResult<T, TInput, TOutput>.DatasetResult
                            {
                                X = XTrain,
                                Y = yTrain,
                                Predictions = model.Predict(XTrain),
                            },
                        };
                        // Leaving the try through the goto skips the line that marks the dispatch complete, and the
                        // finally would then end the monitor session the final-metrics path below still writes to.
                        trainingDispatchCompleted = true;
                        goto knowledgeDistillationHandled;
                    }

                    throw new NotSupportedException(
                        $"Knowledge distillation requires a gradient-computable student, but the model on the " +
                        $"direct-training path ('{model.GetType().Name}') is not one. Distillation is soft-label " +
                        "gradient matching, which non-parametric models (density clustering, most time series) " +
                        "do not perform. Remove the ConfigureKnowledgeDistillation() call for this model.");
                }

                // DIRECT TRAINING PATH for non-parametric models (TS, density-based clustering, etc.)
                // and partitioning clustering models (KMeans, BIRCH, GMM, etc.) — clustering's
                // ClusteringBase reports SupportsParameterInitialization=true (it has cluster
                // centers / labels / membership matrices that ARE parameters in the
                // IParameterizable sense), but its train path is the K-means EM loop, not the
                // outer-optimizer's clone-evaluate-select. Routing it through the regular
                // optimizer path made BuildAsync run hundreds of iterations of unrelated random
                // search, never actually call ClusteringBase.Train, take 150+ seconds on 90
                // samples, then return a fresh-init untrained model whose Predict() throws
                // "Model must be trained" — exactly the timeout pattern the 25 clustering
                // Builder_* tests in #1224 Cluster B were hitting. Probe _model (unwrapped)
                // not the local model variable, mirroring the useFullData check below — the
                // local may be a distributed-training wrapper.
                // These models use their own internal optimizers and don't benefit from the outer
                // optimizer's clone-evaluate-select loop. Train directly on the full training data.
                // For clustering/density models, train on the full dataset (not the
                // train/test split) since cluster structure depends on having all data points.
                // Note: preprocessedX/preprocessedY may only contain the training split in the
                // standard (non-federated) path. For clustering we need the complete dataset.
                //
                // Probe the *unwrapped* model: by this point the local `model` variable may be a
                // DDP/FSDP/ZeRO* distributed-training wrapper (see lines ~1921-1953), and a wrapper
                // is never a ClusteringBase<T> so the check would silently flip to false and route
                // clustering training back through the train/test split — which is exactly the bug
                // this clustering-data path was added to prevent.
                // Survival models built through Build(features, times, events) join clustering on this
                // path, for the same reason in a different shape: their event indicators are one value per
                // row, supplied alongside rather than inside X, so the rows Train sees have to be the rows
                // and the order the caller passed. A shuffled 80% subset would silently pair each subject
                // with somebody else's censoring.
                bool useFullData = _model is Clustering.Base.ClusteringBase<T>
                    || (_model is SurvivalAnalysis.SurvivalModelBase<T> survivalTarget
                        && survivalTarget.HasSuppliedEvents)
                    || (_model is CausalInference.CausalModelBase<T> causalTarget
                        && causalTarget.HasSuppliedTreatment)
                    || _model is ISyntheticTabularGenerator<T>;
                // Clustering models need ALL data points for correct density estimation.
                // Use preparedX/preparedY (the full dataset before train/test split) when
                // the preprocessing pipeline is not configured. When it IS configured,
                // apply the (already-fitted) pipeline to the full data so models operate
                // in the same coordinate space as predictions.
                TInput fullX;
                TOutput fullY;
                if (useFullData)
                {
                    if (_preprocessingPipeline is not null && _preprocessingPipeline.IsFitted)
                    {
                        fullX = _preprocessingPipeline.Transform(preparedX);
                        fullY = preparedY;
                    }
                    else
                    {
                        fullX = preparedX;
                        fullY = preparedY;
                    }
                }
                else
                {
                    fullX = XTrain;
                    fullY = yTrain;
                }
                var directX = fullX;
                var directY = fullY;

                // Override the earlier split-based sample counts logged at lines ~2222-2224 so
                // experiment run metadata reflects the dataset actually fed to Train(). Without
                // this, clustering runs would be reported with a train/val/test split that was
                // never used (we just trained on the full dataset).
                if (useFullData && experimentRun is not null)
                {
                    int effectiveSamples = InputHelper<T, TInput>.GetInputSize(directX);
                    experimentRun.LogParameters(new Dictionary<string, object>
                    {
                        ["training_samples"] = effectiveSamples,
                        ["validation_samples"] = 0,
                        ["test_samples"] = 0,
                        ["full_data_used"] = true,
                    });
                }

                var ownSeries = _model is ISyntheticTabularGenerator<T> ? null : model as TimeSeries.TimeSeriesModelBase<T>;
                var allSeriesRows = ownSeries is null ? null : RowsForFinalFit(model, preparedX, preparedY, directX);
                var firstFitTime = System.Diagnostics.Stopwatch.StartNew();
                if (ownSeries is not null && allSeriesRows is { } seriesRows
                    && ModelForFirstFit(ownSeries, seriesRows, (directX, directY), (XTest, yTest)) is IFullModel<T, TInput, TOutput> firstFitModel)
                {
                    model = firstFitModel;
                }

                // Models on this path run their own epoch loop inside Train(), so the facade cannot see
                // their epochs. Hand the bridge to any model that can report them, so
                // ConfigureTrainingCallback/ConfigureTrainingMonitor observe real per-epoch progress and
                // a callback returning false actually stops training — rather than being handed one
                // synthetic epoch after training has already finished, which no veto can affect.
                var epochReporter = model as ITrainingEpochReporter<T>;
                Func<TrainingProgress<T>, bool>? previousEpochCallback = null;
                bool bridgedEpochCallback = false;
                bool epochReported = false;
                if (epochReporter is not null && epochBridge is not null)
                {
                    previousEpochCallback = epochReporter.TrainingEpochCallback;
                    var bridged = Bridged(previousEpochCallback, epochBridge);
                    epochReporter.TrainingEpochCallback = progress =>
                    {
                        System.Threading.Volatile.Write(ref epochReported, true);
                        return bridged(progress);
                    };
                    bridgedEpochCallback = true;
                }

                try
                {
                    // Once the model has reported an epoch, the bridge above ends its training at the next one, and the
                    // model trained so far is returned. Its loops must not throw on the token before that. Until then,
                    // and in a model that trains without epochs, there is no such model, so they do.
                    using var beforeFirstEpoch = new CancellationTokenSource();
                    using var cancelled = cancellationToken.Register(() =>
                    {
                        if (!System.Threading.Volatile.Read(ref epochReported)) beforeFirstEpoch.Cancel();
                    });
                    using var trainingScope = bridgedEpochCallback ? Helpers.BuildCancellation.Enter(beforeFirstEpoch.Token) : null;
                    if (_model is ISyntheticTabularGenerator<T> rowGenerator)
                    {
                        // The rows as they were given: a generator scales the columns itself, and its rows have to come
                        // back in the caller's units.
                        rowGeneratorLosses = await FitRowGenerator(rowGenerator, preparedX, epochBridge, cancellationToken).ConfigureAwait(false);
                    }
                    else
                    {
                        if (finalOptimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> directGbo
                            && model is NeuralNetworks.NeuralNetworkBase<T> directNn)
                        {
                            InstallTrainingOptimizer(directNn, directGbo);
                        }

                        TrainingRows.Train(model, directX, directY, useFullData ? fullRowData : trainRowData);
                        // A forecaster ends its training on the token without throwing, also before its first epoch.
                        if (bridgedEpochCallback && !epochReported && model is TimeSeries.TimeSeriesModelBase<T> { StoppedFromOutside: true })
                            cancellationToken.ThrowIfCancellationRequested();
                    }
                }
                finally
                {
                    // Only touch the callback if THIS build attached the bridge, and restore whatever the caller
                    // had set — nulling unconditionally would wipe a callback the caller attached directly to a
                    // model instance they still hold and then ran through the builder without configuring one.
                    if (bridgedEpochCallback && epochReporter is not null)
                    {
                        epochReporter.TrainingEpochCallback = previousEpochCallback;
                    }
                }

                // Compute evaluation metrics
                int inputSize = InputHelper<T, TInput>.GetInputSize(directX);
                // A generator predicts nothing about the rows it is given.
                TOutput trainPredOutput = _model is ISyntheticTabularGenerator<T> ? directY : model.Predict(directX);
                var survivalTraining = SurvivalStats.TryScore(model, directX, directY, trainPredOutput);
                var directTrainingResult = new OptimizationResult<T, TInput, TOutput>.DatasetResult
                {
                    X = directX,
                    Y = directY,
                    Predictions = trainPredOutput,
                    SurvivalStats = survivalTraining?.SurvivalStats,
                    NoScoreReason = MissingScores.ReasonFor(model) ?? MissingScores.ReasonFor(_model)
                };
                if (survivalTraining is not null)
                {
                    directTrainingResult.ErrorStats = survivalTraining.ErrorStats;
                    directTrainingResult.PredictionStats = survivalTraining.PredictionStats;
                }
                else if (directTrainingResult.NoScoreReason is null)
                {
                    var trainPredVec = ConversionsHelper.ConvertToVector<T, TOutput>(trainPredOutput);
                    var trainActual = ConversionsHelper.ConvertToVector<T, TOutput>(directY);
                    directTrainingResult.ErrorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
                    {
                        Actual = trainActual,
                        Predicted = trainPredVec,
                        FeatureCount = inputSize
                    });
                    directTrainingResult.PredictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
                    {
                        Actual = trainActual,
                        Predicted = trainPredVec,
                        NumberOfParameters = inputSize
                    });
                }

                // Models that train opaquely report nothing, so drive the per-epoch callbacks/monitor
                // once for them: this path still streams metrics and honors abort/cancellation signals
                // uniformly with the optimizer path. No-op when no monitor/callback is configured
                // (bridge is null → default path untouched), and skipped when the model already
                // reported its own epochs above, which would otherwise append a bogus extra epoch 0.
                if (epochBridge is { EpochsObserved: 0 })
                {
                    // A survival model reports 1 minus its concordance index: it has no squared error.
                    if (directTrainingResult.NoScoreReason is { } noLossReason)
                        epochBridge.OnTrainedWithoutScores(noLossReason);
                    else if (survivalTraining?.SurvivalStats is { } survivalScores)
                        epochBridge.OnEpoch(0, MathHelper.GetNumericOperations<T>().FromDouble(survivalScores.Loss));
                    else
                        epochBridge.OnEpoch(0, directTrainingResult.ErrorStats.MSE);
                }

                // Populate TestResult on the direct-training path too: without it, configured test metrics
                // (ConfigureRegressionMetric/ConfigureClassificationMetric) have nothing to evaluate and the
                // conversion downstream fails. Evaluate the held-out test partition when the split produced one,
                // otherwise fall back to the training partition so the result is always well-formed.
                var directTestResult = BuildDirectBranchDatasetResult(model, XTest, yTest, inputSize)
                    ?? directTrainingResult;

                if (ownSeries is not null && allSeriesRows is { } finalRows
                    && model is TimeSeries.TimeSeriesModelBase<T> firstSeries)
                {
                    firstFitStopReason = firstSeries.TrainingStopReason;
                    if (FitSeriesOnAllRows(
                        ownSeries, firstSeries, finalRows, fullRowData, firstFitTime.Elapsed, epochBridge, cancellationToken)
                        is IFullModel<T, TInput, TOutput> finalModel)
                    {
                        model = finalModel;
                    }

                    firstFitStopReason ??= ownSeries.TrainingStopReason;
                }

                optimizationResult = new OptimizationResult<T, TInput, TOutput>
                {
                    BestSolution = model,
                    Iterations = 1,
                    SelectedFeatureIndices = Enumerable.Range(0, inputSize).ToList(),
                    TrainingResult = directTrainingResult,
                    TestResult = directTestResult
                };
            }
            else
            {
                // CONTINUAL LEARNING PATH: train the configured model on this task through a continual
                // learner built around it, preserving prior tasks. Replaces standard optimizer training,
                // which would overwrite earlier tasks.
                if (_continualLearningEnabled)
                {
                    RunContinualLearningTraining(model, XTrain, yTrain);

                    int clInputSize = InputHelper<T, TInput>.GetInputSize(XTrain);
                    var clPredictions = model.Predict(XTrain);
                    optimizationResult = new OptimizationResult<T, TInput, TOutput>
                    {
                        BestSolution = model,
                        Iterations = 1,
                        SelectedFeatureIndices = Enumerable.Range(0, clInputSize).ToList(),
                        TrainingResult = new OptimizationResult<T, TInput, TOutput>.DatasetResult
                        {
                            X = XTrain,
                            Y = yTrain,
                            Predictions = clPredictions,
                        },
                    };

                    trainingDispatchCompleted = true;
                    goto knowledgeDistillationHandled;
                }

                // REGULAR TRAINING PATH
                if (_knowledgeDistillationOptions is not null)
                {
                    // Knowledge distillation trains the student against a combined objective: a soft term
                    // matching the teacher's logits plus a hard term against the true label. That signal
                    // cannot travel through the optimizer's (predicted, actual) loss contract, which
                    // carries no teacher, so distillation runs its own gradient loop here rather than
                    // through finalOptimizer.Optimize. The gradient is produced by the configured
                    // IDistillationStrategy and applied through the student's own IGradientComputable
                    // surface via DistillationLossAdapter (see that type for why it deliberately routes
                    // through the CalculateDerivative fallback rather than the tape loss).
                    if (model is not IGradientComputable<T, TInput, TOutput> distillableStudent)
                    {
                        throw new NotSupportedException(
                            $"ConfigureKnowledgeDistillation requires a gradient-computable student, but model " +
                            $"'{model.GetType().Name}' does not implement IGradientComputable<T, TInput, TOutput>. " +
                            "Use a neural-network student, or drive distillation manually post-build via " +
                            "AiModelResult.KnowledgeDistillationOptions.");
                    }

                    RunKnowledgeDistillationTraining(distillableStudent, XTrain, yTrain, finalOptimizer, epochBridge, monitorSessionId);

                    // The student is trained in place; report it as the built model, mirroring the other
                    // in-place training branches.
                    int distInputSize = InputHelper<T, TInput>.GetInputSize(XTrain);
                    var distPredictions = model.Predict(XTrain);
                    optimizationResult = new OptimizationResult<T, TInput, TOutput>
                    {
                        BestSolution = model,
                        Iterations = 1,
                        SelectedFeatureIndices = Enumerable.Range(0, distInputSize).ToList(),
                        TrainingResult = new OptimizationResult<T, TInput, TOutput>.DatasetResult
                        {
                            X = XTrain,
                            Y = yTrain,
                            Predictions = distPredictions,
                        },
                    };

                    trainingDispatchCompleted = true;
                    goto knowledgeDistillationHandled;
                }

                // Ensure the optimizer has the model configured before optimization
                // This is required for InitializeRandomSolution to access model.ParameterCount
                finalOptimizer.SetModel(model);

                // #1833: propagate the configured optimizer's hyperparameters into models with
                // SPECIALIZED internal update paths (e.g. GaussianSplatting's per-attribute LR
                // schedule for position/scale/opacity/spherical-harmonics; DDPM's noise-prediction
                // schedule). Without this hook, those models silently ignore every
                // AdamOptimizerOptions knob except MaxIterations — the facade's Adam step runs
                // but finds no chunks to update because it walks the standard Layers path that
                // specialized models bypass, and the model's own internal update uses whatever
                // defaults its constructor was built with. See #1833 for the full diagnostic.
                //
                // Runs immediately after SetModel and before any Optimize call so per-attribute
                // LR schedules etc. are in place for the FIRST gradient step. Hook is a no-op
                // for models that don't implement IHyperparameterAware — every neural-network
                // model that fits the standard Layers walk (NeRF, InstantNGP, Transformer) picks
                // up hyperparameters via the normal Adam.Step path and doesn't need this route.
                var configuredOptimizerOptions = finalOptimizer.GetOptions();
                if (configuredOptimizerOptions is not null
                    && model is IHyperparameterAware<T, TInput, TOutput> hyperparameterAwareModel)
                {
                    hyperparameterAwareModel.ApplyOptimizerHyperparameters(configuredOptimizerOptions);
                }

                networkFinalFit = PrepareNetworkFinalFit(
                    model, finalOptimizer, preparedX, preparedY, XTrain, hasRowData: trainRowData is not null);

                // #1834 IMAGE-SPACE branch: if the caller registered an image loader AND the model
                // implements IImageTrainable, drive training via TrainOnImageBatch per iteration.
                // Image-space training has photometric-MSE semantics (rendered pixels vs ground-
                // truth photo pixels) that don't fit the standard (input, target) row shape, so we
                // route around the supervised optimizer.Optimize flow. Paper-standard AdamOptimizer
                // BatchSize is the rays-per-batch count for radiance fields.
                OptimizationResult<T, TInput, TOutput>? imageSpaceResult = null;
                if (_imageDataLoader is not null
                    && model is NeuralRadianceFields.Interfaces.IImageTrainable<T> imageTrainable
                    && _imageDataLoader is IDataLoader<NeuralRadianceFields.Data.ImageView<T>, NeuralRadianceFields.Data.PixelBatch<T>> typedImageLoader)
                {
                    int imageEpochs = finalOptimizer.GetOptions()?.MaxIterations ?? 100;
                    // Paper-standard rays-per-iteration is 1024–4096; AdamOptimizerOptions.BatchSize
                    // defaults to 32 (row-sample count for supervised training) which would starve
                    // an image-space step. Only honor an EXPLICITLY-set non-default BatchSize as
                    // rays-per-batch; otherwise use the radiance-field paper default of 1024.
                    const int PaperRaysPerBatch = 1024;
                    const int AdamDefaultBatchSize = 32;
                    int raysPerBatch =
                        configuredOptimizerOptions is AdamOptimizerOptions<T, TInput, TOutput> adamOpts
                            && adamOpts.BatchSize > 0
                            && adamOpts.BatchSize != AdamDefaultBatchSize
                            ? adamOpts.BatchSize
                            : PaperRaysPerBatch;

                    // Shared image-space training loop (extracted so both this branch and
                    // BuildImageOnlyInternalAsync route through the same helper).
                    RunImageSpaceTrainingLoop(
                        imageTrainable, typedImageLoader,
                        raysPerBatch, imageEpochs, finalOptimizer, configuredOptimizerOptions,
                        cancellationToken: cancellationToken,
                        epochBridge: epochBridge);

                    imageSpaceResult = new OptimizationResult<T, TInput, TOutput>
                    {
                        BestSolution = model,
                    };
                }

                if (imageSpaceResult is not null)
                {
                    // Trained above; the standard-supervised branches are skipped.
                    optimizationResult = imageSpaceResult;
                }
                else if (trainRowData?.QueryGroups is { } queryGroups
                    && TrainsInGroups(model)
                    && model is NeuralNetworks.NeuralNetworkBase<T> groupedNet
                    && XTrain is Tensor<T> groupedX && yTrain is Tensor<T> groupedY)
                {
                    TrainInGroups(groupedNet, groupedX, groupedY, queryGroups, finalOptimizer, epochBridge);
                    optimizationResult = new OptimizationResult<T, TInput, TOutput>
                    {
                        BestSolution = model,
                    };
                }
                else if (trainRowData is not null)
                {
                    var missingScores = MissingScores.ReasonFor(model) ?? MissingScores.ReasonFor(_model);
                    optimizationResult = TrainWithRowData(
                        model, trainRowData, XTrain, yTrain, XVal, yVal, XTest, yTest, missingScores is null ? epochBridge : null);
                    if (missingScores is not null) epochBridge?.OnTrainedWithoutScores(missingScores);
                }
                else if (ShouldUseDirectSupervisedNeuralTraining(model)
                    && model is IOwnTrainingSetup<T> neuralNetwork
                    && XTrain is Tensor<T> neuralX
                    && yTrain is Tensor<T> neuralY)
                {
                    int epochs = finalOptimizer.GetOptions()?.MaxIterations ?? 100;
                    optimizationResult = TrainTensorNeuralNetworkRows(model, neuralNetwork, neuralX, neuralY, epochs, epochBridge, finalOptimizer, optimizationInputData, recipeSteps);
                    // Direct training reports no evaluation, so configured regression/classification metrics would
                    // have nothing to score: evaluate the trained model on the existing train/validation/test splits.
                    int featureCount = InputHelper<T, TInput>.GetInputSize(XTrain);
                    var trainEval = BuildDirectBranchDatasetResult(model, XTrain, yTrain, featureCount);
                    if (trainEval is not null)
                    {
                        optimizationResult.TrainingResult = trainEval;
                        optimizationResult.ValidationResult =
                            BuildDirectBranchDatasetResult(model, XVal, yVal, featureCount) ?? trainEval;
                        optimizationResult.TestResult =
                            BuildDirectBranchDatasetResult(model, XTest, yTest, featureCount) ?? trainEval;
                    }
                }
                // Register the per-epoch driver so the optimizer's internal epoch loop streams
                // metrics to the monitor and consults user callbacks. Scoped to this Optimize
                // call only (cleared in finally) so HPO trials and reuse of the same optimizer
                // instance are unaffected. When NO monitor/callback is configured we take the
                // exact original code path (a bare Optimize call, no hook, no wrapper) so the
                // default training behaviour and timing are byte-for-byte unchanged.
                else if (epochBridge is not null && finalOptimizer is OptimizerBase<T, TInput, TOutput> epochHookOptimizer)
                {
                    RequireOptimizerTrainsObjective(finalOptimizer, model, XTrain, yTrain);
                    epochHookOptimizer.SetEpochProgressCallback((epoch, loss) => epochBridge.OnOptimizerEpoch(
                        epoch, loss, epochHookOptimizer.ObservedMetrics, epochHookOptimizer.ObservedNoLossReason));
                    try
                    {
                        // Zero-alloc training scope (#1804): reuse Engine-op scratch across steps.
                        using var __trainArena = AiDotNet.Tensors.Helpers.TensorArena.Create();
                        optimizationResult = finalOptimizer.Optimize(optimizationInputData);
                    }
                    finally
                    {
                        epochHookOptimizer.SetEpochProgressCallback(null);
                    }
                }
                else
                {
                    RequireOptimizerTrainsObjective(finalOptimizer, model, XTrain, yTrain);
                    // Optimize the final model on the full training set
                    // Zero-alloc training scope (#1804): reuse Engine-op scratch across steps.
                    using var __trainArena = AiDotNet.Tensors.Helpers.TensorArena.Create();
                    optimizationResult = finalOptimizer.Optimize(optimizationInputData);
                }
            }
            // An optimizer's own loop tracks its best epoch itself.
            var trainingOptimizer = finalOptimizer is DistributedTraining.IShardedOptimizer<T, TInput, TOutput> sharded
                ? sharded.WrappedOptimizer
                : finalOptimizer;
            if (_returnedEpoch is null
                && trainingOptimizer is IGradientBasedOptimizer<T, TInput, TOutput>
                    and OptimizerBase<T, TInput, TOutput> { ReturnedEpoch: int optimizerEpoch })
            {
                _returnedEpoch = optimizerEpoch;
            }

            // Stops that no callback, monitor or token asked for: the model or the optimizer ended the run itself.
            ownStopReason = model is TimeSeries.TimeSeriesModelBase<T> series
                ? firstFitStopReason ?? series.TrainingStopReason
                : (trainingOptimizer as OptimizerBase<T, TInput, TOutput>)?.EarlyStopReason;

            if (networkFinalFit is not null)
            {
                FitNetworkOnAllRows(
                    networkFinalFit, model, finalOptimizer, optimizationResult, optimizationInputData,
                    ShouldUseDirectSupervisedNeuralTraining(model), epochBridge, cancellationToken);
            }

            trainingDispatchCompleted = true;
        }
        finally
        {
            // OnTrainEnd ALWAYS fires — whether the dispatch completed every epoch, was aborted, or threw.
            // Also lift the abort state off the bridge for the result surface. Isolate the callback from the
            // session cleanup so a throwing OnTrainEnd can't leak the monitor session.
            try
            {
                if (epochBridge is not null)
                {
                    earlyStopTriggered = epochBridge.EarlyStopTriggered;
                    stopReason = epochBridge.StopReason;
                }

                if (!earlyStopTriggered && ownStopReason is not null)
                {
                    earlyStopTriggered = true;
                    stopReason = ownStopReason;
                }

                if (epochBridge is not null)
                {
                    InvokeTrainingCallbacksEnd(
                        epochBridge.LastEpoch, epochBridge.PlannedEpochs, epochBridge.LastLoss, epochBridge.Elapsed, epochBridge.NoLossReason);
                }
                trainEndCallbacksCompleted = true;
            }
            finally
            {
                // A failed dispatch or a throwing OnTrainEnd never reaches the pruning completion below: the schedule
                // must not stay attached to the caller's network.
                if (!trainingDispatchCompleted || !trainEndCallbacksCompleted) pruningSchedule?.Detach();
                // On a failed dispatch the normal LogMetrics + EndSession path far below is never reached, so
                // close the monitor session here to avoid leaking it. On success, leave it for that path
                // (which also logs the final metrics).
                if (!trainingDispatchCompleted && _trainingMonitor is not null && monitorSessionId is not null)
                {
                    _trainingMonitor.EndSession(monitorSessionId);
                }
            }
        }

        // Knowledge distillation trains the student in place above and jumps here, skipping the
        // optimizer dispatch and its epoch-bridge handling (distillation runs its own gradient loop).
    knowledgeDistillationHandled:

        // Structured pruning ends with training; the best snapshot after the last pruning (best-epoch tracking restarted
        // there) is the pruned network built.
        if (pruningSchedule is not null)
            optimizationResult.BestSolution = FinishConfiguredPruning(pruningSchedule, model, optimizationResult.BestSolution, finalOptimizer);

        // Post-training stages, each on its own data: one-shot fine-tuning (#1357 / #1361), the staged training
        // pipeline (#1361 #2) and the curriculum-scheduled refinement pass (#1361 #3). The streaming path runs
        // the same helper after its loop. Optimizer metrics on optimizationResult stay pre-stage.
        optimizationResult.BestSolution = await RunConfiguredPostTrainingStagesAsync(
            optimizationResult.BestSolution, cancellationToken).ConfigureAwait(false);

        // Adversarial training (EnableAdversarialTraining) is the last training stage: it fits the defended model on
        // the training split as the model sees it (after data preparation, preprocessing and augmentation), never on
        // the validation or test rows, so the result predicts through the defended model.
        optimizationResult.BestSolution = ApplyConfiguredAdversarialDefense(optimizationResult.BestSolution, XTrain, yTrain);
        ShareTrainedModel(processes, optimizationResult.BestSolution, trainedTogether: sharedTraining is not null);
        sharedTraining?.Dispose();

        var trainingEndTime = DateTime.UtcNow;
        var trainingDuration = trainingEndTime - trainingStartTime;

        // ============================================================================
        // Finalize Training Infrastructure (after optimization)
        // ============================================================================

        // Optimizers may internally use training fitness when no validation rows exist.
        // Never publish that proxy as a held-out score, even if the optimizer aliases the two results.
        if (validationUnavailable)
        {
            optimizationResult.ValidationResult = new OptimizationResult<T, TInput, TOutput>.DatasetResult
            {
                NoScoreReason = "The configured splitter could not provide a separate validation set."
            };
        }

        // Every partition of a model without scores says why, also one that was never evaluated and would read as 0.
        var noScoreReason = MissingScores.ReasonFor(model) ?? MissingScores.ReasonFor(_model);
        if (noScoreReason is not null)
        {
            optimizationResult.TrainingResult.NoScoreReason = noScoreReason;
            optimizationResult.ValidationResult.NoScoreReason = noScoreReason;
            optimizationResult.TestResult.NoScoreReason = noScoreReason;
        }

        // Collect final metrics from optimization result
        var finalMetrics = new Dictionary<string, T>();
        AddFinalMetrics(finalMetrics, "training", optimizationResult.TrainingResult);
        AddFinalMetrics(finalMetrics, "validation", optimizationResult.ValidationResult);
        AddFinalMetrics(finalMetrics, "test", optimizationResult.TestResult);

        // Log final metrics to experiment run
        if (experimentRun is not null)
        {
            experimentRun.LogMetrics(finalMetrics, step: 1);
            if (noScoreReason is not null)
                experimentRun.LogParameter("no_score_reason", noScoreReason);
            experimentRun.LogParameter("training_duration_seconds", trainingDuration.TotalSeconds);
            experimentRun.Complete();
        }

        // Log final metrics to training monitor
        if (_trainingMonitor is not null && monitorSessionId is not null)
        {
            _trainingMonitor.LogMetrics(monitorSessionId, finalMetrics, step: 1);
            _trainingMonitor.EndSession(monitorSessionId);
        }

        // Save checkpoint if checkpoint manager is configured
        if (_checkpointManager is not null && optimizationResult.BestSolution is not null)
        {
            var checkpointMetrics = new Dictionary<string, T>(finalMetrics);
            var checkpointMetadata = new Dictionary<string, object>
            {
                ["experiment_run_id"] = experimentRunId ?? string.Empty,
                ["training_duration_seconds"] = trainingDuration.TotalSeconds,
                ["model_type"] = optimizationResult.BestSolution.GetType().Name
            };

            checkpointPath = _checkpointManager.SaveCheckpoint(
                model: optimizationResult.BestSolution,
                optimizer: finalOptimizer,
                epoch: 1,
                step: 1,
                metrics: checkpointMetrics,
                metadata: checkpointMetadata);
        }

        // Register model in model registry if configured
        if (_modelRegistry is not null && optimizationResult.BestSolution is not null)
        {
            registeredModelName = $"{model.GetType().Name}-{trainingStartTime:yyyyMMdd-HHmmss}";

            var modelMetadata = new ModelMetadata<T>
            {
                Name = registeredModelName,
                Version = "1.0",
                TrainingDate = trainingStartTime,
                FeatureCount = convertedX.Columns,
                Complexity = optimizationResult.BestSolution.GetType().GetProperties().Length,
                Description = $"Model trained via AiModelBuilder on {trainingStartTime:yyyy-MM-dd HH:mm:ss} UTC",
                AdditionalInfo = new Dictionary<string, object>
                {
                    ["experiment_run_id"] = experimentRunId ?? string.Empty,
                    ["training_duration_seconds"] = trainingDuration.TotalSeconds,
                    ["optimizer_type"] = finalOptimizer.GetType().Name
                }
            };

            // Add final metrics to AdditionalInfo (only non-null values)
            foreach (var metric in finalMetrics)
            {
                if (metric.Value is not null)
                {
                    modelMetadata.AdditionalInfo[$"metric_{metric.Key}"] = metric.Value;
                }
            }

            // Register the model name first — CreateModelVersion requires a
            // pre-existing registration. Without this call, the upstream
            // CreateModelVersion throws ArgumentException ("Model not found
            // in registry"). Discovered by AiDotNet#1345's integration-test
            // framework (Bucket3_QualityOfLifeTests
            // ConfigureModelRegistry_AndBuildAsync_TracksTrainedModel).
            _modelRegistry.RegisterModel(
                name: registeredModelName,
                model: optimizationResult.BestSolution,
                metadata: modelMetadata,
                tags: new Dictionary<string, string>
                {
                    ["auto-registered"] = "true",
                    ["source"] = "build-async",
                    ["registered-at"] = trainingStartTime.ToString("yyyy-MM-ddTHH:mm:ssZ")
                });

            modelVersion = _modelRegistry.CreateModelVersion(
                modelName: registeredModelName,
                model: optimizationResult.BestSolution,
                metadata: modelMetadata,
                description: $"Auto-registered from training run {experimentRunId ?? "unknown"}");
        }

        // Apply uncertainty quantification if configured
        ApplyUncertaintyQuantificationIfConfigured(optimizationResult.BestSolution, _uncertaintyQuantificationOptions);

        // Create deployment configuration from individual configs
        var deploymentConfig = DeploymentConfiguration.Create(
            _quantizer?.Configuration,
            _cacheConfig,
            _versioningConfig,
            _abTestingConfig,
            _telemetryConfig,
            _exportConfig,
            _gpuAccelerationConfig,
            _compressionConfig,
            _profilingConfig);

        // Build hyperparameters dictionary from optimizer options for result tracking
        var hyperparameters = new Dictionary<string, object>();
        try
        {
            var opts = finalOptimizer.GetOptions();
            hyperparameters["max_iterations"] = opts.MaxIterations;
            hyperparameters["use_early_stopping"] = opts.UseEarlyStopping;
            hyperparameters["early_stopping_patience"] = opts.EarlyStoppingPatience;
            hyperparameters["model_type"] = model.GetType().Name;
            hyperparameters["optimizer_type"] = finalOptimizer.GetType().Name;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("Part of the hyperparameter record", ex);
        }

        // Build training metrics history from optimization result
        var trainingMetricsHistory = new Dictionary<string, List<double>>();
        if (optimizationResult.FitnessHistory is not null && optimizationResult.FitnessHistory.Length > 0)
        {
            trainingMetricsHistory["fitness"] = new List<double>(
                AiDotNetEngine.Current.TensorCast<T, double>(optimizationResult.FitnessHistory.AsTensor()).ToArray());
        }

        if (rowGeneratorLosses is { Count: > 0 }) trainingMetricsHistory["train_loss"] = rowGeneratorLosses;

        // QUANTIZATION (if configured)
        // Apply post-training quantization to reduce model size and improve inference speed
        QuantizationInfo? quantizationInfo = null;
        AiDotNet.Diagnostics.QuantizationRetentionReport? quantizationRetentionReport = null;
        IReadOnlyList<AiDotNet.Diagnostics.RooflineBenchmarkResult>? quantizationRooflineReport = null;
        if (_quantizer != null && optimizationResult.BestSolution != null)
        {
            ValidateQuantizationConfiguration(optimizationResult.BestSolution, _quantizer);
            // Use preprocessed training data as calibration data for consistent quantization
            // This ensures calibration sees the same data distribution as during training
            int calibrationSampleCount = _quantizer.Configuration.NumCalibrationSamples;
            IEnumerable<TInput>? calibrationData = null;
            if (XTrain is TInput[] xTrainArray)
            {
                calibrationData = xTrainArray.Take(Math.Min(calibrationSampleCount, xTrainArray.Length));
            }
            else if (XTrain is IEnumerable<TInput> xTrainEnumerable)
            {
                calibrationData = xTrainEnumerable.Take(calibrationSampleCount);
            }
            else if (XTrain != null)
            {
                // Wrap single item as calibration data if not enumerable
                calibrationData = new[] { XTrain };
            }

            var (quantizedModel, quantizationInfoResult, retentionReportResult, rooflineReportResult) = ApplyQuantizationIfConfigured(
                optimizationResult.BestSolution,
                _quantizer,
                calibrationData);

            if (quantizedModel != null && quantizationInfoResult != null)
            {
                // CRITICAL: Use the quantized model instead of the original
                optimizationResult.BestSolution = quantizedModel;
                quantizationInfo = quantizationInfoResult;
                quantizationRetentionReport = retentionReportResult;
                quantizationRooflineReport = rooflineReportResult;
                var strategy = _quantizer.Configuration.Strategy;
                Console.WriteLine($"Quantization applied: {strategy} strategy, " +
                    $"{quantizationInfo.BitWidth}-bit, compression ratio: {quantizationInfo.CompressionRatio:F2}x");
            }
        }

        // Fit the postprocessing pipeline on the model's training-set
        // predictions BEFORE attaching it to the result. Routed through
        // the shared FitPostprocessingIfNeeded helper so every Build*
        // path applies identical fit/fail logic (review #1368 C6WJG).
        FitPostprocessingIfNeeded(optimizationResult.BestSolution, XTrain, nameof(BuildSupervisedInternalAsync));

        // Loss attribution (ProfilingConfig.EnableLossAttribution / EnableWeightEntropyCalorimeter /
        // EnableBitPlaneSensitivity), measured on the returned model with the held-out TEST split: the validation split
        // drives early stopping and best-model selection, so an NLL on it is optimistically biased. The validation split
        // is the fallback, and the report records which one was used. AttachDiagnostics attaches it to the result.
        if (IsLossAttributionRequested)
        {
            bool hasTestSplit = XTest is Tensor<T> { Length: > 0 } && yTest is not null;
            bool hasValidationSplit = XVal is Tensor<T> { Length: > 0 } && yVal is not null;
            string? lossAttributionSplit = hasTestSplit ? "test" : hasValidationSplit ? "validation" : null;
            MeasureLossAttribution(
                profilerSession,
                optimizationResult.BestSolution,
                hasTestSplit ? XTest : hasValidationSplit ? XVal : default,
                hasTestSplit ? yTest : hasValidationSplit ? yVal : default,
                lossAttributionSplit,
                yTrain);
        }

        // Optimizers record every time step of a non-flat input as selected. For a
        // variable-history forecaster this identity would become a prefix selection
        // on a longer first prediction, discarding the newest observations. Resolve
        // it here while the original training width is still known.
        if (XTrain is Tensor<T> { Rank: 3 } historyWindow && historyWindow.Shape[2] == 1 &&
            optimizationResult.BestSolution is Finance.Base.ForecastingModelBase<T> forecaster &&
            forecaster.GetInputShapeConstraint() is { ExactAxisSizes: [0, 0, 1], MinimumAxisSizes: [_, > 0, _] } &&
            optimizationResult.SelectedFeatureIndices is { Count: > 0 } timeIndices &&
            timeIndices.Count == historyWindow.Shape[1] && timeIndices.SequenceEqual(Enumerable.Range(0, timeIndices.Count)))
        {
            optimizationResult.SelectedFeatureIndices = new List<int>();
        }

        optimizationResult.BestSolution = WrapInMemoryModel(optimizationResult.BestSolution);

        // Return AiModelResult with CV results, agent data, JIT compilation, reasoning config, and training infrastructure
        var options = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
            TextVectorizer = _configuredTextVectorizer,
            EmbeddingModel = _configuredEmbeddingModel,
            PreprocessingInfo = preprocessingInfo,
            PostprocessingPipeline = _postprocessingPipeline,
            KnowledgeDistillationOptions = _knowledgeDistillationOptions,
            AutoMLSummary = autoMLSummary,
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            ChunkingStrategy = _chunkingStrategy,
            ContextCompressor = _contextCompressor,
            DocumentStore = _ragDocumentStore,
            LoRAConfiguration = _loraConfiguration,
            CrossValidationResult = cvResults,
            DeploymentConfiguration = deploymentConfig,
            QuantizationInfo = quantizationInfo,
            InferenceOptimizationConfig = ResolveInferenceOptimizationConfig(),
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            AugmentationConfig = _augmentationConfig,
            SegmentationVisualization = ResolveSegmentationVisualizationConfig(),
            ReasoningConfig = ResolveReasoningConfig(),
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            Tokenizer = _tokenizer,
            GenerationStopTokenIds = _generationStopTokenIds,
            TokenizationConfig = _tokenizationConfig,
            ProgramSynthesisModel = _programSynthesisModel,
            ProgramSynthesisServingClient = _programSynthesisServingClient,
            ProgramSynthesisServingClientOptions = _programSynthesisServingClientOptions,
            CodeSyntaxProvider = _codeSyntaxProvider,
            PromptTemplate = null,
            PromptOptimizer = null,
            FewShotExampleSelector = null,
            PromptAnalyzer = null,
            PromptCompressor = null,
            // Diagnostics Properties
            ProfilingReport = profilerSession?.GetReport(),
            WeightStreamingReport = BuildWeightStreamingReport(),

            // Training Infrastructure Properties
            MemoryConfig = _memoryConfig,
            ExperimentRunId = experimentRunId,
            ExperimentId = experimentId,
            ModelVersion = modelVersion,
            RegisteredModelName = registeredModelName,
            CheckpointPath = checkpointPath,
            DataVersionHash = dataVersionHash,
            // Surface the CONFIGURED training-observability instances on the result so callers
            // can inspect learning curves / manage checkpoints post-build (previously null).
            CheckpointManager = _checkpointManager,
            TrainingMonitor = _trainingMonitor,
            EarlyStopTriggered = earlyStopTriggered,
            StopReason = stopReason,
            MixedPrecisionEngaged = mixedPrecisionEngaged,
            MixedPrecisionStatus = mixedPrecisionStatus,
            Hyperparameters = hyperparameters.Count > 0 ? hyperparameters : null,
            TrainingMetricsHistory = trainingMetricsHistory.Count > 0 ? trainingMetricsHistory : null,

            // Hyperparameter Optimization Properties
            HyperparameterOptimizationResult = hyperparameterOptimizationResult,
            HyperparameterTrialId = bestHyperparameterTrialId
        };

        var finalResult = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(options));
        finalResult.QuantizationRetentionReport = quantizationRetentionReport;
        finalResult.QuantizationRooflineReport = quantizationRooflineReport;

        // Run a configured cross-validator and surface its result. Without this, ConfigureCrossValidation
        // dropped its argument and AiModelResult.CrossValidationResult stayed null — which its own
        // documentation reads as "cross-validation was not performed", so a caller who asked for it was
        // told it had not run.
        RunConfiguredCrossValidation(finalResult, x, y, optimizer, rowData);
        ComputeConfiguredMetrics(finalResult, optimizationResult.TestResult);
        ComputeClusterEvaluation(finalResult, preparedX, preparedY);
        ComputeFinancialEvaluation(finalResult, optimizationResult.TestResult);
        ComputeDriftMonitoring(finalResult, optimizationResult);
        ComputeActiveLearningSelection(finalResult, optimizationResult);
        ComputeQueryStrategySelection(finalResult);
        if (_continualLearningTaskResult is not null)
        {
            finalResult.SetContinualLearning(_continualLearningTaskResult, _continualLearningRetention);
        }
        if (_selfSupervisedLearningPretrainingResult is not null)
        {
            finalResult.SetSelfSupervisedLearningPretrainingResult(_selfSupervisedLearningPretrainingResult);
        }
        ComputeExplanationFaithfulness(finalResult, preparedX, optimizationResult);
        ComputeAdversarialRobustness(finalResult, preparedX, preparedY, optimizationResult);
        ComputeCertifiedRobustness(finalResult, preparedX, preparedY, optimizationResult);
        ComputeModelCompression(finalResult, preparedX, preparedY, optimizationResult);
        ComputeTimeSeriesDecomposition(finalResult, preparedY);
        finalResult.SetConfiguredTools(_configuredTools);

        finalResult.SetUncertaintyQuantificationOptions(_uncertaintyQuantificationOptions);
        TryComputeAndAttachDeepEnsembleModels(finalResult, deepEnsembleTemplate, optimizationInputData, optimizer, _uncertaintyQuantificationOptions);
        TryComputeAndAttachUncertaintyCalibrationArtifacts(finalResult);

        if (federatedLearningMetadata != null)
        {
            finalResult.GetModelMetadata().SetProperty(FederatedLearningMetadata.MetadataKey, federatedLearningMetadata);
        }

        ProcessKnowledgeGraphOptions(finalResult);

        // Build and attach the composable safety pipeline if configured
        AttachSafetyPipeline(finalResult);
        AttachAdversarialRobustness(finalResult);

        return finalResult;
    }
}
