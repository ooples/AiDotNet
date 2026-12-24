using AiDotNet.AutoML.Policies;
using AiDotNet.Configuration;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.Evaluation;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.AutoML;

/// <summary>
/// Base class for AutoML implementations that train and score supervised models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// This base class provides common trial execution logic (create model, train, evaluate, record results)
/// for AutoML strategies that operate on supervised learning datasets.
/// </para>
/// <para>
/// <b>For Beginners:</b> AutoML is an automatic "model picker + tuner".
/// A supervised AutoML run:
/// <list type="number">
/// <item><description>Tries a candidate model configuration (a "trial").</description></item>
/// <item><description>Trains it on your training data.</description></item>
/// <item><description>Scores it on validation data using a metric (like RMSE or Accuracy).</description></item>
/// <item><description>Repeats until it finds a strong model or runs out of budget.</description></item>
/// </list>
/// Concrete strategies (random search, Bayesian optimization, etc.) decide how to pick the next trial.
/// </para>
/// </remarks>
public abstract partial class SupervisedAutoMLModelBase<T, TInput, TOutput> : AutoMLModelBase<T, TInput, TOutput>
{
    private readonly Random _random;

    /// <summary>
    /// Initializes a new supervised AutoML model with sensible default dependencies.
    /// </summary>
    /// <param name="random">Optional RNG; if null, a fresh seed is drawn and recorded.</param>
    protected SupervisedAutoMLModelBase(Random? random = null)
    {
        if (random is not null)
        {
            _random = random;
            return;
        }

        _random = AiDotNet.Helpers.FitSeed.Start(null, out int usedSeed);
        UsedSeed = usedSeed;
    }

    /// <summary>
    /// Gets the RNG used for sampling candidate trials.
    /// </summary>
    protected Random Random => _random;

    /// <summary>
    /// Gets or sets options controlling optional post-search ensembling.
    /// </summary>
    /// <remarks>
    /// This is primarily used by the facade options overload in <c>AiModelBuilder</c>.
    /// </remarks>
    public AutoMLEnsembleOptions EnsembleOptions { get; set; } = new();

    /// <summary>
    /// Gets or sets cross-validation options for trial evaluation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When set, each trial is evaluated using k-fold cross-validation instead of a single
    /// train/validation split. This provides more robust performance estimates but increases
    /// computation time by a factor of k (the number of folds).
    /// </para>
    /// <para>
    /// <see cref="CrossValidationOptions.ValidationType"/> decides how the folds are cut. A time series, meaning a time series
    /// task or a time series model among the candidates, always gets
    /// <see cref="CrossValidationType.TimeSeries"/> folds in place of k-fold ones: every fold trains on the rows before the
    /// ones it is scored on, and rows are never shuffled. <see cref="CrossValidationType.GroupKFold"/> needs the query
    /// groups of the search's row data, and <see cref="CrossValidationType.Nested"/> is not supported.
    /// </para>
    /// <para><b>For Beginners:</b> Cross-validation trains the model k times, each on a different
    /// portion of the data. The final score is the average, giving a more reliable estimate.</para>
    /// </remarks>
    public CrossValidationOptions? CrossValidationOptions { get; set; }

    /// <summary>Set by the builder during a search when it transforms the rows; null when there is nothing to fit.</summary>
    internal UntransformedRows<T, TInput, TOutput>? UntransformedRows { get; set; }

    /// <summary>Set by the builder when the configured task is a time series one.</summary>
    internal bool IsTimeSeriesTask { get; set; }

    /// <summary>
    /// Whether the rows must stay in time order: the task is a time series one, or a candidate is a time series model. All
    /// candidates then share the same folds, or their scores could not be compared.
    /// </summary>
    internal bool IsTimeSeriesSearch
    {
        get
        {
            lock (_lock) return IsTimeSeriesTask || _candidateModels.Any(TrialFolds.IsTimeSeriesModel);
        }
    }

    /// <summary>
    /// Gets or sets the compute budget preset used to choose sensible built-in defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Built-in AutoML defaults (for example, candidate model sets) can vary by budget preset so CI runs remain fast
    /// while thorough runs consider a broader model catalog.
    /// </para>
    /// <para><b>For Beginners:</b> A budget preset is like choosing how much time/effort AutoML should spend searching:
    /// CI is very fast, Standard is balanced, and Thorough tries more options.</para>
    /// </remarks>
    public AutoMLBudgetPreset BudgetPreset { get; set; } = AutoMLBudgetPreset.Standard;

    /// <summary>
    /// Runs a single trial (create, train, evaluate, record history).
    /// </summary>
    /// <remarks>
    /// <para>
    /// If <see cref="CrossValidationOptions"/> is set, the trial is evaluated using k-fold
    /// cross-validation for more robust performance estimates. Otherwise, a single train/validation
    /// split is used.
    /// </para>
    /// </remarks>
    protected async Task<double> ExecuteTrialAsync(
        Type modelType,
        Dictionary<string, object> trialParameters,
        TInput trainInputs,
        TOutput trainTargets,
        TInput validationInputs,
        TOutput validationTargets,
        CancellationToken cancellationToken)
    {
        var (score, _) = await ExecuteTrialCoreAsync(
            modelType,
            trialParameters,
            trainInputs,
            trainTargets,
            validationInputs,
            validationTargets,
            cancellationToken).ConfigureAwait(false);
        return score;
    }

    /// <summary>
    /// Runs a single trial and returns its score together with the model the trial trained
    /// (<c>null</c> when the trial failed), so callers can keep the exact model that produced a score.
    /// </summary>
    private protected async Task<(double Score, IFullModel<T, TInput, TOutput>? Model)> ExecuteTrialCoreAsync(
        Type modelType,
        Dictionary<string, object> trialParameters,
        TInput trainInputs,
        TOutput trainTargets,
        TInput validationInputs,
        TOutput validationTargets,
        CancellationToken cancellationToken,
        (int[] Rows, int Of)? selectedRows = null)
    {
        var trialStart = DateTime.UtcNow;

        try
        {
            cancellationToken.ThrowIfCancellationRequested();

            double score;
            IFullModel<T, TInput, TOutput> model;

            // Use cross-validation if enabled
            if (CrossValidationOptions != null)
            {
                (model, score) = await ExecuteTrialWithCrossValidationAsync(
                    modelType,
                    trialParameters,
                    trainInputs,
                    trainTargets,
                    selectedRows,
                    SelectedRowData(selectedRows),
                    cancellationToken).ConfigureAwait(false);
            }
            else
            {
                // Standard single train/validation split
                model = await CreateModelWithHookAsync(modelType, trialParameters).ConfigureAwait(false);

                cancellationToken.ThrowIfCancellationRequested();
                // Chunked AutoML trial Train (#1296): full trainInputs/Targets
                // went straight to model.Train, ignoring any sane batch size for
                // NN models. NeuralBatchHelper dispatches to mini-batched Train
                // calls for NeuralNetworkBase<T>, falls through unchanged for
                // closed-form / tree / linear / ensemble models.
                TrainCandidate(model, trainInputs, trainTargets, SelectedRowData(selectedRows));

                cancellationToken.ThrowIfCancellationRequested();
                score = await EvaluateModelAsync(model, validationInputs, validationTargets).ConfigureAwait(false);
            }

            var duration = DateTime.UtcNow - trialStart;
            var previousBest = BestScore;

            await ReportTrialResultAsync(trialParameters, score, duration).ConfigureAwait(false);

            bool improved = _maximize ? score > previousBest : score < previousBest;
            if (improved)
            {
                BestModel = model;
            }

            return (score, model);
        }
        catch (OperationCanceledException)
        {
            Status = AutoMLStatus.Cancelled;
            throw;
        }
        catch (AiDotNetException ex)
        {
            var duration = DateTime.UtcNow - trialStart;
            await ReportTrialFailureAsync(trialParameters, ex, duration).ConfigureAwait(false);
            return (_maximize ? double.NegativeInfinity : double.PositiveInfinity, null);
        }
        catch (ArgumentException ex)
        {
            var duration = DateTime.UtcNow - trialStart;
            await ReportTrialFailureAsync(trialParameters, ex, duration).ConfigureAwait(false);
            return (_maximize ? double.NegativeInfinity : double.PositiveInfinity, null);
        }
        catch (InvalidOperationException ex)
        {
            var duration = DateTime.UtcNow - trialStart;
            await ReportTrialFailureAsync(trialParameters, ex, duration).ConfigureAwait(false);
            return (_maximize ? double.NegativeInfinity : double.PositiveInfinity, null);
        }
        catch (NotSupportedException ex)
        {
            var duration = DateTime.UtcNow - trialStart;
            await ReportTrialFailureAsync(trialParameters, ex, duration).ConfigureAwait(false);
            return (_maximize ? double.NegativeInfinity : double.PositiveInfinity, null);
        }
        catch (ArithmeticException ex)
        {
            var duration = DateTime.UtcNow - trialStart;
            await ReportTrialFailureAsync(trialParameters, ex, duration).ConfigureAwait(false);
            return (_maximize ? double.NegativeInfinity : double.PositiveInfinity, null);
        }
    }

    /// <summary>
    /// Executes a trial using k-fold cross-validation for more robust evaluation.
    /// </summary>
    /// <returns>A tuple containing the trained model and the average cross-validation score.</returns>
    /// <remarks>
    /// <para>
    /// This method creates k folds of the training data, trains the model on k-1 folds,
    /// and evaluates on the remaining fold. The final score is the average across all folds.
    /// </para>
    /// <para>
    /// After cross-validation, the model is retrained on the full training set so it can
    /// be used for final predictions.
    /// </para>
    /// </remarks>
    private async Task<(IFullModel<T, TInput, TOutput> Model, double Score)> ExecuteTrialWithCrossValidationAsync(
        Type modelType,
        Dictionary<string, object> trialParameters,
        TInput trainInputs,
        TOutput trainTargets,
        (int[] Rows, int Of)? selectedRows,
        TrainingRowData<T, TInput, TOutput>? trainRowData,
        CancellationToken cancellationToken)
    {
        var cvOptions = CrossValidationOptions
            ?? throw new InvalidOperationException("CrossValidationOptions is null where it is required.");
        bool timeSeries = IsTimeSeriesSearch;
        var untransformed = UntransformedRows;
        var allRowData = untransformed is null ? trainRowData : untransformed.RowData;
        TrialFolds.Check(cvOptions, timeSeries, _optimizationMetric, allRowData?.QueryGroups is not null);

        // With transforms to fit, the folds are cut from the untransformed rows.
        var allInputs = untransformed is null ? trainInputs : untransformed.Features;
        var allTargets = untransformed is null ? trainTargets : untransformed.Targets;
        int[] rows = untransformed is null
            ? Enumerable.Range(0, GetRowCount(trainInputs)).ToArray()
            : untransformed.RowsFor(selectedRows, GetRowCount(untransformed.Features));

        Vector<T>? labels = null;
        object? LabelOf(int row)
        {
            labels ??= ConversionsHelper.ConvertToVector<T, TOutput>(allTargets);
            if (labels.Length != GetRowCount(allInputs))
            {
                throw new NotSupportedException("StratifiedKFold needs one class label per row as the target.");
            }

            return labels[row];
        }

        var rng = cvOptions.Seed.HasValue ? RandomHelper.CreateSeededRandom(cvOptions.Seed.Value) : Random;
        var folds = TrialFolds.Create(cvOptions, rows, timeSeries, rng, LabelOf, allRowData?.QueryGroups);
        var foldScores = new List<double>();

        foreach (var (trainIndices, valIndices) in folds)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var (foldTrainInputs, foldTrainTargets) = CreateSubset(allInputs, allTargets, trainIndices);
            var (foldValInputs, foldValTargets) = CreateSubset(allInputs, allTargets, valIndices);
            var foldRowData = TrainingRows.Select(allRowData, trainIndices);
            if (untransformed is not null)
            {
                var prepared = untransformed.Prepare(foldTrainInputs, foldTrainTargets);
                (foldTrainInputs, foldTrainTargets) = (prepared.TrainingFeatures, prepared.TrainingTargets);
                foldValInputs = prepared.Features(foldValInputs);
                foldRowData = prepared.RowData(foldRowData);
                if (prepared.ScalesTargets)
                {
                    var scaled = prepared.Targets(foldValTargets);
                    ScoreInOriginalUnits(scaled, foldValTargets, prepared);
                    foldValTargets = scaled;
                }
            }

            // Create and train model for this fold
            var foldModel = await CreateModelWithHookAsync(modelType, trialParameters).ConfigureAwait(false);
            // Chunked AutoML CV fold Train (#1296): see comment at line ~134.
            TrainCandidate(foldModel, foldTrainInputs, foldTrainTargets, foldRowData);

            // Evaluate on validation fold
            var foldScore = await EvaluateModelAsync(foldModel, foldValInputs, foldValTargets).ConfigureAwait(false);
            foldScores.Add(foldScore);
        }

        // Calculate average score across folds
        double avgScore = foldScores.Average();

        // Retrain final model on full training data
        var finalModel = await CreateModelWithHookAsync(modelType, trialParameters).ConfigureAwait(false);
        // Chunked AutoML final retrain (#1296): see comment at line ~134.
        TrainCandidate(finalModel, trainInputs, trainTargets, trainRowData);

        return (finalModel, avgScore);
    }

    /// <summary>
    /// Gets the row count from the input data.
    /// </summary>
    private static int GetRowCount(TInput inputs)
    {
        return inputs switch
        {
            Matrix<T> matrix => matrix.Rows,
            Tensor<T> tensor => tensor.Shape[0],
            double[][] jagged => jagged.Length,
            float[][] floatJagged => floatJagged.Length,
            _ => throw new NotSupportedException($"Cannot determine row count for input type {typeof(TInput).Name}")
        };
    }

    /// <summary>
    /// Creates a subset of the input/output data based on the given row indices.
    /// </summary>
    private static (TInput Inputs, TOutput Targets) CreateSubset(TInput inputs, TOutput targets, int[] indices)
    {
        TInput subInputs;
        TOutput subTargets;

        // Handle inputs
        if (inputs is Matrix<T> inputMatrix)
        {
            var rows = new List<Vector<T>>();
            foreach (int idx in indices)
            {
                rows.Add(inputMatrix.GetRow(idx));
            }
            subInputs = (TInput)(object)Matrix<T>.FromRowVectors(rows);
        }
        else if (inputs is Tensor<T> inputTensor)
        {
            // For tensors, extract along the first dimension
            var slices = new List<Tensor<T>>();
            foreach (int idx in indices)
            {
                slices.Add(inputTensor.GetSlice(idx));
            }
            subInputs = (TInput)(object)Tensor<T>.Stack(slices.ToArray());
        }
        else
        {
            throw new NotSupportedException($"CreateSubset not supported for input type {typeof(TInput).Name}");
        }

        // Handle targets
        if (targets is Vector<T> targetVector)
        {
            var gatherIndices = Tensor<int>.FromVector(Vector<int>.FromArray(indices));
            subTargets = (TOutput)(object)AiDotNetEngine.Current.TensorGather(targetVector.AsTensor(), gatherIndices, 0).ToVector();
        }
        else if (targets is Matrix<T> targetMatrix)
        {
            var rows = new List<Vector<T>>();
            foreach (int idx in indices)
            {
                rows.Add(targetMatrix.GetRow(idx));
            }
            subTargets = (TOutput)(object)Matrix<T>.FromRowVectors(rows);
        }
        else if (targets is Tensor<T> targetTensor)
        {
            var slices = new List<Tensor<T>>();
            foreach (int idx in indices)
            {
                slices.Add(targetTensor.GetSlice(idx));
            }
            subTargets = (TOutput)(object)Tensor<T>.Stack(slices.ToArray());
        }
        else
        {
            throw new NotSupportedException($"CreateSubset not supported for target type {typeof(TOutput).Name}");
        }

        return (subInputs, subTargets);
    }

    /// <summary>
    /// Attempts to build and select an ensemble as the final model based on <see cref="EnsembleOptions"/>.
    /// </summary>
    protected async Task TrySelectEnsembleAsBestAsync(
        TInput trainInputs,
        TOutput trainTargets,
        TInput validationInputs,
        TOutput validationTargets,
        DateTime deadlineUtc,
        CancellationToken cancellationToken)
    {
        try
        {
            if (!EnsembleOptions.Enabled || EnsembleOptions.MaxModelCount < 2)
            {
                return;
            }

            if (DateTime.UtcNow >= deadlineUtc)
            {
                return;
            }

            if (typeof(TInput) != typeof(Matrix<T>) || typeof(TOutput) != typeof(Vector<T>))
            {
                return;
            }

            List<TrialResult> candidates;
            lock (_lock)
            {
                candidates = _trialHistory
                    .Where(t => t.Success && t.Parameters.ContainsKey(ModelTypeKey))
                    .Select(t => t.Clone())
                    .ToList();
            }

            // Multi-fidelity trials may include reduced-budget runs. Ensemble should only consider full-fidelity trials.
            candidates = candidates
                .Where(t =>
                {
                    if (!t.Parameters.TryGetValue("FidelityFraction", out var ff))
                    {
                        return true;
                    }

                    return ff is double fraction && fraction >= 1.0 - 1e-12;
                })
                .ToList();

            if (candidates.Count < 2)
            {
                return;
            }

            var topTrials = candidates
                .OrderByDescending(t => _maximize ? t.Score : -t.Score)
                .Take(Math.Min(EnsembleOptions.MaxModelCount, candidates.Count))
                .ToList();

            var members = new List<IFullModel<T, Matrix<T>, Vector<T>>>();
            var memberPredictions = new List<Vector<T>>();

            foreach (var trial in topTrials)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (DateTime.UtcNow >= deadlineUtc)
                {
                    break;
                }

                if (!trial.Parameters.TryGetValue(ModelTypeKey, out var modelTypeObj) || modelTypeObj is not Type modelType)
                {
                    continue;
                }

                IFullModel<T, TInput, TOutput> model;
                try
                {
                    model = await CreateModelWithHookAsync(modelType, trial.Parameters).ConfigureAwait(false);
                }
                catch (Exception ex) when (IsSkippableEnsemblingException(ex))
                {
                    continue;
                }

                // Chunked AutoML ensembling Train (#1296): see comment at line ~134.
                TrainCandidate(model, trainInputs, trainTargets, _rowData);

                Vector<T> validationPrediction;
                try
                {
                    if (NeuralBatchHelper.PredictMaybeBatched(model, validationInputs) is not Vector<T> prediction)
                    {
                        continue;
                    }

                    validationPrediction = prediction;
                }
                catch (Exception ex) when (IsSkippableEnsemblingException(ex))
                {
                    continue;
                }

                members.Add((IFullModel<T, Matrix<T>, Vector<T>>)(object)model);
                memberPredictions.Add(validationPrediction);
            }

            if (members.Count < 2)
            {
                return;
            }

            if (trainTargets is not Vector<T> targetVector)
            {
                return;
            }

            var predictionType = AreScaled(trainTargets) ? PredictionType.Regression : PredictionTypeInference.Infer(targetVector);
            var weights = SelectEnsembleWeights(members, memberPredictions, predictionType, validationInputs, validationTargets, deadlineUtc, cancellationToken);
            var ensemble = new AutoMLEnsembleModel<T>(members, predictionType, weights);

            double ensembleScore;
            try
            {
                ensembleScore = await EvaluateModelAsync((IFullModel<T, TInput, TOutput>)(object)ensemble, validationInputs, validationTargets).ConfigureAwait(false);
            }
            catch (Exception ex) when (IsSkippableEnsemblingException(ex))
            {
                return;
            }

            bool useEnsemble = EnsembleOptions.FinalSelectionPolicy switch
            {
                AutoMLFinalModelSelectionPolicy.AlwaysUseEnsemble => true,
                AutoMLFinalModelSelectionPolicy.UseEnsembleIfBetter => _maximize ? ensembleScore > BestScore : ensembleScore < BestScore,
                _ => false
            };

            if (useEnsemble)
            {
                if (ensemble is IFullModel<T, TInput, TOutput> typedEnsemble)
                {
                    BestModel = typedEnsemble;
                    BestScore = ensembleScore;
                }
            }
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (IsSkippableEnsemblingException(ex))
        {
            // Ensembling is best-effort; if it fails, keep the best single model.
        }
    }

    private static bool IsSkippableEnsemblingException(Exception ex)
        => ex is InvalidOperationException or ArgumentException or NotSupportedException or ArithmeticException;

    /// <summary>
    /// Number of slots in the ensemble bag, as auto-sklearn's default <c>ensemble_size = 50</c>.
    /// </summary>
    private const int EnsembleSelectionBagSize = 50;

    /// <summary>
    /// Ensemble selection (Caruana et al., 2004, "Ensemble Selection from Libraries of Models"), as used by
    /// auto-sklearn: greedy forward selection with replacement on the validation predictions. The bag is
    /// initialized with every selected member once (the paper's sorted-ensemble initialization, so every
    /// member keeps a positive weight); each further step adds, with replacement, the member whose addition
    /// gives the best validation metric. A member's weight is its share of the bag.
    /// </summary>
    private double[] SelectEnsembleWeights(
        List<IFullModel<T, Matrix<T>, Vector<T>>> members,
        List<Vector<T>> validationPredictions,
        PredictionType predictionType,
        TInput validationInputs,
        TOutput validationTargets,
        DateTime deadlineUtc,
        CancellationToken cancellationToken)
    {
        int memberCount = members.Count;
        var counts = new double[memberCount];
        for (int i = 0; i < memberCount; i++)
        {
            counts[i] = 1.0;
        }

        int bagSize = Math.Max(EnsembleSelectionBagSize, memberCount);
        for (int added = memberCount; added < bagSize; added++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (DateTime.UtcNow >= deadlineUtc)
            {
                break;
            }

            int bestIndex = -1;
            double bestReward = double.NegativeInfinity;
            for (int candidate = 0; candidate < memberCount; candidate++)
            {
                counts[candidate] += 1.0;
                double score = ScoreWeightedEnsemble(members, validationPredictions, predictionType, counts, validationInputs, validationTargets);
                counts[candidate] -= 1.0;

                double reward = _maximize ? score : -score;
                if (!double.IsNaN(reward) && reward > bestReward)
                {
                    bestReward = reward;
                    bestIndex = candidate;
                }
            }

            if (bestIndex < 0)
            {
                break;
            }

            counts[bestIndex] += 1.0;
        }

        double total = counts.Sum();
        for (int i = 0; i < memberCount; i++)
        {
            counts[i] /= total;
        }

        return counts;
    }

    private double ScoreWeightedEnsemble(
        List<IFullModel<T, Matrix<T>, Vector<T>>> members,
        List<Vector<T>> validationPredictions,
        PredictionType predictionType,
        double[] counts,
        TInput validationInputs,
        TOutput validationTargets)
    {
        var candidate = new AutoMLEnsembleModel<T>(members, predictionType, counts);
        var combined = candidate.CombinePredictions(validationPredictions);
        return EvaluatePredictions(
            (IFullModel<T, TInput, TOutput>)(object)candidate,
            validationInputs,
            validationTargets,
            (TOutput)(object)combined);
    }

    /// <summary>
    /// Picks a model type uniformly from the configured candidate list.
    /// </summary>
    protected Type? PickCandidateModelType()
    {
        lock (_lock)
        {
            if (_candidateModels.Count == 0)
            {
                return null;
            }

            return _candidateModels[_random.Next(_candidateModels.Count)];
        }
    }

    /// <summary>Throws when the configured cross-validation cannot be used, before any trial runs.</summary>
    /// <param name="targets">The training targets.</param>
    /// <param name="grouped">Whether the row data has query groups.</param>
    internal void CheckCrossValidation(TOutput targets, bool grouped)
    {
        if (CrossValidationOptions is null) return;
        EnsureDefaultOptimizationMetric(targets);
        TrialFolds.Check(CrossValidationOptions, IsTimeSeriesSearch, _optimizationMetric, grouped);
    }

    private protected AutoMLTaskFamily TaskFamilyOf(TOutput targets)
        => AreScaled(targets) ? AutoMLTaskFamily.Regression : AutoMLTaskFamilyInference.InferFromTargets<T, TOutput>(targets);

    /// <summary>
    /// Applies an industry-default metric if the user didn't explicitly choose one.
    /// </summary>
    protected void EnsureDefaultOptimizationMetric(TOutput targets)
    {
        if (_optimizationMetricExplicitlySet)
        {
            return;
        }

        var taskFamily = TaskFamilyOf(targets);
        var (metric, maximize) = AutoMLDefaultMetricPolicy.GetDefault(taskFamily);
        SetOptimizationMetric(metric, maximize);

        _optimizationMetricExplicitlySet = false;
    }
}
