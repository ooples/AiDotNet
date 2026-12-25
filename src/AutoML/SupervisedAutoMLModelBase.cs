using AiDotNet.AutoML.Policies;
using AiDotNet.Configuration;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.Evaluation;
using AiDotNet.Exceptions;
using AiDotNet.Helpers;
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
    [AiDotNet.Attributes.Scratch]
    private DateTime? _searchDeadline;
    [AiDotNet.Attributes.Scratch]
    private int _trialsStoppedByLimit;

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
    /// <para><b>For Beginners:</b> Cross-validation trains the model k times, each on a different
    /// portion of the data. The final score is the average, giving a more reliable estimate.</para>
    /// </remarks>
    public CrossValidationOptions? CrossValidationOptions { get; set; }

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
        CancellationToken cancellationToken)
    {
        var trialStart = DateTime.UtcNow;
        var outer = BuildCancellation.Token;
        using var limit = LimitTo(_searchDeadline, cancellationToken, outer);
        // Training takes no token, so the training loops look at this one.
        using var training = BuildCancellation.Enter(limit.Token);

        try
        {
            limit.Token.ThrowIfCancellationRequested();

            double score;
            IFullModel<T, TInput, TOutput> model;

            // Use cross-validation if enabled
            if (CrossValidationOptions != null)
            {
                (model, score) = await ExecuteTrialWithCrossValidationAsync(
                    modelType,
                    trialParameters,
                    trainInputs,
                    trainTargets).ConfigureAwait(false);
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
                NeuralBatchHelper.TrainMaybeBatched(model, trainInputs, trainTargets);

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
        catch (Exception ex) when (IsCancellation(ex))
        {
            if (!limit.IsCancellationRequested || cancellationToken.IsCancellationRequested || outer.IsCancellationRequested)
            {
                Status = AutoMLStatus.Cancelled;
                if (ex is OperationCanceledException) throw;
                throw new OperationCanceledException("The AutoML search was cancelled.", ex, cancellationToken);
            }

            // The model saw only part of its training, so it gets no score.
            Interlocked.Increment(ref _trialsStoppedByLimit);
            return await FailAsync(new TimeoutException("The trial was stopped at the time limit of the search.", ex)).ConfigureAwait(false);
        }
        catch (Exception ex) when (IsTrialFailure(ex))
        {
            return await FailAsync(ex).ConfigureAwait(false);
        }

        async Task<(double Score, IFullModel<T, TInput, TOutput>? Model)> FailAsync(Exception error)
        {
            await ReportTrialFailureAsync(trialParameters, error, DateTime.UtcNow - trialStart).ConfigureAwait(false);
            return (_maximize ? double.NegativeInfinity : double.PositiveInfinity, null);
        }
    }

    /// <summary>
    /// Starts the clock of a search. Until the returned moment its trials may train; one that is still training then is
    /// stopped and recorded as failed.
    /// </summary>
    private protected DateTime BeginSearch(TimeSpan timeLimit)
    {
        var now = DateTime.UtcNow;
        var deadline = timeLimit < DateTime.MaxValue - now ? now.Add(timeLimit) : DateTime.MaxValue;
        _searchDeadline = deadline;
        _trialsStoppedByLimit = 0;
        return deadline;
    }

    /// <summary>The error of a search that ends without a single finished trial, with the reasons.</summary>
    private protected InvalidOperationException NoFinishedTrial()
    {
        var history = GetTrialHistory();
        int failed = history.Count(t => !t.Success);
        int stopped = Volatile.Read(ref _trialsStoppedByLimit);
        var reasons = history
            .Where(t => !t.Success && !string.IsNullOrWhiteSpace(t.ErrorMessage))
            .Select(t => t.ErrorMessage)
            .Distinct(StringComparer.Ordinal)
            .Take(3)
            .ToArray();

        string message = "AutoML failed to find a valid model configuration within the given budget. " +
            $"Trials: {history.Count} (success: {history.Count - failed}, failed: {failed}, of which {stopped} stopped at the time limit of {TimeLimit}).";
        if (stopped > 0) message += " Raise the time limit, or choose candidate models that train faster on this many rows.";
        if (reasons.Length > 0) message += $" Sample errors: {string.Join(" | ", reasons)}";
        return new InvalidOperationException(message);
    }

    /// <summary>A source that is cancelled with either token, and at the deadline when there is one.</summary>
    private static CancellationTokenSource LimitTo(DateTime? deadlineUtc, CancellationToken caller, CancellationToken outer)
    {
        var limit = CancellationTokenSource.CreateLinkedTokenSource(caller, outer);
        if (deadlineUtc is DateTime deadline)
        {
            var remaining = deadline - DateTime.UtcNow;
            if (remaining <= TimeSpan.Zero)
                limit.Cancel();
            else if (remaining.TotalMilliseconds < int.MaxValue) // The longest a timer can wait: 24 days.
                limit.CancelAfter(remaining);
        }

        return limit;
    }

    /// <summary>Whether the error reports a cancellation and nothing else, also out of a parallel loop.</summary>
    private static bool IsCancellation(Exception error)
        => error is OperationCanceledException
            || error is AggregateException several && several.Flatten().InnerExceptions is { Count: > 0 } all
                && all.All(inner => inner is OperationCanceledException);

    /// <summary>Whether the error means that this candidate does not work, so that the search goes on with the next one.</summary>
    private static bool IsTrialFailure(Exception error)
        => error is AiDotNetException or ArgumentException or InvalidOperationException or NotSupportedException
                or ArithmeticException or OutOfMemoryException
            || error is AggregateException several && several.Flatten().InnerExceptions is { Count: > 0 } all
                && all.All(inner => inner is OperationCanceledException || IsTrialFailure(inner));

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
        TOutput trainTargets)
    {
        var cvOptions = CrossValidationOptions;
        int numFolds = (cvOptions ?? throw new InvalidOperationException("cvOptions is null where it is required.")).NumberOfFolds;

        // Get row count based on input type
        int totalRows = GetRowCount(trainInputs);

        if (numFolds > totalRows)
        {
            throw new ArgumentException(
                $"Number of folds ({numFolds}) cannot exceed the number of training samples ({totalRows}).",
                nameof(CrossValidationOptions));
        }

        var foldScores = new List<double>();

        // Create fold indices
        var allIndices = Enumerable.Range(0, totalRows).ToArray();

        if (cvOptions.ShuffleData)
        {
            var rng = cvOptions.Seed.HasValue ? RandomHelper.CreateSeededRandom(cvOptions.Seed.Value) : Random;
            for (int i = allIndices.Length - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (allIndices[i], allIndices[j]) = (allIndices[j], allIndices[i]);
            }
        }

        // Calculate fold sizes
        int baseFoldSize = totalRows / numFolds;
        int remainder = totalRows % numFolds;

        int startIdx = 0;
        var folds = new List<int[]>();
        for (int fold = 0; fold < numFolds; fold++)
        {
            int foldSize = baseFoldSize + (fold < remainder ? 1 : 0);
            folds.Add(allIndices.Skip(startIdx).Take(foldSize).ToArray());
            startIdx += foldSize;
        }

        // Execute cross-validation
        for (int foldIdx = 0; foldIdx < numFolds; foldIdx++)
        {
            BuildCancellation.ThrowIfRequested();

            // Get validation indices for this fold
            var valIndices = folds[foldIdx];

            // Get training indices (all other folds)
            var trainIndices = folds
                .Where((_, idx) => idx != foldIdx)
                .SelectMany(f => f)
                .ToArray();

            // Create subset data for this fold
            var (foldTrainInputs, foldTrainTargets) = CreateSubset(trainInputs, trainTargets, trainIndices);
            var (foldValInputs, foldValTargets) = CreateSubset(trainInputs, trainTargets, valIndices);

            // Create and train model for this fold
            var foldModel = await CreateModelWithHookAsync(modelType, trialParameters).ConfigureAwait(false);
            // Chunked AutoML CV fold Train (#1296): see comment at line ~134.
            NeuralBatchHelper.TrainMaybeBatched(foldModel, foldTrainInputs, foldTrainTargets);

            // Evaluate on validation fold
            var foldScore = await EvaluateModelAsync(foldModel, foldValInputs, foldValTargets).ConfigureAwait(false);
            foldScores.Add(foldScore);
        }

        // Calculate average score across folds
        double avgScore = foldScores.Average();
        BuildCancellation.ThrowIfRequested();

        // Retrain final model on full training data
        var finalModel = await CreateModelWithHookAsync(modelType, trialParameters).ConfigureAwait(false);
        // Chunked AutoML final retrain (#1296): see comment at line ~134.
        NeuralBatchHelper.TrainMaybeBatched(finalModel, trainInputs, trainTargets);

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
        var outer = BuildCancellation.Token;
        using var limit = LimitTo(deadlineUtc, cancellationToken, outer);
        using var training = BuildCancellation.Enter(limit.Token);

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
                NeuralBatchHelper.TrainMaybeBatched(model, trainInputs, trainTargets);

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

            var predictionType = PredictionTypeInference.Infer(targetVector);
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
        catch (Exception ex) when (IsCancellation(ex))
        {
            if (!limit.IsCancellationRequested || cancellationToken.IsCancellationRequested || outer.IsCancellationRequested)
            {
                if (ex is OperationCanceledException) throw;
                throw new OperationCanceledException("The AutoML search was cancelled.", ex, cancellationToken);
            }

            // Out of time: the best single model stands.
        }
        catch (Exception ex) when (IsSkippableEnsemblingException(ex))
        {
            // Ensembling is best-effort; if it fails, keep the best single model.
        }
    }

    private static bool IsSkippableEnsemblingException(Exception ex)
        => IsTrialFailure(ex);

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

    /// <summary>
    /// Applies an industry-default metric if the user didn't explicitly choose one.
    /// </summary>
    protected void EnsureDefaultOptimizationMetric(TOutput targets)
    {
        if (_optimizationMetricExplicitlySet)
        {
            return;
        }

        var taskFamily = AutoMLTaskFamilyInference.InferFromTargets<T, TOutput>(targets);
        var (metric, maximize) = AutoMLDefaultMetricPolicy.GetDefault(taskFamily);
        SetOptimizationMetric(metric, maximize);

        _optimizationMetricExplicitlySet = false;
    }
}
