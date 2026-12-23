using AiDotNet.Models.Inputs;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
namespace AiDotNet.CrossValidators;


/// <summary>
/// Provides a base implementation for cross-validation strategies in machine learning models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <typeparam name="TInput">The type of input data (e.g., Matrix&lt;T&gt; for tabular data, Tensor&lt;T&gt; for images).</typeparam>
/// <typeparam name="TOutput">The type of output data (e.g., Vector&lt;T&gt; for predictions, custom types for other formats).</typeparam>
/// <remarks>
/// <para>
/// This abstract class serves as a foundation for implementing various cross-validation strategies.
/// It encapsulates common functionality such as numeric operations, random number generation,
/// and the core cross-validation process. Specific cross-validation types can be implemented
/// by deriving from this class and providing their own fold creation logic.
/// </para>
/// <para>
/// <b>For Beginners:</b> Cross-validation is a technique used to assess how well a machine learning
/// model will perform on new, unseen data. This base class provides the common structure and
/// functionality that all cross-validation methods share. Think of it as a blueprint for
/// creating different types of cross-validation strategies.
/// </para>
/// <para>
/// Key features:
/// - Manages numeric operations and random number generation.
/// - Provides a common method for performing cross-validation once folds are created.
/// - Allows for easy implementation of various cross-validation strategies by extending this class.
/// - Supports generic input and output types for flexibility with different data formats.
/// </para>
/// </remarks>
public abstract class CrossValidatorBase<T, TInput, TOutput> : IRecordsUsedSeed, ICrossValidator<T, TInput, TOutput>
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>
    /// Provides operations for numeric calculations specific to type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Random number generator for operations that require randomness.
    /// </summary>
    protected readonly Random Random;

    /// <summary>
    /// Holds configuration options for cross-validation.
    /// </summary>
    protected readonly CrossValidationOptions Options;

    /// <summary>
    /// Initializes a new instance of the CrossValidationBase class.
    /// </summary>
    /// <param name="seed">Optional seed for the random number generator to ensure reproducibility.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the necessary components for cross-validation:
    /// - It initializes the numeric operations for type T.
    /// - It creates a random number generator, optionally with a specified seed for reproducibility.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is like setting up the tools we need before we start the actual
    /// cross-validation process. The seed parameter allows us to get the same "random" results
    /// each time we run the code, which is useful for testing and reproducibility.
    /// </para>
    /// </remarks>
    protected CrossValidatorBase(CrossValidationOptions options)
    {
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options;
        Random = AiDotNet.Helpers.FitSeed.Start(options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
    }

    /// <summary>
    /// Performs cross-validation on the given model using the provided data, options, and optimizer.
    /// </summary>
    /// <param name="model">The machine learning model to validate.</param>
    /// <param name="X">The input data containing the features.</param>
    /// <param name="y">The output data containing the targets.</param>
    /// <param name="optimizer">The optimizer to use for training the model on each fold.</param>
    /// <param name="rowData">
    /// Sample weights and other per-row training data, or null. Each fold trains on the entries of its own rows; the
    /// fold scores are not weighted.
    /// </param>
    /// <returns>A CrossValidationResult containing the results of the validation process.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to define how folds are created
    /// for a specific cross-validation strategy. The actual cross-validation process is then
    /// performed using these folds and the provided optimizer.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method is like a placeholder that says "each specific type of
    /// cross-validation needs to decide how to split the data into folds". The actual splitting
    /// logic will be implemented in the classes that inherit from this base class. The optimizer
    /// parameter ensures that the same training procedure is used consistently across all folds.
    /// </para>
    /// </remarks>
    public abstract CrossValidationResult<T, TInput, TOutput> Validate(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y,
        IOptimizer<T, TInput, TOutput> optimizer, TrainingRowData<T, TInput, TOutput>? rowData = null);

    private int? _runningFold;

    /// <summary>The fold that is running, or that failed the last run, counted from 1; null outside the folds.</summary>
    internal virtual string? RunningFold => _runningFold is { } fold ? $"fold {fold}" : null;

    // Trains and scores the folds instead of this class; null for rows.
    private Func<IReadOnlyList<(int[] Training, int[] Validation)>, CrossValidationResult<T, TInput, TOutput>>? _trainFolds;

    /// <summary>
    /// Cross-validates items that cannot be cut out as rows, such as the nodes of a graph: the validator chooses the items
    /// of every fold from <paramref name="X"/> and <paramref name="y"/>, and the caller trains and scores the folds.
    /// </summary>
    internal static CrossValidationResult<T, TInput, TOutput> ValidateWithFolds(
        ICrossValidator<T, TInput, TOutput> validator, IFullModel<T, TInput, TOutput> model, TInput X, TOutput y,
        IOptimizer<T, TInput, TOutput> optimizer,
        Func<IReadOnlyList<(int[] Training, int[] Validation)>, CrossValidationResult<T, TInput, TOutput>> trainFolds)
    {
        if (validator is not CrossValidatorBase<T, TInput, TOutput> known || validator is NestedCrossValidator<T, TInput, TOutput>)
        {
            throw new NotSupportedException(
                $"{validator.GetType().Name} trains its folds on rows of its own, which the nodes of a graph are not. Use a validator "
                + $"that derives from {nameof(CrossValidatorBase<T, TInput, TOutput>)} and calls {nameof(PerformCrossValidation)}.");
        }

        bool asked = false;
        known._trainFolds = folds =>
        {
            asked = true;
            return trainFolds(folds);
        };
        try
        {
            var result = known.Validate(model, X, y, optimizer);
            return asked
                ? result
                : throw new NotSupportedException(
                    $"{validator.GetType().Name} cannot cross-validate a graph, because it does not call {nameof(PerformCrossValidation)}.");
        }
        finally
        {
            known._trainFolds = null;
        }
    }

    private protected Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>>? FoldPreparation => _prepareFold;

    /// <summary>The random generators the splits of this validator are drawn from.</summary>
    internal virtual IEnumerable<Random> SplitGenerators => new[] { Random };

    /// <summary>
    /// The position in the random numbers that the next splits are drawn from. A continued search puts it back, because a
    /// trial it takes from its folder draws none.
    /// </summary>
    internal byte[] SaveSplitState()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        foreach (var random in SplitGenerators) AiDotNet.Models.ModelStateRegistry<T>.SaveRandom(writer, random);
        writer.Flush();
        return stream.ToArray();
    }

    internal void RestoreSplitState(byte[] state)
    {
        using var reader = new BinaryReader(new MemoryStream(state));
        foreach (var random in SplitGenerators)
        {
            AiDotNet.Models.ModelStateRegistry<T>.LoadRandomInto(reader, random, "cross-validation splits");
        }
    }

    private protected PreparedFold<T, TInput, TOutput> PrepareFold(TInput trainingFeatures, TOutput trainingTargets)
    {
        _foldsPrepared = true;
        return _prepareFold is null
            ? new PreparedFold<T, TInput, TOutput>(trainingFeatures, trainingTargets)
            : _prepareFold(trainingFeatures, trainingTargets);
    }

    /// <summary>
    /// Executes the cross-validation process using the provided model, data, folds, and optimizer.
    /// </summary>
    /// <param name="model">The machine learning model to validate.</param>
    /// <param name="X">The input data containing the features.</param>
    /// <param name="y">The output data containing the targets.</param>
    /// <param name="folds">The pre-computed folds for cross-validation.</param>
    /// <param name="optimizer">The optimizer to use for training the model on each fold.</param>
    /// <param name="rowData">
    /// Sample weights and other per-row training data, or null. Each fold trains on the entries of its own rows; the
    /// fold scores are not weighted.
    /// </param>
    /// <returns>A CrossValidationResult containing the results of the validation process.</returns>
    /// <remarks>
    /// <para>
    /// This method performs the actual cross-validation process:
    /// - It iterates through each fold.
    /// - For each fold, it creates an independent copy of the model to prevent state leakage.
    /// - It trains the model using the optimizer on the training data and evaluates it on the validation data.
    /// - It collects performance metrics, timing information, feature importance, and the trained model for each fold.
    /// - Finally, it aggregates the results from all folds into a single CrossValidationResult.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method is like running a series of experiments. For each fold:
    /// 1. We create a fresh copy of the model to ensure independence between folds.
    /// 2. We train the model using the optimizer on most of the data (training set).
    /// 3. We test the model on the remaining data (validation set).
    /// 4. We record how well the model did, how long it took, and save the trained model.
    /// 5. At the end, we combine all these mini-experiments into one big result.
    /// This helps us understand how well our model performs on different subsets of the data
    /// and ensures that the optimizer's configuration is applied consistently across all folds.
    /// </para>
    /// </remarks>
    protected CrossValidationResult<T, TInput, TOutput> PerformCrossValidation(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y,
        IEnumerable<(int[] trainIndices, int[] validationIndices)> folds,
        IOptimizer<T, TInput, TOutput> optimizer, TrainingRowData<T, TInput, TOutput>? rowData = null)
        => _trainFolds is { } trainFolds
            ? trainFolds(folds.ToList())
            : WithItsOwnModel(optimizer, model, () => RunFolds(model, X, y, folds, optimizer, rowData));

    // Fits the configured preparation on a fold's training rows; null when nothing is configured.
    private Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>>? _prepareFold;
    private bool _foldsPrepared;

    /// <summary>
    /// Cross-validates on unprepared rows and fits the preparation on the training rows of every fold, so that a fold's
    /// held-out rows never influence it.
    /// </summary>
    internal static CrossValidationResult<T, TInput, TOutput> Validate(
        ICrossValidator<T, TInput, TOutput> validator, IFullModel<T, TInput, TOutput> model, TInput X, TOutput y,
        IOptimizer<T, TInput, TOutput> optimizer, Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>>? prepareFold,
        TrainingRowData<T, TInput, TOutput>? rowData)
    {
        if (prepareFold is null) return validator.Validate(model, X, y, optimizer, rowData);
        if (validator is CrossValidatorBase<T, TInput, TOutput> known)
        {
            known._prepareFold = prepareFold;
            known._foldsPrepared = false;
            try
            {
                var result = known.Validate(model, X, y, optimizer, rowData);
                if (known._foldsPrepared || result.FoldResults.Count == 0) return result;
            }
            finally
            {
                known._prepareFold = null;
            }
        }

        throw new NotSupportedException(
            $"{validator.GetType().Name} cannot fit the configured preprocessing on each fold's training rows. Derive it " +
            $"from {nameof(CrossValidatorBase<T, TInput, TOutput>)} and call {nameof(PerformCrossValidation)}.");
    }

    private protected Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>>? FoldPreparation => _prepareFold;

    private protected PreparedFold<T, TInput, TOutput> PrepareFold(TInput trainingFeatures, TOutput trainingTargets)
    {
        _foldsPrepared = true;
        return _prepareFold is null
            ? new PreparedFold<T, TInput, TOutput>(trainingFeatures, trainingTargets)
            : _prepareFold(trainingFeatures, trainingTargets);
    }

    /// <summary>
    /// Prepares all of a fold's training rows for a model that is trained with its own <c>Train</c>. Null when the
    /// optimizer trains the fold; it holds some of the rows back, and the preparation must not learn from those.
    /// </summary>
    private protected PreparedFold<T, TInput, TOutput>? PrepareForOwnFit(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, TInput trainingFeatures,
        TOutput trainingTargets, TrainingRowData<T, TInput, TOutput>? rowData)
    {
        if (model is IDirectFitModel { FitsInTrain: true })
        {
            // The preparation can change the number of features, which decides whether the optimizer searches for some.
            var prepared = PrepareFold(trainingFeatures, trainingTargets);
            if (FitsItself(model, optimizer, prepared.TrainingFeatures)) return prepared;
        }

        if (rowData is null || TrainingRows.IsEmpty(rowData)) return null;
        throw new NotSupportedException(
            "Row data needs a model that trains itself; the configured optimizer trains the folds and cannot use " +
            "it. Remove the row data or the optimizer.");
    }

    /// <summary>The row data of a fold's training rows. A given validation set is prepared as the training rows were.</summary>
    private protected static TrainingRowData<T, TInput, TOutput>? RowDataForFold(
        TrainingRowData<T, TInput, TOutput>? rowData, int[] trainingRows, PreparedFold<T, TInput, TOutput> prepared)
    {
        if (TrainingRows.Select(rowData, trainingRows) is not { } selected) return null;
        if (selected.ValidationFeatures is { } features && selected.ValidationLabels is { } labels)
        {
            selected.ValidationFeatures = prepared.Features(features);
            selected.ValidationLabels = prepared.Targets(labels);
        }

        // A preparation that adds or removes rows leaves the settings without their rows.
        TrainingRows.Validate(selected, ConversionsHelper.GetSampleCount<T, TOutput>(prepared.TrainingTargets));
        return selected;
    }

    /// <summary>
    /// Runs a training that binds the optimizer to other models, and gives the optimizer its own model back afterwards.
    /// </summary>
    private protected static TResult WithItsOwnModel<TResult>(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model, Func<TResult> train)
    {
        var own = optimizer is OptimizerBase<T, TInput, TOutput> known ? known.Model : model;
        try
        {
            return train();
        }
        finally
        {
            if (own is not null) optimizer.SetModel(own);
        }
    }

    /// <summary>
    /// Holds the last sixth of a fold's training rows back for the optimizer's own choices, such as early stopping. A
    /// single row serves for both.
    /// </summary>
    private protected static (int[] Training, int[] Validation) SplitForOptimizer(int[] rows)
    {
        int training = rows.Length - Math.Max(1, rows.Length / 6);
        return training > 0 ? (rows.Take(training).ToArray(), rows.Skip(training).ToArray()) : (rows, rows);
    }

    private CrossValidationResult<T, TInput, TOutput> RunFolds(
        IFullModel<T, TInput, TOutput> model, TInput X, TOutput y,
        IEnumerable<(int[] trainIndices, int[] validationIndices)> folds, IOptimizer<T, TInput, TOutput> optimizer,
        TrainingRowData<T, TInput, TOutput>? rowData)
    {
        RequireUsableRowData(model, y, rowData);

        var foldResults = new List<FoldResult<T, TInput, TOutput>>();
        var totalTimer = Stopwatch.StartNew();
        int foldIndex = 0;
        _runningFold = null;

        foreach (var (trainIndices, validationIndices) in folds)
        {
            _runningFold = foldIndex + 1;

            // Reset optimizer state before each fold to ensure independent evaluations
            // This prevents state contamination (accumulated fitness lists, cache, learning rates)
            optimizer.Reset();

            // Create a deep copy of the model for this fold to prevent state leakage
            var foldModel = model.DeepCopy();

            // Use InputHelper to subset data generically
            var XTrain = InputHelper<T, TInput>.GetBatch(X, trainIndices);
            var yTrain = InputHelper<T, TOutput>.GetBatch(y, trainIndices);
            var XValidation = InputHelper<T, TInput>.GetBatch(X, validationIndices);
            var yValidation = InputHelper<T, TOutput>.GetBatch(y, validationIndices);

            var trainingTimer = Stopwatch.StartNew();
            List<int>? selectedFeatures = null;
            var prepared = PrepareForOwnFit(foldModel, optimizer, XTrain, yTrain, rowData);

            if (prepared is not null)
            {
                TrainingRows.RequireWholeGroups(rowData?.QueryGroups, trainIndices, validationIndices);
                TrainingRows.Train(
                    foldModel, prepared.TrainingFeatures, prepared.TrainingTargets, RowDataForFold(rowData, trainIndices, prepared));
            }
            else
            {
                // The optimizer has to be given this fold's copy: left with the model it was built for, it would train
                // the same weights in every fold, and those have seen the rows a later fold is scored on.
                optimizer.SetModel(foldModel);

                // Use optimizer.Optimize() instead of model.Train().
                //
                // The held-out fold IS the test set: cross-validation has no third partition, and the
                // whole point is that every sample serves as test data in exactly one fold. Passing
                // empty test data here (as this did) is not merely redundant — ValidationHelper rejects
                // it outright with "Test matrix cannot be empty", so every optimizer that validates its
                // input threw before a single fold could train. That went unnoticed because
                // ConfigureCrossValidation dropped its argument, so this method was never reached from
                // the facade at all.
                // Nested validation: the optimizer's own validation-driven search (early stopping, best-epoch
                // selection) must not see the outer fold it will later be SCORED on, or the fold score is
                // optimistic. Carve an inner validation set out of the training indices and hand THAT to the
                // optimizer; the outer fold (XValidation/yValidation above) is used only for scoring below.
                var (innerTrainIndices, innerValIndices) = SplitForOptimizer(trainIndices);

                prepared = PrepareFold(
                    InputHelper<T, TInput>.GetBatch(X, innerTrainIndices), InputHelper<T, TOutput>.GetBatch(y, innerTrainIndices));
                var XOptVal = prepared.Features(InputHelper<T, TInput>.GetBatch(X, innerValIndices));
                var yOptVal = prepared.Targets(InputHelper<T, TOutput>.GetBatch(y, innerValIndices));

                var optimizationInput = new OptimizationInputData<T, TInput, TOutput>
                {
                    XTrain = prepared.TrainingFeatures,
                    YTrain = prepared.TrainingTargets,
                    XValidation = XOptVal,
                    YValidation = yOptVal,
                    XTest = XOptVal,
                    YTest = yOptVal
                };

                // Zero-alloc training scope (#1804): reuse Engine-op scratch across this fold's steps.
                // Scope covers SetParameters so the optimized parameters are copied into the fold
                // model before the arena's scratch is released (the copied params are plain-heap).
                using (var __trainArena = AiDotNet.Tensors.Helpers.TensorArena.Create())
                {
                    var optimizationResult = optimizer.Optimize(optimizationInput);

                    // Update the fold model with optimized parameters
                    // Throw exception if optimization failed to prevent evaluating untrained models
                    if (optimizationResult.BestSolution == null)
                    {
                        throw new InvalidOperationException(
                            $"Optimization failed for fold {foldIndex + 1}: BestSolution is null. " +
                            "Cannot evaluate an untrained model in cross-validation. " +
                            "This indicates the optimizer was unable to find a valid solution.");
                    }

                    if (!ReferenceEquals(optimizationResult.BestSolution, foldModel))
                    {
                        AiDotNet.Models.Parameters.ParameterTransfer.Copy(InterfaceGuard.Parameterizable(optimizationResult.BestSolution), InterfaceGuard.Parameterizable(foldModel));
                    }

                    selectedFeatures = optimizationResult.SelectedFeatureIndices;
                }
            }

            trainingTimer.Stop();
            var trainingTime = trainingTimer.Elapsed;

            var evaluationTimer = Stopwatch.StartNew();
            // Chunked per-fold Predict (#1296): the original
            // `foldModel.Predict(XTrain)` pushed the full per-fold training
            // tensor through the model in one shot, OOM'ing on Transformer
            // folds. NeuralBatchHelper.PredictMaybeBatched delegates to
            // NeuralNetworkBase.PredictInBatches when the model is a tensor
            // NN and falls through to the unchunked Predict for closed-form
            // / tree / linear models.
            var trainingPredictions = NeuralBatchHelper.PredictMaybeBatched(
                foldModel, SelectedColumns(prepared.Features(XTrain), selectedFeatures));
            var validationPredictions = NeuralBatchHelper.PredictMaybeBatched(
                foldModel, SelectedColumns(prepared.Features(XValidation), selectedFeatures));
            evaluationTimer.Stop();
            var evaluationTime = evaluationTimer.Elapsed;

            var featureImportance = foldModel.GetModelMetadata().FeatureImportance;

            // Convert predictions to Vector<T> for metrics calculation
            var trainingPredictionsVector = ConversionsHelper.ConvertToVector<T, TOutput>(prepared.ScoredPredictions(trainingPredictions));
            var trainingActualVector = ConversionsHelper.ConvertToVector<T, TOutput>(prepared.ScoredTargets(yTrain));
            var validationPredictionsVector = ConversionsHelper.ConvertToVector<T, TOutput>(prepared.ScoredPredictions(validationPredictions));
            var validationActualVector = ConversionsHelper.ConvertToVector<T, TOutput>(prepared.ScoredTargets(yValidation));

            var featureCount = InputHelper<T, TInput>.GetInputSize(X);

            var foldResult = new FoldResult<T, TInput, TOutput>(
                foldIndex,
                trainingActualVector,
                trainingPredictionsVector,
                validationActualVector,
                validationPredictionsVector,
                featureImportance,
                trainingTime,
                evaluationTime,
                featureCount,
                foldModel,  // Pass the trained model for this fold
                null,  // clusteringMetrics
                trainIndices,  // Pass the training indices for this fold
                validationIndices  // Pass the validation indices for this fold
            )
            {
                Preparation = prepared,
            };

            foldResults.Add(foldResult);
            foldIndex++;
        }

        _runningFold = null;
        totalTimer.Stop();

        return new CrossValidationResult<T, TInput, TOutput>(foldResults, totalTimer.Elapsed);
    }

    /// <summary>
    /// Whether a fold is trained with the model's own <c>Train</c>, by the rule the main build uses: a model that fits
    /// completely in <c>Train</c> does, unless a search optimizer (one that takes no gradient steps) was configured or
    /// the optimizer is to search for the features to use.
    /// </summary>
    private protected static bool FitsItself(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, TInput x)
        => model is IDirectFitModel { FitsInTrain: true }
            && (optimizer is IGradientBasedOptimizer<T, TInput, TOutput>
                || (optimizer is NormalOptimizer<T, TInput, TOutput> normal
                    && !normal.SearchesFeatures(InputHelper<T, TInput>.GetInputSize(x))));

    /// <summary>
    /// The columns a feature search kept, which are the only ones its solution was trained on; all of them without one.
    /// </summary>
    internal static TInput SelectedColumns(TInput x, List<int>? selected)
        => selected is null || selected.Count == 0
            || (selected.Count == InputHelper<T, TInput>.GetInputSize(x) && selected.SequenceEqual(Enumerable.Range(0, selected.Count)))
            ? x
            : OptimizerHelper<T, TInput, TOutput>.SelectFeatures(x, selected);

    /// <summary>Rejects row data that is incomplete or that the model cannot use, before any fold is trained.</summary>
    private protected static void RequireUsableRowData(
        IFullModel<T, TInput, TOutput> model, TOutput y, TrainingRowData<T, TInput, TOutput>? rowData)
    {
        if (rowData is null || TrainingRows.IsEmpty(rowData)) return;
        TrainingRows.Validate(rowData, ConversionsHelper.GetSampleCount<T, TOutput>(y));
        TrainingRows.RequireSupport(model, rowData);
    }
}
