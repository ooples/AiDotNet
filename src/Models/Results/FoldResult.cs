using AiDotNet.SurvivalAnalysis;

namespace AiDotNet.Models.Results;

/// <summary>
/// Represents the results of a single fold in cross-validation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data (e.g., Matrix&lt;T&gt; for tabular data, Tensor&lt;T&gt; for images).</typeparam>
/// <typeparam name="TOutput">The type of output data (e.g., Vector&lt;T&gt; for predictions, custom types for other formats).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A FoldResult contains all the performance metrics for one "fold"
/// in cross-validation. Think of it like a report card for a single test of your model,
/// where the model was trained on one subset of your data and tested on another.
/// </para>
/// </remarks>
public class FoldResult<T, TInput, TOutput>
{
    /// <summary>
    /// Gets the index of this fold in the cross-validation process.
    /// </summary>
    public int FoldIndex { get; private set; }

    /// <summary>
    /// Why there are no scores, or <c>null</c> when there are.
    /// </summary>
    /// <remarks>
    /// <para>The predictions of causal models cannot be compared with the targets. For them
    /// <see cref="TrainingErrors"/>, <see cref="ValidationErrors"/> and <see cref="ValidationPredictionStats"/> throw
    /// an error with this text. Check this property first to avoid the error.</para>
    /// <para><b>For Beginners:</b> If this has a text, the usual scores don't exist for your model, and the text says what
    /// to look at instead.</para>
    /// </remarks>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    public string? NoScoreReason { get; private set; }

    /// <summary>
    /// Gets the error statistics for the training data.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore]
    public ErrorStats<T> TrainingErrors
    {
        get => MissingScores.Read(_trainingErrors, NoScoreReason, "The TrainingErrors of this fold");
        private set => _trainingErrors = value;
    }
    private ErrorStats<T> _trainingErrors = ErrorStats<T>.Empty();

    [JsonProperty(nameof(TrainingErrors))]
    private ErrorStats<T>? StoredTrainingErrors { get => NoScoreReason is null ? _trainingErrors : null; set => _trainingErrors = value ?? ErrorStats<T>.Empty(); }

    /// <summary>
    /// Gets the error statistics for the validation data.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore]
    public ErrorStats<T> ValidationErrors
    {
        get => MissingScores.Read(_validationErrors, NoScoreReason, "The ValidationErrors of this fold");
        private set => _validationErrors = value;
    }
    private ErrorStats<T> _validationErrors = ErrorStats<T>.Empty();

    [JsonProperty(nameof(ValidationErrors))]
    private ErrorStats<T>? StoredValidationErrors { get => NoScoreReason is null ? _validationErrors : null; set => _validationErrors = value ?? ErrorStats<T>.Empty(); }

    /// <summary>
    /// Gets the prediction statistics for the validation data.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore]
    public PredictionStats<T> ValidationPredictionStats
    {
        get => MissingScores.Read(_validationPredictionStats, NoScoreReason, "The ValidationPredictionStats of this fold");
        private set => _validationPredictionStats = value;
    }
    private PredictionStats<T> _validationPredictionStats = PredictionStats<T>.Empty();

    [JsonProperty(nameof(ValidationPredictionStats))]
    private PredictionStats<T>? StoredValidationPredictionStats { get => NoScoreReason is null ? _validationPredictionStats : null; set => _validationPredictionStats = value ?? PredictionStats<T>.Empty(); }

    /// <summary>
    /// Gets the scores of a survival model on the validation rows.
    /// </summary>
    /// <value>Null for other models.</value>
    public SurvivalStats? SurvivalStats { get; internal set; }

    /// <summary>
    /// Gets the actual values from the validation dataset.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    [JsonIgnore]
    public Vector<T> ActualValues
    {
        get => _actualValues.Read("The ActualValues of this fold");
        private set => _actualValues = SavedRows<Vector<T>>.Of(value);
    }
    private SavedRows<Vector<T>> _actualValues;

    [JsonProperty(nameof(ActualValues))]
    private Vector<T> StoredActualValues { get => _actualValues.Stored; set => _actualValues = SavedRows<Vector<T>>.Of(value); }

    /// <summary>
    /// Gets the predicted values for the validation dataset.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    [JsonIgnore]
    public Vector<T> PredictedValues
    {
        get => _predictedValues.Read("The PredictedValues of this fold");
        private set => _predictedValues = SavedRows<Vector<T>>.Of(value);
    }
    private SavedRows<Vector<T>> _predictedValues;

    [JsonProperty(nameof(PredictedValues))]
    private Vector<T> StoredPredictedValues { get => _predictedValues.Stored; set => _predictedValues = SavedRows<Vector<T>>.Of(value); }

    /// <summary>
    /// Gets the feature importance scores for this fold.
    /// </summary>
    public Dictionary<string, T> FeatureImportance { get; private set; }

    /// <summary>
    /// Gets the time taken to train the model for this fold.
    /// </summary>
    public TimeSpan TrainingTime { get; private set; }

    /// <summary>
    /// Gets the time taken to evaluate the model for this fold.
    /// </summary>
    public TimeSpan EvaluationTime { get; private set; }

    /// <summary>
    /// Gets the trained model instance for this fold. Use <see cref="Predict"/> for raw input rows.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This property stores the model that was trained specifically on this fold's
    /// training data. Having access to the individual fold models allows you to:
    /// - Analyze how different models vary across folds
    /// - Use ensemble methods by combining predictions from multiple fold models
    /// - Investigate which features are important in different data subsets
    /// </para>
    /// </remarks>
    /// <remarks>
    /// Available until the result is saved: a saved file holds the final model, not the model of each fold, so this is
    /// <c>null</c> in a loaded result.
    /// </remarks>
    [JsonIgnore]
    public IFullModel<T, TInput, TOutput>? Model { get; }

    // Written last, so that reading it follows reading the values it is about.
    [JsonProperty(Order = 100, DefaultValueHandling = DefaultValueHandling.Ignore)]
    private bool RowsLeftOut
    {
        get => _actualValues.IsLeftOut;
        set { if (value) LeaveRowsOut(); }
    }

    /// <summary>Creates an empty fold for reading one from a file.</summary>
    [JsonConstructor]
    private FoldResult()
    {
        FeatureImportance = new Dictionary<string, T>();
        ActualValues = Vector<T>.Empty();
        PredictedValues = Vector<T>.Empty();
    }

    /// <summary>
    /// A copy with the statistics but without the values and row numbers of the fold's data, and without its model.
    /// </summary>
    internal FoldResult<T, TInput, TOutput> WithoutRows()
    {
        var copy = new FoldResult<T, TInput, TOutput>
        {
            FoldIndex = FoldIndex,
            NoScoreReason = NoScoreReason,
            TrainingErrors = _trainingErrors.WithoutRows(),
            ValidationErrors = _validationErrors.WithoutRows(),
            ValidationPredictionStats = _validationPredictionStats,
            FeatureImportance = FeatureImportance,
            TrainingTime = TrainingTime,
            EvaluationTime = EvaluationTime,
            ClusteringMetrics = ClusteringMetrics,
            SurvivalStats = SurvivalStats
        };
        copy.LeaveRowsOut();
        return copy;
    }

    private void LeaveRowsOut()
    {
        _actualValues = SavedRows<Vector<T>>.LeftOut(Vector<T>.Empty());
        _predictedValues = SavedRows<Vector<T>>.LeftOut(Vector<T>.Empty());
        _trainingIndices = SavedRows<int[]?>.LeftOut(null);
        _validationIndices = SavedRows<int[]?>.LeftOut(null);
    }

    /// <summary>What the fold learned to prepare its rows with. <see cref="Model"/> expects features prepared by it.</summary>
    /// <remarks>It holds the fold's training rows, so it is never saved, and <see cref="WithoutRows"/> leaves it out.</remarks>
    [JsonIgnore]
    internal AiDotNet.CrossValidators.PreparedFold<T, TInput, TOutput>? Preparation { get; set; }

    internal List<int>? SelectedFeatures { get; set; }

    /// <summary>Predicts from raw rows with this fold's fitted transformations and selected features.</summary>
    /// <param name="input">Rows in the same format as the original cross-validation input.</param>
    /// <returns>Predictions in the same units as <see cref="PredictedValues"/>.</returns>
    /// <exception cref="InvalidOperationException">This result has no trained model.</exception>
    public TOutput Predict(TInput input)
    {
        var model = Model ?? throw new InvalidOperationException("This fold has no trained model.");
        var preparation = Preparation;
        var features = preparation is null ? input : preparation.Features(input);
        var selected = AiDotNet.CrossValidators.CrossValidatorBase<T, TInput, TOutput>.SelectedColumns(features, SelectedFeatures);
        var predictions = AiDotNet.NeuralNetworks.NeuralBatchHelper.PredictMaybeBatched(model, selected);
        return preparation is null ? predictions : preparation.ScoredPredictions(predictions);
    }

    /// <summary>
    /// Gets the clustering quality metrics for this fold, if applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This property stores clustering quality metrics when your model produces
    /// cluster assignments (like K-Means, DBSCAN, or other clustering algorithms). These metrics help you
    /// understand how well the clustering performed for this specific fold:
    ///
    /// - **Silhouette Score**: How well each point fits in its cluster
    /// - **Calinski-Harabasz Index**: How well-separated and compact clusters are
    /// - **Davies-Bouldin Index**: Average similarity between clusters (lower is better)
    /// - **Adjusted Rand Index**: Similarity to ground truth labels (if available)
    ///
    /// This property will be null if:
    /// - The model doesn't produce cluster labels (e.g., regression or standard classification)
    /// - Clustering metrics couldn't be calculated for this fold
    ///
    /// When cross-validating clustering algorithms, these metrics are automatically calculated
    /// for each fold, allowing you to see how consistent your clustering is across different data splits.
    /// </para>
    /// </remarks>
    public ClusteringMetrics<T>? ClusteringMetrics { get; private set; }

    /// <summary>
    /// Gets the indices of the training samples in this fold.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These are the row indices from the original dataset that were used
    /// for training the model in this fold. For example, if this contains [0, 1, 5, 6], it means
    /// rows 0, 1, 5, and 6 from the original data were used for training.
    /// </para>
    /// <para>
    /// This is especially useful for:
    /// - Nested cross-validation where you need to extract subsets based on indices
    /// - Debugging to verify correct data splits
    /// - Advanced techniques like stratified sampling verification
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    [JsonIgnore]
    public int[]? TrainingIndices
    {
        get => _trainingIndices.Read("The TrainingIndices of this fold");
        private set => _trainingIndices = SavedRows<int[]?>.Of(value);
    }
    private SavedRows<int[]?> _trainingIndices;

    [JsonProperty(nameof(TrainingIndices))]
    private int[]? StoredTrainingIndices { get => _trainingIndices.Stored; set => _trainingIndices = SavedRows<int[]?>.Of(value); }

    /// <summary>
    /// Gets the indices of the validation samples in this fold.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These are the row indices from the original dataset that were held out
    /// for validation in this fold. For example, if this contains [2, 3, 4], it means rows 2, 3, and 4
    /// from the original data were used for validation (testing).
    /// </para>
    /// <para>
    /// This ensures you can accurately reconstruct which samples were used for validation, even when
    /// the target values contain duplicates. This prevents data leakage and ensures correct nested
    /// cross-validation.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    [JsonIgnore]
    public int[]? ValidationIndices
    {
        get => _validationIndices.Read("The ValidationIndices of this fold");
        private set => _validationIndices = SavedRows<int[]?>.Of(value);
    }
    private SavedRows<int[]?> _validationIndices;

    [JsonProperty(nameof(ValidationIndices))]
    private int[]? StoredValidationIndices { get => _validationIndices.Stored; set => _validationIndices = SavedRows<int[]?>.Of(value); }

    /// <summary>
    /// Creates a new instance of the FoldResult class.
    /// </summary>
    /// <param name="foldIndex">The index of this fold.</param>
    /// <param name="trainingActual">The actual values in the training dataset.</param>
    /// <param name="trainingPredicted">The predicted values for the training dataset.</param>
    /// <param name="validationActual">The actual values in the validation dataset.</param>
    /// <param name="validationPredicted">The predicted values for the validation dataset.</param>
    /// <param name="featureImportance">Optional dictionary of feature importance scores.</param>
    /// <param name="trainingTime">Time taken to train the model.</param>
    /// <param name="evaluationTime">Time taken to evaluate the model.</param>
    /// <param name="featureCount">The number of features used in the model.</param>
    /// <param name="model">Optional trained model instance for this fold.</param>
    /// <param name="clusteringMetrics">Optional clustering quality metrics for this fold.</param>
    /// <param name="trainingIndices">Optional array of indices for training samples in this fold.</param>
    /// <param name="validationIndices">Optional array of indices for validation samples in this fold.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a complete report of how well your model
    /// performed on one fold of cross-validation. It calculates various error metrics and statistics
    /// that help you understand your model's strengths and weaknesses. If your model performs clustering,
    /// you can also include clustering-specific metrics.
    /// </para>
    /// </remarks>
    public FoldResult(
        int foldIndex,
        Vector<T> trainingActual,
        Vector<T> trainingPredicted,
        Vector<T> validationActual,
        Vector<T> validationPredicted,
        Dictionary<string, T>? featureImportance = null,
        TimeSpan? trainingTime = null,
        TimeSpan? evaluationTime = null,
        int featureCount = 0,
        IFullModel<T, TInput, TOutput>? model = null,
        ClusteringMetrics<T>? clusteringMetrics = null,
        int[]? trainingIndices = null,
        int[]? validationIndices = null)
    {
        FoldIndex = foldIndex;
        ActualValues = validationActual;
        PredictedValues = validationPredicted;

        NoScoreReason = MissingScores.ReasonFor(model);
        if (NoScoreReason is null)
        {
            TrainingErrors = new ErrorStats<T>(new ErrorStatsInputs<T>
            {
                Actual = trainingActual,
                Predicted = trainingPredicted,
                FeatureCount = featureCount
            });

            ValidationErrors = new ErrorStats<T>(new ErrorStatsInputs<T>
            {
                Actual = validationActual,
                Predicted = validationPredicted,
                FeatureCount = featureCount
            });

            ValidationPredictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
            {
                Actual = validationActual,
                Predicted = validationPredicted,
                NumberOfParameters = featureCount,
                ConfidenceLevel = 0.95,
                LearningCurveSteps = 5
            });
        }

        if (model is SurvivalModelBase<T>)
        {
            TrainingErrors = ErrorStats<T>.NotApplicable();
            ValidationErrors = ErrorStats<T>.NotApplicable();
            ValidationPredictionStats = PredictionStats<T>.NotApplicable();
        }

        FeatureImportance = featureImportance ?? [];
        TrainingTime = trainingTime ?? TimeSpan.Zero;
        EvaluationTime = evaluationTime ?? TimeSpan.Zero;
        Model = model;
        ClusteringMetrics = clusteringMetrics;
        TrainingIndices = trainingIndices;
        ValidationIndices = validationIndices;
    }
}
