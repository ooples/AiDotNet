

namespace AiDotNet.Models;

/// <summary>
/// Represents a comprehensive collection of statistical measures and data for evaluating model performance on a dataset.
/// </summary>
/// <remarks>
/// <para>
/// This class encapsulates various statistical measures and the actual data used to evaluate a model's performance on a 
/// specific dataset. It includes error statistics that quantify prediction errors, basic statistics for both actual and 
/// predicted values, prediction quality statistics, and the raw data including features, actual values, and predicted values. 
/// This comprehensive collection of information allows for thorough analysis of model performance on the dataset.
/// </para>
/// <para><b>For Beginners:</b> This class stores all the statistics and data needed to evaluate how well a model performs.
/// 
/// When evaluating a model's performance:
/// - You need to measure different aspects of accuracy and error
/// - You want to compare actual values with predicted values
/// - You need to keep track of the input data that produced the predictions
/// 
/// This class stores all that information, including:
/// - Various error measurements (how far predictions are from actual values)
/// - Basic statistics about both actual values and predictions
/// - Statistics about prediction quality (how well the model captures patterns)
/// - The actual input features, target values, and model predictions
/// 
/// Having all this information in one place makes it easier to analyze model performance,
/// create visualizations, and compare different models.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <typeparam name="TInput">The type of input data (e.g., Matrix&lt;T> for regression, Tensor&lt;T> for neural networks).</typeparam>
/// <typeparam name="TOutput">The type of output data (e.g., Vector&lt;T> for regression, Tensor&lt;T> for neural networks).</typeparam>
public class DataSetStats<T, TInput, TOutput>
{
    /// <summary>
    /// Why there are no scores, or <c>null</c> when there are.
    /// </summary>
    /// <remarks>
    /// <para>The predictions of causal models cannot be compared with the targets. For them
    /// <see cref="ErrorStats"/> and <see cref="PredictionStats"/> throw an error with this text. Check this property
    /// first to avoid the error.</para>
    /// <para><b>For Beginners:</b> If this has a text, the usual scores don't exist for your model, and the text says what
    /// to look at instead.</para>
    /// </remarks>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    public string? NoScoreReason { get; internal set; }

    // A file holds the statistics as they are; reading one that doesn't exist throws only for the caller.
    [JsonProperty(nameof(ErrorStats))]
    private ErrorStats<T>? StoredErrorStats
    {
        get => NoScoreReason is null ? _errorStats : null;
        set => _errorStats = value ?? ErrorStats<T>.Empty();
    }

    [JsonProperty(nameof(PredictionStats))]
    private PredictionStats<T>? StoredPredictionStats
    {
        get => NoScoreReason is null ? _predictionStats : null;
        set => _predictionStats = value ?? PredictionStats<T>.Empty();
    }

    /// <summary>
    /// Gets or sets the error statistics for the model's predictions.
    /// </summary>
    /// <value>An ErrorStats&lt;T&gt; object containing various error metrics.</value>
    /// <remarks>
    /// [Existing remarks for ErrorStats]
    /// </remarks>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore]
    public ErrorStats<T> ErrorStats
    {
        get => MissingScores.Read(_errorStats, NoScoreReason, nameof(ErrorStats));
        set => _errorStats = value;
    }
    private ErrorStats<T> _errorStats = ErrorStats<T>.Empty();

    /// <summary>
    /// Gets or sets the basic descriptive statistics for the actual target values.
    /// </summary>
    /// <value>A BasicStats&lt;T&gt; object containing descriptive statistics for the actual values.</value>
    /// <remarks>
    /// [Existing remarks for ActualBasicStats]
    /// </remarks>
    public BasicStats<T> ActualBasicStats { get; set; } = BasicStats<T>.Empty();

    /// <summary>
    /// Gets or sets the basic descriptive statistics for the predicted values.
    /// </summary>
    /// <value>A BasicStats&lt;T&gt; object containing descriptive statistics for the predicted values.</value>
    /// <remarks>
    /// [Existing remarks for PredictedBasicStats]
    /// </remarks>
    public BasicStats<T> PredictedBasicStats { get; set; } = BasicStats<T>.Empty();

    /// <summary>
    /// Gets or sets the prediction quality statistics for the model.
    /// </summary>
    /// <value>A PredictionStats&lt;T&gt; object containing various prediction quality metrics.</value>
    /// <remarks>
    /// [Existing remarks for PredictionStats]
    /// </remarks>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore]
    public PredictionStats<T> PredictionStats
    {
        get => MissingScores.Read(_predictionStats, NoScoreReason, nameof(PredictionStats));
        set => _predictionStats = value;
    }
    private PredictionStats<T> _predictionStats = PredictionStats<T>.Empty();

    /// <summary>
    /// Gets the scores of a survival model on these rows.
    /// </summary>
    /// <value>Null for other models.</value>
    public SurvivalStats? SurvivalStats { get; internal set; }

    /// <summary>
    /// Gets or sets uncertainty quantification diagnostics for the dataset.
    /// </summary>
    /// <remarks>
    /// This is populated when uncertainty quantification is enabled and the evaluation flow requests UQ diagnostics.
    /// </remarks>
    public UncertaintyStats<T> UncertaintyStats { get; set; } = UncertaintyStats<T>.Empty();

    /// <summary>
    /// Gets or sets adversarial robustness diagnostics for the dataset.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is populated when adversarial robustness evaluation is enabled. It contains metrics such as
    /// clean accuracy, adversarial accuracy, certified accuracy, and attack success rates.
    /// </para>
    /// <para><b>For Beginners:</b> This stores information about how well the model resists adversarial attacks.
    /// Adversarial attacks are specially crafted inputs designed to fool machine learning models.
    /// High adversarial accuracy means the model is robust against such attacks.
    /// </para>
    /// </remarks>
    public RobustnessStats<T> RobustnessStats { get; set; } = RobustnessStats<T>.Empty();

    /// <summary>
    /// Gets or sets the predicted values.
    /// </summary>
    /// <value>The predicted values of type TOutput.</value>
    /// <remarks>
    /// <para>
    /// This property contains the model's predictions for the dataset. The structure of this object depends on the type of model and prediction task.
    /// For regression tasks, it might be a vector where each element corresponds to an observation in the dataset. For more complex tasks like
    /// image classification or sequence prediction, it might be a tensor or other multi-dimensional structure.
    /// </para>
    /// [Existing remarks for Predicted]
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    public TOutput Predicted
    {
        get => _predicted.Read("The Predicted values of this dataset");
        set => _predicted = SavedRows<TOutput>.Of(value);
    }
    private SavedRows<TOutput> _predicted;

    /// <summary>
    /// Gets or sets the actual target values.
    /// </summary>
    /// <value>The actual target values of type TOutput.</value>
    /// <remarks>
    /// <para>
    /// This property contains the actual target values for the dataset. The structure of this object matches that of the Predicted property
    /// and depends on the type of model and prediction task. These values represent the true outcomes that the model attempts to predict.
    /// </para>
    /// [Existing remarks for Actual]
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    public TOutput Actual
    {
        get => _actual.Read("The Actual values of this dataset");
        set => _actual = SavedRows<TOutput>.Of(value);
    }
    private SavedRows<TOutput> _actual;

    /// <summary>
    /// Gets or sets the input features.
    /// </summary>
    /// <value>The input features of type TInput.</value>
    /// <remarks>
    /// <para>
    /// This property contains the input feature data for the dataset. The structure of this object depends on the type of model and input data.
    /// For traditional machine learning tasks, it might be a matrix where each row represents an observation and each column a feature.
    /// For more complex tasks like image or sequence processing, it might be a tensor or other multi-dimensional structure.
    /// </para>
    /// [Existing remarks for Features]
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The result was loaded from a file that was saved without the training data.
    /// </exception>
    public TInput Features
    {
        get => _features.Read("The Features of this dataset");
        set => _features = SavedRows<TInput>.Of(value);
    }
    private SavedRows<TInput> _features;

    /// <summary>Takes over the rows of a result, including which of them its file left out.</summary>
    internal void SetRows(SavedRows<TInput> features, SavedRows<TOutput> actual, SavedRows<TOutput> predicted)
    {
        _features = features;
        _actual = actual;
        _predicted = predicted;
    }

    /// <summary>
    /// Gets or sets a value indicating whether data was actually provided for this dataset.
    /// </summary>
    /// <value>True if data was provided, false if this is a placeholder for missing data.</value>
    /// <remarks>
    /// <para>
    /// This property distinguishes between "data was never provided" (false) and "data was provided
    /// but may be empty" (true). This is important for evaluation because an empty DataSetStats
    /// could mean either scenario, and users need to know whether metrics are unavailable due to
    /// missing data or due to actual empty data.
    /// </para>
    /// <para><b>For Beginners:</b> This flag tells you whether this dataset was actually evaluated.
    /// If false, it means the data was never provided (e.g., no validation set was given),
    /// so the statistics in this object are not meaningful.
    /// </para>
    /// </remarks>
    public bool IsDataProvided { get; set; }

    /// <summary>Whether <see cref="Predicted"/> holds the class labels a classifier chose, not measurements.</summary>
    [JsonIgnore]
    internal bool HoldsClassLabels { get; set; }

    /// <summary>
    /// Initializes a new instance of the DataSetStats class with default empty model data.
    /// </summary>
    public DataSetStats()
    {
        (Features, Actual, Predicted) = ModelHelper<T, TInput, TOutput>.CreateDefaultModelData();
        IsDataProvided = false;
    }
}
