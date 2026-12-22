namespace AiDotNet.Models.Options;

/// <summary>
/// Configures how a hyperparameter search scores its trials.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A search trains the model several times with different settings and keeps the best one.
/// These options say what "best" means. The defaults measure the error of numeric predictions and the share of
/// correct class labels, on rows that were held back from training.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The type of the model's inputs.</typeparam>
/// <typeparam name="TOutput">The type of the model's outputs.</typeparam>
public class HyperparameterSearchOptions<T, TInput, TOutput> : ModelOptions
{
    /// <summary>
    /// The metric that ranks the trials, or <c>null</c> to choose one from the task.
    /// </summary>
    /// <value>Default <c>null</c>: root mean squared error for numeric targets, accuracy for class labels.</value>
    /// <remarks>
    /// <para>The search knows which direction is better for each metric. A metric that cannot be computed for the task,
    /// or that has no better direction, is an error.</para>
    /// </remarks>
    public MetricType? Metric { get; set; }

    /// <summary>
    /// A custom score, called with the actual targets and the predictions, or <c>null</c> to use <see cref="Metric"/>.
    /// </summary>
    /// <value>Default <c>null</c>.</value>
    /// <remarks>
    /// <para>Both arguments are in the units of the targets you supplied, also when target scaling is configured. Setting
    /// this together with <see cref="Metric"/> is an error.</para>
    /// </remarks>
    public Func<TOutput, TOutput, double>? Scorer { get; set; }

    /// <summary>
    /// Whether a higher <see cref="Scorer"/> value is better. Set it to <c>false</c> for an error or a loss.
    /// </summary>
    /// <value>Default <c>true</c>, as in scikit-learn's <c>make_scorer</c>. Not used without a scorer.</value>
    public bool ScorerGreaterIsBetter { get; set; } = true;

    /// <summary>
    /// Scores every trial by cross-validation over the training rows, or <c>null</c> to score on the validation rows.
    /// </summary>
    /// <value>Default <c>null</c>: one training per trial, scored on the validation split.</value>
    /// <remarks>
    /// <para>With a cross-validator, a trial's score is the mean over its folds, and a trial costs one training per fold.
    /// The winning settings are then trained once on all the training rows.</para>
    /// <para>scikit-learn's searches always cross-validate, with 5 folds unless told otherwise.</para>
    /// </remarks>
    public ICrossValidator<T, TInput, TOutput>? CrossValidator { get; set; }

    /// <summary>
    /// Whether the first trial that fails stops the search with its error.
    /// </summary>
    /// <value>Default <c>false</c>: a failed trial is recorded with its error and the search goes on. When every trial
    /// fails, the build throws in either case.</value>
    public bool ThrowOnTrialFailure { get; set; }

    /// <summary>
    /// Builds each trial's model from that trial's values, or <c>null</c> to search the options of the configured model.
    /// </summary>
    /// <value>Default <c>null</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use a factory to search what a model's options cannot express, such as the number and
    /// the width of a network's layers, or which kind of model to use. The factory replaces <c>ConfigureModel</c>;
    /// configuring both is an error. Everything else you configure, such as the loss, the optimizer or LoRA, is applied
    /// to every model the factory returns.</para>
    /// <para>The factory must return a new, untrained model each time. Before the first trial it is called up to 20
    /// times with random values to find out which names it reads. A name it reads belongs to it. Any other name sets an
    /// option of the model it returned or of the optimizer. A name that nothing uses is an error, unless it starts with
    /// <c>factory.</c>, which is how to name a setting the factory reads only in rare cases.</para>
    /// <para>The final model is one more call, with the best values. Saving, loading and copying the result do not
    /// use the factory.</para>
    /// </remarks>
    public Func<HyperparameterValues, IFullModel<T, TInput, TOutput>>? ModelFactory { get; set; }
}
