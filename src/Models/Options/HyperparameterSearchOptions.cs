namespace AiDotNet.Models.Options;

/// <summary>
/// Configures how a hyperparameter search scores its trials.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A search trains the model several times with different settings and keeps the best one.
/// These options say what "best" means. The defaults measure the error of numeric predictions and the share of
/// correct class labels, on rows that were held back from training.</para>
/// <para>A search keeps its trials in memory only, unless <see cref="ResumeFolder"/> is set. When it is cancelled, or the
/// program ends, they are lost, and the next build starts the search from the beginning.</para>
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
    /// Whether ASHA and Hyperband train a promoted trial again from the start, instead of going on where it stopped.
    /// </summary>
    /// <value>Default <c>false</c>, as in the papers: a promoted trial keeps its weights and its optimizer's state, such
    /// as the momentum and the learning rate schedule. It ends with the weights that one uninterrupted run would have.
    /// Setting this for any other search is an error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> ASHA and Hyperband first train every trial for a few epochs and give more epochs to the
    /// promising ones. Going on saves the epochs already spent.</para>
    /// <para>Starting again makes sense when the learning rate schedule depends on the total length of the training and
    /// your model or optimizer sets it up for the epochs of one stage: a short stage then runs through its whole schedule
    /// instead of only the first part of a long one.</para>
    /// <para>A cross-validated trial goes on with every fold. An optimizer or a cross-validator that runs an epoch loop of
    /// its own, written outside this library, cannot be paused: its trials start again, and the build says so.</para>
    /// </remarks>
    public bool RestartPromotedTrials { get; set; }

    /// <summary>
    /// A folder that each finished trial is written to, so that an interrupted search can go on, or <c>null</c>.
    /// </summary>
    /// <value>Default <c>null</c>: nothing is written.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A search can take hours. Name a folder here, and when the program stops, run the same
    /// build again: trials that had finished are not trained again, and the search goes on after them.</para>
    /// <para>The search, the model, the optimizer, the data and all other settings must be the same. The folder holds a
    /// hash or the value of each; when one differs, the build stops and names it. A search without a seed of its own gets
    /// one, which the folder keeps.</para>
    /// <para>A network with random weights that nobody chose takes them from that seed. Weights that were loaded, trained
    /// or set, and those of layers you built yourself, are never replaced: they must be the ones the saved search started
    /// from. Otherwise the build stops; give the network those weights, or name another folder. For layers of your own,
    /// set a random seed before the first run.</para>
    /// <para>The result equals that of an uninterrupted search when training is deterministic: the same machine and number
    /// of threads, and seeds for models other than networks that draw random numbers. A trial of ASHA or Hyperband that is promoted after the
    /// interruption goes on with its training, including the optimizer's state and the random numbers of dropout. Where
    /// that cannot be saved, the trial starts again and the build says why.</para>
    /// <para><b>What the folder reveals:</b> the settings and score of each trial, the row numbers of cross-validation
    /// folds, and hashes of the data. A hash shows whether data someone already has is the data that was used. While an
    /// ASHA or Hyperband search runs, or after it was interrupted, the folder also holds the partly trained models with
    /// their optimizer state. They contain no training rows unless <see cref="IncludeTrainingData"/> is on, but a fitted
    /// model can still reveal something about the rows it was trained on. Protect the folder as you would the finished
    /// model. The models are deleted when the search ends, except
    /// the best one of population-based training, which is the final model.</para>
    /// <para>A damaged file costs its trial only. Two searches cannot use one folder at the same time.</para>
    /// </remarks>
    public string? ResumeFolder { get; set; }

    /// <summary>
    /// Whether partly trained models that may contain training rows are written to <see cref="ResumeFolder"/> too.
    /// </summary>
    /// <value>Default <c>false</c>.</value>
    /// <remarks>
    /// <para>Neural networks hold weights, not rows, and are always kept. Other models can keep rows as part of what they
    /// learned. With <c>false</c>, their trials of ASHA or Hyperband that are promoted after an interruption start again
    /// from the beginning, and the build says so. Has no effect on searches that train every trial once.</para>
    /// </remarks>
    public bool IncludeTrainingData { get; set; }

    /// <summary>
    /// A text that stands for the code of your own that a search in <see cref="ResumeFolder"/> uses.
    /// </summary>
    /// <value>Default <c>null</c>.</value>
    /// <remarks>
    /// <para>Required with a <see cref="Scorer"/>, a <see cref="ModelFactory"/>, or a search, cross-validator or optimizer
    /// class of your own. The library cannot see whether that code changed between two runs. Change the text when you
    /// change the code; the search then refuses the old folder.</para>
    /// </remarks>
    public string? ResumeLabel { get; set; }

    /// <summary>
    /// Stops trials that look bad while they are still training, or <c>null</c> to finish every trial.
    /// </summary>
    /// <value>Default <c>null</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> After every epoch the trial is scored on the validation rows, and the pruner compares the
    /// score with those of the trials before it. <c>new TrialPruner&lt;double&gt;()</c> stops a trial that is worse than the
    /// median. A search with many trials gets much shorter, at a small risk of stopping a setting that starts slowly.</para>
    /// <para>It works with grid, random and Bayesian search and with models that train in epochs. ASHA, Hyperband and
    /// population-based training stop weak trials themselves, so a pruner with them is an error, and so is one together
    /// with <see cref="CrossValidator"/>. A stopped trial counts as pruned, not as failed, keeps the scores of its epochs and
    /// cannot win.</para>
    /// <para>The pruner is reset when the search starts. Its thresholds are in its own direction: for an error such as RMSE,
    /// build it with <c>maximize: false</c>.</para>
    /// </remarks>
    public ITrialPruner<T>? Pruner { get; set; }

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
