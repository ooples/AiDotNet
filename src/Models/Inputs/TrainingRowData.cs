namespace AiDotNet.Models.Inputs;

/// <summary>
/// Everything a fit can use besides the features and the targets: weights, starting scores, ranking groups, label
/// bounds and a separate validation set. Every setting is optional.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <typeparam name="TInput">The input type.</typeparam>
/// <typeparam name="TOutput">The target type.</typeparam>
/// <remarks>
/// <para>
/// The per-row settings have one entry per training row, in the order of the rows as you pass them. When the rows are
/// split, shuffled or cross-validated, the entries move with them.
/// </para>
/// <para>
/// Training throws, before it starts, when the model cannot use a setting; none is silently ignored.
/// </para>
/// <para><b>For Beginners:</b> Most models need none of this. The most common use is <see cref="SampleWeights"/>, to
/// make some rows count more than others.</para>
/// </remarks>
public sealed class TrainingRowData<T, TInput, TOutput>
{
    /// <summary>Gets or sets how much each row counts. Null means every row counts once.</summary>
    public Vector<T>? SampleWeights { get; set; }

    /// <summary>
    /// Gets or sets the score boosting starts from for each row, one column per model output. Null lets the model choose.
    /// </summary>
    /// <remarks>The model learns what to add to these scores; it does not store them.</remarks>
    public Matrix<T>? InitialScores { get; set; }

    /// <summary>
    /// Gets or sets the ranking group (query) each row belongs to. Rows of a group are never split between training
    /// and evaluation.
    /// </summary>
    public int[]? QueryGroups { get; set; }

    /// <summary>Gets or sets the lower bound of each row's target, for censored survival times.</summary>
    public Vector<T>? LabelLowerBounds { get; set; }

    /// <summary>
    /// Gets or sets the upper bound of each row's target, for censored survival times. Positive infinity means the
    /// event had not happened yet.
    /// </summary>
    public Vector<T>? LabelUpperBounds { get; set; }

    /// <summary>
    /// Who was treated (causal models) or whose event was observed (survival models), 1 or 0 per row, as given to the
    /// builder's three-argument Build.
    /// </summary>
    internal Vector<int>? Indicators { get; set; }

    /// <summary>Gets or sets the features of a separate validation set, in the same units as the training features.</summary>
    public TInput? ValidationFeatures { get; set; }

    /// <summary>Gets or sets the targets of the separate validation set.</summary>
    public TOutput? ValidationLabels { get; set; }

    /// <summary>Gets or sets the per-row settings of the separate validation set.</summary>
    public TrainingRowData<T, TInput, TOutput>? ValidationRowData { get; set; }
}
