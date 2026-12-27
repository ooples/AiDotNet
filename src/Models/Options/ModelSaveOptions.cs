namespace AiDotNet.Models.Options;

/// <summary>
/// What a saved model file contains beyond the model itself.
/// </summary>
/// <remarks>
/// <para>
/// By default a saved model holds the trained model, the preprocessing and postprocessing fitted with it, the selected
/// feature indices, the model's metadata and the statistics of its training run. The rows it was trained and evaluated
/// on, and everything with one value per row, are left out, and its size follows the model rather than the dataset.
/// </para>
/// <para>
/// <b>Statistics can reveal single values.</b> The smallest and largest value, the median, the quartiles and the
/// largest error are values of single rows, and with few rows most statistics come close to that. If even those are
/// confidential, do not share the file.
/// </para>
/// <para>
/// <b>Time-series models are the exception.</b> A forecasting model predicts by continuing the series it was fitted
/// on, so a default save of one keeps that series: the target values for a univariate model, the feature matrix for
/// a multivariate one. A saved time-series model therefore discloses the observations it was trained on to anyone
/// who can read the file. Do not share it where those observations may not go.
/// </para>
/// <para>
/// <b>Models that compare new rows with their training rows</b> keep what that comparison needs as well. Causal models
/// that match or weight by propensity score keep the propensity score, treatment and outcome of every training row, but
/// not its covariates. A full Gaussian process keeps its training inputs and targets; a sparse one keeps its inducing
/// points.
/// </para>
/// <para><b>For Beginners:</b> Saving a model is like publishing a recipe. By default you publish the recipe only.
/// <see cref="IncludeTrainingData"/> also packs the ingredients you practised with, which helps when debugging a
/// training run and is exactly what you do not want when the data is private. A forecasting model is different: its
/// history is part of the recipe, so it is always in the file.</para>
/// <para><b>Reference:</b> none. This class configures model persistence; no research publication defines it.</para>
/// </remarks>
public class ModelSaveOptions : ModelOptions
{
    /// <summary>
    /// Creates the default options: a prediction-only save.
    /// </summary>
    public ModelSaveOptions()
    {
    }

    /// <summary>
    /// Creates a copy of another set of save options.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is <c>null</c>.</exception>
    public ModelSaveOptions(ModelSaveOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        IncludeTrainingData = other.IncludeTrainingData;
        MaxRowsForDynamicTimeWarping = other.MaxRowsForDynamicTimeWarping;
    }

    /// <summary>
    /// Gets or sets whether the file also holds the training, validation and test rows and everything with one value
    /// per row: the predictions, the residuals, the selected feature columns, and the values and row numbers of the
    /// cross-validation folds.
    /// </summary>
    /// <value><c>true</c> to include them; <c>false</c> (the default) for a file without them.</value>
    /// <remarks>
    /// <para>
    /// The rows that the model itself holds are included too, such as those of a clustering model, whose own
    /// <c>SaveTrainingRows</c> option is for saving that model without a result.
    /// </para>
    /// <para>
    /// Anyone who can read the file can read those rows. Turn this on only for files that stay where the data is
    /// allowed to be.
    /// </para>
    /// <para>
    /// In a result loaded from a file without them, reading one of these values throws an
    /// <see cref="InvalidOperationException"/> that names this setting. The statistics are available either way.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this off to share or deploy a model. Turn it on when you want to reopen a
    /// training run later and look at exactly what it was trained and tested on.</para>
    /// </remarks>
    public bool IncludeTrainingData { get; set; }

    private int _maxRowsForDynamicTimeWarping = AiDotNet.Statistics.PairwiseStatisticLimit.Default;

    /// <summary>
    /// Gets or sets up to how many rows a save calculates the dynamic time warping distance between the targets and the
    /// predictions, if nobody has read it before.
    /// </summary>
    /// <value>
    /// The default is 2000 rows per dataset. 0 saves the distance only if it was read before; <see cref="int.MaxValue"/>
    /// always calculates it.
    /// </value>
    /// <remarks>
    /// <para>
    /// This distance is the only statistic whose cost grows with the square of the number of rows: 100,000 rows take
    /// 2,500 times as long as 2,000. When a file does not have it, reading it from the loaded result throws an
    /// <see cref="InvalidOperationException"/> that names this setting. All other statistics are always saved.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this as it is unless you want this one statistic from a saved result with
    /// many rows, and can wait longer for the save.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    public int MaxRowsForDynamicTimeWarping
    {
        get => _maxRowsForDynamicTimeWarping;
        set => _maxRowsForDynamicTimeWarping = value >= 0
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "The number of rows cannot be negative.");
    }
}
