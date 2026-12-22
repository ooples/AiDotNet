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
}
