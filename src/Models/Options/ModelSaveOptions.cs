namespace AiDotNet.Models.Options;

/// <summary>
/// What a saved model file contains beyond the model itself.
/// </summary>
/// <remarks>
/// <para>
/// By default a saved model holds only what prediction needs: the trained model, the preprocessing and postprocessing
/// fitted with it, the selected feature indices and the model's metadata. The rows it was trained and evaluated on are
/// left out, and its size follows the model rather than the dataset.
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
    /// Gets or sets whether the file also holds the training, validation and test rows with the predictions, error
    /// lists and statistics computed from them, the selected feature columns, and the per-fold cross-validation
    /// results.
    /// </summary>
    /// <value><c>true</c> to include them; <c>false</c> (the default) for a prediction-only file.</value>
    /// <remarks>
    /// <para>
    /// Anyone who can read the file can read those rows. Turn this on only for files that stay where the data is
    /// allowed to be.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this off to share or deploy a model. Turn it on when you want to reopen a
    /// training run later and look at exactly what it was trained and tested on.</para>
    /// </remarks>
    public bool IncludeTrainingData { get; set; }
}
