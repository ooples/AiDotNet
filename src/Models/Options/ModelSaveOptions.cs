namespace AiDotNet.Models.Options;

/// <summary>
/// What a saved model file contains beyond the model itself.
/// </summary>
/// <remarks>
/// <para>
/// By default a saved model holds only what prediction needs: the trained model, the preprocessing and postprocessing
/// fitted with it, the selected feature indices and the model's metadata. The rows it was trained and evaluated on are
/// left out, so the file can be handed to someone else without handing them the data, and its size follows the model
/// rather than the dataset.
/// </para>
/// <para><b>For Beginners:</b> Saving a model is like publishing a recipe. By default you publish the recipe only.
/// <see cref="IncludeTrainingData"/> also packs the ingredients you practised with, which helps when debugging a
/// training run and is exactly what you do not want when the data is private.</para>
/// </remarks>
public class ModelSaveOptions
{
    /// <summary>
    /// Gets or sets whether the file also holds the training, validation and test rows with the predictions, error
    /// lists and statistics computed from them, the selected feature columns, and the per-fold cross-validation
    /// results. Default: <c>false</c>.
    /// </summary>
    /// <remarks>
    /// Anyone who can read the file can read those rows. Turn this on only for files that stay where the data is
    /// allowed to be.
    /// </remarks>
    public bool IncludeTrainingData { get; set; }
}
