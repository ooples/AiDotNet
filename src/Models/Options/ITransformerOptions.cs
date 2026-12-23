using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the iTransformer (Inverted Transformer) model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// iTransformer inverts the traditional transformer approach by treating each variable (channel)
/// as a token instead of each time step. This allows the model to learn cross-variable dependencies
/// more effectively.
/// </para>
/// <para>
/// <b>For Beginners:</b> Traditional transformers process time series by treating each time step
/// as a "word" (token). iTransformer flips this - it treats each variable (like price, volume, etc.)
/// as a token. This helps the model learn how different variables relate to each other.
///
/// Key settings:
/// - <b>NumLayers:</b> How many transformer layers to stack. More layers = more capacity.
/// - <b>NumHeads:</b> Number of attention heads. Each head learns different relationships.
/// - <b>ModelDimension:</b> Size of internal representations. Larger = more expressive.
/// - <b>UseChannelAttention:</b> If true, applies attention across channels (the key innovation).
///
/// The defaults are those of the official code.
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting",
/// ICLR 2024. https://arxiv.org/abs/2310.06625
/// </para>
/// </remarks>
public class ITransformerOptions<T> : ModelOptions
{
    #region Model Architecture

    /// <summary>Gets or sets the number of encoder blocks.</summary>
    /// <value>2 by default; the paper tries 2, 3 and 4.</value>
    [PaperDefault(2, Source = "thuml/iTransformer run.py, --e_layers")]
    public int NumLayers { get; set; } = 2;

    /// <summary>Gets or sets the number of attention heads.</summary>
    /// <value>8 by default. It must divide <see cref="ModelDimension"/>.</value>
    [PaperDefault(8, Source = "thuml/iTransformer run.py, --n_heads")]
    public int NumHeads { get; set; } = 8;

    /// <summary>Gets or sets the size of the token of each variable.</summary>
    /// <value>512 by default; the paper also uses 256.</value>
    [PaperDefault(512, Source = "thuml/iTransformer run.py, --d_model")]
    public int ModelDimension { get; set; } = 512;

    /// <summary>Gets or sets the hidden width of the feed-forward network in each block.</summary>
    /// <value>2048 by default. The official scripts for the paper's tables set 512 on most datasets.</value>
    [PaperDefault(2048, Source = "thuml/iTransformer run.py, --d_ff")]
    public int FeedForwardDimension { get; set; } = 2048;

    #endregion

    #region Attention Configuration

    /// <summary>Gets or sets whether the variables attend to each other.</summary>
    /// <value>True by default. False forecasts each variable from its own history alone, as in the paper's ablation.</value>
    public bool UseChannelAttention { get; set; } = true;

    /// <summary>Gets or sets the dropout of the attention weights.</summary>
    /// <value>Null (the default) uses <see cref="Dropout"/>, as the reference does.</value>
    public double? AttentionDropout { get; set; }

    /// <summary>Gets or sets the activation of the feed-forward network in each block: GELU or ReLU.</summary>
    /// <value>GELU by default, in its exact form.</value>
    [PaperDefault(ActivationFunction.GELU, Source = "thuml/iTransformer run.py, --activation gelu")]
    public ActivationFunction FeedForwardActivation { get; set; } = ActivationFunction.GELU;

    #endregion

    #region Regularization

    /// <summary>
    /// Gets or sets the dropout after the token embedding and after the attention, activation and feed-forward network of each block.
    /// </summary>
    /// <value>0.1 by default.</value>
    [PaperDefault(0.1, Source = "thuml/iTransformer run.py, --dropout")]
    public double Dropout { get; set; } = 0.1;

    #endregion

    #region Normalization

    /// <summary>
    /// Gets or sets whether each window is standardized per variable before the network, and the forecast scaled back.
    /// </summary>
    /// <value>True by default.</value>
    [PaperDefault(true, Source = "thuml/iTransformer run.py, --use_norm")]
    public bool UseInstanceNormalization { get; set; } = true;

    /// <summary>Gets or sets whether a block normalizes before the attention and the feed-forward network.</summary>
    /// <value>False (the default) normalizes after them, as the reference does. True often trains deeper networks better.</value>
    public bool UsePreNorm { get; set; } = false;

    #endregion

    #region Training Configuration

    /// <summary>
    /// Gets or sets the loss function for training.
    /// Default: null (uses MSE loss).
    /// </summary>
    public ILossFunction<T>? LossFunction { get; set; }

    /// <summary>Gets or sets the learning rate of the first epoch. It is halved after every epoch.</summary>
    /// <value>0.0001 by default; the paper searches among 0.001, 0.0005 and 0.0001.</value>
    [PaperDefault(1e-4, Source = "thuml/iTransformer run.py, --learning_rate")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets how many times training goes over the data.</summary>
    /// <value>10 by default, as in the paper.</value>
    [PaperDefault(10, Source = "Liu et al. 2024, App. A.2: 10 epochs")]
    public int Epochs { get; set; } = 10;

    /// <summary>Gets or sets the number of windows per training step.</summary>
    /// <value>32 by default, as in the paper.</value>
    [PaperDefault(32, Source = "Liu et al. 2024, App. A.2: batch size 32")]
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets the largest norm of the gradients of a step; larger ones are scaled down to it.</summary>
    /// <value>0 (the default) means no clipping, as in the reference trainer. Negative values and NaN are refused.</value>
    public double GradientClipNorm { get; set; }

    #endregion

    #region Input/Output Configuration

    /// <summary>
    /// Gets or sets the input sequence length.
    /// Default: 96.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many historical time steps the model looks at.
    /// For hourly data, 96 means looking at the last 4 days of history.
    /// </para>
    /// </remarks>
    public int SequenceLength { get; set; } = 96;

    /// <summary>
    /// Gets or sets the prediction horizon.
    /// Default: 96.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many future time steps to predict.
    /// iTransformer can handle longer horizons than patch-based models.
    /// </para>
    /// </remarks>
    public int PredictionHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the number of input features (variables/channels).
    /// Default: 7.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The number of different variables in your time series.
    /// For stock data, this might be Open, High, Low, Close, Volume, and derived indicators.
    /// In iTransformer, each feature becomes a token that attends to other features.
    /// </para>
    /// </remarks>
    public int NumFeatures { get; set; } = 7;

    /// <summary>
    /// Gets or sets how many covariates the input holds after the variables, such as the hour or the day of the week.
    /// </summary>
    /// <value>0 by default.</value>
    /// <remarks>
    /// The input is then <c>[batch, SequenceLength, NumFeatures + NumCovariates]</c>. Each covariate is one more token the
    /// variables attend to. It is not standardized and gets no forecast.
    /// </remarks>
    public int NumCovariates { get; set; }

    #endregion

    #region Validation

    /// <summary>
    /// Validates the options and returns any validation errors.
    /// </summary>
    /// <returns>List of validation error messages, empty if valid.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method checks that all your configuration settings are valid
    /// before creating the model. It catches common mistakes like setting dimensions to zero
    /// or using incompatible values.
    /// </para>
    /// </remarks>
    public List<string> Validate()
    {
        var errors = new List<string>();

        if (NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (NumHeads < 1)
            errors.Add("NumHeads must be at least 1.");
        if (ModelDimension < 1)
            errors.Add("ModelDimension must be at least 1.");
        if (NumHeads >= 1 && ModelDimension % NumHeads != 0)
            errors.Add("ModelDimension must be divisible by NumHeads.");
        if (FeedForwardDimension < 1)
            errors.Add("FeedForwardDimension must be at least 1.");
        if (Dropout < 0.0 || Dropout >= 1.0)
            errors.Add("Dropout must be in [0, 1).");
        if (AttentionDropout is < 0.0 or >= 1.0)
            errors.Add("AttentionDropout must be in [0, 1).");
        if (LearningRate <= 0)
            errors.Add("LearningRate must be positive.");
        if (SequenceLength < 1)
            errors.Add("SequenceLength must be at least 1.");
        if (PredictionHorizon < 1)
            errors.Add("PredictionHorizon must be at least 1.");
        if (NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");

        if (NumCovariates < 0)
            errors.Add("NumCovariates must not be negative.");
        if (Epochs < 1 || BatchSize < 1)
            errors.Add("Epochs and BatchSize must be at least 1.");
        if (!(GradientClipNorm >= 0))
            errors.Add("GradientClipNorm must be 0 (no clipping) or a positive number.");
        if (FeedForwardActivation is not (ActivationFunction.GELU or ActivationFunction.ReLU))
            errors.Add("FeedForwardActivation must be GELU or ReLU.");

        return errors;
    }

    #endregion
}
