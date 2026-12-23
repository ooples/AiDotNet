using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the TimesNet model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TimesNet transforms 1D time series into 2D tensors based on discovered periods,
/// then applies 2D convolutions to capture both intra-period and inter-period variations.
/// </para>
/// <para>
/// <b>For Beginners:</b> These options control how the TimesNet model behaves:
///
/// Key settings:
/// - <b>TopK:</b> How many dominant periods to discover from the data
/// - <b>NumLayers:</b> How deep the network is
/// - <b>ConvKernelSize:</b> Size of the 2D convolution kernels
/// - <b>ModelDimension:</b> Size of internal representations
///
/// TimesNet is particularly good at capturing periodic patterns (daily, weekly, seasonal)
/// that are common in financial time series.
/// </para>
/// <para>
/// <b>Reference:</b> Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General
/// Time Series Analysis", ICLR 2023. https://arxiv.org/abs/2210.02186
/// </para>
/// </remarks>
public class TimesNetOptions<T> : ModelOptions
{
    #region Model Architecture

    /// <summary>Gets or sets how many of the strongest periods each TimesBlock folds the series by.</summary>
    /// <value>5 by default. At most (<see cref="SequenceLength"/> + <see cref="PredictionHorizon"/>) / 2.</value>
    [PaperDefault(5, Source = "Wu et al. 2023, Table 7, long-term forecasting")]
    public int TopK { get; set; } = 5;

    /// <summary>Gets or sets the number of TimesBlocks.</summary>
    /// <value>2 by default.</value>
    [PaperDefault(2, Source = "Wu et al. 2023, Table 7, long-term forecasting")]
    public int NumLayers { get; set; } = 2;

    /// <summary>Gets or sets the width of the embedding.</summary>
    /// <value>
    /// Null (the default) follows the paper: the smallest power of 2 that is at least <see cref="NumFeatures"/>, kept between 32 and 512.
    /// </value>
    public int? ModelDimension { get; set; }

    /// <summary>Gets or sets the channels between the two inception blocks of a TimesBlock.</summary>
    /// <value>Null (the default) uses the width of the embedding, as the official scripts do on most datasets.</value>
    public int? FeedForwardDimension { get; set; }

    /// <summary>Gets or sets the largest kernel of an inception block, which averages the kernels 1, 3, 5 and so on up to it.</summary>
    /// <value>11 by default, which gives the official six kernels. It must be odd.</value>
    [PaperDefault(11, Source = "thuml/Time-Series-Library run.py, --num_kernels 6: the kernels 1, 3, 5, 7, 9 and 11")]
    public int ConvKernelSize { get; set; } = 11;

    /// <summary>The width of the embedding in use.</summary>
    internal int EffectiveModelDimension
    {
        get
        {
            if (ModelDimension is int own) return own;
            int width = 32;
            while (width < NumFeatures && width < 512) width *= 2;
            return width;
        }
    }

    #endregion

    #region Regularization

    /// <summary>Gets or sets the dropout after the embedding.</summary>
    /// <value>0.1 by default.</value>
    [PaperDefault(0.1, Source = "thuml/Time-Series-Library run.py, --dropout")]
    public double Dropout { get; set; } = 0.1;

    #endregion

    #region Normalization

    /// <summary>Gets or sets whether each window is standardized per variable before the network, and the forecast scaled back.</summary>
    /// <value>True by default, as in the official code.</value>
    public bool UseInstanceNormalization { get; set; } = true;

    #endregion

    #region Training Configuration

    /// <summary>Gets or sets the loss function for training.</summary>
    /// <value>Null (the default) uses the mean squared error.</value>
    public ILossFunction<T>? LossFunction { get; set; }

    /// <summary>Gets or sets the learning rate of the first epoch. It is halved after every epoch.</summary>
    /// <value>0.0001 by default.</value>
    [PaperDefault(1e-4, Source = "Wu et al. 2023, Table 7, long-term forecasting")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets how many times training goes over the data.</summary>
    /// <value>10 by default.</value>
    [PaperDefault(10, Source = "Wu et al. 2023, Table 7, long-term forecasting")]
    public int Epochs { get; set; } = 10;

    /// <summary>Gets or sets the number of windows per training step.</summary>
    /// <value>32 by default.</value>
    [PaperDefault(32, Source = "Wu et al. 2023, Table 7, long-term forecasting")]
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets the largest norm of the gradients of a step; larger ones are scaled down to it.</summary>
    /// <value>0 (the default) means no clipping, as in the reference trainer. Negative values and NaN are refused.</value>
    public double GradientClipNorm { get; set; }

    #endregion

    #region Input/Output Configuration

    /// <summary>Gets or sets how many past time steps the model reads.</summary>
    /// <value>96 by default.</value>
    [PaperDefault(96, Source = "Wu et al. 2023, Sec. 4.2: the input length is 96 for long-term forecasting")]
    public int SequenceLength { get; set; } = 96;

    /// <summary>Gets or sets how many future time steps the model forecasts.</summary>
    /// <value>96 by default, the shortest horizon of the paper's long-term tables.</value>
    public int PredictionHorizon { get; set; } = 96;

    /// <summary>Gets or sets the number of variables to forecast.</summary>
    /// <value>7 by default.</value>
    public int NumFeatures { get; set; } = 7;

    /// <summary>
    /// Gets or sets how many covariates the input holds after the variables, such as the hour or the day of the week.
    /// </summary>
    /// <value>0 by default.</value>
    /// <remarks>
    /// The input is then <c>[batch, SequenceLength, NumFeatures + NumCovariates]</c>. A linear map adds the covariates to the
    /// embedding, as the reference does with its time features. They are not standardized and get no forecast.
    /// </remarks>
    public int NumCovariates { get; set; }

    #endregion

    #region Validation

    /// <summary>Checks the options.</summary>
    /// <returns>What is wrong, one entry for each problem; empty when the options are valid.</returns>
    public List<string> Validate()
    {
        var errors = new List<string>();

        if (TopK < 1)
            errors.Add("TopK must be at least 1.");
        if (NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (ModelDimension < 1)
            errors.Add("ModelDimension must be at least 1.");
        if (FeedForwardDimension < 1)
            errors.Add("FeedForwardDimension must be at least 1.");
        if (ConvKernelSize < 1 || ConvKernelSize % 2 == 0)
            errors.Add("ConvKernelSize must be at least 1 and odd.");
        if (!(Dropout >= 0.0 && Dropout < 1.0))
            errors.Add("Dropout must be in [0, 1).");
        if (!(LearningRate > 0))
            errors.Add("LearningRate must be positive.");
        if (SequenceLength < 1)
            errors.Add("SequenceLength must be at least 1.");
        if (PredictionHorizon < 1)
            errors.Add("PredictionHorizon must be at least 1.");
        if (TopK > (SequenceLength + PredictionHorizon) / 2)
            errors.Add("TopK must not exceed (SequenceLength + PredictionHorizon) / 2, the number of non-zero frequencies of the series the TimesBlocks see.");
        if (NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");
        if (NumCovariates < 0)
            errors.Add("NumCovariates must not be negative.");
        if (Epochs < 1 || BatchSize < 1)
            errors.Add("Epochs and BatchSize must be at least 1.");
        if (!(GradientClipNorm >= 0))
            errors.Add("GradientClipNorm must be 0 (no clipping) or a positive number.");

        return errors;
    }

    #endregion
}
