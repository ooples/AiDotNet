using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the TSMixer model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TSMixer is an all-MLP architecture for multivariate time series forecasting that
/// achieves state-of-the-art results using only multilayer perceptrons (MLPs) without
/// attention mechanisms.
/// </para>
/// <para>
/// <b>For Beginners:</b> These options control how the TSMixer model behaves:
///
/// Key settings:
/// - <b>NumBlocks:</b> Number of mixer blocks (similar to layers in other models)
/// - <b>FeedForwardDimension:</b> Width of the feature-mixing layer
/// - <b>FeaturesFirst:</b> Whether to mix features before time (affects performance)
/// - <b>UseRevIN:</b> Whether to use reversible instance normalization
///
/// TSMixer is simpler than transformer-based models but can be just as effective.
/// It's faster to train and uses less memory than attention-based approaches.
/// </para>
/// <para>
/// <b>Reference:</b> Chen et al., "TSMixer: An All-MLP Architecture for Time Series
/// Forecasting", TMLR 2023. https://arxiv.org/abs/2303.06053
/// </para>
/// </remarks>
public class TSMixerOptions<T> : ModelOptions
{
    #region Model Architecture

    /// <summary>
    /// Gets or sets the number of mixer blocks.
    /// Default: 2, as in the official code.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each mixer block mixes information across time and features.
    /// More blocks can capture more complex patterns but increase computation.
    /// </para>
    /// </remarks>
    public int NumBlocks { get; set; } = 2;

    /// <summary>
    /// Gets or sets the width of the feature-mixing layer (<c>ff_dim</c> in the official code).
    /// Default: 2048.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This setting wins over <see cref="HiddenDimension"/> and <see cref="FeedForwardExpansion"/>. Set it to 0 to use
    /// their product instead.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each block widens the features to this many values, mixes them and narrows them again.
    /// Larger values can capture more complex patterns but need more memory.
    /// </para>
    /// </remarks>
    public int FeedForwardDimension { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the base width of the feature-mixing layer. Used only when <see cref="FeedForwardDimension"/> is 0:
    /// the width is then HiddenDimension x <see cref="FeedForwardExpansion"/>.
    /// Default: 64.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This and the expansion factor are another way to choose the width of the feature-mixing
    /// layer. The official code sets that width directly, through <see cref="FeedForwardDimension"/>.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Read only when FeedForwardDimension is 0, the explicit width the official code sets; TSMixerOfficialNetworkTests covers that case.")]
    public int HiddenDimension { get; set; } = 64;

    /// <summary>
    /// Gets or sets the factor <see cref="HiddenDimension"/> is multiplied by. Used only when
    /// <see cref="FeedForwardDimension"/> is 0.
    /// Default: 2.0.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With a HiddenDimension of 64 and a factor of 2, the feature-mixing layer has 128 values.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Read only when FeedForwardDimension is 0, the explicit width the official code sets; TSMixerOfficialNetworkTests covers that case.")]
    public double FeedForwardExpansion { get; set; } = 2.0;

    /// <summary>The width of the feature-mixing layer these options describe.</summary>
    internal int EffectiveFeedForwardDimension =>
        FeedForwardDimension > 0 ? FeedForwardDimension : (int)(HiddenDimension * FeedForwardExpansion);

    /// <summary>
    /// Gets or sets whether each block mixes the features before the time steps.
    /// Default: false (time first), as in the paper.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A block has two parts: one looks across time, one across the features. This setting swaps
    /// their order. The paper looks across time first.
    /// </para>
    /// </remarks>
    public bool FeaturesFirst { get; set; } = false;

    #endregion

    #region Regularization

    /// <summary>
    /// Gets or sets the dropout rate.
    /// Default: 0.05, as in the official code.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Dropout randomly zeros out a fraction of neurons during training,
    /// helping prevent overfitting.
    /// </para>
    /// </remarks>
    public double Dropout { get; set; } = 0.05;

    #endregion

    #region Normalization

    /// <summary>
    /// Gets or sets whether to use reversible instance normalization (RevIN).
    /// Default: true.
    /// </summary>
    /// <remarks>
    /// <para>
    /// RevIN normalizes each instance and then reverses the normalization on the output.
    /// This helps the model handle different scales across time series.
    /// </para>
    /// </remarks>
    public bool UseRevIN { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the model forecasts a negative binomial distribution instead of single values.
    /// Default: false.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Off, TSMixer gives point forecasts trained with <c>LossFunction</c>, and quantile requests are refused. On, it
    /// outputs the parameters of a negative binomial distribution per step and feature, trains on that distribution's
    /// likelihood (Chen et al. 2023, Section 4.2 and the M5 experiments), returns its mean as the point forecast and
    /// answers any quantile.
    /// </para>
    /// <para>
    /// The input is then divided by each series' mean, as in the paper's M5 setup, instead of being normalized by
    /// RevIN, so <c>UseRevIN</c> has no effect. Training targets must be counts: whole numbers of at least 0.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Turn this on to forecast counts, such as units sold per day, when you need a range and not
    /// just one number. Leave it off for measurements that can be negative or fractional.
    /// </para>
    /// </remarks>
    public bool UseNegativeBinomialOutput { get; set; } = false;

    /// <summary>
    /// Gets or sets whether a gain and an offset per feature are learned after RevIN's scaling, and undone on the
    /// forecast. Used only with <see cref="UseRevIN"/>.
    /// Default: true, as in the official code.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN brings every feature to the same scale. This lets the model learn that some features
    /// deserve a larger or smaller scale than others.
    /// </para>
    /// </remarks>
    public bool UseAffineRevIN { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the blocks use batch normalization (true) or layer normalization (false). Both normalize
    /// over the time steps and the features together.
    /// Default: true, as in the official code (<c>norm_type = 'B'</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Batch normalization compares each value with the same value of the other windows in the
    /// training batch, so it needs batches of several windows. Choose layer normalization to train with a batch size of 1.
    /// </para>
    /// </remarks>
    public bool UseBatchNorm { get; set; } = true;

    #endregion

    #region Training Configuration

    /// <summary>
    /// Gets or sets the loss function for training.
    /// Default: null (uses MSE loss).
    /// </summary>
    public ILossFunction<T>? LossFunction { get; set; }

    /// <summary>
    /// Gets or sets the learning rate.
    /// Default: 0.0001.
    /// </summary>
    public double LearningRate { get; set; } = 0.0001;

    #endregion

    #region Input/Output Configuration

    /// <summary>
    /// Gets or sets the input sequence length.
    /// Default: 96.
    /// </summary>
    public int SequenceLength { get; set; } = 96;

    /// <summary>
    /// Gets or sets the prediction horizon.
    /// Default: 24.
    /// </summary>
    public int PredictionHorizon { get; set; } = 24;

    /// <summary>
    /// Gets or sets the number of input features.
    /// Default: 7.
    /// </summary>
    public int NumFeatures { get; set; } = 7;

    #endregion

    #region Validation

    /// <summary>
    /// Validates the options and returns any validation errors.
    /// </summary>
    /// <returns>List of validation error messages, empty if valid.</returns>
    public List<string> Validate()
    {
        var errors = new List<string>();

        if (NumBlocks < 1)
            errors.Add("NumBlocks must be at least 1.");
        if (FeedForwardDimension < 0)
            errors.Add("FeedForwardDimension must be at least 1, or 0 to use HiddenDimension x FeedForwardExpansion.");
        if (HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (!(FeedForwardExpansion > 0) || double.IsInfinity(FeedForwardExpansion))
            errors.Add("FeedForwardExpansion must be positive.");
        else if (FeedForwardDimension == 0 && HiddenDimension * FeedForwardExpansion < 1)
            errors.Add("HiddenDimension x FeedForwardExpansion must be at least 1 when FeedForwardDimension is 0.");
        if (Dropout < 0.0 || Dropout >= 1.0)
            errors.Add("Dropout must be in [0, 1).");
        if (LearningRate <= 0)
            errors.Add("LearningRate must be positive.");
        if (SequenceLength < 1)
            errors.Add("SequenceLength must be at least 1.");
        if (PredictionHorizon < 1)
            errors.Add("PredictionHorizon must be at least 1.");
        if (NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");

        return errors;
    }

    #endregion
}
