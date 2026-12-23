using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the FEDformer (Frequency Enhanced Decomposed Transformer) model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// FEDformer achieves linear complexity by performing attention in the frequency domain
/// using Fourier or Wavelet transforms. It also uses seasonal-trend decomposition for
/// better interpretability.
/// </para>
/// <para>
/// <b>For Beginners:</b> FEDformer is like listening to music - instead of processing each
/// sound wave individually (time domain), it analyzes the frequencies (like bass and treble).
/// This makes it much faster while still capturing important patterns.
///
/// Key innovations:
/// - <b>Frequency Attention:</b> Computes attention in frequency domain (O(n) vs O(n²))
/// - <b>Decomposition:</b> Separates trend (overall direction) from seasonal (repeating patterns)
/// - <b>Random Selection:</b> Randomly samples frequencies for efficiency
///
/// Default values are from the original FEDformer paper and work well for most datasets.
/// </para>
/// <para>
/// <b>Reference:</b> Zhou et al., "FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting",
/// ICML 2022. https://arxiv.org/abs/2201.12740
/// </para>
/// </remarks>
public class FEDformerOptions<T> : ModelOptions
{
    /// <summary>
    /// Creates a new instance with default values.
    /// </summary>
    public FEDformerOptions() { }

    /// <summary>
    /// Creates a copy of the specified options.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    public FEDformerOptions(FEDformerOptions<T> other)
    {
        if (other == null) throw new ArgumentNullException(nameof(other));
        // Seed is declared on ModelOptions rather than in this file, so it is copied explicitly: losing it on a clone
        // silently changes deterministic initialization.
        Seed = other.Seed;
        NumEncoderLayers = other.NumEncoderLayers;
        NumDecoderLayers = other.NumDecoderLayers;
        ModelDimension = other.ModelDimension;
        NumHeads = other.NumHeads;
        FeedForwardDimension = other.FeedForwardDimension;
        AttentionType = other.AttentionType;
        NumModes = other.NumModes;
        ModeSelection = other.ModeSelection;
        ModeSelectionSeed = other.ModeSelectionSeed;
        CrossActivation = other.CrossActivation;
        WaveletBasis = other.WaveletBasis;
        WaveletOrder = other.WaveletOrder;
        WaveletChannels = other.WaveletChannels;
        WaveletCrossChannels = other.WaveletCrossChannels;
        WaveletModes = other.WaveletModes;
        WaveletSkippedLevels = other.WaveletSkippedLevels;
        MovingAverageKernels = (int[])other.MovingAverageKernels.Clone();
        FeedForwardActivation = other.FeedForwardActivation;
        Dropout = other.Dropout;
        UseInstanceNormalization = other.UseInstanceNormalization;
        LossFunction = other.LossFunction;
        LearningRate = other.LearningRate;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
        GradientClipNorm = other.GradientClipNorm;
        SequenceLength = other.SequenceLength;
        LabelLength = other.LabelLength;
        PredictionHorizon = other.PredictionHorizon;
        NumFeatures = other.NumFeatures;
        NumCovariates = other.NumCovariates;
    }

    #region Model Architecture

    /// <summary>
    /// Gets or sets the number of encoder layers.
    /// Default: 2.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Encoder layers process the input sequence to understand patterns.
    /// More layers = more capacity to learn complex patterns, but slower training.
    /// </para>
    /// </remarks>
    [PaperDefault(2, Source = "MAZiqing/FEDformer run.py, --e_layers")]
    public int NumEncoderLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of decoder layers.
    /// Default: 1.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Decoder layers generate the predictions. FEDformer uses fewer
    /// decoder layers than encoder layers because the decomposition already simplifies the task.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "MAZiqing/FEDformer run.py, --d_layers")]
    public int NumDecoderLayers { get; set; } = 1;

    /// <summary>
    /// Gets or sets the model dimension.
    /// Default: 512.
    /// </summary>
    [PaperDefault(512, Source = "MAZiqing/FEDformer run.py, --d_model")]
    public int ModelDimension { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// Default: 8.
    /// </summary>
    [PaperDefault(8, Source = "MAZiqing/FEDformer run.py, --n_heads")]
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the feedforward dimension.
    /// Default: 2048.
    /// </summary>
    [PaperDefault(2048, Source = "MAZiqing/FEDformer run.py, --d_ff")]
    public int FeedForwardDimension { get; set; } = 2048;

    #endregion

    #region Frequency Attention Configuration

    /// <summary>
    /// Gets or sets the frequency attention type.
    /// Default: Fourier.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> FEDformer can use two types of frequency transforms:
    /// - <b>Fourier:</b> Classic frequency analysis, good for periodic patterns
    /// - <b>Wavelet:</b> Better for patterns that change over time (localized frequency)
    /// </para>
    /// </remarks>
    [PaperDefault(FrequencyAttentionType.Fourier, Source = "MAZiqing/FEDformer run.py, --version Fourier")]
    public FrequencyAttentionType AttentionType { get; set; } = FrequencyAttentionType.Fourier;

    /// <summary>
    /// Gets or sets the number of frequency modes to keep.
    /// Default: 64.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Instead of using all frequencies, FEDformer randomly selects
    /// a subset. This makes computation faster while keeping the most important information.
    /// Think of it like compressing music - you keep the frequencies humans can hear best.
    /// </para>
    /// </remarks>
    [PaperDefault(64, Source = "MAZiqing/FEDformer run.py, --modes")]
    public int NumModes { get; set; } = 64;

    /// <summary>
    /// Gets or sets how the frequency modes are chosen.
    /// Default: <see cref="FourierModeSelection.Random"/>, the paper's choice.
    /// </summary>
    /// <value>The rule that picks which <see cref="NumModes"/> frequencies each Fourier block keeps.</value>
    /// <remarks>
    /// <para>
    /// Zhou et al. (Sec. 3.2) select the modes at random once, when the model is built: random selection keeps some
    /// high frequencies that a low-pass choice would drop. <see cref="FourierModeSelection.Lowest"/> keeps the lowest
    /// <see cref="NumModes"/> frequencies instead.
    /// </para>
    /// <para><b>For Beginners:</b> FEDformer looks at only some of a series' frequencies. Random (the default, as in
    /// the paper) mixes slow and fast ones, which tends to keep more of the series' structure; Lowest keeps only the
    /// slow, smooth ones.</para>
    /// </remarks>
    public FourierModeSelection ModeSelection { get; set; } = FourierModeSelection.Random;

    /// <summary>
    /// Gets or sets the seed of the random mode selection.
    /// Default: 0.
    /// </summary>
    /// <value>The seed that fixes which frequencies <see cref="FourierModeSelection.Random"/> picks.</value>
    /// <remarks>
    /// <para>
    /// The selected modes are part of the network, like its weights, so they come from this seed rather than from the
    /// run's randomness: a copy or a reloaded model reads the same frequencies.
    /// </para>
    /// <para><b>For Beginners:</b> Two models with the same seed look at the same frequencies, so their weights mean
    /// the same thing; change it to try another random choice of frequencies.</para>
    /// </remarks>
    public int ModeSelectionSeed { get; set; } = 0;

    /// <summary>Gets or sets the window sizes, in steps, of the moving averages that split the trend from the season.</summary>
    /// <value>One window of 24 steps by default, as the reference code's run.py.</value>
    /// <remarks>
    /// <para>
    /// With several sizes, every decomposition averages their trends with weights it learns from the data (the paper's
    /// mixture-of-experts decomposition, section 3.4).
    /// </para>
    /// <para><b>For Beginners:</b> A larger window gives a smoother trend and leaves more to the seasonal part.</para>
    /// </remarks>
    public int[] MovingAverageKernels { get; set; } = { 24 };

    /// <summary>Gets or sets how the frequency-enhanced attention of the decoder turns similarities into weights.</summary>
    /// <value><see cref="FrequencyCrossActivation.Tanh"/> by default.</value>
    [PaperDefault(FrequencyCrossActivation.Tanh, Source = "MAZiqing/FEDformer run.py, --cross_activation")]
    public FrequencyCrossActivation CrossActivation { get; set; } = FrequencyCrossActivation.Tanh;

    /// <summary>Gets or sets the polynomials of the wavelet version.</summary>
    /// <value><see cref="MultiwaveletBasis.Legendre"/> by default.</value>
    [PaperDefault(MultiwaveletBasis.Legendre, Source = "MAZiqing/FEDformer run.py, --base")]
    public MultiwaveletBasis WaveletBasis { get; set; } = MultiwaveletBasis.Legendre;

    /// <summary>Gets or sets how many polynomials describe the signal in each interval of the wavelet version.</summary>
    /// <value>8 by default.</value>
    [PaperDefault(8, Source = "MAZiqing/FEDformer MultiWaveletCorrelation.py, k=8")]
    public int WaveletOrder { get; set; } = 8;

    /// <summary>Gets or sets the channels of the wavelet version's encoder and decoder blocks.</summary>
    /// <value>128 by default. Each block has six matrices of (channels · order)² values for every mode, so this sets its size.</value>
    [PaperDefault(128, Source = "MAZiqing/FEDformer MultiWaveletCorrelation.py, MultiWaveletTransform c=128")]
    public int WaveletChannels { get; set; } = 128;

    /// <summary>Gets or sets the channels of the wavelet version's attention between decoder and encoder.</summary>
    /// <value>64 by default.</value>
    [PaperDefault(64, Source = "MAZiqing/FEDformer MultiWaveletCorrelation.py, MultiWaveletCross c=64")]
    public int WaveletCrossChannels { get; set; } = 64;

    /// <summary>Gets or sets how many of the lowest frequencies the wavelet version's blocks learn a matrix for.</summary>
    /// <value>16 by default. The attention between decoder and encoder uses <see cref="NumModes"/>.</value>
    [PaperDefault(16, Source = "MAZiqing/FEDformer MultiWaveletCorrelation.py, alpha=16")]
    public int WaveletModes { get; set; } = 16;

    /// <summary>Gets or sets how many of the coarsest levels the wavelet version's blocks do not decompose into.</summary>
    /// <value>3 by default. 0 decomposes all the way down.</value>
    [PaperDefault(3, Source = "MAZiqing/FEDformer run.py, --L 3")]
    public int WaveletSkippedLevels { get; set; } = 3;

    /// <summary>Gets or sets the activation of the feed-forward network in each layer: GELU or ReLU.</summary>
    /// <value>GELU by default, in its exact form.</value>
    [PaperDefault(ActivationFunction.GELU, Source = "MAZiqing/FEDformer run.py, --activation gelu")]
    public ActivationFunction FeedForwardActivation { get; set; } = ActivationFunction.GELU;

    #endregion

    #region Regularization

    /// <summary>
    /// Gets or sets the dropout rate.
    /// Default: 0.05.
    /// </summary>
    [PaperDefault(0.05, Source = "MAZiqing/FEDformer run.py, --dropout")]
    public double Dropout { get; set; } = 0.05;

    #endregion

    #region Normalization

    /// <summary>
    /// Gets or sets whether to wrap the network in instance normalization (RevIN, Kim et al. 2022).
    /// Default: false: FEDformer (Zhou et al. 2022) has none; its decomposition handles the level.
    /// </summary>
    public bool UseInstanceNormalization { get; set; } = false;

    #endregion

    #region Training Configuration

    /// <summary>
    /// Gets or sets the loss function for training.
    /// Default: null (uses MSE loss).
    /// </summary>
    public ILossFunction<T>? LossFunction { get; set; }

    /// <summary>Gets or sets the learning rate of the first epoch. It is halved after every epoch.</summary>
    /// <value>0.0001 by default.</value>
    [PaperDefault(0.0001, Source = "MAZiqing/FEDformer run.py, --learning_rate")]
    public double LearningRate { get; set; } = 0.0001;

    /// <summary>Gets or sets how many times training goes over the data.</summary>
    /// <value>10 by default.</value>
    [PaperDefault(10, Source = "MAZiqing/FEDformer run.py, --train_epochs")]
    public int Epochs { get; set; } = 10;

    /// <summary>Gets or sets the number of windows per training step.</summary>
    /// <value>32 by default.</value>
    [PaperDefault(32, Source = "MAZiqing/FEDformer run.py, --batch_size")]
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets the largest norm of the gradients of a step; larger ones are scaled down to it.</summary>
    /// <value>0 (the default) means no clipping, as in the reference trainer. Negative values and NaN are refused.</value>
    public double GradientClipNorm { get; set; }

    #endregion

    #region Input/Output Configuration

    /// <summary>
    /// Gets or sets the input sequence length (lookback window).
    /// Default: 96.
    /// </summary>
    [PaperDefault(96, Source = "MAZiqing/FEDformer run.py, --seq_len")]
    public int SequenceLength { get; set; } = 96;

    /// <summary>
    /// Gets or sets the label length (overlap between input and prediction).
    /// Default: 48.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> FEDformer uses an encoder-decoder architecture where the decoder
    /// sees some of the input sequence. LabelLength determines how much overlap there is.
    /// This helps the decoder have context for generating predictions.
    /// </para>
    /// </remarks>
    [PaperDefault(48, Source = "MAZiqing/FEDformer run.py, --label_len")]
    public int LabelLength { get; set; } = 48;

    /// <summary>
    /// Gets or sets the prediction horizon.
    /// Default: 96.
    /// </summary>
    [PaperDefault(96, Source = "MAZiqing/FEDformer run.py, --pred_len")]
    public int PredictionHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the number of input features.
    /// Default: 7.
    /// </summary>
    public int NumFeatures { get; set; } = 7;

    /// <summary>
    /// Gets or sets how many covariates the input holds after the variables, such as the hour or the day of the week.
    /// </summary>
    /// <value>0 by default: the variables alone.</value>
    /// <remarks>
    /// The covariates must be known ahead: the input is then
    /// <c>[batch, SequenceLength + PredictionHorizon, NumFeatures + NumCovariates]</c>, the history followed by the steps to
    /// forecast. The variables' values in the steps to forecast are not read. A linear map adds the covariates to the
    /// embedding of encoder and decoder, as the reference does with its calendar features.
    /// </remarks>
    public int NumCovariates { get; set; }

    #endregion

    #region Validation

    /// <summary>The settings the network is built from; throws when they do not fit together.</summary>
    internal AiDotNet.Finance.Forecasting.Transformers.FedformerConfig NetworkConfig()
    {
        var errors = Validate();
        if (errors.Count > 0) throw new ArgumentException(string.Join(" ", errors));
        return new AiDotNet.Finance.Forecasting.Transformers.FedformerConfig
        {
            SequenceLength = SequenceLength,
            LabelLength = LabelLength,
            PredictionHorizon = PredictionHorizon,
            NumFeatures = NumFeatures,
            NumCovariates = NumCovariates,
            ModelDimension = ModelDimension,
            NumHeads = NumHeads,
            FeedForwardDimension = FeedForwardDimension,
            NumEncoderLayers = NumEncoderLayers,
            NumDecoderLayers = NumDecoderLayers,
            AttentionType = AttentionType,
            NumModes = NumModes,
            ModeSelection = ModeSelection,
            ModeSelectionSeed = ModeSelectionSeed,
            CrossActivation = CrossActivation,
            WaveletBasis = WaveletBasis,
            WaveletOrder = WaveletOrder,
            WaveletChannels = WaveletChannels,
            WaveletCrossChannels = WaveletCrossChannels,
            WaveletModes = WaveletModes,
            WaveletSkippedLevels = WaveletSkippedLevels,
            FeedForwardActivation = FeedForwardActivation,
            Dropout = Dropout,
        };
    }

    /// <summary>
    /// Validates the options and returns any validation errors.
    /// </summary>
    /// <returns>List of validation error messages, empty if valid.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method checks your configuration before creating the model,
    /// catching common mistakes early.
    /// </para>
    /// </remarks>
    public List<string> Validate()
    {
        var errors = new List<string>();

        if (NumEncoderLayers < 1)
            errors.Add("NumEncoderLayers must be at least 1.");
        if (NumDecoderLayers < 1)
            errors.Add("NumDecoderLayers must be at least 1.");
        if (ModelDimension < 1)
            errors.Add("ModelDimension must be at least 1.");
        if (NumHeads < 1)
            errors.Add("NumHeads must be at least 1.");
        if (NumHeads >= 1 && ModelDimension % NumHeads != 0)
            errors.Add("ModelDimension must be divisible by NumHeads.");
        if (FeedForwardDimension < 1)
            errors.Add("FeedForwardDimension must be at least 1.");
        if (NumModes < 1)
            errors.Add("NumModes must be at least 1.");
        if (MovingAverageKernels is not { Length: > 0 } || MovingAverageKernels.Any(kernel => kernel < 1))
            errors.Add("MovingAverageKernels must hold at least one window size, each at least 1.");
        if (WaveletOrder < 1 || WaveletChannels < 1 || WaveletCrossChannels < 1 || WaveletModes < 1)
            errors.Add("WaveletOrder, WaveletChannels, WaveletCrossChannels and WaveletModes must be at least 1.");
        if (WaveletSkippedLevels < 0)
            errors.Add("WaveletSkippedLevels must not be negative.");
        if (FeedForwardActivation is not (ActivationFunction.GELU or ActivationFunction.ReLU))
            errors.Add("FeedForwardActivation must be GELU or ReLU.");
        if (NumCovariates < 0)
            errors.Add("NumCovariates must not be negative.");
        if (!(Dropout >= 0.0 && Dropout < 1.0))
            errors.Add("Dropout must be in [0, 1).");
        if (Epochs < 1 || BatchSize < 1)
            errors.Add("Epochs and BatchSize must be at least 1.");
        if (!(GradientClipNorm >= 0))
            errors.Add("GradientClipNorm must be 0 (no clipping) or a positive number.");
        if (!(LearningRate > 0))
            errors.Add("LearningRate must be positive.");
        if (SequenceLength < 1)
            errors.Add("SequenceLength must be at least 1.");
        if (LabelLength < 0 || LabelLength > SequenceLength)
            errors.Add("LabelLength must be between 0 and SequenceLength.");
        if (PredictionHorizon < 1)
            errors.Add("PredictionHorizon must be at least 1.");
        if (NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");

        return errors;
    }

    #endregion
}

/// <summary>
/// Specifies the type of frequency attention to use in FEDformer.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These are two different ways to analyze frequency content:
/// - Fourier is simpler and works well for stationary patterns
/// - Wavelet can handle patterns that change over time better
/// </para>
/// </remarks>
public enum FrequencyAttentionType
{
    /// <summary>
    /// Uses Fourier transform for frequency attention.
    /// Best for data with regular, periodic patterns.
    /// </summary>
    Fourier,

    /// <summary>
    /// Uses Wavelet transform for frequency attention.
    /// Best for data with patterns that change over time.
    /// </summary>
    Wavelet
}

/// <summary>
/// How FEDformer chooses the frequency modes its Fourier blocks keep.
/// </summary>
public enum FourierModeSelection
{
    /// <summary>A random subset of the frequencies below the Nyquist frequency, drawn once (the paper's choice).</summary>
    Random,

    /// <summary>The lowest frequencies.</summary>
    Lowest
}

/// <summary>How FEDformer's frequency-enhanced attention turns the similarity of two frequencies into a weight.</summary>
public enum FrequencyCrossActivation
{
    /// <summary>The complex hyperbolic tangent (the reference's default).</summary>
    Tanh,

    /// <summary>A softmax of the magnitudes over the encoder's frequencies.</summary>
    Softmax
}

/// <summary>The orthogonal polynomials a multiwavelet transform is built from.</summary>
public enum MultiwaveletBasis
{
    /// <summary>Legendre polynomials, orthogonal under a constant weight.</summary>
    Legendre,

    /// <summary>Chebyshev polynomials, orthogonal under a weight that favours the ends of an interval.</summary>
    Chebyshev
}
