using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for MOIRAI (Salesforce's Universal Time Series Foundation Model).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// MOIRAI (Masked EncOder-based UnIveRsAl TIme Series Foundation Model) is Salesforce's
/// foundation model for universal time series forecasting. It uses masked encoder-based
/// training with multiple patches to handle any-to-any forecasting across different
/// frequencies and domains without fine-tuning.
/// </para>
/// <para><b>For Beginners:</b> MOIRAI is designed to be a truly universal time series model:
///
/// <b>Key Innovations:</b>
/// - Multi-patch embeddings: Uses multiple patch sizes simultaneously
/// - Any-variate forecasting: Handles univariate and multivariate series
/// - Distribution mixture outputs: Combines multiple distributions for flexibility
/// - Unified masked encoder: Single architecture for all forecasting tasks
///
/// <b>Architecture:</b>
/// 1. Multi-scale patching: Creates tokens at different time scales
/// 2. Masked encoder: Transformer encoder with masking
/// 3. Distribution head: Outputs mixture of distributions
/// 4. Any-to-any: Can predict any horizon from any context
///
/// <b>Model Sizes:</b>
/// - Small: Lightweight (parameters: ~14M)
/// - Base: Balanced (parameters: ~91M)
/// - Large: Maximum capacity (parameters: ~311M)
/// </para>
/// <para>
/// <b>Reference:</b> Woo et al., "Unified Training of Universal Time Series Forecasting Transformers", 2024.
/// https://arxiv.org/abs/2402.02592
/// </para>
/// </remarks>
public class MOIRAIOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MOIRAIOptions{T}"/> class with default values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a default MOIRAI configuration for
    /// universal time series forecasting with multi-scale patching.
    /// </para>
    /// </remarks>
    public MOIRAIOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a copy of existing options.
    /// </para>
    /// </remarks>
    public MOIRAIOptions(MOIRAIOptions<T> other) : base(other)
    {
        NumFeatures = other.NumFeatures;
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        // Cloned, not shared: a bare assignment leaves the clone and the original writing
        // through the SAME buffer, so mutating one silently reconfigures the other.
        // A null here would be stored as a non-nullable property holding null, so the failure
        // surfaces much later as a null reference in model code with nothing pointing back at the
        // clone that produced it. Reject it at the boundary instead.
        if (other.PatchSizes is null)
        {
            throw new ArgumentException(
                $"{nameof(other.PatchSizes)} must not be null.", nameof(other));
        }
        PatchSizes = (int[])other.PatchSizes.Clone();
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
        MaskRatio = other.MaskRatio;
        _modelSize = other._modelSize;
        PatchSize = other.PatchSize;
        NumQuantiles = other.NumQuantiles;
        MultiTokenSteps = other.MultiTokenSteps;
        UseDecoderOnly = other.UseDecoderOnly;
    }

    /// <summary>
    /// Gets or sets the number of input features (variables) per time step.
    /// </summary>
    /// <value>The number of features, defaulting to 1 (a univariate series).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many values the model reads at each time step: 1 for a single series, more when
    /// several related series are forecast together.</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>
    /// Gets or sets the context length (input sequence length).
    /// </summary>
    /// <value>The context length, defaulting to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past time steps the model can look at.
    /// MOIRAI uses efficient multi-scale patching for long contexts.
    /// </para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the forecast horizon (prediction length).
    /// </summary>
    /// <value>The forecast horizon, defaulting to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How far into the future to predict.
    /// MOIRAI can handle variable horizons without retraining.
    /// </para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch sizes for multi-scale patching.
    /// </summary>
    /// <value>Array of patch sizes, defaulting to [8, 16, 32, 64].</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOIRAI uses multiple patch sizes simultaneously
    /// to capture patterns at different time scales. Smaller patches capture
    /// fine-grained patterns, larger patches capture trends.
    /// </para>
    /// </remarks>
    public int[] PatchSizes { get; set; } = new[] { 8, 16, 32, 64 };

    /// <summary>
    /// Gets or sets the hidden dimension of the transformer.
    /// </summary>
    /// <value>The hidden dimension, defaulting to 768.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size.
    /// Larger values increase capacity but require more memory.
    /// </para>
    /// </remarks>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Preset?.Width ?? 768;
        set => _hiddenDimension = value;
    }

    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>The number of layers, defaulting to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How deep the transformer stack is.
    /// More layers = more capacity but more computation.
    /// </para>
    /// </remarks>
    public int NumLayers
    {
        get => _numLayers ?? Preset?.Layers ?? 12;
        set => _numLayers = value;
    }

    private int? _numLayers;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>The number of heads, defaulting to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Multi-head attention allows the model to attend to
    /// different patterns simultaneously across the multi-scale patches.
    /// </para>
    /// </remarks>
    public int NumHeads
    {
        get => _numHeads ?? Preset?.Heads ?? 12;
        set => _numHeads = value;
    }

    private int? _numHeads;

    /// <summary>
    /// Gets or sets the intermediate size for the feed-forward network.
    /// </summary>
    /// <value>The intermediate size, defaulting to 3072 (4x hidden dimension).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The expansion factor in the MLP blocks.
    /// Typically 4x the hidden dimension.
    /// </para>
    /// </remarks>
    public int IntermediateSize
    {
        get => _intermediateSize ?? Preset?.FeedForward ?? 3072;
        set => _intermediateSize = value;
    }

    private int? _intermediateSize;

    /// <summary>
    /// Gets or sets the mask ratio for training.
    /// </summary>
    /// <value>The mask ratio, defaulting to 0.3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> During training, a portion of patches are masked
    /// and the model learns to predict them. This is similar to BERT-style
    /// masked language modeling but for time series.
    /// </para>
    /// </remarks>
    public double MaskRatio { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/> until it is set. Until then the sizes keep their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="HiddenDimension"/>, <see cref="NumLayers"/>, <see cref="NumHeads"/> and <see cref="IntermediateSize"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>These are the names the authors use:</para>
    /// <list type="bullet">
    /// <item>Small: Salesforce/moirai-1.0-R-small, 14M parameters (width 384, 6 layers, 6 heads)</item>
    /// <item>Base: Salesforce/moirai-1.0-R-base, 91M (768, 12, 12), equal to the defaults</item>
    /// <item>Large: Salesforce/moirai-1.0-R-large, 311M (1024, 24, 16)</item>
    /// </list>
    /// <para>MOIRAI 2.0 was released only as Small, with the same width and depth and a feed-forward size of 1024.</para>
    /// <para><b>For Beginners:</b> Larger models can learn more but need more memory and time. Pick a published size to get
    /// all of its settings at once, then change single ones if you like.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The model was not published in that size.</exception>
    public FoundationModelSize ModelSize
    {
        get => _modelSize ?? FoundationModelSize.Base;
        set
        {
            _ = PresetFor(value);
            _modelSize = value;
        }
    }

    private FoundationModelSize? _modelSize;

    private (int Width, int Layers, int Heads, int FeedForward)? Preset => _modelSize is { } size ? PresetFor(size) : null;

    private static (int Width, int Layers, int Heads, int FeedForward) PresetFor(FoundationModelSize size)
        => size switch
        {
            FoundationModelSize.Small => (384, 6, 6, 1536),
            FoundationModelSize.Base => (768, 12, 12, 3072),
            FoundationModelSize.Large => (1024, 24, 16, 4096),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "MOIRAI was published in the sizes Small, Base, Large."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not MOIRAIOptions<T> other) return;
        _modelSize = other._modelSize;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
    }

    /// <summary>
    /// Gets or sets the unified patch size for Moirai 2.0.
    /// </summary>
    /// <value>Defaults to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Moirai 2.0 uses a single patch size instead of the v1
    /// multi-scale approach. This simplifies the architecture and improves efficiency.
    /// </para>
    /// </remarks>
    public int PatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets how many quantile levels Moirai 2.0 (<see cref="UseDecoderOnly"/>) is trained on.
    /// </summary>
    /// <value>Defaults to 9, the published levels 0.1 to 0.9.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A quantile forecast says how likely a value is: the actual value should fall below the
    /// 0.9 quantile nine times out of ten. The levels are evenly spaced, k / (NumQuantiles + 1). Moirai 1 ignores this
    /// option: it predicts a mixture of four distributions.
    /// </para>
    /// </remarks>
    public int NumQuantiles { get; set; } = 9;

    /// <summary>
    /// Gets or sets the number of multi-token prediction steps for Moirai 2.0.
    /// </summary>
    /// <value>Defaults to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Moirai 2.0 can predict multiple future steps at once
    /// (multi-token prediction) instead of one step at a time, improving both speed and accuracy.
    /// </para>
    /// </remarks>
    public int MultiTokenSteps { get; set; } = 4;

    /// <summary>
    /// Gets or sets whether to use the decoder-only architecture (Moirai 2.0 default).
    /// </summary>
    /// <value>Defaults to true (decoder-only). Set to false for the original masked-encoder architecture.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Moirai 2.0 switches from a masked encoder to a decoder-only
    /// architecture (like GPT). This enables multi-token prediction and better handles
    /// long-horizon forecasting. Set to false to use the original v1 masked-encoder approach.
    /// </para>
    /// </remarks>
    public bool UseDecoderOnly { get; set; } = true;
}
