using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the TimesFM (Time Series Foundation Model).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// TimesFM is Google's foundation model for time series forecasting. It uses a decoder-only
/// transformer architecture pre-trained on a massive dataset of diverse time series, enabling
/// zero-shot and few-shot forecasting across different domains without fine-tuning.
/// </para>
/// <para><b>For Beginners:</b> TimesFM is a pre-trained model for general-purpose forecasting:
///
/// <b>What is a Foundation Model?</b>
/// Like GPT for text, foundation models for time series are:
/// - Pre-trained on massive, diverse datasets
/// - Can generalize to new forecasting tasks without fine-tuning
/// - Work across different domains (finance, weather, retail, etc.)
///
/// <b>Zero-Shot Forecasting:</b>
/// TimesFM can forecast a time series it has never seen before:
/// - No training required on your specific data
/// - Just provide historical values and get predictions
/// - Works because it learned general patterns during pre-training
///
/// <b>Architecture:</b>
/// TimesFM uses a decoder-only transformer (like GPT):
/// - Processes historical time steps as "tokens"
/// - Each token attends to all previous tokens
/// - Generates forecast tokens autoregressively
///
/// <b>Input Patching:</b>
/// Instead of processing one time step at a time, TimesFM:
/// - Groups consecutive time steps into "patches"
/// - Each patch becomes one input token
/// - Reduces sequence length, enables longer context
///
/// <b>When to Use:</b>
/// - Quick forecasting without model training
/// - New domains with limited historical data
/// - Baseline comparisons for custom models
/// </para>
/// <para>
/// <b>Reference:</b> Das et al., "A decoder-only foundation model for time-series forecasting", 2024.
/// https://arxiv.org/abs/2310.10688
/// </para>
/// </remarks>
public class TimesFMOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance of the <see cref="TimesFMOptions{T}"/> class with default values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a default TimesFM configuration optimized for
    /// general-purpose time series forecasting.
    /// </para>
    /// </remarks>
    public TimesFMOptions()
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
    public TimesFMOptions(TimesFMOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        _modelSize = other._modelSize;
        ForecastHorizon = other.ForecastHorizon;
        _patchLength = other._patchLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        UsePretrainedWeights = other.UsePretrainedWeights;
        MaxContextLength = other.MaxContextLength;
        OutputPatchLength = other.OutputPatchLength;
        NumQuantiles = other.NumQuantiles;
        QuantileHeadDimension = other.QuantileHeadDimension;
    }

    /// <summary>
    /// Gets or sets the context length (input sequence length).
    /// </summary>
    /// <value>The context length, defaulting to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past time steps the model can look at.
    /// TimesFM supports longer contexts than typical models due to patching.
    /// 512 time steps is a good default for most applications.
    /// </para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the forecast horizon (prediction length).
    /// </summary>
    /// <value>The forecast horizon, defaulting to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How far into the future to predict.
    /// TimesFM can generate forecasts of variable length.
    /// </para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length for input tokenization.
    /// </summary>
    /// <value>The patch length, defaulting to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many consecutive time steps are grouped into one token.
    /// - Larger patches = fewer tokens = faster but less granular
    /// - Smaller patches = more tokens = slower but more detailed
    ///
    /// The number of tokens = ContextLength / PatchLength.
    /// With defaults: 512 / 32 = 16 tokens for the transformer.
    /// </para>
    /// </remarks>
    public int PatchLength
    {
        get => _patchLength ?? Preset?.Patch ?? 32;
        set => _patchLength = value;
    }

    private int? _patchLength;

    /// <summary>
    /// Gets or sets the output patch length for the per-patch forecast head.
    /// </summary>
    /// <value>The output patch length, defaulting to 128 per Das et al. 2024.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how many future time steps each
    /// patch of the model predicts at once. One patch's hidden state is
    /// projected through a small shared head into a block of <c>OutputPatchLength</c>
    /// future points. Larger values let a single patch cover a longer forecast
    /// window (so the model can emit its full horizon in one step) at the cost
    /// of a wider, more expensive output head. Shorter values make the head
    /// cheaper but require concatenating predictions from more patches to
    /// reach the same horizon.</para>
    /// <para>
    /// Per Das et al. 2024 "A decoder-only foundation model for time-series
    /// forecasting": the output head applies a shared Dense(hiddenDim
    /// → output_patch_length) per patch. Each patch's hidden state predicts
    /// <c>output_patch_length</c> future points. With the paper default of
    /// output_patch_length=128, a single last-patch's head is enough to cover
    /// a 96-step horizon; longer horizons concatenate more patches.
    /// </para>
    /// </remarks>
    public int OutputPatchLength { get; set; } = 128;

    /// <summary>
    /// Gets or sets the hidden dimension of the transformer.
    /// </summary>
    /// <value>The hidden dimension, defaulting to 256.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size.
    /// Larger dimensions = more capacity but more computation.
    /// The pre-trained model uses specific dimensions.
    /// </para>
    /// </remarks>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Preset?.Width ?? 256;
        set => _hiddenDimension = value;
    }

    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>The number of layers, defaulting to 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How deep the transformer stack is.
    /// More layers = more capacity but more computation.
    /// </para>
    /// </remarks>
    public int NumLayers
    {
        get => _numLayers ?? Preset?.Layers ?? 8;
        set => _numLayers = value;
    }

    private int? _numLayers;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>The number of heads, defaulting to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Multi-head attention allows the model to attend to
    /// different patterns simultaneously. Each head learns different relationships.
    /// </para>
    /// </remarks>
    public int NumHeads
    {
        get => _numHeads ?? Preset?.Heads ?? 4;
        set => _numHeads = value;
    }

    private int? _numHeads;

    /// <summary>
    /// Gets or sets whether to use pre-trained weights.
    /// </summary>
    /// <value>True to use pre-trained weights, defaulting to true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When true, the model loads weights from pre-training.
    /// Set to false to train from scratch (not recommended for most use cases).
    /// </para>
    /// </remarks>
    public bool UsePretrainedWeights { get; set; } = true;

    /// <summary>
    /// Gets or sets the most recent time steps the model reads at most.
    /// </summary>
    /// <value>Defaults to 16384, the limit of TimesFM 2.5.</value>
    /// <remarks>
    /// <para>When it is below <see cref="ContextLength"/>, only the last MaxContextLength steps of a context are read, and
    /// it must be divisible by <see cref="PatchLength"/>.</para>
    /// <para><b>For Beginners:</b> A longer history costs more time and memory. This caps it: older values are ignored.</para>
    /// </remarks>
    public int MaxContextLength { get; set; } = 16384;

    /// <summary>
    /// Gets or sets how many quantile levels the model is trained on.
    /// </summary>
    /// <value>Defaults to 9: the levels 0.1, 0.2, ..., 0.9 of TimesFM 2.5. 0 builds a point forecaster.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A quantile forecast says how likely a value is: the actual value should fall below the
    /// 0.9 quantile nine times out of ten. The levels are evenly spaced, k / (NumQuantiles + 1), and only these levels can
    /// be requested from <c>Forecast</c>. An odd number includes the median, as published.
    /// </para>
    /// </remarks>
    public int NumQuantiles { get; set; } = 9;

    /// <summary>
    /// Gets or sets the hidden width of the quantile head.
    /// </summary>
    /// <value>Defaults to 256, this model's hidden width. TimesFM 2.5 uses 1280, also its hidden width.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The quantile head is a small network that turns the model's last token into the
    /// quantiles of every forecast step. A larger width gives it more capacity.
    /// </para>
    /// </remarks>
    public int QuantileHeadDimension { get; set; } = 256;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to null: the sizes set below, or their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="PatchLength"/>, <see cref="HiddenDimension"/>, <see cref="NumLayers"/> and <see cref="NumHeads"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>The authors do not use the names of <see cref="FoundationModelSize"/>; matching them to the enum is AiDotNet's choice:</para>
    /// <list type="bullet">
    /// <item>Small: TimesFM 17M (width 512, 10 layers, 16 heads)</item>
    /// <item>Base: TimesFM 70M (1024, 10, 16)</item>
    /// <item>Large: TimesFM 200M (1280, 20, 16), released as google/timesfm-1.0-200m</item>
    /// <item>XLarge: TimesFM 500M (1280, 50, 16), released as google/timesfm-2.0-500m-pytorch</item>
    /// </list>
    /// <para>The authors name the models by parameter count. The first three are in Das et al. 2024, Table 6.</para>
    /// <para><b>For Beginners:</b> Larger models can learn more but need more memory and time. Pick a published size to get
    /// all of its settings at once, then change single ones if you like.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The model was not published in that size.</exception>
    public FoundationModelSize? ModelSize
    {
        get => _modelSize;
        set
        {
            if (value is { } size) _ = PresetFor(size);
            _modelSize = value;
        }
    }

    private FoundationModelSize? _modelSize;

    private (int Patch, int Width, int Layers, int Heads)? Preset => _modelSize is { } size ? PresetFor(size) : null;

    private static (int Patch, int Width, int Layers, int Heads) PresetFor(FoundationModelSize size)
        => size switch
        {
            FoundationModelSize.Small => (32, 512, 10, 16),
            FoundationModelSize.Base => (32, 1024, 10, 16),
            FoundationModelSize.Large => (32, 1280, 20, 16),
            FoundationModelSize.XLarge => (32, 1280, 50, 16),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "TimesFM was published in the sizes Small, Base, Large, XLarge."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not TimesFMOptions<T> other) return;
        _modelSize = other._modelSize;
        _patchLength = other._patchLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
    }
}
