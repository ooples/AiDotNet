using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Tiny Time Mixers (TTM) foundation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Tiny Time Mixers (TTM) is IBM Research's compact foundation model for time series forecasting
/// that uses an MLP-Mixer architecture instead of attention-based transformers. Despite having
/// only 1-5 million parameters, TTM outperforms models 20-40x its size on standard benchmarks.
/// </para>
/// <para><b>For Beginners:</b> TTM is designed to be small, fast, and surprisingly powerful:
///
/// <b>Key Innovation — MLP-Mixer Architecture:</b>
/// Instead of expensive attention mechanisms (like in GPT or Chronos), TTM uses simple
/// MLP (Multi-Layer Perceptron) blocks that mix information across two dimensions:
/// 1. <b>Temporal mixing</b>: Exchanges information across time steps within each patch
/// 2. <b>Channel mixing</b>: Exchanges information across different features/variables
///
/// <b>Why This Works:</b>
/// - MLP-Mixers are 10-100x faster than attention mechanisms
/// - For time series, you don't always need the flexibility of attention
/// - The model can be trained on much less data and compute
/// - Perfect for edge deployment and real-time applications
///
/// <b>Performance Highlights:</b>
/// - 1-5M parameters (vs 200-700M for Chronos/MOIRAI)
/// - Outperforms or matches much larger foundation models
/// - Can forecast on CPU in real-time
/// - Trains in minutes instead of hours/days
///
/// <b>Adaptive Patching:</b>
/// TTM can automatically adjust its patch size based on the input data characteristics,
/// allowing it to handle different frequencies without manual tuning.
/// </para>
/// <para>
/// <b>Reference:</b> Ekambaram et al., "Tiny Time Mixers (TTMs): Fast Pre-trained Models
/// for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series", NeurIPS 2024.
/// https://arxiv.org/abs/2401.03955
/// </para>
/// </remarks>
public class TinyTimeMixersOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public TinyTimeMixersOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public TinyTimeMixersOptions(TinyTimeMixersOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        _contextLength = other._contextLength;
        ForecastHorizon = other.ForecastHorizon;
        _patchLength = other._patchLength;
        _hiddenDimension = other._hiddenDimension;
        _numMixerLayers = other._numMixerLayers;
        _expansionFactor = other._expansionFactor;
        _modelSize = other._modelSize;
        _useAdaptivePatching = other._useAdaptivePatching;
        NumFeatures = other.NumFeatures;
        QuantileLevels = (double[]?)other.QuantileLevels?.Clone();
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
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past time steps the model can look at.
    /// </para>
    /// </remarks>
    public int ContextLength
    {
        get => _contextLength ?? Preset?.Context ?? 512;
        set => _contextLength = value;
    }

    private int? _contextLength;

    /// <summary>
    /// Gets or sets the forecast horizon (prediction length).
    /// </summary>
    /// <value>Defaults to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How far into the future to predict.
    /// </para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length for input tokenization.
    /// </summary>
    /// <value>Defaults to 64.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Groups consecutive time steps into patches for the mixer.
    /// With context=512 and patch=64, the model processes 8 patches.
    /// </para>
    /// </remarks>
    public int PatchLength
    {
        get => _patchLength ?? Preset?.Patch ?? 64;
        set => _patchLength = value;
    }

    private int? _patchLength;

    /// <summary>
    /// Gets or sets the hidden dimension of the mixer layers.
    /// </summary>
    /// <value>Defaults to 64.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size. TTM intentionally
    /// uses small hidden dimensions (64-128) to stay compact yet effective.
    /// </para>
    /// </remarks>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Preset?.Width ?? 64;
        set => _hiddenDimension = value;
    }

    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of mixer layers.
    /// </summary>
    /// <value>Defaults to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many temporal-channel mixing blocks are stacked.
    /// Each block contains a temporal mixing MLP and a channel mixing MLP.
    /// </para>
    /// </remarks>
    public int NumMixerLayers
    {
        get => _numMixerLayers ?? Preset?.Layers ?? 4;
        set => _numMixerLayers = value;
    }

    private int? _numMixerLayers;

    /// <summary>
    /// Gets or sets the expansion factor for the mixer feed-forward networks.
    /// </summary>
    /// <value>Defaults to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each MLP in the mixer block expands the hidden dimension
    /// by this factor and then projects back. A factor of 4 means a 64-dim hidden space
    /// expands to 256 inside the MLP.
    /// </para>
    /// </remarks>
    public int ExpansionFactor
    {
        get => _expansionFactor ?? Preset?.Expansion ?? 4;
        set => _expansionFactor = value;
    }

    private int? _expansionFactor;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Tiny"/> until it is set. Until then the sizes keep their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="ContextLength"/>, <see cref="PatchLength"/>, <see cref="HiddenDimension"/>, <see cref="NumMixerLayers"/> and <see cref="ExpansionFactor"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>The authors do not use the names of <see cref="FoundationModelSize"/>; matching them to the enum is AiDotNet's choice:</para>
    /// <list type="bullet">
    /// <item>Tiny: TTM-Base, 1M parameters (context 512, patch 64, width 192)</item>
    /// <item>Mini: TTM-Enhanced, 4M (1024, 128, 384)</item>
    /// <item>Small: TTM-Advanced, 5M (1536, 128, 384)</item>
    /// </list>
    /// <para>The sizes are in Ekambaram et al. 2024, Sec. 4 and Appendix D. As in the published models,
    /// <see cref="UseAdaptivePatching"/> is then on unless you set it, which gives three levels of <see cref="NumMixerLayers"/> mixers.</para>
    /// <para><b>For Beginners:</b> Larger models can learn more but need more memory and time. Pick a published size to get
    /// all of its settings at once, then change single ones if you like.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The model was not published in that size.</exception>
    public FoundationModelSize ModelSize
    {
        get => _modelSize ?? FoundationModelSize.Tiny;
        set
        {
            _ = PresetFor(value);
            _modelSize = value;
        }
    }

    private FoundationModelSize? _modelSize;

    private (int Context, int Patch, int Width, int Layers, int Expansion)? Preset => _modelSize is { } size ? PresetFor(size) : null;

    private static (int Context, int Patch, int Width, int Layers, int Expansion) PresetFor(FoundationModelSize size)
        => size switch
        {
            FoundationModelSize.Tiny => (512, 64, 192, 2, 2),
            FoundationModelSize.Mini => (1024, 128, 384, 2, 2),
            FoundationModelSize.Small => (1536, 128, 384, 2, 2),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "TinyTimeMixers was published in the sizes Tiny, Mini, Small."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not TinyTimeMixersOptions<T> other) return;
        _modelSize = other._modelSize;
        _useAdaptivePatching = other._useAdaptivePatching;
        _contextLength = other._contextLength;
        _patchLength = other._patchLength;
        _hiddenDimension = other._hiddenDimension;
        _numMixerLayers = other._numMixerLayers;
        _expansionFactor = other._expansionFactor;
    }

    /// <summary>
    /// Gets or sets whether to use adaptive patching.
    /// </summary>
    /// <value>Defaults to null, which like false uses one patch size, the default of the published configuration.</value>
    /// <remarks>
    /// <para>When true, the mixers form three levels, as in the released models: they read four times, twice and once as
    /// many patches, each correspondingly narrower. Every level has <see cref="NumMixerLayers"/> mixers, so the model is
    /// three times as deep, and <see cref="HiddenDimension"/> must be divisible by 4.</para>
    /// <para><b>For Beginners:</b> Short patches show fine detail and long ones the broader shape. Adaptive patching
    /// looks at the series at several patch sizes, one after the other.</para>
    /// </remarks>
    public bool? UseAdaptivePatching
    {
        get => _useAdaptivePatching ?? (_modelSize is null ? (bool?)null : true);
        set => _useAdaptivePatching = value;
    }

    private bool? _useAdaptivePatching;

    /// <summary>
    /// Gets or sets the quantile levels the model is trained on.
    /// </summary>
    /// <value>Defaults to null: a point forecaster, as published by default.</value>
    /// <remarks>
    /// <para>
    /// Levels build the published quantile head and train it with the pinball loss, for example 0.1, 0.2, ..., 0.9. There
    /// must be an odd number of them, with 0.5 in the middle.
    /// </para>
    /// <para><b>For Beginners:</b> A quantile forecast says how likely a value is: the actual value should fall below the
    /// 0.9 quantile nine times out of ten. Only the levels listed here can be requested from <c>Forecast</c>.
    /// </para>
    /// </remarks>
    public double[]? QuantileLevels { get; set; }

}
