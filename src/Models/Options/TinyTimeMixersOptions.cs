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
public class TinyTimeMixersOptions<T> : TimeSeriesFoundationModelOptions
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
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        HiddenDimension = other.HiddenDimension;
        NumMixerLayers = other.NumMixerLayers;
        ExpansionFactor = other.ExpansionFactor;
        ModelSize = other.ModelSize;
        UseAdaptivePatching = other.UseAdaptivePatching;
        NumFeatures = other.NumFeatures;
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
    public int ContextLength { get; set; } = 512;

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
    public int PatchLength { get; set; } = 64;

    /// <summary>
    /// Gets or sets the hidden dimension of the mixer layers.
    /// </summary>
    /// <value>Defaults to 64.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size. TTM intentionally
    /// uses small hidden dimensions (64-128) to stay compact yet effective.
    /// </para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of mixer layers.
    /// </summary>
    /// <value>Defaults to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many temporal-channel mixing blocks are stacked.
    /// Each block contains a temporal mixing MLP and a channel mixing MLP.
    /// </para>
    /// </remarks>
    public int NumMixerLayers { get; set; } = 4;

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
    public int ExpansionFactor { get; set; } = 4;

    /// <summary>
    /// Gets or sets the model size variant.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Tiny"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> TTM is designed to be tiny — even the largest variant
    /// has only ~5M parameters. The size controls the hidden dimension and layer count.
    /// </para>
    /// </remarks>
    public FoundationModelSize ModelSize { get; set; } = FoundationModelSize.Tiny;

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
    public bool? UseAdaptivePatching { get; set; }

}
