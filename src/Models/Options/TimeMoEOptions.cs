using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Time-MoE (Billion-Scale Time Series Foundation Models with Mixture of Experts).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Time-MoE is the first billion-scale time series foundation model, using sparse Mixture
/// of Experts (MoE) for efficient scaling up to 2.4B parameters. It uses a decoder-only
/// transformer with MoE feed-forward layers.
/// </para>
/// <para><b>For Beginners:</b> Time-MoE achieves massive scale efficiently:
///
/// <b>Mixture of Experts:</b>
/// Instead of using one large feed-forward network, MoE uses multiple smaller "expert"
/// networks and a router that selects which experts to use for each input. This means
/// the model has many parameters but only uses a fraction for each prediction.
///
/// <b>Model Sizes:</b>
/// - 50M parameters (all active)
/// - 200M total / ~50M active per token
/// - 2.4B total / ~300M active per token (largest)
/// </para>
/// <para>
/// <b>Reference:</b> Shi et al., "Time-MoE: Billion-Scale Time Series Foundation Models
/// with Mixture of Experts", ICLR 2025. https://openreview.net/forum?id=e1wDDFmlVu
/// </para>
/// </remarks>
public class TimeMoEOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public TimeMoEOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    public TimeMoEOptions(TimeMoEOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
        _modelSize = other._modelSize;
        NumExperts = other.NumExperts;
        NumActiveExperts = other.NumActiveExperts;
        RouterAuxLossWeight = other.RouterAuxLossWeight;
    }

    /// <summary>
    /// Gets or sets the context length.
    /// </summary>
    /// <value>Defaults to 2048.</value>
    public int ContextLength { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the forecast horizon.
    /// </summary>
    /// <value>Defaults to 96.</value>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length.
    /// </summary>
    /// <value>Defaults to 32.</value>
    public int PatchLength { get; set; } = 32;

    /// <summary>
    /// Gets or sets the hidden dimension.
    /// </summary>
    /// <value>Defaults to 1024.</value>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Preset?.Width ?? 1024;
        set => _hiddenDimension = value;
    }

    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to 24.</value>
    public int NumLayers
    {
        get => _numLayers ?? Preset?.Layers ?? 24;
        set => _numLayers = value;
    }

    private int? _numLayers;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 16.</value>
    public int NumHeads
    {
        get => _numHeads ?? Preset?.Heads ?? 16;
        set => _numHeads = value;
    }

    private int? _numHeads;

    /// <summary>
    /// Gets or sets the intermediate size per expert.
    /// </summary>
    /// <value>Defaults to 4096.</value>
    public int IntermediateSize
    {
        get => _intermediateSize ?? Preset?.FeedForward ?? 4096;
        set => _intermediateSize = value;
    }

    private int? _intermediateSize;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Large"/> until it is set. Until then the sizes keep their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="HiddenDimension"/>, <see cref="NumLayers"/>, <see cref="NumHeads"/> and <see cref="IntermediateSize"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>The models of Shi et al. 2024, Table 2. Base and Large are the authors' names; XLarge for Ultra is AiDotNet's choice:</para>
    /// <list type="bullet">
    /// <item>Base: Time-MoE Base, 113M parameters (width 384, 12 layers, 12 heads)</item>
    /// <item>Large: Time-MoE Large, 453M (768, 12, 12)</item>
    /// <item>XLarge: Time-MoE Ultra, 2.4B (1024, 36, 16)</item>
    /// </list>
    /// <para>All have the default 8 experts, 2 of them active. The defaults match none of the three.</para>
    /// <para><b>For Beginners:</b> Larger models can learn more but need more memory and time. Pick a published size to get
    /// all of its settings at once, then change single ones if you like.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The model was not published in that size.</exception>
    public FoundationModelSize ModelSize
    {
        get => _modelSize ?? FoundationModelSize.Large;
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
            FoundationModelSize.Base => (384, 12, 12, 1536),
            FoundationModelSize.Large => (768, 12, 12, 3072),
            FoundationModelSize.XLarge => (1024, 36, 16, 4096),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "TimeMoE was published in the sizes Base, Large, XLarge."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not TimeMoEOptions<T> other) return;
        _modelSize = other._modelSize;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
    }

    /// <summary>
    /// Gets or sets the total number of experts in each MoE layer.
    /// </summary>
    /// <value>Defaults to 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each MoE layer contains this many expert networks.
    /// More experts = more total parameters but same active parameters per token.
    /// </para>
    /// </remarks>
    public int NumExperts { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of active experts per token.
    /// </summary>
    /// <value>Defaults to 2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> For each input token, the router selects this many
    /// experts to process it. Fewer active experts = faster but potentially less accurate.
    /// </para>
    /// </remarks>
    public int NumActiveExperts { get; set; } = 2;

    /// <summary>
    /// Gets or sets the auxiliary loss weight for the router load balancing.
    /// </summary>
    /// <value>Defaults to 0.02, as in the published configuration.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This loss encourages the router to distribute tokens
    /// evenly across experts, preventing some experts from being overloaded while others
    /// are idle.
    /// </para>
    /// </remarks>
    public double RouterAuxLossWeight { get; set; } = 0.02;
}
