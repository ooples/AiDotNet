using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Size settings for the noise predictor (U-Net or diffusion transformer) a diffusion model builds when none is supplied.
/// </summary>
/// <remarks>
/// <para>
/// Every setting is nullable, following <see cref="DiffusionModelOptions{T}.LatentChannels"/>: <c>null</c> means "the
/// value this model's paper uses". One options type serves every diffusion model, and their papers disagree (Stable
/// Diffusion 1.5's U-Net starts at 320 channels, DeepFloyd IF's at 512; DiT-XL is 1152 wide and 28 blocks deep), so the
/// paper value lives in each model's constructor and an unset setting reproduces it exactly.
/// </para>
/// <para>
/// A setting applies to every predictor kind that has that dimension and is ignored by one that does not: a U-Net has
/// base channels and residual blocks, a transformer has a width and a depth. Settings are read only when the model builds
/// its own predictor; a predictor passed to the model's constructor is used as given.
/// </para>
/// <para>
/// The cross-attention width is deliberately not a setting here. It is fixed by the text encoder the model is paired with
/// (768 for CLIP ViT-L/14, 4096 for T5-XXL), not chosen for capacity, and changing it alone would build a predictor that
/// cannot read its conditioning.
/// </para>
/// <para><b>For Beginners:</b> Leave these empty to get the network described in the model's paper. Set them to build a
/// smaller (faster, lower-quality) or larger version of the same design.</para>
/// </remarks>
public class DiffusionNoisePredictorOptions
{
    private int? _baseChannels;
    private int? _numResBlocks;
    private int? _hiddenSize;
    private int? _numLayers;
    private int? _numSingleLayers;
    private int? _numHeads;
    private int? _numKeyValueHeads;
    private int? _numTemporalLayers;

    /// <summary>Initializes a new instance with every setting at the model's paper value.</summary>
    public DiffusionNoisePredictorOptions()
    {
    }

    /// <summary>Initializes a new instance by copying another.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DiffusionNoisePredictorOptions(DiffusionNoisePredictorOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        _baseChannels = other._baseChannels;
        _numResBlocks = other._numResBlocks;
        _hiddenSize = other._hiddenSize;
        _numLayers = other._numLayers;
        _numSingleLayers = other._numSingleLayers;
        _numHeads = other._numHeads;
        _numKeyValueHeads = other._numKeyValueHeads;
        _numTemporalLayers = other._numTemporalLayers;
    }

    /// <summary>
    /// Gets or sets the channel count of a U-Net's first level; each later level multiplies it by the model's channel
    /// multiplier. A ControlNet encoder, which copies the denoiser's encoder, takes the same width. <c>null</c> uses the
    /// paper value (320 for Stable Diffusion).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(32)]
    public int? BaseChannels
    {
        get => _baseChannels;
        set => _baseChannels = Positive(value, nameof(BaseChannels));
    }

    /// <summary>
    /// Gets or sets the number of residual blocks at each U-Net level. <c>null</c> uses the paper value (2 for Stable
    /// Diffusion).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumResBlocks
    {
        get => _numResBlocks;
        set => _numResBlocks = Positive(value, nameof(NumResBlocks));
    }

    /// <summary>
    /// Gets or sets the token width of a diffusion transformer (DiT, SiT, MMDiT, FLUX). <c>null</c> uses the paper value
    /// (1152 for DiT-XL/2).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(64)]
    public int? HiddenSize
    {
        get => _hiddenSize;
        set => _hiddenSize = Positive(value, nameof(HiddenSize));
    }

    /// <summary>
    /// Gets or sets the number of transformer blocks; for a dual-stream transformer (MMDiT, FLUX) the number of joint
    /// blocks. <c>null</c> uses the paper value (28 for DiT-XL/2, 19 joint blocks for FLUX.1).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumLayers
    {
        get => _numLayers;
        set => _numLayers = Positive(value, nameof(NumLayers));
    }

    /// <summary>
    /// Gets or sets the number of single-stream blocks after the joint blocks of a dual-stream transformer. <c>null</c>
    /// uses the paper value (38 for FLUX.1, none for SD3's MMDiT). Zero is allowed.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative.</exception>
    [TestScaleValue(1)]
    public int? NumSingleLayers
    {
        get => _numSingleLayers;
        set
        {
            if (value < 0)
                throw new ArgumentOutOfRangeException(nameof(NumSingleLayers), value, "The single-stream block count cannot be negative.");
            _numSingleLayers = value;
        }
    }

    /// <summary>
    /// Gets or sets the number of attention heads. It must divide the width it splits. <c>null</c> uses the paper value.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(2)]
    public int? NumHeads
    {
        get => _numHeads;
        set => _numHeads = Positive(value, nameof(NumHeads));
    }

    /// <summary>
    /// Gets or sets the number of key/value heads of a grouped-query-attention transformer (Lumina's Flag-DiT). It must
    /// divide <see cref="NumHeads"/>. <c>null</c> uses the paper value.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumKeyValueHeads
    {
        get => _numKeyValueHeads;
        set => _numKeyValueHeads = Positive(value, nameof(NumKeyValueHeads));
    }

    /// <summary>
    /// Gets or sets the number of temporal layers a video U-Net adds per level. <c>null</c> uses the paper value.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumTemporalLayers
    {
        get => _numTemporalLayers;
        set => _numTemporalLayers = Positive(value, nameof(NumTemporalLayers));
    }

    internal static int? Positive(int? value, string name)
    {
        if (value <= 0)
            throw new ArgumentOutOfRangeException(name, value, "A size setting must be positive; leave it null for the paper value.");
        return value;
    }
}
