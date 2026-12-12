using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Size settings for the image encoder (a CLIP-style vision transformer) a diffusion model builds to condition on an
/// image, such as IP-Adapter's reference-image encoder or Zero-1-to-3's input-view encoder.
/// </summary>
/// <remarks>
/// <para>
/// Every setting is nullable: <c>null</c> means "the value this model's paper uses", which each model's constructor
/// supplies. Models that condition only on text, or take their encoder from the caller, ignore these settings.
/// </para>
/// <para>
/// When the image embedding is the denoiser's cross-attention context (Zero-1-to-3), the model sizes that context from
/// <see cref="HiddenSize"/> too, so the two always agree.
/// </para>
/// <para><b>For Beginners:</b> Leave these empty for the published encoder. Set them to build a smaller or larger
/// encoder of the same design.</para>
/// </remarks>
public class DiffusionImageEncoderOptions
{
    private int? _hiddenSize;
    private int? _numLayers;
    private int? _numHeads;

    /// <summary>Initializes a new instance with every setting at the model's paper value.</summary>
    public DiffusionImageEncoderOptions()
    {
    }

    /// <summary>Initializes a new instance by copying another.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DiffusionImageEncoderOptions(DiffusionImageEncoderOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        _hiddenSize = other._hiddenSize;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
    }

    /// <summary>
    /// Gets or sets the encoder's token width (its image-embedding width). <c>null</c> uses the paper value (768 for
    /// CLIP ViT-B/16).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(64)]
    public int? HiddenSize
    {
        get => _hiddenSize;
        set => _hiddenSize = DiffusionNoisePredictorOptions.Positive(value, nameof(HiddenSize));
    }

    /// <summary>Gets or sets the number of transformer blocks. <c>null</c> uses the paper value (12).</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumLayers
    {
        get => _numLayers;
        set => _numLayers = DiffusionNoisePredictorOptions.Positive(value, nameof(NumLayers));
    }

    /// <summary>
    /// Gets or sets the number of attention heads; it must divide <see cref="HiddenSize"/>. <c>null</c> uses the paper
    /// value (12).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(2)]
    public int? NumHeads
    {
        get => _numHeads;
        set => _numHeads = DiffusionNoisePredictorOptions.Positive(value, nameof(NumHeads));
    }
}
