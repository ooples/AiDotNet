using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Size settings for the VAE a latent diffusion model builds when none is supplied.
/// </summary>
/// <remarks>
/// <para>
/// Every setting is nullable: <c>null</c> means "the value this model's paper uses", which each model's constructor
/// supplies, so an unset setting reproduces the published autoencoder exactly. Settings are read only when the model
/// builds its own VAE; a VAE passed to the model's constructor is used as given.
/// </para>
/// <para>
/// The number of levels (and so the spatial downsampling factor) and the latent channel count are deliberately not
/// settings here: the predictor, the generation shapes and the latent scale factor are all derived from them, so they
/// are part of the model's design rather than its size. <see cref="DiffusionModelOptions{T}.LatentChannels"/> covers the
/// models that can change the latent width.
/// </para>
/// <para><b>For Beginners:</b> Leave these empty to get the autoencoder from the model's paper. Set them to build a
/// smaller or larger version with the same compression.</para>
/// </remarks>
public class DiffusionVaeOptions
{
    private int? _baseChannels;
    private int? _numResBlocksPerLevel;
    private int? _numTemporalLayers;

    /// <summary>Initializes a new instance with every setting at the model's paper value.</summary>
    public DiffusionVaeOptions()
    {
    }

    /// <summary>Initializes a new instance by copying another.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DiffusionVaeOptions(DiffusionVaeOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        _baseChannels = other._baseChannels;
        _numResBlocksPerLevel = other._numResBlocksPerLevel;
        _numTemporalLayers = other._numTemporalLayers;
    }

    /// <summary>
    /// Gets or sets the channel count of the VAE's first level; later levels multiply it. <c>null</c> uses the paper
    /// value (128 for the Stable Diffusion VAE).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(32)]
    public int? BaseChannels
    {
        get => _baseChannels;
        set => _baseChannels = DiffusionNoisePredictorOptions.Positive(value, nameof(BaseChannels));
    }

    /// <summary>
    /// Gets or sets the number of residual blocks at each VAE level. <c>null</c> uses the paper value (2 for the Stable
    /// Diffusion VAE).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumResBlocksPerLevel
    {
        get => _numResBlocksPerLevel;
        set => _numResBlocksPerLevel = DiffusionNoisePredictorOptions.Positive(value, nameof(NumResBlocksPerLevel));
    }

    /// <summary>
    /// Gets or sets the number of temporal layers a video VAE adds per level. <c>null</c> uses the paper value.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [TestScaleValue(1)]
    public int? NumTemporalLayers
    {
        get => _numTemporalLayers;
        set => _numTemporalLayers = DiffusionNoisePredictorOptions.Positive(value, nameof(NumTemporalLayers));
    }
}
