using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Semantic;

/// <summary>
/// Configuration options for the DiffCut semantic segmentation model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DiffCut options inherit from NeuralNetworkOptions, which provides
/// a Seed property for reproducibility. DiffCut uses diffusion model features combined with
/// Normalized Cut graph partitioning for zero-shot semantic segmentation — no training labels needed.
/// The size defaults are the paper's: the <c>segmind/SSD-1B</c> U-Net and SDXL VAE at 1024x1024, step 50,
/// affinity exponent 10 and threshold 0.5. <see cref="SegmentationModelOptions.NumClasses"/> is the most segments
/// reported (the largest first).
/// </para>
/// </remarks>
public class DiffCutOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public DiffCutOptions()
    {
        NumClasses = 150;
        DropRate = 0.1;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public DiffCutOptions(DiffCutOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ImageSize = other.ImageSize;
        VaeBaseChannels = other.VaeBaseChannels;
        BlockChannels = other.BlockChannels.ToArray();
        TransformerDepths = other.TransformerDepths.ToArray();
        AttentionHeadDimension = other.AttentionHeadDimension;
        ContextDimension = other.ContextDimension;
        PooledTextDimension = other.PooledTextDimension;
        AddTimeDimension = other.AddTimeDimension;
        Timestep = other.Timestep;
        Alpha = other.Alpha;
        Tau = other.Tau;
        MaskSize = other.MaskSize;
    }

    /// <summary>Gets or sets the side images are resized to before the VAE. Default: 1024.</summary>
    public int ImageSize { get; set; } = 1024;

    /// <summary>Gets or sets the VAE encoder's base width (multipliers 1, 2, 4, 4). Default: 128.</summary>
    public int VaeBaseChannels { get; set; } = 128;

    /// <summary>Gets or sets the U-Net's <c>block_out_channels</c>. Default: [320, 640, 1280] (SSD-1B).</summary>
    public int[] BlockChannels { get; set; } = [320, 640, 1280];

    /// <summary>
    /// Gets or sets the transformer blocks in each down block's attentions (0: no attention). Default: [0, 2, 4]
    /// (SSD-1B; the features are read from the last level's last self-attention).
    /// </summary>
    public int[] TransformerDepths { get; set; } = [0, 2, 4];

    /// <summary>Gets or sets the attention head width. Default: 64.</summary>
    public int AttentionHeadDimension { get; set; } = 64;

    /// <summary>Gets or sets the cross-attention (text) width. Default: 2048 (CLIP-L and OpenCLIP-bigG concatenated).</summary>
    public int ContextDimension { get; set; } = 2048;

    /// <summary>Gets or sets the pooled text width of SDXL's add embedding. Default: 1280.</summary>
    public int PooledTextDimension { get; set; } = 1280;

    /// <summary>Gets or sets the Fourier width of each size condition (<c>addition_time_embed_dim</c>). Default: 256.</summary>
    public int AddTimeDimension { get; set; } = 256;

    /// <summary>Gets or sets the diffusion step the latent is noised to. Default: 50.</summary>
    public int Timestep { get; set; } = 50;

    /// <summary>Gets or sets the exponent of the affinity matrix. Default: 10.</summary>
    public double Alpha { get; set; } = 10;

    /// <summary>Gets or sets the NCut value below which a segment is cut again. Default: 0.5.</summary>
    public double Tau { get; set; } = 0.5;

    /// <summary>Gets or sets the side of the grid segments are assigned at. Default: 128.</summary>
    public int MaskSize { get; set; } = 128;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when the network sizes are
    /// inconsistent.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (BlockChannels is null || TransformerDepths is null)
            throw new ArgumentException("BlockChannels and TransformerDepths are required.");
        if (BlockChannels.Length == 0)
            throw new ArgumentException("BlockChannels needs at least one U-Net level.", nameof(BlockChannels));
        if (TransformerDepths.Length != BlockChannels.Length)
            throw new ArgumentException("TransformerDepths needs one depth per BlockChannels level.", nameof(TransformerDepths));
        if (double.IsNaN(Alpha) || double.IsInfinity(Alpha))
            throw new ArgumentOutOfRangeException(nameof(Alpha), "Alpha must be finite.");
        if (double.IsNaN(Tau) || double.IsInfinity(Tau))
            throw new ArgumentOutOfRangeException(nameof(Tau), "Tau must be finite.");
        if (ImageSize <= 0 || VaeBaseChannels <= 0 || AttentionHeadDimension <= 0 || ContextDimension <= 0
            || PooledTextDimension <= 0 || AddTimeDimension <= 0 || MaskSize <= 0 || Alpha <= 0 || Tau <= 0)
            throw new ArgumentException("DiffCut's sizes and cut settings must be positive.");
        if (Timestep < 0 || Timestep > 999)
            throw new ArgumentOutOfRangeException(nameof(Timestep), "The timestep must lie in [0, 999].");
        // The checks the native network's construction enforces, so an inconsistent size fails here with the option's name.
        if (TransformerDepths.Any(d => d < 0) || TransformerDepths[TransformerDepths.Length - 1] <= 0)
            throw new ArgumentException("Transformer depths must be non-negative, and the last level (whose attention DiffCut taps) needs at least one.", nameof(TransformerDepths));
        if (BlockChannels.Any(ch => ch <= 0 || ch % 32 != 0))
            throw new ArgumentException("U-Net widths must be positive multiples of 32 (GroupNorm).", nameof(BlockChannels));
        for (int level = 0; level < BlockChannels.Length; level++)
            if (TransformerDepths[level] > 0 && BlockChannels[level] % AttentionHeadDimension != 0)
                throw new ArgumentException("Every attention level's width must be a multiple of AttentionHeadDimension.", nameof(AttentionHeadDimension));
        if (VaeBaseChannels % 32 != 0)
            throw new ArgumentException("The VAE width must be a multiple of 32 (GroupNorm).", nameof(VaeBaseChannels));
        if (AddTimeDimension % 2 != 0)
            throw new ArgumentException("The Fourier width must be even.", nameof(AddTimeDimension));
        // The SDXL VAE halves the side three times; each U-Net level after the first halves it again.
        long stride = 8L << (BlockChannels.Length - 1);
        if (ImageSize % stride != 0)
            throw new ArgumentException($"ImageSize must be a multiple of {stride} (the VAE and U-Net strides).", nameof(ImageSize));
    }
}
