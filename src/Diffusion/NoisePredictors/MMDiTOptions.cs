using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The network of a multimodal diffusion transformer: Stable Diffusion 3 (the defaults) and Stable Diffusion 3.5.
/// </summary>
/// <remarks>
/// <para>
/// Stable Diffusion 3.5 Medium differs from the defaults in <see cref="PositionTableSize"/> 384,
/// <see cref="UseQueryKeyNormalization"/> true and <see cref="DualAttentionLayers"/> 0 to 12; Stable Diffusion 3.5 Large in 38
/// layers, 38 heads and <see cref="UseQueryKeyNormalization"/> true.
/// </para>
/// <para><b>For Beginners:</b> The defaults build the published network. Lower <see cref="NumLayers"/> and
/// <see cref="NumHeads"/> for a smaller one of the same design, or set <see cref="Pretrained"/> to load trained weights.</para>
/// </remarks>
public class MMDiTOptions : ModelOptions
{
    private int[] _dualAttentionLayers = Array.Empty<int>();

    /// <summary>Initializes the options with Stable Diffusion 3 Medium's network.</summary>
    public MMDiTOptions()
    {
    }

    /// <summary>Copies every setting of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public MMDiTOptions(MMDiTOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        InputChannels = other.InputChannels;
        OutputChannels = other.OutputChannels;
        PatchSize = other.PatchSize;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        HeadDimension = other.HeadDimension;
        MlpRatio = other.MlpRatio;
        ContextDimension = other.ContextDimension;
        PooledTextDimension = other.PooledTextDimension;
        SampleSize = other.SampleSize;
        PositionTableSize = other.PositionTableSize;
        UseQueryKeyNormalization = other.UseQueryKeyNormalization;
        DualAttentionLayers = other.DualAttentionLayers;
        Pretrained = other.Pretrained;
    }

    /// <summary>Stable Diffusion 3.5's published network, with the sizes that are given in place of the variant's.</summary>
    internal MMDiTOptions(MMDiTXVariant variant, int? hiddenSize = null, int? numLayers = null, int? numHeads = null)
    {
        bool medium = variant == MMDiTXVariant.Medium;
        NumLayers = numLayers ?? (medium ? 24 : 38);
        NumHeads = numHeads ?? (medium ? 24 : 38);
        HeadDimension = HeadWidth(hiddenSize ?? (medium ? 1536 : 2432), NumHeads);
        UseQueryKeyNormalization = true;
        if (!medium) return;
        PositionTableSize = 384;
        DualAttentionLayers = Enumerable.Range(0, Math.Min(13, NumLayers)).ToArray();
    }

    /// <summary>A copy with the sizes a diffusion model's options set. Another number of heads keeps the width.</summary>
    internal MMDiTOptions With(DiffusionNoisePredictorOptions size)
    {
        int heads = size.NumHeads ?? NumHeads, layers = size.NumLayers ?? NumLayers;
        return new MMDiTOptions(this)
        {
            NumLayers = layers,
            NumHeads = heads,
            HeadDimension = HeadWidth(size.HiddenSize ?? HiddenSize, heads),
            DualAttentionLayers = size.NumLayers is null ? DualAttentionLayers : _dualAttentionLayers.Where(layer => layer < layers).ToArray(),
        };
    }

    /// <summary>The latent channels the network reads. Default: 16.</summary>
    [PaperDefault(16, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: in_channels")]
    public int InputChannels { get; set; } = 16;

    /// <summary>The channels the network predicts. Null, the default, predicts as many as it reads.</summary>
    public int? OutputChannels { get; set; }

    /// <summary>The side of a latent patch that becomes one token. Default: 2.</summary>
    [PaperDefault(2, Source = "Esser et al. 2024, Sec. 4: 2x2 patches of the latent")]
    public int PatchSize { get; set; } = 2;

    /// <summary>The number of transformer blocks. Default: 24.</summary>
    [PaperDefault(24, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: num_layers")]
    public int NumLayers { get; set; } = 24;

    /// <summary>The number of attention heads. The network is this times <see cref="HeadDimension"/> wide. Default: 24.</summary>
    [PaperDefault(24, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: num_attention_heads")]
    public int NumHeads { get; set; } = 24;

    /// <summary>The width of one attention head. Default: 64.</summary>
    [PaperDefault(64, Source = "Esser et al. 2024, Sec. 4: the hidden size is 64 times the depth, with as many heads as blocks")]
    public int HeadDimension { get; set; } = 64;

    /// <summary>The feed-forward width as a multiple of the network's. Default: 4.</summary>
    [PaperDefault(4.0, Source = "Esser et al. 2024, Sec. 4: the MLP blocks expand to 4 times the hidden size")]
    public double MlpRatio { get; set; } = 4.0;

    /// <summary>The width of the text states. Default: 4096.</summary>
    [PaperDefault(4096, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: joint_attention_dim")]
    public int ContextDimension { get; set; } = 4096;

    /// <summary>
    /// The width of the pooled text, which steers every block together with the timestep; 0 builds a network without it.
    /// Default: 2048.
    /// </summary>
    [PaperDefault(2048, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: pooled_projection_dim")]
    public int PooledTextDimension { get; set; } = 2048;

    /// <summary>
    /// The latent side the positions are scaled to: over an image of this size they cover the range of a 256-pixel image.
    /// Default: 128, a 1024-pixel image.
    /// </summary>
    [PaperDefault(128, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: sample_size")]
    public int SampleSize { get; set; } = 128;

    /// <summary>The most patches an image may have along one side. Default: 192.</summary>
    [PaperDefault(192, Source = "stable-diffusion-3-medium-diffusers transformer/config.json: pos_embed_max_size")]
    public int PositionTableSize { get; set; } = 192;

    /// <summary>
    /// Whether every attention head normalizes its queries and keys (RMSNorm with a learned scale), as Stable Diffusion 3.5
    /// does. Default: false.
    /// </summary>
    [PaperDefault(false, Source = "stable-diffusion-3-medium-diffusers transformer/config.json has no qk_norm")]
    public bool UseQueryKeyNormalization { get; set; }

    /// <summary>
    /// The blocks, counted from 0, in which the image tokens also attend to themselves alone, as in Stable Diffusion 3.5
    /// Medium's first 13. Default: none.
    /// </summary>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    public int[] DualAttentionLayers
    {
        get => (int[])_dualAttentionLayers.Clone();
        set => _dualAttentionLayers = (int[])(value ?? throw new ArgumentNullException(nameof(value))).Clone();
    }

    /// <summary>
    /// The published transformer to load, for example a pipeline repository's <c>transformer</c> folder in diffusers' format.
    /// The other options must describe its network. Null, the default, starts from random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The width of the network.</summary>
    internal int HiddenSize => checked(NumHeads * HeadDimension);

    /// <summary>The width of a head when <paramref name="numHeads"/> share <paramref name="hiddenSize"/>.</summary>
    internal static int HeadWidth(int hiddenSize, int numHeads) => numHeads > 0 && hiddenSize % numHeads == 0
        ? hiddenSize / numHeads
        : throw new ArgumentException($"hiddenSize ({hiddenSize}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));

    /// <summary>Throws when these settings do not describe a network.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size is not positive, or a block in <see cref="DualAttentionLayers"/>
    /// does not exist.</exception>
    /// <exception cref="ArgumentException">The width is not a multiple of 4, which the 2D positions need, or the image size is
    /// not a whole number of patches.</exception>
    public void Validate() => Validate(usesPositionTable: true);

    /// <summary>Checks the settings; a network with rotary positions has no table that needs a width of four parts.</summary>
    internal void Validate(bool usesPositionTable)
    {
        Positive(InputChannels, nameof(InputChannels));
        if (OutputChannels is int output) Positive(output, nameof(OutputChannels));
        Positive(PatchSize, nameof(PatchSize));
        Positive(NumLayers, nameof(NumLayers));
        Positive(NumHeads, nameof(NumHeads));
        Positive(HeadDimension, nameof(HeadDimension));
        Positive(ContextDimension, nameof(ContextDimension));
        Positive(SampleSize, nameof(SampleSize));
        Positive(PositionTableSize, nameof(PositionTableSize));
        if (PooledTextDimension < 0)
            throw new ArgumentOutOfRangeException(nameof(PooledTextDimension), PooledTextDimension, "The pooled text width must be positive, or 0 for none.");
        if (!(MlpRatio > 0) || double.IsInfinity(MlpRatio) || (int)(HiddenSize * MlpRatio) < 1)
            throw new ArgumentOutOfRangeException(nameof(MlpRatio), MlpRatio, "The feed-forward width must be positive and finite.");
        if (usesPositionTable && HiddenSize % 4 != 0)
            throw new ArgumentException($"The width, NumHeads x HeadDimension = {HiddenSize}, must be a multiple of 4.", nameof(HeadDimension));
        if (SampleSize % PatchSize != 0)
            throw new ArgumentException($"SampleSize ({SampleSize}) must be a multiple of PatchSize ({PatchSize}).", nameof(SampleSize));
        foreach (int layer in _dualAttentionLayers)
        {
            if (layer < 0 || layer >= NumLayers)
                throw new ArgumentOutOfRangeException(nameof(DualAttentionLayers), layer, $"The network has blocks 0 to {NumLayers - 1}.");
        }
    }

    private static void Positive(int value, string name)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(name, value, "The value must be positive.");
    }
}
