using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The network of FLUX.1. The defaults are FLUX.1 [dev]'s.</summary>
/// <remarks>
/// <para>
/// FLUX.1 [schnell] differs from the defaults only in <see cref="UseGuidanceEmbedding"/> false.
/// </para>
/// <para><b>For Beginners:</b> The defaults build the published network of 12 billion parameters. Lower
/// <see cref="NumJointLayers"/>, <see cref="NumSingleLayers"/> and <see cref="NumHeads"/> for a smaller one of the same design,
/// or set <see cref="Pretrained"/> to load trained weights.</para>
/// </remarks>
public class FluxTransformerOptions : ModelOptions
{
    private int[] _rotaryAxisDimensions = { 16, 56, 56 };

    /// <summary>Initializes the options with FLUX.1 [dev]'s network.</summary>
    public FluxTransformerOptions()
    {
    }

    /// <summary>Copies every setting of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public FluxTransformerOptions(FluxTransformerOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        InputChannels = other.InputChannels;
        OutputChannels = other.OutputChannels;
        PatchSize = other.PatchSize;
        NumJointLayers = other.NumJointLayers;
        NumSingleLayers = other.NumSingleLayers;
        NumHeads = other.NumHeads;
        HeadDimension = other.HeadDimension;
        MlpRatio = other.MlpRatio;
        ContextDimension = other.ContextDimension;
        PooledTextDimension = other.PooledTextDimension;
        UseGuidanceEmbedding = other.UseGuidanceEmbedding;
        GuidanceScale = other.GuidanceScale;
        RotaryAxisDimensions = other.RotaryAxisDimensions;
        RotaryTheta = other.RotaryTheta;
        UseQueryKeyNormalization = other.UseQueryKeyNormalization;
        Pretrained = other.Pretrained;
    }

    /// <summary>The published network of a variant.</summary>
    internal FluxTransformerOptions(FluxPredictorVariant variant)
    {
        UseGuidanceEmbedding = variant != FluxPredictorVariant.Schnell;
        // FLUX.2's text encoder returns no pooled text.
        if (variant == FluxPredictorVariant.V2) PooledTextDimension = 0;
    }

    /// <summary>
    /// A copy with the sizes that are given. Another number of heads keeps the width, and another head width keeps the rotary
    /// axes' proportions.
    /// </summary>
    internal FluxTransformerOptions With(int? hiddenSize, int? numJointLayers, int? numSingleLayers, int? numHeads)
    {
        int heads = numHeads ?? NumHeads;
        int headWidth = MMDiTOptions.HeadWidth(hiddenSize ?? checked(NumHeads * HeadDimension), heads);
        var sized = new FluxTransformerOptions(this)
        {
            NumJointLayers = numJointLayers ?? NumJointLayers,
            NumSingleLayers = numSingleLayers ?? NumSingleLayers,
            NumHeads = heads,
            HeadDimension = headWidth,
        };
        if (headWidth != HeadDimension) sized.RotaryAxisDimensions = AxesFor(headWidth);
        return sized;
    }

    /// <summary>A copy with the sizes a diffusion model's options set.</summary>
    internal FluxTransformerOptions With(DiffusionNoisePredictorOptions size) =>
        With(size.HiddenSize, size.NumLayers, size.NumSingleLayers, size.NumHeads);

    // The row and the column each take 7/16 of a head, as 56 of 128, rounded down to pairs; the sequence takes the rest.
    private static int[] AxesFor(int headWidth)
    {
        int side = Math.Max(2, headWidth * 7 / 32 * 2);
        return headWidth >= 2 * side
            ? new[] { headWidth - 2 * side, side, side }
            : throw new ArgumentException($"A head of width {headWidth} is too narrow for row and column positions; it needs at least 4.", nameof(headWidth));
    }

    /// <summary>The latent channels the network reads, before a patch is packed into a token. Default: 16.</summary>
    [PaperDefault(16, Source = "black-forest-labs/flux src/flux/util.py: in_channels = 64, a packed 2x2 patch of 16 channels")]
    public int InputChannels { get; set; } = 16;

    /// <summary>The channels the network predicts. Null, the default, predicts as many as it reads.</summary>
    public int? OutputChannels { get; set; }

    /// <summary>The side of a latent patch that becomes one token. Default: 2.</summary>
    [PaperDefault(2, Source = "black-forest-labs/flux src/flux/sampling.py, prepare: patches of ph = 2, pw = 2")]
    public int PatchSize { get; set; } = 2;

    /// <summary>The number of joint blocks, in which text and image have weights of their own. Default: 19.</summary>
    [PaperDefault(19, Source = "black-forest-labs/flux src/flux/util.py: depth")]
    public int NumJointLayers { get; set; } = 19;

    /// <summary>The number of single-stream blocks after them, in which text and image share weights; 0 for none. Default: 38.</summary>
    [PaperDefault(38, Source = "black-forest-labs/flux src/flux/util.py: depth_single_blocks")]
    public int NumSingleLayers { get; set; } = 38;

    /// <summary>The number of attention heads. The network is this times <see cref="HeadDimension"/> wide. Default: 24.</summary>
    [PaperDefault(24, Source = "black-forest-labs/flux src/flux/util.py: num_heads")]
    public int NumHeads { get; set; } = 24;

    /// <summary>The width of one attention head, the sum of <see cref="RotaryAxisDimensions"/>. Default: 128.</summary>
    [PaperDefault(128, Source = "black-forest-labs/flux src/flux/util.py: hidden_size = 3072 over num_heads = 24")]
    public int HeadDimension { get; set; } = 128;

    /// <summary>The feed-forward width as a multiple of the network's. Default: 4.</summary>
    [PaperDefault(4.0, Source = "black-forest-labs/flux src/flux/util.py: mlp_ratio")]
    public double MlpRatio { get; set; } = 4.0;

    /// <summary>The width of the text states. Default: 4096, T5-XXL's.</summary>
    [PaperDefault(4096, Source = "black-forest-labs/flux src/flux/util.py: context_in_dim")]
    public int ContextDimension { get; set; } = 4096;

    /// <summary>
    /// The width of the pooled text, which steers every block together with the timestep; 0 builds a network without it.
    /// Default: 768, CLIP ViT-L/14's.
    /// </summary>
    [PaperDefault(768, Source = "black-forest-labs/flux src/flux/util.py: vec_in_dim")]
    public int PooledTextDimension { get; set; } = 768;

    /// <summary>
    /// Whether the network reads the guidance scale as an input, as the guidance-distilled FLUX.1 [dev] does. It then needs one
    /// prediction a step instead of two and takes no negative prompt. Default: true.
    /// </summary>
    [PaperDefault(true, Source = "black-forest-labs/flux src/flux/util.py: guidance_embed of flux-dev; false for flux-schnell")]
    public bool UseGuidanceEmbedding { get; set; } = true;

    /// <summary>The guidance scale the network reads when a prediction gives none. Default: 3.5.</summary>
    [PaperDefault(3.5, Source = "diffusers FluxPipeline.__call__: guidance_scale = 3.5")]
    public double GuidanceScale { get; set; } = 3.5;

    /// <summary>
    /// How many of a head's channels turn with a token's position in the sequence, its row and its column. Text and image tokens
    /// all have sequence position 0. Default: 16, 56 and 56.
    /// </summary>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    [PaperDefault(new[] { 16, 56, 56 }, Source = "black-forest-labs/flux src/flux/util.py: axes_dim")]
    public int[] RotaryAxisDimensions
    {
        get => (int[])_rotaryAxisDimensions.Clone();
        set => _rotaryAxisDimensions = (int[])(value ?? throw new ArgumentNullException(nameof(value))).Clone();
    }

    /// <summary>The base of the rotary frequencies. Default: 10000.</summary>
    [PaperDefault(10000.0, Source = "black-forest-labs/flux src/flux/util.py: theta")]
    public double RotaryTheta { get; set; } = 10000;

    /// <summary>Whether every attention head normalizes its queries and keys (RMSNorm with a learned scale). Default: true.</summary>
    [PaperDefault(true, Source = "black-forest-labs/flux src/flux/modules/layers.py: QKNorm in SelfAttention and SingleStreamBlock")]
    public bool UseQueryKeyNormalization { get; set; } = true;

    /// <summary>
    /// The published transformer to load, for example a pipeline repository's <c>transformer</c> folder in diffusers' format.
    /// The other options must describe its network. Null, the default, starts from random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The parts of this network that it shares with Stable Diffusion 3's.</summary>
    internal MMDiTOptions Network()
    {
        Validate();
        return NetworkOfCheckedOptions();
    }

    /// <summary><see cref="Network"/> of settings that were checked before.</summary>
    internal MMDiTOptions NetworkOfCheckedOptions() => new()
    {
        Seed = Seed,
        InputChannels = InputChannels,
        OutputChannels = OutputChannels,
        PatchSize = PatchSize,
        NumLayers = NumJointLayers,
        NumHeads = NumHeads,
        HeadDimension = HeadDimension,
        MlpRatio = MlpRatio,
        ContextDimension = ContextDimension,
        PooledTextDimension = PooledTextDimension,
        // Only a position table reads the image size.
        SampleSize = PatchSize,
        UseQueryKeyNormalization = UseQueryKeyNormalization,
        Pretrained = Pretrained,
    };

    /// <summary>The parts of this network that Stable Diffusion 3's does not have.</summary>
    internal JointTransformerDesign Design() => new()
    {
        NumSingleLayers = NumSingleLayers,
        RotaryAxes = RotaryAxisDimensions,
        RotaryTheta = RotaryTheta,
        EmbeddedGuidance = UseGuidanceEmbedding ? GuidanceScale : null,
        KeepsLastText = true,
        PredictsChannelFirst = true,
        PatchEmbeddingName = "x_embedder",
    };

    /// <summary>Throws when these settings do not describe a network.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size is not positive, or a scale is not a finite number.</exception>
    /// <exception cref="ArgumentException"><see cref="RotaryAxisDimensions"/> is not three even numbers that add up to
    /// <see cref="HeadDimension"/>, with at least 2 channels for the row and for the column.</exception>
    public void Validate() => Validate(axisCount: 3);

    /// <summary>Checks the settings of a network with <paramref name="axisCount"/> rotary axes.</summary>
    internal void Validate(int axisCount)
    {
        Positive(InputChannels, nameof(InputChannels));
        if (OutputChannels is int output) Positive(output, nameof(OutputChannels));
        Positive(PatchSize, nameof(PatchSize));
        Positive(NumJointLayers, nameof(NumJointLayers));
        Positive(NumHeads, nameof(NumHeads));
        Positive(HeadDimension, nameof(HeadDimension));
        Positive(ContextDimension, nameof(ContextDimension));
        if (NumSingleLayers < 0)
            throw new ArgumentOutOfRangeException(nameof(NumSingleLayers), NumSingleLayers, "The number of blocks must be positive, or 0 for none.");
        if (PooledTextDimension < 0)
            throw new ArgumentOutOfRangeException(nameof(PooledTextDimension), PooledTextDimension, "The pooled text width must be positive, or 0 for none.");
        if (!(MlpRatio > 0) || double.IsInfinity(MlpRatio) || (int)(checked(NumHeads * HeadDimension) * MlpRatio) < 1)
            throw new ArgumentOutOfRangeException(nameof(MlpRatio), MlpRatio, "The feed-forward width must be positive and finite.");
        if (double.IsNaN(GuidanceScale) || double.IsInfinity(GuidanceScale))
            throw new ArgumentOutOfRangeException(nameof(GuidanceScale), GuidanceScale, "The guidance scale must be finite.");
        if (!(RotaryTheta > 0) || double.IsInfinity(RotaryTheta))
            throw new ArgumentOutOfRangeException(nameof(RotaryTheta), RotaryTheta, "The base of the frequencies must be positive and finite.");
        var axes = _rotaryAxisDimensions;
        if (axes.Length != axisCount || axes.Any(axis => axis < 0 || axis % 2 != 0) || axes[1] == 0 || axes[2] == 0 || axes.Sum() != HeadDimension)
            throw new ArgumentException(
                $"RotaryAxisDimensions must be {(axisCount == 3 ? "three" : "four")} even numbers that add up to HeadDimension ({HeadDimension}), with at least 2 for the "
                + $"row and for the column; got {string.Join(", ", axes)}.", nameof(RotaryAxisDimensions));
    }

    private static void Positive(int value, string name)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(name, value, "The value must be positive.");
    }
}
