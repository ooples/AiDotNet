using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The network of FLUX.2. The defaults are FLUX.2 [dev]'s.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults build the published network of 32 billion parameters.
/// <see cref="Flux2TransformerOptions(Flux2Variant)"/> gives the smaller published ones. Lower <see cref="NumJointLayers"/>,
/// <see cref="NumSingleLayers"/> and <see cref="NumHeads"/> for one of your own, or set <see cref="Pretrained"/> to load trained
/// weights.</para>
/// </remarks>
public class Flux2TransformerOptions : ModelOptions
{
    private const string Source = "black-forest-labs/flux2 src/flux2/model.py: Flux2Params";
    private int[] _rotaryAxisDimensions = { 32, 32, 32, 32 };

    /// <summary>Initializes the options with FLUX.2 [dev]'s network.</summary>
    public Flux2TransformerOptions()
    {
    }

    /// <summary>Initializes the options with a variant's published network.</summary>
    /// <param name="variant">The published model.</param>
    /// <exception cref="ArgumentOutOfRangeException">There is no such variant.</exception>
    public Flux2TransformerOptions(Flux2Variant variant)
    {
        // Klein4BParams and Klein9BParams of the same file.
        switch (variant)
        {
            case Flux2Variant.Dev:
                return;
            case Flux2Variant.Klein4B or Flux2Variant.KleinBase4B:
                (NumHeads, NumJointLayers, NumSingleLayers, ContextDimension) = (24, 5, 20, 7680);
                break;
            case Flux2Variant.Klein9B or Flux2Variant.KleinBase9B:
                (NumHeads, NumJointLayers, NumSingleLayers, ContextDimension) = (32, 8, 24, 12288);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(variant), variant, "There is no such FLUX.2 variant.");
        }
        UseGuidanceEmbedding = false;
    }

    /// <summary>Copies every setting of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public Flux2TransformerOptions(Flux2TransformerOptions other)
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
        UseGuidanceEmbedding = other.UseGuidanceEmbedding;
        GuidanceScale = other.GuidanceScale;
        RotaryAxisDimensions = other.RotaryAxisDimensions;
        RotaryTheta = other.RotaryTheta;
        Pretrained = other.Pretrained;
    }

    /// <summary>
    /// A copy with the sizes a diffusion model's options set. Another number of heads keeps the width, and another head width is
    /// split evenly over the rotary axes, the text taking the rest.
    /// </summary>
    internal Flux2TransformerOptions With(DiffusionNoisePredictorOptions size)
    {
        int heads = size.NumHeads ?? NumHeads;
        int headWidth = MMDiTOptions.HeadWidth(size.HiddenSize ?? checked(NumHeads * HeadDimension), heads);
        var sized = new Flux2TransformerOptions(this)
        {
            NumJointLayers = size.NumLayers ?? NumJointLayers,
            NumSingleLayers = size.NumSingleLayers ?? NumSingleLayers,
            NumHeads = heads,
            HeadDimension = headWidth,
        };
        if (headWidth == HeadDimension) return sized;
        int axis = headWidth / 8 * 2;
        if (axis == 0)
            throw new ArgumentException($"A head of width {headWidth} is too narrow for four rotary axes; it needs at least 8.", nameof(size));
        sized.RotaryAxisDimensions = new[] { axis, axis, axis, headWidth - 3 * axis };
        return sized;
    }

    /// <summary>The latent channels the network reads, before a patch is packed into a token. Default: 32.</summary>
    [PaperDefault(32, Source = Source + ", in_channels = 128, a packed 2x2 patch of the autoencoder's 32 channels")]
    public int InputChannels { get; set; } = 32;

    /// <summary>The channels the network predicts. Null, the default, predicts as many as it reads.</summary>
    public int? OutputChannels { get; set; }

    /// <summary>The side of a latent patch that becomes one token. Default: 2.</summary>
    [PaperDefault(2, Source = "black-forest-labs/flux2 src/flux2/autoencoder.py: ps = [2, 2]")]
    public int PatchSize { get; set; } = 2;

    /// <summary>The number of joint blocks, in which text and image have weights of their own. Default: 8.</summary>
    [PaperDefault(8, Source = Source + ", depth")]
    public int NumJointLayers { get; set; } = 8;

    /// <summary>The number of single-stream blocks after them, in which text and image share weights; 0 for none. Default: 48.</summary>
    [PaperDefault(48, Source = Source + ", depth_single_blocks")]
    public int NumSingleLayers { get; set; } = 48;

    /// <summary>The number of attention heads. The network is this times <see cref="HeadDimension"/> wide. Default: 48.</summary>
    [PaperDefault(48, Source = Source + ", num_heads")]
    public int NumHeads { get; set; } = 48;

    /// <summary>The width of one attention head, the sum of <see cref="RotaryAxisDimensions"/>. Default: 128.</summary>
    [PaperDefault(128, Source = Source + ", hidden_size = 6144 over num_heads = 48")]
    public int HeadDimension { get; set; } = 128;

    /// <summary>The feed-forward width as a multiple of the network's, after the gate. Default: 3.</summary>
    [PaperDefault(3.0, Source = Source + ", mlp_ratio")]
    public double MlpRatio { get; set; } = 3.0;

    /// <summary>The width of the text states, three layers of the text encoder side by side. Default: 15360, Mistral Small 3's.</summary>
    [PaperDefault(15360, Source = Source + ", context_in_dim")]
    public int ContextDimension { get; set; } = 15360;

    /// <summary>
    /// Whether the network reads the guidance scale as an input, as FLUX.2 [dev] does. It then needs one prediction a step
    /// instead of two and takes no negative prompt. Default: true.
    /// </summary>
    [PaperDefault(true, Source = Source + ", use_guidance_embed; false for the klein models")]
    public bool UseGuidanceEmbedding { get; set; } = true;

    /// <summary>The guidance scale the network reads when a prediction gives none. Default: 4.</summary>
    [PaperDefault(4.0, Source = "black-forest-labs/flux2 src/flux2/util.py: guidance of flux.2-dev")]
    public double GuidanceScale { get; set; } = 4.0;

    /// <summary>
    /// How many of a head's channels turn with a token's position in the sequence, its row, its column and, for a word, its place
    /// in the text. Text and image tokens all have sequence position 0. Default: 32 each.
    /// </summary>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    [PaperDefault(new[] { 32, 32, 32, 32 }, Source = Source + ", axes_dim")]
    public int[] RotaryAxisDimensions
    {
        get => (int[])_rotaryAxisDimensions.Clone();
        set => _rotaryAxisDimensions = (int[])(value ?? throw new ArgumentNullException(nameof(value))).Clone();
    }

    /// <summary>The base of the rotary frequencies. Default: 2000.</summary>
    [PaperDefault(2000.0, Source = Source + ", theta")]
    public double RotaryTheta { get; set; } = 2000;

    /// <summary>
    /// The published transformer to load, for example a pipeline repository's <c>transformer</c> folder in diffusers' format.
    /// The other options must describe its network. Null, the default, starts from random weights.
    /// </summary>
    public PretrainedSource? Pretrained { get; set; }

    // The settings FLUX.2 shares with FLUX.1, whose checks and network they go through.
    private FluxTransformerOptions Shared() => new()
    {
        Seed = Seed,
        InputChannels = InputChannels,
        OutputChannels = OutputChannels,
        PatchSize = PatchSize,
        NumJointLayers = NumJointLayers,
        NumSingleLayers = NumSingleLayers,
        NumHeads = NumHeads,
        HeadDimension = HeadDimension,
        MlpRatio = MlpRatio,
        ContextDimension = ContextDimension,
        PooledTextDimension = 0,
        UseGuidanceEmbedding = UseGuidanceEmbedding,
        GuidanceScale = GuidanceScale,
        RotaryAxisDimensions = RotaryAxisDimensions,
        RotaryTheta = RotaryTheta,
        Pretrained = Pretrained,
    };

    /// <summary>The parts of this network that it shares with Stable Diffusion 3's.</summary>
    internal MMDiTOptions Network()
    {
        Validate();
        return Shared().NetworkOfCheckedOptions();
    }

    /// <summary>The parts of this network that Stable Diffusion 3's does not have.</summary>
    internal JointTransformerDesign Design()
    {
        var design = Shared().Design();
        design.IsFlux2 = true;
        return design;
    }

    /// <summary>Throws when these settings do not describe a network.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size is not positive, or a scale is not a finite number.</exception>
    /// <exception cref="ArgumentException"><see cref="RotaryAxisDimensions"/> is not four even numbers that add up to
    /// <see cref="HeadDimension"/>, with at least 2 channels for the row and for the column.</exception>
    public void Validate() => Shared().Validate(axisCount: 4);
}
