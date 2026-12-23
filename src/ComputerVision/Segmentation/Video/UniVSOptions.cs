using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Video;

/// <summary>
/// Configuration options for UniVS universal video segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the UniVS model. Default values follow the original paper settings.</para>
/// </remarks>
public class UniVSOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public UniVSOptions()
    {
        NumClasses = 80;
        DropRate = 0.1;
        ModelSize = UniVSModelSize.R50;
        MaxGradNorm = 0.01;   // configs/univs/Base.yaml SOLVER.CLIP_GRADIENTS.CLIP_VALUE (full_model)
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public UniVSOptions(UniVSOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        CustomLayerRole = other.CustomLayerRole;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        NumQueries = other.NumQueries;
        ArchitectureOverride = other.ArchitectureOverride;
        NumPromptPoints = other.NumPromptPoints;
        PromptMemoryLength = other.PromptMemoryLength;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>UniVSModelSize.R50</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Most of these models were published in several sizes that
    /// trade accuracy against speed and memory. Picking a variant selects the widths and
    /// depths the paper reports for it; it is not a hint, it changes the network that gets
    /// built.
    /// </para>
    /// <para>
    /// Declared here rather than on <see cref="SegmentationModelOptions"/> because each
    /// model names its own variants with its own enum, so there is no shared type to
    /// declare.
    /// </para>
    /// </remarks>
    public UniVSModelSize ModelSize { get; set; }

    /// <summary>
    /// Gets or sets how many points the visual sampler takes from each visual prompt (a mask) to make its prompt
    /// tokens. Default: 32 (Li et al. 2024: "We sample 32 points per visual prompt").
    /// </summary>
    /// <value>A positive point count. The default is 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each visual prompt (a mask of the object) is described by up to this many sampled
    /// foreground pixel features. If the mask has fewer foreground pixels, all of them are used.</para>
    /// </remarks>
    public int NumPromptPoints { get; set; } = 32;

    /// <summary>
    /// Gets or sets how many of the most recent visual prompts each object's prompt memory pool keeps. Default: 5,
    /// the authors' configuration (<c>MODEL.UniVS.TEST.NUM_PREV_FRAMES_MEMORY = 5</c> in the official UniVS code,
    /// which slices the memory to its last five entries).
    /// </summary>
    /// <value>A positive count of prompts. The default is 5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each tracked object remembers its most recent prompts, up to this many. It counts
    /// whole prompts (one per frame), not the points sampled inside each.</para>
    /// </remarks>
    public int PromptMemoryLength { get; set; } = 5;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1).
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (double.IsNaN(MaxGradNorm) || double.IsInfinity(MaxGradNorm))
            throw new ArgumentOutOfRangeException(nameof(MaxGradNorm), "MaxGradNorm must be finite.");
    }

    /// <summary>
    /// Gets or sets what the layers supplied through the architecture stand for: the whole network (default), or the
    /// model's backbone. Not read when the architecture supplies no layers.
    /// </summary>
    /// <value>The default is <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>.</value>
    /// <remarks>
    /// <para>
    /// <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>: the layers run as a plain chain whose output is the
    /// per-pixel class scores. <see cref="AiDotNet.Enums.CustomLayerRole.Backbone"/>: UniVS builds its
    /// pixel decoder, query decoder and tracking
    /// on the layers' feature maps <c>[B, C, H, W]</c>, of any width; missing strides are resized from the maps there are.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Read only when the architecture supplies its own layers; the generated fixtures build the paper's network.")]
    public AiDotNet.Enums.CustomLayerRole CustomLayerRole { get; set; } = AiDotNet.Enums.CustomLayerRole.WholeNetwork;

    /// <summary>
    /// Replaces the paper configuration of the backbone, pixel decoder and query decoder (tests build reduced widths
    /// through it; the class count always comes from <c>NumClasses</c>). Null builds the paper configuration.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.Mask2FormerNetworkConfiguration? ArchitectureOverride { get; set; }

    /// <summary>Learnable object queries of the Mask2Former decoder (<c>NUM_OBJECT_QUERIES</c>, 200 in UniVS).</summary>
    public int NumQueries { get; set; } = 200;
}
