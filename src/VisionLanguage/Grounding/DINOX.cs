using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>What DINO-X returns for each object besides its box.</summary>
[Flags]
public enum DINOXOutputs
{
    /// <summary>Boxes only.</summary>
    Boxes = 0,

    /// <summary>A mask per object.</summary>
    Masks = 1,

    /// <summary>17 keypoints per object, read as a person's.</summary>
    PersonKeypoints = 2,

    /// <summary>21 keypoints per object, read as a hand's.</summary>
    HandKeypoints = 4,
}

/// <summary>An example of what to look for: boxes or points on an image.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="Boxes">Boxes around objects of the kind; their phrases are not read.</param>
/// <param name="Points">Points on objects of the kind.</param>
/// <param name="Image">The image they are on, <c>[3, H, W]</c> with values in 0..1; the searched image when null.</param>
public sealed record DINOXExample<T>(IReadOnlyList<GroundingBox>? Boxes = null, IReadOnlyList<GroundingKeypoint>? Points = null, Tensor<T>? Image = null);

/// <summary>What DINO-X looks for: words, examples, both, or a custom prompt.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="Name">The name its detections carry. Without <paramref name="Text"/> and <paramref name="Examples"/> it is also
/// what the model reads: words, or one of <see cref="DINOXOptions.CustomPrompts"/>.</param>
/// <param name="Text">Words describing the object, when they differ from the name or go together with examples.</param>
/// <param name="Examples">Examples of the object. Several images average into one prompt; words and examples together are
/// averaged too.</param>
public sealed record DINOXPrompt<T>(string Name, string? Text = null, IReadOnlyList<DINOXExample<T>>? Examples = null);

/// <summary>An object DINO-X found.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="Region">Its box, score and the name of the prompt it answers.</param>
public sealed record DINOXDetection<T>(GroundingDetection<T> Region)
{
    /// <summary>Its mask <c>[H, W]</c> at the image's size, 1 on the object and 0 elsewhere; null when not asked for.</summary>
    public Tensor<T>? Mask { get; init; }

    /// <summary>Its 17 keypoints as a person, in COCO's order; null when not asked for.</summary>
    public IReadOnlyList<GroundingKeypoint>? PersonKeypoints { get; init; }

    /// <summary>Its 21 keypoints as a hand; null when not asked for.</summary>
    public IReadOnlyList<GroundingKeypoint>? HandKeypoints { get; init; }
}

/// <summary>
/// DINO-X Edge: open-world detection by words, examples or learned prompts, with masks and keypoints.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DINO-X (Ren et al. 2024) keeps the detector of Grounding DINO 1.5 and changes what it is asked with and what it returns.
/// Each prompt is one token: a phrase through CLIP's text encoder, boxes or points on an image through T-Rex2's visual prompt
/// encoder, or a learned embedding, such as the one for any object. A mask head compares each detection with a stride-4 map
/// of the image, and two keypoint heads turn a detection into the keypoints of a person or a hand.
/// </para>
/// <para>
/// <b>Built from the paper:</b> neither code nor weights were released, so no output can be compared with the original. Parts
/// it takes from other papers follow those: Grounding DINO 1.5 Edge's detector on an EfficientViT-L2, T-Rex2's prompt encoder
/// and training cycle, Mask2Former's mask head and losses, ED-Pose's keypoint decoder. The visual prompts are read from the
/// image before it meets any prompt, since the enhanced image already depends on them.
/// </para>
/// <para>
/// <b>What the paper leaves out, and this class does not have:</b> the Pro model, whose ViT backbone the paper does not
/// specify (<see cref="DINOXVariant.Pro"/> throws); the language head, whose language model it does not name; and the
/// distillation of Edge from Pro, for which there is no Pro. T-Rex2's denoising queries are left out of training.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "DINO-X: A Unified Vision Model for Open-World Object Detection and Understanding" (Ren et al., 2024)</item>
/// <item>Paper: "T-Rex2: Towards Generic Object Detection via Text-Visual Prompt Synergy" (Jiang et al., 2024)</item>
/// </list></para>
/// <para><b>For Beginners:</b> This model finds objects. Tell it what to look for in words, or show it: mark one object, and
/// it finds the others like it. It starts untrained, because its weights were never published.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ObjectDetection,
///     inputHeight: 640, inputWidth: 640, inputDepth: 3, outputSize: 256);
/// var model = new DINOX&lt;double&gt;(architecture, new DINOXOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 640, 640);
/// var marked = new DINOXExample&lt;double&gt;(new[] { new GroundingBox("screw", 0.1, 0.1, 0.2, 0.2) });
/// var screws = model.Perceive(image, new[] { new DINOXPrompt&lt;double&gt;("screw", Examples: new[] { marked }) }, DINOXOutputs.Masks);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "DINO-X: A Unified Vision Model for Open-World Object Detection and Understanding",
    "https://arxiv.org/abs/2411.14347",
    Year = 2024,
    Authors = "Ren et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 1e-4, MaxGradientNorm = 0.1,
                Source = "The DINO-X paper gives no optimizer. AdamW at 1e-4 (1e-5 for the backbone and text encoder) is T-Rex2's "
                        + "(Jiang et al. 2024, section 4.2); weight decay 0.0001 and clip max norm 0.1 are Grounding DINO's (Liu et "
                        + "al. 2023, hyperparameter table), on whose detector it builds.")]
public partial class DINOX<T> : GroundingDetectorBase<T>
{
    private readonly DINOXOptions _options;

    /// <summary>Creates the model with the network its options describe, untrained.</summary>
    /// <param name="architecture">The input and output shape.</param>
    /// <param name="options">The options; the Edge model's when omitted.</param>
    /// <param name="optimizer">The optimizer; the paper's AdamW when omitted.</param>
    /// <exception cref="NotSupportedException">The options ask for the Pro model, which the paper does not specify.</exception>
    public DINOX(
        NeuralNetworkArchitecture<T> architecture,
        DINOXOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : this(architecture, optimizer, options ?? new DINOXOptions())
    {
    }

    private DINOX(NeuralNetworkArchitecture<T> architecture, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, DINOXOptions options)
        : base(architecture, options, optimizer)
    {
        _options = options;
    }

    private protected override IGroundingDetector<T> CreateDetector(List<LayerBase<T>> layers, GroundingDetectorOptions options, int seed)
        => new DinoXDetector<T>(Engine, layers, (DINOXOptions)options, seed);

    private DinoXDetector<T> Prompted => (DinoXDetector<T>)Detector;

    /// <summary>The network.</summary>
    internal DinoXNetwork<T> PromptedNetwork => Prompted.Network;

    /// <inheritdoc/>
    internal override GroundingDinoNetwork<T> Network => PromptedNetwork.Detector;

    /// <summary>The objects the prompts ask for, the highest scoring first, with masks and keypoints where asked for.</summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="prompts">What to look for.</param>
    /// <param name="outputs">What to return besides boxes.</param>
    public IReadOnlyList<DINOXDetection<T>> Perceive(Tensor<T> image, IReadOnlyList<DINOXPrompt<T>> prompts, DINOXOutputs outputs = DINOXOutputs.Boxes)
    {
        ThrowIfDisposed();
        return Prompted.Perceive(GroundingDinoDetector<T>.Batched(Engine, image), prompts, outputs);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "DINOX",
            Description = "DINO-X Edge (Ren et al., 2024), built from its paper: detection by words, examples or learned prompts, with masks and keypoints.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "DINO-X";
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["TrainingStage"] = _options.TrainingStage.ToString();
        m.AdditionalInfo["NumQueryPositions"] = _options.NumQueryPositions.ToString();
        return m;
    }
}
