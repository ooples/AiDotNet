using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// Grounding DINO: open-set detection combining DINO with grounded pre-training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Grounding DINO (Liu et al. 2023) finds the regions of an image that a caption's phrases name. A Swin image backbone
/// and a BERT text backbone feed a feature enhancer that fuses the two (vision-text bi-attention, text self-attention,
/// deformable image self-attention); language-guided query selection keeps the 900 encoder tokens most similar to the
/// text; a cross-modality decoder refines them into boxes; and each box is scored against every caption token. The
/// network is the official one (checked against Hugging Face's port of IDEA-Research/GroundingDINO to 1e-8).
/// </para>
/// <para>
/// A caption lists what to find as period-separated phrases ("cat . remote control ."). <see cref="GroundingDetectorBase{T}.Ground"/> returns
/// every query whose best token probability exceeds the box threshold (0.35), with the words whose tokens exceed the
/// text threshold (0.25), as the official <c>predict</c> does. Images are read at the size given, in 0..1, and
/// normalized with the ImageNet mean and deviation; the official demo resizes the shorter side to 800 first.
/// </para>
/// <para>
/// Training takes grounded phrases (<see cref="GroundingDetectorBase{T}.TrainGrounding"/>): the paper's loss of Hungarian matching, a
/// contrastive focal loss over the caption's tokens, and L1 and GIoU box losses, on every decoder layer and the
/// encoder's selected queries. A tensor target cannot carry phrases, so <see cref="NeuralNetworkBase{T}.Train"/> refuses one.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection" (Liu et al., 2023)</item></list></para>
/// <para><b>For Beginners:</b> Grounding DINO detects objects that you describe in words, so it is not limited to a
/// fixed list of categories. Default values follow the released model.</para>
/// </remarks>
/// <example>
/// <code>
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, 32, 32);
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ObjectDetection,
///     inputHeight: 800, inputWidth: 800, inputDepth: 3, outputSize: 256);
/// var model = new GroundingDINO&lt;double&gt;(architecture, new GroundingDINOOptions());
/// var detections = model.Ground(image, "cat . remote control .");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection",
    "https://arxiv.org/abs/2303.05499",
    Year = 2024,
    Authors = "Liu et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 1e-4,
                MaxGradientNorm = 0.1,
                Source = "Liu et al. 2023, hyperparameter table: AdamW with a learning rate of 1e-4, a "
                        + "weight decay of 0.0001 and a clip max norm of 0.1. The 1e-5 rates the table "
                        + "also lists apply to the image and text backbones separately, which one "
                        + "optimizer over all parameters cannot express.")]
public partial class GroundingDINO<T> : GroundingDetectorBase<T>
{
    private readonly GroundingDINOOptions _options;

    public GroundingDINO(
        NeuralNetworkArchitecture<T> architecture,
        GroundingDINOOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : this(architecture, optimizer, options ?? new GroundingDINOOptions())
    {
    }

    private GroundingDINO(NeuralNetworkArchitecture<T> architecture, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        GroundingDINOOptions options)
        : base(architecture, options, optimizer)
    {
        _options = options;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "GroundingDINO",
            Description = "Grounding DINO (Liu et al., 2023): open-set detection of the regions a caption names.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "GroundingDINO";
        m.AdditionalInfo["NumQueryPositions"] = _options.NumQueryPositions.ToString();
        return m;
    }
}
