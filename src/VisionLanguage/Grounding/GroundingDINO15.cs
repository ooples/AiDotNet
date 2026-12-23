using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// Grounding DINO 1.5 Edge: open-set detection fast enough for edge devices.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Grounding DINO 1.5 (Ren et al. 2024) keeps Grounding DINO's dual encoder, language-guided query selection and
/// cross-modality decoder. Its Edge model replaces the image backbone by EfficientViT-L1 and the feature enhancer by an
/// efficient one: the text is fused with the coarsest image level (P5) only, that level's tokens use plain instead of
/// deformable self-attention, and RT-DETR's cross-scale fusion then brings in the finer levels (P3 and P4). Its Pro model
/// has an EVA-02 ViT-L backbone, which this library does not have; choosing it throws a clear error.
/// </para>
/// <para>
/// <b>Built from the paper:</b> neither code nor weights were released. The backbone is checked against timm's port of the
/// official EfficientViT, the cross-scale fusion against Hugging Face's RT-DETR, and everything the paper keeps is Grounding
/// DINO's network. What the paper leaves open follows Grounding DINO: six enhancer and six decoder layers, 256 channels, 900
/// queries, the loss and the optimizer. The three fused levels go to the decoder without an extra level.
/// </para>
/// <para>
/// The paper trains with more negative samples but does not say how many. Name phrases that are not in the image in the
/// caption given to <see cref="GroundingDetectorBase{T}.TrainGrounding"/>: a phrase without a box is a negative.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Grounding DINO 1.5: Advance the 'Edge' of Open-Set Object Detection" (Ren et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> This model finds objects that you describe in words. It is a faster relative of
/// <see cref="GroundingDINO{T}"/> and is used the same way. It starts untrained, because its weights were never
/// published.</para>
/// </remarks>
/// <example>
/// <code>
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, 64, 64);
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ObjectDetection,
///     inputHeight: 640, inputWidth: 640, inputDepth: 3, outputSize: 256);
/// var model = new GroundingDINO15&lt;double&gt;(architecture, new GroundingDINO15Options());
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
    "Grounding DINO 1.5: Advance the Edge of Open-Set Object Detection",
    "https://arxiv.org/abs/2405.10300",
    Year = 2024,
    Authors = "Ren et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 1e-4,
                MaxGradientNorm = 0.1,
                Source = "The Grounding DINO 1.5 paper gives no optimizer. This is Grounding DINO's (Liu et al. 2023, "
                        + "hyperparameter table), on which it builds: AdamW, learning rate 1e-4, weight decay 0.0001, "
                        + "clip max norm 0.1.")]
public partial class GroundingDINO15<T> : GroundingDetectorBase<T>
{
    private readonly GroundingDINO15Options _options;

    /// <summary>Creates the model with the network its options describe, untrained.</summary>
    /// <param name="architecture">The input and output shape.</param>
    /// <param name="options">The options; the Edge model's when omitted.</param>
    /// <param name="optimizer">The optimizer; Grounding DINO's AdamW when omitted.</param>
    /// <exception cref="NotSupportedException">The options ask for the Pro model, whose backbone is not available.</exception>
    public GroundingDINO15(
        NeuralNetworkArchitecture<T> architecture,
        GroundingDINO15Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : this(architecture, optimizer, options ?? new GroundingDINO15Options())
    {
    }

    private GroundingDINO15(NeuralNetworkArchitecture<T> architecture, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        GroundingDINO15Options options)
        : base(architecture, options, optimizer)
    {
        _options = options;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "GroundingDINO15",
            Description = "Grounding DINO 1.5 Edge (Ren et al., 2024), built from its paper: open-set detection of the regions a caption names.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "GroundingDINO-1.5";
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumQueryPositions"] = _options.NumQueryPositions.ToString();
        return m;
    }
}
