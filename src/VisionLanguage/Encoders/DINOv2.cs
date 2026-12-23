using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// DINOv2 self-supervised vision encoder producing universal visual features without labels.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DINOv2 (Oquab et al., 2024) trains ViT with iBOT masked image modeling + DINO self-distillation
/// on LVD-142M curated images. The model produces features usable for classification, segmentation, and depth
/// estimation via linear probing: <see cref="VisionTransformerEncoderBase{T}.EncodeImage"/> gives one vector per image and
/// <see cref="VisionTransformerEncoderBase{T}.EncodePatches"/> one per patch.
/// </para>
/// <para>The defaults are ViT-B/14, <c>facebook/dinov2-base</c>; <see cref="DINOv2Options"/> lists the other sizes. The variants with
/// register tokens (Darcet et al., 2024, "Vision Transformers Need Registers") have
/// <see cref="DINOv2Options.UseRegisterTokens"/> set. Load the published weights with
/// <see cref="VisionTransformerEncoderBase{T}.LoadPretrainedWeights"/>.</para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "DINOv2: Learning Robust Visual Features without Supervision" (Oquab et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> DINOv2 from Meta learns powerful visual features without any
/// labeled data using self-supervised training on 142 million curated images. Its features
/// are so general that a simple linear classifier on top achieves strong results for image
/// classification, segmentation, and depth estimation — making it a universal vision backbone.
/// Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DINOv2 model for self-supervised visual feature extraction
/// // producing universal features for classification, segmentation, and depth
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 768);
///
/// var model = new DINOv2&lt;double&gt;(architecture, new DINOv2Options());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);    // [768]
/// Tensor&lt;double&gt; patches = model.EncodePatches(image);    // [768, 16, 16]
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "DINOv2: Learning Robust Visual Features without Supervision",
    "https://arxiv.org/abs/2304.07193",
    Year = 2024,
    Authors = "Oquab et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, ReferenceBatchSize = 2048, MaxGradientNorm = 3,
                WarmupSteps = 100000, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Oquab et al. 2023, Table 16: AdamW with a learning rate of 1e-3 and a batch "
                        + "size of 2048 for the S, B and L models, warming up over 100k iterations; the "
                        + "g model uses 3.5e-4 at a batch of 3072. No weight decay is declared because "
                        + "the paper schedules it on a cosine of its own rather than holding one value. The official code clips "
                        + "the gradient norm of the backbone at 3.")]
public partial class DINOv2<T> : VisionTransformerEncoderBase<T>
{
    private readonly DINOv2Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;

    /// <summary>Creates a model that runs an exported ONNX graph.</summary>
    /// <param name="architecture">The input's shape.</param>
    /// <param name="modelPath">The graph.</param>
    /// <param name="options">The settings; null for ViT-B/14.</param>
    public DINOv2(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        DINOv2Options? options = null
    )
        : base(architecture, maxGradNorm: 3)
    {
        _options = options ?? new DINOv2Options();
        Options = _options;
        _useNativeMode = false;
        UseOptions();
        UseOnnx(modelPath);
    }

    /// <summary>Creates a model with its own network, which can be trained and can load the published weights.</summary>
    /// <param name="architecture">The input's shape. Images of other sizes work too.</param>
    /// <param name="options">The settings; null for ViT-B/14.</param>
    /// <param name="optimizer">The optimizer; null for the paper's.</param>
    public DINOv2(
        NeuralNetworkArchitecture<T> architecture,
        DINOv2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture, maxGradNorm: 3)
    {
        _options = options ?? new DINOv2Options();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        UseOptions();
        InitializeLayers();
    }

    private protected override VisionEncoderOptions EncoderOptions => _options;

    private int Registers => _options.UseRegisterTokens ? _options.NumRegisterTokens : 0;

    private protected override VisionTowerConfiguration TowerConfiguration()
    {
        int inner = _options.EmbeddingDim * _options.FfnMultiplier;
        return new VisionTowerConfiguration
        {
            ImageHeight = _options.ImageSize, ImageWidth = _options.ImageSize, PatchSize = _options.PatchSize,
            Hidden = _options.EmbeddingDim, Layers = _options.NumLayers, Heads = _options.NumHeads,
            // The gated block keeps two thirds of the width, rounded up to a multiple of 8.
            Intermediate = _options.UseSwiGLU ? (inner * 2 / 3 + 7) / 8 * 8 : inner,
            GatedFeedForward = _options.UseSwiGLU, Activation = _options.UseSwiGLU ? VisionActivation.Silu : VisionActivation.Gelu,
            RegisterTokens = Registers, MaskToken = true, LayerScale = _options.LayerScaleInit,
            // The published models with registers resize the positions differently from those without.
            PositionResize = Registers > 0 ? VisionPositionResize.BicubicAntialias : VisionPositionResize.BicubicOffset,
            Dropout = _options.DropoutRate, DropPathRate = _options.DropPathRate, Initialization = VisionInitialization.Dinov2,
        };
    }

    private protected override VisionTowerNames CheckpointNames(TorchTensorSource checkpoint) =>
        (checkpoint.Contains("cls_token"), _options.UseSwiGLU) switch
        {
            (true, false) => VisionTowerNames.Dinov2Original,
            (true, true) => VisionTowerNames.Dinov2OriginalGated,
            (false, false) => VisionTowerNames.Dinov2,
            _ => VisionTowerNames.Dinov2Gated,
        };

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "DINOv2-Native" : "DINOv2-ONNX",
            Description =
                "DINOv2: Learning Robust Visual Features without Supervision (Oquab et al., 2024)",
            FeatureCount = _options.EmbeddingDim,
            Complexity = _options.NumLayers,
        };
        m.AdditionalInfo["Architecture"] = "DINOv2";
        m.AdditionalInfo["RegisterTokens"] = Registers.ToString();
        return m;
    }
}
