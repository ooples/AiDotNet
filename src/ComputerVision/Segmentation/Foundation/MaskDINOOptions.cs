using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the Mask DINO model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Mask DINO unifies detection and segmentation in one framework.
/// Options inherit from NeuralNetworkOptions and provide defaults suitable for most use cases.
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.01, Source = "Li et al. 2023 (Mask DINO), Base-COCO-InstanceSegmentation.yaml: SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 0.01")]
public class MaskDINOOptions : CustomBackboneSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MaskDINOOptions()
    {
        NumClasses = 80;   // COCO
        NumQueries = 300;
        DropRate = 0.0;   // configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml MODEL.MaskDINO.DROPOUT
        MaxGradNorm = 0.01;   // configs/coco/instance-segmentation/Base-COCO-InstanceSegmentation.yaml:32 SOLVER.CLIP_GRADIENTS.CLIP_VALUE (full_model)
        ModelSize = MaskDINOModelSize.R50;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MaskDINOOptions(MaskDINOOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        NumClasses = other.NumClasses;
        NumQueries = other.NumQueries;
        DropRate = other.DropRate;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        CustomLayerRole = other.CustomLayerRole;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        ArchitectureOverride = other.ArchitectureOverride;
    }

    /// <summary>
    /// Gets or sets the backbone size variant. Default: <see cref="MaskDINOModelSize.R50"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of backbone to use. A larger one is more
    /// accurate and slower.</para>
    /// </remarks>
    public MaskDINOModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate() => ValidateCore();

    /// <summary>
    /// Replaces the paper configuration of the backbone, pixel decoder and query decoder (tests build reduced widths
    /// through it; the class count always comes from <c>NumClasses</c>). Null builds the paper configuration.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.MaskDinoNetworkConfiguration? ArchitectureOverride { get; set; }
}
