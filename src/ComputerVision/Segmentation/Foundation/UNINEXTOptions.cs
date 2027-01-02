using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the UNINEXT model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> UNINEXT reformulates 10+ instance perception tasks as object discovery
/// and retrieval. It achieves SOTA on 20+ benchmarks. Options inherit from NeuralNetworkOptions.
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.1, Source = "Yan et al. 2023 (UNINEXT), image_joint_r50.yaml: SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 0.1")]
public class UNINEXTOptions : CustomBackboneSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public UNINEXTOptions()
    {
        NumClasses = 80;   // COCO
        NumQueries = 900;   // Yan et al. 2023, Sec. 4.1
        DropRate = 0.0;   // projects/UNINEXT/configs/image_joint_r50.yaml MODEL.DDETRS.DROPOUT
        MaxGradNorm = 0.1;   // projects/UNINEXT/configs/image_joint_r50.yaml:45 SOLVER.CLIP_GRADIENTS.CLIP_VALUE (full_model)
        ModelSize = UNINEXTModelSize.R50;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public UNINEXTOptions(UNINEXTOptions other)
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
        ClassNames = other.ClassNames?.ToArray();
        ArchitectureOverride = other.ArchitectureOverride;
    }

    /// <summary>
    /// Gets or sets the backbone size variant.
    /// </summary>
    /// <value>The default is <see cref="UNINEXTModelSize.R50"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of backbone to use. A larger one is more
    /// accurate and slower.</para>
    /// </remarks>
    public UNINEXTModelSize ModelSize { get; set; }

    /// <summary>
    /// Gets or sets the names of the classes, one per class (null: "class 0", "class 1", ...). UNINEXT retrieves objects
    /// by prompts: with a text encoder (the <c>textEncoder</c> constructor) each name is encoded as one prompt embedding,
    /// fused with the image and scored against every query.
    /// </summary>
    /// <value>The default is <see langword="null"/>, which uses numbered labels starting at <c>class 0</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The words the model looks for, such as "person" or "car". Each becomes a prompt the
    /// model matches against the objects it finds.</para>
    /// </remarks>
    public string[]? ClassNames { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
        if (ClassNames is { } names && names.Length != NumClasses)
            throw new ArgumentException($"ClassNames has {names.Length} names but NumClasses is {NumClasses}.", nameof(ClassNames));
    }

    /// <summary>
    /// Replaces the paper configuration of the backbone, pixel decoder and query decoder (tests build reduced widths
    /// through it; the class count always comes from <c>NumClasses</c>). Null builds the paper configuration.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.MaskDinoNetworkConfiguration? ArchitectureOverride { get; set; }
}
