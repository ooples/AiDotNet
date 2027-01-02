using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the MixedQueryTransformer (MQ-Former) model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MixedQueryTransformer dynamically melds instance and stuff queries via
/// cross-attention to scale across diverse datasets. Options inherit from NeuralNetworkOptions.
/// </para>
/// <para>
/// MQ-Former has no official code or configuration release, so the defaults the paper does not state (the transformer
/// <c>DropRate</c> and the full-model gradient clip <c>MaxGradNorm</c>) are Mask DINO's, the recipe it builds on.
/// </para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.01, Source = "Mask DINO recipe (Li et al. 2023), Base-COCO-InstanceSegmentation.yaml: SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 0.01")]
public class MixedQueryTransformerOptions : CustomBackboneSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MixedQueryTransformerOptions()
    {
        NumClasses = 133;   // COCO panoptic
        NumQueries = 300;   // conditional queries (Wang et al. 2024, Sec. 4.1)
        // MQ-Former (Wang et al. 2024, arXiv:2404.04469) has no official code or config release, and the paper states
        // neither a transformer dropout nor a gradient clip; both are Mask DINO's, the detectron2 recipe it builds on.
        DropRate = 0.0;   // Mask DINO: maskdino_R50_bs16_50ep_3s.yaml MODEL.MaskDINO.DROPOUT
        MaxGradNorm = 0.01;   // Mask DINO: Base-COCO-InstanceSegmentation.yaml:32 SOLVER.CLIP_GRADIENTS.CLIP_VALUE (full_model)
        ModelSize = MixedQueryTransformerModelSize.SwinBase;   // the paper's default image encoder
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MixedQueryTransformerOptions(MixedQueryTransformerOptions other)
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
        NumLearnableQueries = other.NumLearnableQueries;
        ArchitectureOverride = other.ArchitectureOverride;
        LearningRate = other.LearningRate;
        ClassNames = other.ClassNames?.ToArray();
    }

    /// <summary>
    /// Gets or sets the class labels a supplied text encoder embeds (one per class, in class order), or null for
    /// "class 0" to "class N-1". Unused without a text encoder.
    /// </summary>
    /// <value>The default is <see langword="null"/>, which uses numbered labels starting at <c>class 0</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> MQ-Former scores each object against the text embedding of every label, so labels
    /// from different datasets ("person", "pedestrian", ...) can share one model.</para>
    /// </remarks>
    public string[]? ClassNames { get; set; }

    /// <summary>
    /// Gets or sets the AdamW learning rate used when the model builds its own optimizer.
    /// </summary>
    /// <value>
    /// Defaults to 1e-4, the AdamW rate of the Mask2Former recipe this architecture builds on
    /// (arXiv:2404.04469).
    /// </value>
    /// <remarks>
    /// <para>
    /// The model previously constructed <c>AdamWOptimizer</c> with no options, so it trained at the
    /// library-wide AdamW default of 1e-3 -- an order of magnitude above the published rate, and not
    /// reachable by a caller short of building the whole optimizer. Supplying your own optimizer
    /// still wins; this is consulted only when the model has to build one.
    /// </para>
    /// <para><b>For Beginners:</b> How big a step the model takes each time it learns.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the backbone size variant.
    /// </summary>
    /// <value>The default is <see cref="MixedQueryTransformerModelSize.SwinBase"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of backbone to use. A larger one is more
    /// accurate and slower.</para>
    /// </remarks>
    public MixedQueryTransformerModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    /// <exception cref="ArgumentException">Thrown when <see cref="ClassNames"/> is set and does not hold one name per class.</exception>
    public void Validate()
    {
        ValidateCore();
        if (ClassNames is not null && ClassNames.Length != NumClasses)
            throw new ArgumentException($"ClassNames has {ClassNames.Length} names but NumClasses is {NumClasses}.", nameof(ClassNames));
    }

    /// <summary>
    /// Replaces the paper configuration of the backbone, pixel decoder and query decoder (tests build reduced widths
    /// through it; the class count always comes from <c>NumClasses</c>). Null builds the paper configuration.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.MaskDinoNetworkConfiguration? ArchitectureOverride { get; set; }

    /// <summary>
    /// Learnable queries mixed with the <see cref="PanopticSegmentationOptions.NumQueries"/> conditional queries the
    /// encoder selects (100 learnable and 300 conditional in Wang et al. 2024, Sec. 4.1).
    /// </summary>
    /// <value>The default is 100 (Wang et al. 2024, Sec. 4.1).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model learns these object queries during training and reuses them
    /// alongside the queries selected for each image. More queries require more memory and time.</para>
    /// </remarks>
    public int NumLearnableQueries { get; set; } = 100;
}
