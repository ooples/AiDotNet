namespace AiDotNet.Enums;

/// <summary>
/// Selects which of DEVA's two decoupled networks a training call updates.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DEVA splits video segmentation into an image model (what is in each frame) and a temporal
/// propagation model (how masks move from one frame to the next). The paper trains them separately; this setting
/// tells <c>Train</c> which one the given examples are for.
/// </para>
/// <para>
/// <b>Reference:</b> Cheng et al., "Tracking Anything with Decoupled Video Segmentation", ICCV 2023.
/// </para>
/// </remarks>
public enum DEVATrainingStage
{
    /// <summary>The image-level segmentation model: an image <c>[C, H, W]</c> or batch <c>[B, C, H, W]</c> and its
    /// semantic target, trained with the Mask2Former set-prediction loss.</summary>
    ImageSegmentation = 0,

    /// <summary>The temporal propagation model: frame pairs <c>[N, 2, C, H, W]</c> (or one pair <c>[2, C, H, W]</c>) and
    /// the objects' masks in both frames <c>[N, 2, O, H, W]</c> (or <c>[2, O, H, W]</c>); each pair's first-frame masks
    /// are propagated to its second frame and scored against its masks, averaged over the pairs.</summary>
    TemporalPropagation = 1,
}
