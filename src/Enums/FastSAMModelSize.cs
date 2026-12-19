namespace AiDotNet.Enums;

/// <summary>
/// The two published FastSAM checkpoints.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> FastSAM is YOLOv8-seg trained with a single "object" class on 2% of SA-1B. It was
/// released at two sizes: the small one is faster, the extra-large one (the paper's model) is more accurate.
/// </para>
/// <para>
/// <b>Reference:</b> Zhao et al., "Fast Segment Anything", arXiv 2306.12156 (2023); CASIA-IVA-Lab/FastSAM.
/// </para>
/// </remarks>
public enum FastSAMModelSize
{
    /// <summary>FastSAM-s: the yolov8s-seg network (11.8M parameters).</summary>
    S,

    /// <summary>FastSAM-x: the yolov8x-seg network (72M parameters), the paper's model and the default.</summary>
    X,
}
