using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for FastSAM (Fast Segment Anything: YOLOv8-seg with one "object" class).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults are the paper's: the FastSAM-x network and the inference settings of the
/// official repository's <c>Inference.py</c> (confidence 0.4, NMS IoU 0.9, at most 300 masks).</para>
/// </remarks>
public class FastSAMOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public FastSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public FastSAMOptions(FastSAMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        ConfidenceThreshold = other.ConfidenceThreshold;
        IouThreshold = other.IouThreshold;
        MaxDetections = other.MaxDetections;
    }

    /// <summary>
    /// Which published checkpoint's network to build: FastSAM-x (yolov8x-seg, the paper's model) by default, or
    /// FastSAM-s (yolov8s-seg).
    /// </summary>
    public FastSAMModelSize ModelSize { get; set; } = FastSAMModelSize.X;

    /// <summary>
    /// The confidence a mask needs to be kept (ultralytics' <c>conf</c>). Default: 0.4, the official
    /// <c>Inference.py</c> default.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The post-processing of everything mode and the prompts reads it; Predict returns the raw Segment head output and training uses the loss, neither of which it changes. FastSAMReferenceTests checks it against FastSAMPredictor.")]
    public double ConfidenceThreshold { get; set; } = 0.4;

    /// <summary>
    /// The box IoU above which non-maximum suppression drops the less confident of two masks (ultralytics'
    /// <c>iou</c>). Default: 0.9, the official <c>Inference.py</c> default.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The post-processing of everything mode and the prompts reads it; Predict returns the raw Segment head output and training uses the loss, neither of which it changes. FastSAMReferenceTests checks it against FastSAMPredictor.")]
    public double IouThreshold { get; set; } = 0.9;

    /// <summary>The most masks kept per image (ultralytics' <c>max_det</c>). Default: 300.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The post-processing of everything mode and the prompts reads it; Predict returns the raw Segment head output and training uses the loss, neither of which it changes. FastSAMReferenceTests checks it against FastSAMPredictor.")]
    public int MaxDetections { get; set; } = 300;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), when a threshold is outside [0, 1],
    /// or when <see cref="MaxDetections"/> is not positive.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (!(ConfidenceThreshold >= 0 && ConfidenceThreshold <= 1)) // also rejects NaN
            throw new ArgumentException($"ConfidenceThreshold must be in [0, 1]; got {ConfidenceThreshold}.", nameof(ConfidenceThreshold));
        if (!(IouThreshold >= 0 && IouThreshold <= 1)) // also rejects NaN
            throw new ArgumentException($"IouThreshold must be in [0, 1]; got {IouThreshold}.", nameof(IouThreshold));
        if (MaxDetections <= 0)
            throw new ArgumentException($"MaxDetections must be positive; got {MaxDetections}.", nameof(MaxDetections));
    }
}
