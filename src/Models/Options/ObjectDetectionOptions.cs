namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for object detection models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Object detection finds and locates objects in images.
/// This class configures how the detection model works, including:
/// - Which architecture to use (YOLO, DETR, Faster R-CNN, etc.)
/// - Model size (smaller = faster, larger = more accurate)
/// - Detection thresholds (how confident the model must be)
/// </para>
/// </remarks>
public class ObjectDetectionOptions<T> : ModelOptions
{
    /// <summary>Creates options with the historical default seed of 42.</summary>
    public ObjectDetectionOptions()
    {
        Seed = 42;
    }

    /// <summary>
    /// The detection architecture to use.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Different architectures have different trade-offs:
    /// - YOLO: Very fast, good accuracy, great for real-time applications
    /// - DETR: Transformer-based, no anchors, cleaner but slower
    /// - Faster R-CNN: Two-stage, highest accuracy but slower
    /// </para>
    /// </remarks>
    public DetectionArchitecture Architecture { get; set; } = DetectionArchitecture.YOLOv8;

    /// <summary>
    /// The model size variant.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Larger models are more accurate but slower:
    /// - Nano: Fastest, lowest accuracy, good for edge devices
    /// - Small: Fast with reasonable accuracy
    /// - Medium: Balanced speed and accuracy (recommended)
    /// - Large: High accuracy, slower inference
    /// - XLarge: Highest accuracy, slowest
    /// </para>
    /// </remarks>
    public ModelSize Size { get; set; } = ModelSize.Medium;

    /// <summary>
    /// The backbone network type for feature extraction.
    /// </summary>
    public BackboneType Backbone { get; set; } = BackboneType.CSPDarknet;

    /// <summary>
    /// The neck architecture for multi-scale feature fusion.
    /// </summary>
    public NeckType Neck { get; set; } = NeckType.PANet;

    /// <summary>
    /// Number of object classes to detect.
    /// </summary>
    /// <remarks>
    /// <para>Default is 80 (COCO dataset classes).</para>
    /// </remarks>
    public int NumClasses { get; set; } = 80;

    /// <summary>
    /// Minimum confidence score for a detection to be kept.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Higher values mean fewer but more confident detections.
    /// Typical range: 0.25 to 0.5. Start with 0.25 and increase if you get too many false positives.</para>
    /// </remarks>
    public double ConfidenceThreshold { get; set; } = 0.25;

    /// <summary>
    /// IoU threshold for Non-Maximum Suppression (NMS).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> NMS removes duplicate detections of the same object.
    /// Lower values are more aggressive at removing overlapping boxes.
    /// Typical range: 0.4 to 0.6.</para>
    /// </remarks>
    public double NmsThreshold { get; set; } = 0.45;

    /// <summary>
    /// Whether Non-Maximum Suppression ignores the class labels.
    /// </summary>
    /// <remarks>
    /// <para>False (the default, as in ultralytics <c>non_max_suppression(agnostic=False)</c> and torchvision's
    /// <c>batched_nms</c>) suppresses a box only by an overlapping box of the <b>same</b> class, so a rider and the
    /// horse under them are both kept. True suppresses across classes, which helps when the classes are
    /// near-synonyms and the model tends to fire two labels on one object.</para>
    /// </remarks>
    public bool AgnosticNms { get; set; } = false;

    /// <summary>
    /// Maximum number of detections to return per image.
    /// </summary>
    public int MaxDetections { get; set; } = 300;

    /// <summary>
    /// Input image size [height, width] the model expects.
    /// </summary>
    /// <remarks>
    /// <para>Images will be resized to this size before detection.
    /// Common sizes: 320 (fast), 640 (balanced), 1280 (high accuracy).</para>
    /// </remarks>
    public int[] InputSize { get; set; } = new[] { 640, 640 };

    /// <summary>
    /// Whether to use multi-scale inference for better accuracy.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Multi-scale runs detection at multiple resolutions
    /// and combines results. More accurate but 2-3x slower.</para>
    /// </remarks>
    public bool UseMultiScale { get; set; } = false;

    /// <summary>
    /// Whether to use pre-trained weights (COCO dataset).
    /// </summary>
    public bool UsePretrained { get; set; } = true;

    /// <summary>
    /// Custom URL to download weights from.
    /// </summary>
    /// <remarks>
    /// <para>If null, uses the default weights URL for the selected architecture and size.</para>
    /// </remarks>
    public string? WeightsUrl { get; set; }

    /// <summary>
    /// Whether to freeze the backbone during fine-tuning.
    /// </summary>
    public bool FreezeBackbone { get; set; } = false;

    /// <summary>
    /// Class names for the detection classes.
    /// </summary>
    /// <remarks>
    /// <para>If null, uses COCO class names by default.</para>
    /// </remarks>
    public string[]? ClassNames { get; set; }

    /// <summary>
    /// Set prediction loss used by <c>TrainDetections</c> on DETR-family detectors, or null for the
    /// detector's published recipe (DETR, DINO or RT-DETR).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this empty to train with the settings from the model's paper.
    /// Set it to change the matching costs, loss weights or focal parameters. The classification form
    /// must match the detector's class head: softmax for DETR, sigmoid focal or varifocal for DINO and
    /// RT-DETR.</para>
    /// </remarks>
    public AiDotNet.ComputerVision.Detection.Losses.DetrSetLossOptions? SetPredictionLoss { get; set; }

    /// <summary>
    /// Task-aligned assignment and loss used by <c>TrainDetections</c> on anchor-free YOLO detectors
    /// (YOLOv8, YOLOv9, YOLOv10, YOLOv11), or null for the published defaults.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this empty to train with the published YOLO settings. Set it to
    /// change how many grid cells learn from each object or how strongly boxes, classes and box-edge
    /// distributions are corrected.</para>
    /// </remarks>
    public AiDotNet.ComputerVision.Detection.Losses.TaskAlignedLossOptions? TaskAlignedLoss { get; set; }

    /// <summary>
    /// Proposal and region-of-interest sampling and loss weights used by <c>TrainDetections</c> on Faster R-CNN and
    /// Cascade R-CNN, or null for the published defaults.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this empty to train with the settings from the Faster R-CNN, Fast R-CNN and
    /// Cascade R-CNN papers. Set it to change which proposals count as objects or background during training, how
    /// many are sampled, or how strongly boxes are corrected.</para>
    /// </remarks>
    public AiDotNet.ComputerVision.Detection.Losses.TwoStageDetectionLossOptions? TwoStageLoss { get; set; }
}

/// <summary>
/// Detection model architectures.
/// </summary>
public enum DetectionArchitecture
{
    /// <summary>YOLOv8 - Fast and accurate single-stage detector.</summary>
    YOLOv8,
    /// <summary>YOLOv9 - Improved YOLOv8 with programmable gradient information.</summary>
    YOLOv9,
    /// <summary>YOLOv10 - End-to-end real-time detection with NMS-free training.</summary>
    YOLOv10,
    /// <summary>YOLOv11 - Latest YOLO with enhanced feature extraction.</summary>
    YOLOv11,
    /// <summary>DETR - DEtection TRansformer, end-to-end object detection.</summary>
    DETR,
    /// <summary>DINO - DETR with Improved deNoising anchor boxes.</summary>
    DINO,
    /// <summary>RT-DETR - Real-Time DETR for efficient transformer detection.</summary>
    RTDETR,
    /// <summary>Faster R-CNN - Two-stage detector with region proposals.</summary>
    FasterRCNN,
    /// <summary>Cascade R-CNN - Multi-stage R-CNN with progressive refinement.</summary>
    CascadeRCNN
}

/// <summary>
/// Model size variants.
/// </summary>
public enum ModelSize
{
    /// <summary>Nano - Smallest and fastest model.</summary>
    Nano,
    /// <summary>Small - Compact model with good speed.</summary>
    Small,
    /// <summary>Medium - Balanced model (recommended).</summary>
    Medium,
    /// <summary>Large - High accuracy model.</summary>
    Large,
    /// <summary>XLarge - Highest accuracy, largest model.</summary>
    XLarge
}

/// <summary>
/// Backbone network types for feature extraction.
/// </summary>
public enum BackboneType
{
    /// <summary>CSPDarknet - Cross Stage Partial Darknet, used in YOLO.</summary>
    CSPDarknet,
    /// <summary>ResNet50 - 50-layer residual network.</summary>
    ResNet50,
    /// <summary>ResNet101 - 101-layer residual network.</summary>
    ResNet101,
    /// <summary>SwinT - Swin Transformer Tiny.</summary>
    SwinT,
    /// <summary>SwinS - Swin Transformer Small.</summary>
    SwinS,
    /// <summary>SwinB - Swin Transformer Base.</summary>
    SwinB,
    /// <summary>EfficientNetB0 - Efficient neural network baseline.</summary>
    EfficientNetB0,
    /// <summary>EfficientNetB4 - Larger EfficientNet variant.</summary>
    EfficientNetB4,
    /// <summary>ResNet18 - 18-layer residual network (BasicBlock); DBNet's DB-ResNet-18 configuration.</summary>
    ResNet18,
    /// <summary>ResNet34 - 34-layer residual network (BasicBlock).</summary>
    ResNet34
}

/// <summary>
/// Neck architecture types for multi-scale feature fusion.
/// </summary>
public enum NeckType
{
    /// <summary>FPN - Feature Pyramid Network.</summary>
    FPN,
    /// <summary>PANet - Path Aggregation Network.</summary>
    PANet,
    /// <summary>BiFPN - Bidirectional Feature Pyramid Network.</summary>
    BiFPN
}

/// <summary>
/// NMS (Non-Maximum Suppression) algorithm variants.
/// </summary>
public enum NmsType
{
    /// <summary>Standard hard NMS - removes overlapping boxes.</summary>
    Standard,
    /// <summary>Soft-NMS - reduces confidence of overlapping boxes instead of removing.</summary>
    Soft,
    /// <summary>DIoU-NMS - uses Distance-IoU for better localization.</summary>
    DIoU
}
