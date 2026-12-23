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
    /// The backbone network for feature extraction, or null for the one the model was published with.
    /// </summary>
    /// <remarks>
    /// <para>A model that cannot be built on the backbone named here throws when it is constructed.</para>
    /// </remarks>
    public BackboneType? Backbone { get; set; }

    /// <summary>
    /// Number of object classes to detect.
    /// </summary>
    /// <remarks>
    /// <para>Default is 80 (COCO dataset classes).</para>
    /// </remarks>
    public int NumClasses { get; set; } = 80;

    /// <summary>
    /// Minimum confidence score for a detection to be kept, or null for the model's published value (YOLO: 0.25).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Higher values mean fewer but more confident detections.
    /// Typical range: 0.25 to 0.5. Start with 0.25 and increase if you get too many false positives.</para>
    /// </remarks>
    public double? ConfidenceThreshold { get; set; }

    /// <summary>
    /// IoU threshold for Non-Maximum Suppression (NMS), or null for the model's published value (YOLO: 0.5, the
    /// prediction default of ultralytics 8.4.253).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> NMS removes duplicate detections of the same object.
    /// Lower values are more aggressive at removing overlapping boxes.
    /// Typical range: 0.4 to 0.6.</para>
    /// </remarks>
    public double? NmsThreshold { get; set; }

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
    /// Maximum number of detections to return per image, or null for the model's published value (YOLO: 1000, the
    /// prediction default of ultralytics 8.4.253).
    /// </summary>
    public int? MaxDetections { get; set; }

    /// <summary>
    /// Input image size [height, width] the model expects, or null for the model's published size (YOLO: 640 x 640).
    /// </summary>
    /// <remarks>
    /// <para>Images are fitted to this size before detection as <see cref="ResizeMode"/> says; with
    /// <see cref="ImageResizeMode.ShortestEdge"/> the two values are the shortest and the longest side.
    /// Common sizes: 320 (fast), 640 (balanced), 1280 (high accuracy).</para>
    /// </remarks>
    public int[]? InputSize { get; set; }

    /// <summary>
    /// How an image is fitted into <see cref="InputSize"/>, or null for the way the model was published with (YOLO:
    /// <see cref="ImageResizeMode.LetterboxMinimumRectangle"/>).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A detector works at its own image size. Stretching an image to that size distorts
    /// the objects in it; the other modes keep the proportions. Detected boxes are always given in the coordinates of
    /// your original image.</para>
    /// </remarks>
    public ImageResizeMode? ResizeMode { get; set; }

    /// <summary>
    /// The pixel value, on the 0 to 255 scale, of the border that padding adds around an image. Default: 114, the grey
    /// ultralytics uses. Left unset, Faster R-CNN pads with zeros after normalization, as torchvision does.
    /// </summary>
    public double PaddingValue { get => ConfiguredPaddingValue ?? 114.0; set => ConfiguredPaddingValue = value; }

    /// <summary>The value given to <see cref="PaddingValue"/>, or null when it was left unset.</summary>
    internal double? ConfiguredPaddingValue { get; private set; }

    /// <summary>
    /// Mean of each image channel on the 0 to 1 scale, subtracted before detection, or null for the values the model was
    /// published with (YOLO: no normalization beyond scaling to 0..1).
    /// </summary>
    public double[]? ImageMean { get; set; }

    /// <summary>
    /// Standard deviation of each image channel on the 0 to 1 scale, by which the image is divided after
    /// <see cref="ImageMean"/> is subtracted, or null for the values the model was published with.
    /// </summary>
    public double[]? ImageStd { get; set; }

    /// <summary>
    /// Whether to detect at several scales for better accuracy (ultralytics' <c>augment=True</c>).
    /// </summary>
    /// <remarks>
    /// <para>YOLOv8, YOLOv9 and YOLOv11 then run the image at full size, mirrored at 0.83 and at 0.67 of its size, and
    /// suppress duplicates over the three results together. The other detectors have no published multi-scale inference
    /// and throw when asked to detect with it.</para>
    /// <para><b>For Beginners:</b> Multi-scale runs detection at multiple resolutions
    /// and combines results. More accurate but 2-3x slower.</para>
    /// </remarks>
    public bool UseMultiScale { get; set; } = false;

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
    /// <remarks>
    /// <para>Training then leaves the backbone's weights and its batch-norm statistics as they are.</para>
    /// </remarks>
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

    /// <summary>
    /// Proposal and anchor settings of the R-CNN detectors, or null for the model's published values. Faster R-CNN reads
    /// them; any other detector throws a <see cref="NotSupportedException"/> when built with them.
    /// </summary>
    public RcnnOptions? Rcnn { get; set; }

    /// <summary>
    /// Architecture and training settings of DETR, or null for the published values. Any other detector throws a
    /// <see cref="NotSupportedException"/> when built with them.
    /// </summary>
    public DetrOptions? Detr { get; set; }

    /// <summary>
    /// How many of the ResNet's five layers (the stem and four residual stages) train, counted from the output: 0 to 5.
    /// Null for the published recipe once published weights are loaded: 3, for RT-DETR 4 with ResNet-50 or deeper and 5 below. All otherwise.
    /// </summary>
    /// <remarks>
    /// <para>Faster R-CNN, DETR and RT-DETR read it; any other detector throws a <see cref="NotSupportedException"/> when built with it.</para>
    /// <para><b>For Beginners:</b> early layers detect edges and colours, which are the same for most pictures. Keeping them as
    /// loaded makes fine-tuning faster and safer on a small dataset; train more layers when you have many images.</para>
    /// </remarks>
    public int? TrainableBackboneLayers { get; set; }

    /// <summary>
    /// The moving average of the weights kept while training. Null for the published recipe: on with
    /// <see cref="WeightAveragingOptions"/>' defaults for the YOLO models and RT-DETR, off for the other detectors.
    /// </summary>
    public WeightAveragingOptions? WeightAveraging { get; set; }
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
    XLarge,
    /// <summary>Balanced - Between Medium and Large; published for YOLOv10 only (YOLOv10-B).</summary>
    Balanced
}

/// <summary>
/// How a detector fits an image into its input size.
/// </summary>
public enum ImageResizeMode
{
    /// <summary>Resizes both sides to the input size, which changes the image's proportions.</summary>
    Stretch,
    /// <summary>Keeps the proportions and pads the shorter side to the full input size.</summary>
    Letterbox,
    /// <summary>
    /// Keeps the proportions and pads only to the next multiple of the network's stride, so a wide or tall image costs
    /// less than the full input size.
    /// </summary>
    LetterboxMinimumRectangle,
    /// <summary>
    /// Keeps the proportions and resizes the shortest side to the first value of the input size, unless the longest
    /// would then exceed the second; pads the right and bottom to a multiple of the network's stride.
    /// </summary>
    ShortestEdge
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
