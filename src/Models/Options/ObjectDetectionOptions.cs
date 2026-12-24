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

    /// <summary>Copies every setting of <paramref name="other"/>. The copy has arrays and option groups of its own.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public ObjectDetectionOptions(ObjectDetectionOptions<T> other) : base(other)
    {
        Architecture = other.Architecture;
        Size = other.Size;
        Backbone = other.Backbone;
        NumClasses = other.NumClasses;
        ConfidenceThreshold = other.ConfidenceThreshold;
        NmsThreshold = other.NmsThreshold;
        AgnosticNms = other.AgnosticNms;
        MaxDetections = other.MaxDetections;
        InputSize = (int[]?)other.InputSize?.Clone();
        ResizeMode = other.ResizeMode;
        PaddingValue = other.PaddingValue;
        ImageMean = (double[]?)other.ImageMean?.Clone();
        ImageStd = (double[]?)other.ImageStd?.Clone();
        UseMultiScale = other.UseMultiScale;
        WeightsUrl = other.WeightsUrl;
        FreezeBackbone = other.FreezeBackbone;
        ClassNames = (string[]?)other.ClassNames?.Clone();
        SetPredictionLoss = other.SetPredictionLoss?.Copy();
        TaskAlignedLoss = other.TaskAlignedLoss?.Copy();
        TwoStageLoss = other.TwoStageLoss?.Copy();
        Rcnn = other.Rcnn is { } rcnn ? new RcnnOptions(rcnn) : null;
        Detr = other.Detr is { } detr ? new DetrOptions(detr) : null;
        TrainableBackboneLayers = other.TrainableBackboneLayers;
        WeightAveraging = other.WeightAveraging is { } weightAveraging ? new WeightAveragingOptions(weightAveraging) : null;
    }

    /// <summary>
    /// The detection architecture to use.
    /// </summary>
    /// <value>The detector family. The default is <see cref="DetectionArchitecture.YOLOv8"/>.</value>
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
    /// <value>The requested size. The default is <see cref="ModelSize.Medium"/>.</value>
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
    /// <value>A supported backbone, or <see langword="null"/> for the architecture's default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The backbone extracts image features for the detector. Choose one
    /// compatible with the weights you plan to load. Unsupported choices fail during construction.</para>
    /// </remarks>
    public BackboneType? Backbone { get; set; }

    /// <summary>
    /// Number of object classes to detect.
    /// </summary>
    /// <value>A positive count. The default is 80.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Count the object categories in your dataset. COCO has 80 categories,
    /// though some published checkpoints also reserve slots for unused category IDs.</para>
    /// </remarks>
    public int NumClasses { get; set; } = 80;

    /// <summary>
    /// Minimum confidence score for a detection to be kept.
    /// </summary>
    /// <value>A score from 0 to 1, or <see langword="null"/> for the model default (0.25 for YOLO).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Higher values mean fewer but more confident detections.
    /// Typical range: 0.25 to 0.5. Start with 0.25 and increase if you get too many false positives.</para>
    /// </remarks>
    public double? ConfidenceThreshold { get; set; }

    /// <summary>
    /// Intersection-over-union threshold for non-maximum suppression (NMS).
    /// </summary>
    /// <value>A fraction from 0 to 1, or <see langword="null"/> for the model default (0.45 for YOLO).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> NMS removes duplicate detections of the same object.
    /// Lower values are more aggressive at removing overlapping boxes.
    /// Typical range: 0.4 to 0.6.</para>
    /// </remarks>
    public double? NmsThreshold { get; set; }

    /// <summary>
    /// Whether Non-Maximum Suppression ignores the class labels.
    /// </summary>
    /// <value><see langword="true"/> to suppress across classes. The default is <see langword="false"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> False (the default, as in torchvision's
    /// <c>batched_nms</c>) suppresses a box only by an overlapping box of the <b>same</b> class, so a rider and the
    /// horse under them are both kept. True suppresses across classes, which helps when the classes are
    /// near-synonyms and the model tends to fire two labels on one object.</para>
    /// </remarks>
    public bool AgnosticNms { get; set; } = false;

    /// <summary>
    /// Maximum number of detections to return per image.
    /// </summary>
    /// <value>A positive count, or <see langword="null"/> for the model default (300 for YOLO).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Lower this limit to keep only the highest-scoring results.
    /// Choose a larger limit for scenes with many objects.</para>
    /// </remarks>
    public int? MaxDetections { get; set; }

    /// <summary>
    /// Image dimensions used for detection.
    /// </summary>
    /// <value>Two positive pixel counts, or <see langword="null"/> for the published size (640 × 640 for YOLO).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Give the height and width for stretching. With
    /// <see cref="ImageResizeMode.ShortestEdge"/>, give the target short side and the maximum long side.
    /// Larger images can preserve more detail at a higher cost.</para>
    /// </remarks>
    public int[]? InputSize { get; set; }

    /// <summary>
    /// How an image is fitted into <see cref="InputSize"/>.
    /// </summary>
    /// <value>A supported resize mode, or <see langword="null"/> for the published method
    /// (<see cref="ImageResizeMode.Stretch"/> for YOLO).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A detector works at its own image size. Stretching an image to that size distorts
    /// the objects in it; the other modes keep the proportions. Detected boxes are always given in the coordinates of
    /// your original image.</para>
    /// </remarks>
    public ImageResizeMode? ResizeMode { get; set; }

    /// <summary>
    /// The colour used to fill any padding around the resized image.
    /// </summary>
    /// <value>A grey level from 0 to 255, or <see langword="null"/> to pad with zeros after normalization.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> An explicit value is normalized with the image. Black padding (0) can
    /// therefore differ from the default when the detector subtracts a channel mean.</para>
    /// </remarks>
    public double? PaddingValue { get; set; }

    /// <summary>
    /// The channel means subtracted before detection.
    /// </summary>
    /// <value>Three means in RGB order on the 0 to 1 scale, or <see langword="null"/> for the model defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These values centre the colours as they were centred during training.
    /// Divide means given in pixel units by 255. YOLO normally subtracts nothing.</para>
    /// </remarks>
    public double[]? ImageMean { get; set; }

    /// <summary>
    /// The channel standard deviations used to scale the image after subtracting <see cref="ImageMean"/>.
    /// </summary>
    /// <value>Three positive standard deviations in RGB order on the 0 to 1 scale, or
    /// <see langword="null"/> for the model defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each centred colour is divided by its standard deviation. Use the
    /// numbers from training so that the detector sees the contrast it expects.</para>
    /// </remarks>
    public double[]? ImageStd { get; set; }

    /// <summary>
    /// Whether to detect at several scales for better accuracy. No detector here implements it yet.
    /// </summary>
    /// <value>Defaults to <see langword="false"/>. Setting it to true is unsupported.</value>
    /// <remarks>
    /// <para>Detecting with it set throws, so that the setting is never ignored silently.</para>
    /// <para><b>For Beginners:</b> Multi-scale runs detection at multiple resolutions
    /// and combines results. More accurate but 2-3x slower.</para>
    /// </remarks>
    public bool UseMultiScale { get; set; } = false;

    /// <summary>
    /// Custom URL to download weights from.
    /// </summary>
    /// <value>A weights URL, or <see langword="null"/> for the URL registered for this architecture and size.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Supply a trusted source when loading a custom checkpoint. Its weights
    /// must match the selected architecture and size.</para>
    /// </remarks>
    public string? WeightsUrl { get; set; }

    /// <summary>
    /// Whether to freeze the backbone during fine-tuning.
    /// </summary>
    /// <value><see langword="true"/> to freeze all backbone layers. The default is <see langword="false"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Freezing preserves the feature extractor's weights and batch normalization
    /// statistics while the detector learns to recognize your object categories.</para>
    /// </remarks>
    public bool FreezeBackbone { get; set; } = false;

    /// <summary>
    /// Class names for the detection classes.
    /// </summary>
    /// <value>Labels in class index order, or <see langword="null"/> for the COCO names.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Match the order used to label the training images so each predicted
    /// class number displays the correct name.</para>
    /// </remarks>
    public string[]? ClassNames { get; set; }

    /// <summary>
    /// Set prediction loss used by <c>TrainDetections</c> on DETR-family detectors, or null for the
    /// detector's published recipe (DETR, DINO or RT-DETR).
    /// </summary>
    /// <value>Matching and loss settings, or <see langword="null"/> for the chosen transformer detector's defaults.</value>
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
    /// <value>Task-aligned loss settings, or <see langword="null"/> for the YOLO model's defaults.</value>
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
    /// <value>Two-stage training settings, or <see langword="null"/> for the detector's defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this empty to train with the settings from the Faster R-CNN, Fast R-CNN and
    /// Cascade R-CNN papers. Set it to change which proposals count as objects or background during training, how
    /// many are sampled, or how strongly boxes are corrected.</para>
    /// </remarks>
    public AiDotNet.ComputerVision.Detection.Losses.TwoStageDetectionLossOptions? TwoStageLoss { get; set; }

    /// <summary>
    /// Proposal, anchor and initialization settings of Faster R-CNN.
    /// </summary>
    /// <value>Faster R-CNN overrides, or <see langword="null"/> for the torchvision defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Change these settings to adjust where the model looks for objects.
    /// A seed here overrides <see cref="ModelOptions.Seed"/> for weight initialization only. The detector seed
    /// still controls training samples. Other detectors reject this option.</para>
    /// </remarks>
    public RcnnOptions? Rcnn { get; set; }

    /// <summary>
    /// Architecture, initialization and training settings of DETR.
    /// </summary>
    /// <value>DETR overrides, or <see langword="null"/> for the published configuration.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Change these settings to adjust the transformer size or the number of
    /// possible objects. A seed here overrides <see cref="ModelOptions.Seed"/> for weight initialization only.
    /// Other detectors reject this option.</para>
    /// </remarks>
    public DetrOptions? Detr { get; set; }

    // Unsupported families are rejected by the detector before it selects an initialization seed.
    internal int? InitializationSeed => Detr?.Seed ?? Rcnn?.Seed ?? Seed;

    /// <summary>Checks the shared settings for a DETR-style detector and refuses those it would ignore.</summary>
    internal void ValidateForSetPrediction(string model, bool pads)
    {
        foreach (var (name, set) in new (string, bool)[]
        {
            (nameof(TaskAlignedLoss), TaskAlignedLoss is not null), (nameof(TwoStageLoss), TwoStageLoss is not null),
            (nameof(Rcnn), Rcnn is not null), (nameof(Detr), Detr is not null), (nameof(UseMultiScale), UseMultiScale),
        })
            if (set) throw new NotSupportedException($"{model} does not support {name}; leave it unset.");
        if (AgnosticNms && NmsThreshold is null)
            throw new ArgumentException($"{model} suppresses boxes only when NmsThreshold is set, so AgnosticNms needs it.", nameof(AgnosticNms));
        if (PaddingValue is not null && !pads)
            throw new ArgumentException($"{model} adds no padding with this ResizeMode, so PaddingValue must be null.", nameof(PaddingValue));
        SetPredictionLoss?.Validate();
        WeightAveraging?.Validate();
    }

    /// <summary>
    /// How many ResNet stages train, counted from the output toward the input stem.
    /// </summary>
    /// <value>0 through 5, or <see langword="null"/> for 3 with published weights (RT-DETR: 4 with ResNet-50 or
    /// deeper, 5 below) and all 5 otherwise.
    /// With <see cref="FreezeBackbone"/> enabled, leave this unset or use 0.</value>
    /// <remarks>
    /// <para>Faster R-CNN, DETR and RT-DETR read it; any other detector throws a <see cref="NotSupportedException"/> when built with it.</para>
    /// <para><b>For Beginners:</b> early layers detect edges and colours, which are the same for most pictures. Keeping them as
    /// loaded makes fine-tuning faster and safer on a small dataset; train more layers when you have many images.</para>
    /// </remarks>
    public int? TrainableBackboneLayers { get; set; }

    /// <summary>
    /// The moving average of the weights kept while training. Null for the published recipe: on with
    /// <see cref="WeightAveragingOptions"/>' defaults for RT-DETR, off for the other detectors.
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
    XLarge
}

/// <summary>
/// How a detector fits an image into its input size.
/// </summary>
public enum ImageResizeMode
{
    /// <summary>Resizes both sides to the input size, which changes the image's proportions.</summary>
    Stretch,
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
