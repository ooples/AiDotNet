using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.Interfaces;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection;

/// <summary>
/// Base class for all object detection models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> An object detector takes an image and finds all objects in it,
/// returning their locations (bounding boxes), types (class labels), and confidence scores.
/// This base class provides the common structure and methods that all detection models share.</para>
///
/// <para>A typical detector has three parts:
/// - Backbone: Extracts features from the image
/// - Neck: Combines features at multiple scales
/// - Head: Produces final predictions (boxes, classes, scores)
/// </para>
/// </remarks>
[AiDotNet.Configuration.YamlConfigurable("ObjectDetector")]
public abstract partial class ObjectDetectorBase<T> : VisionTaskModelBase<T>
{
    // Engine and NumOps inherited from ModelBase

    /// <summary>
    /// Configuration options for this detector.
    /// </summary>
    protected readonly ObjectDetectionOptions<T> Options;

    /// <summary>
    /// The backbone network for feature extraction. Typed against the
    /// <see cref="IDetectionBackbone{T}"/> contract (NeuralNetworkBase + multi-scale
    /// feature provider) instead of any concrete base class so any backbone that
    /// satisfies the contract — ResNet, CSPDarknet, EfficientNet, SwinTransformer,
    /// or a future custom implementation — can plug in.
    /// </summary>
    /// <remarks>
    /// Trainable, like <see cref="Neck"/>: the parameter registry already carries every backbone weight. Left
    /// unclassified, the generated state ALSO persisted the whole backbone, so every Serialize, DeepCopy and
    /// WithParameters wrote a ResNet-50 twice (Cascade R-CNN: 189 MB of state beside the 556 MB vector, and over
    /// 1.7 GB allocated to write it), and every restore loaded it twice.
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter(Optional = true)]
    protected IDetectionBackbone<T>? Backbone { get; set; }

    /// <summary>
    /// The neck module for feature fusion. Optional: a detector such as DETR feeds the
    /// backbone straight into its transformer and has no neck at all.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter(Optional = true)]
    protected NeckBase<T>? Neck { get; set; }

    /// <summary>
    /// Gets the backbone network, throwing if not initialized.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when backbone has not been initialized.</exception>
    // An accessor over the Backbone property, not separate storage. Without the alias the generator
    // registered BOTH, so these weights were counted twice in the flat parameter vector, and for a
    // detector without a neck (DETR) reading parameters threw from the accessor's null check.
    [AiDotNet.Attributes.ParameterAlias(nameof(Backbone))]
    protected IDetectionBackbone<T> EnsureBackbone =>
        Backbone ?? throw new InvalidOperationException(
            $"{GetType().Name}: Backbone not initialized. Ensure the model is properly constructed.");

    /// <summary>
    /// Gets the neck module, throwing if not initialized.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when neck has not been initialized.</exception>
    // An accessor over the Neck property, not separate storage. Without the alias the generator
    // registered BOTH, so these weights were counted twice in the flat parameter vector, and for a
    // detector without a neck (DETR) reading parameters threw from the accessor's null check.
    [AiDotNet.Attributes.ParameterAlias(nameof(Neck))]
    protected NeckBase<T> EnsureNeck =>
        Neck ?? throw new InvalidOperationException(
            $"{GetType().Name}: Neck not initialized. Ensure the model is properly constructed.");

    /// <summary>
    /// NMS algorithm for removing duplicate detections.
    /// </summary>
    protected readonly NMS<T> Nms;

    /// <summary>
    /// Weight downloader for fetching pre-trained weights.
    /// </summary>
    protected readonly WeightDownloader WeightDownloader;

    /// <summary>
    /// Class names for detection labels.
    /// </summary>
    public string[] ClassNames { get; protected set; }

    /// <summary>
    /// Gets the number of object classes this detector was configured for.
    /// </summary>
    /// <remarks>
    /// Every <see cref="Detection{T}.ClassId"/> the detector emits indexes into a label set of
    /// this size, so callers need it to interpret the output.
    /// </remarks>
    public int NumClasses => Options.NumClasses;

    /// <summary>
    /// Gets the maximum number of detections kept for a single image after non-maximum suppression.
    /// </summary>
    public int MaxDetections => Options.MaxDetections ?? Published.MaxDetections;

    /// <summary>
    /// Gets the default minimum confidence a detection needs to be reported.
    /// </summary>
    public double ConfidenceThreshold => Options.ConfidenceThreshold ?? Published.Confidence;

    /// <summary>
    /// Gets the default IoU threshold used by non-maximum suppression.
    /// </summary>
    public double NmsThreshold => Options.NmsThreshold ?? Published.Nms;

    /// <summary>
    /// Name of this detector architecture.
    /// </summary>
    public abstract string Name { get; }

    /// <summary>
    /// Creates a new object detector with the specified options.
    /// </summary>
    /// <param name="options">Configuration options for the detector.</param>
    protected ObjectDetectorBase(ObjectDetectionOptions<T> options)
    {
        Options = options;
        if (options.Size == ModelSize.Balanced && this is not YOLO.YOLOv10<T>)
            throw new ArgumentException("ModelSize.Balanced is published for YOLOv10 only.", nameof(options));
        // Arm the per-layer initialization seed scope before the derived constructor builds any layer
        // (the same root-model contract DiffusionModelBase follows). Every layer, the BackboneLayerShims
        // adapters' inner layers, and the necks and query tables that draw from the scope then take a
        // deterministic seed, so two models built from equal options start from equal weights (#2201).
        // A null seed leaves the scope unarmed and initialization stays unseeded.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(options.Seed);
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.OfferSeedToNestedBackbone();
        Nms = new NMS<T>();
        WeightDownloader = new WeightDownloader();
        IsTrainingMode = false;

        // Initialize class names (default to COCO classes)
        ClassNames = options.ClassNames ?? GetCocoClassNames();

        if (options.Rcnn is not null && !SupportsRcnnOptions)
            throw new NotSupportedException($"{GetType().Name} does not read ObjectDetectionOptions.Rcnn; leave it null.");
        if (options.TrainableBackboneLayers is not null && !SupportsTrainableBackboneLayers)
            throw new NotSupportedException($"{GetType().Name} does not read ObjectDetectionOptions.TrainableBackboneLayers; leave it null.");
        _ = TrainableBackboneLayers;
    }

    /// <summary>Whether the detector reads <see cref="ObjectDetectionOptions{T}.Rcnn"/>.</summary>
    private protected virtual bool SupportsRcnnOptions => false;

    /// <summary>Whether the detector reads <see cref="ObjectDetectionOptions{T}.TrainableBackboneLayers"/>.</summary>
    private protected virtual bool SupportsTrainableBackboneLayers => false;

    /// <summary>The checked <see cref="ObjectDetectionOptions{T}.TrainableBackboneLayers"/>.</summary>
    private protected int? TrainableBackboneLayers => Options.TrainableBackboneLayers switch
    {
        null => null,
        < 0 or > 5 => throw new ArgumentOutOfRangeException(nameof(Options.TrainableBackboneLayers), Options.TrainableBackboneLayers,
            "TrainableBackboneLayers must be between 0 and 5."),
        > 0 when Options.FreezeBackbone => throw new ArgumentException(
            "FreezeBackbone freezes every backbone layer; leave TrainableBackboneLayers null or 0 with it.", nameof(Options.TrainableBackboneLayers)),
        var layers => layers,
    };

    /// <summary>
    /// Detects objects in an image.
    /// </summary>
    /// <param name="image">Input image tensor with shape [batch, channels, height, width].</param>
    /// <returns>Detection results for each image in the batch.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the main method you call to detect objects.
    /// Pass in an image (as a tensor) and get back a list of detected objects with
    /// their bounding boxes, class labels, and confidence scores.</para>
    /// </remarks>
    public virtual DetectionResult<T> Detect(Tensor<T> image)
    {
        return Detect(image, ConfidenceThreshold, NmsThreshold);
    }

    /// <summary>
    /// Detects objects in an image with custom thresholds.
    /// </summary>
    /// <param name="image">Input image tensor.</param>
    /// <param name="confidenceThreshold">Minimum confidence to keep a detection.</param>
    /// <param name="nmsThreshold">IoU threshold for NMS.</param>
    /// <returns>Detection results.</returns>
    public abstract DetectionResult<T> Detect(
        Tensor<T> image,
        double confidenceThreshold,
        double nmsThreshold);

    /// <summary>
    /// Detects objects in a batch of images.
    /// </summary>
    /// <param name="images">Batch of images with shape [batch, channels, height, width].</param>
    /// <returns>Detection results for each image.</returns>
    public virtual BatchDetectionResult<T> DetectBatch(Tensor<T> images)
    {
        return DetectBatch(images, ConfidenceThreshold, NmsThreshold);
    }

    /// <summary>
    /// Detects objects in a batch of images with custom thresholds.
    /// </summary>
    /// <param name="images">Batch of images.</param>
    /// <param name="confidenceThreshold">Minimum confidence.</param>
    /// <param name="nmsThreshold">NMS threshold.</param>
    /// <returns>Batch detection results.</returns>
    public virtual BatchDetectionResult<T> DetectBatch(
        Tensor<T> images,
        double confidenceThreshold,
        double nmsThreshold)
    {
        // Each augmented pass has its own size and coordinates, so the images go through Detect one by one.
        if (Options.UseMultiScale) return DetectEachImage(images, confidenceThreshold, nmsThreshold);

        var startTime = DateTime.UtcNow;
        var results = new List<DetectionResult<T>>();

        int batchSize = images.Shape[0];
        int imageHeight = images.Shape[2];
        int imageWidth = images.Shape[3];

        // Preprocess exactly as Detect does, then one forward pass for the whole batch. This used to
        // feed the RAW images straight to Forward, so a batch and a single Detect of the same image
        // ran the network on different inputs and disagreed; PostProcess then also mapped
        // coordinates from a frame the network never saw.
        var batchOutputs = Forward(Preprocess(images));

        // Post-process outputs for each image in the batch
        for (int i = 0; i < batchSize; i++)
        {
            // Extract outputs for this batch item
            var itemOutputs = ExtractBatchOutputs(batchOutputs, i);

            // Post-process to get detections for this image
            var detections = PostProcess(itemOutputs, imageWidth, imageHeight, confidenceThreshold, nmsThreshold);

            results.Add(new DetectionResult<T>
            {
                Detections = detections,
                InferenceTime = TimeSpan.Zero, // Individual times not tracked in batch mode
                ImageWidth = imageWidth,
                ImageHeight = imageHeight
            });
        }

        return new BatchDetectionResult<T>
        {
            Results = results,
            TotalInferenceTime = DateTime.UtcNow - startTime
        };
    }

    /// <summary>
    /// Detects each image of a batch with its own <see cref="Detect(Tensor{T}, double, double)"/>, for detectors whose
    /// forward pass handles one image: a two-stage head classifies one image's proposals, so slicing a batched output
    /// along its first axis would split proposals, not images.
    /// </summary>
    protected BatchDetectionResult<T> DetectEachImage(Tensor<T> images, double confidenceThreshold, double nmsThreshold)
    {
        var startTime = DateTime.UtcNow;
        int batchSize = images.Shape[0];
        var imageShape = images.Shape.ToArray();
        imageShape[0] = 1;
        var results = new List<DetectionResult<T>>(batchSize);
        for (int i = 0; i < batchSize; i++)
        {
            var start = new int[imageShape.Length];
            start[0] = i;
            results.Add(Detect(Engine.TensorSlice(images, start, imageShape), confidenceThreshold, nmsThreshold));
        }

        return new BatchDetectionResult<T> { Results = results, TotalInferenceTime = DateTime.UtcNow - startTime };
    }

    /// <summary>
    /// Extracts the outputs for a single batch item from batch outputs.
    /// </summary>
    protected virtual List<Tensor<T>> ExtractBatchOutputs(List<Tensor<T>> batchOutputs, int batchIndex)
        => DetectionOutputBatching<T>.SliceItem(batchOutputs, batchIndex);

    /// <summary>
    /// Performs forward pass through the network.
    /// </summary>
    /// <param name="input">Input image tensor.</param>
    /// <returns>Raw network outputs before post-processing.</returns>
    protected abstract List<Tensor<T>> Forward(Tensor<T> input);

    /// <summary>
    /// The indices of <see cref="Forward"/> outputs that are data rather than predictions, such as the
    /// boxes a two-stage detector's head received. <see cref="Predict"/> carries them for post-processing,
    /// but no gradient reaches them, so the raw training step takes them out of its loss. Empty by default.
    /// </summary>
    protected virtual IReadOnlyCollection<int> DataOutputIndices => Array.Empty<int>();

    /// <summary>
    /// The concatenated outputs of <see cref="Predict"/>, with <see cref="DataOutputIndices"/> and the zero rows that pad
    /// a two-stage detector's per-RoI heads out of the loss.
    /// </summary>
    protected override Tensor<T> TrainingForward(Tensor<T> input)
    {
        // No early return for an empty DataOutputIndices: PadRows' padding rows must still leave the loss.
        _rawStepPredictionCount = -1;
        NoteResolvedInput(input);
        // A one-image forward (a two-stage RoI head) runs per image here too, so the step's layout is Predict's.
        int predictionCount;
        var prediction = ForwardHandlesOneImage
            ? CvTensorOps<T>.ConcatenateTrainableOutputsPerImage(
                input, Forward, DataOutputIndices, RawStepTarget, out predictionCount)
            : CvTensorOps<T>.ConcatenateTrainableOutputs(
                Forward(input), DataOutputIndices, RawStepTarget, out predictionCount);
        if (predictionCount != prediction.Length)
            _rawStepPredictionCount = predictionCount;
        return prediction;
    }

    /// <summary>
    /// How many positions of the last <see cref="TrainingForward"/> output are predictions, or -1 when all are.
    /// Scratch: it describes one step in progress.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private int _rawStepPredictionCount = -1;

    /// <inheritdoc/>
    /// <remarks>
    /// Averages over the predictions only. A two-stage detector pads its per-RoI heads to the proposal cap, and those
    /// padding rows (and the data outputs) carry the target's values, so they add nothing to the squared error; counting
    /// them in the mean anyway made the loss depend on how many proposals survived NMS. Training that let more
    /// proposals survive then raised the loss although every prediction's error fell (Cascade R-CNN: 185 then 264
    /// proposals, the mean per prediction 1.53 then 1.31, the padded mean 0.313 then 0.368).
    /// </remarks>
    private protected override Tensor<T> RawStepLoss(Tensor<T> predicted, Tensor<T> target)
        => _rawStepPredictionCount < 0
            ? base.RawStepLoss(predicted, target)
            : CvTensorOps<T>.MeanSquaredErrorOverPredictions(predicted, target, _rawStepPredictionCount);

    /// <summary>
    /// Post-processes raw network outputs into detections.
    /// </summary>
    /// <param name="outputs">Raw network outputs.</param>
    /// <param name="imageWidth">Original image width.</param>
    /// <param name="imageHeight">Original image height.</param>
    /// <param name="confidenceThreshold">Minimum confidence threshold.</param>
    /// <param name="nmsThreshold">NMS IoU threshold.</param>
    /// <returns>List of detections after NMS.</returns>
    protected abstract List<Detection<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold,
        double nmsThreshold);

    /// <summary>
    /// Sets the model to training or inference mode.
    /// </summary>
    /// <param name="training">True for training mode, false for inference.</param>
    public override void SetTrainingMode(bool training)
    {
        base.SetTrainingMode(training);
        // A frozen backbone keeps its batch-norm statistics as well as its weights.
        Backbone?.SetTrainingMode(training && !Options.FreezeBackbone && !KeepsBackboneStatistics);
        Neck?.SetTrainingMode(training);
        SetHeadTrainingMode(training);
    }

    /// <summary>Whether the backbone's batch norms use their stored statistics while the detector trains.</summary>
    private protected virtual bool KeepsBackboneStatistics => false;

    /// <inheritdoc/>
    internal override IEnumerable<Tensor<T>> FrozenTensors()
        => Options.FreezeBackbone && Backbone is AiDotNet.Models.Parameters.IParameterChunkSource<T> backbone
            ? TensorModelTrainer<T>.TrainableTensors(backbone)
            : base.FrozenTensors();

    /// <summary>
    /// Switches the detection head(s) between training and inference behaviour (batch-norm statistics). Heads built
    /// from plain convolutions have nothing to switch; heads with batch norms override this.
    /// </summary>
    /// <param name="training">True for training mode, false for inference.</param>
    private protected virtual void SetHeadTrainingMode(bool training)
    {
    }

    /// <summary>
    /// Non-Maximum Suppression as configured by <see cref="ObjectDetectionOptions{T}.AgnosticNms"/>: per class by
    /// default (torchvision <c>batched_nms</c>, ultralytics <c>agnostic=False</c>), across classes when asked.
    /// </summary>
    /// <param name="detections">Candidate detections of one image.</param>
    /// <param name="iouThreshold">IoU above which the lower-scored box is suppressed.</param>
    /// <returns>The kept detections, highest confidence first.</returns>
    private protected List<Detection<T>> ApplyNms(List<Detection<T>> detections, double iouThreshold)
    {
        var nms = _postProcessNms;
        return Options.AgnosticNms ? nms.Apply(detections, iouThreshold) : nms.ApplyClassAware(detections, iouThreshold);
    }

    private readonly NMS<T> _postProcessNms = new NMS<T>();

    /// <summary>
    /// Loads pre-trained weights from a file or URL.
    /// </summary>
    /// <param name="pathOrUrl">Local file path or URL to weights.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    public abstract Task LoadWeightsAsync(
        string pathOrUrl,
        CancellationToken cancellationToken = default);

    /// <summary>The local file for a weights path, downloading an http(s) address into the weight cache first.</summary>
    private protected async Task<string> ResolveWeightsFileAsync(string pathOrUrl, CancellationToken cancellationToken)
    {
        if (pathOrUrl is null) throw new ArgumentNullException(nameof(pathOrUrl));
        cancellationToken.ThrowIfCancellationRequested();
        if (!pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
            && !pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return pathOrUrl;

        // The whole address names the cached file, so two releases' "yolov8n.pt" do not collide; the extension stays last.
        var name = new string(pathOrUrl.Select(ch => char.IsLetterOrDigit(ch) || ch == '.' || ch == '-' ? ch : '_').ToArray());
        return await WeightDownloader.DownloadIfNeededAsync(pathOrUrl, name, cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Loads default pre-trained weights for this architecture and size.
    /// </summary>
    /// <param name="cancellationToken">Cancellation token.</param>
    public virtual async Task LoadPretrainedWeightsAsync(CancellationToken cancellationToken = default)
    {
        // Get the appropriate weights URL from the registry
        string? url = Options.WeightsUrl;
        if (string.IsNullOrEmpty(url))
        {
            var modelKey = PretrainedRegistry.GetDetectionModelKey(PublishedArchitecture, Options.Size);
            url = PretrainedRegistry.GetUrl(modelKey);
        }

        if (url is null || url.Length == 0)
        {
            throw new InvalidOperationException(
                $"No pre-trained weights URL found for {PublishedArchitecture} {Options.Size}. " +
                "Please provide a WeightsUrl in the options.");
        }

        var fileName = $"{PublishedArchitecture}_{Options.Size}.weights";
        var localPath = await WeightDownloader.DownloadIfNeededAsync(url, fileName, cancellationToken: cancellationToken).ConfigureAwait(false);
        await LoadWeightsAsync(localPath, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Saves model weights to a file.
    /// </summary>
    /// <param name="path">File path to save weights.</param>
    public abstract void SaveWeights(string path);

    /// <summary>
    /// Gets the total number of parameters in the model.
    /// </summary>
    /// <returns>Number of trainable parameters.</returns>
    public virtual long GetParameterCount()
    {
        long count = 0;
        if (Backbone is not null) count += Backbone.GetParameterCount();
        if (Neck is not null) count += Neck.GetParameterCount();
        count += GetHeadParameterCount();
        return count;
    }

    /// <summary>
    /// Gets the number of parameters in the detection head.
    /// </summary>
    /// <returns>Number of parameters.</returns>
    protected abstract long GetHeadParameterCount();

    /// <summary>
    /// Preprocesses an image for input to the network.
    /// </summary>
    /// <param name="image">Raw image tensor.</param>
    /// <returns>Preprocessed tensor ready for the network.</returns>
    protected virtual Tensor<T> Preprocess(Tensor<T> image)
    {
        var prepared = PreprocessCore(image);
        NoteResolvedInput(prepared);
        return prepared;
    }

    private Tensor<T> PreprocessCore(Tensor<T> image)
    {
        var (targetHeight, targetWidth) = GetValidatedInputSize();
        if (Options.UseMultiScale && !SupportsMultiScale)
            throw new NotSupportedException($"{Name} has no published multi-scale inference; UseMultiScale is supported by YOLOv8, YOLOv9 and YOLOv11.");
        if (MapsBoxesThroughTransform)
        {
            var transform = TransformFor(image.Shape[2], image.Shape[3]);
            return Published.PadsNormalizedImage && Options.ConfiguredPaddingValue is null
                ? transform.Pad(Normalize(transform.Resize(image)), 0.0)
                : Normalize(transform.Apply(image, PaddingValue));
        }
        if (Options.ResizeMode is { } mode && mode != ImageResizeMode.Stretch)
            throw new NotSupportedException($"{Name} supports ResizeMode {ImageResizeMode.Stretch} only, not {mode}.");
        return Normalize(ResizeImage(image, targetHeight, targetWidth));
    }

    /// <summary>The architecture whose published weights <see cref="LoadPretrainedWeightsAsync"/> looks up.</summary>
    private protected virtual DetectionArchitecture PublishedArchitecture => Options.Architecture;

    /// <summary>The settings this detector was published with; the options override them one by one.</summary>
    private protected virtual DetectorDefaults Published => Unspecified;

    /// <summary>A smaller size to resolve deferred shapes on, for a detector whose weights do not depend on the input size.</summary>
    private protected virtual (int Height, int Width)? ProbeSize => null;

    // The values every detector had before each got its own.
    private static readonly DetectorDefaults Unspecified = new(0.25, 0.45, 300, 640, 640, ImageResizeMode.Stretch);

    /// <summary>Whether <see cref="Detect(Tensor{T}, double, double)"/> implements <see cref="ObjectDetectionOptions{T}.UseMultiScale"/>.</summary>
    private protected virtual bool SupportsMultiScale => false;

    /// <summary>
    /// Whether the detector decodes boxes in network-input pixels and maps them back with
    /// <see cref="SuppressAndMap"/>, which every <see cref="ImageResizeMode"/> needs.
    /// </summary>
    private protected virtual bool MapsBoxesThroughTransform => false;

    /// <summary>The resize and padding this detector applies to an image of the given size.</summary>
    private protected DetectionImageTransform TransformFor(int imageHeight, int imageWidth)
    {
        var (inputHeight, inputWidth) = GetValidatedInputSize();
        return DetectionImageTransform.Create(Options.ResizeMode ?? Published.Resize, imageHeight, imageWidth, inputHeight, inputWidth);
    }

    private double PaddingValue => Options.PaddingValue is var value && !double.IsNaN(value) && !double.IsInfinity(value)
        ? value
        : throw new ArgumentException("PaddingValue must be finite.", nameof(Options.PaddingValue));

    /// <summary>
    /// Suppresses duplicates among unclipped candidates in network-input pixels, as the reference implementations do,
    /// then maps the best <see cref="MaxDetections"/> to the image and clips them.
    /// </summary>
    private protected List<Detection<T>> SuppressAndMap(List<Detection<T>> candidates, int imageWidth, int imageHeight, double nmsThreshold)
        => MapToImage(ApplyNms(candidates, nmsThreshold), imageWidth, imageHeight);

    /// <summary>Maps the first <see cref="MaxDetections"/> detections from network-input pixels to the image and clips them.</summary>
    private protected List<Detection<T>> MapToImage(List<Detection<T>> detections, int imageWidth, int imageHeight)
    {
        var transform = TransformFor(imageHeight, imageWidth);
        return detections.Take(MaxDetections).Select(d =>
        {
            var (left, top, right, bottom) = d.Box.ToXYXY();
            var (x1, y1, x2, y2) = transform.ToImage(left, top, right, bottom);
            return new Detection<T>(new BoundingBox<T>(NumOps.FromDouble(x1), NumOps.FromDouble(y1), NumOps.FromDouble(x2), NumOps.FromDouble(y2)),
                d.ClassId, d.Confidence, d.ClassName);
        }).ToList();
    }

    private (int Height, int Width) GetValidatedInputSize()
    {
        // InputSize is publicly mutable, so validate at each consuming boundary rather than
        // only at construction. Return the dimensions, not the caller-owned array.
        var inputSize = Options.InputSize;
        if (inputSize is null) return (Published.InputHeight, Published.InputWidth);
        if (inputSize.Length != 2)
        {
            throw new ArgumentException(
                "InputSize must contain exactly two positive dimensions [height, width].",
                nameof(Options.InputSize));
        }

        int height = inputSize[0];
        int width = inputSize[1];
        if (height <= 0 || width <= 0)
        {
            throw new ArgumentException(
                "InputSize must contain exactly two positive dimensions [height, width].",
                nameof(Options.InputSize));
        }

        return (height, width);
    }

    /// <summary>
    /// Resizes an image tensor to the specified dimensions.
    /// </summary>
    /// <param name="image">Input image.</param>
    /// <param name="targetHeight">Target height.</param>
    /// <param name="targetWidth">Target width.</param>
    /// <returns>Resized image.</returns>
    protected virtual Tensor<T> ResizeImage(Tensor<T> image, int targetHeight, int targetWidth)
    {
        int srcHeight = image.Shape[2];
        int srcWidth = image.Shape[3];

        if (srcHeight == targetHeight && srcWidth == targetWidth)
        {
            return image;
        }

        // Bilinear with src = dst * in / out and the far tap clamped to the last row or column, as engine ops.
        return CvTensorOps<T>.ResizeBilinearAsymmetric(image, targetHeight, targetWidth);
    }


    /// <summary>
    /// Scales image values to [0, 1], then applies <see cref="ObjectDetectionOptions{T}.ImageMean"/> and
    /// <see cref="ObjectDetectionOptions{T}.ImageStd"/> when they are set.
    /// </summary>
    /// <param name="image">Input image with values [0, 255].</param>
    /// <returns>Normalized image.</returns>
    protected virtual Tensor<T> Normalize(Tensor<T> image)
    {
        var scaled = Engine.TensorMultiplyScalar(image, NumOps.FromDouble(1.0 / 255.0));
        var publishedMean = Options.ImageMean ?? Published.Mean;
        var publishedStd = Options.ImageStd ?? Published.Std;
        if (publishedMean is null && publishedStd is null) return scaled;

        int channels = image.Shape[1];
        var mean = ChannelValues(publishedMean, 0.0, channels, nameof(Options.ImageMean));
        var std = ChannelValues(publishedStd, 1.0, channels, nameof(Options.ImageStd));
        if (std.Any(v => v <= 0)) throw new ArgumentException("ImageStd must be positive.", nameof(Options.ImageStd));
        return Engine.TensorBroadcastDivide(Engine.TensorBroadcastSubtract(scaled, PerChannel(mean)), PerChannel(std));
    }

    private static double[] ChannelValues(double[]? values, double unset, int channels, string name)
    {
        if (values is null) return Enumerable.Repeat(unset, channels).ToArray();
        if (values.Length != channels || values.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
            throw new ArgumentException($"{name} needs one finite value per image channel ({channels}).", name);
        return values;
    }

    private Tensor<T> PerChannel(double[] values)
        => new(values.Select(v => NumOps.FromDouble(v)).ToArray(), new[] { 1, values.Length, 1, 1 });

    /// <summary>
    /// Extracts a single image from a batch.
    /// </summary>
    /// <param name="batch">Batch of images.</param>
    /// <param name="index">Index of the image to extract.</param>
    /// <returns>Single image tensor.</returns>
    protected Tensor<T> ExtractBatchItem(Tensor<T> batch, int index)
    {
        int channels = batch.Shape[1];
        int height = batch.Shape[2];
        int width = batch.Shape[3];

        return Engine.TensorSlice(batch, new[] { index, 0, 0, 0 }, new[] { 1, channels, height, width });
    }

    /// <summary>
    /// Gets the default COCO class names.
    /// </summary>
    /// <returns>Array of 80 COCO class names.</returns>
    protected static string[] GetCocoClassNames()
    {
        return new[]
        {
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        };
    }

    #region ModelBase Overrides

    /// <summary>
    /// Predicts by running the forward pass and returning raw network outputs concatenated.
    /// </summary>
    /// <remarks>
    /// Each output is flattened per image to <c>[batch, -1]</c> and the results are concatenated, so
    /// the prediction carries every head: all YOLO pyramid levels, both DETR's class logits and its
    /// boxes. It used to return <c>outputs[0]</c> alone despite this summary, so a detector trained
    /// against <see cref="Predict"/> never trained any head but the first. A single-output model is
    /// unchanged.
    /// </remarks>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        NoteResolvedInput(input);
        return ForwardHandlesOneImage
            ? CvTensorOps<T>.ConcatenateOutputsPerImage(input, Forward)
            : CvTensorOps<T>.ConcatenateOutputs(Forward(input));
    }

    /// <summary>
    /// True for a detector whose <see cref="Forward"/> handles one image (a two-stage RoI head), so
    /// <see cref="Predict"/> runs it per image and returns one row per image.
    /// </summary>
    internal virtual bool ForwardHandlesOneImage => false;

    #endregion

    /// <summary>Trains structured heads with typed targets through the shared single-update path.</summary>
    /// <remarks>The derived model validates its task targets before calling this method.</remarks>
    protected void TrainWithTargets<TTarget>(Tensor<T> input, TTarget targets,
        Func<List<Tensor<T>>, TTarget, Tensor<T>> loss) where TTarget : class
        => TrainWithTargets(input, targets, Forward, loss);

    /// <summary>Trains heads produced by a training-specific forward, such as auxiliary heads inference drops.</summary>
    /// <remarks>The derived model validates its task targets before calling this method.</remarks>
    protected void TrainWithTargets<TTarget>(Tensor<T> input, TTarget targets,
        Func<Tensor<T>, List<Tensor<T>>> forward, Func<List<Tensor<T>>, TTarget, Tensor<T>> loss) where TTarget : class
        => TrainWithTargets<List<Tensor<T>>, TTarget>(input, targets, forward, loss);

    /// <inheritdoc />
    protected override int[] DeferredParameterProbeShape
    {
        get
        {
            var (height, width) = ProbeSize ?? GetValidatedInputSize();
            return new[] { 1, InputChannels, height, width };
        }
    }

    /// <summary>
    /// Scale factors from the network-input frame (the <see cref="ObjectDetectionOptions{T}.InputSize"/>
    /// that <see cref="Preprocess"/> resizes to) to the source image's frame.
    /// </summary>
    /// <remarks>
    /// Boxes decode in network-input coordinates. Clipping them to the source image's size without
    /// this mapping produced inverted boxes (x1 beyond x2) whenever the source image was smaller than
    /// the input size, and silently dropped the boxes a two-stage detector's degenerate-box check
    /// then rejected.
    /// </remarks>
    protected (double ScaleX, double ScaleY) InputToImageScale(int imageWidth, int imageHeight)
    {
        var (inputHeight, inputWidth) = GetValidatedInputSize();
        return (imageWidth / (double)inputWidth, imageHeight / (double)inputHeight);
    }

    /// <summary>
    /// Gets the IoU threshold non-maximum suppression actually applies for a requested threshold.
    /// </summary>
    /// <param name="requested">The threshold passed to <c>Detect</c>.</param>
    /// <returns>The requested threshold, unless the model deliberately suppresses less aggressively.</returns>
    /// <remarks>
    /// Set-prediction detectors (DETR, RT-DETR) are trained so that each object gets one query, and
    /// apply NMS only as a safety net at a high threshold rather than at the caller's value. That
    /// used to happen silently inside their post-processing; it is now declared here so callers can
    /// see it.
    /// </remarks>
    public virtual double EffectiveNmsThreshold(double requested) => requested;

}
