using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// Result of instance segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class InstanceSegmentationResult<T>
{
    /// <summary>
    /// List of detected instances with masks.
    /// </summary>
    public List<InstanceMask<T>> Instances { get; set; } = new();

    /// <summary>
    /// Time taken for inference.
    /// </summary>
    public TimeSpan InferenceTime { get; set; }

    /// <summary>
    /// Width of the input image.
    /// </summary>
    public int ImageWidth { get; set; }

    /// <summary>
    /// Height of the input image.
    /// </summary>
    public int ImageHeight { get; set; }

    /// <summary>
    /// Total number of instances detected.
    /// </summary>
    public int InstanceCount => Instances.Count;
}

/// <summary>
/// Represents a single instance with bounding box and segmentation mask.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class InstanceMask<T>
{
    /// <summary>
    /// Bounding box around the instance.
    /// </summary>
    public BoundingBox<T> Box { get; set; }

    /// <summary>
    /// Binary segmentation mask for this instance [height, width].
    /// </summary>
    public Tensor<T> Mask { get; set; }

    /// <summary>
    /// Class ID of the detected instance.
    /// </summary>
    public int ClassId { get; set; }

    /// <summary>
    /// Class name (if available).
    /// </summary>
    public string? ClassName { get; set; }

    /// <summary>
    /// Detection confidence score.
    /// </summary>
    public T Confidence { get; set; }

    /// <summary>
    /// Mask confidence score (if separate from detection confidence).
    /// </summary>
    public T MaskConfidence { get; set; }

    /// <summary>
    /// Creates a new instance mask.
    /// </summary>
    public InstanceMask(BoundingBox<T> box, Tensor<T> mask, int classId, T confidence)
    {
        Box = box;
        Mask = mask;
        ClassId = classId;
        Confidence = confidence;
        MaskConfidence = confidence;
    }

    /// <summary>
    /// Gets the mask area (number of positive pixels).
    /// </summary>
    public int GetMaskArea(INumericOperations<T> numOps)
    {
        // Counted in int: a 0/1 sum in half precision stops at 2048 and rounds above it.
        var engine = AiDotNetEngine.Current;
        return engine.TensorCountNonzero(engine.TensorGreaterThan(Mask, numOps.FromDouble(0.5)));
    }

    /// <summary>
    /// Computes IoU with another instance mask.
    /// </summary>
    public double ComputeMaskIoU(InstanceMask<T> other, INumericOperations<T> numOps)
    {
        if (Mask.Shape[0] != other.Mask.Shape[0] || Mask.Shape[1] != other.Mask.Shape[1])
            return 0;

        // Pixels above 0.5 count as inside; intersection = both inside, union = either inside.
        var engine = AiDotNetEngine.Current;
        var half = numOps.FromDouble(0.5);
        var a = engine.TensorGreaterThan(Mask, half);
        var b = engine.TensorGreaterThan(other.Mask, half);
        // Both counts in int: a 0/1 sum in half precision stops at 2048 and rounds above it.
        int intersection = engine.TensorCountNonzero(engine.TensorMultiply(a, b));
        int union = engine.TensorCountNonzero(engine.TensorMax(a, b));

        return union > 0 ? (double)intersection / union : 0;
    }
}

/// <summary>
/// Options for instance segmentation models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class InstanceSegmentationOptions<T>
{
    private static readonly INumericOperations<T> NumOps =
        Tensors.Helpers.MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Architecture to use for instance segmentation.
    /// </summary>
    public InstanceSegmentationArchitecture Architecture { get; set; } = InstanceSegmentationArchitecture.MaskRCNN;

    /// <summary>
    /// Number of classes to detect.
    /// </summary>
    public int NumClasses { get; set; } = 80;

    /// <summary>
    /// Confidence threshold for detection.
    /// </summary>
    /// <remarks>Left unset, Mask R-CNN uses torchvision's 0.05.</remarks>
    public T ConfidenceThreshold
    {
        get => _confidenceThreshold;
        set
        {
            _confidenceThreshold = value;
            HasConfidenceThreshold = true;
        }
    }

    private T _confidenceThreshold = NumOps.FromDouble(0.5);

    /// <summary>Whether <see cref="ConfidenceThreshold"/> was set.</summary>
    internal bool HasConfidenceThreshold { get; private set; }

    /// <summary>
    /// NMS threshold for suppression.
    /// </summary>
    public T NmsThreshold { get; set; } = NumOps.FromDouble(0.5);

    /// <summary>
    /// Maximum number of detections per image.
    /// </summary>
    public int MaxDetections { get; set; } = 100;

    /// <summary>
    /// Mask resolution (output mask size).
    /// </summary>
    public int MaskResolution { get; set; } = 28;

    /// <summary>
    /// Input image size [height, width].
    /// </summary>
    /// <remarks>
    /// For Mask R-CNN the two values are the shortest and the longest side an image is resized to; left unset, they are
    /// torchvision's 800 and 1333.
    /// </remarks>
    public int[] InputSize
    {
        get => _inputSize;
        set
        {
            _inputSize = value;
            _inputSizeSet = true;
        }
    }

    private const int DefaultSide = 640;
    private int[] _inputSize = { DefaultSide, DefaultSide };
    private bool _inputSizeSet;

    /// <summary>Whether the caller assigned <see cref="InputSize"/> or edited either dimension in place.</summary>
    internal bool HasInputSize => _inputSizeSet || _inputSize[0] != DefaultSide || _inputSize[1] != DefaultSide;

    // Json.NET's <property>Specified convention omits an unset override. Writing the getters' fallback
    // values instead would select 640 × 640 and 0.5 over Mask R-CNN's published settings on reload.
    private bool InputSizeSpecified => HasInputSize;
    private bool ConfidenceThresholdSpecified => HasConfidenceThreshold;

    /// <summary>
    /// Whether to use pretrained weights.
    /// </summary>
    public bool UsePretrained { get; set; } = true;

    /// <summary>
    /// URL for pretrained weights.
    /// </summary>
    public string? WeightsUrl { get; set; }

    /// <summary>
    /// Mask threshold for binarization.
    /// </summary>
    public T MaskThreshold { get; set; } = NumOps.FromDouble(0.5);

    /// <summary>
    /// Gets or sets the seed for region and anchor sampling and the default seed for weight initialization.
    /// </summary>
    /// <value>An integer (42 by default), or <see langword="null"/> for unseeded training draws.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Reuse a seed to repeat the same sampling decisions. To start Mask R-CNN
    /// with different weights while keeping the sampling seed, set the seed on <see cref="Rcnn"/>.</para>
    /// </remarks>
    public int? RandomSeed { get; set; } = 42;

    /// <summary>
    /// Two-stage training settings (proposal and RoI sampling, IoU thresholds, loss weights) for
    /// models trained with the R-CNN objectives, such as Mask R-CNN. Null uses the published settings.
    /// </summary>
    public AiDotNet.ComputerVision.Detection.Losses.TwoStageDetectionLossOptions? TwoStageLoss { get; set; }

    /// <summary>
    /// Gets or sets proposal, anchor and initialization settings for Mask R-CNN.
    /// </summary>
    /// <value>Overrides for Mask R-CNN, or <see langword="null"/> for its published defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The seed here takes precedence over <see cref="RandomSeed"/> for weight
    /// initialization only. Other instance segmenters reject these settings.</para>
    /// </remarks>
    public AiDotNet.Models.Options.RcnnOptions? Rcnn { get; set; }

    internal int? InitializationSeed => Rcnn?.Seed ?? RandomSeed;
}

/// <summary>
/// Instance segmentation architectures.
/// </summary>
public enum InstanceSegmentationArchitecture
{
    /// <summary>Mask R-CNN architecture.</summary>
    MaskRCNN,
    /// <summary>YOLO-based segmentation.</summary>
    YOLOSeg,
    /// <summary>SOLOv2 architecture.</summary>
    SOLOv2,
    /// <summary>Mask2Former architecture.</summary>
    Mask2Former
}

/// <summary>
/// Base class for instance segmentation models.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This base class provides the common functionality for all instance segmentation models, which detect and mask individual objects in images.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[AiDotNet.Configuration.YamlConfigurable("InstanceSegmenter")]
public abstract partial class InstanceSegmenterBase<T> : ModelBase<T, Tensor<T>, Tensor<T>>
{
    // Engine and NumOps are inherited from ModelBase, which also gives every instance segmenter the
    // shared parameter surface (count, flat vector, chunks, serialization, cloning) and the tape-based
    // training step. As a plain class this base had none of it, so no instance segmenter could train.
    // Match the constructor parameter in the result facade's JSON so the right heads exist before loading weights.
    [Newtonsoft.Json.JsonProperty]
    protected readonly InstanceSegmentationOptions<T> Options;

    /// <summary>
    /// Name of this segmentation model.
    /// </summary>
    public abstract string Name { get; }

    /// <summary>
    /// Creates a new instance segmenter.
    /// </summary>
    protected InstanceSegmenterBase(InstanceSegmentationOptions<T> options)
    {
        Options = options ?? throw new ArgumentNullException(nameof(options));
        if (options.Rcnn is not null && !SupportsRcnnOptions)
            throw new NotSupportedException($"{GetType().Name} does not read InstanceSegmentationOptions.Rcnn; leave it null.");
        // Arm the per-layer initialization seed scope before the derived constructor builds any layer
        // (the same root-model contract ObjectDetectorBase, TextDetectorBase and OCRBase follow). Every
        // layer, the BackboneLayerShims adapters' inner layers, and the necks and heads that draw from
        // the scope then take a deterministic seed, so two models built from equal options start from
        // equal weights (#2201). A null seed leaves the scope unarmed unless AmbientFallbackSeed is set.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Options.InitializationSeed);
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.OfferSeedToNestedBackbone();
    }

    /// <summary>Whether the model reads <see cref="InstanceSegmentationOptions{T}.Rcnn"/>.</summary>
    private protected virtual bool SupportsRcnnOptions => false;

    /// <summary>The trainable tensors a training step leaves as they are. None by default.</summary>
    internal virtual IEnumerable<Tensor<T>> FrozenTensors() => Array.Empty<Tensor<T>>();

    /// <summary>The model's own training optimizer. Null, the default, is plain SGD at <see cref="TrainingLearningRate"/>.</summary>
    private protected virtual IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer() => null;

    // Kept for the life of the model, so its momentum carries from step to step; a rebuilt copy starts fresh.
    [AiDotNet.Attributes.Scratch]
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainingOptimizer;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _trainingOptimizer ??= CreateTrainingOptimizer();

    [AiDotNet.Attributes.Scratch]
    private protected bool IsTrainingMode;

    /// <summary>
    /// Switches training mode on the segmenter and its sub-networks (batch statistics vs running statistics).
    /// </summary>
    private protected virtual void SetTrainingModeCore(bool training)
    {
        IsTrainingMode = training;
    }

    /// <summary>
    /// Runs the network and returns its raw heads, in a fixed order the model documents.
    /// </summary>
    /// <param name="input">Input image tensor [batch, channels, height, width].</param>
    protected abstract List<Tensor<T>> Forward(Tensor<T> input);

    /// <summary>
    /// The indices of <see cref="Forward"/> outputs that are data rather than predictions, such as the
    /// proposal boxes a two-stage model's heads received. <see cref="Predict"/> carries them for
    /// post-processing, but no gradient reaches them, so <see cref="Train"/> takes them out of its loss.
    /// Empty by default.
    /// </summary>
    protected virtual IReadOnlyCollection<int> DataOutputIndices => Array.Empty<int>();

    /// <summary>
    /// Predicts by running the forward pass and returning every raw head, flattened per image and
    /// concatenated, so a step trained against <see cref="Predict"/> reaches every head.
    /// </summary>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return ForwardHandlesOneImage
            ? CvTensorOps<T>.ConcatenateOutputsPerImage(input, Forward)
            : CvTensorOps<T>.ConcatenateOutputs(Forward(input));
    }

    /// <summary>
    /// True for a segmenter whose <see cref="Forward"/> handles one image (a two-stage RoI head), so
    /// <see cref="Predict"/> runs it per image and returns one row per image.
    /// </summary>
    internal virtual bool ForwardHandlesOneImage => false;

    /// <summary>Gets the step size used by <see cref="Train"/>.</summary>
    protected virtual double TrainingLearningRate => 0.001;

    /// <summary>
    /// Runs one raw-output regression step against <see cref="Predict"/> (mean squared error, SGD on
    /// every trainable tensor), with <see cref="DataOutputIndices"/> out of the loss. A model's own
    /// objective, such as Mask R-CNN's multi-task loss, is exposed through its typed training method.
    /// </summary>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        bool wasTraining = IsTrainingMode;
        SetTrainingModeCore(true);
        try
        {
            // The mean runs over the predictions only: the padding rows of the per-RoI heads and the data outputs
            // carry the target's values, and counting them made the loss depend on how many proposals survived NMS.
            // A one-image forward (a two-stage RoI head) runs per image here too, so the step's layout is Predict's.
            int predictionCount = -1;
            RecordTrainingLoss(TensorModelTrainer<T>.Step(
                this, input, expectedOutput, NumOps.FromDouble(TrainingLearningRate),
                x => ForwardHandlesOneImage
                    ? CvTensorOps<T>.ConcatenateTrainableOutputsPerImage(
                        x, Forward, DataOutputIndices, expectedOutput, out predictionCount)
                    : CvTensorOps<T>.ConcatenateTrainableOutputs(
                        Forward(x), DataOutputIndices, expectedOutput, out predictionCount),
                (predicted, target) => CvTensorOps<T>.MeanSquaredErrorOverPredictions(predicted, target, predictionCount),
                TrainingOptimizer));
        }
        finally
        {
            SetTrainingModeCore(wasTraining);
        }
    }

    /// <summary>
    /// Runs one step of a model-specific objective over typed targets, through the shared tape step.
    /// </summary>
    protected void TrainWithTargets<TTarget>(Tensor<T> input, TTarget targets,
        Func<Tensor<T>, List<Tensor<T>>> forward, Func<List<Tensor<T>>, TTarget, Tensor<T>> loss) where TTarget : class
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        bool wasTraining = IsTrainingMode;
        bool evaluates = EvaluationRandom is not null;
        SetTrainingModeCore(!evaluates);
        try
        {
            RecordTrainingLoss(evaluates
                ? PictureSampleObjective<T>.Evaluate(input, targets, forward, loss)
                : TensorModelTrainer<T>.StepWithTargets(
                this, input, targets, NumOps.FromDouble(TrainingLearningRate), forward, loss, TrainingOptimizer));
        }
        finally
        {
            SetTrainingModeCore(wasTraining);
        }
    }

    /// <summary>
    /// The random draws of a loss that is evaluated without updating the model, or null while the model trains. When it is
    /// set, <see cref="TrainWithTargets{TTarget}"/> only measures the loss, in inference mode.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private protected Random? EvaluationRandom { get; private set; }

    /// <summary>
    /// Trains on, or only evaluates, a batch of pictures with the model's own typed step and returns the mean loss per
    /// picture. An evaluation leaves <see cref="GetLastLoss"/> as it was.
    /// </summary>
    private protected T RunPictureSamples<TTarget>(IReadOnlyList<(Tensor<T> Image, TTarget Target)> pictures, bool update,
        Action<Tensor<T>, IReadOnlyList<TTarget>> step)
    {
        T previousLoss = _lastTrainingLoss;
        EvaluationRandom = update ? null : PictureSampleObjective<T>.CreateEvaluationRandom();
        try
        {
            return PictureSampleObjective<T>.Mean(pictures, step, GetLastLoss);
        }
        finally
        {
            EvaluationRandom = null;
            if (!update) RecordTrainingLoss(previousLoss);
        }
    }

    [AiDotNet.Attributes.Scratch]
    private bool _parametersResolved;

    [AiDotNet.Attributes.Scratch]
    private bool _resolvingParameters;

    /// <summary>
    /// Gives every lazily-shaped layer its weights, once, by running a zero image of the configured
    /// input size through <see cref="Forward"/> and then <see cref="MaterializeAuxiliaryHeads"/>.
    /// </summary>
    /// <remarks>
    /// Several layers size their weights on their first forward pass, so until then the parameter
    /// layout is shape-deferred: counting, reading, training, serializing and cloning all threw. Every
    /// image of a given size resolves the same shapes, as convolution weights do not depend on it.
    /// </remarks>
    protected void ResolveDeferredParameters()
    {
        if (_parametersResolved || _resolvingParameters) return;
        _resolvingParameters = true;
        try
        {
            var size = Options.InputSize;
            if (size is null || size.Length != 2 || size[0] <= 0 || size[1] <= 0)
                throw new InvalidOperationException("InputSize must be [height, width] with positive entries.");
            // Not a step: shapes resolve, but a training-mode BatchNorm must not fold the zero image into the running
            // statistics inference reads, and nothing draws.
            using (AiDotNet.NeuralNetworks.Layers.InferenceMode.Enter())
            using (AiDotNet.Training.CompiledStepRandom<T>.SuppressDraws())
            {
                Forward(new Tensor<T>(new[] { 1, 3, size[0], size[1] }));
                MaterializeAuxiliaryHeads();
            }
            _parametersResolved = true;
        }
        finally
        {
            _resolvingParameters = false;
        }
    }

    /// <summary>
    /// Runs a zero input through any head <see cref="Forward"/> does not reach (one fed per detection,
    /// such as a mask head), so its weights exist before the parameters are read.
    /// </summary>
    protected virtual void MaterializeAuxiliaryHeads()
    {
    }

    /// <inheritdoc />
    public override long ParameterCount
    {
        get
        {
            ResolveDeferredParameters();
            return base.ParameterCount;
        }
    }

    /// <inheritdoc />
    public override Vector<T> GetParameters()
    {
        ResolveDeferredParameters();
        return base.GetParameters();
    }

    /// <inheritdoc />
    public override void SetParameters(Vector<T> parameters)
    {
        ResolveDeferredParameters();
        base.SetParameters(parameters);
    }

    /// <inheritdoc />
    public override IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        ResolveDeferredParameters();
        return base.GetParameterStateChunks();
    }

    /// <inheritdoc />
    public override byte[] Serialize()
    {
        ResolveDeferredParameters();
        return base.Serialize();
    }

    /// <inheritdoc />
    /// <remarks>A rebuilt copy resolves the same shapes before this model's state is loaded into it.</remarks>
    protected override void PrepareCopyForStateRestore(ModelBase<T, Tensor<T>, Tensor<T>> copy)
    {
        if (copy is InstanceSegmenterBase<T> rebuilt) rebuilt.ResolveDeferredParameters();
    }

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var copy = DeepCopy();
        InterfaceGuard.Parameterizable(copy).SetParameters(parameters);
        return copy;
    }

    [AiDotNet.Attributes.Scratch]
    private T _lastTrainingLoss = Tensors.Helpers.MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>Gets the loss of the most recent training step, measured before its update.</summary>
    public T GetLastLoss() => _lastTrainingLoss;

    /// <summary>Records the loss a training step reported.</summary>
    protected void RecordTrainingLoss(T loss) => _lastTrainingLoss = loss;

    /// <summary>
    /// Performs instance segmentation on an image.
    /// </summary>
    /// <param name="image">Input image tensor [batch, channels, height, width].</param>
    /// <returns>Instance segmentation result with masks.</returns>
    public abstract InstanceSegmentationResult<T> Segment(Tensor<T> image);

    /// <summary>
    /// Gets the total parameter count.
    /// </summary>
    public abstract long GetParameterCount();

    /// <summary>
    /// Loads pretrained weights.
    /// </summary>
    public abstract Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default);

    /// <summary>
    /// Saves model weights.
    /// </summary>
    public abstract void SaveWeights(string path);

    /// <summary>
    /// Resizes a mask to target size using bilinear interpolation.
    /// </summary>
    protected Tensor<T> ResizeMask(Tensor<T> mask, int targetHeight, int targetWidth)
    {
        int srcH = mask.Shape[0];
        int srcW = mask.Shape[1];

        // Bilinear with src = dst / out * in and the far tap clamped, as engine ops on a [1, 1, H, W] view.
        var nchw = Engine.Reshape(mask, new[] { 1, 1, srcH, srcW });
        var resized = CvTensorOps<T>.ResizeBilinearAsymmetric(nchw, targetHeight, targetWidth);
        return Engine.Reshape(resized, new[] { targetHeight, targetWidth });
    }


    /// <summary>
    /// Binarizes a mask using threshold.
    /// </summary>
    protected Tensor<T> BinarizeMask(Tensor<T> mask, T threshold)
        => Engine.TensorGreaterThan(mask, threshold);

    /// <summary>
    /// Crops a mask to bounding box region.
    /// </summary>
    protected Tensor<T> CropMaskToBox(Tensor<T> mask, BoundingBox<T> box, int imageHeight, int imageWidth)
    {
        int x1 = Math.Max(0, (int)NumOps.ToDouble(box.X1));
        int y1 = Math.Max(0, (int)NumOps.ToDouble(box.Y1));
        int x2 = Math.Min(imageWidth, (int)NumOps.ToDouble(box.X2));
        int y2 = Math.Min(imageHeight, (int)NumOps.ToDouble(box.Y2));

        int cropW = x2 - x1;
        int cropH = y2 - y1;

        if (cropW <= 0 || cropH <= 0)
            return new Tensor<T>(new[] { 1, 1 });

        // The part of the box inside the mask is copied; any part past the mask's extent stays zero.
        var cropped = new Tensor<T>(new[] { cropH, cropW });
        int copyH = Math.Min(cropH, mask.Shape[0] - y1);
        int copyW = Math.Min(cropW, mask.Shape[1] - x1);
        if (copyH <= 0 || copyW <= 0)
            return cropped;

        var inside = Engine.TensorSlice(mask, new[] { y1, x1 }, new[] { copyH, copyW });
        return Engine.TensorSetSlice(cropped, inside, new[] { 0, 0 });
    }

    /// <summary>
    /// Applies sigmoid activation to tensor.
    /// </summary>
    protected void ApplySigmoid(Tensor<T> tensor)
        => Engine.SigmoidInPlace(tensor);

    /// <summary>
    /// Matrix NMS (Wang et al. 2020, SOLOv2 Sec. 4; the official SOLO <c>matrix_nms</c>): every candidate keeps its
    /// place and its score is multiplied by a decay computed from its IoU with higher-scored masks of the same class,
    /// <c>min_i exp(-sigma IoU(i,j)^2) / exp(-sigma max_k IoU(k,i)^2)</c> over higher-scored i (gaussian kernel). Scores
    /// below <paramref name="updateThreshold"/> are then dropped and the rest are sorted and cut to
    /// <paramref name="maxPerImage"/>.
    /// </summary>
    /// <remarks>
    /// The pairwise intersections are one matrix product of the flattened binary masks; the n x n decay is computed on
    /// those plain values. Before the decay the candidates are sorted by score and cut to <paramref name="maxBeforeNms"/>
    /// (SOLO's <c>nms_pre</c>).
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Reads and writes one scalar confidence per instance object; the mask work is one engine matrix product.")]
    private protected List<InstanceMask<T>> ApplyMatrixNMS(List<InstanceMask<T>> instances, double sigma = 2.0,
        double updateThreshold = 0.05, int maxPerImage = 100, int maxBeforeNms = 500)
    {
        var sorted = instances.OrderByDescending(i => NumOps.ToDouble(i.Confidence)).Take(maxBeforeNms).ToList();
        int n = sorted.Count;
        if (n == 0) return sorted;

        var rows = new Tensor<T>[n];
        for (int i = 0; i < n; i++) rows[i] = Engine.Reshape(sorted[i].Mask, new[] { 1, sorted[i].Mask.Length });
        // The pixel counts are accumulated in double: a narrow T (Half tops out at 65504) would overflow the
        // intersections and areas of large masks to infinity, and the decay would then spare exact duplicates.
        var masks = Engine.TensorConcatenate(rows, axis: 0).Cast<double>();
        var inter = Engine.TensorMatMul(masks, Engine.TensorTranspose(masks)).ToArray();
        var area = Engine.ReduceSum(masks, new[] { 1 }, keepDims: false).ToArray();

        // iou[i, j] for i < j and the same class (the upper triangle of iou * label in matrix_nms), zero elsewhere.
        var iou = new double[n, n];
        var compensate = new double[n];
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                if (sorted[i].ClassId != sorted[j].ClassId) continue;
                double union = area[i] + area[j] - inter[i * n + j];
                double v = union > 0 ? inter[i * n + j] / union : 0.0;
                iou[i, j] = v;
                if (v > compensate[j]) compensate[j] = v;
            }
        }

        var kept = new List<InstanceMask<T>>();
        for (int j = 0; j < n; j++)
        {
            // Column j of decay / compensate: rows i >= j carry iou 0, so they contribute exp(sigma c_i^2) >= 1, and the
            // minimum over every row matches matrix_nms exactly.
            double decay = double.PositiveInfinity;
            for (int i = 0; i < n; i++)
                decay = Math.Min(decay, Math.Exp(-sigma * iou[i, j] * iou[i, j]) / Math.Exp(-sigma * compensate[i] * compensate[i]));
            double score = NumOps.ToDouble(sorted[j].Confidence) * decay;
            if (score < updateThreshold) continue;
            var instance = sorted[j];
            instance.Confidence = NumOps.FromDouble(score);
            kept.Add(instance);
        }

        return kept.OrderByDescending(i => NumOps.ToDouble(i.Confidence)).Take(maxPerImage).ToList();
    }

    /// <summary>
    /// Applies NMS to filter overlapping instances.
    /// </summary>
    protected List<InstanceMask<T>> ApplyMaskNMS(List<InstanceMask<T>> instances, double iouThreshold)
    {
        if (instances.Count <= 1)
            return instances;

        // Bulk-convert confidences to double once, then sort descending.
        var confValues = new T[instances.Count];
        for (int i = 0; i < instances.Count; i++)
        {
            confValues[i] = instances[i].Confidence;
        }

        using var confTensor = AiDotNetEngine.Current.TensorCast<T, double>(new Tensor<T>(confValues, new[] { confValues.Length }));
        var confDoubles = confTensor.ToArray();

        var sorted = Enumerable.Range(0, instances.Count)
            .OrderByDescending(idx => confDoubles[idx])
            .Select(idx => instances[idx])
            .ToList();
        var keep = new List<InstanceMask<T>>();

        while (sorted.Count > 0)
        {
            var best = sorted[0];
            keep.Add(best);
            sorted.RemoveAt(0);

            sorted = sorted.Where(inst =>
            {
                double iou = best.ComputeMaskIoU(inst, NumOps);
                return iou < iouThreshold;
            }).ToList();
        }

        return keep;
    }
}
