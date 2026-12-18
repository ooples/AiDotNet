using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// FastSAM (Fast Segment Anything): YOLOv8-seg trained with one "object" class to segment everything in an image,
/// then prompted by selecting among those masks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> FastSAM splits "segment anything" into two steps. First a fast instance segmenter (YOLOv8-seg)
/// finds every object-like region in the image, whatever it is. Then a prompt - a box or some clicked points - picks
/// the masks it refers to. Because the first step is a CNN detector rather than SAM's large transformer, it runs
/// tens of times faster.
/// </para>
/// <para>
/// <b>Architecture</b>: the ultralytics YOLOv8-seg network (<c>yolov8-seg.yaml</c>) with one class: the C2f backbone,
/// SPPF, the C2f PAN-FPN neck and the <c>Segment</c> head (box, one class score and 32 mask coefficients per grid cell,
/// plus the <c>Proto</c> prototype masks). <see cref="FastSAMModelSize.X"/> (yolov8x-seg, the paper's model and the
/// default) and <see cref="FastSAMModelSize.S"/> (yolov8s-seg) are the two published checkpoints, whose ultralytics
/// state dicts load with <c>LoadTorchWeights</c>.
/// </para>
/// <para>
/// <b>Everything mode</b> (<see cref="SetImage"/>, <see cref="SegmentEverything"/>) is ultralytics'
/// <c>FastSAMPredictor</c>: the boxes above <see cref="FastSAMOptions.ConfidenceThreshold"/>, non-maximum suppression
/// at <see cref="FastSAMOptions.IouThreshold"/>, at most <see cref="FastSAMOptions.MaxDetections"/> masks, each
/// <c>sigmoid(coefficients · prototypes) &gt; 0.5</c> upsampled to the image and cropped to its box (empty masks are
/// dropped). Box sides within 20 pixels of the image border are then moved onto it, and a box whose IoU with the whole
/// image exceeds 0.9 becomes the whole image.
/// </para>
/// <para>
/// <b>Prompts</b> select among those masks as <c>FastSAMPredictor.prompt</c> does. A box prompt picks, per box, the
/// mask with the highest IoU between the box and the mask (the box area plus the mask area, less the mask pixels
/// inside the box, as the union). Point prompts pick the masks that contain a foreground point and no background
/// point (all masks free of the background points when every point is background). The result holds the selected
/// masks in confidence order. FastSAM has no mask prompt; its text prompt needs CLIP, which this class does not
/// carry.
/// </para>
/// <para>
/// The network runs at the image's own size, padded at the bottom and right to multiples of 32; the paper resizes
/// images so that the long side is 1024 first, which is the default input geometry.
/// </para>
/// <para>
/// <b>Training:</b> <see cref="TrainInstances"/> trains with ultralytics' segmentation loss (<c>v8SegmentationLoss</c>)
/// with every object as class 0, as FastSAM was trained on SA-1B.
/// </para>
/// <para>
/// <b>Reference:</b> Zhao et al., "Fast Segment Anything", arXiv 2306.12156 (2023); CASIA-IVA-Lab/FastSAM;
/// ultralytics <c>ultralytics/models/fastsam</c>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ImageSegmentation,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new FastSAM&lt;double&gt;(architecture);   // FastSAM-x
/// model.SetImage(image);                                   // [3, H, W] scaled to [0, 1]
/// var everything = model.SegmentEverything();
/// var picked = model.SegmentFromBox(new Tensor&lt;double&gt;(new[] { 4 }, new Vector&lt;double&gt;(new[] { 100.0, 80, 400, 360 })));
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, TensorAxis.Length,
    Direction = TensorLayoutDirection.Output, BatchOptional = true,
    Note = "Per grid cell: four box values, the sigmoid object score and 32 mask coefficients (ultralytics' Segment output).")]
[ResearchPaper("Fast Segment Anything", "https://arxiv.org/abs/2306.12156", Year = 2023, Authors = "Xu Zhao, Wenchao Ding, Yongqi An, Yinglong Du, Tao Yu, Min Li, Ming Tang, Jinqiao Wang")]
public partial class FastSAM<T> : Common.PromptableSegmentationBase<T>
{
    // FastSAMPredictor: box sides this close to the border move onto it; a box this similar to the image becomes it.
    private const double BorderSnap = 20.0;
    private const double FullImageIoU = 0.9;
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly FastSAMOptions _options;
    // The checkpoint size the network was built with; later changes to the options object do not rebuild it.
    private readonly FastSAMModelSize _modelSize;
    private YoloSegmentationRuntime<T>? _runtime;

    // The everything-mode result of the image passed to SetImage and, per mask, its pixels; prompts select from them.
    [Scratch]
    private InstanceSegmentationResult<T>? _everything;
    [Scratch]
    private MaskPixels[]? _maskPixels;

    internal bool UseNativeMode => _useNativeMode;

    internal FastSAMModelSize ModelSize => _modelSize;

    internal YoloSegmentationNetwork<T> Network => Runtime.Network;

    private YoloSegmentationRuntime<T> Runtime
        => _runtime ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");

    /// <summary>Creates the native network.</summary>
    /// <param name="architecture">Input geometry (channels; height and width only describe the default input, 1024x1024
    /// when unset).</param>
    /// <param name="optimizer">Optimizer for training; AdamW by default.</param>
    /// <param name="lossFunction">Loss for <c>Train</c>.</param>
    /// <param name="options">Checkpoint size and inference thresholds; the defaults are the paper's.</param>
    public FastSAM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        FastSAMOptions? options = null)
        : base(architecture, optimizer, lossFunction, (options ??= new FastSAMOptions()).NumClasses)
    {
        options.Validate();
        _options = options;
        _modelSize = options.ModelSize;
        Options = _options;
        ApplySamDefaultGeometry(architecture);
        InitializeLayers();
    }

    /// <summary>Wraps an exported ONNX model.</summary>
    /// <param name="architecture">Input geometry.</param>
    /// <param name="onnxModelPath">Path to the ONNX file.</param>
    /// <param name="options">Inference thresholds.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public FastSAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        FastSAMOptions? options = null)
        : base(architecture, onnxModelPath, (options ??= new FastSAMOptions()).NumClasses)
    {
        options.Validate();
        _options = options;
        _modelSize = options.ModelSize;
        Options = _options;
        ApplySamDefaultGeometry(architecture);
        InitializeLayers();
    }

    /// <summary>
    /// The paper's 1024x1024 input when the architecture leaves the input size unset.
    /// </summary>
    private void ApplySamDefaultGeometry(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 1024;
        if (architecture.InputWidth <= 0) _width = 1024;
    }

    private static AiDotNet.Models.Options.ModelSize Scale(FastSAMModelSize size) => size switch
    {
        FastSAMModelSize.S => AiDotNet.Models.Options.ModelSize.Small,
        FastSAMModelSize.X => AiDotNet.Models.Options.ModelSize.XLarge,
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "Unknown FastSAM size."),
    };

    /// <summary>Loads an ultralytics state dict (FastSAM-s.pt / FastSAM-x.pt, <c>SegmentationModel.state_dict()</c>
    /// names) into the native network.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Runtime.LoadTorchWeights(source);

    /// <inheritdoc/>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var predictions = Runtime.Run(input).Predictions;
        return hasBatch ? predictions : RemoveBatchDimension(predictions);
    }

    /// <summary>The native output is per grid cell, not per pixel, so it is not resampled to the input; an ONNX
    /// export's dense map is, as for <see cref="YOLOv8Seg{T}"/>.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <summary>The cell count depends on both padded sides at once, which no per-axis relation states.</summary>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <inheritdoc/>
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var result = CvTensorOps<T>.FromOnnxFloat(results.First().AsTensor<float>());
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _runtime is not null) return;
        if (!_useNativeMode)
        {
            ClearLayers();
            return;
        }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("FastSAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _runtime = new YoloSegmentationRuntime<T>(YoloSegmentationFamily.V8, Scale(_modelSize), _numClasses, _channels, layers);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "FastSAM" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "NumClasses", _numClasses },
            { "ModelSize", _modelSize.ToString() },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <summary>
    /// One training step with the ultralytics segmentation loss on a batch of images and their objects (every object
    /// is class 0).
    /// </summary>
    /// <param name="input">Images <c>[B, C, H, W]</c> scaled to [0, 1], with sides that are multiples of 32.</param>
    /// <param name="targets">Per image, its objects: class, normalized box and mask over the input (an empty list for
    /// an image with none).</param>
    public void TrainInstances(Tensor<T> input, IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<T>>> targets)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode.");
        var runtime = Runtime;
        var batch = runtime.PrepareTargets(input, targets);
        TrainWithCustomObjective(input, input, (images, _) => runtime.TrainingObjective(images, batch));
    }

    /// <summary>
    /// The loss assigns targets on the host from each step's predictions, which a compiled training plan would replay
    /// as constants, so this model trains eagerly.
    /// </summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc />
    /// <remarks>The network is a graph (backbone, neck and head with skips), not a chain of its layers, so a training
    /// forward runs it as <see cref="Forward"/> does.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <summary>
    /// Everything mode for one image, <c>[C, H, W]</c> or <c>[1, C, H, W]</c>: every mask the network finds, after
    /// FastSAMPredictor's border adjustment of the boxes (see the class remarks).
    /// </summary>
    internal InstanceSegmentationResult<T> SegmentAll(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        InstanceSegmentationResult<T> result;
        if (!_useNativeMode)
        {
            result = YoloSegmentationRuntime<T>.DenseInstances(Predict(image), _numClasses, _options.MaxDetections,
                _options.ConfidenceThreshold, _options.IouThreshold, "FastSAM");
        }
        else
        {
            // Evaluation-mode forward (batch-norm running statistics); the caller's mode is restored either way.
            bool wasTraining = IsTrainingMode;
            SetTrainingMode(false);
            try
            {
                using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                    result = Runtime.DetectInstances(image, _options.MaxDetections, _options.ConfidenceThreshold, _options.IouThreshold);
            }
            finally
            {
                SetTrainingMode(wasTraining);
            }
        }
        AdjustBoxesToImageBorder(result);
        return result;
    }

    // FastSAMPredictor.finalize_results: adjust_bboxes_to_image_border writes into the result's boxes (every side
    // within 20 pixels of its border moves onto it), then the boxes whose IoU with the whole image exceeds 0.9 become
    // the whole image. The masks were cropped before and keep their pixels.
    [AiDotNet.Attributes.ScalarKernel("Four box corners per detected instance, not per tensor element.")]
    private static void AdjustBoxesToImageBorder(InstanceSegmentationResult<T> result)
    {
        double h = result.ImageHeight, w = result.ImageWidth;
        foreach (var instance in result.Instances)
        {
            double x1 = Ops.ToDouble(instance.Box.X1), y1 = Ops.ToDouble(instance.Box.Y1);
            double x2 = Ops.ToDouble(instance.Box.X2), y2 = Ops.ToDouble(instance.Box.Y2);
            if (x1 < BorderSnap) x1 = 0;
            if (y1 < BorderSnap) y1 = 0;
            if (x2 > w - BorderSnap) x2 = w;
            if (y2 > h - BorderSnap) y2 = h;
            // metrics.box_iou (eps 1e-7) against [0, 0, w, h].
            double inter = Math.Max(Math.Min(w, x2) - Math.Max(0, x1), 0) * Math.Max(Math.Min(h, y2) - Math.Max(0, y1), 0);
            double iou = inter / (w * h + (x2 - x1) * (y2 - y1) - inter + 1e-7);
            if (iou > FullImageIoU) (x1, y1, x2, y2) = (0, 0, w, h);
            instance.Box = new BoundingBox<T>(Ops.FromDouble(x1), Ops.FromDouble(y1), Ops.FromDouble(x2),
                Ops.FromDouble(y2), BoundingBoxFormat.XYXY);
        }
    }

    /// <summary>
    /// Per-pixel object scores <c>[1, H, W]</c> for one image: the highest confidence among the everything-mode masks
    /// that cover the pixel, 0 where none does. <see cref="Common.SegmentationModelBase{T}.Predict"/> keeps the raw
    /// network output. An ONNX export's dense map is returned as <see cref="Common.SegmentationModelBase{T}.Predict"/>
    /// returns it, its scores unfiltered.
    /// </summary>
    /// <param name="image">One image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    public override Tensor<T> Segment(Tensor<T> image)
        => _useNativeMode ? YoloSegmentationRuntime<T>.ClassScores(SegmentAll(image), _numClasses) : base.Segment(image);

    #region IPromptableSegmentation

    /// <summary>FastSAM has no mask prompt.</summary>
    public override bool SupportsMaskPrompts => false;

    /// <summary>FastSAM's image state is its everything-mode result; as an image-space map, its per-pixel object
    /// scores <c>[1, H, W]</c> (see <see cref="Segment"/>).</summary>
    protected override Tensor<T> EncodeImage(Tensor<T> image)
        => YoloSegmentationRuntime<T>.ClassScores(SegmentAll(image), _numClasses);

    /// <summary>
    /// Runs everything mode on <paramref name="image"/> (<c>[C, H, W]</c> or <c>[1, C, H, W]</c>, scaled to [0, 1]);
    /// the prompts then select among its masks. The image embedding is the result's per-pixel object scores, so
    /// <see cref="Common.PromptableSegmentationBase{T}"/>'s image checks hold after this call.
    /// </summary>
    public override void SetImage(Tensor<T> image)
    {
        var everything = SegmentAll(image);
        var pixels = IndexMasks(everything);
        var scores = YoloSegmentationRuntime<T>.ClassScores(everything, _numClasses);
        (_everything, _maskPixels, _imageEmbedding, _imageSet) = (everything, pixels, scores, true);
    }

    private (InstanceSegmentationResult<T> Result, MaskPixels[] Pixels) RequireEverything()
    {
        EnsureImageSet();
        return (_everything ?? throw new InvalidOperationException("No everything-mode result is cached; call SetImage()."),
            _maskPixels ?? throw new InvalidOperationException("No everything-mode result is cached; call SetImage()."));
    }

    /// <summary>
    /// The masks selected by point prompts, as <c>FastSAMPredictor.prompt</c> selects them: the masks containing a
    /// foreground point and no background point; when every point is background, all masks containing none of them.
    /// </summary>
    /// <param name="points">Pixel coordinates <c>[N, 2]</c> (or <c>[2]</c>) as (x, y); fractions are truncated and the
    /// coordinates clipped to the image.</param>
    /// <param name="labels">Per point, 1 for foreground and 0 for background (<c>[N]</c>).</param>
    public override PromptedSegmentationResult<T> SegmentFromPoints(Tensor<T> points, Tensor<T> labels)
    {
        if (points is null) throw new ArgumentNullException(nameof(points));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        var coords = Rows(points, 2, nameof(points));
        var (result, masks) = RequireEverything();
        if (labels.Length != coords.Length)
            throw new ArgumentException($"{coords.Length} points need {coords.Length} labels; got {labels.Length}.", nameof(labels));
        int height = result.ImageHeight, width = result.ImageWidth;
        var pixels = coords.Select(p => (X: Clamp((long)p[0], width - 1), Y: Clamp((long)p[1], height - 1))).ToArray();
        // torch.as_tensor(labels, dtype=torch.int32): fractions truncate; a label is foreground when it is 1.
        var label = labels.Contiguous().Cast<double>().ToArray().Select(v => (int)v).ToArray();
        bool allBackground = label.Sum() == 0;
        var selected = new List<int>();
        for (int m = 0; m < masks.Length; m++)
        {
            var mask = masks[m];
            bool In(int i) => mask.Contains(pixels[i].X, pixels[i].Y);
            bool keep = allBackground || Enumerable.Range(0, pixels.Length).Any(i => label[i] == 1 && In(i));
            if (keep && !Enumerable.Range(0, pixels.Length).Any(i => label[i] == 0 && In(i))) selected.Add(m);
        }
        return Select(result, selected);
    }

    /// <summary>
    /// The masks selected by box prompts, as <c>FastSAMPredictor.prompt</c> selects them: per box, the mask with the
    /// highest IoU between the box and the mask (a box that no mask reaches selects none).
    /// </summary>
    /// <param name="box">Boxes <c>[4]</c> or <c>[N, 4]</c> as (x1, y1, x2, y2) in pixels; fractions are truncated and the
    /// boxes clipped to the image.</param>
    public override PromptedSegmentationResult<T> SegmentFromBox(Tensor<T> box)
    {
        if (box is null) throw new ArgumentNullException(nameof(box));
        var boxes = Rows(box, 4, nameof(box));
        var (result, masks) = RequireEverything();
        int height = result.ImageHeight, width = result.ImageWidth, count = masks.Length;
        var selected = new HashSet<int>();
        foreach (var b in boxes)
        {
            // torch.as_tensor(bboxes, dtype=torch.int32), then ops.clip_boxes.
            int x1 = Clamp((long)b[0], width), y1 = Clamp((long)b[1], height);
            int x2 = Clamp((long)b[2], width), y2 = Clamp((long)b[3], height);
            double boxArea = (double)(y2 - y1) * (x2 - x1);
            int best = -1;
            double bestIoU = double.NegativeInfinity;
            bool reached = false;
            for (int m = 0; m < count; m++)
            {
                double inside = masks[m].CountIn(x1, y1, x2, y2);
                reached |= inside > 0;
                // torch.argmax keeps the first of equal values; a NaN (an empty box and mask) is the maximum.
                double iou = inside / (boxArea + masks[m].Area - inside);
                if (best < 0 || iou > bestIoU || (double.IsNaN(iou) && !double.IsNaN(bestIoU)))
                {
                    best = m;
                    bestIoU = iou;
                }
            }
            if (reached && best >= 0) selected.Add(best);
        }
        return Select(result, selected.OrderBy(i => i).ToList());
    }

    /// <summary>FastSAM has no mask prompt (<see cref="SupportsMaskPrompts"/> is false).</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override PromptedSegmentationResult<T> SegmentFromMask(Tensor<T> mask)
        => throw new NotSupportedException("FastSAM has no mask prompt; use a box or point prompt.");

    /// <summary>Every everything-mode mask of the image passed to <see cref="SetImage"/>, one result per mask, in
    /// confidence order.</summary>
    public override List<PromptedSegmentationResult<T>> SegmentEverything()
    {
        var (result, _) = RequireEverything();
        return Enumerable.Range(0, result.Instances.Count).Select(i => Select(result, new List<int> { i })).ToList();
    }

    // A mask's pixels within its bounding rectangle, and its area. The masks are cropped to their boxes, so the
    // prompts read a few rectangles instead of every mask's full plane.
    private sealed class MaskPixels
    {
        internal int X0, Y0, Width, Height, Area;
        internal bool[] Inside = Array.Empty<bool>();

        internal bool Contains(int x, int y)
            => x >= X0 && x < X0 + Width && y >= Y0 && y < Y0 + Height && Inside[(y - Y0) * Width + (x - X0)];

        // The mask's pixels in [x1, x2) x [y1, y2).
        [AiDotNet.Attributes.ScalarKernel("Counts boolean mask pixels inside a rectangle; no numeric element-wise operation.")]
        internal int CountIn(int x1, int y1, int x2, int y2)
        {
            int left = Math.Max(x1, X0), right = Math.Min(x2, X0 + Width);
            int top = Math.Max(y1, Y0), bottom = Math.Min(y2, Y0 + Height);
            int n = 0;
            for (int y = top; y < bottom; y++)
                for (int x = left; x < right; x++)
                    if (Inside[(y - Y0) * Width + (x - X0)]) n++;
            return n;
        }
    }

    // Once per SetImage: each mask's foreground (value > 0.5) within its bounding rectangle.
    [AiDotNet.Attributes.ScalarKernel("One threshold test per mask pixel, once per image; the prompts then read only the rectangles.")]
    private static MaskPixels[] IndexMasks(InstanceSegmentationResult<T> result)
    {
        int width = result.ImageWidth, height = result.ImageHeight;
        var index = new MaskPixels[result.Instances.Count];
        for (int m = 0; m < index.Length; m++)
        {
            var values = result.Instances[m].Mask.Contiguous().Cast<double>().ToArray();
            int minX = width, minY = height, maxX = -1, maxY = -1, area = 0;
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    if (values[y * width + x] > 0.5)
                    {
                        area++;
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
            var pixels = new MaskPixels { Area = area };
            if (area > 0)
            {
                (pixels.X0, pixels.Y0, pixels.Width, pixels.Height) = (minX, minY, maxX - minX + 1, maxY - minY + 1);
                pixels.Inside = new bool[pixels.Width * pixels.Height];
                for (int y = minY; y <= maxY; y++)
                    for (int x = minX; x <= maxX; x++)
                        pixels.Inside[(y - minY) * pixels.Width + (x - minX)] = values[y * width + x] > 0.5;
            }
            index[m] = pixels;
        }
        return index;
    }

    private static int Clamp(long value, int max) => (int)Math.Min(Math.Max(value, 0), max);

    // The prompt's rows: a [k] vector is one row, a [N, k] matrix N rows.
    private static double[][] Rows(Tensor<T> prompt, int width, string name)
    {
        if (!((prompt.Rank == 1 && prompt.Shape[0] == width) || (prompt.Rank == 2 && prompt.Shape[1] == width)))
            throw new ArgumentException($"Expected [{width}] or [N, {width}]; got [{string.Join(", ", prompt.Shape.ToArray())}].", name);
        var values = prompt.Contiguous().Cast<double>().ToArray();
        return Enumerable.Range(0, values.Length / width).Select(r => values.Skip(r * width).Take(width).ToArray()).ToArray();
    }

    // result[idx]: the selected masks [k, H, W] and their confidences, in the result's order.
    [AiDotNet.Attributes.ScalarKernel("One confidence conversion per selected mask, not per pixel; the masks are copied as whole arrays.")]
    private static PromptedSegmentationResult<T> Select(InstanceSegmentationResult<T> result, List<int> selected)
    {
        int height = result.ImageHeight, width = result.ImageWidth, plane = height * width;
        var data = new T[selected.Count * plane];
        var scores = new double[selected.Count];
        for (int k = 0; k < selected.Count; k++)
        {
            var instance = result.Instances[selected[k]];
            Array.Copy(instance.Mask.Contiguous().ToArray(), 0, data, k * plane, plane);
            scores[k] = Ops.ToDouble(instance.Confidence);
        }
        return new PromptedSegmentationResult<T>
        {
            Masks = new Tensor<T>(new[] { selected.Count, height, width }, new Vector<T>(data)),
            Scores = scores,
        };
    }

    #endregion
}
