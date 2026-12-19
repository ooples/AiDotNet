using System.IO;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// MedSAM: Segment Anything in Medical Images — SAM ViT-B fine-tuned on 1.57M medical image-mask pairs, prompted by a
/// bounding box around the region of interest.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MedSAM outlines an organ, lesion or other structure in a CT, MRI, X-ray, ultrasound,
/// endoscopy or microscopy image. You give it a box around the structure and it returns the mask inside.
/// </para>
/// <para>
/// <b>Technical Details:</b> the official network (bowang-lab/MedSAM, which ships segment_anything unchanged), checked
/// against the official code:
/// - SAM's ViT-B image encoder (16-pixel patches, 12 blocks, windowed and global attention with relative positions,
///   256-channel neck), SAM's prompt encoder and SAM's two-way mask decoder with a single mask output
/// - MedSAM's inference (<c>MedSAM_Inference.py</c>): the image resized to 1024×1024 as
///   <c>skimage.transform.resize(order=3, anti_aliasing=True, preserve_range=True)</c> resizes it, and min-max normalized
///   to [0, 1], fed to the encoder without SAM's pixel mean and std; the box scaled to the 1024
///   square; the 256×256 logits resized bilinearly to the image and thresholded at probability 0.5
/// - <see cref="SegmentWithBox"/> takes the box prompt; without one, <see cref="SegmentSlice"/> and the forward pass
///   prompt the whole image
/// - Train is MedSAM's fine-tuning (<c>train_one_gpu.py</c>): the box of the ground-truth mask, each side moved out by a
///   random 0–20 pixels; Dice loss (sigmoid, squared denominator) plus binary cross-entropy on the full-size logits; the
///   prompt encoder frozen; AdamW with learning rate 1e-4 and weight decay 0.01
/// </para>
/// <para>
/// <b>Reference:</b> Ma et al., "Segment Anything in Medical Images", Nature Communications 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 1);
/// var model = new MedSAM&lt;double&gt;(architecture);
/// var result = model.SegmentWithBox(slice, box);         // [3, H, W] and [x0, y0, x1, y1]
/// var whole = model.SegmentSlice(slice);                 // the whole image as the box
/// // Every tunable is set through the options object; these are the defaults:
/// var custom = new MedSAM&lt;double&gt;(architecture, options: new MedSAMOptions { BoxShift = 20 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Segment Anything in Medical Images", "https://doi.org/10.1038/s41467-024-44824-z", Year = 2024, Authors = "Jun Ma, Yuting He, Feifei Li, Lin Han, Chenyu You, Bo Wang")]
[ArchitectureFromPaper("https://arxiv.org/abs/2304.02643",
    "MedSAM fine-tunes SAM ViT-B unchanged on medical images, so it runs SAM's network with MedSAM's preprocessing and training.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.999,
                WeightDecay = 0.01,
                Source = "Ma et al. 2024, Sec. 4: the network is optimized by AdamW with beta1 0.9 and "
                        + "beta2 0.999, an initial learning rate of 1e-4 and a weight decay of 0.01.")]
public partial class MedSAM<T> : Common.MedicalSegmentationBase<T>, Foundation.ISamFamilyModel<T>
{
    private readonly MedSAMOptions _options;
    private SamNetwork<T>? _network;
    private SamPredictor<T>? _predictor;

    /// <summary>Draws the training boxes' random shifts.</summary>
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    private static readonly string[] MedSAMModalities =
        ["CT", "MRI_T1", "MRI_T2", "Xray", "Ultrasound", "Endoscopy", "Dermoscopy", "Fundus", "Microscopy", "PET"];

    internal bool UseNativeMode => _useNativeMode;
    internal MedSAMModelSize ModelSize => _options.ModelSize;

    /// <summary>The network (SAM's image encoder, prompt encoder and mask decoder).</summary>
    internal SamNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>MedSAM's inference over the network.</summary>
    private SamPredictor<T> Predictor => _predictor ??= new SamPredictor<T>(Engine, Network, SamImageTransform.SquareMinMax, this);

    Foundation.SamNetwork<T> Foundation.ISamFamilyModel<T>.SamNetwork => Network;

    Foundation.SamPredictor<T> Foundation.ISamFamilyModel<T>.SamPredictor => Predictor;

    /// <inheritdoc />
    public override bool Supports3D => false;

    /// <summary>Creates a trainable MedSAM.</summary>
    /// <param name="architecture">The architecture; its input height and width set the encoder's square size (1024 by
    /// default).</param>
    /// <param name="optimizer">The optimizer (default: the paper's AdamW).</param>
    /// <param name="lossFunction">Reported by the base; training minimizes MedSAM's Dice and cross-entropy loss.</param>
    /// <param name="options">Model options.</param>
    public MedSAM(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MedSAMOptions? options = null)
        : base(architecture, optimizer, lossFunction ?? new CompositeLossWithLogits<T>(
                (new DiceLoss<T>(), 1.0), (new BinaryCrossEntropyWithLogitsLoss<T>(), 1.0)),
            (options = ValidatedOptions(options)).NumClasses, MedSAMModalities)
    {
        _options = options; Options = _options;
        if (architecture.InputHeight <= 0) _height = 1024;
        if (architecture.InputWidth <= 0) _width = 1024;
        InitializeLayers();
    }

    /// <summary>Creates an inference-only MedSAM from an ONNX model.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model.</param>
    /// <param name="options">Model options.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public MedSAM(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MedSAMOptions? options = null)
        : base(architecture, onnxModelPath, (options = ValidatedOptions(options)).NumClasses, MedSAMModalities)
    {
        _options = options; Options = _options;
        if (architecture.InputHeight <= 0) _height = 1024;
        if (architecture.InputWidth <= 0) _width = 1024;
    }

    /// <summary>Defaults and validates the options before the base constructor runs, so invalid options throw before
    /// any layers are built or an ONNX inference session is opened.</summary>
    private static MedSAMOptions ValidatedOptions(MedSAMOptions? options)
    {
        options ??= new MedSAMOptions();
        options.Validate();
        return options;
    }

    /// <summary>MedSAM's learning rate: 1e-4 (Ma et al. 2024, AdamW).</summary>
    protected override double DefaultLearningRate => 1e-4;

    /// <summary>MedSAM's weight decay: 0.01.</summary>
    protected override double DefaultWeightDecay => 0.01;

    /// <summary>SAM ViT-B as MedSAM loads it, its encoder square sized to the architecture's longer side (rounded up to
    /// the 16-pixel patch), fed [0, 1] images without a pixel mean and std.</summary>
    private SamConfiguration Configuration()
    {
        int longer = Math.Max(_height, _width);
        if (_options.ModelSize != MedSAMModelSize.ViTBase)
            throw new NotSupportedException($"MedSAM size {_options.ModelSize} is not supported.");
        return new SamConfiguration
        {
            ImageSize = (longer + 15) / 16 * 16,
            EncoderDim = _options.EncoderDim,
            EncoderDepth = _options.EncoderDepth,
            EncoderHeads = _options.EncoderHeads,
            GlobalAttention = (int[])_options.GlobalAttentionBlocks.Clone(),
            Channels = _channels,
            PixelMean = new[] { 0.0 },
            PixelStd = new[] { 1.0 },
        };
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("MedSAM builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SamNetwork<T>(Engine, layers, Configuration());
        int seed = _options.Seed ?? 42;
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
        _encoderLayerEnd = layers.Count;
    }

    /// <summary>Loads an official MedSAM checkpoint's state dict (<c>medsam_vit_b.pth</c>).</summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read) => Network.LoadTorchWeights(read);

    /// <summary>The same, straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <summary>The whole-image box <c>[B, 4]</c> of a batch.</summary>
    private Tensor<T> WholeImageBoxes(int batch, int height, int width)
    {
        var corners = new double[batch * 4];
        for (int b = 0; b < batch; b++)
        {
            corners[4 * b + 2] = width;
            corners[4 * b + 3] = height;
        }
        return new Tensor<double>(corners, new[] { batch, 4 }).Cast<T>();
    }

    /// <summary>The mask logits <c>[B, 1, H, W]</c> (or <c>[1, H, W]</c>) of images prompted by their whole extent.</summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        var x = hasBatch ? input : AddBatchDimension(input);
        var logits = Predictor.Forward(x, WholeImageBoxes(x.Shape[0], x.Shape[2], x.Shape[3]));
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc/>
    /// <remarks>A model loaded from ONNX runs the exported model.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <summary>
    /// One step of MedSAM's fine-tuning on an image <c>[C,H,W]</c> (or <c>[1,C,H,W]</c>) and its ground-truth mask
    /// (<c>H·W</c> values), or on a batch <c>[B,C,H,W]</c> and its masks (each image's loss, averaged): the mask's box with each side moved out by a random 0 to <see cref="MedSAMOptions.BoxShift"/>
    /// pixels (clipped to the image), the prompt encoder frozen, and the Dice loss (sigmoid, squared denominator) plus the
    /// binary cross-entropy of the full-size logits.
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) throw new InvalidOperationException("Training is not supported in ONNX mode. Use the native mode constructor for training.");
        return new[]
        {
            SamTraining<T>.Declare(Engine, input, expectedOutput, (image, mask) =>
            {
                int h = image.Shape[2], w = image.Shape[3];
                var values = mask.Contiguous().Cast<double>().ToArray();
                var truth = new double[h * w];
                for (int i = 0; i < truth.Length; i++) truth[i] = values[i] > 0.5 ? 1.0 : 0.0;
                var box = MedSAMTraining.ShiftedBox(truth, h, w, _options.BoxShift, _trainingRandom);
                var boxTensor = new Tensor<double>(new[] { 1, 4 }, new Vector<double>(box)).Cast<T>();
                var target = new Tensor<double>(new[] { 1, 1, h, w }, new Vector<double>(truth)).Cast<T>();
                return () => MedSAMTraining.Loss(Engine, Network, Predictor, image, boxTensor, target);
            }),
        };
    }

    /// <summary>
    /// Each step draws its box shift on the host, which a compiled training plan would replay as a constant, so this
    /// model trains on the eager tape.
    /// </summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc />
    /// <remarks>Adds the prompt encoder's Fourier matrix, which is not a layer parameter.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        Foundation.SamNetwork<T>.DeclareFourierMatrix(state, () => _network);
    }

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4; if (!hasBatch) input = AddBatchDimension(input);
        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "MedSAM" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "ModelSize", _options.ModelSize.ToString() },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count },
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    /// <summary>
    /// The probabilities <c>[B, 1, H, W]</c> (or <c>[1, H, W]</c>) of images prompted by boxes <c>[B, 4]</c> (x0, y0, x1,
    /// y1 in each image's pixels), as <c>medsam_inference</c> computes them: the sigmoid of the low-resolution logits,
    /// resized bilinearly to the image.
    /// </summary>
    internal Tensor<T> ProbabilitiesWithBoxes(Tensor<T> images, Tensor<T> boxes)
    {
        bool hasBatch = images.Rank == 4;
        var x = hasBatch ? images : AddBatchDimension(images);
        if (boxes.Rank == 1) boxes = Engine.Reshape(boxes, new[] { 1, 4 });
        if (boxes.Rank != 2 || boxes.Shape[0] != x.Shape[0] || boxes.Shape[1] != 4)
            throw new ArgumentException("MedSAM takes one box [x0, y0, x1, y1] per image.", nameof(boxes));
        Tensor<T> probabilities;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            probabilities = Predictor.Forward(x, boxes, probabilities: true);
        return hasBatch ? probabilities : RemoveBatchDimension(probabilities);
    }

    /// <summary>
    /// The structure inside a box prompt covering the whole slice <c>[C, H, W]</c>, as <c>medsam_inference</c> segments
    /// it: the probabilities are the sigmoid of the low-resolution logits resized bilinearly to the slice, and the labels
    /// the pixels whose probability exceeds 0.5.
    /// </summary>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        if (!_useNativeMode)
            return Labelled(Engine.TensorSigmoid(Predict(slice)));
        var x = slice.Rank == 4 ? slice : AddBatchDimension(slice);
        return Labelled(ProbabilitiesWithBoxes(x, WholeImageBoxes(x.Shape[0], x.Shape[2], x.Shape[3])));
    }

    /// <summary>
    /// The structure inside a bounding box, MedSAM's prompt (<c>medsam_inference</c>): the probabilities are the sigmoid of
    /// the low-resolution logits resized bilinearly to the image, and the labels the pixels whose probability exceeds 0.5.
    /// </summary>
    /// <param name="image">The image <c>[C, H, W]</c> or <c>[1, C, H, W]</c>, pixel values in 0..255.</param>
    /// <param name="box">The box <c>[4]</c>: x0, y0, x1, y1 in the image's pixels.</param>
    /// <returns>The mask and its probabilities.</returns>
    /// <exception cref="NotSupportedException">Thrown for a model loaded from ONNX, which takes no prompt.</exception>
    /// <exception cref="ArgumentException">Thrown when the box does not have four values or the image is a batch.</exception>
    public MedicalSegmentationResult<T> SegmentWithBox(Tensor<T> image, Tensor<T> box)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (box is null) throw new ArgumentNullException(nameof(box));
        if (!_useNativeMode) throw new NotSupportedException("An ONNX MedSAM takes no box prompt.");
        var x = image.Rank == 4 ? image : AddBatchDimension(image);
        if (x.Rank != 4 || x.Shape[0] != 1) throw new ArgumentException("MedSAM segments one image [C,H,W] or [1,C,H,W].", nameof(image));
        if (box.Length != 4) throw new ArgumentException("A box is four values: x0, y0, x1, y1.", nameof(box));
        return Labelled(ProbabilitiesWithBoxes(x, Engine.Reshape(box, new[] { 1, 4 })));
    }

    private MedicalSegmentationResult<T> Labelled(Tensor<T> map)
    {
        int h = map.Shape[^2], w = map.Shape[^1];
        var probabilities = Engine.Reshape(map, new[] { 1, h, w });
        var values = probabilities.Contiguous().Cast<double>().ToArray();
        var foreground = new double[h * w];
        var structures = new List<SegmentedStructure>();
        int area = 0;
        double confidence = 0;
        for (int i = 0; i < foreground.Length; i++)
        {
            if (values[i] <= 0.5) continue;
            foreground[i] = 1.0;
            area++;
            confidence += values[i];
        }
        var labels = new Tensor<double>(foreground, new[] { h, w }).Cast<T>();
        if (area > 0)
            structures.Add(new SegmentedStructure { ClassId = 1, Name = "Structure", VolumeOrArea = area, MeanConfidence = confidence / area });
        return new MedicalSegmentationResult<T> { Labels = labels, Probabilities = probabilities, Structures = structures };
    }

    /// <summary>MedSAM is a 2D model: a volume is segmented as one slice.</summary>
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume) => SegmentSlice(volume);

    /// <summary>MedSAM takes no support set: the query is segmented as a slice.</summary>
    public override MedicalSegmentationResult<T> SegmentFewShot(Tensor<T> queryImage, Tensor<T> supportImages, Tensor<T> supportMasks)
        => SegmentSlice(queryImage);
}

/// <summary>MedSAM's fine-tuning objective (bowang-lab/MedSAM <c>train_one_gpu.py</c>).</summary>
internal static class MedSAMTraining
{
    /// <summary>
    /// The box <c>[x0, y0, x1, y1]</c> of a mask's foreground with each side moved out by a random 0 to
    /// <paramref name="shift"/> pixels and clipped to the image (<c>NpyDataset.__getitem__</c>); the whole image for an
    /// empty mask.
    /// </summary>
    internal static double[] ShiftedBox(double[] mask, int h, int w, int shift, Random random)
    {
        int x0 = int.MaxValue, y0 = int.MaxValue, x1 = -1, y1 = -1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                if (mask[y * w + x] <= 0.5) continue;
                x0 = Math.Min(x0, x); y0 = Math.Min(y0, y); x1 = Math.Max(x1, x); y1 = Math.Max(y1, y);
            }
        if (x1 < 0) return new double[] { 0, 0, w, h };
        // random.randint(0, shift) is inclusive of both ends.
        return new double[]
        {
            Math.Max(0, x0 - random.Next(shift + 1)), Math.Max(0, y0 - random.Next(shift + 1)),
            Math.Min(w, x1 + random.Next(shift + 1)), Math.Min(h, y1 + random.Next(shift + 1)),
        };
    }

    /// <summary>
    /// The loss of one image <c>[1, C, H, W]</c> with its box <c>[1, 4]</c> and mask <c>[1, 1, H, W]</c>: MONAI's
    /// <c>DiceLoss(sigmoid=True, squared_pred=True)</c> (smoothing 1e-5 in numerator and denominator) plus
    /// <c>BCEWithLogitsLoss</c>, on the logits resized to the image; the prompt embeddings carry no gradient (the
    /// prompt encoder is frozen).
    /// </summary>
    internal static Tensor<T> Loss<T>(IEngine engine, SamNetwork<T> network, SamPredictor<T> predictor, Tensor<T> image, Tensor<T> box, Tensor<T> target)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int h = image.Shape[2], w = image.Shape[3];
        var (rh, rw) = predictor.ResizedSize(h, w);
        var corners = box.Contiguous().Cast<double>().ToArray();
        for (int k = 0; k < 4; k++) corners[k] *= k % 2 == 0 ? (double)rw / w : (double)rh / h;
        var scaled = new Tensor<double>(corners, new[] { 1, 4 }).Cast<T>();
        var embedding = network.EncodeImage(predictor.PrepareTraining(image));
        var (sparse, dense) = network.EncodePrompts(null, null, scaled, null);
        var (low, _) = network.DecodeMasks(embedding, engine.StopGradient(network.DensePositional()),
            engine.StopGradient(sparse), engine.StopGradient(dense), multimask: false);
        var logits = predictor.PostprocessTraining(low, h, w);
        var axes = new[] { 0, 1, 2, 3 };
        var spatial = new[] { 2, 3 };
        var p = engine.TensorSigmoid(logits);
        var smooth = ops.FromDouble(1e-5);
        var intersection = engine.ReduceSum(engine.TensorMultiply(p, target), spatial, false);
        var denominator = engine.TensorAdd(engine.ReduceSum(engine.TensorMultiply(p, p), spatial, false),
            engine.ReduceSum(engine.TensorMultiply(target, target), spatial, false));
        var dice = engine.ScalarMinusTensor(ops.One, engine.TensorDivide(
            engine.TensorAddScalar(engine.TensorMultiplyScalar(intersection, ops.FromDouble(2)), smooth), engine.TensorAddScalar(denominator, smooth)));
        var bce = engine.ReduceMean(engine.TensorSubtract(engine.Softplus(logits), engine.TensorMultiply(logits, target)), axes, false);
        return engine.TensorAdd(engine.ReduceMean(dice, new[] { 0, 1 }, false), bce);
    }
}
