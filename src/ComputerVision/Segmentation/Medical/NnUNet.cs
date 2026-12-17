using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// nnU-Net: Self-configuring framework for medical image segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Medical image segmentation across organs and modalities. CT/MRI organ segmentation.
///
/// Common use cases:
/// - Medical image segmentation across organs and modalities
/// - CT/MRI organ segmentation
/// - Pathology image analysis
/// - Any biomedical segmentation task (self-configuring)
/// </para>
/// <para>
/// <b>Architecture:</b> nnU-Net's default network, dynamic_network_architectures' <c>PlainConvUNet</c>, configured
/// the way nnU-Net's planner configures it for an isotropic patch of the architecture's input size. The encoder halves
/// the resolution while every side stays at least 4 (a 256x256 patch gives 7 stages); each stage is two 3x3
/// convolutions (with bias), each followed by affine instance normalization (eps 1e-5) and LeakyReLU(0.01), the first
/// with stride 2 after the first stage. Stage widths are <c>min(32 · 2^s, 512)</c> in 2D and <c>min(32 · 2^s, 320)</c>
/// in 3D. The decoder upsamples with 2x2 transposed convolutions, concatenates the encoder's skip, runs two more
/// convolution blocks, and has a 1x1 segmentation convolution per stage for deep supervision; prediction returns the
/// full-resolution one.
/// </para>
/// <para>
/// <see cref="NnUNetModelSize.UNet2D"/> segments images <c>[C, H, W]</c> or <c>[B, C, H, W]</c>.
/// <see cref="NnUNetModelSize.UNet3DFull"/> and <see cref="NnUNetModelSize.UNet3DCascade"/> segment volumes
/// <c>[C, D, H, W]</c> or <c>[B, C, D, H, W]</c> with the 3D network; the cascade's stages use the same network (its
/// second stage also takes the first stage's one-hot segmentation as extra input channels, which the caller
/// concatenates and counts in the architecture's channel count). Every spatial side, the depth included, must be a
/// multiple of the network's total downsampling. The 3D plan is computed for a patch whose depth equals its height
/// (non-cubic patches use the smallest side's stage count on every axis, where nnU-Net would pool the longer axes
/// more often). The default is <see cref="NnUNetModelSize.UNet3DFull"/>, the configuration nnU-Net uses for volumes.
/// </para>
/// <para>
/// Training uses nnU-Net v2's default loss unless another is given: soft Dice over the foreground classes (batch Dice,
/// smoothing 1e-5) plus cross-entropy, on every decoder output with weights <c>1 / 2^i</c> (the lowest resolution's
/// 0, normalized), each against the target downsampled the way nnU-Net does. Targets are one-hot <c>[classes, ...]</c>
/// or class labels. The default optimizer is nnU-Net's: SGD with Nesterov momentum 0.99, rate 1e-2, weight decay 3e-5,
/// gradient norm clipped at 12 and the poly schedule with power 0.9 over the run; pass an optimizer to change it.
/// Not covered: nnU-Net's data fingerprinting, preprocessing, patch sampling and sliding-window inference.
/// </para>
/// <para>
/// <b>Reference:</b> Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", Nature Methods 2021.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an nnU-Net model for self-configuring medical segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 256, inputWidth: 256, inputDepth: 1, outputSize: 14);
/// var model = new NnUNet&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new NnUNet&lt;double&gt;(architecture,
///     options: new NnUNetOptions { NumClasses = 14, DropRate = 0, ModelSize = NnUNetModelSize.UNet3DFull });
///
/// // Or load a pre-trained ONNX model for organ segmentation
/// var onnxModel = new NnUNet&lt;double&gt;(architecture, "nnunet.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", "https://doi.org/10.1038/s41592-020-01008-z", Year = 2021, Authors = "Fabian Isensee, Paul F. Jaeger, Simon A. A. Kohl, Jens Petersen, Klaus H. Maier-Hein")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 1e-2, Momentum = 0.99, UseNesterov = true, WeightDecay = 3e-5,
                MaxGradientNorm = 12, Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 0.9, MinLearningRate = 0,
                Source = "Isensee et al. 2021, nnunetv2 nnUNetTrainer: SGD with Nesterov momentum 0.99, initial rate 1e-2, weight decay 3e-5, gradient norm clipped at 12, and the poly schedule (1 - epoch / max)^0.9 over the run.")]
public partial class NnUNet<T> : Common.MedicalSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly NnUNetOptions _options;

    #region Fields
    // Only NnUNet's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from MedicalSegmentationBase -> SegmentationModelBase.
    private static readonly string[] ModalitiesSupported = ["CT", "MRI_T1", "MRI_T2", "Xray", "Ultrasound"];
    private readonly NnUNetModelSize _modelSize;
    private PlainConvUNet<T>? _network;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, SupportedModalities,
    // Supports3D, Supports2D and SupportsFewShot are all supplied identically by the base.
    internal bool UseNativeMode => _useNativeMode;
    internal NnUNetModelSize ModelSize => _modelSize;

    /// <summary>The native network (none in ONNX mode).</summary>
    internal PlainConvUNet<T> Network
        => _network ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");

    // 2 for the 2D configuration, 3 for the 3D ones.
    private int SpatialDims => _modelSize == NnUNetModelSize.UNet2D ? 2 : 3;

    /// <inheritdoc />
    /// <remarks>The 3D network reads a rank-4 input as one volume <c>[C, D, H, W]</c> and returns <c>[classes, D, H, W]</c>.</remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => _options is not null && SpatialDims == 3
            ? MedicalUNetIO<T>.VolumeOutputAxes(inputRank, _numClasses)
            : base.OutputAxesFor(inputRank);

    // The planned patch: [H, W] in 2D, and a volume whose depth equals its height in 3D.
    private int[] Patch => SpatialDims == 2 ? new[] { _height, _width } : new[] { _height, _height, _width };
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes NnUNet in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">
    /// Loss function (default: nnU-Net's Dice + cross-entropy loss, applied to every decoder output with nnU-Net's
    /// deep-supervision weights; binary cross-entropy for a single class).
    /// </param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable NnUNet model.
    /// </para>
    /// </remarks>
    public NnUNet(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        NnUNetOptions? options = null)
        // `optimizer` is passed straight through - INCLUDING null. The base resolves the default
        // AdamW lazily via CreateDefaultOptimizer(), which a base-constructor argument cannot do.
        : base(architecture, optimizer, Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options ??= new NnUNetOptions()).IgnoreIndex,
                options.ModelSize == NnUNetModelSize.UNet2D ? 2 : 3) ?? DefaultTrainingLoss(options),
            (options ??= new NnUNetOptions()).NumClasses, ModalitiesSupported)
    {
        options.Validate();
        _options = options; Options = _options;
        // nnU-Net defaults to 256x256, not the base's 512x512, so the geometry fallback stays here.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 256;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 256;
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes NnUNet in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained NnUNet from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public NnUNet(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NnUNetOptions? options = null)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession - the same twenty lines this used to repeat.
        : base(architecture, onnxModelPath, (options ??= new NnUNetOptions()).NumClasses, ModalitiesSupported)
    {
        options.Validate();
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 256;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 256;
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }
    #endregion

    #region Public Methods
    /// <summary>
    /// Runs a forward pass to produce segmentation logits.
    /// </summary>
    /// <param name="input">The input tensor [C, H, W] or [B, C, H, W].</param>
    /// <returns>Segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get a per-pixel class prediction map.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    #endregion

    #region Private Methods
    // nnU-Net's Dice + cross-entropy, which needs a foreground class; null leaves the family default (binary
    // cross-entropy) for a single class. Batch Dice is the planner's setting for 2D and for 3D full resolution.
    private static ILossFunction<T>? DefaultTrainingLoss(NnUNetOptions options)
        => options.NumClasses >= 2
            ? new NnUNetDiceCrossEntropyLoss<T>(options.ModelSize == NnUNetModelSize.UNet2D ? 2 : 3, options.NumClasses,
                ignoreIndex: options.IgnoreIndex)
            : null;

    /// <summary>
    /// With nnU-Net's loss, a training step fits every decoder output (deep supervision); any other loss trains the
    /// full-resolution logits.
    /// </summary>
    /// <remarks>Class-index targets are checked here, on the host, before the objective runs: each must name a class
    /// (<c>[0, classes)</c>), since the loss one-hots them and any other value would become an all-zero target.</remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!(_useNativeMode && LossFunction is NnUNetDiceCrossEntropyLoss<T> loss)) return null;
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        var batchedTarget = input.Rank == SpatialDims + 1
            ? Engine.Reshape(expectedOutput, new[] { 1 }.Concat(expectedOutput.Shape.ToArray()).ToArray())
            : expectedOutput;
        if (Common.SegmentationTargets.IsClassLabels(batchedTarget, SpatialDims, _numClasses))
            Common.SegmentationTargets.ValidateClassLabels(batchedTarget, _numClasses, nameof(expectedOutput), loss.IgnoreIndex);
        return new[] { new AiDotNet.Training.TrainingObjective<T>(new[] { input, expectedOutput }, data => DeepSupervisionLoss(loss, data[0], data[1])) };
    }

    // The deep-supervised loss of one (input, target) pair; an unbatched input and its target gain a batch axis.
    internal Tensor<T> DeepSupervisionLoss(NnUNetDiceCrossEntropyLoss<T> loss, Tensor<T> input, Tensor<T> target)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (input.Rank == SpatialDims + 1)
        {
            input = Engine.Reshape(input, new[] { 1 }.Concat(input.Shape.ToArray()).ToArray());
            target = Engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }

        return loss.DeepSupervised(Network.ForwardDeepSupervision(input), target);
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The objective a training step minimizes: the deep-supervised nnU-Net loss, or the configured loss.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!(_useNativeMode && LossFunction is NnUNetDiceCrossEntropyLoss<T> loss))
            return EvaluateTrainingObjective(input, target);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return DeepSupervisionLoss(loss, input, target).ToArray()[0];
    }

    /// <summary>Loads a <c>PlainConvUNet.state_dict()</c> (an nnU-Net checkpoint's <c>network_weights</c>).</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
        => MedicalUNetIO<T>.RunBatched(input, SpatialDims, Network.Forward);

    /// <summary>The native output has the input's resolution already; an ONNX export's logits are resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc />
    /// <remarks>The nnU-Net network is a graph (skips, residuals, upsampling), not a chain of its layers, so a training
    /// forward runs it as prediction does.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        // The export's input rank says whether it takes images or volumes; the batch axis is added and removed to match.
        return MedicalUNetIO<T>.RunOnnx(_onnxSession, input, SpatialDims);
    }

    // AddBatchDimension / RemoveBatchDimension are inherited from SegmentationModelBase; the copies
    // that used to live here were line-for-line identical apart from the base's extra rank guards.
    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Initializes the encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the neural network layers.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode) { ClearLayers(); return; }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("NnUNet builds the paper's network; custom layers are not supported.");
        var (features, strides, convs, decoderConvs) = PlainConvUNet<T>.Plan(SpatialDims, Patch);
        var layers = new List<LayerBase<T>>();
        _network = new PlainConvUNet<T>(SpatialDims, features, strides, convs, decoderConvs, _numClasses, layers);
        _network.Materialize(_channels);
        Layers.AddRange(layers);
        _encoderLayerEnd = _network.EncoderLayerCount;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "NnUNet" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and flips _disposed,
    // and NnUNet owns no other unmanaged resource.
    #endregion

    #region IMedicalSegmentation Implementation
    /// <summary>
    /// Segments a single 2D medical slice.
    /// </summary>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        if (SpatialDims == 3)
            throw new NotSupportedException("The 3D nnU-Net configurations segment volumes; use SegmentVolume.");
        var output = Predict(slice);
        var labels = Common.SegmentationTensorOps.ArgmaxAlongClassDim(output);
        var probs = Common.SegmentationTensorOps.SoftmaxAlongClassDim(output);
        var structures = Common.SegmentationStructureStatistics.Summarize(labels, probs);
        return new MedicalSegmentationResult<T> { Labels = labels, Probabilities = probs, Structures = structures };
    }
    /// <summary>
    /// Segments a 3D volume slice-by-slice and aggregates the per-structure statistics.
    /// </summary>
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume)
    {
        // [C, D, H, W] through the 3D network at once.
        if (SpatialDims == 3) return MedicalUNetIO<T>.VolumeResult(Predict(volume));
        if (volume.Rank <= 3)
            return SegmentSlice(volume);
        int inChannels = volume.Shape[0], depth = volume.Shape[1], h = volume.Shape[2], w = volume.Shape[3];
        // Each slice's [H, W] labels and [numClasses, H, W] probabilities are copied into their depth slot as they
        // are produced; the probability volume has one plane per output class (not per input channel).
        var assembled = depth > 0 ? new Common.SliceVolumeAssembler<T>(depth) : null;
        var structAccum = new Dictionary<int, (double area, double confSum)>();
        for (int d = 0; d < depth; d++)
        {
            var slice = Engine.Reshape(
                Engine.TensorSlice(volume, new[] { 0, d, 0, 0 }, new[] { inChannels, 1, h, w }), new[] { inChannels, h, w });
            var result = SegmentSlice(slice);
            assembled?.Add(d, result.Labels, result.Probabilities);
            foreach (var s in result.Structures)
            {
                if (structAccum.TryGetValue(s.ClassId, out var existing))
                    structAccum[s.ClassId] = (existing.area + s.VolumeOrArea, existing.confSum + s.MeanConfidence * s.VolumeOrArea);
                else
                    structAccum[s.ClassId] = (s.VolumeOrArea, s.MeanConfidence * s.VolumeOrArea);
            }
        }
        var structures = new List<SegmentedStructure>();
        foreach (var kvp in structAccum)
            structures.Add(new SegmentedStructure { ClassId = kvp.Key, Name = $"Class_{kvp.Key}", VolumeOrArea = kvp.Value.area, MeanConfidence = kvp.Value.confSum / kvp.Value.area });
        if (assembled is null)
            return new MedicalSegmentationResult<T> { Labels = new Tensor<T>([0, h, w]), Probabilities = new Tensor<T>([_numClasses, 0, h, w]), Structures = structures };
        return new MedicalSegmentationResult<T> { Labels = assembled.Labels, Probabilities = assembled.Probabilities, Structures = structures };
    }
    /// <inheritdoc/>
    public override MedicalSegmentationResult<T> SegmentFewShot(
        Tensor<T> queryImage, Tensor<T> supportImages, Tensor<T> supportMasks)
        => SegmentSlice(queryImage);
    #endregion
}
