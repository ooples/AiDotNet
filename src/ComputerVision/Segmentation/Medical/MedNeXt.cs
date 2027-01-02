using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// MedNeXt: Transformer-driven scaling of ConvNets for medical segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Medical image segmentation with efficient ConvNet design. CT and MRI organ segmentation.
///
/// Common use cases:
/// - Medical image segmentation with efficient ConvNet design
/// - CT and MRI organ segmentation
/// - 3D medical volume analysis
/// - Resource-efficient medical AI deployment
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - ConvNeXt-inspired blocks adapted for medical imaging
/// - Large kernel sizes (up to 7x7x7) for capturing global context
/// - UpKern: compound scaling strategy for depth, width, and kernel size
/// - Achieves transformer-level performance with pure convolutions
/// </para>
/// <para>
/// <b>Reference:</b> Roy et al., "MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation", MICCAI 2023.
/// </para>
/// <para>
/// <b>Architecture:</b> MedNeXt v1 as nnunet_mednext builds it (<c>create_mednext_v1</c>): a 1x1 stem to 32 channels;
/// four encoder stages of MedNeXt blocks (depthwise k-convolution, group norm with one group per channel, 1x1
/// expansion by the stage's ratio, exact GELU, 1x1 projection, residual), each followed by a down block (stride-2
/// depthwise convolution with a strided 1x1 residual) that doubles the channels; a bottleneck; four up blocks
/// (stride-2 depthwise transposed convolution with a 1x1 transposed residual) whose output is added to the encoder
/// stage's; and a 1x1 output head, plus deep-supervision heads on the bottleneck and decoder stages 1-3. The sizes
/// are the paper's: S (ratio 2, 2 blocks per stage), B (ratios 2,3,4,4,4,4,4,3,2), M (B's ratios, 3,4,4,4,4,4,4,4,3
/// blocks) and L (ratios and blocks 3,4,8,8,8,8,8,4,3), with k = 3 by default.
/// </para>
/// <para>
/// <see cref="MedNeXtOptions.SpatialDimensions"/> selects 3D volumes <c>[C, D, H, W]</c> (the default, the paper's
/// experiments) or 2D images <c>[C, H, W]</c>. Sides must be multiples of 16. The default optimizer is the MedNeXt
/// repository's: AdamW with rate 1e-3, eps 1e-4, weight decay 3e-5, gradient norm clipped at 12 and the poly schedule
/// with power 0.9; pass an optimizer to change it. The default loss is the one MedNeXt's nnU-Net trainer builds: soft Dice
/// over the foreground classes (batch Dice, smoothing 1e-5) plus cross-entropy on every deep-supervision output, with
/// weights <c>1 / 2^i</c> (the bottleneck's 0, normalized), against targets downsampled as nnU-Net does; targets are
/// one-hot or class labels. Not covered: nnU-Net's preprocessing, patch sampling and sliding-window inference.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MedNeXt model for CT/MRI organ segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 256, inputWidth: 256, inputDepth: 1, outputSize: 14);
/// var model = new MedNeXt&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new MedNeXt&lt;double&gt;(architecture,
///     options: new MedNeXtOptions { NumClasses = 14, DropRate = 0, ModelSize = MedNeXtModelSize.Small });
///
/// // Or load a pre-trained ONNX model for medical image analysis
/// var onnxModel = new MedNeXt&lt;double&gt;(architecture, "mednext.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation", "https://arxiv.org/abs/2303.09975", Year = 2023, Authors = "Roy et al.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, WeightDecay = 3e-5, Epsilon = 1e-4, MaxGradientNorm = 12,
                Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 0.9, MinLearningRate = 0,
                Source = "Roy et al. 2023, MIC-DKFZ/MedNeXt nnUNetTrainerV2_Optim_and_LR: AdamW with rate 1e-3, eps 1e-4 and nnU-Net's weight decay 3e-5, gradient norm clipped at 12, and nnUNetTrainerV2's poly schedule (1 - epoch / max)^0.9.")]
public partial class MedNeXt<T> : Common.MedicalSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly MedNeXtOptions _options;

    #region Fields
    // Only MedNeXt's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from MedicalSegmentationBase -> SegmentationModelBase, as do SupportedModalities,
    // Supports2D and Supports3D.
    private readonly MedNeXtModelSize _modelSize;
    private MedNeXtNetwork<T>? _network;

    /// <summary>
    /// The imaging modalities MedNeXt was trained on, passed to the base constructor.
    /// </summary>
    private static readonly string[] MedNeXtModalities = ["CT", "MRI_T1", "MRI_T2"];
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth and IsOnnxMode are inherited from
    // SegmentationModelBase and say exactly the same thing.
    internal bool UseNativeMode => _useNativeMode;
    internal MedNeXtModelSize ModelSize => _modelSize;

    /// <summary>The native network (none in ONNX mode).</summary>
    internal MedNeXtNetwork<T> Network
        => _network ?? throw new InvalidOperationException("The native network is not initialized (ONNX mode has none).");

    // Fixed at construction: the native graph and its loss are built for it. In ONNX mode the export's input rank
    // decides it.
    private readonly int _configuredSpatialDims;

    private int SpatialDims => MedicalUNetIO<T>.SpatialDims(_useNativeMode ? null : _onnxSession, _configuredSpatialDims);

    /// <inheritdoc />
    /// <remarks>Only a 2D network (or a 2D ONNX export) segments single slices; a 3D one segments volumes.</remarks>
    public override bool Supports2D => SpatialDims == 2;

    /// <inheritdoc />
    /// <remarks>The 3D network reads a rank-4 input as one volume <c>[C, D, H, W]</c> and returns <c>[classes, D, H, W]</c>.</remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => _options is not null && SpatialDims == 3
            ? MedicalUNetIO<T>.VolumeOutputAxes(inputRank, _numClasses)
            : base.OutputAxesFor(inputRank);
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes MedNeXt in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: the MedNeXt repository's AdamW recipe).</param>
    /// <param name="lossFunction">
    /// Loss function (default: nnU-Net's Dice + cross-entropy on every decoder output, deep supervision; binary
    /// cross-entropy for a single class). With <see cref="AiDotNet.Models.Options.SegmentationModelOptions.IgnoreIndex"/>
    /// set, a loss passed here sees the prediction and the target masked at the ignored pixels.
    /// </param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable MedNeXt model.
    /// </para>
    /// </remarks>
    public MedNeXt(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MedNeXtOptions? options = null)
        // The base resolves height/width/channels/numClasses/native-mode from the architecture and stores the
        // modality list. `optimizer` is passed straight through INCLUDING null; the base's lazy
        // CreateDefaultOptimizer() builds the paper's recipe, which a base-constructor argument cannot do because
        // `this` is unavailable there.
        : base(architecture, optimizer,
            Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options ??= new MedNeXtOptions()).IgnoreIndex, options.SpatialDimensions)
                ?? NnUNetTraining<T>.DefaultLoss(options.SpatialDimensions, options.NumClasses, options.IgnoreIndex),
            (options ??= new MedNeXtOptions()).NumClasses, MedNeXtModalities)
    {
        options.Validate();
        _configuredSpatialDims = options.SpatialDimensions;
        _options = options; Options = _options;
        ApplyMedNeXtInputFallback(architecture);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    /// <summary>
    /// Re-applies MedNeXt's 128x128 fallback for architectures that carry no input geometry.
    /// </summary>
    /// <remarks>
    /// <para>
    /// SegmentationModelBase falls back to 512x512 when the architecture supplies no input height
    /// or width. MedNeXt's documented fallback is 128x128 (the volumetric patch size used for
    /// medical training), so it is restored here for that unset case only - when the architecture
    /// does specify dimensions, the base's value already matches and nothing changes.
    /// </para>
    /// </remarks>
    private void ApplyMedNeXtInputFallback(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.InputHeight <= 0) _height = 128;
        if (architecture.InputWidth <= 0) _width = 128;
    }

    /// <summary>
    /// Initializes MedNeXt in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained MedNeXt from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public MedNeXt(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MedNeXtOptions? options = null)
        // The base's ONNX constructor already validates the path, sets ONNX mode, resolves the input
        // geometry, stores the modality list and opens the InferenceSession - the same lines this
        // used to repeat.
        : base(architecture, onnxModelPath, ValidatedClasses(options ??= new MedNeXtOptions()), MedNeXtModalities)
    {
        _configuredSpatialDims = options.SpatialDimensions;
        _options = options; Options = _options;
        ApplyMedNeXtInputFallback(architecture);
        _modelSize = _options.ModelSize;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClasses(MedNeXtOptions options)
    {
        options.Validate();
        return options.NumClasses;
    }
    #endregion

    #region Public Methods
    // PredictCore is inherited from SegmentationModelBase and dispatches to Forward / PredictOnnx
    // exactly as the deleted override did.

    #endregion

    #region Private Methods
    /// <summary>Loads a <c>MedNeXt.state_dict()</c> (nnunet_mednext names).</summary>
    /// <summary>
    /// With nnU-Net's loss, a training step fits every decoder output (deep supervision); any other loss trains the
    /// full-resolution logits.
    /// </summary>
    /// <remarks>Class-index targets are checked on the host before the objective runs: each must name a class
    /// (<c>[0, classes)</c>) or be the ignored label, since the loss one-hots them.</remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
        => _useNativeMode && LossFunction is NnUNetDiceCrossEntropyLoss<T> loss
            ? NnUNetTraining<T>.Objectives(loss, input, expectedOutput, x => Network.ForwardDeepSupervision(x))
            : null;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The objective a training step minimizes: the deep-supervised nnU-Net loss, or the configured loss.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!(_useNativeMode && LossFunction is NnUNetDiceCrossEntropyLoss<T> loss))
            return EvaluateTrainingObjective(input, target);
        return NnUNetTraining<T>.Evaluate(loss, input, target, x => Network.ForwardDeepSupervision(x));
    }

    internal void LoadTorchWeights(TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
        => MedicalUNetIO<T>.RunBatched(input, SpatialDims, Network.Forward);

    /// <summary>The native output has the input's resolution already; an ONNX export's logits are resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc />
    /// <remarks>The MedNeXt network is a graph (skips, residuals, upsampling), not a chain of its layers, so a training
    /// forward runs it as prediction does.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        // The export's input rank says whether it takes images or volumes; the batch axis is added and removed to match.
        return MedicalUNetIO<T>.RunOnnx(_onnxSession, input, SpatialDims);
    }

    // AddBatchDimension and RemoveBatchDimension are inherited from SegmentationModelBase.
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
            throw new NotSupportedException("MedNeXt builds the paper's network; custom layers are not supported.");
        var (expansion, blocks) = MedNeXtNetwork<T>.Configuration(_modelSize);
        var layers = new List<LayerBase<T>>();
        _network = new MedNeXtNetwork<T>(SpatialDims, _channels, _numClasses, 32, expansion, blocks, _options.KernelSize, layers);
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "MedNeXt" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited from SegmentationModelBase, which already disposes the ONNX session.
    // MedNeXt owns no further unmanaged resources.
    #endregion

    #region IMedicalSegmentation Implementation
    // NumClasses, InputHeight, InputWidth, IsOnnxMode and Segment come from SegmentationModelBase.
    // SupportedModalities is supplied to the base constructor via MedNeXtModalities, and
    // Supports3D (true), Supports2D (true) and SupportsFewShot (false) are MedicalSegmentationBase's
    // defaults already - re-declaring them here would only create two sources of one fact.

    /// <inheritdoc/>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        if (SpatialDims == 3)
            throw new NotSupportedException("The 3D MedNeXt segments volumes; use SegmentVolume.");
        var output = Predict(slice);
        var labels = Common.SegmentationTensorOps.ArgmaxAlongClassDim(output);
        var probs = Common.SegmentationTensorOps.SoftmaxAlongClassDim(output);
        int h = labels.Shape[0], w = labels.Shape[1];
        int numC = probs.Shape[0];
        var structures = new List<SegmentedStructure>();
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            for (int c = 0; c < numC; c++)
            {
                var classMask = Engine.TensorEquals(labels, NumOps.FromDouble(c));
                int area = Engine.TensorCountNonzero(classMask);
                if (area > 0)
                {
                    var probSlice = Engine.Reshape(Engine.TensorSlice(probs, new[] { c, 0, 0 }, new[] { 1, h, w }), new[] { h, w });
                    var maskedProbs = Engine.TensorWhere(classMask, probSlice, Engine.TensorZerosLike(probSlice));
                    double confSum = NumOps.ToDouble(Engine.TensorSum(maskedProbs));
                    structures.Add(new SegmentedStructure { ClassId = c, Name = $"Class_{c}", VolumeOrArea = area, MeanConfidence = confSum / area });
                }
            }
        }
        return new MedicalSegmentationResult<T> { Labels = labels, Probabilities = probs, Structures = structures };
    }
    /// <inheritdoc/>
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume)
    {
        if (volume is null) throw new ArgumentNullException(nameof(volume));
        // One [C, D, H, W] volume through the 3D network at once; a batch of volumes goes through Predict.
        if (SpatialDims == 3)
        {
            if (volume.Rank != 4)
                throw new ArgumentException($"SegmentVolume takes one volume [C, D, H, W], got rank {volume.Rank}.", nameof(volume));
            return MedicalUNetIO<T>.VolumeResult(Predict(volume));
        }
        if (volume.Rank <= 3)
            return SegmentSlice(volume);
        int numC = volume.Shape[0], depth = volume.Shape[1], h = volume.Shape[2], w = volume.Shape[3];
        var volLabels = new Tensor<T>([depth, h, w]);
        var volProbs = new Tensor<T>([numC, depth, h, w]);
        var structAccum = new Dictionary<int, (double area, double confSum)>();
        for (int d = 0; d < depth; d++)
        {
            var slice = Engine.Reshape(Engine.TensorSlice(volume, new[] { 0, d, 0, 0 }, new[] { numC, 1, h, w }), new[] { numC, h, w });
            var result = SegmentSlice(slice);
            // The slice's [H, W] labels and first numC probability planes are copied into depth d in place:
            // TensorSetSlice returns a full copy of the volume, which made the loop quadratic in the depth.
            int plane = h * w;
            Engine.TensorSlice(result.Labels, new[] { 0, 0 }, new[] { h, w }).AsSpan()
                .CopyTo(volLabels.AsWritableSpan().Slice(d * plane, plane));
            var probabilityPlanes = Engine.TensorSlice(result.Probabilities, new[] { 0, 0, 0 }, new[] { numC, h, w }).AsSpan();
            var volumeProbabilities = volProbs.AsWritableSpan();
            for (int c = 0; c < numC; c++)
            {
                probabilityPlanes.Slice(c * plane, plane).CopyTo(volumeProbabilities.Slice(((c * depth) + d) * plane, plane));
            }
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
        return new MedicalSegmentationResult<T> { Labels = volLabels, Probabilities = volProbs, Structures = structures };
    }
    /// <summary>
    /// Segments a query image, ignoring the support set.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Overrides the base rather than inheriting it deliberately. MedicalSegmentationBase's
    /// SegmentFewShot throws NotSupportedException whenever SupportsFewShot is false, which it is
    /// for MedNeXt; this model instead falls back to plain slice segmentation, and that behaviour
    /// is preserved exactly as it was before re-parenting.
    /// </para>
    /// </remarks>
    public override MedicalSegmentationResult<T> SegmentFewShot(Tensor<T> queryImage, Tensor<T> supportImages, Tensor<T> supportMasks)
        => SegmentSlice(queryImage);
    #endregion
}
