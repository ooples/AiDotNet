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
/// U-Mamba: Hybrid CNN-Mamba architecture for medical segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Medical image segmentation with long-range dependencies. CT and MRI organ segmentation.
///
/// Common use cases:
/// - Medical image segmentation with long-range dependencies
/// - CT and MRI organ segmentation
/// - 3D medical volume segmentation
/// - Efficient medical AI with linear complexity
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Hybrid CNN + Mamba (State Space Model) blocks in U-Net
/// - Linear complexity for processing long-range dependencies
/// - Captures both local CNN features and global SSM context
/// - U-Net architecture with Mamba blocks replacing transformer layers
/// </para>
/// <para>
/// <b>Reference:</b> Ma et al., "U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation", arXiv 2024.
/// </para>
/// <para>
/// <b>Architecture:</b> the official U-Mamba networks (bowang-lab/U-Mamba, <c>UMambaBot</c> and <c>UMambaEnc</c>) with
/// the nnU-Net plan for the architecture's input size: a residual encoder (a residual stem, then per stage a strided
/// residual block with a 1x1 projection and further residual blocks, one per stage in the deeper half), conv biases,
/// instance norm (eps 1e-5), LeakyReLU(0.01), widths <c>min(32 · 2^s, 512)</c> (320 in 3D); a decoder that upsamples
/// (nearest, then a 1x1 convolution), concatenates the encoder skip (at every stage in 3D; in 2D not at full
/// resolution, as the reference's 2D networks do) and runs residual blocks, with a segmentation convolution per
/// stage (deep supervision). U-Mamba_Bot runs one Mamba
/// layer (layer norm, then <c>mamba_ssm.Mamba</c> with state 16, convolution 4, expansion 2) over the bottleneck's
/// positions; U-Mamba_Enc runs one after every other encoder stage, with the channels as tokens where a stage has no
/// more positions than channels.
/// </para>
/// <para>
/// The default optimizer is the nnU-Net recipe U-Mamba trains with: SGD with Nesterov momentum 0.99, rate 1e-2, weight
/// decay 3e-5, gradient norm clipped at 12 and the poly schedule with power 0.9; pass an optimizer to change it.
/// The default loss is nnU-Net v2's, which U-Mamba's trainers keep: soft Dice over the foreground classes (batch Dice,
/// smoothing 1e-5) plus cross-entropy on every decoder output, with weights <c>1 / 2^i</c> (the lowest resolution's 0,
/// normalized), against targets downsampled as nnU-Net does; targets are one-hot or class labels. Not covered:
/// nnU-Net's preprocessing, patch sampling and sliding-window inference. The Mamba block has input and output projection biases the
/// reference does not have; loaded weights set them to zero.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a U-Mamba model for medical image segmentation with long-range dependencies
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 256, inputWidth: 256, inputDepth: 1, outputSize: 14);
/// var model = new UMamba&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new UMamba&lt;double&gt;(architecture,
///     options: new UMambaOptions { NumClasses = 14, DropRate = 0 });
///
/// // Or load a pre-trained ONNX model for CT/MRI organ segmentation
/// var onnxModel = new UMamba&lt;double&gt;(architecture, "umamba.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation", "https://arxiv.org/abs/2401.04722", Year = 2024, Authors = "Ma et al.")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 1e-2, Momentum = 0.99, UseNesterov = true, WeightDecay = 3e-5,
                MaxGradientNorm = 12, Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 0.9, MinLearningRate = 0,
                Source = "Ma et al. 2024: U-Mamba trains with nnU-Net v2's nnUNetTrainer recipe: SGD with Nesterov momentum 0.99, initial rate 1e-2, weight decay 3e-5, gradient norm clipped at 12, and the poly schedule (1 - epoch / max)^0.9.")]
public partial class UMamba<T> : Common.MedicalSegmentationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly UMambaOptions _options;

    #region Fields
    // Only UMamba's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from MedicalSegmentationBase -> SegmentationModelBase.
    private static readonly string[] ModalitiesSupported = ["CT", "MRI_T1", "MRI_T2"];
    private UMambaNetwork<T>? _network;
    #endregion

    #region Properties
    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, SupportedModalities,
    // Supports3D, Supports2D and SupportsFewShot are all supplied identically by the base.
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The native network (none in ONNX mode).</summary>
    internal UMambaNetwork<T> Network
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

    // The plan's patch: height and width, with depth equal to height in 3D.
    private int[] Patch => SpatialDims == 2 ? new[] { _height, _width } : new[] { _height, _height, _width };
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes UMamba in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: nnU-Net's SGD recipe).</param>
    /// <param name="lossFunction">
    /// Loss function (default: nnU-Net's Dice + cross-entropy on every decoder output, deep supervision; binary
    /// cross-entropy for a single class). With <see cref="AiDotNet.Models.Options.SegmentationModelOptions.IgnoreIndex"/>
    /// set, a loss passed here sees the prediction and the target masked at the ignored pixels.
    /// </param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable UMamba model.
    /// </para>
    /// </remarks>
    public UMamba(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        UMambaOptions? options = null)
        // `optimizer` is passed straight through - INCLUDING null. The base resolves the paper's
        // optimizer lazily via CreateDefaultOptimizer(), which a base-constructor argument cannot do.
        : base(architecture, optimizer,
            Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options ??= new UMambaOptions()).IgnoreIndex, options.SpatialDimensions)
                ?? NnUNetTraining<T>.DefaultLoss(options.SpatialDimensions, options.NumClasses, options.IgnoreIndex),
            (options ??= new UMambaOptions()).NumClasses, ModalitiesSupported)
    {
        options.Validate();
        _configuredSpatialDims = options.SpatialDimensions;
        _options = options; Options = _options;
        // U-Mamba defaults to 256x256, not the base's 512x512, so the geometry fallback stays here.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 256;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 256;
        InitializeLayers();
    }

    /// <summary>
    /// Initializes UMamba in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained UMamba from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public UMamba(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        UMambaOptions? options = null)
        // The base validates the path, sets ONNX mode, resolves the input geometry and opens the
        // InferenceSession - the same twenty lines this used to repeat.
        : base(architecture, onnxModelPath, ValidatedClasses(options ??= new UMambaOptions()), ModalitiesSupported)
    {
        _configuredSpatialDims = options.SpatialDimensions;
        _options = options; Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 256;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 256;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before the ONNX session opens.
    private static int ValidatedClasses(UMambaOptions options)
    {
        options.Validate();
        return options.NumClasses;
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
    /// <summary>Loads a <c>UMambaBot</c> / <c>UMambaEnc</c> state dict (bowang-lab/U-Mamba names).</summary>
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
    /// <remarks>The U-Mamba network is a graph (skips, residuals, upsampling), not a chain of its layers, so a training
    /// forward runs it as prediction does.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        // The export's input rank says whether it takes images or volumes; the batch axis is added and removed to match.
        return MedicalUNetIO<T>.RunOnnx(_onnxSession, input, SpatialDims);
    }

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
            throw new NotSupportedException("UMamba builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new UMambaNetwork<T>(SpatialDims, _channels, _numClasses, Patch, _options.Variant == UMambaVariant.Enc, layers);
        _network.Materialize(_channels, Patch);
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "UMamba" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and flips _disposed,
    // and UMamba owns no other unmanaged resource.
    #endregion

    #region IMedicalSegmentation Implementation
    /// <summary>Segments a single 2D medical slice.</summary>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        if (SpatialDims == 3)
            throw new NotSupportedException("The 3D U-Mamba segments volumes; use SegmentVolume.");
        var output = Predict(slice);
        var labels = Common.SegmentationTensorOps.ArgmaxAlongClassDim(output);
        var probs = Common.SegmentationTensorOps.SoftmaxAlongClassDim(output);
        var structures = Common.SegmentationStructureStatistics.Summarize(labels, probs);
        return new MedicalSegmentationResult<T> { Labels = labels, Probabilities = probs, Structures = structures };
    }
    /// <summary>Segments a 3D volume slice-by-slice and aggregates the per-structure statistics.</summary>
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
