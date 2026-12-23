using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Swin UNETR: Swin Transformer encoder for 3D medical segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> 3D medical volume segmentation. Brain tumor segmentation from MRI.
///
/// Common use cases:
/// - 3D medical volume segmentation
/// - Brain tumor segmentation from MRI
/// - CT organ segmentation
/// - Self-supervised pre-trained medical segmentation
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Swin Transformer encoder with shifted window attention
/// - U-Net style decoder with skip connections from encoder stages
/// - Designed for 3D volumetric medical data
/// - Self-supervised pre-training on large medical datasets
/// </para>
/// <para>
/// <b>Reference:</b> Hatamizadeh et al., "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images", BrainLes 2022.
/// </para>
/// <para>
/// <b>Architecture:</b> MONAI's <c>SwinUNETR</c> (1.5.1, the implementation the authors trained; see
/// <see cref="SwinUNETRNetwork{T}"/>): a 2x stride convolutional patch embedding, four shifted-window Swin Transformer
/// stages (2 blocks each, 3/6/12/24 heads, windows of 7 with relative position bias, patch merging), and a UNETR decoder of
/// residual instance-norm convolution blocks joined to the five normalized hidden states and to the input. It runs on
/// volumes by default (<see cref="SwinUNETROptions.SpatialDimensions"/> 3) or on images; sides that are not multiples
/// of 32 are zero-padded at their end and the logits cropped back.
/// </para>
/// <para>
/// <b>Training defaults:</b> MONAI's <c>DiceCELoss</c> as research-contributions' BTCV script configures it (softmax,
/// squared denominators, smooth_nr 0, smooth_dr 1e-6) when there are at least two classes, and AdamW at 8e-4 with weight
/// decay 1e-5 and a warmup-cosine schedule. A loss or optimizer passed to the constructor replaces them.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // A Swin UNETR for one-channel CT volumes [1, D, H, W] (96^3 crops in the paper) and 14 classes.
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 96, inputWidth: 96, inputDepth: 1, outputSize: 14);
/// var model = new SwinUNETR&lt;double&gt;(architecture);
/// // Every tunable is set through the options object; these are the defaults:
/// var custom = new SwinUNETR&lt;double&gt;(architecture,
///     options: new SwinUNETROptions { NumClasses = 14, DropRate = 0.0, ModelSize = SwinUNETRModelSize.Base, SpatialDimensions = 3 });
///
/// // Or load a pre-trained ONNX model for brain MRI segmentation
/// var onnxModel = new SwinUNETR&lt;double&gt;(architecture, "swinunetr.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images", "https://arxiv.org/abs/2201.01266", Year = 2022, Authors = "Ali Hatamizadeh, Vishwesh Nath, Yucheng Tang, Dong Yang, Holger R. Roth, Daguang Xu")]
[PaperOptimizer(OptimizerKind.AdamW, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Tang et al. 2022: 800 epochs with a linear warmup and a cosine annealing scheduler. The paper states neither the peak rate nor the warmup length here, so neither is declared.")]
public partial class SwinUNETR<T> : Common.MedicalSegmentationBase<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// The logits have the input's resolution. In 3D a rank-4 input is one volume <c>[C, D, H, W]</c> and gives
    /// <c>[classes, D, H, W]</c>.
    /// </remarks>
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => _options is not null && SpatialDims == 3
            ? MedicalUNetIO<T>.VolumeOutputAxes(inputRank, _numClasses)
            : SpatialStrideContract(inputRank, 1);

    private readonly SwinUNETROptions _options;

    #region Fields
    // Only SwinUNETR's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from MedicalSegmentationBase -> SegmentationModelBase.
    private static readonly string[] ModalitiesSupported = ["MRI_T1", "MRI_T2", "MRI_FLAIR", "CT"];
    private readonly SwinUNETRModelSize _modelSize;
    private SwinUNETRNetwork<T>? _network;
    #endregion

    #region Properties
    /// <summary>Whether <see cref="SegmentSlice"/> is available: only a 2D model takes slices (a 2D model still
    /// segments volumes, slice by slice).</summary>
    public override bool Supports2D => _options is not null && SpatialDims == 2;

    // SupportsTraining, NumClasses, InputHeight, InputWidth, IsOnnxMode, Segment, SupportedModalities,
    // Supports3D, Supports2D and SupportsFewShot are all supplied identically by the base.
    internal bool UseNativeMode => _useNativeMode;
    internal SwinUNETRModelSize ModelSize => _modelSize;

    /// <summary>The native network.</summary>
    internal SwinUNETRNetwork<T> Network => _network ?? throw new InvalidOperationException("SwinUNETR has no native network in ONNX mode.");

    // The options' spatial dimensions, or in ONNX mode the export's own (its declared input rank minus two).
    private int SpatialDims => _spatialDims;
    private readonly int _spatialDims;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes SwinUNETR in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Gradient-based optimizer (default: AdamW).</param>
    /// <param name="lossFunction">Loss function (default: MONAI's DiceCELoss as the BTCV script configures it, for two or
    /// more classes).</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a trainable SwinUNETR model.
    /// </para>
    /// </remarks>
    public SwinUNETR(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SwinUNETROptions? options = null)
        // `optimizer` is passed straight through - INCLUDING null. The base resolves the default
        // lazily via CreateDefaultOptimizer(), overridden below to keep the paper's AdamW recipe.
        : base(architecture, optimizer, Common.IgnoreIndexMaskedLoss<T>.Apply(lossFunction, (options = Snapshot(options)).IgnoreIndex, options.SpatialDimensions)
                ?? DefaultTrainingLoss(options),
            (options = Snapshot(options)).NumClasses, ModalitiesSupported)
    {
        // GetOptions() returns a copy: the model runs on the validated snapshot, which callers cannot edit.
        _options = options; Options = new SwinUNETROptions(_options);
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        // Swin UNETR defaults to 96x96 crops, not the base's 512x512, so the fallback stays here.
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 96;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 96;
        _modelSize = _options.ModelSize;
        _spatialDims = _options.SpatialDimensions;
        InitializeLayers();
    }

    // A validated copy of the caller's options: the model keeps the settings it was built with (its spatial
    // dimensions above all), whatever later edits do to the caller's object.
    private static SwinUNETROptions Snapshot(SwinUNETROptions? options)
    {
        var copy = new SwinUNETROptions(options ?? new SwinUNETROptions());
        copy.Validate();
        return copy;
    }

    // DiceCELoss needs a softmax over at least two classes; a single class keeps the family default.
    private static ILossFunction<T>? DefaultTrainingLoss(SwinUNETROptions options)
        => options.NumClasses >= 2 ? new SwinUNETRDiceCrossEntropyLoss<T>(options.SpatialDimensions, options.NumClasses, options.IgnoreIndex) : null;

    /// <summary>
    /// Per Hatamizadeh 2022 §4.2 ("Training Setup"): AdamW with peak learning rate 8e-4, cosine
    /// decay, and weight decay 1e-5. A short linear warmup is the standard transformer/PyTorch
    /// recipe for stabilizing randomly initialized dense heads on tiny batches while preserving
    /// the paper's optimizer, peak LR, and decay shape.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.0008,
                LearningRateScheduler =
                    new AiDotNet.LearningRateSchedulers.LinearWarmupScheduler(
                        baseLearningRate: 0.0008,
                        warmupSteps: 100,
                        totalSteps: 5000,
                        warmupInitLr: 0.00008,
                        decayMode: AiDotNet.LearningRateSchedulers.LinearWarmupScheduler.DecayMode.Cosine,
                        endLr: 0.0),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
                WeightDecay = 1e-5,
                // The official training steps AdamW without clipping
                // (https://github.com/Project-MONAI/research-contributions/blob/main/SwinUNETR/BTCV/main.py#L214;
                // BTCV/trainer.py has no clip), so the clip follows SwinUNETROptions.MaxGradNorm, 0 (off) by default.
                EnableGradientClipping = _options.MaxGradNorm > 0,
                MaxGradientNorm = Math.Max(0.0, _options.MaxGradNorm),
            });

    /// <summary>
    /// Initializes SwinUNETR in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained SwinUNETR from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public SwinUNETR(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SwinUNETROptions? options = null)
        // The base validates the path, sets ONNX mode and opens the InferenceSession.
        // The options are checked before the base opens the session, so invalid options never leave one open.
        : base(architecture, onnxModelPath, (options = Snapshot(options)).NumClasses, ModalitiesSupported)
    {
        // GetOptions() returns a copy: the model runs on the validated snapshot, which callers cannot edit.
        _options = options; Options = new SwinUNETROptions(_options);
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 96;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 96;
        _modelSize = _options.ModelSize;
        // Capability checks and slice or volume dispatch follow the export: a [B, C, H, W] export is 2D and a
        // [B, C, D, H, W] export 3D, whatever the options say; the options apply when the export declares no rank.
        _spatialDims = MedicalUNetIO<T>.SpatialDims(_onnxSession, _options.SpatialDimensions);
        InitializeLayers();
    }
    #endregion

    #region Public Methods
    /// <summary>
    /// Runs a forward pass to produce segmentation logits.
    /// </summary>
    /// <param name="input">An image <c>[C, H, W]</c> / <c>[B, C, H, W]</c> or, in 3D, a volume <c>[C, D, H, W]</c> /
    /// <c>[B, C, D, H, W]</c>.</param>
    /// <returns>Segmentation logits tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass an image to get a per-pixel class prediction map.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? Forward(input) : PredictOnnx(input);

    /// <inheritdoc/>
    /// <remarks>
    /// 2D <c>[C, H, W]</c> / <c>[B, C, H, W]</c> and 3D <c>[C, D, H, W]</c> / <c>[B, C, D, H, W]</c> inputs; a single
    /// sample is batched and its target normalized with it.
    /// </remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        bool inputWasUnbatched = input.Shape.Length == SpatialDims + 1;
        if (inputWasUnbatched) input = AddLeadingBatchDimension(input);
        else if (input.Shape.Length != SpatialDims + 2)
            throw new ArgumentException(
                $"This {SpatialDims}D SwinUNETR takes rank {SpatialDims + 1} or {SpatialDims + 2} (batched) inputs. Got rank {input.Shape.Length}.", nameof(input));
        return (input, target is null ? null : NormalizeTrainingTarget(target, input));
    }
    #endregion

    #region Private Methods
    // MONAI feature_size per model size (Tang et al. 2022's Swin UNETR-T/S/B).
    private static int FeatureSize(SwinUNETRModelSize size) => size switch
    {
        SwinUNETRModelSize.Tiny => 12,
        SwinUNETRModelSize.Small => 24,
        _ => 48,
    };

    internal SwinUNETRConfiguration BuildConfiguration() => new()
    {
        SpatialDims = SpatialDims,
        InputChannels = Math.Max(1, _channels),
        Classes = _numClasses,
        FeatureSize = FeatureSize(_modelSize),
        DropRate = _options.DropRate,
    };

    /// <summary>Loads a MONAI <c>SwinUNETR.state_dict()</c>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
        => MedicalUNetIO<T>.RunBatched(input, SpatialDims, PaddedForward);

    // Pads every spatial side at its end to a multiple of 32 (MONAI's network requires it) and crops the logits back.
    private Tensor<T> PaddedForward(Tensor<T> input)
    {
        var shape = input._shape;
        var x = input;
        for (int a = 2; a < shape.Length; a++)
        {
            int side = x.Shape[a], target = (side + SwinUNETRConfiguration.Divisor - 1) / SwinUNETRConfiguration.Divisor * SwinUNETRConfiguration.Divisor;
            if (target == side) continue;
            var zeros = x.Shape.ToArray();
            zeros[a] = target - side;
            x = Engine.TensorConcatenate(new[] { x, new Tensor<T>(zeros) }, a);
        }
        var output = Network.Forward(x);
        if (ReferenceEquals(x, input)) return output;
        var length = output.Shape.ToArray();
        for (int a = 2; a < shape.Length; a++) length[a] = shape[a];
        return Engine.TensorSlice(output, new int[shape.Length], length);
    }

    /// <summary>The native logits already have the input's resolution; an ONNX export's are resampled as before.</summary>
    private protected override bool ResamplesToInputResolution => !_useNativeMode;

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    /// <remarks>Every layer is sized when the network is built.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    /// <remarks>The network is not a chain of its layers, so the activations are those a forward pass records.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        // The export's input rank says whether it takes images or volumes; the batch axis is added and removed to match.
        return MedicalUNetIO<T>.RunOnnx(_onnxSession, input, SpatialDims);
    }

    // RemoveBatchDimension comes from SegmentationModelBase (identical, plus a Shape[0] == 1 guard).
    // AddBatchDimension does NOT: the base's promotes rank-3 [C,H,W] only, while SwinUNETR promotes
    // rank-2/3/4 tensors (2D masks, 3D volumes), so the rank-agnostic version keeps its own name.
    private static Tensor<T> AddLeadingBatchDimension(Tensor<T> tensor)
    { var s = new int[tensor.Shape.Length + 1]; s[0] = 1; for (int i = 0; i < tensor.Shape.Length; i++) s[i + 1] = tensor.Shape[i]; var result = new Tensor<T>(s); tensor.Data.Span.CopyTo(result.Data.Span); return result; }

    private Tensor<T> NormalizeTrainingTarget(Tensor<T> target, Tensor<T> input)
    {
        // Matched against the prepared (batched) input [B, C, spatial...]: class-index masks [B, spatial...] or
        // [B, 1, spatial...], or per-class masks [B, classes, spatial...]; with a batch of one, the same forms without
        // the batch axis gain it. Class indices must name a class.
        int batch = input.Shape[0];
        var spatial = input.Shape.ToArray().Skip(2).ToArray();
        var shape = target.Shape.ToArray();
        bool Batched(int extra) => shape.Length == SpatialDims + 1 + extra && shape[0] == batch
            && shape.Skip(1 + extra).SequenceEqual(spatial) && (extra == 0 || shape[1] == 1 || shape[1] == _numClasses);
        bool Unbatched(int extra) => batch == 1 && shape.Length == SpatialDims + extra
            && shape.Skip(extra).SequenceEqual(spatial) && (extra == 0 || shape[0] == 1 || shape[0] == _numClasses);
        if (!Batched(0) && !Batched(1))
        {
            if (!Unbatched(0) && !Unbatched(1))
                throw new ArgumentException(
                    $"The target [{string.Join(", ", shape)}] is neither class indices nor per-class masks for the input [{string.Join(", ", input.Shape.ToArray())}].",
                    nameof(target));
            target = AddLeadingBatchDimension(target);
        }
        // With one class the mask [B, spatial...] is that class's foreground, not class indices.
        if (_numClasses > 1 && Common.SegmentationTargets.IsClassLabels(target, SpatialDims, _numClasses))
            Common.SegmentationTargets.ValidateClassLabels(target, _numClasses, nameof(target),
                _options.IgnoreIndex);
        return target;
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
            throw new NotSupportedException("SwinUNETR builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new SwinUNETRNetwork<T>(Engine, layers, BuildConfiguration());
        _network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = _network.EncoderLayerCount;
    }

    /// <summary>
    /// Use the AdamW optimizer the constructor stored in <c>_optimizer</c>
    /// for the base class's tape-training path. The default
    /// <see cref="GetOrCreateBaseOptimizer"/> returns plain Adam with
    /// lr=0.001, which is too conservative for the per-pixel CE-with-logits
    /// memorization task — the network only achieves ≈0.25% loss decrease
    /// over the 100-step probe, well under the 1% threshold. The
    /// constructor-supplied AdamW (default lr=0.001 but with decoupled weight
    /// decay) is the paper-recommended optimizer (Hatamizadeh 2022); routing
    /// it through the base path so TrainWithTape actually steps it.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        return Optimizer ?? base.GetOrCreateBaseOptimizer();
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
        AdditionalInfo = new Dictionary<string, object> { { "ModelName", "SwinUNETR" }, { "InputHeight", _height }, { "InputWidth", _width }, { "NumClasses", _numClasses }, { "ModelSize", _modelSize.ToString() }, { "SpatialDimensions", SpatialDims }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count } },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose is inherited: SegmentationModelBase already disposes _onnxSession and flips _disposed,
    // and SwinUNETR owns no other unmanaged resource.
    #endregion

    #region IMedicalSegmentation Implementation
    /// <summary>Segments a single 2D medical slice (2D models).</summary>
    public override MedicalSegmentationResult<T> SegmentSlice(Tensor<T> slice)
    {
        if (SpatialDims == 3)
            throw new NotSupportedException("The 3D Swin UNETR segments volumes; use SegmentVolume.");
        var output = Predict(slice);
        var labels = Common.SegmentationTensorOps.ArgmaxAlongClassDim(output);
        var probs = Common.SegmentationTensorOps.SoftmaxAlongClassDim(output);
        var structures = Common.SegmentationStructureStatistics.Summarize(labels, probs);
        return new MedicalSegmentationResult<T> { Labels = labels, Probabilities = probs, Structures = structures };
    }
    /// <summary>Segments a 3D volume <c>[C, D, H, W]</c>: in one pass in 3D, slice by slice in 2D.</summary>
    /// <exception cref="ArgumentException">The volume is not <c>[C, D, H, W]</c> (a batch of one <c>[1, C, D, H, W]</c>
    /// is accepted in 3D and its batch axis removed).</exception>
    public override MedicalSegmentationResult<T> SegmentVolume(Tensor<T> volume)
    {
        if (volume is null) throw new ArgumentNullException(nameof(volume));
        if (SpatialDims == 3)
        {
            if (volume.Rank == 5 && volume.Shape[0] == 1)
                volume = Engine.Reshape(volume, volume.Shape.ToArray().Skip(1).ToArray());
            if (volume.Rank != 4)
                throw new ArgumentException($"SegmentVolume takes one volume [C, D, H, W]; got rank {volume.Rank}.", nameof(volume));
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
