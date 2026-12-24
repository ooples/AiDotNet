using System.IO;
// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds to ours when this import shadows them from a nearer
// scope. Without it the attribute silently resolves to the wrong type and ADNSHAPE003 reports this
// contract as having no input layout - which is exactly what happened before this line was added.
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Abstract base class for all segmentation models, providing common dual-mode (native + ONNX)
/// infrastructure, batch handling, forward/backward passes, and serialization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This is the foundation for all segmentation models in the library.
/// It handles the plumbing that every segmentation model needs:
/// - Loading pre-trained ONNX models for fast inference
/// - Native mode for training from scratch or fine-tuning
/// - Converting images between batched and unbatched formats
/// - Saving and loading model weights
///
/// You don't use this class directly — instead, create a concrete model like SegFormer, Mask2Former,
/// or SAM that extends this base class.
/// </para>
/// </remarks>
// MEASURED, not assumed. Every axis below was falsified by building each model under four profiles
// that differ in exactly one variable and comparing what Predict returned (ModelFamilyLawTests):
//
//   classes 7 -> 13   moved axis 1 only          => Fixed(_numClasses)
//   extent 64 -> 128  moved axes 2,3: 2 -> 4     => Scaled(1/32), a /32-stride encoder
//   batch 1 -> 2      moved axis 0 only          => Same(Batch)
//
// 10 models probed, 0 skipped, unanimous. The geometries STRADDLE the stride deliberately: a first
// attempt at 8 and 16 reported every spatial axis as a constant 1, because /32 floors both to 1 - so
// it could not tell Fixed(1) from Scaled(1/32), and declaring Fixed(1) would have been wrong for all
// 69 models inheriting this. Probing below the stride cannot falsify a spatial constant.
//
// RANK 4 ONLY. Forward also accepts rank-3 [C,H,W] by promoting it, but no rank-3 output was measured,
// so OutputAxesFor declines that rank rather than guessing - see its remarks.
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input,
    Note = "A batched image. Forward rejects every rank but 3 and 4.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Classes, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output,
    Note = "Per-class logits at the input resolution (Predict resamples the decoder's grid bilinearly); the class axis IS the channel axis of the output.")]
public abstract partial class SegmentationModelBase<T> : NeuralNetworkBase<T>, ISegmentationModel<T>, IShapeContract
{
    /// <summary>
    /// The output axes for a segmentation model, shared by every model in the family.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Declared ONCE here rather than on each of the 69 derived models, which is the whole point of a
    /// family contract: [TensorLayout] is inherited and this method is virtual, so a model whose law
    /// genuinely differs overrides it and every other model needs no shape code at all.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> segmentation labels every pixel, so the output has one value per class per
    /// position. The class count comes from the model's configuration, and the map has the input's height
    /// and width: the decoder's coarser grid is resampled bilinearly to the image size.
    /// </para>
    /// <para>
    /// Returns null for any rank but 4, and null when the class count is unresolved - declining is the
    /// honest answer where nothing was measured, and a contract that cannot fire is better than one
    /// that fires wrongly.
    /// </para>
    /// </remarks>
    public virtual IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => SpatialStrideContract(inputRank, 1);

    /// <summary>
    /// The family contract at a given encoder stride: [Batch, Classes, H/stride, W/stride].
    /// </summary>
    /// <param name="inputRank">Rank of the incoming shape; only rank 4 is declared.</param>
    /// <param name="stride">Total downsampling factor of this model's encoder.</param>
    /// <remarks>
    /// <para>
    /// The STRIDE is the only thing that varies across the family, so it is the only thing an override
    /// has to supply. Measured across all 69 models: 59 are /32 (the default here), SAM/SAMHQ/EoMT/
    /// EfficientTAM are /16, ViTCoMer is /4, and four models do not downsample at all (stride 1).
    /// Batch and the class axis are unanimous, so they live here once rather than in ten overrides.
    /// </para>
    /// <para>
    /// Every one of those numbers came from the conformance sweep comparing the declaration against a
    /// real Predict, not from reading encoders. The first attempt declared /32 for the whole family and
    /// the sweep rejected it for exactly these ten models.
    /// </para>
    /// </remarks>
    protected IReadOnlyList<OutputAxisContract>? SpatialStrideContract(int inputRank, int stride)
    {
        if (inputRank != 4 || _numClasses <= 0 || stride <= 0) return null;

        AxisRelation Spatial(TensorAxis axis)
            => stride == 1 ? AxisRelation.Same(axis) : AxisRelation.Scaled(axis, 1, stride);

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Classes, AxisRelation.Fixed(_numClasses)),
            new OutputAxisContract(TensorAxis.Height, Spatial(TensorAxis.Height)),
            new OutputAxisContract(TensorAxis.Width, Spatial(TensorAxis.Width)),
        };
    }

    #region Fields

    /// <summary>
    /// Input image height in pixels.
    /// </summary>
    protected int _height;

    /// <summary>
    /// Input image width in pixels.
    /// </summary>
    protected int _width;

    /// <summary>
    /// Number of input channels (typically 3 for RGB).
    /// </summary>
    protected int _channels;

    /// <summary>
    /// Number of segmentation output classes.
    /// </summary>
    protected int _numClasses;

    /// <summary>
    /// Whether the model is running in native (trainable) mode or ONNX (inference-only) mode.
    /// </summary>
    protected bool _useNativeMode;

    /// <summary>
    /// Path to the ONNX model file (null in native mode).
    /// </summary>
    protected string? _onnxModelPath;

    /// <summary>
    /// ONNX runtime inference session (null in native mode).
    /// </summary>
    protected InferenceSession? _onnxSession;

    /// <summary>
    /// Gradient-based optimizer for training (null in ONNX mode until <see cref="Optimizer"/> resolves it).
    /// </summary>
    /// <remarks>
    /// <para>
    /// NOT readonly, and that is what makes this base adoptable at all. It was <c>protected readonly</c>,
    /// assignable only from a base-constructor parameter - and the default every segmentation model
    /// actually wants is <c>new AdamWOptimizer&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;(this)</c>, which
    /// a derived type CANNOT pass to a base constructor because <c>this</c> is not available in a
    /// constructor initializer (CS0027), and CANNOT assign afterwards because the field was readonly
    /// (CS0191). So a model wanting the standard default had no way to express it through this base and
    /// had to keep its own field and derive from NeuralNetworkBase instead. All 70 concrete segmentation
    /// models did exactly that, which is why this base and its 8 family bases had zero users.
    /// </para>
    /// </remarks>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <summary>
    /// Whether this instance has been disposed.
    /// </summary>
    protected bool _disposed;

    /// <summary>
    /// Index separating encoder layers from decoder layers in the Layers list.
    /// </summary>
    protected int _encoderLayerEnd;

    #endregion

    #region ISegmentationModel Implementation

    /// <summary>
    /// The optimizer used for training, created on first use if the constructor was given none.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Resolving LAZILY is the point: it runs after construction completes, so <c>this</c> is a fully
    /// built model and the default optimizer can bind to it. That is the one thing a constructor
    /// parameter cannot do, and its absence is what made this base unusable.
    /// </para>
    /// <para>
    /// Null in ONNX mode, where training is not supported and asking for an optimizer is a caller error
    /// rather than something to satisfy with a default.
    /// </para>
    /// </remarks>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? Optimizer
        => _useNativeMode ? _optimizer ??= CreateDefaultOptimizer() : null;

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => Optimizer;

    /// <summary>
    /// Creates the optimizer used when the constructor was given none. Override to change the default.
    /// </summary>
    /// <remarks>
    /// Consults the paper recipe first, so a segmentation model that declares one trains the way
    /// its paper says without any per-model plumbing. Deliberately done in the base rather than in
    /// each derived model: those models do not construct an optimizer at all, so there is nowhere
    /// else the recipe could be reached from, and doing it here honours every declaration in this
    /// family by construction instead of one edit at a time. Falls back to the previous AdamW
    /// default, so an undeclared model is unaffected.
    /// </remarks>
    protected virtual IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        // Only let the recipe BUILD when it states a learning rate. Many papers name an
        // optimizer and its decay without a rate, and building from such a recipe silently
        // replaces this model's own DefaultLearningRate -- which derived models override, often
        // from caller-supplied options -- with the generic optimizer default. VisionMamba diverged
        // exactly that way: loss 5.0 to 91.9, because its configured rate was discarded.
        var recipe = PaperOptimizerFactory.Find(this);
        if (recipe is not null && !double.IsNaN(recipe.LearningRate))
        {
            var built = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this);
            if (built is not null) return WithDefaultGradientClip(built);
        }

        // Otherwise keep this model's own optimizer and let the declaration check it, so the
        // paper is still recorded and any disagreement is still reported.
        return PaperOptimizerFactory.VerifyHandBuilt(
            this, WithDefaultGradientClip(CreateAdamWOptimizer(DefaultLearningRate, DefaultWeightDecay)));
    }

    /// <summary>
    /// The global gradient-norm bound the default optimizer clips at, or NaN to keep the optimizer's own setting. A
    /// model that clips the network at its options' <c>MaxGradNorm</c> returns that value here, so the optimizer clips
    /// at the same norm and one value governs the step (0 turns both off).
    /// </summary>
    private protected virtual double DefaultGradientClipNorm => double.NaN;

    /// <summary>Sets <paramref name="optimizer"/>'s clip to <see cref="DefaultGradientClipNorm"/> unless that is NaN.</summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> WithDefaultGradientClip(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        double norm = DefaultGradientClipNorm;
        if (double.IsNaN(norm)
            || optimizer.GetOptions() is not GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> options)
            return optimizer;
        options.EnableGradientClipping = norm > 0.0;
        options.GradientClippingMethod = GradientClippingMethod.ByNorm;
        if (norm > 0.0) options.MaxGradientNorm = norm;
        return optimizer;
    }

    /// <summary>
    /// Gets the base learning rate for the model's default AdamW training recipe.
    /// Derived paper implementations override this instead of reimplementing optimizer plumbing.
    /// </summary>
    protected virtual double DefaultLearningRate => 1e-3;

    /// <summary>
    /// Gets the decoupled weight decay for the model's default AdamW training recipe.
    /// </summary>
    protected virtual double DefaultWeightDecay => 0.01;

    /// <summary>
    /// The trainable parameters a parameter-grouped solver is built over, after the lazy layers have taken their shapes.
    /// </summary>
    /// <remarks>
    /// A solver that assigns per-parameter rate and decay groups (detectron2's backbone multiplier, no decay on norms)
    /// reads the parameter list once. A lazily shaped layer creates its weights on its first forward, so a solver built
    /// before then would not hold them: resolving the shapes first gives it every parameter the model trains.
    /// </remarks>
    private protected IReadOnlyList<Tensor<T>> CollectShapedTrainableParameters()
    {
        ProbeLazyLayerShapes();
        return CollectTrainableParameters();
    }

    /// <summary>
    /// Creates a fixed-hyperparameter AdamW optimizer for a paper-defined training recipe.
    /// </summary>
    /// <remarks>
    /// AiDotNet's optimizer options support adaptive betas, adaptive learning rates, AMSGrad,
    /// and gradient clipping. Those are intentionally disabled here unless a concrete model
    /// explicitly opts into them: silently adding an optimization variant would no longer match
    /// an AdamW recipe that specifies only its learning rate, betas, epsilon, and weight decay.
    /// </remarks>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateAdamWOptimizer(
        double learningRate,
        double weightDecay,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double epsilon = 1e-8)
    {
        ValidateFiniteNonNegative(learningRate, nameof(learningRate));
        ValidateFiniteNonNegative(weightDecay, nameof(weightDecay));
        ValidateAdamBeta(beta1, nameof(beta1));
        ValidateAdamBeta(beta2, nameof(beta2));
        ValidateFiniteNonNegative(epsilon, nameof(epsilon));

        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = learningRate,
                WeightDecay = weightDecay,
                Beta1 = beta1,
                Beta2 = beta2,
                Epsilon = epsilon,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = false
            });
    }

    private static void ValidateFiniteNonNegative(double value, string parameterName)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
            throw new ArgumentOutOfRangeException(parameterName, value, "Value must be finite and non-negative.");
    }

    private static void ValidateAdamBeta(double value, string parameterName)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0 || value >= 1.0)
            throw new ArgumentOutOfRangeException(parameterName, value, "Adam beta must be finite and in [0, 1).");
    }

    /// <summary>
    /// Routes the shared tape trainer through the optimizer supplied to this segmentation
    /// model (or through <see cref="CreateDefaultOptimizer"/>), rather than silently creating
    /// NeuralNetworkBase's unrelated generic Adam optimizer.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is not supported in ONNX inference mode.");

        return Optimizer ?? base.GetOrCreateBaseOptimizer();
    }

    /// <inheritdoc/>
    public int NumClasses => _numClasses;

    /// <inheritdoc/>
    public int InputHeight => _height;

    /// <inheritdoc/>
    public int InputWidth => _width;

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        IsOnnxMode ? OnnxTrainingUnavailableReason : base.TrainingUnavailableReason;

    /// <inheritdoc/>
    public bool IsOnnxMode => !_useNativeMode;

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>Chooses a non-degenerate default objective for the declared mask shape.</summary>
    private static ILossFunction<T> CreateDefaultSegmentationLoss(int numClasses)
        => numClasses == 1
            ? new BinaryCrossEntropyWithLogitsLoss<T>()
            : new CrossEntropyWithLogitsLoss<T>();

    /// <summary>
    /// Initializes the base in native (trainable) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer for training.</param>
    /// <param name="lossFunction">Loss function for training.</param>
    /// <param name="numClasses">Number of segmentation classes.</param>
    protected SegmentationModelBase(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        int numClasses)
        : base(architecture, lossFunction ?? CreateDefaultSegmentationLoss(numClasses))
    {
        if (numClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(numClasses), "numClasses must be > 0.");
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 512;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 512;
        _channels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numClasses = numClasses;
        _useNativeMode = true;
        _onnxModelPath = null;
        _optimizer = optimizer;
    }

    /// <summary>
    /// Initializes the base in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="numClasses">Number of segmentation classes the model predicts.</param>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    protected SegmentationModelBase(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        int numClasses)
        : base(architecture, CreateDefaultSegmentationLoss(numClasses))
    {
        if (numClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(numClasses), "numClasses must be > 0.");
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 512;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 512;
        _channels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numClasses = numClasses;
        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        _optimizer = null;

        try
        {
            _onnxSession = new InferenceSession(onnxModelPath);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load ONNX model: {ex.Message}", ex);
        }
    }

    #endregion

    #region Segmentation Methods

    /// <inheritdoc/>
    public virtual Tensor<T> Segment(Tensor<T> image)
    {
        return Predict(image);
    }

    /// <summary>
    /// Predicts per-pixel class logits at the input's spatial resolution.
    /// </summary>
    /// <remarks>
    /// Decoders predict on a coarser grid (a /32, /16, /8 or /4 feature map); semantic segmentation reference
    /// implementations (SegFormer, UPerNet, PIDNet) upsample those logits to the image size with
    /// <c>F.interpolate(mode="bilinear", align_corners=False)</c> before the per-pixel loss and the argmax. That
    /// resampling is done here, once for the family, so <see cref="Segment"/>, <c>GetClassMap</c> and a training
    /// step against <see cref="Predict"/> all see a <c>[classes, H, W]</c> map for an <c>H x W</c> image. It is
    /// tape-tracked, so the gradient flows back to the coarse logits. Outputs already at the input size are
    /// returned unchanged.
    /// </remarks>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        var output = base.Predict(input);
        return ResampleToInputResolution(input, output);
    }

    /// <summary>
    /// Whether <see cref="Predict"/> resamples a <c>[B, classes, h, w]</c> output to the input's <c>H x W</c>.
    /// False for models whose output is not an image-aligned map (per-point logits of point-cloud models).
    /// </summary>
    private protected virtual bool ResamplesToInputResolution => true;

    /// <inheritdoc/>
    /// <remarks>Training resamples the logits to the input resolution as <see cref="Predict"/> does, so the per-pixel loss
    /// compares them with a target at the image size, as the reference implementations upsample logits to the labels'
    /// size before their loss.</remarks>
    private protected override bool AdaptsTrainingOutput => ResamplesToInputResolution;

    /// <inheritdoc/>
    private protected override Tensor<T> AdaptTrainingOutput(Tensor<T> input, Tensor<T> output)
        => ResampleToInputResolution(input, output);

    private Tensor<T> ResampleToInputResolution(Tensor<T> input, Tensor<T> output)
    {
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (!ResamplesToInputResolution || input is null) return output;
        int rank = input.Rank;
        if ((rank != 3 && rank != 4) || output.Rank != rank) return output;

        int height = input.Shape[rank - 2], width = input.Shape[rank - 1];
        int outHeight = output.Shape[rank - 2], outWidth = output.Shape[rank - 1];
        if ((outHeight == height && outWidth == width) || outHeight <= 0 || outWidth <= 0) return output;

        var batched = rank == 4 ? output : Engine.Reshape(output, new[] { 1, output.Shape[0], outHeight, outWidth });
        var resized = SpatialResampling.Resize(Engine, batched, height, width);
        return rank == 4 ? resized : Engine.Reshape(resized, new[] { output.Shape[0], height, width });
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Training batches a single <c>[C, H, W]</c> image the way <see cref="Forward"/> batches one for prediction, and
    /// its <c>[classes, H, W]</c> target with it. The target is batched only together with a single image: a rank-3
    /// target beside a batched image is already <c>[N, H, W]</c>.
    /// </remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var (preparedInput, preparedTarget) = base.PrepareTrainingPair(input, target, draw);
        if (preparedInput.Rank != 3) return (preparedInput, preparedTarget);
        return (AddBatchDimension(preparedInput),
            preparedTarget is not null && preparedTarget.Rank == 3 ? AddBatchDimension(preparedTarget) : preparedTarget);
    }

    /// <summary>
    /// Runs a forward pass, dispatching to ONNX or native mode.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_useNativeMode)
        {
            return PredictOnnx(input);
        }

        return Forward(input);
    }

    #endregion

    #region Graph Queries

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// A native model builds its own graph (an encoder, prompt and mask heads, auxiliary branches) and registers its
    /// layers in <see cref="NeuralNetworkBase{T}.Layers"/> in serialization order, so the last registered layer is often
    /// an auxiliary head (an IoU head, a feature convolution) rather than the output. The output shape is therefore the
    /// family's measured output contract (<see cref="OutputAxesFor"/>) at the configured input size, per sample.
    /// </para>
    /// <para>
    /// A model built from supplied layers, a model in ONNX mode, or a model whose contract cannot be resolved at its
    /// configured size keeps the inherited answer.
    /// </para>
    /// </remarks>
    public override int[] GetOutputShape()
    {
        if (_useNativeMode && Layers.Count > 0 && !SupportsSequentialActivationFold && Architecture.Layers is not { Count: > 0 }
            && ContractOutputShape() is { } shape)
            return shape;
        return base.GetOutputShape();
    }

    /// <summary>The per-sample output shape the output contract gives for one image of the configured size, or null when
    /// the contract does not resolve.</summary>
    private int[]? ContractOutputShape()
    {
        if (_height <= 0 || _width <= 0 || _channels <= 0) return null;
        var axes = OutputAxesFor(4);
        if (axes is null || axes.Count < 2 || axes[0].Axis != TensorAxis.Batch) return null;
        var input = new Dictionary<TensorAxis, int>
        {
            [TensorAxis.Batch] = 1,
            [TensorAxis.Channels] = _channels,
            [TensorAxis.Height] = _height,
            [TensorAxis.Width] = _width,
        };
        var shape = new int[axes.Count - 1];
        for (int i = 1; i < axes.Count; i++)
        {
            if (!axes[i].Relation.TryResolve(input, out int size) || size <= 0) return null;
            shape[i - 1] = size;
        }
        return shape;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The layer list of a segmentation model is not a chain that reproduces its forward pass (feeding one layer's
    /// output into the next registered layer would push encoder features into prompt or holder layers), so the
    /// activations are the ones <see cref="NeuralNetworkBase{T}.GetNamedLayerActivations"/> records from the model's own
    /// forward, keyed by position in <see cref="NeuralNetworkBase{T}.Layers"/>: each top-level layer's first call, under
    /// its <c>Layer_{i}_{Type}</c> key. A layer the forward never calls has no entry.
    /// </remarks>
    public override Dictionary<int, Tensor<T>> GetLayerActivations(Tensor<T> input)
    {
        if (SupportsSequentialActivationFold) return base.GetLayerActivations(input);
        var activations = new Dictionary<int, Tensor<T>>();
        if (Layers.Count == 0) return activations;
        var named = GetNamedLayerActivations(input);
        for (int i = 0; i < Layers.Count; i++)
        {
            if (named.TryGetValue($"Layer_{i}_{Layers[i].GetType().Name}", out var activation))
                activations[i] = activation;
        }
        return activations;
    }

    #endregion

    #region Forward / Backward

    /// <summary>
    /// Executes the full forward pass through encoder and decoder layers.
    /// </summary>
    protected virtual Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Rank != 3 && input.Rank != 4)
            throw new ArgumentException("Input must be rank 3 [C,H,W] or rank 4 [N,C,H,W].", nameof(input));
        bool hasBatch = input.Rank == 4;
        if (!hasBatch)
        {
            input = AddBatchDimension(input);
        }

        var features = input;
        for (int i = 0; i < _encoderLayerEnd; i++)
        {
            features = Layers[i].Forward(features);
        }

        for (int i = _encoderLayerEnd; i < Layers.Count; i++)
        {
            features = Layers[i].Forward(features);
        }

        if (!hasBatch)
        {
            features = RemoveBatchDimension(features);
        }

        return features;
    }

    /// <summary>
    /// Runs ONNX inference.
    /// </summary>
    protected virtual Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        bool hasBatch = input.Rank == 4;
        if (!hasBatch)
        {
            input = AddBatchDimension(input);
        }

        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        var inputMeta = _onnxSession.InputMetadata;
        string inputName = inputMeta.Keys.FirstOrDefault() ?? "pixel_values";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);

        if (!hasBatch)
        {
            result = RemoveBatchDimension(result);
        }

        return result;
    }

    #endregion

    #region Tensor Helpers

    /// <summary>
    /// Adds a batch dimension to a [C, H, W] tensor, producing [1, C, H, W].
    /// </summary>
    protected Tensor<T> AddBatchDimension(Tensor<T> tensor)
    {
        if (tensor.Rank != 3)
            throw new ArgumentException("Expected rank-3 tensor [C,H,W].", nameof(tensor));
        int c = tensor.Shape[0];
        int h = tensor.Shape[1];
        int w = tensor.Shape[2];

        // Engine.Reshape rather than a copy through Data: it records on the gradient tape and accepts a strided view.
        return Engine.Reshape(tensor, [1, c, h, w]);
    }

    /// <summary>
    /// Removes the batch dimension from a [1, ...] tensor.
    /// </summary>
    protected Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        if (tensor.Rank < 1 || tensor.Shape[0] != 1)
            throw new ArgumentException("Expected batch dimension of 1 to remove.", nameof(tensor));
        int[] newShape = new int[tensor.Shape.Length - 1];
        for (int i = 0; i < newShape.Length; i++)
        {
            newShape[i] = tensor.Shape[i + 1];
        }

        // Engine.Reshape rather than a copy through Data: it records on the gradient tape and accepts a strided view
        // (a permuted or resampled output).
        return Engine.Reshape(tensor, newShape);
    }

    #endregion

    #region Parameter Updates

    /// <inheritdoc />
    /// <remarks>The whole parameter vector, as <see cref="NeuralNetworkBase{T}.GetParameters"/> lays it out: the layers and
    /// every registered non-layer component (an encoder or head held outside <c>Layers</c>), so no part of a model is
    /// silently left at its old values.</remarks>
    public override void UpdateParameters(Vector<T> parameters) => SetParameters(parameters);
    #endregion

    #region Serialization Helpers

    /// <summary>
    /// Writes common segmentation fields to a binary stream.
    /// </summary>
    protected void SerializeSegmentationBaseData(BinaryWriter writer)
    {
        writer.Write(_height);
        writer.Write(_width);
        writer.Write(_channels);
        writer.Write(_numClasses);
        writer.Write(_useNativeMode);
        writer.Write(_onnxModelPath ?? string.Empty);
        writer.Write(_encoderLayerEnd);
    }

    /// <summary>
    /// Reads common segmentation fields from a binary stream.
    /// </summary>
    protected void DeserializeSegmentationBaseData(BinaryReader reader)
    {
        _height = reader.ReadInt32();
        _width = reader.ReadInt32();
        _channels = reader.ReadInt32();
        _numClasses = reader.ReadInt32();
        _useNativeMode = reader.ReadBoolean();
        var onnxPath = reader.ReadString();
        _onnxModelPath = string.IsNullOrEmpty(onnxPath) ? null : onnxPath;
        _encoderLayerEnd = reader.ReadInt32();
    }

    #endregion

    #region Inference

    /// <summary>
    /// Runs <paramref name="forward"/> as prediction does, for an entry point that calls the network directly instead of
    /// through <c>Predict</c>: in evaluation mode (dropout off, BatchNorm on its running statistics) and without gradient
    /// recording. The previous mode is restored afterwards.
    /// </summary>
    private protected TResult RunInEvaluationMode<TResult>(Func<TResult> forward)
    {
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            using var inference = InferenceMode.Enter();
            return forward();
        }
        finally
        {
            if (wasTraining) SetTrainingMode(true);
        }
    }

    /// <summary>Whether the architecture's layers replace the backbone (true) or the whole network (false).</summary>
    /// <exception cref="ArgumentException"><paramref name="role"/> is not a defined value.</exception>
    private protected static bool SuppliesBackbone(AiDotNet.Enums.CustomLayerRole role) => role switch
    {
        AiDotNet.Enums.CustomLayerRole.Backbone => true,
        AiDotNet.Enums.CustomLayerRole.WholeNetwork => false,
        _ => throw new ArgumentException($"CustomLayerRole {(int)role} is not defined.", nameof(role)),
    };

    /// <summary>
    /// The architecture's layers, already the first of <see cref="NeuralNetworkBase{T}.Layers"/>, as the backbone of a
    /// network whose own layers follow them.
    /// </summary>
    /// <exception cref="ArgumentException">The layers' output cannot feed a decoder.</exception>
    private protected IMultiScaleBackbone<T> SuppliedBackbone()
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var inference = InferenceMode.Enter();
        return new SuppliedLayersBackbone<T>(Layers, Architecture.Layers?.Count ?? 0, new Tensor<T>(new[] { 1, _channels, _height, _width }));
    }

    #endregion

    #region Dispose

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                _onnxSession?.Dispose();
                _onnxSession = null;
            }
            _disposed = true;
        }
        base.Dispose(disposing);
    }

    #endregion
}
