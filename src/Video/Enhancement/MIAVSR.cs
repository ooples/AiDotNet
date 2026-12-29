using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// MIA-VSR: masked inter and intra-frame attention for efficient video super-resolution.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MIA-VSR (Zhou et al., CVPR 2024) is a recurrent video super-resolution transformer:
/// - Bidirectional second-order propagation (BasicVSR++'s grid): four branches, backward, forward,
///   backward, forward, each refining every frame from the two frames it already enhanced
/// - Inter-and-intra-frame attention: queries from the current frame attend, inside 8x8 windows,
///   to keys and values from the current frame and the two previous enhanced frames, aligned by
///   SPyNet patch alignment (PSRT)
/// - Adaptive masked processing: each block predicts which positions changed since the previous
///   frame and reuses last frame's result for the rest, trained with a Gumbel-softmax mask and a
///   sparsity loss, and run sparsely at inference
/// - Pixel-shuffle reconstruction plus a bilinear residual
/// </para>
/// <para>
/// <b>For Beginners:</b> MIA-VSR makes video super-resolution faster by being selective.
/// Instead of comparing every pixel with every other pixel in neighboring frames (which is
/// very slow), it uses "masks" to focus only on the most important parts. It has two types:
/// inter-frame masks find the best matching regions across time, and intra-frame masks
/// enhance spatial details within each frame.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 64, inputWidth: 64, inputDepth: 3);
/// var model = new MIAVSR&lt;float&gt;(arch, "miavsr.onnx");
/// var hrFrames = model.Upscale(lrFrames);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "MIA-VSR: Masked Inter and Intra-Frame Attention for Video
/// Super-Resolution" (Zhou et al., CVPR 2024)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Video Super-Resolution Transformer with Masked Inter&Intra-Frame Attention",
    "https://arxiv.org/abs/2401.06312",
    Year = 2024,
    Authors = "Xingyu Zhou, Leheng Zhang, Xiaorui Zhao, Keze Wang, Leida Li, Shuhang Gu")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 2e-4, ReferenceBatchSize = 24, Beta1 = 0.9, Beta2 = 0.99,
                Schedule = LearningRateSchedulerType.CosineAnnealing, TrainingSteps = 600000, MinLearningRate = 1e-7,
                Phase = TrainingPhase.PreTraining,
                Source = "Zhou et al. 2024, Sec. 4.1: Adam at a batch size of 24, following the "
                        + "settings of BasicVSR++ for 600K iterations with an initial learning rate of "
                        + "2e-4.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4,
                Phase = TrainingPhase.FineTuning,
                Source = "Zhou et al. 2024, Sec. 4.1: a further 300K iterations on REDS from the "
                        + "well-trained model, at an initial learning rate of 1e-4.")]
public partial class MIAVSR<T> : VideoSuperResolutionBase<T>, AiDotNet.Inference.IResolvesInferenceBranches
{
    #region Fields

    // The release trains with BasicSR's CharbonnierLoss and sets no eps in its yml, so basicsr/losses/basic_loss.py's
    // default applies: sqrt(d^2 + 1e-12), and ours is squared, hence 1e-6. The paper's text (Sec. 3.3) gives 1e-3;
    // the code's value is used because the released weights and results come from it.
    private const double CharbonnierEpsilon = 1e-6;

    private readonly MIAVSROptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    // The paper network, bound to the native layer graph (the default layers or the caller's, matched to the
    // layout by position); null only in ONNX mode.
    private MiaVsrNetwork<T>? _network;

    // The caller's optional pretrained flow estimator. Without one, the default layers build a fresh SPyNet
    // that trains from the first step; a supplied one stays frozen, and is fine-tuned only when
    // FineTuneFlowEstimator is set and FlowFreezeSteps have passed. Either way it is the graph's last layer.
    // ExternalState: the parameter graph must not count, optimize or restore it through this field as well,
    // since the network's graph already publishes the same layer through Layers.
    [AiDotNet.Attributes.ExternalState]
    private readonly SpyNetLayer<T>? _flowEstimator;

    // Gumbel noise for the training-time masks, seeded from the options when a seed is given.
    private readonly Random _random;

    // λ·L_mask from the latest training forward, consumed once by the objective.
    private Tensor<T>? _pendingMaskLoss;

    #endregion

    #region Constructors

    /// <summary>Creates a MIA-VSR model in ONNX inference mode.</summary>
    public MIAVSR(NeuralNetworkArchitecture<T> architecture, string modelPath, MIAVSROptions? options = null)
        : base(architecture, new CharbonnierLoss<T>(CharbonnierEpsilon))
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new MIAVSROptions();
        Options = _options;
        _random = (_options.Seed ?? UsedSeed) is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        _useNativeMode = false;
        ScaleFactor = _options.ScaleFactor;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a MIA-VSR model in native training mode.</summary>
    /// <param name="architecture">The network architecture; InputDepth is the frame channel count.</param>
    /// <param name="options">The model options; the defaults are the paper's.</param>
    /// <param name="optimizer">The training optimizer; the paper's Adam when null.</param>
    /// <param name="flowEstimator">A pretrained SPyNet for PSRT patch alignment. It stays frozen unless
    /// <see cref="MIAVSROptions.FineTuneFlowEstimator"/> is set. Without one, MIA-VSR builds a fresh SPyNet and
    /// trains it from the first step with the photometric flow loss.</param>
    public MIAVSR(NeuralNetworkArchitecture<T> architecture, MIAVSROptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        SpyNetLayer<T>? flowEstimator = null)
        : base(architecture, new CharbonnierLoss<T>(CharbonnierEpsilon))
    {
        _options = options ?? new MIAVSROptions();
        Options = _options;
        _random = (_options.Seed ?? UsedSeed) is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        _useNativeMode = true;
        _flowEstimator = flowEstimator;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
            ?? throw new InvalidOperationException("MIA-VSR requires its Adam training recipe.");
        // Every training path steps this optimizer, including the base trainer's chunked accumulation.
        SetBaseTrainOptimizer(_optimizer);
        ScaleFactor = _options.ScaleFactor;
        InitializeLayers();
    }

    #endregion

    #region Video Super-Resolution

    /// <inheritdoc />
    public override Tensor<T> Upscale(Tensor<T> lowResFrames)
    {
        ThrowIfDisposed();
        var preprocessed = PreprocessFrames(lowResFrames);
        var output = IsOnnxMode ? RunOnnxInference(preprocessed) : ForwardNative(preprocessed, training: false);
        return PostprocessOutput(output);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;

        // The paper topology: shallow features, SPyNet patch alignment, four propagation branches of
        // inter-and-intra-frame attention blocks, and the pixel-shuffle head. Layers publishes exactly
        // the instances the forward runs, so training, serialization and clone walk the same weights.
        // Caller-supplied layers are bound to the same roles by position; the forward is not a
        // sequential chain, so a list that does not match the layout is refused here.
        var layers = Architecture.Layers is not null && Architecture.Layers.Count > 0
            ? Architecture.Layers
            : LayerHelper<T>.CreateDefaultMIAVSRLayers(Architecture, _options.NumFeatures, _options.WindowSize,
                _options.NumHeads, _options.FeedForwardRatio, _options.NumPropagationBranches,
                _options.BlocksPerBranch, _options.ScaleFactor, _options.ReconstructionChannels, _flowEstimator).ToList();
        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        _network = new MiaVsrNetwork<T>(_options, channels, _flowEstimator);
        _network.BindTo(layers);
        Layers.AddRange(layers);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Upscale(input);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The training forward samples Gumbel keep-masks and records their mean, which
    /// <see cref="ConsumeAuxiliaryTapeLoss"/> hands to the objective as λ·L_mask.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (_stepDepth == 0 && _network is not null) BeginTrainingStep();
        return ForwardNative(PreprocessFrames(input), training: true);
    }

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => PreprocessFrames(target);

    /// <inheritdoc />
    /// <remarks>
    /// The mask-sparsity term of the paper's objective, L = L_sr + λ·L_mask (Sec. 3.3), plus λ_flow·L_flow, the
    /// photometric term that trains SPyNet whenever it trains (see <see cref="MIAVSROptions.FlowLossWeight"/>).
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
    {
        var term = _pendingMaskLoss;
        _pendingMaskLoss = null;
        return term;
    }

    // Recursive parameter reads during a probe must not start a second probe.
    private bool _lazyShapesProbing;

    /// <inheritdoc />
    /// <remarks>
    /// The base walk feeds the architecture's shape through Layers as one sequential chain, which this
    /// network is not: frames are split, flow is estimated per pair, and tokens are windowed. Resolve
    /// through the real forward on a two-frame clip at the smallest size the flow estimator accepts.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (IsOnnxMode || _network is null) return;
        if (LayerShapesResolved || _lazyShapesProbing) return;
        _lazyShapesProbing = true;

        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        int side = Math.Max(_options.WindowSize, _network.MinimumFlowSize);
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try
        {
            using var clip = new Tensor<T>(new[] { 1, 2, channels, side, side });
            using var output = ForwardNative(clip, training: false);
        }
        finally
        {
            _lazyShapesProbing = false;
            if (wasTraining) SetTrainingMode(true);
        }
    }

    /// <summary>The paper network, for tests that inspect its inference modes; null in ONNX mode.</summary>
    internal MiaVsrNetwork<T>? Network => _network;

    private Tensor<T> ForwardNative(Tensor<T> input, bool training)
    {
        var network = _network ?? throw new InvalidOperationException("MIA-VSR has no native network in ONNX mode.");
        network.BindTo(Layers);
        // The options stay mutable after construction, so the weights are checked where training reads them.
        double maskWeight = RequireNonNegativeFinite(_options.MaskLossWeight, nameof(MIAVSROptions.MaskLossWeight));
        double flowWeight = RequireNonNegativeFinite(_options.FlowLossWeight, nameof(MIAVSROptions.FlowLossWeight));

        // The step's SPyNet phase was decided when the step began (BeginTrainingStep), before a compiled
        // step chooses between replaying its plan and the eager tape.
        bool trainFlow = training && network.TrainFlowEstimator;
        var result = network.Forward(input, training, _random, out var maskLoss, out var flowLoss);
        var maskTerm = training && maskLoss is not null && maskWeight > 0
            ? Engine.TensorMultiplyScalar(maskLoss, NumOps.FromDouble(maskWeight))
            : null;
        var flowTerm = trainFlow && flowLoss is not null && flowWeight > 0
            ? Engine.TensorMultiplyScalar(flowLoss, NumOps.FromDouble(flowWeight))
            : null;
        _pendingMaskLoss = maskTerm is not null && flowTerm is not null
            ? Engine.TensorAdd(maskTerm, flowTerm)
            : maskTerm ?? flowTerm;

        // A completed clip already ran every propagation branch. The first frame in
        // each direction always uses dense attention and the feed-forward block.
        // The second also exercises SPyNet and the mask head. A rank-four image,
        // or a single-frame clip, cannot resolve those temporal paths.
        if (input.Rank == 5 && input.Shape[0] > 0 && input.Shape[1] >= 2)
            MarkLayerShapesResolved();

        return result;
    }

    // Optimizer steps taken through Train; drives the fine-tuning freeze. Counted per step rather than per
    // training forward, because one step can run the forward more than once.
    private int _flowTrainingSteps;

    /// <summary>
    /// Whether SPyNet trains in this step, and at what fraction of the model's learning rate: from the first step
    /// at the full rate when MIA-VSR built it, after the freeze at the fine-tuning rate for an opted-in pretrained
    /// one, and never for a frozen pretrained one.
    /// </summary>
    private bool FlowTrainsThisStep(out double rateScale)
    {
        if (_flowEstimator is null)
        {
            rateScale = 1.0;
            return true;
        }

        if (_options.FineTuneFlowEstimator && _flowTrainingSteps >= _options.FlowFreezeSteps)
        {
            rateScale = FineTuneFlowLearningRateScale();
            return true;
        }

        rateScale = 0.0;
        return false;
    }

    private double FineTuneFlowLearningRateScale()
    {
        double scale = _options.FlowLearningRateScale;
        if (double.IsNaN(scale) || double.IsInfinity(scale) || scale <= 0)
            throw new InvalidOperationException("FlowLearningRateScale must be finite and positive.");
        return scale;
    }

    private static double RequireNonNegativeFinite(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0)
            throw new InvalidOperationException(
                $"{name} must be finite and non-negative; it is {value.ToString(System.Globalization.CultureInfo.InvariantCulture)}.");
        return value;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A batch larger than <paramref name="batchSize"/> is stepped by the base trainer directly, not through
    /// <see cref="Train"/>, so that step is counted here for the SPyNet fine-tuning freeze; a smaller batch goes
    /// through <see cref="Train"/>, which counts it itself.
    /// </remarks>
    public override void TrainWithGradientAccumulation(Tensor<T> input, Tensor<T> target, int batchSize)
    {
        int stepsBefore = _flowTrainingSteps;
        bool outermost = _stepDepth == 0;
        if (outermost) BeginTrainingStep();
        _stepDepth++;
        try
        {
            base.TrainWithGradientAccumulation(input, target, batchSize);
        }
        finally
        {
            _stepDepth--;
        }

        if (_flowTrainingSteps == stepsBefore) _flowTrainingSteps++;
    }

    /// <inheritdoc/>
    /// <remarks>The outermost step opens a training step for the flow estimator; nested steps share it.</remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        if (_stepDepth == 0) BeginTrainingStep();
        _stepDepth++;
    }

    /// <inheritdoc/>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        _stepDepth--;
        if (succeeded) _flowTrainingSteps++;
        base.OnTrainingStepEnded(succeeded);
    }

    /// <inheritdoc />
    // The flow network joins after a number of steps.
    private protected override bool StepHooksChangeTraining => true;

    // How many step entry points (Train, TrainWithGradientAccumulation) are on the stack; a training forward
    // outside any is a step of its own.
    private int _stepDepth;

    /// <summary>
    /// Begins one optimizer step: new Gumbel noise for its masks, and the step's SPyNet phase. Both are decided
    /// here, before a compiled step chooses between replaying its plan and the eager tape, because a replay never
    /// re-runs the forward: a fine-tuned SPyNet trains on the eager tape (<see cref="SupportsFusedCompiledTraining"/>),
    /// and a frozen one is estimated off the tape, so it gets no gradient and Adam leaves it in place.
    /// </summary>
    private void BeginTrainingStep()
    {
        var network = _network ?? throw new InvalidOperationException("MIA-VSR has no native network in ONNX mode.");
        network.BeginTrainingStep();
        bool trainFlow = FlowTrainsThisStep(out double rateScale);
        network.TrainFlowEstimator = trainFlow;
        if (trainFlow)
        {
            network.FlowEstimator.LearningRateScale = rateScale;
        }
        else if (_flowEstimator is not null && _options.FineTuneFlowEstimator)
        {
            // Declare the fine-tuning rate from the first step, while SPyNet is still frozen (off the tape, so it gets
            // no gradient).
            network.FlowEstimator.LearningRateScale = FineTuneFlowLearningRateScale();
        }
    }

    /// <inheritdoc />
    /// <remarks>A fine-tuned flow estimator starts frozen, off the tape, and joins the training after FlowFreezeSteps. A
    /// compiled plan holds the parameters it was built with, so such a run trains on the eager tape from its first
    /// step.</remarks>
    protected override bool SupportsFusedCompiledTraining => !_options.FineTuneFlowEstimator;

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <summary>Frames are pixels on the 0-255 scale; the network divides them by 255.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetInputDomain(int[]? inputShape) => VideoPixelInputDomain.Value;

    /// <summary>The output frames come back on the same 0-255 scale.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetOutputDomain(int[]? outputShape) => VideoPixelInputDomain.Value;

    /// <inheritdoc />
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => NormalizeFrames(rawFrames);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => DenormalizeFrames(modelOutput);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "MIAVSR-Native" : "MIAVSR-ONNX",
            Description = $"MIA-VSR {_options.Variant} masked inter/intra-frame attention VSR (Zhou et al., CVPR 2024)",
            Complexity = _options.NumPropagationBranches * _options.BlocksPerBranch
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["NumPropagationBranches"] = _options.NumPropagationBranches.ToString();
        m.AdditionalInfo["BlocksPerBranch"] = _options.BlocksPerBranch.ToString();
        m.AdditionalInfo["WindowSize"] = _options.WindowSize.ToString();
        m.AdditionalInfo["NumHeads"] = _options.NumHeads.ToString();
        m.AdditionalInfo["MaskLossWeight"] = _options.MaskLossWeight.ToString(System.Globalization.CultureInfo.InvariantCulture);
        m.AdditionalInfo["ScaleFactor"] = _options.ScaleFactor.ToString();
        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        m.AdditionalInfo["ModelType"] = nameof(MIAVSR<T>);
        m.AdditionalInfo["ParameterCount"] = (_useNativeMode ? ParameterCount : 0).ToString(System.Globalization.CultureInfo.InvariantCulture);
        m.AdditionalInfo["Architecture"] =
            $"{_options.NumPropagationBranches}x{_options.BlocksPerBranch} inter-and-intra-frame attention blocks, " +
            $"C={_options.NumFeatures}, window={_options.WindowSize}, heads={_options.NumHeads}";
        m.AdditionalInfo["InputShape"] = $"[B, T, {channels}, H, W]";
        m.AdditionalInfo["OutputShape"] = $"[B, T, {channels}, H*{_options.ScaleFactor}, W*{_options.ScaleFactor}]";
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MIAVSR<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing) OnnxModel?.Dispose();
        base.Dispose(disposing);
    }

    #endregion
}
