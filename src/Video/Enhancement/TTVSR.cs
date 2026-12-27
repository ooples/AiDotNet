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
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// TTVSR: learning trajectory-aware transformer for long-range video super-resolution.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The network is the authors' TTVSRNet (Liu et al., CVPR 2022; researchmm/TTVSR): SPyNet flow, per-frame features
/// from five residual blocks, and backward and forward recurrent propagation through a shared 60-block trunk. At every
/// step the propagated feature is warped by the flow and refined by trajectory-aware attention: each keyframe (every
/// third frame) leaves 4x4 tokens at three scales and a trajectory, a location map warped along the flow at every
/// later step, and the current frame takes, per token, the trajectory token of the most similar keyframe, scaled by
/// that cosine similarity. The two directions are fused with the frame's features and reconstructed at x4.
/// </para>
/// <para>
/// Training follows configs/TTVSR_reds4.py: Charbonnier loss, Adam (0.9, 0.99) at 2e-4 with SPyNet at 0.125 times the
/// rate and frozen for the first 5,000 iterations, cosine annealing to 1e-7 over 400,000 iterations. SPyNet is loaded
/// pretrained in the release and starts from PyTorch's default initialization here.
/// </para>
/// <para>
/// <b>For Beginners:</b> Imagine following a ball as it moves across frames. Instead of
/// looking at the same fixed spot in every frame (which would miss the ball after it
/// moves), TTVSR tracks where objects actually go and gathers information along their
/// travel path, even from frames far back in the video.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // 8 clips of 10 consecutive frames. The builder splits and shuffles whole clips (the first axis), so the
/// // frames of a clip stay together and in order for the recurrent propagation.
/// var lowResClips = Tensor&lt;float&gt;.CreateRandom(8, 10, 3, 64, 64).Multiply(255f);    // [clips, frames, 3, H, W], 0-255
/// var highResClips = Tensor&lt;float&gt;.CreateRandom(8, 10, 3, 256, 256).Multiply(255f); // placeholder: real training needs the same footage at 4x
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputType: InputType.FourDimensional,
///     taskType: NeuralNetworkTaskType.Regression, inputFrames: 10, inputHeight: 64, inputWidth: 64, inputDepth: 3);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new TTVSR&lt;float&gt;(arch, new TTVSROptions()))
///     .Build(lowResClips, highResClips);
/// var upscaled = result.Predict(lowResClips);   // TTVSR.Upscale on each clip: [8, 10, 3, 256, 256]
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Learning Trajectory-Aware Transformer for Video Super-Resolution",
    "https://arxiv.org/abs/2204.04216",
    Year = 2022,
    Authors = "Chengxu Liu, Huan Yang, Jianlong Fu, Xueming Qian")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 2e-4, Beta2 = 0.99, ReferenceBatchSize = 4,
                Schedule = LearningRateSchedulerType.CosineAnnealing, MinLearningRate = 1e-7,
                Source = "Liu et al. 2022, Sec. 4.1; researchmm/TTVSR configs/TTVSR_reds4.py: Adam lr 2e-4, betas (0.9, 0.99), "
                        + "SPyNet lr_mult 0.125 and frozen for fix_iter = 5000, CosineRestart over 400k iterations to "
                        + "min_lr 1e-7, 2 clips per GPU on 2 GPUs.")]
public partial class TTVSR<T> : VideoSuperResolutionBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly TTVSROptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _usingCustomLayers;
    private bool _disposed;
    private int _trainingSteps;

    private TtvsrBackbone<T>? _backbone;

    #endregion

    #region Constructors

    /// <summary>Creates a TTVSR model in ONNX inference mode.</summary>
    public TTVSR(NeuralNetworkArchitecture<T> architecture, string modelPath, TTVSROptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new TTVSROptions();
        Options = _options;
        _useNativeMode = false;
        ScaleFactor = 4;
        NumFrames = _options.NumFrames;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a TTVSR model in native training mode.</summary>
    public TTVSR(NeuralNetworkArchitecture<T> architecture, TTVSROptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CharbonnierLoss<T>((options ?? new TTVSROptions()).CharbonnierEpsilon))
    {
        _options = options ?? new TTVSROptions();
        Options = _options;
        if (_options.MidChannels < 1) throw new ArgumentOutOfRangeException(nameof(options), "MidChannels must be positive.");
        if (_options.NumResBlocks < 0) throw new ArgumentOutOfRangeException(nameof(options), "NumResBlocks cannot be negative.");
        _useNativeMode = true;
        ScaleFactor = 4;
        NumFrames = _options.NumFrames;
        InitializeLayers();
        _optimizer = optimizer;
    }

    #endregion

    #region Video Super-Resolution

    /// <inheritdoc />
    public override Tensor<T> Upscale(Tensor<T> lowResFrames)
    {
        ThrowIfDisposed();
        var preprocessed = PreprocessFrames(lowResFrames);
        var output = IsOnnxMode ? RunOnnxInference(preprocessed) : Forward(preprocessed);
        return PostprocessOutput(output);
    }

    #endregion

    #region Layers

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            _usingCustomLayers = true;
            Layers.AddRange(Architecture.Layers);
            return;
        }

        if (_options.TokenStride < 4 || _options.TokenStride % 4 != 0)
            throw new InvalidOperationException("TokenStride must be a positive multiple of 4 (its 1.5x and 2x patches need it).");
        if (_options.KeyframeStride < 1) throw new InvalidOperationException("KeyframeStride must be positive.");
        _backbone = new TtvsrBackbone<T>(Layers, _options.MidChannels, _options.NumResBlocks, _options.TokenStride, _options.KeyframeStride);
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
        if (LayerShapesResolved || _usingCustomLayers || !_useNativeMode) return;
        using var noGrad = new NoGradScope<T>();
        Network(new Tensor<T>(new[] { 1, 2, 3, 4 * _options.TokenStride, 4 * _options.TokenStride }));
        MarkLayerShapesResolved();
    }

    #endregion

    #region Network

    private TtvsrBackbone<T> Backbone
        => _backbone ?? throw new InvalidOperationException("TTVSR's native layers are not initialized.");

    /// <summary>TTVSRNet.forward: clips [N, T, 3, H, W] in [0, 1] to [N, T, 3, 4H, 4W].</summary>
    private Tensor<T> Network(Tensor<T> clips) => Backbone.Run(Engine, Layers, clips);

    private Tensor<T> RunClips(Tensor<T> frames)
    {
        bool batched = frames.Rank == 5;
        var clips = batched ? frames : Engine.Reshape(frames, new[] { 1 }.Concat(frames._shape).ToArray());
        var output = Network(clips);
        return batched ? output : Engine.Reshape(output, output._shape.Skip(1).ToArray());
    }

    /// <summary>Test hook: SPyNet's flow from <paramref name="reference"/> to <paramref name="support"/>, [N, 3, H, W] in [0, 1].</summary>
    internal Tensor<T> FlowForTest(Tensor<T> reference, Tensor<T> support)
        => Backbone.SpyNet.Flow(Engine, Layers, reference, support);

    /// <summary>Test hook: mmagic's flow_warp with zero padding.</summary>
    internal Tensor<T> WarpForTest(Tensor<T> image, Tensor<T> flow) => BasicVsrBlocks.FlowWarp(Engine, image, flow, GridSamplePadding.Zeros);

    /// <summary>Test hook: the three-scale tokenization of a feature [N, C, H, W].</summary>
    internal Tensor<T>[] TokenizeForTest(Tensor<T> feature) => Backbone.Tokenize(Engine, feature);

    /// <summary>Test hook: the network on frames already scaled to [0, 1].</summary>
    internal Tensor<T> UpscaleNormalizedForTest(Tensor<T> frames) => RunClips(frames);

    /// <summary>The SPyNet parameters.</summary>
    internal IReadOnlyList<Tensor<T>> FlowParameters
        => _backbone is null ? Array.Empty<Tensor<T>>() : _backbone.FlowParameters(Layers);

    #endregion

    #region Forward and training

    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
        => _usingCustomLayers ? base.Forward(input) : RunClips(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => _usingCustomLayers ? base.ForwardForTraining(PreprocessFrames(input)) : RunClips(PreprocessFrames(input));

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => PreprocessFrames(target);

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> BuildPaperOptimizer()
    {
        if (_optimizer is not null) return _optimizer;
        // The rate mask is keyed by parameter tensor, so the lazily shaped convolutions must exist first.
        ProbeLazyLayerShapes();
        // Adam is AdamW without decay; AdamW carries the per-parameter rate mask that gives SPyNet its 0.125.
        var optimizer = new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            Beta1 = 0.9,
            Beta2 = 0.99,
            Epsilon = 1e-8,
            WeightDecay = 0.0,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
            LearningRateScheduler = new CosineAnnealingLRScheduler(
                _options.LearningRate, Math.Max(1, _options.CosineIterations), _options.MinLearningRate),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });
        var flow = new HashSet<Tensor<T>>(FlowParameters);
        var parameters = TapeTrainingStep<T>.CollectParameters(Layers);
        var rates = new List<T>();
        foreach (var p in parameters)
        {
            var rate = NumOps.FromDouble(flow.Contains(p) ? _options.SpyNetLearningRateMultiplier : 1.0);
            for (int i = 0; i < p.Length; i++) rates.Add(rate);
        }
        var options = (AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>)optimizer.GetOptions();
        options.LearningRateMask = new Vector<T>(rates.ToArray());
        options.MaskParameters = parameters;
        _optimizer = PaperOptimizerFactory.VerifyHandBuilt(this, optimizer);
        return _optimizer;
    }

    private IReadOnlyList<Tensor<T>> TrainableParameters()
    {
        var all = TapeTrainingStep<T>.CollectParameters(Layers);
        if (_trainingSteps > _options.FlowFreezeIterations) return all;
        var flow = new HashSet<Tensor<T>>(FlowParameters);
        return all.Where(p => !flow.Contains(p)).ToList();
    }

    /// <inheritdoc />
    /// <remarks>Charbonnier loss over every output frame; SPyNet joins training after the freeze iterations.</remarks>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (_usingCustomLayers || !_useNativeMode) return null;
        // Train on one NumFrames-frame clip of a longer sequence, as the paper's data pipeline does.
        (input, expectedOutput) = TrainingClip(input, expectedOutput);
        _trainingSteps++;
        var optimizer = BuildPaperOptimizer();
        return new[]
        {
            new TrainingObjective<T>(new[] { input, expectedOutput }, data =>
                LossFunction.ComputeTapeLoss(RunClips(PreprocessFrames(data[0])), NormalizeFrames(data[1])))
            {
                Optimizer = optimizer,
                Parameters = TrainableParameters,
            }
        };
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The Charbonnier loss training minimizes, between the network's output and the target both scaled to
    /// [0, 1]; a loss on the 0-255 outputs is a different objective whose minimizer need not coincide on small data.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (_usingCustomLayers || !_useNativeMode) return LossFunction.ComputeTapeLoss(Predict(input), target)[0];
        return LossFunction.ComputeTapeLoss(RunClips(PreprocessFrames(input)), NormalizeFrames(target))[0];
    }

    /// <inheritdoc />
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _useNativeMode && !_usingCustomLayers ? BuildPaperOptimizer() : base.GetOrCreateBaseOptimizer();

    #endregion

    #region NeuralNetworkBase

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc />
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => NormalizeFrames(rawFrames);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => DenormalizeFrames(modelOutput);

    /// <summary>Frames are pixels on the 0-255 scale; the network divides them by 255.</summary>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) => VideoPixelInputDomain.Value;

    /// <summary>Upscaled frames come back on the same 0-255 scale.</summary>
    public override LayerInputDomain GetOutputDomain(int[]? outputShape) => VideoPixelInputDomain.Value;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "TTVSR-Native" : "TTVSR-ONNX",
            Description = "TTVSR trajectory-aware transformer VSR (Liu et al., CVPR 2022)",
            Complexity = _options.NumResBlocks
        };
        m.AdditionalInfo["MidChannels"] = _options.MidChannels.ToString();
        m.AdditionalInfo["NumResBlocks"] = _options.NumResBlocks.ToString();
        m.AdditionalInfo["TokenStride"] = _options.TokenStride.ToString();
        m.AdditionalInfo["KeyframeStride"] = _options.KeyframeStride.ToString();
        m.AdditionalInfo["ScaleFactor"] = "4";
        return m;
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(TTVSR<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }

    #endregion
}
