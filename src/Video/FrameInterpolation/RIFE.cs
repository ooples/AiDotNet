using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.FrameInterpolation;

/// <summary>
/// Real-time Intermediate Flow Estimation (RIFE) for video frame interpolation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> RIFE is a state-of-the-art model for generating intermediate frames between
/// two existing video frames. This is useful for:
/// - Increasing video frame rate (e.g., 24fps to 60fps)
/// - Creating slow-motion effects
/// - Smoothing video playback
/// - Reducing temporal aliasing
///
/// RIFE uses a privileged distillation approach with intermediate flow estimation
/// to create realistic frames at arbitrary positions between input frames.
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Uses IFNet architecture for intermediate flow estimation
/// - Coarse-to-fine flow refinement across multiple scales
/// - Context-aware fusion with feature maps
/// - Supports arbitrary timestep interpolation (not just midpoint)
/// </para>
/// <para>
/// <b>Reference:</b> Huang et al., "RIFE: Real-Time Intermediate Flow Estimation for Video Frame Interpolation"
/// ECCV 2022.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a RIFE model for real-time video frame interpolation
/// var rife = new RIFE&lt;double&gt;();
///
/// // Or configure with custom flow estimation parameters. inputDepth is the
/// // per-frame channel count (3 for RGB) — RIFE concatenates the two input
/// // frames internally to feed a 6-channel tensor into the flow network.
/// // The previous example here showed inputDepth: 6 which recreated the
/// // exact slicing bug the constructor was patched to prevent.
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 3);
/// var model = new RIFE&lt;double&gt;(architecture, options: new RIFEOptions { NumFeatures = 64, NumFlowBlocks = 8 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("RIFE: Real-Time Intermediate Flow Estimation for Video Frame Interpolation",
    "https://arxiv.org/abs/2011.06294",
    Year = 2022,
    Authors = "Zhewei Huang, Tianyuan Zhang, Wen Heng, Boxin Shi, Shuchang Zhou")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 1e-4,
                MinLearningRate = 1e-5,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Huang et al. 2022, Sec. 4: RIFE is optimized by AdamW with a weight decay of "
                        + "1e-4 on 224x224 patches, the learning rate reduced from 1e-4 to 1e-5 by "
                        + "cosine annealing across the whole of training.")]
public partial class RIFE<T> : FrameInterpolationBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly RIFEOptions _options;

    #region Fields

    private int _height;
    private int _width;
    private int _channels;
    private int _numFeatures;
    private int _numFlowBlocks;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // IFNet components - coarse to fine flow estimation
    private readonly List<ConvolutionalLayer<T>> _encoder;
    private readonly List<ConvolutionalLayer<T>> _flowDecoder;
    private readonly List<ConvolutionalLayer<T>> _contextEncoder;
    private ConvolutionalLayer<T>? _fusion;
    private ConvolutionalLayer<T>? _outputConv;

    // Flow refinement blocks
    private readonly List<ConvolutionalLayer<T>> _flowBlocks;

    private const int DefaultNumFeatures = 64;
    // RIFE (Huang et al., ECCV 2022, "Real-Time Intermediate Flow Estimation") uses a 3-block coarse-to-
    // fine IFNet; it is a REAL-TIME/lightweight model. The previous default of 8 refinement blocks was
    // well beyond the paper and ~2.7x the per-forward refinement compute (which timed MoreData out).
    private const int DefaultNumFlowBlocks = 3;

    // Activation cache for backward pass
    [Scratch]
    private Tensor<T>? _cachedConcatenatedFrames;
    [Scratch]
    private Tensor<T>? _cachedFrame1;
    [Scratch]
    private Tensor<T>? _cachedFrame2;
    [Scratch]
    private Tensor<T>? _cachedFlow;
    [Scratch]
    private Tensor<T>? _cachedFlow_0_1;
    [Scratch]
    private Tensor<T>? _cachedFlow_1_0;
    [Scratch]
    private Tensor<T>? _cachedFusionMask;
    [Scratch]
    private Tensor<T>? _cachedMaskLogits;
    [Scratch]
    private Tensor<T>? _cachedBlended;
    [Scratch]
    private Tensor<T>? _cachedFlow_t_0;
    [Scratch]
    private Tensor<T>? _cachedFlow_t_1;
    [Scratch]
    private Tensor<T>? _cachedFrame1Warped;
    [Scratch]
    private Tensor<T>? _cachedFrame2Warped;
    [Scratch]
    private Tensor<T>? _cachedContext;
    [Scratch]
    private Tensor<T>? _cachedFusionInput;
    [Scratch]
    private Tensor<T>? _cachedFused;
    private double _cachedTimestep;
    [Scratch]
    private readonly List<Tensor<T>> _cachedEncoderOutputs;
    [Scratch]
    private readonly List<Tensor<T>> _cachedFlowDecoderOutputs;
    [Scratch]
    private readonly List<Tensor<T>> _cachedContextEncoderOutputs;
    [Scratch]
    private readonly List<Tensor<T>> _cachedFlowBlockInputs;
    [Scratch]
    private readonly List<Tensor<T>> _cachedFlowBlockOutputs;

    #endregion

    #region Properties

    /// <summary>
    /// Gets whether training is supported.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the input height for frames.
    /// </summary>
    internal int InputHeight => _height;

    /// <summary>
    /// Gets the input width for frames.
    /// </summary>
    internal int InputWidth => _width;

    /// <summary>
    /// Gets the number of input channels.
    /// </summary>
    internal int InputChannels => _channels;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public RIFE()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // inputDepth is the PER-FRAME channel count (RGB = 3). RIFE
            // consumes a channel-wise concatenated frame pair, so the actual
            // Predict input has 2 * inputDepth = 6 channels and the model
            // slices it back into two 3-channel frames (ProcessInterpolation
            // -> SliceChannels(0, _channels) and (_channels, 2*_channels)).
            // Setting this to 6 made _channels = 6, so the second slice read
            // channels [6,12) off a 6-channel input -> "Index 1 out of range".
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 3))
    {
    }

    /// <summary>
    /// Initializes a new instance of the RIFE class.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="numFeatures">The number of features in intermediate layers.</param>
    /// <param name="numFlowBlocks">The number of flow refinement blocks.</param>
    /// <param name="options">The RIFE training options, or <see langword="null"/> for paper defaults.</param>
    /// <param name="optimizer">The optimizer to use, or <see langword="null"/> for AdamW configured from <paramref name="options"/>.</param>
    public RIFE(
        NeuralNetworkArchitecture<T> architecture,
        RIFEOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture: architecture, new CharbonnierLoss<T>())
    {
        _options = options ?? new RIFEOptions();
        _options.Validate();
        Options = _options;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    UseAMSGrad = false,
                }));
        SetBaseTrainOptimizer(_optimizer);

        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 640;
        _channels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFeatures = _options.NumFeatures;
        _numFlowBlocks = _options.NumFlowBlocks;

        _encoder = [];
        _flowDecoder = [];
        _contextEncoder = [];
        _flowBlocks = [];

        // Initialize activation caches
        _cachedEncoderOutputs = [];
        _cachedFlowDecoderOutputs = [];
        _cachedContextEncoderOutputs = [];
        _cachedFlowBlockInputs = [];
        _cachedFlowBlockOutputs = [];

        InitializeNativeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Interpolates frames between two input frames.
    /// </summary>
    /// <param name="frame1">The first frame tensor [C, H, W] or [B, C, H, W].</param>
    /// <param name="frame2">The second frame tensor [C, H, W] or [B, C, H, W].</param>
    /// <param name="timestep">The interpolation position (0.0 = frame1, 1.0 = frame2, 0.5 = midpoint).</param>
    /// <returns>The interpolated frame.</returns>
    public override Tensor<T> Interpolate(Tensor<T> frame1, Tensor<T> frame2, double timestep = 0.5)
    {
        timestep = Math.Max(0.0, Math.Min(1.0, timestep));

        bool hasBatch = frame1.Rank == 4;
        if (!hasBatch)
        {
            frame1 = AddBatchDimension(frame1);
            frame2 = AddBatchDimension(frame2);
        }

        var concatenated = ConcatenateChannels(frame1, frame2);
        var result = PostprocessOutput(ProcessInterpolation(PreprocessFrames(concatenated), timestep));

        if (!hasBatch)
        {
            result = RemoveBatchDimension(result);
        }

        return result;
    }

    /// <summary>
    /// Interpolates multiple frames between input frames for frame rate upsampling.
    /// </summary>
    /// <param name="frames">List of input frames.</param>
    /// <param name="factor">The upsampling factor (e.g., 2 doubles frame rate).</param>
    /// <returns>List of interpolated frames including original frames.</returns>
    public List<Tensor<T>> UpsampleFrameRate(List<Tensor<T>> frames, int factor = 2)
    {
        if (frames.Count < 2)
        {
            return [.. frames];
        }

        var result = new List<Tensor<T>>();

        for (int i = 0; i < frames.Count - 1; i++)
        {
            result.Add(frames[i]);

            for (int j = 1; j < factor; j++)
            {
                double timestep = (double)j / factor;
                var interpolated = Interpolate(frames[i], frames[i + 1], timestep);
                result.Add(interpolated);
            }
        }

        result.Add(frames[^1]);
        return result;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Input should be concatenated frames [B, 2*C, H, W]
        return PostprocessOutput(ProcessInterpolation(PreprocessFrames(input), 0.5));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// RIFE's real computation graph is <see cref="ProcessInterpolation"/>
    /// (encode → flow decode → warp → fuse → refine), not a sequential pass
    /// over the flat <c>Layers</c> list. The base
    /// <see cref="NeuralNetworkBase{T}.ForwardForTraining"/> runs the layers
    /// in order, which produces channel-count mismatches because the warp /
    /// fusion stages interleave non-layer tensor ops. Route the training
    /// forward through the same graph Predict uses.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        return ProcessInterpolation(PreprocessFrames(input), 0.5);
    }

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => PreprocessFrames(target);

    #endregion

    #region Released training step

    private RifeTeacher<T>? _teacher;

    // It only takes part in training, so it isn't one of the model's parameters.
    internal RifeTeacher<T> Teacher => _teacher ??= new RifeTeacher<T>(_channels);

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Files from before the teacher existed lack this entry; they load and it starts fresh.
        state.Declare(nameof(RIFE<T>) + ".Teacher",
            () => _teacher?.State,
            saved =>
            {
                if (saved is not null) Teacher.State = saved;
            });
    }

    /// <summary>
    /// "loss_l1 + loss_tea + loss_distill * 0.01" (hzwer/ECCV2022-RIFE, model/RIFE.py) of a frame pair and the frame between
    /// them, all [N, C, H, W] on the 0 to 1 scale.
    /// </summary>
    /// <remarks>
    /// The release sums the distillation over the flows of its three blocks. This network estimates its flows once, so there
    /// is one term.
    /// </remarks>
    internal Tensor<T> ReleaseLoss(Tensor<T> pair, Tensor<T> target)
    {
        var output = ProcessInterpolation(pair, 0.5);
        Tensor<T> Cached(Tensor<T>? value) => value ?? throw new InvalidOperationException("RIFE's forward did not run.");
        Tensor<T> frame1 = Cached(_cachedFrame1), frame2 = Cached(_cachedFrame2);
        // The flows the frames were warped with: the ones from the middle, as in the release.
        var flow = ConcatenateChannels(Cached(_cachedFlow_t_0), Cached(_cachedFlow_t_1));
        var maskLogits = Cached(_cachedMaskLogits);
        var (flowChange, maskChange) = Teacher.Forward(
            Engine.TensorConcatenate([frame1, frame2, Cached(_cachedFrame1Warped), Cached(_cachedFrame2Warped), maskLogits, target], axis: 1),
            flow);
        var teacherFlow = Engine.TensorAdd(flow, flowChange);
        var teacherFrame = Blend(
            WarpImage(frame1, SliceChannels(teacherFlow, 0, 2)), WarpImage(frame2, SliceChannels(teacherFlow, 2, 4)),
            Engine.TensorSigmoid(Engine.TensorAdd(maskLogits, maskChange)));

        var distillation = RifeLosses.Distillation(Engine, flow, teacherFlow, Cached(_cachedBlended), teacherFrame, target);
        return Engine.TensorAdd(
            Engine.TensorAdd(RifeLosses.Laplacian(Engine, output, target), RifeLosses.Laplacian(Engine, teacherFrame, target)),
            Engine.TensorMultiplyScalar(distillation, NumOps.FromDouble(RifeLosses.DistillationWeight)));
    }

    /// <inheritdoc/>
    /// <remarks>One optimizer trains the network and its teacher together, as in the release.</remarks>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        Teacher.Prepare();
        return
        [
            new TrainingObjective<T>([PreprocessFrames(AsBatch(input)), PreprocessFrames(AsBatch(expectedOutput))],
                data => ReleaseLoss(data[0], data[1]))
            {
                Optimizer = _optimizer,
                Parameters = () => [.. TapeTrainingStep<T>.CollectParameters(Layers), .. Teacher.Trained],
            },
        ];
    }

    // The loss is a mean over the examples, so accumulated micro-batches train it too. Accumulation steps only the model's
    // own parameters: the teacher then stays as it is.
    /// <inheritdoc/>
    private protected override bool AccumulatesDeclaredObjective => true;

    private Tensor<T> AsBatch(Tensor<T> frames)
        => frames.Rank == 3 ? Engine.Reshape(frames, [1, frames.Shape[0], frames.Shape[1], frames.Shape[2]]) : frames;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    /// <remarks>loss_l1 alone, which the release reports in evaluation: the teacher's terms don't describe the prediction.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new NoGradScope<T>();
        var output = ProcessInterpolation(PreprocessFrames(AsBatch(input)), 0.5);
        return RifeLosses.Laplacian(Engine, output, PreprocessFrames(AsBatch(target)))[0];
    }

    #endregion

    #region Private Methods

    private void InitializeNativeLayers()
    {
        // Check for user-provided custom layers
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            var layers = LayerHelper<T>.CreateRIFELayers(
                channels: _channels, height: _height, width: _width,
                numFeatures: _numFeatures, numFlowBlocks: _numFlowBlocks).ToList();
            Layers.AddRange(layers);
        }

        ExtractLayerReferences();
    }

    /// <summary>
    /// (Re)builds the sub-list references (<see cref="_encoder"/>,
    /// <see cref="_flowDecoder"/>, etc.) that <see cref="ProcessInterpolation"/>
    /// uses, from the canonical <see cref="NeuralNetworks.NeuralNetworkBase{T}.Layers"/>
    /// list. Must be called both after the layers are built and after
    /// deserialization replaces <c>Layers</c> with the loaded weights — otherwise
    /// a clone would keep running the constructor's random-init layers while the
    /// loaded weights sit unused in <c>Layers</c>
    /// (Clone_ShouldProduceIdenticalOutput / Clone_AfterTraining). Idempotent.
    /// </summary>
    private void ExtractLayerReferences()
    {
        _encoder.Clear();
        _flowDecoder.Clear();
        _contextEncoder.Clear();
        _flowBlocks.Clear();

        int idx = 0;
        // Encoder (3 layers)
        for (int i = 0; i < 3; i++)
            _encoder.Add((ConvolutionalLayer<T>)Layers[idx++]);
        // Flow decoder (3 layers)
        for (int i = 0; i < 3; i++)
            _flowDecoder.Add((ConvolutionalLayer<T>)Layers[idx++]);
        // Context encoder (2 layers)
        for (int i = 0; i < 2; i++)
            _contextEncoder.Add((ConvolutionalLayer<T>)Layers[idx++]);
        // Flow blocks
        for (int i = 0; i < _numFlowBlocks; i++)
            _flowBlocks.Add((ConvolutionalLayer<T>)Layers[idx++]);
        // Fusion
        _fusion = (ConvolutionalLayer<T>)Layers[idx++];
        // Output conv
        _outputConv = (ConvolutionalLayer<T>)Layers[idx++];
    }

    private Tensor<T> ProcessInterpolation(Tensor<T> concatenatedFrames, double timestep)
    {
        // The ModelFamily harness feeds a rank-3 [2*C, H, W] unbatched pair, but the warp/encode pipeline
        // (WarpImage reads Shape[2]/[3]) needs rank-4 [B, 2*C, H, W]. Promote here (tape-aware reshape)
        // and squeeze the batch dim back off the output below.
        bool addedBatch = concatenatedFrames.Rank == 3;
        if (addedBatch)
            concatenatedFrames = Engine.Reshape(concatenatedFrames,
                [1, concatenatedFrames.Shape[0], concatenatedFrames.Shape[1], concatenatedFrames.Shape[2]]);

        // Clear and cache input for backward pass
        ClearActivationCache();
        _cachedConcatenatedFrames = concatenatedFrames;
        _cachedTimestep = timestep;

        _cachedFrame1 = SliceChannels(concatenatedFrames, 0, _channels);
        _cachedFrame2 = SliceChannels(concatenatedFrames, _channels, _channels * 2);

        // Encode features with caching
        var features = concatenatedFrames;
        _cachedEncoderOutputs.Add(features); // Cache input
        foreach (var encoder in _encoder)
        {
            features = encoder.Forward(features);
            _cachedEncoderOutputs.Add(features);
        }

        // Decode flow with caching
        var flowFeatures = features;
        _cachedFlowDecoderOutputs.Add(flowFeatures); // Cache input
        for (int i = 0; i < _flowDecoder.Count; i++)
        {
            flowFeatures = _flowDecoder[i].Forward(flowFeatures);
            _cachedFlowDecoderOutputs.Add(flowFeatures);
            if (i < _flowDecoder.Count - 1)
            {
                flowFeatures = BilinearUpsample(flowFeatures, 2);
                _cachedFlowDecoderOutputs.Add(flowFeatures); // Cache after upsample
            }
        }

        // Huang et al. (ECCV 2022, Sec. 3.2) make every IFBlock predict
        // two intermediate flows AND a one-channel fusion mask. The old
        // helper emitted only the four flow channels, so the model could
        // warp the inputs but had no paper-defined way to reconstruct an
        // intermediate frame from them.
        if (flowFeatures.Shape[1] < 5)
        {
            throw new InvalidOperationException(
                $"RIFE's final flow decoder must emit 5 channels " +
                $"(4 flow + 1 fusion mask), but emitted {flowFeatures.Shape[1]}. " +
                "Custom RIFE layer stacks must follow the paper's IFNet output contract.");
        }

        _cachedFlow = SliceChannels(flowFeatures, 0, 4);
        _cachedFlow_0_1 = SliceChannels(_cachedFlow, 0, 2);
        _cachedFlow_1_0 = SliceChannels(_cachedFlow, 2, 4);
        _cachedMaskLogits = SliceChannels(flowFeatures, 4, 5);
        _cachedFusionMask = Engine.TensorSigmoid(_cachedMaskLogits);

        var t = NumOps.FromDouble(timestep);
        var oneMinusT = NumOps.FromDouble(1.0 - timestep);

        // Scale flows correctly for interpolation at time t
        _cachedFlow_t_0 = ScaleFlow(_cachedFlow_0_1, t);
        _cachedFlow_t_1 = ScaleFlow(_cachedFlow_1_0, oneMinusT);

        _cachedFrame1Warped = WarpImage(_cachedFrame1, _cachedFlow_t_0);
        _cachedFrame2Warped = WarpImage(_cachedFrame2, _cachedFlow_t_1);

        // Context encoder with caching
        var context = concatenatedFrames;
        _cachedContextEncoderOutputs.Add(context); // Cache input
        foreach (var contextEnc in _contextEncoder)
        {
            context = contextEnc.Forward(context);
            _cachedContextEncoderOutputs.Add(context);
        }
        _cachedContext = context;

        _cachedFusionInput = ConcatenateChannels(
            ConcatenateChannels(_cachedFrame1Warped, _cachedFrame2Warped),
            ConcatenateChannels(
                ConcatenateChannels(_cachedContext, _cachedFlow),
                _cachedFusionMask));

        var fusion = _fusion ?? throw new InvalidOperationException("Fusion layer has not been initialized.");
        _cachedFused = fusion.Forward(_cachedFusionInput);

        // Flow blocks with caching
        var fused = _cachedFused;
        for (int i = 0; i < _flowBlocks.Count; i++)
        {
            var blockInput = ConcatenateChannels(fused, _cachedFlow);
            _cachedFlowBlockInputs.Add(blockInput);
            fused = _flowBlocks[i].Forward(blockInput);
            _cachedFlowBlockOutputs.Add(fused);
        }

        var rifeOutputConv = _outputConv ?? throw new InvalidOperationException("Output convolution has not been initialized.");
        var residual = Engine.TensorSubtractScalar(
            Engine.TensorMultiplyScalar(
                Engine.TensorSigmoid(rifeOutputConv.Forward(fused)),
                NumOps.FromDouble(2.0)),
            NumOps.One);

        // Official RIFE reconstruction (model/IFNet.py): blend the two
        // backward-warped frames with sigmoid(mask), then add the FusionNet
        // residual. Returning the raw output convolution here discarded both
        // source frames and produced unconstrained values whose loss grew
        // rapidly under training. The clamp to the image range belongs to
        // PostprocessOutput: it has no gradient outside [0, 1], so on the
        // training output it would stop every pixel that overshoots from learning.
        _cachedBlended = Blend(_cachedFrame1Warped, _cachedFrame2Warped, _cachedFusionMask);
        var rifeOutput = Engine.TensorAdd(_cachedBlended, residual);
        return addedBatch
            ? Engine.Reshape(rifeOutput, [rifeOutput.Shape[1], rifeOutput.Shape[2], rifeOutput.Shape[3]])
            : rifeOutput;
    }

    private Tensor<T> Blend(Tensor<T> warped1, Tensor<T> warped2, Tensor<T> mask)
        => Engine.TensorAdd(
            Engine.TensorMultiply(warped1, mask),
            Engine.TensorMultiply(warped2, Engine.TensorAddScalar(Engine.TensorNegate(mask), NumOps.One)));

    /// <summary>
    /// Combines flow gradients from different sources.
    /// </summary>
    private Tensor<T> CombineFlowGradients(
        Tensor<T> flowGrad1,
        Tensor<T> flowGrad2,
        Tensor<T> flowGradAccumulator)
    {
        // flow_0_1 channels 0-1, flow_1_0 channels 2-3
        // Concatenate the two 2-channel flow grads into a single 4-channel tensor
        var flowGradsCombined = Engine.TensorConcatenate([flowGrad1, flowGrad2], axis: 1);
        // Element-wise add with the accumulator
        return Engine.TensorAdd(flowGradAccumulator, flowGradsCombined);
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Clears the activation cache.
    /// </summary>
    private void ClearActivationCache()
    {
        _cachedConcatenatedFrames = null;
        _cachedFrame1 = null;
        _cachedFrame2 = null;
        _cachedFlow = null;
        _cachedFlow_0_1 = null;
        _cachedFlow_1_0 = null;
        _cachedFusionMask = null;
        _cachedMaskLogits = null;
        _cachedBlended = null;
        _cachedFlow_t_0 = null;
        _cachedFlow_t_1 = null;
        _cachedFrame1Warped = null;
        _cachedFrame2Warped = null;
        _cachedContext = null;
        _cachedFusionInput = null;
        _cachedFused = null;
        _cachedEncoderOutputs.Clear();
        _cachedFlowDecoderOutputs.Clear();
        _cachedContextEncoderOutputs.Clear();
        _cachedFlowBlockInputs.Clear();
        _cachedFlowBlockOutputs.Clear();
    }

    private Tensor<T> ConcatenateChannels(Tensor<T> t1, Tensor<T> t2)
    {
        return Engine.TensorConcatenate([t1, t2], axis: 1);
    }

    private Tensor<T> SliceChannels(Tensor<T> input, int startChannel, int endChannel)
    {
        // Tape-aware channel slice so gradients propagate back through the flow
        // (and frame) tensors during training. A manual element copy would
        // detach the gradient path to the flow decoder / encoder.
        int rank = input.Shape.Length;
        var start = new int[rank];
        var length = (int[])input._shape.Clone();
        start[1] = startChannel;
        length[1] = endChannel - startChannel;
        return Engine.TensorSlice(input, start, length);
    }

    private Tensor<T> ScaleFlow(Tensor<T> flow, T scale)
    {
        return Engine.TensorMultiplyScalar(flow, scale);
    }

    /// <summary>
    /// Backward-warps <paramref name="image"/> [B, C, H, W] by the pixel-unit <paramref name="flow"/> [B, 2, H, W],
    /// tape-aware, as RIFE's <c>warplayer.warp</c>: grid_sample(mode="bilinear", padding_mode="border",
    /// align_corners=True) at pixel + flow.
    /// </summary>
    /// <remarks>
    /// This used to scale the flow by the align_corners=True factor 2/(W - 1) but sample with the two-argument
    /// GridSample, the align_corners=False shim, and with zero padding, so every lookup was shifted and stretched
    /// and samples past the edge went black instead of repeating the border.
    /// </remarks>
    internal Tensor<T> WarpImage(Tensor<T> image, Tensor<T> flow)
        => WarpByFlow(image, flow, GridSamplePadding.Border);

    private Tensor<T> BilinearUpsample(Tensor<T> input, int factor)
    {
        // Tape-aware upsample so the flow-decoder gradient path stays connected.
        return Engine.Upsample(input, factor, factor);
    }

    private Tensor<T> AddBatchDimension(Tensor<T> tensor)
    {
        // Convert [C, H, W] to [1, C, H, W]
        int c = tensor.Shape[0];
        int h = tensor.Shape[1];
        int w = tensor.Shape[2];

        var result = new Tensor<T>([1, c, h, w]);
        tensor.Data.Span.CopyTo(result.Data.Span);
        return result;
    }

    private Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        // Convert [1, C, H, W] to [C, H, W]
        int c = tensor.Shape[1];
        int h = tensor.Shape[2];
        int w = tensor.Shape[3];

        var result = new Tensor<T>([c, h, w]);
        tensor.Data.Span.CopyTo(result.Data.Span);
        return result;
    }

    #endregion

    #region Abstract Implementation

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();

        foreach (var layer in _encoder) Layers.Add(layer);
        foreach (var layer in _flowDecoder) Layers.Add(layer);
        foreach (var layer in _contextEncoder) Layers.Add(layer);
        if (_fusion is not null) Layers.Add(_fusion);
        if (_outputConv is not null) Layers.Add(_outputConv);
        foreach (var layer in _flowBlocks) Layers.Add(layer);
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "RIFE" },
            { "Description", "Real-time Intermediate Flow Estimation for Video Frame Interpolation" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "InputChannels", _channels },
            { "NumFeatures", _numFeatures },
            { "NumFlowBlocks", _numFlowBlocks },
            { "NumLayers", Layers.Count }
        };

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region Base Class Abstract Methods

    /// <summary>Frames are pixels on the 0-255 scale; the network divides them by 255.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetInputDomain(int[]? inputShape) => VideoPixelInputDomain.Value;

    /// <summary>The output frames come back on the same 0-255 scale.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetOutputDomain(int[]? outputShape) => VideoPixelInputDomain.Value;

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames)
    {
        return NormalizeFrames(rawFrames);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return DenormalizeFrames(modelOutput);
    }

    #endregion

}
