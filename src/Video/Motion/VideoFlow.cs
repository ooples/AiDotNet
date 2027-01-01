using AiDotNet.ActivationFunctions;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Graph;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Motion;

/// <summary>
/// VideoFlow multi-frame temporal cues for optical flow estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "VideoFlow: Exploiting Temporal Cues for Multi-frame Optical Flow Estimation" (Shi et al., 2023)</item>
/// </list></para>
/// <para><b>For Beginners:</b> VideoFlow extends optical flow estimation to video sequences by exploiting temporal continuity. It produces smoother, more consistent flow fields across consecutive frames.</para>
/// <para>
/// VideoFlow exploits temporal cues from multiple frames simultaneously to improve optical flow estimation accuracy and temporal consistency.
/// </para>
/// <para>
/// <b>Architecture:</b> the published three-frame VideoFlow network (TROF, <c>BOFNet</c> with the
/// <c>GMA-SK2</c> decoder): the center frame is correlated with both of its neighbors through RAFT's all-pairs
/// pyramids (4 levels, radius 4, 1/8 resolution), GMA's global context attention runs over the center frame's
/// context features, and one super-kernel decoder (<c>SKUpdateBlock6_Deep_nopoolres_AllDecoder2</c>, a shared
/// correlation encoder for both directions, depthwise kernels 1 and 15, updater kernels 1 and 7) refines the
/// forward and backward flows together for <c>NumIterations</c> steps, each convex-upsampled with its own mask.
/// A frame pair runs as the triplet (frame 0, frame 0, frame 1), as the reference toolkits do for two frames, and
/// the forward flow (center to next) is returned. The FlyingThings BOFNet configuration uses independent
/// Twins-SVT-Large feature and context branches. Importing upstream checkpoints requires weight conversion.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VideoFlow model for multi-frame temporal optical flow
/// var videoFlow = new VideoFlow&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new VideoFlow&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VideoFlow: Exploiting Temporal Cues for Multi-frame Optical Flow Estimation",
    "https://arxiv.org/abs/2303.08340",
    Year = 2023,
    Authors = "Xiaoyu Shi, Zhaoyang Huang, Weikang Bian, Dasong Li, Manyuan Zhang, Ka Chun Cheung, Simon See, Hongwei Qin, Jifeng Dai, Hongsheng Li")]
public partial class VideoFlow<T> : OpticalFlowBase<T>
{
    private const int UpsampleFactor = 8;
    private const int CorrelationLevels = 4;
    private const int CorrelationRadius = 4;
    private const int MotionDim = 128;
    private static readonly int[] SuperKernels = [1, 15];
    private static readonly int[] UpdaterKernels = [1, 7];

    private readonly VideoFlowOptions _options;

    private readonly int _numFeatures;
    private readonly int _frameChannels;
    private readonly FlowImageEncoder<T> _featureEncoder;
    private readonly FlowImageEncoder<T> _contextEncoder;
    private readonly ConvolutionalLayer<T> _attentionQueryKey;
    private readonly SuperKernelBlock<T> _corr1, _corr2, _flow2, _motion, _updater, _flowHead;
    private readonly ConvolutionalLayer<T> _flow1;
    private readonly ConvolutionalLayer<T> _aggregateValue;
    private readonly DenseLayer<T> _aggregateGamma;
    private readonly ConvolutionalLayer<T> _maskHidden;
    private readonly ConvolutionalLayer<T> _maskOut;
    private bool _shapesProbed;
    private bool _shapesProbing;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public VideoFlow()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a VideoFlow model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the hidden and context width (128 in the paper; the matching
    /// features are twice that), <c>NumIterations</c> the number of decoder refinements (12 in the paper).</param>
    public VideoFlow(
        NeuralNetworkArchitecture<T> architecture,
        VideoFlowOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new VideoFlowOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        NumIterations = _options.NumIterations;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        var init = new TorchDefaultInitializationStrategy<T>(); // nn.Conv2d's own, as the reference decoder
        _featureEncoder = new TwinsFlowImageEncoder<T>(_numFeatures);
        _contextEncoder = new TwinsFlowImageEncoder<T>(_numFeatures);
        int corrPlanes = CorrelationLevels * (2 * CorrelationRadius + 1) * (2 * CorrelationRadius + 1);
        _attentionQueryKey = new ConvolutionalLayer<T>(2 * _numFeatures, 1, 1, 0, linear, init, biasMode: BiasMode.Never);
        _corr1 = new SuperKernelBlock<T>(corrPlanes, 128, SuperKernels);
        _corr2 = new SuperKernelBlock<T>(256, 192, SuperKernels);
        _flow1 = new ConvolutionalLayer<T>(128, 1, 1, 0, linear, init);
        _flow2 = new SuperKernelBlock<T>(128, 64, SuperKernels);
        _motion = new SuperKernelBlock<T>(64 + 192, MotionDim - 4, SuperKernels);
        _aggregateValue = new ConvolutionalLayer<T>(MotionDim, 1, 1, 0, linear, init, biasMode: BiasMode.Never);
        _aggregateGamma = FlowMatching<T>.ScalarHolder();
        _updater = new SuperKernelBlock<T>(_numFeatures + _numFeatures + MotionDim + MotionDim, _numFeatures, UpdaterKernels);
        _flowHead = new SuperKernelBlock<T>(_numFeatures, 4, SuperKernels);
        _maskHidden = new ConvolutionalLayer<T>(256, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>(), init);
        _maskOut = new ConvolutionalLayer<T>(2 * UpsampleFactor * UpsampleFactor * 9, 1, 1, 0, linear, init);

        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override bool SupportsBatchedEstimateFlow => true;

    // Only the three recurrent values cross a refinement boundary in inference. Keeping
    // the full unrolled backward workspace after fitting competes with loading a second result.
    internal override bool ReleaseCpuTrainingWorkspaceAfterFit => NumIterations > 1;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => EstimateFlowFromStackedPair(input);

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();
        foreach (var layer in _featureEncoder.Layers) Layers.Add(layer);
        foreach (var layer in _contextEncoder.Layers) Layers.Add(layer);
        Layers.Add(_attentionQueryKey);
        foreach (var layer in _corr1.Layers) Layers.Add(layer);
        foreach (var layer in _corr2.Layers) Layers.Add(layer);
        Layers.Add(_flow1);
        foreach (var layer in _flow2.Layers) Layers.Add(layer);
        foreach (var layer in _motion.Layers) Layers.Add(layer);
        Layers.Add(_aggregateValue);
        Layers.Add(_aggregateGamma);
        foreach (var layer in _updater.Layers) Layers.Add(layer);
        foreach (var layer in _flowHead.Layers) Layers.Add(layer);
        Layers.Add(_maskHidden);
        Layers.Add(_maskOut);
    }

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes()
    {
        if (_shapesProbed || _shapesProbing) return;
        _shapesProbing = true;
        int saved = NumIterations;
        NumIterations = 1;
        try
        {
            _ = EstimateFlow(new Tensor<T>([1, _frameChannels, 64, 64]), new Tensor<T>([1, _frameChannels, 64, 64]));
            _shapesProbed = true;
        }
        finally
        {
            NumIterations = saved;
            _shapesProbing = false;
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames)
    {
        return NormalizeFrames(rawFrames);
    }

    /// <inheritdoc/>
    /// <remarks>The output is a displacement field in pixels (signed), so it is returned as is.</remarks>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return modelOutput;
    }

    /// <inheritdoc/>
    /// <remarks>Any height and width: the frames are padded to multiples of 8 (the reference InputPadder) and the flow is
    /// cropped back to the input's size.</remarks>
    public override Tensor<T> EstimateFlow(Tensor<T> frame0, Tensor<T> frame1)
        => EstimatePaddedFlow(frame0, frame1, 8, EstimateDivisibleFlow);

    /// <summary>
    /// The three-frame network on the triplet (frame 0, frame 0, frame 1), batched [B, C, H, W] with H and W multiples
    /// of 8: returns the last refinement of the center-to-next flow, convex-upsampled to full resolution.
    /// </summary>
    private Tensor<T> EstimateDivisibleFlow(Tensor<T> frame0, Tensor<T> frame1)
    {
        var features = _featureEncoder.Forward(Engine.TensorConcatenate([frame0, frame1], axis: 0));
        var context = _contextEncoder.Forward(frame0);
        return EstimateEncodedFlow(features, context);
    }

    internal int EncoderLayerCount => _featureEncoder.Layers.Count + _contextEncoder.Layers.Count;

    internal Tensor<T> EstimateEncodedFlow(Tensor<T> features, Tensor<T> context)
    {
        int batch = context.Shape[0];
        // The previous and center frames are the same image, so their features are computed once.
        var center = Engine.TensorNarrow(features, 0, 0, batch);
        var next = Engine.TensorNarrow(features, 0, batch, batch);
        var pyramidNext = FlowMatching<T>.CorrelationPyramid(center, next, CorrelationLevels);
        var pyramidPrev = FlowMatching<T>.CorrelationPyramid(center, center, CorrelationLevels);

        var net = Engine.Tanh(Engine.TensorNarrow(context, 1, 0, _numFeatures));
        var inp = Engine.ReLU(Engine.TensorNarrow(context, 1, _numFeatures, _numFeatures));
        var attention = FlowMatching<T>.ContextAttention(_attentionQueryKey, inp, _numFeatures);

        int h = center.Shape[2], w = center.Shape[3];
        var flowNext = new Tensor<T>([batch, 2, h, w]);
        var flowPrev = new Tensor<T>([batch, 2, h, w]);
        Tensor<T>? upsampled = null;
        // Keep both correlation pyramids, context and attention in the caller's
        // arena. Only the decoder's intermediates die at a refinement boundary.
        // Never rewind the caller's arena or detach a value kept by a trace.
        using var scratch = NumIterations > 1 && InferenceRecycleActive && !IsTrainingMode && !Engine.SupportsGpu
            && !GraphCaptureCompatibility.IsActive && !GraphMode.IsActive && !GradientRecording.IsRecording<T>()
            && LayerForwardObserver<T>.Current is null ? TensorArena.Create() : null;
        for (int iter = 0; iter < NumIterations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var corrNext = FlowMatching<T>.CorrelationLookup(pyramidNext, flowNext, CorrelationRadius);
            var corrPrev = FlowMatching<T>.CorrelationLookup(pyramidPrev, flowPrev, CorrelationRadius);
            var flow = Engine.TensorConcatenate([flowNext, flowPrev], axis: 1);

            // SKMotionEncoder6_Deep_nopool_res (bidirectional): one correlation block for both directions.
            var cor = FlowMatching<T>.Gelu(Engine.TensorConcatenate([_corr1.Forward(corrNext), _corr1.Forward(corrPrev)], axis: 1));
            cor = _corr2.Forward(cor);
            var flo = _flow2.Forward(_flow1.Forward(flow));
            var motion = Engine.TensorConcatenate([_motion.Forward(Engine.TensorConcatenate([cor, flo], axis: 1)), flow], axis: 1);

            var global = Engine.TensorAdd(motion, Engine.TensorMultiply(
                FlowMatching<T>.Aggregate(_aggregateValue, attention, motion), FlowMatching<T>.Scalar(_aggregateGamma)));

            net = _updater.Forward(Engine.TensorConcatenate([net, inp, motion, global], axis: 1));
            var delta = _flowHead.Forward(net);
            var mask = Engine.TensorMultiplyScalar(_maskOut.Forward(_maskHidden.Forward(net)), NumOps.FromDouble(0.25));
            int maskPlanes = UpsampleFactor * UpsampleFactor * 9;
            flowNext = Engine.TensorAdd(flowNext, Engine.TensorNarrow(delta, 1, 0, 2));
            flowPrev = Engine.TensorAdd(flowPrev, Engine.TensorNarrow(delta, 1, 2, 2));
            // The reference splits the mask as (previous, next).
            upsampled = FlowMatching<T>.ConvexUpsample(flowNext, Engine.TensorNarrow(mask, 1, maskPlanes, maskPlanes), UpsampleFactor);
            if (scratch is not null && iter + 1 < NumIterations)
            {
                net = DetachFromArena(net);
                flowNext = DetachFromArena(flowNext);
                flowPrev = DetachFromArena(flowPrev);
                scratch.Reset();
            }
        }

        if (upsampled is null) throw new InvalidOperationException("VideoFlow needs at least one refinement iteration.");
        return scratch is null ? upsampled : DetachFromArena(upsampled);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "VideoFlow" },
                { "NumFeatures", _numFeatures },
                { "NumIterations", NumIterations }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
