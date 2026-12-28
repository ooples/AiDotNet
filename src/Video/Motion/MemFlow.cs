using AiDotNet.ActivationFunctions;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Motion;

/// <summary>
/// MemFlow optical flow with memory for real-time historical motion aggregation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "MemFlow: Optical Flow Estimation and Prediction with Memory" (Dong et al., CVPR 2024)</item>
/// </list></para>
/// <para><b>For Beginners:</b> MemFlow uses memory-efficient transformers for optical flow estimation. It reduces memory consumption while maintaining high accuracy through a chunked attention mechanism.</para>
/// <para>
/// MemFlow augments flow estimation with an explicit memory module that aggregates historical motion information for improved temporal consistency.
/// </para>
/// <para>
/// <b>Architecture:</b> the published MemFlow network (<c>MemFlowNet</c> with the <c>GMA-SK2</c>
/// <c>SKUpdateBlock6_Deep_nopoolres_AllDecoder2_Mem_skflow</c> decoder): RAFT's all-pairs correlation pyramid
/// (4 levels, radius 4, 1/8 resolution), the super-kernel motion encoder (depthwise kernels 1 and 15), the memory
/// readout of motion values by the context query and key, scaled by <c>log_{train_avg_length}</c> of the memory
/// length (train_avg_length 6750, the FlyingThings configuration) and added through GMA's zero-initialized gate,
/// the super-kernel updater (kernels 1 and 7), flow head and convex upsampling, for <c>NumIterations</c>
/// refinements. Each call is one pair at the start of a sequence, so the memory holds only the current frame's
/// key and value (the reference's <c>match_memory</c> with an empty working memory); earlier frames are not
/// remembered between calls. The BasicEncoder feature and context paths use instance and batch normalization,
/// respectively. Importing upstream checkpoints requires weight conversion.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MemFlow model for memory-augmented optical flow estimation
/// var memFlow = new MemFlow&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new MemFlow&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MemFlow: Optical Flow Estimation and Prediction with Memory",
    "https://arxiv.org/abs/2404.04808",
    Year = 2024,
    Authors = "Qiaole Dong, Yanwei Fu")]
public partial class MemFlow<T> : OpticalFlowBase<T>
{
    private const int UpsampleFactor = 8;
    private const int CorrelationLevels = 4;
    private const int CorrelationRadius = 4;
    private const int MotionDim = 128;
    private static readonly int[] SuperKernels = [1, 15];
    private static readonly int[] UpdaterKernels = [1, 7];
    // The things configuration's train_avg_length, (400 * 720 / 64) * 3 / 2 tokens.
    private const double TrainAverageLength = 6750;

    private readonly MemFlowOptions _options;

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

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public MemFlow()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a MemFlow model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the hidden and context width (128 in the paper; the matching
    /// features are twice that), <c>NumIterations</c> the number of decoder refinements (15 at inference in the paper).</param>
    public MemFlow(
        NeuralNetworkArchitecture<T> architecture,
        MemFlowOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new MemFlowOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        NumIterations = _options.NumIterations;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        var init = new TorchDefaultInitializationStrategy<T>(); // nn.Conv2d's own, as the reference decoder
        _featureEncoder = new MemFlowImageEncoder<T>(2 * _numFeatures, context: false);
        _contextEncoder = new MemFlowImageEncoder<T>(2 * _numFeatures, context: true);
        int corrPlanes = CorrelationLevels * (2 * CorrelationRadius + 1) * (2 * CorrelationRadius + 1);
        _attentionQueryKey = new ConvolutionalLayer<T>(2 * _numFeatures, 1, 1, 0, linear, init, biasMode: BiasMode.Never);
        _corr1 = new SuperKernelBlock<T>(corrPlanes, 256, SuperKernels);
        _corr2 = new SuperKernelBlock<T>(256, 192, SuperKernels);
        _flow1 = new ConvolutionalLayer<T>(128, 1, 1, 0, linear, init);
        _flow2 = new SuperKernelBlock<T>(128, 64, SuperKernels);
        _motion = new SuperKernelBlock<T>(64 + 192, MotionDim - 2, SuperKernels);
        _aggregateValue = new ConvolutionalLayer<T>(MotionDim, 1, 1, 0, linear, init, biasMode: BiasMode.Never);
        _aggregateGamma = FlowMatching<T>.ScalarHolder();
        _updater = new SuperKernelBlock<T>(_numFeatures + _numFeatures + MotionDim + MotionDim, _numFeatures, UpdaterKernels);
        _flowHead = new SuperKernelBlock<T>(_numFeatures, 2, SuperKernels);
        _maskHidden = new ConvolutionalLayer<T>(256, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>(), init);
        _maskOut = new ConvolutionalLayer<T>(UpsampleFactor * UpsampleFactor * 9, 1, 1, 0, linear, init);

        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override bool SupportsBatchedEstimateFlow => true;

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
        if (_shapesProbed) return;
        _shapesProbed = true;
        int saved = NumIterations;
        NumIterations = 1;
        // A shape probe must not train the context encoder's running statistics on zeros.
        foreach (var layer in Layers) layer.SetTrainingMode(false);
        try
        {
            _ = EstimateFlow(new Tensor<T>([1, _frameChannels, 64, 64]), new Tensor<T>([1, _frameChannels, 64, 64]));
        }
        catch
        {
            _shapesProbed = false;
            throw;
        }
        finally
        {
            NumIterations = saved;
            foreach (var layer in Layers) layer.SetTrainingMode(IsTrainingMode);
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
    /// The network on a batched pair [B, C, H, W], H and W multiples of 8: returns the last refinement of the flow,
    /// convex-upsampled to full resolution.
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
        var fmap1 = Engine.TensorNarrow(features, 0, 0, batch);
        var fmap2 = Engine.TensorNarrow(features, 0, batch, batch);
        var pyramid = FlowMatching<T>.CorrelationPyramid(fmap1, fmap2, CorrelationLevels);

        var net = Engine.Tanh(Engine.TensorNarrow(context, 1, 0, _numFeatures));
        var inp = Engine.ReLU(Engine.TensorNarrow(context, 1, _numFeatures, _numFeatures));
        int h = fmap1.Shape[2], w = fmap1.Shape[3];
        // match_memory at the start of a sequence: the memory holds the current frame's key and value, and the
        // softmax temperature grows with the memory's length, log_{train_avg_length}(memory tokens).
        var attention = FlowMatching<T>.ContextAttention(_attentionQueryKey, inp, _numFeatures,
            Math.Log(h * w) / Math.Log(TrainAverageLength));

        var flow = new Tensor<T>([batch, 2, h, w]);
        Tensor<T>? upsampled = null;
        for (int iter = 0; iter < NumIterations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var corr = FlowMatching<T>.CorrelationLookup(pyramid, flow, CorrelationRadius);

            // SKMotionEncoder6_Deep_nopool_res_Mem_skflow
            var cor = _corr2.Forward(FlowMatching<T>.Gelu(_corr1.Forward(corr)));
            var flo = _flow2.Forward(_flow1.Forward(flow));
            var motion = Engine.TensorConcatenate([_motion.Forward(Engine.TensorConcatenate([cor, flo], axis: 1)), flow], axis: 1);

            var global = Engine.TensorAdd(motion, Engine.TensorMultiply(
                FlowMatching<T>.Aggregate(_aggregateValue, attention, motion), FlowMatching<T>.Scalar(_aggregateGamma)));

            net = _updater.Forward(Engine.TensorConcatenate([net, inp, motion, global], axis: 1));
            var delta = _flowHead.Forward(net);
            var mask = Engine.TensorMultiplyScalar(_maskOut.Forward(_maskHidden.Forward(net)), NumOps.FromDouble(0.25));
            flow = Engine.TensorAdd(flow, delta);
            upsampled = FlowMatching<T>.ConvexUpsample(flow, mask, UpsampleFactor);
        }

        return upsampled ?? throw new InvalidOperationException("MemFlow needs at least one refinement iteration.");
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "MemFlow" },
                { "NumFeatures", _numFeatures },
                { "NumIterations", NumIterations }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
