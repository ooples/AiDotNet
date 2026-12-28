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
/// SKFlow selective kernel attention for efficient optical flow estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "SKFlow: Learning Optical Flow with Super Kernels" (Sun et al., 2022)</item>
/// </list></para>
/// <para><b>For Beginners:</b> SKFlow uses selective kernels that adapt their receptive field size based on local motion patterns. Different kernel sizes handle different motion scales automatically.</para>
/// <para>
/// SKFlow uses selective kernel attention mechanisms to efficiently capture multi-scale motion information for optical flow estimation.
/// </para>
/// <para>
/// <b>Architecture:</b> the published SKFlow decoder (<c>SKUpdateBlock6_Deep_nopoolres_AllDecoder</c>): RAFT's
/// all-pairs correlation pyramid (4 levels, radius 4) over 1/8-resolution features, GMA's global context attention,
/// the super-kernel motion encoder (<c>PCBlock4_Deep_nopool_res</c> blocks with depthwise kernels 1 and 15), the GMA
/// aggregation of motion features, the super-kernel updater (kernels 1 and 7), the super-kernel flow head and
/// RAFT's convex upsampler, repeated for <c>NumIterations</c> refinements. The feature and context encoders are
/// plain convolution stacks rather than the reference's normalized residual encoders, so the published checkpoints
/// do not load into it.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an SKFlow model for selective-kernel optical flow estimation
/// var skFlow = new SKFlow&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new SKFlow&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SKFlow: Learning Optical Flow with Super Kernels",
    "https://arxiv.org/abs/2205.14623",
    Year = 2022,
    Authors = "Shangkun Sun, Yuanqi Chen, Yu Zhu, Guodong Guo, Ge Li")]
public partial class SKFlow<T> : OpticalFlowBase<T>
{
    private const int UpsampleFactor = 8;
    private const int CorrelationLevels = 4;
    private const int CorrelationRadius = 4;
    private const int MotionDim = 128;
    private static readonly int[] SuperKernels = [1, 15];
    private static readonly int[] UpdaterKernels = [1, 7];

    private readonly SKFlowOptions _options;

    private readonly int _numFeatures;
    private readonly int _frameChannels;
    private readonly List<ConvolutionalLayer<T>> _featureEncoder = [];
    private readonly List<ConvolutionalLayer<T>> _contextEncoder = [];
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
    public SKFlow()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates an SKFlow model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the hidden and context width (128 in the paper; the matching
    /// features are twice that), <c>NumIterations</c> the number of recurrent refinements.</param>
    public SKFlow(
        NeuralNetworkArchitecture<T> architecture,
        SKFlowOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new SKFlowOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        NumIterations = _options.NumIterations;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        AddEncoder(_featureEncoder, 2 * _numFeatures);
        AddEncoder(_contextEncoder, 2 * _numFeatures);

        int corrPlanes = CorrelationLevels * (2 * CorrelationRadius + 1) * (2 * CorrelationRadius + 1);
        _attentionQueryKey = new ConvolutionalLayer<T>(2 * _numFeatures, 1, 1, 0,
            (IActivationFunction<T>)new IdentityActivation<T>(), biasMode: BiasMode.Never);
        _corr1 = new SuperKernelBlock<T>(corrPlanes, 256, SuperKernels);
        _corr2 = new SuperKernelBlock<T>(256, 192, SuperKernels);
        _flow1 = new ConvolutionalLayer<T>(128, 1, 1, 0, (IActivationFunction<T>)new IdentityActivation<T>());
        _flow2 = new SuperKernelBlock<T>(128, 64, SuperKernels);
        _motion = new SuperKernelBlock<T>(64 + 192, MotionDim - 2, SuperKernels);
        _aggregateValue = new ConvolutionalLayer<T>(MotionDim, 1, 1, 0,
            (IActivationFunction<T>)new IdentityActivation<T>(), biasMode: BiasMode.Never);
        _aggregateGamma = new DenseLayer<T>(1, (IActivationFunction<T>)new IdentityActivation<T>(), biasMode: BiasMode.Never);
        _updater = new SuperKernelBlock<T>(_numFeatures + _numFeatures + MotionDim + MotionDim, _numFeatures, UpdaterKernels);
        _flowHead = new SuperKernelBlock<T>(_numFeatures, 2, SuperKernels);
        _maskHidden = new ConvolutionalLayer<T>(256, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>());
        _maskOut = new ConvolutionalLayer<T>(UpsampleFactor * UpsampleFactor * 9, 1, 1, 0,
            (IActivationFunction<T>)new IdentityActivation<T>());

        InitializeLayers();
    }

    private static void AddEncoder(List<ConvolutionalLayer<T>> encoder, int outputs)
    {
        encoder.Add(new ConvolutionalLayer<T>(64, 7, 2, 3, (IActivationFunction<T>)new ReLUActivation<T>()));
        encoder.Add(new ConvolutionalLayer<T>(64, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>()));
        encoder.Add(new ConvolutionalLayer<T>(96, 3, 2, 1, (IActivationFunction<T>)new ReLUActivation<T>()));
        encoder.Add(new ConvolutionalLayer<T>(128, 3, 2, 1, (IActivationFunction<T>)new ReLUActivation<T>()));
        encoder.Add(new ConvolutionalLayer<T>(outputs, 1, 1, 0, (IActivationFunction<T>)new IdentityActivation<T>()));
    }

    /// <inheritdoc/>
    protected override bool SupportsBatchedEstimateFlow => true;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => EstimateFlowFromStackedPair(input);

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();
        foreach (var layer in _featureEncoder) Layers.Add(layer);
        foreach (var layer in _contextEncoder) Layers.Add(layer);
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
        try
        {
            _ = EstimateFlow(new Tensor<T>([1, _frameChannels, 64, 64]), new Tensor<T>([1, _frameChannels, 64, 64]));
        }
        catch
        {
            _shapesProbed = false;
            throw;
        }
        finally { NumIterations = saved; }

        // GMA initializes the aggregation gate to zero, so training starts from the local motion features.
        _aggregateGamma.SetParameters(new Vector<T>(1));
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
    /// Estimates the flow from <paramref name="frame0"/> to <paramref name="frame1"/> ([C, H, W] or [B, C, H, W],
    /// H and W multiples of 8) and returns the last refinement, convex-upsampled to full resolution.
    /// </summary>
    private Tensor<T> EstimateDivisibleFlow(Tensor<T> frame0, Tensor<T> frame1)
    {
        bool unbatched = frame0.Rank == 3;
        if (unbatched)
        {
            frame0 = Engine.Reshape(frame0, [1, frame0.Shape[0], frame0.Shape[1], frame0.Shape[2]]);
            frame1 = Engine.Reshape(frame1, [1, frame1.Shape[0], frame1.Shape[1], frame1.Shape[2]]);
        }

        int batch = frame0.Shape[0];
        var features = Engine.TensorConcatenate([frame0, frame1], axis: 0);
        foreach (var conv in _featureEncoder) features = conv.Forward(features);
        var fmap1 = Engine.TensorNarrow(features, 0, 0, batch);
        var fmap2 = Engine.TensorNarrow(features, 0, batch, batch);
        var pyramid = FlowMatching<T>.CorrelationPyramid(fmap1, fmap2, CorrelationLevels);

        var context = frame0;
        foreach (var conv in _contextEncoder) context = conv.Forward(context);
        var net = Engine.Tanh(Engine.TensorNarrow(context, 1, 0, _numFeatures));
        var inp = Engine.ReLU(Engine.TensorNarrow(context, 1, _numFeatures, _numFeatures));
        var attention = ContextAttention(inp);

        int h = fmap1.Shape[2], w = fmap1.Shape[3];
        var flow = new Tensor<T>([batch, 2, h, w]);
        Tensor<T>? upsampled = null;
        for (int iter = 0; iter < NumIterations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var corr = FlowMatching<T>.CorrelationLookup(pyramid, flow, CorrelationRadius);

            // SKMotionEncoder6_Deep_nopool_res
            var cor = _corr2.Forward(FlowMatching<T>.Gelu(_corr1.Forward(corr)));
            var flo = _flow2.Forward(_flow1.Forward(flow));
            var motion = Engine.TensorConcatenate([_motion.Forward(Engine.TensorConcatenate([cor, flo], axis: 1)), flow], axis: 1);

            // GMA Aggregate: motion + gamma * attention-weighted motion values.
            var global = Engine.TensorAdd(motion, Engine.TensorMultiply(
                Aggregate(attention, motion),
                Engine.Reshape(_aggregateGamma.Forward(Tensor<T>.CreateDefault([1, 1], NumOps.One)), [1, 1, 1, 1])));

            net = _updater.Forward(Engine.TensorConcatenate([net, inp, motion, global], axis: 1));
            var delta = _flowHead.Forward(net);
            var mask = Engine.TensorMultiplyScalar(_maskOut.Forward(_maskHidden.Forward(net)), NumOps.FromDouble(0.25));
            flow = Engine.TensorAdd(flow, delta);
            upsampled = FlowMatching<T>.ConvexUpsample(flow, mask, UpsampleFactor);
        }

        if (upsampled is null)
            throw new InvalidOperationException("SKFlow needs at least one refinement iteration.");
        return unbatched
            ? Engine.Reshape(upsampled, [upsampled.Shape[1], upsampled.Shape[2], upsampled.Shape[3]])
            : upsampled;
    }

    /// <summary>GMA's content-only <c>Attention</c> over the context features (one head): softmax(q k^T / sqrt(d)).</summary>
    private Tensor<T> ContextAttention(Tensor<T> inp)
    {
        int b = inp.Shape[0], h = inp.Shape[2], w = inp.Shape[3];
        int n = h * w;
        var qk = _attentionQueryKey.Forward(inp);
        var q = Engine.TensorPermute(Engine.Reshape(Engine.TensorNarrow(qk, 1, 0, _numFeatures), [b, _numFeatures, n]), [0, 2, 1]).Contiguous();
        var k = Engine.Reshape(Engine.TensorNarrow(qk, 1, _numFeatures, _numFeatures), [b, _numFeatures, n]);
        q = Engine.TensorMultiplyScalar(q, NumOps.FromDouble(1.0 / Math.Sqrt(_numFeatures)));
        return Engine.Softmax(Engine.BatchMatMul(q, k.Contiguous()), axis: -1);              // [B, N, N]
    }

    /// <summary>GMA's <c>Aggregate</c> without the residual: attention-weighted <c>to_v</c> values, [B, 128, H, W].</summary>
    private Tensor<T> Aggregate(Tensor<T> attention, Tensor<T> motion)
    {
        int b = motion.Shape[0], h = motion.Shape[2], w = motion.Shape[3];
        int n = h * w;
        var v = Engine.TensorPermute(Engine.Reshape(_aggregateValue.Forward(motion), [b, MotionDim, n]), [0, 2, 1]).Contiguous();
        var output = Engine.BatchMatMul(attention, v);                                         // [B, N, 128]
        return Engine.Reshape(Engine.TensorPermute(output, [0, 2, 1]).Contiguous(), [b, MotionDim, h, w]);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "SKFlow" },
                { "NumFeatures", _numFeatures },
                { "NumIterations", NumIterations }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}

/// <summary>
/// SKFlow's <c>PCBlock4_Deep_nopool_res</c> super-kernel block: <c>x = gelu(x + ffn1(x))</c>, then for each kernel
/// size <c>x = gelu(x + depthwise_k(x))</c>, then <c>x = gelu(x + pw(x))</c>, then <c>ffn2(x)</c>; both feed-forward
/// parts are 1x1 convs through 1.5x the input width with a GELU between them.
/// </summary>
internal sealed class SuperKernelBlock<T> : ILayerAliasOwner<T>
{
    /// <summary>
    /// Repoints this helper's layer references at a deserialize's or clone's replacement layers, so the restored model
    /// runs its trained layers rather than the constructor's.
    /// </summary>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.Rebind(this, previousLayers, replacementLayers);

    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly ConvolutionalLayer<T> _ffn1a, _ffn1b, _pointwise, _ffn2a, _ffn2b;
    private readonly List<ConvolutionalLayer<T>> _depthwise = [];

    internal SuperKernelBlock(int inputs, int outputs, int[] kernels)
    {
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        var init = new TorchDefaultInitializationStrategy<T>();
        int hidden = (int)(1.5 * inputs);
        _ffn1a = new ConvolutionalLayer<T>(hidden, 1, 1, 0, linear, init);
        _ffn1b = new ConvolutionalLayer<T>(inputs, 1, 1, 0, linear, init);
        foreach (int k in kernels)
            _depthwise.Add(new ConvolutionalLayer<T>(inputs, k, 1, k / 2, linear, init, groups: inputs));
        _pointwise = new ConvolutionalLayer<T>(inputs, 1, 1, 0, linear, init);
        _ffn2a = new ConvolutionalLayer<T>(hidden, 1, 1, 0, linear, init);
        _ffn2b = new ConvolutionalLayer<T>(outputs, 1, 1, 0, linear, init);
    }

    /// <summary>Parameter order as the reference declares them: the depthwise convs, ffn1 (two convs), pw, ffn2.</summary>
    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            foreach (var conv in _depthwise) yield return conv;
            yield return _ffn1a;
            yield return _ffn1b;
            yield return _pointwise;
            yield return _ffn2a;
            yield return _ffn2b;
        }
    }

    internal Tensor<T> Forward(Tensor<T> x)
    {
        x = FlowMatching<T>.Gelu(Engine.TensorAdd(x, _ffn1b.Forward(FlowMatching<T>.Gelu(_ffn1a.Forward(x)))));
        foreach (var conv in _depthwise)
            x = FlowMatching<T>.Gelu(Engine.TensorAdd(x, conv.Forward(x)));
        x = FlowMatching<T>.Gelu(Engine.TensorAdd(x, _pointwise.Forward(x)));
        return _ffn2b.Forward(FlowMatching<T>.Gelu(_ffn2a.Forward(x)));
    }
}
