using AiDotNet.ActivationFunctions;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Motion;

/// <summary>
/// NeuFlow v2 high-efficiency optical flow on edge devices.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "NeuFlow v2: Push High-Efficiency Optical Flow To the Limit" (Zhang et al., 2024)</item>
/// </list></para>
/// <para><b>For Beginners:</b> NeuFlow V2 is a fast, lightweight optical flow estimator designed for real-time applications. It achieves good accuracy with significantly reduced computation compared to transformer-based methods.</para>
/// <para>
/// NeuFlow v2 achieves high-efficiency optical flow estimation suitable for edge devices through a lightweight backbone and optimized inference.
/// </para>
/// <para>
/// <b>Architecture:</b> the published NeuFlow v2 forward: the multi-scale CNN backbone (avg-pooled image pyramid,
/// conv-BatchNorm-LeakyReLU blocks, 1/16 features with a centered position grid), two cross-attention layers with
/// BatchNorm over the 1/16 features, global matching <c>softmax(F0 F1^T / sqrt(C)) G - G</c> at 1/16, one
/// refinement with a radius-4 correlation lookup, nearest upsampling to 1/8 where the features and context are
/// merged, <c>NumIterations</c> 1/8-scale refinements, and convex upsampling by 8 guided by full-resolution features
/// of frame 1. Widths follow <c>NumFeatures</c> (128 in the paper, contexts half of it).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a NeuFlow V2 model for efficient edge-device optical flow
/// var neuFlow = new NeuFlowV2&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new NeuFlowV2&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Title corrected to the published form; the arXiv id was already right.
[ResearchPaper("NeuFlow v2: Push High-Efficiency Optical Flow To the Limit",
    "https://arxiv.org/abs/2408.10161",
    Year = 2024,
    Authors = "Zhiyong Zhang, Anurag Ranjan, Huaizu Jiang")]
public partial class NeuFlowV2<T> : OpticalFlowBase<T>
{
    private const int Radius = 4;
    private const int InterDimS16 = 128;
    private const int InterDimS8 = 96;
    private const int AttentionLayers = 2;

    private readonly NeuFlowV2Options _options;

    private readonly int _numFeatures;
    private readonly int _numLayers;
    private readonly int _contextDim;
    private readonly int _frameChannels;

    private readonly NeuFlowConvBlock<T> _block8a, _block8b, _blockCat8, _block16a, _block8To16, _blockCat16;
    private readonly LayerAliasOwnerList<MatchingTransformerLayer<T>, T> _crossAttention = new();
    private readonly BatchNormalizationLayer<T> _attentionNorm;
    private readonly ConvolutionalLayer<T> _mergeS8a, _mergeS8b;
    private readonly BatchNormalizationLayer<T> _mergeS8Norm;
    private readonly ConvolutionalLayer<T> _contextMergeS8a, _contextMergeS8b;
    private readonly BatchNormalizationLayer<T> _contextMergeS8Norm;
    private readonly NeuFlowRefine<T> _refineS16, _refineS8;
    private readonly NeuFlowConvBlock<T> _convS1;
    private readonly ConvolutionalLayer<T> _upsample1, _upsample2, _upsample3;
    private bool _shapesProbed;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public NeuFlowV2()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a NeuFlow v2 model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the matching feature width (128 in the paper; the context and
    /// iteration-context widths are half of it), <c>NumLayers</c> the number of 3x3 layers in each refinement
    /// network (5), <c>NumIterations</c> the number of 1/8-scale refinements (8).</param>
    public NeuFlowV2(
        NeuralNetworkArchitecture<T> architecture,
        NeuFlowV2Options? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new NeuFlowV2Options();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        _numLayers = _options.NumLayers;
        NumIterations = _options.NumIterations;
        _contextDim = _numFeatures / 2;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        int f = _numFeatures, c = _contextDim;
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();

        // backbone_v7.CNNEncoder
        _block8a = new NeuFlowConvBlock<T>(2 * f, 8, 4, 2);
        _block8b = new NeuFlowConvBlock<T>(f, 6, 2, 2);
        _blockCat8 = new NeuFlowConvBlock<T>(f + c, 3, 1, 1);
        _block16a = new NeuFlowConvBlock<T>(f, 6, 2, 2);
        _block8To16 = new NeuFlowConvBlock<T>(f, 6, 2, 2);
        _blockCat16 = new NeuFlowConvBlock<T>(f + c - 2, 3, 1, 1);

        for (int i = 0; i < AttentionLayers; i++)
            _crossAttention.Add(new MatchingTransformerLayer<T>(f + c, true, ffnExpansion: 1, projectionBias: true));
        _attentionNorm = new BatchNormalizationLayer<T>(f + c, 1e-5);

        _mergeS8a = new ConvolutionalLayer<T>(f, 3, 1, 1, linear, biasMode: BiasMode.Never);
        _mergeS8b = new ConvolutionalLayer<T>(f, 3, 1, 1, linear, biasMode: BiasMode.Never);
        _mergeS8Norm = new BatchNormalizationLayer<T>(f, 1e-5);
        _contextMergeS8a = new ConvolutionalLayer<T>(c, 3, 1, 1, linear, biasMode: BiasMode.Never);
        _contextMergeS8b = new ConvolutionalLayer<T>(c, 3, 1, 1, linear, biasMode: BiasMode.Never);
        _contextMergeS8Norm = new BatchNormalizationLayer<T>(c, 1e-5);

        _refineS16 = new NeuFlowRefine<T>(c, c, _numLayers, InterDimS16);
        _refineS8 = new NeuFlowRefine<T>(c, c, _numLayers, InterDimS8);

        _convS1 = new NeuFlowConvBlock<T>(f, 8, 8, 0);
        _upsample1 = new ConvolutionalLayer<T>(256, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>());
        _upsample2 = new ConvolutionalLayer<T>(512, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>());
        _upsample3 = new ConvolutionalLayer<T>(8 * 8 * 9, 1, 1, 0, linear);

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
        foreach (var block in new[] { _block8a, _block8b, _blockCat8, _block16a, _block8To16, _blockCat16 })
            foreach (var layer in block.Layers) Layers.Add(layer);
        foreach (var attention in _crossAttention)
            foreach (var layer in attention.Layers) Layers.Add(layer);
        Layers.Add(_attentionNorm);
        Layers.Add(_mergeS8a);
        Layers.Add(_mergeS8b);
        Layers.Add(_mergeS8Norm);
        Layers.Add(_contextMergeS8a);
        Layers.Add(_contextMergeS8b);
        Layers.Add(_contextMergeS8Norm);
        foreach (var layer in _refineS16.Layers) Layers.Add(layer);
        foreach (var layer in _refineS8.Layers) Layers.Add(layer);
        foreach (var layer in _convS1.Layers) Layers.Add(layer);
        Layers.Add(_upsample1);
        Layers.Add(_upsample2);
        Layers.Add(_upsample3);
    }

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes()
    {
        if (_shapesProbed) return;
        _shapesProbed = true;
        int saved = NumIterations;
        NumIterations = 1;
        // The probe sizes the lazy layers on zeros; in inference mode it leaves the BatchNorm running statistics
        // untouched (in training mode it would fold the zero batch into them).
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
    /// <remarks>Any height and width: the frames are padded to multiples of 16 (the reference InputPadder) and the flow is
    /// cropped back to the input's size.</remarks>
    public override Tensor<T> EstimateFlow(Tensor<T> frame0, Tensor<T> frame1)
        => EstimatePaddedFlow(frame0, frame1, 16, EstimateDivisibleFlow);

    /// <summary>
    /// Estimates the flow from <paramref name="frame0"/> to <paramref name="frame1"/> ([C, H, W] or [B, C, H, W],
    /// H and W multiples of 16): global matching at 1/16 refined once, then <c>NumIterations</c> refinements at 1/8
    /// over merged features, convex-upsampled by 8 with full-resolution guidance.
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
        int f = _numFeatures, c = _contextDim;
        var (s16, s8) = Backbone(Engine.TensorConcatenate([frame0, frame1], axis: 0));

        // FeatureAttention: cross-attention layers over the pair, then BatchNorm.
        int h16 = s16.Shape[2], w16 = s16.Shape[3], d16 = s16.Shape[1];
        var tokens = Engine.TensorPermute(Engine.Reshape(s16, [2 * batch, d16, h16 * w16]), [0, 2, 1]).Contiguous();
        var swapped = Swap(tokens, batch);
        foreach (var layer in _crossAttention)
        {
            tokens = layer.Forward(tokens, swapped);
            swapped = Swap(tokens, batch);
        }
        s16 = _attentionNorm.Forward(Engine.Reshape(Engine.TensorPermute(tokens, [0, 2, 1]).Contiguous(), [2 * batch, d16, h16, w16]));

        var context16 = Engine.ReLU(Engine.TensorNarrow(Engine.TensorNarrow(s16, 1, 0, c), 0, 0, batch));
        var features16 = Engine.TensorNarrow(s16, 1, c, f);
        var context8 = Engine.ReLU(Engine.TensorNarrow(Engine.TensorNarrow(s8, 1, 0, c), 0, 0, batch));
        var features8 = Engine.TensorNarrow(s8, 1, c, f);

        var feature0s16 = Engine.TensorNarrow(features16, 0, 0, batch);
        var feature1s16 = Engine.TensorNarrow(features16, 0, batch, batch);
        var flow = FlowMatching<T>.GlobalCorrelationSoftmax(feature0s16, feature1s16);
        var pyramid16 = FlowMatching<T>.CorrelationPyramid(feature0s16, feature1s16, 1);
        var iterContext = new Tensor<T>([batch, c, h16, w16]);
        (iterContext, var delta16) = _refineS16.Forward(FlowMatching<T>.CorrelationLookup(pyramid16, flow, Radius), context16, iterContext, flow);
        flow = Engine.TensorAdd(flow, delta16);

        int h8 = 2 * h16, w8 = 2 * w16;
        flow = Engine.TensorMultiplyScalar(Nearest(flow, h8, w8), NumOps.FromDouble(2.0));
        var merged = Engine.TensorConcatenate([features8, Nearest(features16, h8, w8)], axis: 1);
        features8 = _mergeS8Norm.Forward(_mergeS8b.Forward(FlowMatching<T>.Gelu(_mergeS8a.Forward(merged))));
        var pyramid8 = FlowMatching<T>.CorrelationPyramid(
            Engine.TensorNarrow(features8, 0, 0, batch), Engine.TensorNarrow(features8, 0, batch, batch), 1);
        var contextMerged = Engine.TensorConcatenate([context8, Nearest(context16, h8, w8)], axis: 1);
        context8 = _contextMergeS8Norm.Forward(_contextMergeS8b.Forward(FlowMatching<T>.Gelu(_contextMergeS8a.Forward(contextMerged))));

        iterContext = new Tensor<T>([batch, c, h8, w8]);
        for (int iter = 0; iter < NumIterations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            (iterContext, var delta) = _refineS8.Forward(FlowMatching<T>.CorrelationLookup(pyramid8, flow, Radius), context8, iterContext, flow);
            flow = Engine.TensorAdd(flow, delta);
        }

        // UpSample: the mask reads the full-resolution guidance features and the 1/8 flow; output x 8.
        var guidance = _convS1.Forward(frame0);
        var mask = _upsample3.Forward(_upsample2.Forward(_upsample1.Forward(Engine.TensorConcatenate([flow, guidance], axis: 1))));
        var upsampled = FlowMatching<T>.ConvexUpsample(flow, mask, 8);

        return unbatched
            ? Engine.Reshape(upsampled, [upsampled.Shape[1], upsampled.Shape[2], upsampled.Shape[3]])
            : upsampled;
    }

    private (Tensor<T> S16, Tensor<T> S8) Backbone(Tensor<T> images)
    {
        var img = Engine.AvgPool2D(images, 2, 2, 0);
        var x8 = _block8a.Forward(img);
        img = Engine.AvgPool2D(img, 2, 2, 0);
        var x8b = _block8b.Forward(img);
        x8 = _blockCat8.Forward(Engine.TensorConcatenate([x8, x8b], axis: 1));
        img = Engine.AvgPool2D(img, 2, 2, 0);
        var x16 = _block16a.Forward(img);
        var x16b = _block8To16.Forward(x8);
        x16 = _blockCat16.Forward(Engine.TensorConcatenate([x16, x16b], axis: 1));

        // init_pos: (y - H/2, x - W/2), y channel first.
        int n = x16.Shape[0], h = x16.Shape[2], w = x16.Shape[3];
        var pos = new double[2 * h * w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                pos[y * w + x] = y - h / 2.0;
                pos[h * w + y * w + x] = x - w / 2.0;
            }
        var position = Engine.TensorBroadcastTo(new Tensor<double>(pos, [1, 2, h, w]).Cast<T>(), [n, 2, h, w]);
        return (Engine.TensorConcatenate([x16, position], axis: 1), x8);
    }

    private Tensor<T> Swap(Tensor<T> tokens, int batch)
        => Engine.TensorConcatenate([Engine.TensorNarrow(tokens, 0, batch, batch), Engine.TensorNarrow(tokens, 0, 0, batch)], axis: 0);

    private Tensor<T> Nearest(Tensor<T> x, int height, int width)
        => Engine.Interpolate(x, new[] { height, width }, InterpolateMode.Nearest);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "NeuFlowV2" },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _numLayers },
                { "NumIterations", NumIterations }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}

/// <summary>NeuFlow v2's backbone <c>ConvBlock</c>: conv (no bias), BatchNorm, LeakyReLU(0.1), 3x3 conv, BatchNorm, LeakyReLU.</summary>
internal sealed class NeuFlowConvBlock<T> : ILayerAliasOwner<T>
{
    /// <summary>
    /// Repoints this helper's layer references at a deserialize's or clone's replacement layers, so the restored model
    /// runs its trained layers rather than the constructor's.
    /// </summary>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.Rebind(this, previousLayers, replacementLayers);

    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly ConvolutionalLayer<T> _conv1, _conv2;
    private readonly BatchNormalizationLayer<T> _norm1, _norm2;

    internal NeuFlowConvBlock(int outputs, int kernel, int stride, int padding)
    {
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        _conv1 = new ConvolutionalLayer<T>(outputs, kernel, stride, padding, linear, biasMode: BiasMode.Never);
        _conv2 = new ConvolutionalLayer<T>(outputs, 3, 1, 1, linear, biasMode: BiasMode.Never);
        _norm1 = new BatchNormalizationLayer<T>(outputs, 1e-5);
        _norm2 = new BatchNormalizationLayer<T>(outputs, 1e-5);
    }

    /// <summary>Parameter order as declared: conv1, conv2, norm1, norm2.</summary>
    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            yield return _conv1;
            yield return _conv2;
            yield return _norm1;
            yield return _norm2;
        }
    }

    internal Tensor<T> Forward(Tensor<T> x)
    {
        x = Engine.LeakyReLU(_norm1.Forward(_conv1.Forward(x)), NumOps.FromDouble(0.1));
        return Engine.LeakyReLU(_norm2.Forward(_conv2.Forward(x)), NumOps.FromDouble(0.1));
    }
}

/// <summary>
/// NeuFlow v2's <c>Refine</c>: over <c>[corr, context, iter_context, flow, radius]</c>, two LeakyReLU 3x3 convs, then
/// <c>num_layers</c> more, then a 3x3 conv whose first two channels are the flow update and the rest, through
/// Hardtanh(-4, 4), the next iteration context.
/// </summary>
internal sealed class NeuFlowRefine<T> : ILayerAliasOwner<T>
{
    /// <summary>
    /// Repoints this helper's layer references at a deserialize's or clone's replacement layers, so the restored model
    /// runs its trained layers rather than the constructor's.
    /// </summary>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.Rebind(this, previousLayers, replacementLayers);

    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _iterContextDim;
    private readonly ConvolutionalLayer<T> _conv1, _conv2, _conv3;
    private readonly List<ConvolutionalLayer<T>> _convLayers = [];

    internal NeuFlowRefine(int contextDim, int iterContextDim, int numLayers, int interDim)
    {
        _iterContextDim = iterContextDim;
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        _conv1 = new ConvolutionalLayer<T>(contextDim + iterContextDim, 3, 1, 1, linear, biasMode: BiasMode.Never);
        _conv2 = new ConvolutionalLayer<T>(interDim, 3, 1, 1, linear, biasMode: BiasMode.Never);
        for (int i = 0; i < numLayers; i++)
            _convLayers.Add(new ConvolutionalLayer<T>(interDim, 3, 1, 1, linear, biasMode: BiasMode.Never));
        _conv3 = new ConvolutionalLayer<T>(iterContextDim + 2, 3, 1, 1, linear, biasMode: BiasMode.Always);
    }

    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            yield return _conv1;
            yield return _conv2;
            foreach (var conv in _convLayers) yield return conv;
            yield return _conv3;
        }
    }

    internal (Tensor<T> IterContext, Tensor<T> DeltaFlow) Forward(Tensor<T> corrs, Tensor<T> context, Tensor<T> iterContext, Tensor<T> flow)
    {
        int b = flow.Shape[0], h = flow.Shape[2], w = flow.Shape[3];
        var radius = Tensor<T>.CreateDefault([b, 1, h, w], NumOps.FromDouble(4.0));
        var slope = NumOps.FromDouble(0.1);
        var x = Engine.TensorConcatenate([corrs, context, iterContext, flow, radius], axis: 1);
        x = Engine.LeakyReLU(_conv1.Forward(x), slope);
        x = Engine.LeakyReLU(_conv2.Forward(x), slope);
        foreach (var conv in _convLayers) x = Engine.LeakyReLU(conv.Forward(x), slope);
        x = _conv3.Forward(x);
        var next = Engine.TensorClamp(Engine.TensorNarrow(x, 1, 2, _iterContextDim), NumOps.FromDouble(-4.0), NumOps.FromDouble(4.0));
        return (next, Engine.TensorNarrow(x, 1, 0, 2));
    }
}
