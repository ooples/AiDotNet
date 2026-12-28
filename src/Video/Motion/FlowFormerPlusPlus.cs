using AiDotNet.Initialization;
using AiDotNet.ActivationFunctions;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Motion;

/// <summary>
/// FlowFormer++ masked cost volume autoencoding with tile-based high-resolution flow.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "FlowFormer++: Masked Cost Volume Autoencoding for Pretraining Optical Flow Estimation" (Shi et al., 2023)</item>
/// </list></para>
/// <para><b>For Beginners:</b> FlowFormer++ improves on FlowFormer with enhanced cost volume processing and better handling of occlusions. It achieves state-of-the-art accuracy on optical flow benchmarks.</para>
/// <para>
/// FlowFormer++ extends FlowFormer with masked cost volume autoencoding pretraining and tile-based processing for high-resolution optical flow.
/// </para>
/// <para>
/// <b>Architecture:</b> the published FlowFormer++ network (<c>PerCostFormer3</c>, FlyingThings configuration):
/// the unscaled all-pairs cost volume of 1/8-resolution features; every cost map is cut into 8x8 patches
/// (<c>PatchEmbed</c>: three 6x6 stride-2 convolutions, a coordinate FFN with FlowFormer's linear sine encoding
/// and LayerNorm) and summarized by 8 learned latent tokens through 8-head cross-attention; <c>NumLayers</c>
/// encoder layers (3) each run self-attention over a pixel's tokens and a twins pair over each token map
/// (locally grouped 7x7 windows, then global attention with stride-4 key and value reductions), both with the
/// context features in their queries and keys; the cost memory is added back to its input. The decoder queries the
/// memory for every pixel from its local 9x9 cost window and position (8-head cross-attention), feeds that with
/// the window to RAFT's motion encoder, GMA's global aggregation and a separable ConvGRU, and convex-upsamples
/// the flow, for <c>NumIterations</c> refinements (12). Independent Twins-SVT-Large backbones supply
/// feature and context maps at stride 8. Inputs are padded to a multiple of 8. The inference network omits
/// tiling and masked cost-volume pretraining heads. Importing upstream checkpoints requires weight conversion.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FlowFormer++ model for high-resolution optical flow
/// var flowFormerPP = new FlowFormerPlusPlus&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new FlowFormerPlusPlus&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FlowFormer++: Masked Cost Volume Autoencoding for Pretraining Optical Flow Estimation",
    "https://arxiv.org/abs/2303.01237",
    Year = 2023,
    Authors = "Xiaoyu Shi, Zhaoyang Huang, Dasong Li, Manyuan Zhang, Ka Chun Cheung, Simon See, Hongwei Qin, Jifeng Dai, Hongsheng Li")]
public partial class FlowFormerPlusPlus<T> : OpticalFlowBase<T>
{
    private const int UpsampleFactor = 8;
    private const int LookupRadius = 4;
    private const int PatchSize = 8;
    private const int Heads = 8;
    private const int LatentTokens = 8;      // cost_latent_token_num
    private const int CostLatentDim = 128;   // cost_latent_dim
    private const int PatchDim = 64;         // cost_latent_input_dim (the patch tokens are 2x that with the coordinates)
    private const int ContextQkDim = 64;     // vert_c_dim
    private const int QueryDim = 64;         // query_latent_dim
    private const int MotionDim = 128;
    private const int LocalWindow = 7;
    private const int SubSample = 4;

    private readonly FlowFormerPlusPlusOptions _options;
    private readonly int _numFeatures;
    private readonly int _contextDim;
    private readonly int _encoderDepth;
    private readonly int _frameChannels;

    private readonly FlowImageEncoder<T> _featureEncoder;
    private readonly FlowImageEncoder<T> _contextEncoder;
    private readonly ConvolutionalLayer<T> _patch1, _patch2, _patch3, _patchFfn1, _patchFfn2;
    private readonly LayerNormalizationLayer<T> _patchNorm;
    private readonly DenseLayer<T> _latentTokens;
    private readonly TokenCrossAttention<T> _inputAttention;
    private readonly List<(TokenCrossAttention<T> Self, TwinsContextBlock<T> Local, TwinsContextBlock<T> Global)> _encoderLayers = [];
    private readonly ConvolutionalLayer<T> _queryEncoder1, _queryEncoder2, _contextProjection;
    private readonly TokenCrossAttention<T> _decoderAttention;
    private readonly ConvolutionalLayer<T> _attentionQueryKey;
    private readonly ConvolutionalLayer<T> _convc1, _convc2, _convf1, _convf2, _motionConv;
    private readonly ConvolutionalLayer<T> _aggregateValue;
    private readonly DenseLayer<T> _aggregateGamma;
    private readonly Conv2DLayer<T>[] _gru;
    private readonly ConvolutionalLayer<T> _flowHead1, _flowHead2, _maskHidden, _maskOut;
    private bool _shapesProbed;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public FlowFormerPlusPlus()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a FlowFormer++ model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the decoder's hidden width (128 in the paper; the image features
    /// and context are twice that), <c>NumLayers</c> the cost encoder depth (3), <c>NumIterations</c> the decoder
    /// refinements (12).</param>
    public FlowFormerPlusPlus(
        NeuralNetworkArchitecture<T> architecture,
        FlowFormerPlusPlusOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new FlowFormerPlusPlusOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        _contextDim = 2 * _numFeatures;
        _encoderDepth = _options.NumLayers;
        NumIterations = _options.NumIterations;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        // PyTorch's default initialization, as the published modules keep; the unscaled cost volume needs its small weights.
        var init = new TorchDefaultInitializationStrategy<T>();
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        var relu = (IActivationFunction<T>)new ReLUActivation<T>();
        _featureEncoder = new TwinsFlowImageEncoder<T>(_numFeatures);
        _contextEncoder = new TwinsFlowImageEncoder<T>(_numFeatures);

        // PatchEmbed('single', patch 8): three 6x6 stride-2 convolutions, then the coordinate FFN and LayerNorm.
        _patch1 = new ConvolutionalLayer<T>(PatchDim / 4, 6, 2, 2, relu, init);
        _patch2 = new ConvolutionalLayer<T>(PatchDim / 2, 6, 2, 2, relu, init);
        _patch3 = new ConvolutionalLayer<T>(PatchDim, 6, 2, 2, linear, init);
        _patchFfn1 = new ConvolutionalLayer<T>(PatchDim + 64, 1, 1, 0, relu, init);
        _patchFfn2 = new ConvolutionalLayer<T>(PatchDim + 64, 1, 1, 0, linear, init);
        _patchNorm = new LayerNormalizationLayer<T>(PatchDim + 64, 1e-5);
        _latentTokens = FlowMatching<T>.Linear(CostLatentDim, init: new NormalInitializationStrategy<T>(0.0, 1.0)); // torch.randn
        _inputAttention = new TokenCrossAttention<T>(CostLatentDim, CostLatentDim, Heads);
        for (int i = 0; i < _encoderDepth; i++)
        {
            _encoderLayers.Add((
                new TokenCrossAttention<T>(CostLatentDim, CostLatentDim, Heads),
                new TwinsContextBlock<T>(CostLatentDim, ContextQkDim, Heads, LocalWindow, isGlobal: false),
                new TwinsContextBlock<T>(CostLatentDim, ContextQkDim, Heads, SubSample, isGlobal: true)));
        }

        _queryEncoder1 = new ConvolutionalLayer<T>(QueryDim, 1, 1, 0, linear, init);
        _queryEncoder2 = new ConvolutionalLayer<T>(QueryDim, 1, 1, 0, linear, init);
        _contextProjection = new ConvolutionalLayer<T>(2 * _numFeatures, 1, 1, 0, linear, init);
        _decoderAttention = new TokenCrossAttention<T>(QueryDim, QueryDim, Heads);
        _attentionQueryKey = new ConvolutionalLayer<T>(2 * _numFeatures, 1, 1, 0, linear, init, biasMode: BiasMode.Never);
        _convc1 = new ConvolutionalLayer<T>(256, 1, 1, 0, relu, init);
        _convc2 = new ConvolutionalLayer<T>(192, 3, 1, 1, relu, init);
        _convf1 = new ConvolutionalLayer<T>(128, 7, 1, 3, relu, init);
        _convf2 = new ConvolutionalLayer<T>(64, 3, 1, 1, relu, init);
        _motionConv = new ConvolutionalLayer<T>(MotionDim - 2, 3, 1, 1, relu, init);
        _aggregateValue = new ConvolutionalLayer<T>(MotionDim, 1, 1, 0, linear, init, biasMode: BiasMode.Never);
        _aggregateGamma = FlowMatching<T>.ScalarHolder();
        int gruIn = _numFeatures + _numFeatures + MotionDim + MotionDim;
        _gru =
        [
            new Conv2DLayer<T>(gruIn, _numFeatures, 1, 5, 1, 1, 0, 2),
            new Conv2DLayer<T>(gruIn, _numFeatures, 1, 5, 1, 1, 0, 2),
            new Conv2DLayer<T>(gruIn, _numFeatures, 1, 5, 1, 1, 0, 2),
            new Conv2DLayer<T>(gruIn, _numFeatures, 5, 1, 1, 1, 2, 0),
            new Conv2DLayer<T>(gruIn, _numFeatures, 5, 1, 1, 1, 2, 0),
            new Conv2DLayer<T>(gruIn, _numFeatures, 5, 1, 1, 1, 2, 0),
        ];
        _flowHead1 = new ConvolutionalLayer<T>(256, 3, 1, 1, relu, init);
        _flowHead2 = new ConvolutionalLayer<T>(2, 3, 1, 1, linear, init);
        _maskHidden = new ConvolutionalLayer<T>(256, 3, 1, 1, relu, init);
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
        Layers.Add(_patch1);
        Layers.Add(_patch2);
        Layers.Add(_patch3);
        Layers.Add(_patchFfn1);
        Layers.Add(_patchFfn2);
        Layers.Add(_patchNorm);
        Layers.Add(_latentTokens);
        foreach (var layer in _inputAttention.Layers) Layers.Add(layer);
        foreach (var (self, local, global) in _encoderLayers)
        {
            foreach (var layer in self.Layers) Layers.Add(layer);
            foreach (var layer in local.Layers) Layers.Add(layer);
            foreach (var layer in global.Layers) Layers.Add(layer);
        }
        Layers.Add(_queryEncoder1);
        Layers.Add(_queryEncoder2);
        Layers.Add(_contextProjection);
        foreach (var layer in _decoderAttention.Layers) Layers.Add(layer);
        Layers.Add(_attentionQueryKey);
        Layers.Add(_convc1);
        Layers.Add(_convc2);
        Layers.Add(_convf1);
        Layers.Add(_convf2);
        Layers.Add(_motionConv);
        Layers.Add(_aggregateValue);
        Layers.Add(_aggregateGamma);
        foreach (var layer in _gru) Layers.Add(layer);
        Layers.Add(_flowHead1);
        Layers.Add(_flowHead2);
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
        var source = Engine.TensorNarrow(features, 0, 0, batch);
        var target = Engine.TensorNarrow(features, 0, batch, batch);
        int c = source.Shape[1], h = source.Shape[2], w = source.Shape[3], n = h * w;

        // MemoryEncoder.corr: the unscaled all-pairs cost volume, one H x W cost map per source pixel.
        var cost = Engine.BatchMatMul(
            Engine.TensorPermute(Engine.Reshape(source, [batch, c, n]), [0, 2, 1]).Contiguous(),
            Engine.Reshape(target, [batch, c, n]));
        var costMaps = Engine.Reshape(cost, [batch * n, 1, h, w]);

        var memory = EncodeCost(costMaps, context, batch, h, w);
        return Decode(memory, costMaps, context, batch, h, w);
    }

    /// <summary>CostPerceiverEncoder: patch tokens of every cost map, summarized into latent tokens and refined.</summary>
    private Tensor<T> EncodeCost(Tensor<T> costMaps, Tensor<T> context, int batch, int h, int w)
    {
        int maps = costMaps.Shape[0];
        int padR = (PatchSize - w % PatchSize) % PatchSize, padB = (PatchSize - h % PatchSize) % PatchSize;
        var x = padR > 0 || padB > 0
            ? Engine.PadNd(costMaps, [0, padR, 0, padB], AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero)
            : costMaps;
        x = _patch3.Forward(_patch2.Forward(_patch1.Forward(x)));
        int h3 = x.Shape[2], w3 = x.Shape[3], n3 = h3 * w3;
        var xs = new double[n3];
        var ys = new double[n3];
        for (int i = 0; i < n3; i++)
        {
            xs[i] = (i % w3) * PatchSize + PatchSize / 2.0;
            ys[i] = (i / w3) * PatchSize + PatchSize / 2.0;
        }
        var patchPe = Engine.TensorPermute(Engine.Reshape(LinearPositionEmbedding(xs, ys, 64), [1, n3, 64]), [0, 2, 1]).Contiguous();
        patchPe = Engine.TensorBroadcastTo(Engine.Reshape(patchPe, [1, 64, h3, w3]), [maps, 64, h3, w3]).Contiguous();
        x = _patchFfn2.Forward(_patchFfn1.Forward(Engine.TensorConcatenate([x, patchPe], axis: 1)));
        var patches = TransformerOps<T>.Norm(_patchNorm,
            Engine.TensorPermute(Engine.Reshape(x, [maps, PatchDim + 64, n3]), [0, 2, 1]).Contiguous());

        var eye = new Tensor<T>([LatentTokens, LatentTokens]);
        var eyeValues = eye.AsWritableSpan();
        for (int i = 0; i < LatentTokens; i++) eyeValues[i * LatentTokens + i] = NumOps.One;
        var latent = Engine.Reshape(_latentTokens.Forward(eye), [1, LatentTokens, CostLatentDim]);
        var tokens = _inputAttention.Forward(latent, patches, maps);
        var shortcut = tokens;

        int hw = h * w;
        foreach (var (self, local, global) in _encoderLayers)
        {
            tokens = self.SelfForward(tokens);
            var vertical = Engine.Reshape(Engine.TensorPermute(
                Engine.Reshape(tokens, [batch, hw, LatentTokens, CostLatentDim]), [0, 2, 1, 3]).Contiguous(),
                [batch * LatentTokens, hw, CostLatentDim]);
            vertical = local.Forward(vertical, h, w, context, LatentTokens);
            vertical = global.Forward(vertical, h, w, context, LatentTokens);
            tokens = Engine.Reshape(Engine.TensorPermute(
                Engine.Reshape(vertical, [batch, LatentTokens, hw, CostLatentDim]), [0, 2, 1, 3]).Contiguous(),
                [batch * hw, LatentTokens, CostLatentDim]);
        }
        return Engine.TensorAdd(tokens, shortcut);
    }

    /// <summary>MemoryDecoder with the GMA update block, for <c>NumIterations</c> refinements.</summary>
    private Tensor<T> Decode(Tensor<T> memory, Tensor<T> costMaps, Tensor<T> context, int batch, int h, int w)
    {
        int n = h * w;
        var projected = _contextProjection.Forward(context);
        var net = Engine.Tanh(Engine.TensorNarrow(projected, 1, 0, _numFeatures));
        var inp = Engine.ReLU(Engine.TensorNarrow(projected, 1, _numFeatures, _numFeatures));
        var attention = FlowMatching<T>.ContextAttention(_attentionQueryKey, inp, _numFeatures);
        var (key, value) = _decoderAttention.KeyValue(memory);
        var levels = new List<Tensor<T>> { costMaps };
        var grid = Engine.Reshape(FlowMatching<T>.CoordinateGrid(h, w), [1, n, 2]);

        var flow = new Tensor<T>([batch, 2, h, w]);
        Tensor<T>? upsampled = null;
        for (int iter = 0; iter < NumIterations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var costForward = FlowMatching<T>.CorrelationLookup(levels, flow, LookupRadius);   // [B, 81, H, W]
            var query = _queryEncoder2.Forward(FlowMatching<T>.Gelu(_queryEncoder1.Forward(costForward)));
            query = Engine.Reshape(Engine.TensorPermute(query, [0, 2, 3, 1]).Contiguous(), [batch * n, 1, QueryDim]);
            var coords = Engine.TensorAdd(
                Engine.TensorPermute(Engine.Reshape(flow, [batch, 2, n]), [0, 2, 1]).Contiguous(),
                Engine.TensorBroadcastTo(grid, [batch, n, 2]));
            var coordEnc = LinearPositionEmbedding(Engine.Reshape(coords, [batch * n, 1, 2]), QueryDim);
            var global = _decoderAttention.ForwardWithKeyValue(query, key, value, coordEnc);
            var costGlobal = Engine.TensorPermute(Engine.Reshape(global, [batch, h, w, QueryDim]), [0, 3, 1, 2]).Contiguous();

            var corr = Engine.TensorConcatenate([costGlobal, costForward], axis: 1);
            var cor = _convc2.Forward(_convc1.Forward(corr));
            var flo = _convf2.Forward(_convf1.Forward(flow));
            var motion = Engine.TensorConcatenate([_motionConv.Forward(Engine.TensorConcatenate([cor, flo], axis: 1)), flow], axis: 1);
            var aggregated = Engine.TensorAdd(motion, Engine.TensorMultiply(
                FlowMatching<T>.Aggregate(_aggregateValue, attention, motion), FlowMatching<T>.Scalar(_aggregateGamma)));

            net = SeparableGru(net, Engine.TensorConcatenate([inp, motion, aggregated], axis: 1));
            var delta = _flowHead2.Forward(_flowHead1.Forward(net));
            var mask = Engine.TensorMultiplyScalar(_maskOut.Forward(_maskHidden.Forward(net)), NumOps.FromDouble(0.25));
            flow = Engine.TensorAdd(flow, delta);
            upsampled = FlowMatching<T>.ConvexUpsample(flow, mask, UpsampleFactor);
        }

        return upsampled ?? throw new InvalidOperationException("FlowFormer++ needs at least one refinement iteration.");
    }

    /// <summary>RAFT's <c>SepConvGRU</c>: a 1x5 pass then a 5x1 pass.</summary>
    private Tensor<T> SeparableGru(Tensor<T> h, Tensor<T> x)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            var hx = Engine.TensorConcatenate([h, x], axis: 1);
            var z = Engine.Sigmoid(_gru[3 * pass].Forward(hx));
            var r = Engine.Sigmoid(_gru[3 * pass + 1].Forward(hx));
            var q = Engine.Tanh(_gru[3 * pass + 2].Forward(Engine.TensorConcatenate([Engine.TensorMultiply(r, h), x], axis: 1)));
            h = Engine.TensorAdd(h, Engine.TensorMultiply(z, Engine.TensorSubtract(q, h)));
        }
        return h;
    }

    /// <summary>FlowFormer's <c>LinearPositionEmbeddingSine</c> of constant (x, y) points: [n, dim].</summary>
    internal static Tensor<T> LinearPositionEmbedding(double[] xs, double[] ys, int dim)
    {
        int quarter = dim / 4;
        var data = new double[xs.Length * dim];
        for (int i = 0; i < xs.Length; i++)
        {
            for (int f = 0; f < quarter; f++)
            {
                double ax = 3.14 * xs[i] * f / 200.0, ay = 3.14 * ys[i] * f / 200.0;
                data[i * dim + f] = Math.Sin(ax);
                data[i * dim + quarter + f] = Math.Cos(ax);
                data[i * dim + 2 * quarter + f] = Math.Sin(ay);
                data[i * dim + 3 * quarter + f] = Math.Cos(ay);
            }
        }
        return new Tensor<double>(data, [xs.Length, dim]).Cast<T>();
    }

    /// <summary><c>LinearPositionEmbeddingSine</c> of (x, y) points held in a tensor [..., 2], kept on the tape.</summary>
    private Tensor<T> LinearPositionEmbedding(Tensor<T> coords, int dim)
    {
        int quarter = dim / 4;
        int[] shape = coords.Shape.ToArray();
        int[] outShape = (int[])shape.Clone();
        outShape[outShape.Length - 1] = quarter;
        var freq = new double[quarter];
        for (int f = 0; f < quarter; f++) freq[f] = 3.14 * f / 200.0;
        var freqShape = Enumerable.Repeat(1, shape.Length).ToArray();
        freqShape[freqShape.Length - 1] = quarter;
        var freqs = Engine.TensorBroadcastTo(new Tensor<double>(freq, freqShape).Cast<T>(), outShape);
        var x = Engine.TensorMultiply(Engine.TensorBroadcastTo(Engine.TensorNarrow(coords, shape.Length - 1, 0, 1), outShape), freqs);
        var y = Engine.TensorMultiply(Engine.TensorBroadcastTo(Engine.TensorNarrow(coords, shape.Length - 1, 1, 1), outShape), freqs);
        return Engine.TensorConcatenate([Engine.TensorSin(x), Engine.TensorCos(x), Engine.TensorSin(y), Engine.TensorCos(y)],
            axis: shape.Length - 1);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "FlowFormerPlusPlus" },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _encoderDepth },
                { "NumIterations", NumIterations }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}

/// <summary>Token-level helpers for FlowFormer++'s transformers: dense layers and LayerNorm over the last axis of any rank.</summary>
internal static class TransformerOps<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    internal static Tensor<T> Linear(DenseLayer<T> layer, Tensor<T> x)
    {
        int[] shape = x.Shape.ToArray();
        int c = shape[shape.Length - 1];
        var y = layer.Forward(Engine.Reshape(x, [x.Length / c, c]));
        shape[shape.Length - 1] = y.Shape[1];
        return Engine.Reshape(y, shape);
    }

    internal static Tensor<T> Norm(LayerNormalizationLayer<T> layer, Tensor<T> x)
    {
        int[] shape = x.Shape.ToArray();
        int c = shape[shape.Length - 1];
        return Engine.Reshape(layer.Forward(Engine.Reshape(x, [x.Length / c, c])), shape);
    }

    /// <summary>Multi-head attention over [B, N, C] queries and [B, M, C] keys / values, scale (C / heads)^-1/2.</summary>
    internal static Tensor<T> MultiHead(Tensor<T> q, Tensor<T> k, Tensor<T> v, int heads)
    {
        int b = q.Shape[0], nq = q.Shape[1], c = q.Shape[2], m = k.Shape[1], cv = v.Shape[2];
        int d = c / heads, dv = cv / heads;
        var qh = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(q, [b, nq, heads, d]), [0, 2, 1, 3]).Contiguous(), [b * heads, nq, d]);
        var kh = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(k, [b, m, heads, d]), [0, 2, 3, 1]).Contiguous(), [b * heads, d, m]);
        var vh = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(v, [b, m, heads, dv]), [0, 2, 1, 3]).Contiguous(), [b * heads, m, dv]);
        var scores = Engine.TensorMultiplyScalar(Engine.BatchMatMul(qh, kh), NumOps.FromDouble(1.0 / Math.Sqrt((double)c / heads)));
        var output = Engine.BatchMatMul(Engine.Softmax(scores, axis: -1), vh);
        return Engine.Reshape(Engine.TensorPermute(Engine.Reshape(output, [b, heads, nq, dv]), [0, 2, 1, 3]).Contiguous(), [b, nq, cv]);
    }
}

/// <summary>
/// FlowFormer++'s pre-norm attention layer (<c>CrossAttentionLayer</c> / <c>SelfAttentionLayer</c>): norm1 on the
/// query, q/k/v projections, 8-head attention, output projection with a residual, then <c>x + ffn(norm2(x))</c>
/// where the FFN is <c>Linear -&gt; GELU -&gt; Linear</c> at the same width.
/// </summary>
internal sealed class TokenCrossAttention<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly int _heads;
    private readonly LayerNormalizationLayer<T> _norm1, _norm2;
    private readonly DenseLayer<T> _q, _k, _v, _proj, _ffn1, _ffn2;

    internal TokenCrossAttention(int queryDim, int qkDim, int heads)
    {
        _heads = heads;
        _norm1 = new LayerNormalizationLayer<T>(queryDim, 1e-5);
        _norm2 = new LayerNormalizationLayer<T>(queryDim, 1e-5);
        var init = new TorchDefaultInitializationStrategy<T>();
        _q = FlowMatching<T>.Linear(qkDim, true, init);
        _k = FlowMatching<T>.Linear(qkDim, true, init);
        _v = FlowMatching<T>.Linear(qkDim, true, init);
        _proj = FlowMatching<T>.Linear(queryDim, true, init);
        _ffn1 = FlowMatching<T>.Linear(queryDim, true, init);
        _ffn2 = FlowMatching<T>.Linear(queryDim, true, init);
    }

    /// <summary>Parameter order: norm1, norm2, q, k, v, proj, ffn1, ffn2.</summary>
    internal IEnumerable<ILayer<T>> Layers => [_norm1, _norm2, _q, _k, _v, _proj, _ffn1, _ffn2];

    internal (Tensor<T> Key, Tensor<T> Value) KeyValue(Tensor<T> target)
        => (TransformerOps<T>.Linear(_k, target), TransformerOps<T>.Linear(_v, target));

    /// <summary>The query may have batch 1 and is broadcast over the <paramref name="batch"/> targets.</summary>
    internal Tensor<T> Forward(Tensor<T> query, Tensor<T> target, int batch)
    {
        var (key, value) = KeyValue(target);
        return ForwardWithKeyValue(query, key, value, null, batch);
    }

    /// <summary>The published <c>SelfAttentionLayer</c>: query, key and value all come from the normalized tokens.</summary>
    internal Tensor<T> SelfForward(Tensor<T> tokens)
    {
        var (key, value) = KeyValue(TransformerOps<T>.Norm(_norm1, tokens));
        return ForwardWithKeyValue(tokens, key, value, null);
    }

    internal Tensor<T> ForwardWithKeyValue(Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T>? queryEncoding, int batch = -1)
    {
        if (batch < 0) batch = key.Shape[0];
        var normed = TransformerOps<T>.Norm(_norm1, query);
        if (queryEncoding is not null) normed = Engine.TensorAdd(normed, queryEncoding);
        var q = TransformerOps<T>.Linear(_q, normed);
        if (q.Shape[0] != batch)
            q = Engine.TensorBroadcastTo(q, [batch, q.Shape[1], q.Shape[2]]).Contiguous();
        var attended = TransformerOps<T>.MultiHead(q, key, value, _heads);
        var shortcut = query.Shape[0] != batch
            ? Engine.TensorBroadcastTo(query, [batch, query.Shape[1], query.Shape[2]]).Contiguous()
            : query;
        var x = Engine.TensorAdd(shortcut, TransformerOps<T>.Linear(_proj, attended));
        var ffn = TransformerOps<T>.Linear(_ffn2, FlowMatching<T>.Gelu(TransformerOps<T>.Linear(_ffn1, TransformerOps<T>.Norm(_norm2, x))));
        return Engine.TensorAdd(x, ffn);
    }
}

/// <summary>
/// FlowFormer++'s vertical twins block over the latent-token maps, with the context features in the queries and
/// keys (<c>Block</c> with <c>LocallyGroupedAttnRPEContext</c> for windows, or <c>GlobalSubSampleAttnRPEContext</c>
/// with stride-<c>sr</c> key and value reductions): <c>x + attn(norm1 x)</c>, then <c>x + mlp(norm2 x)</c>.
/// </summary>
internal sealed class TwinsContextBlock<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _dim, _contextDim, _heads, _window;
    private readonly bool _global;
    private readonly LayerNormalizationLayer<T> _norm1, _norm2;
    private readonly DenseLayer<T> _contextProj, _q, _k, _v, _proj, _mlp1, _mlp2;
    private readonly ConvolutionalLayer<T>? _srKey, _srValue;
    private readonly LayerNormalizationLayer<T>? _srNorm;

    internal TwinsContextBlock(int dim, int contextDim, int heads, int window, bool isGlobal)
    {
        _dim = dim;
        _contextDim = contextDim;
        _heads = heads;
        _window = window;
        _global = isGlobal;
        _norm1 = new LayerNormalizationLayer<T>(dim, 1e-5);
        var init = new TorchDefaultInitializationStrategy<T>();
        _contextProj = FlowMatching<T>.Linear(contextDim, true, init);
        _q = FlowMatching<T>.Linear(dim, true, init);
        _k = FlowMatching<T>.Linear(dim, true, init);
        _v = FlowMatching<T>.Linear(dim, true, init);
        _proj = FlowMatching<T>.Linear(dim, true, init);
        if (isGlobal)
        {
            var linear = (IActivationFunction<T>)new IdentityActivation<T>();
            _srKey = new ConvolutionalLayer<T>(dim, window, window, 0, linear, init);
            _srValue = new ConvolutionalLayer<T>(dim, window, window, 0, linear, init);
            _srNorm = new LayerNormalizationLayer<T>(dim, 1e-5);
        }
        _norm2 = new LayerNormalizationLayer<T>(dim, 1e-5);
        _mlp1 = FlowMatching<T>.Linear(4 * dim, true, init);
        _mlp2 = FlowMatching<T>.Linear(dim, true, init);
    }

    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            yield return _norm1;
            yield return _contextProj;
            yield return _q;
            yield return _k;
            yield return _v;
            yield return _proj;
            if (_srKey is not null && _srValue is not null && _srNorm is not null)
            {
                yield return _srKey;
                yield return _srValue;
                yield return _srNorm;
            }
            yield return _norm2;
            yield return _mlp1;
            yield return _mlp2;
        }
    }

    /// <summary><paramref name="x"/> is [B * tokens, H*W, C]; <paramref name="context"/> is [B, Cc, H, W].</summary>
    internal Tensor<T> Forward(Tensor<T> x, int h, int w, Tensor<T> context, int tokens)
    {
        var normed = TransformerOps<T>.Norm(_norm1, x);
        var attended = _global ? GlobalAttention(normed, h, w, context, tokens) : LocalAttention(normed, h, w, context, tokens);
        x = Engine.TensorAdd(x, attended);
        var mlp = TransformerOps<T>.Linear(_mlp2, FlowMatching<T>.Gelu(TransformerOps<T>.Linear(_mlp1, TransformerOps<T>.Norm(_norm2, x))));
        return Engine.TensorAdd(x, mlp);
    }

    /// <summary>The projected context for every token map: [B * tokens, H, W, vert_c_dim] (each map reads its own image's context).</summary>
    private Tensor<T> ProjectedContext(Tensor<T> context, int tokens, int h, int w)
    {
        int b = context.Shape[0], c = context.Shape[1];
        var ctx = TransformerOps<T>.Linear(_contextProj,
            Engine.TensorPermute(Engine.Reshape(context, [b, c, h * w]), [0, 2, 1]).Contiguous());
        ctx = Engine.TensorBroadcastTo(Engine.Reshape(ctx, [b, 1, h * w, _contextDim]), [b, tokens, h * w, _contextDim]).Contiguous();
        return Engine.Reshape(ctx, [b * tokens, h, w, _contextDim]);
    }

    /// <summary>Zero-pads [B, H, W, C] on the bottom and right.</summary>
    private static Tensor<T> PadBottomRight(Tensor<T> x, int padB, int padR)
    {
        if (padB == 0 && padR == 0) return x;
        var nchw = Engine.TensorPermute(x, [0, 3, 1, 2]).Contiguous();
        nchw = Engine.PadNd(nchw, [0, padR, 0, padB], AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        return Engine.TensorPermute(nchw, [0, 2, 3, 1]).Contiguous();
    }

    private static Tensor<T> Crop(Tensor<T> x, int h, int w)
    {
        if (x.Shape[1] != h) x = Engine.TensorNarrow(x, 1, 0, h);
        if (x.Shape[2] != w) x = Engine.TensorNarrow(x, 2, 0, w);
        return x.Contiguous();
    }

    private static Tensor<T> GridEmbedding(int h, int w, double stride, int dim)
    {
        var xs = new double[h * w];
        var ys = new double[h * w];
        for (int i = 0; i < h * w; i++)
        {
            xs[i] = (i % w) * stride;
            ys[i] = (i / w) * stride;
        }
        return FlowFormerPlusPlus<T>.LinearPositionEmbedding(xs, ys, dim);
    }

    private Tensor<T> LocalAttention(Tensor<T> x, int h, int w, Tensor<T> context, int tokens)
    {
        int b = x.Shape[0], c = _dim, cqk = _dim + _contextDim, ws = _window;
        var grid = Engine.Reshape(x, [b, h, w, c]);
        var gridQk = Engine.TensorConcatenate([grid, ProjectedContext(context, tokens, h, w)], axis: 3);
        int padR = (ws - w % ws) % ws, padB = (ws - h % ws) % ws;
        grid = PadBottomRight(grid, padB, padR);
        gridQk = PadBottomRight(gridQk, padB, padR);
        int hp = h + padB, wp = w + padR, gh = hp / ws, gw = wp / ws, groups = gh * gw, hd = c / _heads;

        Tensor<T> Windows(Tensor<T> t, int ch) => Engine.TensorPermute(Engine.Reshape(t, [b, gh, ws, gw, ws, ch]), [0, 1, 3, 2, 4, 5]).Contiguous();
        var windows = Windows(grid, c);
        var windowsQk = Engine.TensorAdd(Windows(gridQk, cqk),
            Engine.TensorBroadcastTo(Engine.Reshape(GridEmbedding(ws, ws, 1, cqk), [1, 1, 1, ws, ws, cqk]), [b, gh, gw, ws, ws, cqk]));

        Tensor<T> Heads(Tensor<T> t) => Engine.Reshape(Engine.TensorPermute(
            Engine.Reshape(t, [b, groups, ws * ws, _heads, hd]), [0, 1, 3, 2, 4]).Contiguous(), [b * groups * _heads, ws * ws, hd]);
        var q = Heads(TransformerOps<T>.Linear(_q, windowsQk));
        var k = Heads(TransformerOps<T>.Linear(_k, windowsQk));
        var v = Heads(TransformerOps<T>.Linear(_v, windows));
        var scores = Engine.TensorMultiplyScalar(Engine.BatchMatMul(q, Engine.TensorPermute(k, [0, 2, 1]).Contiguous()),
            NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var output = Engine.BatchMatMul(Engine.Softmax(scores, axis: -1), v);           // [b*G*heads, ws*ws, hd]
        output = Engine.TensorPermute(Engine.Reshape(output, [b, gh, gw, _heads, ws, ws, hd]), [0, 1, 4, 2, 5, 3, 6]).Contiguous();
        var merged = Crop(Engine.Reshape(output, [b, hp, wp, c]), h, w);
        return TransformerOps<T>.Linear(_proj, Engine.Reshape(merged, [b, h * w, c]));
    }

    private Tensor<T> GlobalAttention(Tensor<T> x, int h, int w, Tensor<T> context, int tokens)
    {
        if (_srKey is null || _srValue is null || _srNorm is null)
            throw new InvalidOperationException("The global block has no sub-sampling layers.");
        int b = x.Shape[0], c = _dim, cqk = _dim + _contextDim, sr = _window, hd = c / _heads;
        var grid = Engine.Reshape(x, [b, h, w, c]);
        var gridQk = Engine.TensorConcatenate([grid, ProjectedContext(context, tokens, h, w)], axis: 3);
        int padR = (sr - w % sr) % sr, padB = (sr - h % sr) % sr;
        grid = PadBottomRight(grid, padB, padR);
        gridQk = PadBottomRight(gridQk, padB, padR);
        int hp = h + padB, wp = w + padR, np = hp * wp, hs = hp / sr, wsub = wp / sr, ns = hs * wsub;

        var flatQk = Engine.Reshape(gridQk, [b, np, cqk]);
        var q = TransformerOps<T>.Linear(_q, Engine.TensorAdd(flatQk,
            Engine.TensorBroadcastTo(Engine.Reshape(GridEmbedding(hp, wp, 1, cqk), [1, np, cqk]), [b, np, cqk])));
        var values = _srValue.Forward(Engine.TensorPermute(grid, [0, 3, 1, 2]).Contiguous());
        var keys = _srKey.Forward(Engine.TensorPermute(gridQk, [0, 3, 1, 2]).Contiguous());
        values = TransformerOps<T>.Norm(_srNorm, Engine.TensorPermute(Engine.Reshape(values, [b, c, ns]), [0, 2, 1]).Contiguous());
        keys = TransformerOps<T>.Norm(_srNorm, Engine.TensorPermute(Engine.Reshape(keys, [b, c, ns]), [0, 2, 1]).Contiguous());
        var k = TransformerOps<T>.Linear(_k, Engine.TensorAdd(keys,
            Engine.TensorBroadcastTo(Engine.Reshape(GridEmbedding(hs, wsub, sr, c), [1, ns, c]), [b, ns, c])));
        var v = TransformerOps<T>.Linear(_v, values);
        var attended = TransformerOps<T>.MultiHead(q, k, v, _heads);                        // [b, np, c]
        var merged = Crop(Engine.Reshape(attended, [b, hp, wp, c]), h, w);
        return TransformerOps<T>.Linear(_proj, Engine.Reshape(merged, [b, h * w, c]));
    }
}
