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
/// SEA-RAFT simple efficient accurate RAFT with mixture of Laplace loss.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "SEA-RAFT: Simple, Efficient, Accurate RAFT for Optical Flow" (Teed et al., ECCV 2024 Oral, Best Paper Candidate)</item>
/// </list></para>
/// <para><b>For Beginners:</b> SEA-RAFT extends RAFT with Scale-Equivariant Architecture for better handling of objects at different scales. It improves flow accuracy for both small and large motions.</para>
/// <para>
/// SEA-RAFT simplifies RAFT with a mixture of Laplace loss and direct initial flow prediction, achieving state-of-the-art accuracy with improved efficiency.
/// </para>
/// <para>
/// <b>Architecture:</b> the published SEA-RAFT forward: a context network over the stacked pair regresses an
/// initial 1/8-resolution flow directly (its flow head emits the flow and the four mixture-of-Laplace parameters,
/// of which the flow is used), the all-pairs correlation pyramid correlates frame 1's features with frame 2's
/// features downsampled per level (4 levels, radius 4), and each of the <c>NumIterations</c> refinements runs RAFT's
/// motion encoder and <c>NumLayers</c> ConvNeXt blocks in place of a GRU before the shared flow head; the last flow is
/// convex-upsampled by 8. The ResNet-FPN encoders are plain convolution stacks here, so the published checkpoints
/// do not load into it.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SEA-RAFT model for simple, efficient optical flow
/// var seaRaft = new SEARAFT&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new SEARAFT&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SEA-RAFT: Simple, Efficient, Accurate RAFT for Optical Flow",
    "https://arxiv.org/abs/2405.14793",
    Year = 2024,
    Authors = "Yihan Wang, Lahav Lipson, Jia Deng")]
public partial class SEARAFT<T> : OpticalFlowBase<T>
{
    private const int UpsampleFactor = 8;
    private const int CorrelationLevels = 4;
    private const int CorrelationRadius = 4;

    private readonly SEARAFTOptions _options;

    private readonly int _numFeatures;
    private readonly int _numLayers;
    private readonly int _frameChannels;
    private readonly List<ConvolutionalLayer<T>> _contextEncoder = [];
    private readonly ConvolutionalLayer<T> _initConv;
    private readonly ConvolutionalLayer<T> _upsampleHidden, _upsampleOut;
    private readonly ConvolutionalLayer<T> _flowHeadHidden, _flowHeadOut;
    private readonly List<ConvolutionalLayer<T>> _featureEncoder = [];
    private readonly ConvolutionalLayer<T> _convc1, _convc2, _convf1, _convf2, _convMotion;
    private readonly LayerAliasOwnerList<ConvNextRefineBlock<T>, T> _refine = new();
    private bool _shapesProbed;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public SEARAFT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a SEA-RAFT model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the model width <c>dim</c> (128 in SEA-RAFT S/M/L),
    /// <c>NumLayers</c> the number of ConvNeXt refinement blocks, <c>NumIterations</c> the number of refinements.</param>
    public SEARAFT(
        NeuralNetworkArchitecture<T> architecture,
        SEARAFTOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new SEARAFTOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        _numLayers = _options.NumLayers;
        NumIterations = _options.NumIterations;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        var relu = (IActivationFunction<T>)new ReLUActivation<T>();
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        int dim = _numFeatures;

        AddEncoder(_contextEncoder, 2 * dim);
        _initConv = new ConvolutionalLayer<T>(2 * dim, 3, 1, 1, linear);
        _upsampleHidden = new ConvolutionalLayer<T>(2 * dim, 3, 1, 1, relu);
        _upsampleOut = new ConvolutionalLayer<T>(UpsampleFactor * UpsampleFactor * 9, 1, 1, 0, linear);
        _flowHeadHidden = new ConvolutionalLayer<T>(2 * dim, 3, 1, 1, relu);
        _flowHeadOut = new ConvolutionalLayer<T>(6, 3, 1, 1, linear);
        AddEncoder(_featureEncoder, 2 * dim);

        // BasicMotionEncoder(dim = cdim)
        _convc1 = new ConvolutionalLayer<T>(2 * dim, 1, 1, 0, relu);
        _convc2 = new ConvolutionalLayer<T>(dim + dim / 2, 3, 1, 1, relu);
        _convf1 = new ConvolutionalLayer<T>(dim, 7, 1, 3, relu);
        _convf2 = new ConvolutionalLayer<T>(dim / 2, 3, 1, 1, relu);
        _convMotion = new ConvolutionalLayer<T>(dim - 2, 3, 1, 1, relu);
        for (int i = 0; i < _numLayers; i++)
            _refine.Add(new ConvNextRefineBlock<T>(3 * dim, dim));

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
        foreach (var layer in _contextEncoder) Layers.Add(layer);
        Layers.Add(_initConv);
        Layers.Add(_upsampleHidden);
        Layers.Add(_upsampleOut);
        Layers.Add(_flowHeadHidden);
        Layers.Add(_flowHeadOut);
        foreach (var layer in _featureEncoder) Layers.Add(layer);
        Layers.Add(_convc1);
        Layers.Add(_convc2);
        Layers.Add(_convf1);
        Layers.Add(_convf2);
        Layers.Add(_convMotion);
        foreach (var block in _refine)
            foreach (var layer in block.Layers) Layers.Add(layer);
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

    /// <summary>
    /// Estimates the flow from <paramref name="frame0"/> to <paramref name="frame1"/> ([C, H, W] or [B, C, H, W],
    /// H and W multiples of 8): the context network regresses an initial flow from the stacked pair, then
    /// <c>NumIterations</c> refinements read the correlation pyramid; the last flow is convex-upsampled by 8.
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
        int dim = _numFeatures;
        var cnet = Engine.TensorConcatenate([frame0, frame1], axis: 1);
        foreach (var conv in _contextEncoder) cnet = conv.Forward(cnet);
        cnet = _initConv.Forward(cnet);
        var net = Engine.TensorNarrow(cnet, 1, 0, dim);
        var context = Engine.TensorNarrow(cnet, 1, dim, dim);

        // Direct initial regression: the first two flow-head channels are the 1/8-resolution flow.
        var flow = Engine.TensorNarrow(_flowHeadOut.Forward(_flowHeadHidden.Forward(net)), 1, 0, 2);
        var weights = Engine.TensorMultiplyScalar(_upsampleOut.Forward(_upsampleHidden.Forward(net)), NumOps.FromDouble(0.25));

        if (NumIterations > 0)
        {
            var features = Engine.TensorConcatenate([frame0, frame1], axis: 0);
            foreach (var conv in _featureEncoder) features = conv.Forward(features);
            var pyramid = FlowMatching<T>.DownsampledTargetCorrelationPyramid(
                Engine.TensorNarrow(features, 0, 0, batch), Engine.TensorNarrow(features, 0, batch, batch), CorrelationLevels);

            for (int iter = 0; iter < NumIterations; iter++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                var corr = FlowMatching<T>.CorrelationLookup(pyramid, flow, CorrelationRadius);

                // BasicMotionEncoder
                var cor = _convc2.Forward(_convc1.Forward(corr));
                var flo = _convf2.Forward(_convf1.Forward(flow));
                var motion = Engine.TensorConcatenate(
                    [_convMotion.Forward(Engine.TensorConcatenate([cor, flo], axis: 1)), flow], axis: 1);
                var inp = Engine.TensorConcatenate([context, motion], axis: 1);
                foreach (var block in _refine)
                    net = block.Forward(Engine.TensorConcatenate([net, inp], axis: 1));

                flow = Engine.TensorAdd(flow, Engine.TensorNarrow(_flowHeadOut.Forward(_flowHeadHidden.Forward(net)), 1, 0, 2));
                weights = Engine.TensorMultiplyScalar(_upsampleOut.Forward(_upsampleHidden.Forward(net)), NumOps.FromDouble(0.25));
            }
        }

        var upsampled = FlowMatching<T>.ConvexUpsample(flow, weights, UpsampleFactor);
        return unbatched
            ? Engine.Reshape(upsampled, [upsampled.Shape[1], upsampled.Shape[2], upsampled.Shape[3]])
            : upsampled;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "SEARAFT" },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _numLayers },
                { "NumIterations", NumIterations }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}

/// <summary>
/// SEA-RAFT's <c>ConvNextBlock(dim, output_dim)</c>: 7x7 depthwise conv, channels-last LayerNorm (eps 1e-6),
/// <c>Linear(dim, 4 * output_dim) -&gt; GELU -&gt; Linear(4 * output_dim, dim)</c>, per-channel layer scale, residual,
/// then a 1x1 conv to <c>output_dim</c>.
/// </summary>
internal sealed class ConvNextRefineBlock<T> : ILayerAliasOwner<T>
{
    /// <summary>
    /// Repoints this helper's layer references at a deserialize's or clone's replacement layers, so the restored model
    /// runs its trained layers rather than the constructor's.
    /// </summary>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.Rebind(this, previousLayers, replacementLayers);

    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly ConvolutionalLayer<T> _depthwise;
    private readonly LayerNormalizationLayer<T> _norm;
    private readonly DenseLayer<T> _pw1, _pw2;
    private readonly ConvolutionalLayer<T> _layerScale;
    private readonly ConvolutionalLayer<T> _final;

    internal ConvNextRefineBlock(int dim, int outputs)
    {
        var linear = (IActivationFunction<T>)new IdentityActivation<T>();
        _depthwise = new ConvolutionalLayer<T>(dim, 7, 1, 3, linear, groups: dim);
        _norm = new LayerNormalizationLayer<T>(dim, 1e-6);
        _pw1 = FlowMatching<T>.Linear(4 * outputs, bias: true);
        _pw2 = FlowMatching<T>.Linear(dim, bias: true);
        // gamma * x per channel is a bias-free depthwise 1x1 convolution.
        _layerScale = new ConvolutionalLayer<T>(dim, 1, 1, 0, linear, groups: dim, biasMode: BiasMode.Never);
        _final = new ConvolutionalLayer<T>(outputs, 1, 1, 0, linear);
    }

    /// <summary>Parameter order as the reference declares them: dwconv, norm, pwconv1, pwconv2, gamma, final.</summary>
    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            yield return _depthwise;
            yield return _norm;
            yield return _pw1;
            yield return _pw2;
            yield return _layerScale;
            yield return _final;
        }
    }

    // ConvNeXt layer scale starts at 1e-6, as published. The depthwise 1x1 convolution allocates its weights on its
    // first forward, so the scale is set right then, once: weights it already holds (trained, restored or loaded) stay.
    private Tensor<T> ScaleLayer(Tensor<T> x)
    {
        bool allocating = !_layerScale.IsInitialized;
        var scaled = _layerScale.Forward(x);
        if (!allocating || !_layerScale.IsInitialized) return scaled;

        _layerScale.SetParameters(Vector<T>.CreateDefault((int)_layerScale.ParameterCount,
            MathHelper.GetNumericOperations<T>().FromDouble(1e-6)));
        return _layerScale.Forward(x);
    }

    internal Tensor<T> Forward(Tensor<T> input)
    {
        int b = input.Shape[0], c = input.Shape[1], h = input.Shape[2], w = input.Shape[3];
        var x = _depthwise.Forward(input);
        x = Engine.TensorPermute(Engine.Reshape(x, [b, c, h * w]), [0, 2, 1]).Contiguous();
        x = _pw2.Forward(FlowMatching<T>.Gelu(_pw1.Forward(_norm.Forward(x))));
        x = Engine.Reshape(Engine.TensorPermute(x, [0, 2, 1]).Contiguous(), [b, c, h, w]);
        return _final.Forward(Engine.TensorAdd(input, ScaleLayer(x)));
    }
}
