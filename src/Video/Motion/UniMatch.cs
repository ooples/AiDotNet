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
/// UniMatch unified flow, stereo, and depth estimation with cross-task transfer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "Unifying Flow, Stereo and Depth Estimation" (Xu et al., TPAMI 2023)</item>
/// </list></para>
/// <para><b>For Beginners:</b> UniMatch is a unified model for dense matching that handles optical flow, stereo matching, and depth estimation with a single architecture. It learns general correspondence features.</para>
/// <para>
/// UniMatch unifies optical flow, stereo matching, and depth estimation in a single architecture, enabling cross-task transfer learning.
/// </para>
/// <para>
/// <b>Architecture:</b> the flow path of the published <c>unimatch</c> code at one scale without local
/// regression refinement (the GMFlow configuration): a shared encoder brings both frames to 1/8 resolution, a sine
/// position embedding is added, <c>NumLayers</c> transformer blocks (single-head self-attention, then cross-attention
/// with a feed-forward network, over the whole image, i.e. <c>attn_splits = 1</c>) let each frame's features see the
/// other's, the flow is read out by global matching <c>softmax(F0 F1^T / sqrt(C)) G - G</c> over the pixel grid
/// <c>G</c>, propagated by global self-attention over frame 0's features, and convex-upsampled by 8. The encoder is
/// a plain convolution stack rather than the reference's instance-normalized residual CNN, so the published
/// checkpoints do not load into it.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a UniMatch model for unified flow, stereo, and depth estimation
/// var uniMatch = new UniMatch&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new UniMatch&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Unifying Flow, Stereo and Depth Estimation",
    "https://arxiv.org/abs/2211.05783",
    Year = 2023,
    Authors = "Haofei Xu, Jing Zhang, Jianfei Cai, Hamid Rezatofighi, Fisher Yu, Dacheng Tao, Andreas Geiger")]
public partial class UniMatch<T> : OpticalFlowBase<T>
{
    private const int UpsampleFactor = 8;
    private const int UpsamplerHidden = 256;

    private readonly UniMatchOptions _options;

    private readonly int _numFeatures;
    private readonly int _numLayers;
    private readonly int _frameChannels;
    private readonly List<ConvolutionalLayer<T>> _encoder = [];
    private readonly MatchingFeatureTransformer<T> _transformer;
    private readonly DenseLayer<T> _propagationQuery;
    private readonly DenseLayer<T> _propagationKey;
    private readonly ConvolutionalLayer<T> _upsamplerHidden;
    private readonly ConvolutionalLayer<T> _upsamplerMask;
    private bool _shapesProbed;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public UniMatch()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // A frame pair stacked channel-wise (2 x 3 = 6); PredictCore splits it per frame via Shape[1] / 2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a UniMatch flow model.
    /// </summary>
    /// <param name="architecture">The architecture. <c>InputDepth</c> is the stacked pair's channel count (6 for RGB)
    /// or, when odd, the per-frame channel count.</param>
    /// <param name="options"><c>NumFeatures</c> is the matching feature width, <c>NumLayers</c> the number of
    /// transformer blocks (self-attention + cross-attention).</param>
    public UniMatch(
        NeuralNetworkArchitecture<T> architecture,
        UniMatchOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new UniMatchOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        _numLayers = _options.NumLayers;
        int depth = architecture.InputDepth > 0 ? architecture.InputDepth : 6;
        _frameChannels = depth % 2 == 0 ? depth / 2 : depth;

        // Feature encoder to 1/8 resolution.
        _encoder.Add(new ConvolutionalLayer<T>(64, 7, 2, 3, (IActivationFunction<T>)new ReLUActivation<T>()));
        _encoder.Add(new ConvolutionalLayer<T>(64, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>()));
        _encoder.Add(new ConvolutionalLayer<T>(96, 3, 2, 1, (IActivationFunction<T>)new ReLUActivation<T>()));
        _encoder.Add(new ConvolutionalLayer<T>(128, 3, 2, 1, (IActivationFunction<T>)new ReLUActivation<T>()));
        _encoder.Add(new ConvolutionalLayer<T>(_numFeatures, 1, 1, 0, (IActivationFunction<T>)new IdentityActivation<T>()));

        _transformer = new MatchingFeatureTransformer<T>(_numFeatures, _numLayers);
        _propagationQuery = FlowMatching<T>.Linear(_numFeatures, bias: true);
        _propagationKey = FlowMatching<T>.Linear(_numFeatures, bias: true);
        _upsamplerHidden = new ConvolutionalLayer<T>(UpsamplerHidden, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>());
        _upsamplerMask = new ConvolutionalLayer<T>(UpsampleFactor * UpsampleFactor * 9, 1, 1, 0,
            (IActivationFunction<T>)new IdentityActivation<T>());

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
        foreach (var layer in _encoder) Layers.Add(layer);
        foreach (var layer in _transformer.Layers) Layers.Add(layer);
        Layers.Add(_propagationQuery);
        Layers.Add(_propagationKey);
        Layers.Add(_upsamplerHidden);
        Layers.Add(_upsamplerMask);
    }

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes()
    {
        if (_shapesProbed) return;
        _shapesProbed = true;
        _ = EstimateFlow(new Tensor<T>([1, _frameChannels, 32, 32]), new Tensor<T>([1, _frameChannels, 32, 32]));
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
    /// H and W multiples of 8): shared encoder, position embedding, feature transformer, global matching, flow
    /// propagation, then convex upsampling by 8.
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
        // The reference encodes both frames in one batch through the shared CNN.
        var features = Engine.TensorConcatenate([frame0, frame1], axis: 0);
        foreach (var conv in _encoder) features = conv.Forward(features);
        var feature0 = Engine.TensorNarrow(features, 0, 0, batch);
        var feature1 = Engine.TensorNarrow(features, 0, batch, batch);

        int h = feature0.Shape[2], w = feature0.Shape[3];
        var position = Engine.TensorBroadcastTo(FlowMatching<T>.SinePositionEmbedding(_numFeatures, h, w),
            [batch, _numFeatures, h, w]);
        feature0 = Engine.TensorAdd(feature0, position);
        feature1 = Engine.TensorAdd(feature1, position);

        (feature0, feature1) = _transformer.Forward(feature0, feature1);

        var flow = FlowMatching<T>.GlobalCorrelationSoftmax(feature0, feature1);
        flow = FlowMatching<T>.SelfAttentionPropagation(_propagationQuery, _propagationKey, feature0, flow);

        var mask = _upsamplerMask.Forward(_upsamplerHidden.Forward(Engine.TensorConcatenate([flow, feature0], axis: 1)));
        var upsampled = FlowMatching<T>.ConvexUpsample(flow, mask, UpsampleFactor);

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
                { "ModelName", "UniMatch" },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _numLayers }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
