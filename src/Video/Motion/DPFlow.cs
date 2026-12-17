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
/// DPFlow dual-pyramid framework combining image and feature pyramid advantages.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "DPFlow: Dual-Pyramid Optical Flow" (Morimitsu et al., CVPR 2025)</item>
/// </list></para>
/// <para><b>For Beginners:</b> DPFlow (Dual-Path Flow) estimates optical flow using parallel spatial and temporal processing paths. The dual-path design captures both fine spatial detail and broad temporal motion patterns.</para>
/// <para>
/// DPFlow combines the advantages of image pyramids (capturing large motions) and feature pyramids (rich semantics) in a unified dual-pyramid framework.
/// </para>
/// <para>
/// <b>Implementation status:</b> this class does not build the matching or correlation stage described above.
/// It is the library's shared convolutional flow baseline: the two frames are stacked on the channel axis and a
/// short stack of 3x3 convolutions regresses the flow directly. The flow at a pixel depends only on the
/// stack's receptive field, one pixel of radius per 3x3 convolution (<c>NumLayers</c> + 2, ten pixels for the default
/// eight layers). Features that moved farther than that are outside the field, so large motions are hard to match,
/// although the output convolution does not bound the predicted flow itself. The paper's
/// published checkpoints do not load into it.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DPFlow model for dual-pyramid optical flow estimation
/// var dpFlow = new DPFlow&lt;double&gt;();
///
/// // Or configure with custom parameters
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new DPFlow&lt;double&gt;(architecture);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DPFlow: Adaptive Optical Flow Estimation with a Dual-Pyramid Framework",
    "https://arxiv.org/abs/2503.14880",
    Year = 2025,
    Authors = "Henrique Morimitsu, Xiaobin Zhu, Roberto M. Cesar Jr., Xiangyang Ji, Xu-Cheng Yin")]
public partial class DPFlow<T> : OpticalFlowBase<T>
{
    private readonly DPFlowOptions _options;

    private int _numFeatures;
    private int _numLayers;
    private ConvolutionalLayer<T>? _featureExtract;
    private readonly List<ConvolutionalLayer<T>> _processingBlocks;
    private ConvolutionalLayer<T>? _outputConv;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public DPFlow()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            // 2 frames stacked channel-wise (2×3=6): the lazy _featureExtract conv is sized from
            // InputDepth by ResolveLazyLayerShapes, and EstimateFlow feeds it the concatenated pair,
            // so it must be 6 not 3. Single-encoder flow models only (RAFT/GMFlow have a separate
            // 3-channel context encoder and are excluded). PredictCore splits per-frame via Shape[1]/2.
            inputHeight: 256, inputWidth: 256, inputDepth: 6,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a new DPFlow model for native training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="numFeatures">Number of feature channels. Default: 64.</param>
    /// <param name="numLayers">Number of processing layers. Default: 8.</param>
    /// <param name="options">Optional configuration options.</param>
    public DPFlow(
        NeuralNetworkArchitecture<T> architecture,
        DPFlowOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new DPFlowOptions();
        _options.Validate();
        Options = _options;

        _numFeatures = _options.NumFeatures;
        _numLayers = _options.NumLayers;
        _processingBlocks = [];

        InitializeNativeLayers(architecture);
    }

    private void InitializeNativeLayers(NeuralNetworkArchitecture<T> arch)
    {
        _featureExtract = new ConvolutionalLayer<T>(_numFeatures, 3, 1, 1);

        for (int i = 0; i < _numLayers; i++)
        {
            _processingBlocks.Add(new ConvolutionalLayer<T>(_numFeatures, 3, 1, 1));
        }

        _outputConv = new ConvolutionalLayer<T>(2, 3, 1, 1);

        InitializeLayers();
        WarmUpLazyLayers(arch);
    }

    private void WarmUpLazyLayers(NeuralNetworkArchitecture<T> arch)
    {
        int height = arch.InputHeight > 0 ? arch.InputHeight : 64;
        int width = arch.InputWidth > 0 ? arch.InputWidth : 64;
        // InputDepth is ALREADY the two-frames-stacked channel count (2×3=6 — see the ctor comment),
        // which is exactly what _featureExtract consumes: PredictCore splits the stacked input into two
        // half-depth frames and EstimateFlow re-concatenates them back to InputDepth before the conv.
        // Warming up with 2×InputDepth resolved the conv to 12 while the real path feeds it 6
        // ("Expected input depth 12, but got 6"). Use InputDepth directly.
        // The class docs declare a per-frame architecture (inputDepth: 3) while the default constructor declares
        // the stacked pair (6). A per-frame count (odd: 1 grayscale, 3 RGB) is doubled to the pair the conv
        // consumes; warming up with 3 locked the conv to 3 channels and every real 3-channel frame pair threw.
        int declared = arch.InputDepth > 0 ? arch.InputDepth : 6;
        int channels = declared % 2 == 1 ? declared * 2 : declared;
        var dummy = new Tensor<T>([1, channels, height, width]);

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            _ = Forward(dummy);
            ResetState();
            InvalidateParameterCountCache();
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();

        // Register all layers in the unified Layers list for proper
        // parameter management, tape-based training, and serialization
        if (_featureExtract is not null)
            Layers.Add(_featureExtract);
        foreach (var block in _processingBlocks)
            Layers.Add(block);
        if (_outputConv is not null)
            Layers.Add(_outputConv);
    }

    /// <summary>
    /// DPFlow's architecture stores the per-frame channel count, while the
    /// first model layer consumes the two-frame concatenation.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape() => null;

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

    /// <inheritdoc/>
    public override Tensor<T> EstimateFlow(Tensor<T> frame0, Tensor<T> frame1)
    {
        if (frame0.Rank < 3)
            throw new ArgumentException($"frame0 must be at least rank 3 [C,H,W], got rank {frame0.Rank}.", nameof(frame0));
        if (frame1.Rank < 3)
            throw new ArgumentException($"frame1 must be at least rank 3 [C,H,W], got rank {frame1.Rank}.", nameof(frame1));
        if (frame0.Shape[0] != frame1.Shape[0] || frame0.Shape[1] != frame1.Shape[1] || frame0.Shape[2] != frame1.Shape[2])
            throw new ArgumentException(
                $"Frame shapes must match. frame0: [{string.Join(",", frame0._shape)}], frame1: [{string.Join(",", frame1._shape)}].",
                nameof(frame1));
        int height = frame0.Shape[1];
        int width = frame0.Shape[2];

        // Concatenate frames as input pair
        var concat = ConcatenateFeatures(frame0, frame1);
        if (_featureExtract is null || _outputConv is null)
            throw new InvalidOperationException("Model layers not initialized.");

        var feat = _featureExtract.Forward(concat);
        foreach (var block in _processingBlocks)
        {
            feat = block.Forward(feat);
        }
        var rawFlow = _outputConv.Forward(feat);

        // The output convolution already emits exactly 2 channels at the input resolution
        // (ConvolutionalLayer(2, kernel 3, stride 1, padding 1)), so rawFlow IS the flow field. The
        // element-by-element Data.Span copy this replaced was a numeric no-op that severed the
        // autodiff tape at the end of the forward pass, discarding the gradient path for the whole
        // network behind it. Returning the tensor directly is bit-identical; the guard is kept so a
        // layer misconfiguration still fails loudly instead of silently yielding a wrong-shaped field.
        int expectedLength = 2 * height * width;
        if (rawFlow.Length < expectedLength)
        {
            throw new InvalidOperationException(
                $"Raw flow output ({rawFlow.Length} elements) is smaller than the expected flow field " +
                $"({expectedLength} elements for 2x{height}x{width}).");
        }

        return rawFlow;
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "DPFlow" },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _numLayers }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>

}
