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
/// DKM dense kernelized feature matching for geometry estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "DKM: Dense Kernelized Feature Matching for Geometry Estimation" (Edstedt et al., CVPR 2023)</item>
/// </list></para>
/// <para><b>For Beginners:</b> DKM (Dense Kernelized Matching) estimates dense correspondences between image pairs using learned kernels. It produces accurate pixel-level matching for optical flow and stereo vision.</para>
/// <para>
/// DKM uses dense kernelized matching to establish pixel-level correspondences between images for accurate geometry estimation.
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
/// // Create a DKM model for dense feature matching and geometry estimation
/// var dkm = new DKM&lt;double&gt;();
///
/// // Or configure with custom feature dimensions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3, outputSize: 2);
/// var model = new DKM&lt;double&gt;(architecture, options: new DKMOptions { NumFeatures = 64, NumLayers = 8 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DKM: Dense Kernelized Feature Matching for Geometry Estimation",
    "https://arxiv.org/abs/2202.00667",
    Year = 2023,
    Authors = "Johan Edstedt, Ioannis Athanasiadis, Marten Wadenbäck, Michael Felsberg")]
public partial class DKM<T> : OpticalFlowBase<T>
{
    private readonly DKMOptions _options;

    private int _numFeatures;
    private int _numLayers;
    private ConvolutionalLayer<T>? _featureExtract;
    private readonly List<ConvolutionalLayer<T>> _processingBlocks;
    private ConvolutionalLayer<T>? _outputConv;

    /// <summary>
    /// Creates a new DKM model for native training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="numFeatures">Number of feature channels. Default: 64.</param>
    /// <param name="numLayers">Number of processing layers. Default: 8.</param>
    /// <param name="options">Optional configuration options.</param>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public DKM()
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

    public DKM(
        NeuralNetworkArchitecture<T> architecture,
        DKMOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new DKMOptions();
        _options.Validate();
        Options = _options;

        if (_options.LearningRate is double learningRate)
        {
            if (learningRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(options), "Learning rate must be greater than zero.");

            SetBaseTrainOptimizer(new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = learningRate
                }));
        }

        _numFeatures = _options.NumFeatures;
        _numLayers = _options.NumLayers;
        _processingBlocks = [];

        InitializeNativeLayers(architecture);
    }

    private void InitializeNativeLayers(NeuralNetworkArchitecture<T> arch)
    {
        int height = arch.InputHeight > 0 ? arch.InputHeight : 64;
        int width = arch.InputWidth > 0 ? arch.InputWidth : 64;
        int channels = arch.InputDepth > 0 ? arch.InputDepth : 3;

        _featureExtract = new ConvolutionalLayer<T>(_numFeatures, 3, 1, 1);

        for (int i = 0; i < _numLayers; i++)
        {
            _processingBlocks.Add(new ConvolutionalLayer<T>(_numFeatures, 3, 1, 1));
        }

        _outputConv = new ConvolutionalLayer<T>(2, 3, 1, 1);

        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();

        if (_featureExtract is not null)
            Layers.Add(_featureExtract);
        foreach (var block in _processingBlocks)
            Layers.Add(block);
        if (_outputConv is not null)
            Layers.Add(_outputConv);
    }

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
        int channels = frame0.Shape[0];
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
        // network behind it. Returning the tensor directly is bit-identical.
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
                { "ModelName", "DKM" },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _numLayers }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>

}
