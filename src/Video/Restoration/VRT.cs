using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video.Restoration;

/// <summary>
/// VRT: A Video Restoration Transformer for video super-resolution, deblurring, and denoising.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// VRT (Video Restoration Transformer) is a powerful architecture for video restoration tasks:
/// - Video super-resolution (increasing video resolution)
/// - Video deblurring (removing motion blur)
/// - Video denoising (removing noise from videos)
/// </para>
/// <para>
/// <b>For Beginners:</b> VRT improves video quality by analyzing multiple frames
/// together. Unlike image restoration that processes one frame at a time, VRT
/// uses temporal information to produce better, more consistent results.
///
/// Example usage (native mode for training):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 64, inputWidth: 64, inputDepth: 3);
/// var model = new VRT&lt;double&gt;(arch, scaleFactor: 4);
/// model.Train(lowResFrames, highResFrames);
/// var restoredFrame = model.Restore(lowResFrame);
/// </code>
///
/// Example usage (ONNX mode for inference only):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 64, inputWidth: 64, inputDepth: 3);
/// var model = new VRT&lt;double&gt;(arch, "vrt.onnx");
/// var restoredFrame = model.Restore(lowResFrame);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "VRT: A Video Restoration Transformer"
/// https://arxiv.org/abs/2201.12288
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VRT: A Video Restoration Transformer",
    "https://arxiv.org/abs/2201.12288",
    Year = 2022,
    Authors = "Jingyun Liang, Jiezhang Cao, Yuchen Fan, Kai Zhang, Rakesh Ranjan, Yawei Li, Radu Timofte, Luc Van Gool")]
public partial class VRT<T> : VideoSuperResolutionBase<T>
{
    private readonly VRTOptions _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this model uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// The ONNX inference session for the model.
    /// </summary>
    private readonly InferenceSession? _onnxSession;

    /// <summary>
    /// Path to the ONNX model file.
    /// </summary>
    private readonly string? _onnxModelPath;

    #endregion

    #region Native Mode Fields

    /// <summary>
    /// The optimizer used for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// Embedding dimension for the model.
    /// </summary>
    private readonly int _embedDim;

    /// <summary>
    /// Number of temporal frames processed together.
    /// </summary>
    private readonly int _numFrames;

    /// <summary>
    /// Number of transformer blocks.
    /// </summary>
    private readonly int _numBlocks;

    /// <summary>
    /// Upscaling factor for super-resolution.
    /// </summary>
    private readonly int _scaleFactor;

    /// <summary>
    /// Input frame height.
    /// </summary>
    private readonly int _inputHeight;

    /// <summary>
    /// Input frame width.
    /// </summary>
    private readonly int _inputWidth;

    #endregion

    #region Properties

    /// <summary>
    /// Gets whether this model uses native mode (true) or ONNX mode (false).
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets whether training is supported (only in native mode).
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;


    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public VRT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 3))
    {
    }

    /// <summary>
    /// Creates a VRT model using native layers for training and inference.
    /// </summary>
    /// <param name="architecture">Architecture for the video restoration network.</param>
    /// <param name="optimizer">Optional optimizer for training. Default: Adam.</param>
    /// <param name="lossFunction">Optional loss function. Default: MSE.</param>
    /// <param name="embedDim">Embedding dimension (default: 120).</param>
    /// <param name="numFrames">Number of frames to process together (default: 6).</param>
    /// <param name="numBlocks">Number of transformer blocks (default: 8).</param>
    /// <param name="scaleFactor">Upscaling factor (default: 4).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a trainable VRT model:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 64, inputWidth: 64, inputDepth: 3);
    /// var model = new VRT&lt;double&gt;(arch, scaleFactor: 4);
    /// </code>
    /// </para>
    /// </remarks>
    public VRT(
        NeuralNetworkArchitecture<T> architecture,
        VRTOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture: architecture,
            lossFunction ?? new CharbonnierLoss<T>(options?.CharbonnierEpsilon ?? new VRTOptions().CharbonnierEpsilon))
    {
        _options = options ?? new VRTOptions();
        _options.Validate();
        Options = _options;
        if (_options.EmbedDim < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.EmbedDim), _options.EmbedDim, "Embedding dimension must be at least 1.");
        if (_options.NumFrames < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumFrames), _options.NumFrames, "Number of frames must be at least 1.");
        if (_options.ScaleFactor < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.ScaleFactor), _options.ScaleFactor, "Scale factor must be at least 1.");

        _useNativeMode = true;
        _embedDim = _options.EmbedDim;
        _numFrames = _options.NumFrames;
        NumFrames = _options.NumFrames;
        _numBlocks = _options.NumBlocks;
        _scaleFactor = _options.ScaleFactor;
        ScaleFactor = _options.ScaleFactor;
        _inputHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 64;
        _inputWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 64;

        _lossFunction = lossFunction ?? new CharbonnierLoss<T>(_options.CharbonnierEpsilon);
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
            });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
 else SetBaseTrainOptimizer(optimizer);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a VRT model using a pretrained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pretrained ONNX model.</param>
    /// <param name="scaleFactor">Scale factor of the model (default: 4).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained model
    /// in ONNX format. Training is not supported in ONNX mode.
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 64, inputWidth: 64, inputDepth: 3);
    /// var model = new VRT&lt;double&gt;(arch, "vrt_sr_x4.onnx");
    /// var restoredFrame = model.Restore(lowResFrame);
    /// </code>
    /// </para>
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public VRT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        VRTOptions? options = null)
        : base(
            architecture: architecture,
            new CharbonnierLoss<T>(options?.CharbonnierEpsilon ?? new VRTOptions().CharbonnierEpsilon))
    {
        _options = options ?? new VRTOptions();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"VRT ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        _embedDim = _options.EmbedDim;
        _numFrames = _options.NumFrames;
        NumFrames = 6;
        _numBlocks = _options.NumBlocks;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _scaleFactor = _options.ScaleFactor;
        ScaleFactor = _options.ScaleFactor;
        _inputHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 64;
        _inputWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 64;
        _lossFunction = new CharbonnierLoss<T>(_options.CharbonnierEpsilon);

        try
        {
            _onnxSession = new InferenceSession(onnxModelPath);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load ONNX model: {ex.Message}", ex);
        }

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Restores a video frame using the VRT model.
    /// </summary>
    /// <param name="input">A clip <c>[T, C, H, W]</c>, a batch of clips <c>[B, T, C, H, W]</c>, or one frame
    /// <c>[C, H, W]</c>. Frames of a clip attend to each other; the output keeps the input's layout.</param>
    /// <returns>Restored video frame tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method enhances a video frame by:
    /// - Super-resolution: Making it higher resolution
    /// - Deblurring: Removing motion blur
    /// - Denoising: Removing visual noise
    /// </para>
    /// </remarks>
    public Tensor<T> Restore(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (_useNativeMode)
        {
            return PostprocessOutput(Forward(PreprocessFrames(input)));
        }
        else
        {
            return PostprocessOutput(PredictOnnx(PreprocessFrames(input)));
        }
    }

    /// <summary>
    /// Performs video super-resolution.
    /// </summary>
    /// <param name="lowResFrames">Low-resolution video frames.</param>
    /// <returns>High-resolution video frames.</returns>
    public Tensor<T> SuperResolve(Tensor<T> lowResFrames)
    {
        return Restore(lowResFrames);
    }

    /// <summary>
    /// Performs video deblurring.
    /// </summary>
    /// <param name="blurryFrames">Blurry video frames.</param>
    /// <returns>Deblurred video frames.</returns>
    public Tensor<T> Deblur(Tensor<T> blurryFrames)
    {
        return Restore(blurryFrames);
    }

    /// <summary>
    /// Performs video denoising.
    /// </summary>
    /// <param name="noisyFrames">Noisy video frames.</param>
    /// <returns>Denoised video frames.</returns>
    public Tensor<T> Denoise(Tensor<T> noisyFrames)
    {
        return Restore(noisyFrames);
    }

    #endregion

    #region Inference

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// VRT's defining operation is temporal mutual self-attention: features of each frame attend to the other frames
    /// of the clip (Liang et al. 2022, Sec. 3.2). The conv stack here approximates the spatial part of each block; after
    /// every residual block the frames of each clip exchange information through a parameter-free per-pixel
    /// attention across time (<see cref="TemporalMix"/>), so an output frame depends on its neighbors. Before this,
    /// every frame was restored independently and a <c>[B, T, C, H, W]</c> clip threw.
    /// </para>
    /// </remarks>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        int clips, frames;
        Tensor<T> result;
        switch (input.Rank)
        {
            case 3:
                clips = 1; frames = 1;
                result = Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
                break;
            case 4:
                clips = 1; frames = input.Shape[0];
                result = input;
                break;
            case 5:
                clips = input.Shape[0]; frames = input.Shape[1];
                result = Engine.Reshape(input, new[] { clips * frames, input.Shape[2], input.Shape[3], input.Shape[4] });
                break;
            default:
                throw new ArgumentException(
                    $"VRT expects [C, H, W], [T, C, H, W] or [B, T, C, H, W]; got rank {input.Rank}.", nameof(input));
        }

        foreach (var layer in Layers)
        {
            result = layer.Forward(result);
            if (frames > 1 && layer is ResidualLayer<T>)
                result = TemporalMix(result, clips, frames);
        }

        return input.Rank switch
        {
            3 => Engine.Reshape(result, new[] { result.Shape[1], result.Shape[2], result.Shape[3] }),
            5 => Engine.Reshape(result, new[] { clips, frames, result.Shape[1], result.Shape[2], result.Shape[3] }),
            _ => result,
        };
    }

    /// <summary>
    /// Residual per-pixel attention across the frames of each clip: at every spatial position the <c>T</c> frame
    /// features (<c>C</c> channels each) are queries, keys and values of one softmax attention with scale
    /// <c>1 / sqrt(C)</c> on the layer-normalized features, and the attended features are added back. <paramref name="features"/> is
    /// <c>[clips * frames, C, H, W]</c>, with at least two channels.
    /// </summary>
    internal Tensor<T> TemporalMix(Tensor<T> features, int clips, int frames)
    {
        int c = features.Shape[1], h = features.Shape[2], w = features.Shape[3];
        // Checked here because a lazily shaped layer has no channel count when the network is built, and a single frame
        // needs no attention, so such a stack still restores frame by frame.
        if (c == 1)
            throw new InvalidOperationException(
                "VRT can't exchange information between frames through a residual layer with one output channel: the "
                + "normalization in front of the attention turns every single-channel feature into zero. Give the "
                + "residual layers (or VRTOptions.EmbedDim) at least 2 channels, or restore the frames one at a time.");
        var tokens = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(features, new[] { clips, frames, c, h * w }), new[] { 0, 3, 1, 2 }),
            new[] { clips * h * w, frames, c });
        // VRT's attention blocks are pre-norm: x + Attention(LayerNorm(x)). Without the normalization every block added
        // a copy of the features to themselves, so they doubled per block and the default depth gave a fresh network an
        // output near 1e8, whose gradients overflow and leave the weights as they are.
        var normalized = AiDotNet.ComputerVision.CvTensorOps<T>.LayerNormLastAxis(
            tokens, Tensor<T>.CreateDefault(new[] { c }, NumOps.One), new Tensor<T>(new[] { c }), 1e-5);
        var attended = AiDotNet.ComputerVision.CvTensorOps<T>.MultiHeadAttention(
            normalized, normalized, normalized, 1, 1.0 / Math.Sqrt(c));
        var back = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { clips, h * w, frames, c }), new[] { 0, 2, 3, 1 }),
            new[] { clips * frames, c, h, w });
        return Engine.TensorAdd(features, back);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The native path runs this model's own graph rather than the base layer walk, so it records the outside-step
    /// read itself, exactly as the base method does before its forward.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode) return base.ForwardForTraining(input);
        MarkTrainingForwardOutsideOwnStep();
        return Forward(PreprocessFrames(input));
    }

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => PreprocessFrames(target);

    /// <summary>
    /// Performs inference using the ONNX model.
    /// </summary>
    private Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = TensorCopyHelper.CastLogical<T, float>(input).ToArray();

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = _onnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new Tensor<float>(outputTensor.ToDenseTensor().Buffer.ToArray(), [(int)outputTensor.Length])
            .Cast<T>().ToArray();

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Restore(input);
    }

    #endregion

    #region Layer Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
        {
            ClearLayers();
            return;
        }

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            int inputChannels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            int inputHeight = Architecture.InputHeight > 0 ? Architecture.InputHeight : 64;
            int inputWidth = Architecture.InputWidth > 0 ? Architecture.InputWidth : 64;

            Layers.AddRange(LayerHelper<T>.CreateDefaultVRTLayers(
                inputChannels: inputChannels,
                inputHeight: inputHeight,
                inputWidth: inputWidth,
                embedDim: _embedDim,
                numFrames: _numFrames,
                numBlocks: _numBlocks,
                scaleFactor: _scaleFactor));
        }
    }

    #endregion

    #region Serialization

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "VRT" },
            { "EmbedDim", _embedDim },
            { "NumFrames", _numFrames },
            { "NumBlocks", _numBlocks },
            { "ScaleFactor", _scaleFactor },
            { "InputHeight", _inputHeight },
            { "InputWidth", _inputWidth },
            { "UseNativeMode", _useNativeMode }
        };

        if (!_useNativeMode && _onnxModelPath != null)
        {
            additionalInfo["OnnxModelPath"] = _onnxModelPath;
        }

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region Base Class Abstract Methods

    /// <inheritdoc/>
    public override Tensor<T> Upscale(Tensor<T> lowResFrames)
    {
        return Restore(lowResFrames);
    }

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
