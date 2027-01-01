using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video.Understanding;

/// <summary>
/// InternVideo2: Scaling Video Foundation Models for Multimodal Video Understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// InternVideo2 is a state-of-the-art video understanding model that combines:
/// - Video-text contrastive learning
/// - Masked video modeling
/// - Video-text generative learning
/// </para>
/// <para>
/// <b>For Beginners:</b> InternVideo2 understands video content by analyzing frames
/// and learning relationships between visual content and language. It can:
/// - Classify videos (what's happening?)
/// - Find videos matching text descriptions
/// - Answer questions about video content
/// - Generate video captions
///
/// Example usage (native mode for training):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3);
/// var model = new InternVideo2&lt;double&gt;(arch);
/// model.Train(videoFrames, expectedEmbedding);
/// var embedding = model.EncodeVideo(videoFrames);
/// </code>
///
/// Example usage (ONNX mode for inference only):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3);
/// var model = new InternVideo2&lt;double&gt;(arch, "internvideo2.onnx");
/// var embedding = model.EncodeVideo(videoFrames);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "InternVideo2: Scaling Video Foundation Models for Multimodal Video Understanding"
/// https://arxiv.org/abs/2403.15377
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("InternVideo2: Scaling Video Foundation Models for Multimodal Video Understanding",
    "https://arxiv.org/abs/2403.15377",
    Year = 2024,
    Authors = "Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Guo Chen, Baoqi Pei, Rongkun Zheng, Jilan Xu, Zun Wang, Yansong Shi, Tianxiang Jiang, Songze Li, Hongjie Zhang, Yifei Huang, Yu Qiao, Yali Wang, Limin Wang")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class InternVideo2<T> : NeuralNetworkBase<T>
{
    private readonly InternVideo2Options _options;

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

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => base.TrainingOptimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// Embedding dimension for the model.
    /// </summary>
    private readonly int _embedDim;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private readonly int _numHeads;

    /// <summary>
    /// Number of encoder layers.
    /// </summary>
    private readonly int _numEncoderLayers;

    /// <summary>
    /// Number of video frames to process.
    /// </summary>
    private readonly int _numFrames;

    /// <summary>
    /// Patch size for tokenization.
    /// </summary>
    private readonly int _patchSize;

    /// <summary>
    /// Input image size.
    /// </summary>
    private readonly int _imageSize;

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

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    internal int EmbedDim => _embedDim;

    /// <summary>
    /// Gets the number of frames processed.
    /// </summary>
    internal int NumFrames => _numFrames;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an InternVideo2 model using native layers for training and inference.
    /// </summary>
    /// <param name="architecture">Architecture for the video encoder.</param>
    /// <param name="optimizer">Optional optimizer for training. Default: Adam.</param>
    /// <param name="lossFunction">Optional loss function. Default: MSE.</param>
    /// <param name="embedDim">Embedding dimension (default: 768).</param>
    /// <param name="numHeads">Number of attention heads (default: 12).</param>
    /// <param name="numEncoderLayers">Number of encoder layers (default: 12).</param>
    /// <param name="numFrames">Number of frames to process (default: 8).</param>
    /// <param name="patchSize">Patch size for tokenization (default: 14).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a trainable InternVideo2 model:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 224, inputWidth: 224, inputDepth: 3);
    /// var model = new InternVideo2&lt;double&gt;(arch);
    /// </code>
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public InternVideo2()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 400))
    {
    }

    public InternVideo2(
        NeuralNetworkArchitecture<T> architecture,
        InternVideo2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForRawScoreHead(architecture, new MeanSquaredErrorLoss<T>()))
    {
        _options = options ?? new InternVideo2Options();
        _options.Validate();
        Options = _options;
        if (_options.EmbedDim < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.EmbedDim), _options.EmbedDim, "Embedding dimension must be at least 1.");
        if (_options.NumEncoderLayers < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumEncoderLayers), _options.NumEncoderLayers, "Number of encoder layers must be at least 1.");
        if (_options.PatchSize < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.PatchSize), _options.PatchSize, "Patch size must be at least 1.");

        _useNativeMode = true;
        _embedDim = _options.EmbedDim;
        _numHeads = _options.NumHeads;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numFrames = _options.NumFrames;
        _patchSize = _options.PatchSize;
        _imageSize = architecture.InputHeight > 0 ? architecture.InputHeight : 224;

        _lossFunction = LossFunction;
        var trainingOptimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        if (optimizer is null) AdoptConfiguredOptimizer(trainingOptimizer);
        else SetBaseTrainOptimizer(trainingOptimizer);

        InitializeLayers();
    }

    /// <summary>
    /// Creates an InternVideo2 model using a pretrained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pretrained ONNX model.</param>
    /// <param name="embedDim">Embedding dimension of the model (default: 768).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained model
    /// in ONNX format. Training is not supported in ONNX mode.
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 224, inputWidth: 224, inputDepth: 3);
    /// var model = new InternVideo2&lt;double&gt;(arch, "internvideo2.onnx");
    /// var embedding = model.EncodeVideo(videoFrames);
    /// </code>
    /// </para>
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public InternVideo2(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        InternVideo2Options? options = null)
        : base(architecture: architecture, NeuralNetworkHelper<T>.GetDefaultLossForRawScoreHead(architecture, new MeanSquaredErrorLoss<T>()))
    {
        _options = options ?? new InternVideo2Options();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"InternVideo2 ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _embedDim = _options.EmbedDim;
        _numHeads = _options.NumHeads;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numFrames = _options.NumFrames;
        _patchSize = _options.PatchSize;
        _imageSize = architecture.InputHeight > 0 ? architecture.InputHeight : 224;
        _lossFunction = LossFunction;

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
    /// Encodes a video clip into one embedding vector.
    /// </summary>
    /// <param name="videoFrames">
    /// One clip <c>[N, C, H, W]</c> (N frames), a single frame <c>[C, H, W]</c>, or a batch of clips
    /// <c>[B, N, C, H, W]</c>.
    /// </param>
    /// <returns>The clip embedding <c>[D]</c>, or <c>[B, D]</c> for a batch of clips.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method converts video frames into a fixed-size
    /// vector that represents the video content. Similar videos will have similar embeddings.
    /// </para>
    /// <para>
    /// Every encoder block mixes the frames: at each patch position the tokens of all frames attend to each other
    /// (<c>softmax(x x^T / sqrt(D)) x</c> over the frame axis, through the block's temporal projection when it has
    /// one), and the patch tokens of every frame are then average-pooled into one clip token before the output
    /// projection, as InternVideo2 pools its spatiotemporal tokens into one video embedding. This used to run the
    /// layers with the frame axis as the batch axis, so it returned one token map per frame and frame 0's output
    /// never depended on the other frames.
    /// </para>
    /// </remarks>
    public Tensor<T> EncodeVideo(Tensor<T> videoFrames)
    {
        if (videoFrames is null)
            throw new ArgumentNullException(nameof(videoFrames));

        if (_useNativeMode)
        {
            return EncodeVideoNative(videoFrames);
        }
        else
        {
            return PredictOnnx(videoFrames);
        }
    }

    /// <summary>
    /// Computes similarity between video and text embeddings.
    /// </summary>
    /// <param name="videoEmbedding">Video embedding from EncodeVideo.</param>
    /// <param name="textEmbedding">Text embedding from a text encoder.</param>
    /// <returns>Cosine similarity score.</returns>
    public T ComputeSimilarity(Tensor<T> videoEmbedding, Tensor<T> textEmbedding)
    {
        if (videoEmbedding is null)
            throw new ArgumentNullException(nameof(videoEmbedding));
        if (textEmbedding is null)
            throw new ArgumentNullException(nameof(textEmbedding));

        return ComputeCosineSimilarity(videoEmbedding, textEmbedding);
    }

    #endregion

    #region Inference

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var result = input;
        foreach (var layer in Layers)
        {
            result = layer.Forward(result);
        }
        return result;
    }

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
        return EncodeVideo(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Training runs the same clip encoder as inference (temporal attention and clip pooling are not part of a
    /// sequential walk over <c>Layers</c>), so gradients reach every layer the embedding depends on.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is not supported in ONNX mode.");
        return EncodeVideoNative(input);
    }

    private bool _lazyShapesWarmed;

    /// <inheritdoc/>
    /// <remarks>
    /// The base walk would push the global-pooling output's shape into the output projection, which receives the
    /// pooled <c>[B, D]</c> clip token here. Resolve every layer through the real encoder on a one-frame clip.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (!_useNativeMode || _lazyShapesWarmed) return;
        _lazyShapesWarmed = true;
        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        int height = Architecture.InputHeight > 0 ? Architecture.InputHeight : 224;
        int width = Architecture.InputWidth > 0 ? Architecture.InputWidth : 224;
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try { _ = EncodeVideoNative(new Tensor<T>([1, channels, height, width])); }
        finally { if (wasTraining) SetTrainingMode(true); }
    }

    /// <summary>
    /// The native clip encoder: patch embedding, encoder blocks with temporal attention across the clip's frames,
    /// spatiotemporal average pooling and the output projection.
    /// </summary>
    private Tensor<T> EncodeVideoNative(Tensor<T> videoFrames)
    {
        int clips, frames;
        Tensor<T> flat;
        switch (videoFrames.Rank)
        {
            case 3:
                clips = 1; frames = 1;
                flat = Engine.Reshape(videoFrames, [1, videoFrames.Shape[0], videoFrames.Shape[1], videoFrames.Shape[2]]);
                break;
            case 4:
                clips = 1; frames = videoFrames.Shape[0];
                flat = videoFrames;
                break;
            case 5:
                clips = videoFrames.Shape[0]; frames = videoFrames.Shape[1];
                flat = Engine.Reshape(videoFrames,
                    [clips * frames, videoFrames.Shape[2], videoFrames.Shape[3], videoFrames.Shape[4]]);
                break;
            default:
                throw new ArgumentException(
                    $"InternVideo2 expects [C, H, W], [N, C, H, W] or [B, N, C, H, W]; got rank {videoFrames.Rank}.",
                    nameof(videoFrames));
        }

        Tensor<T> pooled;
        int projectionIndex;
        if (TryGetDefaultLayout(out var blocks))
        {
            var x = Layers[0].Forward(flat);                                         // [B*N, D, h, w]
            foreach (var (spatial, temporal, expand, contract) in blocks)
            {
                x = Layers[spatial].Forward(x);
                var mixed = TemporalAttention(x, clips, frames);
                x = Engine.TensorAdd(x, temporal >= 0 ? Layers[temporal].Forward(mixed) : mixed);
                x = Layers[contract].Forward(Layers[expand].Forward(x));
            }

            // Average over every patch of every frame of the clip: [B*N, D, h, w] -> [B, D].
            int d = x.Shape[1];
            var tokens = Engine.Reshape(x, [clips, frames, d, x.Shape[2] * x.Shape[3]]);
            pooled = Engine.ReduceMean(Engine.ReduceMean(tokens, [3], false), [1], false);
            projectionIndex = Layers.Count - 1;
        }
        else
        {
            // A caller-supplied stack: run ALL of it on every frame, then average the clip's finished frame embeddings.
            // Stopping before the last layer assumed it was a projection; a stack ending in GlobalPoolingLayer was then
            // flattened before its spatial pooling and embedded raw pixels. A single frame gives exactly its own output.
            var x = flat;
            foreach (var layer in Layers) x = layer.Forward(x);
            int perFrame = x.Length / (clips * frames);
            pooled = Engine.ReduceMean(Engine.Reshape(x, [clips, frames, perFrame]), [1], false);
            projectionIndex = -1;
        }

        var embedding = projectionIndex >= 0 ? Layers[projectionIndex].Forward(pooled) : pooled;
        return videoFrames.Rank == 5 ? embedding : Engine.Reshape(embedding, [embedding.Length]);
    }

    /// <summary>
    /// Attention across the frames of each clip at every patch position: tokens <c>[B*N, D, h, w]</c>,
    /// <c>softmax(x x^T / sqrt(D)) x</c> over the N frames.
    /// </summary>
    internal Tensor<T> TemporalAttention(Tensor<T> x, int clips, int frames)
    {
        int d = x.Shape[1], h = x.Shape[2], w = x.Shape[3], hw = h * w;
        var tokens = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(x, [clips, frames, d, hw]), [0, 3, 1, 2]), [clips * hw, frames, d]);
        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(tokens, Engine.TensorPermute(tokens, [0, 2, 1])), NumOps.FromDouble(1.0 / Math.Sqrt(d)));
        var mixed = Engine.BatchMatMul(Engine.Softmax(scores, axis: -1), tokens);       // [B*hw, N, D]
        return Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(mixed, [clips, hw, frames, d]), [0, 2, 3, 1]), [clips * frames, d, h, w]);
    }

    /// <summary>
    /// Recognizes the layer list <see cref="LayerHelper{T}.CreateDefaultInternVideo2Layers"/> builds: a patch
    /// embedding, then per block a spatial projection, a temporal projection on odd blocks and a two-layer FFN, then
    /// global pooling and the output projection.
    /// </summary>
    private bool TryGetDefaultLayout(out List<(int Spatial, int Temporal, int Expand, int Contract)> blocks)
    {
        blocks = new List<(int, int, int, int)>();
        // Only the factory's own stack has this topology. A caller-supplied list can match the counts and endpoints
        // ([Conv, Flatten, Dense, Dense, GlobalPooling, Dense] with one block does) while its middle is something
        // else entirely, so caller stacks always take the sequential per-frame path.
        if (Architecture.Layers is { Count: > 0 }) return false;
        int index = 1;
        for (int i = 0; i < _numEncoderLayers; i++)
        {
            int spatial = index++;
            int temporal = i % 2 == 1 ? index++ : -1;
            int expand = index++;
            int contract = index++;
            blocks.Add((spatial, temporal, expand, contract));
        }

        return Layers.Count == index + 2
            && Layers[0] is ConvolutionalLayer<T>
            && Layers[index] is GlobalPoolingLayer<T>
            && Layers[index + 1] is DenseLayer<T>;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Computes cosine similarity between two tensors.
    /// </summary>
    private T ComputeCosineSimilarity(Tensor<T> a, Tensor<T> b)
    {
        return NumOps.FromDouble(VectorHelper.CosineSimilarity(a.ToVector(), b.ToVector()));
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
            int inputHeight = Architecture.InputHeight > 0 ? Architecture.InputHeight : 224;
            int inputWidth = Architecture.InputWidth > 0 ? Architecture.InputWidth : 224;

            Layers.AddRange(LayerHelper<T>.CreateDefaultInternVideo2Layers(
                inputChannels: inputChannels,
                inputHeight: inputHeight,
                inputWidth: inputWidth,
                embedDim: _embedDim,
                numEncoderLayers: _numEncoderLayers,
                patchSize: _patchSize));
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
            { "ModelName", "InternVideo2" },
            { "EmbedDim", _embedDim },
            { "NumHeads", _numHeads },
            { "NumEncoderLayers", _numEncoderLayers },
            { "NumFrames", _numFrames },
            { "PatchSize", _patchSize },
            { "ImageSize", _imageSize },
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
}
