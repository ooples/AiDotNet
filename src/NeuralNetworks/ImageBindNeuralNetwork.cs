using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Onnx;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tokenization.Interfaces;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.Validation;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// ImageBind neural network for binding multiple modalities (6+) into a shared embedding space.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ImageBind learns a joint embedding space across multiple modalities: images, text, audio, depth,
/// thermal, and IMU data. It uses images as a binding modality - since web data contains
/// many (image, text) pairs, (image, audio) pairs from videos, etc., the model can learn
/// cross-modal relationships even without direct pairs between all modalities.
/// </para>
/// <para><b>For Beginners:</b> ImageBind connects ALL types of data together!
///
/// Architecture overview:
/// 1. Modality-Specific Encoders: Each modality has its own encoder (ViT for images, Transformer for text, etc.)
/// 2. Projection Heads: Map each modality's features to the shared embedding space
/// 3. Contrastive Learning: Align modalities using image as the bridge modality
///
/// Key capabilities:
/// - Cross-modal retrieval: Find images matching audio, text matching video, etc.
/// - Zero-shot classification: Classify any modality using text labels
/// - Emergent alignment: Compare modalities never directly paired during training
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ImageBindNeuralNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var embedding = result.Predict(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ImageBind: One Embedding Space To Bind Them All", "https://arxiv.org/abs/2305.05665", Year = 2023, Authors = "Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, Ishan Misra")]
public partial class ImageBindNeuralNetwork<T> : MultimodalModelLayoutBase<T>, IImageBindModel<T>
{
    private readonly ImageBindOptions _options;

    #region Execution Mode

    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    private readonly InferenceSession? _imageEncoder;
    private readonly InferenceSession? _textEncoder;
    private readonly InferenceSession? _audioEncoder;
    private readonly string _imageOutputName = string.Empty;
    private readonly string _textOutputName = string.Empty;
    private readonly string _audioOutputName = string.Empty;
    private const OnnxEmbeddingLayouts EmbeddingLayouts = OnnxEmbeddingLayouts.Vector
        | OnnxEmbeddingLayouts.BatchedVector | OnnxEmbeddingLayouts.FirstToken;

    /// <summary>
    /// Mel bins in the audio spectrogram. The ONNX audio graph's frequency axis and the feature extractor that fills
    /// it must agree, so both read this one value.
    /// </summary>
    private const int AudioMelBins = 128;
    private readonly string? _imageEncoderPath;
    private readonly string? _textEncoderPath;
    private readonly string? _audioEncoderPath;

    #endregion

    #region Native Mode Fields

    // Image encoder layers
    private readonly List<ILayer<T>> _imageEncoderLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _imageClsToken;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _imagePositionalEmbeddings;
    private ILayer<T>? _imagePatchEmbedding;
    private ILayer<T>? _imageProjection;

    // Text encoder layers
    private readonly List<ILayer<T>> _textEncoderLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _textPositionalEmbeddings;
    private ILayer<T>? _textTokenEmbedding;
    private ILayer<T>? _textProjection;

    // Audio encoder layers (uses spectrogram input)
    private readonly List<ILayer<T>> _audioEncoderLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _audioPositionalEmbeddings;
    private int _audioFrameCount;
    private ILayer<T>? _audioConv;
    private ILayer<T>? _audioProjection;

    // Thermal encoder (similar to image encoder)
    private readonly List<ILayer<T>> _thermalEncoderLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _thermalClsToken;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _thermalPositionalEmbeddings;
    private ILayer<T>? _thermalPatchEmbedding;
    private ILayer<T>? _thermalProjection;

    // Depth encoder
    private readonly List<ILayer<T>> _depthEncoderLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _depthClsToken;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _depthPositionalEmbeddings;
    private ILayer<T>? _depthPatchEmbedding;
    private ILayer<T>? _depthProjection;

    // IMU encoder
    private readonly List<ILayer<T>> _imuEncoderLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _imuPositionalEmbeddings;
    private ILayer<T>? _imuEmbedding;
    private ILayer<T>? _imuProjection;

    // Video encoder (temporal aggregation over frames)
    private readonly List<ILayer<T>> _videoTemporalLayers = [];
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _videoTemporalPositionalEmbeddings;
    private ILayer<T>? _videoProjection;

    #endregion

    #region Shared Fields

    private readonly ITokenizer _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly int _embeddingDimension;
    private readonly int _maxSequenceLength;
    private readonly int _imageSize;
    private readonly int _hiddenDim;
    private readonly int _numEncoderLayers;
    private readonly int _numHeads;
    private readonly int _patchSize;
    private readonly int _vocabularySize;
    private readonly int _audioSampleRate;
    private readonly int _audioMaxDuration;
    private readonly int _imuTimesteps;
    private readonly int _numVideoFrames;
    private readonly IReadOnlyList<ModalityType> _supportedModalities;

    #endregion

    #region IImageBindModel Properties

    /// <inheritdoc/>
    public int EmbeddingDimension => _embeddingDimension;

    /// <inheritdoc/>
    public IReadOnlyList<ModalityType> SupportedModalities => _supportedModalities;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an ImageBind network using pretrained ONNX models.
    /// </summary>
    public ImageBindNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderPath,
        string textEncoderPath,
        string audioEncoderPath,
        ITokenizer tokenizer,
        ImageBindOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new ImageBindOptions();
        _options.ValidateOnnx();
        Options = _options;
        if (string.IsNullOrWhiteSpace(imageEncoderPath))
            throw new ArgumentException("Image encoder path cannot be null or empty.", nameof(imageEncoderPath));
        if (string.IsNullOrWhiteSpace(textEncoderPath))
            throw new ArgumentException("Text encoder path cannot be null or empty.", nameof(textEncoderPath));
        if (string.IsNullOrWhiteSpace(audioEncoderPath))
            throw new ArgumentException("Audio encoder path cannot be null or empty.", nameof(audioEncoderPath));
        if (!File.Exists(imageEncoderPath))
            throw new FileNotFoundException($"Image encoder model not found: {imageEncoderPath}");
        if (!File.Exists(textEncoderPath))
            throw new FileNotFoundException($"Text encoder model not found: {textEncoderPath}");
        if (!File.Exists(audioEncoderPath))
            throw new FileNotFoundException($"Audio encoder model not found: {audioEncoderPath}");

        _useNativeMode = false;
        _imageEncoderPath = imageEncoderPath;
        _textEncoderPath = textEncoderPath;
        _audioEncoderPath = audioEncoderPath;
        _embeddingDimension = _options.EmbeddingDimension;
        _maxSequenceLength = _options.MaxSequenceLength;
        _imageSize = _options.ImageSize;
        _audioSampleRate = _options.AudioSampleRate;
        _audioMaxDuration = _options.AudioMaxDuration;
        _patchSize = _options.PatchSize;
        _hiddenDim = _options.HiddenDim;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numHeads = _options.NumHeads;
        _vocabularySize = _options.VocabSize;
        _imuTimesteps = _options.ImuTimesteps;
        _numVideoFrames = _options.NumVideoFrames;

        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;

        _supportedModalities = new List<ModalityType>
        {
            ModalityType.Image, ModalityType.Text, ModalityType.Audio,
            ModalityType.Video, ModalityType.Thermal, ModalityType.Depth, ModalityType.IMU
        }.AsReadOnly();

        InferenceSession? imageEncoder = null;
        InferenceSession? textEncoder = null;
        InferenceSession? audioEncoder = null;

        try
        {
            imageEncoder = new InferenceSession(imageEncoderPath);
            textEncoder = new InferenceSession(textEncoderPath);
            audioEncoder = new InferenceSession(audioEncoderPath);
            var imageGraph = new OnnxGraphSignature(OnnxModelRole.ImageEncoder, imageEncoder);
            var textGraph = new OnnxGraphSignature(OnnxModelRole.TextEncoder, textEncoder);
            var audioGraph = new OnnxGraphSignature(OnnxModelRole.AudioEncoder, audioEncoder);
            imageGraph.RequireInputSet("pixel_values");
            imageGraph.RequireInput("pixel_values", OnnxTensors.TensorElementType.Float, 1, 3, _imageSize, _imageSize);
            textGraph.RequireInputSet("input_ids", "attention_mask");
            textGraph.RequireInput("input_ids", OnnxTensors.TensorElementType.Int64, 1, _maxSequenceLength);
            textGraph.RequireInput("attention_mask", OnnxTensors.TensorElementType.Int64, 1, _maxSequenceLength);
            audioGraph.RequireInputSet("input_values");
            // Waveform duration determines the time axis at execution; it is not the
            // native encoder's AudioMaxDuration/AudioSampleRate capacity calculation.
            audioGraph.RequireInputAxes("input_values", OnnxTensors.TensorElementType.Float, 1, 1, AudioMelBins, null);
            string imageOutput = imageGraph.RequireEmbeddingOutput(_embeddingDimension, EmbeddingLayouts);
            string textOutput = textGraph.RequireEmbeddingOutput(_embeddingDimension, EmbeddingLayouts);
            string audioOutput = audioGraph.RequireEmbeddingOutput(_embeddingDimension, EmbeddingLayouts);
            var configuration = new OnnxMultimodalConfiguration(_embeddingDimension, _maxSequenceLength,
                _imageSize, _tokenizer.VocabularySize, null, 3, imageGraph, textGraph, audioGraph);
            _imageEncoder = imageEncoder;
            _textEncoder = textEncoder;
            _audioEncoder = audioEncoder;
            _imageOutputName = imageOutput;
            _textOutputName = textOutput;
            _audioOutputName = audioOutput;
            OnnxConfiguration = configuration;
            _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
            _lossFunction = lossFunction ?? new CrossEntropyWithLogitsLoss<T>();
            InitializeLayers();
        }
        catch
        {
            try { audioEncoder?.Dispose(); }
            catch (Exception disposeError)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "ImageBind construction failed and releasing its audioEncoder also failed " +
                    $"({disposeError.GetType().Name}: {disposeError.Message}).");
            }
            try { textEncoder?.Dispose(); }
            catch (Exception disposeError)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "ImageBind construction failed and releasing its textEncoder also failed " +
                    $"({disposeError.GetType().Name}: {disposeError.Message}).");
            }
            try { imageEncoder?.Dispose(); }
            catch (Exception disposeError)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "ImageBind construction failed and releasing its imageEncoder also failed " +
                    $"({disposeError.GetType().Name}: {disposeError.Message}).");
            }
            throw;
        }
    }

    /// <summary>
    /// Creates an ImageBind network using native library layers.
    /// </summary>
    public ImageBindNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        ImageBindOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new ImageBindOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _embeddingDimension = _options.EmbeddingDimension;
        _maxSequenceLength = _options.MaxSequenceLength;
        _imageSize = _options.ImageSize;
        _hiddenDim = _options.HiddenDim;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numHeads = _options.NumHeads;
        _patchSize = _options.PatchSize;
        _vocabularySize = _options.VocabSize;
        _audioSampleRate = _options.AudioSampleRate;
        _audioMaxDuration = _options.AudioMaxDuration;
        _imuTimesteps = _options.ImuTimesteps;
        _numVideoFrames = _options.NumVideoFrames;

        _supportedModalities = new List<ModalityType>
        {
            ModalityType.Image, ModalityType.Text, ModalityType.Audio,
            ModalityType.Video, ModalityType.Thermal, ModalityType.Depth, ModalityType.IMU
        }.AsReadOnly();

        _tokenizer = tokenizer ?? Tokenization.ClipTokenizerFactory.CreateSimple();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = lossFunction ?? new CrossEntropyWithLogitsLoss<T>();

        InitializeNativeLayers(_options.Channels);
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // ONNX mode initialization - models are already loaded
    }

    private void InitializeNativeLayers(int channels)
    {
        int numPatches = (_imageSize / _patchSize) * (_imageSize / _patchSize);

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateImageBindLayers(
                _imageSize, channels, _patchSize, _hiddenDim, _embeddingDimension,
                _numEncoderLayers, _numHeads, _vocabularySize, _maxSequenceLength,
                _audioSampleRate, _audioMaxDuration, _imuTimesteps, _numVideoFrames));
        }

        BindNativeLayers();

        // Initialize positional embeddings
        int audioPatchSize = 16;
        int audioSeqLen = (_audioSampleRate * _audioMaxDuration) / 160;
        audioSeqLen = (audioSeqLen / audioPatchSize) * audioPatchSize;
        if (audioSeqLen < audioPatchSize) audioSeqLen = audioPatchSize;

        _imageClsToken = new Tensor<T>([1, _hiddenDim]);
        _imagePositionalEmbeddings = new Tensor<T>([numPatches + 1, _hiddenDim]);
        _textPositionalEmbeddings = new Tensor<T>([_maxSequenceLength, _hiddenDim]);
        // The audio patch embedding tiles the [1, mel, frames] spectrogram in both axes, so the grid has
        // (mel / P) * (frames / P) patches; a table sized only for the time axis left every patch past it unpositioned.
        int audioPatchCount = Math.Max(1, AudioMelBins / audioPatchSize) * (audioSeqLen / audioPatchSize);
        _audioFrameCount = audioSeqLen;
        _audioPositionalEmbeddings = new Tensor<T>([audioPatchCount, _hiddenDim]);
        _thermalClsToken = new Tensor<T>([1, _hiddenDim]);
        _thermalPositionalEmbeddings = new Tensor<T>([numPatches + 1, _hiddenDim]);
        _depthClsToken = new Tensor<T>([1, _hiddenDim]);
        _depthPositionalEmbeddings = new Tensor<T>([numPatches + 1, _hiddenDim]);
        _imuPositionalEmbeddings = new Tensor<T>([_imuTimesteps, _hiddenDim]);
        _videoTemporalPositionalEmbeddings = new Tensor<T>([_numVideoFrames, _hiddenDim]);

        InitializeWeights();
    }

    /// <summary>
    /// Rebinds the modality-specific views to the authoritative base layer graph.
    /// </summary>
    /// <remarks>
    /// The base deserializer replaces <see cref="NeuralNetworkBase{T}.Layers"/> with restored
    /// layer instances. Keeping the constructor-created references here would make prediction
    /// and training continue through fresh random layers while parameter enumeration and COW
    /// cloning operate on the restored graph.
    /// </remarks>
    private void BindNativeLayers()
    {
        _imageEncoderLayers.Clear();
        _textEncoderLayers.Clear();
        _audioEncoderLayers.Clear();
        _thermalEncoderLayers.Clear();
        _depthEncoderLayers.Clear();
        _imuEncoderLayers.Clear();
        _videoTemporalLayers.Clear();

        int imuLayerCount = Math.Min(6, _numEncoderLayers);

        // Distribute layers to internal sub-lists
        int idx = 0;

        // Image encoder: PatchEmbed + numEncoderLayers + projection
        _imagePatchEmbedding = Layers[idx++];
        for (int i = 0; i < _numEncoderLayers; i++)
            _imageEncoderLayers.Add(Layers[idx++]);
        _imageProjection = Layers[idx++];

        // Text encoder: EmbeddingLayer + numEncoderLayers + projection
        _textTokenEmbedding = Layers[idx++];
        for (int i = 0; i < _numEncoderLayers; i++)
            _textEncoderLayers.Add(Layers[idx++]);
        _textProjection = Layers[idx++];

        // Audio encoder: PatchEmbed + numEncoderLayers + projection
        _audioConv = Layers[idx++];
        for (int i = 0; i < _numEncoderLayers; i++)
            _audioEncoderLayers.Add(Layers[idx++]);
        _audioProjection = Layers[idx++];

        // Thermal encoder: PatchEmbed + numEncoderLayers + projection
        _thermalPatchEmbedding = Layers[idx++];
        for (int i = 0; i < _numEncoderLayers; i++)
            _thermalEncoderLayers.Add(Layers[idx++]);
        _thermalProjection = Layers[idx++];

        // Depth encoder: PatchEmbed + numEncoderLayers + projection
        _depthPatchEmbedding = Layers[idx++];
        for (int i = 0; i < _numEncoderLayers; i++)
            _depthEncoderLayers.Add(Layers[idx++]);
        _depthProjection = Layers[idx++];

        // IMU encoder: DenseLayer + imuLayerCount + projection
        _imuEmbedding = Layers[idx++];
        for (int i = 0; i < imuLayerCount; i++)
            _imuEncoderLayers.Add(Layers[idx++]);
        _imuProjection = Layers[idx++];

        // Video temporal: 4 layers + projection
        for (int i = 0; i < 4; i++)
            _videoTemporalLayers.Add(Layers[idx++]);
        _videoProjection = Layers[idx++];
    }

    private void InitializeWeights()
    {
        var random = RandomHelper.CreateSeededRandom(42);
        double scale = 0.02;

        InitializeMatrix(_imageClsToken, random, scale);
        InitializeMatrix(_imagePositionalEmbeddings, random, scale);
        InitializeMatrix(_textPositionalEmbeddings, random, scale);
        InitializeMatrix(_audioPositionalEmbeddings, random, scale);
        InitializeMatrix(_thermalClsToken, random, scale);
        InitializeMatrix(_thermalPositionalEmbeddings, random, scale);
        InitializeMatrix(_depthClsToken, random, scale);
        InitializeMatrix(_depthPositionalEmbeddings, random, scale);
        InitializeMatrix(_imuPositionalEmbeddings, random, scale);
        InitializeMatrix(_videoTemporalPositionalEmbeddings, random, scale);
    }

    private void InitializeMatrix(Tensor<T>? matrix, Random random, double scale)
    {
        if (matrix is null || matrix.Length == 0) return;

        ConversionsHelper.FillFromSamples(matrix.AsWritableSpan(), () => random.NextDouble() * scale - scale / 2);
    }

    #endregion

    #region IImageBindModel Implementation

    /// <inheritdoc/>
    public Vector<T> GetImageEmbedding(Tensor<T> image)
    {
        if (_useNativeMode)
        {
            return EncodeImageNative(image);
        }
        else
        {
            return EncodeImageOnnx(image);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetTextEmbedding(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty.", nameof(text));

        if (_useNativeMode)
        {
            return EncodeTextNative(text);
        }
        else
        {
            return EncodeTextOnnx(text);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetAudioEmbedding(Tensor<T> audioWaveform, int sampleRate = 16000)
    {
        if (_useNativeMode)
        {
            return EncodeAudioNative(audioWaveform, sampleRate);
        }
        else
        {
            return EncodeAudioOnnx(audioWaveform, sampleRate);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetVideoEmbedding(IEnumerable<Tensor<T>> frames)
    {
        var frameList = frames.ToList();
        if (frameList.Count == 0)
            throw new ArgumentException("Frames cannot be empty.", nameof(frames));

        if (_useNativeMode)
        {
            return EncodeVideoNative(frameList);
        }
        else
        {
            // Fall back to image encoding for first frame in ONNX mode
            return EncodeImageOnnx(frameList[0]);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetThermalEmbedding(Tensor<T> thermalImage)
    {
        if (_useNativeMode)
        {
            return EncodeThermalNative(thermalImage);
        }
        else
        {
            // Fall back to image encoding in ONNX mode. A thermal map is single-channel and the image graph takes
            // three, so it is expanded exactly as the depth path does; passing it through unchanged failed the
            // image-shape contract on every call.
            var thermalAs3D = ExpandToThreeChannels(thermalImage);
            return EncodeImageOnnx(thermalAs3D);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetDepthEmbedding(Tensor<T> depthMap)
    {
        if (_useNativeMode)
        {
            return EncodeDepthNative(depthMap);
        }
        else
        {
            // Fall back to image encoding in ONNX mode
            var depthAs3D = ExpandToThreeChannels(depthMap);
            return EncodeImageOnnx(depthAs3D);
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetIMUEmbedding(Tensor<T> imuData)
    {
        if (_useNativeMode)
        {
            return EncodeIMUNative(imuData);
        }
        else
        {
            throw new NotSupportedException("IMU encoding is only supported in native mode.");
        }
    }

    /// <inheritdoc/>
    public Vector<T> GetEmbedding(ModalityType modality, object data)
    {
        return modality switch
        {
            ModalityType.Image => GetImageEmbedding((Tensor<T>)data),
            ModalityType.Text => GetTextEmbedding((string)data),
            ModalityType.Audio => GetAudioEmbedding((Tensor<T>)data),
            ModalityType.Video => GetVideoEmbedding((IEnumerable<Tensor<T>>)data),
            ModalityType.Thermal => GetThermalEmbedding((Tensor<T>)data),
            ModalityType.Depth => GetDepthEmbedding((Tensor<T>)data),
            ModalityType.IMU => GetIMUEmbedding((Tensor<T>)data),
            _ => throw new ArgumentException($"Unsupported modality: {modality}", nameof(modality))
        };
    }

    /// <inheritdoc/>
    public T ComputeCrossModalSimilarity(Vector<T> embedding1, Vector<T> embedding2)
    {
        int length = Math.Min(embedding1.Length, embedding2.Length);
        if (length <= 0)
        {
            return NumOps.Zero;
        }

        var left = embedding1.Length == length ? embedding1 : embedding1.GetSubVector(0, length);
        var right = embedding2.Length == length ? embedding2 : embedding2.GetSubVector(0, length);
        return Engine.DotProduct(left, right);
    }

    /// <inheritdoc/>
    public IEnumerable<(int Index, T Score)> CrossModalRetrieval(
        Vector<T> queryEmbedding,
        IEnumerable<Vector<T>> targetEmbeddings,
        int topK = 10)
    {
        var embeddings = targetEmbeddings.ToList();
        var rawScores = new T[embeddings.Count];

        for (int i = 0; i < embeddings.Count; i++)
        {
            rawScores[i] = ComputeCrossModalSimilarity(queryEmbedding, embeddings[i]);
        }

        var sortKeys = ConversionsHelper.ToDoubles<T>(rawScores);
        return Enumerable.Range(0, rawScores.Length)
            .OrderByDescending(i => sortKeys[i])
            .Take(topK)
            .Select(i => (Index: i, Score: rawScores[i]));
    }

    /// <inheritdoc/>
    public Dictionary<string, T> ZeroShotClassify(
        ModalityType modality,
        object data,
        IEnumerable<string> classLabels)
    {
        var labels = classLabels.ToList();

        // Handle empty label set
        if (labels.Count == 0)
        {
            return new Dictionary<string, T>();
        }

        var dataEmbedding = GetEmbedding(modality, data);
        var textEmbeddings = labels.Select(l => GetTextEmbedding($"a photo of {l}")).ToList();

        var similarities = new List<T>();
        foreach (var textEmb in textEmbeddings)
        {
            similarities.Add(ComputeCrossModalSimilarity(dataEmbedding, textEmb));
        }

        var probabilities = Softmax(similarities);

        var result = new Dictionary<string, T>();
        for (int i = 0; i < labels.Count; i++)
        {
            result[labels[i]] = probabilities[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public (ModalityType Modality, object Data, T Score) FindBestMatch(
        ModalityType queryModality,
        object queryData,
        IEnumerable<(ModalityType Modality, object Data)> candidates)
    {
        var candidateList = candidates.ToList();

        // Handle empty candidates set
        if (candidateList.Count == 0)
        {
            throw new ArgumentException("Candidates collection cannot be empty.", nameof(candidates));
        }

        var queryEmbedding = GetEmbedding(queryModality, queryData);

        T bestScore = NumOps.MinValue;
        int bestIndex = 0;

        for (int i = 0; i < candidateList.Count; i++)
        {
            var candidateEmbedding = GetEmbedding(candidateList[i].Modality, candidateList[i].Data);
            var score = ComputeCrossModalSimilarity(queryEmbedding, candidateEmbedding);

            if (NumOps.GreaterThan(score, bestScore))
            {
                bestScore = score;
                bestIndex = i;
            }
        }

        return (candidateList[bestIndex].Modality, candidateList[bestIndex].Data, bestScore);
    }

    /// <inheritdoc/>
    public T ComputeEmergentAudioTextSimilarity(Tensor<T> audio, string text)
    {
        var audioEmbedding = GetAudioEmbedding(audio);
        var textEmbedding = GetTextEmbedding(text);
        return ComputeCrossModalSimilarity(audioEmbedding, textEmbedding);
    }

    /// <inheritdoc/>
    public IEnumerable<(string Description, T Score)> GenerateDescriptions(
        ModalityType modality,
        object data,
        IEnumerable<string> candidateDescriptions,
        int topK = 5)
    {
        var dataEmbedding = GetEmbedding(modality, data);
        var descriptions = candidateDescriptions.ToList();
        var rawScores = new T[descriptions.Count];

        for (int i = 0; i < descriptions.Count; i++)
        {
            var textEmbedding = GetTextEmbedding(descriptions[i]);
            rawScores[i] = ComputeCrossModalSimilarity(dataEmbedding, textEmbedding);
        }

        var sortKeys = ConversionsHelper.ToDoubles<T>(rawScores);
        return Enumerable.Range(0, rawScores.Length)
            .OrderByDescending(i => sortKeys[i])
            .Take(topK)
            .Select(i => (Description: descriptions[i], Score: rawScores[i]));
    }

    /// <inheritdoc/>
    public (T AlignmentScore, Dictionary<string, object> Details) ComputeAlignment(
        ModalityType modality1,
        object data1,
        ModalityType modality2,
        object data2)
    {
        var embedding1 = GetEmbedding(modality1, data1);
        var embedding2 = GetEmbedding(modality2, data2);
        var alignmentScore = ComputeCrossModalSimilarity(embedding1, embedding2);

        // Compute additional metrics
        T norm1 = VectorHelper.L2Norm(embedding1);
        T norm2 = VectorHelper.L2Norm(embedding2);

        var details = new Dictionary<string, object>
        {
            { "Modality1", modality1.ToString() },
            { "Modality2", modality2.ToString() },
            { "Norm1", NumOps.ToDouble(norm1) },
            { "Norm2", NumOps.ToDouble(norm2) },
            { "EmbeddingDimension", _embeddingDimension }
        };

        return (alignmentScore, details);
    }

    /// <inheritdoc/>
    public Vector<T> FuseModalities(
        Dictionary<ModalityType, Vector<T>> modalityEmbeddings,
        string fusionMethod = "mean")
    {
        var embeddings = modalityEmbeddings.Values.ToList();

        if (embeddings.Count == 0)
            throw new ArgumentException("No embeddings provided for fusion.", nameof(modalityEmbeddings));

        return fusionMethod.ToLowerInvariant() switch
        {
            "mean" => MeanFusion(embeddings),
            "concat" => ConcatFusion(embeddings),
            "attention" => AttentionFusion(embeddings),
            _ => MeanFusion(embeddings)
        };
    }

    #endregion

    #region Encoding Methods

    private Vector<T> EncodeImageNative(Tensor<T> image)
    {
        var encoded = EncodeImageNativeTensor(image);
        int embeddingDim = encoded.Shape[^1];

        // EncodeImageNativeTensor returns [batch, embeddingDim], and the loop below reads the first
        // embeddingDim flat elements -- row 0. This method returns one Vector<T>, and so does its
        // caller GetImageEmbedding, so there is no shape here that can carry a batch: every row past
        // the first would be dropped with nothing to tell the caller it happened. Refuse instead.
        long embeddingCount = encoded.Length / embeddingDim;
        if (embeddingCount != 1)
        {
            throw new ArgumentException(
                $"The image encoder produced {embeddingCount} embeddings, but this returns a single " +
                "vector. Pass one image rather than a batch, and call once per image to encode several.",
                nameof(image));
        }

        var result = new Vector<T>(embeddingDim);
        if (embeddingDim > 0)
        {
            var contiguous = encoded.IsContiguous ? encoded : encoded.Contiguous();
            contiguous.AsSpan().Slice(0, embeddingDim).CopyTo(result.AsWritableSpan());
        }

        return result;
    }

    /// <summary>
    /// Runs the native image branch entirely through tape-aware engine operations.
    /// ImageBind's <see cref="Layers"/> collection contains the image, text, audio,
    /// thermal, depth, IMU, and video towers consecutively, so the base class's
    /// sequential training forward is not a legal ImageBind graph.
    /// </summary>
    private Tensor<T> EncodeImageNativeTensor(
        Tensor<T> image,
        Dictionary<string, Tensor<T>>? activations = null)
    {
        if (_imagePatchEmbedding is null || _imageClsToken is null ||
            _imagePositionalEmbeddings is null || _imageProjection is null)
            throw new InvalidOperationException("Native image encoder not initialized.");

        // The positional table holds one row per patch of an ImageSize x ImageSize image, so any other
        // size is a caller error, reported here as the ONNX path reports it.
        int rank = image.Rank;
        if (rank is not (3 or 4) || image.Shape[rank - 2] != _imageSize || image.Shape[rank - 1] != _imageSize)
            throw new ArgumentException(
                $"Image must be [C,{_imageSize},{_imageSize}] or [B,C,{_imageSize},{_imageSize}] for ImageSize {_imageSize}; " +
                $"got [{string.Join(", ", image.Shape.ToArray())}].", nameof(image));

        var patches = _imagePatchEmbedding.Forward(image);
        if (activations is not null) activations["Image/PatchEmbedding"] = patches.Clone();
        if (patches.Rank is not (2 or 3))
            throw new InvalidOperationException($"Image patch encoder returned unsupported rank {patches.Rank}; expected [N,D] or [B,N,D].");

        int batch = patches.Rank == 3 ? patches.Shape[0] : 1;
        int tokens = patches.Rank == 3 ? patches.Shape[1] : patches.Shape[0];
        int hiddenDim = patches.Shape[^1];
        int sequenceLength = tokens + 1;
        if (_imageClsToken.Shape[1] < hiddenDim ||
            _imagePositionalEmbeddings.Shape[0] < sequenceLength ||
            _imagePositionalEmbeddings.Shape[1] < hiddenDim)
        {
            throw new InvalidOperationException("ImageBind positional or CLS embedding dimensions do not match the image encoder output.");
        }

        // Keep the model-owned CLS and positional tables on the active tape.
        // Copying their Data into fresh tensors makes the forward numerically
        // correct but leaves those registered trainable tensors unreachable.
        var clsRow = Engine.TensorSlice(
            _imageClsToken,
            [0, 0],
            [1, hiddenDim]);
        var cls = patches.Rank == 3
            ? Engine.TensorTile(Engine.Reshape(clsRow, [1, 1, hiddenDim]), [batch, 1, 1])
            : clsRow;

        var withCls = Engine.TensorConcatenate([cls, patches], axis: patches.Rank == 3 ? 1 : 0);
        var positionalRows = Engine.TensorSlice(
            _imagePositionalEmbeddings,
            [0, 0],
            [sequenceLength, hiddenDim]);
        var positional = patches.Rank == 3
            ? Engine.TensorTile(Engine.Reshape(positionalRows, [1, sequenceLength, hiddenDim]), [batch, 1, 1])
            : positionalRows;
        var positioned = Engine.TensorAdd(withCls, positional);
        if (activations is not null) activations["Image/PositionedTokens"] = positioned.Clone();

        var current = positioned;
        for (int i = 0; i < _imageEncoderLayers.Count; i++)
        {
            current = _imageEncoderLayers[i].Forward(current);
            if (activations is not null) activations[$"Image/Encoder_{i}"] = current.Clone();
        }

        Tensor<T> clsFeature;
        if (current.Rank == 3)
        {
            var clsSlice = Engine.TensorSlice(current, [0, 0, 0], [batch, 1, hiddenDim]);
            clsFeature = Engine.Reshape(clsSlice, [batch, hiddenDim]);
        }
        else
        {
            clsFeature = Engine.TensorSlice(current, [0, 0], [1, hiddenDim]);
        }

        var projected = _imageProjection.Forward(clsFeature);
        if (activations is not null) activations["Image/Projection"] = projected.Clone();
        var sumSquared = Engine.ReduceSum(
            Engine.TensorMultiply(projected, projected),
            [projected.Rank - 1],
            keepDims: true);
        var norm = Engine.TensorSqrt(Engine.TensorAddScalar(sumSquared, NumOps.FromDouble(1e-12)));
        var normalized = Engine.TensorDivide(projected, norm);
        if (activations is not null) activations["Image/NormalizedEmbedding"] = normalized.Clone();
        return normalized;
    }

    private Vector<T> EncodeTextNative(string text)
    {
        if (_textTokenEmbedding is null || _textPositionalEmbeddings is null || _textProjection is null)
            throw new InvalidOperationException("Native text encoder not initialized.");

        var encoded = _tokenizer.Encode(text);
        var inputIds = encoded.TokenIds;

        var paddedIds = new int[_maxSequenceLength];
        int copyLen = Math.Min(_maxSequenceLength, inputIds.Count);
        for (int i = 0; i < copyLen; i++)
        {
            paddedIds[i] = inputIds[i];
        }

        var tokenTensor = new Tensor<int>(paddedIds, [_maxSequenceLength]).Cast<T>();

        var embedded = _textTokenEmbedding.Forward(tokenTensor);
        var positioned = AddPositionalEmbeddings(embedded, _textPositionalEmbeddings);

        var current = positioned;
        foreach (var layer in _textEncoderLayers)
        {
            current = layer.Forward(current);
        }

        var pooled = MeanPool(current);
        var projected = ProjectFeatures(pooled, _textProjection);
        return Normalize(projected);
    }

    private Vector<T> EncodeAudioNative(Tensor<T> audioWaveform, int sampleRate)
    {
        if (_audioConv is null || _audioPositionalEmbeddings is null || _audioProjection is null)
            throw new InvalidOperationException("Native audio encoder not initialized.");

        // Convert waveform to mel spectrogram (simplified). ImageBind (Girdhar et al. 2023) treats the
        // [mel, frames] spectrogram as a one-channel image, so the patch embedding sees [1, mel, frames].
        var melSpec = ComputeMelSpectrogram(audioWaveform, sampleRate);
        // ImageBind crops or zero-pads the spectrogram to a fixed number of frames (AudioMaxDuration here), so the
        // patch grid and the positional table always line up position for position.
        melSpec = FitAudioFrames(melSpec, _audioFrameCount);
        melSpec = Engine.Reshape(melSpec, new[] { 1, melSpec.Shape[0], melSpec.Shape[1] });

        var patches = _audioConv.Forward(melSpec);
        var positioned = AddPositionalEmbeddings(patches, _audioPositionalEmbeddings);

        var current = positioned;
        foreach (var layer in _audioEncoderLayers)
        {
            current = layer.Forward(current);
        }

        var pooled = MeanPool(current);
        var projected = ProjectFeatures(pooled, _audioProjection);
        return Normalize(projected);
    }

    private Vector<T> EncodeVideoNative(List<Tensor<T>> frames)
    {
        // Sample frames if needed
        var sampledFrames = SampleFrames(frames, _numVideoFrames);

        // Encode each frame using image encoder
        var frameFeatures = new List<Vector<T>>();
        foreach (var frame in sampledFrames)
        {
            var features = EncodeImageNative(frame);
            frameFeatures.Add(features);
        }

        // Stack frame features and add temporal positional embeddings
        var stackedFeatures = Tensor<T>.CreateDefault([frameFeatures.Count, _hiddenDim], NumOps.Zero);
        var stackedSpan = stackedFeatures.AsWritableSpan();
        for (int i = 0; i < frameFeatures.Count; i++)
        {
            int kept = Math.Min(frameFeatures[i].Length, _hiddenDim);
            frameFeatures[i].AsSpan().Slice(0, kept).CopyTo(stackedSpan.Slice(i * _hiddenDim, kept));
        }

        if (_videoTemporalPositionalEmbeddings is not null)
        {
            stackedFeatures = AddLeadingBlock(stackedFeatures, _videoTemporalPositionalEmbeddings, zeroOutside: false);
        }

        // Apply temporal transformer
        var current = stackedFeatures;
        foreach (var layer in _videoTemporalLayers)
        {
            current = layer.Forward(current);
        }

        var pooled = MeanPool(current);
        var projected = ProjectFeatures(pooled, _videoProjection);
        return Normalize(projected);
    }

    private Vector<T> EncodeThermalNative(Tensor<T> thermalImage)
    {
        if (_thermalPatchEmbedding is null || _thermalClsToken is null ||
            _thermalPositionalEmbeddings is null || _thermalProjection is null)
            throw new InvalidOperationException("Native thermal encoder not initialized.");

        // Ensure single channel input
        var input = EnsureSingleChannel(thermalImage);

        var patches = _thermalPatchEmbedding.Forward(input);
        var withCls = PrependClsToken(patches, _thermalClsToken);
        var positioned = AddPositionalEmbeddings(withCls, _thermalPositionalEmbeddings);

        var current = positioned;
        foreach (var layer in _thermalEncoderLayers)
        {
            current = layer.Forward(current);
        }

        var clsFeature = ExtractClsToken(current);
        var projected = ProjectFeatures(clsFeature, _thermalProjection);
        return Normalize(projected);
    }

    private Vector<T> EncodeDepthNative(Tensor<T> depthMap)
    {
        if (_depthPatchEmbedding is null || _depthClsToken is null ||
            _depthPositionalEmbeddings is null || _depthProjection is null)
            throw new InvalidOperationException("Native depth encoder not initialized.");

        // Ensure single channel input
        var input = EnsureSingleChannel(depthMap);

        var patches = _depthPatchEmbedding.Forward(input);
        var withCls = PrependClsToken(patches, _depthClsToken);
        var positioned = AddPositionalEmbeddings(withCls, _depthPositionalEmbeddings);

        var current = positioned;
        foreach (var layer in _depthEncoderLayers)
        {
            current = layer.Forward(current);
        }

        var clsFeature = ExtractClsToken(current);
        var projected = ProjectFeatures(clsFeature, _depthProjection);
        return Normalize(projected);
    }

    private Vector<T> EncodeIMUNative(Tensor<T> imuData)
    {
        if (_imuEmbedding is null || _imuPositionalEmbeddings is null || _imuProjection is null)
            throw new InvalidOperationException("Native IMU encoder not initialized.");

        // IMU data shape: [timesteps, 6] (3 accel + 3 gyro)
        int timesteps = imuData.Shape[0];
        int features = imuData.Shape[1];

        // Project each timestep
        var embedded = Tensor<T>.CreateDefault([timesteps, _hiddenDim], NumOps.Zero);
        var embeddedSpan = embedded.AsWritableSpan();
        var imuValues = imuData.ToArray();
        for (int t = 0; t < timesteps; t++)
        {
            // A fresh [1, features] copy of timestep t
            var timestepData = new Tensor<T>(imuValues.AsSpan(t * features, features).ToArray(), [1, features]);
            var embeddedTimestep = _imuEmbedding.Forward(timestepData);
            int kept = Math.Min(_hiddenDim, embeddedTimestep.Shape[1]);
            embeddedTimestep.ToArray().AsSpan(0, kept).CopyTo(embeddedSpan.Slice(t * _hiddenDim, kept));
        }

        // Add positional embeddings
        if (_imuPositionalEmbeddings is not null)
        {
            embedded = AddLeadingBlock(embedded, _imuPositionalEmbeddings, zeroOutside: false);
        }

        var current = embedded;
        foreach (var layer in _imuEncoderLayers)
        {
            current = layer.Forward(current);
        }

        var pooled = MeanPool(current);
        var projected = ProjectFeatures(pooled, _imuProjection);
        return Normalize(projected);
    }

    #endregion

    #region ONNX Encoding Methods

    private Vector<T> EncodeImageOnnx(Tensor<T> image)
    {
        if (_imageEncoder is null)
            throw new InvalidOperationException("ONNX image encoder not initialized.");

        if (image.Rank != 3 || image.Shape[0] != 3 || image.Shape[1] != _imageSize || image.Shape[2] != _imageSize)
            throw new ArgumentException($"ONNX image must have shape [3,{_imageSize},{_imageSize}].", nameof(image));

        int channels = image.Shape[0];
        int height = image.Shape[1];
        int width = image.Shape[2];

        int expectedLength = channels * height * width;
        var contiguous = image.IsContiguous ? image : image.Contiguous();
        var doubles = ConversionsHelper.ToDoubles(contiguous.AsSpan().Slice(0, expectedLength));
        var inputArray = new float[expectedLength];
        for (int i = 0; i < expectedLength; i++)
        {
            inputArray[i] = (float)doubles[i];
        }

        var inputTensor = new OnnxTensors.DenseTensor<float>(inputArray, [1, channels, height, width]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("pixel_values", inputTensor)
        };

        using var results = _imageEncoder.Run(inputs, new[] { _imageOutputName });
        var outputTensor = results.First().AsTensor<float>();
        return Normalize(OnnxEmbeddingContract.Read<T>(outputTensor, _embeddingDimension, EmbeddingLayouts, OnnxModelRole.ImageEncoder));
    }

    private Vector<T> EncodeTextOnnx(string text)
    {
        if (_textEncoder is null)
            throw new InvalidOperationException("ONNX text encoder not initialized.");

        var encoded = _tokenizer.Encode(text);
        var inputIds = encoded.TokenIds;

        var paddedIds = new long[_maxSequenceLength];
        var attentionMask = new long[_maxSequenceLength];
        for (int i = 0; i < _maxSequenceLength; i++)
        {
            paddedIds[i] = i < inputIds.Count ? inputIds[i] : 0;
            attentionMask[i] = i < inputIds.Count ? 1 : 0;
        }

        var inputIdsTensor = new OnnxTensors.DenseTensor<long>(paddedIds, [1, _maxSequenceLength]);
        var attentionMaskTensor = new OnnxTensors.DenseTensor<long>(attentionMask, [1, _maxSequenceLength]);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMaskTensor)
        };

        using var results = _textEncoder.Run(inputs, new[] { _textOutputName });
        var outputTensor = results.First().AsTensor<float>();
        return Normalize(OnnxEmbeddingContract.Read<T>(outputTensor, _embeddingDimension, EmbeddingLayouts, OnnxModelRole.TextEncoder));
    }

    private Vector<T> EncodeAudioOnnx(Tensor<T> audioWaveform, int sampleRate)
    {
        if (_audioEncoder is null)
            throw new InvalidOperationException("ONNX audio encoder not initialized.");

        // Compute mel spectrogram
        var melSpec = ComputeMelSpectrogram(audioWaveform, sampleRate);

        int melBins = melSpec.Shape[0];
        int timeSteps = melSpec.Shape[1];

        var configuration = OnnxConfiguration ?? throw new InvalidOperationException("ONNX graph configuration is missing.");
        configuration.Graphs[OnnxModelRole.AudioEncoder].RequireInput("input_values",
            OnnxTensors.TensorElementType.Float, 1, 1, melBins, timeSteps);

        int expectedLength = melBins * timeSteps;
        var contiguous = melSpec.IsContiguous ? melSpec : melSpec.Contiguous();
        var doubles = ConversionsHelper.ToDoubles(contiguous.AsSpan().Slice(0, expectedLength));
        var inputArray = new float[expectedLength];
        for (int i = 0; i < expectedLength; i++)
        {
            inputArray[i] = (float)doubles[i];
        }

        var inputTensor = new OnnxTensors.DenseTensor<float>(inputArray, [1, 1, melBins, timeSteps]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_values", inputTensor)
        };

        using var results = _audioEncoder.Run(inputs, new[] { _audioOutputName });
        var outputTensor = results.First().AsTensor<float>();
        return Normalize(OnnxEmbeddingContract.Read<T>(outputTensor, _embeddingDimension, EmbeddingLayouts, OnnxModelRole.AudioEncoder));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Crops a [mel, frames] spectrogram to <paramref name="frames"/> columns, or zero-pads it on the right.
    /// </summary>
    private Tensor<T> FitAudioFrames(Tensor<T> melSpec, int frames)
    {
        int mel = melSpec.Shape[0], have = melSpec.Shape[1];
        if (frames <= 0 || have == frames) return melSpec;
        if (have > frames) return Engine.TensorSlice(melSpec, [0, 0], [mel, frames]);
        var padding = Tensor<T>.CreateDefault([mel, frames - have], NumOps.Zero);
        return Engine.TensorConcatenate(new[] { melSpec, padding }, axis: 1);
    }

    private Tensor<T> ComputeMelSpectrogram(Tensor<T> waveform, int sampleRate)
    {
        // Simplified mel spectrogram computation
        int numSamples = waveform.Shape.Length == 1 ? waveform.Shape[0] : waveform.Shape[1];
        int hopLength = 160;
        int numMelBins = AudioMelBins;
        int numFrames = Math.Max(1, numSamples / hopLength);

        if (numMelBins == 0) return Tensor<T>.CreateDefault([numMelBins, numFrames], NumOps.Zero);

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // The signal is the waveform itself, or its first row
            var signal = new Tensor<T>(waveform.ToArray().AsSpan(0, numSamples).ToArray(), [numSamples]).Cast<double>();
            var squares = Engine.TensorSquare(signal);

            // Energy and its positive log floor must remain representable for low-precision samples.
            var frameEnergies = new double[numFrames];
            for (int frame = 0; frame < numFrames; frame++)
            {
                int start = frame * hopLength;
                int count = Math.Max(0, Math.Min(start + hopLength * 2, numSamples) - start);
                frameEnergies[frame] = count > 0
                    ? Engine.TensorSum(Engine.TensorSlice(squares, [start], [count])) / count
                    : 0.0;
            }
            var logEnergy = Engine.TensorLog(Engine.TensorAddScalar(new Tensor<double>(frameEnergies, [numFrames]), 1e-10));

            var melIndex = Engine.TensorArange<double>(0, numMelBins);
            var scale = Engine.TensorAddScalar(
                Engine.TensorMultiplyScalar(Engine.TensorDivideScalar(melIndex, (double)numMelBins), -0.5), 1.0);
            return Engine.TensorOuter(scale, logEnergy).Cast<T>();
        }
    }

    private Tensor<T> EnsureSingleChannel(Tensor<T> input)
    {
        if (input.Shape.Length == 2)
        {
            // [H, W] -> [1, H, W], as a copy
            return new Tensor<T>(input.ToArray(), [1, input.Shape[0], input.Shape[1]]);
        }
        else if (input.Shape.Length == 3 && input.Shape[0] > 1)
        {
            // [C, H, W] -> [1, H, W] (take mean)
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var channels = new Tensor<T>(input.ToArray(), [input.Shape[0], input.Shape[1], input.Shape[2]]);
                return Engine.TensorDivideScalar(
                    Engine.ReduceSum(channels, new[] { 0 }, keepDims: true), NumOps.FromDouble(input.Shape[0]));
            }
        }

        return input;
    }

    private Tensor<T> ExpandToThreeChannels(Tensor<T> input)
    {
        var singleChannel = EnsureSingleChannel(input);
        int height = singleChannel.Shape[1], width = singleChannel.Shape[2];

        // Channel 0 copied into all three channels
        var plane = singleChannel.ToArray().AsSpan(0, height * width);
        var result = Tensor<T>.CreateDefault([3, height, width], NumOps.Zero);
        var resultSpan = result.AsWritableSpan();
        for (int c = 0; c < 3; c++)
        {
            plane.CopyTo(resultSpan.Slice(c * height * width, height * width));
        }

        return result;
    }

    private List<Tensor<T>> SampleFrames(List<Tensor<T>> frames, int targetCount)
    {
        if (frames.Count <= targetCount)
        {
            var result = new List<Tensor<T>>(frames);
            while (result.Count < targetCount)
            {
                result.Add(frames[frames.Count - 1]);
            }
            return result;
        }

        var sampled = new List<Tensor<T>>();
        double step = (double)frames.Count / targetCount;
        for (int i = 0; i < targetCount; i++)
        {
            int idx = Math.Min((int)(i * step), frames.Count - 1);
            sampled.Add(frames[idx]);
        }

        return sampled;
    }

    private Tensor<T> PrependClsToken(Tensor<T> sequence, Tensor<T> clsToken)
    {
        int seqLen = sequence.Shape[0];
        int hiddenDim = sequence.Shape[1];

        var result = Tensor<T>.CreateDefault([seqLen + 1, hiddenDim], NumOps.Zero);
        var resultSpan = result.AsWritableSpan();

        // Row 0 is the CLS token's first row, then the sequence rows
        int clsKept = Math.Min(hiddenDim, clsToken.Shape[1]);
        clsToken.ToArray().AsSpan(0, clsKept).CopyTo(resultSpan);
        sequence.ToArray().AsSpan(0, seqLen * hiddenDim).CopyTo(resultSpan.Slice(hiddenDim));

        return result;
    }

    private Tensor<T> AddPositionalEmbeddings(Tensor<T> sequence, Tensor<T> posEmbeddings)
    {
        // sequence + positions over the block both cover; zero elsewhere
        return AddLeadingBlock(sequence, posEmbeddings, zeroOutside: true);
    }

    /// <summary>
    /// Adds <paramref name="addend"/> to the leading block of the [rows, cols] <paramref name="target"/> that both
    /// cover. Outside that block the result keeps <paramref name="target"/>, or is zero when
    /// <paramref name="zeroOutside"/> is set. The result is fresh values off the tape, as the scalar loops built.
    /// </summary>
    private Tensor<T> AddLeadingBlock(Tensor<T> target, Tensor<T> addend, bool zeroOutside)
    {
        int rows = target.Shape[0], cols = target.Shape[1];
        int blockRows = Math.Min(rows, addend.Shape[0]);
        int blockCols = Math.Min(cols, addend.Shape[1]);
        var result = zeroOutside
            ? Tensor<T>.CreateDefault([rows, cols], NumOps.Zero)
            : new Tensor<T>(target.ToArray(), [rows, cols]);
        if (blockRows == 0 || blockCols == 0) return result;

        T[] block;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            block = Engine.TensorAdd(
                Engine.TensorSlice(target, [0, 0], [blockRows, blockCols]),
                Engine.TensorSlice(addend, [0, 0], [blockRows, blockCols])).ToArray();
        }

        var resultSpan = result.AsWritableSpan();
        for (int i = 0; i < blockRows; i++)
        {
            block.AsSpan(i * blockCols, blockCols).CopyTo(resultSpan.Slice(i * cols, blockCols));
        }

        return result;
    }

    private Vector<T> ExtractClsToken(Tensor<T> sequence)
    {
        int hiddenDim = sequence.Shape[1];
        var result = new Vector<T>(hiddenDim);
        sequence.ToArray().AsSpan(0, hiddenDim).CopyTo(result.AsWritableSpan());

        return result;
    }

    private Vector<T> MeanPool(Tensor<T> tensor)
    {
        int seqLen = tensor.Shape[0];
        int hiddenDim = tensor.Shape[1];

        var result = new Vector<T>(hiddenDim);

        if (hiddenDim == 0) return result;

        // Column sums over the sequence, divided by its length.
        var sums = seqLen > 0
            ? Engine.ReduceSum(Engine.TensorSlice(tensor, [0, 0], [seqLen, hiddenDim]), new[] { 0 }, keepDims: false)
            : new Tensor<T>([hiddenDim]);
        Engine.TensorDivideScalar(sums, NumOps.FromDouble(seqLen)).CopyTo(result.AsWritableSpan());

        return result;
    }

    private Vector<T> ProjectFeatures(Vector<T> features, ILayer<T>? projection)
    {
        if (projection is null)
            return features;

        var tensor = new Tensor<T>(features.ToArray(), [1, features.Length]);

        var projected = projection.Forward(tensor);

        var result = new Vector<T>(_embeddingDimension);
        int kept = Math.Min(_embeddingDimension, projected.Shape[1]);
        projected.ToArray().AsSpan(0, kept).CopyTo(result.AsWritableSpan());

        return result;
    }

    private Vector<T> Normalize(Vector<T> vector)
    {
        return VectorHelper.Normalize(vector);
    }

    private List<T> Softmax(List<T> values)
    {
        if (values.Count == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        // Keep the maximum, exponentials and reduction wide, including for Half and decimal.
        var logits = new Tensor<T>(values.ToArray(), [values.Count]).Cast<double>();
        var isNaN = Engine.TensorIsNan(logits);
        var floor = new Tensor<double>([values.Count]);
        floor.Fill(double.NegativeInfinity);
        var numbers = Engine.TensorWhere(isNaN, floor, logits);
        double max = numbers.GetFlat(Engine.TensorArgMax(numbers, 0)[0]);
        var exps = Engine.TensorExp(Engine.TensorSubtractScalar(logits, max));
        return Engine.TensorDivideScalar(exps, Engine.TensorSum(exps)).Cast<T>().ToArray().ToList();
    }

    private Vector<T> MeanFusion(List<Vector<T>> embeddings)
    {
        int dim = embeddings[0].Length;
        var sum = SumOfPrefixes(embeddings, null);
        var result = new Vector<T>(dim);
        if (dim > 0)
            Engine.TensorDivideScalar(Tensor<T>.FromVector(sum), NumOps.FromDouble(embeddings.Count)).CopyTo(result.AsWritableSpan());

        return Normalize(result);
    }

    /// <summary>
    /// Sums the vectors (optionally each scaled by its weight) over the first vector's length, in list
    /// order: each vector adds to its common prefix and leaves the rest of the sum untouched.
    /// </summary>
    private Vector<T> SumOfPrefixes(List<Vector<T>> vectors, List<T>? weights)
    {
        int length = vectors[0].Length;
        var sum = new Tensor<T>([length]);
        if (length == 0) return new Vector<T>(0);

        for (int i = 0; i < vectors.Count; i++)
        {
            var vec = vectors[i];
            int common = Math.Min(length, vec.Length);
            if (common == 0) continue;
            var part = Tensor<T>.FromVector(vec.Length == common ? vec : vec.GetSubVector(0, common));
            if (weights is not null) part = Engine.TensorMultiplyScalar(part, weights[i]);
            var added = Engine.TensorAdd(common == length ? sum : Engine.TensorSlice(sum, [0], [common]), part);
            sum = common == length
                ? added
                : Engine.TensorConcatenate(new[] { added, Engine.TensorSlice(sum, [common], [length - common]) }, 0);
        }

        return sum.ToVector();
    }

    private Vector<T> ConcatFusion(List<Vector<T>> embeddings)
    {
        int totalDim = embeddings.Sum(e => e.Length);
        var result = new Vector<T>(totalDim);
        var resultSpan = result.AsWritableSpan();

        int offset = 0;
        foreach (var emb in embeddings)
        {
            emb.AsSpan().CopyTo(resultSpan.Slice(offset));
            offset += emb.Length;
        }

        return Normalize(result);
    }

    private Vector<T> AttentionFusion(List<Vector<T>> embeddings)
    {
        // Simple attention: compute attention weights based on embedding norms
        var weights = new List<T>();
        foreach (var emb in embeddings)
        {
            weights.Add(VectorHelper.L2Norm(emb));
        }

        var softmaxWeights = Softmax(weights);

        var result = SumOfPrefixes(embeddings, softmaxWeights);

        return Normalize(result);
    }

    #endregion

    #region NeuralNetworkBase Implementation

    // ---- behavioural overrides, restored ----
    // These four were deleted as collateral when this file's parameter surfaces were removed:
    // the deletion took a LINE RANGE that happened to contain them, rather than the members it
    // had identified. Without PredictCore, ImageBind falls through to the base, which chains the
    // flat Layers list -- and Layers is all seven modality towers concatenated, so image input
    // reaches the TEXT tower's embedding and EmbeddingLayer throws "in Indices mode". 25 tests
    // went from passing to failing. The parameter work itself was correct and is unchanged.
    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (_useNativeMode)
            return Accelerate(input, () => EncodeImageNativeTensor(input));

        return Accelerate(input, () =>
        {
            var embedding = EncodeImageOnnx(input);
            var result = Tensor<T>.CreateDefault([1, embedding.Length], NumOps.Zero);
            if (embedding.Length > 0)
            {
                embedding.AsSpan().CopyTo(result.AsWritableSpan());
            }
            return result;
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new NotSupportedException("Training is not supported for ONNX ImageBind models.");

        return EncodeImageNativeTensor(input);
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        SetTrainingMode(false);

        if (_useNativeMode)
        {
            EncodeImageNativeTensor(input, activations);
        }
        else
        {
            activations["Image/OnnxEmbedding"] = Predict(input).Clone();
        }

        return activations;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        if (!_useNativeMode)
        {
            var configuration = OnnxConfiguration ?? throw new InvalidOperationException("ONNX graph configuration is missing.");
            return new ModelMetadata<T>
            {
                AdditionalInfo = new Dictionary<string, object>
                {
                    [nameof(OnnxConfiguration)] = configuration,
                    // The canonical keys BlipOnnxContractTests pins for an ONNX branch; ModelMetadata<T>
                    // carries none of them as properties, so this dictionary is the only place a consumer
                    // can read the model's type, size or shapes.
                    ["ModelType"] = nameof(ImageBindNeuralNetwork<T>),
                    ["TaskType"] = Architecture.TaskType.ToString(),
                    ["ParameterCount"] = ParameterCount,
                    ["Architecture"] = "ImageBind multimodal embedding model",
                    ["InputShape"] = new[] { 3, _imageSize, _imageSize },
                    ["OutputShape"] = new[] { _embeddingDimension },
                    ["EmbeddingDimension"] = _embeddingDimension,
                    ["MaxSequenceLength"] = _maxSequenceLength,
                    ["ImageSize"] = _imageSize,
                    ["UseNativeMode"] = false
                }
            };
        }
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ImageSize", _imageSize },
                { "EmbeddingDimension", _embeddingDimension },
                { "MaxSequenceLength", _maxSequenceLength },
                { "HiddenDim", _hiddenDim },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumHeads", _numHeads },
                { "VocabularySize", _vocabularySize },
                { "AudioSampleRate", _audioSampleRate },
                { "AudioMaxDuration", _audioMaxDuration },
                { "IMUTimesteps", _imuTimesteps },
                { "NumVideoFrames", _numVideoFrames },
                { "SupportedModalities", _supportedModalities.Select(m => m.ToString()).ToList() },
                { "UseNativeMode", _useNativeMode }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _imageEncoder?.Dispose();
            _textEncoder?.Dispose();
            _audioEncoder?.Dispose();
        }

        base.Dispose(disposing);
    }

    #endregion
}






