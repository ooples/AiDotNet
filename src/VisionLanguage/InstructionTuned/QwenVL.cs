using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>
/// Qwen-VL: visual window attention, multi-resolution, bounding box output via cross-attention resampler.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Qwen-VL (Bai et al., 2023) uses a ViT vision encoder with visual window attention and a
/// cross-attention resampler to compress visual features before feeding into the Qwen language
/// model. It supports multi-resolution input and can output bounding box coordinates for
/// visual grounding tasks.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond" (Bai et al., 2023)</item></list></para>
/// <para><b>For Beginners:</b> Qwen-VL from Alibaba is a versatile model that goes beyond
/// just describing images — it can locate objects by outputting bounding box coordinates.
/// It uses visual window attention (processing image regions locally for efficiency) and a
/// cross-attention resampler that compresses the large number of visual tokens into a fixed
/// smaller set before feeding them to the language model. It supports images at multiple
/// resolutions and can handle tasks like visual question answering, text reading (OCR),
/// and visual grounding (finding where objects are in an image). Default values follow the
/// original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
/// var trainModel = new QwenVL&lt;double&gt;(architecture, new QwenVLOptions());
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond",
    "https://arxiv.org/abs/2308.12966",
    Year = 2023,
    Authors = "Bai et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-4, Beta1 = 0.9, Beta2 = 0.98,
                Epsilon = 1e-6, ReferenceBatchSize = 30720, LayerwiseLearningRateDecay = 0.95,
                Phase = TrainingPhase.PreTraining,
                Source = "Bai et al. 2023, Sec. 3: AdamW with beta1 0.9, beta2 0.98 and eps 1e-6, a "
                        + "maximum learning rate of 2e-4 and a batch size of 30720 for image-text pairs, "
                        + "the first pre-training stage lasting 50,000 steps. The appendix's training "
                        + "details give the ViT a layer-wise learning rate decay of 0.95.")]
public partial class QwenVL<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly QwenVLOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    private readonly List<ILayer<T>> _resamplerLayers = new List<ILayer<T>>();
    private readonly List<ILayer<T>> _decoderLayers = new List<ILayer<T>>();

    public QwenVL(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        QwenVLOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new QwenVLOptions();
        Options = _options;
        _options.ValidateVisualSizing();
        SyncImageSizeWithArchitecture();
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public QwenVL(
        NeuralNetworkArchitecture<T> architecture,
        QwenVLOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new QwenVLOptions();
        Options = _options;
        _options.ValidateVisualSizing();
        SyncImageSizeWithArchitecture();
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    private void SyncImageSizeWithArchitecture()
    {
        int h = Architecture.InputHeight;
        int w = Architecture.InputWidth;
        if (h > 0 && w > 0 && h == w)
            _options.ImageSize = h;
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxGenerationLength => _options.MaxGenerationLength;
    /// <inheritdoc />
    public int DecoderEmbeddingDim => _options.DecoderDim;
    /// <inheritdoc />
    public string LanguageModelName => _options.LanguageModelName;

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        var c = p;
        foreach (var l in Layers)
            c = l.Forward(c);
        return L2Normalize(c);
    }

    /// <summary>
    /// Generates text using Qwen-VL's window-attention + cross-attention resampler architecture.
    /// Qwen-VL (Bai et al., 2023) features:
    /// (1) ViT vision encoder with visual window attention for efficiency,
    /// (2) Cross-attention resampler with learnable query tokens for compression,
    /// (3) Qwen language model decoder with bounding box output capability,
    /// (4) Multi-resolution input support and OCR-friendly tokenization.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        var visionOut = p;
        foreach (var l in Layers)
            visionOut = l.Forward(visionOut);

        var resamplerOut = visionOut;
        foreach (var l in _resamplerLayers)
            resamplerOut = l.Forward(resamplerOut);

        Tensor<T>? promptTokens = null;
        if (prompt is not null)
            promptTokens = TokenizeText(prompt);

        var decoderInput = resamplerOut;
        if (promptTokens is not null)
            decoderInput = FusePromptTokens(resamplerOut, promptTokens);

        var output = decoderInput;
        foreach (var l in _decoderLayers)
            output = l.Forward(output);

        return output;
    }

    /// <inheritdoc />
    public Tensor<T> Chat(
        Tensor<T> image,
        IEnumerable<(string Role, string Content)> conversationHistory,
        string userMessage
    )
    {
        ThrowIfDisposed();
        var sb = new System.Text.StringBuilder();
        sb.Append(_options.SystemPrompt);
        foreach (var (role, content) in conversationHistory)
            sb.Append($"\n{role}: {content}");
        sb.Append($"\nUser: {userMessage}\nAssistant:");
        return GenerateFromImage(image, sb.ToString());
    }

    /// <inheritdoc />
    /// <remarks>The vision encoder only, as in the paper: its input projection, then each block. The resampler and the
    /// language model train at the full rate.</remarks>
    protected override IReadOnlyList<IReadOnlyList<Tensor<T>>> GetLearningRateDepthGroups()
        => _useNativeMode ? LearningRateDepthGroupsBySize(_options.DropoutRate > 0 ? 6 : 5) : Array.Empty<IReadOnlyList<Tensor<T>>>();

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            // QwenVL has multiple separable trainable streams (vision in
            // Layers, resampler + decoder as auxiliary streams). A flat caller-
            // supplied Architecture.Layers list cannot be unambiguously
            // split because each stream's layer count is encoded in the
            // model's Options class — this branch would silently leave
            // the auxiliary streams empty and GenerateFromImage would
            // degenerate to a vision-only forward. Reject so the caller
            // either uses the default factory or constructs the streams
            // explicitly post-construction.
            throw new System.NotSupportedException(
                "Custom Architecture.Layers is not supported for QwenVL: the model has multiple "
                    + "separable trainable streams (vision, resampler, decoder) and a flat layer list cannot "
                    + "be split unambiguously. Use the default factory (no Architecture.Layers) and "
                    + "override streams post-construction if needed."
            );
        }

        int blockSize = _options.DropoutRate > 0 ? 6 : 5;
        int rBlockSize = _options.DropoutRate > 0 ? 8 : 7;
        int visionLayerEnd = 1 + _options.NumVisionLayers * blockSize;
        int rProj = _options.VisionDim != _options.ResamplerDim ? 1 : 0;
        // The decoder-width projection that opens the helper's decoder belongs with the resampled visual tokens:
        // the prompt joins them at the decoder's width.
        int resamplerLayerEnd = visionLayerEnd + rProj + _options.NumResamplerLayers * rBlockSize
            + (_options.ResamplerDim != _options.DecoderDim ? 1 : 0);

        var allLayers = LayerHelper<T>.CreateDefaultPerceiverResamplerLayers(
            _options.VisionDim,
            _options.ResamplerDim,
            _options.DecoderDim,
            _options.NumVisionLayers,
            _options.NumResamplerLayers,
            _options.NumDecoderLayers,
            _options.MaxVisualTokens,
            _options.NumHeads,
            _options.NumResamplerHeads,
            _options.DropoutRate
        );

        int idx = 0;
        foreach (var layer in allLayers)
        {
            if (idx < visionLayerEnd)
                Layers.Add(layer);
            else if (idx < resamplerLayerEnd)
                _resamplerLayers.Add(layer);
            else
                _decoderLayers.Add(layer);
            idx++;
        }

        RegisterAuxiliaryEncoderStream(_resamplerLayers);
        RegisterAuxiliaryEncoderStream(_decoderLayers);
    }

    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var encoding = _tokenizer.Encode(text);
        int seqLen = Math.Min(encoding.TokenIds.Count, _options.MaxSequenceLength);
        return TokenIdsToTensor(encoding.TokenIds, seqLen);
    }

    /// <summary>
    /// Vision-encoder-only forward: runs the patch-embedding +
    /// transformer stack in <see cref="NeuralNetworkBase{T}.Layers"/> and
    /// returns the resulting [B, S, VisionEmbeddingDim] embeddings.
    /// Mirrors the embedding-extraction surface of the rest of the
    /// VL family (BiomedCLIP / DFNCLIP / EVACLIP — see #52). For the full
    /// vision → resampler → decoder generation pipeline use
    /// <see cref="GenerateFromImage(Tensor{T}, string)"/>; this method is
    /// the encoder-only fast path callers reach for when they want
    /// pre-fusion image features (zero-shot retrieval, similarity, etc.).
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        SetTrainingMode(false);
        // The native stack opens with attention over VisionDim, so it reads post-patch-embedding
        // tokens [batch, tokens, VisionDim]; pixel normalization applies to images, not to them.
        var c = input;
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    // This forwarded to a helper the base now calls from its own
    // GetExtraTrainableLayers, so the override restated it. Removed under AIDN082.

    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "Qwen-VL-Native" : "Qwen-VL-ONNX",
            Description =
                "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond (Bai et al., 2023)",
            FeatureCount = _options.DecoderDim,
            Complexity =
                _options.NumVisionLayers + _options.NumResamplerLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Qwen-VL";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(QwenVL<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
