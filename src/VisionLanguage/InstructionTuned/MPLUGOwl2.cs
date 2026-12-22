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
/// mPLUG-Owl2: improved modular design for multi-image understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// mPLUG-Owl2 (Alibaba, 2024) improves upon mPLUG-Owl with an enhanced visual abstractor
/// module and LLaMA-2 backbone for better multi-image understanding and reasoning capabilities.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "mPLUG-Owl2: Revolutionizing Multi-modal Large Language Model with Modality Collaboration" (2024)</item></list></para>
/// <para><b>For Beginners:</b> mPLUG-Owl2 improves on its predecessor with an enhanced visual
/// abstractor and LLaMA-2 backbone for better multi-image understanding. The key upgrade is
/// "modality collaboration" — the model learns to better coordinate between different types
/// of input (images, text, and their relationships) rather than treating them independently.
/// This gives it improved reasoning capabilities, especially when dealing with multiple
/// images or complex visual scenes that require understanding spatial relationships and
/// interactions between objects. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
/// var trainModel = new MPLUGOwl2&lt;double&gt;(architecture, new MPLUGOwl2Options());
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
    "mPLUG-Owl2: Revolutionizing Multi-modal Large Language Model with Modality Collaboration",
    "https://arxiv.org/abs/2311.04257",
    Year = 2024,
    Authors = "Ye et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.98,
                Epsilon = 1e-6, WarmupSteps = 1000, MinLearningRate = 0,
                LayerwiseLearningRateDecay = 0.9,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Ye et al. 2024, Sec. 4: AdamW with beta1 0.9, beta2 0.98 and epsilon 1e-6, "
                        + "under a cosine learning rate decay scheduler with a peak learning rate of "
                        + "1e-4 and 1k warmup steps, and a layer-wise learning rate decay of 0.9 on "
                        + "the vision encoder.")]
public partial class MPLUGOwl2<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly MPLUGOwl2Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    private readonly List<ILayer<T>> _abstractorLayers = new List<ILayer<T>>();
    private readonly List<ILayer<T>> _decoderLayers = new List<ILayer<T>>();

    public MPLUGOwl2(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        MPLUGOwl2Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new MPLUGOwl2Options();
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

    public MPLUGOwl2(
        NeuralNetworkArchitecture<T> architecture,
        MPLUGOwl2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new MPLUGOwl2Options();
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
    /// Generates text using mPLUG-Owl2's enhanced modular architecture.
    /// mPLUG-Owl2 (2024) extends mPLUG-Owl with:
    /// (1) Enhanced visual abstractor for stronger feature alignment,
    /// (2) Modality collaboration between image, text, and their relationships,
    /// (3) LLaMA-2 backbone (replaces LLaMA) for stronger language modeling,
    /// (4) Multi-image understanding for spatial / interaction reasoning.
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

        var abstractorOut = visionOut;
        foreach (var l in _abstractorLayers)
            abstractorOut = l.Forward(abstractorOut);

        Tensor<T>? promptTokens = null;
        if (prompt is not null)
            promptTokens = TokenizeText(prompt);

        var decoderInput = abstractorOut;
        if (promptTokens is not null)
            decoderInput = FusePromptTokens(abstractorOut, promptTokens);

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
    /// <remarks>The vision encoder only, as in the paper: its input projection, then each block. The abstractor and the
    /// language model train at the full rate.</remarks>
    protected override IReadOnlyList<IReadOnlyList<Tensor<T>>> GetLearningRateDepthGroups()
        => _useNativeMode ? LearningRateDepthGroupsBySize(_options.DropoutRate > 0 ? 6 : 5) : Array.Empty<IReadOnlyList<Tensor<T>>>();

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            // MPLUGOwl2 has multiple separable trainable streams (vision in
            // Layers, abstractor + decoder as auxiliary streams). A flat caller-
            // supplied Architecture.Layers list cannot be unambiguously
            // split because each stream's layer count is encoded in the
            // model's Options class — this branch would silently leave
            // the auxiliary streams empty and GenerateFromImage would
            // degenerate to a vision-only forward. Reject so the caller
            // either uses the default factory or constructs the streams
            // explicitly post-construction.
            throw new System.NotSupportedException(
                "Custom Architecture.Layers is not supported for MPLUGOwl2: the model has multiple "
                    + "separable trainable streams (vision, abstractor, decoder) and a flat layer list cannot "
                    + "be split unambiguously. Use the default factory (no Architecture.Layers) and "
                    + "override streams post-construction if needed."
            );
        }

        int blockSize = _options.DropoutRate > 0 ? 6 : 5;
        int aBlockSize = _options.DropoutRate > 0 ? 8 : 7;
        int visionLayerEnd = 1 + _options.NumVisionLayers * blockSize;
        int aProj = _options.VisionDim != _options.AbstractorDim ? 1 : 0;
        // The decoder-width projection that opens the helper's decoder belongs with the resampled visual tokens:
        // the prompt joins them at the decoder's width.
        int abstractorLayerEnd = visionLayerEnd + aProj + _options.NumAbstractorLayers * aBlockSize
            + (_options.AbstractorDim != _options.DecoderDim ? 1 : 0);

        var allLayers = LayerHelper<T>.CreateDefaultPerceiverResamplerLayers(
            _options.VisionDim,
            _options.AbstractorDim,
            _options.DecoderDim,
            _options.NumVisionLayers,
            _options.NumAbstractorLayers,
            _options.NumDecoderLayers,
            _options.MaxVisualTokens,
            _options.NumHeads,
            _options.NumAbstractorHeads,
            _options.DropoutRate
        );

        int idx = 0;
        foreach (var layer in allLayers)
        {
            if (idx < visionLayerEnd)
                Layers.Add(layer);
            else if (idx < abstractorLayerEnd)
                _abstractorLayers.Add(layer);
            else
                _decoderLayers.Add(layer);
            idx++;
        }

        RegisterAuxiliaryEncoderStream(_abstractorLayers);
        RegisterAuxiliaryEncoderStream(_decoderLayers);
    }

    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var encoding = _tokenizer.Encode(text);
        int seqLen = Math.Min(encoding.TokenIds.Count, _options.MaxSequenceLength);
        var tokens = TokenIdsToTensor(encoding.TokenIds, seqLen);
        return tokens;
    }

    /// <inheritdoc />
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
            Name = _useNativeMode ? "mPLUG-Owl2-Native" : "mPLUG-Owl2-ONNX",
            Description =
                "mPLUG-Owl2: Revolutionizing Multi-modal Large Language Model with Modality Collaboration (2024)",
            FeatureCount = _options.DecoderDim,
            Complexity =
                _options.NumVisionLayers + _options.NumAbstractorLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "mPLUG-Owl2";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(MPLUGOwl2<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
