using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>
/// DeepSeek-VL: real-world vision-language understanding with hybrid SigLIP + SAM-B encoder.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DeepSeek-VL (Lu et al., 2024) uses a hybrid vision encoder combining SigLIP for semantic
/// understanding and SAM-B for fine-grained spatial features. The dual encoder outputs are merged
/// via MLP projection into the DeepSeek language model for real-world multimodal tasks.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "DeepSeek-VL: Towards Real-World Vision-Language Understanding" (Lu et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> DeepSeek-VL uses two vision encoders working together instead
/// of just one: SigLIP captures the semantic meaning of the image (what objects are present),
/// while SAM-B captures fine-grained spatial details (exact shapes and boundaries). Their
/// outputs are merged through an MLP projector and fed into the DeepSeek language model for
/// text generation. This hybrid approach gives the model both high-level understanding and
/// pixel-level precision for real-world tasks like reading documents, understanding charts,
/// and answering detailed visual questions. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native DeepSeekVL model.</para>
/// <code>
/// var options = new DeepSeekVLOptions
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16, MaxVisualTokens = 4,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new DeepSeekVL&lt;double&gt;(architecture, options);
/// model.SetTrainingMode(false);
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, options.ImageSize, options.ImageSize);
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "DeepSeek-VL: Towards Real-World Vision-Language Understanding",
    "https://arxiv.org/abs/2403.05525",
    Year = 2024,
    Authors = "Lu et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.95,
                Source = "Lu et al. 2024, hyperparameter table: AdamW with beta1 0.9 and beta2 0.95. "
                        + "The multi-step and cosine schedulers the paper's text appears to compare are "
                        + "quoted inside a sample model response describing a figure, not a statement of "
                        + "its own training, so no schedule is declared.")]
public partial class DeepSeekVL<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly DeepSeekVLOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public DeepSeekVL(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        DeepSeekVLOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new DeepSeekVLOptions();
        Options = _options;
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
        InitializeLayers();
    }

    public DeepSeekVL(
        NeuralNetworkArchitecture<T> architecture,
        DeepSeekVLOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new DeepSeekVLOptions();
        Options = _options;
        _options.ValidateVisualSizing();
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        InitializeLayers();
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
        for (int i = 0; i < _encoderLayerEnd; i++)
            c = Layers[i].Forward(c);
        return L2Normalize(c);
    }

    /// <summary>
    /// Generates text using DeepSeek-VL's hybrid vision encoder architecture.
    /// DeepSeek-VL (Lu et al., 2024) uses:
    /// (1) Hybrid vision encoder: SigLIP for semantic features + SAM-B for
    ///     high-resolution detail features, providing complementary visual info,
    /// (2) Feature fusion: SigLIP semantic features are concatenated with SAM-B
    ///     detail features before MLP projection,
    /// (3) 2-layer MLP projection maps fused features to LLM dimension,
    /// (4) DeepSeek decoder backbone.
    /// </summary>
    /// <exception cref="NotSupportedException">Always in native mode, until the model is rebuilt after its paper.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        throw TextUnavailable();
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

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Layers.Count / 2;
        }
        else
        {
            // Validate visual-patch options only when we're building the default VLM
            // stack — that's the branch that consumes _options.ImageSize and
            // _options.MaxVisualTokens via ComputePatchSize(). When the caller
            // supplies Architecture.Layers, those options are irrelevant and the
            // validation would spuriously reject otherwise valid custom-layer setups.
            ValidateVisualPatchOptions(_options.ImageSize, _options.MaxVisualTokens);
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultTokenReductionVLMLayers(
                    _options.VisionDim,
                    _options.VisionDim * 2,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    _options.NumHeads,
                    _options.DropoutRate,
                    patchSize: ComputePatchSize()
                )
            );
            ComputeEncoderDecoderBoundary();
        }
        ValidateEncoderDecoderBoundary(_encoderLayerEnd);
    }

    // DeepSeek-VL (Lu 2024) uses SigLIP-L/16 + SAM-B/16 — 16x16 patches.
    private int ComputePatchSize() =>
        ComputeVisualPatchSize(_options.ImageSize, _options.MaxVisualTokens, roundUp: true);

    // +2 leading layers from the helper: PatchEmbedding + LayerNorm.
    private void ComputeEncoderDecoderBoundary()
    {
        _encoderLayerEnd = ComputeVisionLanguageBoundary(
            leadingLayerCount: 2,
            visionLayerCount: _options.NumVisionLayers,
            visionBlockLayerCount: TransformerBlockLayerCount(_options.DropoutRate),
            trailingLayerCount: 5
        );
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = NormalizePredictInput(input, _options.ImageMean, _options.ImageStd);
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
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
            Name = _useNativeMode ? "DeepSeek-VL-Native" : "DeepSeek-VL-ONNX",
            Description =
                "DeepSeek-VL: Towards Real-World Vision-Language Understanding (Lu et al., 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "DeepSeek-VL";
        m.AdditionalInfo["InstructionType"] = ReportedArchitectureType(
            AiDotNet.VisionLanguage.Encoders.InstructionTunedArchitectureType.MLPProjection, _options.InstructionArchitectureType);
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["HybridEncoder"] = _options.UseHybridEncoder.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(DeepSeekVL<T>));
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
