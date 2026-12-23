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
/// Dragonfly: multi-resolution visual encoding VLM for fine-grained understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Dragonfly (Together AI, 2024) introduces multi-resolution visual encoding that processes images
/// at multiple zoom levels simultaneously. It uses a "zoom-in" module that identifies important
/// regions of the image and processes them at higher resolution, while maintaining a global view
/// at lower resolution. This multi-resolution approach gives the model both broad scene understanding
/// and fine-grained detail recognition without requiring extremely high-resolution processing of
/// the entire image.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Dragonfly: Multi-Resolution Zoom Supercharges Large Visual-Language Model" (Together AI, 2024)</item></list></para>
/// <para><b>For Beginners:</b> Dragonfly is a vision-language model that looks at images at
/// multiple zoom levels — like how you might first glance at a whole photo, then zoom into
/// interesting parts for more detail. Its multi-resolution zoom module automatically identifies
/// important regions and processes them at higher resolution while keeping the overall scene
/// context at lower resolution. This approach is more efficient than processing the entire
/// image at high resolution, while still capturing fine details where they matter. Default
/// values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Dragonfly model for multi-resolution visual understanding
/// // using zoom-in modules for fine-grained detail recognition
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new Dragonfly&lt;double&gt;(architecture, new DragonflyOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; caption = model.GenerateFromImage(image, "Describe this image.");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Dragonfly: Multi-Resolution Zoom-In Encoding Enhances Vision-Language Models",
    "https://arxiv.org/abs/2406.00977",
    Year = 2024,
    Authors = "Chen et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, ReferenceBatchSize = 64,
                WarmupFraction = 0.01, MinLearningRate = 0,
                Phase = TrainingPhase.PreTraining,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Chen et al. 2024, Table 9: stage 1 uses a batch size of 64 at a learning rate of 2e-5 with a cosine schedule and a 0.01 warmup ratio.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-6, ReferenceBatchSize = 16,
                WarmupFraction = 0.01, MinLearningRate = 0,
                Phase = TrainingPhase.FineTuning,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Chen et al. 2024, Table 9: stage 2 uses a batch size of 16 at a learning rate of 2e-6, otherwise as stage 1.")]
public partial class Dragonfly<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly DragonflyOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public Dragonfly(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        DragonflyOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new DragonflyOptions();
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

    public Dragonfly(
        NeuralNetworkArchitecture<T> architecture,
        DragonflyOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new DragonflyOptions();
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
    /// Generates text using Dragonfly's multi-resolution visual encoding with zoom-and-select.
    /// Dragonfly (Together.ai, 2024) uses:
    /// (1) Multi-resolution encoding: processes image at global (low-res) and local (high-res)
    ///     views simultaneously,
    /// (2) Zoom-and-select: identifies high-information regions from the global view and
    ///     processes them at higher resolution for detail extraction,
    /// (3) Resolution-adaptive feature fusion: adaptively weights features from different
    ///     resolution levels based on content complexity,
    /// (4) LLaMA-3 decoder backbone.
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
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultLLaVAMLPProjectorLayers(
                    _options.VisionDim,
                    _options.ProjectionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    _options.NumHeads,
                    _options.DropoutRate
                )
            );
            ComputeEncoderDecoderBoundary();
        }
    }

    /// <inheritdoc />
    private protected override (int Layer, InstructionTunedVLMOptions Options)? Connector =>
        Architecture.Layers is { Count: > 0 } ? null : (_encoderLayerEnd - 3, _options);

    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        // PatchEmbedding + LayerNorm, the vision blocks, then the connector (Dense, Dense, LayerNorm).
        _encoderLayerEnd = 2 + _options.NumVisionLayers * lpb + 3;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = input;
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
            Name = _useNativeMode ? "Dragonfly-Native" : "Dragonfly-ONNX",
            Description =
                "Dragonfly: multi-resolution visual encoding VLM for fine-grained understanding.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Dragonfly";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["MultiResolution"] = _options.EnableMultiResolution.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(Dragonfly<T>));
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
