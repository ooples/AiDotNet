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
/// LLaVA-1.5: improved baselines with visual instruction tuning using MLP cross-modal connector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLaVA-1.5 (Liu et al., 2024) improves upon LLaVA by replacing the linear projection with
/// a two-layer MLP cross-modal connector, using higher-resolution CLIP-ViT-L/14 at 336px,
/// and adding academic-task-oriented VQA data. It achieves SOTA results on 11 benchmarks with
/// simple modifications to the original LLaVA architecture.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Improved Baselines with Visual Instruction Tuning" (Liu et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> LLaVA-1.5 is an improved version of the original LLaVA (Large
/// Language and Vision Assistant) that makes simple but effective upgrades: it replaces the
/// single linear projection with a two-layer MLP connector (for better visual-to-text mapping),
/// uses a higher-resolution CLIP-ViT-L/14 encoder at 336 pixels (for sharper visual detail),
/// and adds academic VQA training data. Despite these minimal changes, it achieved
/// state-of-the-art results on 11 benchmarks, demonstrating that careful engineering of
/// the basics often matters more than complex architectural innovations. Default values
/// follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native LLaVA15 model.</para>
/// <code>
/// var options = new LLaVA15Options
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16, ProjectionDim = 32,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new LLaVA15&lt;double&gt;(architecture, options);
/// model.SetTrainingMode(false);
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, options.ImageSize, options.ImageSize);
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);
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
    "Improved Baselines with Visual Instruction Tuning",
    "https://arxiv.org/abs/2310.03744",
    Year = 2024,
    Authors = "Liu et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, WeightDecay = 0,
                ReferenceBatchSize = 256, WarmupFraction = 0.03, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.PreTraining,
                Source = "Liu et al. 2024, Table 9: pre-training uses AdamW at a batch size of 256, a "
                        + "learning rate of 1e-3, cosine decay with a warmup ratio of 0.03, no weight "
                        + "decay and 1 epoch. The zero weight decay is the table's value.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, WeightDecay = 0,
                ReferenceBatchSize = 128, WarmupFraction = 0.03, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.FineTuning,
                Source = "Liu et al. 2024, Table 9: fine-tuning uses a batch size of 128 and a learning "
                        + "rate of 2e-5 over 3 epochs, otherwise as pre-training.")]
public partial class LLaVA15<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly LLaVA15Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    public LLaVA15(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        LLaVA15Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new LLaVA15Options();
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

    public LLaVA15(
        NeuralNetworkArchitecture<T> architecture,
        LLaVA15Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new LLaVA15Options();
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
        for (int i = 0; i < EncoderLayerEnd; i++)
            c = Layers[i].Forward(c);
        return L2Normalize(c);
    }

    /// <summary>
    /// Generates text using LLaVA-1.5's MLP cross-modal connector architecture.
    /// LLaVA-1.5 (Liu et al., 2024) improves upon LLaVA with:
    /// (1) 2-layer MLP cross-modal connector: replaces linear projection with
    ///     Linear → GELU → Linear for richer visual-to-language mapping,
    /// (2) CLIP-ViT-L/14 at 336px: higher resolution for finer visual detail,
    /// (3) Academic VQA data: adds OCR, chart, and diagram understanding data,
    /// (4) Vicuna decoder backbone.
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
        }
        CaptureEncoderBoundary();
    }

    /// <inheritdoc />
    private protected override InstructionTunedVLMOptions ConnectorOptions => _options;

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
            Name = _useNativeMode ? "LLaVA-1.5-Native" : "LLaVA-1.5-ONNX",
            Description =
                "LLaVA-1.5: Improved Baselines with Visual Instruction Tuning (Liu et al., 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "LLaVA-1.5";
        m.AdditionalInfo["InstructionType"] = ReportedArchitectureType(
            AiDotNet.VisionLanguage.Encoders.InstructionTunedArchitectureType.MLPProjection, _options.InstructionArchitectureType);
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(LLaVA15<T>));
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
