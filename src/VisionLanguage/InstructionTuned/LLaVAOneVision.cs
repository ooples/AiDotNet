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
/// LLaVA-OneVision: single model for images, multi-image, and videos with easy visual task transfer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLaVA-OneVision (Li et al., 2024) extends LLaVA-NeXT to handle single images, multi-image,
/// and video inputs in a single unified model. It uses SigLIP-SO400M vision encoder with
/// Qwen2 language backbone and achieves strong performance across image, multi-image, and video
/// benchmarks through curriculum-based visual instruction tuning.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "LLaVA-OneVision: Easy Visual Task Transfer" (Li et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> LLaVA-OneVision is a unified model that handles single images,
/// multiple images, and videos all in one architecture — previous models typically only
/// handled one type. It uses the SigLIP-SO400M vision encoder (a shape-optimized version
/// of SigLIP) with a Qwen2 language backbone. Through curriculum-based training — first
/// learning from single images, then multi-image tasks, then video — the model develops
/// strong visual understanding that transfers easily across different input types. This
/// means you can use the same model for photo analysis, comparing multiple images, and
/// understanding video content. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native LLaVAOneVision model.</para>
/// <code>
/// var options = new LLaVAOneVisionOptions
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16, ProjectionDim = 32,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new LLaVAOneVision&lt;double&gt;(architecture, options);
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
    "LLaVA-OneVision: Easy Visual Task Transfer",
    "https://arxiv.org/abs/2408.03326",
    Year = 2024,
    Authors = "Li et al."
)]
public partial class LLaVAOneVision<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly LLaVAOneVisionOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    public LLaVAOneVision(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        LLaVAOneVisionOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new LLaVAOneVisionOptions();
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

    public LLaVAOneVision(
        NeuralNetworkArchitecture<T> architecture,
        LLaVAOneVisionOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new LLaVAOneVisionOptions();
        Options = _options;
        _options.ValidateVisualSizing();
        _useNativeMode = true;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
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
    /// Generates text using LLaVA-OneVision's unified image/multi-image/video architecture.
    /// LLaVA-OneVision (Li et al., 2024) extends LLaVA-NeXT with:
    /// (1) SigLIP-SO400M vision encoder: sigmoid-loss contrastive encoder providing
    ///     dense visual features at 384px resolution,
    /// (2) AnyRes+ tiling: improved dynamic resolution with bilinear interpolation
    ///     for sub-tile feature alignment across different aspect ratios,
    /// (3) Curriculum-based visual instruction tuning: stage-1 alignment, stage-2
    ///     single-image, stage-3 multi-image/video with progressive data mixing,
    /// (4) Qwen2 decoder backbone with unified image/video token handling.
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
            Name = _useNativeMode ? "LLaVA-OneVision-Native" : "LLaVA-OneVision-ONNX",
            Description = "LLaVA-OneVision: Easy Visual Task Transfer (Li et al., 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "LLaVA-OneVision";
        m.AdditionalInfo["InstructionType"] = ReportedArchitectureType(
            AiDotNet.VisionLanguage.Encoders.InstructionTunedArchitectureType.MLPProjection, _options.InstructionArchitectureType);
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["VideoEnabled"] = _options.EnableVideo.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(LLaVAOneVision<T>));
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
