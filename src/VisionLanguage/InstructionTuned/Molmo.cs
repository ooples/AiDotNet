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
/// Molmo: open VLM with pointing and grounding capabilities.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Molmo (AI2, 2024) from the Allen Institute for AI is a fully open multimodal model with both
/// open weights and open training data (PixMo). It features pointing and grounding capabilities —
/// the model can point to specific objects in images by generating (x, y) coordinates and can
/// localize objects described in natural language. Molmo achieves state-of-the-art performance
/// among open models while providing complete transparency in its training data and methodology.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Multimodal Models" (AI2, 2024)</item></list></para>
/// <para><b>For Beginners:</b> Molmo from AI2 is notable for being fully open — not just
/// the model weights, but also the training data (called PixMo) is publicly available,
/// which is rare for high-performing multimodal models. Beyond standard visual QA, Molmo
/// can "point" to objects in images by outputting coordinate positions, making it useful
/// for tasks like "where is the cat in this image?" where it can indicate the exact location.
/// It achieves state-of-the-art performance among open models while being completely
/// transparent in how it was trained. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native Molmo model.</para>
/// <code>
/// var options = new MolmoOptions
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16, ProjectionDim = 32,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new Molmo&lt;double&gt;(architecture, options);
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
    "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Multimodal Models",
    "https://arxiv.org/abs/2409.17146",
    Year = 2024,
    Authors = "Deitke et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.95, ReferenceBatchSize = 128,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Deitke et al. 2024, Sec. 4: four epochs of AdamW with betas (0.9, 0.95), a "
                        + "batch size of 128 and a cosine learning rate decaying to 10 percent of its "
                        + "peak. No peak rate is declared because the paper's table gives several -- "
                        + "6e-6, 2e-4, 2e-5 and 1e-5 across its fine-tune, warmup and ViT stages -- and "
                        + "the 10 percent floor cannot be stated without knowing which peak it applies "
                        + "to. The model keeps its own optimizer so the schedule is not applied to a "
                        + "library default.")]
public partial class Molmo<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly MolmoOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    public Molmo(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        MolmoOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new MolmoOptions();
        Options = _options;
        _options.ValidateVisualSizing();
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

    public Molmo(
        NeuralNetworkArchitecture<T> architecture,
        MolmoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new MolmoOptions();
        Options = _options;
        _options.ValidateVisualSizing();
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                // The rate and the weight decay come from the options, else the paper; the betas only from the paper.
                PaperOptimizerFactory.DefaultOptionsFor(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { Beta2 = 0.95 })));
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
    /// Generates text using Molmo's pointing-capable architecture with diverse data mixture.
    /// Molmo (AI2, 2024) uses:
    /// (1) PixMo data: diverse data mixture including pointing annotations where the model
    ///     can output normalized (x,y) coordinates for grounding,
    /// (2) Coordinate-aware visual processing: spatial position encoding that enables the
    ///     model to map visual features to specific image coordinates,
    /// (3) Multi-crop visual encoding: image processed at multiple crops with a connector
    ///     MLP that preserves spatial correspondence,
    /// (4) OLMo decoder backbone.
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
            Name = _useNativeMode ? "Molmo-Native" : "Molmo-ONNX",
            Description = "Molmo: open VLM with pointing and grounding capabilities.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Molmo";
        m.AdditionalInfo["InstructionType"] = ReportedArchitectureType(
            AiDotNet.VisionLanguage.Encoders.InstructionTunedArchitectureType.MLPProjection, _options.InstructionArchitectureType);
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["Pointing"] = _options.EnablePointing.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(Molmo<T>));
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
