using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>
/// SmolVLM: compact and efficient VLM designed for edge deployment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SmolVLM (HuggingFace, 2025) is designed from the ground up to be small and efficient while
/// maintaining strong visual understanding capabilities. It targets edge deployment scenarios
/// where memory and compute are severely constrained. The model uses efficient tokenization
/// and compact architecture choices to minimize its footprint while preserving the ability
/// to understand images, answer visual questions, and follow instructions about visual content.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "SmolVLM: Redefining Small and Efficient Multimodal Models" (HuggingFace, 2025)</item></list></para>
/// <para><b>For Beginners:</b> SmolVLM from HuggingFace is built for maximum efficiency on
/// edge devices. Unlike models that are large and then distilled down, SmolVLM is designed
/// from scratch to be compact — every architecture choice prioritizes keeping the model small
/// while maintaining quality. It uses efficient visual tokenization to reduce the number of
/// tokens needed to represent an image, cutting memory and compute requirements. This makes
/// it ideal for deploying visual AI on phones, tablets, IoT devices, and other hardware
/// where larger models simply won't fit. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SmolVLM model for ultra-efficient edge deployment
/// // with compact architecture optimized for constrained devices
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new SmolVLM&lt;double&gt;(architecture, new SmolVLMOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; caption = model.GenerateFromImage(image, "Describe this image.");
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
    "SmolVLM: Redefining Small and Efficient Multimodal Models",
    "https://arxiv.org/abs/2504.05299",
    Year = 2025,
    Authors = "HuggingFace"
)]
[PaperOptimizer(OptimizerKind.AdamW, Component = "connector", LearningRate = 1e-4, WeightDecay = 0.1, Beta1 = 0.9, Beta2 = 0.999,
                WarmupSteps = 2000, MaxGradientNorm = 1.0, ReferenceBatchSize = 1024,
                Provenance = RecipeProvenance.ReleasedCode, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, Phase = TrainingPhase.PreTraining,
                Source = "The paper (Marafioti et al. 2025) states no optimizer settings. The team's published "
                        + "launch configuration tr_348_smolvlm_2B gives the first stage, with both backbones "
                        + "frozen: AdamW at 1e-4 with 2,000 warmup steps, linear decay and batches of 1,024.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 0.1, Beta1 = 0.9, Beta2 = 0.999, WarmupSteps = 100,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 2048, TrainingSteps = 6000,
                Provenance = RecipeProvenance.ReleasedCode, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, Phase = TrainingPhase.PreTraining,
                Source = "The paper (Marafioti et al. 2025) states no optimizer settings. The team's published "
                        + "launch configuration tr_350_smolvlm_2B_2nd_stage gives the second stage, with every "
                        + "weight training: AdamW at 1e-4 with 100 warmup steps, linear decay and batches of 2,048.")]
public partial class SmolVLM<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly SmolVLMOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public SmolVLM(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        SmolVLMOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new SmolVLMOptions();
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
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public SmolVLM(
        NeuralNetworkArchitecture<T> architecture,
        SmolVLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new SmolVLMOptions();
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
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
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
    /// Generates text using SmolVLM's Idefics3 pixel-shuffle compression architecture.
    /// SmolVLM (HuggingFace, 2024) uses Idefics3 architecture with:
    /// (1) SigLIP vision encoder with pixel shuffle downsampling: rearranges a 2x2 spatial
    ///     block into channel dimension, reducing token count by 4x while preserving info,
    /// (2) Learned pooling MLP: projects the shuffled features to the LM embedding space
    ///     with a lightweight 2-layer MLP,
    /// (3) Efficient design: targets edge/mobile deployment with 256M-2.2B parameter range,
    /// (4) SmolLM decoder backbone.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        // Step 1: SigLIP vision encoder
        var visualFeatures = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            visualFeatures = Layers[i].Forward(visualFeatures);

        // Embed the prompt tokens and append them to the visual token sequence
        Tensor<T> fusedInput;
        if (prompt is not null)
        {
            var promptTokens = TokenizeText(prompt);
            fusedInput = FusePromptTokens(visualFeatures, promptTokens);
        }
        else
        {
            fusedInput = visualFeatures;
        }

        var output = fusedInput;
        for (int i = _encoderLayerEnd; i < Layers.Count; i++)
            output = Layers[i].Forward(output);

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
            // Patch-size validation only applies to the default pixel-shuffle
            // projector path — custom Architecture.Layers stacks don't consume
            // the patch options, so don't reject them on those values.
            ValidatePatchOptions();
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultPixelShuffleProjectorLayers(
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
        ValidateEncoderDecoderBoundary();
    }

    // SmolVLM (Marafioti et al. 2024) ViT patch size = imageSize / sqrt(maxVisualTokens). For the 2.2B variant: 384 / 16 = 24.
    private int ComputePatchSize()
    {
        ValidatePatchOptions();
        double targetTokensPerSide = Math.Sqrt(_options.MaxVisualTokens);
        return Math.Max(1, (int)Math.Ceiling(_options.ImageSize / targetTokensPerSide));
    }

    private void ValidatePatchOptions()
    {
        if (_options.ImageSize <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(_options.ImageSize),
                _options.ImageSize,
                "ImageSize must be greater than 0."
            );
        if (_options.MaxVisualTokens <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(_options.MaxVisualTokens),
                _options.MaxVisualTokens,
                "MaxVisualTokens must be greater than 0."
            );
    }

    // +2 leading layers from the helper: PatchEmbedding + LayerNorm. Previously +1 (LayerNorm only).
    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        _encoderLayerEnd = 2 + _options.NumVisionLayers * lpb + 5;
    }

    private void ValidateEncoderDecoderBoundary()
    {
        if (_encoderLayerEnd <= 0 || _encoderLayerEnd > Layers.Count)
            throw new InvalidOperationException(
                $"Invalid encoder boundary {_encoderLayerEnd} for {Layers.Count} layers."
            );
    }

    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var encoding = _tokenizer.Encode(text);
        int seqLen = Math.Min(encoding.TokenIds.Count, _options.MaxSequenceLength);
        return TokenIdsToTensor(encoding.TokenIds, seqLen);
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
            Name = _useNativeMode ? "SmolVLM-Native" : "SmolVLM-ONNX",
            Description = "SmolVLM: compact and efficient VLM designed for edge deployment.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "SmolVLM";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["ModelVariant"] = _options.ModelVariant;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(SmolVLM<T>));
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
