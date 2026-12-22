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
/// InternVL2.5: improved training data and strategy over InternVL2 with InternLM2.5 backbone.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// InternVL2.5 (Chen et al., 2024) refines InternVL2 with improved training data curation and
/// strategy, using InternLM2.5 as the language backbone. It maintains the pixel shuffle and
/// dynamic resolution architecture while achieving stronger benchmark performance.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Expanding Performance Boundaries of Open-Source Multimodal Models with InternVL 2.5" (Chen et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> InternVL 2.5 refines InternVL2 with better training data and
/// improved training strategies while keeping the same pixel shuffle and dynamic resolution
/// architecture. The key improvements are in data curation — more carefully selected and
/// filtered training examples — and optimized training recipes that help the model learn
/// more effectively. It uses InternLM2.5 as the language backbone, achieving stronger
/// benchmark scores across diverse tasks including document understanding, chart reasoning,
/// and visual question answering. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an InternVL 2.5 model with improved training recipes
/// // using InternViT-6B encoder with InternLM2.5 backbone
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new InternVL25&lt;double&gt;(architecture, new InternVL25Options());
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
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling",
    "https://arxiv.org/abs/2412.05271",
    Year = 2024,
    Authors = "Chen et al."
)]
[PaperOptimizer(OptimizerKind.Unspecified, Component = "projector", LearningRate = 2e-4, WeightDecay = 0.05, ReferenceBatchSize = 512,
                Phase = TrainingPhase.PreTraining,
                Source = "Chen et al. 2024, Sec. 3.2, Table 3, stage 1 of the 8B model: the projector alone at "
                        + "2e-4 with weight decay 0.05 and a packed batch of 512.")]
[PaperOptimizer(OptimizerKind.Unspecified, Component = "vision encoder", LearningRate = 1e-5, WeightDecay = 0.05, ReferenceBatchSize = 1024,
                Phase = TrainingPhase.PreTraining,
                Source = "Chen et al. 2024, Sec. 3.2, Table 3, stage 1.5 of the 8B model: the vision encoder and "
                        + "projector at 1e-5 with weight decay 0.05 and a packed batch of 1,024.")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 4e-5, WeightDecay = 0.05, ReferenceBatchSize = 512, Epochs = 1,
                Phase = TrainingPhase.FineTuning,
                Source = "Chen et al. 2024, Sec. 3.2, Table 3, stage 2 of the 8B model, which the default options "
                        + "describe: 4e-5, weight decay 0.05, a packed batch of 512 and 1 epoch. The 1B to 4B "
                        + "models use weight decay 0.01, and those from 26B up 2e-5. The paper names no optimizer.")]
public partial class InternVL25<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly InternVL25Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public InternVL25(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        InternVL25Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new InternVL25Options();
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
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public InternVL25(
        NeuralNetworkArchitecture<T> architecture,
        InternVL25Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new InternVL25Options();
        Options = _options;
        _options.ValidateVisualSizing();
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, phase: TrainingPhase.FineTuning)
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
    /// Generates text using InternVL2.5's improved pixel shuffle + dynamic resolution.
    /// InternVL2.5 (Chen et al., 2024) refines InternVL2 with:
    /// (1) Improved training data curation: higher quality instruction data with
    ///     better coverage of OCR, charts, and multi-language scenarios,
    /// (2) Enhanced pixel shuffle: same 2x2→1 compression with improved feature
    ///     aggregation via weighted channel mixing instead of simple averaging,
    /// (3) Better MLP alignment from refined training strategy,
    /// (4) InternLM2.5 decoder backbone with improved reasoning.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        int psFactor = _options.PixelShuffleFactor;

        // Step 1: InternViT-6B vision encoder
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
            // Validate visual-patch options only when building the default VLM stack —
            // ComputePatchSize() is the only consumer of _options.ImageSize /
            // _options.MaxVisualTokens; when Architecture.Layers is supplied those
            // options are irrelevant and validation would spuriously reject custom-
            // layer setups.
            ValidateVisualPatchOptions(_options.ImageSize, _options.MaxVisualTokens);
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
        ValidateEncoderDecoderBoundary(_encoderLayerEnd);
    }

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
            Name = _useNativeMode ? "InternVL2.5-Native" : "InternVL2.5-ONNX",
            Description =
                "InternVL 2.5: Expanding Performance Boundaries of Open-Source Multimodal Models (Chen et al., 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "InternVL2.5";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["DynamicResolution"] = _options.EnableDynamicResolution.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(InternVL25<T>));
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
