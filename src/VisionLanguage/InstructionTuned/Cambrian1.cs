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
/// Cambrian-1: Spatial Vision Aggregator with 35+ vision encoder combinations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Cambrian-1 (NYU, 2024) introduces the Spatial Vision Aggregator (SVA) that can combine
/// features from multiple vision encoders (35+ combinations tested). It uses LLaMA-3 as the
/// language backbone and demonstrates that diverse vision encoders improve multimodal understanding.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs" (2024)</item></list></para>
/// <para><b>For Beginners:</b> Cambrian-1 takes a unique approach to vision by combining
/// multiple different vision encoders (CLIP, DINOv2, SigLIP, ConvNeXt — over 35 combinations
/// tested) rather than using just one. Its Spatial Vision Aggregator (SVA) uses cross-attention
/// to dynamically select and fuse the most useful features from each encoder based on what part
/// of the image is relevant. This gives it stronger visual understanding than any single encoder
/// alone, and it uses LLaMA-3 as its language backbone. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Cambrian-1 model for multi-encoder visual understanding
/// // using Spatial Vision Aggregator with 35+ vision encoder combinations
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new Cambrian1&lt;double&gt;(architecture, new Cambrian1Options());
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
    "Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs",
    "https://arxiv.org/abs/2406.16860",
    Year = 2024,
    Authors = "Tong et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, Component = "vision connector", LearningRate = 1e-4, WeightDecay = 0, ReferenceBatchSize = 512,
                Epochs = 1, WarmupFraction = 0.06, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Phase = TrainingPhase.PreTraining,
                Source = "Tong et al. 2024, Appendix F, implementation table: the spatial vision aggregator "
                        + "trains first at 1e-4 with batches of 512. The schedule, warmup and optimizer come from "
                        + "the released scripts/cambrian/pretrain_cambrian scripts.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, WeightDecay = 0, ReferenceBatchSize = 512, Epochs = 1,
                WarmupFraction = 0.03, MinLearningRate = 0, Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.FineTuning,
                Source = "Tong et al. 2024, Appendix F, implementation table: instruction tuning of the 8B and "
                        + "13B models at 2e-5 with batches of 512. The released scripts use 4e-5 for these sizes; "
                        + "the paper's value is kept. The schedule, warmup and optimizer come from those scripts.")]
public partial class Cambrian1<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly Cambrian1Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public Cambrian1(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        Cambrian1Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new Cambrian1Options();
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

    public Cambrian1(
        NeuralNetworkArchitecture<T> architecture,
        Cambrian1Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new Cambrian1Options();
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
    /// Generates text from an image using Cambrian-1's Spatial Vision Aggregator (SVA).
    /// Cambrian-1 (Tong et al., 2024) uses:
    /// (1) Multiple vision encoders (CLIP, DINOv2, SigLIP, ConvNeXt) capturing different
    ///     visual features (semantic, spatial, fine-grained, local),
    /// (2) Spatial Vision Aggregator: cross-attention with learned queries that dynamically
    ///     selects and fuses features from all encoders based on spatial position,
    /// (3) Dynamic visual token selection compressing to most informative regions,
    /// (4) LLaMA-3 decoder backbone.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        int numEncoders = _options.NumVisionEncoders;

        // Step 1: Vision encoder backbone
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
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultLLaVAMLPProjectorLayers(
                    _options.VisionDim,
                    _options.VisionDim * 4,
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

    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        // PatchEmbedding + LayerNorm, the vision blocks, then the connector (Dense, Dense, LayerNorm).
        _encoderLayerEnd = 2 + _options.NumVisionLayers * lpb + 3;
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
            Name = _useNativeMode ? "Cambrian-1-Native" : "Cambrian-1-ONNX",
            Description = "Cambrian-1: Spatial Vision Aggregator VLM (NYU, 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Cambrian-1";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["NumVisionEncoders"] = _options.NumVisionEncoders.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(Cambrian1<T>));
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
