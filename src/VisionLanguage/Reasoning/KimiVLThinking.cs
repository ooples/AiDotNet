using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Kimi-VL-Thinking: long chain-of-thought reasoning with RL alignment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kimi-VL-Thinking (Moonshot AI, 2025) extends Kimi-VL with long chain-of-thought reasoning
/// capabilities trained through reinforcement learning alignment. It generates structured
/// multi-step reasoning traces for complex visual problems, breaking down tasks into
/// intermediate steps before producing final answers.
/// </para>
/// <para>
/// The published language model is not implemented yet: training, <c>Predict</c> and <c>EncodeImage</c> run a generic
/// vision-language layer stack, and the methods that would give this model's answer throw <see cref="NotSupportedException"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Kimi-VL Technical Report" (Moonshot AI, 2025)</item></list></para>
/// <para><b>For Beginners:</b> Kimi-VL-Thinking is a vision-language model specialized in
/// long chain-of-thought reasoning for complex visual tasks. Default values follow the
/// original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Kimi-VL-Thinking model for long chain-of-thought visual reasoning
/// // with RL alignment for structured multi-step problem solving
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new KimiVLThinking&lt;double&gt;(architecture, new KimiVLThinkingOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; features = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Kimi-VL Technical Report",
    "https://arxiv.org/abs/2504.07491",
    Year = 2025,
    Authors = "Moonshot AI"
)]
public partial class KimiVLThinking<T> : VisionLanguageModelBase<T>, IReasoningVLM<T>
{
    private readonly KimiVLThinkingOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public KimiVLThinking(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        KimiVLThinkingOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new KimiVLThinkingOptions();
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

    public KimiVLThinking(
        NeuralNetworkArchitecture<T> architecture,
        KimiVLThinkingOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new KimiVLThinkingOptions();
        Options = _options;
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
    public string ReasoningApproach => _options.ReasoningApproach;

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

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">In native mode, because this model's published language model is not
    /// implemented; in ONNX mode when a prompt is given, because the graph receives only the image.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(image, prompt);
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
        return RunAnswerGraph(image, sb.ToString());
    }

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always, until the published architecture is implemented.</exception>
    public Tensor<T> ReasonWithChainOfThought(Tensor<T> image, string question) =>
        throw NotImplementedToPaper(nameof(ReasonWithChainOfThought));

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
            // ComputePatchSize() is only reached on the default resampler stack;
            // custom Architecture.Layers stacks don't consume patch options, so
            // don't reject them on those values.
            ValidatePatchOptions();
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultCrossAttentionResamplerVLMLayers(
                    _options.VisionDim,
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    4,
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

    // +2 leading layers from the helper: PatchEmbedding + LayerNorm.
    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        int resamplerLpb = _options.DropoutRate > 0 ? 8 : 7;
        _encoderLayerEnd = 2 + _options.NumVisionLayers * lpb + 4 * resamplerLpb + 1;
    }

    private void ValidateEncoderDecoderBoundary()
    {
        if (_encoderLayerEnd <= 0 || _encoderLayerEnd > Layers.Count)
            throw new InvalidOperationException(
                $"Invalid encoder boundary {_encoderLayerEnd} for {Layers.Count} layers."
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
            Name = _useNativeMode ? "Kimi-VL-Thinking-Native" : "Kimi-VL-Thinking-ONNX",
            Description = "Kimi-VL-Thinking: long chain-of-thought reasoning with RL alignment.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Kimi-VL-Thinking";
        m.AdditionalInfo["ReasoningApproach"] = _options.ReasoningApproach;
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["TotalParameters"] = _options.TotalParameters.ToString();
        m.AdditionalInfo["LongThinking"] = _options.EnableLongThinking.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(KimiVLThinking<T>));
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
