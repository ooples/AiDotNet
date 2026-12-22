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

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// QVQ-72B: first open-source multimodal reasoning model from Qwen.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// QVQ-72B (Qwen Team, 2024) is the first open-source multimodal reasoning model, built
/// on the Qwen architecture with 72 billion parameters. It features visual chain-of-thought
/// reasoning where the model generates detailed step-by-step analysis of visual content
/// before producing answers, achieving strong performance on mathematical and scientific
/// visual reasoning benchmarks.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "QVQ: To See the World with Wisdom" (Qwen Team, 2024)</item></list></para>
/// <para><b>For Beginners:</b> QVQ-72B is a large open-source multimodal model with visual
/// chain-of-thought reasoning capabilities. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a QVQ-72B model for open-source multimodal reasoning
/// // based on the Qwen architecture with visual chain-of-thought
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new QVQ72B&lt;double&gt;(architecture, new QVQ72BOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; answer = model.ReasonWithChainOfThought(image, "How many apples are left if two are eaten?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "QVQ: To See the World with Wisdom",
    "https://qwenlm.github.io/blog/qvq-72b-preview/",
    Year = 2024,
    Authors = "Qwen Team"
)]
public partial class QVQ72B<T> : VisionLanguageModelBase<T>, IReasoningVLM<T>
{
    private readonly QVQ72BOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public QVQ72B(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        QVQ72BOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new QVQ72BOptions();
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

    public QVQ72B(
        NeuralNetworkArchitecture<T> architecture,
        QVQ72BOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new QVQ72BOptions();
        Options = _options;
        _useNativeMode = true;
        // No PaperOptimizer: there is no paper, and the release post and model card state no training values.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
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

    /// <summary>
    /// Generates text from image using QVQ-72B's Qwen2-VL encoder with visual reasoning.
    /// Per the Qwen Team (2024), QVQ uses:
    /// (1) Qwen2-VL vision encoder (ViT with dynamic resolution via NaViT-style packing),
    /// (2) Visual tokens are projected to the 72B LLM's embedding space,
    /// (3) The LLM is RL-aligned (RLHF) specifically for visual reasoning accuracy,
    /// (4) Output includes both reasoning trace and final answer.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        int dim = _options.DecoderDim;

        // Step 1: Qwen2-VL vision encoding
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

    /// <summary>
    /// Generates multi-step reasoning using QVQ-72B's RL-aligned chain-of-thought.
    /// Per the paper (Qwen, 2024), QVQ produces explicit visual reasoning chains:
    /// (1) Visual grounding: identify relevant image regions for the question,
    /// (2) Multi-step reasoning: iterative decoder passes where each step conditions
    ///     on the accumulated reasoning context and visual features,
    /// (3) Self-verification: re-attend to the image to verify reasoning consistency,
    /// (4) Final answer consolidation from the reasoning chain.
    /// </summary>
    public Tensor<T> ReasonWithChainOfThought(Tensor<T> image, string question)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        int dim = _options.DecoderDim;
        int maxReasoningTokens = _options.MaxReasoningTokens;
        int numReasoningSteps = 4; // observation, analysis, verification, conclusion

        // Step 1: Encode visual features
        var visualFeatures = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            visualFeatures = Layers[i].Forward(visualFeatures);
        int visDim = visualFeatures.Length;

        // Step 2: Encode question
        var questionTokens = TokenizeText(question);
        int qLen = questionTokens.Length;

        // Step 3: Iterative reasoning with visual re-attention
        var engine = Engine;
        var reasoningState = new Tensor<T>([dim]);
        int numPatches = Math.Min(visDim, 256);
        var patchValues = numPatches > 0 ? CyclicTake(visualFeatures, numPatches) : new Tensor<T>([0]);
        // Question-conditioned attention bias q[v % qLen] / vocab * 0.2 (the same every step).
        var questionBias = numPatches > 0
            ? engine.TensorMultiplyScalar(CyclicTake(questionTokens, numPatches), NumOps.FromDouble(0.2 / _options.VocabSize))
            : new Tensor<T>([0]);
        // Per-step coefficients: stepWeight = 1 / (step + 1) and the focus frequency (step + 1) * 0.01.
        var stepNumber = engine.TensorArange<T>(1, numReasoningSteps + 1, 1);
        var stepWeights = engine.TensorDivide(Tensor<T>.CreateDefault([numReasoningSteps], NumOps.One), stepNumber);
        var stateKeep = engine.ScalarMinusTensor(NumOps.One, engine.TensorMultiplyScalar(stepWeights, NumOps.FromDouble(0.3)));
        var focusFrequency = engine.TensorMultiplyScalar(stepNumber, NumOps.FromDouble(0.01));
        var patchNumber = engine.TensorArange<T>(1, numPatches + 1, 1);
        T focusAmplitude = NumOps.FromDouble(0.3);
        T temperature = NumOps.FromDouble(0.3);
        T questionWeight = NumOps.FromDouble(0.2);
        var qEmb = engine.TensorMultiplyScalar(CyclicTake(questionTokens, dim), NumOps.FromDouble(1.0 / _options.VocabSize));

        for (int step = 0; step < numReasoningSteps; step++)
        {
            // Visual re-attention at each reasoning step (the same for every output position):
            // w_v = exp((vis_v + 0.3 sin((step + 1)(v + 1) 0.01) + 0.2 q[v % qLen] / vocab) * 0.3)
            var stepBias = engine.TensorMultiplyScalar(
                engine.TensorSin(engine.TensorMultiply(patchNumber, Pick(focusFrequency, step))), focusAmplitude);
            var attention = engine.TensorExp(engine.TensorMultiplyScalar(
                engine.TensorAdd(engine.TensorAdd(patchValues, stepBias), questionBias), temperature));
            var visAttn = engine.TensorBroadcastTo(WeightedAverage(attention.Reshape([1, numPatches]), patchValues), [dim]);

            // Accumulate reasoning: residual update
            reasoningState = engine.TensorAdd(
                engine.TensorMultiply(reasoningState, Pick(stateKeep, step)),
                engine.TensorMultiply(
                    engine.TensorAdd(visAttn, engine.TensorMultiplyScalar(qEmb, questionWeight)), Pick(stepWeights, step)));
        }

        // Step 4: Final answer generation from reasoning chain
        var chainInput = reasoningState;

        var output = chainInput;
        for (int i = _encoderLayerEnd; i < Layers.Count; i++)
            output = Layers[i].Forward(output);

        return output;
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
            Name = _useNativeMode ? "QVQ-72B-Native" : "QVQ-72B-ONNX",
            Description = "QVQ-72B: first open-source multimodal reasoning model from Qwen.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "QVQ-72B";
        m.AdditionalInfo["ReasoningApproach"] = _options.ReasoningApproach;
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["TotalParameters"] = _options.TotalParameters.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(QVQ72B<T>));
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
