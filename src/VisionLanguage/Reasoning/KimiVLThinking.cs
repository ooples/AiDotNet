using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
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
/// Tensor&lt;double&gt; answer = model.ReasonWithChainOfThought(image, "How many apples are left if two are eaten?");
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
[PaperOptimizer(OptimizerKind.Muon, LearningRate = 1e-4, WeightDecay = 0.1, Momentum = 0.95,
                ReferenceBatchSize = 4096, WarmupSteps = 100,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                Provenance = RecipeProvenance.DerivedFromCitedWork,
                Source = "Kimi-VL Technical Report (2025), Sec. 2.2-2.3: the enhanced Muon of Liu et al. 2025 (Moonlight) "
                        + "with weight decay trains all parameters; joint pre-training resumes from Moonlight's checkpoint "
                        + "after 5.2T tokens \"using the same learning rate scheduler\" and states no values. The values are "
                        + "Moonlight's for the stage that follows that checkpoint (Liu et al. 2025, arXiv 2502.16982, Sec. 4): "
                        + "weight decay 0.1 in every stage, momentum 0.95, a rise to 1e-4 over 100 steps and a linear "
                        + "decay to 0, at a batch of 4096 sequences. Kimi-VL's own fine-tuning decays from 2e-5 to 2e-6 "
                        + "in a shape it does not state, so no fine-tuning recipe is declared. The long chain-of-thought "
                        + "fine-tuning and reinforcement learning that make the Thinking model state no values.")]
public partial class KimiVLThinking<T> : VisionLanguageModelBase<T>, IReasoningVLM<T>
{
    private readonly KimiVLThinkingOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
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
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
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
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? throw new InvalidOperationException("Kimi-VL declares its paper recipe.");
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
    /// Generates text from image using Kimi-VL-Thinking's RL-aligned long thinking pipeline.
    /// Per the Kimi-VL Technical Report (Moonshot AI, 2025), the Thinking variant adds:
    /// (1) Long thinking mode: generates extended reasoning chains (up to 4096 tokens)
    ///     before producing the final answer, enabling deeper analysis,
    /// (2) RL alignment: RLHF specifically tuned for visual reasoning accuracy with
    ///     reward signals from correctness verification of reasoning steps,
    /// (3) Same MoE backbone as Kimi-VL but with thinking-mode prompt formatting
    ///     that triggers the extended reasoning behavior,
    /// (4) Self-reflection: model can backtrack and revise reasoning when inconsistency detected.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        // Step 1: MoonViT encoding with thinking-mode preprocessing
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
    /// Generates extended reasoning using Kimi-VL-Thinking's RL-aligned long thinking chains.
    /// Per the paper (Moonshot AI, 2025), Thinking mode produces:
    /// (1) Extended thinking chains: up to 4096 reasoning tokens with iterative refinement,
    /// (2) Self-reflection: at each thinking step, the model re-evaluates previous reasoning
    ///     against visual evidence, backtracking when inconsistencies are detected,
    /// (3) RL reward shaping: reasoning quality is rewarded by outcome verification,
    ///     training the model to produce useful intermediate reasoning steps,
    /// (4) Expert-specialized thinking: MoE experts specialize for different reasoning types
    ///     (spatial, counting, OCR, logical inference) activated as needed.
    /// </summary>
    public Tensor<T> ReasonWithChainOfThought(Tensor<T> image, string question)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        int dim = _options.DecoderDim;
        int numExperts = 8;
        int maxThinkingSteps = _options.EnableLongThinking ? 8 : 4;

        // Step 1: MoonViT encoding
        var visualFeatures = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            visualFeatures = Layers[i].Forward(visualFeatures);
        int visDim = visualFeatures.Length;

        // Step 2: Encode question
        var questionTokens = TokenizeText(question);
        int qLen = questionTokens.Length;

        // Step 3: Long thinking with self-reflection and backtracking
        var engine = Engine;
        var thinkingState = new Tensor<T>([dim]);
        int samples = Math.Min(24, visDim);
        int patches = Math.Min(32, visDim);

        // Per-step coefficients for all steps: stepWeight = 1 / sqrt(step + 1) and the router
        // frequency (step + 1) * 0.3.
        var stepNumber = engine.TensorArange<T>(1, maxThinkingSteps + 1, 1);
        var stepWeights = engine.TensorDivide(
            Tensor<T>.CreateDefault([maxThinkingSteps], NumOps.One), engine.TensorSqrt(stepNumber));
        var routerFrequency = engine.TensorMultiplyScalar(stepNumber, NumOps.FromDouble(0.3));
        var expertNumber = engine.TensorArange<T>(1, numExperts + 1, 1);
        T visualWeight = NumOps.FromDouble(0.6);
        T questionScale = NumOps.FromDouble(0.4 / _options.VocabSize);
        T sampleCount = NumOps.FromDouble(samples);
        T patchTotal = NumOps.FromDouble(patches);
        T routerFloor = NumOps.FromDouble(double.MinValue);
        T half = NumOps.FromDouble(0.5);
        T epsilon = NumOps.FromDouble(1e-8);
        T keepRate = NumOps.FromDouble(0.3);
        T questionWeight = NumOps.FromDouble(0.15);
        // Question conditioning: q[d % qLen] / vocab (the same every step).
        var qEmb = engine.TensorMultiplyScalar(CyclicTake(questionTokens, dim), NumOps.FromDouble(1.0 / _options.VocabSize));
        // Expert focus 1 + 0.25 cos((e + 1)(d + 1) 0.003), the same every step.
        var positionFocus = samples == 0
            ? new Tensor<T>([dim, numExperts])
            : engine.TensorAddScalar(
                engine.TensorMultiplyScalar(
                    engine.TensorCos(engine.TensorMultiplyScalar(
                        engine.TensorOuter(engine.TensorArange<T>(1, dim + 1, 1), expertNumber), NumOps.FromDouble(0.003))),
                    NumOps.FromDouble(0.25)),
                NumOps.One);

        for (int step = 0; step < maxThinkingSteps; step++)
        {
            // Save previous state for self-reflection
            var prevStepState = thinkingState;

            // MoE-based reasoning: select expert based on step and position.
            // routerScore[d, e] = sin((e + 1)(step + 1) 0.3) * mean_s(0.6 vis[(d S + s + 19 step + 5 e) % visDim]
            //                     + 0.4 q[(s + 3 step) % qLen] / vocab); the first expert with the highest
            // score wins. With no visual features every score is NaN and no expert wins.
            Tensor<T> bestOutput;
            if (samples == 0)
            {
                bestOutput = new Tensor<T>([dim]);
            }
            else
            {
                var visSamples = engine.TensorMultiplyScalar(
                    AffineModGather(visualFeatures, [dim, numExperts, samples], [samples, 5, 1], step * 19), visualWeight);
                var qSamples = engine.TensorMultiplyScalar(AffineModGather(questionTokens, [samples], [1], step * 3), questionScale);
                var sampleMean = engine.TensorDivideScalar(
                    engine.ReduceSum(
                        engine.TensorAdd(visSamples, engine.TensorBroadcastTo(qSamples.Reshape([1, 1, samples]), [dim, numExperts, samples])),
                        [2], false),
                    sampleCount);
                var stepBias = engine.TensorSin(engine.TensorMultiply(expertNumber, Pick(routerFrequency, step)));
                var routerScore = engine.TensorMultiply(
                    sampleMean, engine.TensorBroadcastTo(stepBias.Reshape([1, numExperts]), [dim, numExperts]));
                var bestExpert = RowFirstArgMaxMask(routerScore, routerFloor);

                // Expert computation: expertVal[d, e] = mean_v vis[(v + 9 e + 23 step) % visDim]
                //                     * (1 + 0.25 cos((e + 1)(d + 1) 0.003))
                var expertMean = engine.TensorDivideScalar(
                    engine.ReduceSum(AffineModGather(visualFeatures, [numExperts, patches], [9, 1], step * 23), [1], false),
                    patchTotal);
                var expertVal = engine.TensorMultiply(
                    positionFocus, engine.TensorBroadcastTo(expertMean.Reshape([1, numExperts]), [dim, numExperts]));
                bestOutput = MaskedRowSum(expertVal, bestExpert);
            }

            // Self-reflection: compare with previous step, reduce weight if inconsistent:
            // consistency = 1 - |b - prev| / (|b| + |prev| + 1e-8); reflectionFactor = 0.5 + 0.5 consistency.
            Tensor<T> reflectionFactor;
            if (step > 0)
            {
                var consistency = engine.ScalarMinusTensor(
                    NumOps.One,
                    engine.TensorDivide(
                        engine.TensorAbs(engine.TensorSubtract(bestOutput, prevStepState)),
                        engine.TensorAddScalar(
                            engine.TensorAdd(engine.TensorAbs(bestOutput), engine.TensorAbs(prevStepState)), epsilon)));
                reflectionFactor = engine.TensorAddScalar(engine.TensorMultiplyScalar(consistency, half), half);
            }
            else
            {
                reflectionFactor = Tensor<T>.CreateDefault([dim], NumOps.One);
            }

            // Accumulate reasoning with reflection-modulated update
            var scaledReflection = engine.TensorMultiply(reflectionFactor, Pick(stepWeights, step));
            thinkingState = engine.TensorAdd(
                engine.TensorMultiply(
                    thinkingState,
                    engine.ScalarMinusTensor(NumOps.One, engine.TensorMultiplyScalar(scaledReflection, keepRate))),
                engine.TensorMultiply(
                    engine.TensorAdd(bestOutput, engine.TensorMultiplyScalar(qEmb, questionWeight)), scaledReflection));
        }

        // Step 4: Generate final answer from thinking chain
        var chainInput = thinkingState;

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
