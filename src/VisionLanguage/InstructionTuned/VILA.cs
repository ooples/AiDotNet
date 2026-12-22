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
/// VILA: VLM pre-trained with interleaved image-text data for enhanced in-context learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// VILA (NVIDIA, 2024) investigates pre-training strategies for vision-language models and
/// demonstrates that pre-training with interleaved image-text data (where images and text
/// alternate naturally, like web pages) significantly improves in-context learning capabilities.
/// The model shows that unfreezing the language model during pre-training and using interleaved
/// data together produce strong few-shot learning performance, where the model can learn new
/// tasks from just a few examples shown in the prompt.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "VILA: On Pre-training for Visual Language Models" (NVIDIA, 2024)</item></list></para>
/// <para><b>For Beginners:</b> VILA from NVIDIA explores what makes pre-training work best
/// for vision-language models. Its key finding is that training with interleaved image-text
/// data — where images and text alternate naturally like on a web page — gives the model
/// much better in-context learning abilities. This means you can show VILA a few examples
/// of a new task in the prompt (like "here are 3 examples of product descriptions from
/// product photos") and it will learn to do that task without any fine-tuning. It also
/// found that keeping the language model unfrozen during pre-training is essential for
/// this capability. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VILA model for in-context visual learning
/// // pre-trained with interleaved image-text data
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new VILA&lt;double&gt;(architecture, new VILAOptions());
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
    "VILA: On Pre-training for Visual Language Models",
    "https://arxiv.org/abs/2312.07533",
    Year = 2024,
    Authors = "Lin et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, Component = "projector", LearningRate = 1e-3, WeightDecay = 0, ReferenceBatchSize = 256,
                Epochs = 1, WarmupFraction = 0.03, Provenance = RecipeProvenance.ReleasedCode,
                MinLearningRate = 0, Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.PreTraining,
                Source = "The paper states no optimizer settings. The authors' VILA v1.0 release, 1_mm_align.sh, "
                        + "aligns the projector at 1e-3 with batches of 256. Its README lists 2e-5 for this step; "
                        + "the script's value is kept.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, WeightDecay = 0, ReferenceBatchSize = 1024, Epochs = 1,
                WarmupFraction = 0.03, Provenance = RecipeProvenance.ReleasedCode, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Phase = TrainingPhase.PreTraining,
                Source = "The paper states no optimizer settings. The authors' VILA v1.0 release, step 2 of the "
                        + "README and 2_pretrain_mmc4_coyo.sh, trains the language model and projector at 5e-5 "
                        + "with batches of 1,024 for one epoch.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, WeightDecay = 0, ReferenceBatchSize = 128, Epochs = 1,
                WarmupFraction = 0.03, Provenance = RecipeProvenance.ReleasedCode, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Phase = TrainingPhase.FineTuning,
                Source = "The paper states no optimizer settings. The authors' VILA v1.0 release, step 3 of the "
                        + "README and 3_sft.sh, fine-tunes at 2e-5 with batches of 128 for one epoch.")]
public partial class VILA<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly VILAOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public VILA(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        VILAOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new VILAOptions();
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

    public VILA(
        NeuralNetworkArchitecture<T> architecture,
        VILAOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new VILAOptions();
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
    /// Generates text using VILA's interleaved pre-training with visual instruction tuning.
    /// VILA (NVIDIA, 2024) uses:
    /// (1) Joint pre-training on interleaved image-text data: the vision encoder and LLM
    ///     are jointly trained on web-scale interleaved data for robust alignment,
    /// (2) Augmented SFT: supervised fine-tuning with both pure text and vision-language
    ///     data to prevent catastrophic forgetting of text capabilities,
    /// (3) Dynamic resolution with SigLIP encoder and 2-layer MLP projector,
    /// (4) LLaMA-3 decoder backbone.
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
            Name = _useNativeMode ? "VILA-Native" : "VILA-ONNX",
            Description =
                "VILA: VLM pre-trained with interleaved image-text data for enhanced in-context learning.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "VILA";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["InterleavedData"] = _options.EnableInterleavedData.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(VILA<T>));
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
