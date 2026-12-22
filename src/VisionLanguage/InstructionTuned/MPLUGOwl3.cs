using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>
/// mPLUG-Owl3: enhanced with hyper-attention for long visual sequences.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// mPLUG-Owl3 (Alibaba, 2024) introduces hyper-attention for efficiently processing long
/// visual sequences. It uses Qwen2 as the language backbone with an enhanced visual abstractor
/// that can handle extended visual token sequences without quadratic attention cost.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "mPLUG-Owl3: Towards Long Image-Sequence Understanding in Multi-Modal Large Language Models" (2024)</item></list></para>
/// <para><b>For Beginners:</b> mPLUG-Owl3 tackles one of the biggest challenges in vision-language
/// models: efficiently processing long sequences of images or video frames. Standard attention
/// has quadratic cost — processing twice as many visual tokens takes four times the compute.
/// mPLUG-Owl3 introduces "hyper-attention" that handles long visual sequences much more
/// efficiently, making it practical to process many images or long videos. It uses Qwen2 as
/// the language backbone and an enhanced visual abstractor that can handle extended sequences
/// without the usual performance bottleneck. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
/// var trainModel = new MPLUGOwl3&lt;double&gt;(architecture, new MPLUGOwl3Options());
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
    "mPLUG-Owl3: Towards Long Image-Sequence Understanding in Multi-Modal Large Language Models",
    "https://arxiv.org/abs/2408.04840",
    Year = 2024,
    Authors = "Ye et al."
)]
[PaperOptimizer(OptimizerKind.Unspecified, Component = "projector", LearningRate = 1e-3, MinLearningRate = 1e-5, WarmupFraction = 0.03,
                ReferenceBatchSize = 2048, TrainingSteps = 20000, Phase = TrainingPhase.PreTraining,
                Source = "Ye et al. 2024, Table 2, stage 1: the visual projections and gates alone, from 1e-3 "
                        + "down to 1e-5 over 20,000 steps at a batch of 2,048 with 3% warmup.")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 2e-5, MinLearningRate = 1e-7, WarmupFraction = 0.03, ReferenceBatchSize = 1024,
                TrainingSteps = 3000, Phase = TrainingPhase.PreTraining,
                Source = "Ye et al. 2024, Table 2, stage 2: the projection and full language model, from 2e-5 "
                        + "down to 1e-7 over 3,000 steps at a batch of 1,024 with 3% warmup. The paper names no "
                        + "optimizer, weight decay or shape of the schedule.")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 2e-5, MinLearningRate = 1e-7, WarmupFraction = 0.03, ReferenceBatchSize = 1024,
                TrainingSteps = 11000, Phase = TrainingPhase.FineTuning,
                Source = "Ye et al. 2024, Table 2, stage 3: as stage 2, over 11,000 steps.")]
public partial class MPLUGOwl3<T> : VisionLanguageModelBase<T>, IInstructionTunedVLM<T>
{
    private readonly MPLUGOwl3Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    private readonly List<ILayer<T>> _abstractorLayers = new List<ILayer<T>>();
    private readonly List<ILayer<T>> _decoderLayers = new List<ILayer<T>>();

    public MPLUGOwl3(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        MPLUGOwl3Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new MPLUGOwl3Options();
        Options = _options;
        _options.ValidateVisualSizing();
        SyncImageSizeWithArchitecture();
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

    public MPLUGOwl3(
        NeuralNetworkArchitecture<T> architecture,
        MPLUGOwl3Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new MPLUGOwl3Options();
        Options = _options;
        _options.ValidateVisualSizing();
        SyncImageSizeWithArchitecture();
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

    private void SyncImageSizeWithArchitecture()
    {
        int h = Architecture.InputHeight;
        int w = Architecture.InputWidth;
        if (h > 0 && w > 0 && h == w)
            _options.ImageSize = h;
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
        foreach (var l in Layers)
            c = l.Forward(c);
        return L2Normalize(c);
    }

    /// <summary>
    /// Generates text using mPLUG-Owl3's hyper-attention architecture.
    /// mPLUG-Owl3 (2024) extends mPLUG-Owl2 with:
    /// (1) Hyper-attention for efficient long visual sequence processing,
    /// (2) Qwen2 backbone (replaces LLaMA-2) for stronger language modeling,
    /// (3) Extended visual sequence handling for video / multi-image tasks,
    /// (4) Sub-quadratic attention cost for long visual contexts.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        var visionOut = p;
        foreach (var l in Layers)
            visionOut = l.Forward(visionOut);

        var abstractorOut = visionOut;
        foreach (var l in _abstractorLayers)
            abstractorOut = l.Forward(abstractorOut);

        Tensor<T>? promptTokens = null;
        if (prompt is not null)
            promptTokens = TokenizeText(prompt);

        var decoderInput = abstractorOut;
        if (promptTokens is not null)
            decoderInput = FusePromptTokens(abstractorOut, promptTokens);

        var output = decoderInput;
        foreach (var l in _decoderLayers)
            output = l.Forward(output);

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
        if (Architecture is TripleStreamArchitecture<T> triple)
        {
            Layers.AddRange(triple.VisionLayers);
            _abstractorLayers.AddRange(triple.AuxiliaryLayers);
            _decoderLayers.AddRange(triple.TextOrDecoderLayers);
            RegisterAuxiliaryEncoderStream(_abstractorLayers);
            RegisterAuxiliaryEncoderStream(_decoderLayers);
            return;
        }

        int blockSize = _options.DropoutRate > 0 ? 6 : 5;
        int aBlockSize = _options.DropoutRate > 0 ? 8 : 7;
        int visionLayerEnd = 1 + _options.NumVisionLayers * blockSize;
        int aProj = _options.VisionDim != _options.AbstractorDim ? 1 : 0;
        // The decoder-width projection that opens the helper's decoder belongs with the resampled visual tokens:
        // the prompt joins them at the decoder's width.
        int abstractorLayerEnd = visionLayerEnd + aProj + _options.NumAbstractorLayers * aBlockSize
            + (_options.AbstractorDim != _options.DecoderDim ? 1 : 0);

        var allLayers = LayerHelper<T>.CreateDefaultPerceiverResamplerLayers(
            _options.VisionDim,
            _options.AbstractorDim,
            _options.DecoderDim,
            _options.NumVisionLayers,
            _options.NumAbstractorLayers,
            _options.NumDecoderLayers,
            _options.MaxVisualTokens,
            _options.NumHeads,
            _options.NumAbstractorHeads,
            _options.DropoutRate
        );

        int idx = 0;
        foreach (var layer in allLayers)
        {
            if (idx < visionLayerEnd)
                Layers.Add(layer);
            else if (idx < abstractorLayerEnd)
                _abstractorLayers.Add(layer);
            else
                _decoderLayers.Add(layer);
            idx++;
        }

        RegisterAuxiliaryEncoderStream(_abstractorLayers);
        RegisterAuxiliaryEncoderStream(_decoderLayers);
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
        SetTrainingMode(false);
        // The native stack opens with attention over VisionDim, so it reads post-patch-embedding
        // tokens [batch, tokens, VisionDim]; pixel normalization applies to images, not to them.
        var c = input;
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    // This forwarded to a helper the base now calls from its own
    // GetExtraTrainableLayers, so the override restated it. Removed under AIDN082.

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
            Name = _useNativeMode ? "mPLUG-Owl3-Native" : "mPLUG-Owl3-ONNX",
            Description =
                "mPLUG-Owl3: Towards Long Image-Sequence Understanding in Multi-Modal Large Language Models (2024)",
            FeatureCount = _options.DecoderDim,
            Complexity =
                _options.NumVisionLayers + _options.NumAbstractorLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "mPLUG-Owl3";
        m.AdditionalInfo["InstructionType"] = _options.InstructionArchitectureType.ToString();
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(MPLUGOwl3<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
