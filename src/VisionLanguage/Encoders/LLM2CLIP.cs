using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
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

namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// LLM2CLIP model enhancing CLIP's text encoder with LLM embeddings for richer semantic understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLM2CLIP (Huang et al., 2024) replaces CLIP's text encoder with a fine-tuned LLM (e.g., LLaMA, Mistral),
/// providing much stronger text understanding for complex captions and long-form descriptions.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "LLM2CLIP: Powerful Language Model Unlock Richer Visual Representation" (Huang et al., 2024)</item></list></para>
/// <para><b>For Beginners:</b> LLM2CLIP supercharges CLIP by replacing its simple text encoder
/// with a powerful large language model (like LLaMA or Mistral). This gives the model much
/// richer text understanding — it can handle complex descriptions, long captions, and nuanced
/// queries that the original CLIP text encoder would struggle with. Default values follow
/// the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
/// var trainModel = new LLM2CLIP&lt;double&gt;(architecture, new LLM2CLIPOptions());
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "LLM2CLIP: Powerful Language Model Unlock Richer Visual Representation",
    "https://arxiv.org/abs/2411.04997",
    Year = 2024,
    Authors = "Huang et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, WeightDecay = 0.05, ReferenceBatchSize = 4096, Epochs = 4,
                MaxGradientNorm = 5.0, Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.PreTraining,
                Source = "Huang et al. 2024, appendix, settings for stage 2: AdamW at 1e-5 with a cosine "
                        + "schedule, batches of 4,096 and 4 epochs. The paper's \"cosine decay rate of 0.05\" is "
                        + "read as the weight decay, which is 0.05 in the released llm2clip/run.sh; the gradient "
                        + "clip of 5 comes from the same script.")]
[PaperOptimizer(OptimizerKind.AdamW, Component = "text encoder", LearningRate = 2e-4, ReferenceBatchSize = 2048, Epochs = 1,
                WarmupSteps = 300, Schedule = LearningRateSchedulerType.LinearWarmup,
                Phase = TrainingPhase.FineTuning,
                Source = "Huang et al. 2024, appendix, settings for stage 1: contrastive fine-tuning of the "
                        + "language model with AdamW at 2e-4, 300 warmup steps, batches of 2,048 and 1 epoch. The "
                        + "paper states no decay after the warmup.")]
public partial class LLM2CLIP<T> : VisionLanguageModelBase<T>, IContrastiveVisionLanguageModel<T>
{
    private readonly LLM2CLIPOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    public LLM2CLIP(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderModelPath,
        LLM2CLIPOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new LLM2CLIPOptions();
        Options = _options;
        SyncImageSizeWithArchitecture();
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.VisionEmbeddingDim;
        if (string.IsNullOrWhiteSpace(imageEncoderModelPath))
            throw new ArgumentException(
                "Image encoder model path cannot be null or empty.",
                nameof(imageEncoderModelPath)
            );
        if (!File.Exists(imageEncoderModelPath))
            throw new FileNotFoundException(
                $"ONNX model not found: {imageEncoderModelPath}",
                imageEncoderModelPath
            );
        _options.ImageEncoderModelPath = imageEncoderModelPath;
        OnnxImageEncoder = new OnnxModel<T>(imageEncoderModelPath, _options.OnnxOptions);
        if (_options.TextEncoderModelPath is { } tp && !string.IsNullOrEmpty(tp))
        {
            if (!File.Exists(tp))
                throw new FileNotFoundException($"Text ONNX not found: {tp}", tp);
            OnnxTextEncoder = new OnnxModel<T>(tp, _options.OnnxOptions);
        }
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public LLM2CLIP(
        NeuralNetworkArchitecture<T> architecture,
        LLM2CLIPOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new LLM2CLIPOptions();
        Options = _options;
        SyncImageSizeWithArchitecture();
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.VisionEmbeddingDim;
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
    public int EmbeddingDimension => _options.VisionEmbeddingDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxSequenceLength => _options.MaxSequenceLength;
    /// <inheritdoc />
    public int TextEmbeddingDimension => _options.TextEmbeddingDim;
    /// <inheritdoc />
    public int ProjectionDimension => _options.ProjectionDim;
    /// <inheritdoc />
    public T Temperature => NumOps.FromDouble(_options.Temperature);

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxImageEncoder is not null)
            return L2Normalize(OnnxImageEncoder.Run(p));
        var c = p;
        foreach (var l in Layers)
            c = l.Forward(c);
        return L2Normalize(c);
    }

    /// <inheritdoc />
    public Tensor<T> EncodeText(string text)
    {
        ThrowIfDisposed();
        var t = TokenizeText(text);
        if (IsOnnxMode && OnnxTextEncoder is not null)
            return L2Normalize(OnnxTextEncoder.Run(t));
        var c = t;
        foreach (var l in TextEncoderLayers)
            c = l.Forward(c);
        return L2Normalize(c);
    }

    /// <inheritdoc />
    public Tensor<T>[] EncodeTexts(string[] texts)
    {
        var e = new Tensor<T>[texts.Length];
        for (int i = 0; i < texts.Length; i++)
            e[i] = EncodeText(texts[i]);
        return e;
    }

    /// <inheritdoc />
    public T ComputeSimilarity(Tensor<T> image, string text) =>
        CosineSimilarity(EncodeImage(image), EncodeText(text));

    /// <inheritdoc />
    public Dictionary<string, T> ZeroShotClassify(Tensor<T> image, string[] labels)
    {
        var ie = EncodeImage(image);
        var te = EncodeTexts(labels);
        var logits = Engine.TensorDivideScalar(EmbeddingScores<T>.CosineToEach(Engine, ie, te), NumOps.FromDouble(_options.Temperature));
        T[] probs = Softmax(logits).ToArray();
        var r = new Dictionary<string, T>();
        for (int i = 0; i < labels.Length; i++)
            r[labels[i]] = probs[i];
        return r;
    }

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            return;
        }

        int patchSize = Math.Max(1, _options.ImageSize / 16);
        Layers.Add(
            new PatchEmbeddingLayer<T>(
                patchSize,
                _options.VisionEmbeddingDim,
                expectedInputChannels: 3
            )
        );

        int blockSize = _options.DropoutRate > 0 ? 6 : 5;
        int visionLayerCount = 2 + _options.NumVisionLayers * blockSize;
        SplitDualStreamLayers(
            LayerHelper<T>.CreateDefaultOpenCLIPLayers(
                _options.VisionEmbeddingDim,
                _options.TextEmbeddingDim,
                _options.ProjectionDim,
                _options.NumVisionLayers,
                _options.NumTextLayers,
                _options.NumVisionHeads,
                _options.NumTextHeads,
                _options.DropoutRate
            ),
            visionLayerCount
        );
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxImageEncoder is not null)
            return OnnxImageEncoder.Run(input);
        SetTrainingMode(false);
        var c = PreprocessImage(input);
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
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
            Name = _useNativeMode ? "LLM2CLIP-Native" : "LLM2CLIP-ONNX",
            Description =
                "LLM2CLIP: Powerful Language Model Unlock Richer Visual Representation (Huang et al., 2024)",
            FeatureCount = _options.ProjectionDim,
            Complexity = _options.NumVisionLayers + _options.NumTextLayers,
        };
        m.AdditionalInfo["Architecture"] = "LLM2CLIP";
        m.AdditionalInfo["LLMBackbone"] = _options.LLMBackbone;
        m.AdditionalInfo["UseLoRA"] = _options.UseLoRA.ToString();
        return m;
    }





    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var enc = _tokenizer.Encode(text);
        int sl = Math.Min(enc.TokenIds.Count, _options.MaxSequenceLength);
        var tk = TokenIdsToTensor(enc.TokenIds, sl);
        return tk;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(LLM2CLIP<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing)
        {
            OnnxImageEncoder?.Dispose();
            OnnxTextEncoder?.Dispose();
        }
        base.Dispose(disposing);
    }
}
