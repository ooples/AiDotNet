using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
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
/// DeCLIP (Data-efficient CLIP) model using self-supervised and nearest-neighbor supervision for data efficiency.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DeCLIP (Li et al., ICLR 2022) achieves CLIP-level performance with less data by combining contrastive
/// learning with image self-supervision (SimSiam), text MLM, and nearest-neighbor supervision.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Supervision Exists Everywhere: A Data-Efficient Contrastive Language-Image Pre-training Paradigm" (Li et al., ICLR 2022)</item></list></para>
/// <para><b>For Beginners:</b> DeCLIP achieves CLIP-level performance with much less training
/// data by extracting extra supervision from the data itself. It combines contrastive image-text
/// matching with image self-supervision (SimSiam), text masked language modeling, and nearest-
/// neighbor supervision — squeezing more learning from each image-text pair. Default values
/// follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
/// var trainModel = new DeCLIP&lt;double&gt;(architecture, new DeCLIPOptions());
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Supervision Exists Everywhere: A Data-Efficient Contrastive Language-Image Pre-training Paradigm",
    "https://arxiv.org/abs/2110.05208",
    Year = 2022,
    Authors = "Li et al."
)]
// The native model is a ViT image encoder (PatchEmbedding + transformer blocks), so it takes the paper's ViT-B/32
// recipe, not the ResNet-50 one (FP16 SGD, 0.01 -> 0.2 over one epoch, cosine, weight decay 1e-4).
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, WeightDecay = 0.05, ReferenceBatchSize = 10240,
                WarmupFraction = 0.03125, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Li et al. 2021, Appendix (implementation details): V-B32 trains with a hybrid FP16 "
                        + "AdamW-SGD optimizer at a batch size of 10,240; the ViT image encoder uses AdamW with "
                        + "the learning rate warming up from 1e-4 to 1e-3 in one of 32 epochs, weight decay "
                        + "0.05, then cosine decay. The warmup is declared as the fraction 1/32 because the "
                        + "paper gives it in epochs rather than steps.")]
[PaperOptimizer(OptimizerKind.Sgd, LearningRate = 0.02, WeightDecay = 1e-4, ReferenceBatchSize = 10240,
                Component = "text encoder", WarmupFraction = 0.03125, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Li et al. 2021, Appendix (implementation details): the V-B32 text encoder uses SGD "
                        + "with the learning rate warming up from 1e-3 to 0.02 in one epoch, weight decay 1e-4.")]
public partial class DeCLIP<T> : VisionLanguageModelBase<T>, IContrastiveVisionLanguageModel<T>
{
    private readonly DeCLIPOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    public DeCLIP(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderModelPath,
        DeCLIPOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new DeCLIPOptions();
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

    public DeCLIP(
        NeuralNetworkArchitecture<T> architecture,
        DeCLIPOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new DeCLIPOptions();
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
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _optimizer ?? base.GetOrCreateBaseOptimizer();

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

        // Respect the configured ViT patch size. Deriving it from ImageSize forced every
        // configuration to produce a 16x16 token grid and made small/custom inputs much
        // more expensive than requested (for example, ImageSize=16 became PatchSize=1).
        int patchSize = Math.Max(1, _options.PatchSize);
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
            Name = _useNativeMode ? "DeCLIP-Native" : "DeCLIP-ONNX",
            Description =
                "DeCLIP: Data-Efficient Contrastive Language-Image Pre-training (Li et al., ICLR 2022)",
            FeatureCount = _options.ProjectionDim,
            Complexity = _options.NumVisionLayers + _options.NumTextLayers,
        };
        m.AdditionalInfo["Architecture"] = "DeCLIP";
        m.AdditionalInfo["ImageSelfSupervisedWeight"] =
            _options.ImageSelfSupervisedWeight.ToString();
        m.AdditionalInfo["TextMLMWeight"] = _options.TextMLMWeight.ToString();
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
            throw new ObjectDisposedException(GetType().FullName ?? nameof(DeCLIP<T>));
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
