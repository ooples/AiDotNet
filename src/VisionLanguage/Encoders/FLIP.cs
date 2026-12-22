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
/// FLIP (Fast Language-Image Pre-training) model that accelerates CLIP training via
/// random masking of image patches.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FLIP (Li et al., 2022) randomly masks 50-75% of image patches during training, reducing
/// computation while maintaining strong zero-shot performance. At inference, all patches are used.
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "Scaling Language-Image Pre-training via Masking" (Li et al., 2022)</item>
/// </list>
/// </para>
/// <para><b>For Beginners:</b> FLIP speeds up CLIP training by randomly hiding 50-75% of
/// image patches during training, dramatically reducing computation. At inference time, all
/// patches are used for full accuracy. This simple trick allows training larger models or
/// using more data within the same compute budget. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FLIP model for accelerated contrastive training
/// // using random image patch masking for 2-4x training speedup
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new FLIP&lt;double&gt;(architecture, new FLIPOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// double similarity = model.ComputeSimilarity(image, "a photo of a dog");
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
    "Scaling Language-Image Pre-training via Masking",
    "https://arxiv.org/abs/2212.00794",
    Year = 2022,
    Authors = "Li et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 4e-6, WeightDecay = 0.2, Beta1 = 0.9, Beta2 = 0.95, ReferenceBatchSize = 256,
                Epochs = 32, WarmupSteps = 781, ExcludeBiasAndNormFromWeightDecay = true, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Phase = TrainingPhase.PreTraining,
                Source = "Li et al. 2023, Appendix A.1, Table 10: AdamW with betas 0.9 and 0.95, weight decay "
                        + "0.2, cosine decay and a base rate of 4e-6 per 256 samples. The warmup of 51.2M samples "
                        + "is 781 steps at the released configuration's batch of 65,536, which also gives the 32 "
                        + "epochs, the final rate of 0 and the parameters without weight decay "
                        + "(facebookresearch/flip, configs/default.py).")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, WeightDecay = 0.05, Beta1 = 0.9, Beta2 = 0.999, ReferenceBatchSize = 256,
                Epochs = 50, WarmupFraction = 0.1, MinLearningRate = 0, LayerwiseLearningRateDecay = 0.75,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Phase = TrainingPhase.FineTuning,
                Source = "Li et al. 2023, Table 12: ImageNet fine-tuning of the L and H models with AdamW, a base "
                        + "rate of 5e-5 per 256 samples, weight decay 0.05, layer-wise rate decay 0.75 and "
                        + "5 of 50 epochs of warmup.")]
public partial class FLIP<T> : VisionLanguageModelBase<T>, IContrastiveVisionLanguageModel<T>
{
    private readonly FLIPOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    public FLIP(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderModelPath,
        FLIPOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new FLIPOptions();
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
                throw new FileNotFoundException($"Text encoder ONNX model not found: {tp}", tp);
            OnnxTextEncoder = new OnnxModel<T>(tp, _options.OnnxOptions);
        }
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public FLIP(
        NeuralNetworkArchitecture<T> architecture,
        FLIPOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new FLIPOptions();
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
        return L2Normalize(ForwardVisionEncoder(p));
    }

    /// <inheritdoc />
    public Tensor<T> EncodeText(string text)
    {
        ThrowIfDisposed();
        var t = TokenizeText(text);
        if (IsOnnxMode && OnnxTextEncoder is not null)
            return L2Normalize(OnnxTextEncoder.Run(t));
        return L2Normalize(ForwardTextEncoder(t));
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
        var imageEmb = EncodeImage(image);
        var textEmbs = EncodeTexts(labels);
        var logits = Engine.TensorDivideScalar(EmbeddingScores<T>.CosineToEach(Engine, imageEmb, textEmbs), NumOps.FromDouble(_options.Temperature));
        T[] probs = Softmax(logits).ToArray();
        var result = new Dictionary<string, T>();
        for (int i = 0; i < labels.Length; i++)
            result[labels[i]] = probs[i];
        return result;
    }

    /// <inheritdoc />
    /// <remarks>The image encoder: its patch embedding and first normalization, then each block. Its projection and the text
    /// encoder train at the full rate.</remarks>
    protected override IReadOnlyList<IReadOnlyList<Tensor<T>>> GetLearningRateDepthGroups()
        => _useNativeMode && Layers.Count == 3 + _options.NumVisionLayers * (_options.DropoutRate > 0 ? 6 : 5)
            ? LearningRateDepthGroupsBySize(_options.DropoutRate > 0 ? 6 : 5, embeddingLayers: 2)
            : Array.Empty<IReadOnlyList<Tensor<T>>>();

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

    // This forwarded to a helper the base now calls from its own
    // GetExtraTrainableLayers, so the override restated it. Removed under AIDN082.

    private void SyncImageSizeWithArchitecture()
    {
        int h = Architecture.InputHeight;
        int w = Architecture.InputWidth;
        if (h > 0 && w > 0 && h == w)
            _options.ImageSize = h;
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
        var meta = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "FLIP-Native" : "FLIP-ONNX",
            Description = "FLIP: Fast Language-Image Pre-training via Masking (Li et al., 2022)",
            FeatureCount = _options.ProjectionDim,
            Complexity = _options.NumVisionLayers + _options.NumTextLayers,
        };
        meta.AdditionalInfo["Architecture"] = "FLIP";
        meta.AdditionalInfo["MaskingRatio"] = _options.MaskingRatio.ToString();
        meta.AdditionalInfo["ProjectionDim"] = _options.ProjectionDim.ToString();
        return meta;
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

    private Tensor<T> ForwardVisionEncoder(Tensor<T> input)
    {
        var c = input;
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    private Tensor<T> ForwardTextEncoder(Tensor<T> tokens)
    {
        var c = tokens;
        foreach (var l in TextEncoderLayers)
            c = l.Forward(c);
        return c;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(FLIP<T>));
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
