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
/// CLIPA (CLIP with Inverse scaling law and Accelerated training) model using progressive resolution.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CLIPA (Li et al., 2023) discovers an inverse scaling law: training at lower resolution first then
/// fine-tuning at full resolution reduces training cost 7-8x while maintaining performance.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "An Inverse Scaling Law for CLIP Training" (Li et al., 2023)</item></list></para>
/// <para><b>For Beginners:</b> CLIPA discovers that training CLIP at low resolution first,
/// then fine-tuning at full resolution, reduces training cost by 7-8x while maintaining
/// performance. This "inverse scaling law" makes it much cheaper to train strong vision-
/// language models by progressively increasing image resolution during training. Default
/// values follow the original paper settings.</para>
/// <para><b>Architecture layout:</b> Vision encoder (patch embedding + transformer + projection)
/// lives in <see cref="NeuralNetworkBase{T}.Layers"/>; text encoder lives in
/// <see cref="VisionLanguageModelBase{T}.TextEncoderLayers"/>. Default
/// <see cref="Predict"/> + <see cref="Train(Tensor{T},Tensor{T})"/> is vision-only;
/// <see cref="EncodeText"/> walks the text stack independently.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a CLIPA model for accelerated contrastive training
/// // using progressive resolution for 7-8x training cost reduction
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new CLIPA&lt;double&gt;(architecture, new CLIPAOptions());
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
    "An Inverse Scaling Law for CLIP Training",
    "https://arxiv.org/abs/2305.07017",
    Year = 2023,
    Authors = "Li et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 8e-6, Beta1 = 0.9, Beta2 = 0.95,
                WeightDecay = 0.2, WarmupSteps = 1600, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Li et al. 2023, config table: AdamW with momentum (0.9, 0.95) read as beta1 "
                        + "and beta2, a base learning rate of 8e-6 decaying by cosine to a minimum of 0, "
                        + "1600 warm-up steps and a weight decay of 0.2, at a batch size of 32768. The "
                        + "batch is deliberately not declared as a scaling reference: the paper reports "
                        + "a base learning rate and says it follows FLIP, whose convention multiplies "
                        + "such a rate by batch/256, but this paper never states that formula, so the "
                        + "rate is recorded exactly as written and left unscaled rather than being "
                        + "adjusted by a convention borrowed from a cited work. The model keeps its own "
                        + "optimizer and is verified against this record rather than built from it: 8e-6 "
                        + "is a paper-scale rate over billions of samples, and applying it here leaves "
                        + "the loss flat over the handful of steps a conformance run performs.")]
public partial class CLIPA<T> : VisionLanguageModelBase<T>, IContrastiveVisionLanguageModel<T>
{
    // NO SHAPE CONTRACT, for the same measured reason as BiomedCLIP.
    //
    // Probing gave [1,3,8,8] -> [1,64,1024] and [1,3,12,8] -> [1,96,1024], which Product(Height,Width)
    // fits. The sweep at extent 64 refuted it: contract [1,4096,1280] against a real [1,256,1024]. The
    // token axis is a patch grid whose size does not track H*W, and 1280 vs 1024 shows the width is
    // not EmbeddingDim.

    private readonly CLIPAOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    public CLIPA(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderModelPath,
        CLIPAOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new CLIPAOptions();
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

    public CLIPA(
        NeuralNetworkArchitecture<T> architecture,
        CLIPAOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new CLIPAOptions();
        Options = _options;
        SyncImageSizeWithArchitecture();
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                // The rate and the weight decay come from the options, else the paper; the betas only from the paper.
                PaperOptimizerFactory.DefaultOptionsFor(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { Beta2 = 0.95 })));
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.VisionEmbeddingDim;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    /// <summary>
    /// Aligns <c>_options.ImageSize</c> with <c>Architecture.InputHeight</c> when
    /// the architecture declares an explicit square spatial extent. The paper
    /// default (224) is preserved when the architecture leaves H/W unset (= 0);
    /// a CI-fast architecture at smaller resolution drives imageSize down so
    /// the patch grid matches the actual input.
    /// </summary>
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
        var current = p;
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return L2Normalize(current);
    }

    /// <inheritdoc />
    public Tensor<T> EncodeText(string text)
    {
        ThrowIfDisposed();
        var t = TokenizeText(text);
        if (IsOnnxMode && OnnxTextEncoder is not null)
            return L2Normalize(OnnxTextEncoder.Run(t));
        var current = t;
        foreach (var layer in TextEncoderLayers)
            current = layer.Forward(current);
        return L2Normalize(current);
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

        // ViT patch embedding + dual-stream split (vision in Layers, text in TextEncoderLayers).
        int patchSize = Math.Max(1, _options.ImageSize / 16);
        Layers.Add(
            new PatchEmbeddingLayer<T>(
                patchSize: patchSize,
                embeddingDim: _options.VisionEmbeddingDim,
                expectedInputChannels: 3
            )
        );

        int blockSize = _options.DropoutRate > 0 ? 6 : 5;
        int visionLayerCount = 2 + _options.NumVisionLayers * blockSize;
        SplitDualStreamLayers(
            LayerHelper<T>.CreateDefaultOpenCLIPLayers(
                visionEmbeddingDim: _options.VisionEmbeddingDim,
                textEmbeddingDim: _options.TextEmbeddingDim,
                projectionDim: _options.ProjectionDim,
                numVisionLayers: _options.NumVisionLayers,
                numTextLayers: _options.NumTextLayers,
                numVisionHeads: _options.NumVisionHeads,
                numTextHeads: _options.NumTextHeads,
                dropoutRate: _options.DropoutRate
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
        var current = PreprocessImage(input);
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return current;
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
            Name = _useNativeMode ? "CLIPA-Native" : "CLIPA-ONNX",
            Description = "CLIPA: An Inverse Scaling Law for CLIP Training (Li et al., 2023)",
            FeatureCount = _options.ProjectionDim,
            Complexity = _options.NumVisionLayers + _options.NumTextLayers,
        };
        m.AdditionalInfo["Architecture"] = "CLIPA";
        m.AdditionalInfo["InitialImageSize"] = _options.InitialImageSize.ToString();
        m.AdditionalInfo["ReducedResolutionFraction"] =
            _options.ReducedResolutionFraction.ToString();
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
            throw new ObjectDisposedException(GetType().FullName ?? nameof(CLIPA<T>));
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
