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
/// SigLIP (Sigmoid Loss for Language-Image Pre-training) model for zero-shot classification
/// and cross-modal retrieval with improved batch scaling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SigLIP (Zhai et al., ICCV 2023) replaces CLIP's softmax-based InfoNCE loss with a sigmoid loss
/// that operates on individual image-text pairs independently. This removes the need for global
/// batch normalization, enabling efficient training with very large batch sizes (up to 1M pairs).
/// The model achieves 84.5% zero-shot on ImageNet with ViT-L/16@384.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// <list type="number">
/// <item><b>Vision encoder</b>: ViT with patch sizes 16 or 14, supporting multiple image resolutions</item>
/// <item><b>Text encoder</b>: Transformer with causal attention, shared vocabulary</item>
/// <item><b>Sigmoid contrastive loss</b>: Per-pair binary classification: positive = 1, negative = -1</item>
/// <item><b>Learnable temperature + bias</b>: sigmoid(z * (sim/t + b)) where t and b are learned</item>
/// </list>
/// </para>
/// <para>
/// <b>Key Innovation:</b> The sigmoid loss removes the softmax normalization across the full batch,
/// which means each image-text pair is treated independently. This allows efficient distributed training
/// without needing to gather all embeddings globally, and empirically gives better performance at scale.
/// </para>
/// <para>
/// <b>For Beginners:</b> SigLIP is an improved version of CLIP. The main difference is in how it
/// learns: instead of comparing every image with every text in a batch simultaneously (which requires
/// lots of memory), SigLIP looks at each image-text pair one at a time and asks "do these match?".
/// This simple change makes training faster and results better.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 768, outputSize: 768);
/// var siglip = new SigLIP&lt;float&gt;(arch, "siglip_vit_b16.onnx");
/// var probs = siglip.ZeroShotClassify(imageTensor, new[] { "a dog", "a cat", "a bird" });
/// </code>
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "Sigmoid Loss for Language Image Pre-Training" (Zhai et al., ICCV 2023)</item>
/// <item>Paper: "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding" (2025)</item>
/// <item>Repository: https://github.com/google-research/big_vision (SigLIP components)</item>
/// </list>
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a SigLIP model for sigmoid-based contrastive learning
/// // with improved batch scaling and per-pair binary classification
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new SigLIP&lt;double&gt;(architecture, new SigLIPOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// double similarity = model.ComputeSimilarity(image, "a photo of a dog");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Sigmoid Loss for Language Image Pre-Training",
    "https://arxiv.org/abs/2303.15343",
    Year = 2023,
    Authors = "Zhai et al."
)]
[PaperOptimizer(OptimizerKind.Adafactor, LearningRate = 1e-3, WeightDecay = 1e-4, Beta1 = 0.9, Beta2 = 0.95,
                Source = "Zhai et al. 2023, Sec. 4 and appendices A and C: the ScalingViT-Adafactor optimizer by default for all "
                        + "experiments, with beta1 = 0.9 and beta2 = 0.95, and for both SigLIP and SigLiT only the default "
                        + "0.001 learning rate and 0.0001 weight decay. The Lion recipe of Sec. 4.4 (1e-4, decay 1e-7) "
                        + "trains only a SigLiT text tower on four chips in a day, not this two-tower model.")]
public partial class SigLIP<T> : VisionLanguageModelBase<T>, IContrastiveVisionLanguageModel<T>
{
    #region Fields

    private readonly SigLIPOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>
    /// The paper's loss when SigLIP classifies: each image is scored against every class independently with a sigmoid
    /// (binary cross-entropy on the raw pair logits), the pairwise sigmoid loss of Zhai et al. 2023, Sec. 3.2. Null for
    /// other tasks, which keep the base default.
    /// </summary>
    private static ILossFunction<T>? PairwiseSigmoidLossFor(NeuralNetworkArchitecture<T> architecture)
        => architecture is not null && NeuralNetworkHelper<T>.IsClassificationTask(architecture.TaskType)
            ? new AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T>()
            : null;

    /// <summary>
    /// Creates a SigLIP model in ONNX inference mode from a pre-trained model file.
    /// </summary>
    public SigLIP(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderModelPath,
        SigLIPOptions? options = null
    )
        : base(architecture, PairwiseSigmoidLossFor(architecture))
    {
        _options = options ?? new SigLIPOptions();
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

    /// <summary>
    /// Creates a SigLIP model in native training mode.
    /// </summary>
    public SigLIP(
        NeuralNetworkArchitecture<T> architecture,
        SigLIPOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture, PairwiseSigmoidLossFor(architecture))
    {
        _options = options ?? new SigLIPOptions();
        Options = _options;
        SyncImageSizeWithArchitecture();
        _useNativeMode = true;
        // The rate and the weight decay come from the options, else the paper; the moments only from the paper. A stated
        // rate replaces Adafactor's relative step size, and without it the parameter scaling stays off, as in ScalingViT.
        _optimizer = PaperOptimizerFactory.VerifyHandBuilt(this,
            optimizer ?? new AdafactorOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdafactorOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = PaperOptimizerFactory.LearningRateFor(this, _options, OptimizerKind.Adafactor),
                    WeightDecay = PaperOptimizerFactory.ConfiguredWeightDecay(_options) ?? 1e-4,
                    UseRelativeStepSize = false,
                    Beta1 = 0.9,
                    Beta2 = 0.95,
                }));
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.VisionEmbeddingDim;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    #endregion

    #region IContrastiveVisionLanguageModel

    /// <inheritdoc />
    public int EmbeddingDimension => _options.VisionEmbeddingDim;

    /// <inheritdoc />
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;

    /// <inheritdoc />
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
        var preprocessed = PreprocessImage(image);

        if (IsOnnxMode && OnnxImageEncoder is not null)
            return L2Normalize(OnnxImageEncoder.Run(preprocessed));

        var output = ForwardVisionEncoder(preprocessed);
        return L2Normalize(output);
    }

    /// <inheritdoc />
    public Tensor<T> EncodeText(string text)
    {
        ThrowIfDisposed();
        var tokenized = TokenizeText(text);

        if (IsOnnxMode && OnnxTextEncoder is not null)
            return L2Normalize(OnnxTextEncoder.Run(tokenized));

        var output = ForwardTextEncoder(tokenized);
        return L2Normalize(output);
    }

    /// <inheritdoc />
    public Tensor<T>[] EncodeTexts(string[] texts)
    {
        var embeddings = new Tensor<T>[texts.Length];
        for (int i = 0; i < texts.Length; i++)
            embeddings[i] = EncodeText(texts[i]);
        return embeddings;
    }

    /// <inheritdoc />
    public T ComputeSimilarity(Tensor<T> image, string text)
    {
        var imageEmb = EncodeImage(image);
        var textEmb = EncodeText(text);
        return CosineSimilarity(imageEmb, textEmb);
    }

    /// <inheritdoc />
    public Dictionary<string, T> ZeroShotClassify(Tensor<T> image, string[] labels)
    {
        var imageEmb = EncodeImage(image);
        var textEmbs = EncodeTexts(labels);

        // SigLIP scores every image-text pair on its own: sigmoid(sim / t + b) is the probability that the
        // pair matches (Zhai et al., 2023), so the scores are not renormalized across the labels.
        T[] probs = EmbeddingScores<T>.SigmoidPairScores(Engine, imageEmb, textEmbs,
            NumOps.FromDouble(_options.Temperature), NumOps.FromDouble(_options.SigmoidBias)).ToArray();
        var result = new Dictionary<string, T>();
        for (int i = 0; i < labels.Length; i++)
            result[labels[i]] = probs[i];

        return result;
    }

    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc />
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
        // Honor the configured ViT patch size (16 for the paper default).
        // The previous ImageSize/16 derivation ignored this public option and
        // forced the same 256-token attention grid for every image size.
        int patchSize = _options.PatchSize;
        if (patchSize <= 0 || patchSize > _options.ImageSize || _options.ImageSize % patchSize != 0)
            throw new ArgumentOutOfRangeException(
                nameof(_options.PatchSize),
                "PatchSize must be positive, no larger than ImageSize, and evenly divide ImageSize.");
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
            LayerHelper<T>.CreateDefaultSigLIPLayers(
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
        string name = _options.UseSigLIP2 ? "SigLIP2" : "SigLIP";
        var meta = new ModelMetadata<T>
        {
            Name = _useNativeMode ? $"{name}-Native" : $"{name}-ONNX",
            Description = _options.UseSigLIP2
                ? "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding (2025)"
                : "SigLIP: Sigmoid Loss for Language Image Pre-Training (Zhai et al., ICCV 2023)",
            FeatureCount = _options.ProjectionDim,
            Complexity = _options.NumVisionLayers + _options.NumTextLayers,
        };
        meta.AdditionalInfo["Architecture"] = name;
        meta.AdditionalInfo["VisionEncoder"] = _options.VisionEncoderVariant.ToString();
        meta.AdditionalInfo["LossType"] = _options.LossType.ToString();
        meta.AdditionalInfo["ProjectionDim"] = _options.ProjectionDim.ToString();
        meta.AdditionalInfo["SigmoidBias"] = _options.SigmoidBias.ToString();
        meta.AdditionalInfo["Multilingual"] = _options.Multilingual.ToString();
        return meta;
    }

    /// <inheritdoc />


    /// <inheritdoc />


    #endregion

    #region Private Helpers

    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");

        var encoding = _tokenizer.Encode(text);
        int seqLen = Math.Min(encoding.TokenIds.Count, _options.MaxSequenceLength);
        var tokens = TokenIdsToTensor(encoding.TokenIds, seqLen);
        return tokens;
    }

    /// <summary>
    /// Aligns <c>_options.ImageSize</c> with <c>Architecture.InputHeight</c> when
    /// the architecture declares an explicit square spatial extent.
    /// </summary>
    private void SyncImageSizeWithArchitecture()
    {
        int h = Architecture.InputHeight;
        int w = Architecture.InputWidth;
        if (h > 0 && w > 0 && h == w)
            _options.ImageSize = h;
    }

    private Tensor<T> ForwardVisionEncoder(Tensor<T> input)
    {
        var current = input;
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return current;
    }

    private Tensor<T> ForwardTextEncoder(Tensor<T> tokens)
    {
        var current = tokens;
        foreach (var layer in TextEncoderLayers)
            current = layer.Forward(current);
        return current;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(SigLIP<T>));
    }

    #endregion

    #region Disposal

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

    #endregion
}
