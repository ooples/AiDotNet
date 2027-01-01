using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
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

namespace AiDotNet.VisionLanguage.Unified;

/// <summary>
/// Chameleon: early fusion with discrete tokens for all modalities.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Chameleon (Meta, 2024) is a mixed-modal early-fusion foundation model that represents all
/// modalities (text, images, code) as discrete tokens in a unified vocabulary. Images are
/// quantized via a VQ-VAE encoder into discrete visual tokens, enabling a single autoregressive
/// transformer to generate and understand any combination of text and images natively.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Chameleon: Mixed-Modal Early-Fusion Foundation Models" (Meta, 2024)</item></list></para>
/// <para><b>For Beginners:</b> Chameleon is a unified model that handles text and images
/// using the same discrete token vocabulary. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native Chameleon model.</para>
/// <code>
/// var options = new ChameleonOptions
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new Chameleon&lt;double&gt;(architecture, options);
/// model.SetTrainingMode(false);
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, options.ImageSize, options.ImageSize);
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Chameleon: Mixed-Modal Early-Fusion Foundation Models",
    "https://arxiv.org/abs/2405.09818",
    Year = 2024,
    Authors = "Meta"
)]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.95, Epsilon = 1e-5,
                WeightDecay = 0.1, WarmupSteps = 4000, MaxGradientNorm = 1.0,
                Schedule = LearningRateSchedulerType.Exponential,
                Source = "Chameleon Team 2024, Sec. 2.4: AdamW with beta1 0.9, beta2 0.95 and epsilon "
                        + "1e-5, a weight decay of 0.1, global gradient clipping at 1.0, and a linear "
                        + "warm-up of 4000 steps followed by an exponential decay of the learning rate "
                        + "to 0. No peak rate is declared because it varies with model size -- 3.0e-4 "
                        + "for Chameleon-7B and 1.5e-4 for Chameleon-34B.")]
public partial class Chameleon<T> : VisionLanguageModelBase<T>, IUnifiedVisionModel<T>
{
    private readonly ChameleonOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public Chameleon(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        ChameleonOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new ChameleonOptions();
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
        TryAutoEnableWeightStreaming();
    }

    public Chameleon(
        NeuralNetworkArchitecture<T> architecture,
        ChameleonOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new ChameleonOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                // The rate and the weight decay come from the options, else the paper; the betas only from the paper.
                PaperOptimizerFactory.DefaultOptionsFor(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { Beta2 = 0.95, Epsilon = 1e-5 })));
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
        TryAutoEnableWeightStreaming();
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
    public bool SupportsGeneration => IsOnnxMode && _options.SupportsGeneration;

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
    /// Generates text from an image using Chameleon's early-fusion mixed-modal approach.
    /// Per the paper (Meta, 2024), Chameleon treats ALL modalities as discrete tokens
    /// in a unified vocabulary: text tokens (BPE) and image tokens (VQ-VAE with 8192
    /// codebook entries). Understanding: image is VQ-encoded to discrete tokens,
    /// concatenated with text prompt tokens, and the transformer autoregressively
    /// generates text tokens. The unified token space enables seamless interleaving.
    /// </summary>
    /// <exception cref="NotSupportedException">Always in native mode, until the model is rebuilt after its paper.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        throw TextUnavailable();
    }

    /// <summary>
    /// Generates an image from text using Chameleon's early-fusion discrete token generation.
    /// Per the paper (Meta, 2024), Chameleon uses a unified vocabulary of 65536 tokens
    /// covering both text (BPE) and images (VQ-VAE with 8192 codebook). Image generation:
    /// (1) Text tokens are processed by the transformer,
    /// (2) The model autoregressively predicts visual tokens from the visual codebook,
    /// (3) Image tokens use special BOI/EOI markers to delimit image regions,
    /// (4) Generated visual tokens are decoded through the VQ-VAE decoder to pixels.
    /// The key innovation is that the same transformer handles both modalities without
    /// separate encoders/decoders - everything is discrete tokens.
    /// Output: image tensor of size OutputImageSize * OutputImageSize * 3.
    /// </summary>
    /// <exception cref="NotSupportedException">Always in native mode, until the model is rebuilt after its paper.</exception>
    public Tensor<T> GenerateImage(string textDescription)
    {
        ThrowIfDisposed();
        var tokens = TokenizeText(textDescription);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(tokens);

        throw ImageUnavailable();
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
                LayerHelper<T>.CreateDefaultUnifiedBidirectionalLayers(
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.DecoderDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers / 2,
                    _options.NumDecoderLayers / 2,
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
        // PatchEmbedding + LayerNorm, the vision blocks, then the projection to the shared width when it differs.
        _encoderLayerEnd =
            2
            + _options.NumVisionLayers * lpb
            + (_options.VisionDim != _options.DecoderDim ? 1 : 0);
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

        // The native graph is the sequential Layers pipeline. Delegate to the
        // canonical executor so foundation-scale instances actually perform
        // per-layer streaming materialization/release and scratch recycling.
        return base.PredictCore(input);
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

    // Chameleon's lazy 4096-wide decoder reports few/no parameters before its
    // first forward, which is too late for automatic weight streaming: that
    // forward materializes the multi-billion-parameter stack. Provide a
    // conservative structural estimate so native paper-scale instances engage
    // streaming before AllocateLazyWeight is reached.
    /// <inheritdoc />
    protected override long EstimateStructuralParameterCount()
    {
        if (!_useNativeMode)
            return 0L;
        long visionDim = _options.VisionDim;
        long decoderDim = _options.DecoderDim;
        long vision = (long)_options.NumVisionLayers * 12L * visionDim * visionDim;
        long decoder = (long)_options.NumDecoderLayers * 12L * decoderDim * decoderDim;
        return vision + decoder;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "Chameleon-Native" : "Chameleon-ONNX",
            Description = "Chameleon: early fusion with discrete tokens for all modalities.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Chameleon";
        m.AdditionalInfo["SupportsGeneration"] = SupportsGeneration.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(Chameleon<T>));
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
