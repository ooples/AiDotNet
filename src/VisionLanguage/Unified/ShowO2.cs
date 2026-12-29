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
/// Show-o2: improved native unified multimodal model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Show-o2 (NUS, 2025) improves upon Show-o with enhanced native unified multimodal capabilities.
/// It refines the discrete diffusion approach for image generation with improved visual token
/// quality and strengthens the multimodal understanding pathway through better cross-modal
/// attention and scaled training on larger multimodal datasets.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Show-o2: Improved Unified Multimodal Understanding and Generation" (NUS, 2025)</item></list></para>
/// <para><b>For Beginners:</b> Show-o2 is an improved version of Show-o with enhanced
/// understanding and generation quality. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native ShowO2 model.</para>
/// <code>
/// var options = new ShowO2Options
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new ShowO2&lt;double&gt;(architecture, options);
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
// Citation corrected in title AND id. It conflated the two Show-o papers: the recorded subtitle
// ("One Single Transformer Can Unify Multimodal Understanding and Generation") belongs to Show-o v1
// (arXiv 2408.12528), while the id 2502.07925 matches neither paper. Show-o2 is
// "Improved Native Unified Multimodal Models", arXiv 2506.15564 (NeurIPS 2025).
[ResearchPaper(
    "Show-o2: Improved Native Unified Multimodal Models",
    "https://arxiv.org/abs/2506.15564",
    Year = 2025,
    Authors = "Jinheng Xie, Zhenheng Yang, Mike Zheng Shou"
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4,
                Schedule = LearningRateSchedulerType.Constant,
                Phase = TrainingPhase.PreTraining,
                Source = "Xie et al. 2025, Sec. 4: stage 1 trains for 150K iterations using AdamW at a "
                        + "constant learning rate of 0.0001. The 2e-5 cosine rate at a batch of 512 "
                        + "elsewhere belongs to pre-distilling the semantic layers from SigLIP, which is "
                        + "a component rather than this model's own training.")]
public partial class ShowO2<T> : VisionLanguageModelBase<T>, IUnifiedVisionModel<T>
{
    private readonly ShowO2Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public ShowO2(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        ShowO2Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new ShowO2Options();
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

    public ShowO2(
        NeuralNetworkArchitecture<T> architecture,
        ShowO2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new ShowO2Options();
        Options = _options;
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
    /// Generates text from image using Show-o2's improved unified transformer.
    /// Per the paper (NUS, 2025), Show-o2 improves over Show-o with: (1) native
    /// resolution support via dynamic token compression, (2) improved omni-attention
    /// with relative position encoding for both modalities, (3) larger VQ codebook
    /// (16384 vs 8192) with better reconstruction quality.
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
    /// Generates an image from text using Show-o2's improved discrete diffusion.
    /// Per the paper (NUS, 2025), Show-o2 improves image generation with:
    /// (1) Larger codebook (16384 tokens) for higher fidelity,
    /// (2) Cosine noise schedule for mask-predict diffusion,
    /// (3) Native resolution output via adaptive token grid sizing.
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
        var c = NormalizePredictInput(input, _options.ImageMean, _options.ImageStd);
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
            Name = _useNativeMode ? "Show-o2-Native" : "Show-o2-ONNX",
            Description = "Show-o2: improved native unified multimodal model.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Show-o2";
        m.AdditionalInfo["SupportsGeneration"] = SupportsGeneration.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(ShowO2<T>));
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
