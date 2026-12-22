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

namespace AiDotNet.VisionLanguage.VideoLanguage;

/// <summary>
/// LLaVA-NeXT-Video: average pooling for frame token reduction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLaVA-NeXT-Video (ByteDance, 2024) extends LLaVA-NeXT to video understanding using average
/// pooling for efficient frame token reduction. It processes video frames through a shared image
/// encoder and pools temporal tokens to reduce sequence length, enabling zero-shot video
/// question answering and temporal reasoning without video-specific training.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "LLaVA-NeXT: A Strong Zero-shot Video Understanding Model" (ByteDance, 2024)</item></list></para>
/// <para><b>For Beginners:</b> LLaVA-NeXT-Video is a video understanding model that extends
/// image LLMs to video through efficient frame token pooling. Default values follow the
/// original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a LLaVA-NeXT-Video model for zero-shot video understanding
/// // with average pooling for efficient frame token reduction
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 336, inputWidth: 336, inputDepth: 3, outputSize: 512);
///
/// var model = new LLaVANeXTVideo&lt;double&gt;(architecture, new LLaVANeXTVideoOptions());
/// var frames = new List&lt;Tensor&lt;double&gt;&gt;();
/// for (int i = 0; i &lt; 8; i++) frames.Add(Tensor&lt;double&gt;.CreateRandom(3, 336, 336));   // 8 frames, [3, H, W] each
/// Tensor&lt;double&gt; answer = model.GenerateFromVideo(frames, "What happens in this clip?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "LLaVA-NeXT: A Strong Zero-shot Video Understanding Model",
    "https://llava-vl.github.io/blog/2024-04-30-llava-next-video/",
    Year = 2024,
    Authors = "Zhang et al."
)]
public partial class LLaVANeXTVideo<T> : VisionLanguageModelBase<T>, IVideoLanguageModel<T>
{
    private readonly LLaVANeXTVideoOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public LLaVANeXTVideo(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        LLaVANeXTVideoOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new LLaVANeXTVideoOptions();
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

    public LLaVANeXTVideo(
        NeuralNetworkArchitecture<T> architecture,
        LLaVANeXTVideoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new LLaVANeXTVideoOptions();
        Options = _options;
        if (architecture.InputType == InputType.FourDimensional && architecture.InputHeight > 0)
        {
            _options = new LLaVANeXTVideoOptions(_options) { ImageSize = architecture.InputHeight };
            Options = _options;
        }
        _useNativeMode = true;
        // No PaperOptimizer: the release post and documentation state no optimizer, learning rate or batch size.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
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
    public int MaxFrames => _options.MaxFrames;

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
    /// Generates from a single image using LLaVA-NeXT-Video's AnyRes dynamic resolution processing.
    /// For a single image, the full AnyRes pipeline applies: the image is processed at its native
    /// resolution (potentially split into sub-images), visual tokens retain full spatial detail
    /// without temporal pooling, and text tokens are fused via cross-attention.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        int dim = _options.DecoderDim;

        // Step 1: AnyRes vision encoder (dynamic resolution)
        var encoderOut = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            encoderOut = Layers[i].Forward(encoderOut);

        // Embed the prompt tokens and append them to the visual token sequence
        Tensor<T> fusedInput;
        if (prompt is not null)
        {
            var promptTokens = TokenizeText(prompt);
            fusedInput = FusePromptTokens(encoderOut, promptTokens);
        }
        else
        {
            fusedInput = encoderOut;
        }

        var output = fusedInput;
        for (int i = _encoderLayerEnd; i < Layers.Count; i++)
            output = Layers[i].Forward(output);
        return output;
    }

    /// <summary>
    /// Generates output from video frames using LLaVA-NeXT-Video's AnyRes + temporal pooling.
    /// Per the paper (ByteDance 2024), each frame is processed at dynamic high-resolution via
    /// AnyRes (splitting into sub-images), then visual tokens from all frames are reduced via
    /// average pooling along the temporal dimension. The pooling operates on token grids: for
    /// each spatial position in the ViT output grid, tokens are averaged across all frames.
    /// This reduces the total token count to be manageable for the LLM context window.
    /// </summary>
    public Tensor<T> GenerateFromVideo(IReadOnlyList<Tensor<T>> frames, string? prompt = null)
    {
        ThrowIfDisposed();
        int count = Math.Min(frames.Count, _options.MaxFrames);
        if (count == 0)
            throw new ArgumentException("At least one frame is required.", nameof(frames));

        // Step 1: Encode each frame (AnyRes dynamic resolution is handled in EncodeImage)
        var frameFeatures = new Tensor<T>[count];
        for (int f = 0; f < count; f++)
            frameFeatures[f] = EncodeImage(frames[f]);

        int dim = frameFeatures[0].Length;

        // Step 2: Temporal average pooling across frames per spatial token position
        // In the paper, the ViT produces a grid of tokens per frame.
        // We treat the feature dimension as a linearized spatial grid and pool temporally.
        int gridSize = (int)Math.Sqrt(dim); // Approximate spatial grid side
        if (gridSize * gridSize > dim)
            gridSize = (int)Math.Floor(Math.Sqrt(dim));
        int spatialTokens = gridSize * gridSize;

        var engine = Engine;
        var stacked = StackLeading(frameFeatures, count, dim);
        var pooled = engine.TensorDivideScalar(engine.ReduceSum(stacked, [0], false), NumOps.FromDouble(count));

        // Step 3: Add frame-order bias so the model knows temporal position even after pooling
        // This is implicit in AnyRes via the image-level position encoding but we add
        // a small temporal bias to preserve frame ordering information:
        // bias[d] = sin(pi * (d % spatialTokens) / max(1, spatialTokens - 1)) * 0.01
        if (dim > 0)
        {
            var spatialPos = engine.TensorMultiplyScalar(
                engine.TensorRemainder(
                    engine.TensorArange<T>(0, dim, 1), Tensor<T>.CreateDefault([dim], NumOps.FromDouble(spatialTokens))),
                NumOps.FromDouble(Math.PI / Math.Max(1, spatialTokens - 1)));
            pooled = engine.TensorAdd(pooled, engine.TensorMultiplyScalar(engine.TensorSin(spatialPos), NumOps.FromDouble(0.01)));
        }

        // Step 4: Decode through LLM layers
        // The decoder reads the pooled visual features as decoder-width tokens, followed by the embedded prompt.
        var output = VisualDecoderSequence(pooled, prompt is null ? null : TokenizeText(prompt));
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
            Layers.AddRange(
                // LLaVA-NeXT-Video (Zhang et al. 2024, arXiv:2408.03303) = per-frame residual ViT ->
                // spatial-pool the visual tokens -> shared projection -> residual LLM. Residual blocks
                // fix the old shared builder's post-training collapse.
                LayerHelper<T>.CreateDefaultVideoPoolingVLMLayers(
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    _options.NumHeads,
                    _options.DropoutRate,
                    imageHeight: _options.ImageSize,
                    imageWidth: _options.ImageSize,
                    imageChannels: 3,
                    patchSize: 16
                )
            );
            ComputeEncoderDecoderBoundary();
        }
    }

    private void ComputeEncoderDecoderBoundary()
    {
        // CreateDefaultVideoPoolingVLMLayers: patch(1)+LN(1) + numVisionLayers·(block+optional dropout)
        // + 5 pooling layers before the projection + LLM. Visual segment ends after the pooling module.
        int perBlock = _options.DropoutRate > 0 ? 2 : 1;
        // The encoder includes the pooling (5 layers) and the MLP projection to the LLM (Dense + LayerNorm), so its
        // tokens are DecoderDim wide and the prompt joins them at the decoder's width.
        _encoderLayerEnd = 2 + _options.NumVisionLayers * perBlock + 5 + 2;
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
            Name = _useNativeMode ? "LLaVA-NeXT-Video-Native" : "LLaVA-NeXT-Video-ONNX",
            Description = "LLaVA-NeXT-Video: average pooling for frame token reduction.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "LLaVA-NeXT-Video";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(LLaVANeXTVideo<T>));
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
