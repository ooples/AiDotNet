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
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.VideoLanguage;

/// <summary>
/// Video-LLaVA: united visual representation for video understanding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Video-LLaVA (PKU, 2024) learns united visual representations for video understanding by
/// aligning image and video features before projection into the language model. It processes
/// both images and videos through separate encoders that are aligned into a shared feature
/// space, enabling the model to leverage image-text knowledge for video understanding.
/// </para>
/// <para>
/// The published language model is not implemented yet: training, <c>Predict</c> and <c>EncodeImage</c> run a generic
/// vision-language layer stack, and the methods that would give this model's answer throw <see cref="NotSupportedException"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Video-LLaVA: Learning United Visual Representation by Alignment Before Projection" (PKU, 2024)</item></list></para>
/// <para><b>For Beginners:</b> Video-LLaVA is a video-language model that aligns image and
/// video features for unified visual understanding. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Video-LLaVA model for unified video understanding
/// // with aligned visual representations before projection
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new VideoLLaVA&lt;double&gt;(architecture, new VideoLLaVAOptions());
/// var frames = new List&lt;Tensor&lt;double&gt;&gt;();
/// for (int i = 0; i &lt; 8; i++) frames.Add(Tensor&lt;double&gt;.CreateRandom(3, 224, 224));   // 8 frames, [3, H, W] each
/// Tensor&lt;double&gt; features = model.EncodeImage(frames[0]);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Video-LLaVA: Learning United Visual Representation by Alignment Before Projection",
    "https://arxiv.org/abs/2311.10122",
    Year = 2024,
    Authors = "Lin et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.001, ReferenceBatchSize = 256,
                WarmupFraction = 0.03,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Lin et al. 2024, Sec. 4: the first stage trains for one epoch at a batch size "
                        + "of 256 using the AdamW optimizer with a cosine learning rate schedule. The "
                        + "initial learning rate for both stages is 1e-3 with a warmup ratio of 0.03, so "
                        + "the rate is not blocked by the stage split.")]
public partial class VideoLLaVA<T> : VisionLanguageModelBase<T>, IVideoLanguageModel<T>
{
    private readonly VideoLLaVAOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public VideoLLaVA(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        VideoLLaVAOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new VideoLLaVAOptions();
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
        InitializeLayers();
    }

    public VideoLLaVA(
        NeuralNetworkArchitecture<T> architecture,
        VideoLLaVAOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new VideoLLaVAOptions();
        Options = _options;
        if (architecture.InputType == InputType.FourDimensional && architecture.InputHeight > 0)
        {
            _options = new VideoLLaVAOptions(_options) { ImageSize = architecture.InputHeight };
            Options = _options;
        }
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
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

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">In native mode, because this model's published language model is not
    /// implemented; in ONNX mode when a prompt is given, because the graph receives only the image.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(image, prompt);
    }

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always, until the published architecture is implemented.</exception>
    public Tensor<T> GenerateFromVideo(IReadOnlyList<Tensor<T>> frames, string? prompt = null) =>
        throw NotImplementedToPaper(nameof(GenerateFromVideo));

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
            // Video-LLaVA (Lin et al. 2024, arXiv:2311.10122) = LanguageBind pre-aligned vision
            // encoder → shared LINEAR projection → LLM (alignment before projection; no separate
            // temporal transformer). Residual ViT + LLM blocks (the old shared builder's
            // non-residual stack collapsed to an input-independent output after training).
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultVideoLinearProjectorVLMLayers(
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
        // Layout of CreateDefaultVideoLinearProjectorVLMLayers: PatchEmbedding(1) + LayerNorm(1)
        // + numVisionLayers·(TransformerEncoderLayer(1) + optional Dropout) then the projection +
        // LLM decoder. The vision-encoder segment (what EncodeImage runs to produce visual
        // features, before the LLM projection) ends after the vision blocks.
        int perBlock = _options.DropoutRate > 0 ? 2 : 1;
        // The encoder includes the linear projection to the LLM (Dense + LayerNorm), so its tokens are DecoderDim wide
        // and the prompt joins them at the decoder's width.
        _encoderLayerEnd = 2 + _options.NumVisionLayers * perBlock + 2;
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
            Name = _useNativeMode ? "Video-LLaVA-Native" : "Video-LLaVA-ONNX",
            Description = "Video-LLaVA: united visual representation for video understanding.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Video-LLaVA";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(VideoLLaVA<T>));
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
