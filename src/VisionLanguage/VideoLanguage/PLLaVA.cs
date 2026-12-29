using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.VideoLanguage;

/// <summary>
/// PLLaVA: parameter-free pooling extension from images to video.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PLLaVA (HKU, 2024) extends image-based LLaVA models to video through parameter-free pooling
/// operations. Without adding any learnable parameters, it aggregates frame-level visual tokens
/// using average pooling along the temporal dimension, providing a simple yet effective baseline
/// for video dense captioning and video question answering.
/// </para>
/// <para>
/// The published language model is not implemented yet: training, <c>Predict</c> and <c>EncodeImage</c> run a generic
/// vision-language layer stack, and the methods that would give this model's answer throw <see cref="NotSupportedException"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "PLLaVA: Parameter-free LLaVA Extension from Images to Videos" (HKU, 2024)</item></list></para>
/// <para><b>For Beginners:</b> PLLaVA is a video-language model that extends image LLMs to
/// video using parameter-free pooling. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PLLaVA model for video dense captioning
/// // with parameter-free pooling to extend image LLMs to video
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new PLLaVA&lt;double&gt;(architecture, new PLLaVAOptions());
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
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "PLLaVA: Parameter-free LLaVA Extension from Images to Videos for Video Dense Captioning",
    "https://arxiv.org/abs/2404.16994",
    Year = 2024,
    Authors = "Xu et al."
)]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 2e-5, ReferenceBatchSize = 128,
                WarmupFraction = 0.03,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Xu et al. 2024, Sec. 4: training uses a batch size of 128 and a learning rate "
                        + "of 2e-5 with a cosine scheduler and a warmup ratio of 0.03. The optimizer is "
                        + "left unspecified because the paper names none.")]
public partial class PLLaVA<T> : VisionLanguageModelBase<T>, IVideoLanguageModel<T>
{
    private readonly PLLaVAOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public PLLaVA(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        PLLaVAOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new PLLaVAOptions();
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

    public PLLaVA(
        NeuralNetworkArchitecture<T> architecture,
        PLLaVAOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new PLLaVAOptions();
        Options = _options;
        if (architecture.InputType == InputType.FourDimensional && architecture.InputHeight > 0)
        {
            if (architecture.InputWidth > 0 && architecture.InputWidth != architecture.InputHeight)
                throw new ArgumentException(
                    "PLLaVA native mode requires square frames (InputWidth must equal InputHeight).",
                    nameof(architecture)
                );
            if (architecture.InputDepth > 0 && architecture.InputDepth != 3)
                throw new ArgumentException(
                    "PLLaVA native mode requires 3-channel RGB frames (InputDepth must equal 3).",
                    nameof(architecture)
                );
            _options = new PLLaVAOptions(_options) { ImageSize = architecture.InputHeight };
            Options = _options;
        }
        _useNativeMode = true;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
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
            Layers.AddRange(
                // PLLaVA (Xu et al. 2024, arXiv:2404.16994) = parameter-free adaptive spatial POOLING of
                // per-frame residual-ViT features -> shared projection -> residual LLM. Residual blocks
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
        // + 5 pooling layers (transpose, reshape, adaptive-pool, reshape, transpose) before the
        // projection + LLM.
        int perBlock = _options.DropoutRate > 0 ? 2 : 1;
        // The encoder includes the pooling (5 layers) and the MLP projection to the LLM (Dense + LayerNorm), so its
        // tokens are DecoderDim wide and the prompt joins them at the decoder's width.
        _encoderLayerEnd = 2 + _options.NumVisionLayers * perBlock + 5 + 2;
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
            Name = _useNativeMode ? "PLLaVA-Native" : "PLLaVA-ONNX",
            Description = "PLLaVA: parameter-free pooling extension from images to video.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "PLLaVA";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["ParameterFreePooling"] = _options.EnableParameterFreePooling.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(PLLaVA<T>));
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
