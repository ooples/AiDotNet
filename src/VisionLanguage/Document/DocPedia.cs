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

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// DocPedia: frequency-domain document understanding model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DocPedia (2024) unleashes the power of large multimodal models for document understanding by
/// operating in the frequency domain. It converts document images into frequency representations
/// via DCT transforms, enabling the model to capture both structural layout patterns and fine
/// text details without requiring explicit OCR preprocessing.
/// </para>
/// <para>
/// The published language model is not implemented yet: training, <c>Predict</c> and <c>EncodeImage</c> run a generic
/// vision-language layer stack, and the methods that would give this model's answer throw <see cref="NotSupportedException"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "DocPedia: Unleashing the Power of Large Multimodal Model in the Frequency Domain" (2024)</item></list></para>
/// <para><b>For Beginners:</b> DocPedia is a document understanding model that processes documents
/// in the frequency domain for text and layout analysis. Default values follow the original
/// paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DocPedia model for frequency-domain document understanding
/// // with DCT-based visual encoding for text and layout analysis
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new DocPedia&lt;double&gt;(architecture, new DocPediaOptions());
/// var page = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB page, the architecture's input size
/// Tensor&lt;double&gt; features = model.EncodeImage(page);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "DocPedia: Unleashing the Power of Large Multimodal Model in the Frequency Domain",
    "https://arxiv.org/abs/2311.11810",
    Year = 2024,
    Authors = "Feng et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, ReferenceBatchSize = 8,
                Phase = TrainingPhase.FineTuning,
                Schedule = LearningRateSchedulerType.OneCycle,
                Source = "Feng et al. 2023, Sec. 4: the fine-tuning stage peaks at 1e-5 with a batch size of 8, under the same one-cycle strategy.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, ReferenceBatchSize = 64,
                Phase = TrainingPhase.PreTraining,
                Schedule = LearningRateSchedulerType.OneCycle,
                Source = "Feng et al. 2023, Sec. 4: a one-cycle learning rate strategy with a peak of 1e-3 and batch size 64 for pre-training. Fine-tuning is declared separately as its own phase.")]
public partial class DocPedia<T> : VisionLanguageModelBase<T>, IDocumentUnderstandingModel<T>
{
    private readonly DocPediaOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public DocPedia(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        DocPediaOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new DocPediaOptions();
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

    public DocPedia(
        NeuralNetworkArchitecture<T> architecture,
        DocPediaOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new DocPediaOptions();
        Options = _options;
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
    public bool IsOcrFree => _options.IsOcrFree;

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
    /// <exception cref="NotSupportedException">In native mode; see <see cref="GenerateFromImage"/>.</exception>
    public Tensor<T> ExtractText(Tensor<T> documentImage)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(documentImage, null);
    }

    /// <inheritdoc />
    public Tensor<T> AnswerDocumentQuestion(Tensor<T> documentImage, string question)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(documentImage, question);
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
                LayerHelper<T>.CreateDefaultDocumentOCRLayers(
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    _options.NumHeads,
                    2048,
                    _options.DropoutRate
                )
            );
            ComputeEncoderDecoderBoundary();
        }
    }

    private void ComputeEncoderDecoderBoundary()
    {
        // PatchEmbedding, one TransformerEncoderLayer (+ Dropout) per vision block, the final LayerNorm, then the
        // projection to the decoder width when it differs.
        int lpb = _options.DropoutRate > 0 ? 2 : 1;
        _encoderLayerEnd =
            1
            + _options.NumVisionLayers * lpb
            + 1
            + (_options.VisionDim != _options.DecoderDim ? 1 : 0);
    }


    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = PreprocessPredictImage(input);
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var c = PreprocessPredictImage(input);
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
            Name = _useNativeMode ? "DocPedia-Native" : "DocPedia-ONNX",
            Description = "DocPedia: frequency-domain document understanding model.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "DocPedia";
        m.AdditionalInfo["OcrFree"] = _options.IsOcrFree.ToString();
        m.AdditionalInfo["FrequencyDomain"] = _options.EnableFrequencyDomain.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(DocPedia<T>));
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
