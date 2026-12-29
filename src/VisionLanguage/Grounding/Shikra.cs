using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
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

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// Shikra: referential dialogue model with coordinate output for grounding.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Shikra (Chen et al., 2023) is a referential dialogue model that treats spatial coordinates
/// as plain-text numbers in the LLM output vocabulary. Instead of using special tokens or
/// external detection heads, it generates normalized bounding box coordinates as decimal text
/// tokens via CLIP ViT visual encoding interleaved with instruction tokens, enabling natural
/// language grounding through straightforward autoregressive generation.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Shikra: Unleashing Multimodal LLM's Referential Dialogue Magic" (SenseTime, 2023)</item></list></para>
/// <para><b>For Beginners:</b> Shikra is a vision-language model that grounds objects by generating
/// their coordinates as plain text numbers in natural dialogue. Default values follow the original
/// paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Shikra model for referential dialogue with coordinate grounding
/// // generating bounding box coordinates as plain-text numbers
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new Shikra&lt;double&gt;(architecture, new ShikraOptions());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; boxes = model.GroundText(image, "the dog on the left");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Shikra: Unleashing Multimodal LLM's Referential Dialogue Magic",
    "https://arxiv.org/abs/2306.15195",
    Year = 2023,
    Authors = "Chen et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, ReferenceBatchSize = 64,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Chen et al. 2023, Sec. 4: AdamW under a cosine learning rate scheduler with "
                        + "an initial learning rate of 2e-5 and a global batch size of 64.")]
public partial class Shikra<T> : VisionLanguageModelBase<T>, IVisualGroundingModel<T>, IGroundingTrainable<T>
{
    private readonly ShikraOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;
    private readonly List<ILayer<T>> _groundingHeadLayers = new();
    private CoordinateTokenDecoder<T>? _groundingHead;

    public Shikra(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        ShikraOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new ShikraOptions();
        Options = _options;
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public Shikra(
        NeuralNetworkArchitecture<T> architecture,
        ShikraOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new ShikraOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxDetections => _options.MaxDetections;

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
    /// Grounds text using Shikra's referential dialogue with numeric coordinate output.
    /// Per the paper (Chen et al., SenseTime 2023), Shikra is a multimodal LLM that
    /// treats spatial coordinates as plain-text numbers in the output vocabulary. Instead
    /// of special tokens or external heads, coordinates [x1, y1, x2, y2] are generated
    /// as normalized (0-1) decimal numbers directly in the text stream. The model:
    /// (1) encodes the image via CLIP ViT into visual tokens, (2) interleaves with
    /// instruction tokens, (3) the LLM autoregressively generates coordinate values
    /// as text tokens when asked "where is [object]". The coordinate tokens are
    /// parsed from the LLM output to extract bounding boxes. For grounding, the
    /// LLM generates box coordinates for each referred object.
    /// Output format: [x1, y1, x2, y2, confidence] per detection.
    /// </summary>
    public Tensor<T> GroundText(Tensor<T> image, string textQuery)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(PreprocessImage(image));

        // Backbone: the image tokens the grounding head reads.
        var visualFeatures = PreprocessImage(image);
        for (int i = 0; i < _encoderLayerEnd; i++)
            visualFeatures = Layers[i].Forward(visualFeatures);

        // Shikra (Chen et al. 2023): the language model writes each box as [x1, y1, x2, y2] in thousandths.
        var head = _groundingHead ?? throw new InvalidOperationException("The grounding head is not initialized.");
        var (boxes, scores) = head.Ground(visualFeatures, TokenIds(textQuery), RunLanguageModel, _options.MaxDetections);
        return GroundingDetections<T>.Ranked(Engine, boxes, scores, _options.ConfidenceThreshold, _options.MaxDetections,
            _options.NmsThreshold);
    }

    /// <summary>
    /// One training step of the grounding head and the language model with Shikra (Chen et al. 2023)'s objective: the answer writing
    /// <paramref name="boxes"/> (in their order) as coordinate text, read teacher-forced after the image tokens and the
    /// instruction <paramref name="caption"/>, with next-token cross-entropy on every answer token.
    /// </summary>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="caption">The instruction, such as "Where is the cat?".</param>
    /// <param name="boxes">The answer's boxes; their phrases are not read.</param>
    public void TrainGrounding(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes)
    {
        ThrowIfDisposed();
        if (!_useNativeMode)
            throw new NotSupportedException("An ONNX-backed model has no trainable grounding head.");
        var (instruction, target) = PrepareGrounding(caption, boxes);
        TrainWithCustomObjective(PreprocessImage(image), target, (x, answer) => GroundingObjective(x, instruction, answer), _optimizer);
    }

    /// <summary>The loss of <see cref="TrainGrounding"/> on the same supervision, without training.</summary>
    public T EvaluateGroundingLoss(Tensor<T> image, string caption, IReadOnlyList<GroundingBox> boxes)
    {
        ThrowIfDisposed();
        if (!_useNativeMode)
            throw new NotSupportedException("An ONNX-backed model has no trainable grounding head.");
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var (instruction, target) = PrepareGrounding(caption, boxes);
        return GroundingObjective(PreprocessImage(image), instruction, target)[0];
    }

    private (Tensor<T> Instruction, Tensor<T> Target) PrepareGrounding(string caption, IReadOnlyList<GroundingBox> boxes)
    {
        var head = _groundingHead ?? throw new InvalidOperationException("The grounding head is not initialized.");
        var target = CoordinateTokenDecoder<T>.BoxesOf(boxes);
        return head.PrepareAnswer(TokenIds(caption), target);
    }

    private Tensor<T> GroundingObjective(Tensor<T> preprocessed, Tensor<T> instruction, Tensor<T> target)
    {
        var visualFeatures = preprocessed;
        for (int i = 0; i < _encoderLayerEnd; i++)
            visualFeatures = Layers[i].Forward(visualFeatures);
        var head = _groundingHead ?? throw new InvalidOperationException("The grounding head is not initialized.");
        return head.AnswerLoss(visualFeatures, instruction, RunLanguageModel, target);
    }

    /// <inheritdoc />
    public Tensor<T> DetectObjects(Tensor<T> image, IReadOnlyList<string> categories)
    {
        ThrowIfDisposed();
        // Shikra treats each category as a referential dialogue question
        string combined = string.Join(". ", categories) + ".";
        return GroundText(image, combined);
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
                LayerHelper<T>.CreateDefaultLLaVAMLPProjectorLayers(
                    _options.VisionDim,
                    _options.VisionDim * 4,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    _options.NumHeads,
                    _options.DropoutRate
                )
            );
            ComputeEncoderDecoderBoundary();
            // Shikra's language model is LLaMA (Vicuna): causal self-attention with rotary position embeddings (Su et
            // al. 2021, theta 10000). Without them the default decoder saw the instruction as an unordered set, so
            // "cat left of dog" and "dog left of cat" decoded alike. A custom architecture keeps its own attention.
            foreach (var attention in Layers.Skip(_encoderLayerEnd).OfType<MultiHeadAttentionLayer<T>>())
            {
                attention.UseCausalMask = true;
                attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary);
            }
        }
        if (_groundingHead is null)
        {
            _groundingHead = new CoordinateTokenDecoder<T>(Engine, _groundingHeadLayers, new CoordinateTokenDecoderConfiguration(
                _options.DecoderDim, _options.VocabSize, _options.MaxSequenceLength, Bins: 1001, Divisor: 1000, CoordinateSpelling.DecimalFraction));
            RegisterAuxiliaryEncoderStream(_groundingHeadLayers);
        }
    }

    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        // PatchEmbedding + LayerNorm, the vision blocks, then the connector (Dense, Dense, LayerNorm).
        _encoderLayerEnd = 2 + _options.NumVisionLayers * lpb + 3;
    }

    private List<int> TokenIds(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        if (text is null) throw new ArgumentNullException(nameof(text));
        var ids = _tokenizer.Encode(text).TokenIds;
        return ids.Count > 0 ? ids : throw new ArgumentException("The text query has no tokens.", nameof(text));
    }

    /// <summary>The language model (the decoder layers after the image projector) on <c>[n, DecoderDim]</c> rows.</summary>
    private Tensor<T> RunLanguageModel(Tensor<T> rows)
    {
        var hidden = Engine.Reshape(rows, new[] { 1, rows.Shape[0], rows.Shape[1] });
        for (int i = _encoderLayerEnd; i < Layers.Count; i++)
            hidden = Layers[i].Forward(hidden);
        return hidden;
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
            Name = _useNativeMode ? "Shikra-Native" : "Shikra-ONNX",
            Description =
                "Shikra: referential dialogue model with coordinate output for grounding.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Shikra";
        m.AdditionalInfo["CoordinateOutput"] = _options.EnableCoordinateOutput.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(Shikra<T>));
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
