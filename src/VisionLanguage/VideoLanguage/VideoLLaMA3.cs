using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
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
/// VideoLLaMA 3: frontier multimodal for image and video.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// VideoLLaMA 3 (Alibaba, 2025) is a frontier multimodal foundation model for both image
/// and video understanding. It builds on the VideoLLaMA series with improved visual encoders,
/// enhanced temporal modeling, and expanded training on large-scale image-video-text datasets
/// for state-of-the-art performance on video comprehension benchmarks.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "VideoLLaMA 3: Frontier Multimodal Foundation Models" (Alibaba, 2025)</item></list></para>
/// <para><b>For Beginners:</b> VideoLLaMA 3 is Alibaba's frontier multimodal model for
/// advanced image and video understanding. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VideoLLaMA 3 model for frontier image and video understanding
/// // with advanced multimodal foundation model capabilities
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new VideoLLaMA3&lt;double&gt;(architecture, new VideoLLaMA3Options());
/// var frames = new List&lt;Tensor&lt;double&gt;&gt;();
/// for (int i = 0; i &lt; 8; i++) frames.Add(Tensor&lt;double&gt;.CreateRandom(3, 224, 224));   // 8 frames, [3, H, W] each
/// Tensor&lt;double&gt; answer = model.GenerateFromVideo(frames, "What happens in this clip?");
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
    "VideoLLaMA 3: Frontier Multimodal Foundation Models for Image and Video Understanding",
    "https://arxiv.org/abs/2501.13106",
    Year = 2025,
    Authors = "Zhang et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, WarmupFraction = 0.03,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Zhang et al. 2025, Sec. 4: a cosine learning rate scheduler with a warmup "
                        + "ratio of 0.03. No learning rate is declared because the paper sets separate "
                        + "rates for the LLM, the projector and the vision encoder, while this model "
                        + "builds a single optimizer over all of them. Recorded but not routed, since a "
                        + "schedule without a peak rate cannot be applied.")]
public partial class VideoLLaMA3<T> : VisionLanguageModelBase<T>, IVideoLanguageModel<T>
{
    private readonly VideoLLaMA3Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public VideoLLaMA3(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        VideoLLaMA3Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new VideoLLaMA3Options();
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

    public VideoLLaMA3(
        NeuralNetworkArchitecture<T> architecture,
        VideoLLaMA3Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new VideoLLaMA3Options();
        Options = _options;
        if (architecture.InputType == InputType.FourDimensional && architecture.InputHeight > 0)
        {
            _options = new VideoLLaMA3Options(_options) { ImageSize = architecture.InputHeight };
            Options = _options;
        }
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this));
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
    /// Generates from a single image using VideoLLaMA 3's any-resolution visual tokenizer: the image's visual tokens,
    /// projected to the LLM width, followed by the embedded prompt, go through the LLM decoder. Token reduction
    /// (the differential frame pruner) applies to video only (Zhang et al. 2025 §3).
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        // Step 1: Any-resolution visual tokenizer
        var encoderOut = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            encoderOut = Layers[i].Forward(encoderOut);

        // Step 2: Tokenize prompt
        Tensor<T>? promptTokens = null;
        if (prompt is not null)
        {
            promptTokens = TokenizeText(prompt);
        }

        // The encoder ends in the MLP projection to the LLM width (the connector); the decoder reads its tokens
        // followed by the embedded prompt.
        var decoderInput = VisualDecoderSequence(encoderOut, promptTokens);

        // Step 3: LLM decoder
        var output = decoderInput;
        for (int i = _encoderLayerEnd; i < Layers.Count; i++)
            output = Layers[i].Forward(output);
        return output;
    }

    /// <summary>
    /// The adaptive spatial merge over a frame's first <paramref name="length"/> features: each adjacent pair whose
    /// simplified cosine (a·b / ((|a| + 1e-8)(|b| + 1e-8))) exceeds <paramref name="threshold"/> becomes their mean.
    /// The scan is sequential (a merge rewrites d + 1 before the next step reads it), so the next read sees the
    /// merged value as stored in T.
    /// </summary>
    internal static void MergeSimilarNeighbours(T[] stored, int length, double threshold)
    {
        var values = ConversionsHelper.ToDoubles<T>(stored);
        var mergedValue = new double[1];
        var merged = new T[1];
        for (int d = 0; d < length - 1; d++)
        {
            double a = values[d];
            double b = values[d + 1];
            double normA = Math.Abs(a) + 1e-8;
            double normB = Math.Abs(b) + 1e-8;
            double sim = (a * b) / (normA * normB);
            if (sim > threshold)
            {
                mergedValue[0] = (a + b) / 2.0;
                ConversionsHelper.FromDoubles<T>(mergedValue, merged);
                stored[d] = merged[0];
                stored[d + 1] = merged[0];
                ConversionsHelper.ToDoubles<T>(merged, mergedValue);
                values[d + 1] = mergedValue[0];
            }
        }
    }

    /// <summary>
    /// Generates output from video frames using VideoLLaMA 3's adaptive spatial-temporal token
    /// merging. Per the paper (Alibaba 2025), the any-resolution visual tokenizer processes
    /// each frame at native resolution, then adaptive token merging reduces redundancy in both
    /// spatial and temporal dimensions. Spatially similar tokens within each frame are merged
    /// using bipartite soft matching, then temporally similar tokens across frames are merged
    /// based on cosine similarity thresholds. This produces a compact representation that
    /// preserves the most informative visual tokens.
    /// </summary>
    public Tensor<T> GenerateFromVideo(IReadOnlyList<Tensor<T>> frames, string? prompt = null)
    {
        ThrowIfDisposed();
        int count = Math.Min(frames.Count, _options.MaxFrames);
        if (count == 0)
            throw new ArgumentException("At least one frame is required.", nameof(frames));

        // Step 1: Encode each frame through any-resolution visual tokenizer
        var frameFeatures = new Tensor<T>[count];
        for (int f = 0; f < count; f++)
            frameFeatures[f] = EncodeImage(frames[f]);

        int dim = frameFeatures[0].Length;

        // Step 2: Adaptive spatial token merging within each frame
        // Merge adjacent features with high similarity (bipartite soft matching)
        double spatialMergeThreshold = 0.85; // Cosine similarity threshold for merging
        for (int f = 0; f < count; f++)
        {
            var stored = frameFeatures[f].ToArray();
            MergeSimilarNeighbours(stored, dim, spatialMergeThreshold);
            frameFeatures[f] = new Tensor<T>(stored, frameFeatures[f]._shape);
        }

        // Step 3: Adaptive temporal token merging across frames
        // For each spatial position, merge temporally similar tokens
        double temporalMergeThreshold = 0.9;
        var engine = Engine;
        var stacked = StackLeading(frameFeatures, count, dim);
        var merged = engine.ReduceSum(engine.TensorSlice(stacked, [0, 0], [1, dim]), [0], false);
        if (count > 1)
        {
            // Frame f (f >= 1) adds x when it is similar to frame f - 1 (sim > threshold), else 1.5 x
            // to boost novel temporal information; sim = (x * prev) / ((|x| + 1e-8) (|prev| + 1e-8)).
            var current = engine.TensorSlice(stacked, [1, 0], [count - 1, dim]);
            var prev = engine.TensorSlice(stacked, [0, 0], [count - 1, dim]);
            T eps = NumOps.FromDouble(1e-8);
            var sim = engine.TensorDivide(
                engine.TensorMultiply(current, prev),
                engine.TensorMultiply(engine.TensorAddScalar(engine.TensorAbs(current), eps), engine.TensorAddScalar(engine.TensorAbs(prev), eps)));
            var factor = engine.TensorWhere(
                engine.TensorGreaterThan(sim, NumOps.FromDouble(temporalMergeThreshold)),
                Tensor<T>.CreateDefault([count - 1, dim], NumOps.One),
                Tensor<T>.CreateDefault([count - 1, dim], NumOps.FromDouble(1.5)));
            merged = engine.TensorAdd(merged, engine.ReduceSum(engine.TensorMultiply(current, factor), [0], false));
        }
        merged = engine.TensorDivideScalar(merged, NumOps.FromDouble(count));

        // Step 4: Decode through LLM layers
        // The decoder reads the pooled visual features as decoder-width tokens, followed by the embedded prompt.
        var output = VisualDecoderSequence(merged, prompt is null ? null : TokenizeText(prompt));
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
                LayerHelper<T>.CreateDefaultVideoTemporalVLMLayers(
                    _options.VisionDim,
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    2,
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
        // Encoder/decoder boundary mirrors the layer layout produced by
        // LayerHelper<T>.CreateDefaultVideoTemporalVLMLayers:
        //   PatchEmbedding(1) + InitialNorm(1)
        //   + (NumVisionLayers blocks × lpb layers/block)   ← vision encoder
        //   + (2 temporal blocks × lpb layers/block)        ← temporal encoder
        //   + ProjectionMLP(2)                              ← end of encoder
        //   + (NumDecoderLayers blocks × lpb layers/block)  ← LLM decoder
        // lpb (layers-per-block) is 5 (Norm+Attn+Norm+FFN1+FFN2) or 6 with dropout.
        const int patchEmbedLayers = 1;
        const int initialNormLayer = 1;
        const int temporalBlocks = 2;
        const int projectionLayers = 2;
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        _encoderLayerEnd =
            patchEmbedLayers
            + initialNormLayer
            + (_options.NumVisionLayers * lpb)
            + (temporalBlocks * lpb)
            + projectionLayers;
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
            Name = _useNativeMode ? "VideoLLaMA3-Native" : "VideoLLaMA3-ONNX",
            Description = "VideoLLaMA 3: frontier multimodal for image and video.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "VideoLLaMA3";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(VideoLLaMA3<T>));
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
