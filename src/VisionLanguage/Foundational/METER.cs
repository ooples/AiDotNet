using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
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
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Foundational;

/// <summary>
/// METER (Multimodal End-to-end TransformER) with systematic VLP component study.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// METER (Dou et al., CVPR 2022) is a systematic study of vision-language pre-training components.
/// It uses a CLIP ViT vision encoder and RoBERTa text encoder connected by co-attention transformer
/// fusion layers, providing an optimized combination of architecture choices for VLP.
/// </para>
/// <para>The network follows the authors' code (zdou0830/METER, <c>meter_module.py</c> and <c>bert_model.py</c>):</para>
/// <list type="bullet">
/// <item>The image encoder is CLIP's ViT with 16-pixel patches: a bias-free patch convolution, a class token, positions
/// learned for an <c>ImageSize / 16</c> grid (resized bicubically for other inputs), <c>ln_pre</c>, pre-norm blocks with
/// QuickGELU, and <c>ln_post</c> on every token. METER takes the tokens, not CLIP's projection, and its CLIP builds one
/// block fewer than the checkpoint has (11 of ViT-B/16's 12), which <c>METEROptions.NumVisionLayers</c> defaults to.</item>
/// <item>The text encoder is a BERT-style encoder: word embeddings for <c>VocabSize</c> tokens, positions for
/// <c>MaxSequenceLength</c> tokens, a LayerNorm, then post-norm blocks with exact GELU.</item>
/// <item>Linear maps take each stream to the fusion width, where a token-type embedding marks text (0) and image
/// (1).</item>
/// <item>With <see cref="FusionType.CoAttention"/> (the paper's default), each of the <c>NumFusionLayers</c> layers has
/// a <c>BertCrossLayer</c> per stream: self-attention, attention to the other stream's input to the layer, and a
/// feed-forward block, each with Add and LayerNorm. With <see cref="FusionType.SingleStream"/> (the paper's merged
/// attention, Sec. 3.3) the two streams are concatenated and run through <c>NumFusionLayers</c> post-norm blocks.</item>
/// <item>A pooler (Linear and tanh on the first token) per stream; the output is the text and image pooled features
/// concatenated, <c>[2 * FusionDim]</c>.</item>
/// </list>
/// <para>Predict runs an image with an empty caption. Dropout is applied after the embeddings and each output
/// projection, as in BERT; BERT's dropout on the attention probabilities is not applied.</para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "An Empirical Study of Training End-to-End Vision-and-Language Transformers" (Dou et al., CVPR 2022)</item></list></para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 1536);
/// var model = new METER&lt;float&gt;(architecture, new METEROptions());
/// var fused = model.FuseImageText(image, "two dogs on a beach");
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
    "An Empirical Study of Training End-to-End Vision-and-Language Transformers",
    "https://arxiv.org/abs/2111.02387",
    Year = 2022,
    Authors = "Dou et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, WeightDecay = 0.01, ReferenceBatchSize = 4096,
                WarmupFraction = 0.1, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear,
                Source = "Dou et al. 2022, Sec. 4 and the authors' config.py (task_mlm_itm_clip_bert): AdamW at 1e-5 with "
                        + "weight decay 0.01, batch 4096, 100k steps, a warm-up over the first 10 percent and a linear "
                        + "decay to 0. The paper's 5x rate for the cross-modal layers and the heads (lr_mult_cross_modal, "
                        + "lr_mult_head) is not applied: the model trains with one rate.")]
public partial class METER<T> : VisionLanguageModelBase<T>, IVisionLanguageFusionModel<T>
{
    /// <summary>The patch side of CLIP ViT-B/16, METER's best image encoder (Table 2).</summary>
    private const int PatchSize = 16;

    private readonly METEROptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer? _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;
    private Network? _network;

    /// <summary>A BERT attention block (<c>BertAttention</c>): attention, output projection, Add and LayerNorm.</summary>
    internal sealed class Attention
    {
        internal Attention(OpenVocabLayerFactory<T> f, int width)
        {
            Query = f.Linear(width, width);
            Key = f.Linear(width, width);
            Value = f.Linear(width, width);
            Output = f.Linear(width, width);
            Norm = f.LayerNorm(width, 1e-12);
        }

        internal DenseLayer<T> Query { get; }
        internal DenseLayer<T> Key { get; }
        internal DenseLayer<T> Value { get; }
        internal DenseLayer<T> Output { get; }
        internal LayerNormalizationLayer<T> Norm { get; }

        /// <summary><c>LayerNorm(x + dropout(W_o attention(W_q x, W_k c, W_v c)))</c>.</summary>
        internal Tensor<T> Run(Tensor<T> x, Tensor<T> context, int heads, LayerBase<T> dropout)
        {
            var attended = OpenVocabOps.Attention(OpenVocabOps.Rows(Query, x), OpenVocabOps.Rows(Key, context),
                OpenVocabOps.Rows(Value, context), heads);
            var projected = dropout.Forward(OpenVocabOps.Rows(Output, attended));
            return OpenVocabOps.Rows(Norm, AiDotNetEngine.Current.TensorAdd(x, projected));
        }
    }

    /// <summary>A BERT feed-forward block (<c>BertIntermediate</c> and <c>BertOutput</c>).</summary>
    internal sealed class FeedForward
    {
        internal FeedForward(OpenVocabLayerFactory<T> f, int width)
        {
            Intermediate = f.Linear(width, 4 * width);
            Output = f.Linear(4 * width, width);
            Norm = f.LayerNorm(width, 1e-12);
        }

        internal DenseLayer<T> Intermediate { get; }
        internal DenseLayer<T> Output { get; }
        internal LayerNormalizationLayer<T> Norm { get; }

        /// <summary><c>LayerNorm(x + dropout(W_2 gelu(W_1 x)))</c>.</summary>
        internal Tensor<T> Run(Tensor<T> x, LayerBase<T> dropout)
        {
            var hidden = OpenVocabOps.Gelu(OpenVocabOps.Rows(Intermediate, x));
            var projected = dropout.Forward(OpenVocabOps.Rows(Output, hidden));
            return OpenVocabOps.Rows(Norm, AiDotNetEngine.Current.TensorAdd(x, projected));
        }
    }

    /// <summary>A post-norm encoder block: self-attention, then the feed-forward block.</summary>
    internal sealed class EncoderBlock
    {
        internal EncoderBlock(OpenVocabLayerFactory<T> f, int width)
        {
            SelfAttention = new Attention(f, width);
            FeedForward = new FeedForward(f, width);
        }

        internal Attention SelfAttention { get; }
        internal FeedForward FeedForward { get; }

        internal Tensor<T> Run(Tensor<T> x, int heads, LayerBase<T> dropout)
            => FeedForward.Run(SelfAttention.Run(x, x, heads, dropout), dropout);
    }

    /// <summary>METER's <c>BertCrossLayer</c>: self-attention, attention to the other stream, the feed-forward block.</summary>
    internal sealed class CrossBlock
    {
        internal CrossBlock(OpenVocabLayerFactory<T> f, int width)
        {
            SelfAttention = new Attention(f, width);
            CrossAttention = new Attention(f, width);
            FeedForward = new FeedForward(f, width);
        }

        internal Attention SelfAttention { get; }
        internal Attention CrossAttention { get; }
        internal FeedForward FeedForward { get; }

        internal Tensor<T> Run(Tensor<T> x, Tensor<T> other, int heads, LayerBase<T> dropout)
        {
            var attended = SelfAttention.Run(x, x, heads, dropout);
            return FeedForward.Run(CrossAttention.Run(attended, other, heads, dropout), dropout);
        }
    }

    /// <summary>Every part of the native network, in the order its layers are registered.</summary>
    internal sealed class Network
    {
        internal Network(IEngine engine, List<LayerBase<T>> layers, METEROptions o, Random random)
        {
            var f = new OpenVocabLayerFactory<T>(engine, layers, random);
            var visionLayers = new List<LayerBase<T>>();
            Vision = new ClipVisionTransformer<T>(new OpenVocabLayerFactory<T>(engine, visionLayers, random),
                new ClipVisionTransformerConfiguration
                {
                    PatchSize = PatchSize, Width = o.VisionDim, Layers = o.NumVisionLayers, Heads = o.NumHeads, OutputDim = 1,
                    PositionGrid = o.ImageSize / PatchSize,
                });
            // METER reads CLIP's tokens after ln_post; CLIP's projection to the joint space is not part of it.
            foreach (var layer in visionLayers)
                if (!ReferenceEquals(layer, Vision.Projection)) layers.Add(layer);

            WordEmbeddings = f.Add(new EmbeddingLayer<T>(o.VocabSize, o.TextDim));
            TextPositions = f.Table(o.MaxSequenceLength * o.TextDim, f.Normal(0.02));
            TextEmbeddingNorm = f.LayerNorm(o.TextDim, 1e-12);
            for (int i = 0; i < o.NumTextLayers; i++) TextBlocks.Add(new EncoderBlock(f, o.TextDim));

            TextTransform = f.Linear(o.TextDim, o.FusionDim);
            ImageTransform = f.Linear(o.VisionDim, o.FusionDim);
            TokenTypes = f.Table(2 * o.FusionDim, f.Normal(0.02));
            for (int i = 0; i < o.NumFusionLayers; i++)
            {
                if (o.FusionType == FusionType.CoAttention)
                {
                    TextFusion.Add(new CrossBlock(f, o.FusionDim));
                    ImageFusion.Add(new CrossBlock(f, o.FusionDim));
                }
                else
                {
                    MergedFusion.Add(new EncoderBlock(f, o.FusionDim));
                }
            }

            TextPooler = f.Linear(o.FusionDim, o.FusionDim);
            ImagePooler = f.Linear(o.FusionDim, o.FusionDim);
            Dropout = f.Add(new DropoutLayer<T>(o.DropoutRate));
        }

        internal ClipVisionTransformer<T> Vision { get; }
        internal EmbeddingLayer<T> WordEmbeddings { get; }
        internal BiasFreeLinearLayer<T> TextPositions { get; }
        internal LayerNormalizationLayer<T> TextEmbeddingNorm { get; }
        internal List<EncoderBlock> TextBlocks { get; } = new();
        internal DenseLayer<T> TextTransform { get; }
        internal DenseLayer<T> ImageTransform { get; }
        internal BiasFreeLinearLayer<T> TokenTypes { get; }
        internal List<CrossBlock> TextFusion { get; } = new();
        internal List<CrossBlock> ImageFusion { get; } = new();
        internal List<EncoderBlock> MergedFusion { get; } = new();
        internal DenseLayer<T> TextPooler { get; }
        internal DenseLayer<T> ImagePooler { get; }
        internal DropoutLayer<T> Dropout { get; }
    }

    public METER(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        METEROptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new METEROptions();
        Options = _options;
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.FusionDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    public METER(
        NeuralNetworkArchitecture<T> architecture,
        METEROptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new METEROptions();
        Options = _options;
        Validate(_options);
        _useNativeMode = true;
        // The rate and decay set in the options win over the paper's; an optimizer passed in wins over both.
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? throw new InvalidOperationException("METER declares its paper recipe.");
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.FusionDim;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        InitializeLayers();
    }

    private static void Validate(METEROptions o)
    {
        if (o.ImageSize < PatchSize || o.ImageSize % PatchSize != 0)
            throw new ArgumentException($"ImageSize ({o.ImageSize}) must be a positive multiple of the {PatchSize}-pixel patch.", nameof(o.ImageSize));
        if (o.NumHeads <= 0 || o.VisionDim <= 0 || o.TextDim <= 0 || o.FusionDim <= 0
            || o.VisionDim % o.NumHeads != 0 || o.TextDim % o.NumHeads != 0 || o.FusionDim % o.NumHeads != 0)
            throw new ArgumentException("VisionDim, TextDim and FusionDim must be positive multiples of NumHeads.", nameof(o.NumHeads));
        if (o.NumVisionLayers < 1 || o.NumTextLayers < 0 || o.NumFusionLayers < 0)
            throw new ArgumentException("METER needs at least one image block and no negative layer counts.", nameof(o.NumVisionLayers));
        if (o.VocabSize < 1 || o.MaxSequenceLength < 1)
            throw new ArgumentException("VocabSize and MaxSequenceLength must be positive.", nameof(o.VocabSize));
        if (o.FusionType is not (FusionType.CoAttention or FusionType.SingleStream))
            throw new ArgumentException(
                $"METER fuses by co-attention or by merged attention (SingleStream); {o.FusionType} is not one of its designs.",
                nameof(o.FusionType));
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.FusionDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int FusionEmbeddingDim => _options.FusionDim;
    /// <summary>The most text tokens the model reads.</summary>
    public int MaxSequenceLength => _options.MaxSequenceLength;

    internal Network Parts => _network ?? throw new InvalidOperationException("METER has no native network in ONNX mode.");

    /// <summary>The image's class token after the image encoder and the map to the fusion width, L2-normalized.</summary>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        bool batched = p.Rank == 4;
        var x = batched ? p : WithBatch(p);
        var tokens = ImageTokens(x);
        int b = tokens.Shape[0], width = tokens.Shape[2];
        var cls = Engine.Reshape(Engine.TensorSlice(tokens, new[] { 0, 0, 0 }, new[] { b, 1, width }), new[] { b, width });
        var embedding = L2Normalize(batched ? cls : Engine.Reshape(cls, new[] { width }));
        return embedding;
    }

    /// <summary>The pooled text and image features after fusion, concatenated: <c>[2 * FusionDim]</c>.</summary>
    public Tensor<T> FuseImageText(Tensor<T> image, string text)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);
        bool batched = p.Rank == 4;
        var x = batched ? p : WithBatch(p);
        var fused = Fuse(x, TokenIds(text, x.Shape[0])).Pooled;
        return batched ? fused : Engine.Reshape(fused, new[] { fused.Shape[1] });
    }

    /// <summary>The cosine similarity of the pooled text and image features after fusion.</summary>
    public T ComputeMatchingScore(Tensor<T> image, string text)
    {
        if (IsOnnxMode && OnnxModel is not null)
        {
            var imageEmb = EncodeImage(image);
            var ids = Tokenize(text);
            var textTokens = TokenIdsToTensor(ids, ids.Count);
            var textEmb = L2Normalize(OnnxModel.Run(textTokens));
            return CosineSimilarity(imageEmb, textEmb);
        }
        var fused = FuseImageText(image, text);
        int lastDim = fused.Shape[^1];
        int half = lastDim / 2;
        int axis = fused.Rank - 1;
        var textHalf = fused.Slice(axis, 0, half);
        var imageHalf = fused.Slice(axis, half, lastDim);
        return CosineSimilarity(L2Normalize(imageHalf), L2Normalize(textHalf));
    }

    /// <summary>
    /// The image tokens after CLIP's ViT and <c>ln_post</c>, mapped to the fusion width:
    /// <c>[B, 1 + h w, FusionDim]</c>.
    /// </summary>
    private Tensor<T> ImageTokens(Tensor<T> images)
    {
        var parts = Parts;
        var (tokens, _, _) = parts.Vision.Embed(images);
        for (int i = 0; i < parts.Vision.Blocks.Count; i++) tokens = parts.Vision.RunBlock(i, tokens);
        return OpenVocabOps.Rows(parts.ImageTransform, OpenVocabOps.Rows(parts.Vision.PostNorm, tokens));
    }

    /// <summary>The text tokens after the text encoder, mapped to the fusion width: <c>[B, L, FusionDim]</c>.</summary>
    private Tensor<T> TextTokens(Tensor<T> tokenIds)
    {
        var parts = Parts;
        int b = tokenIds.Shape[0], length = tokenIds.Shape[1], width = _options.TextDim;
        var words = parts.WordEmbeddings.Forward(tokenIds);
        var positions = Engine.TensorSlice(OpenVocabOps.Table(parts.TextPositions, _options.MaxSequenceLength, width),
            new[] { 0, 0 }, new[] { length, width });
        var text = OpenVocabOps.AddBroadcast(Engine.Reshape(words, new[] { b, length, width }),
            Engine.Reshape(positions, new[] { 1, length, width }));
        text = parts.Dropout.Forward(OpenVocabOps.Rows(parts.TextEmbeddingNorm, text));
        foreach (var block in parts.TextBlocks) text = block.Run(text, _options.NumHeads, parts.Dropout);
        return OpenVocabOps.Rows(parts.TextTransform, text);
    }

    /// <summary>
    /// METER's <c>infer</c>: both encoders, the token types, the fusion layers and the poolers. Returns the pooled
    /// features <c>[B, 2 * FusionDim]</c> (text first) and the fused text and image tokens.
    /// </summary>
    internal (Tensor<T> Pooled, Tensor<T> Text, Tensor<T> Image) Fuse(Tensor<T> images, Tensor<T> tokenIds)
    {
        var parts = Parts;
        int width = _options.FusionDim, heads = _options.NumHeads;
        var text = TextTokens(tokenIds);
        var image = ImageTokens(images);
        var types = OpenVocabOps.Table(parts.TokenTypes, 2, width);
        text = OpenVocabOps.AddBroadcast(text, Engine.Reshape(Engine.TensorSlice(types, new[] { 0, 0 }, new[] { 1, width }), new[] { 1, 1, width }));
        image = OpenVocabOps.AddBroadcast(image, Engine.Reshape(Engine.TensorSlice(types, new[] { 1, 0 }, new[] { 1, width }), new[] { 1, 1, width }));

        if (_options.FusionType == FusionType.CoAttention)
        {
            for (int i = 0; i < parts.TextFusion.Count; i++)
            {
                // Both streams attend to the other's input to this layer.
                var nextText = parts.TextFusion[i].Run(text, image, heads, parts.Dropout);
                var nextImage = parts.ImageFusion[i].Run(image, text, heads, parts.Dropout);
                text = nextText;
                image = nextImage;
            }
        }
        else if (parts.MergedFusion.Count > 0)
        {
            int b = text.Shape[0], textLength = text.Shape[1], imageLength = image.Shape[1];
            var joint = Engine.TensorConcatenate(new[] { text, image }, 1);
            foreach (var block in parts.MergedFusion) joint = block.Run(joint, heads, parts.Dropout);
            text = Engine.TensorSlice(joint, new[] { 0, 0, 0 }, new[] { b, textLength, width });
            image = Engine.TensorSlice(joint, new[] { 0, textLength, 0 }, new[] { b, imageLength, width });
        }

        var pooled = Engine.TensorConcatenate(new[] { Pool(parts.TextPooler, text), Pool(parts.ImagePooler, image) }, 1);
        return (pooled, text, image);
    }

    /// <summary>The pooler: Linear and tanh on the first token, <c>[B, FusionDim]</c>.</summary>
    private Tensor<T> Pool(DenseLayer<T> pooler, Tensor<T> tokens)
    {
        int b = tokens.Shape[0], width = tokens.Shape[2];
        var first = Engine.Reshape(Engine.TensorSlice(tokens, new[] { 0, 0, 0 }, new[] { b, 1, width }), new[] { b, width });
        return Engine.TensorTanh(OpenVocabOps.Rows(pooler, first));
    }

    /// <summary>A single <c>[C, H, W]</c> image as a batch of one.</summary>
    private Tensor<T> WithBatch(Tensor<T> image) => Engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });

    private List<int> Tokenize(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var ids = _tokenizer.Encode(text ?? string.Empty).TokenIds;
        var kept = ids.Take(_options.MaxSequenceLength).ToList();
        // An empty caption still has one token for the text pooler to read.
        if (kept.Count == 0) kept.Add(0);
        // The tokenizer always holds its special tokens and single characters, so a small VocabSize can be below its ids.
        int largest = kept.Max();
        if (largest >= _options.VocabSize)
            throw new InvalidOperationException(
                $"The text needs token id {largest}, but METEROptions.VocabSize is {_options.VocabSize}. Use a larger VocabSize.");
        return kept;
    }

    /// <summary>The caption's token ids, repeated for each of <paramref name="batch"/> images: <c>[B, L]</c>.</summary>
    private Tensor<T> TokenIds(string text, int batch)
    {
        var ids = Tokenize(text);
        var values = new double[batch * ids.Count];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < ids.Count; i++) values[b * ids.Count + i] = ids[i];
        return new Tensor<double>(values, new[] { batch, ids.Count }).Cast<T>();
    }

    /// <summary>The pooled features of an image with an empty caption: <c>[B, 2 * FusionDim]</c>.</summary>
    private Tensor<T> Forward(Tensor<T> input)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(input);
        bool batched = p.Rank == 4;
        var x = batched ? p : WithBatch(p);
        var pooled = Fuse(x, TokenIds(string.Empty, x.Shape[0])).Pooled;
        return batched ? pooled : Engine.Reshape(pooled, new[] { pooled.Shape[1] });
    }

    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        return Forward(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode) return base.ForwardForTraining(input);
        MarkTrainingForwardOutsideOwnStep();
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardGpu(Tensor<T> input) => _useNativeMode ? Forward(input) : base.ForwardGpu(input);

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
        // Every layer is built with its sizes.
    }

    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null || !_useNativeMode)
            return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("METER builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new Network(Engine, layers, _options, Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
    }

    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "METER-Native" : "METER-ONNX",
            Description =
                "METER: An Empirical Study of Training End-to-End Vision-and-Language Transformers (Dou et al., CVPR 2022)",
            FeatureCount = 2 * _options.FusionDim,
            Complexity =
                _options.NumVisionLayers
                + _options.NumTextLayers
                + _options.NumFusionLayers,
        };
        m.AdditionalInfo["Architecture"] = "METER";
        m.AdditionalInfo["FusionType"] = _options.FusionType.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(METER<T>));
    }

    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
