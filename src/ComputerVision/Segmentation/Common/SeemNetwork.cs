using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The configuration of the X-Decoder / SEEM network SEEM and BiomedParse share (the reference configs
/// <c>focalt_unicl_lang_v1.yaml</c> and <c>biomedparse_inference.yaml</c>).
/// </summary>
internal sealed record SeemConfiguration
{
    /// <summary>The image height (a multiple of 32).</summary>
    public int ImageHeight { get; init; } = 1024;

    /// <summary>The image width (a multiple of 32).</summary>
    public int ImageWidth { get; init; } = 1024;

    /// <summary>The FocalNet backbone.</summary>
    public FocalNetConfiguration Backbone { get; init; } = FocalNetConfiguration.SeemTiny();

    /// <summary>The pixel decoder's width (<c>CONVS_DIM</c>, 512).</summary>
    public int ConvDim { get; init; } = 512;

    /// <summary>The mask features' width (<c>MASK_DIM</c>, 512).</summary>
    public int MaskDim { get; init; } = 512;

    /// <summary>The pixel decoder's transformer encoder layers on the stride-32 map (<c>TRANSFORMER_ENC_LAYERS</c>, 6).</summary>
    public int EncoderLayers { get; init; } = 6;

    /// <summary>The query width (<c>HIDDEN_DIM</c>, 512).</summary>
    public int HiddenDim { get; init; } = 512;

    /// <summary>The joint visual-semantic width (<c>DIM_PROJ</c>, 512).</summary>
    public int ProjectionDim { get; init; } = 512;

    /// <summary>Learnable object queries (<c>NUM_OBJECT_QUERIES</c>, 101).</summary>
    public int Queries { get; init; } = 101;

    /// <summary>Decoder layers (<c>DEC_LAYERS − 1</c> = 9).</summary>
    public int DecoderLayers { get; init; } = 9;

    /// <summary>Attention heads in the pixel decoder's encoder and the decoder (<c>NHEADS</c>, 8).</summary>
    public int Heads { get; init; } = 8;

    /// <summary>The feed-forward width (<c>DIM_FEEDFORWARD</c>, 2048).</summary>
    public int FeedForwardDim { get; init; } = 2048;

    /// <summary>The spatial memory slots (<c>SPATIAL_MEMORIES</c>, 32).</summary>
    public int SpatialMemories { get; init; } = 32;

    /// <summary>Spatial queries per visual prompt (<c>QUERY_NUMBER</c>, 3).</summary>
    public int SpatialQueries { get; init; } = 3;

    /// <summary>The most prompt points sampled per level (<c>MAX_SPATIAL_LEN</c>, 512).</summary>
    public int MaxSpatialPoints { get; init; } = 512;

    /// <summary>The classes (a background class is added after them).</summary>
    public int Classes { get; init; } = 133;

    /// <summary>The width of a supplied text encoder's embeddings, or null when no encoder is given and the class
    /// embeddings are a learned table. With an encoder, the class names (and <c>"background"</c>) are encoded once and
    /// projected into the joint space by the language encoder's <c>lang_proj</c> <c>[text width, DIM_PROJ]</c>.</summary>
    public int? TextDim { get; init; }

    /// <summary>Whether a text prompt's tokens self-attend with the object queries themselves (BiomedParse's
    /// <c>seem_demo</c> decoder and <c>ATTENTION_ARCH</c>), rather than with a copy of them, the grounding queries (SEEM's
    /// <c>seem_v1</c>).</summary>
    public bool GroundingUsesObjectQueries { get; init; }

    /// <summary>The pixel mean (<c>INPUT.PIXEL_MEAN</c>).</summary>
    public double[] PixelMean { get; init; } = { 123.675, 116.28, 103.53 };

    /// <summary>The pixel standard deviation (<c>INPUT.PIXEL_STD</c>).</summary>
    public double[] PixelStd { get; init; } = { 58.395, 57.12, 57.375 };

    /// <summary>
    /// The configuration a SEEM-family model's options select: <paramref name="preset"/>'s backbone (and the reference's
    /// decoder sizes) unless an option overrides it. <paramref name="channelDimensions"/> are the four backbone stage
    /// widths (each twice the previous); <paramref name="decoderDimension"/> sets the pixel decoder, mask, query and joint
    /// widths together, as the reference configs do (512). <paramref name="dropRate"/> is the backbone's dropout
    /// (<see cref="FocalNetConfiguration.DropRate"/>); <paramref name="classNames"/>, when given, must name every class.
    /// </summary>
    internal static SeemConfiguration ForOptions(FocalNetConfiguration preset, int height, int width, int channels, int classes,
        int[]? channelDimensions, int[]? stageDepths, int? focalLevels, int? decoderDimension, int? queries, int? decoderLayers,
        int? pixelDecoderLayers, int? heads, int? feedForward, int? textDim = null, double dropRate = 0.0,
        IReadOnlyList<string>? classNames = null)
    {
        // A text prompt without an encoder picks the named class's embedding row; a short or long name list would pick
        // the wrong row (or the background), so the count is checked whether or not a text encoder is supplied.
        if (classNames is not null && classNames.Count != classes)
            throw new ArgumentException($"Expected {classes} class names, got {classNames.Count}.", nameof(classNames));
        if (channelDimensions is not null && (channelDimensions.Length != 4 || channelDimensions.Any(w => w < 1)))
            throw new ArgumentException("FocalNet has four positive stage widths.", nameof(channelDimensions));
        if (stageDepths is not null && (stageDepths.Length != 4 || stageDepths.Any(d => d < 1)))
            throw new ArgumentException("FocalNet has four stages of at least one block.", nameof(stageDepths));
        var backbone = preset with
        {
            InputChannels = channels,
            EmbedDim = channelDimensions?[0] ?? preset.EmbedDim,
            // The reference doubles the width per stage; other widths are taken as given.
            StageWidths = channelDimensions is null || Enumerable.Range(1, 3).All(i => channelDimensions[i] == channelDimensions[0] << i)
                ? null : channelDimensions.ToArray(),
            Depths = stageDepths?.ToArray() ?? preset.Depths,
            FocalLevel = focalLevels ?? preset.FocalLevel,
            DropRate = dropRate,
        };
        int dim = decoderDimension ?? 512;
        return new SeemConfiguration
        {
            ImageHeight = (Math.Max(height, 32) + 31) / 32 * 32,
            ImageWidth = (Math.Max(width, 32) + 31) / 32 * 32,
            Backbone = backbone,
            ConvDim = dim,
            MaskDim = dim,
            HiddenDim = dim,
            ProjectionDim = dim,
            Queries = queries ?? 101,
            DecoderLayers = decoderLayers ?? 9,
            EncoderLayers = pixelDecoderLayers ?? 6,
            Heads = heads ?? 8,
            FeedForwardDim = feedForward ?? 2048,
            Classes = classes,
            TextDim = textDim,
        };
    }

    /// <summary>The network's parameters, counted as <see cref="SeemNetwork{T}"/> builds them: the reference's backbone,
    /// pixel decoder and SEEM decoder, then the language side it trains: <c>lang_proj</c> and <c>logit_scale</c> with a
    /// supplied text encoder (whose own weights are the caller's), or the learned class-embedding table and logit scale
    /// without one.</summary>
    public long ParameterCount() => Backbone.ParameterCount() + PixelDecoderParameterCount() + DecoderParameterCount() + LanguageParameterCount();

    /// <summary>The language-side parameters <see cref="SeemNetwork{T}"/> trains (see <see cref="ParameterCount"/>).</summary>
    public long LanguageParameterCount() => (TextDim is int t ? (long)t * ProjectionDim : (Classes + 1L) * ProjectionDim) + 1;

    /// <summary>The pixel decoder's parameters (<c>TransformerEncoderPixelDecoder</c>).</summary>
    public long PixelDecoderParameterCount()
    {
        long cd = ConvDim, f = FeedForwardDim, total = 0;
        for (int s = 0; s < 3; s++) total += Backbone.StageChannels(s) * cd + 2 * cd + cd * cd * 9 + 2 * cd;   // adapter_i, layer_i
        total += Backbone.StageChannels(3) * cd + cd;                                                          // input_proj
        total += EncoderLayers * (4 * cd * cd + 4 * cd + cd * f + f + f * cd + cd + 4 * cd);                 // encoder layers
        total += cd * cd * 9 + 2 * cd;                                                                         // layer_4
        total += cd * MaskDim * 9 + MaskDim;                                                                   // mask_features
        return total;
    }

    /// <summary>The SEEM decoder's parameters (<c>SEEMDecoder</c> without its language encoder).</summary>
    public long DecoderParameterCount()
    {
        long d = HiddenDim, f = FeedForwardDim;
        long total = DecoderLayers * (2 * (4 * d * d + 4 * d + 2 * d) + d * f + f + f * d + d + 2 * d);
        total += 2 * d + 2 * Queries * d + 3 * d;                                                               // decoder_norm, query_feat/embed, level_embed
        if (ConvDim != HiddenDim) total += 3 * (ConvDim * d + d);                                              // input_proj
        total += 2 * (d * d + d) + d * MaskDim + MaskDim;                                                      // mask_embed MLP
        total += d * ProjectionDim;                                                                            // class_embed
        total += 3 * d * d + 2 * SpatialMemories * d + 2 * d;                                                 // spatial embeddings
        return total;
    }
}

/// <summary>
/// The network SEEM (Zou et al. 2023) and BiomedParse (Zhao et al. 2025) share, as the X-Decoder code base builds it
/// (UX-Decoder/Segment-Everything-Everywhere-All-At-Once <c>seem_model_v1</c>, whose code microsoft/BiomedParse reuses):
/// a FocalNet backbone, X-Decoder's transformer-encoder FPN pixel decoder and the SEEM decoder.
/// </summary>
/// <remarks>
/// <para><b>Pixel decoder</b> (<c>TransformerEncoderPixelDecoder</c>): the stride-32 map is projected by a 1×1 convolution and
/// refined by a post-norm transformer encoder (sine positions); a 3×3 convolution, GroupNorm(32) and ReLU follow; the
/// FPN adds 1×1-convolved, GroupNormed laterals of strides 16, 8 and 4 to the nearest-upsampled map, each sum passing a
/// 3×3 convolution, GroupNorm and ReLU; the stride-32, 16 and 8 outputs feed the decoder and a 3×3 convolution of the
/// stride-4 output gives the mask features.</para>
/// <para><b>SEEM decoder</b> (<c>SEEMDecoder</c>): 101 learnable queries pass nine layers of masked cross-attention (round
/// robin over the three scales, each with a learned level embedding and sine positions; a query attends only where its
/// previous mask has <c>sigmoid ≥ 0.5</c>), self-attention and a feed-forward network, all post-norm. Before the first
/// layer and after each, the normed queries give mask embeddings (a 3-layer MLP) dotted with the mask features, and class
/// embeddings (a linear map to the joint space) whose cosine similarity to the class-name embeddings, times
/// <c>exp(logit_scale)</c>, are the class logits. Visual prompts add SEEM's spatial queries: copies of three object
/// queries that self-attend to point tokens sampled from each scale (projected by that scale's
/// <c>mask_sptial_embed</c>, plus a learned positive/negative indicator); the spatial query whose mask embedding best
/// matches the prompt's mean mask feature gives the mask. Text prompts enter as grounding tokens in the joint space that
/// self-attend (and are refined layer by layer) with a copy of the object queries (SEEM) or with the object queries
/// themselves (BiomedParse); the query whose class embedding best matches the prompt's class embedding gives the
/// mask.</para>
/// <para><b>Not built.</b> The language encoder (SEEM's UniCL transformer, BiomedParse's PubMedBERT) and its tokenizer: the
/// class names' embeddings, which the reference computes once per vocabulary and caches, are a learned table
/// <c>[classes + 1, DIM_PROJ]</c> (the last row is the background) or a supplied text encoder's embeddings projected by
/// <c>lang_proj</c>. A supplied encoder gives one pooled embedding per text, so a text prompt is one grounding token (the
/// reference feeds every token of the prompt). Prompt points are subsampled evenly (the reference samples them at
/// random), and the spatial queries copy the object queries at evenly spaced indices (the reference picks them at
/// random).</para>
/// </remarks>
internal sealed class SeemNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "SEEM");

    /// <summary>A post-norm attention sublayer: Q, K, V and output projections and the LayerNorm.</summary>
    internal sealed record AttentionUnit(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output, LayerNormalizationLayer<T> Norm);

    /// <summary>A post-norm feed-forward sublayer.</summary>
    internal sealed record FeedForwardUnit(DenseLayer<T> Fc1, DenseLayer<T> Fc2, LayerNormalizationLayer<T> Norm);

    /// <summary>A convolution and its GroupNorm (detectron2's <c>Conv2d(norm=GN)</c>).</summary>
    internal sealed record ConvNorm(ConvolutionalLayer<T> Conv, GroupNormalizationLayer<T> Norm);

    /// <summary>A decoder layer: masked cross-attention, self-attention, FFN.</summary>
    internal sealed record DecoderLayer(AttentionUnit Cross, AttentionUnit Self, FeedForwardUnit FeedForward);

    /// <summary>A pixel-decoder encoder layer: self-attention, FFN.</summary>
    internal sealed record EncoderLayer(AttentionUnit Self, FeedForwardUnit FeedForward);

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    internal SeemNetwork(IEngine engine, List<LayerBase<T>> layers, SeemConfiguration configuration, Random random)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = Configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ImageHeight <= 0 || c.ImageWidth <= 0 || c.ImageHeight % 32 != 0 || c.ImageWidth % 32 != 0)
            throw new ArgumentException($"SEEM needs image sides that are positive multiples of 32, got {c.ImageHeight}x{c.ImageWidth}.", nameof(configuration));
        if (c.ConvDim % 32 != 0) throw new ArgumentException("The pixel decoder's GroupNorm has 32 groups, so its width must divide by 32.", nameof(configuration));
        if (c.HiddenDim % c.Heads != 0 || c.ConvDim % c.Heads != 0)
            throw new ArgumentException("The head count must divide the pixel decoder's and the decoder's widths.", nameof(configuration));
        if (c.ConvDim % 2 != 0 || c.HiddenDim % 2 != 0) throw new ArgumentException("Sine positions need even widths.", nameof(configuration));
        if (c.Queries < c.SpatialQueries || c.SpatialQueries < 1 || c.DecoderLayers < 1 || c.EncoderLayers < 0 || c.Classes < 1)
            throw new ArgumentException("The decoder needs at least one layer, the spatial queries and one class.", nameof(configuration));
        _constructionEngine = engine;
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T> => (TLayer)Own(layer);
        DenseLayer<T> Linear(int inputs, int outputs, Func<double> weight)
        {
            var layer = Add(new DenseLayer<T>(outputs));
            TorchParameters.Linear(engine, layer, inputs, outputs, weight, () => 0.0);
            return layer;
        }
        Func<double> Xavier(int inputs, int outputs)
        {
            double bound = Math.Sqrt(6.0 / (inputs + outputs));
            return () => (2 * random.NextDouble() - 1) * bound;
        }
        Func<double> Uniform(int fanIn) => () => (2 * random.NextDouble() - 1) / Math.Sqrt(fanIn);
        BiasFreeLinearLayer<T> Table(int count, Func<double> value)
        {
            var holder = Add(new BiasFreeLinearLayer<T>(1, count));
            TorchParameters.Linear(holder, 1, count, value);
            return holder;
        }
        Func<double> TruncNormal(double std) => () => FocalNetBackbone<T>.TruncatedNormal(random, std);
        Func<double> Normal() => () => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        LayerNormalizationLayer<T> Norm(int dim) => Add(new LayerNormalizationLayer<T>(dim, 1e-5));
        AttentionUnit Attention(int dim)
            => new(Linear(dim, dim, Xavier(dim, 3 * dim)), Linear(dim, dim, Xavier(dim, 3 * dim)), Linear(dim, dim, Xavier(dim, 3 * dim)),
                Linear(dim, dim, Xavier(dim, dim)), Norm(dim));
        FeedForwardUnit FeedForward(int dim)
            => new(Linear(dim, c.FeedForwardDim, Xavier(dim, c.FeedForwardDim)), Linear(c.FeedForwardDim, dim, Xavier(c.FeedForwardDim, dim)), Norm(dim));
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, bool bias)
            => Add(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, 1, padding: kernel / 2,
                biasMode: bias ? Enums.BiasMode.Always : Enums.BiasMode.Never));
        ConvNorm ConvGn(int inputs, int outputs, int kernel) => new(Conv(inputs, outputs, kernel, bias: false), Add(new GroupNormalizationLayer<T>(32, outputs, 1e-5)));

        Backbone = new FocalNetBackbone<T>(engine, Own, c.Backbone, random);

        int cd = c.ConvDim;
        for (int s = 0; s < 3; s++)
        {
            Laterals.Add(ConvGn(c.Backbone.StageChannels(s), cd, 1));
            Outputs.Add(ConvGn(cd, cd, 3));
        }
        InputProjection = Conv(c.Backbone.StageChannels(3), cd, 1, bias: true);
        for (int i = 0; i < c.EncoderLayers; i++) EncoderLayers.Add(new EncoderLayer(Attention(cd), FeedForward(cd)));
        TopOutput = ConvGn(cd, cd, 3);
        MaskFeatures = Conv(cd, c.MaskDim, 3, bias: true);

        int d = c.HiddenDim;
        for (int i = 0; i < c.DecoderLayers; i++) DecoderLayers.Add(new DecoderLayer(Attention(d), Attention(d), FeedForward(d)));
        DecoderNorm = Norm(d);
        QueryFeatures = Table(c.Queries * d, Normal());
        QueryEmbeddings = Table(c.Queries * d, Normal());
        LevelEmbeddings = Table(3 * d, Normal());
        if (cd != d) for (int l = 0; l < 3; l++) InputProjections.Add(Conv(cd, d, 1, bias: true));
        MaskEmbed = new[] { Linear(d, d, Uniform(d)), Linear(d, d, Uniform(d)), Linear(d, c.MaskDim, Uniform(d)) };
        ClassEmbed = Add(new BiasFreeLinearLayer<T>(d, c.ProjectionDim));
        TorchParameters.Linear(ClassEmbed, d, c.ProjectionDim, TruncNormal(0.02));
        for (int l = 0; l < 3; l++)
        {
            var spatial = Add(new BiasFreeLinearLayer<T>(d, d));
            TorchParameters.Linear(spatial, d, d, TruncNormal(0.02));
            MaskSpatialEmbed.Add(spatial);
        }
        SpatialEmbed = Table(c.SpatialMemories * d, Normal());
        SpatialFeatured = Table(c.SpatialMemories * d, Normal());
        PositiveNegative = Table(2 * d, Normal());
        if (c.TextDim is int textDim)
        {
            if (textDim < 1) throw new ArgumentException("The text encoder's width must be positive.", nameof(configuration));
            // lang_proj: trunc_normal_(std=0.02), as LanguageEncoder initializes it.
            LanguageProjection = Add(new BiasFreeLinearLayer<T>(textDim, c.ProjectionDim));
            TorchParameters.Linear(LanguageProjection, textDim, c.ProjectionDim, TruncNormal(0.02));
        }
        else
        {
            ClassText = Table((c.Classes + 1) * c.ProjectionDim, Normal());
        }
        LogitScale = Table(1, () => 1.0);
    }

    internal SeemConfiguration Configuration { get; }
    internal FocalNetBackbone<T> Backbone { get; }
    internal List<ConvNorm> Laterals { get; } = new();
    internal List<ConvNorm> Outputs { get; } = new();
    internal ConvolutionalLayer<T> InputProjection { get; }
    internal List<EncoderLayer> EncoderLayers { get; } = new();
    internal ConvNorm TopOutput { get; }
    internal ConvolutionalLayer<T> MaskFeatures { get; }
    internal List<DecoderLayer> DecoderLayers { get; } = new();
    internal LayerNormalizationLayer<T> DecoderNorm { get; }
    internal BiasFreeLinearLayer<T> QueryFeatures { get; }
    internal BiasFreeLinearLayer<T> QueryEmbeddings { get; }
    internal BiasFreeLinearLayer<T> LevelEmbeddings { get; }
    internal List<ConvolutionalLayer<T>> InputProjections { get; } = new();
    internal DenseLayer<T>[] MaskEmbed { get; }
    internal BiasFreeLinearLayer<T> ClassEmbed { get; }
    internal List<BiasFreeLinearLayer<T>> MaskSpatialEmbed { get; } = new();
    internal BiasFreeLinearLayer<T> SpatialEmbed { get; }
    internal BiasFreeLinearLayer<T> SpatialFeatured { get; }
    internal BiasFreeLinearLayer<T> PositiveNegative { get; }

    /// <summary>The class names' embeddings in the joint space, the background last (the language encoder's cached
    /// <c>default_text_embeddings</c>).</summary>
    internal BiasFreeLinearLayer<T>? ClassText { get; }

    /// <summary>The language encoder's <c>lang_proj</c> from a supplied text encoder's width to the joint space (null
    /// without an encoder).</summary>
    internal BiasFreeLinearLayer<T>? LanguageProjection { get; }

    private Tensor<T>? _vocabulary;

    /// <summary>
    /// Loads a SEEM / BiomedParse state dict as the reference names it: <c>backbone.*</c> (FocalNet),
    /// <c>sem_seg_head.pixel_decoder.*</c> and <c>sem_seg_head.predictor.*</c> (the SEEM decoder, with the language
    /// encoder's <c>logit_scale</c> and, with a text encoder, <c>lang_proj</c>). Without a text encoder the class-name
    /// table is read from <c>sem_seg_head.predictor.lang_encoder.default_text_embeddings</c> <c>[classes + 1, DIM_PROJ]</c>
    /// when the source has it (the reference computes and caches it from the class names).
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        Backbone.LoadTorchWeights(source, "backbone.");
        void Conv(ConvolutionalLayer<T> conv, string name, int outputs, int inputs, int kernel, bool bias)
            => TorchParameters.Conv2d(conv, source, name + ".weight", new[] { outputs, inputs, kernel, kernel }, bias ? name + ".bias" : null);
        void Norm(LayerNormalizationLayer<T> norm, string name)
            => TorchParameters.LayerNorm(_engine, norm, source, name + ".weight", name + ".bias");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");
        void ConvGn(ConvNorm unit, string name, int inputs, int kernel)
        {
            Conv(unit.Conv, name, c.ConvDim, inputs, kernel, bias: false);
            unit.Norm.LoadAffine(source, name + ".norm.weight", name + ".norm.bias");
        }
        void Attention(AttentionUnit unit, string name, int dim)
        {
            // nn.MultiheadAttention stacks the Q, K and V projections in in_proj_weight [3D, D].
            var weight = source.Read(name + ".in_proj_weight", new[] { 3 * dim, dim });
            var bias = source.Read(name + ".in_proj_bias", new[] { 3 * dim });
            var projections = new[] { unit.Query, unit.Key, unit.Value };
            for (int j = 0; j < 3; j++)
                TorchParameters.Linear(_engine, projections[j], dim, dim, weight.Skip(j * dim * dim).Take(dim * dim).ToArray(),
                    bias.Skip(j * dim).Take(dim).ToArray());
            Linear(unit.Output, name + ".out_proj", dim, dim);
        }
        void Ffn(FeedForwardUnit unit, string name, int dim)
        {
            Linear(unit.Fc1, name + ".linear1", dim, c.FeedForwardDim);
            Linear(unit.Fc2, name + ".linear2", c.FeedForwardDim, dim);
        }
        void Table(BiasFreeLinearLayer<T> holder, string name, int rows, int columns)
            => TorchParameters.Linear(holder, 1, rows * columns, source, name, new[] { rows, columns });

        const string pixel = "sem_seg_head.pixel_decoder.";
        int cd = c.ConvDim;
        for (int s = 0; s < 3; s++)
        {
            ConvGn(Laterals[s], $"{pixel}adapter_{s + 1}", c.Backbone.StageChannels(s), 1);
            ConvGn(Outputs[s], $"{pixel}layer_{s + 1}", cd, 3);
        }
        Conv(InputProjection, pixel + "input_proj", cd, c.Backbone.StageChannels(3), 1, bias: true);
        for (int i = 0; i < EncoderLayers.Count; i++)
        {
            string p = $"{pixel}transformer.encoder.layers.{i}.";
            Attention(EncoderLayers[i].Self, p + "self_attn", cd);
            Norm(EncoderLayers[i].Self.Norm, p + "norm1");
            Ffn(EncoderLayers[i].FeedForward, p.TrimEnd('.'), cd);
            Norm(EncoderLayers[i].FeedForward.Norm, p + "norm2");
        }
        ConvGn(TopOutput, pixel + "layer_4", cd, 3);
        Conv(MaskFeatures, pixel + "mask_features", c.MaskDim, cd, 3, bias: true);

        const string head = "sem_seg_head.predictor.";
        int d = c.HiddenDim;
        for (int i = 0; i < DecoderLayers.Count; i++)
        {
            string cross = $"{head}transformer_cross_attention_layers.{i}", self = $"{head}transformer_self_attention_layers.{i}";
            string ffn = $"{head}transformer_ffn_layers.{i}";
            Attention(DecoderLayers[i].Cross, cross + ".multihead_attn", d);
            Norm(DecoderLayers[i].Cross.Norm, cross + ".norm");
            Attention(DecoderLayers[i].Self, self + ".self_attn", d);
            Norm(DecoderLayers[i].Self.Norm, self + ".norm");
            Ffn(DecoderLayers[i].FeedForward, ffn, d);
            Norm(DecoderLayers[i].FeedForward.Norm, ffn + ".norm");
        }
        Norm(DecoderNorm, head + "decoder_norm");
        Table(QueryFeatures, head + "query_feat.weight", c.Queries, d);
        Table(QueryEmbeddings, head + "query_embed.weight", c.Queries, d);
        Table(LevelEmbeddings, head + "level_embed.weight", 3, d);
        for (int l = 0; l < InputProjections.Count; l++) Conv(InputProjections[l], $"{head}input_proj.{l}", d, cd, 1, bias: true);
        Linear(MaskEmbed[0], head + "mask_embed.layers.0", d, d);
        Linear(MaskEmbed[1], head + "mask_embed.layers.1", d, d);
        Linear(MaskEmbed[2], head + "mask_embed.layers.2", d, c.MaskDim);
        // class_embed, mask_sptial_embed and lang_proj multiply from the right (x @ W): stored [in, out], as the layers hold them.
        TorchParameters.Parameters(ClassEmbed, source, head + "class_embed", new[] { d, c.ProjectionDim });
        for (int l = 0; l < 3; l++) TorchParameters.Parameters(MaskSpatialEmbed[l], source, $"{head}mask_sptial_embed.{l}", new[] { d, d });
        Table(SpatialEmbed, head + "spatial_embed.weight", c.SpatialMemories, d);
        Table(SpatialFeatured, head + "spatial_featured.weight", c.SpatialMemories, d);
        Table(PositiveNegative, head + "pn_indicator.weight", 2, d);
        TorchParameters.Linear(LogitScale, 1, 1, source, head + "lang_encoder.logit_scale", Array.Empty<int>());
        if (LanguageProjection is not null && c.TextDim is int textDim)
            TorchParameters.Parameters(LanguageProjection, source, head + "lang_encoder.lang_proj", new[] { textDim, c.ProjectionDim });
        const string classText = head + "lang_encoder.default_text_embeddings";
        if (ClassText is not null && source.Contains(classText)) Table(ClassText, classText, c.Classes + 1, c.ProjectionDim);
    }

    /// <summary>
    /// Sets the class names' text embeddings <c>[classes + 1, text width]</c> (the background last) a supplied text encoder
    /// produced; the network projects them by <see cref="LanguageProjection"/> on every forward.
    /// </summary>
    internal void SetVocabulary(Tensor<T> embeddings)
    {
        var c = Configuration;
        if (LanguageProjection is null) throw new InvalidOperationException("This network was built without a text encoder.");
        if (embeddings.Rank != 2 || embeddings.Shape[0] != c.Classes + 1 || embeddings.Shape[1] != c.TextDim)
            throw new ArgumentException($"Expected class text embeddings [{c.Classes + 1}, {c.TextDim}].", nameof(embeddings));
        _vocabulary = embeddings;
    }

    /// <summary>
    /// Encodes the class names and <c>"background"</c> (which SEEM's semantic vocabulary appends) with a supplied text
    /// encoder and sets them as the vocabulary. The embeddings are normalized first; the joint-space cosine is unchanged by
    /// that because <c>lang_proj</c> is linear.
    /// </summary>
    internal void EncodeVocabulary(AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T> encoder, IReadOnlyList<string>? classNames)
    {
        int k = Configuration.Classes;
        if (classNames is not null && classNames.Count != k)
            throw new ArgumentException($"Expected {k} class names, got {classNames.Count}.", nameof(classNames));
        var names = (classNames ?? Enumerable.Range(0, k).Select(i => $"class {i}").ToList()).Concat(new[] { "background" }).ToList();
        SetVocabulary(TextEmbeddingClassifier.EncodeNormalized(encoder, names));
    }

    /// <summary>A text prompt's embedding projected into the joint space <c>[1, DIM_PROJ]</c>.</summary>
    internal Tensor<T> EncodePrompt(AiDotNet.VisionLanguage.Interfaces.ITextEncoder<T> encoder, string text)
        => ProjectText(TextEmbeddingClassifier.EncodeNormalized(encoder, new[] { text }));

    /// <summary>Class <paramref name="k"/>'s embedding in the joint space <c>[1, DIM_PROJ]</c> (the background is
    /// <c>classes</c>).</summary>
    internal Tensor<T> ClassEmbedding(int k)
        => _engine.TensorSlice(ClassEmbeddings(), new[] { k, 0 }, new[] { 1, Configuration.ProjectionDim });

    /// <summary>
    /// The mask <c>[h, w]</c> of the query that best matches one prompt (the reference's arg-max over the grounding
    /// logits <c>[1, N, 1]</c>) for one image.
    /// </summary>
    internal Tensor<T> BestQueryMask(Prediction prediction, Tensor<T> logits, int h, int w)
    {
        var scores = logits.Contiguous().Cast<double>().ToArray();
        int best = 0;
        for (int i = 1; i < scores.Length; i++) if (scores[i] > scores[best]) best = i;
        var masks = prediction.MaskLogits;
        var mask = _engine.TensorSlice(masks, new[] { 0, best, 0, 0 }, new[] { 1, 1, masks.Shape[2], masks.Shape[3] });
        return _engine.Reshape(Upsampled(mask, h, w), new[] { h, w });
    }

    /// <summary>Text embeddings <c>[T, text width]</c> projected into the joint space <c>[T, DIM_PROJ]</c>.</summary>
    internal Tensor<T> ProjectText(Tensor<T> embeddings)
        => LanguageProjection is null
            ? throw new InvalidOperationException("This network was built without a text encoder.")
            : LanguageProjection.Forward(embeddings);

    /// <summary>The class embeddings in the joint space <c>[classes + 1, DIM_PROJ]</c>.</summary>
    private Tensor<T> ClassEmbeddings()
    {
        var c = Configuration;
        if (ClassText is not null) return _engine.Reshape(Value(ClassText), new[] { c.Classes + 1, c.ProjectionDim });
        return ProjectText(_vocabulary ?? throw new InvalidOperationException("The class names have not been encoded."));
    }

    /// <summary>
    /// The grounding score of one image's queries (<see cref="DecodeGrounding"/>) against a prompt's class embedding
    /// <c>[1, DIM_PROJ]</c>, as the reference's grounding inference computes it (<c>vl_similarity</c> of the queries'
    /// class embeddings and the prompt's, each divided by its norm plus 1e-7, times <c>exp(logit_scale)</c>): <c>[N, 1]</c>.
    /// </summary>
    internal Tensor<T> GroundingSimilarity(Prediction grounding, Tensor<T> classEmbedding)
    {
        int n = grounding.QueryEmbeddings.Shape[1], p = grounding.QueryEmbeddings.Shape[2];
        if (grounding.QueryEmbeddings.Shape[0] != 1) throw new ArgumentException("A prompt is grounded in one image.", nameof(grounding));
        var queries = NormalizeRows(_engine.Reshape(grounding.QueryEmbeddings, new[] { n, p }));
        var prompt = NormalizeRows(_engine.Reshape(classEmbedding, new[] { 1, p }));
        var similarity = _engine.TensorMatMul(queries, _engine.TensorTranspose(prompt));                         // [N, 1]
        var scale = _engine.TensorExp(Value(LogitScale));
        return _engine.TensorMultiply(similarity, _engine.TensorBroadcastTo(_engine.Reshape(scale, new[] { 1, 1 }), similarity.Shape.ToArray()));
    }

    /// <summary>The rows of <c>[R, C]</c> (or the last axis of any tensor) divided by their norm plus 1e-7, as the reference's
    /// <c>compute_similarity</c> and grounding inference normalize the visual embeddings.</summary>
    private Tensor<T> NormalizeRows(Tensor<T> x)
    {
        int axis = x.Rank - 1;
        var norm = _engine.TensorAddScalar(_engine.TensorSqrt(_engine.ReduceSum(_engine.TensorSquare(x), new[] { axis }, true)), NumOps.FromDouble(1e-7));
        return _engine.TensorDivide(x, _engine.TensorBroadcastTo(norm, x.Shape.ToArray()));
    }

    /// <summary>The language encoder's <c>logit_scale</c> (initially 1; the logits are scaled by its exponential).</summary>
    internal BiasFreeLinearLayer<T> LogitScale { get; }

    // ------------------------------------------------------------------ features

    /// <summary>The multi-scale features the decoder reads.</summary>
    internal sealed class Features
    {
        internal Features(Tensor<T> maskFeatures, List<Tensor<T>> sources, List<Tensor<T>> positions, List<(int Height, int Width)> sizes)
        {
            MaskFeatures = maskFeatures;
            Sources = sources;
            Positions = positions;
            Sizes = sizes;
        }

        /// <summary>The mask features <c>[B, MaskDim, H/4, W/4]</c>.</summary>
        internal Tensor<T> MaskFeatures { get; }

        /// <summary>The decoder's memory per scale (strides 32, 16, 8): projected, plus the level embedding, <c>[B, HW, D]</c>.</summary>
        internal List<Tensor<T>> Sources { get; }

        /// <summary>The sine positions per scale <c>[B, HW, D]</c>.</summary>
        internal List<Tensor<T>> Positions { get; }

        internal List<(int Height, int Width)> Sizes { get; }
    }

    /// <summary>Normalizes raw images <c>[B, C, H, W]</c> by the pixel mean and std.</summary>
    internal Tensor<T> Normalize(Tensor<T> images)
    {
        var c = Configuration;
        int ch = images.Shape[1];
        var meanValues = new double[ch];
        var scaleValues = new double[ch];
        for (int i = 0; i < ch; i++)
        {
            meanValues[i] = c.PixelMean[i % c.PixelMean.Length];
            scaleValues[i] = 1.0 / c.PixelStd[i % c.PixelStd.Length];
        }
        var mean = new Tensor<double>(meanValues, new[] { 1, ch, 1, 1 }).Cast<T>();
        var scale = new Tensor<double>(scaleValues, new[] { 1, ch, 1, 1 }).Cast<T>();
        var shape = images.Shape.ToArray();
        return _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(scale, shape));
    }

    /// <summary>The backbone and pixel decoder on raw images <c>[B, C, H, W]</c> at the configured size.</summary>
    internal Features Encode(Tensor<T> images)
    {
        var c = Configuration;
        if (images.Rank != 4 || images.Shape[2] != c.ImageHeight || images.Shape[3] != c.ImageWidth)
            throw new ArgumentException($"Expected images [B, C, {c.ImageHeight}, {c.ImageWidth}].", nameof(images));
        var stages = Backbone.Forward(Normalize(images));
        int b = images.Shape[0], cd = c.ConvDim;

        // The stride-32 map through the transformer encoder, then the FPN top-down.
        var top = InputProjection.Forward(stages[3]);
        int th = top.Shape[2], tw = top.Shape[3];
        var tokens = Sequence(top);
        var position = Positions(cd, th, tw, b);
        foreach (var layer in EncoderLayers)
        {
            var positioned = _engine.TensorAdd(tokens, position);
            tokens = Rows(layer.Self.Norm, _engine.TensorAdd(tokens, Attend(layer.Self, positioned, positioned, tokens, null)));
            tokens = FeedForward(layer.FeedForward, tokens);
        }
        var y = Relu(TopOutput, Grid(tokens, th, tw));
        var multiScale = new List<Tensor<T>> { y };
        for (int s = 2; s >= 0; s--)
        {
            var lateral = Laterals[s].Norm.Forward(Laterals[s].Conv.Forward(stages[s]));
            y = _engine.TensorAdd(lateral, _engine.Interpolate(y, new[] { lateral.Shape[2], lateral.Shape[3] }, InterpolateMode.Nearest, false));
            y = Relu(Outputs[s], y);
            if (multiScale.Count < 3) multiScale.Add(y);
        }
        var maskFeatures = MaskFeatures.Forward(y);

        int d = c.HiddenDim;
        var levels = _engine.Reshape(Value(LevelEmbeddings), new[] { 3, d });
        var sources = new List<Tensor<T>>(3);
        var positions = new List<Tensor<T>>(3);
        var sizes = new List<(int, int)>(3);
        for (int l = 0; l < 3; l++)
        {
            var x = InputProjections.Count > 0 ? InputProjections[l].Forward(multiScale[l]) : multiScale[l];
            int h = x.Shape[2], w = x.Shape[3];
            var level = _engine.Reshape(_engine.TensorSlice(levels, new[] { l, 0 }, new[] { 1, d }), new[] { 1, 1, d });
            sources.Add(_engine.TensorAdd(Sequence(x), _engine.TensorBroadcastTo(level, new[] { b, h * w, d })));
            positions.Add(Positions(d, h, w, b));
            sizes.Add((h, w));
        }
        return new Features(maskFeatures, sources, positions, sizes);
    }

    // ------------------------------------------------------------------ decoder

    /// <summary>One prediction of the decoder: class logits <c>[B, N, classes + 1]</c>, mask logits <c>[B, N, H/4, W/4]</c>
    /// mask embeddings <c>[B, N, MaskDim]</c> and the queries' class embeddings in the joint space <c>[B, N, DIM_PROJ]</c>.</summary>
    internal sealed record Prediction(Tensor<T> ClassLogits, Tensor<T> MaskLogits, Tensor<T> MaskEmbeddings, Tensor<T> QueryEmbeddings);

    /// <summary>The object queries' predictions (before the first layer, then after each; the last is the output).</summary>
    internal IReadOnlyList<Prediction> Decode(Features features)
    {
        var c = Configuration;
        int b = features.MaskFeatures.Shape[0], n = c.Queries, d = c.HiddenDim;
        var queries = _engine.TensorBroadcastTo(_engine.Reshape(Value(QueryFeatures), new[] { 1, n, d }), new[] { b, n, d });
        var positions = _engine.TensorBroadcastTo(_engine.Reshape(Value(QueryEmbeddings), new[] { 1, n, d }), new[] { b, n, d });
        var predictions = new List<Prediction>(c.DecoderLayers + 1);
        var prediction = Heads(queries, features.MaskFeatures);
        predictions.Add(prediction);
        for (int i = 0; i < c.DecoderLayers; i++)
        {
            int level = i % 3;
            queries = CrossAttend(DecoderLayers[i].Cross, queries, positions, features, level, prediction.MaskLogits);
            var positioned = _engine.TensorAdd(queries, positions);
            queries = Rows(DecoderLayers[i].Self.Norm, _engine.TensorAdd(queries, Attend(DecoderLayers[i].Self, positioned, positioned, queries, null)));
            queries = FeedForward(DecoderLayers[i].FeedForward, queries);
            prediction = Heads(queries, features.MaskFeatures);
            predictions.Add(prediction);
        }
        return predictions;
    }

    /// <summary>
    /// SEEM's visual-prompt path for one image: positive and negative prompt points as normalized <c>(y, x)</c> pairs in
    /// <c>[0, 1)</c>. Returns the chosen spatial query's mask logits <c>[1, 1, H/4, W/4]</c>.
    /// </summary>
    internal Tensor<T> DecodeSpatial(Features features, IReadOnlyList<(double Y, double X)> positive, IReadOnlyList<(double Y, double X)> negative)
    {
        var c = Configuration;
        if (features.MaskFeatures.Shape[0] != 1) throw new ArgumentException("A visual prompt is decoded for one image.", nameof(features));
        if (positive.Count == 0) throw new ArgumentException("A visual prompt needs at least one positive point.", nameof(positive));
        int n = c.Queries, d = c.HiddenDim, sq = c.SpatialQueries, m = c.MaskDim;
        var pos = Subsample(positive, c.MaxSpatialPoints);
        var neg = Subsample(negative, c.MaxSpatialPoints);

        // The prompt's mean mask feature (spatial_query_pos), which picks the output among the spatial queries.
        var maskFeatures = features.MaskFeatures;
        var promptEmbedding = _engine.ReduceMean(Sample(maskFeatures, pos), new[] { 0 }, true);                       // [1, M]

        // Point tokens per scale: the level's memory projected by mask_sptial_embed, sampled, plus the +/- indicator.
        var indicator = _engine.Reshape(Value(PositiveNegative), new[] { 2, d });
        var tokens = new Tensor<T>[3];
        for (int l = 0; l < 3; l++)
        {
            var (h, w) = features.Sizes[l];
            var projected = Rows(MaskSpatialEmbed[l], features.Sources[l]);                                               // [1, HW, D]
            var grid = _engine.Reshape(_engine.TensorPermute(projected, new[] { 0, 2, 1 }), new[] { 1, d, h, w });
            var parts = new List<Tensor<T>>
            {
                _engine.TensorAdd(Sample(grid, pos), _engine.TensorBroadcastTo(_engine.TensorSlice(indicator, new[] { 0, 0 }, new[] { 1, d }), new[] { pos.Count, d })),
            };
            if (neg.Count > 0)
                parts.Add(_engine.TensorAdd(Sample(grid, neg), _engine.TensorBroadcastTo(_engine.TensorSlice(indicator, new[] { 1, 0 }, new[] { 1, d }), new[] { neg.Count, d })));
            tokens[l] = _engine.Reshape(_engine.TensorConcatenate(parts.ToArray(), 0), new[] { 1, pos.Count + neg.Count, d });
        }
        int t = pos.Count + neg.Count;

        // Object queries, then the spatial queries (copies of object queries).
        var objectFeatures = _engine.Reshape(Value(QueryFeatures), new[] { 1, n, d });
        var objectPositions = _engine.Reshape(Value(QueryEmbeddings), new[] { 1, n, d });
        var picks = Enumerable.Range(0, sq).Select(i => i * n / sq).ToArray();
        Tensor<T> Pick(Tensor<T> table) => _engine.TensorConcatenate(picks.Select(i => _engine.TensorSlice(table, new[] { 0, i, 0 }, new[] { 1, 1, d })).ToArray(), 1);
        var queries = _engine.TensorConcatenate(new[] { objectFeatures, Pick(objectFeatures) }, 1);                     // [1, n + sq, D]
        var positions = _engine.TensorConcatenate(new[] { objectPositions, Pick(objectPositions) }, 1);

        // Self-attention groups: object ↔ object; spatial queries ↔ spatial queries and tokens; tokens ↔ tokens.
        int total = n + sq + t;
        var blocked = new double[total * total];
        for (int r = 0; r < total; r++)
            for (int col = 0; col < total; col++)
            {
                bool allowed = r < n ? col < n : r < n + sq ? col >= n : col >= n + sq;
                blocked[r * total + col] = allowed ? 0.0 : 1.0;
            }
        var selfBlocked = new Tensor<double>(blocked, new[] { 1, total, total }).Cast<T>();

        // The tokens are sampled afresh for each layer's scale (the reference sets tokens_spatial in every layer).
        var prediction = DecodeWithTokens(features, queries, positions, level => tokens[level], carryTokens: false, selfBlocked);

        // The spatial query whose mask embedding best matches the prompt's mean mask feature.
        var spatialEmbeddings = _engine.Reshape(_engine.TensorSlice(prediction.MaskEmbeddings, new[] { 0, n, 0 }, new[] { 1, sq, m }), new[] { sq, m });
        var scores = _engine.TensorMatMul(spatialEmbeddings, _engine.TensorTranspose(promptEmbedding)).Contiguous().Cast<double>().ToArray();
        int best = 0;
        for (int i = 1; i < sq; i++) if (scores[i] > scores[best]) best = i;
        var masks = prediction.MaskLogits;
        return _engine.TensorSlice(masks, new[] { 0, n + best, 0, 0 }, new[] { 1, 1, masks.Shape[2], masks.Shape[3] });
    }

    /// <summary>
    /// The text-grounding path for one image (<c>task='grounding_eval'</c>): a prompt's token embeddings in the joint space
    /// <c>[T, DIM_PROJ]</c> (the language encoder's tokens after <c>lang_proj</c>) self-attend with the grounding queries in
    /// every layer and are refined with them; they take no part in cross-attention. SEEM's grounding queries are a copy of
    /// the object queries, which keep their own group (<c>seem_v1</c>); BiomedParse's are the object queries themselves
    /// (<c>seem_demo</c>, see <see cref="SeemConfiguration.GroundingUsesObjectQueries"/>). Returns the grounding queries'
    /// final prediction; <see cref="GroundingSimilarity"/> scores them against the prompt.
    /// </summary>
    internal Prediction DecodeGrounding(Features features, Tensor<T> tokens)
    {
        var c = Configuration;
        if (features.MaskFeatures.Shape[0] != 1) throw new ArgumentException("A text prompt is grounded in one image.", nameof(features));
        if (c.ProjectionDim != c.HiddenDim) throw new InvalidOperationException("Grounding tokens need DIM_PROJ equal to the decoder width.");
        int n = c.Queries, d = c.HiddenDim;
        if (tokens.Rank != 2 || tokens.Shape[1] != d || tokens.Shape[0] < 1)
            throw new ArgumentException($"Expected grounding tokens [T, {d}].", nameof(tokens));
        int t = tokens.Shape[0];
        var objectFeatures = _engine.Reshape(Value(QueryFeatures), new[] { 1, n, d });
        var objectPositions = _engine.Reshape(Value(QueryEmbeddings), new[] { 1, n, d });
        var sequence = _engine.Reshape(tokens, new[] { 1, t, d });
        if (c.GroundingUsesObjectQueries)
            return DecodeWithTokens(features, objectFeatures, objectPositions, _ => sequence, carryTokens: true, selfBlocked: null);

        // Self-attention groups: object ↔ object; grounding queries and tokens ↔ grounding queries and tokens.
        int total = 2 * n + t;
        var blocked = new double[total * total];
        for (int r = 0; r < total; r++)
            for (int col = 0; col < total; col++)
                blocked[r * total + col] = (r < n) == (col < n) ? 0.0 : 1.0;
        var selfBlocked = new Tensor<double>(blocked, new[] { 1, total, total }).Cast<T>();
        var queries = _engine.TensorConcatenate(new[] { objectFeatures, objectFeatures }, 1);
        var positions = _engine.TensorConcatenate(new[] { objectPositions, objectPositions }, 1);
        var prediction = DecodeWithTokens(features, queries, positions, _ => sequence, carryTokens: true, selfBlocked);
        Tensor<T> Grounding(Tensor<T> x)
        {
            var shape = x.Shape.ToArray();
            var start = new int[shape.Length];
            start[1] = n;
            shape[1] = n;
            return _engine.TensorSlice(x, start, shape);
        }
        return new Prediction(Grounding(prediction.ClassLogits), Grounding(prediction.MaskLogits), Grounding(prediction.MaskEmbeddings),
            Grounding(prediction.QueryEmbeddings));
    }

    /// <summary>
    /// The decoder with prompt tokens <c>[1, T, D]</c> appended to the queries in every layer's self-attention (not in
    /// cross-attention); a token's position embedding is its own initial value, detached. With
    /// <paramref name="carryTokens"/> the refined tokens pass to the next layer (grounding); otherwise each layer takes
    /// <paramref name="levelTokens"/> of its scale afresh (spatial). Returns the queries' final prediction.
    /// </summary>
    private Prediction DecodeWithTokens(Features features, Tensor<T> queries, Tensor<T> positions, Func<int, Tensor<T>> levelTokens,
        bool carryTokens, Tensor<T>? selfBlocked)
    {
        var c = Configuration;
        int nq = queries.Shape[1], d = c.HiddenDim;
        var prediction = Heads(queries, features.MaskFeatures);
        Tensor<T>? carried = null;
        for (int i = 0; i < c.DecoderLayers; i++)
        {
            int level = i % 3;
            queries = CrossAttend(DecoderLayers[i].Cross, queries, positions, features, level, prediction.MaskLogits);
            var initial = levelTokens(level);
            var tokens = carried ?? initial;
            int t = tokens.Shape[1];
            var all = _engine.TensorConcatenate(new[] { queries, tokens }, 1);
            var allPositions = _engine.TensorConcatenate(new[] { positions, _engine.StopGradient(initial) }, 1);
            var positioned = _engine.TensorAdd(all, allPositions);
            all = Rows(DecoderLayers[i].Self.Norm, _engine.TensorAdd(all, Attend(DecoderLayers[i].Self, positioned, positioned, all, selfBlocked)));
            all = FeedForward(DecoderLayers[i].FeedForward, all);
            queries = _engine.TensorSlice(all, new[] { 0, 0, 0 }, new[] { 1, nq, d });
            if (carryTokens) carried = _engine.TensorSlice(all, new[] { 0, nq, 0 }, new[] { 1, t, d });
            prediction = Heads(queries, features.MaskFeatures);
        }
        return prediction;
    }

    /// <summary>Images resized bilinearly to the configured size when they are not that size.</summary>
    internal Tensor<T> Resized(Tensor<T> images)
    {
        var c = Configuration;
        return images.Shape[2] == c.ImageHeight && images.Shape[3] == c.ImageWidth
            ? images : _engine.Interpolate(images, new[] { c.ImageHeight, c.ImageWidth }, InterpolateMode.Bilinear, false);
    }

    /// <summary>The object queries' final prediction for raw images of any size: an image that is not the configured size
    /// is resized to it bilinearly.</summary>
    internal Prediction Run(Tensor<T> images)
    {
        var predictions = Decode(Encode(Resized(images)));
        return predictions[predictions.Count - 1];
    }

    /// <summary>Mask logits <c>[B, N, H/4, W/4]</c> resized bilinearly to <c>[B, N, h, w]</c>.</summary>
    internal Tensor<T> Upsampled(Tensor<T> masks, int h, int w)
        => masks.Shape[2] == h && masks.Shape[3] == w ? masks : _engine.Interpolate(masks, new[] { h, w }, InterpolateMode.Bilinear, false);

    /// <summary>X-Decoder's semantic inference as log scores <c>[B, K, h, w]</c>:
    /// <c>log(Σ_n softmax(class)[n, k] · sigmoid(mask)[n] + 1e-8)</c>, the background class dropped.</summary>
    internal Tensor<T> SemanticLogScores(Prediction prediction, int h, int w)
    {
        int b = prediction.ClassLogits.Shape[0], n = prediction.ClassLogits.Shape[1], k = Configuration.Classes;
        var classes = _engine.TensorSlice(_engine.Softmax(prediction.ClassLogits, axis: 2), new[] { 0, 0, 0 }, new[] { b, n, k });
        var masks = _engine.Reshape(_engine.Sigmoid(Upsampled(prediction.MaskLogits, h, w)), new[] { b, n, h * w });
        return MaskClassificationOps.SemanticLogScores(classes, masks, h, w);
    }

    /// <summary>
    /// One mask's logits per class <c>[B, K, h, w]</c> through the grounding decoder (<see cref="DecodeGrounding"/>), as the
    /// reference grounds a target name: for every image and class, the class embedding is the prompt's one token, the
    /// decoder runs with it, and the queries are scored against it (<see cref="GroundingSimilarity"/>). At inference the
    /// best-scoring query's mask is taken (the reference's arg-max, <see cref="BestQueryMask"/>); with
    /// <paramref name="differentiable"/> the queries' masks are weighted by the softmax over queries of their scores, so
    /// training reaches the decoder, the queries and the class embeddings through the same grounding path.
    /// </summary>
    internal Tensor<T> ClassGroundedMaskLogits(Tensor<T> images, int h, int w, bool differentiable)
    {
        int b = images.Shape[0], k = Configuration.Classes;
        var resized = Resized(images);
        var perImage = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var image = b == 1 ? resized
                : _engine.TensorSlice(resized, new[] { i, 0, 0, 0 }, new[] { 1, resized.Shape[1], resized.Shape[2], resized.Shape[3] });
            var features = Encode(image);
            var perClass = new Tensor<T>[k];
            for (int j = 0; j < k; j++)
            {
                var prompt = ClassEmbedding(j);
                var grounding = DecodeGrounding(features, prompt);
                var similarity = GroundingSimilarity(grounding, prompt);                                       // [N, 1]
                perClass[j] = differentiable
                    ? GroundedMasks(grounding, _engine.Reshape(similarity, new[] { 1, similarity.Shape[0], 1 }), h, w)
                    : _engine.Reshape(BestQueryMask(grounding, similarity, h, w), new[] { 1, 1, h, w });
            }
            perImage[i] = k == 1 ? perClass[0] : _engine.TensorConcatenate(perClass, 1);
        }
        return b == 1 ? perImage[0] : _engine.TensorConcatenate(perImage, 0);
    }

    /// <summary>One mask's logits per prompt <c>[B, T, h, w]</c> from the queries' logits for the prompts <c>[B, N, T]</c>:
    /// the queries' masks weighted by the softmax over queries.</summary>
    internal Tensor<T> GroundedMasks(Prediction prediction, Tensor<T> logits, int h, int w)
    {
        int b = logits.Shape[0], n = logits.Shape[1], t = logits.Shape[2];
        var weights = _engine.TensorPermute(_engine.Softmax(logits, axis: 1), new[] { 0, 2, 1 });                 // [B, T, N]
        var masks = _engine.Reshape(Upsampled(prediction.MaskLogits, h, w), new[] { b, n, h * w });
        return _engine.Reshape(_engine.TensorMatMul(weights, masks), new[] { b, t, h, w });
    }

    private static List<(double Y, double X)> Subsample(IReadOnlyList<(double Y, double X)> points, int max)
    {
        if (points.Count <= max) return points.ToList();
        var chosen = new List<(double, double)>(max);
        for (int i = 0; i < max; i++) chosen.Add(points[(int)((long)i * points.Count / max)]);
        return chosen;
    }

    /// <summary>Bilinear samples (<c>point_sample</c>, <c>align_corners=True</c>) of <c>[1, C, H, W]</c> at normalized
    /// points: <c>[P, C]</c>. Each point gathers its four neighbouring pixel features and combines them with the bilinear
    /// weights (taps outside the map get weight zero), so the cost is <c>O(P·C)</c> rather than a dense <c>[P, H·W]</c>
    /// selection matrix.</summary>
    private Tensor<T> Sample(Tensor<T> map, IReadOnlyList<(double Y, double X)> points)
    {
        int ch = map.Shape[1], h = map.Shape[2], w = map.Shape[3], p = points.Count;
        var indices = new int[p * 4];
        var weights = new double[p * 4];
        for (int i = 0; i < p; i++)
        {
            double y = points[i].Y * (h - 1), x = points[i].X * (w - 1);
            int y0 = (int)Math.Floor(y), x0 = (int)Math.Floor(x);
            double fy = y - y0, fx = x - x0;
            void Tap(int slot, int yy, int xx, double weight)
            {
                bool inside = yy >= 0 && yy < h && xx >= 0 && xx < w;
                indices[i * 4 + slot] = inside ? yy * w + xx : 0;
                weights[i * 4 + slot] = inside ? weight : 0.0;
            }
            Tap(0, y0, x0, (1 - fy) * (1 - fx));
            Tap(1, y0, x0 + 1, (1 - fy) * fx);
            Tap(2, y0 + 1, x0, fy * (1 - fx));
            Tap(3, y0 + 1, x0 + 1, fy * fx);
        }
        var index = new Tensor<int>(indices, new[] { p * 4 });
        var pixels = _engine.TensorTranspose(_engine.Reshape(map, new[] { ch, h * w }));                          // [H·W, C]
        var taps = _engine.Reshape(_engine.TensorIndexSelect(pixels, index, 0), new[] { p, 4, ch });
        var tapWeights = _engine.TensorBroadcastTo(new Tensor<double>(weights, new[] { p, 4, 1 }).Cast<T>(), new[] { p, 4, ch });
        return _engine.ReduceSum(_engine.TensorMultiply(taps, tapWeights), new[] { 1 }, keepDims: false);
    }

    /// <summary>Masked cross-attention of the queries to scale <paramref name="level"/>: a query attends where the previous
    /// mask, resized to the scale, has <c>sigmoid ≥ 0.5</c> (everywhere if it has no such pixel).</summary>
    private Tensor<T> CrossAttend(AttentionUnit unit, Tensor<T> queries, Tensor<T> positions, Features features, int level, Tensor<T> previousMasks)
    {
        var (h, w) = features.Sizes[level];
        int b = previousMasks.Shape[0], n = previousMasks.Shape[1];
        var resized = _engine.Interpolate(_engine.StopGradient(previousMasks), new[] { h, w }, InterpolateMode.Bilinear, false);
        var blocked = Mask2FormerTransformerDecoder.AttentionMask(_engine.Reshape(resized, new[] { b, n, h * w }));
        var memory = features.Sources[level];
        var memoryKey = _engine.TensorAdd(memory, features.Positions[level]);
        var attended = Attend(unit, _engine.TensorAdd(queries, positions), memoryKey, memory, blocked);
        return Rows(unit.Norm, _engine.TensorAdd(queries, attended));
    }

    /// <summary>The prediction heads on <c>LN(X)</c>.</summary>
    private Prediction Heads(Tensor<T> queries, Tensor<T> maskFeatures)
    {
        var c = Configuration;
        int b = queries.Shape[0], n = queries.Shape[1], h = maskFeatures.Shape[2], w = maskFeatures.Shape[3];
        var normed = Rows(DecoderNorm, queries);
        var classEmbeddings = Rows(ClassEmbed, normed);                                                            // [B, N, P]
        var text = ClassEmbeddings();
        // compute_similarity: the visual side divided by its norm plus 1e-7; the cached class-name embeddings normalized.
        var similarity = _engine.Reshape(_engine.TensorMatMul(
            _engine.Reshape(NormalizeRows(classEmbeddings), new[] { b * n, c.ProjectionDim }),
            _engine.TensorTranspose(MaskClassificationOps.NormalizeAxis(text, 1))), new[] { b, n, c.Classes + 1 });  // [B, N, K + 1]
        var scale = _engine.TensorExp(Value(LogitScale));
        var classLogits = _engine.TensorMultiply(similarity, _engine.TensorBroadcastTo(_engine.Reshape(scale, new[] { 1, 1, 1 }), similarity.Shape.ToArray()));
        var embedding = Rows(MaskEmbed[2], _engine.ReLU(Rows(MaskEmbed[1], _engine.ReLU(Rows(MaskEmbed[0], normed)))));  // [B, N, M]
        var masks = _engine.TensorMatMul(embedding, _engine.Reshape(maskFeatures, new[] { b, maskFeatures.Shape[1], h * w }));
        return new Prediction(classLogits, _engine.Reshape(masks, new[] { b, n, h, w }), embedding, classEmbeddings);
    }

    private Tensor<T> FeedForward(FeedForwardUnit unit, Tensor<T> x)
        => Rows(unit.Norm, _engine.TensorAdd(x, Rows(unit.Fc2, _engine.ReLU(Rows(unit.Fc1, x)))));

    private Tensor<T> Attend(AttentionUnit unit, Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T>? blocked)
    {
        if (blocked is not null && blocked.Shape[0] != query.Shape[0])
            blocked = _engine.TensorBroadcastTo(blocked, new[] { query.Shape[0], blocked.Shape[1], blocked.Shape[2] });
        var context = Mask2FormerTransformerDecoder.Attend(Rows(unit.Query, query), Rows(unit.Key, key), Rows(unit.Value, value), Configuration.Heads, blocked);
        return Rows(unit.Output, context);
    }

    private Tensor<T> Relu(ConvNorm unit, Tensor<T> x) => _engine.ReLU(unit.Norm.Forward(unit.Conv.Forward(x)));

    private Tensor<T> Sequence(Tensor<T> x)
        => _engine.TensorPermute(_engine.Reshape(x, new[] { x.Shape[0], x.Shape[1], x.Shape[2] * x.Shape[3] }), new[] { 0, 2, 1 });

    private Tensor<T> Grid(Tensor<T> tokens, int h, int w)
        => _engine.Reshape(_engine.TensorPermute(tokens, new[] { 0, 2, 1 }), new[] { tokens.Shape[0], tokens.Shape[2], h, w });

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    /// <summary>DETR's sine positions (<c>PositionEmbeddingSine(normalize=True)</c>: <c>(y + 1) / (H + 1e-6) · 2π</c>,
    /// temperature 10000; the first half encodes the row, interleaving sin and cos) as <c>[B, h·w, d]</c>.</summary>
    private Tensor<T> Positions(int d, int h, int w, int batch)
    {
        int features = d / 2;
        const double eps = 1e-6, scale = 2 * Math.PI, temperature = 10000.0;
        var table = new double[h * w * d];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                double yEmbed = (y + 1) / (h + eps) * scale, xEmbed = (x + 1) / (w + eps) * scale;
                int row = (y * w + x) * d;
                for (int ch = 0; ch < d; ch++)
                {
                    int axisChannel = ch < features ? ch : ch - features;
                    double phase = (ch < features ? yEmbed : xEmbed) / Math.Pow(temperature, 2.0 * (axisChannel / 2) / features);
                    table[row + ch] = axisChannel % 2 == 0 ? Math.Sin(phase) : Math.Cos(phase);
                }
            }
        var positions = new Tensor<double>(table, new[] { 1, h * w, d }).Cast<T>();
        return _engine.TensorBroadcastTo(positions, new[] { batch, h * w, d });
    }
}
