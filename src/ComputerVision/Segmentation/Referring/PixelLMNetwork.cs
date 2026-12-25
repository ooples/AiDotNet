using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Sizes of PixelLM-7B (MaverickRen/PixelLM, <c>model/PixelLM.py</c>; the released <c>PixelLM-7B</c>
/// <c>hf_model/config.json</c>).
/// </summary>
internal sealed record PixelLMConfiguration
{
    /// <summary>The frozen <c>openai/clip-vit-large-patch14-336</c> tower with its positions resized to 448 (32x32 patches).</summary>
    public ClipVisionConfiguration Clip { get; init; } = new() { ImageSize = 448 };

    /// <summary>LLaVA-7B-v1.1 (Vicuna/LLaMA-7B, 32,009 tokens) with LoRA r 8, alpha 16 on q_proj and v_proj.</summary>
    public LlamaConfiguration Llm { get; init; } = new() { VocabSize = 32009, LoraRank = 8, LoraAlpha = 16, LoraDropout = 0.05 };

    /// <summary>Codebook tokens per scale (<c>seg_token_num</c>).</summary>
    public int SegTokensPerScale { get; init; } = 3;

    /// <summary>Image-feature scales (<c>image_feature_scale_num</c>): CLIP hidden states -2 and -11.</summary>
    public int Scales { get; init; } = 2;

    /// <summary>Prompt width of the pixel decoder (<c>out_dim</c>, SAM's 256).</summary>
    public int PromptDim { get; init; } = 256;

    /// <summary>Two-way transformer depth per scale.</summary>
    public int DecoderDepth { get; init; } = 2;

    /// <summary>Two-way transformer MLP width.</summary>
    public int DecoderMlp { get; init; } = 2048;

    /// <summary>Two-way transformer heads.</summary>
    public int DecoderHeads { get; init; } = 8;

    /// <summary>Side of the token grid the LLM's image tokens are resized to (LLaVA's 16x16 = 256 tokens).</summary>
    public int LlmImageGrid { get; init; } = 16;

    /// <summary>The CLIP hidden state each scale reads: -2 (LLaVA's select layer), then -11.</summary>
    internal static readonly int[] ScaleLayers = { -2, -11 };

    /// <summary>The codebook tokens: the last <c>SegTokensPerScale * Scales</c> ids of the vocabulary.</summary>
    internal int CodebookSize => SegTokensPerScale * Scales;

    /// <summary>The first codebook token's id.</summary>
    internal int FirstCodebookId => Llm.VocabSize - CodebookSize;

    /// <summary>CLIP patch grid side.</summary>
    internal int Grid => Clip.ImageSize / Clip.PatchSize;
}

/// <summary>
/// PixelLM (Ren et al., CVPR 2024): a CLIP ViT-L/14 tower, LLaVA's MLP projector into a LLaMA LLM with LoRA, a
/// segmentation codebook of <c>[SEG]</c> tokens and the lightweight multi-scale pixel decoder.
/// </summary>
/// <remarks>
/// <para>
/// Mirrors <c>model/PixelLM.py</c> and <c>model/segment_anything/modeling/mask_decoder_multi_scale.py</c>: CLIP hidden state
/// -2 is bilinearly resized to 16x16 and projected (<c>mm_projector</c>: Linear(1024, 2H)-GELU-Linear(2H, H)) into
/// 256 image tokens; hidden states -2 and -11 go through <c>out_mm_projector</c> (same shape) and the shared
/// <c>image_feature_neck</c> (1x1 conv, LayerNorm2d, 3x3 conv, LayerNorm2d) into the two decoder scales. The LLM's
/// last hidden states before the codebook tokens go through <c>text_hidden_fcs</c> (Linear(H, H)-ReLU-Linear(H, 256));
/// the three tokens of each scale are fused with PixelLM's fixed weights (1/3 each), and each fused embedding prompts
/// the decoder at its scale: a SAM two-way transformer per scale with a learned level embedding on the tokens, the
/// second scale upsampled 2x and modulated by <c>sigmoid(mean of the first scale's mask) + 1</c>. The output is
/// the two scales' masks, each weighted 1/2, at four times the patch grid.
/// </para>
/// <para>
/// The SAM prompt encoder contributes only its <c>no_mask_embed</c> (the dense prompt) and its random Fourier
/// positions; PixelLM never feeds it points, boxes or masks, so those embeddings are not built.
/// </para>
/// </remarks>
internal sealed class PixelLMNetwork<T> : ILayerAliasOwner<T>
{
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "PixelLM");

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    // CLIP's image normalization.
    private static readonly double[] ClipMean = { 0.48145466, 0.4578275, 0.40821073 };
    private static readonly double[] ClipStd = { 0.26862954, 0.26130258, 0.27577711 };
    private const int MaskTokens = 4;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal PixelLMNetwork(IEngine engine, List<LayerBase<T>> layers, PixelLMConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        Validate(c);
        _constructionEngine = engine;
        Configuration = c;
        // Layers go to their group's list first, then into the model's list in group order.
        var group = HeadLayers;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            group.Add(layer);
            return layer;
        }
        LayerBase<T> Own(LayerBase<T> layer) => Add(layer);
        DenseLayer<T> Linear(int inputs, int outputs)
        {
            var layer = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
            _linears.Add((layer, inputs, outputs));
            return layer;
        }
        LayerNormalizationLayer<T> ChannelNorm(int dim) => Add(new LayerNormalizationLayer<T>(dim, 1e-6));
        BiasFreeLinearLayer<T> Values(int count) => Add(new BiasFreeLinearLayer<T>(1, count));
        int h = c.Llm.Hidden, p = c.PromptDim, v = c.Clip.Hidden;

        Clip = new ClipVisionNetwork<T>(engine, ClipLayers, c.Clip);
        group = ProjectorLayers;
        Projector = new[] { Linear(v, 2 * h), Linear(2 * h, h) };
        OutProjector = new[] { Linear(v, 2 * h), Linear(2 * h, h) };
        Llm = new LlamaNetwork<T>(engine, LlmLayers, c.Llm);
        group = HeadLayers;
        TextFcs = new[] { Linear(h, h), Linear(h, p) };
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        NeckConv1 = Add(ConvolutionalLayer<T>.WithInputDepth(h, p, 1, 1, 0, identity, biasMode: Enums.BiasMode.Never));
        NeckNorm1 = ChannelNorm(p);
        NeckConv2 = Add(ConvolutionalLayer<T>.WithInputDepth(p, p, 3, 1, 1, identity, biasMode: Enums.BiasMode.Never));
        NeckNorm2 = ChannelNorm(p);
        NoMask = Values(p);
        for (int l = 0; l < c.Scales; l++)
            Transformers.Add(new TwoWayTransformer<T>(engine, HeadLayers, p, c.DecoderDepth, c.DecoderHeads, c.DecoderMlp));
        IouToken = Values(p);
        MaskTokenTable = Values(MaskTokens * p);
        LevelEmbed = Values(c.Scales * p);
        OutputUpscaling = new TransposedConvolution2x2<T>(engine, Own, p, p / 8);
        OutputUpscalingNorm = ChannelNorm(p / 8);
        Upsample2x = new TransposedConvolution2x2<T>(engine, Own, p, p);
        Upsample2xNorm = ChannelNorm(p);
        for (int i = 0; i < MaskTokens; i++) Hypernetworks.Add(new[] { Linear(p, p), Linear(p, p), Linear(p, p / 8) });
        IouHead = new[] { Linear(p, p), Linear(p, p), Linear(p, MaskTokens) };
        _gaussian = new double[c.Scales][,];
        foreach (var list in new[] { ClipLayers, ProjectorLayers, LlmLayers, HeadLayers }) layers.AddRange(list);
    }

    private readonly List<(DenseLayer<T> Layer, int Inputs, int Outputs)> _linears = new();

    /// <summary>The CLIP tower's layers (frozen).</summary>
    public List<LayerBase<T>> ClipLayers { get; } = new();

    /// <summary><c>mm_projector</c> and <c>out_mm_projector</c>.</summary>
    public List<LayerBase<T>> ProjectorLayers { get; } = new();

    /// <summary>The LLM's layers (frozen apart from LoRA, the token table and the LM head).</summary>
    public List<LayerBase<T>> LlmLayers { get; } = new();

    /// <summary><c>text_hidden_fcs</c> and the pixel decoder.</summary>
    public List<LayerBase<T>> HeadLayers { get; } = new();

    /// <summary>
    /// The modules PixelLM's training updates: LoRA on q_proj and v_proj, the token table and LM head (the codebook
    /// tokens are new), both projectors (trained when the tower is resized from 224), <c>text_hidden_fcs</c> and the
    /// pixel decoder. CLIP and the LLM's base weights stay frozen.
    /// </summary>
    public IEnumerable<LayerBase<T>> TrainableLayers()
    {
        if (Llm.Embeddings is { } embeddings) yield return embeddings;
        if (Llm.LmHead is { } head) yield return head;
        if (Configuration.Llm.LoraRank > 0)
        {
            foreach (var layer in Llm.Layers)
                foreach (var lora in layer.Loras)
                {
                    yield return lora.A;
                    yield return lora.B;
                }
        }
        else
        {
            foreach (var layer in LlmLayers) yield return layer;
        }
        foreach (var layer in ProjectorLayers) yield return layer;
        foreach (var layer in HeadLayers) yield return layer;
    }

    private static void Validate(PixelLMConfiguration c)
    {
        if (c.SegTokensPerScale < 1) throw new ArgumentException("PixelLM needs at least one codebook token per scale.", nameof(c));
        if (c.Scales < 1 || c.Scales > PixelLMConfiguration.ScaleLayers.Length)
            throw new ArgumentException($"PixelLM reads one or {PixelLMConfiguration.ScaleLayers.Length} CLIP scales.", nameof(c));
        if (c.Clip.Layers + 1 < -PixelLMConfiguration.ScaleLayers[c.Scales - 1])
            throw new ArgumentException("The CLIP tower is too shallow for the hidden states the scales read.", nameof(c));
        if (c.PromptDim < 8 || c.PromptDim % 8 != 0 || c.PromptDim % 2 != 0)
            throw new ArgumentException("The prompt width must be a positive multiple of 8.", nameof(c));
        if (c.LlmImageGrid < 1) throw new ArgumentException("The LLM image grid must be positive.", nameof(c));
        if (c.Llm.VocabSize < 259 + c.CodebookSize)
            throw new ArgumentException("The vocabulary must hold LLaMA's specials, its 256 byte pieces and the codebook.", nameof(c));
    }

    public PixelLMConfiguration Configuration { get; }

    public ClipVisionNetwork<T> Clip { get; }

    public DenseLayer<T>[] Projector { get; }

    public DenseLayer<T>[] OutProjector { get; }

    public LlamaNetwork<T> Llm { get; }

    public DenseLayer<T>[] TextFcs { get; }

    public ConvolutionalLayer<T> NeckConv1 { get; }

    public LayerNormalizationLayer<T> NeckNorm1 { get; }

    public ConvolutionalLayer<T> NeckConv2 { get; }

    public LayerNormalizationLayer<T> NeckNorm2 { get; }

    public BiasFreeLinearLayer<T> NoMask { get; }

    public List<TwoWayTransformer<T>> Transformers { get; } = new();

    public BiasFreeLinearLayer<T> IouToken { get; }

    public BiasFreeLinearLayer<T> MaskTokenTable { get; }

    public BiasFreeLinearLayer<T> LevelEmbed { get; }

    public TransposedConvolution2x2<T> OutputUpscaling { get; }

    public LayerNormalizationLayer<T> OutputUpscalingNorm { get; }

    public TransposedConvolution2x2<T> Upsample2x { get; }

    public LayerNormalizationLayer<T> Upsample2xNorm { get; }

    public List<DenseLayer<T>[]> Hypernetworks { get; } = new();

    public DenseLayer<T>[] IouHead { get; }

    // The random Fourier matrices [2, PromptDim / 2] of the prompt encoder's positions (scale 0) and the decoder's pe1
    // (scale 1): buffers, not parameters.
    private readonly double[][,] _gaussian;

    /// <summary>Training mode of the LLM's LoRA dropout.</summary>
    public bool Training
    {
        get => Llm.Training;
        set => Llm.Training = value;
    }

    // ------------------------------------------------------------------ parameter counts

    /// <summary>Parameters of the CLIP vision tower (patch embedding without bias, class and position embeddings,
    /// pre and post LayerNorm, and the pre-norm blocks).</summary>
    internal static long ClipParameterCount(ClipVisionConfiguration c)
    {
        long h = c.Hidden, patches = (long)(c.ImageSize / c.PatchSize) * (c.ImageSize / c.PatchSize);
        long layer = 2 * h + 4 * (h * h + h) + 2 * h + (h * c.Intermediate + c.Intermediate) + ((long)c.Intermediate * h + h);
        return (long)c.Channels * c.PatchSize * c.PatchSize * h + h + (patches + 1) * h + 2 * h + c.Layers * layer + 2 * h;
    }

    /// <summary>Parameters of the LLaMA decoder without LoRA (token table, blocks, final RMSNorm, LM head).</summary>
    internal static long LlmParameterCount(LlamaConfiguration c)
    {
        long h = c.Hidden, kv = (long)c.KeyValueHeads * c.ResolvedHeadDim, q = (long)c.Heads * c.ResolvedHeadDim;
        long layer = h * q + 2 * h * kv + q * h + 3 * h * c.Intermediate + 2 * h;
        return (long)c.VocabSize * h * (c.IncludeHead ? 2 : 1) + c.Layers * layer + h;
    }

    /// <summary>LoRA parameters on q_proj and v_proj.</summary>
    internal static long LoraParameterCount(LlamaConfiguration c)
    {
        long h = c.Hidden, r = c.LoraRank, q = (long)c.Heads * c.ResolvedHeadDim, kv = (long)c.KeyValueHeads * c.ResolvedHeadDim;
        return r == 0 ? 0 : c.Layers * ((h * r + r * q) + (h * r + r * kv));
    }

    /// <summary>Parameters of one of LLaVA's two-layer GELU projectors from CLIP width to the LLM's.</summary>
    internal static long ProjectorParameterCount(PixelLMConfiguration c)
    {
        long v = c.Clip.Hidden, h = c.Llm.Hidden;
        return v * 2 * h + 2 * h + 2 * h * h + h;
    }

    /// <summary>Parameters of <c>text_hidden_fcs</c>.</summary>
    internal static long TextFcParameterCount(PixelLMConfiguration c)
        => (long)c.Llm.Hidden * c.Llm.Hidden + c.Llm.Hidden + (long)c.Llm.Hidden * c.PromptDim + c.PromptDim;

    /// <summary>Parameters of the pixel decoder: the neck, the prompt encoder's no-mask embedding and the multi-scale mask decoder.</summary>
    internal static long PixelDecoderParameterCount(PixelLMConfiguration c)
    {
        long p = c.PromptDim, low = p / 8, h = c.Llm.Hidden;
        long neck = h * p + 2 * p + 9 * p * p + 2 * p;
        long decoder = c.Scales * TwoWayTransformer<T>.ParameterCount(c.PromptDim, c.DecoderDepth, c.DecoderMlp)
            + p + MaskTokens * p + c.Scales * p
            + (4 * p * low + low) + 2 * low
            + (4 * p * p + p) + 2 * p
            + MaskTokens * (2 * (p * p + p) + p * low + low)
            + (2 * (p * p + p) + p * MaskTokens + MaskTokens);
        return neck + p + decoder;
    }

    /// <summary>All parameters of the network.</summary>
    internal static long ParameterCount(PixelLMConfiguration c)
        => ClipParameterCount(c.Clip) + 2 * ProjectorParameterCount(c) + LlmParameterCount(c.Llm) + LoraParameterCount(c.Llm)
            + TextFcParameterCount(c) + PixelDecoderParameterCount(c);

    // ------------------------------------------------------------------ initialization and state

    /// <summary>Draws the reference initialization of every component and the Fourier matrices.</summary>
    public void Initialize(Random random)
    {
        Clip.InitializeLikeReference(random);
        Llm.InitializeLikeReference(random);
        OutputUpscaling.Initialize(random);
        Upsample2x.Initialize(random);
        foreach (var (layer, inputs, outputs) in _linears) TwoWayTransformer<T>.InitializeLinear(_engine, layer, inputs, outputs, random);
        foreach (var transformer in Transformers) transformer.Initialize(random);
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        int half = Configuration.PromptDim / 2;
        for (int l = 0; l < _gaussian.Length; l++)
        {
            _gaussian[l] = new double[2, half];
            for (int r = 0; r < 2; r++)
                for (int j = 0; j < half; j++) _gaussian[l][r, j] = Normal();
        }
    }

    /// <summary>The Fourier matrices, row-major and concatenated over the scales.</summary>
    internal Vector<double> FourierMatrices()
    {
        int half = Configuration.PromptDim / 2;
        var values = new double[_gaussian.Length * 2 * half];
        for (int l = 0; l < _gaussian.Length; l++)
            for (int r = 0; r < 2; r++)
                for (int j = 0; j < half; j++) values[(l * 2 + r) * half + j] = _gaussian[l][r, j];
        return new Vector<double>(values);
    }

    /// <summary>Restores the Fourier matrices written by <see cref="FourierMatrices"/>.</summary>
    internal void SetFourierMatrices(Vector<double> values)
    {
        int half = Configuration.PromptDim / 2;
        if (values.Length != _gaussian.Length * 2 * half)
            throw new InvalidOperationException($"The saved Fourier matrices have {values.Length} values; this network needs {_gaussian.Length * 2 * half}.");
        var saved = values.ToArray();
        for (int l = 0; l < _gaussian.Length; l++)
        {
            _gaussian[l] = new double[2, half];
            for (int r = 0; r < 2; r++)
                for (int j = 0; j < half; j++) _gaussian[l][r, j] = saved[(l * 2 + r) * half + j];
        }
    }

    // ------------------------------------------------------------------ helpers

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
        => _engine.TensorPermute(Rows(norm, _engine.TensorPermute(x, new[] { 0, 2, 3, 1 })), new[] { 0, 3, 1, 2 });

    private Tensor<T> Gelu(Tensor<T> x) => ActivationHelper.ExactGelu(x, _engine);

    private Tensor<T> Mlp(DenseLayer<T>[] layers, Tensor<T> x) => Rows(layers[1], Gelu(Rows(layers[0], x)));

    /// <summary>SAM's <c>PositionEmbeddingRandom</c> on a <paramref name="side"/> x <paramref name="side"/> grid: <c>[1, PromptDim, side, side]</c>.</summary>
    private Tensor<T> DensePositional(int scale, int side)
    {
        int p = Configuration.PromptDim, half = p / 2;
        var g = _gaussian[scale];
        var pe = new double[p * side * side];
        for (int i = 0; i < side; i++)
            for (int j = 0; j < side; j++)
            {
                double x = 2 * ((j + 0.5) / side) - 1, y = 2 * ((i + 0.5) / side) - 1;
                for (int k = 0; k < half; k++)
                {
                    double a = 2 * Math.PI * (x * g[0, k] + y * g[1, k]);
                    pe[(k * side + i) * side + j] = Math.Sin(a);
                    pe[((k + half) * side + i) * side + j] = Math.Cos(a);
                }
            }
        return new Tensor<double>(pe, new[] { 1, p, side, side }).Cast<T>();
    }

    // ------------------------------------------------------------------ forward

    /// <summary>
    /// Runs CLIP on <paramref name="images"/> <c>[B, 3, S, S]</c> (values in [0, 1], S the tower's image size) and
    /// returns the LLM's image tokens <c>[B, 256, H]</c> and the decoder's image embeddings per scale
    /// <c>[B, PromptDim, g, g]</c>.
    /// </summary>
    public (Tensor<T> ImageTokens, List<Tensor<T>> ScaleEmbeddings) EncodeImages(Tensor<T> images)
    {
        var c = Configuration;
        int b = images.Shape[0], g = c.Grid, n = g * g, v = c.Clip.Hidden, h = c.Llm.Hidden;
        var mean = new Tensor<double>(ClipMean, new[] { 1, 3, 1, 1 }).Cast<T>();
        var scale = new Tensor<double>(ClipStd.Select(s => 1.0 / s).ToArray(), new[] { 1, 3, 1, 1 }).Cast<T>();
        var shape = images.Shape.ToArray();
        var normalized = images.Shape[1] == 3
            ? _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(scale, shape))
            : images;
        var states = Clip.Forward(normalized);
        Tensor<T> Patches(int index) => _engine.TensorSlice(states[states.Count + index], new[] { 0, 1, 0 }, new[] { b, n, v });

        var selected = Patches(PixelLMConfiguration.ScaleLayers[0]);                                       // [B, n, v]
        var grid = _engine.Reshape(_engine.TensorPermute(selected, new[] { 0, 2, 1 }), new[] { b, v, g, g });
        int t = c.LlmImageGrid;
        var resized = _engine.Interpolate(grid, new[] { t, t }, InterpolateMode.Bilinear, false);
        var tokens = Mlp(Projector, _engine.TensorPermute(_engine.Reshape(resized, new[] { b, v, t * t }), new[] { 0, 2, 1 }));

        var embeddings = new List<Tensor<T>>(c.Scales);
        for (int l = 0; l < c.Scales; l++)
        {
            var projected = Mlp(OutProjector, Patches(PixelLMConfiguration.ScaleLayers[l]));                 // [B, n, H]
            var map = _engine.Reshape(_engine.TensorPermute(projected, new[] { 0, 2, 1 }), new[] { b, h, g, g });
            var neck = ChannelNorm(NeckNorm1, NeckConv1.Forward(map));
            embeddings.Add(ChannelNorm(NeckNorm2, NeckConv2.Forward(neck)));
        }
        return (tokens, embeddings);
    }

    /// <summary>
    /// The fused codebook embeddings <c>[Scales, PromptDim]</c> of one prompt: the LLM runs on
    /// <paramref name="before"/>, the image tokens <paramref name="imageTokens"/> <c>[1, 256, H]</c> and
    /// <paramref name="after"/> (which ends with the codebook tokens, scale-major), and the hidden state before each
    /// codebook token goes through <c>text_hidden_fcs</c>.
    /// </summary>
    public Tensor<T> CodebookEmbeddings(int[] before, Tensor<T> imageTokens, int[] after)
    {
        var c = Configuration;
        int codebook = c.CodebookSize, h = c.Llm.Hidden, image = imageTokens.Shape[1];
        if (after.Length < codebook) throw new ArgumentException("The prompt must end with the codebook tokens.", nameof(after));
        for (int i = 0; i < codebook; i++)
            if (after[after.Length - codebook + i] != c.FirstCodebookId + i)
                throw new ArgumentException("The prompt must end with the codebook tokens in order.", nameof(after));
        int[,] Ids(int[] ids)
        {
            var array = new int[1, ids.Length];
            for (int i = 0; i < ids.Length; i++) array[0, i] = ids[i];
            return array;
        }
        var parts = new List<Tensor<T>>();
        if (before.Length > 0) parts.Add(Llm.Embed(Ids(before)));
        parts.Add(imageTokens);
        parts.Add(Llm.Embed(Ids(after)));
        var embeddings = _engine.TensorConcatenate(parts.ToArray(), 1);
        var (hidden, _) = Llm.Forward(embeddings, null, null, null, lastLogitsOnly: true);
        int length = before.Length + image + after.Length;
        // The state that predicts each codebook token: the position before it.
        var states = _engine.TensorSlice(hidden, new[] { 0, length - codebook - 1, 0 }, new[] { 1, codebook, h });
        var projected = Rows(TextFcs[1], _engine.ReLU(Rows(TextFcs[0], _engine.Reshape(states, new[] { codebook, h }))));
        // Each scale's tokens fused with PixelLM's fixed multiseg_scalar weights (1 / SegTokensPerScale each).
        var perScale = _engine.Reshape(projected, new[] { c.Scales, c.SegTokensPerScale, c.PromptDim });
        return _engine.TensorMultiplyScalar(_engine.ReduceSum(perScale, new[] { 1 }, false), NumOps.FromDouble(1.0 / c.SegTokensPerScale));
    }

    /// <summary>
    /// PixelLM's multi-scale mask <c>[1, 1, 4g, 4g]</c> for the fused codebook embeddings <paramref name="prompts"/>
    /// <c>[Scales, PromptDim]</c> on one image's scale embeddings <c>[1, PromptDim, g, g]</c>.
    /// </summary>
    public Tensor<T> DecodeMask(IReadOnlyList<Tensor<T>> scaleEmbeddings, Tensor<T> prompts)
    {
        var c = Configuration;
        int p = c.PromptDim, g = c.Grid, outSide = 4 * g;
        Tensor<T>? total = null;
        Tensor<T>? previous = null;
        for (int l = 0; l < c.Scales; l++)
        {
            var sparse = _engine.Reshape(_engine.TensorSlice(prompts, new[] { l, 0 }, new[] { 1, p }), new[] { 1, 1, p });
            var level = _engine.Reshape(_engine.TensorSlice(_engine.Reshape(Value(LevelEmbed), new[] { c.Scales, p }), new[] { l, 0 }, new[] { 1, p }),
                new[] { 1, 1, p });
            var tokens = _engine.TensorConcatenate(new[]
            {
                _engine.Reshape(Value(IouToken), new[] { 1, 1, p }), _engine.Reshape(Value(MaskTokenTable), new[] { 1, MaskTokens, p }), sparse,
            }, 1);
            tokens = _engine.TensorAdd(tokens, _engine.TensorBroadcastTo(level, tokens.Shape.ToArray()));
            var src = scaleEmbeddings[l];
            int side = g;
            if (l > 0)
            {
                src = Gelu(ChannelNorm(Upsample2xNorm, Upsample2x.Forward(src)));
                side = src.Shape[2];
                // (sigmoid(mean over the previous masks) + 1) * src.
                var gate = _engine.TensorAddScalar(_engine.TensorSigmoid(_engine.ReduceMean(previous ?? throw new InvalidOperationException("The first scale has no previous mask."), new[] { 1 }, true)), NumOps.One);
                src = _engine.TensorMultiply(src, _engine.TensorBroadcastTo(gate, src.Shape.ToArray()));
            }
            var dense = _engine.TensorBroadcastTo(_engine.Reshape(Value(NoMask), new[] { 1, p, 1, 1 }), new[] { 1, p, side, side });
            src = _engine.TensorAdd(src, dense);
            var (queries, keys) = Transformers[l].Forward(src, DensePositional(l, side), tokens);
            var image = _engine.Reshape(_engine.TensorPermute(keys, new[] { 0, 2, 1 }), new[] { 1, p, side, side });
            var upscaled = Gelu(ChannelNorm(OutputUpscalingNorm, OutputUpscaling.Forward(image)));              // [1, p/8, 2s, 2s]
            int up = 2 * side, low = p / 8;
            var weights = new Tensor<T>[MaskTokens];
            for (int i = 0; i < MaskTokens; i++)
            {
                var t = _engine.Reshape(_engine.TensorSlice(queries, new[] { 0, 1 + i, 0 }, new[] { 1, 1, p }), new[] { 1, p });
                var mlp = Hypernetworks[i];
                t = _engine.ReLU(mlp[0].Forward(t));
                t = _engine.ReLU(mlp[1].Forward(t));
                weights[i] = _engine.Reshape(mlp[2].Forward(t), new[] { 1, 1, low });
            }
            var masks = _engine.Reshape(_engine.BatchMatMul(_engine.TensorConcatenate(weights, 1), _engine.Reshape(upscaled, new[] { 1, low, up * up })),
                new[] { 1, MaskTokens, up, up });
            // multimask_output is False: the first mask token's mask.
            var mask = _engine.TensorSlice(masks, new[] { 0, 0, 0, 0 }, new[] { 1, 1, up, up });
            previous = mask;
            var scaled = _engine.TensorMultiplyScalar(_engine.Interpolate(mask, new[] { outSide, outSide }, InterpolateMode.Bilinear, false),
                NumOps.FromDouble(1.0 / c.Scales));
            total = total is null ? scaled : _engine.TensorAdd(total, scaled);
        }
        return total ?? throw new InvalidOperationException("PixelLM's decoder has no scales.");
    }
}
