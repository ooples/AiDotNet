using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Sizes of a LISA-style network (dvlab-research/LISA <c>model/LISA.py</c>; showlab/VideoLISA <c>model/VideoLISA.py</c>).
/// The defaults are the released <c>xinlai/LISA-7B-v1</c>: CLIP ViT-L/14 at 224, LLaVA-Lightning-7B-v1-1 (LLaMA-7B,
/// 32,004 tokens, RMSNorm ε 1e-6) with LoRA r 8 on q_proj and v_proj, a linear <c>mm_projector</c>, and SAM ViT-H.
/// </summary>
internal sealed record LisaConfiguration
{
    /// <summary>The frozen CLIP vision tower.</summary>
    public ClipVisionConfiguration Clip { get; init; } = new() { ImageSize = 224 };

    /// <summary>The LLM; its last id is <c>[SEG]</c>.</summary>
    public LlamaConfiguration Llm { get; init; } = new() { VocabSize = 32004, RmsEpsilon = 1e-6, LoraRank = 8, LoraAlpha = 16, LoraDropout = 0.05 };

    /// <summary>SAM, whose prompt encoder and mask decoder take the <c>[SEG]</c> embedding.</summary>
    public SamConfiguration Sam { get; init; } = SamConfiguration.For(Enums.SAMModelSize.ViTHuge);

    /// <summary>Linear layers of <c>mm_projector</c>: 1 (LLaVA v1's <c>nn.Linear</c>, LISA) or 2 (<c>mlp2x_gelu</c>, VideoLISA).</summary>
    public int ProjectorDepth { get; init; } = 1;

    /// <summary>The CLIP hidden state LLaVA reads (<c>mm_vision_select_layer</c>).</summary>
    public int SelectLayer { get; init; } = -2;

    /// <summary>The <c>[SEG]</c> token: the last id of the vocabulary in both released models.</summary>
    internal int SegTokenId => Llm.VocabSize - 1;

    /// <summary>CLIP patches per image.</summary>
    internal int Patches => (Clip.ImageSize / Clip.PatchSize) * (Clip.ImageSize / Clip.PatchSize);
}

/// <summary>
/// LISA (Lai et al., CVPR 2024) as dvlab-research/LISA builds it, also the network of VideoLISA (Bai et al., NeurIPS 2024):
/// LLaVA (a frozen CLIP tower, <c>mm_projector</c> and a LLaMA-family LLM with LoRA) whose <c>[SEG]</c> token's last
/// hidden state goes through <c>text_hidden_fcs</c> (Linear(H, H)-ReLU-Linear(H, 256)) and prompts SAM.
/// </summary>
/// <remarks>
/// <para>The image reaches CLIP through <c>CLIPImageProcessor</c> (shorter side resized bicubically, centre crop,
/// CLIP normalization) and SAM through <c>ResizeLongestSide</c> and <c>Sam.preprocess</c>. The LLM reads the projected
/// patch features (hidden state <see cref="LisaConfiguration.SelectLayer"/>, class token dropped) in place of the
/// image placeholder; the hidden state that predicts <c>[SEG]</c> (the official <c>seg_token_mask</c> built from
/// <c>input_ids[:, 1:]</c>) is projected and becomes SAM's only sparse prompt, with the no-mask dense prompt and
/// single-mask output, and <c>postprocess_masks</c> brings the logits back to the image.</para>
/// <para>VideoLISA's Sparse Dense Sampling is <see cref="VideoTokens"/>: the mean token of each sparsely sampled frame
/// followed by every token of the dense frames; its One-Token-Seg-All decodes every frame with the one
/// <c>[SEG]</c> embedding.</para>
/// </remarks>
internal sealed class LisaNetwork<T> : ILayerAliasOwner<T>
{
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "LISA");

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly double[] ClipMean = { 0.48145466, 0.4578275, 0.40821073 };
    private static readonly double[] ClipStd = { 0.26862954, 0.26130258, 0.27577711 };
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<(DenseLayer<T> Layer, int Inputs, int Outputs)> _linears = new();

    public LisaNetwork(IEngine engine, List<LayerBase<T>> layers, LisaConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ProjectorDepth is < 1 or > 2) throw new ArgumentException("mm_projector is linear (1) or mlp2x_gelu (2).", nameof(configuration));
        if (c.Clip.Layers + 1 < -c.SelectLayer) throw new ArgumentException("The CLIP tower is too shallow for the hidden state LLaVA reads.", nameof(configuration));
        if (c.Llm.VocabSize < 260) throw new ArgumentException("The vocabulary must hold LLaMA's specials, its 256 byte pieces and [SEG].", nameof(configuration));
        _constructionEngine = engine;
        Configuration = c;
        DenseLayer<T> Linear(List<LayerBase<T>> group, int inputs, int outputs)
        {
            var layer = new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>());
            group.Add(layer);
            _linears.Add((layer, inputs, outputs));
            return layer;
        }
        int v = c.Clip.Hidden, h = c.Llm.Hidden;
        Clip = new ClipVisionNetwork<T>(engine, ClipLayers, c.Clip);
        Projector = c.ProjectorDepth == 1
            ? new[] { Linear(ProjectorLayers, v, h) }
            : new[] { Linear(ProjectorLayers, v, h), Linear(ProjectorLayers, h, h) };
        Llm = new LlamaNetwork<T>(engine, LlmLayers, c.Llm);
        Sam = new SamNetwork<T>(engine, SamLayers, c.Sam);
        TextFcs = new[] { Linear(TextFcLayers, h, h), Linear(TextFcLayers, h, c.Sam.PromptDim) };
        foreach (var group in new[] { ClipLayers, ProjectorLayers, LlmLayers, SamLayers, TextFcLayers }) layers.AddRange(group);
    }

    public LisaConfiguration Configuration { get; }

    public ClipVisionNetwork<T> Clip { get; }

    public DenseLayer<T>[] Projector { get; }

    public LlamaNetwork<T> Llm { get; }

    public SamNetwork<T> Sam { get; }

    public DenseLayer<T>[] TextFcs { get; }

    public List<LayerBase<T>> ClipLayers { get; } = new();

    public List<LayerBase<T>> ProjectorLayers { get; } = new();

    public List<LayerBase<T>> LlmLayers { get; } = new();

    public List<LayerBase<T>> SamLayers { get; } = new();

    public List<LayerBase<T>> TextFcLayers { get; } = new();

    /// <summary>Training mode of the LLM's LoRA dropout.</summary>
    public bool Training
    {
        get => Llm.Training;
        set => Llm.Training = value;
    }

    /// <summary>
    /// The modules the official training updates: <c>lm_head</c>, <c>embed_tokens</c> ([SEG] is new), the LoRA adapters,
    /// SAM's <c>mask_decoder</c> and <c>text_hidden_fcs</c>. CLIP, <c>mm_projector</c>, the LLM's base weights and SAM's
    /// image and prompt encoders stay frozen.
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
        for (int i = SamLayers.IndexOf(Sam.IouToken); i < SamLayers.Count; i++) yield return SamLayers[i];
        foreach (var layer in TextFcLayers) yield return layer;
    }

    // ------------------------------------------------------------------ parameter counts

    /// <summary>LoRA parameters: on q_proj and v_proj, or (Phi-3's fused projections) on qkv_proj.</summary>
    internal static long LoraParameterCount(LlamaConfiguration c)
    {
        long h = c.Hidden, r = c.LoraRank, q = (long)c.Heads * c.ResolvedHeadDim, kv = (long)c.KeyValueHeads * c.ResolvedHeadDim;
        if (r == 0) return 0;
        return c.Layers * (c.FusedLora ? h * r + r * (q + 2 * kv) : (h * r + r * q) + (h * r + r * kv));
    }

    /// <summary>Parameters of <c>mm_projector</c>.</summary>
    internal static long ProjectorParameterCount(LisaConfiguration c)
    {
        long v = c.Clip.Hidden, h = c.Llm.Hidden;
        return v * h + h + (c.ProjectorDepth == 2 ? h * h + h : 0);
    }

    /// <summary>Parameters of <c>text_hidden_fcs</c>.</summary>
    internal static long TextFcParameterCount(LisaConfiguration c)
    {
        long h = c.Llm.Hidden, p = c.Sam.PromptDim;
        return h * h + h + h * p + p;
    }

    /// <summary>Parameters of SAM with a ViT image encoder (<c>sam_model_registry</c>): image encoder, prompt encoder
    /// and mask decoder.</summary>
    internal static long SamParameterCount(SamConfiguration c)
    {
        long d = c.EncoderDim, g = c.Grid, hd = c.EncoderDim / c.EncoderHeads, mlp = c.EncoderMlpDim ?? (long)(c.EncoderDim * c.MlpRatio);
        long p = c.PromptDim, m = c.MaskInChannels, m4 = m / 4, tokens = c.MaskTokens, low = p / 8, quarter = p / 4;
        long encoder = (long)c.Channels * c.PatchSize * c.PatchSize * d + d + g * g * d;
        for (int i = 0; i < c.EncoderDepth; i++)
        {
            long span = c.GlobalAttention.Contains(i) ? g : c.WindowSize;
            encoder += 2 * d + (3 * d * d + 3 * d) + (d * d + d) + (c.RelativePositions ? 2 * (2 * span - 1) * hd : 0)
                + 2 * d + (d * mlp + mlp) + (mlp * d + d);
        }
        encoder += d * p + 2 * p + 9 * p * p + 2 * p;
        long prompt = 4 * p + p + (4 * m4 + m4) + 2 * m4 + (4 * m4 * m + m) + 2 * m + (m * p + p) + p;
        long iou = 0, inputs = p;
        for (int i = 0; i < c.IouDepth - 1; i++) { iou += inputs * c.IouHidden + c.IouHidden; inputs = c.IouHidden; }
        iou += inputs * tokens + tokens;
        long decoder = p + tokens * p + TwoWayTransformer<T>.ParameterCount(c.PromptDim, c.DecoderDepth, c.DecoderMlp, c.AttentionDownsample)
            + (4 * p * quarter + quarter) + 2 * quarter + (4 * quarter * low + low)
            + tokens * (2 * (p * p + p) + p * low + low) + (c.IouPrediction ? iou : 0);
        return encoder + prompt + decoder;
    }

    /// <summary>All parameters of the network (the CLIP tower included, LoRA unmerged).</summary>
    internal static long ParameterCount(LisaConfiguration c)
        => PixelLMNetwork<T>.ClipParameterCount(c.Clip) + ProjectorParameterCount(c) + PixelLMNetwork<T>.LlmParameterCount(c.Llm)
            + LoraParameterCount(c.Llm) + SamParameterCount(c.Sam) + TextFcParameterCount(c);

    // ------------------------------------------------------------------ initialization

    /// <summary>Each part's reference initialization; the projector and <c>text_hidden_fcs</c> with PyTorch's linear default.</summary>
    public void Initialize(Random random)
    {
        Clip.InitializeLikeReference(random);
        Llm.InitializeLikeReference(random);
        Sam.InitializeLikeReference(random);
        foreach (var (layer, inputs, outputs) in _linears) TwoWayTransformer<T>.InitializeLinear(_engine, layer, inputs, outputs, random);
    }

    // ------------------------------------------------------------------ inputs

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    /// <summary>The size images of the given size get before the centre crop.</summary>
    private (int Height, int Width) ClipSize(int h, int w)
    {
        int side = Configuration.Clip.ImageSize;
        return (h <= w ? side : (int)(side * (double)h / w), h <= w ? (int)(side * (double)w / h) : side);
    }

    /// <summary>Whether <see cref="ClipInput"/> resizes images of the given size. Pillow's rounding resize runs outside the
    /// recorded operations, so a compiled step would keep the first image's pixels.</summary>
    public bool ResizesForClip(int h, int w) => ClipSize(h, w) != (h, w);

    /// <summary><c>CLIPImageProcessor</c> on images <c>[B, 3, h, w]</c> in 0..1: the shorter side resized to the tower's
    /// side (bicubic), centre-cropped and normalized.</summary>
    public Tensor<T> ClipInput(Tensor<T> image)
    {
        int b = image.Shape[0], h = image.Shape[2], w = image.Shape[3], side = Configuration.Clip.ImageSize;
        var (newH, newW) = ClipSize(h, w);
        var resized = newH == h && newW == w ? image : AiDotNet.VisionLanguage.VisualPixels<T>.ResizeScaled(_engine, image, newH, newW);
        int top = (newH - side) / 2, left = (newW - side) / 2;
        var cropped = newH == side && newW == side ? resized : _engine.TensorSlice(resized, new[] { 0, 0, top, left }, new[] { b, image.Shape[1], side, side });
        var mean = new Tensor<double>(ClipMean, new[] { 1, 3, 1, 1 }).Cast<T>();
        var scale = new Tensor<double>(ClipStd.Select(s => 1.0 / s).ToArray(), new[] { 1, 3, 1, 1 }).Cast<T>();
        var shape = cropped.Shape.ToArray();
        return _engine.TensorMultiply(_engine.TensorSubtract(cropped, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(scale, shape));
    }

    /// <summary><c>ResizeLongestSide</c> and <c>Sam.preprocess</c> on images <c>[B, 3, h, w]</c> in 0..1 (SAM's pixel
    /// statistics are on the 0..255 scale): the input and its unpadded size.</summary>
    public (Tensor<T> Input, int Height, int Width) SamInput(Tensor<T> image)
    {
        int h = image.Shape[2], w = image.Shape[3], side = Configuration.Sam.ImageSize;
        double s = (double)side / Math.Max(h, w);
        int newH = Math.Min(side, (int)(h * s + 0.5)), newW = Math.Min(side, (int)(w * s + 0.5));
        var resized = newH == h && newW == w ? image : SpatialResampling.Resize(_engine, image, newH, newW);
        return (Sam.Preprocess(_engine.TensorMultiplyScalar(resized, NumOps.FromDouble(255))), newH, newW);
    }

    // ------------------------------------------------------------------ forward

    /// <summary>LLaVA's visual tokens <c>[N, Patches, H]</c> of CLIP inputs <c>[N, 3, S, S]</c>.</summary>
    public Tensor<T> ImageTokens(Tensor<T> clipInput)
    {
        var c = Configuration;
        var states = Clip.Forward(clipInput);
        int n = clipInput.Shape[0];
        var patches = _engine.TensorSlice(states[states.Count + c.SelectLayer], new[] { 0, 1, 0 }, new[] { n, c.Patches, c.Clip.Hidden });
        var x = Rows(Projector[0], patches);
        return Projector.Length == 1 ? x : Rows(Projector[1], ActivationHelper.ExactGelu(x, _engine));
    }

    /// <summary>
    /// VideoLISA's Sparse Dense Sampling (<c>extract_video_feats</c>) of the visual tokens <c>[T, Patches, H]</c> of the
    /// sparsely sampled frames: each frame's mean token, then every token of the <paramref name="denseIndices"/> frames,
    /// as one sequence <c>[1, T + D·Patches, H]</c>.
    /// </summary>
    public Tensor<T> VideoTokens(Tensor<T> frameTokens, IReadOnlyList<int> denseIndices)
    {
        int t = frameTokens.Shape[0], n = frameTokens.Shape[1], h = frameTokens.Shape[2];
        var parts = new List<Tensor<T>> { _engine.Reshape(_engine.ReduceMean(frameTokens, new[] { 1 }, false), new[] { t, h }) };
        foreach (int i in denseIndices)
            parts.Add(_engine.Reshape(_engine.TensorSlice(frameTokens, new[] { i, 0, 0 }, new[] { 1, n, h }), new[] { n, h }));
        return _engine.Reshape(_engine.TensorConcatenate(parts.ToArray(), 0), new[] { 1, t + denseIndices.Count * n, h });
    }

    /// <summary>
    /// The <c>[SEG]</c> embedding <c>[1, PromptDim]</c> of one prompt: the LLM runs on <paramref name="before"/>, the
    /// visual tokens <paramref name="visual"/> <c>[1, V, H]</c> and <paramref name="after"/>, and the hidden state before
    /// the last <c>[SEG]</c> of <paramref name="after"/> goes through <c>text_hidden_fcs</c>.
    /// </summary>
    public Tensor<T> SegEmbedding(int[] before, Tensor<T> visual, int[] after)
    {
        var c = Configuration;
        int seg = Array.LastIndexOf(after, c.SegTokenId);
        if (seg < 0) throw new ArgumentException("The prompt must hold the [SEG] token after the image.", nameof(after));
        int[,] Ids(int[] ids)
        {
            var array = new int[1, ids.Length];
            for (int i = 0; i < ids.Length; i++) array[0, i] = ids[i];
            return array;
        }
        var parts = new List<Tensor<T>>();
        if (before.Length > 0) parts.Add(Llm.Embed(Ids(before)));
        parts.Add(visual);
        parts.Add(Llm.Embed(Ids(after)));
        var (hidden, _) = Llm.Forward(_engine.TensorConcatenate(parts.ToArray(), 1), null, null, null, lastLogitsOnly: true);
        int position = before.Length + visual.Shape[1] + seg - 1;
        var state = _engine.Reshape(_engine.TensorSlice(hidden, new[] { 0, position, 0 }, new[] { 1, 1, c.Llm.Hidden }), new[] { 1, c.Llm.Hidden });
        return TextFcs[1].Forward(_engine.ReLU(TextFcs[0].Forward(state)));
    }

    /// <summary>
    /// The mask logits <c>[1, 1, originalHeight, originalWidth]</c> of a <c>[SEG]</c> embedding <c>[1, PromptDim]</c> on one
    /// SAM image embedding: the embedding as the only sparse prompt (<c>text_embeds</c>), the no-mask dense prompt,
    /// single-mask output, then <c>postprocess_masks</c>.
    /// </summary>
    public Tensor<T> DecodeMask(Tensor<T> segEmbedding, Tensor<T> samEmbedding, int inputHeight, int inputWidth, int originalHeight, int originalWidth)
    {
        var sparse = _engine.Reshape(segEmbedding, new[] { 1, 1, Configuration.Sam.PromptDim });
        var (_, dense) = Sam.EncodePrompts(null, null, null, null);
        var (logits, _) = Sam.DecodeMasks(samEmbedding, Sam.DensePositional(), sparse, dense, false);
        return Sam.Postprocess(logits, inputHeight, inputWidth, originalHeight, originalWidth);
    }

    // ------------------------------------------------------------------ VideoLISA's frame sampling

    /// <summary>The official <c>uniform_sample</c>: the middle of each of <paramref name="count"/> equal spans of
    /// <paramref name="total"/>.</summary>
    private static List<int> UniformSample(int total, int count)
    {
        var bounds = Enumerable.Range(0, count + 1).Select(i => (int)(count == 0 ? 0 : (double)total * i / count)).ToArray();
        return Enumerable.Range(0, count).Select(i => (bounds[i] + bounds[i + 1] - 1) / 2).ToList();
    }

    /// <summary>The official <c>get_sparse_indices</c>: <paramref name="sparse"/> frames uniformly sampled from a long
    /// video, or every frame repeated (and a uniform remainder) for a short one; sorted.</summary>
    internal static int[] SparseIndices(int frames, int sparse)
    {
        if (frames > sparse) return UniformSample(frames, sparse).OrderBy(i => i).ToArray();
        var indices = new List<int>();
        for (int r = 0; r < sparse / frames; r++) indices.AddRange(Enumerable.Range(0, frames));
        indices.AddRange(UniformSample(frames, sparse % frames));
        return indices.OrderBy(i => i).ToArray();
    }

    /// <summary>The official <c>get_dense_indices</c>: the middle of each of <paramref name="dense"/> spans of the
    /// sparse frames (Python's floor division, and a negative index counting from the end, as the official gather
    /// reads it).</summary>
    internal static int[] DenseIndices(int sparse, int dense)
    {
        var bounds = Enumerable.Range(0, dense + 1).Select(i => (int)((double)(sparse - 1) * i / dense)).ToArray();
        return Enumerable.Range(0, dense).Select(i =>
        {
            int middle = (int)Math.Floor((bounds[i] + bounds[i + 1] - 1) / 2.0);
            return middle < 0 ? middle + sparse : middle;
        }).ToArray();
    }
}
