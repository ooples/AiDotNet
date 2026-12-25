using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>Mask-Adapter's configuration (hustvl/MaskAdapter
/// <c>configs/ground-truth-warmup/mask-adapter/mask_adapter_convnext_large_cocopan_eval_ade20k.yaml</c>: frozen open_clip
/// ConvNeXt-L at 768 x 768).</summary>
internal sealed record MaskAdapterConfiguration
{
    /// <summary>The frozen CLIP image tower (<c>convnext_large_d_320</c>).</summary>
    public ClipConvNeXtConfiguration Clip { get; init; } = ClipConvNeXtConfiguration.Large(768);

    /// <summary>The side images are resized to (<c>INPUT.MIN_SIZE_TEST</c> / crop 768).</summary>
    public int ClipResolution { get; init; } = 768;

    /// <summary><c>MASK_IN_CHANNELS</c> (16).</summary>
    public int MaskInChannels { get; init; } = 16;

    /// <summary><c>NUM_CHANNELS</c> (768).</summary>
    public int Channels { get; init; } = 768;

    /// <summary><c>NUM_OUTPUT_MAPS</c> (16 semantic activation maps per mask).</summary>
    public int OutputMaps { get; init; } = 16;

    /// <summary>The adapter's ConvNeXt blocks (3).</summary>
    public int Blocks { get; init; } = 3;
}

/// <summary>
/// Mask-Adapter (Li et al., CVPR 2025) as hustvl/MaskAdapter builds it: from CLIP's dense embeddings and a set of masks, a
/// light ConvNeXt head predicts semantic activation maps per mask; their pixel-softmax pools CLIP's last-stage features,
/// which CLIP's head projects into the text space for mask classification.
/// </summary>
/// <remarks>
/// <para><b>CLIP.</b> open_clip's ConvNeXt-L (frozen): its last stage <c>[B, 1536, h, w]</c> is the pooled feature, and the
/// head (LayerNorm, MLP) applied to every pixel gives the dense embeddings <c>[B, 768, h, w]</c>.</para>
/// <para><b>Adapter</b> (<c>MASKAdapterHead</c>). Each mask, resized bilinearly to <c>4h x 4w</c>, is downscaled by
/// <c>Conv(1, 4, 3, s2) -> LN2d -> GELU -> Conv(4, 16, 3, s2) -> LN2d -> GELU -> Conv(16, 768, 1)</c> and added to the
/// dense embeddings; a 1 x 1 fuse convolution, three ConvNeXt blocks, a LayerNorm and a 1 x 1 convolution give 16
/// activation maps.</para>
/// <para><b>Classification.</b> <c>softmax_pixels(logsigmoid(maps))</c> pools the last-stage features; CLIP's head maps
/// each pooled vector into the text space; the 16 are averaged, L2-normalized and compared with the class text
/// embeddings and a learned void embedding, times <c>min(exp(logit_scale), 100)</c>.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class MaskAdapterNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "Mask-Adapter");

    internal MaskAdapterNetwork(OpenVocabLayerFactory<T> factory, MaskAdapterConfiguration configuration, int textDim)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ClipResolution % 32 != 0) throw new ArgumentException("The CLIP resolution must be a multiple of 32.", nameof(configuration));
        if (c.MaskInChannels % 4 != 0 || c.MaskInChannels < 4) throw new ArgumentException("MASK_IN_CHANNELS must be a positive multiple of 4.", nameof(configuration));
        if (textDim != c.Clip.OutputDim) throw new ArgumentException("The CLIP projection must map to the text embedding width.", nameof(textDim));
        Configuration = c;
        _constructionEngine = factory.Engine;
        Clip = new ClipConvNeXt<T>(factory, c.Clip);
        int e = c.Clip.OutputDim, quarter = c.MaskInChannels / 4;
        Downscale1 = factory.Conv(1, quarter, 3, 2, 1);
        DownscaleNorm1 = factory.LayerNorm(quarter, 1e-6);
        Downscale2 = factory.Conv(quarter, c.MaskInChannels, 3, 2, 1);
        DownscaleNorm2 = factory.LayerNorm(c.MaskInChannels, 1e-6);
        Downscale3 = factory.Conv(c.MaskInChannels, e, 1);
        Fuse = factory.Conv(e, c.Channels, 1);
        for (int i = 0; i < c.Blocks; i++) Blocks.Add(new ConvNeXtBlock<T>(factory, c.Channels, 7, 1e-6));
        Norm = factory.LayerNorm(c.Channels, 1e-5);
        Final = factory.Conv(c.Channels, c.OutputMaps, 1);
        VoidEmbedding = factory.Table(textDim, factory.Normal(1.0));
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal MaskAdapterConfiguration Configuration { get; }

    internal ClipConvNeXt<T> Clip { get; }

    internal ConvolutionalLayer<T> Downscale1 { get; private set; }

    internal LayerNormalizationLayer<T> DownscaleNorm1 { get; private set; }

    internal ConvolutionalLayer<T> Downscale2 { get; private set; }

    internal LayerNormalizationLayer<T> DownscaleNorm2 { get; private set; }

    internal ConvolutionalLayer<T> Downscale3 { get; private set; }

    internal ConvolutionalLayer<T> Fuse { get; private set; }

    internal List<ConvNeXtBlock<T>> Blocks { get; } = new();

    internal LayerNormalizationLayer<T> Norm { get; private set; }

    internal ConvolutionalLayer<T> Final { get; private set; }

    internal BiasFreeLinearLayer<T> VoidEmbedding { get; private set; }

    /// <summary>The adapter's parameters without the void embedding (14,907,568 at the paper's configuration).</summary>
    internal static long AdapterParameterCount(MaskAdapterConfiguration c)
    {
        long e = c.Clip.OutputDim, m = c.MaskInChannels, q = m / 4, ch = c.Channels;
        long total = (9 * q + q) + 2 * q + (9 * q * m + m) + 2 * m + (m * e + e);
        total += e * ch + ch + c.Blocks * ConvNeXtBlock<T>.ParameterCount(c.Channels, 7) + 2 * ch + ch * c.OutputMaps + c.OutputMaps;
        return total;
    }

    /// <summary>
    /// Loads the network from a Mask-Adapter checkpoint's state dict (hustvl/MaskAdapter): open_clip's ConvNeXt tower
    /// under <c>backbone.clip_model.visual.</c>, the adapter (<c>MASKAdapterHead</c>) under <c>mask_adapter.</c> and
    /// <c>void_embedding.weight</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        Clip.LoadTorchWeights(source, "backbone.clip_model.visual.trunk.", "backbone.clip_model.visual.head.");
        const string a = "mask_adapter.";
        int e = c.Clip.OutputDim, m = c.MaskInChannels, q = m / 4, ch = c.Channels;
        TorchParameters.Conv2d(Downscale1, source, a + "mask_downscaling.0.weight", new[] { q, 1, 3, 3 }, a + "mask_downscaling.0.bias");
        TorchParameters.LayerNorm(_engine, DownscaleNorm1, source, a + "mask_downscaling.1.weight", a + "mask_downscaling.1.bias");
        TorchParameters.Conv2d(Downscale2, source, a + "mask_downscaling.3.weight", new[] { m, q, 3, 3 }, a + "mask_downscaling.3.bias");
        TorchParameters.LayerNorm(_engine, DownscaleNorm2, source, a + "mask_downscaling.4.weight", a + "mask_downscaling.4.bias");
        TorchParameters.Conv2d(Downscale3, source, a + "mask_downscaling.6.weight", new[] { e, m, 1, 1 }, a + "mask_downscaling.6.bias");
        TorchParameters.Conv2d(Fuse, source, a + "fuse.weight", new[] { ch, e, 1, 1 }, a + "fuse.bias");
        for (int i = 0; i < Blocks.Count; i++) Blocks[i].LoadTorchWeights(source, $"{a}cnext{i + 1}.", timmNames: false);
        TorchParameters.LayerNorm(_engine, Norm, source, a + "norm.weight", a + "norm.bias");
        TorchParameters.Conv2d(Final, source, a + "final.weight", new[] { c.OutputMaps, ch, 1, 1 }, a + "final.bias");
        TorchParameters.Linear(VoidEmbedding, 1, e, source, "void_embedding.weight", new[] { 1, e });
    }

    /// <summary>CLIP's features of images resized to the CLIP resolution: the last stage <c>[B, C5, h, w]</c> and the dense
    /// embeddings <c>[B, E, h, w]</c>.</summary>
    internal (Tensor<T> Features, Tensor<T> Dense) Encode(Tensor<T> images)
    {
        var c = Configuration;
        var stages = Clip.Features(OpenVocabOps.Resize(images, c.ClipResolution, c.ClipResolution));
        return (stages[3], Clip.ProjectDense(stages[3]));
    }

    /// <summary>
    /// The class logits <c>[B, N, K + 1]</c> of masks <c>[B, N, H', W']</c> against normalized text embeddings
    /// <c>[K, E]</c> (the last column is void).
    /// </summary>
    internal Tensor<T> Classify(Tensor<T> features, Tensor<T> dense, Tensor<T> masks, Tensor<T> text, T logitScale)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = dense.Shape[0], e = dense.Shape[1], h = dense.Shape[2], w = dense.Shape[3], n = masks.Shape[1];
        int c5 = features.Shape[1], maps = c.OutputMaps;

        var m = engine.Reshape(masks, new[] { b * n, 1, masks.Shape[2], masks.Shape[3] });
        m = OpenVocabOps.Resize(m, 4 * h, 4 * w);
        m = OpenVocabOps.Gelu(OpenVocabOps.Channels(DownscaleNorm1, Downscale1.Forward(m)));
        m = OpenVocabOps.Gelu(OpenVocabOps.Channels(DownscaleNorm2, Downscale2.Forward(m)));
        m = Downscale3.Forward(m);                                                                           // [(B N), E, h, w]
        var repeated = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(dense, new[] { b, 1, e, h, w }), new[] { b, n, e, h, w }),
            new[] { b * n, e, h, w });
        var x = Fuse.Forward(engine.TensorAdd(repeated, m));
        foreach (var block in Blocks) x = block.Forward(x);
        x = Final.Forward(OpenVocabOps.Channels(Norm, x));                                                   // [(B N), 16, h, w]

        // Pixel-softmax of logsigmoid(maps) pools the last-stage features.
        var weights = engine.Softmax(engine.Reshape(OpenVocabOps.LogSigmoid(x), new[] { b, n * maps, h * w }), 2);
        var pixels = engine.TensorPermute(engine.Reshape(features, new[] { b, c5, h * w }), new[] { 0, 2, 1 });
        var pooled = Clip.Project(engine.BatchMatMul(weights, pixels));                                     // [B, N * 16, E]
        var embeddings = engine.ReduceMean(engine.Reshape(pooled, new[] { b, n, maps, e }), new[] { 2 }, false);

        var classifier = engine.TensorConcatenate(new[] { text, OpenVocabOps.Normalize(OpenVocabOps.Table(VoidEmbedding, 1, e), 1) }, 0);
        var logits = engine.TensorMatMul(engine.Reshape(OpenVocabOps.Normalize(embeddings, 2), new[] { b * n, e }),
            engine.TensorPermute(classifier, new[] { 1, 0 }));
        logits = engine.TensorMultiplyScalar(logits, logitScale);
        return engine.Reshape(logits, new[] { b, n, classifier.Shape[0] });
    }
}
