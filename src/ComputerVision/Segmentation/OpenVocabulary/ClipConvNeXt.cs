using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// A ConvNeXt block (Liu et al. 2022) as timm and the official repositories build it: a depthwise k x k convolution,
/// a channels-last LayerNorm (eps 1e-6), a 4x linear expansion with exact GELU, a linear projection, a learned per-channel
/// layer scale and the residual.
/// </summary>
/// <remarks>
/// The same block is the stage block of the open_clip ConvNeXt towers (kernel 7, layer scale 1e-6), SED's decoder block
/// (<c>ConvNextBlock(dim, 9, 0.0, 1.0)</c>) and Mask-Adapter's adapter block (kernel 7, layer scale 1e-6).
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ConvNeXtBlock<T>
{
    internal ConvNeXtBlock(OpenVocabLayerFactory<T> factory, int channels, int kernelSize, double layerScale)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        _constructionEngine = factory.Engine;
        Channels = channels;
        KernelSize = kernelSize;
        Depthwise = factory.Conv(channels, channels, kernelSize, 1, kernelSize / 2, bias: true, groups: channels);
        Norm = factory.LayerNorm(channels, 1e-6);
        Expand = factory.Linear(channels, 4 * channels);
        Project = factory.Linear(4 * channels, channels);
        Scale = factory.Table(channels, layerScale);
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal int Channels { get; }

    internal int KernelSize { get; }

    internal ConvolutionalLayer<T> Depthwise { get; private set; }

    internal LayerNormalizationLayer<T> Norm { get; private set; }

    internal DenseLayer<T> Expand { get; private set; }

    internal DenseLayer<T> Project { get; private set; }

    internal BiasFreeLinearLayer<T> Scale { get; private set; }

    /// <summary>The block's parameters for <paramref name="channels"/> channels and kernel <paramref name="kernelSize"/>.</summary>
    internal static long ParameterCount(int channels, int kernelSize)
    {
        long c = channels;
        return c * kernelSize * kernelSize + c + 2 * c + (c * 4 * c + 4 * c) + (4 * c * c + c) + c;
    }

    /// <summary>The block's layers.</summary>
    internal IEnumerable<LayerBase<T>> AllLayers() => new LayerBase<T>[] { Depthwise, Norm, Expand, Project, Scale };

    /// <summary>
    /// Loads the block from a PyTorch state dict under <paramref name="prefix"/>: timm's names (<c>conv_dw</c>,
    /// <c>norm</c>, <c>mlp.fc1</c>, <c>mlp.fc2</c>, <c>gamma</c>) when <paramref name="timmNames"/>, otherwise the
    /// original ConvNeXt repository's that SED and Mask-Adapter copy (<c>dwconv</c>, <c>norm</c>, <c>pwconv1</c>,
    /// <c>pwconv2</c>, <c>gamma</c>).
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix, bool timmNames)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        int c = Channels;
        string dw = timmNames ? "conv_dw" : "dwconv", fc1 = timmNames ? "mlp.fc1" : "pwconv1", fc2 = timmNames ? "mlp.fc2" : "pwconv2";
        TorchParameters.Conv2d(Depthwise, source, prefix + dw + ".weight", new[] { c, 1, KernelSize, KernelSize }, prefix + dw + ".bias");
        TorchParameters.LayerNorm(_engine, Norm, source, prefix + "norm.weight", prefix + "norm.bias");
        TorchParameters.Linear(_engine, Expand, c, 4 * c, source, prefix + fc1 + ".weight", prefix + fc1 + ".bias");
        TorchParameters.Linear(_engine, Project, 4 * c, c, source, prefix + fc2 + ".weight", prefix + fc2 + ".bias");
        TorchParameters.Linear(Scale, 1, c, source, prefix + "gamma", new[] { c });
    }

    /// <summary>The block on <c>[B, C, H, W]</c>.</summary>
    internal Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var y = engine.TensorPermute(Depthwise.Forward(x), new[] { 0, 2, 3, 1 });
        y = OpenVocabOps.Rows(Project, OpenVocabOps.Gelu(OpenVocabOps.Rows(Expand, OpenVocabOps.Rows(Norm, y))));
        y = OpenVocabOps.MultiplyBroadcast(y, OpenVocabOps.Table(Scale, 1, 1, 1, Channels));
        return engine.TensorAdd(x, engine.TensorPermute(y, new[] { 0, 3, 1, 2 }));
    }
}

/// <summary>The open_clip ConvNeXt image tower's configuration (<c>convnext_base_w_320</c> by default).</summary>
internal sealed record ClipConvNeXtConfiguration
{
    /// <summary>The stage widths (ConvNeXt-B: 128, 256, 512, 1024; ConvNeXt-L: 192, 384, 768, 1536).</summary>
    public int[] Dims { get; init; } = { 128, 256, 512, 1024 };

    /// <summary>The blocks per stage (3, 3, 27, 3 for both).</summary>
    public int[] Depths { get; init; } = { 3, 3, 27, 3 };

    /// <summary>The joint embedding width (640 for ConvNeXt-B, 768 for ConvNeXt-L).</summary>
    public int OutputDim { get; init; } = 640;

    /// <summary>Whether the head is open_clip's MLP projection (<c>timm_proj: "mlp"</c>, the <c>_d</c> models) rather than a
    /// linear one.</summary>
    public bool MlpHead { get; init; }

    /// <summary>open_clip's <c>convnext_base_w_320</c> (SED's ConvNeXt-B).</summary>
    internal static ClipConvNeXtConfiguration Base(int outputDim) => new() { OutputDim = outputDim };

    /// <summary>open_clip's <c>convnext_large_d_320</c> (SED's ConvNeXt-L, FC-CLIP's and Mask-Adapter's backbone).</summary>
    internal static ClipConvNeXtConfiguration Large(int outputDim)
        => new() { Dims = new[] { 192, 384, 768, 1536 }, OutputDim = outputDim, MlpHead = true };
}

/// <summary>
/// open_clip's <c>TimmModel</c> over timm's ConvNeXt (the CLIP image tower SED and FC-CLIP / Mask-Adapter use): a 4x4
/// stride-4 stem with a channels-first LayerNorm, four stages (each after the first opens with a LayerNorm and a 2x2
/// stride-2 convolution) of <see cref="ConvNeXtBlock{T}"/>, and the head: timm's head LayerNorm, then open_clip's
/// projection (a bias-free linear map, or for the <c>_d</c> models an MLP <c>Linear(C, 2E) -> GELU -> Linear(2E, E, bias
/// = False)</c>).
/// </summary>
/// <remarks>
/// The dense models apply the head to every pixel of the last stage (<c>visual_prediction_forward_convnext</c>), giving
/// per-pixel embeddings in the text space at stride 32.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ClipConvNeXt<T>
{
    /// <summary>A stage: its optional downsampling (LayerNorm and convolution) and its blocks.</summary>
    internal sealed class Stage
    {
        internal Stage(LayerNormalizationLayer<T>? downsampleNorm, ConvolutionalLayer<T>? downsample, List<ConvNeXtBlock<T>> blocks)
        {
            DownsampleNorm = downsampleNorm; Downsample = downsample; Blocks = blocks;
        }

        internal LayerNormalizationLayer<T>? DownsampleNorm { get; private set; }
        internal ConvolutionalLayer<T>? Downsample { get; private set; }
        internal List<ConvNeXtBlock<T>> Blocks { get; }
    }

    internal ClipConvNeXt(OpenVocabLayerFactory<T> factory, ClipConvNeXtConfiguration configuration)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.Dims.Length != 4 || c.Depths.Length != 4 || c.Depths.Any(d => d < 1) || c.Dims.Any(d => d < 1))
            throw new ArgumentException("The ConvNeXt tower has four stages of at least one block.", nameof(configuration));
        Configuration = c;
        _constructionEngine = factory.Engine;
        Stem = factory.Conv(3, c.Dims[0], 4, 4, 0);
        StemNorm = factory.LayerNorm(c.Dims[0], 1e-6);
        for (int s = 0; s < 4; s++)
        {
            LayerNormalizationLayer<T>? norm = null;
            ConvolutionalLayer<T>? down = null;
            if (s > 0)
            {
                norm = factory.LayerNorm(c.Dims[s - 1], 1e-6);
                down = factory.Conv(c.Dims[s - 1], c.Dims[s], 2, 2, 0);
            }
            var blocks = new List<ConvNeXtBlock<T>>();
            for (int i = 0; i < c.Depths[s]; i++) blocks.Add(new ConvNeXtBlock<T>(factory, c.Dims[s], 7, 1e-6));
            Stages.Add(new Stage(norm, down, blocks));
        }
        int last = c.Dims[3], e = c.OutputDim;
        HeadNorm = factory.LayerNorm(last, 1e-6);
        if (c.MlpHead)
        {
            HeadFc = factory.Linear(last, 2 * e);
            HeadProjection = factory.LinearWithoutBias(2 * e, e);
        }
        else
        {
            HeadProjection = factory.LinearWithoutBias(last, e);
        }
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal ClipConvNeXtConfiguration Configuration { get; }

    internal ConvolutionalLayer<T> Stem { get; private set; }

    internal LayerNormalizationLayer<T> StemNorm { get; private set; }

    internal List<Stage> Stages { get; } = new();

    internal LayerNormalizationLayer<T> HeadNorm { get; private set; }

    internal DenseLayer<T>? HeadFc { get; private set; }

    internal BiasFreeLinearLayer<T> HeadProjection { get; private set; }

    /// <summary>The tower's parameters for <paramref name="c"/> (convnext_base_w_320: 88,221,824; convnext_large_d_320:
    /// 199,770,816).</summary>
    internal static long ParameterCount(ClipConvNeXtConfiguration c)
    {
        long total = 3L * c.Dims[0] * 16 + c.Dims[0] + 2L * c.Dims[0];
        for (int s = 0; s < 4; s++)
        {
            if (s > 0) total += 2L * c.Dims[s - 1] + (long)c.Dims[s - 1] * c.Dims[s] * 4 + c.Dims[s];
            total += c.Depths[s] * ConvNeXtBlock<T>.ParameterCount(c.Dims[s], 7);
        }
        long last = c.Dims[3], e = c.OutputDim;
        total += 2 * last;
        total += c.MlpHead ? last * 2 * e + 2 * e + 2 * e * e : last * e;
        return total;
    }

    /// <summary>Every layer of the tower.</summary>
    internal IEnumerable<LayerBase<T>> AllLayers()
    {
        yield return Stem;
        yield return StemNorm;
        foreach (var stage in Stages)
        {
            if (stage.DownsampleNorm is not null) yield return stage.DownsampleNorm;
            if (stage.Downsample is not null) yield return stage.Downsample;
            foreach (var block in stage.Blocks)
                foreach (var layer in block.AllLayers()) yield return layer;
        }
        yield return HeadNorm;
        if (HeadFc is not null) yield return HeadFc;
        yield return HeadProjection;
    }

    /// <summary>
    /// Loads the tower from a PyTorch state dict: <paramref name="trunk"/> prefixes timm's ConvNeXt (<c>stem.0</c>,
    /// <c>stem.1</c>, <c>stages.{s}.downsample.0/1</c>, <c>stages.{s}.blocks.{i}</c>, <c>head.norm</c>) and
    /// <paramref name="head"/> open_clip's projection (<c>proj</c>, or <c>mlp.fc1</c> and <c>mlp.fc2</c> for the MLP head):
    /// open_clip's <c>visual.trunk.</c> and <c>visual.head.</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source, string trunk, string head)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        TorchParameters.Conv2d(Stem, source, trunk + "stem.0.weight", new[] { c.Dims[0], 3, 4, 4 }, trunk + "stem.0.bias");
        TorchParameters.LayerNorm(_engine, StemNorm, source, trunk + "stem.1.weight", trunk + "stem.1.bias");
        for (int s = 0; s < Stages.Count; s++)
        {
            var stage = Stages[s];
            string p = trunk + "stages." + s.ToString(CultureInfo.InvariantCulture) + ".";
            if (stage.DownsampleNorm is not null && stage.Downsample is not null)
            {
                TorchParameters.LayerNorm(_engine, stage.DownsampleNorm, source, p + "downsample.0.weight", p + "downsample.0.bias");
                TorchParameters.Conv2d(stage.Downsample, source, p + "downsample.1.weight", new[] { c.Dims[s], c.Dims[s - 1], 2, 2 },
                    p + "downsample.1.bias");
            }
            for (int i = 0; i < stage.Blocks.Count; i++)
                stage.Blocks[i].LoadTorchWeights(source, p + "blocks." + i.ToString(CultureInfo.InvariantCulture) + ".", timmNames: true);
        }
        TorchParameters.LayerNorm(_engine, HeadNorm, source, trunk + "head.norm.weight", trunk + "head.norm.bias");
        int last = c.Dims[3], e = c.OutputDim;
        if (HeadFc is not null)
        {
            TorchParameters.Linear(_engine, HeadFc, last, 2 * e, source, head + "mlp.fc1.weight", head + "mlp.fc1.bias");
            TorchParameters.Linear(HeadProjection, 2 * e, e, source, head + "mlp.fc2.weight");
        }
        else
        {
            TorchParameters.Linear(HeadProjection, last, e, source, head + "proj.weight");
        }
    }

    /// <summary>The four stage outputs (<c>res2</c> to <c>res5</c>, strides 4 to 32) of <c>[B, 3, H, W]</c> images.</summary>
    internal List<Tensor<T>> Features(Tensor<T> images)
    {
        var x = OpenVocabOps.Channels(StemNorm, Stem.Forward(images));
        var outputs = new List<Tensor<T>>(4);
        foreach (var stage in Stages)
        {
            if (stage.Downsample is not null && stage.DownsampleNorm is not null)
                x = stage.Downsample.Forward(OpenVocabOps.Channels(stage.DownsampleNorm, x));
            foreach (var block in stage.Blocks) x = block.Forward(x);
            outputs.Add(x);
        }
        return outputs;
    }

    /// <summary>The head (timm's head norm and open_clip's projection) on features <c>[..., C]</c>.</summary>
    internal Tensor<T> Project(Tensor<T> features)
    {
        var x = OpenVocabOps.Rows(HeadNorm, features);
        if (HeadFc is not null) x = OpenVocabOps.Gelu(OpenVocabOps.Rows(HeadFc, x));
        return OpenVocabOps.Rows(HeadProjection, x);
    }

    /// <summary>The head applied to every pixel of <c>[B, C, h, w]</c>, giving <c>[B, E, h, w]</c>.</summary>
    internal Tensor<T> ProjectDense(Tensor<T> features)
    {
        var engine = AiDotNetEngine.Current;
        var projected = Project(engine.TensorPermute(features, new[] { 0, 2, 3, 1 }));
        return engine.TensorPermute(projected, new[] { 0, 3, 1, 2 });
    }
}
