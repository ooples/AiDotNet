using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The sizes of a ResNet trunk: the stem, then four stages of basic or bottleneck blocks.
/// </summary>
/// <param name="BlockCounts">The number of blocks in each of the four stages.</param>
/// <param name="Bottleneck">Bottleneck blocks (1×1, 3×3, 1×1 with expansion 4) instead of basic blocks (two 3×3).</param>
/// <param name="InputChannels">The image channels.</param>
/// <param name="Widths">The stem width and each stage's block width (the paper's 64, then 64, 128, 256 and 512).</param>
/// <param name="ZeroInitResidual">Zero-initializes each block's last BatchNorm scale (Goyal et al. 2017; off in the
/// paper and in torchvision's default).</param>
/// <param name="StrideInFirstConvolution">A bottleneck block strides in its first 1×1 convolution (the paper's Caffe models,
/// Detectron2's <c>STRIDE_IN_1X1</c>) instead of its 3×3. The weights keep their shapes.</param>
/// <param name="FrozenBatchNorm">Use fixed batch statistics and affine parameters at every stage.</param>
/// <param name="DeepStem">The "vd" ResNet of PaddleDetection and RT-DETR (He et al. 2019, "Bag of Tricks"): three 3×3 stem
/// convolutions, a 2×2 average-pool before a strided projection shortcut, and a projection in every stage's first block.</param>
internal sealed record ResNetTrunkConfiguration(int[] BlockCounts, bool Bottleneck, int InputChannels = 3,
    int[]? Widths = null, bool ZeroInitResidual = false, bool StrideInFirstConvolution = false,
    bool FrozenBatchNorm = false, bool DeepStem = false)
{
    public int[] StageWidths { get; } = Widths ?? new[] { 64, 64, 128, 256, 512 };

    public int Expansion => Bottleneck ? 4 : 1;

    /// <summary>The channels of the four stage outputs, C2 to C5.</summary>
    public int[] OutputChannels => StageWidths.Skip(1).Select(w => w * Expansion).ToArray();

    public static int[] BlockCountsOf(ResNetVariant variant) => variant switch
    {
        ResNetVariant.ResNet18 => new[] { 2, 2, 2, 2 },
        ResNetVariant.ResNet34 => new[] { 3, 4, 6, 3 },
        ResNetVariant.ResNet50 => new[] { 3, 4, 6, 3 },
        ResNetVariant.ResNet101 => new[] { 3, 4, 23, 3 },
        ResNetVariant.ResNet152 => new[] { 3, 8, 36, 3 },
        _ => throw new NotSupportedException($"ResNet variant {variant} is not supported.")
    };

    public static ResNetTrunkConfiguration For(ResNetVariant variant, int inputChannels = 3, bool zeroInitResidual = false)
        => new(BlockCountsOf(variant), variant >= ResNetVariant.ResNet50, inputChannels, null, zeroInitResidual);
}

/// <summary>
/// The convolutional trunk of ResNet (He et al. 2016) as torchvision defines it: a 7×7 stride-2 convolution, BatchNorm,
/// ReLU and a 3×3 stride-2 max-pool (padding 1), then four stages whose first block strides by 2 (except the first
/// stage) with a 1×1 convolution + BatchNorm projection shortcut where the shape changes.
/// </summary>
/// <remarks>
/// <para>Every convolution is bias-free and followed by BatchNorm (ε = 1e-5, momentum 0.1). A bottleneck block strides
/// in its 3×3 convolution (torchvision's "ResNet v1.5"), or as the paper's Caffe models do in the first 1×1 with
/// <see cref="ResNetTrunkConfiguration.StrideInFirstConvolution"/>. The image
/// classifier and the detection backbone both run this trunk: one reads the C5 map, the other the C2–C5 pyramid.</para>
/// </remarks>
internal sealed class ResNetTrunk<T>
{
    private readonly IEngine _engine;

    public ResNetTrunk(IEngine engine, List<LayerBase<T>> layers, ResNetTrunkConfiguration configuration)
    {
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            _owned.Add(layer);
            return layer;
        }
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride) => Own(ConvolutionalLayer<T>.WithInputDepth(
            inputs, outputs, kernel, stride, padding: kernel / 2,
            // InitializeLikeReference writes every weight; drawing a default initialization first is wasted work.
            initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(), biasMode: Enums.BiasMode.Never));
        // detectron2's FrozenBatchNorm2d when configured: fixed affine and statistics, applied in eval form even in training.
        LayerBase<T> Norm(int channels) => c.FrozenBatchNorm
            ? Own(new FrozenBatchNormLayer<T>(channels, 1e-5))
            : Own(new BatchNormalizationLayer<T>(channels, 1e-5, 0.9));

        int stem = c.DeepStem ? c.StageWidths[0] / 2 : c.StageWidths[0];
        StemConv = Conv(c.InputChannels, stem, c.DeepStem ? 3 : 7, 2);
        StemNorm = Norm(stem);
        if (c.DeepStem)
        {
            LaterStem.Add((Conv(stem, stem, 3, 1), Norm(stem)));
            LaterStem.Add((Conv(stem, c.StageWidths[0], 3, 1), Norm(c.StageWidths[0])));
        }
        int inputs = c.StageWidths[0];
        for (int s = 0; s < 4; s++)
        {
            var stage = new List<Block>();
            int width = c.StageWidths[s + 1], outputs = width * c.Expansion;
            for (int b = 0; b < c.BlockCounts[s]; b++)
            {
                int stride = b == 0 && s > 0 ? 2 : 1;
                Block block = c.Bottleneck
                    ? new Block(Conv(inputs, width, 1, c.StrideInFirstConvolution ? stride : 1), Norm(width),
                        Conv(width, width, 3, c.StrideInFirstConvolution ? 1 : stride), Norm(width),
                        Conv(width, outputs, 1, 1), Norm(outputs), null, null)
                    : new Block(Conv(inputs, width, 3, stride), Norm(width), Conv(width, outputs, 3, 1), Norm(outputs),
                        null, null, null, null);
                if (stride != 1 || inputs != outputs || (c.DeepStem && b == 0))
                    block = block with { DownsampleConv = Conv(inputs, outputs, 1, c.DeepStem ? 1 : stride), PoolShortcut = c.DeepStem && stride != 1, DownsampleNorm = Norm(outputs) };
                stage.Add(block);
                inputs = outputs;
            }
            Stages.Add(stage);
        }
    }

    /// <summary>A basic block (two 3×3 convolutions) or a bottleneck block (with <see cref="Conv3"/>), and its
    /// projection shortcut when it changes the shape.</summary>
    internal sealed record Block(ConvolutionalLayer<T> Conv1, LayerBase<T> Norm1,
        ConvolutionalLayer<T> Conv2, LayerBase<T> Norm2,
        ConvolutionalLayer<T>? Conv3, LayerBase<T>? Norm3,
        ConvolutionalLayer<T>? DownsampleConv, LayerBase<T>? DownsampleNorm)
    {
        public LayerBase<T> LastNorm => Norm3 ?? Norm2;

        /// <summary>Whether a 2×2 average-pool halves the shortcut before its projection.</summary>
        public bool PoolShortcut { get; init; }
    }

    public ResNetTrunkConfiguration Configuration { get; }

    private readonly List<LayerBase<T>> _owned = new();

    /// <summary>The layers this trunk added to its owner's list, in order.</summary>
    public IReadOnlyList<LayerBase<T>> OwnedLayers => _owned;
    public ConvolutionalLayer<T> StemConv { get; }
    public LayerBase<T> StemNorm { get; }

    /// <summary>The second and third stem convolutions of a <see cref="ResNetTrunkConfiguration.DeepStem"/>.</summary>
    public List<(ConvolutionalLayer<T> Conv, LayerBase<T> Norm)> LaterStem { get; } = new();
    public List<List<Block>> Stages { get; } = new();

    /// <summary>The stem: convolution, BatchNorm, ReLU and the padded max-pool, on <c>[B, C, H, W]</c>.</summary>
    public Tensor<T> Stem(Tensor<T> image)
    {
        var x = _engine.ReLU(StemNorm.Forward(StemConv.Forward(image)));
        foreach (var (conv, norm) in LaterStem) x = _engine.ReLU(norm.Forward(conv.Forward(x)));
        return AiDotNet.ComputerVision.CvTensorOps<T>.MaxPoolPadded(x, kernelSize: 3, stride: 2, padding: 1);
    }

    /// <summary>The four stage outputs C2–C5 (strides 4, 8, 16 and 32) of an image batch <c>[B, C, H, W]</c>.</summary>
    public List<Tensor<T>> Forward(Tensor<T> image)
    {
        var x = Stem(image);
        var outputs = new List<Tensor<T>>(4);
        foreach (var stage in Stages)
        {
            foreach (var block in stage) x = Run(block, x);
            outputs.Add(x);
        }
        return outputs;
    }

    /// <summary>The outputs of the first <paramref name="stages"/> stages (C2 onwards) of an image batch, for networks
    /// that use a truncated trunk (XMem's and DEVA's encoders stop after <c>layer3</c>).</summary>
    public List<Tensor<T>> Forward(Tensor<T> image, int stages)
    {
        if (stages < 1 || stages > Stages.Count) throw new ArgumentOutOfRangeException(nameof(stages));
        var x = Stem(image);
        var outputs = new List<Tensor<T>>(stages);
        for (int s = 0; s < stages; s++)
        {
            foreach (var block in Stages[s]) x = Run(block, x);
            outputs.Add(x);
        }
        return outputs;
    }

    /// <summary>The layers of the stem and the first <paramref name="stages"/> stages, in <see cref="OwnedLayers"/> order.</summary>
    public IEnumerable<LayerBase<T>> LayersThrough(int stages)
    {
        var excluded = new HashSet<LayerBase<T>>(Stages.Skip(stages).SelectMany(stage => stage).SelectMany(block =>
            new LayerBase<T>?[] { block.Conv1, block.Norm1, block.Conv2, block.Norm2, block.Conv3, block.Norm3, block.DownsampleConv, block.DownsampleNorm })
            .OfType<LayerBase<T>>());
        return _owned.Where(layer => !excluded.Contains(layer));
    }

    private Tensor<T> Run(Block block, Tensor<T> input)
    {
        var y = _engine.ReLU(block.Norm1.Forward(block.Conv1.Forward(input)));
        y = block.Norm2.Forward(block.Conv2.Forward(y));
        if (block.Conv3 is not null && block.Norm3 is not null)
            y = block.Norm3.Forward(block.Conv3.Forward(_engine.ReLU(y)));
        var identity = block.DownsampleConv is not null && block.DownsampleNorm is not null
            ? block.DownsampleNorm.Forward(block.DownsampleConv.Forward(
                block.PoolShortcut ? AiDotNet.ComputerVision.CvTensorOps<T>.AveragePool2x2Ceil(input) : input))
            : input;
        return _engine.ReLU(_engine.TensorAdd(y, identity));
    }

    private IEnumerable<(string Name, ConvolutionalLayer<T> Conv, LayerBase<T> Norm)> Named()
    {
        yield return ("conv1", StemConv, StemNorm);
        for (int i = 0; i < LaterStem.Count; i++) yield return ($"stem{i + 2}.conv1", LaterStem[i].Conv, LaterStem[i].Norm);
        for (int s = 0; s < Stages.Count; s++)
            for (int b = 0; b < Stages[s].Count; b++)
            {
                var block = Stages[s][b];
                string p = $"layer{s + 1}.{b}";
                yield return ($"{p}.conv1", block.Conv1, block.Norm1);
                yield return ($"{p}.conv2", block.Conv2, block.Norm2);
                if (block.Conv3 is not null && block.Norm3 is not null) yield return ($"{p}.conv3", block.Conv3, block.Norm3);
                if (block.DownsampleConv is not null && block.DownsampleNorm is not null)
                    yield return ($"{p}.downsample.0", block.DownsampleConv, block.DownsampleNorm);
            }
    }

    private static string NormName(string convName) => convName switch
    {
        "conv1" => "bn1",
        _ when convName.EndsWith(".downsample.0", StringComparison.Ordinal) => convName.Substring(0, convName.Length - 1) + "1",
        _ => convName.Substring(0, convName.Length - 5) + "bn" + convName.Substring(convName.Length - 1)
    };

    /// <summary>torchvision's initialization: Kaiming-normal convolutions (fan-out, ReLU gain), BatchNorm scale 1 and
    /// shift 0, and with <see cref="ResNetTrunkConfiguration.ZeroInitResidual"/> each block's last scale 0.</summary>
    public void InitializeLikeReference(Random random)
    {
        foreach (var (_, conv, norm) in Named())
        {
            int outputs = conv.OutputDepth, inputs = conv.InputDepth, k = conv.KernelSize;
            // The authors of the deep-stem trunk leave PyTorch's default start: uniform within 1 / sqrt(fan-in).
            conv.SetParameters(Configuration.DeepStem
                ? Uniform(random, outputs * inputs * k * k, 1.0 / Math.Sqrt((double)inputs * k * k))
                : TextToSpeech.CodecBased.TorchParameters.Gaussian<T>(random, outputs * inputs * k * k,
                    Math.Sqrt(2.0 / ((double)outputs * k * k))));
            SetNorm(norm, Fill(outputs, 1.0), new double[outputs], new double[outputs], Fill(outputs, 1.0));
        }
        if (Configuration.ZeroInitResidual)
            foreach (var block in Stages.SelectMany(s => s))
            {
                int channels = Channels(block.LastNorm);
                SetNorm(block.LastNorm, new double[channels], new double[channels], new double[channels], Fill(channels, 1.0));
            }
        static double[] Fill(int count, double value) => Enumerable.Repeat(value, count).ToArray();
    }

    private static int Channels(LayerBase<T> norm)
        => norm is FrozenBatchNormLayer<T> frozen ? frozen.Scale.Length : ((BatchNormalizationLayer<T>)norm).GetGamma().Length;

    /// <summary>Writes a norm's affine and statistics (BatchNorm through its parameters, FrozenBatchNorm into its buffers).</summary>
    private static void SetNorm(LayerBase<T> norm, double[] gamma, double[] beta, double[] mean, double[] variance)
    {
        if (norm is BatchNormalizationLayer<T> batchNorm)
        {
            TextToSpeech.CodecBased.TorchParameters.BatchNorm(batchNorm, gamma, beta, mean, variance);
            return;
        }
        var frozen = (FrozenBatchNormLayer<T>)norm;
        ConversionsHelper.FromDoubles<T>(gamma, frozen.Scale.AsWritableSpan());
        ConversionsHelper.FromDoubles<T>(beta, frozen.Shift.AsWritableSpan());
        ConversionsHelper.FromDoubles<T>(mean, frozen.RunningMean.AsWritableSpan());
        ConversionsHelper.FromDoubles<T>(variance, frozen.RunningVariance.AsWritableSpan());
    }

    private static Vector<T> Uniform(Random random, int count, double bound)
    {
        var values = new Tensor<T>(new[] { count });
        AiDotNet.ComputerVision.CvTensorOps<T>.FillUniform(values, random, bound);
        return new Vector<T>(values.ToArray());
    }

    /// <summary>Loads a torchvision ResNet state dict (<c>conv1</c>, <c>bn1</c>, <c>layerN.i.convK</c>,
    /// <c>layerN.i.bnK</c>, <c>layerN.i.downsample.{0,1}</c>), given a reader of a named tensor of a given shape.</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>Loads a torchvision ResNet state dict straight from <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        foreach (var (name, conv, norm) in Named())
        {
            int outputs = conv.OutputDepth, inputs = conv.InputDepth, k = conv.KernelSize;
            TextToSpeech.CodecBased.TorchParameters.Conv2d(conv, source, $"{name}.weight", new[] { outputs, inputs, k, k }, null);
            var shape = new[] { outputs };
            string prefix = NormName(name) + ".";
            SetNorm(norm, source.Read(prefix + "weight", shape), source.Read(prefix + "bias", shape),
                source.Read(prefix + "running_mean", shape), source.Read(prefix + "running_var", shape));
        }
    }
}
