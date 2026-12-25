using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>Swin UNETR's network configuration (MONAI <c>SwinUNETR</c> defaults).</summary>
internal sealed record SwinUNETRConfiguration
{
    /// <summary>2 for images, 3 for volumes (the paper's setting).</summary>
    public int SpatialDims { get; init; } = 3;

    /// <summary>Input channels (imaging modalities; four MRI sequences for BraTS).</summary>
    public int InputChannels { get; init; } = 1;

    /// <summary>Output channels (classes).</summary>
    public int Classes { get; init; } = 14;

    /// <summary>The embedding width (<c>feature_size</c>; 48 in the papers).</summary>
    public int FeatureSize { get; init; } = 48;

    /// <summary>Swin blocks per stage (2, 2, 2, 2).</summary>
    public int[] Depths { get; init; } = { 2, 2, 2, 2 };

    /// <summary>Attention heads per stage (3, 6, 12, 24).</summary>
    public int[] Heads { get; init; } = { 3, 6, 12, 24 };

    /// <summary>The window side (7).</summary>
    public int Window { get; init; } = 7;

    /// <summary>The MLP width over the stage width (4).</summary>
    public int MlpRatio { get; init; } = 4;

    /// <summary>The embedding, attention-projection and MLP dropout (<c>drop_rate</c>, 0).</summary>
    public double DropRate { get; init; }

    /// <summary>How much each spatial side shrinks before the deepest features: the patch embedding's 2 and four merges.</summary>
    internal const int Divisor = 32;
}

/// <summary>
/// Swin UNETR (Hatamizadeh et al. 2022) as MONAI's <c>monai.networks.nets.SwinUNETR</c> (1.5.1) builds it with its
/// defaults, the implementation the authors trained.
/// </summary>
/// <remarks>
/// <para>
/// <b>Encoder.</b> A 2x2(x2) stride-2 convolution embeds the input; four stages of shifted-window Swin blocks (pre-norm,
/// windows of 7 with relative position bias, every second block shifted by 3 with the cross-region mask, exact-GELU MLP
/// of ratio 4) each end with patch merging (the 2x2(x2) neighbourhood concatenated in MONAI v0.9 order, LayerNorm, a
/// bias-free linear map to twice the width). A map not larger than the window is attended as one window and not
/// shifted; a map that is not a multiple of the window is zero-padded at the end. The embedding and every stage's
/// output, normalized over channels without affine parameters, are the five hidden states.
/// </para>
/// <para>
/// <b>Decoder.</b> Residual UNETR blocks (two 3x3(x3) bias-free convolutions with instance norm and LeakyReLU 0.01, a
/// 1x1(x1) projection when the width changes) encode the input and the first three hidden states; the deepest state
/// passes through one too; five up blocks each upsample by a bias-free 2x2(x2) transposed convolution, concatenate the
/// skip and run a residual block; a 1x1(x1) convolution gives the logits at the input's resolution.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class SwinUNETRNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count, or a layer of another kind or size,
    /// as a 2D model's against a 3D one) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
    {
        if (previousLayers is null) throw new ArgumentNullException(nameof(previousLayers));
        if (replacementLayers is null) throw new ArgumentNullException(nameof(replacementLayers));
        if (previousLayers.Count == replacementLayers.Count)
        {
            for (int i = 0; i < previousLayers.Count; i++)
            {
                AiDotNet.Interfaces.ILayer<T> have = previousLayers[i], saved = replacementLayers[i];
                if (have.GetType() != saved.GetType() || have.ParameterCount != saved.ParameterCount)
                    throw new System.IO.InvalidDataException(
                        $"The saved SwinUNETR's layer {i} ({saved.GetType().Name}, {saved.ParameterCount} parameters) does not match this " +
                        $"network's ({have.GetType().Name}, {have.ParameterCount}); build the model with the options it was saved with " +
                        "(SpatialDimensions, ModelSize, NumClasses) before loading it.");
            }
        }
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "SwinUNETR");
    }

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int[] _fullIndex;
    private readonly Dictionary<int, Tensor<int>> _indexCache = new();
    private readonly Dictionary<string, Tensor<T>> _maskCache = new();
    private string? _maskGeometry;

    /// <summary>The shifted-window masks held for the current input size.</summary>
    internal int CachedMaskCount => _maskCache.Count;

    /// <summary>A Swin block (<c>SwinTransformerBlock</c>).</summary>
    internal sealed record SwinBlock(LayerNormalizationLayer<T> Norm1, DenseLayer<T> Qkv, BiasFreeLinearLayer<T> BiasTable,
        DenseLayer<T> Proj, DropoutLayer<T> ProjDrop, LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2,
        DropoutLayer<T> MlpDrop1, DropoutLayer<T> MlpDrop2, int Heads, bool Shifted);

    /// <summary>A stage (<c>BasicLayer</c>): its blocks and the closing patch merging.</summary>
    internal sealed record Stage(List<SwinBlock> Blocks, LayerNormalizationLayer<T> MergeNorm, BiasFreeLinearLayer<T> Reduction, int Channels);

    /// <summary>A residual UNETR block (<c>UnetResBlock</c>).</summary>
    internal sealed record ResBlock(SpatialConvolutionLayer<T> Conv1, InstanceNormalizationLayer<T> Norm1,
        SpatialConvolutionLayer<T> Conv2, InstanceNormalizationLayer<T> Norm2,
        SpatialConvolutionLayer<T>? Conv3, InstanceNormalizationLayer<T>? Norm3);

    /// <summary>An up block (<c>UnetrUpBlock</c>).</summary>
    internal sealed record UpBlock(SpatialConvolutionLayer<T> Up, ResBlock Block);

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    internal SwinUNETRNetwork(IEngine engine, List<LayerBase<T>> layers, SwinUNETRConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.SpatialDims != 2 && c.SpatialDims != 3) throw new ArgumentException("Swin UNETR runs in 2D or 3D.", nameof(configuration));
        if (c.Depths.Length != 4 || c.Heads.Length != 4 || c.Depths.Any(d => d < 1))
            throw new ArgumentException("Swin UNETR has four stages of at least one block.", nameof(configuration));
        if (c.FeatureSize <= 0 || c.FeatureSize % 12 != 0)
            throw new ArgumentException("The feature size must be a positive multiple of 12 (MONAI's requirement).", nameof(configuration));
        for (int s = 0; s < 4; s++)
            if (c.Heads[s] <= 0 || (c.FeatureSize << s) % c.Heads[s] != 0)
                throw new ArgumentException($"Stage {s + 1}'s width does not divide by its {c.Heads[s]} heads.", nameof(configuration));
        if (c.Window <= 0 || c.InputChannels <= 0 || c.Classes <= 0)
            throw new ArgumentException("The window, input channels and classes must be positive.", nameof(configuration));
        _constructionEngine = engine;
        Configuration = c;
        _fullIndex = RelativePositionIndex(c.Window, c.SpatialDims);

        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        // Sized now, so the model's parameters are all there before its first forward.
        DenseLayer<T> Linear(int inputs, int outputs)
        {
            var dense = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
            dense.ResolveFromShape(new[] { 1, inputs });
            return dense;
        }
        int dims = c.SpatialDims, fs = c.FeatureSize;

        PatchEmbedding = Add(new SpatialConvolutionLayer<T>(dims, c.InputChannels, fs, 2, 2, 0, bias: true));
        EmbeddingDropout = Add(new DropoutLayer<T>(c.DropRate));
        int tableRows = (int)Math.Pow(2 * c.Window - 1, dims);
        for (int s = 0; s < 4; s++)
        {
            int width = fs << s;
            var blocks = new List<SwinBlock>();
            for (int i = 0; i < c.Depths[s]; i++)
            {
                var norm1 = Add(new LayerNormalizationLayer<T>(width, 1e-5));
                var qkv = Linear(width, 3 * width);
                var table = Add(new BiasFreeLinearLayer<T>(1, tableRows * c.Heads[s]));
                var proj = Linear(width, width);
                var projDrop = Add(new DropoutLayer<T>(c.DropRate));
                var norm2 = Add(new LayerNormalizationLayer<T>(width, 1e-5));
                var fc1 = Linear(width, c.MlpRatio * width);
                var fc2 = Linear(c.MlpRatio * width, width);
                blocks.Add(new SwinBlock(norm1, qkv, table, proj, projDrop, norm2, fc1, fc2,
                    Add(new DropoutLayer<T>(c.DropRate)), Add(new DropoutLayer<T>(c.DropRate)), c.Heads[s], i % 2 == 1));
            }
            int merged = (1 << dims) * width;
            Stages.Add(new Stage(blocks, Add(new LayerNormalizationLayer<T>(merged, 1e-5)), Add(new BiasFreeLinearLayer<T>(merged, 2 * width)), width));
        }
        EncoderLayerCount = layers.Count;

        ResBlock Res(int inputs, int outputs)
        {
            var conv1 = Add(new SpatialConvolutionLayer<T>(dims, inputs, outputs, 3, 1, 1, bias: false));
            var norm1 = Add(new InstanceNormalizationLayer<T>(outputs, 1e-5, affine: false));
            var conv2 = Add(new SpatialConvolutionLayer<T>(dims, outputs, outputs, 3, 1, 1, bias: false));
            var norm2 = Add(new InstanceNormalizationLayer<T>(outputs, 1e-5, affine: false));
            bool project = inputs != outputs;
            return new ResBlock(conv1, norm1, conv2, norm2,
                project ? Add(new SpatialConvolutionLayer<T>(dims, inputs, outputs, 1, 1, 0, bias: false)) : null,
                project ? Add(new InstanceNormalizationLayer<T>(outputs, 1e-5, affine: false)) : null);
        }
        UpBlock Up(int inputs, int outputs)
            => new(Add(new SpatialConvolutionLayer<T>(dims, inputs, outputs, 2, 2, 0, bias: false, transposed: true)), Res(2 * outputs, outputs));

        Encoder1 = Res(c.InputChannels, fs);
        Encoder2 = Res(fs, fs);
        Encoder3 = Res(2 * fs, 2 * fs);
        Encoder4 = Res(4 * fs, 4 * fs);
        Encoder10 = Res(16 * fs, 16 * fs);
        Decoder5 = Up(16 * fs, 8 * fs);
        Decoder4 = Up(8 * fs, 4 * fs);
        Decoder3 = Up(4 * fs, 2 * fs);
        Decoder2 = Up(2 * fs, fs);
        Decoder1 = Up(fs, fs);
        Head = Add(new SpatialConvolutionLayer<T>(dims, fs, c.Classes, 1, 1, 0, bias: true));
    }

    /// <summary>The configuration.</summary>
    internal SwinUNETRConfiguration Configuration { get; }

    /// <summary>How many of the layers the Swin encoder owns (they come first).</summary>
    internal int EncoderLayerCount { get; }

    internal SpatialConvolutionLayer<T> PatchEmbedding { get; }

    internal DropoutLayer<T> EmbeddingDropout { get; }

    internal List<Stage> Stages { get; } = new();

    internal ResBlock Encoder1 { get; }

    internal ResBlock Encoder2 { get; }

    internal ResBlock Encoder3 { get; }

    internal ResBlock Encoder4 { get; }

    internal ResBlock Encoder10 { get; }

    internal UpBlock Decoder5 { get; }

    internal UpBlock Decoder4 { get; }

    internal UpBlock Decoder3 { get; }

    internal UpBlock Decoder2 { get; }

    internal UpBlock Decoder1 { get; }

    internal SpatialConvolutionLayer<T> Head { get; }

    /// <summary>The logits <c>[B, classes, ...]</c> of inputs <c>[B, C, ...]</c> whose sides are multiples of 32.</summary>
    internal Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var c = Configuration;
        if (input.Rank != c.SpatialDims + 2 || input.Shape[1] != c.InputChannels)
            throw new ArgumentException($"Expected [B, {c.InputChannels}, ...] with {c.SpatialDims} spatial axes, got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        for (int a = 2; a < input.Rank; a++)
            if (input.Shape[a] % SwinUNETRConfiguration.Divisor != 0)
                throw new ArgumentException($"Every spatial side must be a multiple of {SwinUNETRConfiguration.Divisor}, got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        // The shifted-window masks depend only on the input's spatial size; only the current size's are kept, so a
        // run over many sizes does not retain a mask set per size (a 96³ float64 input's first-stage mask is ~320 MB).
        string geometry = string.Join(",", input.Shape.ToArray().Skip(2));
        if (geometry != _maskGeometry)
        {
            _maskCache.Clear();
            _maskGeometry = geometry;
        }

        var hidden = new List<Tensor<T>>();
        var x = EmbeddingDropout.Forward(PatchEmbedding.Forward(input));
        hidden.Add(NormalizeChannels(x));
        foreach (var stage in Stages)
        {
            x = RunStage(stage, x);
            hidden.Add(NormalizeChannels(x));
        }

        var enc0 = RunRes(Encoder1, input);
        var enc1 = RunRes(Encoder2, hidden[0]);
        var enc2 = RunRes(Encoder3, hidden[1]);
        var enc3 = RunRes(Encoder4, hidden[2]);
        var dec4 = RunRes(Encoder10, hidden[4]);
        var dec3 = RunUp(Decoder5, dec4, hidden[3]);
        var dec2 = RunUp(Decoder4, dec3, enc3);
        var dec1 = RunUp(Decoder3, dec2, enc2);
        var dec0 = RunUp(Decoder2, dec1, enc1);
        return Head.Forward(RunUp(Decoder1, dec0, enc0));
    }

    // proj_out(normalize=True): F.layer_norm over the channels, without affine parameters (ε 1e-5).
    private Tensor<T> NormalizeChannels(Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        var axis = new[] { 1 };
        var centered = _engine.TensorSubtract(x, _engine.TensorBroadcastTo(_engine.ReduceMean(x, axis, keepDims: true), shape));
        var variance = _engine.ReduceMean(_engine.TensorMultiply(centered, centered), axis, keepDims: true);
        var scale = _engine.TensorSqrt(_engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)));
        return _engine.TensorDivide(centered, _engine.TensorBroadcastTo(scale, shape));
    }

    private Tensor<T> LeakyRelu(Tensor<T> x) => _engine.LeakyReLU(x, NumOps.FromDouble(0.01));

    private Tensor<T> RunRes(ResBlock block, Tensor<T> x)
    {
        var y = LeakyRelu(block.Norm1.Forward(block.Conv1.Forward(x)));
        y = block.Norm2.Forward(block.Conv2.Forward(y));
        var residual = block.Conv3 is null || block.Norm3 is null ? x : block.Norm3.Forward(block.Conv3.Forward(x));
        return LeakyRelu(_engine.TensorAdd(y, residual));
    }

    private Tensor<T> RunUp(UpBlock block, Tensor<T> x, Tensor<T> skip)
        => RunRes(block.Block, _engine.TensorConcatenate(new[] { block.Up.Forward(x), skip }, 1));

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    // BasicLayer: channels-last Swin blocks over [B, C, ...], then patch merging.
    private Tensor<T> RunStage(Stage stage, Tensor<T> x)
    {
        int dims = Configuration.SpatialDims, rank = dims + 2;
        var toLast = new[] { 0 }.Concat(Enumerable.Range(2, dims)).Concat(new[] { 1 }).ToArray();
        var toFirst = new[] { 0, rank - 1 }.Concat(Enumerable.Range(1, dims)).ToArray();
        var tokens = _engine.TensorPermute(x, toLast);
        var size = tokens.Shape.ToArray().Skip(1).Take(dims).ToArray();
        // get_window_size: a side not larger than the window is one window and is not shifted.
        var window = size.Select(s => Math.Min(s, Configuration.Window)).ToArray();
        var shift = size.Select(s => s <= Configuration.Window ? 0 : Configuration.Window / 2).ToArray();
        var padded = size.Select((s, i) => (s + window[i] - 1) / window[i] * window[i]).ToArray();
        foreach (var block in stage.Blocks)
            tokens = RunBlock(block, tokens, size, window, block.Shifted ? shift : new int[dims], padded);
        return _engine.TensorPermute(Merge(stage, tokens), toFirst);
    }

    private Tensor<T> RunBlock(SwinBlock block, Tensor<T> x, int[] size, int[] window, int[] shift, int[] padded)
    {
        int dims = size.Length, batch = x.Shape[0], channels = x.Shape[^1];
        var axes = Enumerable.Range(1, dims).ToArray();
        var h = PadEnd(Rows(block.Norm1, x), padded);
        bool shifted = shift.Any(s => s > 0);
        if (shifted) h = _engine.TensorRoll(h, shift.Select((s, i) => (padded[i] - s) % padded[i]).ToArray(), axes);
        var windows = Partition(h, window);
        var attended = Attend(block, windows, batch, window, shifted ? Mask(padded, window, shift) : null);
        h = Reverse(attended, window, padded, batch, channels);
        if (shifted) h = _engine.TensorRoll(h, shift, axes);
        if (!padded.SequenceEqual(size))
            h = _engine.TensorSlice(h, new int[dims + 2], new[] { batch }.Concat(size).Concat(new[] { channels }).ToArray());
        x = _engine.TensorAdd(x, h);
        var m = Rows(block.Fc1, Rows(block.Norm2, x));
        m = block.MlpDrop1.Forward(ActivationHelper.ExactGelu(m, _engine));
        m = block.MlpDrop2.Forward(Rows(block.Fc2, m));
        return _engine.TensorAdd(x, m);
    }

    // Zero-pads [B, s..., C] at the end of every spatial side to `target`.
    private Tensor<T> PadEnd(Tensor<T> x, int[] target)
    {
        for (int i = 0; i < target.Length; i++)
        {
            int have = x.Shape[i + 1];
            if (have == target[i]) continue;
            var zeros = x.Shape.ToArray();
            zeros[i + 1] = target[i] - have;
            x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(zeros) }, i + 1);
        }
        return x;
    }

    // window_partition: [B, s..., C] -> [B · windows, n, C], windows in row-major order within each batch item.
    private Tensor<T> Partition(Tensor<T> x, int[] window)
    {
        int dims = window.Length, channels = x.Shape[^1];
        var split = new List<int> { x.Shape[0] };
        for (int i = 0; i < dims; i++)
        {
            split.Add(x.Shape[i + 1] / window[i]);
            split.Add(window[i]);
        }
        split.Add(channels);
        var order = new[] { 0 }.Concat(Enumerable.Range(0, dims).Select(i => 1 + 2 * i))
            .Concat(Enumerable.Range(0, dims).Select(i => 2 + 2 * i)).Concat(new[] { 2 * dims + 1 }).ToArray();
        var permuted = _engine.TensorPermute(_engine.Reshape(x, split.ToArray()), order);
        int windowVolume = window.Aggregate(1, (a, b) => a * b);
        return _engine.Reshape(permuted, new[] { permuted.Length / (windowVolume * channels), windowVolume, channels });
    }

    // window_reverse: [B · windows, n, C] -> [B, s..., C].
    private Tensor<T> Reverse(Tensor<T> windows, int[] window, int[] padded, int batch, int channels)
    {
        int dims = window.Length;
        var grid = new[] { batch }.Concat(padded.Select((p, i) => p / window[i])).Concat(window).Concat(new[] { channels }).ToArray();
        var order = new List<int> { 0 };
        for (int i = 0; i < dims; i++)
        {
            order.Add(1 + i);
            order.Add(1 + dims + i);
        }
        order.Add(2 * dims + 1);
        var permuted = _engine.TensorPermute(_engine.Reshape(windows, grid), order.ToArray());
        return _engine.Reshape(permuted, new[] { batch }.Concat(padded).Concat(new[] { channels }).ToArray());
    }

    private Tensor<T> Attend(SwinBlock block, Tensor<T> windows, int batch, int[] window, Tensor<T>? mask)
    {
        int bw = windows.Shape[0], n = windows.Shape[1], c = windows.Shape[2], heads = block.Heads, hd = c / heads;
        var qkv = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(Rows(block.Qkv, windows), new[] { bw, n, 3, heads, hd }),
            new[] { 2, 0, 3, 1, 4 }), new[] { 3, bw * heads, n, hd });
        Tensor<T> Part(int index) => _engine.Reshape(_engine.TensorSlice(qkv, new[] { index, 0, 0, 0 }, new[] { 1, bw * heads, n, hd }),
            new[] { bw * heads, n, hd });
        var q = _engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var k = Part(1);
        var v = Part(2);
        var scores = _engine.Reshape(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })), new[] { bw, heads, n, n });

        // relative_position_bias_table[relative_position_index[:n, :n]] -> [heads, n, n].
        var table = _engine.Reshape(block.BiasTable.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }))),
            new[] { block.BiasTable.Weights.Length / heads, heads });
        var bias = _engine.TensorPermute(_engine.Reshape(_engine.TensorIndexSelect(table, Index(n), 0), new[] { n, n, heads }), new[] { 2, 0, 1 });
        scores = _engine.TensorAdd(scores, _engine.TensorBroadcastTo(_engine.Reshape(bias, new[] { 1, heads, n, n }), scores.Shape.ToArray()));
        if (mask is not null)
        {
            int count = mask.Shape[0];
            var grouped = _engine.Reshape(scores, new[] { bw / count, count, heads, n, n });
            grouped = _engine.TensorAdd(grouped, _engine.TensorBroadcastTo(_engine.Reshape(mask, new[] { 1, count, 1, n, n }), grouped.Shape.ToArray()));
            scores = _engine.Reshape(grouped, new[] { bw, heads, n, n });
        }
        var weights = _engine.Reshape(_engine.Softmax(scores, axis: 3), new[] { bw * heads, n, n });
        var context = _engine.Reshape(_engine.BatchMatMul(weights, v), new[] { bw, heads, n, hd });
        context = _engine.Reshape(_engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { bw, n, c });
        return block.ProjDrop.Forward(Rows(block.Proj, context));
    }

    // The flat index of relative_position_index[:n, :n]: the full window's index cut to the first n tokens, as MONAI
    // does when a map smaller than the window shrinks it.
    private Tensor<int> Index(int n)
    {
        if (_indexCache.TryGetValue(n, out var cached)) return cached;
        int full = (int)Math.Pow(Configuration.Window, Configuration.SpatialDims);
        var values = new int[n * n];
        for (int i = 0; i < n; i++)
            Array.Copy(_fullIndex, i * full, values, i * n, n);
        var index = new Tensor<int>(values, new[] { n * n });
        _indexCache[n] = index;
        return index;
    }

    // relative_position_index for a full window: per token pair, the offset in each axis shifted to be non-negative,
    // flattened over the (2w - 1)^dims table.
    private static int[] RelativePositionIndex(int w, int dims)
    {
        int n = (int)Math.Pow(w, dims), span = 2 * w - 1;
        var coords = new int[n, dims];
        for (int t = 0; t < n; t++)
        {
            int rest = t;
            for (int a = dims - 1; a >= 0; a--)
            {
                coords[t, a] = rest % w;
                rest /= w;
            }
        }
        var index = new int[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                int flat = 0;
                for (int a = 0; a < dims; a++) flat = flat * span + coords[i, a] - coords[j, a] + w - 1;
                index[i * n + j] = flat;
            }
        return index;
    }

    // compute_mask: region ids over the padded map, assigned in MONAI's slice order (a side that is not shifted gives
    // an empty middle slice and a last slice over the whole side), partitioned into windows; pairs from different
    // regions get -100.
    private Tensor<T> Mask(int[] padded, int[] window, int[] shift)
    {
        string key = string.Join(",", padded) + "|" + string.Join(",", window) + "|" + string.Join(",", shift);
        if (_maskCache.TryGetValue(key, out var cached)) return cached;
        int dims = padded.Length;
        var ranges = new (int Start, int End)[dims][];
        for (int a = 0; a < dims; a++)
        {
            int size = padded[a], w = window[a], s = shift[a];
            ranges[a] = new[]
            {
                (0, Math.Max(0, size - w)),                       // slice(-w)
                (size - w, s == 0 ? 0 : size - s),                // slice(-w, -s); -0 is 0
                (s == 0 ? 0 : size - s, size),                    // slice(-s, None); -0 is 0
            };
        }
        int total = padded.Aggregate(1, (x, y) => x * y);
        var region = new int[total];
        int id = 0;
        var pick = new int[dims];
        int combos = (int)Math.Pow(3, dims);
        for (int combo = 0; combo < combos; combo++, id++)
        {
            int rest = combo;
            for (int a = dims - 1; a >= 0; a--)
            {
                pick[a] = rest % 3;
                rest /= 3;
            }
            var position = new int[dims];
            for (int flat = 0; flat < total; flat++)
            {
                int r = flat;
                bool inside = true;
                for (int a = dims - 1; a >= 0; a--)
                {
                    position[a] = r % padded[a];
                    r /= padded[a];
                    var (start, end) = ranges[a][pick[a]];
                    if (position[a] < start || position[a] >= end) inside = false;
                }
                if (inside) region[flat] = id;
            }
        }

        var counts = padded.Select((p, i) => p / window[i]).ToArray();
        int windowsCount = counts.Aggregate(1, (x, y) => x * y), n = window.Aggregate(1, (x, y) => x * y);
        var mask = new double[windowsCount * n * n];
        var ids = new int[n];
        var cell = new int[dims];
        var offset = new int[dims];
        for (int win = 0; win < windowsCount; win++)
        {
            int rest = win;
            for (int a = dims - 1; a >= 0; a--)
            {
                cell[a] = rest % counts[a];
                rest /= counts[a];
            }
            for (int t = 0; t < n; t++)
            {
                int r = t;
                for (int a = dims - 1; a >= 0; a--)
                {
                    offset[a] = r % window[a];
                    r /= window[a];
                }
                int flat = 0;
                for (int a = 0; a < dims; a++) flat = flat * padded[a] + cell[a] * window[a] + offset[a];
                ids[t] = region[flat];
            }
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    mask[(win * n + i) * n + j] = ids[i] == ids[j] ? 0.0 : -100.0;
        }
        var tensor = new Tensor<double>(mask, new[] { windowsCount, n, n }).Cast<T>();
        _maskCache[key] = tensor;
        return tensor;
    }

    // PatchMerging (v0.9 order in 3D, PatchMergingV2's in 2D): pad odd sides, concatenate the 2^dims neighbours,
    // LayerNorm, bias-free reduction to twice the width.
    private Tensor<T> Merge(Stage stage, Tensor<T> x)
    {
        int dims = Configuration.SpatialDims, batch = x.Shape[0], channels = x.Shape[^1];
        var size = x.Shape.ToArray().Skip(1).Take(dims).ToArray();
        x = PadEnd(x, size.Select(s => s + s % 2).ToArray());
        var half = size.Select(s => (s + s % 2) / 2).ToArray();
        var split = new List<int> { batch };
        foreach (var h in half)
        {
            split.Add(h);
            split.Add(2);
        }
        split.Add(channels);
        var order = new[] { 0 }.Concat(Enumerable.Range(0, dims).Select(i => 1 + 2 * i))
            .Concat(Enumerable.Range(0, dims).Select(i => 2 + 2 * i)).Concat(new[] { 2 * dims + 1 }).ToArray();
        int neighbours = 1 << dims;
        var grouped = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(x, split.ToArray()), order),
            new[] { batch }.Concat(half).Concat(new[] { neighbours, channels }).ToArray());
        // Neighbour (d, h, w) offsets are flattened as d·4 + h·2 + w. MONAI 3D (v0.9): x0..x7 = (0,0,0), (1,0,0), (0,1,0),
        // (0,0,1), (1,1,0), (1,0,1), (0,1,1), (1,1,1). MONAI 2D: x[:, j::2, i::2] for i, j in product(range(2), range(2)).
        var sequence = dims == 3 ? new[] { 0, 4, 2, 1, 6, 5, 3, 7 } : new[] { 0, 2, 1, 3 };
        var ordered = _engine.TensorIndexSelect(grouped, new Tensor<int>(sequence, new[] { neighbours }), dims + 1);
        var concatenated = _engine.Reshape(ordered, new[] { batch }.Concat(half).Concat(new[] { neighbours * channels }).ToArray());
        return Rows(stage.Reduction, Rows(stage.MergeNorm, concatenated));
    }

    /// <summary>Sets the reference's initial values where they differ from the layers' own: the relative position bias
    /// tables (truncated normal, std 0.02).</summary>
    internal void Initialize(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        foreach (var block in Stages.SelectMany(s => s.Blocks))
        {
            int count = block.BiasTable.Weights.Length;
            var values = new double[count];
            for (int i = 0; i < count; i++) values[i] = 0.02 * Gaussian(random);
            TorchParameters.Linear(block.BiasTable, 1, count, values);
        }
    }

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>Loads a MONAI <c>SwinUNETR.state_dict()</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        PatchEmbedding.Load(source, "swinViT.patch_embed.proj.weight", "swinViT.patch_embed.proj.bias");
        for (int s = 0; s < 4; s++)
        {
            var stage = Stages[s];
            int width = stage.Channels;
            string prefix = $"swinViT.layers{s + 1}.0.";
            for (int i = 0; i < stage.Blocks.Count; i++)
            {
                var block = stage.Blocks[i];
                string p = $"{prefix}blocks.{i}.";
                TorchParameters.LayerNorm(_engine, block.Norm1, source, p + "norm1.weight", p + "norm1.bias");
                TorchParameters.LayerNorm(_engine, block.Norm2, source, p + "norm2.weight", p + "norm2.bias");
                int count = block.BiasTable.Weights.Length;
                TorchParameters.Linear(block.BiasTable, 1, count, source, p + "attn.relative_position_bias_table", new[] { count / block.Heads, block.Heads });
                TorchParameters.Linear(_engine, block.Qkv, width, 3 * width, source, p + "attn.qkv.weight", p + "attn.qkv.bias");
                TorchParameters.Linear(_engine, block.Proj, width, width, source, p + "attn.proj.weight", p + "attn.proj.bias");
                TorchParameters.Linear(_engine, block.Fc1, width, c.MlpRatio * width, source, p + "mlp.linear1.weight", p + "mlp.linear1.bias");
                TorchParameters.Linear(_engine, block.Fc2, c.MlpRatio * width, width, source, p + "mlp.linear2.weight", p + "mlp.linear2.bias");
            }
            int merged = (1 << c.SpatialDims) * width;
            TorchParameters.LayerNorm(_engine, stage.MergeNorm, source, prefix + "downsample.norm.weight", prefix + "downsample.norm.bias");
            TorchParameters.Linear(stage.Reduction, merged, 2 * width, source, prefix + "downsample.reduction.weight");
        }

        LoadRes(Encoder1, source, "encoder1.layer.");
        LoadRes(Encoder2, source, "encoder2.layer.");
        LoadRes(Encoder3, source, "encoder3.layer.");
        LoadRes(Encoder4, source, "encoder4.layer.");
        LoadRes(Encoder10, source, "encoder10.layer.");
        LoadUp(Decoder5, source, "decoder5.");
        LoadUp(Decoder4, source, "decoder4.");
        LoadUp(Decoder3, source, "decoder3.");
        LoadUp(Decoder2, source, "decoder2.");
        LoadUp(Decoder1, source, "decoder1.");
        Head.Load(source, "out.conv.conv.weight", "out.conv.conv.bias");
    }

    // Instance norm without affine parameters has nothing to load.
    private static void LoadRes(ResBlock block, TorchTensorSource source, string prefix)
    {
        block.Conv1.Load(source, prefix + "conv1.conv.weight", null);
        block.Conv2.Load(source, prefix + "conv2.conv.weight", null);
        block.Conv3?.Load(source, prefix + "conv3.conv.weight", null);
    }

    private static void LoadUp(UpBlock block, TorchTensorSource source, string prefix)
    {
        block.Up.Load(source, prefix + "transp_conv.conv.weight", null);
        LoadRes(block.Block, source, prefix + "conv_block.");
    }
}
