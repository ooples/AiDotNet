using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// MedNeXt's block (Roy et al. 2023): a depthwise k-convolution, group norm with one group per channel, a 1x1
/// expansion by the ratio with GELU, and a 1x1 projection, with a residual. The down block's depthwise convolution
/// has stride 2 and its residual is a strided 1x1 convolution; the up block's is a stride-2 depthwise transposed
/// convolution (and a stride-2 1x1 transposed residual), padded by one leading zero per spatial axis.
/// </summary>
internal sealed class MedNeXtBlock<T>
{
    internal enum Kind { Plain, Down, Up }

    private readonly Kind _kind;
    private readonly int _spatialDims;
    private readonly bool _residual;
    private readonly LayerBase<T> _depthwise;
    private readonly LayerBase<T> _norm;
    private readonly LayerBase<T> _expand;
    private readonly LayerBase<T> _gelu;
    private readonly LayerBase<T> _project;
    private readonly LayerBase<T>? _resample;

    internal MedNeXtBlock(UNetLayerFactory<T> factory, Kind kind, int inChannels, int outChannels, int expansion,
        int kernel, bool residual, List<LayerBase<T>> layers)
    {
        _kind = kind;
        _spatialDims = factory.SpatialDims;
        _residual = residual;
        // The up block's transposed depthwise convolution runs as a stride-1 depthwise convolution over the
        // zero-inserted input with the spatially flipped kernel.
        int stride = kind == Kind.Down ? 2 : 1;
        _depthwise = factory.SpatialDims == 2
            ? new ConvolutionalLayer<T>(inChannels, kernel, stride, kernel / 2, (IActivationFunction<T>)new IdentityActivation<T>(),
                initializationStrategy: null, nonlinearityForInit: null, groups: inChannels, biasMode: BiasMode.Always)
            : new DepthwiseConv3DLayer<T>(inChannels, kernel, stride);
        _norm = UNetLayerFactory<T>.InstanceNorm(inChannels);
        _expand = factory.Convolution(expansion * inChannels, 1, 1, 0);
        _gelu = new ActivationLayer<T>((IActivationFunction<T>)new ExactGELUActivation<T>());
        _project = factory.Convolution(outChannels, 1, 1, 0);
        layers.Add(_depthwise);
        layers.Add(_norm);
        layers.Add(_expand);
        layers.Add(_gelu);
        layers.Add(_project);
        if (kind != Kind.Plain && residual)
        {
            // Down: 1x1 stride-2 convolution. Up: 1x1 stride-2 transposed convolution = 1x1 over the zero-inserted input.
            _resample = factory.Convolution(outChannels, 1, kind == Kind.Down ? 2 : 1, 0);
            layers.Add(_resample);
        }
    }

    internal Tensor<T> Forward(Tensor<T> x)
    {
        var source = _kind == Kind.Up ? UNetResampling<T>.ZeroInsert(x, _spatialDims) : x;
        var y = _project.Forward(_gelu.Forward(_expand.Forward(_norm.Forward(_depthwise.Forward(source)))));
        var engine = AiDotNetEngine.Current;
        if (_kind == Kind.Plain) return _residual ? engine.TensorAdd(x, y) : y;
        if (_kind == Kind.Up) y = UNetResampling<T>.PadLeading(y, _spatialDims);
        if (_resample is null) return y;
        var shortcut = _resample.Forward(source);
        if (_kind == Kind.Up) shortcut = UNetResampling<T>.PadLeading(shortcut, _spatialDims);
        return engine.TensorAdd(y, shortcut);
    }

    /// <summary>Loads <c>{prefix}.conv1/norm/conv2/conv3/res_conv</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        if (_kind == Kind.Up) UNetLayerFactory<T>.LoadFlippedTransposedDepthwise(source, _depthwise, prefix + ".conv1");
        else UNetLayerFactory<T>.LoadConvolution(source, _depthwise, prefix + ".conv1");
        UNetLayerFactory<T>.LoadConvolution(source, _norm, prefix + ".norm");
        UNetLayerFactory<T>.LoadConvolution(source, _expand, prefix + ".conv2");
        UNetLayerFactory<T>.LoadConvolution(source, _project, prefix + ".conv3");
        if (_resample is null) return;
        if (_kind == Kind.Up) UNetLayerFactory<T>.LoadPointwiseTransposed(source, _resample, prefix + ".res_conv");
        else UNetLayerFactory<T>.LoadConvolution(source, _resample, prefix + ".res_conv");
    }
}

/// <summary>Parameter-free resampling steps shared by the U-Nets.</summary>
internal static class UNetResampling<T>
{
    /// <summary>
    /// Inserts a zero between neighbours along every spatial axis (<c>L -> 2L - 1</c>): the input a stride-2
    /// transposed convolution convolves.
    /// </summary>
    internal static Tensor<T> ZeroInsert(Tensor<T> x, int spatialDims)
    {
        var engine = AiDotNetEngine.Current;
        for (int axis = 2; axis < 2 + spatialDims; axis++)
        {
            int[] shape = x.Shape.ToArray();
            int length = shape[axis];
            var split = shape.Take(axis + 1).Concat(new[] { 1 }).Concat(shape.Skip(axis + 1)).ToArray();
            var column = engine.Reshape(x, split);
            var paired = engine.TensorConcatenate(new[] { column, new Tensor<T>(split) }, axis + 1);
            var merged = shape.ToArray();
            merged[axis] = 2 * length;
            x = engine.TensorNarrow(engine.Reshape(paired, merged), axis, 0, 2 * length - 1);
        }
        return x;
    }

    /// <summary><c>F.interpolate(x, scale_factor=factor, mode='nearest')</c> along every spatial axis.</summary>
    internal static Tensor<T> NearestUpsample(Tensor<T> x, int spatialDims, int factor)
    {
        if (factor == 1) return x;
        var engine = AiDotNetEngine.Current;
        for (int axis = 2; axis < 2 + spatialDims; axis++)
        {
            int[] shape = x.Shape.ToArray();
            var split = shape.Take(axis + 1).Concat(new[] { 1 }).Concat(shape.Skip(axis + 1)).ToArray();
            var repeated = (int[])split.Clone();
            repeated[axis + 1] = factor;
            var merged = (int[])shape.Clone();
            merged[axis] = shape[axis] * factor;
            x = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(x, split), repeated), merged);
        }
        return x;
    }

    /// <summary><c>F.pad(x, (1, 0) per spatial axis)</c>: one leading zero along every spatial axis.</summary>
    internal static Tensor<T> PadLeading(Tensor<T> x, int spatialDims)
    {
        var engine = AiDotNetEngine.Current;
        for (int axis = 2; axis < 2 + spatialDims; axis++)
        {
            int[] shape = x.Shape.ToArray();
            shape[axis] = 1;
            x = engine.TensorConcatenate(new[] { new Tensor<T>(shape), x }, axis);
        }
        return x;
    }
}

/// <summary>
/// MedNeXt v1 (Roy et al., MICCAI 2023; nnunet_mednext's <c>MedNeXt</c>): a 1x1 stem to 32 channels, four encoder
/// stages of MedNeXt blocks each followed by a down block doubling the channels, a bottleneck, four up blocks each
/// added to the matching encoder output and followed by more blocks, and a 1x1 output head, plus deep-supervision
/// heads on the bottleneck and the three lower decoder stages.
/// </summary>
internal sealed class MedNeXtNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "MedNeXt");

    private const int Stages = 9;
    private readonly LayerBase<T> _stem;
    private readonly MedNeXtBlock<T>[][] _blocks = new MedNeXtBlock<T>[Stages][];
    private readonly MedNeXtBlock<T>[] _down = new MedNeXtBlock<T>[4];
    private readonly MedNeXtBlock<T>[] _up = new MedNeXtBlock<T>[4];
    private readonly LayerBase<T>[] _out = new LayerBase<T>[5];

    /// <param name="spatialDims">2 or 3.</param>
    /// <param name="inputChannels">Image channels.</param>
    /// <param name="numClasses">Segmentation classes.</param>
    /// <param name="width">Channels after the stem (32).</param>
    /// <param name="expansion">Expansion ratio per stage (encoder 0-3, bottleneck, decoder 3-0).</param>
    /// <param name="blockCounts">Blocks per stage, in the same order.</param>
    /// <param name="kernel">Depthwise kernel side (3, or 5 for the k5 variants).</param>
    /// <param name="layers">Receives every layer.</param>
    internal MedNeXtNetwork(int spatialDims, int inputChannels, int numClasses, int width, int[] expansion,
        int[] blockCounts, int kernel, List<LayerBase<T>> layers)
    {
        if (expansion is null || expansion.Length != Stages) throw new ArgumentException("Nine expansion ratios are needed.", nameof(expansion));
        if (blockCounts is null || blockCounts.Length != Stages) throw new ArgumentException("Nine block counts are needed.", nameof(blockCounts));
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        var factory = new UNetLayerFactory<T>(spatialDims);
        SpatialDims = spatialDims;
        _stem = factory.Convolution(width, 1, 1, 0);
        layers.Add(_stem);
        for (int s = 0; s < Stages; s++)
        {
            // Stage s runs at level min(s, 8 - s): channels width · 2^level.
            int level = Math.Min(s, Stages - 1 - s);
            int channels = width << level;
            if (s >= 5)
            {
                int u = Stages - 1 - s;   // up_3 .. up_0
                _up[u] = new MedNeXtBlock<T>(factory, MedNeXtBlock<T>.Kind.Up, channels * 2, channels, expansion[s], kernel, true, layers);
            }
            _blocks[s] = new MedNeXtBlock<T>[blockCounts[s]];
            for (int j = 0; j < blockCounts[s]; j++)
                _blocks[s][j] = new MedNeXtBlock<T>(factory, MedNeXtBlock<T>.Kind.Plain, channels, channels, expansion[s], kernel, true, layers);
            if (s < 4)
                _down[s] = new MedNeXtBlock<T>(factory, MedNeXtBlock<T>.Kind.Down, channels, channels * 2, expansion[s + 1], kernel, true, layers);
            if (s == 3) EncoderLayerCount = layers.Count;
        }
        for (int i = 0; i < 5; i++)
        {
            _out[i] = factory.Convolution(numClasses, 1, 1, 0);
            layers.Add(_out[i]);
        }
    }

    internal int SpatialDims { get; }

    internal int EncoderLayerCount { get; }

    /// <summary>Every spatial side must be a multiple of this (four halvings).</summary>
    internal static int Downsampling => 16;

    /// <summary>The full-resolution logits.</summary>
    internal Tensor<T> Forward(Tensor<T> input) => ForwardDeepSupervision(input, deepSupervision: false)[0];

    /// <summary>
    /// The logits, then (with deep supervision) the heads on decoder stages 1, 2, 3 and the bottleneck, as the
    /// reference returns them.
    /// </summary>
    internal IReadOnlyList<Tensor<T>> ForwardDeepSupervision(Tensor<T> input, bool deepSupervision = true)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != SpatialDims + 2)
            throw new ArgumentException($"Expected a rank-{SpatialDims + 2} batched input, got rank {input.Rank}.", nameof(input));
        for (int a = 2; a < input.Rank; a++)
            if (input.Shape[a] % Downsampling != 0)
                throw new ArgumentException($"Every spatial side must be a multiple of {Downsampling}; got {input.Shape[a]}.", nameof(input));
        var engine = AiDotNetEngine.Current;
        var x = _stem.Forward(input);
        var skips = new Tensor<T>[4];
        for (int s = 0; s < 4; s++)
        {
            x = Run(_blocks[s], x);
            skips[s] = x;
            x = _down[s].Forward(x);
        }
        x = Run(_blocks[4], x);
        var heads = new Tensor<T>[5];
        if (deepSupervision) heads[4] = _out[4].Forward(x);
        for (int s = 5; s < Stages; s++)
        {
            int level = Stages - 1 - s;
            x = Run(_blocks[s], engine.TensorAdd(skips[level], _up[level].Forward(x)));
            if (level > 0 && deepSupervision) heads[level] = _out[level].Forward(x);
        }
        heads[0] = _out[0].Forward(x);
        return deepSupervision ? heads : new[] { heads[0] };
    }

    private static Tensor<T> Run(MedNeXtBlock<T>[] blocks, Tensor<T> x)
    {
        foreach (var block in blocks) x = block.Forward(x);
        return x;
    }

    /// <summary>Runs every layer once so the lazily shaped ones allocate their weights.</summary>
    internal void Materialize(int inputChannels)
    {
        var shape = new int[SpatialDims + 2];
        shape[0] = 1;
        shape[1] = inputChannels;
        for (int a = 2; a < shape.Length; a++) shape[a] = Downsampling;
        ForwardDeepSupervision(new Tensor<T>(shape));
    }

    /// <summary>Loads a <c>MedNeXt.state_dict()</c> (<c>stem</c>, <c>enc_block_i</c>, <c>down_i</c>, ...).</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        UNetLayerFactory<T>.LoadConvolution(source, _stem, "stem");
        string[] names = { "enc_block_0", "enc_block_1", "enc_block_2", "enc_block_3", "bottleneck",
            "dec_block_3", "dec_block_2", "dec_block_1", "dec_block_0" };
        for (int s = 0; s < Stages; s++)
            for (int j = 0; j < _blocks[s].Length; j++)
                _blocks[s][j].LoadTorchWeights(source, $"{names[s]}.{j}");
        for (int i = 0; i < 4; i++)
        {
            _down[i].LoadTorchWeights(source, $"down_{i}");
            _up[i].LoadTorchWeights(source, $"up_{i}");
        }
        for (int i = 0; i < 5; i++)
            UNetLayerFactory<T>.LoadPointwiseTransposed(source, _out[i], $"out_{i}.conv_out");
    }

    /// <summary>
    /// The published configurations (create_mednext_v1): expansion ratios and block counts per stage for S, B, M, L.
    /// </summary>
    internal static (int[] Expansion, int[] Blocks) Configuration(MedNeXtModelSize size) => size switch
    {
        MedNeXtModelSize.Small => (Repeat(2), Repeat(2)),
        MedNeXtModelSize.Base => (new[] { 2, 3, 4, 4, 4, 4, 4, 3, 2 }, Repeat(2)),
        MedNeXtModelSize.Medium => (new[] { 2, 3, 4, 4, 4, 4, 4, 3, 2 }, new[] { 3, 4, 4, 4, 4, 4, 4, 4, 3 }),
        MedNeXtModelSize.Large => (new[] { 3, 4, 8, 8, 8, 8, 8, 4, 3 }, new[] { 3, 4, 8, 8, 8, 8, 8, 4, 3 }),
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "Unknown MedNeXt size."),
    };

    private static int[] Repeat(int value) => Enumerable.Repeat(value, Stages).ToArray();
}
