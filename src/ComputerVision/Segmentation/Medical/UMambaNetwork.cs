using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// U-Mamba's <c>BasicResBlock</c>: conv, instance norm, LeakyReLU, conv, instance norm, plus a 1x1 (strided)
/// projection of the input, then LeakyReLU. Every convolution has a bias.
/// </summary>
internal sealed class UMambaResBlock<T>
{
    private readonly LayerBase<T> _conv1, _norm1, _act1, _conv2, _norm2, _projection, _act2;

    internal UMambaResBlock(UNetLayerFactory<T> factory, int outputChannels, int kernel, int stride, List<LayerBase<T>> layers)
    {
        _conv1 = factory.Convolution(outputChannels, kernel, stride, kernel / 2);
        _norm1 = UNetLayerFactory<T>.InstanceNorm(outputChannels);
        _act1 = UNetLayerFactory<T>.LeakyReLU();
        _conv2 = factory.Convolution(outputChannels, kernel, 1, kernel / 2);
        _norm2 = UNetLayerFactory<T>.InstanceNorm(outputChannels);
        _projection = factory.Convolution(outputChannels, 1, stride, 0);
        _act2 = UNetLayerFactory<T>.LeakyReLU();
        layers.AddRange(new[] { _conv1, _norm1, _act1, _conv2, _norm2, _projection, _act2 });
    }

    internal Tensor<T> Forward(Tensor<T> x)
    {
        var y = _norm2.Forward(_conv2.Forward(_act1.Forward(_norm1.Forward(_conv1.Forward(x)))));
        return _act2.Forward(AiDotNetEngine.Current.TensorAdd(y, _projection.Forward(x)));
    }

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        UNetLayerFactory<T>.LoadConvolution(source, _conv1, prefix + ".conv1");
        UNetLayerFactory<T>.LoadConvolution(source, _norm1, prefix + ".norm1");
        UNetLayerFactory<T>.LoadConvolution(source, _conv2, prefix + ".conv2");
        UNetLayerFactory<T>.LoadConvolution(source, _norm2, prefix + ".norm2");
        UNetLayerFactory<T>.LoadConvolution(source, _projection, prefix + ".conv3");
    }
}

/// <summary>
/// dynamic_network_architectures' <c>BasicBlockD</c> with equal widths and stride 1: two conv-norm blocks (LeakyReLU
/// after the first), the input added back, then LeakyReLU.
/// </summary>
internal sealed class ResidualBasicBlock<T>
{
    private readonly ConvNormNonlin<T> _first;
    private readonly LayerBase<T> _conv2, _norm2, _act;

    internal ResidualBasicBlock(UNetLayerFactory<T> factory, int channels, int kernel, List<LayerBase<T>> layers)
    {
        _first = new ConvNormNonlin<T>(factory, channels, kernel, 1, layers);
        _conv2 = factory.Convolution(channels, kernel, 1, kernel / 2);
        _norm2 = UNetLayerFactory<T>.InstanceNorm(channels);
        _act = UNetLayerFactory<T>.LeakyReLU();
        layers.AddRange(new[] { _conv2, _norm2, _act });
    }

    internal Tensor<T> Forward(Tensor<T> x)
        => _act.Forward(AiDotNetEngine.Current.TensorAdd(_norm2.Forward(_conv2.Forward(_first.Forward(x))), x));

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _first.LoadTorchWeights(source, prefix + ".conv1");
        UNetLayerFactory<T>.LoadConvolution(source, _conv2, prefix + ".conv2.conv");
        UNetLayerFactory<T>.LoadConvolution(source, _norm2, prefix + ".conv2.norm");
    }
}

/// <summary>
/// U-Mamba's <c>MambaLayer</c>: the feature map's positions as a sequence (or, with channel tokens, its channels as
/// the sequence and the positions as features), layer-normalized and run through a Mamba block (Gu &amp; Dao 2023;
/// <c>mamba_ssm.Mamba</c>: state 16, convolution 4, expansion 2), without a residual.
/// </summary>
internal sealed class UMambaLayer<T>
{
    private readonly bool _channelTokens;
    private readonly LayerNormalizationLayer<T> _norm;
    private readonly MambaBlock<T> _mamba;

    /// <param name="dim">The Mamba model width: the channels, or the positions with channel tokens.</param>
    /// <param name="maxTokens">The longest sequence the layer will see.</param>
    /// <param name="channelTokens">Whether the channels are the tokens.</param>
    /// <param name="layers">Receives the layers.</param>
    internal UMambaLayer(int dim, int maxTokens, bool channelTokens, List<LayerBase<T>> layers)
    {
        _channelTokens = channelTokens;
        _norm = new LayerNormalizationLayer<T>(dim, 1e-5);
        _mamba = new MambaBlock<T>(Math.Max(1, maxTokens), dim, 16, 2, 4);
        // mamba_ssm.Mamba is the mixer alone: U-Mamba's MambaLayer returns mamba(norm(x)) with no residual.
        ((ISelfResidualLayer)_mamba).AppliesOwnResidual = false;
        layers.Add(_norm);
        layers.Add(_mamba);
    }

    internal Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        // A restored or cloned block is rebuilt with the stand-alone default (its own residual); the mixer is used here.
        ((ISelfResidualLayer)_mamba).AppliesOwnResidual = false;
        int[] shape = x.Shape.ToArray();
        int b = shape[0], c = shape[1], n = shape.Skip(2).Aggregate(1, (p, q) => p * q);
        var flat = engine.Reshape(x, new[] { b, c, n });
        if (_channelTokens)
            return engine.Reshape(_mamba.Forward(_norm.Forward(flat)), shape);
        var tokens = engine.TensorPermute(flat, new[] { 0, 2, 1 });
        var mixed = _mamba.Forward(_norm.Forward(tokens));
        return engine.Reshape(engine.TensorPermute(mixed, new[] { 0, 2, 1 }), shape);
    }

    /// <summary>Loads <c>{prefix}.norm</c> and <c>{prefix}.mamba</c> (<c>mamba_ssm.Mamba</c> names, no projection biases).</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        source.CopyTo(prefix + ".norm.weight", _norm.GetGammaTensor().Shape.ToArray(), _norm.GetGammaTensor());
        source.CopyTo(prefix + ".norm.bias", _norm.GetBetaTensor().Shape.ToArray(), _norm.GetBetaTensor());
        MambaWeights<T>.Load(source, _mamba, prefix + ".mamba");
    }
}

/// <summary>Loads <c>mamba_ssm.Mamba</c> state dicts into <see cref="MambaBlock{T}"/>.</summary>
internal static class MambaWeights<T>
{
    /// <summary>
    /// <c>in_proj.weight [2i, d]</c>, <c>conv1d.weight [i, 1, k]</c> and bias, <c>x_proj.weight [r + 2n, i]</c>,
    /// <c>dt_proj.weight [i, r]</c> and bias, <c>A_log</c>, <c>D</c>, <c>out_proj.weight [d, i]</c>; the block's
    /// projection biases, which the reference does not have, are zeroed.
    /// </summary>
    internal static void Load(TorchTensorSource source, MambaBlock<T> block, string prefix)
    {
        var p = block.GetLiveParameterTensors();
        LoadTransposed(source, prefix + ".in_proj.weight", p[0]);
        UNetLayerFactory<T>.Write(new double[p[1].Length], p[1]);
        int inner = p[2].Shape[0], taps = p[2].Shape[1];
        var conv = source.Read(prefix + ".conv1d.weight", new[] { inner, 1, taps });
        var reversed = new double[conv.Length];
        for (int c = 0; c < inner; c++)
            for (int j = 0; j < taps; j++)
                reversed[c * taps + j] = conv[c * taps + taps - 1 - j];
        UNetLayerFactory<T>.Write(reversed, p[2]);
        source.CopyTo(prefix + ".conv1d.bias", p[3].Shape.ToArray(), p[3]);
        LoadTransposed(source, prefix + ".x_proj.weight", p[4]);
        LoadTransposed(source, prefix + ".dt_proj.weight", p[5]);
        source.CopyTo(prefix + ".dt_proj.bias", p[6].Shape.ToArray(), p[6]);
        source.CopyTo(prefix + ".A_log", p[7].Shape.ToArray(), p[7]);
        source.CopyTo(prefix + ".D", p[8].Shape.ToArray(), p[8]);
        LoadTransposed(source, prefix + ".out_proj.weight", p[9]);
        UNetLayerFactory<T>.Write(new double[p[10].Length], p[10]);
    }

    // A PyTorch Linear weight [out, in] into the block's [in, out].
    private static void LoadTransposed(TorchTensorSource source, string name, Tensor<T> destination)
    {
        int rows = destination.Shape[0], cols = destination.Shape[1];
        var stored = source.Read(name, new[] { cols, rows });
        var values = new double[stored.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                values[r * cols + c] = stored[c * rows + r];
        UNetLayerFactory<T>.Write(values, destination);
    }
}

/// <summary>
/// U-Mamba (Ma, Li &amp; Wang 2024): nnU-Net's residual encoder-decoder with Mamba layers. <c>U-Mamba_Bot</c> runs one
/// Mamba layer on the bottleneck; <c>U-Mamba_Enc</c> runs one after every other encoder stage (always the last),
/// using channel tokens where a stage has no more positions than channels. The encoder is a residual stem and, per
/// stage, a strided <see cref="UMambaResBlock{T}"/> then <see cref="ResidualBasicBlock{T}"/>s (one block in the
/// deeper half); the decoder upsamples (nearest, then 1x1 convolution), concatenates the skip (in 2D except at full
/// resolution, as the reference's _2d networks do; its _3d networks concatenate it there too), runs the same blocks
/// and has a segmentation convolution per stage.
/// </summary>
internal sealed class UMambaNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "U-Mamba");

    private readonly UMambaResBlock<T> _stem;
    private readonly ResidualBasicBlock<T>[] _stemBlocks;
    private readonly UMambaResBlock<T>[] _stageHeads;
    private readonly ResidualBasicBlock<T>[][] _stageBlocks;
    private readonly UMambaLayer<T>?[] _mamba;
    private readonly LayerBase<T>[] _upsample;
    private readonly UMambaResBlock<T>[] _decoderHeads;
    private readonly ResidualBasicBlock<T>[][] _decoderBlocks;
    private readonly LayerBase<T>[] _segmentation;
    private readonly bool _encoderMamba;

    /// <param name="spatialDims">2 or 3.</param>
    /// <param name="inputChannels">Image channels.</param>
    /// <param name="numClasses">Segmentation classes.</param>
    /// <param name="patch">The patch the plan is for (its sides, spatial axes only).</param>
    /// <param name="encoderMamba">True for U-Mamba_Enc, false for U-Mamba_Bot.</param>
    /// <param name="layers">Receives every layer.</param>
    internal UMambaNetwork(int spatialDims, int inputChannels, int numClasses, IReadOnlyList<int> patch, bool encoderMamba,
        List<LayerBase<T>> layers)
    {
        if (patch is null) throw new ArgumentNullException(nameof(patch));
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        var factory = new UNetLayerFactory<T>(spatialDims);
        SpatialDims = spatialDims;
        _encoderMamba = encoderMamba;
        var (features, strides, convs, decoderConvs) = PlainConvUNet<T>.Plan(spatialDims, patch);
        Strides = strides;
        int stages = features.Length;
        int[] blocks = (int[])convs.Clone();
        for (int s = (stages + 1) / 2; s < stages; s++) blocks[s] = 1;
        int[] decoderBlocks = (int[])decoderConvs.Clone();
        for (int s = (int)Math.Ceiling((stages - 1) / 2.0 + 0.5); s < stages - 1; s++) decoderBlocks[s] = 1;
        const int Kernel = 3;

        _stem = new UMambaResBlock<T>(factory, features[0], Kernel, 1, layers);
        _stemBlocks = Enumerable.Range(0, blocks[0] - 1).Select(_ => new ResidualBasicBlock<T>(factory, features[0], Kernel, layers)).ToArray();
        _stageHeads = new UMambaResBlock<T>[stages];
        _stageBlocks = new ResidualBasicBlock<T>[stages][];
        _mamba = new UMambaLayer<T>?[stages];
        var size = patch.ToArray();
        for (int s = 0; s < stages; s++)
        {
            _stageHeads[s] = new UMambaResBlock<T>(factory, features[s], Kernel, strides[s], layers);
            _stageBlocks[s] = Enumerable.Range(0, blocks[s] - 1).Select(_ => new ResidualBasicBlock<T>(factory, features[s], Kernel, layers)).ToArray();
            size = size.Select(v => v / strides[s]).ToArray();
            int positions = size.Aggregate(1, (a, b) => a * b);
            if (encoderMamba && ((s % 2 == 1) ^ (stages % 2 == 1)))
            {
                bool channelTokens = positions <= features[s];
                _mamba[s] = new UMambaLayer<T>(channelTokens ? positions : features[s], channelTokens ? features[s] : positions,
                    channelTokens, layers);
            }
            else if (!encoderMamba && s == stages - 1)
            {
                _mamba[s] = new UMambaLayer<T>(features[s], positions, false, layers);
            }
        }
        EncoderLayerCount = layers.Count;

        _upsample = new LayerBase<T>[stages - 1];
        _decoderHeads = new UMambaResBlock<T>[stages - 1];
        _decoderBlocks = new ResidualBasicBlock<T>[stages - 1][];
        _segmentation = new LayerBase<T>[stages - 1];
        for (int d = 0; d < stages - 1; d++)
        {
            int skip = features[stages - 2 - d];
            _upsample[d] = factory.Convolution(skip, 1, 1, 0);
            layers.Add(_upsample[d]);
            _decoderHeads[d] = new UMambaResBlock<T>(factory, skip, Kernel, 1, layers);
            _decoderBlocks[d] = Enumerable.Range(0, decoderBlocks[d] - 1).Select(_ => new ResidualBasicBlock<T>(factory, skip, Kernel, layers)).ToArray();
            _segmentation[d] = factory.Convolution(numClasses, 1, 1, 0);
            layers.Add(_segmentation[d]);
        }
    }

    internal int SpatialDims { get; }

    internal int[] Strides { get; }

    internal int EncoderLayerCount { get; }

    internal int Downsampling => Strides.Aggregate(1, (a, b) => a * b);

    /// <summary>The full-resolution logits.</summary>
    internal Tensor<T> Forward(Tensor<T> input) => ForwardDeepSupervision(input, deepSupervision: false)[0];

    /// <summary>The decoder's logits, full resolution first (all stages with deep supervision).</summary>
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
        foreach (var block in _stemBlocks) x = block.Forward(x);
        var skips = new Tensor<T>[_stageHeads.Length];
        for (int s = 0; s < _stageHeads.Length; s++)
        {
            x = _stageHeads[s].Forward(x);
            foreach (var block in _stageBlocks[s]) x = block.Forward(x);
            var mamba = _mamba[s];
            if (mamba is not null) x = mamba.Forward(x);
            skips[s] = x;
        }

        var outputs = new List<Tensor<T>>();
        var below = skips[skips.Length - 1];
        for (int d = 0; d < _upsample.Length; d++)
        {
            x = _upsample[d].Forward(UNetResampling<T>.NearestUpsample(below, SpatialDims, Strides[Strides.Length - 1 - d]));
            // UMamba{Bot,Enc}_2d leave the full-resolution skip out; UMamba{Bot,Enc}_3d concatenate it too.
            if (d < _upsample.Length - 1 || SpatialDims == 3) x = engine.TensorConcatenate(new[] { x, skips[skips.Length - 2 - d] }, axis: 1);
            x = _decoderHeads[d].Forward(x);
            foreach (var block in _decoderBlocks[d]) x = block.Forward(x);
            if (deepSupervision || d == _upsample.Length - 1) outputs.Add(_segmentation[d].Forward(x));
            below = x;
        }
        outputs.Reverse();
        return outputs;
    }

    /// <summary>
    /// Runs every layer once so the lazily shaped ones allocate their weights: on the plan's patch for U-Mamba_Enc
    /// (whose channel-token layers are sized by it), on the smallest valid input otherwise.
    /// </summary>
    internal void Materialize(int inputChannels, IReadOnlyList<int> patch)
    {
        var sides = _encoderMamba ? patch.ToArray() : Enumerable.Repeat(Downsampling, SpatialDims).ToArray();
        var shape = new[] { 1, inputChannels }.Concat(sides).ToArray();
        ForwardDeepSupervision(new Tensor<T>(shape));
    }

    /// <summary>Loads a <c>UMambaBot</c> / <c>UMambaEnc</c> state dict.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        _stem.LoadTorchWeights(source, "encoder.stem.0");
        for (int j = 0; j < _stemBlocks.Length; j++) _stemBlocks[j].LoadTorchWeights(source, $"encoder.stem.{j + 1}");
        for (int s = 0; s < _stageHeads.Length; s++)
        {
            _stageHeads[s].LoadTorchWeights(source, $"encoder.stages.{s}.0");
            for (int j = 0; j < _stageBlocks[s].Length; j++) _stageBlocks[s][j].LoadTorchWeights(source, $"encoder.stages.{s}.{j + 1}");
            var mamba = _mamba[s];
            if (mamba is not null) mamba.LoadTorchWeights(source, _encoderMamba ? $"encoder.mamba_layers.{s}" : "mamba_layer");
        }
        for (int d = 0; d < _upsample.Length; d++)
        {
            UNetLayerFactory<T>.LoadConvolution(source, _upsample[d], $"decoder.upsample_layers.{d}.conv");
            _decoderHeads[d].LoadTorchWeights(source, $"decoder.stages.{d}.0");
            for (int j = 0; j < _decoderBlocks[d].Length; j++) _decoderBlocks[d][j].LoadTorchWeights(source, $"decoder.stages.{d}.{j + 1}");
            UNetLayerFactory<T>.LoadConvolution(source, _segmentation[d], $"decoder.seg_layers.{d}");
        }
    }
}
