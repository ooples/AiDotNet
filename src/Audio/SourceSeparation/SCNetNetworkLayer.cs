using AiDotNet.Attributes;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// SCNet (Tong et al. 2024): the complex spectrogram of a mixture <c>[B, C, F, T]</c> to that of every source,
/// <c>[B, C x sources, F, T]</c>. The channels are the real and imaginary parts of each audio channel in turn.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Each encoder block splits the frequencies into a low, a middle and a high band, shrinks the higher ones more
/// (strides 1, 4 and 16), runs a convolution module over each band and mixes them with a 3x3 convolution. Dual-path LSTM
/// layers follow; every second one works on the Fourier transform over the frames. The decoder blocks add the encoder's
/// skip connections and stretch the bands back.</para>
/// <para><b>For Beginners:</b> Most of what we hear in music is in the low pitches, so the network keeps those in full
/// detail and summarizes the high ones. That makes it fast without losing much.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SCNetNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Bands = 3;

    private readonly int _inputChannels;
    private readonly int _sources;
    private readonly int[] _channels;
    private readonly double _lowRatio;
    private readonly double _midRatio;
    private readonly int[] _bandStrides;
    private readonly int[] _bandKernels;
    private readonly int[] _bandDepths;
    private readonly int _compression;
    private readonly int _kernelSize;
    private readonly int _dualPathLayers;
    private readonly int _expansion;

    // Three per block, low to high; a (kernel, 1) convolution over [B, C, F, T] is a 1-D convolution over F of every frame.
    private readonly NormedConv1DLayer<T>[] _down;
    private readonly SCNetConvolutionModuleLayer<T>[] _modules;
    private readonly BasicPitchConvLayer<T>[] _mix;
    private readonly SCNetDualPathLayer<T>[] _dualPath;
    private readonly BasicPitchConvLayer<T>[] _fuse;
    private readonly NormedConv1DLayer<T>[] _up;

    /// <summary>Initializes the network.</summary>
    /// <param name="inputChannels">Two per audio channel.</param>
    /// <param name="sources">Sources to separate.</param>
    /// <param name="channels">Channels of each encoder block.</param>
    /// <param name="lowRatio">Share of the frequencies in the low band.</param>
    /// <param name="midRatio">Share of the frequencies in the middle band.</param>
    /// <param name="bandStrides">How many times each band shrinks.</param>
    /// <param name="bandKernels">Kernel of each band's down- and up-sampling.</param>
    /// <param name="bandDepths">Residual branches of each band's convolution module.</param>
    /// <param name="compression">How many times narrower the convolution modules are inside.</param>
    /// <param name="kernelSize">Kernel of the convolution modules.</param>
    /// <param name="dualPathLayers">Dual-path layers; even, since they alternate between frames and their transform.</param>
    /// <param name="expansion">LSTM units per channel.</param>
    public SCNetNetworkLayer(
        [LayerState] int inputChannels,
        [LayerState] int sources,
        [LayerState] int[] channels,
        [LayerState] double lowRatio,
        [LayerState] double midRatio,
        [LayerState] int[] bandStrides,
        [LayerState] int[] bandKernels,
        [LayerState] int[] bandDepths,
        [LayerState] int compression = 4,
        [LayerState] int kernelSize = 3,
        [LayerState] int dualPathLayers = 6,
        [LayerState] int expansion = 1)
        : base(new[] { inputChannels, -1, -1 }, new[] { inputChannels * sources, -1, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (sources <= 0) throw new ArgumentOutOfRangeException(nameof(sources));
        if (channels is null || channels.Length == 0) throw new ArgumentException("SCNet needs at least one block.", nameof(channels));
        if (!(lowRatio > 0) || !(midRatio > 0) || lowRatio + midRatio >= 1)
            throw new ArgumentException($"The bands' shares ({lowRatio}, {midRatio}) must be positive and leave some for the high band.", nameof(lowRatio));
        foreach (var (values, name) in new[] { (bandStrides, nameof(bandStrides)), (bandKernels, nameof(bandKernels)), (bandDepths, nameof(bandDepths)) })
            if (values is null || values.Length != Bands || values.Any(v => v <= 0))
                throw new ArgumentException("SCNet needs one positive value for each of its three bands.", name);
        for (int b = 0; b < Bands; b++)
            if (bandKernels[b] < bandStrides[b])
                throw new ArgumentException("A band's kernel must be at least as long as its stride.", nameof(bandKernels));
        if (compression <= 0) throw new ArgumentOutOfRangeException(nameof(compression));
        if (dualPathLayers < 0 || dualPathLayers % 2 != 0)
            throw new ArgumentException("The dual-path layers alternate between frames and their transform, so there must be an even number.", nameof(dualPathLayers));
        if (expansion <= 0) throw new ArgumentOutOfRangeException(nameof(expansion));
        _inputChannels = inputChannels;
        _sources = sources;
        _channels = (int[])channels.Clone();
        _lowRatio = lowRatio;
        _midRatio = midRatio;
        _bandStrides = (int[])bandStrides.Clone();
        _bandKernels = (int[])bandKernels.Clone();
        _bandDepths = (int[])bandDepths.Clone();
        _compression = compression;
        _kernelSize = kernelSize;
        _dualPathLayers = dualPathLayers;
        _expansion = expansion;

        NormedConv1DLayer<T> Resample(int input, int output, int band, bool up) => new(input, output, bandKernels[band],
            stride: bandStrides[band], dilation: 1, groups: 1, padding: 0, transposed: up, ConvolutionNormalization.None, useBias: true);
        int blocks = channels.Length;
        _down = new NormedConv1DLayer<T>[blocks * Bands];
        _modules = new SCNetConvolutionModuleLayer<T>[blocks * Bands];
        _mix = new BasicPitchConvLayer<T>[blocks];
        _fuse = new BasicPitchConvLayer<T>[blocks];
        _up = new NormedConv1DLayer<T>[blocks * Bands];
        for (int i = 0; i < blocks; i++)
        {
            int before = i == 0 ? inputChannels : channels[i - 1], width = channels[i];
            _mix[i] = new BasicPitchConvLayer<T>(width, width, 3, 3);
            _fuse[i] = new BasicPitchConvLayer<T>(2 * width, 2 * width, 3, 3);
            for (int b = 0; b < Bands; b++)
            {
                _down[(i * Bands) + b] = Resample(before, width, b, up: false);
                _modules[(i * Bands) + b] = new SCNetConvolutionModuleLayer<T>(width, Math.Max(1, width / compression), kernelSize, bandDepths[b]);
                _up[(i * Bands) + b] = Resample(width, i == 0 ? inputChannels * sources : before, b, up: true);
            }
        }

        int last = channels[blocks - 1];
        _dualPath = new SCNetDualPathLayer<T>[dualPathLayers];
        for (int i = 0; i < dualPathLayers; i++)
        {
            int width = last * (i % 2 == 0 ? 1 : 2);
            _dualPath[i] = new SCNetDualPathLayer<T>(width, width * expansion, width * expansion, timeFirst: false);
        }
    }

    internal IReadOnlyList<NormedConv1DLayer<T>> Down => _down;
    internal IReadOnlyList<SCNetConvolutionModuleLayer<T>> Modules => _modules;
    internal IReadOnlyList<BasicPitchConvLayer<T>> Mix => _mix;
    internal IReadOnlyList<SCNetDualPathLayer<T>> DualPath => _dualPath;
    internal IReadOnlyList<BasicPitchConvLayer<T>> Fuse => _fuse;
    internal IReadOnlyList<NormedConv1DLayer<T>> Up => _up;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_inputChannels * _sources)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, frequency, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int frames = input.Shape[3];
        // The transform over the frames needs an even number of them.
        var x = frames % 2 == 0 ? input : Engine.TensorConstantPad(input, new[] { 0, 1 }, NumOps.Zero);
        var shape = x.Shape.ToArray();

        var all = new[] { 1, 2, 3 };
        var mean = Engine.ReduceMean(x, all, keepDims: true);
        x = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, shape));
        long count = (long)shape[1] * shape[2] * shape[3];
        var variance = Engine.TensorMultiplyScalar(Engine.ReduceSum(Engine.TensorMultiply(x, x), all, keepDims: true),
            NumOps.FromDouble(1.0 / Math.Max(1, count - 1)));
        // The floor only keeps the gradient of silence finite: its root is far below the 1e-5 beside it.
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-20)));
        x = Engine.TensorDivide(x, Engine.TensorBroadcastTo(Engine.TensorAddScalar(deviation, NumOps.FromDouble(1e-5)), shape));

        int blocks = _channels.Length;
        var skips = new Tensor<T>[blocks];
        var lengths = new int[blocks][];
        var original = new int[blocks][];
        for (int i = 0; i < blocks; i++)
        {
            (skips[i], lengths[i], original[i]) = Encode(x, i);
            x = _mix[i].Forward(skips[i]);
        }

        x = Separate(x);

        for (int i = blocks - 1; i >= 0; i--)
        {
            x = Engine.TensorAdd(x, skips[i]);
            var h = _fuse[i].Forward(Engine.TensorConcatenate(new[] { x, x }, 1));
            var half = new[] { h.Shape[0], _channels[i], h.Shape[2], h.Shape[3] };
            h = Engine.TensorMultiply(Engine.TensorSlice(h, new[] { 0, 0, 0, 0 }, half),
                Engine.Sigmoid(Engine.TensorSlice(h, new[] { 0, _channels[i], 0, 0 }, half)));
            x = Decode(h, i, lengths[i], original[i]);
        }

        shape = x.Shape.ToArray();
        x = Engine.TensorAdd(Engine.TensorMultiply(x, Engine.TensorBroadcastTo(deviation, shape)), Engine.TensorBroadcastTo(mean, shape));
        return frames % 2 == 0 ? x : Engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, new[] { shape[0], shape[1], shape[2], frames });
    }

    /// <summary>A sparse down-sampling block up to its skip connection, with each band's length after and before.</summary>
    private (Tensor<T> Skip, int[] Lengths, int[] Original) Encode(Tensor<T> x, int block)
    {
        int batch = x.Shape[0], bins = x.Shape[2], frames = x.Shape[3], input = x.Shape[1], width = _channels[block];
        int low = (int)Math.Ceiling(bins * _lowRatio), mid = (int)Math.Ceiling(bins * (_lowRatio + _midRatio));
        if (low >= mid || mid >= bins)
            throw new ArgumentException($"{bins} frequencies are too few to split into SCNet's three bands.", nameof(x));
        var starts = new[] { 0, low, mid, bins };
        var bands = new Tensor<T>[Bands];
        var lengths = new int[Bands];
        var original = new int[Bands];
        for (int b = 0; b < Bands; b++)
        {
            int length = original[b] = starts[b + 1] - starts[b], stride = _bandStrides[b];
            var h = Engine.TensorPermute(Engine.TensorSlice(x, new[] { 0, 0, starts[b], 0 }, new[] { batch, input, length, frames }),
                new[] { 0, 3, 1, 2 });
            h = Engine.Reshape(h, new[] { batch * frames, input, length });
            int padding = stride == 1 ? _bandKernels[b] - 1 : (stride - (length % stride)) % stride;
            if (padding > 0) h = Engine.TensorConstantPad(h, new[] { padding / 2, padding - (padding / 2) }, NumOps.Zero);
            h = _down[(block * Bands) + b].Forward(h);
            int after = lengths[b] = h.Shape[2];

            // One sequence of frames per remaining bin.
            h = Engine.TensorPermute(Engine.Reshape(h, new[] { batch, frames, width, after }), new[] { 0, 3, 2, 1 });
            h = _modules[(block * Bands) + b].Forward(Engine.Reshape(h, new[] { batch * after, width, frames }));
            h = ActivationHelper.ExactGelu(h, Engine);
            bands[b] = Engine.TensorPermute(Engine.Reshape(h, new[] { batch, after, width, frames }), new[] { 0, 2, 1, 3 });
        }

        return (Engine.TensorConcatenate(bands, 2), lengths, original);
    }

    /// <summary>The sparse up-sampling layer: each band stretched back to its original length.</summary>
    private Tensor<T> Decode(Tensor<T> x, int block, int[] lengths, int[] original)
    {
        int batch = x.Shape[0], frames = x.Shape[3], width = x.Shape[1];
        var bands = new Tensor<T>[Bands];
        for (int b = 0, start = 0; b < Bands; start += lengths[b], b++)
        {
            var h = Engine.TensorPermute(Engine.TensorSlice(x, new[] { 0, 0, start, 0 }, new[] { batch, width, lengths[b], frames }),
                new[] { 0, 3, 1, 2 });
            h = _up[(block * Bands) + b].Forward(Engine.Reshape(h, new[] { batch * frames, width, lengths[b] }));
            int output = h.Shape[1], trim = Math.Abs(original[b] - h.Shape[2]) / 2;
            h = Engine.TensorSlice(h, new[] { 0, 0, trim }, new[] { batch * frames, output, original[b] });
            bands[b] = Engine.TensorPermute(Engine.Reshape(h, new[] { batch, frames, output, original[b] }), new[] { 0, 2, 3, 1 });
        }

        return Engine.TensorConcatenate(bands, 2);
    }

    /// <summary>The dual-path layers, with the orthonormal real Fourier transform over the frames after each even one and
    /// its inverse after each odd one.</summary>
    private Tensor<T> Separate(Tensor<T> x)
    {
        if (_dualPath.Length == 0) return x;
        int batch = x.Shape[0], width = x.Shape[1], bins = x.Shape[2], frames = x.Shape[3], half = (frames / 2) + 1;
        var (cosine, negativeSine) = DftBasis<T>.Build(frames, half, negateSine: true);
        var scale = NumOps.FromDouble(1.0 / Math.Sqrt(frames));
        cosine = Engine.TensorMultiplyScalar(cosine, scale);
        negativeSine = Engine.TensorMultiplyScalar(negativeSine, scale);
        // Every frequency but the first and the last stands for its mirror image too.
        var mirrored = new double[half];
        for (int k = 0; k < half; k++) mirrored[k] = k == 0 || k == half - 1 ? 1 : 2;
        var weights = Engine.TensorBroadcastTo(new Tensor<double>(mirrored, new[] { 1, half }).Cast<T>(), new[] { frames, half });
        var inverseCosine = Engine.TensorTranspose(Engine.TensorMultiply(cosine, weights));
        var inverseSine = Engine.TensorTranspose(Engine.TensorMultiply(negativeSine, weights));

        var spectrum = new[] { batch, width, bins, half };
        for (int i = 0; i < _dualPath.Length; i++)
        {
            x = _dualPath[i].Forward(x);
            if (i % 2 == 0)
            {
                var rows = Engine.Reshape(x, new[] { batch * width * bins, frames });
                x = Engine.TensorConcatenate(new[]
                {
                    Engine.Reshape(Engine.TensorMatMul(rows, cosine), spectrum),
                    Engine.Reshape(Engine.TensorMatMul(rows, negativeSine), spectrum),
                }, 1);
            }
            else
            {
                Tensor<T> Part(int start) => Engine.Reshape(Engine.TensorSlice(x, new[] { 0, start, 0, 0 }, spectrum), new[] { batch * width * bins, half });
                x = Engine.Reshape(Engine.TensorAdd(Engine.TensorMatMul(Part(0), inverseCosine), Engine.TensorMatMul(Part(width), inverseSine)),
                    new[] { batch, width, bins, frames });
            }
        }

        return x;
    }

    internal IEnumerable<LayerBase<T>> WeightedLayers()
        => ((IEnumerable<LayerBase<T>>)_down).Concat(_modules).Concat(_mix).Concat(_dualPath).Concat(_fuse).Concat(_up);

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in WeightedLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        string Join(int[] values) => string.Join(",", values.Select(v => v.ToString(culture)));
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["Sources"] = _sources.ToString(culture);
        metadata["Channels"] = Join(_channels);
        metadata["LowRatio"] = _lowRatio.ToString("R", culture);
        metadata["MidRatio"] = _midRatio.ToString("R", culture);
        metadata["BandStrides"] = Join(_bandStrides);
        metadata["BandKernels"] = Join(_bandKernels);
        metadata["BandDepths"] = Join(_bandDepths);
        metadata["Compression"] = _compression.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["DualPathLayers"] = _dualPathLayers.ToString(culture);
        metadata["Expansion"] = _expansion.ToString(culture);
        return metadata;
    }
}
