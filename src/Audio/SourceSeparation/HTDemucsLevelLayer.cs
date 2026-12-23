using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// One encoder or decoder level of Hybrid Demucs (Defossez 2021, Sec. 3) over <c>[B, C, L, K]</c>. L is what the level shortens or
/// lengthens: the frequencies of a spectrogram with K frames, or the samples of a recording with K = 1.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>An encoder level is a strided convolution, residual branches along the time, and a gated 1x1 convolution. A decoder level is
/// a gated convolution over the neighbors, the branches if it has any, and a transposed convolution, which is not cropped.</para>
/// <para><b>For Beginners:</b> Encoder levels summarize the sound step by step, and decoder levels write it back.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class HTDemucsLevelLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly bool _decoder;
    private readonly bool _frequency;
    private readonly bool _last;
    private readonly int _compression;
    private readonly int _branches;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gateKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _gateBias;
    private readonly DemucsResidualLayer<T>[] _residuals;

    /// <summary>Initializes the level.</summary>
    /// <param name="inputChannels">Channels in.</param>
    /// <param name="outputChannels">Channels out.</param>
    /// <param name="kernelSize">Kernel of the strided or transposed convolution.</param>
    /// <param name="stride">Its stride.</param>
    /// <param name="decoder">Whether the level lengthens its input.</param>
    /// <param name="frequency">Whether L holds frequencies rather than samples.</param>
    /// <param name="last">Whether the level writes the result, so that no activation follows.</param>
    /// <param name="compression">How many times fewer channels the residual branches have inside.</param>
    /// <param name="branches">Residual branches, each with twice the dilation of the last.</param>
    public HTDemucsLevelLayer([LayerState] int inputChannels, [LayerState] int outputChannels, [LayerState] int kernelSize, [LayerState] int stride,
        [LayerState] bool decoder, [LayerState] bool frequency, [LayerState] bool last, [LayerState] int compression, [LayerState] int branches)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (compression <= 0) throw new ArgumentOutOfRangeException(nameof(compression));
        if (branches is < 0 or > 20) throw new ArgumentOutOfRangeException(nameof(branches));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _decoder = decoder;
        _frequency = frequency;
        _last = last;
        _compression = compression;
        _branches = branches;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        int inner = decoder ? inputChannels : outputChannels;
        (_kernel, _bias) = DemucsOperations<T>.Convolution(random,
            decoder ? new[] { inputChannels, outputChannels, kernelSize, 1 } : new[] { outputChannels, inputChannels, kernelSize, 1 }, outputChannels);
        (_gateKernel, _gateBias) = DemucsOperations<T>.Convolution(random,
            new[] { 2 * inner, inner, decoder ? 3 : 1, decoder && frequency ? 3 : 1 }, 2 * inner);
        _residuals = Enumerable.Range(0, branches).Select(b => new DemucsResidualLayer<T>(inner, Math.Max(1, inner / compression), 1 << b)).ToArray();
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_gateKernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_gateBias, PersistentTensorRole.Biases);
    }

    /// <summary>Kernel and bias of the strided or transposed convolution, then of the gated one.</summary>
    internal IReadOnlyList<Tensor<T>> Weights => [_kernel, _bias, _gateKernel, _gateBias];
    internal IReadOnlyList<DemucsResidualLayer<T>> Residuals => _residuals;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    /// <remarks>What a level does to L depends on its direction, so only encoder levels over frequencies say so.</remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 || _decoder || !_frequency ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
            new(TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, kernel: _kernelSize, stride: _stride, padding: _kernelSize / 4)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, length, width], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int[] ones = { 1, 1 }, stride = { _stride, 1 }, none = { 0, 0 };
        if (_decoder)
        {
            var context = new[] { 1, _frequency ? 1 : 0 };
            var y = DemucsOperations<T>.Gate(DemucsOperations<T>.AddPerChannel(Engine.Conv2D(input, _gateKernel, ones, context, ones), _gateBias));
            y = DemucsOperations<T>.AddPerChannel(Engine.ConvTranspose2D(Branch(y), _kernel, stride, none, none), _bias);
            return _last ? y : DemucsOperations<T>.Gelu(y);
        }

        // A recording is filled up to a whole number of strides; the frequencies always are one.
        int missing = _frequency ? 0 : (_stride - (input.Shape[2] % _stride)) % _stride;
        var x = missing == 0 ? input : Engine.TensorConstantPad(input, new[] { 0, 0, 0, missing }, NumOps.Zero);
        x = DemucsOperations<T>.AddPerChannel(Engine.Conv2D(x, _kernel, stride, new[] { _kernelSize / 4, 0 }, ones), _bias);
        x = Branch(DemucsOperations<T>.Gelu(x));
        return DemucsOperations<T>.Gate(DemucsOperations<T>.AddPerChannel(Engine.Conv2D(x, _gateKernel, ones, none, ones), _gateBias));
    }

    /// <summary>The residual branches along the time, for every frequency on its own.</summary>
    private Tensor<T> Branch(Tensor<T> x)
    {
        if (_residuals.Length == 0) return x;
        int batch = x.Shape[0], channels = x.Shape[1], length = x.Shape[2], width = x.Shape[3];
        var turned = new[] { 0, 2, 1, 3 };
        var y = _frequency
            ? Engine.Reshape(Engine.TensorPermute(x, turned).Contiguous(), new[] { batch * length, channels, width })
            : Engine.Reshape(x, new[] { batch, channels, length });
        foreach (var residual in _residuals) y = residual.Forward(y);
        return _frequency
            ? Engine.TensorPermute(Engine.Reshape(y, new[] { batch, length, channels, width }), turned).Contiguous()
            : Engine.Reshape(y, new[] { batch, channels, length, 1 });
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in _residuals) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in _residuals) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) DisposeOnceGuard.DisposeAll(_residuals, GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["OutputChannels"] = _outputChannels.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["Decoder"] = _decoder.ToString(culture);
        metadata["Frequency"] = _frequency.ToString(culture);
        metadata["Last"] = _last.ToString(culture);
        metadata["Compression"] = _compression.ToString(culture);
        metadata["Branches"] = _branches.ToString(culture);
        return metadata;
    }
}
