using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// A transformer layer of Hybrid Transformer Demucs (Rouard et al. 2023, Sec. 3) over <c>[B, L, C]</c>: attention to the sequence
/// itself, or to the sequence of the other domain given as a second input, then a feed-forward network.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Norms come first, both parts are added with a small learned scale, and the output is normalized over the whole sequence.</para>
/// <para><b>For Beginners:</b> The layer lets every moment of the sound look at all others, or at the other view of the same sound.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class HTDemucsTransformerLayer<T> : LayerBase<T>, IShapeContract
{
    private const double InitialScale = 1e-4;

    private readonly int _channels;
    private readonly int _heads;
    private readonly int _hidden;
    private readonly double _dropoutRate;
    private readonly bool _cross;

    // Before the attention, for the other sequence of a cross layer, and before the feed-forward network.
    private readonly LayerNormalizationLayer<T>[] _norms;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _keyValue;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _attentionOut;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _expand;
    [SubLayerInput("1, 1, _hidden")]
    private readonly DenseLayer<T> _contract;
    private readonly DropoutLayer<T>[] _dropout;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _attentionScale;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _forwardScale;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outGain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outOffset;

    /// <summary>Initializes the layer.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="heads">Attention heads, which share the channels.</param>
    /// <param name="hidden">Units of the feed-forward network.</param>
    /// <param name="dropoutRate">Dropout after the attention and in the feed-forward network.</param>
    /// <param name="cross">Whether the layer attends to a second sequence.</param>
    public HTDemucsTransformerLayer([LayerState] int channels, [LayerState] int heads, [LayerState] int hidden, [LayerState] double dropoutRate,
        [LayerState] bool cross)
        : base(new[] { -1, channels }, new[] { -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0 || channels % heads != 0) throw new ArgumentException($"{heads} heads cannot share {channels} channels.", nameof(heads));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        _channels = channels;
        _heads = heads;
        _hidden = hidden;
        _dropoutRate = dropoutRate;
        _cross = cross;

        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        _norms = Enumerable.Range(0, cross ? 3 : 2).Select(_ => new LayerNormalizationLayer<T>(channels, 1e-5)).ToArray();
        _query = Linear(channels);
        _keyValue = Linear(2 * channels);
        _attentionOut = Linear(channels);
        _expand = Linear(hidden);
        _contract = Linear(channels);
        _dropout = Enumerable.Range(0, 3).Select(_ => new DropoutLayer<T>(dropoutRate)).ToArray();
        _attentionScale = DemucsOperations<T>.Filled(InitialScale, channels);
        _forwardScale = DemucsOperations<T>.Filled(InitialScale, channels);
        _outGain = DemucsOperations<T>.Filled(1, channels);
        _outOffset = new Tensor<T>(new[] { channels });
        RegisterTrainableParameter(_attentionScale, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_forwardScale, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outGain, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outOffset, PersistentTensorRole.Biases);
    }

    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    /// <summary>Queries, keys and values, the projection after the attention, and the two layers of the feed-forward network.</summary>
    internal IReadOnlyList<DenseLayer<T>> Linears => [_query, _keyValue, _attentionOut, _expand, _contract];
    /// <summary>Scales of the attention and the feed-forward network, then gain and offset of the last norm.</summary>
    internal IReadOnlyList<Tensor<T>> Scales => [_attentionScale, _forwardScale, _outGain, _outOffset];
    internal bool Cross => _cross;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override bool RequiresMultipleInputs => _cross;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ];

    /// <inheritdoc />
    /// <remarks>A cross layer that gets one sequence attends to that sequence.</remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Run(input, input);

    /// <inheritdoc />
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Length == 1) return Forward(inputs[0]);
        if (inputs.Length != 2 || !_cross) throw new ArgumentException($"Expected {(_cross ? "one or two sequences" : "one sequence")}, got {inputs.Length}.", nameof(inputs));
        return Run(inputs[0], inputs[1]);
    }

    private Tensor<T> Run(Tensor<T> input, Tensor<T> other)
    {
        foreach (var sequence in new[] { input, other })
        {
            if (sequence.Rank != 3 || sequence.Shape[2] != _channels || sequence.Shape[0] != input.Shape[0])
                throw new ArgumentException($"Expected [batch, length, {_channels}], got [{string.Join(",", sequence.Shape.ToArray())}].", nameof(input));
        }

        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], length = input.Shape[1], width = _channels / _heads;
        Tensor<T> Heads(Tensor<T> x, int start)
        {
            int count = x.Shape[1];
            var part = x.Shape[2] == _channels ? x : Engine.TensorSlice(x, new[] { 0, 0, start }, new[] { batch, count, _channels });
            return Engine.TensorPermute(Engine.Reshape(part, new[] { batch, count, _heads, width }), new[] { 0, 2, 1, 3 }).Contiguous();
        }

        var normed = _norms[0].Forward(input);
        var keyValue = _keyValue.Forward(_cross ? _norms[1].Forward(other) : normed);
        var attended = Engine.ScaledDotProductAttention(Heads(_query.Forward(normed), 0), Heads(keyValue, 0), Heads(keyValue, _channels), mask: null, scale: null, out _);
        attended = Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, length, _channels });
        var x = Engine.TensorAdd(input, Scaled(_dropout[0].Forward(_attentionOut.Forward(attended)), _attentionScale));
        var h = _dropout[1].Forward(DemucsOperations<T>.Gelu(_expand.Forward(_norms[_norms.Length - 1].Forward(x))));
        x = Engine.TensorAdd(x, Scaled(_dropout[2].Forward(_contract.Forward(h)), _forwardScale));

        var turned = new[] { 0, 2, 1 };
        return Engine.TensorPermute(DemucsOperations<T>.Normalize(Engine.TensorPermute(x, turned).Contiguous(), _outGain, _outOffset), turned).Contiguous();
    }

    private Tensor<T> Scaled(Tensor<T> x, Tensor<T> scale)
        => Engine.TensorMultiply(x, Engine.TensorBroadcastTo(Engine.Reshape(scale, new[] { 1, 1, _channels }), x.Shape.ToArray()));

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Parts()) layer.ResetState();
    }

    private IEnumerable<LayerBase<T>> Parts() => ((IEnumerable<LayerBase<T>>)_norms).Concat(Linears).Concat(_dropout);

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) DisposeOnceGuard.DisposeAll(Parts(), GetType().Name);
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
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["Cross"] = _cross.ToString(culture);
        return metadata;
    }
}
