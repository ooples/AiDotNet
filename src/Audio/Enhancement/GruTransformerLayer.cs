using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// MP-SENet's transformer layer (Lu et al. 2023, Sec. III-B) over <c>[B, L, C]</c>: self-attention without positions, then a
/// feed-forward network that starts with a bidirectional GRU, which is what tells positions apart.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Attention finds the parts of the sound that belong together, and the GRU reads them in order,
/// forward and backward.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class GruTransformerLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _heads;
    private readonly int _units;
    private readonly double _dropoutRate;

    private readonly LayerNormalizationLayer<T>[] _norms;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _queryKeyValue;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _attentionOut;
    [SubLayerInput("1, 1, 2 * _units")]
    private readonly DenseLayer<T> _out;
    private readonly DropoutLayer<T>[] _dropout;

    // Reset gate, update gate and candidate stacked, as torch orders them; the recurrent side has a bias of its own.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inputAhead;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _recurrentAhead;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _inputBiasAhead;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _recurrentBiasAhead;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inputBehind;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _recurrentBehind;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _inputBiasBehind;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _recurrentBiasBehind;

    /// <summary>Initializes the layer.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="heads">Attention heads, which share the channels.</param>
    /// <param name="units">GRU units in each direction.</param>
    /// <param name="dropoutRate">Dropout after attention and after the feed-forward network.</param>
    public GruTransformerLayer([LayerState] int channels, [LayerState] int heads, [LayerState] int units, [LayerState] double dropoutRate)
        : base(new[] { -1, channels }, new[] { -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0 || channels % heads != 0) throw new ArgumentException($"{heads} heads cannot share {channels} channels.", nameof(heads));
        if (units <= 0) throw new ArgumentOutOfRangeException(nameof(units));
        _channels = channels;
        _heads = heads;
        _units = units;
        _dropoutRate = dropoutRate;

        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        _norms = Enumerable.Range(0, 3).Select(_ => new LayerNormalizationLayer<T>(channels, 1e-5)).ToArray();
        _queryKeyValue = Linear(3 * channels);
        _attentionOut = Linear(channels);
        _out = Linear(channels);
        _dropout = Enumerable.Range(0, 2).Select(_ => new DropoutLayer<T>(dropoutRate)).ToArray();

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        double bound = 1.0 / Math.Sqrt(units);
        Tensor<T> Uniform(params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, shape).Cast<T>();
        }

        _inputAhead = Uniform(3 * units, channels);
        _recurrentAhead = Uniform(3 * units, units);
        _inputBiasAhead = Uniform(3 * units);
        _recurrentBiasAhead = Uniform(3 * units);
        _inputBehind = Uniform(3 * units, channels);
        _recurrentBehind = Uniform(3 * units, units);
        _inputBiasBehind = Uniform(3 * units);
        _recurrentBiasBehind = Uniform(3 * units);
        RegisterTrainableParameter(_inputAhead, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_recurrentAhead, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_inputBiasAhead, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_recurrentBiasAhead, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_inputBehind, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_recurrentBehind, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_inputBiasBehind, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_recurrentBiasBehind, PersistentTensorRole.Biases);
    }

    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    internal DenseLayer<T> QueryKeyValue => _queryKeyValue;
    internal DenseLayer<T> AttentionOut => _attentionOut;
    internal DenseLayer<T> Out => _out;
    /// <summary>Weights and biases of the forward direction, then of the backward one, in torch's order.</summary>
    internal IReadOnlyList<Tensor<T>> Gru =>
        [_inputAhead, _recurrentAhead, _inputBiasAhead, _recurrentBiasAhead, _inputBehind, _recurrentBehind, _inputBiasBehind, _recurrentBiasBehind];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _channels)
            throw new ArgumentException($"Expected [batch, length, {_channels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], length = input.Shape[1], headDim = _channels / _heads;

        var all = _queryKeyValue.Forward(_norms[0].Forward(input));
        Tensor<T> Heads(int part) => Engine.TensorPermute(Engine.Reshape(
            Engine.TensorSlice(all, new[] { 0, 0, part * _channels }, new[] { batch, length, _channels }),
            new[] { batch, length, _heads, headDim }), new[] { 0, 2, 1, 3 }).Contiguous();
        var attended = Engine.ScaledDotProductAttention(Heads(0), Heads(1), Heads(2), mask: null, scale: null, out _);
        attended = Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, length, _channels });
        var x = Engine.TensorAdd(input, _dropout[0].Forward(_attentionOut.Forward(attended)));

        var h = _norms[1].Forward(x);
        var start = new Tensor<T>(new[] { batch, _units });
        var time = new[] { 1 };
        var ahead = Engine.GruSequenceForward(h, start, _inputAhead, _recurrentAhead, _inputBiasAhead, _recurrentBiasAhead, out _,
            returnSequences: true, resetAfter: true);
        var behind = Engine.TensorFlip(Engine.GruSequenceForward(Engine.TensorFlip(h, time), start, _inputBehind, _recurrentBehind,
            _inputBiasBehind, _recurrentBiasBehind, out _, returnSequences: true, resetAfter: true), time);
        h = Engine.TensorConcatenate(new[] { ahead, behind }, 2);
        // Leaky ReLU with a slope of 0.01.
        h = Engine.TensorSubtract(Engine.ReLU(h), Engine.TensorMultiplyScalar(Engine.ReLU(Engine.TensorNegate(h)), NumOps.FromDouble(0.01)));
        return _norms[2].Forward(Engine.TensorAdd(x, _dropout[1].Forward(_out.Forward(h))));
    }

    internal IEnumerable<LayerBase<T>> WeightedLayers()
        => ((IEnumerable<LayerBase<T>>)_norms).Append(_queryKeyValue).Append(_attentionOut).Append(_out);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers().Concat(_dropout)) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers().Concat(_dropout)) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
