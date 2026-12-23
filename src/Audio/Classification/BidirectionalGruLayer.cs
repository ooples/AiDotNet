using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// A GRU that reads <c>[B, T, F]</c> forward and one that reads it backward, in torch's form: the reset gate acts after the recurrent
/// product, which has a bias of its own.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> What comes after a sound helps to tell what it was, so one reader starts at the end.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BidirectionalGruLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputs;
    private readonly int _units;

    // Reset gate, update gate and candidate stacked, as torch orders them.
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
    /// <param name="inputs">Features in.</param>
    /// <param name="units">Units in each direction.</param>
    public BidirectionalGruLayer([LayerState] int inputs, [LayerState] int units)
        : base(new[] { -1, inputs }, new[] { -1, 2 * units })
    {
        if (inputs <= 0) throw new ArgumentOutOfRangeException(nameof(inputs));
        if (units <= 0) throw new ArgumentOutOfRangeException(nameof(units));
        _inputs = inputs;
        _units = units;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var drawn = Draw(random);
        (_inputAhead, _recurrentAhead, _inputBiasAhead, _recurrentBiasAhead) = (drawn[0], drawn[1], drawn[2], drawn[3]);
        (_inputBehind, _recurrentBehind, _inputBiasBehind, _recurrentBiasBehind) = (drawn[4], drawn[5], drawn[6], drawn[7]);
        RegisterTrainableParameter(_inputAhead, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_recurrentAhead, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_inputBiasAhead, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_recurrentBiasAhead, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_inputBehind, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_recurrentBehind, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_inputBiasBehind, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_recurrentBiasBehind, PersistentTensorRole.Biases);
        NoteConstructorInitialization(drawn);
    }

    // PyTorch's start, U(±1/√units), in the order of Weights.
    private Tensor<T>[] Draw(Random random)
    {
        double bound = 1.0 / Math.Sqrt(_units);
        Tensor<T> Uniform(params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, shape).Cast<T>();
        }

        return Enumerable.Range(0, 2).SelectMany(_ => new[]
        {
            Uniform(3 * _units, _inputs), Uniform(3 * _units, _units), Uniform(3 * _units), Uniform(3 * _units),
        }).ToArray();
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        var weights = Weights.ToArray();
        if (!TryBeginSeededReinitialization(weights, out var random)) return;
        var drawn = Draw(random);
        for (int i = 0; i < weights.Length; i++) drawn[i].AsSpan().CopyTo(weights[i].AsWritableSpan());
        CompleteSeededReinitialization(weights);
    }

    /// <summary>Weights and biases of the forward direction, then of the backward one, in torch's order.</summary>
    internal IReadOnlyList<Tensor<T>> Weights =>
        [_inputAhead, _recurrentAhead, _inputBiasAhead, _recurrentBiasAhead, _inputBehind, _recurrentBehind, _inputBiasBehind, _recurrentBiasBehind];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Fixed(2 * _units)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _inputs)
            throw new ArgumentException($"Expected [batch, time, {_inputs}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var start = new Tensor<T>(new[] { input.Shape[0], _units });
        var time = new[] { 1 };
        var ahead = Engine.GruSequenceForward(input, start, _inputAhead, _recurrentAhead, _inputBiasAhead, _recurrentBiasAhead, out _,
            returnSequences: true, resetAfter: true);
        var behind = Engine.TensorFlip(Engine.GruSequenceForward(Engine.TensorFlip(input, time), start, _inputBehind, _recurrentBehind,
            _inputBiasBehind, _recurrentBiasBehind, out _, returnSequences: true, resetAfter: true), time);
        return Engine.TensorConcatenate(new[] { ahead, behind }, 2);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Inputs"] = _inputs.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        return metadata;
    }
}
