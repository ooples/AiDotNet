using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Fingerprinting;

/// <summary>
/// The divide-and-encode projection of the neural audio fingerprinter (Chang et al. 2021, after Lai et al. 2015): a vector <c>[B, D]</c> is cut into
/// as many slices as the fingerprint has values, and each slice has its own two-layer network that gives one of them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Every number of the fingerprint comes from its own part of the features, so no two say the same.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DivideAndEncodeLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputs;
    private readonly int _slices;
    private readonly int _hidden;
    private readonly int _size;

    // [slices, slice, hidden], [slices, 1, hidden], [slices, hidden, 1], [slices, 1, 1].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _first;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _firstBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _second;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _secondBias;

    /// <summary>Initializes the layer.</summary>
    /// <param name="inputs">Features of the input.</param>
    /// <param name="slices">Slices, which is the number of outputs.</param>
    /// <param name="hidden">Hidden units of each slice's network.</param>
    public DivideAndEncodeLayer([LayerState] int inputs, [LayerState] int slices, [LayerState] int hidden)
        : base(new[] { inputs }, new[] { slices })
    {
        if (slices <= 0) throw new ArgumentOutOfRangeException(nameof(slices));
        if (inputs <= 0 || inputs % slices != 0) throw new ArgumentException($"{inputs} features cannot be cut into {slices} equal slices.", nameof(inputs));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        _inputs = inputs;
        _slices = slices;
        _hidden = hidden;
        _size = inputs / slices;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        Tensor<T> Glorot(int from, int to)
        {
            double bound = Math.Sqrt(6.0 / (from + to));
            var values = new double[slices * from * to];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, new[] { slices, from, to }).Cast<T>();
        }

        _first = Glorot(_size, hidden);
        _firstBias = new Tensor<T>(new[] { slices, 1, hidden });
        _second = Glorot(hidden, 1);
        _secondBias = new Tensor<T>(new[] { slices, 1, 1 });
        RegisterTrainableParameter(_first, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_firstBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_second, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_secondBias, PersistentTensorRole.Biases);
    }

    internal IReadOnlyList<Tensor<T>> Weights => new[] { _first, _firstBias, _second, _secondBias };

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Fixed(_slices)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != _inputs)
            throw new ArgumentException($"Expected [batch, {_inputs}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0];
        Tensor<T> Linear(Tensor<T> x, Tensor<T> weight, Tensor<T> bias)
        {
            var y = Engine.BatchMatMul(x, weight);
            return Engine.TensorAdd(y, Engine.TensorBroadcastTo(bias, y._shape));
        }

        var x = Engine.TensorPermute(Engine.Reshape(input, new[] { batch, _slices, _size }), new[] { 1, 0, 2 }).Contiguous();
        x = Linear(Engine.ELU(Linear(x, _first, _firstBias), 1.0), _second, _secondBias);
        return Engine.TensorPermute(Engine.Reshape(x, new[] { _slices, batch }), new[] { 1, 0 }).Contiguous();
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
        metadata["Slices"] = _slices.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        return metadata;
    }
}
