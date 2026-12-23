using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;

namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// A linear map over time, <c>[batch, series, inputSteps]</c> to <c>[batch, series, outputSteps]</c>, with one set of weights for
/// all series or one for each: the <c>nn.Linear</c> layers of DLinear and NLinear (Zeng et al. 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 3, 6", TestConstructorArgs = "3, 6, 4, true")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SeriesLinearLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _series;
    private readonly int _inputSteps;
    private readonly int _outputSteps;
    private readonly bool _individual;

    // [sets, inputSteps, outputSteps]: one set for all series, or one for each.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _weights;

    // [sets, outputSteps]
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T> _biases;

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="series">The number of series.</param>
    /// <param name="inputSteps">The steps read.</param>
    /// <param name="outputSteps">The steps returned.</param>
    /// <param name="individual">Whether each series has its own weights.</param>
    public SeriesLinearLayer(
        [LayerState] int series, [LayerState] int inputSteps, [LayerState] int outputSteps, [LayerState] bool individual)
        : base(new[] { series, inputSteps }, new[] { series, outputSteps })
    {
        if (series <= 0) throw new ArgumentOutOfRangeException(nameof(series));
        if (inputSteps <= 0) throw new ArgumentOutOfRangeException(nameof(inputSteps));
        if (outputSteps <= 0) throw new ArgumentOutOfRangeException(nameof(outputSteps));
        _series = series;
        _inputSteps = inputSteps;
        _outputSteps = outputSteps;
        _individual = individual;
        int sets = individual ? series : 1;
        _weights = new Tensor<T>(new[] { sets, inputSteps, outputSteps });
        _biases = new Tensor<T>(new[] { sets, outputSteps });
        Initialize(Random, LinearForecasterInitialization.Uniform);
    }

    /// <summary>Draws the weights training starts from.</summary>
    internal void Initialize(Random random, LinearForecasterInitialization start)
    {
        double bound = 1.0 / Math.Sqrt(_inputSteps);
        void Fill(Tensor<T> tensor, bool average)
        {
            var values = new double[tensor.Length];
            for (int i = 0; i < values.Length; i++)
                values[i] = average ? 1.0 / _inputSteps : (2.0 * random.NextDouble() - 1.0) * bound;
            new Tensor<double>(values, tensor.Shape.ToArray()).Cast<T>().Data.Span.CopyTo(tensor.Data.Span);
        }

        Fill(_weights, start == LinearForecasterInitialization.Average);
        Fill(_biases, false);
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var kept = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels));
        var mapped = new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_outputSteps));
        return inputRank switch
        {
            2 => new[] { kept, mapped },
            3 => new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), kept, mapped },
            _ => null,
        };
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _inputSteps || input.Shape[input.Rank - 2] != _series)
            throw new ArgumentException(
                $"This layer takes [batch, {_series}, {_inputSteps}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Rank == 2 ? 1 : input.Shape[0];

        Tensor<T> output;
        if (!_individual || _series == 1)
        {
            var mapped = Engine.TensorMatMul(
                Engine.Reshape(input, new[] { batch * _series, _inputSteps }), Engine.Reshape(_weights, new[] { _inputSteps, _outputSteps }));
            output = Engine.Reshape(
                Engine.TensorAdd(mapped, Engine.TensorBroadcastTo(_biases, mapped.Shape.ToArray())), new[] { batch, _series, _outputSteps });
        }
        else
        {
            var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, _series, _inputSteps }) : input;
            var mapped = Engine.BatchMatMul(Engine.TensorPermute(x, new[] { 1, 0, 2 }), _weights);
            output = Engine.TensorAdd(
                Engine.TensorPermute(mapped, new[] { 1, 0, 2 }),
                Engine.TensorBroadcastTo(Engine.Reshape(_biases, new[] { 1, _series, _outputSteps }), new[] { batch, _series, _outputSteps }));
        }

        return input.Rank == 2 ? Engine.Reshape(output, new[] { _series, _outputSteps }) : output;
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Series"] = _series.ToString(culture);
        metadata["InputSteps"] = _inputSteps.ToString(culture);
        metadata["OutputSteps"] = _outputSteps.ToString(culture);
        metadata["Individual"] = _individual.ToString(culture);
        return metadata;
    }

    /// <summary>
    /// The weights by the names of the authors' code. With weights for each series, a tensor appears once per series, whose
    /// part of it is the entry <c>Series</c> along the first axis.
    /// </summary>
    internal IEnumerable<(string Name, Tensor<T> Tensor, int Series)> NamedTensors(string name)
    {
        for (int i = 0; i < (_individual ? _series : 1); i++)
        {
            string prefix = _individual ? $"{name}.{i}" : name;
            yield return (prefix + ".weight", _weights, i);
            yield return (prefix + ".bias", _biases, i);
        }
    }
}
