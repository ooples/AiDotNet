using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// The input embedding of TimesNet (Wu et al. 2023, App. on implementation), the reference <c>DataEmbedding</c>: a circular
/// convolution over three time steps, a sinusoidal position, and a linear map of the covariates.
/// </summary>
/// <remarks>It takes <c>[batch, time, variables + covariates]</c> and returns <c>[batch, time, modelDimension]</c>.</remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 6, 5", TestConstructorArgs = "3, 2, 8")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class TimesNetEmbeddingLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Kernel = 3;

    private readonly int _variables;
    private readonly int _covariates;
    private readonly int _modelDimension;

    // [variables * 3, modelDimension]: the row of variable n at lag j of the kernel is n * 3 + j.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _convolution;

    // [covariates, modelDimension]; no entry without covariates.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly List<Tensor<T>> _covariateMap = new();

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="variables">The variables to forecast, the first columns of the input.</param>
    /// <param name="covariates">The covariates after them, such as time features.</param>
    /// <param name="modelDimension">The width of the embedding.</param>
    public TimesNetEmbeddingLayer([LayerState] int variables, [LayerState] int covariates, [LayerState] int modelDimension)
        : base(new[] { -1, variables + covariates }, new[] { -1, modelDimension })
    {
        if (variables <= 0) throw new ArgumentOutOfRangeException(nameof(variables));
        if (covariates < 0) throw new ArgumentOutOfRangeException(nameof(covariates));
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        _variables = variables;
        _covariates = covariates;
        _modelDimension = modelDimension;

        // kaiming_normal_(mode="fan_in", nonlinearity="leaky_relu") has the gain sqrt(2).
        double deviation = Math.Sqrt(2.0 / (variables * Kernel));
        _convolution = Draw(new[] { variables * Kernel, modelDimension }, () => Random.NextGaussian() * deviation);
        if (covariates > 0)
        {
            // nn.Linear: uniform in ±1/√inputs.
            double bound = 1.0 / Math.Sqrt(covariates);
            _covariateMap.Add(Draw(new[] { covariates, modelDimension }, () => (2.0 * Random.NextDouble() - 1.0) * bound));
        }
    }

    private static Tensor<T> Draw(int[] shape, Func<double> next)
    {
        var values = new double[shape[0] * shape[1]];
        for (int i = 0; i < values.Length; i++) values[i] = next();
        return new Tensor<double>(values, shape).Cast<T>();
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var kept = new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time));
        var mapped = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_modelDimension));
        return inputRank switch
        {
            2 => new[] { kept, mapped },
            3 => new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), kept, mapped },
            _ => null,
        };
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int columns = _variables + _covariates;
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != columns)
            throw new ArgumentException(
                $"This embedding takes [batch, time, {columns}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], columns }) : input;
        int batch = x.Shape[0], time = x.Shape[1], rows = batch * time;

        var series = _covariates > 0 ? Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, time, _variables }) : x;
        // Each step beside the one before and the one after it; the ends wrap around.
        var windows = Engine.TensorPermute(
            Engine.Reshape(
                Engine.TensorConcatenate(new[] { Rotate(series, time - 1), series, Rotate(series, 1) }, 2),
                new[] { batch, time, Kernel, _variables }),
            new[] { 0, 1, 3, 2 });
        var embedded = Engine.TensorMatMul(Engine.Reshape(windows, new[] { rows, _variables * Kernel }), _convolution);

        if (_covariates > 0)
        {
            var marks = Engine.TensorSlice(x, new[] { 0, 0, _variables }, new[] { batch, time, _covariates });
            embedded = Engine.TensorAdd(embedded, Engine.TensorMatMul(Engine.Reshape(marks, new[] { rows, _covariates }), _covariateMap[0]));
        }

        var shape = new[] { batch, time, _modelDimension };
        var output = Engine.TensorAdd(Engine.Reshape(embedded, shape), Engine.TensorBroadcastTo(Positions(time), shape));
        return input.Rank == 2 ? Engine.Reshape(output, new[] { time, _modelDimension }) : output;
    }

    /// <summary>Moves the first <paramref name="steps"/> steps behind the last one.</summary>
    private Tensor<T> Rotate(Tensor<T> series, int steps)
    {
        int batch = series.Shape[0], time = series.Shape[1], width = series.Shape[2];
        if (time == 1) return series;
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorSlice(series, new[] { 0, steps, 0 }, new[] { batch, time - steps, width }),
            Engine.TensorSlice(series, new[] { 0, 0, 0 }, new[] { batch, steps, width }),
        }, 1);
    }

    // The reference PositionalEmbedding: sines in the even columns, cosines in the odd ones.
    private Tensor<T> Positions(int time)
    {
        var values = new double[time * _modelDimension];
        for (int i = 0; i < _modelDimension; i++)
        {
            double rate = Math.Exp((i - i % 2) * -(Math.Log(10000.0) / _modelDimension));
            for (int t = 0; t < time; t++)
                values[t * _modelDimension + i] = i % 2 == 0 ? Math.Sin(t * rate) : Math.Cos(t * rate);
        }

        return new Tensor<double>(values, new[] { 1, time, _modelDimension }).Cast<T>();
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Variables"] = _variables.ToString(culture);
        metadata["Covariates"] = _covariates.ToString(culture);
        metadata["ModelDimension"] = _modelDimension.ToString(culture);
        return metadata;
    }

    /// <summary>The weights by the reference's names, for loading and comparing them.</summary>
    internal IEnumerable<(string Name, Tensor<T> Tensor)> NamedTensors()
    {
        yield return ("value_embedding.tokenConv.weight", _convolution);
        foreach (var map in _covariateMap) yield return ("temporal_embedding.embed.weight", map);
    }
}
