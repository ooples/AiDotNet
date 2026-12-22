using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// The token-semantic module of HTS-AT (Chen et al. 2022, Sec. 2.3): tokens <c>[B, N, C]</c> of the folded spectrogram to every event's score
/// at every step in time, <c>[B, T, classes]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The spectrogram was cut into groups in time that lie above each other in the image. The layer lines them up again, and a
/// convolution as high as all the frequencies reads three steps at a time.</para>
/// <para><b>For Beginners:</b> The transformer knows what sounds are in a clip. This layer also says when.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class TokenSemanticLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputs;
    private readonly int _classes;
    private readonly int _side;
    private readonly int _groups;
    private readonly bool _convolves;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    /// <summary>Initializes the layer.</summary>
    /// <param name="inputs">Features of a token.</param>
    /// <param name="classes">Events.</param>
    /// <param name="side">Tokens along each side of the image.</param>
    /// <param name="groups">Groups in time that lie above each other.</param>
    /// <param name="convolves">Whether the convolution reads all frequencies and three steps, or their mean at one step.</param>
    public TokenSemanticLayer([LayerState] int inputs, [LayerState] int classes, [LayerState] int side, [LayerState] int groups, [LayerState] bool convolves)
        : base(new[] { side * side, inputs }, new[] { side * groups, classes })
    {
        if (inputs <= 0) throw new ArgumentOutOfRangeException(nameof(inputs));
        if (classes <= 0) throw new ArgumentOutOfRangeException(nameof(classes));
        if (side <= 0) throw new ArgumentOutOfRangeException(nameof(side));
        if (groups <= 0 || side % groups != 0) throw new ArgumentException($"{groups} groups do not divide {side} rows of tokens.", nameof(groups));
        _inputs = inputs;
        _classes = classes;
        _side = side;
        _groups = groups;
        _convolves = convolves;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        int rows = convolves ? side / groups : 1, steps = convolves ? 3 : 1;
        double bound = 1 / Math.Sqrt(inputs * rows * steps);
        Tensor<T> Uniform(params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, shape).Cast<T>();
        }

        _kernel = Uniform(classes, inputs, rows, steps);
        _bias = Uniform(classes);
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    internal Tensor<T> Kernel => _kernel;
    internal Tensor<T> Bias => _bias;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Fixed(_side * _groups)),
            new(TensorAxis.Features, AxisRelation.Fixed(_classes)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _side * _side || input.Shape[2] != _inputs)
            throw new ArgumentException($"Expected [batch, {_side * _side}, {_inputs}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], bins = _side / _groups;
        var x = Engine.Reshape(input, new[] { batch, _groups, bins, _side, _inputs });
        x = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 4, 2, 1, 3 }).Contiguous(), new[] { batch, _inputs, bins, _groups * _side });
        if (!_convolves) x = Engine.ReduceMean(x, new[] { 2 }, keepDims: true);
        x = Engine.Conv2D(x, _kernel, new[] { 1, 1 }, new[] { 0, _convolves ? 1 : 0 }, new[] { 1, 1 });
        x = AiDotNet.Audio.SourceSeparation.DemucsOperations<T>.AddPerChannel(x, _bias);
        return Engine.TensorPermute(Engine.Reshape(x, new[] { batch, _classes, _groups * _side }), new[] { 0, 2, 1 }).Contiguous();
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
        metadata["Classes"] = _classes.ToString(culture);
        metadata["Side"] = _side.ToString(culture);
        metadata["Groups"] = _groups.ToString(culture);
        metadata["Convolves"] = _convolves.ToString(culture);
        return metadata;
    }
}
