using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// TabDDPM's network: from a noisy row, its time and its class to one value per value of the row.
/// </summary>
/// <remarks>
/// <para>
/// Kotelnikov et al. 2023, <c>MLPDiffusion</c> of the authors' code. The row, the time and the class each become a vector of the
/// same length; their sum goes through hidden layers with ReLU and dropout and one last linear layer.
/// </para>
/// <para>
/// An input row holds the noisy values, then the time, then a one-hot code of the class if there are classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.Medium, TestInputShape = "4, 4",
    TestConstructorArgs = "3, new[] { 8 }")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class TabularDenoiserLayer<T> : LayerBase<T>, IShapeContract
{
    private const int RowMap = 0, TimeHidden = 1, TimeOutput = 2, FirstBlock = 3;

    private readonly int _rowWidth;
    private readonly int[] _hiddenWidths;
    private readonly int _classCount;
    private readonly int _embeddingWidth;
    private readonly double _dropoutRate;

    // The row's layer, the two of the time, the hidden ones and the last one, each as [inputs, outputs] and [1, outputs].
    private readonly Tensor<T>[] _weights;
    private readonly Tensor<T>[] _biases;
    private readonly Tensor<T>[] _classVectors;  // One table [classes, width], or none
    private readonly DropoutLayer<T>[] _dropouts;

    [Scratch]
    private readonly Tensor<T> _frequencies;

    /// <summary>Creates the network.</summary>
    /// <param name="rowWidth">The number of values of a row.</param>
    /// <param name="hiddenWidths">The widths of the hidden layers.</param>
    /// <param name="classCount">The number of classes, or 0 for none.</param>
    /// <param name="embeddingWidth">The length of the vectors of the row, the time and the class.</param>
    /// <param name="dropoutRate">Dropout after each hidden layer.</param>
    public TabularDenoiserLayer(
        [LayerState] int rowWidth,
        [LayerState] int[] hiddenWidths,
        [LayerState] int classCount = 0,
        [LayerState] int embeddingWidth = 128,
        [LayerState] double dropoutRate = 0.0)
        : base(new[] { rowWidth + 1 + classCount }, new[] { rowWidth })
    {
        if (rowWidth <= 0) throw new ArgumentOutOfRangeException(nameof(rowWidth));
        if (hiddenWidths is null) throw new ArgumentNullException(nameof(hiddenWidths));
        if (hiddenWidths.Length == 0 || Array.Exists(hiddenWidths, width => width <= 0))
            throw new ArgumentException("Every hidden layer needs a width above 0.", nameof(hiddenWidths));
        if (classCount < 0) throw new ArgumentOutOfRangeException(nameof(classCount));
        if (embeddingWidth < 2) throw new ArgumentOutOfRangeException(nameof(embeddingWidth));
        if (!(dropoutRate >= 0 && dropoutRate < 1)) throw new ArgumentOutOfRangeException(nameof(dropoutRate));
        _rowWidth = rowWidth;
        _hiddenWidths = hiddenWidths.ToArray();
        _classCount = classCount;
        _embeddingWidth = embeddingWidth;
        _dropoutRate = dropoutRate;
        _frequencies = TimeFrequencies(Engine, embeddingWidth);

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        var widths = new List<(int Inputs, int Outputs)>
        {
            (rowWidth, embeddingWidth), (embeddingWidth, embeddingWidth), (embeddingWidth, embeddingWidth),
        };
        int width = embeddingWidth;
        foreach (int next in _hiddenWidths)
        {
            widths.Add((width, next));
            width = next;
        }
        widths.Add((width, rowWidth));

        _weights = widths.Select(map => Uniform(map.Inputs, map.Inputs, map.Outputs)).ToArray();
        _biases = widths.Select(map => Uniform(map.Inputs, 1, map.Outputs)).ToArray();
        _classVectors = Array.Empty<Tensor<T>>();
        if (classCount > 0)
        {
            var table = new Tensor<T>(new[] { classCount, embeddingWidth });
            Engine.TensorNormalInPlace(table, 0.0, 1.0, random.Next());
            _classVectors = new[] { table };
        }

        for (int i = 0; i < _weights.Length; i++)
        {
            RegisterTrainableParameter(_weights[i], PersistentTensorRole.Weights);
            RegisterTrainableParameter(_biases[i], PersistentTensorRole.Biases);
        }
        foreach (var table in _classVectors) RegisterTrainableParameter(table, PersistentTensorRole.Weights);
        _dropouts = dropoutRate > 0 ? _hiddenWidths.Select(_ => new DropoutLayer<T>(dropoutRate)).ToArray() : Array.Empty<DropoutLayer<T>>();
        foreach (var layer in _dropouts) RegisterSubLayer(layer);

        // The start of a linear layer in PyTorch: uniform within 1 / sqrt(inputs).
        Tensor<T> Uniform(int inputs, params int[] shape)
        {
            var tensor = new Tensor<T>(shape);
            double bound = 1.0 / Math.Sqrt(inputs);
            Engine.TensorUniformInPlace(tensor, -bound, bound, random.Next());
            return tensor;
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The number of values of a row.</summary>
    internal int RowWidth => _rowWidth;

    /// <summary>The number of classes, or 0 for none.</summary>
    internal int ClassCount => _classCount;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_rowWidth)),
            };

    /// <summary>The frequencies of a time code, <c>[1, width / 2]</c>: 10000^(-i / (width / 2)).</summary>
    internal static Tensor<T> TimeFrequencies(IEngine engine, int width)
    {
        int half = width / 2;
        return engine.Reshape(engine.TensorExp(engine.TensorMultiplyScalar(
            engine.TensorArange<double>(0, half, 1), -Math.Log(10000.0) / half)).Cast<T>(), new[] { 1, half });
    }

    /// <summary>The cosines, then the sines, of each row's time at each frequency, and a 0 when the width is odd.</summary>
    internal static Tensor<T> TimeCode(IEngine engine, Tensor<T> times, Tensor<T> frequencies, int width)
    {
        var angles = engine.TensorMatMul(times, frequencies);
        var parts = new List<Tensor<T>> { engine.TensorCos(angles), engine.TensorSin(angles) };
        if (width % 2 != 0) parts.Add(new Tensor<T>(new[] { times.Shape[0], 1 }));
        return engine.TensorConcatenate(parts.ToArray(), axis: 1);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var time = TimeCode(Engine, Engine.TensorNarrow(rows, 1, _rowWidth, 1), _frequencies, _embeddingWidth);
        time = Linear(TimeOutput, Engine.Swish(Linear(TimeHidden, time)));
        if (_classCount > 0)
        {
            var vectors = Engine.TensorMatMul(Engine.TensorNarrow(rows, 1, _rowWidth + 1, _classCount), _classVectors[0]);
            time = Engine.TensorAdd(time, Engine.Swish(vectors));
        }

        var values = Engine.TensorAdd(Linear(RowMap, Engine.TensorNarrow(rows, 1, 0, _rowWidth)), time);
        for (int block = 0; block < _hiddenWidths.Length; block++)
        {
            values = Engine.ReLU(Linear(FirstBlock + block, values));
            if (_dropouts.Length > 0) values = _dropouts[block].Forward(values);
        }

        var output = Linear(_weights.Length - 1, values);
        return input.Rank == 1 ? Engine.Reshape(output, new[] { _rowWidth }) : output;
    }

    private Tensor<T> Linear(int index, Tensor<T> values)
    {
        var product = Engine.TensorMatMul(values, _weights[index]);
        return Engine.TensorAdd(product, Engine.TensorBroadcastTo(_biases[index], product._shape));
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var layer in _dropouts) layer.ResetState();
    }
}
