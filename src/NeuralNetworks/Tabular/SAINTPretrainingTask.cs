using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// The pre-training of SAINT (Somepalli et al. 2021, section 4): a row and a spoiled view of it should get similar results
/// (contrastive part), and the original cells should be recoverable from the spoiled view (denoising part).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class SAINTPretrainingTask<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly SAINTEncoderLayer<T> _encoder;
    private readonly SAINTOptions<T> _options;
    private readonly Random _random;
    private readonly int[] _cardinalities;
    private readonly DenseLayer<T>[] _firstProjection;
    private readonly DenseLayer<T>[] _secondProjection;
    private readonly DenseLayer<T>[][] _recovery;

    internal SAINTPretrainingTask(IEngine engine, SAINTEncoderLayer<T> encoder, SAINTOptions<T> options, Random random)
    {
        _engine = engine;
        _encoder = encoder;
        _options = options;
        _random = random;
        _cardinalities = options.CategoricalCardinalities ?? Array.Empty<int>();
        int width = options.EmbeddingDimension, all = checked((encoder.TokenColumns.Length + 1) * width);
        bool projects = options.PretrainingContrastiveWeight > 0 && options.PretrainingProjection != ContrastiveProjection.None;
        _firstProjection = projects ? Perceptron(all, 6 * all / 5, all / 2) : Array.Empty<DenseLayer<T>>();
        _secondProjection = projects && options.PretrainingProjection == ContrastiveProjection.Separate
            ? Perceptron(all, 6 * all / 5, all / 2)
            : _firstProjection;
        // One network per column names the original category or number of its cell.
        _recovery = encoder.TokenColumns.Select((_, i) => i < _cardinalities.Length
            ? options.PretrainingCategoryWeight > 0 ? Perceptron(width, 5 * width, _cardinalities[i]) : Array.Empty<DenseLayer<T>>()
            : options.PretrainingNumberWeight > 0 ? Perceptron(width, 5 * width, 1) : Array.Empty<DenseLayer<T>>()).ToArray();
        if (options.PretrainingContrastiveWeight <= 0 && _recovery.All(layers => layers.Length == 0))
            throw new InvalidOperationException(
                "Nothing to pre-train: the weights of the contrastive loss and of recovering this table's columns are all 0.");

        TaskLayers = _firstProjection.Concat(projects && !ReferenceEquals(_firstProjection, _secondProjection)
            ? _secondProjection : Array.Empty<DenseLayer<T>>()).Concat(_recovery.SelectMany(layers => layers)).ToArray();
        Parameters = encoder.EncoderParameters().Concat(Training.TapeTrainingStep<T>.CollectParameters(TaskLayers, -1)).ToArray();
    }

    /// <summary>The layers that only pre-training uses: the projections, then the recovery of each column.</summary>
    internal IReadOnlyList<DenseLayer<T>> TaskLayers { get; }

    /// <summary>The weights the task trains.</summary>
    internal IReadOnlyList<Tensor<T>> Parameters { get; }

    private static DenseLayer<T>[] Perceptron(int inputs, int hidden, int outputs)
    {
        return new[] { Linear(inputs, hidden, new ReLUActivation<T>()), Linear(hidden, outputs, new IdentityActivation<T>()) };

        static DenseLayer<T> Linear(int from, int to, IActivationFunction<T> activation)
        {
            var layer = new DenseLayer<T>(to, activation, new TorchDefaultInitializationStrategy<T>(), BiasMode.Always);
            layer.ResolveFromShape(new[] { from });
            return layer;
        }
    }

    /// <summary>One epoch in random order, as the data of <see cref="Loss"/>.</summary>
    internal IEnumerable<IReadOnlyList<Tensor<T>>> Batches(Tensor<T> rows)
    {
        int count = rows.Shape[0], width = rows.Shape[1];
        var table = rows.Contiguous().Cast<double>().ToArray();
        var order = Permutation(count);
        for (int start = 0; start < count; start += _options.PretrainingBatchSize)
        {
            int size = Math.Min(_options.PretrainingBatchSize, count - start);
            var original = new double[size * width];
            for (int row = 0; row < size; row++) Array.Copy(table, order[start + row] * width, original, row * width, width);
            // CutMix: some cells come from the same column of another row.
            var spoiled = (double[])original.Clone();
            var donors = Permutation(size);
            for (int cell = 0; cell < spoiled.Length; cell++)
                if (_random.NextDouble() < _options.PretrainingReplacementRate)
                    spoiled[cell] = original[donors[cell / width] * width + cell % width];
            yield return Batch(original, spoiled, Permutation(size));
        }
    }

    /// <summary>
    /// The original rows, the spoiled rows, the spoiled rows each one is mixed with, the 1s that pair a row with its own view,
    /// what the recovery should say, and which numeric cells have an original.
    /// </summary>
    internal IReadOnlyList<Tensor<T>> Batch(double[] original, double[] spoiled, int[] partners)
    {
        // A tensor needs at least one column, also when the table has none of a kind.
        int size = partners.Length, width = original.Length / size, categories = Math.Max(1, _cardinalities.Sum());
        int numbers = Math.Max(1, _encoder.TokenColumns.Length - _cardinalities.Length);
        var mixed = new double[original.Length];
        var pairs = new double[size * size];
        var categoryTargets = new double[size * categories];
        var numberTargets = new double[size * numbers];
        var numberWeights = new double[size * numbers];
        for (int row = 0; row < size; row++)
        {
            Array.Copy(spoiled, partners[row] * width, mixed, row * width, width);
            pairs[row * size + row] = 1.0 / size;
        }
        for (int i = 0, offset = 0; i < _encoder.TokenColumns.Length; i++)
        {
            int column = _encoder.TokenColumns[i];
            // A cell without a value has no original to recover.
            var known = Enumerable.Range(0, size).Where(row => IsKnown(original[row * width + column], i)).ToArray();
            foreach (int row in known)
            {
                double value = original[row * width + column];
                if (i < _cardinalities.Length)
                {
                    if (!(value >= 0 && value < _cardinalities[i]) || value != Math.Floor(value))
                        throw new ArgumentException(
                            $"Column {column} holds {value}, but this categorical column needs whole numbers from 0 to {_cardinalities[i]}.");
                    categoryTargets[row * categories + offset + (int)value] = 1.0 / known.Length;
                }
                else
                {
                    int cell = row * numbers + i - _cardinalities.Length;
                    numberTargets[cell] = value;
                    numberWeights[cell] = 1.0;
                }
            }
            if (i < _cardinalities.Length) offset += _cardinalities[i];
        }
        double cells = numberWeights.Sum();
        if (cells > 0) for (int i = 0; i < numberWeights.Length; i++) numberWeights[i] /= cells;
        return new[]
        {
            Table(original, width), Table(spoiled, width), Table(mixed, width), Table(pairs, size), Table(categoryTargets, categories),
            Table(numberTargets, numbers), Table(numberWeights, numbers),
        };

        Tensor<T> Table(double[] values, int columns) => new Tensor<double>(values, new[] { size, columns }).Cast<T>();
    }

    private bool IsKnown(double value, int token) => token < _cardinalities.Length ? value != _cardinalities[token] : !double.IsNaN(value);

    private int[] Permutation(int count)
    {
        var values = Enumerable.Range(0, count).ToArray();
        for (int i = count - 1; i > 0; i--)
        {
            int other = _random.Next(i + 1);
            (values[i], values[other]) = (values[other], values[i]);
        }
        return values;
    }

    /// <summary>The weighted sum of the contrastive loss and the loss of recovering the original cells.</summary>
    internal Tensor<T> Loss(IReadOnlyList<Tensor<T>> data)
    {
        var spoiled = _encoder.Embed(data[1]);
        if (_options.PretrainingMixupWeight < 1)
            spoiled = _engine.TensorAdd(Scale(spoiled, _options.PretrainingMixupWeight),
                Scale(_encoder.Embed(data[2]), 1 - _options.PretrainingMixupWeight));
        var view = _encoder.Refine(spoiled);
        Tensor<T>? total = null;
        if (_options.PretrainingContrastiveWeight > 0)
            Add(Contrastive(Project(_encoder.Refine(_encoder.Embed(data[0])), _firstProjection), Project(view, _secondProjection), data[3]),
                _options.PretrainingContrastiveWeight);
        int rows = view.Shape[0], width = view.Shape[2];
        for (int i = 0, offset = 0; i < _recovery.Length; i++)
        {
            bool categorical = i < _cardinalities.Length;
            if (_recovery[i].Length > 0)
            {
                var guess = Run(_recovery[i], _engine.Reshape(
                    _engine.TensorSlice(view, new[] { 0, i + 1, 0 }, new[] { rows, 1, width }), new[] { rows, width }));
                if (categorical) Add(CrossEntropy(guess, Columns(data[4], offset, _cardinalities[i])), _options.PretrainingCategoryWeight);
                else
                {
                    var error = _engine.TensorSubtract(guess, Columns(data[5], i - _cardinalities.Length, 1));
                    Add(Sum(_engine.TensorMultiply(_engine.TensorMultiply(error, error), Columns(data[6], i - _cardinalities.Length, 1))),
                        _options.PretrainingNumberWeight);
                }
            }
            if (categorical) offset += _cardinalities[i];
        }
        return total ?? throw new InvalidOperationException("There is nothing to pre-train.");

        void Add(Tensor<T> loss, double weight)
        {
            var weighted = Scale(loss, weight);
            total = total is null ? weighted : _engine.TensorAdd(total, weighted);
        }

        Tensor<T> Columns(Tensor<T> x, int first, int count) => _engine.TensorSlice(x, new[] { 0, first }, new[] { rows, count });
    }

    /// <summary>The mean of both directions of InfoNCE: each row has to pick its own spoiled view, and each view its row.</summary>
    private Tensor<T> Contrastive(Tensor<T> rows, Tensor<T> views, Tensor<T> pairs)
    {
        var similarity = Scale(_engine.TensorMatMul(rows, _engine.TensorTranspose(views)), 1.0 / _options.PretrainingTemperature);
        return Scale(_engine.TensorAdd(CrossEntropy(similarity, pairs), CrossEntropy(_engine.TensorTranspose(similarity), pairs)), 0.5);
    }

    private Tensor<T> Project(Tensor<T> tokens, DenseLayer<T>[] projection)
    {
        var length = _engine.TensorSqrt(_engine.ReduceSum(_engine.TensorMultiply(tokens, tokens), new[] { 2 }, keepDims: true));
        var unit = _engine.Reshape(_engine.TensorDivide(tokens, _engine.TensorBroadcastTo(length, tokens._shape)),
            new[] { tokens.Shape[0], tokens.Shape[1] * tokens.Shape[2] });
        return Run(projection, unit);
    }

    private static Tensor<T> Run(DenseLayer<T>[] layers, Tensor<T> x)
    {
        foreach (var layer in layers) x = layer.Forward(x);
        return x;
    }

    private Tensor<T> CrossEntropy(Tensor<T> scores, Tensor<T> target)
        => Sum(_engine.TensorNegate(_engine.TensorMultiply(_engine.TensorLogSoftmax(scores, 1), target)));

    private Tensor<T> Sum(Tensor<T> x) => _engine.ReduceSum(x, new[] { 0, 1 }, keepDims: false);

    private Tensor<T> Scale(Tensor<T> x, double factor) => _engine.TensorMultiplyScalar(x, Ops.FromDouble(factor));
}
