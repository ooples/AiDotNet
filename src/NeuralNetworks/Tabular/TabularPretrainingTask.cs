using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// The pre-training of TabTransformer (Huang et al. 2020, section 2): spoils some categorical cells of each row and scores
/// how well a classifier per column recognizes them from the refined vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class TabularPretrainingTask<T>
{
    private readonly IEngine _engine;
    private readonly TabTransformerEncoderLayer<T> _encoder;
    private readonly TabTransformerOptions<T> _options;
    private readonly Random _random;
    private readonly int[] _cardinalities;
    private readonly int[] _firstCategories;
    private readonly int _cellsPerRow;
    private readonly DenseLayer<T>[] _classifiers;

    internal TabularPretrainingTask(IEngine engine, TabTransformerEncoderLayer<T> encoder, TabTransformerOptions<T> options, Random random)
    {
        _engine = engine;
        _encoder = encoder;
        _options = options;
        _random = random;
        _cardinalities = options.CategoricalCardinalities ?? Array.Empty<int>();
        _firstCategories = _cardinalities.Select((_, i) => _cardinalities.Take(i).Sum()).ToArray();
        _cellsPerRow = Math.Max(1, (int)Math.Round(options.PretrainingReplacementRate * _cardinalities.Length));
        if (Masked && !options.AddMissingCategory)
            throw new InvalidOperationException("MaskedLanguageModeling marks cells as missing and needs AddMissingCategory.");
        if (!Masked && _cardinalities.Any(count => count < 2))
            throw new InvalidOperationException(
                "ReplacedTokenDetection needs at least 2 categories in every categorical column, or there is nothing to replace a cell with.");
        _classifiers = _cardinalities.Select(count =>
        {
            var classifier = new DenseLayer<T>(Masked ? count : 1, (IActivationFunction<T>)new IdentityActivation<T>(),
                new TorchDefaultInitializationStrategy<T>(), BiasMode.Always);
            classifier.ResolveFromShape(new[] { options.EmbeddingDimension });
            return classifier;
        }).ToArray();
        Parameters = encoder.ContextParameters().Concat(Training.TapeTrainingStep<T>.CollectParameters(_classifiers, -1)).ToArray();
    }

    private bool Masked => _options.PretrainingMethod == TabularPretrainingMethod.MaskedLanguageModeling;

    /// <summary>The weights the task trains.</summary>
    internal IReadOnlyList<Tensor<T>> Parameters { get; }

    /// <summary>
    /// One epoch in random order: the spoiled rows of each batch and what the classifiers should say. For replaced cells that
    /// is one 0 or 1 per column; for masked cells the original category as a one-hot row per column, empty for other cells and
    /// divided by the number of masked cells.
    /// </summary>
    internal IEnumerable<IReadOnlyList<Tensor<T>>> Batches(Tensor<T> rows)
    {
        int count = rows.Shape[0], width = rows.Shape[1], columns = _cardinalities.Length;
        var table = rows.Contiguous().Cast<double>().ToArray();
        var order = Enumerable.Range(0, count).ToArray();
        Shuffle(order, count);
        var cells = Enumerable.Range(0, columns).ToArray();
        int targetWidth = Masked ? _cardinalities.Sum() : columns;
        for (int start = 0; start < count; start += _options.PretrainingBatchSize)
        {
            int size = Math.Min(_options.PretrainingBatchSize, count - start);
            var spoiled = new double[size * width];
            var targets = new double[size * targetWidth];
            var masked = new List<int>();
            for (int row = 0; row < size; row++)
            {
                Array.Copy(table, order[start + row] * width, spoiled, row * width, width);
                Shuffle(cells, _cellsPerRow);
                for (int i = 0; i < _cellsPerRow; i++)
                {
                    int cell = cells[i], categories = _cardinalities[cell];
                    int position = row * width + _encoder.CategoricalColumns[cell];
                    int original = Code(spoiled[position], order[start + row], cell);
                    if (Masked)
                    {
                        // A cell that was missing already has no original to name.
                        if (original < categories)
                            masked.Add(row * targetWidth + _firstCategories[cell] + original);
                        spoiled[position] = categories;
                    }
                    else
                    {
                        // One of the other categories, so a replaced cell always differs.
                        int other = _random.Next(original < categories ? categories - 1 : categories);
                        spoiled[position] = other >= original ? other + 1 : other;
                        targets[row * targetWidth + cell] = 1.0;
                    }
                }
            }
            foreach (int target in masked) targets[target] = 1.0 / masked.Count;
            yield return new[]
            {
                new Tensor<double>(spoiled, new[] { size, width }).Cast<T>(),
                new Tensor<double>(targets, new[] { size, targetWidth }).Cast<T>(),
            };
        }
    }

    // The forward pass checks the codes too, but only after this has used them as an index.
    private int Code(double code, int row, int cell)
    {
        int last = _cardinalities[cell] - (_options.AddMissingCategory ? 0 : 1);
        if (code >= 0 && code <= last && code == Math.Floor(code)) return (int)code;
        throw new ArgumentException(
            $"Row {row}, column {_encoder.CategoricalColumns[cell]} holds {code}, but this categorical column needs whole numbers from 0 to {last}.");
    }

    private void Shuffle(int[] values, int count)
    {
        for (int i = 0; i < count && i < values.Length - 1; i++)
        {
            int other = _random.Next(i, values.Length);
            (values[i], values[other]) = (values[other], values[i]);
        }
    }

    /// <summary>
    /// The mean binary cross-entropy over all cells for replaced cells, or the mean cross-entropy over the masked cells.
    /// </summary>
    internal Tensor<T> Loss(IReadOnlyList<Tensor<T>> data)
    {
        var vectors = _encoder.Contextualize(data[0]);
        var targets = data[1];
        int rows = vectors.Shape[0], columns = _classifiers.Length, width = vectors.Shape[2];
        int[] all = { 0, 1 };
        Tensor<T>? total = null;
        for (int i = 0, offset = 0; i < columns; i++)
        {
            var vector = _engine.Reshape(_engine.TensorSlice(vectors, new[] { 0, i, 0 }, new[] { rows, 1, width }), new[] { rows, width });
            var scores = _classifiers[i].Forward(vector);
            var target = _engine.TensorSlice(targets, new[] { 0, offset }, new[] { rows, scores.Shape[1] });
            offset += scores.Shape[1];
            // Binary: log(1 + e^s) - s * target. Several classes: -log softmax(s) at the target.
            var cellLoss = Masked
                ? _engine.TensorNegate(_engine.TensorMultiply(_engine.TensorLogSoftmax(scores, 1), target))
                : _engine.TensorSubtract(_engine.Softplus(scores), _engine.TensorMultiply(scores, target));
            var sum = _engine.ReduceSum(cellLoss, all, keepDims: false);
            total = total is null ? sum : _engine.TensorAdd(total, sum);
        }
        if (total is null) throw new InvalidOperationException("The table has no categorical columns.");
        // The targets of masked cells are divided by their number already.
        return Masked ? total : _engine.TensorDivideScalar(total, MathHelper.GetNumericOperations<T>().FromDouble((double)rows * columns));
    }
}
