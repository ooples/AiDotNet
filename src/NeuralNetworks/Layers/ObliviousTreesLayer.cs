using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The trees of NODE as its authors build them: every split has a learned threshold and a learned temperature, and the
/// layer's answer is the average of the trees' answers.
/// </summary>
/// <remarks>
/// <para>
/// Popov et al. 2019, "Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data", layer <c>ODST</c> of the
/// authors' code. All trees are computed together. Files of earlier releases hold a <see cref="NodeEnsembleLayer{T}"/>
/// followed by a dense layer instead and keep loading into those.
/// </para>
/// <para>
/// The thresholds and temperatures start from data (<see cref="StartFromRows(Tensor{T})"/>). Until then every threshold and
/// every log temperature is zero. That state is read from the values themselves, so weights that were copied, loaded or set
/// are never replaced, and a network saved before its first training step still starts from data later.
/// </para>
/// <para>
/// A tree can hold more values than the layer answers with (the authors' <c>tree_dim</c>). The authors average only the first
/// ones; the others are inputs of the next layer of trees when several are stacked. This layer is the only one, so its extra
/// values don't change the answer and get no gradient, as in the authors' network with one layer.
/// </para>
/// <para>
/// <b>For Beginners:</b> Each tree asks a few questions such as "is this mix of columns above a threshold?". The threshold
/// says where the line is, the temperature how sharp it is. Both are learned.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ObliviousTreesLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>The number of rows the thresholds and temperatures start from.</summary>
    internal const int StartRows = 32;

    private readonly int _numFeatures;
    private readonly int _numTrees;
    private readonly int _treeDepth;
    private readonly int _outputCount;
    private readonly int _treeOutputCount;
    private readonly double _entmaxAlpha;
    private readonly double _startTemperature;
    private readonly double _answerScale;

    // One row per split, the splits of a tree side by side: [trees * depth, features].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _choiceLogits;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T> _thresholds;       // [trees * depth]

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _logTemperatures;  // [trees * depth]

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _answers;          // [trees * 2^depth, values per tree]

    /// <summary>Creates the trees.</summary>
    /// <param name="numFeatures">The number of columns.</param>
    /// <param name="numTrees">The number of trees.</param>
    /// <param name="treeDepth">The number of splits in every tree.</param>
    /// <param name="outputCount">The number of values the layer answers with.</param>
    /// <param name="treeOutputCount">The number of values each tree holds, at least <paramref name="outputCount"/>.</param>
    /// <param name="entmaxAlpha">The choice and split functions: 1 softmax and sigmoid, 1.5 entmax, 2 sparsemax.</param>
    /// <param name="startTemperature">Multiplies the temperatures the data gives at the start; 1 as the authors.</param>
    /// <param name="answerScale">The standard deviation of the answers at the start; 1 as the authors.</param>
    public ObliviousTreesLayer(
        [LayerState] int numFeatures,
        [LayerState] int numTrees,
        [LayerState] int treeDepth,
        [LayerState] int outputCount,
        [LayerState] int treeOutputCount,
        [LayerState] double entmaxAlpha = 1.5,
        [LayerState] double startTemperature = 1.0,
        [LayerState] double answerScale = 1.0)
        : base(new[] { numFeatures }, new[] { outputCount })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (numTrees <= 0) throw new ArgumentOutOfRangeException(nameof(numTrees));
        if (treeDepth <= 0 || treeDepth > 30) throw new ArgumentOutOfRangeException(nameof(treeDepth), treeDepth, "Must be from 1 to 30.");
        if (outputCount <= 0) throw new ArgumentOutOfRangeException(nameof(outputCount));
        if (treeOutputCount < outputCount)
            throw new ArgumentOutOfRangeException(nameof(treeOutputCount), treeOutputCount, "Every tree needs a value for each output.");
        if (entmaxAlpha != 1.0 && entmaxAlpha != 1.5 && entmaxAlpha != 2.0)
            throw new ArgumentOutOfRangeException(nameof(entmaxAlpha), entmaxAlpha, "Must be 1, 1.5 or 2.");
        if (!(startTemperature > 0) || double.IsInfinity(startTemperature))
            throw new ArgumentOutOfRangeException(nameof(startTemperature), startTemperature, "Must be a positive number.");
        if (!(answerScale >= 0) || double.IsInfinity(answerScale))
            throw new ArgumentOutOfRangeException(nameof(answerScale), answerScale, "Must be 0 or a positive number.");
        _numFeatures = numFeatures;
        _numTrees = numTrees;
        _treeDepth = treeDepth;
        _outputCount = outputCount;
        _treeOutputCount = treeOutputCount;
        _entmaxAlpha = entmaxAlpha;
        _startTemperature = startTemperature;
        _answerScale = answerScale;

        int splits = checked(numTrees * treeDepth);
        _choiceLogits = new Tensor<T>(new[] { splits, numFeatures });
        _thresholds = new Tensor<T>(new[] { splits });
        _logTemperatures = new Tensor<T>(new[] { splits });
        _answers = new Tensor<T>(new[] { checked(numTrees * (1 << treeDepth)), treeOutputCount });

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        Engine.TensorUniformInPlace(_choiceLogits, 0.0, 1.0, random.Next());
        Engine.TensorNormalInPlace(_answers, 0.0, answerScale, random.Next());
        RegisterTrainableParameter(_choiceLogits, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_thresholds, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_logTemperatures, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_answers, PersistentTensorRole.Weights);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Whether the thresholds and temperatures already have values, from data, from training or from a file.</summary>
    internal bool HasStarted
        => _thresholds.ToArray().Concat(_logTemperatures.ToArray()).Any(value => NumOps.ToDouble(value) != 0.0);

    /// <summary>
    /// Starts every threshold at a random quantile of the first <see cref="StartRows"/> rows and every temperature at the
    /// largest distance of those rows to the threshold, so that all of them lie where the split is learnable.
    /// </summary>
    /// <param name="rows">Training rows, [rows, columns] or one row.</param>
    internal void StartFromRows(Tensor<T> rows)
    {
        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        StartFromRows(rows, Enumerable.Range(0, _numTrees * _treeDepth).Select(_ => random.NextDouble()).ToArray());
    }

    /// <summary>As <see cref="StartFromRows(Tensor{T})"/>, with the quantile (0 to 1) of every split given.</summary>
    internal void StartFromRows(Tensor<T> rows, double[] quantiles)
    {
        int count = Math.Min(rows.Length / _numFeatures, StartRows);
        if (count == 0) return;
        double[] values;
        using (new NoGradScope<T>())
        {
            var table = Engine.TensorNarrow(Engine.Reshape(rows, new[] { rows.Length / _numFeatures, _numFeatures }), 0, 0, count);
            values = ChosenValues(table).Cast<double>().ToArray();
        }

        int splits = _numTrees * _treeDepth;
        var thresholds = new double[splits];
        var logTemperatures = new double[splits];
        for (int split = 0; split < splits; split++)
        {
            var sorted = Enumerable.Range(0, count).Select(row => values[row * splits + split]).OrderBy(value => value).ToArray();
            double position = quantiles[split] * (count - 1);
            int below = (int)position;
            thresholds[split] = sorted[below] + (position - below) * (sorted[Math.Min(below + 1, count - 1)] - sorted[below]);
            double distance = Math.Max(sorted[count - 1] - thresholds[split], thresholds[split] - sorted[0]);
            // Rows that are all equal here say nothing about the scale of the data.
            logTemperatures[split] = Math.Log(distance > 0 ? distance * _startTemperature + 1e-6 : _startTemperature);
        }

        ConversionsHelper.FromDoubles<T>(thresholds, _thresholds.AsWritableSpan());
        ConversionsHelper.FromDoubles<T>(logTemperatures, _logTemperatures.AsWritableSpan());
        Engine.InvalidatePersistentTensor(_thresholds);
        Engine.InvalidatePersistentTensor(_logTemperatures);
    }

    /// <summary>The average weight of every column over all splits; the weights add up to 1.</summary>
    internal Tensor<T> ColumnWeights()
    {
        using var noGrad = new NoGradScope<T>();
        return Engine.ReduceMean(ChoiceWeights(), new[] { 0 }, keepDims: false);
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2 ? null : new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputCount)),
        };

    // The columns each split looks at: every row adds up to 1.
    private Tensor<T> ChoiceWeights()
        => _entmaxAlpha == 1.0 ? Engine.Softmax(_choiceLogits, -1)
            : _entmaxAlpha == 2.0 ? Engine.Sparsemax(_choiceLogits, -1)
            : Entmax15<T>.Forward(Engine, _choiceLogits);

    // The same function for the two sides of a split, value by value: the share that goes right.
    private Tensor<T> ShareToRight(Tensor<T> logits)
    {
        if (_entmaxAlpha == 1.0) return Engine.Sigmoid(logits);
        if (_entmaxAlpha == 1.5) return Entmax15<T>.Entmoid(Engine, logits);
        var half = NumOps.FromDouble(0.5);
        return Engine.TensorClamp(Engine.TensorAddScalar(Engine.TensorMultiplyScalar(logits, half), half), NumOps.Zero, NumOps.One);
    }

    // The mix of columns each split looks at: [rows, trees * depth].
    private Tensor<T> ChosenValues(Tensor<T> table)
        => Engine.TensorMatMul(table, Engine.TensorTranspose(ChoiceWeights()));

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Shape[input.Rank - 1] != _numFeatures)
            throw new ArgumentException($"Expected {_numFeatures} columns, got {input.Shape[input.Rank - 1]}.", nameof(input));
        int rows = input.Length / _numFeatures, splits = _numTrees * _treeDepth;
        var table = Engine.Reshape(input, new[] { rows, _numFeatures });
        var distances = Engine.TensorSubtract(ChosenValues(table), Engine.Reshape(_thresholds, new[] { 1, splits }));
        var sharpness = Engine.Reshape(Engine.TensorExp(Engine.TensorNegate(_logTemperatures)), new[] { 1, splits });
        var toRight = ShareToRight(Engine.TensorMultiply(distances, sharpness));

        // One row per table row and tree. Every path splits in two that stay side by side: left, then right.
        int trees = rows * _numTrees;
        var decisions = Engine.Reshape(toRight, new[] { trees, _treeDepth });
        var paths = Tensor<T>.CreateDefault([trees, 1], NumOps.One);
        for (int level = 0; level < _treeDepth; level++)
        {
            int width = 1 << level;
            var right = Engine.TensorNarrow(decisions, dim: 1, start: level, length: 1);
            var left = Engine.TensorNegate(Engine.TensorSubtractScalar(right, NumOps.One));
            var leftPaths = Engine.Reshape(Engine.TensorMultiply(paths, left), new[] { trees, width, 1 });
            var rightPaths = Engine.Reshape(Engine.TensorMultiply(paths, right), new[] { trees, width, 1 });
            paths = Engine.Reshape(Engine.TensorConcatenate([leftPaths, rightPaths], axis: 2), new[] { trees, 2 * width });
        }

        // The product adds up the answers of all trees.
        var leaves = Engine.Reshape(paths, new[] { rows, _numTrees * (1 << _treeDepth) });
        var answers = _treeOutputCount == _outputCount ? _answers : Engine.TensorNarrow(_answers, dim: 1, start: 0, length: _outputCount);
        return Engine.TensorMultiplyScalar(Engine.TensorMatMul(leaves, answers), NumOps.FromDouble(1.0 / _numTrees));
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
