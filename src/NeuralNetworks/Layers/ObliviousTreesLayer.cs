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

    // One row per split, the splits of a tree side by side: [trees * depth, features].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _choiceLogits;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T> _thresholds;       // [trees * depth]

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _logTemperatures;  // [trees * depth]

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T> _answers;          // [trees * 2^depth, outputs]

    /// <summary>Creates the trees.</summary>
    /// <param name="numFeatures">The number of columns.</param>
    /// <param name="numTrees">The number of trees.</param>
    /// <param name="treeDepth">The number of splits in every tree.</param>
    /// <param name="outputCount">The number of values each tree answers with.</param>
    public ObliviousTreesLayer(
        [LayerState] int numFeatures,
        [LayerState] int numTrees,
        [LayerState] int treeDepth,
        [LayerState] int outputCount)
        : base(new[] { numFeatures }, new[] { outputCount })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (numTrees <= 0) throw new ArgumentOutOfRangeException(nameof(numTrees));
        if (treeDepth <= 0 || treeDepth > 30) throw new ArgumentOutOfRangeException(nameof(treeDepth), treeDepth, "Must be from 1 to 30.");
        if (outputCount <= 0) throw new ArgumentOutOfRangeException(nameof(outputCount));
        _numFeatures = numFeatures;
        _numTrees = numTrees;
        _treeDepth = treeDepth;
        _outputCount = outputCount;

        int splits = checked(numTrees * treeDepth);
        _choiceLogits = new Tensor<T>(new[] { splits, numFeatures });
        _thresholds = new Tensor<T>(new[] { splits });
        _logTemperatures = new Tensor<T>(new[] { splits });
        _answers = new Tensor<T>(new[] { checked(numTrees * (1 << treeDepth)), outputCount });

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        Engine.TensorUniformInPlace(_choiceLogits, 0.0, 1.0, random.Next());
        Engine.TensorNormalInPlace(_answers, 0.0, 1.0, random.Next());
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
            // Rows that are all equal here say nothing about the scale; the temperature stays 1.
            logTemperatures[split] = distance > 0 ? Math.Log(distance + 1e-6) : 0.0;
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
        return Engine.ReduceMean(Entmax15<T>.Forward(Engine, _choiceLogits), new[] { 0 }, keepDims: false);
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2 ? null : new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputCount)),
        };

    // The mix of columns each split looks at: [rows, trees * depth].
    private Tensor<T> ChosenValues(Tensor<T> table)
        => Engine.TensorMatMul(table, Engine.TensorTranspose(Entmax15<T>.Forward(Engine, _choiceLogits)));

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Shape[input.Rank - 1] != _numFeatures)
            throw new ArgumentException($"Expected {_numFeatures} columns, got {input.Shape[input.Rank - 1]}.", nameof(input));
        int rows = input.Length / _numFeatures, splits = _numTrees * _treeDepth;
        var table = Engine.Reshape(input, new[] { rows, _numFeatures });
        var distances = Engine.TensorSubtract(ChosenValues(table), Engine.Reshape(_thresholds, new[] { 1, splits }));
        var sharpness = Engine.Reshape(Engine.TensorExp(Engine.TensorNegate(_logTemperatures)), new[] { 1, splits });
        var toRight = Entmax15<T>.Entmoid(Engine, Engine.TensorMultiply(distances, sharpness));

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
        return Engine.TensorMultiplyScalar(Engine.TensorMatMul(leaves, _answers), NumOps.FromDouble(1.0 / _numTrees));
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
