using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Augmentation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The trees of NODE: layers of differentiable oblivious decision trees, each of which also sees what the layers before it
/// returned. Returns the average of all trees for each row.
/// </summary>
/// <remarks>
/// <para>
/// Popov, Morozov and Babenko 2019, "Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data", section 3. All
/// nodes of a level share one split, so a tree of depth d asks d questions and has 2^d leaves. A leaf holds several numbers;
/// the first ones are averaged into the output, and the following layers use all of them as extra features.
/// </para>
/// <para>
/// The split points and the sharpness of the splits should start from data. <see cref="InitializeFrom"/> does that. Until then
/// every split is at 0 with sharpness 1, which suits columns with mean 0 and deviation 1.
/// </para>
/// <para>
/// <b>For Beginners:</b> A decision tree asks questions such as "is the age over 40?". Here the answer can also be "partly",
/// so training can move the question a little at a time.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "4, 3",
    TestConstructorArgs = "3, 2, 4, 2, 3, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class ObliviousTreeBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _featureCount;
    private readonly int _outputCount;
    private readonly int _treeCount;
    private readonly int _depth;
    private readonly int _treeOutputDimension;
    private readonly int _layerCount;
    private readonly int _maxFeatures;
    private readonly double _inputDropoutRate;
    private readonly ObliviousTreeChoiceFunction _choiceFunction;
    private readonly double _thresholdInitBeta;
    private readonly double _thresholdInitCutoff;

    // One tensor per layer.
    private readonly Tensor<T>[] _featureScores;    // [trees * depth, inputs]
    private readonly Tensor<T>[] _thresholds;       // [1, trees * depth]
    private readonly Tensor<T>[] _logTemperatures;  // [1, trees * depth]
    private readonly Tensor<T>[] _leaves;           // [trees, 2^depth, tree outputs]

    // 1 once the thresholds and temperatures come from data.
    [Buffer]
    private readonly Tensor<T> _startedFromData;

    private readonly DropoutLayer<T>? _dropout;

    /// <summary>Creates the trees.</summary>
    /// <param name="featureCount">The number of features of a row.</param>
    /// <param name="outputCount">The number of outputs.</param>
    /// <param name="treeCount">The number of trees of each layer.</param>
    /// <param name="depth">The number of splits of a tree.</param>
    /// <param name="treeOutputDimension">The number of values of a leaf, at least <paramref name="outputCount"/>.</param>
    /// <param name="layerCount">The number of layers.</param>
    /// <param name="maxFeatures">
    /// The most features a layer sees: the row's own and the newest outputs of the layers before it. 0 is no limit.
    /// </param>
    /// <param name="inputDropoutRate">Dropout on the features of every layer.</param>
    /// <param name="choiceFunction">What picks a split's feature and side.</param>
    /// <param name="thresholdInitBeta">
    /// The split points start at percentiles of the data drawn from a beta distribution with this value for both parameters.
    /// </param>
    /// <param name="thresholdInitCutoff">
    /// The share of the rows that start on both sides of a split at once; above 1, all do, and by a margin.
    /// </param>
    public ObliviousTreeBlockLayer(
        [LayerState] int featureCount,
        [LayerState] int outputCount = 1,
        [LayerState] int treeCount = 2048,
        [LayerState] int depth = 6,
        [LayerState] int treeOutputDimension = 3,
        [LayerState] int layerCount = 1,
        [LayerState] int maxFeatures = 0,
        [LayerState] double inputDropoutRate = 0.0,
        [LayerState] ObliviousTreeChoiceFunction choiceFunction = ObliviousTreeChoiceFunction.Entmax15,
        [LayerState] double thresholdInitBeta = 1.0,
        [LayerState] double thresholdInitCutoff = 1.0)
        : base(new[] { featureCount }, new[] { outputCount })
    {
        if (featureCount <= 0) throw new ArgumentOutOfRangeException(nameof(featureCount));
        if (outputCount <= 0) throw new ArgumentOutOfRangeException(nameof(outputCount));
        if (treeCount <= 0) throw new ArgumentOutOfRangeException(nameof(treeCount));
        if (depth <= 0 || depth > 20) throw new ArgumentOutOfRangeException(nameof(depth), "The depth must be from 1 to 20.");
        if (layerCount <= 0) throw new ArgumentOutOfRangeException(nameof(layerCount));
        if (treeOutputDimension < outputCount)
            throw new ArgumentException($"A leaf with {treeOutputDimension} values can't hold {outputCount} outputs.", nameof(treeOutputDimension));
        if (maxFeatures != 0 && maxFeatures < featureCount)
            throw new ArgumentException($"The limit of {maxFeatures} features is below the {featureCount} features of a row.", nameof(maxFeatures));
        if (!(thresholdInitBeta > 0)) throw new ArgumentOutOfRangeException(nameof(thresholdInitBeta));
        if (!(thresholdInitCutoff > 0)) throw new ArgumentOutOfRangeException(nameof(thresholdInitCutoff));
        _featureCount = featureCount;
        _outputCount = outputCount;
        _treeCount = treeCount;
        _depth = depth;
        _treeOutputDimension = treeOutputDimension;
        _layerCount = layerCount;
        _maxFeatures = maxFeatures;
        _inputDropoutRate = inputDropoutRate;
        _choiceFunction = choiceFunction;
        _thresholdInitBeta = thresholdInitBeta;
        _thresholdInitCutoff = thresholdInitCutoff;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        int splits = checked(treeCount * depth);
        _featureScores = new Tensor<T>[layerCount];
        _thresholds = new Tensor<T>[layerCount];
        _logTemperatures = new Tensor<T>[layerCount];
        _leaves = new Tensor<T>[layerCount];
        for (int layer = 0; layer < layerCount; layer++)
        {
            // The authors' start: scores uniform from 0 to 1, leaves normal with deviation 1.
            _featureScores[layer] = new Tensor<T>(new[] { splits, InputCount(layer) });
            Engine.TensorUniformInPlace(_featureScores[layer], 0.0, 1.0, random.Next());
            _thresholds[layer] = new Tensor<T>(new[] { 1, splits });
            _logTemperatures[layer] = new Tensor<T>(new[] { 1, splits });
            _leaves[layer] = new Tensor<T>(new[] { treeCount, 1 << depth, treeOutputDimension });
            Engine.TensorNormalInPlace(_leaves[layer], 0.0, 1.0, random.Next());
            RegisterTrainableParameter(_featureScores[layer], PersistentTensorRole.Weights);
            RegisterTrainableParameter(_thresholds[layer], PersistentTensorRole.Biases);
            RegisterTrainableParameter(_logTemperatures[layer], PersistentTensorRole.Weights);
            RegisterTrainableParameter(_leaves[layer], PersistentTensorRole.Weights);
        }
        _startedFromData = new Tensor<T>(new[] { 1 });
        RegisterBuffer(_startedFromData, "startedFromData");
        if (inputDropoutRate > 0)
        {
            _dropout = new DropoutLayer<T>(inputDropoutRate);
            RegisterSubLayer(_dropout);
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Whether <see cref="InitializeFrom"/> has run, on this layer or on the one it was loaded or copied from.</summary>
    internal bool StartedFromData => NumOps.GreaterThan(_startedFromData[0], NumOps.Zero);

    private int InputCount(int layer)
    {
        long all = _featureCount + (long)layer * _treeCount * _treeOutputDimension;
        return checked((int)(_maxFeatures > 0 ? Math.Min(all, _maxFeatures) : all));
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputCount)),
            };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var outputs = new List<Tensor<T>>();
        Tensor<T>? total = null;
        for (int layer = 0; layer < _layerCount; layer++)
        {
            var features = LayerInput(rows, outputs, layer);
            if (_dropout is not null) features = _dropout.Forward(features);
            var trees = RunTrees(layer, SplitValues(layer, features));
            var sum = Engine.ReduceSum(Engine.TensorNarrow(trees, 2, 0, _outputCount), new[] { 0 }, keepDims: false);
            total = total is null ? sum : Engine.TensorAdd(total, sum);
            if (layer < _layerCount - 1) outputs.Add(AsFeatures(trees));
        }
        return Engine.TensorDivideScalar(total ?? throw new InvalidOperationException("The block has no layers."),
            NumOps.FromDouble((double)_treeCount * _layerCount));
    }

    /// <summary>The row's own features, then the newest outputs of the earlier layers that fit the limit.</summary>
    private Tensor<T> LayerInput(Tensor<T> rows, List<Tensor<T>> outputs, int layer)
    {
        int extra = InputCount(layer) - _featureCount;
        if (extra == 0) return rows;
        var earlier = outputs.Count == 1 ? outputs[0] : Engine.TensorConcatenate(outputs.ToArray(), axis: 1);
        if (earlier.Shape[1] > extra) earlier = Engine.TensorNarrow(earlier, 1, earlier.Shape[1] - extra, extra);
        return Engine.TensorConcatenate(new[] { rows, earlier }, axis: 1);
    }

    /// <summary>The value each split compares with its threshold, <c>[rows, trees * depth]</c>.</summary>
    private Tensor<T> SplitValues(int layer, Tensor<T> features)
        => Engine.TensorMatMul(features, Engine.TensorTranspose(FeatureChoice(layer)));

    private Tensor<T> FeatureChoice(int layer) => _choiceFunction switch
    {
        ObliviousTreeChoiceFunction.Entmax15 => Entmax15<T>.Forward(Engine, _featureScores[layer]),
        ObliviousTreeChoiceFunction.Sparsemax => Engine.Sparsemax(_featureScores[layer], 1),
        ObliviousTreeChoiceFunction.SoftmaxSigmoid => Engine.TensorSoftmax(_featureScores[layer], axis: 1),
        _ => throw new InvalidOperationException($"Unknown choice function {_choiceFunction}."),
    };

    /// <summary>The trees' outputs, <c>[trees, rows, tree outputs]</c>.</summary>
    private Tensor<T> RunTrees(int layer, Tensor<T> values)
    {
        int rows = values.Shape[0];
        var shape = new[] { rows, _treeCount * _depth };
        var distance = Engine.TensorMultiply(
            Engine.TensorSubtract(values, Engine.TensorBroadcastTo(_thresholds[layer], shape)),
            Engine.TensorBroadcastTo(Engine.TensorExp(Engine.TensorNegate(_logTemperatures[layer])), shape));
        var over = _choiceFunction switch
        {
            ObliviousTreeChoiceFunction.Entmax15 => Entmax15<T>.Entmoid(Engine, distance),
            ObliviousTreeChoiceFunction.Sparsemax => Engine.TensorClamp(
                Engine.TensorAddScalar(Engine.TensorMultiplyScalar(distance, NumOps.FromDouble(0.5)), NumOps.FromDouble(0.5)),
                NumOps.Zero, NumOps.One),
            _ => Engine.Sigmoid(distance),
        };
        // [trees, rows, depth], the share of each row over each threshold.
        over = Engine.TensorPermute(Engine.Reshape(over, new[] { rows, _treeCount, _depth }), new[] { 1, 0, 2 }).Contiguous();
        var under = Engine.ScalarMinusTensor(NumOps.One, over);

        // The share of each row in each leaf. Bit i of a leaf's number is 1 when the row is under the threshold of level i.
        Tensor<T>? shares = null;
        for (int level = 0; level < _depth; level++)
        {
            var upper = Engine.TensorNarrow(over, 2, level, 1);
            var lower = Engine.TensorNarrow(under, 2, level, 1);
            if (shares is not null)
            {
                var wide = new[] { _treeCount, rows, 1 << level };
                upper = Engine.TensorMultiply(shares, Engine.TensorBroadcastTo(upper, wide));
                lower = Engine.TensorMultiply(shares, Engine.TensorBroadcastTo(lower, wide));
            }
            shares = Engine.TensorConcatenate(new[] { upper, lower }, axis: 2);
        }
        return Engine.BatchMatMul(shares ?? throw new InvalidOperationException("The trees have no levels."), _leaves[layer]);
    }

    /// <summary>The trees' outputs side by side, <c>[rows, trees * tree outputs]</c>.</summary>
    private Tensor<T> AsFeatures(Tensor<T> trees)
        => Engine.Reshape(Engine.TensorPermute(trees, new[] { 1, 0, 2 }).Contiguous(),
            new[] { trees.Shape[1], _treeCount * _treeOutputDimension });

    /// <summary>
    /// Sets the thresholds to random percentiles of what the splits see on these rows, and the temperatures so that the rows
    /// start in the sloped part of the split function.
    /// </summary>
    /// <param name="rows">The rows, <c>[rows, features]</c>. The authors advise at least 1000.</param>
    /// <param name="random">Picks the percentiles.</param>
    internal void InitializeFrom(Tensor<T> rows, Random random)
    {
        var beta = new AugmentationContext<T>(random);
        InitializeFrom(rows, Enumerable.Range(0, _layerCount).Select(_ => Enumerable.Range(0, _treeCount * _depth)
            .Select(_ => _thresholdInitBeta == 1.0 ? random.NextDouble() : beta.SampleBeta(_thresholdInitBeta, _thresholdInitBeta))
            .ToArray()).ToArray());
    }

    /// <summary>The same with given percentiles, from 0 to 1, for each layer's splits.</summary>
    internal void InitializeFrom(Tensor<T> rows, IReadOnlyList<double[]> percentiles)
    {
        using var noGrad = new NoGradScope<T>();
        var outputs = new List<Tensor<T>>();
        int count = rows.Shape[0], splits = _treeCount * _depth;
        for (int layer = 0; layer < _layerCount; layer++)
        {
            var values = SplitValues(layer, LayerInput(rows, outputs, layer));
            var bySplit = Engine.TensorTranspose(values).Contiguous().Cast<double>().ToArray();
            var thresholds = new double[splits];
            var logTemperatures = new double[splits];
            for (int split = 0; split < splits; split++)
            {
                var seen = new double[count];
                Array.Copy(bySplit, split * count, seen, 0, count);
                double threshold = Percentile(seen, percentiles[layer][split]);
                double temperature = Percentile(seen.Select(value => Math.Abs(value - threshold)).ToArray(), Math.Min(1.0, _thresholdInitCutoff))
                    / Math.Max(1.0, _thresholdInitCutoff);
                thresholds[split] = threshold;
                logTemperatures[split] = Math.Log(temperature + 1e-6);
            }
            var shape = new[] { 1, splits };
            Engine.TensorCopy(new Tensor<double>(thresholds, shape).Cast<T>(), _thresholds[layer]);
            Engine.TensorCopy(new Tensor<double>(logTemperatures, shape).Cast<T>(), _logTemperatures[layer]);
            if (layer < _layerCount - 1) outputs.Add(AsFeatures(RunTrees(layer, values)));
        }
        Engine.TensorFill(_startedFromData, NumOps.One);
    }

    /// <summary>The percentile with linear interpolation, as numpy computes it. Sorts the values.</summary>
    private static double Percentile(double[] values, double share)
    {
        Array.Sort(values);
        double position = share * (values.Length - 1);
        int below = Math.Min((int)position, values.Length - 1);
        double upper = values[Math.Min(below + 1, values.Length - 1)];
        return values[below] + (upper - values[below]) * (position - below);
    }

    /// <summary>
    /// How much the splits look at each of the row's features, summed over all splits. What the later layers take from the
    /// earlier ones is left out.
    /// </summary>
    internal Vector<T> FeatureUse()
    {
        using var noGrad = new NoGradScope<T>();
        return Enumerable.Range(0, _layerCount)
            .Select(layer => Engine.ReduceSum(Engine.TensorNarrow(FeatureChoice(layer), 1, 0, _featureCount), new[] { 0 }, keepDims: false))
            .Aggregate(Engine.TensorAdd).ToVector();
    }

    /// <inheritdoc/>
    public override void ResetState() => _dropout?.ResetState();
}
