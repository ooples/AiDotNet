using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Factories;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// TabR without its output layer: encodes each row, looks up the most similar known rows, adds what they and their targets say, and
/// refines the result.
/// </summary>
/// <remarks>
/// <para>
/// Gorishniy et al. 2024, "TabR: Tabular Deep Learning Meets Nearest Neighbors". The network that owns the layer gives it the known
/// rows. Without any, nothing is added and the layer is a plain feed-forward network.
/// </para>
/// <para><b>For Beginners:</b> to judge a new case, the layer first finds the past cases that resemble it most and reads how they
/// turned out. Training teaches it what "resemble" should mean.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "4, 3",
    TestConstructorArgs = "3, null, null, null, 1, false, 8")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabREncoderLayer<T> : LayerBase<T>, IShapeContract
{
    // The largest table of distances computed at once.
    private const int DistancesAtOnce = 1 << 24;

    private readonly int _columnCount;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly int[]? _binaryColumns;
    private readonly int _targetCount;
    private readonly bool _classTargets;
    private readonly int _embeddingDimension;
    private readonly double _blockWidthMultiplier;
    private readonly int _encoderBlockCount;
    private readonly int _predictorBlockCount;
    private readonly bool _normalizeKeys;
    private readonly TabRNormalization _normalization;
    private readonly ActivationFunction _activation;
    private readonly double _dropoutRate;
    private readonly double _blockOutputDropoutRate;
    private readonly double _contextDropoutRate;
    private readonly int _neighborCount;
    private readonly TabRNumericEmbedding _numericEmbedding;
    private readonly int _frequencyCount;
    private readonly double _frequencyInitScale;
    private readonly int _numericEmbeddingDimension;
    private readonly bool _shareNumericEmbedding;
    private readonly BiasMode _valueOutputBiasMode;
    private readonly bool _includeNeighborTargets;
    private readonly double _retrievalTemperature;
    private readonly bool _normalizeEmbeddings;
    private readonly bool _memoryEfficient;
    private readonly int _candidateBatchSize;

    private readonly TabularColumnLayout<T> _layout;
    private readonly int[] _numberColumns;

    [TrainableParameter]
    private readonly Tensor<T>? _targetVectors;  // [targets, width]
    [TrainableParameter]
    private readonly Tensor<T>? _targetBias;     // [width], for numeric targets

    private readonly PeriodicEmbeddingLayer<T>? _numberEmbedding;
    private readonly DenseLayer<T> _input;
    private readonly LayerBase<T>[][] _encoderBlocks;
    private readonly LayerBase<T>? _keyNorm;
    private readonly DenseLayer<T> _key;
    private readonly LayerBase<T>[] _value;
    private readonly DropoutLayer<T>? _contextDropout;
    private readonly LayerBase<T>[][] _predictorBlocks;
    private readonly LayerBase<T>[] _output;

    // The known rows of the next forward pass, set by the network.
    [Scratch]
    private TabRLookup<T>? _lookup;

    // What the last training step encoded of the known rows, block by block.
    [Scratch]
    private readonly List<(int Rows, bool WithGradients)> _trainingBlocks = new();
    private readonly DerivedTensorCache<T> _keyCache = new();

    /// <summary>Creates the layer.</summary>
    /// <param name="columnCount">How many columns the table has.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">How many categories each of them has.</param>
    /// <param name="binaryColumns">The indexes of number columns that get no numeric embedding.</param>
    /// <param name="targetCount">How many values describe the target of a known row.</param>
    /// <param name="classTargets">Whether these values are shares of classes rather than numbers.</param>
    /// <param name="embeddingDimension">The width of the network.</param>
    /// <param name="blockWidthMultiplier">The width inside the blocks relative to <paramref name="embeddingDimension"/>.</param>
    /// <param name="encoderBlockCount">How many blocks run before the lookup.</param>
    /// <param name="predictorBlockCount">How many blocks run after it.</param>
    /// <param name="normalizeKeys">Whether rows are normalized before their keys are computed.</param>
    /// <param name="normalization">The kind of normalization.</param>
    /// <param name="activation">The activation function.</param>
    /// <param name="dropoutRate">Dropout inside the blocks.</param>
    /// <param name="blockOutputDropoutRate">Dropout at the end of the blocks.</param>
    /// <param name="contextDropoutRate">Dropout of whole neighbours.</param>
    /// <param name="neighborCount">How many neighbours each row looks up.</param>
    /// <param name="numericEmbedding">What turns numbers into vectors.</param>
    /// <param name="frequencyCount">How many frequencies each number gets.</param>
    /// <param name="frequencyInitScale">The spread of the frequencies at the start.</param>
    /// <param name="numericEmbeddingDimension">The length of each number's vector.</param>
    /// <param name="shareNumericEmbedding">Whether all numbers share the embedding's linear layer.</param>
    /// <param name="valueOutputBiasMode">Whether the last linear layer of the value has a bias.</param>
    /// <param name="includeNeighborTargets">Whether the neighbours' targets are used.</param>
    /// <param name="retrievalTemperature">What the distances are divided by.</param>
    /// <param name="normalizeEmbeddings">Whether encoded rows are scaled to length 1.</param>
    /// <param name="memoryEfficient">Whether training first encodes the known rows without gradients, then only the neighbours with.</param>
    /// <param name="candidateBatchSize">How many known rows are encoded at once; 0 is all of them.</param>
    public TabREncoderLayer(
        [LayerState] int columnCount,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] int[]? binaryColumns = null,
        [LayerState] int targetCount = 1,
        [LayerState] bool classTargets = false,
        [LayerState] int embeddingDimension = 265,
        [LayerState] double blockWidthMultiplier = 2.0,
        [LayerState] int encoderBlockCount = 0,
        [LayerState] int predictorBlockCount = 1,
        [LayerState] bool normalizeKeys = false,
        [LayerState] TabRNormalization normalization = TabRNormalization.LayerNorm,
        [LayerState] ActivationFunction activation = ActivationFunction.ReLU,
        [LayerState] double dropoutRate = 0.0,
        [LayerState] double blockOutputDropoutRate = 0.0,
        [LayerState] double contextDropoutRate = 0.0,
        [LayerState] int neighborCount = 96,
        [LayerState] TabRNumericEmbedding numericEmbedding = TabRNumericEmbedding.None,
        [LayerState] int frequencyCount = 48,
        [LayerState] double frequencyInitScale = 0.01,
        [LayerState] int numericEmbeddingDimension = 24,
        [LayerState] bool shareNumericEmbedding = true,
        [LayerState] BiasMode valueOutputBiasMode = BiasMode.Never,
        [LayerState] bool includeNeighborTargets = true,
        [LayerState] double retrievalTemperature = 1.0,
        [LayerState] bool normalizeEmbeddings = false,
        [LayerState] bool memoryEfficient = false,
        [LayerState] int candidateBatchSize = 0)
        : base(new[] { columnCount }, new[] { embeddingDimension })
    {
        if (targetCount <= 0) throw new ArgumentOutOfRangeException(nameof(targetCount));
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        int hidden = (int)(embeddingDimension * blockWidthMultiplier);
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(blockWidthMultiplier), "The blocks need at least one hidden value.");
        if (encoderBlockCount < 0) throw new ArgumentOutOfRangeException(nameof(encoderBlockCount));
        if (predictorBlockCount < 0) throw new ArgumentOutOfRangeException(nameof(predictorBlockCount));
        if (neighborCount <= 0) throw new ArgumentOutOfRangeException(nameof(neighborCount));
        if (!(retrievalTemperature > 0)) throw new ArgumentOutOfRangeException(nameof(retrievalTemperature));
        if (candidateBatchSize < 0) throw new ArgumentOutOfRangeException(nameof(candidateBatchSize));
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities);
        foreach (int column in binaryColumns ?? Array.Empty<int>())
            if (!_layout.NumericalColumns.Contains(column))
                throw new ArgumentException($"Binary column {column} is not one of the table's number columns.", nameof(binaryColumns));
        _columnCount = columnCount;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();
        _binaryColumns = binaryColumns?.Distinct().ToArray();
        _targetCount = targetCount;
        _classTargets = classTargets;
        _embeddingDimension = embeddingDimension;
        _blockWidthMultiplier = blockWidthMultiplier;
        _encoderBlockCount = encoderBlockCount;
        _predictorBlockCount = predictorBlockCount;
        _normalizeKeys = normalizeKeys;
        _normalization = normalization;
        _activation = activation;
        _dropoutRate = dropoutRate;
        _blockOutputDropoutRate = blockOutputDropoutRate;
        _contextDropoutRate = contextDropoutRate;
        _neighborCount = neighborCount;
        _numericEmbedding = numericEmbedding;
        _frequencyCount = frequencyCount;
        _frequencyInitScale = frequencyInitScale;
        _numericEmbeddingDimension = numericEmbeddingDimension;
        _shareNumericEmbedding = shareNumericEmbedding;
        _valueOutputBiasMode = valueOutputBiasMode;
        _includeNeighborTargets = includeNeighborTargets;
        _retrievalTemperature = retrievalTemperature;
        _normalizeEmbeddings = normalizeEmbeddings;
        _memoryEfficient = memoryEfficient;
        _candidateBatchSize = candidateBatchSize;
        _numberColumns = _layout.NumericalColumns.Except(_binaryColumns ?? Array.Empty<int>()).ToArray();

        if (includeNeighborTargets)
        {
            var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
            // The authors' start: classes uniform from -1 to 1, the linear layer of a number within 1 / sqrt(2).
            double bound = classTargets ? 1.0 : 1.0 / Math.Sqrt(2.0);
            _targetVectors = new Tensor<T>(new[] { targetCount, embeddingDimension });
            Engine.TensorUniformInPlace(_targetVectors, -bound, bound, random.Next());
            RegisterTrainableParameter(_targetVectors, PersistentTensorRole.Weights);
            if (!classTargets)
            {
                _targetBias = new Tensor<T>(new[] { embeddingDimension });
                Engine.TensorUniformInPlace(_targetBias, -bound, bound, random.Next());
                RegisterTrainableParameter(_targetBias, PersistentTensorRole.Biases);
            }
        }

        int features = _layout.NumericalColumns.Length + _layout.CategoryCount;
        if (numericEmbedding == TabRNumericEmbedding.PeriodicLinearReLU && _numberColumns.Length > 0)
        {
            _numberEmbedding = new PeriodicEmbeddingLayer<T>(
                _numberColumns.Length, frequencyCount, numericEmbeddingDimension, frequencyInitScale, shareNumericEmbedding);
            features += _numberColumns.Length * (numericEmbeddingDimension - 1);
            RegisterSubLayer(_numberEmbedding);
        }
        _input = Linear(features, embeddingDimension);
        RegisterSubLayer(_input);
        _encoderBlocks = Enumerable.Range(0, encoderBlockCount).Select(i => Block(normalizeInput: i > 0)).ToArray();
        _keyNorm = normalizeKeys ? Norm() : null;
        if (_keyNorm is not null) RegisterSubLayer(_keyNorm);
        _key = Linear(embeddingDimension, embeddingDimension);
        RegisterSubLayer(_key);
        _value = Registered(Linear(embeddingDimension, hidden), Activation(), Dropout(dropoutRate),
            Linear(hidden, embeddingDimension, valueOutputBiasMode));
        _contextDropout = Dropout(contextDropoutRate);
        if (_contextDropout is not null) RegisterSubLayer(_contextDropout);
        _predictorBlocks = Enumerable.Range(0, predictorBlockCount).Select(_ => Block(normalizeInput: true)).ToArray();
        _output = Registered(Norm(), Activation());

        LayerBase<T>[] Block(bool normalizeInput) => Registered(normalizeInput ? Norm() : null, Linear(embeddingDimension, hidden),
            Activation(), Dropout(dropoutRate), Linear(hidden, embeddingDimension), Dropout(blockOutputDropoutRate));

        LayerBase<T>[] Registered(params LayerBase<T>?[] layers)
        {
            var present = layers.OfType<LayerBase<T>>().ToArray();
            foreach (var layer in present) RegisterSubLayer(layer);
            return present;
        }

        LayerBase<T>? Norm() => normalization switch
        {
            TabRNormalization.LayerNorm => new LayerNormalizationLayer<T>(embeddingDimension, 1e-5),
            TabRNormalization.BatchNorm => new BatchNormalizationLayer<T>(embeddingDimension, 1e-5, 0.9),
            TabRNormalization.Identity => null,
            _ => throw new ArgumentOutOfRangeException(nameof(normalization)),
        };

        LayerBase<T> Activation() => new ActivationLayer<T>(ActivationFunctionFactory<T>.CreateActivationFunction(activation));

        static DropoutLayer<T>? Dropout(double rate) => rate > 0 ? new DropoutLayer<T>(rate) : null;

        static DenseLayer<T> Linear(int inputs, int outputs, BiasMode bias = BiasMode.Always)
        {
            var layer = new DenseLayer<T>(outputs, (IActivationFunction<T>?)null, new TorchDefaultInitializationStrategy<T>(), bias);
            layer.ResolveFromShape(new[] { inputs });
            return layer;
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_embeddingDimension)),
            };

    /// <summary>Sets the known rows the next forward passes look at, or null for none.</summary>
    internal void Use(TabRLookup<T>? lookup) => _lookup = lookup;

    /// <summary>
    /// Gets the blocks of known rows that the last training step encoded, in order. The settings that save memory change these
    /// and not the result.
    /// </summary>
    internal IReadOnlyList<(int Rows, bool WithGradients)> TrainingBlocks => _trainingBlocks;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var lookup = _lookup;
        if (lookup is { IsTraining: true }) _trainingBlocks.Clear();
        // The known rows come first, as in the authors' code: it decides the order in which batch norm sees them.
        var known = lookup is { Known: { } table } ? KnownKeys(lookup, table) : null;
        var x = Encode(rows);
        if (lookup is not null && Neighbors(lookup, rows, Keys(x), known) is { } found)
        {
            int count = found.Weights.Shape[0], neighbors = found.Weights.Shape[1];
            var weights = _contextDropout is null ? found.Weights : _contextDropout.Forward(found.Weights);
            var values = Run(_value, Engine.Reshape(found.Differences, new[] { count * neighbors, _embeddingDimension }));
            if (_targetVectors is not null)
            {
                values = Engine.TensorAdd(values, Engine.TensorMatMul(found.Targets, _targetVectors));
                if (_targetBias is not null)
                    values = Engine.TensorAdd(values, Engine.TensorBroadcastTo(Engine.Reshape(_targetBias, new[] { 1, _embeddingDimension }), values._shape));
            }
            var context = Engine.BatchMatMul(Engine.Reshape(weights, new[] { count, 1, neighbors }),
                Engine.Reshape(values, new[] { count, neighbors, _embeddingDimension }));
            x = Engine.TensorAdd(x, Engine.Reshape(context, new[] { count, _embeddingDimension }));
        }
        foreach (var block in _predictorBlocks) x = Engine.TensorAdd(x, Run(block, x));
        return Run(_output, x);
    }

    private static Tensor<T> Run(LayerBase<T>[] layers, Tensor<T> x)
    {
        foreach (var layer in layers) x = layer.Forward(x);
        return x;
    }

    private Tensor<T> Encode(Tensor<T> rows)
    {
        var parts = new List<Tensor<T>>();
        if (_numberColumns.Length > 0)
        {
            var numbers = _layout.Select(Engine, rows, _numberColumns);
            parts.Add(_numberEmbedding is null ? numbers : _numberEmbedding.Forward(numbers));
        }
        if (_binaryColumns is { Length: > 0 }) parts.Add(_layout.Select(Engine, rows, _binaryColumns));
        if (_layout.CategoryIndices(Engine, rows) is { } codes)
        {
            using var noGrad = new NoGradScope<T>();
            int categories = _layout.CategoryCount;
            var marks = Engine.TensorOneHot<T>(Engine.Reshape(codes, new[] { codes.Length }).Cast<int>(), categories);
            parts.Add(Engine.ReduceSum(Engine.Reshape(marks, new[] { rows.Shape[0], codes.Shape[1], categories }), new[] { 1 }, keepDims: false));
        }
        var x = _input.Forward(parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), axis: 1));
        foreach (var block in _encoderBlocks) x = Engine.TensorAdd(x, Run(block, x));
        if (!_normalizeEmbeddings) return x;
        var length = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceSum(Engine.TensorMultiply(x, x), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-12)));
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(length, x._shape));
    }

    private Tensor<T> Keys(Tensor<T> encoded) => _key.Forward(_keyNorm is null ? encoded : _keyNorm.Forward(encoded));

    private Tensor<T> TrainingKeys(Tensor<T> rows, bool withGradients)
    {
        _trainingBlocks.Add((rows.Shape[0], withGradients));
        return Keys(Encode(rows));
    }

    private Tensor<T> KeysInParts(Tensor<T> rows, bool training = false)
    {
        int count = rows.Shape[0];
        Tensor<T> KeysOf(Tensor<T> part) => training ? TrainingKeys(part, withGradients: !_memoryEfficient) : Keys(Encode(part));
        if (_candidateBatchSize == 0 || count <= _candidateBatchSize) return KeysOf(rows);
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < count; start += _candidateBatchSize)
            parts.Add(KeysOf(Engine.TensorNarrow(rows, 0, start, Math.Min(_candidateBatchSize, count - start))));
        return Engine.TensorConcatenate(parts.ToArray(), axis: 0);
    }

    private Tensor<T> KnownKeys(TabRLookup<T> lookup, Tensor<T> known)
    {
        if (lookup.IsTraining && !_memoryEfficient) return KeysInParts(known, training: true);
        using var noGrad = new NoGradScope<T>();
        if (lookup.IsTraining) return KeysInParts(known, training: true);
        if (lookup.Keys is { } keys) return keys;
        // A linear encoder has four weights, few enough for the cache to watch, so repeated predictions reuse the keys.
        if (_numberEmbedding is null && _encoderBlockCount == 0 && _keyNorm is null && DerivedTensorCache<T>.CanUse(Engine)
            && _input.GetTrainableParameters().Concat(_key.GetTrainableParameters()).ToArray() is { Length: 4 } weights)
            return lookup.Keys = _keyCache.GetOrBuild(Engine, (_, _) => TabularMetrics.KeptCopy(KeysInParts(known)),
                weights[0], weights[1], weights[2], weights[3], lookup.Version);
        return lookup.Keys = KeysInParts(known);
    }

    /// <summary>Finds the neighbours of each row: where they stand among the known rows, their weights and what the value needs.</summary>
    private Found? Neighbors(TabRLookup<T> lookup, Tensor<T> rows, Tensor<T> keys, Tensor<T>? known)
    {
        // The rows of a training batch are known rows too, so they learn from each other. They stand before the others.
        var batch = lookup.BatchRows.Length == 0 ? null : lookup.BatchRows.Length == rows.Shape[0] ? keys
            : Engine.TensorIndexSelect(keys, Indexes(lookup.BatchRows), 0);
        var all = Joined(batch, known);
        var targets = Joined(lookup.BatchTargets, lookup.Targets);
        if (all is null || targets is null) return null;
        int count = rows.Shape[0], candidates = all.Shape[0];
        bool excludes = lookup.Self.Any(self => self >= 0);
        int neighbors = Math.Min(_neighborCount, candidates - (excludes ? 1 : 0));
        if (neighbors <= 0) return null;

        int[] nearest;
        using (new NoGradScope<T>())
        {
            nearest = typeof(T) == typeof(double)
                ? Nearest(keys.Cast<double>(), all.Cast<double>(), neighbors + (excludes ? 1 : 0))
                : Nearest(keys.Cast<float>(), all.Cast<float>(), neighbors + (excludes ? 1 : 0));
        }
        if (excludes) nearest = WithoutSelf(nearest, lookup.Self, neighbors);
        var chosen = Indexes(nearest);

        Tensor<T> neighborKeys;
        if (lookup.IsTraining && _memoryEfficient)
        {
            var batchRows = batch is null ? null : Engine.TensorIndexSelect(rows, Indexes(lookup.BatchRows), 0);
            neighborKeys = TrainingKeys(Engine.TensorIndexSelect(
                Joined(batchRows, lookup.Known) ?? throw new InvalidOperationException("There are no known rows."), chosen, 0), withGradients: true);
        }
        else
        {
            neighborKeys = Engine.TensorIndexSelect(all, chosen, 0);
        }
        var shape = new[] { count, neighbors, _embeddingDimension };
        var differences = Engine.TensorSubtract(
            Engine.TensorBroadcastTo(Engine.Reshape(keys, new[] { count, 1, _embeddingDimension }), shape),
            Engine.Reshape(neighborKeys, shape));
        var distances = Engine.ReduceSum(Engine.TensorMultiply(differences, differences), new[] { 2 }, keepDims: false);
        var weights = Engine.Softmax(Engine.TensorMultiplyScalar(distances, NumOps.FromDouble(-1.0 / _retrievalTemperature)), -1);
        return new Found(nearest, weights, differences, Engine.TensorIndexSelect(targets, chosen, 0));
    }

    private Tensor<T>? Joined(Tensor<T>? first, Tensor<T>? second)
        => first is null ? second : second is null ? first : Engine.TensorConcatenate(new[] { first, second }, axis: 0);

    private static Tensor<int> Indexes(int[] values) => new(new[] { values.Length }, new Vector<int>(values));

    // The candidates with the smallest distance |q|^2 - 2 q c + |c|^2. The first term is the same for all candidates of a row.
    private int[] Nearest<TKey>(Tensor<TKey> queries, Tensor<TKey> candidates, int count)
    {
        var numbers = MathHelper.GetNumericOperations<TKey>();
        int rows = queries.Shape[0], known = candidates.Shape[0], step = Math.Max(1, DistancesAtOnce / known);
        var columns = Engine.TensorTranspose(candidates).Contiguous();
        var lengths = Engine.Reshape(Engine.ReduceSum(Engine.TensorMultiply(candidates, candidates), new[] { 1 }, keepDims: false), new[] { 1, known });
        var nearest = new int[rows * count];
        for (int start = 0; start < rows; start += step)
        {
            int size = Math.Min(step, rows - start);
            var products = Engine.TensorMatMul(Engine.TensorNarrow(queries, 0, start, size).Contiguous(), columns);
            var scores = Engine.TensorSubtract(
                Engine.TensorMultiplyScalar(products, numbers.FromDouble(2.0)), Engine.TensorBroadcastTo(lengths, products._shape));
            Engine.TensorTopK(scores, count, 1, out var indexes);
            indexes.ToArray().CopyTo(nearest, start * count);
        }
        return nearest;
    }

    // Each row has one neighbour too many: the row itself, or the farthest one when it isn't among them.
    private static int[] WithoutSelf(int[] nearest, int[] self, int neighbors)
    {
        var kept = new int[self.Length * neighbors];
        for (int row = 0; row < self.Length; row++)
        {
            int start = row * (neighbors + 1), skip = Array.IndexOf(nearest, self[row], start, neighbors + 1) - start;
            if (skip < 0) skip = neighbors;
            Array.Copy(nearest, start, kept, row * neighbors, skip);
            Array.Copy(nearest, start + skip + 1, kept, row * neighbors + skip, neighbors - skip);
        }
        return kept;
    }

    /// <summary>Gets the neighbours of each row, the nearest first, with their weights.</summary>
    internal (int[] Rows, Tensor<T> Weights) FindNeighbors(Tensor<T> rows, TabRLookup<T> lookup)
    {
        var known = KnownKeys(lookup, lookup.Known ?? throw new InvalidOperationException("There are no known rows."));
        var found = Neighbors(lookup, rows, Keys(Encode(rows)), known) ?? throw new InvalidOperationException("There are no known rows.");
        return (found.Rows, found.Weights);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _lookup = null;
        foreach (var layer in GetSubLayers().OfType<LayerBase<T>>()) layer.ResetState();
    }

    private sealed class Found
    {
        internal Found(int[] rows, Tensor<T> weights, Tensor<T> differences, Tensor<T> targets)
        {
            Rows = rows;
            Weights = weights;
            Differences = differences;
            Targets = targets;
        }

        internal int[] Rows { get; }

        internal Tensor<T> Weights { get; }

        internal Tensor<T> Differences { get; }

        internal Tensor<T> Targets { get; }
    }
}
