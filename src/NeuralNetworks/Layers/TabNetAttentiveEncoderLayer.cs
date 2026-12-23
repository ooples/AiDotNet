using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The part of TabNet below its head: in several steps, each of which picks a few columns and adds what it learns from them to
/// the result. Returns the sum of the steps' decisions for each row.
/// </summary>
/// <remarks>
/// <para>
/// Arik and Pfister 2021, "TabNet: Attentive Interpretable Tabular Learning", section 3. The first linear layers of the feature
/// transformers are shared by all steps, but every step normalizes them with batch norms of its own, as in the authors' code.
/// Linear layers have no bias.
/// </para>
/// <para>
/// Each category of a categorical column has a vector, by default of one number. A mask value belongs to a whole column, or to a
/// group of columns when groups are given; the vectors of a categorical column always share one.
/// </para>
/// <para>
/// <b>For Beginners:</b> The mask of a step says how much the step looks at each column, so the network can tell which columns
/// it used for a row.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "4, 3",
    TestConstructorArgs = "3, null, null, null, null, 4, 4, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabNetAttentiveEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private static readonly double ResidualScale = Math.Sqrt(0.5);

    private readonly int _columnCount;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly int[]? _embeddingDimensions;
    private readonly int[]? _columnGroups;
    private readonly int _decisionDimension;
    private readonly int _attentionDimension;
    private readonly int _numSteps;
    private readonly int _numSharedLayers;
    private readonly int _numStepLayers;
    private readonly double _relaxationFactor;
    private readonly TabNetMaskFunction _maskFunction;
    private readonly int _virtualBatchSize;
    private readonly double _momentum;
    private readonly double _epsilon;
    private readonly TabularColumnLayout<T> _layout;

    // The column and the mask group of each feature. A feature is a numeric column or one number of a category's vector.
    private readonly int[] _featureColumns;
    private readonly Tensor<T>? _groupWeights;

    private readonly Tensor<T>[] _embeddings;
    private readonly Tensor<T>[] _sharedWeights;
    private readonly Tensor<T>[] _stepWeights;
    private readonly Tensor<T>[] _maskWeights;
    private readonly GhostBatchNormalization<T> _inputNorm;
    private readonly GhostBatchNormalization<T>[] _transformNorms;
    private readonly GhostBatchNormalization<T>[] _maskNorms;

    // The entropy of the masks of the training pass that just ran, until the model's objective takes it.
    private Tensor<T>? _pendingSparsityLoss;

    /// <summary>Creates the encoder.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">The number of categories of each categorical column, or null for none.</param>
    /// <param name="embeddingDimensions">The length of the vectors of each categorical column, or null for 1.</param>
    /// <param name="columnGroups">
    /// A group number for each column; columns with the same number share a mask value. Null gives every column its own.
    /// </param>
    /// <param name="decisionDimension">The width of a step's decision.</param>
    /// <param name="attentionDimension">The width of what a step passes on to choose the next mask.</param>
    /// <param name="numSteps">The number of steps.</param>
    /// <param name="numSharedLayers">The number of layers of a feature transformer that all steps share.</param>
    /// <param name="numStepLayers">The number of layers of a feature transformer that each step has for itself.</param>
    /// <param name="relaxationFactor">How freely a column can be used again in a later step; 1 allows it only once.</param>
    /// <param name="maskFunction">What turns scores into a mask.</param>
    /// <param name="virtualBatchSize">The number of rows the batch norms normalize together, or 0 for the whole batch.</param>
    /// <param name="momentum">The weight of a new batch in the batch norms' running statistics.</param>
    /// <param name="epsilon">What is added to a mask before the logarithm of its entropy.</param>
    public TabNetAttentiveEncoderLayer(
        [LayerState] int columnCount,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] int[]? embeddingDimensions = null,
        [LayerState] int[]? columnGroups = null,
        [LayerState] int decisionDimension = 64,
        [LayerState] int attentionDimension = 64,
        [LayerState] int numSteps = 5,
        [LayerState] int numSharedLayers = 2,
        [LayerState] int numStepLayers = 2,
        [LayerState] double relaxationFactor = 1.5,
        [LayerState] TabNetMaskFunction maskFunction = TabNetMaskFunction.Sparsemax,
        [LayerState] int virtualBatchSize = 512,
        [LayerState] double momentum = 0.3,
        [LayerState] double epsilon = 1e-5)
        : base(new[] { columnCount }, new[] { decisionDimension })
    {
        if (decisionDimension <= 0) throw new ArgumentOutOfRangeException(nameof(decisionDimension));
        if (attentionDimension <= 0) throw new ArgumentOutOfRangeException(nameof(attentionDimension));
        if (numSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numSteps));
        if (numSharedLayers < 0) throw new ArgumentOutOfRangeException(nameof(numSharedLayers));
        if (numStepLayers < 0) throw new ArgumentOutOfRangeException(nameof(numStepLayers));
        if (numSharedLayers + numStepLayers == 0) throw new ArgumentException("A feature transformer needs at least one layer.");
        if (virtualBatchSize < 0) throw new ArgumentOutOfRangeException(nameof(virtualBatchSize));
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities);
        var widths = ResolveEmbeddingDimensions(categoricalCardinalities, embeddingDimensions);
        CheckGroups(columnGroups, columnCount);
        _columnCount = columnCount;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();
        _embeddingDimensions = embeddingDimensions?.ToArray();
        _columnGroups = columnGroups?.ToArray();
        _decisionDimension = decisionDimension;
        _attentionDimension = attentionDimension;
        _numSteps = numSteps;
        _numSharedLayers = numSharedLayers;
        _numStepLayers = numStepLayers;
        _relaxationFactor = relaxationFactor;
        _maskFunction = maskFunction;
        _virtualBatchSize = virtualBatchSize;
        _momentum = momentum;
        _epsilon = epsilon;
        _featureColumns = _layout.NumericalColumns
            .Concat(_layout.CategoricalColumns.SelectMany((column, i) => Enumerable.Repeat(column, widths[i]))).ToArray();
        int features = _featureColumns.Length;

        // The groups in the order of their first feature. A mask value is spread evenly over the group's columns and over the
        // numbers of a category's vector.
        int GroupOf(int column) => columnGroups is null ? column : columnGroups[column];
        var groups = _featureColumns.Select(GroupOf).Distinct().ToArray();
        GroupCount = groups.Length;
        if (GroupCount != features)
        {
            var share = new double[GroupCount * features];
            for (int feature = 0; feature < features; feature++)
            {
                int column = _featureColumns[feature], group = GroupOf(column);
                int columnsOfGroup = Enumerable.Range(0, columnCount).Count(other => GroupOf(other) == group);
                share[Array.IndexOf(groups, group) * features + feature] = 1.0 / columnsOfGroup / _featureColumns.Count(other => other == column);
            }
            _groupWeights = new Tensor<double>(share, new[] { GroupCount, features }).Cast<T>();
        }

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        _embeddings = widths.Select((width, i) =>
        {
            var table = new Tensor<T>(new[] { _layout.Cardinalities[i], width });
            Engine.TensorNormalInPlace(table, 0.0, 1.0, random.Next());
            return table;
        }).ToArray();
        int hidden = checked(decisionDimension + attentionDimension);
        _sharedWeights = LinearLayers(numSharedLayers, features);
        // The first feature transformer runs before the first step, to choose its mask.
        _stepWeights = Enumerable.Range(0, numSteps + 1).SelectMany(_ => LinearLayers(numStepLayers, numSharedLayers > 0 ? hidden : features)).ToArray();
        _maskWeights = Enumerable.Range(0, numSteps).Select(_ => GlorotUniform(Engine, random, attentionDimension, GroupCount)).ToArray();
        foreach (var weight in Weights()) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);

        _inputNorm = new GhostBatchNormalization<T>(features, 0, momentum);
        RegisterSubLayer(_inputNorm);
        // Every feature transformer normalizes the shared layers with norms of its own.
        _transformNorms = Norms((numSteps + 1) * (numSharedLayers + numStepLayers), 2 * hidden);
        _maskNorms = Norms(numSteps, GroupCount);

        Tensor<T>[] LinearLayers(int count, int inputs)
            => Enumerable.Range(0, count).Select(i => GlorotUniform(Engine, random, i == 0 ? inputs : hidden, 2 * hidden)).ToArray();

        GhostBatchNormalization<T>[] Norms(int count, int width)
        {
            var norms = Enumerable.Range(0, count).Select(_ => new GhostBatchNormalization<T>(width, virtualBatchSize, momentum)).ToArray();
            foreach (var norm in norms) RegisterSubLayer(norm);
            return norms;
        }
    }

    /// <summary>The length of the vectors of each categorical column: the given ones, or 1.</summary>
    internal static int[] ResolveEmbeddingDimensions(int[]? cardinalities, int[]? embeddingDimensions)
        => TabularFeatureEncoderLayer<T>.ResolveEmbeddingDimensions(cardinalities,
            embeddingDimensions ?? Enumerable.Repeat(1, cardinalities?.Length ?? 0).ToArray());

    /// <summary>Throws unless there is a group number for each column.</summary>
    internal static void CheckGroups(int[]? columnGroups, int columnCount)
    {
        if (columnGroups is not null && columnGroups.Length != columnCount)
            throw new ArgumentException($"There are {columnGroups.Length} group numbers for {columnCount} columns.", nameof(columnGroups));
    }

    /// <summary>A weight matrix <c>[inputs, outputs]</c> with the paper's initial values, uniform within sqrt(6 / (inputs + outputs)).</summary>
    internal static Tensor<T> GlorotUniform(IEngine engine, Random random, int inputs, int outputs)
    {
        var weight = new Tensor<T>(new[] { inputs, outputs });
        double bound = Math.Sqrt(6.0 / (inputs + outputs));
        engine.TensorUniformInPlace(weight, -bound, bound, random.Next());
        return weight;
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The number of values of a mask.</summary>
    internal int GroupCount { get; }

    /// <summary>The number of numbers a row has after its categories became vectors.</summary>
    internal int FeatureCount => _featureColumns.Length;

    /// <summary>The number of steps.</summary>
    internal int StepCount => _numSteps;

    private IEnumerable<Tensor<T>> Weights()
        => _embeddings.Concat(_sharedWeights).Concat(_stepWeights).Concat(_maskWeights);

    /// <summary>All weights of the encoder.</summary>
    internal IReadOnlyList<Tensor<T>> EncoderParameters()
        => Weights().Concat(Training.TapeTrainingStep<T>.CollectParameters(GetSubLayers().ToList(), -1)).ToArray();

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_decisionDimension)),
            };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var decisions = Decide(Embed(rows), null, null, out var sparsity);
        _pendingSparsityLoss = sparsity;
        return decisions.Aggregate(Engine.TensorAdd);
    }

    /// <summary>
    /// Takes the entropy of the masks, averaged over rows and steps, of the training pass that just ran; null if there was none.
    /// </summary>
    internal Tensor<T>? TakeSparsityLoss()
    {
        var term = _pendingSparsityLoss;
        _pendingSparsityLoss = null;
        return term;
    }

    /// <summary>The numeric columns, then the vectors of the categories, <c>[rows, features]</c>.</summary>
    internal Tensor<T> Embed(Tensor<T> rows)
    {
        var parts = new List<Tensor<T>>();
        var numbers = _layout.Numerical(Engine, rows);
        if (numbers is not null) parts.Add(numbers);
        parts.AddRange(_layout.Embed(Engine, rows, _embeddings));
        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), axis: 1);
    }

    /// <summary>Runs the steps on the result of <see cref="Embed"/>.</summary>
    /// <param name="features">The features, <c>[rows, features]</c>.</param>
    /// <param name="prior">How far each mask value may be used, <c>[rows, groups]</c>, or null for 1 everywhere.</param>
    /// <param name="masks">Receives each step's mask, <c>[rows, features]</c>.</param>
    /// <param name="sparsity">The entropy of the masks, averaged over rows and steps, during training; null otherwise.</param>
    /// <returns>Each step's decision, <c>[rows, decision width]</c>.</returns>
    internal IReadOnlyList<Tensor<T>> Decide(Tensor<T> features, Tensor<T>? prior, List<Tensor<T>>? masks, out Tensor<T>? sparsity)
    {
        var decisions = new List<Tensor<T>>();
        sparsity = null;
        features = _inputNorm.Forward(features);
        var state = AttentionPart(TransformStep(0, features));
        for (int step = 0; step < _numSteps; step++)
        {
            var scores = _maskNorms[step].Forward(Engine.TensorMatMul(state, _maskWeights[step]));
            if (prior is not null) scores = Engine.TensorMultiply(scores, prior);
            var mask = _maskFunction == TabNetMaskFunction.Entmax15 ? Entmax15<T>.Forward(Engine, scores) : Engine.Sparsemax(scores, 1);
            if (IsTrainingMode)
            {
                var logarithm = Engine.TensorLog(Engine.TensorAddScalar(mask, NumOps.FromDouble(_epsilon)));
                var entropy = Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(mask, logarithm), new[] { 0, 1 }, keepDims: false));
                sparsity = sparsity is null ? entropy : Engine.TensorAdd(sparsity, entropy);
            }
            // A column a step used counts less in the following ones.
            var left = Engine.ScalarMinusTensor(NumOps.FromDouble(_relaxationFactor), mask);
            prior = prior is null ? left : Engine.TensorMultiply(prior, left);

            var selection = _groupWeights is null ? mask : Engine.TensorMatMul(mask, _groupWeights);
            masks?.Add(selection);
            var transformed = TransformStep(step + 1, Engine.TensorMultiply(selection, features));
            decisions.Add(Engine.ReLU(Engine.TensorNarrow(transformed, dim: 1, start: 0, length: _decisionDimension)));
            state = AttentionPart(transformed);
        }
        if (sparsity is not null)
            sparsity = Engine.TensorDivideScalar(sparsity, NumOps.FromDouble((double)features.Shape[0] * _numSteps));
        return decisions;

        Tensor<T> AttentionPart(Tensor<T> x) => Engine.TensorNarrow(x, dim: 1, start: _decisionDimension, length: _attentionDimension);
    }

    private Tensor<T> TransformStep(int index, Tensor<T> x)
        => Transform(Engine, x, index, _numStepLayers, _sharedWeights, _stepWeights, _transformNorms);

    /// <summary>
    /// Runs feature transformer <paramref name="index"/>: the layers all of them share, then <paramref name="ownLayers"/> of its
    /// own. Each is a linear layer, ghost batch norm and a gated linear unit; from the second one on, its input is added and the
    /// sum scaled by sqrt(0.5).
    /// </summary>
    internal static Tensor<T> Transform(IEngine engine, Tensor<T> x, int index, int ownLayers, Tensor<T>[] sharedWeights,
        Tensor<T>[] ownWeights, GhostBatchNormalization<T>[] norms)
    {
        int layers = sharedWeights.Length + ownLayers;
        for (int i = 0; i < layers; i++)
        {
            var weight = i < sharedWeights.Length ? sharedWeights[i] : ownWeights[index * ownLayers + i - sharedWeights.Length];
            var both = norms[index * layers + i].Forward(engine.TensorMatMul(x, weight));
            int width = both.Shape[1] / 2;
            var gated = engine.TensorMultiply(engine.TensorNarrow(both, 1, 0, width), engine.Sigmoid(engine.TensorNarrow(both, 1, width, width)));
            x = i == 0
                ? gated
                : engine.TensorMultiplyScalar(engine.TensorAdd(x, gated), MathHelper.GetNumericOperations<T>().FromDouble(ResidualScale));
        }
        return x;
    }

    /// <summary>Which features belong to each mask group: 1 where they do, <c>[groups, features]</c>; null when each has its own.</summary>
    internal Tensor<T>? GroupMembership()
        => _groupWeights is null ? null : Engine.TensorGreaterThan(_groupWeights, new Tensor<T>(_groupWeights._shape));

    /// <summary>
    /// How much the network used each column for each row: the masks weighted by what their steps decided, and the masks.
    /// </summary>
    internal (Tensor<T> Importance, IReadOnlyList<Tensor<T>> Masks) Explain(Tensor<T> rows)
    {
        var masks = new List<Tensor<T>>();
        var decisions = Decide(Embed(rows), null, masks, out _);
        var importance = decisions.Select((decision, step) =>
            Engine.TensorMultiply(masks[step], Engine.ReduceSum(decision, new[] { 1 }, keepDims: true))).Aggregate(Engine.TensorAdd);
        var belongs = new double[FeatureCount * _columnCount];
        for (int feature = 0; feature < FeatureCount; feature++) belongs[feature * _columnCount + _featureColumns[feature]] = 1.0;
        var toColumns = new Tensor<double>(belongs, new[] { FeatureCount, _columnCount }).Cast<T>();
        return (Engine.TensorMatMul(importance, toColumns), masks.Select(mask => Engine.TensorMatMul(mask, toColumns)).ToArray());
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _pendingSparsityLoss = null;
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
