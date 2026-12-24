using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Factories;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The ensemble of TabM: many small networks that share most of their weights, from the rows of a table to one raw score per
/// output and member.
/// </summary>
/// <remarks>
/// <para>
/// Gorishniy et al. 2024, "TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling", as in the authors'
/// <c>tabm</c> package. The features are the numeric columns, embedded if asked, followed by the one-hot code of each category.
/// </para>
/// <para>
/// The output has one row per input row and member, <c>[rows * members, outputs]</c>: first all members of the first input row,
/// then all of the second. Training needs them apart; a prediction is their average.
/// </para>
/// <para>
/// <b>For Beginners:</b> Asking 32 slightly different networks and averaging their answers beats asking one. Here they share
/// their large weight tables, so 32 cost little more than one.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "4, 3",
    TestConstructorArgs = "3, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabMBackboneLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int _outputCount;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly TabMArchitecture _architecture;
    private readonly int _memberCount;
    private readonly int _blockCount;
    private readonly int _blockWidth;
    private readonly double _dropoutRate;
    private readonly ActivationFunction _activation;
    private readonly TabMScalingInitialization _startScaling;
    private readonly TabMNumberEmbedding _numberEmbedding;
    private readonly int _numberEmbeddingDimension;
    private readonly int _frequencyCount;
    private readonly double _frequencyInitScale;
    private readonly int _binCount;
    private readonly TabularColumnLayout<T> _layout;

    private readonly Tensor<T>[] _numberWeights;  // LinearReLU: the weight and the bias, [numbers, width] each
    private readonly Tensor<T>[] _featureScales;  // Mini: [members, features]
    private readonly Tensor<T>[] _weights;        // One per block: [inputs, width], or [members, inputs, width] for Packed
    private readonly Tensor<T>[] _inputScales;    // BatchEnsemble, one per block: [members, inputs]
    private readonly Tensor<T>[] _outputScales;   // BatchEnsemble, one per block: [members, width]
    private readonly Tensor<T>[] _biases;         // One per block: [members, width], or [1, width] for Mini
    private readonly Tensor<T>[] _head;           // [members, width, outputs] and [members, outputs]

    private readonly LayerBase<T>? _numbers;
    private readonly ActivationLayer<T>[] _activations;
    private readonly DropoutLayer<T>[] _dropouts;

    /// <summary>Creates the ensemble.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="outputCount">The number of outputs of each member.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">The number of categories of each categorical column, or null for none.</param>
    /// <param name="architecture">How the members share their weights.</param>
    /// <param name="memberCount">The number of members.</param>
    /// <param name="blockCount">The number of layers before the output layer.</param>
    /// <param name="blockWidth">The number of values each of these layers returns.</param>
    /// <param name="dropoutRate">Dropout after each of these layers.</param>
    /// <param name="activation">The activation of these layers.</param>
    /// <param name="startScaling">What the scales of the features start with; the packed ensemble has none.</param>
    /// <param name="numberEmbedding">What each numeric column becomes first.</param>
    /// <param name="numberEmbeddingDimension">The length of a number's vector.</param>
    /// <param name="frequencyCount">The number of frequencies of a column with periodic vectors.</param>
    /// <param name="frequencyInitScale">The deviation of the starting frequencies.</param>
    /// <param name="binCount">The most bins of a column with piecewise linear vectors.</param>
    public TabMBackboneLayer(
        [LayerState] int columnCount,
        [LayerState] int outputCount,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] TabMArchitecture architecture = TabMArchitecture.BatchEnsemble,
        [LayerState] int memberCount = 32,
        [LayerState] int blockCount = 3,
        [LayerState] int blockWidth = 512,
        [LayerState] double dropoutRate = 0.1,
        [LayerState] ActivationFunction activation = ActivationFunction.ReLU,
        [LayerState] TabMScalingInitialization startScaling = TabMScalingInitialization.RandomSigns,
        [LayerState] TabMNumberEmbedding numberEmbedding = TabMNumberEmbedding.None,
        [LayerState] int numberEmbeddingDimension = 16,
        [LayerState] int frequencyCount = 48,
        [LayerState] double frequencyInitScale = 0.01,
        [LayerState] int binCount = 48)
        : base(new[] { columnCount }, new[] { outputCount })
    {
        if (outputCount <= 0) throw new ArgumentOutOfRangeException(nameof(outputCount));
        if (memberCount <= 0) throw new ArgumentOutOfRangeException(nameof(memberCount));
        if (blockCount <= 0) throw new ArgumentOutOfRangeException(nameof(blockCount));
        if (blockWidth <= 0) throw new ArgumentOutOfRangeException(nameof(blockWidth));
        if (!(dropoutRate >= 0 && dropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(dropoutRate), dropoutRate, "A dropout rate is at least 0 and below 1.");
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities);
        _columnCount = columnCount;
        _outputCount = outputCount;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();
        _architecture = architecture;
        _memberCount = memberCount;
        _blockCount = blockCount;
        _blockWidth = blockWidth;
        _dropoutRate = dropoutRate;
        _activation = activation;
        _startScaling = startScaling;
        _numberEmbedding = numberEmbedding;
        _numberEmbeddingDimension = numberEmbeddingDimension;
        _frequencyCount = frequencyCount;
        _frequencyInitScale = frequencyInitScale;
        _binCount = binCount;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        int numbers = _layout.NumericalColumns.Length;
        int numberWidth = numberEmbedding == TabMNumberEmbedding.None ? 1 : numberEmbeddingDimension;
        if (numberWidth <= 0) throw new ArgumentOutOfRangeException(nameof(numberEmbeddingDimension));
        _numbers = numbers == 0 ? null : numberEmbedding switch
        {
            TabMNumberEmbedding.Periodic => new PeriodicEmbeddingLayer<T>(numbers, frequencyCount, numberWidth, frequencyInitScale,
                shareLinear: false, truncateFrequencies: true),
            TabMNumberEmbedding.PiecewiseLinear => new PiecewiseLinearEmbeddingLayer<T>(numbers, numberWidth, binCount),
            _ => null,
        };
        // Each feature counts as one: all values of its vector or one-hot code start with the same scale.
        var widths = Enumerable.Repeat(numberWidth, numbers).Concat(_layout.Cardinalities).ToArray();
        int features = widths.Sum();
        var inputs = Enumerable.Range(0, blockCount).Select(block => block == 0 ? features : blockWidth).ToArray();
        bool shared = architecture == TabMArchitecture.Mini, packed = architecture == TabMArchitecture.Packed;
        bool scaled = architecture == TabMArchitecture.BatchEnsemble;

        _numberWeights = numberEmbedding == TabMNumberEmbedding.LinearReLU && numbers > 0
            ? new[] { Uniform(numberWidth, numbers, numberWidth), Uniform(numberWidth, numbers, numberWidth) }
            : Array.Empty<Tensor<T>>();
        _featureScales = shared ? new[] { StartScales(widths) } : Array.Empty<Tensor<T>>();
        _weights = inputs.Select(count => packed ? Uniform(count, memberCount, count, blockWidth) : Uniform(count, count, blockWidth)).ToArray();
        _inputScales = scaled ? inputs.Select((count, block) => block == 0 ? StartScales(widths) : Ones(memberCount, count)).ToArray() : Array.Empty<Tensor<T>>();
        _outputScales = scaled ? inputs.Select(_ => Ones(memberCount, blockWidth)).ToArray() : Array.Empty<Tensor<T>>();
        // The members of a batch ensemble start with the same bias.
        _biases = inputs.Select(count => scaled ? Repeated(Uniform(count, 1, blockWidth)) : Uniform(count, shared ? 1 : memberCount, blockWidth)).ToArray();
        _head = new[] { Uniform(blockWidth, memberCount, blockWidth, outputCount), Uniform(blockWidth, memberCount, outputCount) };

        foreach (var tensor in _numberWeights) RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
        foreach (var tensor in _featureScales) RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
        for (int block = 0; block < blockCount; block++)
        {
            RegisterTrainableParameter(_weights[block], PersistentTensorRole.Weights);
            if (scaled)
            {
                RegisterTrainableParameter(_inputScales[block], PersistentTensorRole.Weights);
                RegisterTrainableParameter(_outputScales[block], PersistentTensorRole.Weights);
            }
            RegisterTrainableParameter(_biases[block], PersistentTensorRole.Biases);
        }
        RegisterTrainableParameter(_head[0], PersistentTensorRole.Weights);
        RegisterTrainableParameter(_head[1], PersistentTensorRole.Biases);

        if (_numbers is not null) RegisterSubLayer(_numbers);
        _activations = inputs.Select(_ => new ActivationLayer<T>(ActivationFunctionFactory<T>.CreateActivationFunction(activation))).ToArray();
        _dropouts = dropoutRate > 0 ? inputs.Select(_ => new DropoutLayer<T>(dropoutRate)).ToArray() : Array.Empty<DropoutLayer<T>>();
        foreach (var layer in _activations) RegisterSubLayer(layer);
        foreach (var layer in _dropouts) RegisterSubLayer(layer);

        // The start of a linear layer in PyTorch: uniform within 1 / sqrt(inputs).
        Tensor<T> Uniform(int inputCount, params int[] shape)
        {
            var tensor = new Tensor<T>(shape);
            double bound = 1.0 / Math.Sqrt(inputCount);
            Engine.TensorUniformInPlace(tensor, -bound, bound, random.Next());
            return tensor;
        }

        Tensor<T> Ones(params int[] shape)
        {
            var tensor = new Tensor<T>(shape);
            tensor.Fill(NumOps.One);
            return tensor;
        }

        Tensor<T> Repeated(Tensor<T> row) => Engine.TensorTile(row, new[] { memberCount, 1 }).Contiguous();

        // One random value per member and feature, repeated over the feature's values.
        Tensor<T> StartScales(int[] featureWidths)
        {
            var draws = new Tensor<T>(new[] { memberCount, featureWidths.Length });
            if (startScaling == TabMScalingInitialization.Normal)
            {
                Engine.TensorNormalInPlace(draws, 0.0, 1.0, random.Next());
            }
            else
            {
                Engine.TensorUniformInPlace(draws, -1.0, 1.0, random.Next());
                var plus = Ones(draws._shape);
                draws = Engine.TensorWhere(Engine.TensorLessThan(draws, NumOps.Zero), Engine.TensorNegate(plus), plus);
            }
            var owner = featureWidths.SelectMany((width, feature) => Enumerable.Repeat(feature, width)).ToArray();
            return Engine.TensorIndexSelect(draws, new Tensor<int>(new[] { owner.Length }, new Vector<int>(owner)), 1).Contiguous();
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The number of members.</summary>
    internal int MemberCount => _memberCount;

    /// <summary>Whether the bins of the numeric columns still have to come from data.</summary>
    internal bool NeedsData => _numbers is PiecewiseLinearEmbeddingLayer<T> { StartedFromData: false };

    /// <summary>Sets the bins of the numeric columns, if they have any, to the quantiles of these rows.</summary>
    /// <param name="rows">The training table, <c>[rows, columns]</c>.</param>
    internal void InitializeFrom(Tensor<T> rows)
    {
        if (_numbers is PiecewiseLinearEmbeddingLayer<T> layer && _layout.Numerical(Engine, rows) is { } numbers)
            layer.InitializeFrom(numbers);
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Scaled(TensorAxis.Batch, _memberCount, 1)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputCount)),
            };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var table = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        int rows = table.Shape[0];
        var byRow = new[] { rows, _memberCount, _blockWidth };
        var features = Features(table);
        Tensor<T> byMember;  // [members, rows, width]
        if (_architecture == TabMArchitecture.Packed)
        {
            byMember = Engine.TensorTile(Engine.Reshape(features, new[] { 1, rows, features.Shape[1] }), new[] { _memberCount, 1, 1 });
            for (int block = 0; block < _blockCount; block++)
            {
                var bias = Engine.Reshape(_biases[block], new[] { _memberCount, 1, _blockWidth });
                byMember = Engine.BatchMatMul(byMember, _weights[block]);
                byMember = Activated(block, Engine.TensorAdd(byMember, Engine.TensorBroadcastTo(bias, byMember._shape)));
            }
        }
        else
        {
            // [rows, members, values] all the way, so each member's scales reach its own values.
            var values = Engine.TensorBroadcastTo(
                Engine.Reshape(features, new[] { rows, 1, features.Shape[1] }), new[] { rows, _memberCount, features.Shape[1] });
            if (_architecture == TabMArchitecture.Mini) values = Scaled(values, _featureScales[0]);
            for (int block = 0; block < _blockCount; block++)
            {
                if (_architecture == TabMArchitecture.BatchEnsemble) values = Scaled(values, _inputScales[block]);
                var flat = Engine.Reshape(values, new[] { rows * _memberCount, _weights[block].Shape[0] });
                values = Engine.Reshape(Engine.TensorMatMul(flat, _weights[block]), byRow);
                if (_architecture == TabMArchitecture.BatchEnsemble) values = Scaled(values, _outputScales[block]);
                values = Activated(block, Engine.TensorAdd(values, PerMember(_biases[block], byRow)));
            }
            byMember = Engine.TensorPermute(values, new[] { 1, 0, 2 }).Contiguous();
        }
        var scores = Engine.TensorPermute(Engine.BatchMatMul(byMember, _head[0]), new[] { 1, 0, 2 }).Contiguous();
        scores = Engine.TensorAdd(scores, PerMember(_head[1], scores._shape));
        return Engine.Reshape(scores, new[] { rows * _memberCount, _outputCount });
    }

    // The numeric columns, or their vectors, then the one-hot codes.
    private Tensor<T> Features(Tensor<T> table)
    {
        var parts = new List<Tensor<T>>();
        if (_layout.Numerical(Engine, table) is { } numbers)
            parts.Add(_numberWeights.Length > 0 ? LinearReLU(numbers) : _numbers is null ? numbers : _numbers.Forward(numbers));
        if (_layout.Cardinalities.Length > 0) parts.AddRange(_layout.OneHot(Engine, table));
        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), axis: 1);
    }

    private Tensor<T> LinearReLU(Tensor<T> numbers)
    {
        int rows = numbers.Shape[0], count = numbers.Shape[1];
        var wide = new[] { rows, count, _numberEmbeddingDimension };
        var single = Engine.TensorBroadcastTo(Engine.Reshape(numbers, new[] { rows, count, 1 }), wide);
        var vectors = Engine.ReLU(Engine.TensorAdd(Scaled(single, _numberWeights[0]), PerMember(_numberWeights[1], wide)));
        return Engine.Reshape(vectors, new[] { rows, count * _numberEmbeddingDimension });
    }

    private Tensor<T> Scaled(Tensor<T> values, Tensor<T> scales) => Engine.TensorMultiply(values, PerMember(scales, values._shape));

    // [members, values], or [1, values], for every row.
    private Tensor<T> PerMember(Tensor<T> table, int[] shape)
        => Engine.TensorBroadcastTo(Engine.Reshape(table, new[] { 1, table.Shape[0], table.Shape[1] }), shape);

    private Tensor<T> Activated(int block, Tensor<T> values)
    {
        values = _activations[block].Forward(values);
        return _dropouts.Length > 0 ? _dropouts[block].Forward(values) : values;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
