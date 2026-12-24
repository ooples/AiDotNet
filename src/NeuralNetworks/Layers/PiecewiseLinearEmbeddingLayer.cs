using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Turns each number into a vector: a linear map plus a trained line that bends at the column's quantiles.
/// </summary>
/// <remarks>
/// <para>
/// <c>PiecewiseLinearEmbeddings</c> of the <c>rtdl_num_embeddings</c> package, version B, without activation (Gorishniy et al.
/// 2022, "On Embeddings for Numerical Features in Tabular Deep Learning", and the TabM paper of 2024). The bent part starts at
/// zero, so the layer starts as a linear one.
/// </para>
/// <para>
/// Call <see cref="InitializeFrom"/> with the training table before training. Until then the bins divide the range from -3 to 3
/// evenly, which suits columns with mean 0 and deviation 1.
/// </para>
/// <para>
/// <b>For Beginners:</b> One straight line can't say "the risk grows until 40 and falls after 60". This layer splits a column at
/// values from your data and learns a slope for every part.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "4, 3", TestConstructorArgs = "3, 2, 4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class PiecewiseLinearEmbeddingLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _featureCount;
    private readonly int _embeddingDimension;
    private readonly int _binCount;

    [TrainableParameter]
    private Tensor<T> _linearWeights;   // [features, width]
    [TrainableParameter]
    private Tensor<T> _linearBias;      // [features, width]
    [TrainableParameter]
    private Tensor<T> _binWeights;      // [features, bins, width]

    // A bin's share of a value x is x * scale + offset, limited to floor and ceiling.
    [Buffer]
    private Tensor<T> _scales;          // [features, bins]
    [Buffer]
    private Tensor<T> _offsets;         // [features, bins]
    [Buffer]
    private Tensor<T> _floors;          // [features, bins]
    [Buffer]
    private Tensor<T> _ceilings;        // [features, bins]
    // 1 once the bins come from data.
    [Buffer]
    private Tensor<T> _startedFromData;

    /// <summary>Creates the layer.</summary>
    /// <param name="featureCount">The number of numeric columns.</param>
    /// <param name="embeddingDimension">The length of each number's vector.</param>
    /// <param name="binCount">The most bins of a column. Equal quantiles are merged, so a column can have fewer.</param>
    public PiecewiseLinearEmbeddingLayer(
        [LayerState] int featureCount,
        [LayerState] int embeddingDimension = 16,
        [LayerState] int binCount = 48)
        : base(new[] { featureCount }, new[] { featureCount * embeddingDimension })
    {
        if (featureCount <= 0) throw new ArgumentOutOfRangeException(nameof(featureCount));
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (binCount <= 1) throw new ArgumentOutOfRangeException(nameof(binCount), binCount, "At least two bins are needed.");
        _featureCount = featureCount;
        _embeddingDimension = embeddingDimension;
        _binCount = binCount;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        double bound = 1.0 / Math.Sqrt(embeddingDimension);
        _linearWeights = new Tensor<T>(new[] { featureCount, embeddingDimension });
        _linearBias = new Tensor<T>(new[] { featureCount, embeddingDimension });
        _binWeights = new Tensor<T>(new[] { featureCount, binCount, embeddingDimension });
        Engine.TensorUniformInPlace(_linearWeights, -bound, bound, random.Next());
        Engine.TensorUniformInPlace(_linearBias, -bound, bound, random.Next());
        RegisterTrainableParameter(_linearWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_linearBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_binWeights, PersistentTensorRole.Weights);

        var shape = new[] { featureCount, binCount };
        _scales = new Tensor<T>(shape);
        _offsets = new Tensor<T>(shape);
        _floors = new Tensor<T>(shape);
        _ceilings = new Tensor<T>(shape);
        _startedFromData = new Tensor<T>(new[] { 1 });
        var even = Enumerable.Range(0, binCount + 1).Select(i => 6.0 * i / binCount - 3.0).ToArray();
        SetBins(Enumerable.Repeat(even, featureCount).ToArray());
        RegisterBuffer(_scales, "scales");
        RegisterBuffer(_offsets, "offsets");
        RegisterBuffer(_floors, "floors");
        RegisterBuffer(_ceilings, "ceilings");
        RegisterBuffer(_startedFromData, "startedFromData");
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Whether the bins come from data.</summary>
    internal bool StartedFromData => NumOps.ToDouble(_startedFromData[0]) > 0;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_featureCount * _embeddingDimension)),
            };

    /// <summary>Sets the edges of the bins to the quantiles of the columns.</summary>
    /// <param name="numbers">The numeric columns of the training table, <c>[rows, features]</c>.</param>
    /// <remarks>Equal quantiles are merged, as in <c>compute_bins</c> of the authors' package.</remarks>
    /// <exception cref="ArgumentException">
    /// There are too few rows, or a column has only one value or a value that isn't finite.
    /// </exception>
    public void InitializeFrom(Tensor<T> numbers)
    {
        if (numbers is null) throw new ArgumentNullException(nameof(numbers));
        if (numbers.Rank != 2 || numbers.Shape[1] != _featureCount)
            throw new ArgumentException($"Expected a table of [rows, {_featureCount}].", nameof(numbers));
        int rows = numbers.Shape[0];
        if (rows <= _binCount)
            throw new ArgumentException(
                $"{_binCount} bins need more than {_binCount} rows, but there are {rows}. Use a larger table or fewer bins.", nameof(numbers));
        using var noGradient = new NoGradScope<T>();
        var columns = Engine.TensorSort(Engine.TensorTranspose(numbers).Contiguous(), 1).Values.Contiguous().Cast<double>().ToArray();
        var edges = new double[_featureCount][];
        for (int feature = 0; feature < _featureCount; feature++)
        {
            var values = new ArraySegment<double>(columns, feature * rows, rows).ToArray();
            if (values.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
                throw new ArgumentException($"Numeric column {feature} has a value that isn't a finite number.", nameof(numbers));
            edges[feature] = Enumerable.Range(0, _binCount + 1).Select(i => Quantile(values, (double)i / _binCount)).Distinct().ToArray();
            if (edges[feature].Length < 2)
                throw new ArgumentException($"Numeric column {feature} has the same value in every row. Remove it.", nameof(numbers));
        }
        SetBins(edges);
        _startedFromData[0] = NumOps.One;
    }

    // Linear interpolation between the two nearest values, as torch.quantile.
    private static double Quantile(double[] sorted, double share)
    {
        double position = share * (sorted.Length - 1);
        int lower = Math.Min((int)Math.Floor(position), sorted.Length - 1);
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }

    // The last bin of a column sits in the last place and the others in the first ones; places in between stay zero.
    private void SetBins(double[][] edges)
    {
        int count = _featureCount * _binCount;
        double[] scales = new double[count], offsets = new double[count], floors = new double[count], ceilings = new double[count];
        double unlimited = NumOps.ToDouble(NumOps.MaxValue);
        for (int feature = 0; feature < _featureCount; feature++)
        {
            int bins = edges[feature].Length - 1, start = feature * _binCount;
            for (int place = 0; place < _binCount; place++) ceilings[start + place] = 1.0;
            for (int bin = 0; bin < bins; bin++)
            {
                int place = start + (bin == bins - 1 ? _binCount - 1 : bin);
                double width = edges[feature][bin + 1] - edges[feature][bin];
                scales[place] = 1.0 / width;
                offsets[place] = -edges[feature][bin] / width;
                // Values outside the table's range go on along the outer bins.
                if (bin == 0) floors[place] = -unlimited;
                if (bin == bins - 1) ceilings[place] = unlimited;
            }
        }
        using var noGradient = new NoGradScope<T>();
        Copy(scales, _scales);
        Copy(offsets, _offsets);
        Copy(floors, _floors);
        Copy(ceilings, _ceilings);

        void Copy(double[] values, Tensor<T> target)
            => Engine.TensorCopy(new Tensor<double>(target._shape, new Vector<double>(values)).Cast<T>(), target);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var numbers = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        int rows = numbers.Shape[0];
        var wide = new[] { rows, _featureCount, _embeddingDimension };
        var single = Engine.Reshape(numbers, new[] { rows, _featureCount, 1 });
        var linear = Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorBroadcastTo(single, wide), Wide(_linearWeights, wide)), Wide(_linearBias, wide));

        var binned = new[] { rows, _featureCount, _binCount };
        var shares = Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorBroadcastTo(single, binned), Wide(_scales, binned)), Wide(_offsets, binned));
        shares = Engine.TensorClampTensor(shares, Wide(_floors, binned), Wide(_ceilings, binned));
        var byFeature = Engine.BatchMatMul(Engine.TensorPermute(shares, new[] { 1, 0, 2 }).Contiguous(), _binWeights);
        var bent = Engine.TensorPermute(byFeature, new[] { 1, 0, 2 }).Contiguous();
        return Engine.Reshape(Engine.TensorAdd(linear, bent), new[] { rows, _featureCount * _embeddingDimension });

        Tensor<T> Wide(Tensor<T> table, int[] shape)
            => Engine.TensorBroadcastTo(Engine.Reshape(table, new[] { 1, table.Shape[0], table.Shape[1] }), shape);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
