using System.Buffers;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// Distances from any row to the rows a detector was fitted on, in double precision.
/// </summary>
/// <remarks>
/// The distance between two rows depends only on their values: not on the batch they come in, their position or the
/// order of the pair. Detectors rely on that when they compare a distance with one computed during fitting.
/// </remarks>
internal sealed class RowDistances
{
    private readonly DistanceMetricType _metric;
    private readonly double[] _values;
    private readonly double[] _rows;
    private readonly double[]? _whitening;

    /// <summary>Query rows as given, and as the metric reads them.</summary>
    internal sealed class Query
    {
        public Query(double[] values, double[] rows, int count)
        {
            Values = values;
            Rows = rows;
            Count = count;
        }

        public double[] Values { get; }

        public double[] Rows { get; }

        public int Count { get; }
    }

    private RowDistances(double[] values, int count, int columns, DistanceMetricType metric)
    {
        Count = count;
        Columns = columns;
        _values = values;
        _metric = metric;
        if (metric == DistanceMetricType.Mahalanobis)
        {
            // (x - y)' P (x - y) with P = L L' is the squared Euclidean distance between x'L and y'L
            _metric = DistanceMetricType.Euclidean;
            var data = new Tensor<double>(values, new[] { count, columns });
            var centered = AnomalyTensorOps.SubtractRow(data, AiDotNetEngine.Current.ReduceMean(data, new[] { 0 }, false));
            var precision = AnomalyTensorOps.InvertCovariance(
                AnomalyTensorOps.Covariance(centered, Math.Max(1.0, count - 1.0)), "The Mahalanobis distance");
            var (factor, _) = LinalgDispatch<double>.CholeskyEx(precision);
            _whitening = factor.ToArray();
        }

        _rows = Whiten(values, count);
    }

    /// <summary>The number of fitted rows.</summary>
    public int Count { get; }

    /// <summary>The number of columns.</summary>
    public int Columns { get; }

    /// <summary>The fitted rows as a query.</summary>
    public Query Fitted => new Query(_values, _rows, Count);

    /// <summary>Refuses NaN and infinity: a distance to such a row is not defined.</summary>
    public static RowDistances Create<T>(Matrix<T> data, DistanceMetricType metric = DistanceMetricType.Euclidean)
        => new RowDistances(AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(data), "X"), data.Rows, data.Columns, metric);

    /// <summary>Throws when the metric is not one of the enum's values.</summary>
    public static DistanceMetricType Checked(DistanceMetricType metric)
        => Enum.IsDefined(typeof(DistanceMetricType), metric)
            ? metric
            : throw new ArgumentOutOfRangeException(nameof(metric), "Unknown distance metric.");

    /// <summary>Prepares new rows, which need the same number of columns and no NaN or infinity.</summary>
    public Query Prepare<T>(Matrix<T> data)
    {
        if (data.Columns != Columns)
        {
            throw new ArgumentException(
                $"Input has {data.Columns} features, but model was fitted with {Columns} features.", "X");
        }

        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(data), "X");
        return new Query(values, Whiten(values, data.Rows), data.Rows);
    }

    /// <summary>Whether the other object was fitted on the same rows in the same order.</summary>
    public bool HasSameRows(RowDistances other)
        => _metric == other._metric && (_whitening is null) == (other._whitening is null) && Count == other.Count && Columns == other.Columns
            && _values.AsSpan().SequenceEqual(other._values);

    /// <summary>The distance between two fitted rows.</summary>
    public double Between(int a, int b)
        => NeighborSearch.Distance(_metric, _rows, a * Columns, _rows, b * Columns, Columns);

    /// <summary>Writes the distances from a query row to every fitted row into <paramref name="target"/>.</summary>
    public void Fill(Query query, int row, double[] target)
    {
        int offset = row * Columns;
        for (int i = 0; i < Count; i++)
        {
            target[i] = NeighborSearch.Distance(_metric, query.Rows, offset, _rows, i * Columns, Columns);
        }
    }

    /// <summary>The first fitted row with the same values as a query row, or -1.</summary>
    public int FirstEqual(Query query, int row)
    {
        int offset = row * Columns;
        for (int i = 0; i < Count; i++)
        {
            int j = 0;
            while (j < Columns && query.Values[offset + j] == _values[i * Columns + j])
            {
                j++;
            }

            if (j == Columns)
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>The k nearest fitted rows of every query row ([m, k]), nearest first and by index on ties.</summary>
    public double[] Nearest(Query query, int k, bool excludeSelf, out int[] indices)
    {
        BuildCancellation.ThrowIfRequested();
        var distances = NeighborSearch.Find(query.Rows, query.Count, _rows, Count, Columns, k, excludeSelf, out indices, _metric);
        // The search returns squared Euclidean distances and may add their terms in another order than Between and Fill
        for (int i = 0; i < distances.Length; i++)
        {
            distances[i] = NeighborSearch.Distance(_metric, query.Rows, i / k * Columns, _rows, indices[i] * Columns, Columns);
        }

        return distances;
    }

    /// <summary>
    /// Runs <paramref name="score"/> for every query row with a buffer that holds its distances to the fitted rows.
    /// </summary>
    public double[] Score(Query query, Func<int, double[], double> score)
    {
        var result = new double[query.Count];
        var cancellation = BuildCancellation.Token;
        CpuParallelSettings.ParallelForOrSerial(0, query.Count, (long)query.Count * Count * Columns, i =>
        {
            cancellation.ThrowIfCancellationRequested();
            var distances = ArrayPool<double>.Shared.Rent(Count);
            try
            {
                Fill(query, i, distances);
                result[i] = score(i, distances);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(distances);
            }
        });

        return result;
    }

    /// <summary>
    /// The k entries with the smallest (distance, index), nearest first, among the first <paramref name="count"/>
    /// entries without entry <paramref name="skip"/>.
    /// </summary>
    public static int[] Smallest(double[] distances, int count, int k, int skip)
    {
        var nearest = new int[k];
        int found = 0;
        for (int i = 0; i < count; i++)
        {
            if (i == skip || (found == k && !(distances[i] < distances[nearest[k - 1]])))
            {
                continue;
            }

            int position = found < k ? found++ : k - 1;
            while (position > 0 && distances[nearest[position - 1]] > distances[i])
            {
                nearest[position] = nearest[position - 1];
                position--;
            }

            nearest[position] = i;
        }

        return nearest;
    }

    /// <summary>
    /// Doubles as a vector of the detector's numeric type, infinity as its largest finite value so that thresholds
    /// interpolated between scores stay finite.
    /// </summary>
    public static Vector<T> ToVector<T>(double[] values)
        => AnomalyTensorOps.FromDoubles<T>(values, values.Length).ToVector();

    // Row by row, so that equal rows give equal results wherever they stand.
    private double[] Whiten(double[] values, int count)
    {
        if (_whitening is null)
        {
            return values;
        }

        var result = new double[values.Length];
        for (int i = 0; i < count; i++)
        {
            for (int c = 0; c < Columns; c++)
            {
                double sum = 0.0;
                for (int j = c; j < Columns; j++)
                {
                    sum += values[i * Columns + j] * _whitening[j * Columns + c];
                }

                result[i * Columns + c] = sum;
            }
        }

        return result;
    }
}
