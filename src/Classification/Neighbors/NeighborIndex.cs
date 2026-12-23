using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Neighbors;

/// <summary>How the neighbors are found and weighted: what the options of the classifier and the regressor share.</summary>
internal sealed class NeighborSettings
{
    internal int Count { get; set; }

    internal DistanceMetric Metric { get; set; }

    internal double P { get; set; }

    internal KNNAlgorithm Algorithm { get; set; }

    internal int LeafSize { get; set; }

    internal WeightingScheme Weights { get; set; }

    internal double Temperature { get; set; }

    internal double? Bandwidth { get; set; }

    internal INeighborWeighting? Custom { get; set; }

    internal double[]? FeatureWeights { get; set; }

    /// <summary>Checks the settings, and against the training data when its size is given.</summary>
    /// <param name="countName">What the options call the number of neighbors.</param>
    /// <param name="rows">The number of training rows, or null.</param>
    /// <param name="features">The number of features, or null.</param>
    internal void Validate(string countName, int? rows = null, int? features = null)
    {
        if (Count < 1) throw new InvalidOperationException($"{countName} must be at least 1, but is {Count}.");
        if (!Enum.IsDefined(typeof(DistanceMetric), Metric)) throw new InvalidOperationException($"Unknown Metric {Metric}.");
        if (!Enum.IsDefined(typeof(KNNAlgorithm), Algorithm)) throw new InvalidOperationException($"Unknown Algorithm {Algorithm}.");
        if (!Enum.IsDefined(typeof(WeightingScheme), Weights)) throw new InvalidOperationException($"Unknown Weights {Weights}.");
        if (!(P > 0.0) || double.IsInfinity(P))
            throw new InvalidOperationException($"P must be positive and finite, but is {P}. Use the Chebyshev metric for infinity.");
        if (LeafSize < 1) throw new InvalidOperationException($"LeafSize must be at least 1, but is {LeafSize}.");
        if (!(Temperature > 0.0) || double.IsInfinity(Temperature))
            throw new InvalidOperationException($"Temperature must be positive and finite, but is {Temperature}.");
        if (Bandwidth is { } width && (!(width > 0.0) || double.IsInfinity(width)))
            throw new InvalidOperationException($"Bandwidth must be positive and finite, or null, but is {width}.");
        if ((Weights == WeightingScheme.Custom) != (Custom is not null))
        {
            throw new InvalidOperationException(Custom is null
                ? "Weights is Custom, so CustomWeighting must be set. It is not saved with a model; set it again after loading."
                : $"CustomWeighting is set but Weights is {Weights}. Set Weights to Custom to use it.");
        }

        if (Count > rows) throw new InvalidOperationException($"{countName} is {Count}, but there are only {rows} training rows.");
        if (FeatureWeights is null) return;
        if (features is { } columns && FeatureWeights.Length != columns)
            throw new InvalidOperationException($"FeatureWeights has {FeatureWeights.Length} entries for {columns} features.");
        if (FeatureWeights.Any(w => !(w >= 0.0) || double.IsInfinity(w)) || !FeatureWeights.Any(w => w > 0.0))
            throw new InvalidOperationException("FeatureWeights must be finite and zero or more, with at least one above zero.");
    }
}

/// <summary>
/// The training rows of a nearest-neighbor model, ready for searching: the k nearest of each query and how much each counts.
/// </summary>
/// <remarks>
/// A feature weight w enters the distances as sqrt(sum w d^2), sum w |d|, (sum w |d|^p)^(1/p) and max w |d|. That
/// equals the unweighted distance between columns scaled by sqrt(w), w, w^(1/p) and w.
/// </remarks>
internal sealed class NeighborIndex
{
    private readonly double[] _train;
    private readonly int _rows;
    private readonly int _columns;
    private readonly double[]? _scale;
    private readonly double[]? _featureWeights;
    private readonly DistanceMetric _metric;
    private readonly double _p;
    private readonly KNNAlgorithm _algorithm;
    private readonly int _leafSize;
    private NeighborSearch.Tree? _tree;

    /// <param name="train">The training matrix, row-major.</param>
    /// <param name="rows">Its number of rows.</param>
    /// <param name="columns">Its number of columns.</param>
    /// <param name="settings">The metric, the feature weights and the search; the rest may change between searches.</param>
    internal NeighborIndex(double[] train, int rows, int columns, NeighborSettings settings)
    {
        _rows = rows;
        _columns = columns;
        _metric = settings.Metric;
        _p = settings.P;
        _algorithm = settings.Algorithm;
        _leafSize = settings.LeafSize;
        _featureWeights = (double[]?)settings.FeatureWeights?.Clone();
        _scale = _featureWeights is null ? null : Array.ConvertAll(_featureWeights, w => _metric switch
        {
            DistanceMetric.Euclidean or DistanceMetric.Cosine => Math.Sqrt(w),
            DistanceMetric.Minkowski => Math.Pow(w, 1.0 / _p),
            _ => w,
        });
        _train = Prepare(train, rows);
    }

    /// <summary>Whether a search with these settings can use this index.</summary>
    internal bool Fits(NeighborSettings settings)
        => settings.Metric == _metric && settings.P.Equals(_p) && settings.Algorithm == _algorithm && settings.LeafSize == _leafSize
            && (settings.FeatureWeights is null
                ? _featureWeights is null
                : _featureWeights is not null && settings.FeatureWeights.SequenceEqual(_featureWeights));

    // Scales the columns and, for the cosine distance, every row to length one; a row of zeros stays as it is.
    private double[] Prepare(double[] values, int rows)
    {
        if (_scale is null && _metric != DistanceMetric.Cosine) return values;
        var result = new double[values.Length];
        for (int i = 0; i < rows; i++)
        {
            double largest = 0.0, squares = 0.0;
            int at = i * _columns;
            for (int j = 0; j < _columns; j++)
            {
                result[at + j] = values[at + j] * (_scale is null ? 1.0 : _scale[j]);
                largest = Math.Max(largest, Math.Abs(result[at + j]));
            }

            if (_metric != DistanceMetric.Cosine || largest == 0.0) continue;
            for (int j = 0; j < _columns; j++)
            {
                result[at + j] /= largest;
                squares += result[at + j] * result[at + j];
            }

            double norm = Math.Sqrt(squares);
            for (int j = 0; j < _columns; j++) result[at + j] /= norm;
        }

        return result;
    }

    /// <summary>The nearest training rows of every query, nearest first, and their weights: [queries, neighbors], row-major.</summary>
    internal (int[] Indices, double[] Weights) Find(double[] queries, int rows, NeighborSettings settings)
    {
        int count = settings.Count;
        // The kernels that adapt their width to the data need the distance to the first row that is not a neighbor.
        bool adapts = settings.Bandwidth is null && settings.Weights is >= WeightingScheme.Gaussian and <= WeightingScheme.Cosine;
        int found = adapts && count < _rows ? count + 1 : count;
        var near = new int[rows * found];
        var distances = new double[near.Length];
        queries = Prepare(queries, rows);
        if (NeighborSearch.UseTree(_algorithm, _metric, _p, _rows, _columns, count))
        {
            _tree ??= new NeighborSearch.Tree(
                _train, _rows, _columns, _leafSize, _algorithm == KNNAlgorithm.BallTree, _metric, _p);
            _tree.Nearest(queries, rows, found, near, distances);
        }
        else
        {
            NeighborSearch.Nearest(queries, rows, _train, _rows, _columns, found, _metric, _p, near, distances);
        }

        var indices = new int[rows * count];
        var weights = new double[indices.Length];
        var own = new double[count];
        for (int i = 0; i < rows; i++)
        {
            Array.Copy(near, i * found, indices, i * count, count);
            Array.Copy(distances, i * found, own, 0, count);
            Weigh(own, distances[i * found + found - 1], settings).CopyTo(weights, i * count);
        }

        return (indices, weights);
    }

    /// <summary>The weights of one query's neighbors.</summary>
    /// <param name="distances">Their distances, nearest first.</param>
    /// <param name="next">The distance to the next row, or to the last neighbor when there is none.</param>
    /// <param name="settings">The weighting.</param>
    /// <remarks>
    /// Without a bandwidth the kernels are those of Hechenbichler and Schliep (2004) as in the R package kknn: the distance
    /// to the first row that is not a neighbor is the width, and a relative distance is kept a millionth away from 0 and 1.
    /// </remarks>
    internal static double[] Weigh(double[] distances, double next, NeighborSettings settings)
    {
        int count = distances.Length;
        var weights = new double[count];
        switch (settings.Weights)
        {
            case WeightingScheme.Uniform:
                for (int j = 0; j < count; j++) weights[j] = 1.0;
                return weights;

            case WeightingScheme.Distance:
                // Rows at distance zero count alone. Otherwise 1 / distance, times the smallest distance, which cancels.
                for (int j = 0; j < count; j++)
                {
                    weights[j] = distances[0] == 0.0 ? (distances[j] == 0.0 ? 1.0 : 0.0) : distances[0] / distances[j];
                }

                return weights;

            case WeightingScheme.Softmax:
                for (int j = 0; j < count; j++) weights[j] = Math.Exp((distances[0] - distances[j]) / settings.Temperature);
                return weights;

            case WeightingScheme.Rank:
                // The nearest of k counts k, the farthest 1; equal distances share the mean of their ranks.
                for (int from = 0; from < count;)
                {
                    int to = from + 1;
                    while (to < count && distances[to] == distances[from]) to++;
                    for (int j = from; j < to; j++) weights[j] = count + 1 - (from + 1 + to) / 2.0;
                    from = to;
                }

                return weights;

            case WeightingScheme.Custom:
                return CustomWeights(distances, settings);
        }

        double width = settings.Bandwidth ?? Math.Max(next, 1e-6);
        double steepness = settings.Bandwidth is null ? StatisticalSpecialFunctions.InverseNormal(1.0 - 0.5 / (count + 1)) : 1.0;
        double Relative(int j)
        {
            double relative = distances[j] / width;
            return settings.Bandwidth is null ? Math.Min(Math.Max(relative, 1e-6), 1.0 - 1e-6) : relative;
        }

        if (settings.Weights == WeightingScheme.Gaussian)
        {
            // Relative to the nearest neighbor, so that they cannot all round to zero.
            double first = Relative(0) * steepness;
            for (int j = 0; j < count; j++)
            {
                double z = Relative(j) * steepness;
                weights[j] = Math.Exp(0.5 * (first - z) * (first + z));
            }

            return weights;
        }

        for (int j = 0; j < count; j++)
        {
            double u = Relative(j);
            if (u >= 1.0) continue;
            double rest = 1.0 - u * u;
            weights[j] = settings.Weights switch
            {
                WeightingScheme.Triangular => 1.0 - u,
                WeightingScheme.Epanechnikov => rest,
                WeightingScheme.Biweight => rest * rest,
                WeightingScheme.Triweight => rest * rest * rest,
                WeightingScheme.Tricube => Math.Pow(1.0 - u * u * u, 3.0),
                WeightingScheme.Cosine => Math.Cos(0.5 * Math.PI * u),
                _ => throw new InvalidOperationException($"Unknown weighting {settings.Weights}."),
            };
        }

        // Every neighbor is farther away than the bandwidth: the nearest decide.
        if (weights[0] == 0.0)
        {
            for (int j = 0; j < count; j++) weights[j] = distances[j] == distances[0] ? 1.0 : 0.0;
        }

        return weights;
    }

    private static double[] CustomWeights(double[] distances, NeighborSettings settings)
    {
        var custom = settings.Custom ?? throw new InvalidOperationException("CustomWeighting is not set.");
        double[]? weights = custom.GetWeights((double[])distances.Clone());
        if (weights is null || weights.Length != distances.Length)
        {
            throw new InvalidOperationException(
                $"CustomWeighting returned {weights?.Length ?? 0} weights for {distances.Length} neighbors.");
        }

        if (weights.Any(w => !(w >= 0.0) || double.IsInfinity(w)) || !weights.Any(w => w > 0.0))
        {
            throw new InvalidOperationException("CustomWeighting must return finite weights of zero or more, at least one above zero.");
        }

        return weights;
    }
}
