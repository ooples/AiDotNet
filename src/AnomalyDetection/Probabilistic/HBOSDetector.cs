using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Probabilistic;

/// <summary>
/// Detects anomalies with one histogram per feature (HBOS, the histogram-based outlier score).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> HBOS counts how common each value is, feature by feature, using histograms. A row whose
/// values fall in rare bars gets a high score. It looks at each feature on its own, which makes it one of the fastest
/// detectors, but it cannot see that an unusual combination of ordinary values is odd.
/// </para>
/// <para>
/// The score is the sum over the features of -log2(density + alpha), as in PyOD. A value outside the histogram but
/// within <c>tolerance</c> bin widths of its edge takes the density of the edge bin; farther out it takes the
/// smallest density of the feature.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Histogram-based Outlier Score (HBOS): A fast Unsupervised Anomaly Detection Algorithm", "https://www.goldiges.de/publications/HBOS-KI-2012.pdf", Year = 2012, Authors = "Markus Goldstein, Andreas Dengel")]
public partial class HBOSDetector<T> : AnomalyDetectorBase<T>
{
    // 0 bins means the number is chosen per feature
    private readonly int _nBins;
    private readonly double _alpha;
    private readonly double _tolerance;

    // The bin edges of all features end to end, and -log2(density + alpha) of every bin. Feature j has
    // _binCounts[j] bins and one more edge than bins.
    private int[]? _binCounts;
    private double[]? _binEdges;
    private double[]? _binScores;

    /// <summary>Gets the number of bins per feature, or null when it is chosen from the data.</summary>
    public int? NBins => _nBins > 0 ? _nBins : null;

    /// <summary>Gets the value added to every density before the logarithm.</summary>
    public double Alpha => _alpha;

    /// <summary>Gets how far outside the histogram, in bin widths, a value still counts as in the edge bin.</summary>
    public double Tolerance => _tolerance;

    /// <summary>
    /// Creates a new HBOS anomaly detector.
    /// </summary>
    /// <param name="nBins">
    /// Number of equal-width bins per feature, at least 2. Default is 10. Null chooses it per feature with the
    /// Birge-Rozenblac rule.
    /// </param>
    /// <param name="alpha">Added to every density so that an empty bin has a finite score. Default is 0.1.</param>
    /// <param name="tolerance">
    /// How far outside the histogram, in bin widths, a value still counts as in the edge bin. Default is 0.5.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Not used by the method, which has no randomness. Default is 42.</param>
    public HBOSDetector(int? nBins = 10, double alpha = 0.1, double tolerance = 0.5, double contamination = 0.1,
        int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (nBins is int bins && bins < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(nBins), "NBins must be at least 2, or null to choose it.");
        }

        if (!(alpha > 0.0 && alpha < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be between 0 and 1. Default is 0.1.");
        }

        if (!(tolerance > 0.0 && tolerance < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance must be between 0 and 1. Default is 0.5.");
        }

        _nBins = nBins ?? 0;
        _alpha = alpha;
        _tolerance = tolerance;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var binCounts = new int[d];
        var allEdges = new List<double>();
        var allScores = new List<double>();
        var column = new double[n];
        for (int j = 0; j < d; j++)
        {
            for (int i = 0; i < n; i++)
            {
                column[i] = values[i * d + j];
            }

            int bins = _nBins > 0 ? _nBins : ChooseBins(column);
            var edges = Edges(column, bins);
            var counts = Histogram(column, edges);
            binCounts[j] = bins;
            allEdges.AddRange(edges);
            for (int b = 0; b < bins; b++)
            {
                double density = counts[b] / (n * (edges[b + 1] - edges[b]));
                allScores.Add(-Math.Log(density + _alpha) / Math.Log(2.0));
            }
        }

        _binCounts = binCounts;
        _binEdges = allEdges.ToArray();
        _binScores = allScores.ToArray();
        SetThresholdFromContamination(Score(values, n));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        var binCounts = _binCounts ?? throw new InvalidOperationException("Model not properly fitted.");
        if (X.Columns != binCounts.Length)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {binCounts.Length} features.", nameof(X));
        }

        return Score(AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), X.Rows);
    }

    private Vector<T> Score(double[] values, int n)
    {
        var binCounts = _binCounts ?? throw new InvalidOperationException("Model not properly fitted.");
        var edges = _binEdges ?? throw new InvalidOperationException("Model not properly fitted.");
        var scores = _binScores ?? throw new InvalidOperationException("Model not properly fitted.");
        int d = binCounts.Length;
        var totals = new double[n];
        int firstBin = 0;
        for (int j = 0; j < d; j++)
        {
            int bins = binCounts[j];
            int firstEdge = firstBin + j;
            int lastEdge = firstEdge + bins;
            double rarest = double.NegativeInfinity;
            for (int b = 0; b < bins; b++)
            {
                rarest = Math.Max(rarest, scores[firstBin + b]);
            }

            for (int i = 0; i < n; i++)
            {
                double value = values[i * d + j];
                double score;
                if (value <= edges[firstEdge])
                {
                    double width = edges[firstEdge + 1] - edges[firstEdge];
                    score = edges[firstEdge] - value <= width * _tolerance ? scores[firstBin] : rarest;
                }
                else if (value > edges[lastEdge])
                {
                    double width = edges[lastEdge] - edges[lastEdge - 1];
                    score = value - edges[lastEdge] <= width * _tolerance ? scores[firstBin + bins - 1] : rarest;
                }
                else
                {
                    // PyOD scores with np.digitize(right=True): bin b holds edges[b] < value <= edges[b + 1]
                    int low = 0;
                    int high = bins - 1;
                    while (low < high)
                    {
                        int middle = (low + high) / 2;
                        if (value <= edges[firstEdge + middle + 1]) high = middle;
                        else low = middle + 1;
                    }

                    score = scores[firstBin + low];
                }

                totals[i] += score;
            }

            firstBin += bins;
        }

        var result = new T[n];
        for (int i = 0; i < n; i++)
        {
            result[i] = NumOps.FromDouble(totals[i]);
        }

        return new Vector<T>(result);
    }

    // numpy.histogram_bin_edges for a number of bins: a constant column gets a range of 1 around its value.
    private static double[] Edges(double[] column, int bins)
    {
        double low = column.Min();
        double high = column.Max();
        if (low == high)
        {
            low -= 0.5;
            high += 0.5;
        }

        double step = (high - low) / bins;
        var edges = new double[bins + 1];
        for (int b = 0; b < bins; b++)
        {
            edges[b] = low + b * step;
        }

        edges[bins] = high;
        if (!(edges[1] > edges[0]) || double.IsInfinity(step))
        {
            throw new ArgumentException("A feature's range is too narrow or too wide to divide into bins. Rescale it.");
        }

        return edges;
    }

    // numpy.histogram: bin b holds edges[b] <= value < edges[b + 1], and the last bin also its right edge.
    private static int[] Histogram(double[] column, double[] edges)
    {
        var counts = new int[edges.Length - 1];
        foreach (double value in column)
        {
            int low = 0;
            int high = counts.Length - 1;
            while (low < high)
            {
                int middle = (low + high + 1) / 2;
                if (value >= edges[middle]) low = middle;
                else high = middle - 1;
            }

            counts[low]++;
        }

        return counts;
    }

    // PyOD's get_optimal_n_bins (Birge and Rozenblac 2006): the first maximum of the penalized likelihood over
    // 1 .. max(2, floor(sqrt(n))) - 1 bins. PyOD sums the penalty once per bin, which is kept here.
    private static int ChooseBins(double[] column)
    {
        int n = column.Length;
        int upper = Math.Max(2, (int)Math.Sqrt(n));
        int best = 1;
        double bestValue = double.NegativeInfinity;
        for (int bins = 1; bins < upper; bins++)
        {
            double penalty = bins - 1 + Math.Pow(Math.Log(bins), 2.5);
            double value = 0.0;
            foreach (int count in Histogram(column, Edges(column, bins)))
            {
                value += count * Math.Log((double)bins * count / n + 1.0) - penalty;
            }

            if (value > bestValue)
            {
                bestValue = value;
                best = bins;
            }
        }

        return best;
    }
}
