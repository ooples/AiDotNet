using AiDotNet.Tensors.Helpers;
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
        var edges = new double[d][];
        var scores = new double[d][];
        CpuParallelSettings.ParallelForOrSerial(0, d, (long)n * d * (_nBins > 0 ? 4 : 32), j =>
        {
            var column = new double[n];
            double low = double.PositiveInfinity;
            double high = double.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                double value = values[i * d + j];
                column[i] = value;
                if (value < low) low = value;
                if (value > high) high = value;
            }

            int bins = _nBins;
            int[] counts;
            if (bins > 0)
            {
                edges[j] = Edges(low, high, bins);
                counts = Histogram(column, edges[j]);
            }
            else
            {
                // Sorting costs more than one count, but makes each of the many counts of the search cheap
                Array.Sort(column);
                bins = ChooseBins(column);
                edges[j] = Edges(low, high, bins);
                counts = SortedHistogram(column, edges[j]);
            }

            scores[j] = new double[bins];
            for (int b = 0; b < bins; b++)
            {
                double density = counts[b] / (n * (edges[j][b + 1] - edges[j][b]));
                scores[j][b] = -Math.Log(density + _alpha) / Math.Log(2.0);
            }
        });

        _binCounts = scores.Select(s => s.Length).ToArray();
        _binEdges = edges.SelectMany(e => e).ToArray();
        _binScores = scores.SelectMany(s => s).ToArray();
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
        var firstBins = new int[d];
        var rarest = new double[d];
        var binsPerUnit = new double[d];
        for (int j = 0, first = 0; j < d; first += binCounts[j], j++)
        {
            firstBins[j] = first;
            rarest[j] = double.NegativeInfinity;
            // Bins are equally wide, so the bin follows from the value up to rounding, which the edges then correct
            binsPerUnit[j] = binCounts[j] / (edges[first + j + binCounts[j]] - edges[first + j]);
            for (int b = 0; b < binCounts[j]; b++) rarest[j] = Math.Max(rarest[j], scores[first + b]);
        }

        var totals = new double[n];
        CpuParallelSettings.ParallelForOrSerial(0, n, (long)n * d * 4, i =>
        {
            double total = 0.0;
            for (int j = 0; j < d; j++)
            {
                double value = values[i * d + j];
                int first = firstBins[j];
                int firstEdge = first + j;
                int last = binCounts[j] - 1;
                double low = edges[firstEdge];
                double high = edges[firstEdge + last + 1];
                if (value <= low)
                {
                    double width = edges[firstEdge + 1] - low;
                    total += low - value <= width * _tolerance ? scores[first] : rarest[j];
                }
                else if (value > high)
                {
                    double width = high - edges[firstEdge + last];
                    total += value - high <= width * _tolerance ? scores[first + last] : rarest[j];
                }
                else
                {
                    // PyOD scores with np.digitize(right=True): bin b holds edges[b] < value <= edges[b + 1]
                    int bin = Math.Max(0, Math.Min(last, (int)((value - low) * binsPerUnit[j])));
                    while (value <= edges[firstEdge + bin]) bin--;
                    while (value > edges[firstEdge + bin + 1]) bin++;
                    total += scores[first + bin];
                }
            }

            totals[i] = total;
        });
        return RowDistances.ToVector<T>(totals);
    }

    // numpy.histogram_bin_edges for a number of bins: a constant column gets a range of 1 around its value.
    private static double[] Edges(double low, double high, int bins)
    {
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
        for (int b = 0; b < bins; b++)
        {
            double width = edges[b + 1] - edges[b];
            if (!(width > 0.0) || double.IsInfinity(width))
            {
                throw new ArgumentException("A feature's range is too narrow or too wide to divide into bins. Rescale it.");
            }
        }

        return edges;
    }

    // numpy.histogram: bin b holds edges[b] <= value < edges[b + 1], and the last bin also its right edge.
    private static int[] Histogram(double[] column, double[] edges)
    {
        int last = edges.Length - 2;
        var counts = new int[last + 1];
        double low = edges[0];
        double binsPerUnit = counts.Length / (edges[last + 1] - low);
        foreach (double value in column)
        {
            // Bins are equally wide, so the bin follows from the value up to rounding, which the edges then correct
            int bin = Math.Max(0, Math.Min(last, (int)((value - low) * binsPerUnit)));
            while (value < edges[bin]) bin--;
            while (bin < last && value >= edges[bin + 1]) bin++;
            counts[bin]++;
        }

        return counts;
    }

    // The same for a sorted column, where a binary search per edge replaces a look at every value.
    private static int[] SortedHistogram(double[] sorted, double[] edges)
    {
        var counts = new int[edges.Length - 1];
        int start = 0;
        for (int b = 0; b < counts.Length - 1; b++)
        {
            int low = start;
            int high = sorted.Length;
            while (low < high)
            {
                int middle = low + (high - low) / 2;
                if (sorted[middle] < edges[b + 1]) low = middle + 1;
                else high = middle;
            }

            counts[b] = low - start;
            start = low;
        }

        counts[counts.Length - 1] = sorted.Length - start;
        return counts;
    }

    // PyOD's get_optimal_n_bins (Birge and Rozenblac 2006): the first maximum of the penalized likelihood over
    // 1 .. max(2, floor(sqrt(n))) - 1 bins. PyOD sums the penalty once per bin, which is kept here.
    private static int ChooseBins(double[] sorted)
    {
        int n = sorted.Length;
        int upper = Math.Max(2, (int)Math.Sqrt(n));
        int best = 1;
        double bestValue = double.NegativeInfinity;
        for (int bins = 1; bins < upper; bins++)
        {
            double penalty = bins - 1 + Math.Pow(Math.Log(bins), 2.5);
            double value = 0.0;
            foreach (int count in SortedHistogram(sorted, Edges(sorted[0], sorted[n - 1], bins)))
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
