using AiDotNet.Clustering.Base;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// The table of rows per true class and predicted cluster, and the measures of agreement that follow from it. The special
/// cases (one cluster, no pairs) are those of scikit-learn. Entropies are in nats.
/// </summary>
internal sealed class LabelAgreement
{
    private readonly Dictionary<(int True, int Predicted), int> _cells = new();
    private readonly Dictionary<int, int> _true = new();
    private readonly Dictionary<int, int> _predicted = new();

    private LabelAgreement(int[] trueLabels, int[] predictedLabels)
    {
        Rows = trueLabels.Length;
        for (int i = 0; i < Rows; i++)
        {
            var cell = (trueLabels[i], predictedLabels[i]);
            _cells[cell] = _cells.TryGetValue(cell, out int both) ? both + 1 : 1;
            _true[cell.Item1] = _true.TryGetValue(cell.Item1, out int inClass) ? inClass + 1 : 1;
            _predicted[cell.Item2] = _predicted.TryGetValue(cell.Item2, out int inCluster) ? inCluster + 1 : 1;
        }

        // Pairs of rows that are together in both, only in the true classes, only in the clusters, and in neither.
        long together = _cells.Values.Sum(PairsOf), inTrue = _true.Values.Sum(PairsOf), inPredicted = _predicted.Values.Sum(PairsOf);
        Pairs = (together, inTrue - together, inPredicted - together, PairsOf(Rows) - inTrue - inPredicted + together);
    }

    public static LabelAgreement Of<T>(Vector<T> trueLabels, Vector<T> predictedLabels)
        => trueLabels.Length == predictedLabels.Length
            ? new LabelAgreement(ClusteringTensorOps.ToIntArray(trueLabels), ClusteringTensorOps.ToIntArray(predictedLabels))
            : throw new ArgumentException($"The label vectors have different lengths ({trueLabels.Length} and {predictedLabels.Length}).");

    public int Rows { get; }

    public (long Both, long TrueOnly, long PredictedOnly, long Neither) Pairs { get; }

    public IEnumerable<int> TrueSizes => _true.Values;

    public IEnumerable<int> PredictedSizes => _predicted.Values;

    public double TrueEntropy => Entropy(_true.Values);

    public double PredictedEntropy => Entropy(_predicted.Values);

    /// <summary>One class and one cluster, or no rows: the entropies are 0, and the labels agree.</summary>
    public bool IsTrivial => _true.Count <= 1 && _predicted.Count <= 1;

    public double MutualInformation => Math.Max(0, _cells.Sum(cell =>
        (double)cell.Value / Rows * Math.Log((double)cell.Value * Rows / ((double)_true[cell.Key.True] * _predicted[cell.Key.Predicted]))));

    public double Homogeneity => _true.Count > 1 ? MutualInformation / TrueEntropy : 1;

    public double Completeness => _predicted.Count > 1 ? MutualInformation / PredictedEntropy : 1;

    public double AdjustedRand
    {
        get
        {
            var (both, trueOnly, predictedOnly, neither) = Pairs;
            if (trueOnly == 0 && predictedOnly == 0) return 1;
            double a = both, b = trueOnly, c = predictedOnly, d = neither;
            return 2 * (a * d - b * c) / ((a + b) * (b + d) + (a + c) * (c + d));
        }
    }

    private static long PairsOf(int count) => (long)count * (count - 1) / 2;

    private double Entropy(IEnumerable<int> sizes) => -sizes.Sum(size => (double)size / Rows * Math.Log((double)size / Rows));
}
