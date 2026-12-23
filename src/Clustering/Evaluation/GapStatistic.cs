using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Gap Statistic for determining the optimal number of clusters.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Gap Statistic compares the within-cluster dispersion of the data to that
/// expected under a null reference distribution (uniform random). The optimal K
/// is where the gap between observed and expected is largest.
/// </para>
/// <para>
/// Gap(k) = E*[log(W_k)] - log(W_k)
/// Where:
/// - W_k = within-cluster sum of squares for k clusters
/// - E*[log(W_k)] = expected value under null reference distribution
/// </para>
/// <para><b>For Beginners:</b> Gap Statistic finds the "right" number of clusters.
///
/// The idea:
/// 1. Cluster the data with k=1, 2, 3, ... clusters
/// 2. For each k, measure how "compact" the clusters are (WCSS)
/// 3. Compare this to what you'd expect from random data
/// 4. The best k is where real data is MUCH better than random
///
/// Think of it like:
/// - "At k=3, my clustering is 10x better than random"
/// - "At k=4, it's only 2x better"
/// - "So k=3 is probably right!"
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class GapStatistic<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _numReferences;
    private readonly int? _randomState;

    /// <summary>
    /// Initializes a new GapStatistic instance.
    /// </summary>
    /// <param name="numReferences">Number of reference datasets to generate. Default is 10.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    public GapStatistic(int numReferences = 10, int? randomState = null)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        if (numReferences < 1) throw new ArgumentOutOfRangeException(nameof(numReferences), "At least one reference dataset is needed.");
        _numReferences = numReferences;
        _randomState = randomState;
    }

    /// <summary>
    /// Computes the Gap Statistic for a range of cluster counts.
    /// </summary>
    /// <param name="data">The data matrix.</param>
    /// <param name="minClusters">Minimum number of clusters to try.</param>
    /// <param name="maxClusters">Maximum number of clusters to try.</param>
    /// <returns>Gap statistic results including optimal K.</returns>
    public GapStatisticResult Compute(Matrix<T> data, int minClusters = 1, int maxClusters = 10)
    {
        int n = data.Rows;
        int d = data.Columns;

        if (minClusters < 1 || maxClusters < minClusters)
        {
            throw new ArgumentException($"The range {minClusters} to {maxClusters} is not a valid range of cluster numbers.");
        }

        // As many clusters as rows leave no dispersion to compare.
        maxClusters = Math.Min(maxClusters, n - 1);
        if (minClusters > maxClusters) throw new ArgumentException($"{n} rows are too few for {minClusters} clusters.", nameof(data));

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Compute data bounds for uniform reference generation
        var engine = AiDotNetEngine.Current;
        var columns = Tensor<T>.FromMatrix(data);
        var minBounds = engine.TensorAmin(columns, new[] { 0 }, false).ToVector();
        var ranges = engine.TensorSubtract(engine.ReduceMax(columns, new[] { 0 }, false), minBounds.AsTensor()).ToVector();

        var kValues = new List<int>();
        var gapValues = new List<double>();
        var sdValues = new List<double>();
        var wkValues = new List<double>();
        var wkbValues = new List<double>();

        for (int k = minClusters; k <= maxClusters; k++)
        {
            // Compute W_k for real data
            double wk = ComputeWCSS(data, k, rand);

            // Compute E*[log(W_k)] from reference datasets
            var refLogWk = new double[_numReferences];

            for (int b = 0; b < _numReferences; b++)
            {
                // [n, d] rand.NextDouble() draws in row-major order (keeps the seeded stream order).
                var uniforms = Matrix<T>.CreateRandom(rand, n, d);
                var refData = GenerateUniformReference(n, d, minBounds, ranges, uniforms);
                double refWk = ComputeWCSS(refData, k, rand);
                refLogWk[b] = Math.Log(refWk);
            }

            // Compute mean and standard deviation
            double meanLogWk = refLogWk.Average();
            double sdLogWk = double.IsInfinity(meanLogWk) ? 0 : ComputeStd(refLogWk);

            // Gap = E*[log(W_k)] - log(W_k)
            // Infinite if the clusters fit the rows exactly, and 0 if all rows are equal.
            double logWk = Math.Log(wk);
            double gap = logWk.Equals(meanLogWk) ? 0 : meanLogWk - logWk;

            // Adjust sd for sampling (multiply by sqrt(1 + 1/B))
            double sk = sdLogWk * Math.Sqrt(1 + 1.0 / _numReferences);

            kValues.Add(k);
            gapValues.Add(gap);
            sdValues.Add(sk);
            wkValues.Add(wk);
            wkbValues.Add(Math.Exp(meanLogWk));
        }

        // Find optimal K using Gap criterion: Gap(k) >= Gap(k+1) - s(k+1)
        // The smallest such k, or the largest k if there is none
        int optimalK = kValues[kValues.Count - 1];
        for (int i = 0; i < kValues.Count - 1; i++)
        {
            if (gapValues[i] >= gapValues[i + 1] - sdValues[i + 1])
            {
                optimalK = kValues[i];
                break;
            }
        }

        return new GapStatisticResult
        {
            OptimalK = optimalK,
            KValues = kValues.ToArray(),
            GapValues = gapValues.ToArray(),
            StandardErrors = sdValues.ToArray(),
            WCSSValues = wkValues.ToArray(),
            ReferenceWCSSValues = wkbValues.ToArray()
        };
    }

    private double ComputeWCSS(Matrix<T> data, int k, Random rand)
    {
        int n = data.Rows;

        if (k >= n)
        {
            return 0; // Each point is its own cluster
        }

        // Use K-Means clustering
        var kmeans = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = k,
            MaxIterations = 100,
            NumInitializations = 3,
            Seed = rand.Next()
        });

        kmeans.Train(data);
        return kmeans.Inertia is { } inertia ? _numOps.ToDouble(inertia) : throw new InvalidOperationException("k-means returned no inertia.");
    }

    /// <summary>
    /// Uniform reference data: min_j + u * range_j per entry, from the caller's [n, d] uniform draws.
    /// </summary>
    private Matrix<T> GenerateUniformReference(int n, int d, Vector<T> minBounds, Vector<T> ranges, Matrix<T> draws)
    {
        var engine = AiDotNetEngine.Current;
        var uniforms = Tensor<T>.FromMatrix(draws);
        var shape = new[] { n, d };
        var scaled = engine.TensorMultiply(
            uniforms, engine.TensorBroadcastTo(Tensor<T>.FromVector(ranges, new[] { 1, d }), shape));
        return engine.TensorAdd(
            engine.TensorBroadcastTo(Tensor<T>.FromVector(minBounds, new[] { 1, d }), shape), scaled).ToMatrix();
    }

    private double ComputeStd(double[] values)
    {
        double mean = values.Average();
        double sumSq = values.Sum(v => (v - mean) * (v - mean));
        return Math.Sqrt(sumSq / values.Length);
    }
}

/// <summary>
/// Results from Gap Statistic analysis.
/// </summary>
public class GapStatisticResult
{
    /// <summary>
    /// The optimal number of clusters based on the Gap criterion.
    /// </summary>
    public int OptimalK { get; set; }

    /// <summary>
    /// The K values tested.
    /// </summary>
    public int[] KValues { get; set; } = Array.Empty<int>();

    /// <summary>
    /// Gap values for each K.
    /// </summary>
    public double[] GapValues { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Standard errors for each Gap value.
    /// </summary>
    public double[] StandardErrors { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Within-cluster sum of squares for each K.
    /// </summary>
    public double[] WCSSValues { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Reference (expected) WCSS values for each K.
    /// </summary>
    public double[] ReferenceWCSSValues { get; set; } = Array.Empty<double>();

    /// <summary>
    /// Gets a summary of the Gap analysis.
    /// </summary>
    public string GetSummary()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"Gap Statistic Analysis - Optimal K: {OptimalK}");
        sb.AppendLine();
        sb.AppendLine("K\tGap\tStd Error\tWCSS");
        sb.AppendLine("---\t---\t---------\t----");

        for (int i = 0; i < KValues.Length; i++)
        {
            string marker = KValues[i] == OptimalK ? " *" : "";
            sb.AppendLine($"{KValues[i]}{marker}\t{GapValues[i]:F4}\t{StandardErrors[i]:F4}\t\t{WCSSValues[i]:F2}");
        }

        return sb.ToString();
    }
}
