using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Computes the Dunn Index for cluster validity assessment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Dunn Index is the ratio of the minimum inter-cluster distance to the
/// maximum intra-cluster distance. Higher values indicate better clustering.
/// </para>
/// <para>
/// Formula: D = min(d(C_i, C_j)) / max(diam(C_k))
/// where:
/// - d(C_i, C_j) = minimum distance between points in different clusters
/// - diam(C_k) = maximum distance between points within a cluster
/// </para>
/// <para><b>For Beginners:</b> The Dunn Index asks two questions:
///
/// 1. How far apart are different clusters? (larger = better)
/// 2. How spread out is each cluster? (smaller = better)
///
/// A good clustering has:
/// - Large gaps between clusters
/// - Tight, compact clusters
///
/// The Dunn Index is the ratio: (smallest gap) / (largest spread)
/// - Higher values = better clustering
/// - Maximum when clusters are tight and well-separated
///
/// Limitations:
/// - Sensitive to outliers (a single far point increases diameter)
/// - Computationally expensive for large datasets (O(n²))
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class DunnIndex<T> : IClusterMetric<T>
{
    /// <inheritdoc />
    public string Name => "Dunn Index";

    /// <inheritdoc />
    public bool HigherIsBetter => true;

    /// <inheritdoc />
    public double Compute(Matrix<T> data, Vector<T> labels)
    {
        var ids = ClusteringTensorOps.ToIntArray(labels);
        var members = Enumerable.Range(0, data.Rows).Where(i => ids[i] >= 0).ToArray(); // noise is left out
        if (members.Select(i => ids[i]).Distinct().Count() < 2) return double.NaN; // not defined for fewer than two clusters

        // The smallest squared distance between clusters, and the largest within one
        var rows = HostDoubles.Of(data);
        int d = data.Columns;
        double between = double.PositiveInfinity, within = 0;
        var gate = new object();
        Parallel.For(0, members.Length, () => (Between: double.PositiveInfinity, Within: 0.0), (a, _, local) =>
        {
            int i = members[a];
            for (int b = a + 1; b < members.Length; b++)
            {
                int j = members[b];
                double sum = 0;
                for (int column = 0; column < d; column++)
                {
                    double difference = rows[i * d + column] - rows[j * d + column];
                    sum += difference * difference;
                }

                if (ids[i] == ids[j]) local.Within = Math.Max(local.Within, sum);
                else local.Between = Math.Min(local.Between, sum);
            }

            return local;
        }, local =>
        {
            lock (gate)
            {
                between = Math.Min(between, local.Between);
                within = Math.Max(within, local.Within);
            }
        });

        // Every cluster is one point
        if (within == 0) return between > 0 ? double.PositiveInfinity : double.NaN;
        return Math.Sqrt(between) / Math.Sqrt(within); // the roots first: the ratio of the squares can overflow
    }
}
