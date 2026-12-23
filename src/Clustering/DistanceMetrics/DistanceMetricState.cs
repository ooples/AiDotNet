using System.Globalization;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Models;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// Saves a clusterer's distance metric with its fitted state, so a model loaded into an instance that was built with
/// another metric (a default one, usually) still measures by the metric it was trained with.
/// </summary>
/// <remarks>
/// The built-in metrics are rebuilt from their name and parameters. A caller's own metric cannot be, so loading checks
/// that the instance was built with a metric of the same type and otherwise throws, instead of predicting by another one.
/// </remarks>
internal static class DistanceMetricState
{
    private const char Separator = '|';

    /// <summary>Declares the metric of <paramref name="options"/>.</summary>
    /// <param name="state">The registry to declare into.</param>
    /// <param name="options">The options that hold the metric.</param>
    /// <param name="warn">
    /// Told when a file has no entry for the metric and the instance has none set either. Most clusterers left it out
    /// before; which metric they were trained with is then unknown. Null if the model does not use a metric.
    /// </param>
    public static void Declare<T>(ModelStateRegistry<T> state, Func<ClusteringOptions<T>> options, Action<string>? warn = null)
    {
        state.DeclareString(
            "DistanceMetric",
            () => Describe(options().DistanceMetric),
            description => options().DistanceMetric = Restore(description, options().DistanceMetric));
        if (warn is null) return;
        state.ResetWhenAbsent("DistanceMetric", () =>
        {
            if (options().DistanceMetric is not null) return;
            warn("This file does not say which distance metric the model was trained with, so it predicts with the Euclidean " +
                "distance. If it was trained with another one, create the model with that DistanceMetric in its options before " +
                "loading, or train it again.");
        });
    }

    internal static string? Describe<T>(IDistanceMetric<T>? metric)
    {
        if (metric is null) return null;
        var type = metric.GetType();
        if (type == typeof(EuclideanDistance<T>)) return "Euclidean";
        if (type == typeof(ManhattanDistance<T>)) return "Manhattan";
        if (type == typeof(ChebyshevDistance<T>)) return "Chebyshev";
        if (type == typeof(CosineDistance<T>)) return "Cosine";
        if (type == typeof(MinkowskiDistance<T>) && metric is MinkowskiDistance<T> minkowski)
        {
            return "Minkowski" + Separator + minkowski.P.ToString("R", CultureInfo.InvariantCulture);
        }

        if (type == typeof(MahalanobisDistance<T>) && metric is MahalanobisDistance<T> mahalanobis)
        {
            if (mahalanobis.InverseCovarianceMatrix is not { } inverse) return "Mahalanobis";
            var parts = new List<string> { "Mahalanobis", inverse.Rows.ToString(CultureInfo.InvariantCulture) };
            parts.AddRange(HostDoubles.Of(inverse).Select(value => value.ToString("R", CultureInfo.InvariantCulture)));

            return string.Join(Separator.ToString(), parts);
        }

        return "Custom" + Separator + type.FullName;
    }

    internal static IDistanceMetric<T>? Restore<T>(string? description, IDistanceMetric<T>? current)
    {
        if (description is null) return null;
        var parts = description.Split(Separator);
        switch (parts[0])
        {
            case "Euclidean": return new EuclideanDistance<T>();
            case "Manhattan": return new ManhattanDistance<T>();
            case "Chebyshev": return new ChebyshevDistance<T>();
            case "Cosine": return new CosineDistance<T>();
            case "Minkowski": return new MinkowskiDistance<T>(double.Parse(parts[1], CultureInfo.InvariantCulture));
            case "Mahalanobis" when parts.Length == 1: return new MahalanobisDistance<T>();
            case "Mahalanobis":
            {
                int size = int.Parse(parts[1], CultureInfo.InvariantCulture);
                var inverse = parts.Skip(2).Select(part => double.Parse(part, CultureInfo.InvariantCulture)).ToArray();
                return new MahalanobisDistance<T>(HostDoubles.ToMatrix<T>(inverse, size, size));
            }

            default:
                if (description == Describe(current)) return current;
                throw new InvalidOperationException(
                    $"The saved model was trained with the custom distance metric '{description.Substring(parts[0].Length + 1)}', "
                    + "which cannot be rebuilt from the file. Load it into an instance whose options set DistanceMetric to that metric.");
        }
    }
}
