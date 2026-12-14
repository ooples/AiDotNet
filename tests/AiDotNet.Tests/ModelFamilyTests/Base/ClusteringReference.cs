using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// One reference partition from ModelFamilyTests/Clustering/ReferenceData/clustering_reference.json, written by
/// scripts/reference-fixtures/clustering.py (issue #2809).
/// </summary>
public sealed class ClusteringReferenceCase
{
    internal ClusteringReferenceCase(string key, JObject json, Matrix<double> data)
    {
        Key = key;
        Reference = (string?)json["reference"] ?? string.Empty;
        Kind = (string?)json["kind"] ?? string.Empty;
        Labels = (json["labels"] as JArray ?? new JArray()).Select(v => (int)v).ToArray();
        MaxMismatchedRows = (int?)json["maxMismatchedRows"] ?? 0;
        Spread = (json["spread"] as JArray ?? new JArray()).Select(v => (int)v).ToArray();
        PerSeed = (json["perSeed"] as JArray ?? new JArray()).Select(v => (double)v).ToArray();
        Data = data;
        Json = json;
    }

    /// <summary>The case name (the model type name, or the model type name and a variant).</summary>
    public string Key { get; }

    /// <summary>The reference call the labels come from, as the per-model test class declares it.</summary>
    public string Reference { get; }

    /// <summary>
    /// "deterministic" (labels must match exactly), "deterministic up to distance ties" (at most
    /// <see cref="MaxMismatchedRows"/>) or "randomized" (checked with <see cref="Reference.SeedDistribution"/>).
    /// </summary>
    public string Kind { get; }

    /// <summary>True for a randomized reference, checked by the distribution of mismatches over seeds 0..9.</summary>
    public bool IsRandomized => Kind == "randomized";

    /// <summary>Reference label of every row; -1 is noise.</summary>
    public int[] Labels { get; }

    /// <summary>
    /// The most rows a deterministic case may differ by: 0, or the stated distance-tie allowance. Not used for a
    /// randomized case.
    /// </summary>
    public int MaxMismatchedRows { get; }

    /// <summary>
    /// For a deterministic case with an allowance (distance ties): the rows each alternative tie order differs from
    /// <see cref="Labels"/> by. Empty for a randomized case.
    /// </summary>
    public int[] Spread { get; }

    /// <summary>
    /// For a randomized case: the rows each reference seed 1..50 differs from <see cref="Labels"/> (the seed-0
    /// anchor) by; see <see cref="Reference.SeedDistribution"/> for the statistic.
    /// </summary>
    public double[] PerSeed { get; }

    /// <summary>The rows the reference clustered.</summary>
    public Matrix<double> Data { get; }

    /// <summary>The raw case, for case-specific inputs (seeds, constraints).</summary>
    public JObject Json { get; }
}

/// <summary>Loads the clustering reference fixture and compares partitions with it.</summary>
public static class ClusteringReference
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Clustering", "ReferenceData", "clustering_reference.json"))));

    /// <summary>Every case key in the fixture.</summary>
    public static IReadOnlyCollection<string> CaseKeys =>
        ((JObject?)Fixture.Value["cases"] ?? new JObject()).Properties().Select(p => p.Name).ToArray();

    /// <summary>The case named <paramref name="key"/>.</summary>
    public static ClusteringReferenceCase Load(string key)
    {
        var cases = (JObject?)Fixture.Value["cases"] ?? new JObject();
        var json = cases[key] as JObject
            ?? throw new KeyNotFoundException($"clustering_reference.json has no case '{key}'.");
        string dataset = (string?)json["dataset"] ?? string.Empty;
        var rows = (Fixture.Value["datasets"]?[dataset] as JArray)
            ?? throw new KeyNotFoundException($"clustering_reference.json has no dataset '{dataset}'.");
        int columns = ((JArray)rows[0]).Count;
        var data = new Matrix<double>(rows.Count, columns);
        for (int i = 0; i < rows.Count; i++)
        {
            var row = (JArray)rows[i];
            for (int j = 0; j < columns; j++)
            {
                data[i, j] = (double)row[j];
            }
        }

        return new ClusteringReferenceCase(key, json, data);
    }

    /// <summary>
    /// Rows in a different cluster than the reference under the best one-to-one renaming of cluster ids (Hungarian
    /// matching on the contingency table). Noise (any negative label) is a label of its own that maps only to noise.
    /// </summary>
    public static int MismatchedRows(int[] reference, int[] labels)
    {
        if (reference.Length != labels.Length)
        {
            throw new ArgumentException($"{labels.Length} labels for {reference.Length} reference rows.");
        }

        int matched = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            if (reference[i] < 0 && labels[i] < 0) matched++;
        }

        var referenceIds = reference.Where(v => v >= 0).Distinct().OrderBy(v => v).ToArray();
        var ids = labels.Where(v => v >= 0).Distinct().OrderBy(v => v).ToArray();
        if (referenceIds.Length > 0 && ids.Length > 0)
        {
            var row = referenceIds.Select((v, i) => (v, i)).ToDictionary(p => p.v, p => p.i);
            var column = ids.Select((v, i) => (v, i)).ToDictionary(p => p.v, p => p.i);
            var table = new int[referenceIds.Length, ids.Length];
            for (int i = 0; i < reference.Length; i++)
            {
                if (reference[i] >= 0 && labels[i] >= 0) table[row[reference[i]], column[labels[i]]]++;
            }

            matched += MaximumMatching(table);
        }

        return reference.Length - matched;
    }

    /// <summary>The largest total of a one-to-one assignment of rows to columns (Hungarian algorithm).</summary>
    private static int MaximumMatching(int[,] table)
    {
        int rows = table.GetLength(0), columns = table.GetLength(1), size = Math.Max(rows, columns);
        int max = 0;
        foreach (int count in table) max = Math.Max(max, count);

        // Minimize max - table on a square matrix padded with max (unmatched rows and columns gain nothing)
        var cost = new long[size + 1, size + 1];
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                cost[i + 1, j + 1] = i < rows && j < columns ? max - table[i, j] : max;

        var u = new long[size + 1];
        var v = new long[size + 1];
        var match = new int[size + 1];
        var way = new int[size + 1];
        for (int i = 1; i <= size; i++)
        {
            match[0] = i;
            int j0 = 0;
            var minimum = Enumerable.Repeat(long.MaxValue, size + 1).ToArray();
            var used = new bool[size + 1];
            do
            {
                used[j0] = true;
                int i0 = match[j0], j1 = 0;
                long delta = long.MaxValue;
                for (int j = 1; j <= size; j++)
                {
                    if (used[j]) continue;
                    long current = cost[i0, j] - u[i0] - v[j];
                    if (current < minimum[j])
                    {
                        minimum[j] = current;
                        way[j] = j0;
                    }

                    if (minimum[j] < delta)
                    {
                        delta = minimum[j];
                        j1 = j;
                    }
                }

                for (int j = 0; j <= size; j++)
                {
                    if (used[j])
                    {
                        u[match[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minimum[j] -= delta;
                    }
                }

                j0 = j1;
            }
            while (match[j0] != 0);

            do
            {
                int j1 = way[j0];
                match[j0] = match[j1];
                j0 = j1;
            }
            while (j0 != 0);
        }

        int total = 0;
        for (int j = 1; j <= size; j++)
        {
            int i = match[j] - 1;
            if (i >= 0 && i < rows && j - 1 < columns) total += table[i, j - 1];
        }

        return total;
    }
}

/// <summary>
/// Clustering models with no reference-library equivalent. Each entry names what was checked; the model's test class
/// carries exact-answer checks on hand-computed cases instead.
/// </summary>
public static class ClusteringReferenceCoverage
{
    /// <summary>Model type name (without the generic arity) to the reason no reference library covers it.</summary>
    public static readonly IReadOnlyDictionary<string, string> Exemptions = new Dictionary<string, string>
    {
        ["Denclue"] =
            "DENCLUE (Hinneburg and Keim 1998; Gaussian-kernel hill climbing to density attractors, noise below " +
            "MinDensity) is implemented by none of scikit-learn 1.10, SciPy 1.18, pyclustering 0.10.1.2, hdbscan, " +
            "scikit-fuzzy 0.5, river 0.27 or ELKI's Python bindings; sklearn MeanShift is flat-kernel with no density " +
            "threshold. DenclueTests checks hand-computed partitions and attractors instead.",
        ["SUBCLU"] =
            "SUBCLU (Kailing, Kriegel and Kroeger 2004) is implemented only by ELKI (Java); none of scikit-learn 1.10, " +
            "SciPy 1.18, pyclustering 0.10.1.2, hdbscan, scikit-fuzzy 0.5 or river 0.27 has it. SUBCLUTests checks " +
            "hand-computed subspace clusters instead.",
    };
}
