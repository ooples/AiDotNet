using System.Globalization;
using System.IO;
using System.Text.Json;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The regression reference fixtures: held-out predictions of scikit-learn, statsmodels and SciPy estimators on
/// stored public datasets (issue #2809).
/// </summary>
/// <remarks>
/// <para>
/// <c>ModelFamilyTests/Regression/ReferenceData/regression-references.json</c> is written by
/// <c>scripts/reference-fixtures/regression.py</c> with pinned library versions; nothing runs Python at test time.
/// Each entry names the reference estimator and its settings (the string a test class declares as its
/// <c>Reference</c>), the AiDotNet model type it checks, the dataset view, and either the reference's prediction for
/// every held-out row with a tolerance and the reason for it, or - for a randomized estimator - the reference's
/// predictions under 10 seeds.
/// </para>
/// </remarks>
public static class RegressionReferenceFixtures
{
    private const string FixtureFile = "regression-references.json";

    private static readonly Lazy<Dictionary<string, RegressionReference>> All = new(Load);

    /// <summary>Every reference in the fixture, keyed by its reference string.</summary>
    public static IReadOnlyDictionary<string, RegressionReference> References => All.Value;

    /// <summary>The fixture entry for <paramref name="reference"/>; fails the test when there is none.</summary>
    public static RegressionReference Get(string reference)
    {
        Assert.True(
            All.Value.TryGetValue(reference, out var entry),
            $"No regression reference fixture named \"{reference}\". Add it to scripts/reference-fixtures/regression.py "
            + "and regenerate (see scripts/reference-fixtures/README.md).");
        return entry!;
    }

    private static Dictionary<string, RegressionReference> Load()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(ResolvePath(
            Path.Combine("ModelFamilyTests", "Regression", "ReferenceData", FixtureFile))));
        var root = document.RootElement;
        var datasets = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var dataset in root.GetProperty("datasets").EnumerateObject())
        {
            datasets[dataset.Name] = dataset.Value.GetProperty("path").GetString()!;
        }

        var references = new Dictionary<string, RegressionReference>(StringComparer.Ordinal);
        foreach (var element in root.GetProperty("references").EnumerateArray())
        {
            var entry = RegressionReference.FromJson(element, datasets);
            references.Add(entry.Reference, entry);
        }

        return references;
    }

    internal static string ResolvePath(string relativePath)
    {
        string normalized = relativePath.Replace('/', Path.DirectorySeparatorChar);
        string output = Path.Combine(AppContext.BaseDirectory, normalized);
        if (File.Exists(output))
        {
            return output;
        }

        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string source = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", normalized);
            if (File.Exists(source))
            {
                return source;
            }
        }

        throw new FileNotFoundException($"Reference data file not found: {relativePath}");
    }
}

/// <summary>A stored train/test split, already reduced to the columns and target transform a reference uses.</summary>
public sealed class RegressionReferenceData
{
    public RegressionReferenceData(Matrix<double> trainX, Vector<double> trainY, Matrix<double> testX, Vector<double> testY)
    {
        TrainX = trainX;
        TrainY = trainY;
        TestX = testX;
        TestY = testY;
    }

    public Matrix<double> TrainX { get; }

    public Vector<double> TrainY { get; }

    public Matrix<double> TestX { get; }

    public Vector<double> TestY { get; }
}

/// <summary>One reference estimator's held-out predictions and the rule they are compared by.</summary>
public sealed class RegressionReference
{
    private readonly string _datasetPath;
    private readonly int[]? _features;
    private readonly string? _targetOp;
    private readonly double[] _targetValues;

    private RegressionReference(
        string reference, string model, string datasetPath, int[]? features, string? targetOp, double[] targetValues)
    {
        Reference = reference;
        Model = model;
        _datasetPath = datasetPath;
        _features = features;
        _targetOp = targetOp;
        _targetValues = targetValues;
    }

    /// <summary>The reference estimator and its settings, e.g. <c>sklearn.linear_model.Lasso(alpha=1.0)</c>.</summary>
    public string Reference { get; }

    /// <summary>The simple name of the AiDotNet model type this reference checks, without its generic arity.</summary>
    public string Model { get; }

    /// <summary>True for a randomized estimator, checked against the reference's spread over seeds.</summary>
    public bool IsSeedSpread { get; private set; }

    /// <summary>The reference's prediction for every held-out row (deterministic references).</summary>
    public double[] Predictions { get; private set; } = Array.Empty<double>();

    /// <summary>Absolute part of the per-row tolerance.</summary>
    public double AbsoluteTolerance { get; private set; }

    /// <summary>Relative part of the per-row tolerance (times the reference value's magnitude).</summary>
    public double RelativeTolerance { get; private set; }

    /// <summary>Why the tolerance is not zero.</summary>
    public string ToleranceReason { get; private set; } = string.Empty;

    /// <summary>The reference's held-out predictions under each seed (randomized references).</summary>
    public double[][] SeedPredictions { get; private set; } = Array.Empty<double[]>();

    /// <summary>Per-row sample weights the reference was fitted with, when it used any.</summary>
    public double[]? SampleWeights { get; private set; }

    internal static RegressionReference FromJson(JsonElement element, IReadOnlyDictionary<string, string> datasets)
    {
        int[]? features = element.TryGetProperty("features", out var f) && f.ValueKind == JsonValueKind.Array
            ? f.EnumerateArray().Select(e => e.GetInt32()).ToArray()
            : null;
        string? targetOp = null;
        double[] targetValues = Array.Empty<double>();
        if (element.TryGetProperty("target", out var target) && target.ValueKind == JsonValueKind.Object)
        {
            targetOp = target.GetProperty("op").GetString();
            var value = target.GetProperty("value");
            targetValues = value.ValueKind == JsonValueKind.Array
                ? value.EnumerateArray().Select(e => e.GetDouble()).ToArray()
                : new[] { value.GetDouble() };
        }

        var entry = new RegressionReference(
            element.GetProperty("reference").GetString()!,
            element.GetProperty("model").GetString()!,
            datasets[element.GetProperty("dataset").GetString()!],
            features,
            targetOp,
            targetValues);
        var tolerance = element.GetProperty("tolerance");
        entry.AbsoluteTolerance = tolerance.GetProperty("absolute").GetDouble();
        entry.RelativeTolerance = tolerance.GetProperty("relative").GetDouble();
        entry.ToleranceReason = tolerance.GetProperty("reason").GetString()!;
        entry.IsSeedSpread = element.GetProperty("kind").GetString() == "seedSpread";
        if (entry.IsSeedSpread)
        {
            entry.SeedPredictions = element.GetProperty("seedPredictions").EnumerateArray()
                .Select(run => run.EnumerateArray().Select(e => e.GetDouble()).ToArray()).ToArray();
        }
        else
        {
            entry.Predictions = element.GetProperty("predictions").EnumerateArray().Select(e => e.GetDouble()).ToArray();
        }

        if (element.TryGetProperty("sampleWeights", out var weights))
        {
            entry.SampleWeights = weights.EnumerateArray().Select(e => e.GetDouble()).ToArray();
        }

        return entry;
    }

    /// <summary>Loads the stored split with this reference's column subset and target transform.</summary>
    public RegressionReferenceData LoadData()
    {
        var train = new List<double[]>();
        var test = new List<double[]>();
        var lines = File.ReadAllLines(RegressionReferenceFixtures.ResolvePath(_datasetPath));
        for (int i = 1; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i]))
            {
                continue;
            }

            var cells = lines[i].Split(',');
            var values = new double[cells.Length - 1];
            for (int c = 0; c < values.Length; c++)
            {
                values[c] = double.Parse(cells[c], NumberStyles.Float, CultureInfo.InvariantCulture);
            }

            (cells[cells.Length - 1].Trim() == "train" ? train : test).Add(values);
        }

        var (trainX, trainY) = ToMatrix(train);
        var (testX, testY) = ToMatrix(test);
        return new RegressionReferenceData(trainX, trainY, testX, testY);
    }

    private (Matrix<double> X, Vector<double> Y) ToMatrix(List<double[]> rows)
    {
        int width = rows.Count == 0 ? 0 : rows[0].Length - 1;
        int[] columns = _features ?? Enumerable.Range(0, width).ToArray();
        var x = new Matrix<double>(rows.Count, columns.Length);
        var y = new Vector<double>(rows.Count);
        for (int r = 0; r < rows.Count; r++)
        {
            for (int c = 0; c < columns.Length; c++)
            {
                x[r, c] = rows[r][columns[c]];
            }

            y[r] = TransformTarget(rows[r][width]);
        }

        return (x, y);
    }

    private double TransformTarget(double y)
    {
        switch (_targetOp)
        {
            case null:
                return y;
            case "divide":
                return y / _targetValues[0];
            case "greaterThan":
                return y > _targetValues[0] ? 1.0 : 0.0;
            case "bins":
                return _targetValues.Count(edge => y >= edge);
            default:
                throw new InvalidOperationException($"Unknown target transform '{_targetOp}' in reference {Reference}.");
        }
    }

    /// <summary>
    /// Asserts that <paramref name="predictions"/> match this reference: every held-out row within the stated
    /// tolerance, or - for a randomized estimator - inside the reference's own spread over its seeds.
    /// </summary>
    public void AssertMatches(Vector<double> predictions, Vector<double> heldOutTargets)
    {
        if (IsSeedSpread)
        {
            AssertInsideSeedSpread(predictions, heldOutTargets);
            return;
        }

        Assert.Equal(Predictions.Length, predictions.Length);
        var failures = new List<string>();
        for (int i = 0; i < Predictions.Length; i++)
        {
            double allowed = AbsoluteTolerance + (RelativeTolerance * Math.Abs(Predictions[i]));
            double difference = Math.Abs(predictions[i] - Predictions[i]);
            if (!(difference <= allowed))
            {
                failures.Add($"row {i}: AiDotNet {predictions[i]:G10}, reference {Predictions[i]:G10} (|diff| {difference:G3} > {allowed:G3})");
            }
        }

        Assert.True(
            failures.Count == 0,
            $"{Model} does not reproduce {Reference} on {failures.Count} of {Predictions.Length} held-out rows. "
            + $"Tolerance {AbsoluteTolerance:G3} + {RelativeTolerance:G3} * |reference| ({ToleranceReason}). First rows: "
            + string.Join("; ", failures.Take(5)));
    }

    private void AssertInsideSeedSpread(Vector<double> predictions, Vector<double> heldOutTargets)
    {
        int rows = SeedPredictions[0].Length;
        Assert.Equal(rows, predictions.Length);
        var mean = new double[rows];
        foreach (var run in SeedPredictions)
        {
            for (int i = 0; i < rows; i++) mean[i] += run[i] / SeedPredictions.Length;
        }

        // The spread: each seed's held-out MSE, and each seed's RMS distance to the mean of the OTHER seeds.
        var seedMse = SeedPredictions.Select(run => MeanSquare(run, heldOutTargets)).ToArray();
        double largestSeedDistance = 0.0;
        for (int s = 0; s < SeedPredictions.Length; s++)
        {
            var others = new double[rows];
            for (int o = 0; o < SeedPredictions.Length; o++)
            {
                if (o == s) continue;
                for (int i = 0; i < rows; i++) others[i] += SeedPredictions[o][i] / (SeedPredictions.Length - 1);
            }

            largestSeedDistance = Math.Max(largestSeedDistance, RootMeanSquareDistance(SeedPredictions[s], others));
        }

        var actual = Enumerable.Range(0, rows).Select(i => predictions[i]).ToArray();
        double mse = MeanSquare(actual, heldOutTargets);
        double distance = RootMeanSquareDistance(actual, mean);
        Assert.True(
            mse >= seedMse.Min() && mse <= seedMse.Max() && distance <= largestSeedDistance,
            $"{Model} is outside the spread of {Reference} over {SeedPredictions.Length} seeds: held-out MSE {mse:G6} "
            + $"(reference seeds {seedMse.Min():G6} to {seedMse.Max():G6}), RMS distance to the reference seed-mean "
            + $"{distance:G4} (largest seed-to-others distance {largestSeedDistance:G4}).");
    }

    private static double MeanSquare(double[] predictions, Vector<double> targets)
    {
        double sum = 0.0;
        for (int i = 0; i < predictions.Length; i++) sum += (predictions[i] - targets[i]) * (predictions[i] - targets[i]);
        return sum / predictions.Length;
    }

    private static double RootMeanSquareDistance(double[] a, double[] b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++) sum += (a[i] - b[i]) * (a[i] - b[i]);
        return Math.Sqrt(sum / a.Length);
    }
}
