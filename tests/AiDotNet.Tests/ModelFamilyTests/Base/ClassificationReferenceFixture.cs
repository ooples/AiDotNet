using System.Globalization;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// A held-out reference answer for one classifier, an entry of ReferenceData/fixtures.json written by
/// scripts/reference-fixtures/classification.py (issue #2809). The fixture holds the reference library's label for every held-out row of a stored public
/// dataset, its class probabilities where the reference exposes them, and the bounds the comparison allows,
/// each with the reason the generator measured it from.
/// </summary>
internal sealed class ClassificationReferenceFixture
{
    private const string FolderName = "ReferenceData";

    private static readonly Lazy<JObject> Datasets = new(() => JObject.Parse(File.ReadAllText(ResolvePath("datasets.json"))));

    private static readonly Lazy<JObject> Fixtures =
        new(() => (JObject)JObject.Parse(File.ReadAllText(ResolvePath("fixtures.json")))["fixtures"]!);

    private ClassificationReferenceFixture(JObject json)
    {
        Json = json;
    }

    /// <summary>The raw fixture.</summary>
    public JObject Json { get; }

    /// <summary>The fixture's name: the AiDotNet type's name without its generic arity.</summary>
    public string Name => (string)Json["fixture"]!;

    /// <summary>The open generic AiDotNet type the fixture checks, e.g. <c>AiDotNet.Classification.SVM.LinearSupportVectorClassifier`1</c>.</summary>
    public string AiDotNetType => (string)Json["aidotnet_type"]!;

    /// <summary>The reference estimator and its settings, exactly as the per-model test class declares it.</summary>
    public string Reference => (string)Json["reference"]!;

    /// <summary>The stored dataset the fixture was generated on.</summary>
    public string DatasetName => (string)Json["dataset"]!;

    /// <summary>"exact", "solver_spread" or "seed_spread".</summary>
    public string LabelMode => (string)Json["labels"]!["mode"]!;

    /// <summary>The reference labels (or, for a randomized reference, the per-row vote over its seeds).</summary>
    public int[] ExpectedLabels => Json["labels"]!["expected"]!.Select(v => (int)v).ToArray();

    /// <summary>How many held-out rows may disagree with <see cref="ExpectedLabels"/>.</summary>
    public int MaxLabelDisagreements => (int)Json["labels"]!["max_disagreements"]!;

    /// <summary>Why <see cref="MaxLabelDisagreements"/> has its value, as the generator measured it.</summary>
    public string LabelReason => (string)Json["labels"]!["reason"]!;

    /// <summary>For a randomized reference, how many seeds it was run with.</summary>
    public int ReferenceSeedCount => Json["labels"]!["per_seed"]!.Count();

    /// <summary>
    /// For a randomized reference, per seed: held-out rows on which that run differs from the vote of the others.
    /// </summary>
    public int[] ReferenceSeedDisagreements => Json["labels"]!["per_seed_disagreements"]!.Select(v => (int)v).ToArray();

    /// <summary>
    /// For a randomized reference, per seed: <see cref="ProbabilityStatistic"/> of that run against the mean of the others.
    /// </summary>
    public double[] ReferenceSeedProbabilityStatistics => Json["probabilities"]!["per_seed"]!.Select(v => (double)v).ToArray();

    /// <summary>Whether the reference's probabilities are stored.</summary>
    public bool HasProbabilities => Json["probabilities"] is JObject;

    /// <summary>Why probabilities are not compared, when they are not.</summary>
    public string? ProbabilitiesOmittedReason => (string?)Json["probabilities_omitted_reason"];

    /// <summary>The reference probabilities, rows by classes in ascending label order.</summary>
    public double[][] ExpectedProbabilities =>
        Json["probabilities"]!["expected"]!.Select(row => row.Select(v => (double)v).ToArray()).ToArray();

    /// <summary>"max_abs" (largest absolute difference) or "mean_row_max_abs" (mean over rows of each row's largest).</summary>
    public string ProbabilityStatistic => (string)Json["probabilities"]!["statistic"]!;

    /// <summary>The bound on <see cref="ProbabilityStatistic"/>.</summary>
    public double ProbabilityTolerance => (double)Json["probabilities"]!["tolerance"]!;

    /// <summary>Why <see cref="ProbabilityTolerance"/> has its value.</summary>
    public string ProbabilityReason => (string)Json["probabilities"]!["reason"]!;

    /// <summary>The dataset this fixture was generated on.</summary>
    public ReferenceDataset Dataset => ReferenceDataset.Load(DatasetName);

    /// <summary>Every fixture in fixtures.json.</summary>
    public static IReadOnlyList<ClassificationReferenceFixture> All()
        => Fixtures.Value.Properties().Select(p => new ClassificationReferenceFixture((JObject)p.Value)).ToArray();

    /// <summary>Loads the fixture <paramref name="name"/> from fixtures.json.</summary>
    public static ClassificationReferenceFixture Load(string name)
        => new(Fixtures.Value[name] as JObject
               ?? throw new InvalidOperationException(
                   $"fixtures.json has no reference fixture '{name}'. Add it to scripts/reference-fixtures/classification.py and regenerate."));

    /// <summary>
    /// A stored train/test split. Unlabeled training rows (semi-supervised fixtures) carry the label -1.
    /// </summary>
    internal sealed class ReferenceDataset
    {
        private ReferenceDataset(Matrix<double> trainX, Vector<double> trainY, Matrix<double> testX, Vector<double> testY, int classes)
        {
            TrainX = trainX;
            TrainY = trainY;
            TestX = testX;
            TestY = testY;
            Classes = classes;
        }

        public Matrix<double> TrainX { get; }

        public Vector<double> TrainY { get; }

        public Matrix<double> TestX { get; }

        public Vector<double> TestY { get; }

        public int Classes { get; }

        public static ReferenceDataset Load(string name)
        {
            var set = Datasets.Value[name] as JObject
                ?? throw new InvalidOperationException($"datasets.json has no dataset '{name}'.");
            return new ReferenceDataset(
                ToMatrix((JArray)set["train_x"]!),
                ToVector((JArray)set["train_y"]!),
                ToMatrix((JArray)set["test_x"]!),
                ToVector((JArray)set["test_y"]!),
                (int)set["classes"]!);
        }

        private static Matrix<double> ToMatrix(JArray rows)
        {
            int columns = ((JArray)rows[0]).Count;
            var matrix = new Matrix<double>(rows.Count, columns);
            for (int i = 0; i < rows.Count; i++)
            {
                var row = (JArray)rows[i];
                for (int j = 0; j < columns; j++)
                {
                    matrix[i, j] = (double)row[j];
                }
            }

            return matrix;
        }

        private static Vector<double> ToVector(JArray values)
        {
            var vector = new Vector<double>(values.Count);
            for (int i = 0; i < values.Count; i++)
            {
                vector[i] = (double)values[i];
            }

            return vector;
        }
    }

    private static string ResolvePath(string fileName)
        => TryResolvePath(fileName)
           ?? throw new FileNotFoundException(
               $"Unable to locate classification reference file {fileName}. Regenerate with scripts/reference-fixtures/classification.py.");

    private static string? TryResolvePath(string fileName)
    {
        string baseDir = AppContext.BaseDirectory;
        string outputPath = Path.Combine(baseDir, "ModelFamilyTests", "Classification", FolderName, fileName);
        if (File.Exists(outputPath))
        {
            return outputPath;
        }

        var current = new DirectoryInfo(baseDir);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "AiDotNet.sln")))
            {
                string sourcePath = Path.Combine(current.FullName, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", FolderName, fileName);
                return File.Exists(sourcePath) ? sourcePath : null;
            }

            current = current.Parent;
        }

        return null;
    }

    /// <summary>Formats a value the way the failure messages print it.</summary>
    public static string Format(double value) => value.ToString("G6", CultureInfo.InvariantCulture);
}
