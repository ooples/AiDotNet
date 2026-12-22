using System.IO;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// The results of scikit-learn 1.10.0 and SciPy 1.18.1, written by classical_unsupervised.py and clustering_options.py in
/// scripts/reference-fixtures.
/// </summary>
internal static class ClassicalUnsupervisedReference
{
    private static readonly Lazy<JObject> Document = new(() =>
    {
        var document = Read("classical_unsupervised_reference.json");
        document.Merge(Read("clustering_options_reference.json"));
        return document;
    });

    private static JObject Read(string file) => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "Clustering", "ReferenceData", file)));

    public static JToken At(string path)
        => Document.Value.SelectToken(path) ?? throw new InvalidOperationException($"The reference has no {path}.");

    public static IEnumerable<object[]> Names(string path)
        => At(path).Children().Select(entry => new object[] { Text(entry, "name") }).ToArray();

    public static JToken Case(string path, string name)
        => At(path).Children().Single(entry => Text(entry, "name") == name);

    public static JToken Field(JToken entry, string field)
        => entry[field] ?? throw new InvalidOperationException($"The reference case has no {field}.");

    public static bool Has(JToken entry, string field) => entry[field] is { Type: not JTokenType.Null };

    public static string Text(JToken entry, string field) => Field(entry, field).Value<string>() ?? string.Empty;

    public static double Number(JToken entry, string field) => Field(entry, field).Value<double>();

    public static int Integer(JToken entry, string field) => Field(entry, field).Value<int>();

    public static double[] Numbers(JToken entry, string field)
        => Field(entry, field).Select(value => value.Value<double>()).ToArray();

    public static Vector<T> Vector<T>(JToken entry, string field)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return AiDotNet.Tensors.LinearAlgebra.Vector<T>.FromEnumerable(Numbers(entry, field).Select(ops.FromDouble));
    }

    public static Matrix<T> Matrix<T>(JToken entry, string field)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var rows = Field(entry, field).Select(row => row.Select(value => value.Value<double>()).ToArray()).ToArray();
        var matrix = new Matrix<T>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = ops.FromDouble(rows[i][j]);
        }

        return matrix;
    }

    /// <summary>Every value within the tolerance times the largest expected magnitude (or 1 when that is smaller).</summary>
    public static void AssertClose<T>(Matrix<double> expected, Matrix<T>? actual, double tolerance, string what)
    {
        Assert.NotNull(actual);
        if (actual is null) return;
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        var ops = MathHelper.GetNumericOperations<T>();
        double scale = 1.0;
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++) scale = Math.Max(scale, Math.Abs(expected[i, j]));
        }

        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                double got = ops.ToDouble(actual[i, j]);
                Assert.True(Math.Abs(expected[i, j] - got) <= tolerance * scale,
                    $"{what}[{i}, {j}]: scikit-learn {expected[i, j]:R}, got {got:R}.");
            }
        }
    }

    /// <summary><see cref="AssertClose{T}(Matrix{double}, Matrix{T}, double, string)"/> for vectors.</summary>
    public static void AssertClose<T>(double[] expected, Vector<T>? actual, double tolerance, string what)
    {
        Assert.NotNull(actual);
        if (actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        var ops = MathHelper.GetNumericOperations<T>();
        double scale = Math.Max(1.0, expected.Select(Math.Abs).DefaultIfEmpty(0.0).Max());
        for (int i = 0; i < expected.Length; i++)
        {
            double got = ops.ToDouble(actual[i]);
            Assert.True(Math.Abs(expected[i] - got) <= tolerance * scale,
                $"{what}[{i}]: scikit-learn {expected[i]:R}, got {got:R}.");
        }
    }

    public static int[] Labels<T>(Vector<T>? labels)
    {
        Assert.NotNull(labels);
        var ops = MathHelper.GetNumericOperations<T>();
        return labels is null ? Array.Empty<int>() : labels.Select(label => (int)ops.ToDouble(label)).ToArray();
    }

    public static int[] Integers(JToken entry, string field)
        => Field(entry, field).Select(value => value.Value<int>()).ToArray();
}
