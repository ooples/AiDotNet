using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>Reads the values scripts/reference-fixtures/bayesian_isotonic.py wrote with scikit-learn 1.10.0.</summary>
internal static class BayesianIsotonicReferences
{
    public static readonly Lazy<JsonElement> Values = new(() => Load("bayesian_isotonic.json"));
    public static readonly Lazy<JsonElement> LinearData = new(() => Load("linear_models.json").GetProperty("datasets"));

    private static JsonElement Load(string name)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(
            RegressionReferenceFixtures.ResolvePath("ModelFamilyTests/Regression/ReferenceData/" + name)));
        return document.RootElement.Clone();
    }

    public static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    public static double? Optional(JsonElement parent, string name)
        => parent.GetProperty(name).ValueKind == JsonValueKind.Null ? null : parent.GetProperty(name).GetDouble();

    public static Matrix<double> Rows(JsonElement array, double shift = 0.0)
    {
        double[][] rows = array.EnumerateArray().Select(Numbers).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < matrix.Rows; i++)
        {
            for (int j = 0; j < matrix.Columns; j++) matrix[i, j] = rows[i][j] + shift;
        }

        return matrix;
    }

    public static Matrix<T> Column<T>(double[] values)
    {
        var matrix = new Matrix<T>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) matrix[i, 0] = (T)Convert.ChangeType(values[i], typeof(T));
        return matrix;
    }
}
