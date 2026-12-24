using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Checks partial least squares and principal component regression against
/// scripts/reference-fixtures/component_regression.py (scikit-learn 1.10.0; numpy for the fits without an intercept).
/// </summary>
internal static class ComponentRegressionReferences
{
    /// <summary>Relative to the largest expected value.</summary>
    private const double Tolerance = 1e-9;

    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/component_regression.json")));
        return document.RootElement.Clone();
    });

    internal static (Matrix<double> X, Vector<double> Y) Data(string name)
    {
        var data = Reference.Value.GetProperty("datasets").GetProperty(name);
        var rows = data.GetProperty("x").EnumerateArray().Select(Numbers).ToArray();
        var x = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++) x[i, j] = rows[i][j];
        return (x, new Vector<double>(Numbers(data.GetProperty("y"))));
    }

    /// <summary>Fits every case of a model, and compares its predictions and what else the case holds.</summary>
    internal static void CheckAll(string model, bool weighted)
    {
        int count = 0;
        foreach (var c in Reference.Value.GetProperty("cases").EnumerateArray())
        {
            bool hasWeights = c.GetProperty("weights").ValueKind != JsonValueKind.Null;
            if (c.GetProperty("model").GetString() != model || hasWeights != weighted) continue;
            count++;
            var (x, y) = Data(c.GetProperty("dataset").GetString() ?? string.Empty);
            var fitted = Create<double>(c);
            if (hasWeights) fitted.Train(x, y, new Vector<double>(Numbers(c.GetProperty("weights"))));
            else fitted.Train(x, y);

            string settings = string.Join(", ", c.EnumerateObject()
                .Where(p => p.Value.ValueKind != JsonValueKind.Array).Select(p => $"{p.Name} {p.Value}"));
            Near(Numbers(c.GetProperty("predictions")), fitted.Predict(x).ToArray(), Tolerance, settings);
            if (c.TryGetProperty("importances", out var importances))
            {
                var actual = Assert.IsType<Vector<double>>(fitted.GetModelMetadata().AdditionalInfo["FeatureImportance"]);
                Near(Numbers(importances), actual.ToArray(), Tolerance, settings);
            }

            if (c.TryGetProperty("fittedComponents", out var components))
            {
                Assert.Equal(components.GetInt32(), fitted.GetModelMetadata().AdditionalInfo["NumComponents"]);
            }
        }

        Assert.True(count >= (weighted ? 1 : 10), $"Only {count} cases of {model}.");
    }

    internal static void CheckSavedClonedAndRetrained(string model)
    {
        // Settings that are not the defaults.
        var c = Reference.Value.GetProperty("cases").EnumerateArray().Last(k =>
            k.GetProperty("model").GetString() == model && !k.GetProperty("intercept").GetBoolean());
        var (x, y) = Data("mixed");
        var fitted = Create<double>(c);
        fitted.Train(x, y);
        var expected = fitted.Predict(x).ToArray();
        var importances = fitted.GetFeatureImportance().Values.ToArray();

        var loaded = model == "pls" ? (RegressionBase<double>)new PartialLeastSquaresRegression<double>() : new PrincipalComponentRegression<double>();
        loaded.Deserialize(fitted.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Equal(importances, loaded.GetFeatureImportance().Values.ToArray());

        var clone = fitted.Clone();
        Assert.Equal(expected, clone.Predict(x).ToArray());
        clone.Train(x, y);
        Assert.Equal(expected, clone.Predict(x).ToArray());
    }

    internal static void CheckSinglePrecision(string model)
    {
        var c = Reference.Value.GetProperty("cases").EnumerateArray().First(k =>
            k.GetProperty("model").GetString() == model && k.GetProperty("components").GetInt32() == 3);
        var (x, y) = Data("mixed");
        var narrow = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++) narrow[i, j] = (float)x[i, j];
        var fitted = Create<float>(c);
        fitted.Train(narrow, new Vector<float>(y.Select(v => (float)v).ToArray()));

        // A feature near 2000 is rounded by 1e-4 and counts about 0.3 of its own size.
        Near(Numbers(c.GetProperty("predictions")), fitted.Predict(narrow).Select(v => (double)v).ToArray(), 1e-4, "float");
    }

    private static RegressionBase<T> Create<T>(JsonElement c)
    {
        int components = c.GetProperty("components").GetInt32();
        bool scale = c.GetProperty("scale").GetBoolean(), intercept = c.GetProperty("intercept").GetBoolean();
        double l1 = c.GetProperty("l1").GetDouble(), l2 = c.GetProperty("l2").GetDouble();
        IRegularization<T, Matrix<T>, Vector<T>>? penalty =
            l1 > 0.0 ? new L1Regularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Strength = l1 })
            : l2 > 0.0 ? new L2Regularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Strength = l2 })
            : null;
        return c.GetProperty("model").GetString() == "pls"
            ? new PartialLeastSquaresRegression<T>(new PartialLeastSquaresRegressionOptions<T>
            {
                NumComponents = components, ScaleFeatures = scale, UseIntercept = intercept,
            }, penalty)
            : new PrincipalComponentRegression<T>(new PrincipalComponentRegressionOptions<T>
            {
                NumComponents = components, ExplainedVarianceRatio = c.GetProperty("ratio").GetDouble(),
                ScaleFeatures = scale, UseIntercept = intercept,
            }, penalty);
    }

    private static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static void Near(double[] expected, double[] actual, double tolerance, string message)
    {
        Assert.Equal(expected.Length, actual.Length);
        double allowed = tolerance * expected.Max(v => Math.Abs(v));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= allowed, $"{message}: [{i}] is {actual[i]:R}, expected {expected[i]:R}.");
        }
    }
}
