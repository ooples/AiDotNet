using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Robust regression with every weight function, beta regression with every link and isotonic prediction between the
/// training points, against statsmodels 0.15 and scikit-learn 1.10
/// (scripts/reference-fixtures/robust_beta_isotonic.py).
/// </summary>
public class RobustBetaIsotonicReferenceTests
{
    internal static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/robust_beta_isotonic.json")));
        return document.RootElement.Clone();
    });

    internal static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal static Matrix<double> Column(double[] values)
    {
        var x = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) x[i, 0] = values[i];
        return x;
    }

    internal static JsonElement CaseOf(string section, string key, string value)
        => Reference.Value.GetProperty(section).GetProperty("cases").EnumerateArray()
            .First(c => c.GetProperty(key).GetString() == value);

    [Fact]
    public void IsotonicRegression_InterpolatesBetweenValuesFurtherApartThanTheLargestDouble()
    {
        var tall = new IsotonicRegression<double>();
        tall.Train(Column(new[] { 0.0, 1.0 }), new Vector<double>(new[] { -1e308, 1e308 }));
        var predicted = tall.Predict(Column(new[] { 0.0, 0.25, 0.5, 1.0 }));
        Assert.Equal(-1e308, predicted[0]);
        Assert.Equal(-0.5, predicted[1] / 1e308, 12);
        Assert.Equal(0.0, predicted[2] / 1e308, 12);
        Assert.Equal(1e308, predicted[3]);

        var wide = new IsotonicRegression<double>();
        wide.Train(Column(new[] { -1e308, 1e308 }), new Vector<double>(new[] { 1.0, 3.0 }));
        Assert.Equal(2.5, wide.Predict(Column(new[] { 0.5e308 }))[0], 12);
    }

    [Fact]
    public void IsotonicRegression_InterpolatesBetweenTrainingPoints()
    {
        var data = Reference.Value.GetProperty("isotonic");
        var model = new IsotonicRegression<double>();
        model.Train(Column(Numbers(data.GetProperty("x"))), new Vector<double>(Numbers(data.GetProperty("y"))));

        double[] at = Numbers(data.GetProperty("at"));
        double[] expected = Numbers(data.GetProperty("predictions"));
        var predicted = model.Predict(Column(at));
        for (int i = 0; i < at.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - predicted[i]) < 1e-12, $"At {at[i]}: expected {expected[i]}, got {predicted[i]}.");
        }
    }
}
