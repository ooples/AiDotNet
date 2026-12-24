using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using static AiDotNet.Tests.ModelFamilyTests.Regression.BayesianIsotonicReferences;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Total least squares with an L2 penalty (Beck and Ben-Tal 2006) against the minimum SciPy finds
/// (scripts/reference-fixtures/penalized_total_least_squares.py).
/// </summary>
public class OrthogonalRegressionPaperTests
{
    [Fact]
    public void ZeroTargetProjection_CanStillMinimizePenalizedTotalLeastSquares()
    {
        var x = new Matrix<double>(new double[,] { { -1 }, { 0 }, { 1 } });
        var y = new Vector<double>(new[] { 1.0, -2.0, 1.0 });
        double coefficient = PenalizedTotalLeastSquares.Fit(x, y, 0.1)[0];
        Assert.Equal(Math.Sqrt(40.0) - 1.0, coefficient * coefficient, 9);
    }

    private static IRegularization<T, Matrix<T>, Vector<T>> L2<T>(double strength)
        => new L2Regularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Type = RegularizationType.L2, Strength = strength });

    private static OrthogonalRegression<T> Trained<T>(
        JsonElement data, bool scaled, IRegularization<T, Matrix<T>, Vector<T>>? regularization)
    {
        var rows = Rows(data.GetProperty("x"));
        var x = new Matrix<T>(rows.Rows, rows.Columns);
        for (int i = 0; i < rows.Rows; i++)
        {
            for (int j = 0; j < rows.Columns; j++) x[i, j] = (T)Convert.ChangeType(rows[i, j], typeof(T));
        }

        var y = new Vector<T>(Numbers(data.GetProperty("y")).Select(value => (T)Convert.ChangeType(value, typeof(T))).ToArray());
        var model = new OrthogonalRegression<T>(new OrthogonalRegressionOptions<T> { ScaleVariables = scaled }, regularization);
        model.Train(x, y);
        return model;
    }

    private static void Check<T>(double tolerance)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/penalized_total_least_squares.json")));
        int checkedCases = 0;
        foreach (var c in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("dataset").GetString() ?? string.Empty;
            bool scaled = c.GetProperty("scaled").GetBoolean();
            double strength = c.GetProperty("strength").GetDouble();
            var model = Trained(LinearData.Value.GetProperty(name), scaled, L2<T>(strength));

            double[] expected = Numbers(c.GetProperty("coefficients"));
            double size = expected.Max(value => Math.Abs(value));
            Assert.Equal(expected.Length, model.Coefficients.Length);
            for (int j = 0; j < expected.Length; j++)
            {
                double actual = Convert.ToDouble(model.Coefficients[j]);
                Assert.True(Math.Abs(expected[j] - actual) <= tolerance * size,
                    $"{name}, scaled {scaled}, strength {strength}, coefficient {j}: expected {expected[j]:R}, got {actual:R}.");
            }

            double intercept = c.GetProperty("intercept").GetDouble();
            double fitted = Convert.ToDouble(model.Intercept);
            double reach = Numbers(LinearData.Value.GetProperty(name).GetProperty("y")).Max(value => Math.Abs(value))
                + expected.Select((value, j) => Math.Abs(value) * LinearData.Value.GetProperty(name).GetProperty("x")
                    .EnumerateArray().Max(row => Math.Abs(row[j].GetDouble()))).Sum();
            Assert.True(Math.Abs(intercept - fitted) <= tolerance * reach,
                $"{name}, scaled {scaled}, strength {strength}, intercept: expected {intercept:R}, got {fitted:R}.");
            checkedCases++;
        }

        Assert.Equal(13, checkedCases);
    }

    [Fact]
    public void PenalizedFit_IsTheMinimumOfThePenalizedObjective() => Check<double>(1e-9);

    [Fact]
    public void PenalizedFit_IsTheMinimumOfThePenalizedObjective_InSinglePrecision() => Check<float>(1e-3);

    [Fact]
    public void TwoRows_UseSampleStandardDeviationsForThePenalizedFit()
    {
        var model = new OrthogonalRegression<double>(
            new OrthogonalRegressionOptions<double> { ScaleVariables = true }, L2<double>(0.96));
        model.Train(new Matrix<double>(new double[,] { { -1 }, { 1 } }), new Vector<double>(new[] { -2.0, 2.0 }));

        // At unit sample variance the optimum is b = 1/2 in standardized units.
        Assert.Equal(1.0, model.Coefficients[0], 9);
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(5.0)]
    public void ZeroTargetProjection_OptimizesTheCoefficientLengthAtTheBoundary(double penalty)
    {
        var model = new OrthogonalRegression<double>(
            new OrthogonalRegressionOptions<double> { ScaleVariables = false }, L2<double>(penalty));
        model.Train(new Matrix<double>(new double[,] { { -1 }, { 0 }, { 1 } }),
            new Vector<double>(new[] { 1.0, -2.0, 1.0 }));

        double expectedSquared = Math.Max(0.0, Math.Sqrt((6.0 - 2.0) / penalty) - 1.0);
        Assert.Equal(expectedSquared, model.Coefficients[0] * model.Coefficients[0], 9);
    }

    [Fact]
    public void ZeroProjectionOnWeakAxis_PreservesTheOtherCoordinatesAtTheBoundary()
    {
        var model = new OrthogonalRegression<double>(
            new OrthogonalRegressionOptions<double> { ScaleVariables = false }, L2<double>(0.1));
        model.Train(new Matrix<double>(new double[,] { { -1, 0 }, { 0, -2 }, { 1, 0 }, { 0, 2 } }),
            new Vector<double>(new[] { 3.0, -4.0, 3.0, -2.0 }));

        // The Gram matrix is diag(2, 8), with X'y = (0, 4). At mu = -2 the second coefficient is 4/6.
        Assert.Equal(2.0 / 3.0, model.Coefficients[1], 9);
        double expectedSquared = Math.Sqrt((38.0 - 2.0 - 16.0 / 6.0) / 0.1) - 1.0 - 4.0 / 9.0;
        Assert.Equal(expectedSquared, model.Coefficients[0] * model.Coefficients[0], 9);
    }

    [Fact]
    public void VanishingPenalty_GivesTotalLeastSquares()
    {
        var data = LinearData.Value.GetProperty("uncentred");
        var plain = Trained<double>(data, true, null);
        var penalized = Trained(data, true, L2<double>(1e-12));
        for (int j = 0; j < plain.Coefficients.Length; j++)
        {
            Assert.Equal(plain.Coefficients[j], penalized.Coefficients[j], 8);
        }
    }

    [Fact]
    public void L1Penalty_IsRefused()
    {
        var data = LinearData.Value.GetProperty("uncentred");
        var l1 = new L1Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions { Type = RegularizationType.L1, Strength = 0.1 });
        Assert.Throws<NotSupportedException>(() => Trained(data, true, l1));
    }

    [Fact]
    public void Clone_KeepsThePenalty_WhenTrainedAgain()
    {
        var data = LinearData.Value.GetProperty("uncentred");
        var model = Trained(data, true, L2<double>(50.0));
        var x = Rows(data.GetProperty("x"));
        var y = new Vector<double>(Numbers(data.GetProperty("y")));
        var clone = Assert.IsType<OrthogonalRegression<double>>(model.Clone());
        Assert.Equal(model.Predict(x).ToArray(), clone.Predict(x).ToArray());

        clone.Train(x, y);
        Assert.Equal(model.Coefficients.ToArray(), clone.Coefficients.ToArray());
    }
}
