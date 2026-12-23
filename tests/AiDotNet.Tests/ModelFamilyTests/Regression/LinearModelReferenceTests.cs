using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Volatility;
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
/// The least-squares models against scikit-learn 1.10 on data that is uncentred, unscaled, collinear, wide, of tiny
/// scale or has a constant feature (scripts/reference-fixtures/linear_models.py).
/// </summary>
public class LinearModelReferenceTests
{
    /// <summary>Relative to 1 + |expected|: a direct solution, and coordinate descent run to its optimum.</summary>
    private const double DirectTolerance = 1e-8;
    private const double DescentTolerance = 1e-6;

    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/linear_models.json")));
        return document.RootElement.Clone();
    });

    private sealed class Case
    {
        public Case(JsonElement json)
        {
            Model = Text(json, "model");
            Dataset = Text(json, "dataset");
            Weighted = json.GetProperty("weighted").GetBoolean();
            Alpha = json.GetProperty("alpha").ValueKind == JsonValueKind.Null ? 0.0 : json.GetProperty("alpha").GetDouble();
            L1Ratio = json.GetProperty("l1Ratio").ValueKind == JsonValueKind.Null ? 0.0 : json.GetProperty("l1Ratio").GetDouble();
            Intercept = json.GetProperty("intercept").GetBoolean();
            Unique = json.GetProperty("unique").GetBoolean();
            Coefficients = Numbers(json.GetProperty("coefficients"));
            InterceptValue = json.GetProperty("interceptValue").GetDouble();
            Predictions = Numbers(json.GetProperty("predictions"));
        }

        public string Model { get; }
        public string Dataset { get; }
        public bool Weighted { get; }
        public double Alpha { get; }
        public double L1Ratio { get; }
        public bool Intercept { get; }
        public bool Unique { get; }
        public double[] Coefficients { get; }
        public double InterceptValue { get; }
        public double[] Predictions { get; }
        public double Tolerance => Model is "lasso" or "elasticNet" ? DescentTolerance : DirectTolerance;

        public override string ToString()
            => $"{Model} on {Dataset}, alpha {Alpha}, l1Ratio {L1Ratio}, intercept {Intercept}, weighted {Weighted}";
    }

    private static string Text(JsonElement json, string name)
        => json.GetProperty(name).GetString() ?? throw new InvalidOperationException($"{name} is null in the fixture.");

    private static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static IEnumerable<Case> Cases(string model, bool weighted = false)
        => Reference.Value.GetProperty("cases").EnumerateArray().Select(c => new Case(c))
            .Where(c => c.Model == model && c.Weighted == weighted);

    private static (Matrix<double> X, Vector<double> Y) Data(string name)
    {
        var data = Reference.Value.GetProperty("datasets").GetProperty(name);
        var rows = data.GetProperty("x").EnumerateArray().Select(Numbers).ToArray();
        var x = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = rows[i][j];
        }

        return (x, new Vector<double>(Numbers(data.GetProperty("y"))));
    }

    private static RegressionBase<T> Create<T>(Case c) => c.Model switch
    {
        "linear" => new MultipleRegression<T>(new RegressionOptions<T> { UseIntercept = c.Intercept }),
        "ridge" => new RidgeRegression<T>(new RidgeRegressionOptions<T> { Alpha = c.Alpha, UseIntercept = c.Intercept }),
        "lasso" => new LassoRegression<T>(new LassoRegressionOptions<T>
        {
            Alpha = c.Alpha, UseIntercept = c.Intercept, Tolerance = 1e-13, MaxIterations = 100_000,
        }),
        "elasticNet" => new ElasticNetRegression<T>(new ElasticNetRegressionOptions<T>
        {
            Alpha = c.Alpha, L1Ratio = c.L1Ratio, UseIntercept = c.Intercept, Tolerance = 1e-13, MaxIterations = 100_000,
        }),
        _ => throw new InvalidOperationException($"Unknown model {c.Model}."),
    };

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(
            Math.Abs(expected - actual) <= tolerance * (1.0 + Math.Abs(expected)),
            $"{what}: expected {expected:R}, got {actual:R}.");

    private static void AssertMatches(Case c, RegressionBase<double> model, Matrix<double> x, double tolerance)
    {
        var predictions = model.Predict(x);
        Assert.Equal(c.Predictions.Length, predictions.Length);
        for (int i = 0; i < predictions.Length; i++)
        {
            AssertClose(c.Predictions[i], predictions[i], tolerance, $"{c}, prediction {i}");
        }

        if (!c.Unique) return;
        AssertClose(c.InterceptValue, model.Intercept, tolerance, $"{c}, intercept");
        Assert.Equal(c.Coefficients.Length, model.Coefficients.Length);
        for (int j = 0; j < c.Coefficients.Length; j++)
        {
            AssertClose(c.Coefficients[j], model.Coefficients[j], tolerance, $"{c}, coefficient {j}");
        }
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("ridge")]
    [InlineData("lasso")]
    [InlineData("elasticNet")]
    public void Fit_MatchesScikitLearn(string model)
    {
        foreach (var c in Cases(model))
        {
            var (x, y) = Data(c.Dataset);
            var fitted = Create<double>(c);
            fitted.Train(x, y);
            AssertMatches(c, fitted, x, c.Tolerance);
        }
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("ridge")]
    [InlineData("lasso")]
    [InlineData("elasticNet")]
    public void WeightedFit_MatchesScikitLearn(string model)
    {
        foreach (var c in Cases(model, weighted: true))
        {
            var (x, y) = Data(c.Dataset);
            var weights = new Vector<double>(Numbers(
                Reference.Value.GetProperty("datasets").GetProperty(c.Dataset).GetProperty("weights")));
            var fitted = Create<double>(c);
            fitted.Train(x, y, weights);
            AssertMatches(c, fitted, x, c.Tolerance);
        }
    }

    [Fact]
    public void WholeNumberWeights_AreRepeatedRows()
    {
        var (x, y) = Data("uncentred");
        int[] rows = Enumerable.Range(0, x.Rows).SelectMany(i => Enumerable.Repeat(i, 1 + i % 3)).ToArray();
        var weights = new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 1.0 + i % 3).ToArray());
        foreach (var create in new Func<RegressionBase<double>>[]
        {
            () => new MultipleRegression<double>(),
            () => new MultivariateRegression<double>(),
            () => new PolynomialRegression<double>(),
            () => new RidgeRegression<double>(),
        })
        {
            var weighted = create();
            weighted.Train(x, y, weights);
            var repeated = create();
            repeated.Train(AiDotNet.Data.BatchGather.Rows(x, rows), AiDotNet.Data.BatchGather.Elements(y, rows));

            var expected = repeated.Predict(x);
            var actual = weighted.Predict(x);
            for (int i = 0; i < x.Rows; i++) AssertClose(expected[i], actual[i], 1e-7, weighted.GetType().Name);
        }
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("ridge")]
    [InlineData("lasso")]
    [InlineData("elasticNet")]
    public void UnusableWeights_AreRejected(string model)
    {
        var (x, y) = Data("uncentred");
        double[] ones = Enumerable.Repeat(1.0, x.Rows).ToArray();
        foreach (double bad in new[] { -1.0, double.NaN, double.PositiveInfinity })
        {
            double[] weights = ones.ToArray();
            weights[3] = bad;
            Assert.ThrowsAny<ArgumentException>(
                () => Create<double>(Cases(model).First()).Train(x, y, new Vector<double>(weights)));
        }

        Assert.ThrowsAny<ArgumentException>(
            () => Create<double>(Cases(model).First()).Train(x, y, new Vector<double>(new double[x.Rows])));
        Assert.ThrowsAny<ArgumentException>(
            () => Create<double>(Cases(model).First()).Train(x, y, new Vector<double>(new[] { 1.0 })));
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("ridge")]
    [InlineData("lasso")]
    [InlineData("elasticNet")]
    public void Fit_InSinglePrecision_MatchesTheDoubleReference(string model)
    {
        foreach (var c in Cases(model).Where(c => c.Unique && c.Dataset is not ("wide" or "unscaled")))
        {
            var (x, y) = Data(c.Dataset);
            var singleX = new Matrix<float>(x.Rows, x.Columns);
            for (int i = 0; i < x.Rows; i++)
            {
                for (int j = 0; j < x.Columns; j++) singleX[i, j] = (float)x[i, j];
            }

            var fitted = Create<float>(c);
            fitted.Train(singleX, new Vector<float>(y.Select(v => (float)v).ToArray()));

            AssertClose(c.InterceptValue, fitted.Intercept, 1e-5, $"{c}, intercept");
            for (int j = 0; j < c.Coefficients.Length; j++)
            {
                AssertClose(c.Coefficients[j], fitted.Coefficients[j], 1e-5, $"{c}, coefficient {j}");
            }
        }
    }

    [Fact]
    public void SimpleRegression_MatchesLeastSquares_OnYears()
    {
        // The normal equations in single precision gave 2.013 for this exact slope of 2.
        var x = new Matrix<float>(34, 1);
        var y = new Vector<float>(34);
        for (int i = 0; i < 34; i++)
        {
            x[i, 0] = 1990 + i;
            y[i] = 2 * i + 7;
        }

        var model = new SimpleRegression<float>();
        model.Train(x, y);

        Assert.Equal(2.0, model.Coefficients[0], 5);
        AssertClose(7.0 - 2.0 * 1990.0, model.Intercept, 1e-6, "intercept");
    }

    /// <summary>
    /// The models that take a regularizer argument and fit one linear system. Every one of them is a plain linear
    /// model with these settings.
    /// </summary>
    private static IEnumerable<RegressionBase<double>> RegularizedModels(
        IRegularization<double, Matrix<double>, Vector<double>> regularizer)
    {
        yield return new MultipleRegression<double>(null, regularizer);
        yield return new MultivariateRegression<double>(null, regularizer);
        yield return new PolynomialRegression<double>(new PolynomialRegressionOptions<double> { Degree = 1 }, regularizer);
        yield return new WeightedRegression<double>(new WeightedRegressionOptions<double> { Order = 1 }, regularizer);
        yield return new HarRvModel<double>(null, regularizer);
        yield return new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = 0.0 }, regularizer);
    }

    [Fact]
    public void L2Regularizer_IsRidge()
    {
        // The penalty used to be (1 - strength) X'X, so a strength of 0.01 halved every coefficient.
        foreach (var c in Cases("ridge").Where(c => c.Intercept))
        {
            var (x, y) = Data(c.Dataset);
            var regularizer = new L2Regularization<double, Matrix<double>, Vector<double>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = c.Alpha });
            foreach (var model in RegularizedModels(regularizer))
            {
                model.Train(x, y);
                AssertMatches(c, model, x, DirectTolerance);
            }
        }
    }

    [Fact]
    public void L2Regularizer_OnSimpleRegression_ShrinksTheSlopeOnly()
    {
        var (x, y) = Data("uncentred");
        var years = x.GetSubMatrix(0, 0, x.Rows, 1);
        var ridge = new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = 50.0 });
        ridge.Train(years, y);

        var model = new SimpleRegression<double>(null, new L2Regularization<double, Matrix<double>, Vector<double>>(
            new RegularizationOptions { Type = RegularizationType.L2, Strength = 50.0 }));
        model.Train(years, y);

        Assert.Equal(ridge.Coefficients[0], model.Coefficients[0], 12);
        Assert.Equal(y.Average(), model.Predict(years).Average(), 9);
    }

    [Fact]
    public void L1Regularizer_IsLasso_WithStrengthOverRows()
    {
        // The strength multiplies the penalty next to 1/2 ||y - Xb||^2; scikit-learn divides that term by the rows.
        // The regularizer path stops at the default tolerance, so the objective is compared.
        foreach (var c in Cases("lasso").Where(c => c.Intercept))
        {
            var (x, y) = Data(c.Dataset);
            double strength = c.Alpha * x.Rows;
            double Objective(double[] predictions, IEnumerable<double> coefficients)
                => 0.5 * predictions.Select((p, i) => (y[i] - p) * (y[i] - p)).Sum()
                    + strength * coefficients.Sum(Math.Abs);

            double mean = y.Average();
            double allowedGap = 1e-4 * y.Sum(v => (v - mean) * (v - mean));
            double optimum = Objective(c.Predictions, c.Coefficients);
            var regularizer = new L1Regularization<double, Matrix<double>, Vector<double>>(
                new RegularizationOptions { Type = RegularizationType.L1, Strength = strength });
            foreach (var model in RegularizedModels(regularizer))
            {
                model.Train(x, y);
                double reached = Objective(model.Predict(x).ToArray(), model.Coefficients);
                Assert.True(
                    reached >= optimum - 1e-9 * (1.0 + optimum) && reached <= optimum + allowedGap + 1e-9,
                    $"{model.GetType().Name}, {c}: objective {reached:R}, optimum {optimum:R}.");
            }
        }
    }

    [Fact]
    public void GeneralizedAdditiveModel_L2Penalty_LeavesTheMeanAlone()
    {
        // A huge penalty removes every basis function. What is left is the unpenalized intercept: the mean.
        var (x, y) = Data("uncentred");
        var model = new GeneralizedAdditiveModel<double>(null, new L2Regularization<double, Matrix<double>, Vector<double>>(
            new RegularizationOptions { Type = RegularizationType.L2, Strength = 1e12 }));
        model.Train(x, y);

        double mean = y.Average();
        Assert.All(model.Predict(x), p => Assert.Equal(mean, p, 6));
    }

    [Theory]
    [InlineData(MatrixDecompositionType.Cholesky)]
    [InlineData(MatrixDecompositionType.Svd)]
    [InlineData(MatrixDecompositionType.Qr)]
    [InlineData(MatrixDecompositionType.Lu)]
    public void Ridge_GivesTheSameFit_WithEverySolver(MatrixDecompositionType solver)
    {
        foreach (var c in Cases("ridge").Where(c => c.Dataset is "uncentred" or "collinear"))
        {
            var (x, y) = Data(c.Dataset);
            var model = new RidgeRegression<double>(new RidgeRegressionOptions<double>
            {
                Alpha = c.Alpha, UseIntercept = c.Intercept, DecompositionType = solver,
            });
            model.Train(x, y);
            AssertMatches(c, model, x, DirectTolerance);
        }
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("ridge")]
    [InlineData("lasso")]
    [InlineData("elasticNet")]
    public void SavedAndClonedModels_PredictTheSame_AndACloneRetrainsTheSame(string kind)
    {
        // The last case of each model has settings that are not the defaults.
        var c = Cases(kind).Last(k => k.Dataset == "uncentred");
        var (x, y) = Data(c.Dataset);
        var model = Create<double>(c);
        model.Train(x, y);
        var expected = model.Predict(x).ToArray();

        var loaded = Create<double>(c);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        var clone = model.Clone();
        Assert.Equal(expected, clone.Predict(x).ToArray());
        clone.Train(x, y);
        Assert.Equal(expected, clone.Predict(x).ToArray());
    }

    [Theory]
    [InlineData(1e200)]
    [InlineData(1e-200)]
    public void LeastSquares_DoesNotDependOnTheUnitsOfAFeature(double unit)
    {
        var options = new RegressionOptions<double> { UseIntercept = false };
        var single = new MultipleRegression<double>(options);
        single.Train(
            new Matrix<double>(new[,] { { unit }, { 2.0 * unit } }), new Vector<double>(new[] { 1.0, 2.0 }));
        AssertClose(1.0, single.Coefficients[0] * unit, 1e-14, "one feature");

        // More features than rows, and a collinear pair: the two ways to the smallest-norm solution.
        var wide = new MultipleRegression<double>(options);
        wide.Train(new Matrix<double>(new[,] { { unit, unit } }), new Vector<double>(new[] { 1.0 }));
        AssertClose(0.5, wide.Coefficients[0] * unit, 1e-14, "more features than rows");
        var collinear = new MultipleRegression<double>(options);
        collinear.Train(
            new Matrix<double>(new[,] { { unit, unit }, { 2.0 * unit, 2.0 * unit }, { unit, unit } }),
            new Vector<double>(new[] { 1.0, 2.0, 1.0 }));
        AssertClose(0.5, collinear.Coefficients[0] * unit, 1e-13, "collinear features");
    }

    /// <summary>Stands for a factorization of B'B: keeps what it is asked to solve and answers with (4, 0, 0, ...).</summary>
    private sealed class FixedAnswer : IMatrixDecomposition<double>
    {
        public double[] RightHandSide { get; private set; } = Array.Empty<double>();

        public Matrix<double> A => new(0, 0);

        public Vector<double> Solve(Vector<double> b)
        {
            RightHandSide = b.ToArray();
            var solution = new Vector<double>(b.Length);
            solution[0] = 4.0;
            return solution;
        }

        public Matrix<double> Invert() => throw new NotSupportedException();
    }

    [Fact]
    public void AdditiveModel_SolvesWithTheSuppliedDecomposition()
    {
        var (x, y) = Data("uncentred");
        var supplied = new FixedAnswer();
        GeneralizedAdditiveModelOptions<double> Options()
            => new() { NumSplines = 3, Degree = 3, DecompositionMethod = supplied };

        var model = new GeneralizedAdditiveModel<double>(Options());
        model.Train(x, y);

        // The first basis column is the intercept: its product with the targets is their sum, and 4 is its coefficient.
        AssertClose(y.Sum(), supplied.RightHandSide[0], 1e-12, "right-hand side");
        Assert.All(model.Predict(x), prediction => Assert.Equal(4.0, prediction));

        var penalty = new AiDotNet.Regularization.L2Regularization<double, Matrix<double>, Vector<double>>();
        Assert.Throws<NotSupportedException>(
            () => new GeneralizedAdditiveModel<double>(Options(), penalty).Train(x, y));
    }

    [Fact]
    public void Retraining_StartsFresh_ByDefault()
    {
        Assert.False(new LassoRegressionOptions<double>().WarmStart);
        Assert.False(new ElasticNetRegressionOptions<double>().WarmStart);
        var (x, y) = Data("uncentred");
        var model = new LassoRegression<double>(new LassoRegressionOptions<double> { Alpha = 0.1 });
        model.Train(x, y);
        int first = model.IterationsUsed;
        var coefficients = model.Coefficients.ToArray();

        model.Train(x, y);

        Assert.Equal(first, model.IterationsUsed);
        Assert.Equal(coefficients, model.Coefficients.ToArray());
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("ridge")]
    [InlineData("lasso")]
    [InlineData("elasticNet")]
    public void InvalidInput_IsRejected(string kind)
    {
        var c = Cases(kind).First();
        var (x, y) = Data("uncentred");
        Assert.Throws<ArgumentException>(() => Create<double>(c).Train(x, new Vector<double>(3)));

        x[4, 1] = double.NaN;
        Assert.Throws<ArgumentException>(() => Create<double>(c).Train(x, y));
        x[4, 1] = 0.0;
        y[2] = double.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => Create<double>(c).Train(x, y));
    }
}
