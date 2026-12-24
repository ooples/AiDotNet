using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.ModelFamilyTests.Regression.BayesianIsotonicReferences;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Bayesian linear regression with the evidence approximation (Bishop 2006, Sec. 3.5) against scikit-learn's BayesianRidge,
/// on data that is uncentred, unscaled, collinear, wide, of tiny scale or has a constant feature.
/// </summary>
public class BayesianRegressionPaperTests
{
    private const double Tolerance = 1e-7;

    [Fact]
    public void FractionalWeightsKeepEstimatedNoiseAndVariancePositive()
    {
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double>
        {
            Alpha = 1.0, Beta = null, MaxIterations = 1,
        });
        model.Train(new Matrix<double>(new double[,] { { -100 }, { 100 } }),
            new Vector<double>(new[] { -1.0, 1.0 }), new Vector<double>(new[] { 0.01, 0.01 }));
        Assert.True(model.NoisePrecision > 0.0);
        Assert.True(model.PredictWithUncertainty(new Matrix<double>(new double[,] { { 0 } })).Variance[0] > 0.0);
    }

    [Fact]
    public void LargeCollinearFeaturesKeepPriorVarianceInTheNullSpace()
    {
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double>
        {
            Alpha = 1.0, Beta = null, MaxIterations = 1, UseIntercept = false,
        });
        model.Train(new Matrix<double>(new double[,] { { -1e6, -1e6 }, { 1e6, 1e6 } }),
            new Vector<double>(new[] { -1.0, 1.0 }));
        var variance = model.PredictWithUncertainty(new Matrix<double>(new double[,] { { 1, -1 }, { 0, 0 } })).Variance;
        Close(2.0, variance[0] - variance[1], "null-space variance");
    }

    private static void Close(double expected, double actual, string what, double tolerance = Tolerance)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * (1.0 + Math.Abs(expected)), $"{what}: expected {expected:R}, got {actual:R}.");

    private static BayesianRegressionOptions<T> Options<T>(JsonElement c) => new()
    {
        UseIntercept = c.GetProperty("intercept").GetBoolean(),
        Alpha = Optional(c, "prior"),
        Beta = Optional(c, "noise"),
    };

    private static (Matrix<double> X, Vector<double> Y, Vector<double> Weights) Data(string name)
    {
        var data = LinearData.Value.GetProperty(name);
        return (Rows(data.GetProperty("x")), new Vector<double>(Numbers(data.GetProperty("y"))),
            new Vector<double>(Numbers(data.GetProperty("weights"))));
    }

    [Theory]
    [InlineData("uncentred")]
    [InlineData("constantFeature")]
    [InlineData("collinear")]
    [InlineData("wide")]
    [InlineData("tinyTarget")]
    [InlineData("unscaled")]
    public void PosteriorAndPredictions_MatchBayesianRidge(string dataset)
    {
        var (x, y, weights) = Data(dataset);
        var at = Rows(LinearData.Value.GetProperty(dataset).GetProperty("x"), shift: 0.25);
        int checkedCases = 0;
        foreach (var c in Values.Value.GetProperty("bayesian").EnumerateArray().Where(c => c.GetProperty("dataset").GetString() == dataset))
        {
            string name = $"{dataset}, weighted {c.GetProperty("weighted")}, intercept {c.GetProperty("intercept")}, " +
                $"prior {c.GetProperty("prior")}, noise {c.GetProperty("noise")}";
            var model = new BayesianRegression<double>(Options<double>(c));
            if (c.GetProperty("weighted").GetBoolean()) model.Train(x, y, weights);
            else model.Train(x, y);

            Close(c.GetProperty("interceptValue").GetDouble(), model.Intercept, name + ", intercept");
            foreach (var (expected, actual) in new[]
            {
                (c.GetProperty("priorPrecision").GetDouble(), model.PriorPrecision), (c.GetProperty("noisePrecision").GetDouble(), model.NoisePrecision),
            })
            {
                Assert.True(Math.Abs(expected - (actual ?? double.NaN)) <= 1e-6 * expected, $"{name}, precision: expected {expected:R}, got {actual:R}.");
            }

            double[] coefficients = Numbers(c.GetProperty("coefficients"));
            Assert.Equal(coefficients.Length, model.Coefficients.Length);
            for (int j = 0; j < coefficients.Length; j++) Close(coefficients[j], model.Coefficients[j], $"{name}, coefficient {j}");

            var (mean, variance) = model.PredictWithUncertainty(at);
            double[] means = Numbers(c.GetProperty("predictions")), variances = Numbers(c.GetProperty("variances"));
            for (int i = 0; i < means.Length; i++)
            {
                Close(means[i], mean[i], $"{name}, mean {i}");
                Assert.True(Math.Abs(variances[i] - variance[i]) <= Tolerance * variances[i],
                    $"{name}, variance {i}: expected {variances[i]:R}, got {variance[i]:R}.");
            }

            checkedCases++;
        }

        Assert.Equal(16, checkedCases);
    }

    [Fact]
    public void FractionalWeights_KeepEstimatedNoisePrecisionAndVariancePositive()
    {
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double>
        {
            UseIntercept = false, Alpha = 1, Beta = null, MaxIterations = 1
        });
        model.Train(new Matrix<double>(new double[,] { { -100 }, { 100 } }),
            new Vector<double>(new[] { -1.0, 1.0 }), new Vector<double>(new[] { 0.01, 0.01 }));

        double expected = (0.02 + 2e-6) / (0.02 / (201 * 201) + 200.0 / 201 + 2e-6);
        Assert.True(model.NoisePrecision > 0.0);
        Close(expected, model.NoisePrecision ?? double.NaN, "EM precision");
        double variance = model.PredictWithUncertainty(new Matrix<double>(1, 1)).Variance[0];
        Assert.True(variance > 0.0);
        Close(1.0 / expected, variance, "noise variance");
    }

    [Fact]
    public void LargeCollinearFeatures_RetainPriorVarianceOnTheirDifference()
    {
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double>
        {
            UseIntercept = false, Alpha = 1, Beta = null, MaxIterations = 1
        });
        model.Train(new Matrix<double>(new double[,] { { -1e6, -1e6 }, { 1e6, 1e6 } }),
            new Vector<double>(new[] { -1.0, 1.0 }));

        Close(0.5e-6, model.Coefficients[0], "first duplicate", 1e-12);
        Close(0.5e-6, model.Coefficients[1], "second duplicate", 1e-12);
        var variances = model.PredictWithUncertainty(new Matrix<double>(new double[,] { { 1, -1 }, { 1, 1 } })).Variance;
        double noise = 1.0 / (model.NoisePrecision ?? double.NaN);
        Close(2.0 + noise, variances[0], "null direction");
        Close(noise, variances[1], "observed direction");
    }

    [Fact]
    public void WideDesign_PreservesThePriorOnDirectionsOutsideTheReducedBasis()
    {
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double>
        {
            UseIntercept = false, Alpha = 2, Beta = 4
        });
        model.Train(new Matrix<double>(new double[,] { { 1, 0, 1 }, { 0, 1, 0 } }),
            new Vector<double>(new[] { 1.0, 2.0 }));
        var variance = model.PredictWithUncertainty(new Matrix<double>(new double[,] { { 1, 0, -1 }, { 1, 0, 1 } })).Variance;
        Close(0.25 + 2.0 / 2.0, variance[0], "unobserved direction");
        Close(0.25 + 2.0 / (2.0 + 4.0 * 2.0), variance[1], "observed direction");
    }

    [Fact]
    public void WellConditionedPosterior_UsesTheRequestedDecomposition()
    {
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double>
        {
            UseIntercept = false, Alpha = 1, Beta = 1, DecompositionType = (MatrixDecompositionType)(-1)
        });
        Assert.Throws<ArgumentException>(() => model.Train(
            new Matrix<double>(new double[,] { { 1, 0 }, { 0, 1 } }), new Vector<double>(new[] { 1.0, 2.0 })));
    }

    [Fact]
    public void SinglePrecision_MatchesTheDoubleReference()
    {
        foreach (var c in Values.Value.GetProperty("bayesian").EnumerateArray().Where(
            c => c.GetProperty("dataset").GetString() == "collinear" && !c.GetProperty("weighted").GetBoolean()))
        {
            var (x, y, _) = Data("collinear");
            var single = new Matrix<float>(x.Rows, x.Columns);
            for (int i = 0; i < x.Rows; i++)
            {
                for (int j = 0; j < x.Columns; j++) single[i, j] = (float)x[i, j];
            }

            var model = new BayesianRegression<float>(Options<float>(c));
            model.Train(single, new Vector<float>(y.Select(value => (float)value).ToArray()));
            double[] coefficients = Numbers(c.GetProperty("coefficients"));
            for (int j = 0; j < coefficients.Length; j++) Close(coefficients[j], model.Coefficients[j], $"coefficient {j}", 1e-5);
        }
    }

    public static IEnumerable<object[]> Decompositions()
        => new[] { MatrixDecompositionType.Lu, MatrixDecompositionType.Cholesky, MatrixDecompositionType.Svd, MatrixDecompositionType.Qr }
            .Select(kind => new object[] { kind });

    [Theory]
    [MemberData(nameof(Decompositions))]
    public void EveryDecomposition_GivesTheSamePosterior(MatrixDecompositionType kind)
    {
        var (x, y, _) = Data("collinear");
        var reference = new BayesianRegression<double>();
        reference.Train(x, y);
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double> { DecompositionType = kind });
        model.Train(x, y);
        var expected = reference.PredictWithUncertainty(x).Variance;
        var actual = model.PredictWithUncertainty(x).Variance;
        for (int i = 0; i < x.Rows; i++) Close(expected[i], actual[i], $"{kind}, variance {i}");
    }

    [Theory]
    [InlineData(KernelType.Linear)]
    [InlineData(KernelType.RBF)]
    public void SavedAndClonedModels_PredictAndRetrainAlike(KernelType kernel)
    {
        var (x, y, weights) = Data("collinear");
        var model = new BayesianRegression<double>(new BayesianRegressionOptions<double> { KernelType = kernel, Gamma = 0.3, Beta = 4.0 });
        model.Train(x, y, weights);
        var expected = model.PredictWithUncertainty(x);

        // The loading model starts from the defaults, so its settings have to come from the file.
        var loaded = new BayesianRegression<double>();
        loaded.Deserialize(model.Serialize());
        var retrained = new BayesianRegression<double>(new BayesianRegressionOptions<double> { KernelType = kernel, Gamma = 0.3, Beta = 4.0 });
        retrained.Train(x, y);
        var second = retrained.PredictWithUncertainty(x);
        foreach (var copy in new[] { loaded, Assert.IsType<BayesianRegression<double>>(model.Clone()) })
        {
            AssertSame(expected, copy.PredictWithUncertainty(x));
            copy.Train(x, y);
            AssertSame(second, copy.PredictWithUncertainty(x));
        }

        AssertSame(expected, model.PredictWithUncertainty(x));
    }

    private static void AssertSame((Vector<double> Mean, Vector<double> Variance) expected, (Vector<double> Mean, Vector<double> Variance) actual)
    {
        for (int i = 0; i < expected.Mean.Length; i++)
        {
            Close(expected.Mean[i], actual.Mean[i], $"mean {i}", 1e-12);
            Close(expected.Variance[i], actual.Variance[i], $"variance {i}", 1e-12);
        }
    }

    [Fact]
    public void IterationLimitAndTolerance_AreUsed()
    {
        var (x, y, _) = Data("uncentred");
        var full = new BayesianRegression<double>();
        full.Train(x, y);
        var limited = new BayesianRegression<double>(new BayesianRegressionOptions<double> { MaxIterations = 1 });
        limited.Train(x, y);
        var loose = new BayesianRegression<double>(new BayesianRegressionOptions<double> { Tolerance = 1e6 });
        loose.Train(x, y);
        Assert.NotEqual(full.Coefficients[0], limited.Coefficients[0]);
        Assert.NotEqual(full.Coefficients[0], loose.Coefficients[0]);
        Assert.NotEqual(limited.Coefficients[0], loose.Coefficients[0]);
    }

    [Fact]
    public void InvalidSettings_AreRejected()
    {
        var (x, y, _) = Data("uncentred");
        foreach (var options in new[]
        {
            new BayesianRegressionOptions<double> { Alpha = 0.0 },
            new BayesianRegressionOptions<double> { Alpha = double.NaN },
            new BayesianRegressionOptions<double> { Beta = -1.0 },
            new BayesianRegressionOptions<double> { MaxIterations = 0 },
            new BayesianRegressionOptions<double> { Tolerance = double.NaN },
        })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new BayesianRegression<double>(options).Train(x, y));
        }

        var untrained = new BayesianRegression<double>();
        Assert.Null(untrained.PriorPrecision);
        Assert.Null(untrained.NoisePrecision);
        Assert.Throws<InvalidOperationException>(() => untrained.PredictWithUncertainty(x));
    }
}
