using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using static AiDotNet.Tests.ModelFamilyTests.Regression.BayesianIsotonicReferences;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// The penalized-spline additive model (Eilers and Marx 1996) against pyGAM 0.12.0. The values come from
/// scripts/reference-fixtures/generalized_additive_models.py.
/// </summary>
public class GeneralizedAdditiveModelPaperTests
{
    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/generalized_additive_models.json")));
        return document.RootElement.Clone();
    });

    private static TEnum Parse<TEnum>(JsonElement c, string name) where TEnum : struct
        => Enum.TryParse<TEnum>(c.GetProperty(name).GetString(), out var value) ? value : throw new InvalidDataException(name);

    private static GeneralizedAdditiveModelOptions<double> Options(JsonElement c) => new()
    {
        Distribution = Parse<AdditiveModelDistribution>(c, "distribution"),
        Link = Parse<AdditiveModelLink>(c, "link"),
        NumSplines = c.GetProperty("splines").GetInt32(),
        Degree = c.GetProperty("degree").GetInt32(),
        Smoothing = Optional(c, "smoothing"),
        Tolerance = 1e-9,
    };

    private static (Matrix<double> X, Vector<double> Y) Data(string distribution)
        => (Rows(Reference.Value.GetProperty("x")),
            new Vector<double>(Numbers(Reference.Value.GetProperty("targets").GetProperty(distribution))));

    private static void Close(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double size = expected.Max(v => Math.Abs(v));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * size, $"{what}, value {i}: expected {expected[i]:R}, got {actual[i]:R}.");
        }
    }

    [Theory]
    [InlineData("Normal")]
    [InlineData("Poisson")]
    [InlineData("Gamma")]
    [InlineData("InverseGaussian")]
    [InlineData("Binomial")]
    public void PredictionsIntervalsAndSmoothing_MatchPyGam(string distribution)
    {
        var (x, y) = Data(distribution);
        var at = Rows(Reference.Value.GetProperty("at"));
        var cases = Reference.Value.GetProperty("cases").EnumerateArray()
            .Where(c => c.GetProperty("distribution").GetString() == distribution).ToArray();
        Assert.True(cases.Length >= 3);
        foreach (var c in cases)
        {
            string name = $"{distribution}, link {c.GetProperty("link")}, splines {c.GetProperty("splines")}, " +
                $"smoothing {c.GetProperty("smoothing")}, weighted {c.GetProperty("weighted")}";
            var model = new GeneralizedAdditiveModel<double>(Options(c));
            if (c.GetProperty("weighted").GetBoolean()) model.Train(x, y, new Vector<double>(Numbers(Reference.Value.GetProperty("weights"))));
            else model.Train(x, y);

            // pyGAM adds a small ridge of its own, which moves its predictions by up to 1e-7.
            Close(Numbers(c.GetProperty("predictions")), model.Predict(at).ToArray(), 1e-5, name + ", predictions");
            Close(new[] { c.GetProperty("chosen").GetDouble() }, new[] { model.Smoothing }, 1e-12, name + ", smoothing");
            Close(new[] { c.GetProperty("freedom").GetDouble() }, new[] { model.EffectiveDegreesOfFreedom }, 1e-5, name + ", freedom");
            Close(new[] { c.GetProperty("dispersion").GetDouble() }, new[] { model.Dispersion }, 1e-5, name + ", dispersion");
            var (lower, upper) = model.PredictMeanInterval(at, 0.9);
            Close(Numbers(c.GetProperty("lower")), lower.ToArray(), 1e-4, name + ", lower end");
            Close(Numbers(c.GetProperty("upper")), upper.ToArray(), 1e-4, name + ", upper end");
        }
    }

    [Fact]
    public void TheDefaultOptions_ArePyGams()
    {
        var c = Reference.Value.GetProperty("cases")[0];
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        Close(Numbers(c.GetProperty("predictions")), model.Predict(Rows(Reference.Value.GetProperty("at"))).ToArray(), 1e-5, "defaults");
    }

    [Fact]
    public void PartialEffects_AddUpToThePrediction_AndAverageToZero()
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        var effects = Enumerable.Range(0, 2).Select(f => model.PartialEffect(f, x.GetColumn(f)).ToArray()).ToArray();
        double[] predictions = model.Predict(x).ToArray();
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.Equal(predictions[i], model.Intercept + effects[0][i] + effects[1][i], 9);
        }

        Assert.All(effects, effect => Assert.Equal(0.0, effect.Average(), 9));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.PartialEffect(2, x.GetColumn(0)));
    }

    [Fact]
    public void ALineIsLeftAlone_ByTheStrongestSmoothing()
    {
        // The penalty is 0 for a straight line, so even an extreme smoothing returns least squares on the features.
        var x = new Matrix<double>(20, 1);
        for (int i = 0; i < 20; i++) x[i, 0] = i * 0.5;
        var y = new Vector<double>(Enumerable.Range(0, 20).Select(i => 3.0 - 2.0 * x[i, 0]).ToArray());
        var model = new GeneralizedAdditiveModel<double>(new() { Smoothing = 1e6 });
        model.Train(x, y);
        double[] predictions = model.Predict(new Matrix<double>(new double[,] { { -4.0 }, { 3.3 }, { 20.0 } })).ToArray();
        Close(new[] { 11.0, -3.6, -37.0 }, predictions, 1e-7, "line");
        Assert.Equal(2.0, model.EffectiveDegreesOfFreedom, 3);
    }

    [Fact]
    public void AFeatureThatIsSwitchedOff_NoLongerMattersToThePrediction()
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        Assert.Equal(new[] { 0, 1 }, model.GetActiveFeatureIndices().ToArray());
        double[] effect = model.PartialEffect(1, x.GetColumn(1)).ToArray();
        model.SetActiveFeatureIndices(new[] { 1 });
        Assert.Equal(new[] { 1 }, model.GetActiveFeatureIndices().ToArray());
        Close(effect.Select(v => v + model.Intercept).ToArray(), model.Predict(x).ToArray(), 1e-12, "one feature");
    }

    [Fact]
    public void TheGradient_VanishesAtALeastSquaresFit_AndMatchesDifferences()
    {
        var (normalX, normalY) = Data("Normal");
        var leastSquares = new GeneralizedAdditiveModel<double>(new() { NumSplines = 6, Smoothing = 0.0 });
        leastSquares.Train(normalX, normalY);
        Assert.All(leastSquares.ComputeGradients(normalX, normalY).ToArray(), value => Assert.Equal(0.0, value, 7));

        var (x, y) = Data("Poisson");
        var model = new GeneralizedAdditiveModel<double>(new() { Distribution = AdditiveModelDistribution.Poisson, NumSplines = 6 });
        model.Train(x, y);
        double[] gradient = model.ComputeGradients(x, y).ToArray();
        double[] parameters = model.GetParameters().ToArray();
        Assert.Equal(parameters.Length, gradient.Length);

        double HalfMeanSquare(double[] at)
        {
            var moved = model.WithParameters(new Vector<double>(at));
            return moved.Predict(x).ToArray().Zip(y.ToArray(), (p, t) => 0.5 * (p - t) * (p - t)).Average();
        }

        for (int j = 0; j < parameters.Length; j++)
        {
            double[] up = (double[])parameters.Clone();
            double[] down = (double[])parameters.Clone();
            up[j] += 1e-5;
            down[j] -= 1e-5;
            Assert.Equal((HalfMeanSquare(up) - HalfMeanSquare(down)) / 2e-5, gradient[j], 5);
        }
    }

    [Fact]
    public void SettingsThatCannotWork_AreRefused()
    {
        var (x, y) = Data("Normal");
        void Refused<TException>(GeneralizedAdditiveModelOptions<double> options) where TException : Exception
            => Assert.ThrowsAny<TException>(() => new GeneralizedAdditiveModel<double>(options).Train(x, y));

        Refused<ArgumentOutOfRangeException>(new() { NumSplines = 3 });
        Refused<ArgumentOutOfRangeException>(new() { Smoothing = -1.0 });
        Refused<ArgumentOutOfRangeException>(new() { PenaltyOrder = 20 });
        Refused<ArgumentException>(new() { Smoothing = null, SmoothingCandidates = Array.Empty<double>() });
        Refused<ArgumentException>(new() { Link = AdditiveModelLink.Logit });
        foreach (var link in new[] { AdditiveModelLink.Identity, AdditiveModelLink.Log, AdditiveModelLink.Inverse })
            Refused<ArgumentException>(new() { Distribution = AdditiveModelDistribution.Binomial, Link = link });
        var binomial = new GeneralizedAdditiveModel<double>(new() { Distribution = AdditiveModelDistribution.Binomial });
        var singleClass = new Vector<double>(Enumerable.Repeat(1.0, x.Rows).ToArray());
        Assert.Contains("Binomial", Assert.Throws<ArgumentException>(() => binomial.Train(x, singleClass)).Message);
        Refused<ArgumentException>(new() { Distribution = AdditiveModelDistribution.Poisson });
        Assert.Throws<NotSupportedException>(() => new GeneralizedAdditiveModel<double>(
            null, new L1Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions { Strength = 1.0 })).Train(x, y));
        Assert.Throws<InvalidOperationException>(() => new GeneralizedAdditiveModel<double>().Predict(x));
    }
}
