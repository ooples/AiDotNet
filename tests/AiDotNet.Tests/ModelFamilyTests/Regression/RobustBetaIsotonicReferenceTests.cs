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
    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/robust_beta_isotonic.json")));
        return document.RootElement.Clone();
    });

    private static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Matrix<double> Column(double[] values)
    {
        var x = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) x[i, 0] = values[i];
        return x;
    }

    private static JsonElement CaseOf(string section, string key, string value)
        => Reference.Value.GetProperty(section).GetProperty("cases").EnumerateArray()
            .First(c => c.GetProperty(key).GetString() == value);

    [Theory]
    [InlineData(WeightFunction.Huber, true)]
    [InlineData(WeightFunction.Huber, false)]
    [InlineData(WeightFunction.Bisquare, true)]
    [InlineData(WeightFunction.Bisquare, false)]
    [InlineData(WeightFunction.Andrews, true)]
    [InlineData(WeightFunction.Andrews, false)]
    public void RobustRegression_WithDefaultConstants_MatchesStatsmodels(WeightFunction function, bool intercept)
    {
        var data = Reference.Value.GetProperty("robust");
        double[][] rows = data.GetProperty("x").EnumerateArray().Select(Numbers).ToArray();
        var x = new Matrix<double>(rows.Length, 2);
        for (int i = 0; i < rows.Length; i++) (x[i, 0], x[i, 1]) = (rows[i][0], rows[i][1]);
        var expected = data.GetProperty("cases").EnumerateArray().First(c =>
            c.GetProperty("weightFunction").GetString() == function.ToString()
            && c.GetProperty("intercept").GetBoolean() == intercept);

        // The tuning constant is left alone: each weight function has its own default.
        var model = new RobustRegression<double>(new RobustRegressionOptions<double>
        {
            WeightFunction = function, UseIntercept = intercept, MaxIterations = 2000, Tolerance = 1e-12,
        });
        model.Train(x, new Vector<double>(Numbers(data.GetProperty("y"))));

        double[] coefficients = Numbers(expected.GetProperty("coefficients"));
        Assert.Equal(2, model.Coefficients.Length);
        Assert.Equal(coefficients[0], model.Coefficients[0], 8);
        Assert.Equal(coefficients[1], model.Coefficients[1], 8);
        Assert.Equal(expected.GetProperty("interceptValue").GetDouble(), model.Intercept, 8);
        var copy = model.WithParameters(model.GetParameters());
        Assert.Equal(model.Predict(x).ToArray(), copy.Predict(x).ToArray());
    }

    [Fact]
    public void RobustRegression_KeepsAGivenConstant()
    {
        var options = new RobustRegressionOptions<double> { TuningConstant = 2.5 };
        Assert.Equal(2.5, options.TuningConstant);
        options.WeightFunction = WeightFunction.Bisquare;
        Assert.Equal(2.5, options.TuningConstant);
        Assert.Equal(1.345, new RobustRegressionOptions<double>().TuningConstant);
    }

    [Theory]
    [InlineData(BetaLinkFunction.Logit)]
    [InlineData(BetaLinkFunction.Probit)]
    [InlineData(BetaLinkFunction.CLogLog)]
    [InlineData(BetaLinkFunction.Log)]
    public async Task BetaRegression_MatchesStatsmodels_WithEveryLink(BetaLinkFunction link)
    {
        var expected = CaseOf("beta", "link", link.ToString());
        var x = Column(Numbers(Reference.Value.GetProperty("beta").GetProperty("x")));

        var model = new BetaRegression<double>(new BetaRegressionOptions
        {
            LinkFunction = link, MaxIterations = 5000, Tolerance = 1e-13,
        });
        await model.TrainAsync(x, new Vector<double>(Numbers(expected.GetProperty("y"))));

        // The complementary log-log derivative had the wrong sign: its slope stayed at zero.
        Assert.Equal(expected.GetProperty("interceptValue").GetDouble(), model.MeanIntercept, 5);
        var slopes = model.MeanCoefficients ?? throw new InvalidOperationException("The model has no coefficients.");
        Assert.Equal(expected.GetProperty("slope").GetDouble(), slopes[0], 5);
        double precision = expected.GetProperty("precision").GetDouble();
        Assert.True(
            Math.Abs(model.Precision - precision) < 1e-4 * precision, $"Precision {model.Precision}, expected {precision}.");
    }

    [Fact]
    public void RobustRegressionOptions_CopiedWithDefaults_KeepFollowingTheWeightFunction()
    {
        var copy = Copy(new RobustRegressionOptions<double>());
        copy.WeightFunction = WeightFunction.Bisquare;
        Assert.Equal(4.685, copy.TuningConstant);

        var chosen = Copy(new RobustRegressionOptions<double> { TuningConstant = 2.0 });
        chosen.WeightFunction = WeightFunction.Bisquare;
        Assert.Equal(2.0, chosen.TuningConstant);

        static RobustRegressionOptions<double> Copy(RobustRegressionOptions<double> options)
            => Assert.IsType<RobustRegressionOptions<double>>(AiDotNet.Models.CloneEngine.CopyConfiguration(options));
    }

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
