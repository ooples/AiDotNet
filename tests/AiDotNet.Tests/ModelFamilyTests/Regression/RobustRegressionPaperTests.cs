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
/// Robust regression with every weight function against statsmodels (scripts/reference-fixtures/robust_beta_isotonic.py).
/// </summary>
public class RobustRegressionPaperTests
{
    [Theory]
    [InlineData(WeightFunction.Huber, true)]
    [InlineData(WeightFunction.Huber, false)]
    [InlineData(WeightFunction.Bisquare, true)]
    [InlineData(WeightFunction.Bisquare, false)]
    [InlineData(WeightFunction.Andrews, true)]
    [InlineData(WeightFunction.Andrews, false)]
    public void WithDefaultConstants_MatchesStatsmodels(WeightFunction function, bool intercept)
    {
        var data = RobustBetaIsotonicReferenceTests.Reference.Value.GetProperty("robust");
        double[][] rows = data.GetProperty("x").EnumerateArray().Select(RobustBetaIsotonicReferenceTests.Numbers).ToArray();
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
        model.Train(x, new Vector<double>(RobustBetaIsotonicReferenceTests.Numbers(data.GetProperty("y"))));

        double[] coefficients = RobustBetaIsotonicReferenceTests.Numbers(expected.GetProperty("coefficients"));
        Assert.Equal(2, model.Coefficients.Length);
        Assert.Equal(coefficients[0], model.Coefficients[0], 8);
        Assert.Equal(coefficients[1], model.Coefficients[1], 8);
        Assert.Equal(expected.GetProperty("interceptValue").GetDouble(), model.Intercept, 8);
        var copy = model.WithParameters(model.GetParameters());
        Assert.Equal(model.Predict(x).ToArray(), copy.Predict(x).ToArray());
    }

    [Fact]
    public void KeepsAGivenConstant()
    {
        var options = new RobustRegressionOptions<double> { TuningConstant = 2.5 };
        Assert.Equal(2.5, options.TuningConstant);
        options.WeightFunction = WeightFunction.Bisquare;
        Assert.Equal(2.5, options.TuningConstant);
        Assert.Equal(1.345, new RobustRegressionOptions<double>().TuningConstant);
    }

    [Fact]
    public void Options_CopiedWithDefaults_KeepFollowingTheWeightFunction()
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
}
