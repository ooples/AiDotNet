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
/// Beta regression with every link against statsmodels (scripts/reference-fixtures/robust_beta_isotonic.py).
/// </summary>
public class BetaRegressionPaperTests
{
    [Theory]
    [InlineData(BetaLinkFunction.Logit)]
    [InlineData(BetaLinkFunction.Probit)]
    [InlineData(BetaLinkFunction.CLogLog)]
    [InlineData(BetaLinkFunction.Log)]
    public async Task MatchesStatsmodels_WithEveryLink(BetaLinkFunction link)
    {
        var expected = RobustBetaIsotonicReferenceTests.CaseOf("beta", "link", link.ToString());
        var x = RobustBetaIsotonicReferenceTests.Column(RobustBetaIsotonicReferenceTests.Numbers(RobustBetaIsotonicReferenceTests.Reference.Value.GetProperty("beta").GetProperty("x")));

        var model = new BetaRegression<double>(new BetaRegressionOptions
        {
            LinkFunction = link, MaxIterations = 5000, Tolerance = 1e-13,
        });
        await model.TrainAsync(x, new Vector<double>(RobustBetaIsotonicReferenceTests.Numbers(expected.GetProperty("y"))));

        // The complementary log-log derivative had the wrong sign: its slope stayed at zero.
        Assert.Equal(expected.GetProperty("interceptValue").GetDouble(), model.MeanIntercept, 5);
        var slopes = model.MeanCoefficients ?? throw new InvalidOperationException("The model has no coefficients.");
        Assert.Equal(expected.GetProperty("slope").GetDouble(), slopes[0], 5);
        double precision = expected.GetProperty("precision").GetDouble();
        Assert.True(
            Math.Abs(model.Precision - precision) < 1e-4 * precision, $"Precision {model.Precision}, expected {precision}.");
    }
}
