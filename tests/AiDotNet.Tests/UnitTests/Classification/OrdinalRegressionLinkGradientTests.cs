using System;
using AiDotNet.Classification;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Issue #2968 bug 2: the cumulative-link gradient used the logistic derivative c(1 - c) for every link, so probit and
/// complementary log-log fits stopped short of the maximum-likelihood estimate (cloglog class probabilities off by up
/// to 0.04). The reference is the exact MLE of the same cumulative-link model, P(Y &lt;= k) = F(alpha_k - x . beta),
/// computed with scipy.optimize (Nelder-Mead then BFGS, as statsmodels' OrderedModel) on the data below.
/// </summary>
public class OrdinalRegressionLinkGradientTests
{
    // 300 rows: x1 ~ N(0, 1), x2 ~ 100 N(0, 1), latent 0.8 x1 - 0.005 x2 + logistic noise, cut at -1, 0.3, 1.5.
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new ReferenceLcg(12345);
        var x = new Matrix<double>(300, 2);
        var y = new Vector<double>(300);
        for (int i = 0; i < 300; i++)
        {
            x[i, 0] = rng.Normal();
            x[i, 1] = 100 * rng.Normal();
            double u = rng.Uniform();
            double latent = 0.8 * x[i, 0] - 0.005 * x[i, 1] + Math.Log(u / (1 - u));
            y[i] = latent < -1 ? 0 : latent < 0.3 ? 1 : latent < 1.5 ? 2 : 3;
        }

        return (x, y);
    }

    public static TheoryData<OrdinalLinkFunction, double[][]> References => new()
    {
        {
            OrdinalLinkFunction.Probit, new[]
            {
                new[] { 0.3613995427069126, 0.31567458269824517, 0.21060432381065264, 0.1123215507841896 },
                new[] { 0.2591100817722066, 0.30766183186043394, 0.2551992070457779, 0.1780288793215815 },
                new[] { 0.1383910993425655, 0.25391124350146316, 0.29258796958495026, 0.3151096875710211 },
                new[] { 0.0812284839552157, 0.19885189964308397, 0.288255370755344, 0.4316642456463563 },
                new[] { 0.35199840960269035, 0.31597435517485306, 0.21481992405233863, 0.11720731117011796 }
            }
        },
        {
            OrdinalLinkFunction.ComplementaryLogLog, new[]
            {
                new[] { 0.32846354738879635, 0.338036648821996, 0.2396276439498285, 0.09387215983937913 },
                new[] { 0.2781078299406763, 0.31479554616522265, 0.26284667393302297, 0.1442499499610781 },
                new[] { 0.14937304037052035, 0.21054460864410096, 0.25765735781952026, 0.38242499316585843 },
                new[] { 0.1006056153581747, 0.1529377219256084, 0.21386336301708186, 0.532593299699135 },
                new[] { 0.3413524133949677, 0.3425037329080174, 0.23248144031262086, 0.08366241338439406 }
            }
        }
    };

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(References))]
    public void NonLogitLinks_ReachTheMaximumLikelihoodFit(OrdinalLinkFunction link, double[][] expected)
    {
        var (x, y) = Data();
        var model = new OrdinalRegression<double>(new OrdinalRegressionOptions<double>
        {
            LinkFunction = link,
            MaxIterations = 20000,
            Tolerance = 1e-14
        });
        model.Train(x, y);

        var probabilities = model.PredictProbabilities(x);
        for (int i = 0; i < expected.Length; i++)
        {
            for (int k = 0; k < 4; k++)
            {
                Assert.True(Math.Abs(probabilities[i, k] - expected[i][k]) < 2e-4,
                    $"{link} row {i} class {k}: {probabilities[i, k]:R}, the MLE gives {expected[i][k]:R}");
            }
        }
    }
}
