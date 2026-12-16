using System;
using AiDotNet.Classification;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Issue #2968 bug 2: the cumulative-link gradient used the logistic derivative c(1 - c) for every link, so probit and
/// complementary log-log fits stopped short of the maximum-likelihood estimate (cloglog class probabilities off by up
/// to 0.04). The reference is statsmodels 0.15's OrderedModel, the MLE of the same cumulative-link model
/// P(Y &lt;= k) = F(alpha_k - x . beta), with distr="probit" and, for the complementary log-log link, distr=gumbel_l
/// (F(z) = 1 - exp(-exp(z))), fitted by BFGS to gradient 1e-10 on the data below.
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
                new[] { 0.36139954421474585, 0.31567458266978987, 0.21060432222440562, 0.11232155089105866 },
                new[] { 0.25911008195329355, 0.3076618319371711, 0.25519920573891874, 0.1780288803706166 },
                new[] { 0.13839110081836825, 0.2539112446309736, 0.29258796772503104, 0.3151096868256271 },
                new[] { 0.0812284853117391, 0.1988519013557813, 0.2882553694295253, 0.4316642439029543 },
                new[] { 0.3519984102949303, 0.31597435519461703, 0.2148199228052312, 0.11720731170522147 }
            }
        },
        {
            OrdinalLinkFunction.ComplementaryLogLog, new[]
            {
                new[] { 0.328463548832122, 0.3380366452522579, 0.2396276450078575, 0.09387216090776263 },
                new[] { 0.27810783223030666, 0.314795543337303, 0.2628466743384703, 0.14424995009392005 },
                new[] { 0.14937304315978517, 0.21054460844344042, 0.25765735892896663, 0.3824249894678078 },
                new[] { 0.10060561793002934, 0.15293772279471327, 0.21386336519959237, 0.532593294075665 },
                new[] { 0.3413524148042253, 0.34250372928527584, 0.23248144147077687, 0.083662414439722 }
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
                    $"{link} row {i} class {k}: {probabilities[i, k]:R}, statsmodels gives {expected[i][k]:R}");
            }
        }
    }
}
