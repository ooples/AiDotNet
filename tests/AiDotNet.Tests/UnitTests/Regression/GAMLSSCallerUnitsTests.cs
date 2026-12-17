using System;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 5: the model standardizes y to fit, but PredictDistributionsAsync and PredictIntervalAsync returned
/// the standardized-scale distributions (standard deviations exactly MLE sigma / std(y)). The reference is the Normal
/// GAMLSS maximum-likelihood fit mu = X b, log sigma = X g, computed with statsmodels 0.15's GenericLikelihoodModel
/// (BFGS, then Newton to tol 1e-14) on the data below.
/// </summary>
public class GAMLSSCallerUnitsTests
{
    [Fact]
    [Trait("category", "unit")]
    public async Task Distributions_AreInTheUnitsOfTheTarget()
    {
        // 300 rows, y = 1 + 2 x1 + e exp(0.2 + 0.6 x2), x1, x2, e ~ N(0, 1).
        var rng = new ReferenceLcg(31);
        var x = new Matrix<double>(300, 2);
        var y = new Vector<double>(300);
        for (int i = 0; i < 300; i++)
        {
            x[i, 0] = rng.Normal();
            x[i, 1] = rng.Normal();
            y[i] = 1 + 2 * x[i, 0] + rng.Normal() * Math.Exp(0.2 + 0.6 * x[i, 1]);
        }

        var model = new GAMLSSRegression<double>(new GAMLSSOptions
        {
            UseRegularization = false,
            MaxOuterIterations = 500,
            Tolerance = 1e-10
        });
        model.Train(x, y);

        var mu = new[] { -3.950302927148837, 0.8712468762248651, 5.1240662036356825, 3.331534538832278, 1.2084580329543329 };
        var sigma = new[] { 0.8914742617066638, 3.5320004540488243, 1.8654444700280757, 1.4509654924544686, 0.4043057604352495 };
        var probe = x.GetSubMatrix(0, 0, 5, 2);
        var distributions = await model.PredictDistributionsAsync(probe);
        var (lower, upper) = await model.PredictIntervalAsync(probe, 0.95);
        for (int i = 0; i < 5; i++)
        {
            Assert.True(Math.Abs(distributions[i].Mean - mu[i]) < 1e-3, $"row {i}: mean {distributions[i].Mean:R}, MLE {mu[i]:R}");
            Assert.True(Math.Abs(distributions[i].StdDev - sigma[i]) < 1e-3 * sigma[i] + 1e-4,
                $"row {i}: sd {distributions[i].StdDev:R}, MLE {sigma[i]:R}");

            // The 95% interval is mu -/+ 1.959964 sigma in the target's units.
            Assert.True(Math.Abs(lower[i] - (mu[i] - 1.959963984540054 * sigma[i])) < 1e-2, $"row {i}: lower {lower[i]:R}");
            Assert.True(Math.Abs(upper[i] - (mu[i] + 1.959963984540054 * sigma[i])) < 1e-2, $"row {i}: upper {upper[i]:R}");
        }
    }

    /// <summary>
    /// For the log-normal family the fitted location and scale are the raw target's mean and standard deviation; the
    /// distribution is built from them in log space (sigma^2 = ln(1 + v / m^2), mu = ln m - sigma^2 / 2), so its mean is
    /// the fitted mean: 10 for y = (9, 11). Passing the mean as the log-space mu gave exp(10.5), about 36,000.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public async Task LogNormal_ConstantModel_PredictsTheTargetMean()
    {
        var model = new GAMLSSRegression<double>(new GAMLSSOptions
        {
            DistributionFamily = GAMLSSDistributionFamily.LogNormal,
            LocationModelType = GAMLSSModelType.Constant,
            ScaleModelType = GAMLSSModelType.Constant,
            ShapeModelType = GAMLSSModelType.Constant
        });
        var x = new Matrix<double>(new double[,] { { 0.0 }, { 1.0 } });
        model.Train(x, new Vector<double>(new double[] { 9, 11 }));

        var distributions = await model.PredictDistributionsAsync(x);
        Assert.Equal(10.0, distributions[0].Mean, 9);
        Assert.Equal(1.0, distributions[0].StdDev, 9);
        Assert.Equal(10.0, model.Predict(x)[0], 9);
    }
}

