using AiDotNet.Finance.Portfolio;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// BlackLittermanNeural allocates with the He-Litterman posterior: Π = δΣw_mkt,
/// μ_BL = [(τΣ)⁻¹ + Ω⁻¹]⁻¹[(τΣ)⁻¹Π + Ω⁻¹Q], w* = (δΣ)⁻¹μ_BL normalized to sum to 1, with the network supplying the
/// views Q and the view variances Ω.
/// </summary>
/// <remarks>It returned the network's first NumAssets raw outputs as weights (summing to 1.923 in the issue's
/// repro).</remarks>
public class BlackLittermanPosteriorTests
{
    private const int Assets = 10;
    private const double Delta = 2.5;
    private const double Tau = 0.05;

    private static double[,] Invert(double[,] a)
    {
        int n = a.GetLength(0);
        var m = new double[n, 2 * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) m[i, j] = a[i, j];
            m[i, n + i] = 1.0;
        }

        for (int c = 0; c < n; c++)
        {
            int pivot = c;
            for (int r = c + 1; r < n; r++)
                if (Math.Abs(m[r, c]) > Math.Abs(m[pivot, c])) pivot = r;
            for (int j = 0; j < 2 * n; j++) (m[c, j], m[pivot, j]) = (m[pivot, j], m[c, j]);
            double d = m[c, c];
            for (int j = 0; j < 2 * n; j++) m[c, j] /= d;
            for (int r = 0; r < n; r++)
            {
                if (r == c) continue;
                double f = m[r, c];
                for (int j = 0; j < 2 * n; j++) m[r, j] -= f * m[c, j];
            }
        }

        var inv = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) inv[i, j] = m[i, n + j];
        return inv;
    }

    private static double[] Times(double[,] a, double[] x)
    {
        int n = x.Length;
        var y = new double[n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) y[i] += a[i, j] * x[j];
        return y;
    }

    private static double[,] Covariance()
    {
        // Correlation 0.3 between all pairs, volatilities 0.10..0.28.
        var sigma = new double[Assets, Assets];
        for (int i = 0; i < Assets; i++)
            for (int j = 0; j < Assets; j++)
                sigma[i, j] = (0.10 + (0.02 * i)) * (0.10 + (0.02 * j)) * (i == j ? 1.0 : 0.3);
        return sigma;
    }

    private static Tensor<double> ToTensor(double[,] a)
    {
        var t = new Tensor<double>(new[] { a.GetLength(0), a.GetLength(1) });
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++) t[i, j] = a[i, j];
        return t;
    }

    [Fact]
    public void NetworkViewsGoThroughTheHeLittermanPosterior()
    {
        var model = new BlackLittermanNeural<double>();
        var random = new Random(8);
        var x = new Tensor<double>(new[] { 1, 10 });
        for (int j = 0; j < 10; j++) x[0, j] = (random.NextDouble() * 2.0) - 1.0;

        var sigma = Covariance();
        var market = new double[Assets];
        double marketTotal = 0.0;
        for (int i = 0; i < Assets; i++) marketTotal += market[i] = 1.0 + i;
        for (int i = 0; i < Assets; i++) market[i] /= marketTotal;

        var weights = model.OptimizePortfolio(x, ToTensor(sigma), new Tensor<double>(market, new[] { Assets }));

        // Reference: the textbook form, with three explicit inverses.
        var raw = model.Predict(x);
        var q = new double[Assets];
        var omegaInverse = new double[Assets, Assets];
        for (int i = 0; i < Assets; i++)
        {
            q[i] = raw[0, i];
            double u = raw[0, Assets + i];
            omegaInverse[i, i] = 1.0 / Math.Log(1.0 + Math.Exp(u));
        }

        var tauSigma = new double[Assets, Assets];
        for (int i = 0; i < Assets; i++)
            for (int j = 0; j < Assets; j++) tauSigma[i, j] = Tau * sigma[i, j];
        var tauSigmaInverse = Invert(tauSigma);
        var pi = Times(sigma, market);
        for (int i = 0; i < Assets; i++) pi[i] *= Delta;

        var precision = new double[Assets, Assets];
        for (int i = 0; i < Assets; i++)
            for (int j = 0; j < Assets; j++) precision[i, j] = tauSigmaInverse[i, j] + omegaInverse[i, j];
        var a = Times(tauSigmaInverse, pi);
        var b = Times(omegaInverse, q);
        var rhs = new double[Assets];
        for (int i = 0; i < Assets; i++) rhs[i] = a[i] + b[i];
        var posterior = Times(Invert(precision), rhs);
        var unnormalized = Times(Invert(sigma), posterior);
        double total = 0.0;
        for (int i = 0; i < Assets; i++) total += unnormalized[i] / Delta;

        double sum = 0.0;
        for (int i = 0; i < Assets; i++)
        {
            Assert.Equal(unnormalized[i] / Delta / total, weights[i], 9);
            sum += weights[i];
        }

        Assert.Equal(1.0, sum, 12);
    }

    [Fact]
    public void ViewsEqualToEquilibriumReturnTheMarketPortfolio()
    {
        // OptimizeWeights uses equal market weights; views Q = Π = δΣ(1/n) leave the posterior at Π, whose
        // mean-variance weights are the market weights themselves.
        var model = new BlackLittermanNeural<double>();
        var sigma = Covariance();
        var equal = new double[Assets];
        for (int i = 0; i < Assets; i++) equal[i] = 1.0 / Assets;
        var pi = Times(sigma, equal);
        for (int i = 0; i < Assets; i++) pi[i] *= Delta;

        var weights = model.OptimizeWeights(new Tensor<double>(pi, new[] { Assets }), ToTensor(sigma));

        for (int i = 0; i < Assets; i++) Assert.Equal(1.0 / Assets, weights[i], 12);
    }

    [Fact]
    public void WeightsMatchPyPortfolioOpt()
    {
        // PyPortfolioOpt 1.6.0: market_implied_prior_returns(equal caps, risk_aversion=2.5, cov, risk_free_rate=0),
        // BlackLittermanModel(cov, pi, absolute_views=Q, omega=diag(tau * diag(cov)), tau=0.05).bl_weights(2.5),
        // the same prior, Omega and tau OptimizeWeights uses.
        double[] sigma =
        {
            0.040, 0.006, 0.010,
            0.006, 0.090, 0.012,
            0.010, 0.012, 0.0625,
        };
        double[] views = { 0.08, 0.03, 0.05 };
        double[] expected = { 0.5275041788116979, 0.2017399052342207, 0.27075591595408144 };

        var model = new BlackLittermanNeural<double>();
        var weights = model.OptimizeWeights(
            new Tensor<double>(views, new[] { 3 }), new Tensor<double>(sigma, new[] { 3, 3 }));

        for (int i = 0; i < 3; i++) Assert.Equal(expected[i], weights[i], 12);
    }

    [Fact]
    public void LedoitWolfCovarianceMatchesSklearn()
    {
        // scikit-learn 1.10.0: sklearn.covariance.LedoitWolf().fit(X).covariance_ and .shrinkage_ for X below
        // (6 observations of 3 assets).
        double[] x =
        {
            0.010, -0.020, 0.005,
            0.015, 0.010, -0.010,
            -0.005, 0.020, 0.000,
            0.020, -0.010, 0.015,
            0.000, 0.005, -0.005,
            -0.010, 0.015, 0.010,
        };
        double[] expected =
        {
            0.0001227092033801933, -5.0747625278424226e-05, 2.1144843866010086e-06,
            -5.0747625278424226e-05, 0.00016358923485447951, -2.32593282526111e-05,
            2.1144843866010086e-06, -2.32593282526111e-05, 0.00010050711732088272,
        };
        const double expectedShrinkage = 0.4925237472157577;

        double[] covariance = BlackLittermanNeural<double>.LedoitWolfCovariance(x, 6, 3, out double shrinkage);

        Assert.Equal(expectedShrinkage, shrinkage, 12);
        for (int k = 0; k < expected.Length; k++)
            Assert.Equal(expected[k], covariance[k], 14);
    }

    [Fact]
    public void FromMarketDataAloneTheCovarianceIsTheLedoitWolfEstimate()
    {
        // Before the fix the one-argument overload threw NotSupportedException.
        const int observations = 12;
        var random = new Random(2978);
        var history = new double[observations * Assets];
        for (int k = 0; k < history.Length; k++) history[k] = 0.02 * (random.NextDouble() - 0.5);
        var marketData = new Tensor<double>(history, new[] { observations, Assets });

        var model = new BlackLittermanNeural<double>();
        var weights = model.OptimizePortfolio(marketData);

        double[] shrunk = BlackLittermanNeural<double>.LedoitWolfCovariance(history, observations, Assets, out _);
        var equal = new double[Assets];
        for (int i = 0; i < Assets; i++) equal[i] = 1.0 / Assets;
        var explicitWeights = model.OptimizePortfolio(
            marketData, new Tensor<double>(shrunk, new[] { Assets, Assets }), new Tensor<double>(equal, new[] { Assets }));

        double sum = 0.0;
        for (int i = 0; i < Assets; i++)
        {
            Assert.Equal(explicitWeights[i], weights[i], 12);
            sum += weights[i];
        }
        Assert.Equal(1.0, sum, 12);
    }

    [Fact]
    public void ASingleObservationCannotEstimateTheCovariance()
    {
        var model = new BlackLittermanNeural<double>();
        Assert.Throws<ArgumentException>(() => model.OptimizePortfolio(new Tensor<double>(new[] { 1, 10 })));
    }
}
