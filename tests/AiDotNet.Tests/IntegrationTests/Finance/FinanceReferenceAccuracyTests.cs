using System;
using AiDotNet.Finance.Options;
using AiDotNet.Finance.Portfolio;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Finance;

/// <summary>
/// Reference accuracy for the Finance family (issue #2885): Black-Scholes prices and Greeks deep in the tails,
/// implied volatility that converges on σ and never reports a clamp as success, and the exact Hierarchical Risk
/// Parity algorithm of López de Prado (2016).
/// </summary>
/// <remarks>
/// The expected values were computed with mpmath at 40 significant digits (closed-form Black-Scholes with the exact
/// normal CDF, which is what scipy's <c>norm.cdf</c> computes to double precision), and for HRP from a 50-digit
/// transcription of the paper's code snippets (getIVP, getClusterVar, getQuasiDiag, getRecBipart) with single linkage
/// on the rows of the correlation-distance matrix, as the paper's <c>sch.linkage(dist, 'single')</c> call does.
/// </remarks>
public class FinanceReferenceAccuracyTests
{
    private static void AssertRelative(double expected, double actual, double relTol, string what)
    {
        double rel = Math.Abs(actual - expected) / Math.Abs(expected);
        Assert.True(rel <= relTol, $"{what}: expected {expected:R}, got {actual:R} (relative error {rel:E2} > {relTol:E0}).");
    }

    // (S, K, T, r, sigma, isCall, exact price, exact delta, exact rho)
    public static TheoryData<double, double, double, double, double, bool, double, double, double> TailCases => new()
    {
        { 100, 100, 1.00, 0.05, 0.20, true, 10.450583572185567, 0.63683065117561907, 53.23248154537634 },
        { 100, 300, 1.00, 0.05, 0.30, true, 0.0029886458770855809, 0.00041085798740139049, 0.038097152863053468 },
        { 100, 150, 0.25, 0.01, 0.20, true, 7.6519588942966492e-5, 3.4508244192933772e-5, 0.00084357620758760268 },
        { 100, 130, 0.10, 0.00, 0.15, true, 1.4670382374702884e-8, 1.8207856309755721e-8, 1.8061152486008694e-7 },
        { 100, 200, 0.25, 0.01, 0.20, true, 4.8811329699238908e-12, 3.5291001475696769e-12, 8.7007220446760949e-11 },
        { 100, 50, 0.25, 0.01, 0.20, false, 1.70236798117174e-12, -1.2220139171927172e-12, -3.0975939925110864e-11 },
    };

    [Theory]
    [MemberData(nameof(TailCases))]
    public void BlackScholes_PriceDeltaRho_MatchExactNormalCdfInTheTails(
        double s, double k, double t, double r, double sigma, bool isCall, double price, double delta, double rho)
    {
        // The old A&S 7.1.26 erf (1.5e-7 absolute) gave 1.46e-8 → ~1.6e-8 and 4.9e-12 → a few 1e-8: off by orders of
        // magnitude. An erfc-based CDF keeps full relative accuracy; the residual is the cancellation in S·N(d1) −
        // K·e^(−rT)·N(d2), bounded by a few ulps of S·N(d1) relative to the price.
        AssertRelative(price, BlackScholes<double>.Price(s, k, t, r, sigma, isCall), 1e-6, "price");
        AssertRelative(delta, BlackScholes<double>.Delta(s, k, t, r, sigma, isCall), 1e-12, "delta");
        AssertRelative(rho, BlackScholes<double>.Rho(s, k, t, r, sigma, isCall), 1e-12, "rho");
    }

    [Fact]
    public void BlackScholes_AtTheMoneyPrice_MatchesToTwelveDigits()
    {
        AssertRelative(10.450583572185567, BlackScholes<double>.Price(100, 100, 1, 0.05, 0.2, true), 1e-12, "ATM price");
    }

    // (S, K, T, r, sigma, isCall): the cases from issue #2885, priced exactly, then inverted.
    public static TheoryData<double, double, double, double, double, bool, double> ImpliedVolCases => new()
    {
        { 100, 200, 0.25, 0.01, 0.20, true, 4.8811329699238908e-12 },
        { 100, 50, 0.25, 0.01, 0.20, false, 1.70236798117174e-12 },
        { 100, 130, 0.10, 0.00, 0.15, true, 1.4670382374702884e-8 },
        { 100, 150, 0.25, 0.01, 0.20, true, 7.6519588942966492e-5 },
        { 100, 100, 1.00, 0.05, 0.20, true, 10.450583572185567 },
    };

    [Theory]
    [MemberData(nameof(ImpliedVolCases))]
    public void ImpliedVolatility_RecoversSigma_FromExactPrice(
        double s, double k, double t, double r, double sigma, bool isCall, double exactPrice)
    {
        // Before #2885 the solver stopped once |price − target| < 1e-8, so every price below ~1e-8 "converged" at the
        // first guess (the 1e-4 clamp for these). Convergence on σ must recover the true volatility.
        double iv = BlackScholes<double>.ImpliedVolatility(exactPrice, s, k, t, r, isCall);
        Assert.True(Math.Abs(iv - sigma) < 1e-6, $"implied vol {iv:R}, expected {sigma}.");
    }

    [Fact]
    public void ImpliedVolatility_PriceAboveWhatMaxSigmaGives_Throws()
    {
        // ATM call, r = 0: Price(σ = 5) = 100·(2·N(2.5) − 1) ≈ 98.76 < 99.5 < S, so the price passes the
        // no-arbitrage check but no σ in [1e-4, 5] reproduces it. Returning σ = 5 would be a false success.
        Assert.Throws<InvalidOperationException>(
            () => BlackScholes<double>.ImpliedVolatility(99.5, 100, 100, 1, 0, true));
    }

    [Fact]
    public void ImpliedVolatility_PriceBelowNumericalResolution_Throws()
    {
        // A far out-of-the-money call priced at exactly its lower bound, 0. No σ > 0 gives 0; the old solver returned
        // the 1e-4 clamp as converged because the price there was within 1e-8 of the target.
        Assert.Throws<InvalidOperationException>(
            () => BlackScholes<double>.ImpliedVolatility(0.0, 100, 200, 0.25, 0.01, true));
    }

    // ---------------------------------------------------------------- HRP

    private static readonly double[] Vol = { 0.10, 0.15, 0.20, 0.12, 0.25, 0.18 };

    private static readonly double[,] Rho =
    {
        { 1.0, 0.8, 0.7, 0.1, 0.2, 0.0 },
        { 0.8, 1.0, 0.75, 0.15, 0.1, 0.05 },
        { 0.7, 0.75, 1.0, 0.2, 0.15, 0.1 },
        { 0.1, 0.15, 0.2, 1.0, 0.6, 0.3 },
        { 0.2, 0.1, 0.15, 0.6, 1.0, 0.35 },
        { 0.0, 0.05, 0.1, 0.3, 0.35, 1.0 },
    };

    private static double[,] Covariance()
    {
        var c = new double[6, 6];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                c[i, j] = Vol[i] * Vol[j] * Rho[i, j];
        return c;
    }

    private static readonly double[] ExpectedHrpWeights =
    {
        0.27505256324891223, 0.12224558366618321, 0.11954207556587339,
        0.2566031209348206, 0.059121359063382667, 0.16743529752082789,
    };

    [Fact]
    public void Hrp_QuasiDiagonalOrder_MatchesSingleLinkageDendrogram()
    {
        Assert.Equal(new[] { 2, 0, 1, 5, 3, 4 }, HierarchicalRiskParity<double>.QuasiDiagonalOrder(Covariance()));
    }

    [Fact]
    public void Hrp_Allocate_MatchesLopezDePradoReference()
    {
        var c = Covariance();
        var m = new Matrix<double>(6, 6);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                m[i, j] = c[i, j];

        var w = HierarchicalRiskParity<double>.Allocate(m);

        Assert.Equal(6, w.Length);
        double sum = 0.0;
        for (int i = 0; i < 6; i++)
        {
            AssertRelative(ExpectedHrpWeights[i], w[i], 1e-12, $"weight {i}");
            sum += w[i];
        }

        Assert.Equal(1.0, sum, 12);
    }

    [Fact]
    public void Hrp_OptimizeWeights_UsesCovarianceAndIgnoresExpectedReturns()
    {
        var c = Covariance();
        var cov = new Tensor<double>(new[] { 6, 6 });
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                cov[i, j] = c[i, j];
        var mu = new Tensor<double>(new[] { 6 });
        for (int i = 0; i < 6; i++) mu[i] = 0.01 * (i + 1);

        var model = new HierarchicalRiskParity<double>(
            new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
                inputType: AiDotNet.Enums.InputType.OneDimensional,
                taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
                inputSize: 6, outputSize: 6),
            new HierarchicalRiskParityOptions<double> { NumAssets = 6 });
        var w = model.OptimizeWeights(mu, cov);

        for (int i = 0; i < 6; i++)
            AssertRelative(ExpectedHrpWeights[i], w[i], 1e-12, $"weight {i}");
    }

    [Fact]
    public void Hrp_OptimizePortfolio_IsHrpOfTheSampleCovariance()
    {
        // A deterministic returns panel; HRP of it must equal HRP of its (n − 1)-normalised sample covariance.
        const int steps = 200, assets = 5;
        var panel = new Tensor<double>(new[] { steps, assets });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2885);
        for (int t = 0; t < steps; t++)
        {
            double common = rng.NextDouble() - 0.5;
            for (int a = 0; a < assets; a++)
                panel[t, a] = (a < 3 ? common : 0.0) * 0.01 + (rng.NextDouble() - 0.5) * 0.01 * (a + 1);
        }

        var cov = new Matrix<double>(assets, assets);
        var mean = new double[assets];
        for (int a = 0; a < assets; a++)
        {
            for (int t = 0; t < steps; t++) mean[a] += panel[t, a];
            mean[a] /= steps;
        }

        for (int a = 0; a < assets; a++)
            for (int b = 0; b < assets; b++)
            {
                double s = 0.0;
                for (int t = 0; t < steps; t++) s += (panel[t, a] - mean[a]) * (panel[t, b] - mean[b]);
                cov[a, b] = s / (steps - 1);
            }

        var model = new HierarchicalRiskParity<double>(
            new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
                inputType: AiDotNet.Enums.InputType.OneDimensional,
                taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
                inputSize: assets, outputSize: assets),
            new HierarchicalRiskParityOptions<double> { NumAssets = assets });

        var fromPanel = model.OptimizePortfolio(panel);
        var fromCov = HierarchicalRiskParity<double>.Allocate(cov);

        double sum = 0.0;
        for (int a = 0; a < assets; a++)
        {
            Assert.True(fromPanel[a] > 0.0);
            AssertRelative(fromCov[a], fromPanel[a], 1e-12, $"weight {a}");
            sum += fromPanel[a];
        }

        Assert.Equal(1.0, sum, 12);
        // Deterministic: the same panel gives the same weights.
        var again = model.OptimizePortfolio(panel);
        for (int a = 0; a < assets; a++) Assert.Equal(fromPanel[a], again[a]);
    }
}
