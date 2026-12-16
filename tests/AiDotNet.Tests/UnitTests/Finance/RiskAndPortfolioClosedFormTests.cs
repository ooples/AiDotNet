using AiDotNet.Finance.Portfolio;
using AiDotNet.Finance.Risk;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The IRiskModel / IPortfolioOptimizer methods compute their closed forms instead of returning 0.
/// </summary>
/// <remarks>Every one of these returned a plausible zero (or a zero vector) for NeuralVaR, NeuralCVaR and the four
/// neural portfolio models, e.g. a volatility of 0 for w = 0.1·1 and Σ = 0.04·I, where √(wᵀΣw) = 0.0632.</remarks>
public class RiskAndPortfolioClosedFormTests
{
    private const int Assets = 10;

    private static Tensor<double> Filled(int[] shape, double value)
    {
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = value;
        return t;
    }

    private static Tensor<double> ScaledIdentity(int n, double value)
    {
        var t = new Tensor<double>(new[] { n, n });
        for (int i = 0; i < n; i++) t[i, i] = value;
        return t;
    }

    [Fact]
    public void PortfolioMomentsAreTheClosedForms()
    {
        var model = new BlackLittermanNeural<double>();
        var w = Filled(new[] { Assets }, 0.1);
        var sigma = ScaledIdentity(Assets, 0.04);
        var mu = Filled(new[] { Assets }, 0.05);

        double expectedVolatility = Math.Sqrt(Assets * 0.01 * 0.04); // 0.0632...
        Assert.Equal(expectedVolatility, model.CalculateVolatility(w, sigma), 12);
        Assert.Equal(0.05, model.CalculateExpectedReturn(w, mu), 12);
        Assert.Equal((0.05 - 0.01) / expectedVolatility, model.CalculateSharpeRatio(w, mu, sigma, 0.01), 12);

        // Euler contributions: w_i (Σw)_i / σ = 0.1 * 0.004 / σ each, summing to σ.
        var contributions = model.ComputeRiskContribution(w, sigma);
        double total = 0.0;
        for (int i = 0; i < Assets; i++)
        {
            Assert.Equal(0.1 * 0.004 / expectedVolatility, contributions[i], 12);
            total += contributions[i];
        }

        Assert.Equal(expectedVolatility, total, 12);
    }

    [Fact]
    public void DefaultOptimizeWeightsIsTheTangencyPortfolio()
    {
        // Σ = diag(0.01, 0.04), μ = (0.02, 0.04): w ∝ Σ⁻¹μ = (2, 1), normalized (2/3, 1/3).
        // SIT does not override OptimizeWeights: its network allocates from market data, not from moments.
        var model = new SignatureInformedTransformer<double>(
            new SignatureInformedTransformerOptions<double> { NumAssets = 12, LookbackWindow = 30 });
        var sigma = new Tensor<double>(new[] { 0.01, 0.0, 0.0, 0.04 }, new[] { 2, 2 });
        var mu = new Tensor<double>(new[] { 0.02, 0.04 }, new[] { 2 });

        var weights = model.OptimizeWeights(mu, sigma);

        Assert.Equal(2.0 / 3.0, weights[0], 12);
        Assert.Equal(1.0 / 3.0, weights[1], 12);
    }

    [Fact]
    public void HistoricalRiskEstimatesAreTheEmpiricalOnes()
    {
        // NeuralVaR's base estimates for CVaR are not used (it throws); NeuralCVaR's exceedance and the shared
        // stress test and decomposition are the base closed forms. Losses here are 1..20 (returns −1..−20).
        var model = new NeuralCVaR<double>();
        int samples = 20;
        var returns = new Tensor<double>(new[] { samples, 2 });
        for (int t = 0; t < samples; t++)
        {
            returns[t, 0] = -(t + 1);
            returns[t, 1] = -(t + 1);
        }

        var weights = new Tensor<double>(new[] { 0.5, 0.5 }, new[] { 2 });

        // P(L > 15) = 5/20.
        Assert.Equal(0.25, model.EstimateExceedanceProbability(returns, weights, 15.0), 12);

        // Stress loss is −sᵀw.
        var scenarios = new Tensor<double>(new[] { -0.2, -0.1, 0.05, 0.05 }, new[] { 2, 2 });
        var stress = model.StressTest(weights, scenarios);
        Assert.Equal(0.15, stress[0], 12);
        Assert.Equal(-0.05, stress[1], 12);

        // Both assets identical: equal contributions summing to the portfolio's sample volatility.
        var contributions = model.DecomposeRisk(returns, weights);
        double sampleVariance = 0.0;
        for (int t = 0; t < samples; t++) sampleVariance += Math.Pow((t + 1) - 10.5, 2);
        sampleVariance /= samples - 1;
        Assert.Equal(Math.Sqrt(sampleVariance) / 2.0, contributions[0], 10);
        Assert.Equal(Math.Sqrt(sampleVariance) / 2.0, contributions[1], 10);
    }

    [Fact]
    public void NeuralVaRReadsItsVaRAndShortfallHeads()
    {
        var model = new NeuralVaR<double>(new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 4,
            outputSize: 1));
        var returns = new Tensor<double>(new[] { 6, 1 });
        for (int t = 0; t < 6; t++) returns[t, 0] = 0.01 * (t - 3);
        var weights = new Tensor<double>(new[] { 1.0 }, new[] { 1 });

        // The VaR is the network's output on the last four portfolio returns, oldest first.
        var window = new Tensor<double>(new[] { 1, 4 });
        for (int j = 0; j < 4; j++) window[0, j] = 0.01 * (j + 2 - 3);
        Assert.Equal(model.Predict(window)[0, 0], model.CalculateVaR(returns, weights), 12);

        // The expected shortfall is the second (shortfall) head of the same forward pass.
        double shortfall = model.CalculateCVaR(returns, weights);
        Assert.False(double.IsNaN(shortfall));
        Assert.NotEqual(model.CalculateVaR(returns, weights), shortfall);
    }
}
