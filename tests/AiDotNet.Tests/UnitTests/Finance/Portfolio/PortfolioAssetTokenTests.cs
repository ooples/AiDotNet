using System;
using System.Linq;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance.Portfolio;

/// <summary>
/// Issue #3004 item 7. SignatureInformedTransformer and GraphAttentionPortfolio embedded each time row of the
/// [lookback, assets] window and kept the first NumAssets outputs, i.e. the scores of the oldest row. As a result
/// permuting the assets did not permute the weights (max deviation 0.53 / 0.61), a +20% shock moved the weights by
/// about 1e-13, and SignatureLevel 1 and 2 gave identical networks. Both models now score each asset from its own
/// token (signature + lead-lag + latest increment for SIT; return history + TMFG-neighbourhood history for GAP), with
/// weights shared across assets.
/// </summary>
public class PortfolioAssetTokenTests
{
    private const int Assets = 6;

    private static Tensor<double> Prices(int steps, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new double[steps * Assets];
        for (int j = 0; j < Assets; j++)
        {
            double price = 100.0 + 5 * j;
            for (int t = 0; t < steps; t++)
            {
                price *= 1.0 + (rng.NextDouble() - 0.5) * 0.04;
                data[t * Assets + j] = price;
            }
        }

        return new Tensor<double>(new[] { steps, Assets }, new Vector<double>(data));
    }

    private static Tensor<double> Returns(int steps, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = Enumerable.Range(0, steps * Assets).Select(_ => (rng.NextDouble() - 0.5) * 0.04).ToArray();
        return new Tensor<double>(new[] { steps, Assets }, new Vector<double>(data));
    }

    private static readonly int[] Permutation = { 3, 0, 5, 1, 4, 2 };

    private static Tensor<double> PermuteColumns(Tensor<double> panel)
    {
        int steps = panel.Shape[0];
        var data = new double[panel.Length];
        for (int t = 0; t < steps; t++)
            for (int j = 0; j < Assets; j++)
                data[t * Assets + j] = panel[t * Assets + Permutation[j]];
        return new Tensor<double>(new[] { steps, Assets }, new Vector<double>(data));
    }

    private static void AssertPermutes(Vector<double> original, Vector<double> permuted)
    {
        Assert.Equal(Assets, original.Length);
        Assert.Equal(Assets, permuted.Length);
        for (int j = 0; j < Assets; j++)
            Assert.True(Math.Abs(permuted[j] - original[Permutation[j]]) <= 1e-9,
                $"asset {j}: permuted weight {permuted[j]} vs original {original[Permutation[j]]}");
    }

    private static double MaxDifference(Vector<double> a, Vector<double> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    private static SignatureInformedTransformer<double> NewSit(int level = 2) => new(new SignatureInformedTransformerOptions<double>
    {
        NumAssets = Assets, LookbackWindow = 12, ModelDimension = 16, NumHeads = 2, DropoutRate = 0, SignatureLevel = level, Seed = 42,
    });

    private static GraphAttentionPortfolio<double> NewGap() => new(new GraphAttentionPortfolioOptions<double>
    {
        NumAssets = Assets, CorrelationWindow = 40, VolatilityLookback = 10, NumHeads = 2, AttentionFeatureDimension = 8,
        DropoutRate = 0, Seed = 42,
    });

    [Fact]
    public void Sit_scores_one_value_per_asset_and_permutes_with_the_assets()
    {
        var model = NewSit();
        var prices = Prices(12, 1);

        Assert.Equal(new[] { Assets }, model.Predict(prices).Shape.ToArray());
        AssertPermutes(model.OptimizePortfolio(prices), model.OptimizePortfolio(PermuteColumns(prices)));
    }

    [Fact]
    public void Sit_weights_respond_to_the_latest_prices_and_to_the_signature_level()
    {
        var model = NewSit();
        var prices = Prices(12, 2);
        var shocked = new Tensor<double>(prices.Shape.ToArray(), new Vector<double>(prices.ToArray()));
        shocked[(11 * Assets) + 2] *= 1.2;   // +20% on asset 2 at the most recent step

        Assert.True(MaxDifference(model.OptimizePortfolio(prices), model.OptimizePortfolio(shocked)) > 1e-6,
            "A shock to the latest price must move the allocation.");
        Assert.True(MaxDifference(NewSit(1).Predict(prices).ToVector(), NewSit(2).Predict(prices).ToVector()) > 1e-9,
            "SignatureLevel must reach the network.");
    }

    [Fact]
    public void Gap_scores_one_value_per_asset_and_permutes_with_the_assets()
    {
        var model = NewGap();
        var returns = Returns(40, 3);

        Assert.Equal(new[] { Assets }, model.Predict(returns).Shape.ToArray());
        AssertPermutes(model.Predict(returns).ToVector(), model.Predict(PermuteColumns(returns)).ToVector());
    }

    [Fact]
    public void Gap_scores_respond_to_the_latest_returns()
    {
        var model = NewGap();
        var returns = Returns(40, 4);
        var shocked = new Tensor<double>(returns.Shape.ToArray(), new Vector<double>(returns.ToArray()));
        shocked[(39 * Assets) + 1] += 0.2;

        Assert.True(MaxDifference(model.Predict(returns).ToVector(), model.Predict(shocked).ToVector()) > 1e-6,
            "A shock to the latest return must move the scores.");
    }
}
