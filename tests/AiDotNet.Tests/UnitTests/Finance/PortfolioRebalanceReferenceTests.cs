using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Finance.Trading.Environments;
using AiDotNet.Finance.Trading.Rewards;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Reference checks for the rebalancing step of the portfolio environments: a cash-constrained buy book is
/// scaled as a whole (every buy by the same fraction), the way a target-weight rebalancer such as FinRL's
/// portfolio environment allocates the cash, rather than being filled greedily in asset order.
/// </summary>
public class PortfolioRebalanceReferenceTests
{
    [Fact]
    [Trait("category", "unit")]
    public void Portfolio_trading_environment_executes_every_scaled_buy()
    {
        // Constant prices (1, 3); 1000 cash; 0.1% cost; target 50/50. The buy book costs 1001 > 1000, so both
        // buys are scaled by 1000/1001. The old per-asset loop then dropped the second buy entirely because its
        // scaled cost exceeded the remaining cash by one ulp.
        var data = new Tensor<double>(new[] { 10, 2 });
        for (int t = 0; t < 10; t++)
        {
            data[t, 0] = 1.0;
            data[t, 1] = 3.0;
        }

        var env = new PortfolioTradingEnvironment<double>(data, windowSize: 2, initialCapital: 1000.0, transactionCost: 0.001);
        env.Reset();
        var (_, _, _, info) = env.Step(new Vector<double>(new[] { 0.5, 0.5 }));

        var positions = (Vector<double>)info["positions"];
        double scale = 1000.0 / 1001.0;
        Assert.Equal(500.0 * scale, positions[0], 6);
        Assert.Equal(500.0 / 3.0 * scale, positions[1], 6);
        double cash = Convert.ToDouble(info["cash"]);
        Assert.True(cash >= 0.0 && cash < 1e-6, $"cash after a fully invested rebalance should be ~0, was {cash}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Portfolio_manager_environment_scales_a_cash_short_buy_book_evenly()
    {
        // Two identical assets at 100; 100k cash; target +1 / +1 (gross 2 within the 2x budget). The buys want
        // 200k of stock against 100k of cash, so each is filled to the same half: 500 units each. Filling in
        // asset order would give asset 0 all 1000 units and asset 1 nothing.
        var prices = new List<double[]>
        {
            Enumerable.Repeat(100.0, 20).ToArray(),
            Enumerable.Repeat(100.0, 20).ToArray()
        };
        var env = new PortfolioManagerEnvironment<double>(
            prices, null, windowSize: 4, initialCapital: 100_000, reward: new TotalReturnReward(),
            maxLeverage: 2.0, transactionCost: 0.0, slippageCoefficient: 0.0, annualBorrowCost: 0.0,
            annualHoldingCost: 0.0, allowShortSelling: true);

        env.Reset();
        var (_, _, _, info) = env.Step(new Vector<double>(new[] { 1.0, 1.0 }));

        var positions = (Vector<double>)info["positions"];
        Assert.Equal(500.0, positions[0], 6);
        Assert.Equal(500.0, positions[1], 6);
        Assert.Equal(0.0, Convert.ToDouble(info["cash"]), 6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Portfolio_manager_environment_skips_an_asset_with_a_missing_price()
    {
        // Asset 1's price is missing (NaN). As the per-asset loop always did, that asset is simply not traded: asset 0
        // still reaches its 50% target (500 units at 100) and the cash stays finite at 50,000. Rejecting the step
        // would end the episode on any gap in the price data.
        var prices = new List<double[]>
        {
            Enumerable.Repeat(100.0, 20).ToArray(),
            Enumerable.Repeat(double.NaN, 20).ToArray()
        };
        var env = new PortfolioManagerEnvironment<double>(
            prices, null, windowSize: 4, initialCapital: 100_000, reward: new TotalReturnReward(),
            maxLeverage: 2.0, transactionCost: 0.0, slippageCoefficient: 0.0, annualBorrowCost: 0.0,
            annualHoldingCost: 0.0, allowShortSelling: true);

        env.Reset();
        var (_, _, _, info) = env.Step(new Vector<double>(new[] { 0.5, 0.5 }));

        var positions = (Vector<double>)info["positions"];
        Assert.Equal(500.0, positions[0], 6);
        Assert.Equal(0.0, positions[1]);
        Assert.Equal(50_000.0, Convert.ToDouble(info["cash"]), 6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Resubmitting_the_observed_weight_after_a_price_move_does_not_trade()
    {
        // 1,000 cash, one asset at 100, then 200. Step 0 targets 50%: 5 units and 499.5 cash after the 0.1% cost.
        // The next observation reads the book marked at 200, weight 1000 / 1499.5 (about 2/3). Sending that weight
        // back must leave the book alone. Sizing from the previous bar's NAV (999.5) wanted about 3.33 units, so it
        // sold 1.67 units no rebalance asked for and paid the cost on them.
        var prices = new List<double[]> { new[] { 100.0, 100.0, 200.0, 200.0, 200.0, 200.0 } }; // trading starts at row windowSize
        var env = new PortfolioManagerEnvironment<double>(
            prices, null, windowSize: 1, initialCapital: 1000.0, reward: new TotalReturnReward(),
            maxLeverage: 1.0, transactionCost: 0.001, slippageCoefficient: 0.0, annualBorrowCost: 0.0,
            annualHoldingCost: 0.0, allowShortSelling: true);

        env.Reset();
        var (observation, _, _, info) = env.Step(new Vector<double>(new[] { 0.5 }));
        double unitsBefore = ((Vector<double>)info["positions"])[0];
        double observedWeight = observation[observation.Length - 2];
        Assert.Equal(5.0 * 200.0 / (5.0 * 200.0 + 499.5), observedWeight, 9); // 5 units, 1000 - 500.5 cash

        var (_, _, _, after) = env.Step(new Vector<double>(new[] { observedWeight }));

        Assert.Equal(unitsBefore, ((Vector<double>)after["positions"])[0], 9);
        Assert.Equal(0.0, env.LastTurnover, 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void A_target_weight_is_sized_against_the_book_marked_at_the_trade_price()
    {
        // Same path; at 200 the book is worth 1,500 (5 units + 500 cash). Asking for 100% must hold 1500 / 200 = 7.5
        // units (less the cost of the 2.5 bought), not the 1000 / 200 = 5 units the previous bar's NAV implied.
        var prices = new List<double[]> { new[] { 100.0, 100.0, 200.0, 200.0, 200.0 } }; // trading starts at row windowSize
        var env = new PortfolioManagerEnvironment<double>(
            prices, null, windowSize: 1, initialCapital: 1000.0, reward: new TotalReturnReward(),
            maxLeverage: 1.0, transactionCost: 0.0, slippageCoefficient: 0.0, annualBorrowCost: 0.0,
            annualHoldingCost: 0.0, allowShortSelling: true);

        env.Reset();
        env.Step(new Vector<double>(new[] { 0.5 }));
        var (_, _, _, info) = env.Step(new Vector<double>(new[] { 1.0 }));

        Assert.Equal(7.5, ((Vector<double>)info["positions"])[0], 9);
        Assert.Equal(0.0, Convert.ToDouble(info["cash"]), 9);
    }
}
