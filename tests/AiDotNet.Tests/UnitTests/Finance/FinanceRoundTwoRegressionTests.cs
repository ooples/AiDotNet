using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Finance.Probabilistic;
using AiDotNet.Finance.Risk;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Finance.Trading.Environments;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Regression tests for the finance bugs of #2999 and #3004.
/// </summary>
public sealed class FinanceRoundTwoRegressionTests
{
    private static NeuralNetworkArchitecture<double> Arch(int inputs, int outputs) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs);

    private static double[] Row(Tensor<double> t, int row)
    {
        int width = t.Length / t.Shape[0];
        return Enumerable.Range(0, width).Select(i => t.GetFlat(row * width + i)).ToArray();
    }

    private static Tensor<double> Windows(int batch, int length)
    {
        var x = new Tensor<double>(new[] { batch, length, 1 });
        for (int t = 0; t < length; t++)
        {
            x[0, t, 0] = Math.Sin(2 * Math.PI * t / 12) + 2;
            if (batch > 1) x[1, t, 0] = 50 + 10 * Math.Cos(0.3 * t);
        }

        return x;
    }

    private static Tensor<double> FirstWindow(Tensor<double> batch)
    {
        var x = new Tensor<double>(new[] { 1, batch.Shape[1], 1 });
        for (int t = 0; t < batch.Shape[1]; t++) x[0, t, 0] = batch[0, t, 0];
        return x;
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepAR_row_forecast_does_not_depend_on_the_other_rows_in_the_batch()
    {
        // #2999 item 5: every row used to draw from one shared generator, so row 0 moved by 0.558 when a second
        // series joined the batch.
        var options = new DeepAROptions<double> { LookbackWindow = 30, ForecastHorizon = 7, HiddenSize = 8, NumLayers = 1, NumSamples = 50, Seed = 42 };
        using var model = new DeepAR<double>(Arch(1, 1), options);
        var batch = Windows(2, 30);
        var both = model.Forecast(batch);
        var alone = model.Forecast(FirstWindow(batch));
        Assert.Equal(2, both.Shape[0]);
        var rowBatch = Row(both, 0);
        var rowAlone = Row(alone, 0);
        for (int i = 0; i < rowAlone.Length; i++) Assert.Equal(rowAlone[i], rowBatch[i], 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_keeps_the_batch_axis()
    {
        // #2999 item 6: a batch of 2 windows used to return a single horizon of 24 values.
        var options = new DeepFactorOptions<double> { LookbackWindow = 24, ForecastHorizon = 6, NumFactors = 3, FactorHiddenDimension = 8, LocalHiddenDimension = 4, Seed = 3 };
        var model = new DeepFactor<double>(Arch(1, 6), options);
        var batch = Windows(2, 24);
        var both = model.Forecast(batch);
        var alone = model.Forecast(FirstWindow(batch));
        Assert.Equal(2, both.Shape[0]);
        Assert.Equal(alone.Length * 2, both.Length);
        var rowBatch = Row(both, 0);
        var rowAlone = Row(alone, 0);
        for (int i = 0; i < rowAlone.Length; i++) Assert.Equal(rowAlone[i], rowBatch[i], 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ScoreGrad_returns_one_forecast_per_batch_row()
    {
        // #2999 item 6: ScoreGrad flattened the whole batch into one context.
        var options = new ScoreGradOptions<double> { SequenceLength = 24, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 2, NumNoiseScales = 2, NumLangevinSteps = 4, NumSamples = 4, Seed = 9 };
        var model = new ScoreGrad<double>(Arch(24, 4), options);
        var batch = Windows(2, 24);
        var both = model.Forecast(batch);
        var alone = model.Forecast(FirstWindow(batch));
        Assert.Equal(2, both.Shape[0]);
        var rowBatch = Row(both, 0);
        var rowAlone = alone.ToArray();
        Assert.Equal(rowAlone.Length, rowBatch.Length);
        for (int i = 0; i < rowAlone.Length; i++) Assert.Equal(rowAlone[i], rowBatch[i], 10);
    }

    [Theory]
    [InlineData(110.0, 0.0099)]
    [InlineData(90.0, -0.0101)]
    [Trait("category", "unit")]
    public void Trading_reward_of_a_buy_includes_the_next_price_move(double nextPrice, double expected)
    {
        // #2999 item 7 (FinRL StockTradingEnv: execute at day t, value at day t + 1). Buying one share at 100 with
        // a 0.1% cost from 1000 cash, marked at the next price p: reward = (1000 - 100.1 + p) / 1000 - 1.
        var prices = new Tensor<double>(new[] { 100.0, 100, 100, 100, nextPrice, nextPrice }, new[] { 6, 1 });
        var env = new StockTradingEnvironment<double>(prices, windowSize: 2, initialCapital: 1000.0, tradeSize: 1.0,
            transactionCost: 0.001, allowShortSelling: true, randomStart: false, maxEpisodeLength: 0, seed: 1);
        env.Reset();
        var hold = new Vector<double>(new[] { 1.0, 0.0, 0.0 });
        var buy = new Vector<double>(new[] { 0.0, 1.0, 0.0 });
        var first = env.Step(hold);
        Assert.Equal(0.0, first.Reward, 12);
        var bought = env.Step(buy);
        Assert.Equal(expected, bought.Reward, 10);
        var after = env.Step(hold);
        Assert.Equal(0.0, after.Reward, 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NeuralStressTest_result_depends_on_the_scenarios()
    {
        // #3004 item 8: the scenarios were ignored, so mild and extreme scenarios gave the same output.
        var model = new NeuralStressTest<double>(Arch(4, 3), new NeuralStressTestOptions<double> { NumFeatures = 4, NumScenarios = 3, HiddenDimension = 8, DropoutRate = 0.0, Seed = 1 });
        var state = new Tensor<double>(new[] { 0.1, -0.2, 0.3, 0.05 }, new[] { 4 });
        var scenarios = new Tensor<double>(new[] { 0.0, 0, 0, 0, -5, -5, -5, -5 }, new[] { 2, 4 });
        var result = model.StressTest(state, scenarios);
        Assert.Equal(new[] { 2 }, result.Shape.ToArray());
        Assert.NotEqual(result[0], result[1], 6);
        var unshocked = model.StressTest(state, new Tensor<double>(new double[4], new[] { 1, 4 }));
        Assert.Equal(unshocked[0], result[0], 10);
    }

    private static Tensor<double> FlatPrices(int bars)
    {
        var data = new Tensor<double>(new[] { bars, 1 });
        for (int i = 0; i < bars; i++) data[i, 0] = 100.0 + (i % 3);
        return data;
    }

    private static double QuoteEpisode(MarketMakingEnvironment<double> env)
    {
        env.Reset();
        double total = 0;
        for (int i = 0; i < 10; i++)
        {
            var (_, reward, done, _) = env.Step(new Vector<double>(new[] { 0.0, 0.0 }));
            total += reward;
            if (done) break;
        }

        return total;
    }

    private static MarketMakingEnvironment<double> Quoting(double baseSpread) =>
        new(FlatPrices(30), windowSize: 3, initialCapital: 1000.0, tradeSize: 1.0, baseSpread: baseSpread,
            orderArrivalRate: 0.9, maxInventory: 10, inventoryPenalty: 0.0, seed: 11);

    [Fact]
    [Trait("category", "unit")]
    public void MarketMakingOptions_BaseSpread_overrides_the_environment_spread()
    {
        // #3004 item 9: BaseSpread was copied but never applied.
        var unset = new MarketMakingOptions<double> { StateSize = 4, ActionSize = 2 };
        Assert.Null(unset.BaseSpread);
        var untouched = Quoting(0.05);
        untouched.ApplyAgentOverrides(unset);
        Assert.Equal(QuoteEpisode(Quoting(0.05)), QuoteEpisode(untouched), 9);

        var set = new MarketMakingOptions<double> { StateSize = 4, ActionSize = 2, BaseSpread = 0.001 };
        var overridden = Quoting(0.05);
        overridden.ApplyAgentOverrides(set);
        Assert.Equal(QuoteEpisode(Quoting(0.001)), QuoteEpisode(overridden), 9);
        Assert.NotEqual(QuoteEpisode(Quoting(0.05)), QuoteEpisode(overridden), 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void FinancialA2COptions_default_to_one_environment()
    {
        // #3004 item 11: the default of 4 split the single stream the library's drivers feed into 4 fake streams.
        Assert.Equal(1, new FinancialA2CAgentOptions<double>().NumEnvironments);
    }

    [Fact]
    [Trait("category", "unit")]
    public void RecurrentPolicyAgent_starts_each_episode_from_the_zero_state()
    {
        // #3004 item 13: the LSTM state of a finished episode leaked into the next one's first action.
        using var carried = new RecurrentPolicyAgent<double>(stateDim: 2, actionDim: 1, hidden: 4, seed: 3);
        using var fresh = new RecurrentPolicyAgent<double>(stateDim: 2, actionDim: 1, hidden: 4, seed: 3);
        var s = new Vector<double>(new[] { 0.5, -0.5 });
        var a = carried.SelectAction(s, explore: false);
        carried.SelectAction(new Vector<double>(new[] { 3.0, 2.0 }), explore: false);
        carried.StoreExperience(s, a, 0.0, s, done: true);

        var afterDone = carried.SelectAction(s, explore: false);
        var firstAction = fresh.SelectAction(s, explore: false);
        Assert.Equal(firstAction[0], afterDone[0], 12);
    }

    private static TOTEMOptions<double> SmallTotem() => new()
    {
        ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
        CodebookSize = 8, CodebookDimension = 4, NumCodebooks = 1, Seed = 42,
    };

    [Fact]
    [Trait("category", "unit")]
    public void TOTEM_seed_reproduces_the_model_and_batches_are_forecast_per_row()
    {
        // #3004 items 5 and 6: the codebook ignored options.Seed, and a batch was tokenized as one series.
        var a = new TOTEM<double>(Arch(16, 4), SmallTotem());
        var b = new TOTEM<double>(Arch(16, 4), SmallTotem());
        var batch = Windows(2, 16);
        var single = FirstWindow(batch);
        var fa = a.Forecast(single).ToArray();
        var fb = b.Forecast(single).ToArray();
        for (int i = 0; i < fa.Length; i++) Assert.Equal(fa[i], fb[i], 12);

        var both = a.Forecast(batch);
        Assert.Equal(2, both.Shape[0]);
        var row = Row(both, 0);
        Assert.Equal(fa.Length, row.Length);
        for (int i = 0; i < fa.Length; i++) Assert.Equal(fa[i], row[i], 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NeuralGARCH_forecast_follows_the_latest_return_and_the_variance_recursion()
    {
        // #2999 item 1: the forecast read the OLDEST return and ignored a shock on the latest one.
        var model = new AiDotNet.Finance.Volatility.NeuralGARCH<double>(Arch(1, 1),
            new NeuralGARCHOptions<double> { Seed = 42, LookbackWindow = 60, NumAssets = 1, DropoutRate = 0.0 });
        var rng = new Random(5);
        var r = Enumerable.Range(0, 60).Select(_ => 0.01 * (rng.NextDouble() * 2 - 1)).ToArray();
        Tensor<double> T(double[] a) => new(a, new[] { 60, 1 });
        double First(Tensor<double> f) => f.GetFlat(0);

        double baseline = First(model.ForecastVolatility(T(r), 5));
        var latest = (double[])r.Clone(); latest[59] = 0.2;
        var oldest = (double[])r.Clone(); oldest[0] = 0.2;
        double latestMove = Math.Abs(First(model.ForecastVolatility(T(latest), 5)) - baseline);
        double oldestMove = Math.Abs(First(model.ForecastVolatility(T(oldest), 5)) - baseline);
        Assert.True(latestMove > oldestMove, $"latest-return shock moved the forecast by {latestMove}, oldest by {oldestMove}.");

        // After a large shock the multi-step forecast decays monotonically toward the unconditional level.
        var path = model.ForecastVolatility(T(latest), 5);
        Assert.Equal(new[] { 5, 1 }, path.Shape.ToArray());
        for (int k = 1; k < 5; k++) Assert.True(path[k, 0] <= path[k - 1, 0] + 1e-15);

        // One forecast per batch row, each equal to the row alone.
        var batch = new Tensor<double>(r.Concat(latest).ToArray(), new[] { 2, 60, 1 });
        var both = model.ForecastVolatility(batch, 5);
        Assert.Equal(new[] { 2, 5, 1 }, both.Shape.ToArray());
        var alone = model.ForecastVolatility(T(r), 5);
        for (int k = 0; k < 5; k++) Assert.Equal(alone[k, 0], both[0, k, 0], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void MQCNN_forecast_depends_on_the_order_of_the_history()
    {
        // #2999 item 2: per-step dense layers + average pooling made the forecast a symmetric function of the
        // history (reversing a trending seasonal series changed it by 1.4e-15).
        var model = new MQCNN<double>(Arch(1, 72), new MQCNNOptions<double> { Seed = 42, DropoutRate = 0.0 });
        var x = Enumerable.Range(0, 168).Select(i => Math.Sin(2 * Math.PI * i / 24) + 0.01 * i + 2).ToArray();
        var forward = model.Predict(new Tensor<double>(x, new[] { 1, 168, 1 })).ToArray();
        var reversed = model.Predict(new Tensor<double>(Enumerable.Reverse(x).ToArray(), new[] { 1, 168, 1 })).ToArray();
        Assert.Equal(forward.Length, reversed.Length);
        double maxChange = forward.Zip(reversed, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(maxChange > 1e-6, $"reversing the history changed the forecast by only {maxChange}.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void MQCNN_runs_the_layers_it_is_given()
    {
        var layers = new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<double>>
        {
            new DenseLayer<double>(8), new DenseLayer<double>(8), new DenseLayer<double>(8), new DenseLayer<double>(6),
        };
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 6, layers: layers);
        var model = new MQCNN<double>(architecture, new MQCNNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, NumEncoderLayers = 1, NumDecoderLayers = 1, DropoutRate = 0.0,
        });
        var history = new Tensor<double>(Enumerable.Range(0, 8).Select(i => (double)i).ToArray(), new[] { 1, 8, 1 });

        // Without the layers the prediction was the history itself, one value wide.
        var prediction = model.Predict(history);
        Assert.Equal(6, prediction.Shape[prediction.Rank - 1]);
    }

    private static Tensor<double> Variables(int batch, double scaleVariable3, double shiftVariable3 = 0.0)
    {
        var x = new Tensor<double>(new[] { batch, 96, 7 });
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < 96; i++)
                for (int v = 0; v < 7; v++)
                {
                    double value = Math.Sin(0.05 * i) * (1 + v) + v;
                    if (v == 3) value = value * scaleVariable3 + shiftVariable3;
                    x[b, i, v] = b == 0 ? value : 100 * value + 50;
                }

        return x;
    }

    [Fact]
    [Trait("category", "unit")]
    public void NonStationaryTransformer_stationarizes_each_row_and_variable_and_forecasts_every_row()
    {
        // #2999 item 3: statistics were pooled over the batch and the variables, and a batch of 2 returned one row.
        // De-stationary attention is off here: its tau and Delta read every variable's statistics by design (Liu et
        // al. 2022), so with it on variable 3's scale legitimately reaches variable 0 through attention.
        var model = new NonStationaryTransformer<double>(Arch(7, 7),
            new NonStationaryTransformerOptions<double> { Seed = 42, Dropout = 0.0, UseDeStationaryAttention = false });
        var single = model.Forecast(Variables(1, 1.0));
        Assert.Equal(new[] { 1, 24, 7 }, single.Shape.ToArray());

        // Series Stationarization alone (Liu et al. 2022, Sec. 3.1): z = (x - mean) / sqrt(var + 1e-5) per row and
        // variable. Shifting variable 3 leaves every variable's z unchanged, so variable 0's forecast cannot move; pooled
        // statistics would move it, since the shift changes both the pooled mean and the pooled variance. A shift, not a
        // scale: scaling by c turns z into c d / sqrt(c^2 var + 1e-5), which the paper's epsilon makes differ by
        // 1e-5 / (2 var) relative. De-stationary attention is off here because its tau and delta are learned from the
        // raw series and its statistics (Eq. 6), so they legitimately carry variable 3's level into every variable.
        var stationarizationOnly = new NonStationaryTransformer<double>(Arch(7, 7),
            new NonStationaryTransformerOptions<double> { Seed = 42, Dropout = 0.0, UseDeStationaryAttention = false });
        var unshifted = stationarizationOnly.Forecast(Variables(1, 1.0));
        var shifted = stationarizationOnly.Forecast(Variables(1, 1.0, shiftVariable3: 1000.0));
        for (int h = 0; h < 24; h++)
        {
            Assert.Equal(unshifted[0, h, 0], shifted[0, h, 0], 9);
        }

        var both = model.Forecast(Variables(2, 1.0));
        Assert.Equal(new[] { 2, 24, 7 }, both.Shape.ToArray());
        for (int h = 0; h < 24; h++)
            for (int v = 0; v < 7; v++)
                Assert.Equal(single[0, h, v], both[0, h, v], 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void GraphWaveNet_diffusion_has_learned_weights_per_hop_and_support()
    {
        // #2999 item 4: the diffusion used fixed coefficients 1/(k+2), so DiffusionSteps 1 and 3 had the same
        // parameter count (1364).
        var adjacency = new Tensor<double>(new[] { 0.0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0 }, new[] { 4, 4 });
        int Count(int k) => new AiDotNet.Finance.Graph.GraphWaveNet<double>(Arch(12, 12),
            new GraphWaveNetOptions<double> { NumNodes = 4, NumFeatures = 1, SequenceLength = 12, ForecastHorizon = 12,
                UseAdaptiveGraph = false, DiffusionSteps = k, Seed = 3 }, adjacency).GetParameters().Length;
        // Two supports (the graph and its transpose), one 12 x 12 weight per support and hop.
        Assert.Equal(2 * 2 * 12 * 12, Count(3) - Count(1));
    }

    [Fact]
    [Trait("category", "unit")]
    public void NonStationaryTransformer_destationary_attention_restores_the_scale_normalization_removed()
    {
        // #2999 item 3 (Liu et al. 2022, Sec. 3.2): with normalization alone the model is equivariant to the
        // series' scale and offset, forecast(a x + b) = a forecast(x) + b, because attention only sees the
        // normalized series. tau = exp(MLP(sigma, x)) and Delta = MLP(mu, x) put the lost statistics back into
        // every attention layer, so the de-stationary model is NOT equivariant. tau and Delta were parameters that
        // nothing read.
        static double MaxEquivarianceGap(bool deStationary, double magnitude)
        {
            var model = new NonStationaryTransformer<double>(Arch(7, 7), new NonStationaryTransformerOptions<double>
            {
                Seed = 42, Dropout = 0.0, UseDeStationaryAttention = deStationary,
            });
            // The paper's z = (x - mean) / sqrt(var + 1e-5) is equivariant only up to its epsilon: scaling by a turns z
            // into a d / sqrt(a^2 var + 1e-5), off by 1e-5 (1 - 1 / a^2) / (2 var) relative (9e-6 for variable 0 of
            // Variables, var 0.5). A 1000x series puts that at 1e-11, so the check is of the equivariance itself. The
            // de-stationary check keeps the unit series: its tau = exp(MLP(raw x, sigma)) saturates on a 1000x one.
            var x = Variables(1, 1.0);
            for (int i = 0; i < x.Length; i++) x[i] = magnitude * x.GetFlat(i);
            var shifted = new Tensor<double>(x.Shape.ToArray());
            for (int i = 0; i < x.Length; i++) shifted[i] = 3.0 * x.GetFlat(i) + 20.0;
            var plain = model.Forecast(x);
            var moved = model.Forecast(shifted);
            double gap = 0;
            for (int i = 0; i < plain.Length; i++)
                gap = Math.Max(gap, Math.Abs(moved.GetFlat(i) - (3.0 * plain.GetFlat(i) + 20.0)));
            return gap;
        }

        Assert.True(MaxEquivarianceGap(false, 1000.0) < 1e-6, "Normalization alone must be scale/offset equivariant.");
        Assert.True(MaxEquivarianceGap(true, 1.0) > 1e-6, "De-stationary attention must see the series statistics.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Attention_destationary_factors_rescale_and_offset_the_logits()
    {
        // softmax((tau Q K^T + 1 Delta^T) / sqrt(d)) V: tau = 1, Delta = 0 is plain attention; a Delta equal on every
        // key cancels in the softmax; tau = 0 attends uniformly, so every query position gets the same output.
        var layer = new MultiHeadAttentionLayer<double>(2, 4);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var input = new Tensor<double>(new[] { 2, 5, 8 });
        for (int i = 0; i < input.Length; i++) input[i] = rng.NextDouble() - 0.5;
        var plain = layer.Forward(input);

        Tensor<double> With(double tau0, double tau1, double[] delta)
        {
            layer.DeStationaryTau = new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { tau0, tau1 }));
            layer.DeStationaryDelta = new Tensor<double>(new[] { 2, 5 }, new Vector<double>(delta));
            try { return layer.Forward(input); }
            finally { layer.DeStationaryTau = null; layer.DeStationaryDelta = null; }
        }

        var identity = With(1, 1, new double[10]);
        var constantDelta = With(1, 1, Enumerable.Repeat(2.5, 10).ToArray());
        for (int i = 0; i < plain.Length; i++)
        {
            Assert.Equal(plain.GetFlat(i), identity.GetFlat(i), 10);
            Assert.Equal(plain.GetFlat(i), constantDelta.GetFlat(i), 10);
        }

        var uniform = With(0, 1, new double[10]);
        for (int q = 1; q < 5; q++)
            for (int d = 0; d < 8; d++)
                Assert.Equal(uniform[0, 0, d], uniform[0, q, d], 10);
        Assert.True(Math.Abs(uniform[1, 0, 0] - uniform[1, 1, 0]) > 1e-9 || Math.Abs(uniform[1, 0, 1] - uniform[1, 1, 1]) > 1e-9,
            "Row 1 keeps tau = 1, so its queries still attend differently.");

        // A large Delta on key 2 of row 0 makes every query of row 0 attend to key 2 alone.
        var delta = new double[10];
        delta[2] = 200.0;
        var focused = With(1, 1, delta);
        for (int q = 1; q < 5; q++)
            for (int d = 0; d < 8; d++)
                Assert.Equal(focused[0, 0, d], focused[0, q, d], 8);
    }

    // #2999 item 8 / #3004 item 6: two instances built from identical options with Seed = 42 forecast differently.
    // The issue's order: build both, then forecast with each, so the second construction runs between the first
    // model's construction and its first (lazily initialising) forward. No architecture seed, no ambient fallback:
    // the seed comes only from the options.
    private static void AssertSameSeedSameModel(Func<NeuralNetworkBase<double>> build, Tensor<double> window)
    {
        var first = build();
        var second = build();
        var a = first.Predict(window);
        var b = second.Predict(window);
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++) Assert.Equal(a.GetFlat(i), b.GetFlat(i), 12);
        var pa = first.GetParameters();
        var pb = second.GetParameters();
        Assert.Equal(pa.Length, pb.Length);
        for (int i = 0; i < pa.Length; i++) Assert.Equal(pa[i], pb[i], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Equal_options_seeds_give_equal_DeepFactor_ScoreGrad_MQCNN_and_NonStationaryTransformer()
    {
        AssertSameSeedSameModel(() => new DeepFactor<double>(Arch(1, 6), new DeepFactorOptions<double>
            { LookbackWindow = 24, ForecastHorizon = 6, NumFactors = 3, FactorHiddenDimension = 8, LocalHiddenDimension = 4, Seed = 42 }),
            FirstWindow(Windows(1, 24)));
        AssertSameSeedSameModel(() => new ScoreGrad<double>(Arch(24, 4), new ScoreGradOptions<double>
            { SequenceLength = 24, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 2, NumNoiseScales = 2, NumLangevinSteps = 4, NumSamples = 4, Seed = 42 }),
            FirstWindow(Windows(1, 24)));
        var history = Enumerable.Range(0, 168).Select(i => Math.Sin(2 * Math.PI * i / 24) + 2).ToArray();
        AssertSameSeedSameModel(() => new MQCNN<double>(Arch(1, 72), new MQCNNOptions<double> { Seed = 42, DropoutRate = 0.0 }),
            new Tensor<double>(history, new[] { 1, 168, 1 }));
        AssertSameSeedSameModel(() => new NonStationaryTransformer<double>(Arch(7, 7),
            new NonStationaryTransformerOptions<double> { Seed = 42, Dropout = 0.0 }), Variables(1, 1.0));
    }

    [Fact]
    public void GatTrainsABatchOfWindowsOnPerWindowTokensAndGraphs()
    {
        // A [batch, lookback, assets] batch builds per-window asset tokens and per-window TMFG graphs
        // rather than feeding raw panels to the graph-attention layer.
        const int assets = 12;
        var options = new GraphAttentionPortfolioOptions<double> { NumAssets = assets, CorrelationWindow = 40, DropoutRate = 0.0, Seed = 11 };
        var model = new GraphAttentionPortfolio<double>(options);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(11);
        var batch = new Tensor<double>(new[] { 2, 40, assets });
        var holding = new Tensor<double>(new[] { 2, 20, assets });
        for (int i = 0; i < batch.Length; i++) batch[i] = (rng.NextDouble() - 0.5) * 0.02;
        for (int i = 0; i < holding.Length; i++) holding[i] = 0.002 + ((rng.NextDouble() - 0.5) * 0.02);

        var before = model.GetParameters().ToArray();
        model.Train(batch, holding);
        var after = model.GetParameters().ToArray();

        Assert.False(double.IsNaN(model.GetLastLoss()) || double.IsInfinity(model.GetLastLoss()));
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);
    }
}
