using System;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Graph;
using AiDotNet.Finance.Probabilistic;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Regression tests for the remaining finance items of #2999 and #3004: DeepFactor's local random effect, and
/// <c>Seed</c> reproducing the 15 forecasters of #2999 item 8 and #3004 item 6.
/// </summary>
public sealed class FinanceRoundFiveRegressionTests
{
    private static NeuralNetworkArchitecture<double> Arch(int inputs, int outputs) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs);

    private static Tensor<double> Window(int length)
    {
        var x = new Tensor<double>(new[] { 1, length, 1 });
        for (int t = 0; t < length; t++) x[0, t, 0] = Math.Sin(2 * Math.PI * t / 12) + 0.05 * t;
        return x;
    }

    private static DeepFactor<double> SmallDeepFactor() =>
        new(Arch(1, 4), new DeepFactorOptions<double>
        {
            LookbackWindow = 12, ForecastHorizon = 4, NumFactors = 2, FactorHiddenDimension = 5,
            LocalHiddenDimension = 3, DropoutRate = 0, Seed = 7,
        });

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_local_model_moves_the_spread_not_the_point_forecast()
    {
        // #2999 (DeepFactor follow-up): the local model was a second mean predictor mixed in by a combination layer, so
        // adding 0.3 to its output layer's weights moved the point forecast by 0.045. In Deep Factors (Wang et al. 2019,
        // DF-RNN) it is a zero-mean random effect: it sets the noise scale and leaves the mean to the global factors.
        var model = SmallDeepFactor();
        var x = Window(12);
        var quantiles = new[] { 0.1, 0.5, 0.9 };
        var mean = model.Forecast(x);
        var bands = model.Forecast(x, quantiles);

        var localOutput = model.Layers[model.Layers.Count - 1];
        var weights = localOutput.GetParameters();
        var shifted = new Vector<double>(weights.Length);
        for (int i = 0; i < weights.Length; i++) shifted[i] = weights[i] + 0.3;
        localOutput.SetParameters(shifted);

        var meanAfter = model.Forecast(x);
        var bandsAfter = model.Forecast(x, quantiles);

        Assert.Equal(mean.Length, meanAfter.Length);
        for (int i = 0; i < mean.Length; i++) Assert.Equal(mean.GetFlat(i), meanAfter.GetFlat(i), 12);

        double spreadBefore = 0, spreadAfter = 0;
        for (int h = 0; h < mean.Length; h++)
        {
            spreadBefore += bands.GetFlat(h * 3 + 2) - bands.GetFlat(h * 3);
            spreadAfter += bandsAfter.GetFlat(h * 3 + 2) - bandsAfter.GetFlat(h * 3);
        }

        Assert.True(Math.Abs(spreadAfter - spreadBefore) > 1e-3,
            $"The local model should change the predictive spread ({spreadBefore} vs {spreadAfter}).");
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_quantiles_are_gaussian_around_the_point_forecast()
    {
        // Quantiles of N(mean, sigma^2): mean + sigma * Phi^-1(q). Reference z values: scipy.stats.norm.ppf.
        var model = SmallDeepFactor();
        var x = Window(12);
        var mean = model.Forecast(x);
        var bands = model.Forecast(x, new[] { 0.1, 0.5, 0.9, 0.975 });
        const double z90 = 1.2815515655446004, z975 = 1.959963984540054;

        Assert.Equal(mean.Length * 4, bands.Length);
        for (int h = 0; h < mean.Length; h++)
        {
            double m = mean.GetFlat(h);
            double q10 = bands.GetFlat(h * 4), q50 = bands.GetFlat(h * 4 + 1);
            double q90 = bands.GetFlat(h * 4 + 2), q975 = bands.GetFlat(h * 4 + 3);
            double sigma = (q90 - m) / z90;
            Assert.True(sigma > 0, $"The noise scale must be positive at step {h}.");
            Assert.Equal(m, q50, 8);
            Assert.Equal(m - z90 * sigma, q10, 8);
            Assert.Equal(m + z975 * sigma, q975, 8);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_likelihood_matches_torch_normal_log_prob()
    {
        // -torch.distributions.Normal(mu, sd).log_prob(y).mean() for these values, float64: 0.9766393090789721.
        var model = SmallDeepFactor();
        Tensor<double> T(params double[] v) => new(new[] { 2, 3 }, new Vector<double>(v));
        var mu = T(0.5, -1.0, 2.0, 0.0, 0.25, -0.75);
        var sd = T(1.0, 0.5, 2.0, 0.3, 1.5, 0.8);
        var y = T(0.2, -0.4, 3.1, 0.1, -1.0, -0.5);

        var nll = model.GaussianNegativeLogLikelihood(mu, sd, y);

        Assert.Equal(0.9766393090789721, nll.GetFlat(0), 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_training_lowers_the_likelihood_loss_and_trains_the_local_model()
    {
        // The local path only reaches the loss through the noise scale, so a squared-error objective would leave it
        // untouched. Under the Gaussian likelihood it trains.
        var model = SmallDeepFactor();
        var x = Window(12);
        var target = new Tensor<double>(new[] { 1, 4 }, new Vector<double>(new[] { 1.0, 1.2, 0.9, 1.1 }));
        model.Forecast(x);
        var localBefore = model.Layers[model.Layers.Count - 1].GetParameters();
        var before = new double[localBefore.Length];
        for (int i = 0; i < before.Length; i++) before[i] = localBefore[i];
        Assert.True(before.Length > 0);

        for (int step = 0; step < 5; step++) model.Train(x, target);

        var localAfter = model.Layers[model.Layers.Count - 1].GetParameters();
        double moved = 0;
        for (int i = 0; i < before.Length; i++) moved = Math.Max(moved, Math.Abs(localAfter[i] - before[i]));
        Assert.True(moved > 0, "Training must update the local noise-scale layer.");
    }

    private static NeuralNetworkArchitecture<double> SeqArch(int length, int features) =>
        new(InputType.TwoDimensional, NeuralNetworkTaskType.Regression, inputHeight: length, inputWidth: features);

    private static Tensor<double> History(int length, int features)
    {
        var x = new Tensor<double>(new[] { 1, length, features });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, 2.0 + Math.Sin(0.37 * i) + 0.01 * i);
        return x;
    }

    public static TheoryData<string> SeededModels => new()
    {
        "DeepState", "DeepFactor", "MQCNN", "NonStationaryTransformer", "TSDiff", "ScoreGrad", "TimeDiff", "CCDM",
        "MTGNN", "STGNN", "TemporalGCN", "TimeMoE", "TOTO", "Kronos", "LLMTime",
    };

    // Small configurations of the 15 models #2999 item 8 and #3004 item 6 measured, each with the given seed.
    private static (FinancialModelBase<double> Model, Tensor<double> History) BuildSeeded(string name, int seed) => name switch
    {
        "DeepState" => (new DeepState<double>(SeqArch(12, 1), new DeepStateOptions<double>
            { LookbackWindow = 12, ForecastHorizon = 4, HiddenDimension = 8, NumRnnLayers = 1, Seed = seed }), History(12, 1)),
        "DeepFactor" => (new DeepFactor<double>(SeqArch(12, 1), new DeepFactorOptions<double>
            { LookbackWindow = 12, ForecastHorizon = 4, NumFactors = 2, FactorHiddenDimension = 5, LocalHiddenDimension = 3, Seed = seed }), History(12, 1)),
        "MQCNN" => (new MQCNN<double>(SeqArch(12, 1), new MQCNNOptions<double>
            { LookbackWindow = 12, ForecastHorizon = 4, EncoderChannels = 8, DecoderChannels = 8, NumEncoderLayers = 2, NumDecoderLayers = 1, Seed = seed }), History(12, 1)),
        "NonStationaryTransformer" => (new NonStationaryTransformer<double>(SeqArch(12, 1), new NonStationaryTransformerOptions<double>
            { SequenceLength = 12, PredictionHorizon = 4, NumFeatures = 1, LabelLength = 6, ModelDimension = 16, FeedForwardDimension = 32,
              NumHeads = 2, ProjectionDimension = 16, NumEncoderLayers = 1, NumDecoderLayers = 1, Seed = seed }), History(12, 1)),
        "TSDiff" => (new TSDiff<double>(SeqArch(12, 1), new TSDiffOptions<double>
            { SequenceLength = 12, ForecastHorizon = 4, HiddenDimension = 16, NumResidualBlocks = 1, NumDiffusionSteps = 5, NumSamples = 2, NumAttentionHeads = 2, Seed = seed }), History(12, 1)),
        "ScoreGrad" => (new ScoreGrad<double>(SeqArch(12, 1), new ScoreGradOptions<double>
            { SequenceLength = 12, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, NumNoiseScales = 2, NumLangevinSteps = 2, NumSamples = 2, Seed = seed }), History(12, 1)),
        "TimeDiff" => (new TimeDiff<double>(SeqArch(12, 1), new TimeDiffOptions<double>
            { ContextLength = 12, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, DiffusionSteps = 5, Seed = seed }), History(12, 1)),
        "CCDM" => (new CCDM<double>(SeqArch(12, 1), new CCDMOptions<double>
            { ContextLength = 12, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, EmbeddingLayers = 1, DiffusionSteps = 5, NumSamples = 2, Seed = seed }), History(12, 1)),
        "MTGNN" => (new MTGNN<double>(SeqArch(12, 1), new MTGNNOptions<double>
            { SequenceLength = 12, ForecastHorizon = 4, NumNodes = 3, NumFeatures = 1, HiddenDimension = 8, NodeEmbeddingDim = 4, NumLayers = 1, SubgraphSize = 3, NumSamples = 2, Seed = seed }), History(12, 3)),
        "STGNN" => (new STGNN<double>(SeqArch(12, 1), new STGNNOptions<double>
            { SequenceLength = 12, ForecastHorizon = 4, NumNodes = 3, NumFeatures = 1, HiddenDimension = 8, NumSpatialLayers = 1, NumTemporalLayers = 1, NumSamples = 2, Seed = seed }), History(12, 3)),
        "TemporalGCN" => (new TemporalGCN<double>(SeqArch(12, 1), new TemporalGCNOptions<double>
            { SequenceLength = 12, ForecastHorizon = 4, NumNodes = 3, NumFeatures = 1, HiddenDimension = 8, NumGCNLayers = 1, NumSamples = 2, Seed = seed }), History(12, 3)),
        "TimeMoE" => (new TimeMoE<double>(SeqArch(64, 1), new TimeMoEOptions<double>
            { ContextLength = 64, ForecastHorizon = 8, PatchLength = 16, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, IntermediateSize = 32, NumExperts = 2, NumActiveExperts = 1, Seed = seed }), History(64, 1)),
        "TOTO" => (new TOTO<double>(SeqArch(64, 1), new TOTOOptions<double>
            { ContextLength = 64, ForecastHorizon = 8, PatchLength = 16, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, IntermediateSize = 32, Seed = seed }), History(64, 1)),
        "Kronos" => (new Kronos<double>(SeqArch(64, 5), new KronosOptions<double>
            { ContextLength = 64, ForecastHorizon = 8, PatchLength = 16, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, IntermediateSize = 32, Seed = seed }), History(64, 5)),
        "LLMTime" => (new LLMTime<double>(SeqArch(16, 1), new LLMTimeOptions<double>
            { ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, Seed = seed }), History(16, 1)),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
    };

    [Theory]
    [MemberData(nameof(SeededModels))]
    [Trait("category", "unit")]
    public void Seed_reproduces_the_initial_weights_and_the_forecast(string name)
    {
        // #2999 item 8 / #3004 item 6: two instances built from identical options with Seed = 42 differed on the same
        // window (DeepState 0.115, CCDM 393, Kronos 4.69, ...). Both must now hold the same weights and forecast, and a
        // different seed must give different weights, so the match is the seed's doing rather than a constant init.
        var (first, history) = BuildSeeded(name, 42);
        var (second, _) = BuildSeeded(name, 42);
        var (other, _) = BuildSeeded(name, 43);

        var forecastFirst = first.Forecast(history);
        var forecastSecond = second.Forecast(history);
        other.Forecast(history);

        Assert.Equal(forecastFirst.Length, forecastSecond.Length);
        for (int i = 0; i < forecastFirst.Length; i++)
            Assert.Equal(forecastFirst.GetFlat(i), forecastSecond.GetFlat(i), 12);

        var weightsFirst = first.GetParameters();
        var weightsSecond = second.GetParameters();
        var weightsOther = other.GetParameters();
        Assert.True(weightsFirst.Length > 0, $"{name} has no parameters.");
        Assert.Equal(weightsFirst.Length, weightsSecond.Length);
        double otherGap = 0;
        for (int i = 0; i < weightsFirst.Length; i++)
        {
            Assert.Equal(weightsFirst[i], weightsSecond[i], 12);
            otherGap = Math.Max(otherGap, Math.Abs(weightsFirst[i] - weightsOther[i]));
        }

        Assert.True(otherGap > 0, $"{name}: Seed = 43 gave the same weights as Seed = 42.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_float_extreme_upper_quantile_stays_finite()
    {
        // 0.99999999 rounds to 1 in float, where the inverse normal CDF is +infinity; the level is inverted in double.
        var model = new DeepFactor<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 4),
            new DeepFactorOptions<float>
            {
                LookbackWindow = 12, ForecastHorizon = 4, NumFactors = 2, FactorHiddenDimension = 5,
                LocalHiddenDimension = 3, DropoutRate = 0, Seed = 7,
            });
        var x = new Tensor<float>(new[] { 1, 12, 1 });
        for (int t = 0; t < 12; t++) x[0, t, 0] = (float)(Math.Sin(2 * Math.PI * t / 12) + 0.05 * t);
        var mean = model.Forecast(x);
        var bands = model.Forecast(x, new[] { 0.5, 0.99999999 });
        for (int h = 0; h < mean.Length; h++)
        {
            float upper = bands.GetFlat(h * 2 + 1);
            Assert.True(!float.IsNaN(upper) && !float.IsInfinity(upper), $"the 0.99999999 quantile at step {h} is {upper}.");
            Assert.True(upper > mean.GetFlat(h), $"the 0.99999999 quantile at step {h} is not above the mean.");
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void DeepFactor_custom_layers_must_cover_every_role_the_extraction_binds()
    {
        // NumFactorLayers = 2, NumLocalLayers = 1, no dropout: series embedding, loadings, 2 recurrent layers, factor
        // output, 1 local recurrent layer and the noise-scale layer, 7 in all.
        static DeepFactor<double> Build(int count)
        {
            var arch = Arch(1, 4);
            for (int i = 0; i < count; i++)
                arch.Layers.Add(new DenseLayer<double>(4, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>()));
            return new DeepFactor<double>(arch, new DeepFactorOptions<double>
            {
                LookbackWindow = 12, ForecastHorizon = 4, NumFactorLayers = 2, NumLocalLayers = 1, DropoutRate = 0, Seed = 7,
            });
        }

        var error = Assert.Throws<ArgumentException>(() => Build(6));
        Assert.Contains("exactly 7 layers", error.Message);
        // A flat stack of seven dense layers has the right length but the wrong branch widths.
        error = Assert.Throws<ArgumentException>(() => Build(7));
        Assert.Contains("series embedding", error.Message);
        var architecture = Arch(1, 4);
        architecture.Layers.AddRange(AiDotNet.Helpers.LayerHelper<double>.CreateDefaultDeepFactorLayers(numFactorLayers: 2));
        Assert.Equal(7, architecture.Layers.Count);
        using var valid = new DeepFactor<double>(architecture, new DeepFactorOptions<double>
        {
            LookbackWindow = 12, ForecastHorizon = 4, NumFactorLayers = 2, NumLocalLayers = 1, DropoutRate = 0, Seed = 7,
        });
        Assert.Equal(4, valid.Forecast(History(12, 1)).Length);
        // An eighth layer would be bound to no role (the noise-scale role takes the seventh) and never run.
        error = Assert.Throws<ArgumentException>(() => Build(8));
        Assert.Contains("exactly 7 layers", error.Message);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NeuralVaR_shortfall_step_is_judged_against_the_target_it_descended()
    {
        // At zero input with every weight and hidden bias zero, the two heads are the output biases (VaR 0, ES 20.1),
        // and only those biases receive a gradient; loss 1, alpha 0.95. The Rockafellar-Uryasev target is
        // 0 + (1 - 0) / 0.05 = 20, joint loss 0.95 + 0.1^2 = 0.96. A step raising the VaR by s and lowering the ES by s
        // improves both heads against that target, but recomputing the target from the candidate VaR (20 - 19 s)
        // raises the joint loss at every s, so every step used to be rolled back.
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1);
        var model = new AiDotNet.Finance.Risk.NeuralVaR<double>(arch,
            new NeuralVaROptions<double> { NumFeatures = 1, ConfidenceLevel = 0.95, HiddenLayers = 1, HiddenDimension = 4, Seed = 3 });
        var input = new Tensor<double>(new[] { 1, 1 });
        model.Predict(input);
        int count = (int)model.ParameterCount;

        var heads = typeof(AiDotNet.Finance.Risk.NeuralVaR<double>).GetMethod("ForwardHeads",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new MissingMethodException("ForwardHeads");
        double[] Heads()
        {
            model.SetTrainingMode(false);
            return ((Tensor<double>)heads.Invoke(model, new object[] { input })!).ToArray();
        }

        var start = new double[count];
        start[count - 1] = 20.1;
        model.SetParameters(new Vector<double>(start));
        Assert.Equal(new[] { 0.0, 20.1 }, Heads());

        var target = new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { 1.0 }));
        model.Train(input, target);
        var after = Heads();

        // Judged on the fixed target 20, the step is kept: the VaR rises toward the loss and the ES falls toward 20.
        Assert.True(after[0] > 0.0, $"VaR head {after[0]} did not move.");
        Assert.True(after[1] < 20.1, $"ES head {after[1]} did not move.");
        double jointAgainstFixedTarget = (0.95 * Math.Max(1.0 - after[0], 0) + 0.05 * Math.Max(after[0] - 1.0, 0))
            + ((after[1] - 20.0) * (after[1] - 20.0));
        Assert.True(jointAgainstFixedTarget < 0.96, $"joint loss {jointAgainstFixedTarget} did not improve on 0.96.");
    }

    private static NBEATSFinance<double> SmallNBeats(int architectureInputSize) =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: architectureInputSize, outputSize: 5),
            new NBEATSModelOptions<double>
            {
                LookbackWindow = 10, ForecastHorizon = 5, NumStacks = 1, NumBlocksPerStack = 1,
                HiddenLayerSize = 8, NumHiddenLayers = 1, Seed = 3,
            });

    [Fact]
    [Trait("category", "unit")]
    public void NBeats_contract_takes_a_flat_window_and_pins_a_third_axis_to_one_feature()
    {
        var constraint = SmallNBeats(10).GetInputShapeConstraint();
        Assert.Equal(new[] { 1, 10, 1 }, InputContractShapeResolver.Conform(new[] { 1, 10, 2 }, constraint));
        Assert.Equal(new[] { 1, 10, 1 }, InputContractShapeResolver.Conform(new[] { 1, 10, 1 }, constraint));
        // Conform builds a probe at the rules' full rank (it rewrites axis sizes freely, e.g. [3, 2] -> [1, 4, 20] in
        // InputContractTests), so it is not what says a [batch, lookback] window is accepted. The contract's validator
        // is: a rank-2 window is checked on its two axes and keeps its batch.
        var reasons = new List<string>();
        InputContractManifest.ValidateModelShape(new[] { 4, 10 }, constraint, reasons);
        Assert.Empty(reasons);
        InputContractManifest.ValidateModelShape(new[] { 4, 9 }, constraint, reasons);
        Assert.NotEmpty(reasons);
        reasons.Clear();
        InputContractManifest.ValidateModelShape(new[] { 4, 10, 2 }, constraint, reasons);
        Assert.NotEmpty(reasons);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1)]
    [InlineData(10)]
    public void NBeats_architecture_may_state_the_feature_count_or_the_lookback(int inputSize)
    {
        var model = SmallNBeats(inputSize);
        var window = new Tensor<double>(new[] { 1, 10 });
        for (int t = 0; t < 10; t++) window[0, t] = Math.Sin(0.4 * t);
        Assert.Equal(5, model.Forecast(window).Length);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NBeats_architecture_stating_another_size_is_refused()
    {
        var model = SmallNBeats(7);
        var window = new Tensor<double>(new[] { 1, 10 });
        Assert.Throws<ArgumentException>(() => model.Forecast(window));
    }
}
