using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.TFT;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Issue #3010: the TemporalFusionTransformer's attention is TFT's interpretable multi-head attention (Lim et al. 2021,
/// Eq. 14-16), and NumLayers, DropoutRate and UseVariableSelection change the model while StaticCovariateSize, which
/// this univariate model cannot use, is rejected (TimeVaryingKnownSize / TimeVaryingUnknownSize are removed).
/// </summary>
public class TemporalFusionTransformerOptionsAndAttentionTests
{
    // pytorch-forecasting 1.8.0 InterpretableMultiHeadAttention(n_head=2, d_model=4), float64, eval mode, with the
    // parameters below copied in (W_Q / W_K split row-wise into the per-head q_layers / k_layers), applied to x as
    // query, key and value (scratch script tft_imha.py). Output [2, 3, 4] flattened.
    private static readonly double[] Reference =
    {
        -0.09428377958381817, 0.0030854549822885644, 0.09533263151959241, 0.029321375026803986,
        -0.13446204353426294, -0.21005049402385345, 0.06305867886622518, 0.23148630098776612,
        -0.11133059392150046, -0.07004032381426843, 0.0875214864684627, 0.0997918778091216,
        -0.1259081633158804, 0.12132952616539819, 0.1671522291394272, -0.06450875253293006,
        -0.10477914808384378, -0.15273139151270765, 0.05286051159065723, 0.1707004917673261,
        -0.10793221028170663, -0.21974389238863637, 0.03323372716355667, 0.2310411756964688,
    };

    [Fact]
    public void InterpretableAttention_MatchesPytorchForecasting()
    {
        const int heads = 2, d = 4, batch = 2, seq = 3;
        var attention = new InterpretableMultiHeadAttention<double>(d, heads, seed: 1);

        // [W_Q | b_Q | W_K | b_K | W_V (shared, [d/heads, d]) | b_V | W_H ([d, d/heads])]: 58 values.
        Assert.Equal(58, attention.ParameterCount);
        attention.SetParameters(new Vector<double>(Enumerable.Range(0, 58).Select(i => 0.5 * Math.Sin(0.7 * i + 0.3)).ToArray()));

        var x = new Tensor<double>(new[] { batch * seq, d });
        for (int b = 0; b < batch; b++)
            for (int s = 0; s < seq; s++)
                for (int j = 0; j < d; j++)
                    x[b * seq + s, j] = Math.Cos(0.45 * (b * seq * d + s * d + j)) + 0.1 * j;

        // The reference ran with mask=None; the TFT itself passes the causal decoder mask (#3089).
        var output = attention.Forward(x, batch, seq, causal: false).ToVector();
        Assert.Equal(Reference.Length, output.Length);
        for (int i = 0; i < Reference.Length; i++)
            Assert.True(Math.Abs(output[i] - Reference[i]) <= 1e-12, $"[{i}] = {output[i]:R}, reference {Reference[i]:R}");
    }

    private static TemporalFusionTransformerOptions<double> Small() => new TemporalFusionTransformerOptions<double>
    {
        LookbackWindow = 8,
        ForecastHorizon = 2,
        HiddenSize = 8,
        NumAttentionHeads = 2,
        NumLayers = 1,
        Epochs = 3,
        BatchSize = 8,
        QuantileLevels = new[] { 0.5 },
        Seed = 1,
    };

    private static double[] TrainAndForecast(TemporalFusionTransformerOptions<double> options)
    {
        var y = Enumerable.Range(0, 60).Select(t => Math.Sin(2 * Math.PI * t / 12) + 0.05 * t).ToArray();
        var x = new Matrix<double>(60, 1);
        for (int i = 0; i < 60; i++) x[i, 0] = i;
        var model = new TemporalFusionTransformer<double>(options);
        model.Train(x, new Vector<double>(y));
        return Enumerable.Range(52, 8).Select(i => model.PredictSingle(new Vector<double>(y.Skip(i - 8).Take(8).ToArray()))).ToArray();
    }

    private static double MaxDifference(double[] a, double[] b) => a.Zip(b, (p, q) => Math.Abs(p - q)).Max();

    [Fact]
    public void NumLayers_StacksAttentionLayers()
    {
        var one = new TemporalFusionTransformer<double>(Small());
        var options = Small();
        options.NumLayers = 3;
        var three = new TemporalFusionTransformer<double>(options);

        // Each extra layer adds one attention block (2*(64+8) + 4*8+4 + 8*4 = 212 for d = 8, 2 heads) and one GRN.
        long attention = new InterpretableMultiHeadAttention<double>(8, 2).ParameterCount;
        long grn = new GatedResidualNetwork<double>(8, 8, 8).ParameterCount;
        Assert.Equal(212, attention);
        Assert.Equal(one.ParameterCount + 2 * (attention + grn), three.ParameterCount);
        Assert.True(MaxDifference(TrainAndForecast(Small()), TrainAndForecast(options)) > 1e-6);
    }

    [Fact]
    public void UseVariableSelection_False_DropsTheSelectionNetworks()
    {
        var options = Small();
        options.UseVariableSelection = false;
        // The feature GRN (d -> d) and the selection GRN (d -> one logit per input variable; this model reads one).
        long grns = new GatedResidualNetwork<double>(8, 8, 8).ParameterCount + new GatedResidualNetwork<double>(8, 8, 1).ParameterCount;
        Assert.Equal(new TemporalFusionTransformer<double>(Small()).ParameterCount - grns,
            new TemporalFusionTransformer<double>(options).ParameterCount);
        Assert.True(MaxDifference(TrainAndForecast(Small()), TrainAndForecast(options)) > 1e-6);
    }

    [Fact]
    public void DropoutRate_ChangesTraining_ButNotInference()
    {
        var noDropout = Small();
        noDropout.DropoutRate = 0.0;
        var dropout = Small();
        dropout.DropoutRate = 0.6;
        var a = TrainAndForecast(noDropout);
        var b = TrainAndForecast(dropout);
        Assert.True(MaxDifference(a, b) > 1e-6);

        // The masks are drawn from the model's seed: a second model with the same options reproduces the forecast.
        Assert.Equal(b, TrainAndForecast(dropout));
    }

    [Fact]
    public void StaticCovariates_AreRejected_NotIgnored()
    {
        var options = Small();
        options.StaticCovariateSize = 3;
        Assert.Throws<ArgumentException>(() => new TemporalFusionTransformer<double>(options));
    }
}
