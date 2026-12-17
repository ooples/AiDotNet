using System;
using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact-answer tests for <see cref="TemporalFusionTransformer{T}"/> (issue #2809). No reference library in the
/// fixture venv implements TFT, so the forward pass is checked against a hand computation instead: the weights are
/// set so every gated residual network (GRN) reduces to LayerNorm(input + GLU-constant) and the attention to a
/// uniform average, which leaves a path from the input values to the forecast that is computed below with plain
/// double arithmetic (embedding + sinusoidal position, LayerNorm, softmax selection, mean attention, pooled head).
/// </summary>
/// <remarks>
/// The weights are written into the model's own tensors by field name (as LSTMVAETests does), so the test does
/// not depend on the flat parameter order; a second check copies them to a fresh model through
/// GetParameters/SetParameters and expects the same answer. Tolerance 1e-10: every step is a short sum of O(1)
/// doubles; only summation order (and the ulp of Exp/Sqrt) can differ from the engine.
/// </remarks>
public class TemporalFusionTransformerExactAnswerTests
{
    private const int D = 4;      // HiddenSize
    private const int L = 3;      // LookbackWindow
    private const double Eps = 1e-5; // GatedResidualNetwork's LayerNorm epsilon
    private const double Tolerance = 1e-10;

    private static readonly double[] EmbW = { 1.0, -0.5, 0.25, 2.0 };
    private static readonly double[] EmbB = { 0.1, 0.0, -0.2, 0.0 };
    private static readonly double[] SelectBeta = { 0.2, -0.1, 0.0, 0.4 };   // selection logits (constant)
    private static readonly double[] FeatureB5 = { 0.3, -0.2, 0.1, 0.0 };    // GLU value bias; gate = sigmoid(0) = 1/2
    private static readonly double[] PostGamma = { 1.0, 0.5, 2.0, 1.0 };
    private static readonly double[] PostBeta = { 0.0, 0.1, 0.0, -0.1 };
    private static readonly double[] HeadW = { 0.7, -0.3, 0.2, 0.5 };
    private const double HeadB = 0.05;

    private static TemporalFusionTransformer<double> CreateModel() => new(new TemporalFusionTransformerOptions<double>
    {
        LookbackWindow = L,
        ForecastHorizon = 1,
        HiddenSize = D,
        NumAttentionHeads = 1,
        NumLayers = 1,
        QuantileLevels = new[] { 0.5 },
        Epochs = 1
    });

    private static object GetField(object owner, string name)
    {
        var field = owner.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        var value = field!.GetValue(owner);
        Assert.NotNull(value);
        return value!;
    }

    private static object FirstOf(object owner, string listName)
    {
        var list = Assert.IsAssignableFrom<System.Collections.IList>(GetField(owner, listName));
        Assert.NotEmpty(list);
        return list[0] ?? throw new InvalidOperationException($"{listName}[0] is null.");
    }

    private static void Fill(object owner, string name, double[] values)
    {
        var tensor = Assert.IsType<Tensor<double>>(GetField(owner, name));
        Assert.Equal(values.Length, tensor.Length);
        for (int i = 0; i < values.Length; i++) tensor[i] = values[i];
    }

    private static void Fill(object owner, string name, double value)
    {
        var tensor = Assert.IsType<Tensor<double>>(GetField(owner, name));
        for (int i = 0; i < tensor.Length; i++) tensor[i] = value;
    }

    // Every weight and bias of the GRN zero except LayerNorm gamma/beta and the GLU value bias b5.
    private static void SetGrn(object grn, double[] b5, double[] gamma, double[] beta)
    {
        foreach (var name in new[] { "_w2", "_b2", "_w1", "_b1", "_w4", "_b4", "_w5" })
            Fill(grn, name, 0.0);
        Assert.Null(grn.GetType().GetField("_skipProjection", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(grn));
        Fill(grn, "_b5", b5);
        Fill(grn, "_lnGamma", gamma);
        Fill(grn, "_lnBeta", beta);
    }

    private static void SetKnownWeights(TemporalFusionTransformer<double> model)
    {
        var zeros = new double[D];
        var ones = new double[] { 1, 1, 1, 1 };
        var identity = new double[D * D];
        for (int i = 0; i < D; i++) identity[i * D + i] = 1.0;

        Fill(model, "_inputEmbeddingWeight", EmbW);
        Fill(model, "_inputEmbeddingBias", EmbB);
        SetGrn(GetField(model, "_vsnSelectGrn"), zeros, zeros, SelectBeta);   // output = beta for every row
        SetGrn(GetField(model, "_vsnFeatureGrn"), FeatureB5, ones, zeros);   // LN(x + b5/2)
        SetGrn(GetField(model, "_enrichmentGrn"), zeros, ones, zeros);       // LN(x)
        SetGrn(FirstOf(model, "_postAttentionGrns"), zeros, PostGamma, PostBeta);
        // The one interpretable attention layer (one head): all scores 0 -> uniform attention; values and output
        // projection identity, no biases.
        var attention = FirstOf(model, "_attentionLayers");
        Fill(attention, "_queryWeight", 0.0);
        Fill(attention, "_queryBias", 0.0);
        Fill(attention, "_keyWeight", 0.0);
        Fill(attention, "_keyBias", 0.0);
        Fill(attention, "_valueWeight", identity);
        Fill(attention, "_valueBias", 0.0);
        Fill(attention, "_outputWeight", identity);
        Fill(model, "_forecastWeight", HeadW);
        Fill(model, "_forecastBias", new[] { HeadB });
    }

    private static double[] LayerNorm(double[] v, double[] gamma, double[] beta)
    {
        double mean = 0;
        foreach (var a in v) mean += a;
        mean /= v.Length;
        double variance = 0;
        foreach (var a in v) variance += (a - mean) * (a - mean);
        variance /= v.Length;
        double inv = 1.0 / Math.Sqrt(variance + Eps);
        var r = new double[v.Length];
        for (int i = 0; i < v.Length; i++) r[i] = (v[i] - mean) * inv * gamma[i] + beta[i];
        return r;
    }

    // The forward pass by hand. The model is untrained, so its normalisation is mean 0 / std 1 and no trend.
    private static double HandForecast(double[] x)
    {
        var ones = new double[] { 1, 1, 1, 1 };
        var zeros = new double[D];

        double expSum = 0;
        var sel = new double[D];
        for (int i = 0; i < D; i++) { sel[i] = Math.Exp(SelectBeta[i]); expSum += sel[i]; }
        for (int i = 0; i < D; i++) sel[i] /= expSum;

        var enriched = new double[L][];
        for (int t = 0; t < L; t++)
        {
            var row = new double[D];
            for (int i = 0; i < D; i++)
            {
                double angle = t / Math.Pow(10000, (2.0 * (i / 2.0)) / D);
                double pe = i % 2 == 0 ? Math.Sin(angle) : Math.Cos(angle);
                row[i] = x[t] * EmbW[i] + EmbB[i] + pe + 0.5 * FeatureB5[i];
            }
            var processed = LayerNorm(row, ones, zeros);
            var selected = new double[D];
            for (int i = 0; i < D; i++) selected[i] = processed[i] * sel[i];
            enriched[t] = LayerNorm(selected, ones, zeros);
        }

        var attnMean = new double[D];
        for (int t = 0; t < L; t++)
            for (int i = 0; i < D; i++) attnMean[i] += enriched[t][i] / L;

        var pooled = new double[D];
        for (int t = 0; t < L; t++)
        {
            var residual = new double[D];
            for (int i = 0; i < D; i++) residual[i] = enriched[t][i] + attnMean[i];
            var gated = LayerNorm(residual, PostGamma, PostBeta);
            for (int i = 0; i < D; i++) pooled[i] += gated[i] / L;
        }

        double y = HeadB;
        for (int i = 0; i < D; i++) y += pooled[i] * HeadW[i];
        return y;
    }

    [Fact]
    public void PredictSingle_KnownWeights_MatchesHandComputedForward()
    {
        var model = CreateModel();
        SetKnownWeights(model);

        var x1 = new[] { 0.5, -1.0, 2.0 };
        var x2 = new[] { -0.3, 0.8, 0.1 };
        double expected1 = HandForecast(x1);
        double expected2 = HandForecast(x2);

        Assert.Equal(expected1, model.PredictSingle(new Vector<double>(x1)), Tolerance);
        Assert.Equal(expected2, model.PredictSingle(new Vector<double>(x2)), Tolerance);
        // The input reaches the forecast: the two hand answers are far apart compared with the tolerance.
        Assert.True(Math.Abs(expected1 - expected2) > 1e-3, $"Hand forecasts {expected1} and {expected2} do not depend on the input.");
    }

    [Fact]
    public void SetParameters_CopiedKnownWeights_GiveTheSameHandComputedForward()
    {
        var source = CreateModel();
        SetKnownWeights(source);

        var target = CreateModel();
        target.SetParameters(source.GetParameters());

        var x = new[] { 1.5, 0.25, -0.75 };
        Assert.Equal(HandForecast(x), target.PredictSingle(new Vector<double>(x)), Tolerance);
    }
}
