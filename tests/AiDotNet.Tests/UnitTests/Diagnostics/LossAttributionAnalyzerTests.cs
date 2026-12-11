using System.Collections.Generic;
using System;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Diagnostics;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diagnostics;

public sealed class LossAttributionAnalyzerTests
{
    [Fact]
    public void AnalyzeWeights_UniformVsConstant_ComputesExpectedEntropyAndRowCosine()
    {
        // Constant matrix: 0 bits of entropy, 1.0 row cosine
        var constant = new float[16];
        for (int i = 0; i < constant.Length; i++) constant[i] = 1.0f;

        var constSummary = LossAttributionAnalyzer.AnalyzeWeights("const_layer", constant, rows: 4, cols: 4, nominalBitsPerWeight: 8.0, numBins: 256);
        Assert.Equal(16, constSummary.ParameterCount);
        Assert.True(constSummary.EmpiricalEntropyBits < 0.01, $"Expected ~0 entropy, got {constSummary.EmpiricalEntropyBits}");
        Assert.InRange(constSummary.MeanAbsRowCosine, 0.99, 1.01);

        // Orthogonal rows: 0.0 row cosine, positive entropy
        var ortho = new float[]
        {
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, 0f, 0f, 1f
        };
        var orthoSummary = LossAttributionAnalyzer.AnalyzeWeights("ortho_layer", ortho, rows: 4, cols: 4, nominalBitsPerWeight: 8.0, numBins: 16);
        Assert.True(orthoSummary.MeanAbsRowCosine < 1e-6);
        Assert.True(orthoSummary.NearZeroFraction >= 0.74);
    }

    [Fact]
    public void StratifyByBounds_ConservesTotalLossShare()
    {
        var nlls = new float[] { 1.0f, 2.0f, 5.0f, 8.0f };
        var ranks = new int[] { 10, 500, 3000, 25000 };
        var bounds = new int[] { 100, 1000, 5000, int.MaxValue };
        var labels = new[] { "top-100", "101-1k", "1k-5k", ">5k" };

        var buckets = LossAttributionAnalyzer.StratifyByBounds(nlls, ranks, bounds, labels);
        Assert.Equal(4, buckets.Count);
        Assert.Equal(1.0, buckets[0].MeanNll, precision: 6);
        Assert.Equal(8.0, buckets[3].MeanNll, precision: 6);

        double totalShare = 0.0;
        foreach (var b in buckets) totalShare += b.LossShare;
        Assert.InRange(totalShare, 0.999999, 1.000001);
        Assert.Equal(0.5, buckets[3].LossShare, precision: 6);
    }

    [Fact]
    public void AnalyzeMantissaPrecision_CountsUpdatesAtZeroWeightsAsActive()
    {
        // The update at zero lands; the update at one is below half an ULP (2^-24) and flushes.
        var summary = LossAttributionAnalyzer.AnalyzeMantissaPrecision(
            "layer", new[] { 0f, 1f }, new[] { 1f, (float)Math.Pow(2, -25) }, targetMantissaBits: 23);

        Assert.Equal(0.5, summary.UlpUnderflowFlushRate, precision: 12);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(12)]
    [InlineData(24)]
    [InlineData(52)]
    [InlineData(127)]
    public void AnalyzeMantissaPrecision_UsesTheExactExponentAtPowersOfTwo(int exponent)
    {
        float w = (float)Math.Pow(2, exponent);
        // Half an ULP of w at 23 mantissa bits is 2^(e-24); 3 * 2^(e-26) = 0.75 * 2^(e-24) is below it and must flush.
        float u = (float)(3 * Math.Pow(2, exponent - 26));

        var summary = LossAttributionAnalyzer.AnalyzeMantissaPrecision("layer", new[] { w }, new[] { u }, targetMantissaBits: 23);

        Assert.Equal(exponent, summary.MaxExponent2);
        Assert.Equal(1.0, summary.UlpUnderflowFlushRate, precision: 12);
    }

    [Fact]
    public void KlDivergence_ComesFromMeasuredTeacherCrossEntropy()
    {
        // Teacher (0.5, 0.5), student (0.9, 0.1): KL(T || S) = 0.5 ln(0.5/0.9) + 0.5 ln(0.5/0.1) = 0.5108 nats.
        var (crossEntropy, entropy) = LossAttributionAnalyzer.MeasureTeacherCrossEntropy(
            new[] { 0.5f, 0.5f }, new[] { 0.9f, 0.1f }, vocabSize: 2);
        var report = new LossAttributionReport
        {
            ValidationNll = -Math.Log(0.9), // a held-out first-class token: unrelated to KL
            TeacherCrossEntropyNats = crossEntropy,
            TeacherEntropyNats = entropy,
        };

        double expected = 0.5 * Math.Log(0.5 / 0.9) + 0.5 * Math.Log(0.5 / 0.1);
        Assert.Equal(expected, report.KlDivergenceNats ?? double.NaN, precision: 6);
        Assert.Equal(0.5108, report.KlDivergenceNats ?? double.NaN, precision: 4);
    }

    [Fact]
    public void ProfilerSession_AttachesLossAttributionReport()
    {
        var config = new ProfilingConfig
        {
            Enabled = true,
            EnableLossAttribution = true,
            EnableWeightEntropyCalorimeter = true,
            WeightEntropyBins = 256,
        };
        var session = new ProfilerSession(config);
        var report = new LossAttributionReport
        {
            ModelName = "TestLM",
            EvaluatedTokens = 1024,
            ValidationNll = 4.5,
            TrainingNll = 3.5,
            ReferenceNll = 2.2,
            TeacherEntropyNats = 2.2,
            WeightEntropies = new[]
            {
                new WeightEntropySummary
                {
                    LayerName = "proj0",
                    ParameterCount = 1024,
                    NominalBitsPerWeight = 4.0,
                    EmpiricalEntropyBits = 3.6,
                    CodewordFlipRate = 0.04,
                    RelativeUpdateNorm = 0.015,
                }
            }
        };

        session.SetLossAttribution(report);
        var profile = session.GetReport();
        Assert.NotNull(profile.LossAttribution);
        Assert.Equal(1.0, profile.LossAttribution.GeneralizationGapNats ?? -1.0, precision: 6);
        // No teacher cross-entropy was measured, so KL is unknown rather than ValidationNll - H(Teacher).
        Assert.Null(profile.LossAttribution.KlDivergenceNats);
        Assert.Contains("TestLM", profile.LossAttribution.FormatSummary());

        // Both exports carry the attached report.
        var exported = Assert.IsType<Dictionary<string, object?>>(profile.ToDictionary()["lossAttribution"]);
        Assert.Equal("TestLM", exported["modelName"]);
        var json = Newtonsoft.Json.Linq.JObject.Parse(profile.ToJson());
        Assert.Equal("TestLM", (string?)json["lossAttribution"]?["modelName"]);
        Assert.Equal(4.5, (double?)json["lossAttribution"]?["validationNll"]);
        Assert.Equal("proj0", (string?)json["lossAttribution"]?["weightEntropies"]?[0]?["layerName"]);
    }
}
