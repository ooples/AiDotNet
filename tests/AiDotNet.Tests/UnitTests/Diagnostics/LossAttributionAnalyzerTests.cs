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
        Assert.Equal(2.3, profile.LossAttribution.KlDivergenceNats ?? -1.0, precision: 6);
        Assert.Contains("TestLM", profile.LossAttribution.FormatSummary());
    }
}
