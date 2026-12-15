using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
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
        Assert.InRange(constSummary.MeanAbsRowCosine!.Value, 0.99, 1.01);

        // Orthogonal rows: 0.0 row cosine, positive entropy
        var ortho = new float[]
        {
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, 0f, 0f, 1f
        };
        var orthoSummary = LossAttributionAnalyzer.AnalyzeWeights("ortho_layer", ortho, rows: 4, cols: 4, nominalBitsPerWeight: 8.0, numBins: 16);
        Assert.True(orthoSummary.MeanAbsRowCosine!.Value < 1e-6);
        Assert.True(orthoSummary.NearZeroFraction >= 0.74);
    }

    [Fact]
    public void StratifyByBounds_ConservesTotalLossShare()
    {
        var nlls = new double[] { 1.0, 2.0, 5.0, 8.0 };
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

        Assert.Equal(0.5, summary.UlpUnderflowFlushRate!.Value, precision: 12);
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
        Assert.Equal(1.0, summary.UlpUnderflowFlushRate!.Value, precision: 12);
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

    [Fact]
    public void AnalyzeWeights_WithoutAMatrixLayout_ReportsRedundancyAsNotMeasured()
    {
        var summary = LossAttributionAnalyzer.AnalyzeWeights("bias_only", new[] { 1f, 1f, 1f, 1f });

        Assert.Null(summary.MeanAbsRowCosine);
        Assert.Contains("rowCos=not measured", new LossAttributionReport { WeightEntropies = new[] { summary } }.FormatSummary());
    }

    [Fact]
    public void AnalyzeWeights_MeasuresRedundancyOnTheWeightMatrixAlone()
    {
        // Two identical weight rows followed by two distinct biases: the matrix's rows have cosine 1, which the biases
        // appended to the parameter vector must not dilute.
        var parameters = new[] { 1f, 2f, 1f, 2f, 5f, -3f };
        var matrix = new[] { 1f, 2f, 1f, 2f };

        var summary = LossAttributionAnalyzer.AnalyzeWeights("dense", parameters, rows: 2, cols: 2, matrix: matrix);

        Assert.Equal(6, summary.ParameterCount);
        Assert.Equal(1.0, summary.MeanAbsRowCosine!.Value, precision: 12);
    }

    [Fact]
    public void AnalyzeMantissaPrecision_WithoutUpdates_ReportsTheFlushRateAsNotMeasured()
    {
        var summary = LossAttributionAnalyzer.AnalyzeMantissaPrecision("layer", new[] { 0.5f, 1f });

        Assert.Null(summary.UlpUnderflowFlushRate);
        Assert.Contains("ulpFlush=not measured", new LossAttributionReport { MantissaPrecisions = new[] { summary } }.FormatSummary());
    }

    [Fact]
    public void MeanNll_CategoricalAveragesOverRowsNotRowsTimesClasses()
    {
        // Two three-class rows, each giving its true class probability 0.5: NLL ln 2 per row, two rows.
        var predictions = new[] { 0.5, 0.25, 0.25, 0.25, 0.5, 0.25 };
        var targets = new[] { 1.0, 0, 0, 0, 1, 0 };

        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.Categorical, predictions, 3, targets, out double nll, out long count));
        Assert.Equal(Math.Log(2), nll, precision: 12);
        Assert.Equal(2, count);
    }

    [Fact]
    public void MeanNll_LogitsNormalizeWithinEachRow()
    {
        // Zero logits over three classes: ln 3 per row, not ln 6 from a softmax across both rows.
        var logits = new double[6];
        var targets = new[] { 1.0, 0, 0, 0, 0, 1 };

        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.CategoricalLogits, logits, 3, targets, out double nll, out long count));
        Assert.Equal(Math.Log(3), nll, precision: 12);
        Assert.Equal(2, count);
    }

    [Fact]
    public void MeanNll_LogitsLossOnPredictedProbabilitiesDoesNotApplySoftmaxTwice()
    {
        // A model trained on logits [2, 0] that returns softmax probabilities from Predict: the NLL of class 0 is
        // -log softmax([2, 0])[0] = 0.1269, not 0.3832 from treating the probabilities as logits.
        double p0 = Math.Exp(2) / (Math.Exp(2) + 1);
        var probabilities = new[] { p0, 1 - p0 };
        var logits = new[] { 2.0, 0.0 };
        var targets = new[] { 1.0, 0.0 };

        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.CategoricalLogits, probabilities, 2, targets, out double fromProbabilities, out _));
        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.CategoricalLogits, logits, 2, targets, out double fromLogits, out _));
        Assert.Equal(0.1269, fromProbabilities, precision: 4);
        Assert.Equal(fromLogits, fromProbabilities, precision: 12);
    }

    [Fact]
    public void MeanNll_SparseReadsEachRowsOwnLabel()
    {
        // Labels [0, 1] select 0.9 from each row: 0.105 nats, not 1.204 from reading both labels in the first row.
        var predictions = new[] { 0.9, 0.1, 0.1, 0.9 };
        var labels = new[] { 0.0, 1.0 };

        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.SparseCategorical, predictions, 2, labels, out double nll, out long count));
        Assert.Equal(-Math.Log(0.9), nll, precision: 12);
        Assert.Equal(2, count);
        Assert.False(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.SparseCategorical, predictions, 2, new[] { 0.0, 2.0 }, out _, out _));
    }

    [Fact]
    public void MeanNll_BinaryLogitsMatchTheProbabilityForm()
    {
        var logits = new[] { 1.5, -0.5, 3.0 };
        var targets = new[] { 1.0, 0.0, 0.0 };
        var probabilities = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++) probabilities[i] = 1 / (1 + Math.Exp(-logits[i]));

        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.BinaryLogits, logits, 1, targets, out double fromLogits, out long count));
        Assert.True(LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(
            NegativeLogLikelihoodKind.Binary, probabilities, 1, targets, out double fromProbabilities, out _));
        Assert.Equal(fromProbabilities, fromLogits, precision: 10);
        Assert.Equal(3, count);
    }

    private const double Tol = 1e-9;

    [Fact]
    public void WeightBitEntropy_AllEqualWeights_IsZeroBits()
    {
        var weights = Enumerable.Repeat(0.3f, 1000).ToArray();

        var e = LossAttributionAnalyzer.ComputeWeightBitEntropy("w", weights);

        Assert.Equal(1000, e.ParameterCount);
        Assert.Equal(1, e.DistinctPatterns);
        Assert.Equal(0.0, e.PlugInEntropyBits, 12);
        Assert.Equal(0.0, e.MillerMadowEntropyBits, 12);
        Assert.Equal(0.0, e.SignEntropyBits, 12);
        Assert.Equal(0.0, e.ExponentEntropyBits, 12);
        Assert.Equal(0.0, e.MantissaEntropyBits, 12);
        Assert.Equal(Math.Log(1000, 2), e.SampleSizeBoundBits, 9);
    }

    [Fact]
    public void HalfBitEntropy_EveryPatternOnce_IsSixteenBits()
    {
        var bits = new ushort[65536];
        for (int i = 0; i < bits.Length; i++) bits[i] = (ushort)i;

        var e = LossAttributionAnalyzer.ComputeHalfBitEntropy("all", bits);

        Assert.Equal(65536, e.DistinctPatterns);
        Assert.Equal(16.0, e.PlugInEntropyBits, 9);
        Assert.Equal(16.0, e.SampleSizeBoundBits, 9);
        Assert.Equal(16.0 + 65535.0 / (2.0 * 65536.0 * Math.Log(2.0)), e.MillerMadowEntropyBits, 9);
        Assert.Equal(1.0, e.SignEntropyBits, 9);
        Assert.Equal(5.0, e.ExponentEntropyBits, 9);
        Assert.Equal(10.0, e.MantissaEntropyBits, 9);
    }

    [Fact]
    public void WeightBitEntropy_EveryNonNaNHalfValueAsFloat_IsLog2OfTheCount()
    {
        // Every non-NaN FP16 value is exactly representable in FP32, so the float path must reproduce each pattern;
        // the 63,490 distinct patterns give exactly log2(63,490) bits, far above the 8-bit ceiling of a 256-bin histogram.
        var values = new List<float>();
        for (int i = 0; i < 65536; i++)
        {
            int exp = (i >> 10) & 0x1F;
            int mant = i & 0x3FF;
            if (exp == 31 && mant != 0) continue;
            values.Add(HalfBits.ToSingle((ushort)i));
        }

        var e = LossAttributionAnalyzer.ComputeWeightBitEntropy("finite+inf", values.ToArray());

        Assert.Equal(values.Count, e.DistinctPatterns);
        Assert.Equal(Math.Log(values.Count, 2), e.PlugInEntropyBits, 9);
        Assert.True(e.PlugInEntropyBits > 15.9);
    }

    [Fact]
    public void ManualHalfConversion_MatchesRoundToNearestEven()
    {
        // Every non-NaN half pattern round-trips through the manual conversions; a NaN stays a NaN.
        for (int i = 0; i < 65536; i++)
        {
            ushort h = (ushort)i;
            bool isNaN = ((h >> 10) & 0x1F) == 31 && (h & 0x3FF) != 0;
            ushort back = HalfBits.FromSingleManual(HalfBits.ToSingleManual(h));
            if (isNaN) Assert.True(((back >> 10) & 0x1F) == 31 && (back & 0x3FF) != 0);
            else Assert.Equal(h, back);
        }

        // Ties go to even, overflow to infinity, underflow below half the smallest subnormal to zero.
        Assert.Equal((ushort)0x3C00, HalfBits.FromSingleManual(1.0f + 1.0f / 2048f));          // tie, even below
        Assert.Equal((ushort)0x3C02, HalfBits.FromSingleManual(1.0f + 3.0f / 2048f));          // tie, even above
        Assert.Equal((ushort)0x7C00, HalfBits.FromSingleManual(65520f));
        Assert.Equal((ushort)0x7BFF, HalfBits.FromSingleManual(65519f));
        Assert.Equal((ushort)0x0000, HalfBits.FromSingleManual((float)Math.Pow(2, -25)));
        Assert.Equal((ushort)0x0001, HalfBits.FromSingleManual((float)Math.Pow(2, -25) * 1.0001f));
        Assert.Equal((ushort)0x8000, HalfBits.FromSingleManual(-0.0f));

#if NET6_0_OR_GREATER
        var rng = new Random(17);
        for (int i = 0; i < 200_000; i++)
        {
            float f = BitConverter.Int32BitsToSingle(rng.Next(int.MinValue, int.MaxValue));
            ushort expected = BitConverter.HalfToUInt16Bits((Half)f);
            Assert.Equal(expected, HalfBits.FromSingleManual(f));
        }

        for (int i = 0; i < 65536; i++)
        {
            float viaHalf = (float)BitConverter.UInt16BitsToHalf((ushort)i);
            Assert.Equal(BitConverter.SingleToInt32Bits(viaHalf), BitConverter.SingleToInt32Bits(HalfBits.ToSingleManual((ushort)i)));
        }
#endif
    }

    [Fact]
    public void StoredInformation_PerfectPredictor_IsNTimesLog2V()
    {
        const int V = 8, N = 50;
        var (logits, targets) = Logits(N, V, (r, c, t) => c == t ? 200f : 0f);

        var nll = LossAttributionAnalyzer.ComputeTokenNll(logits, V, targets);
        var s = LossAttributionAnalyzer.SummarizeTokenNll(nll, V);

        Assert.Equal(N, s.ScoredTokens);
        Assert.Equal(N * 3.0, s.StoredInformationBits, 9);
        Assert.Equal(3.0, s.UniformBitsPerToken, 12);
        Assert.Equal(0.0, s.MeanNllNats, 9);
    }

    [Fact]
    public void StoredInformation_UniformPredictor_IsZero()
    {
        const int V = 5, N = 40;
        var (logits, targets) = Logits(N, V, (r, c, t) => 1.25f);

        var s = LossAttributionAnalyzer.SummarizeTokenNll(LossAttributionAnalyzer.ComputeTokenNll(logits, V, targets), V);

        Assert.Equal(0.0, s.StoredInformationBits, 9);
        Assert.Equal(Math.Log(V), s.MeanNllNats, 12);
    }

    [Fact]
    public void StoredInformation_WorseThanUniform_IsNegativeAndUnclipped()
    {
        const int V = 4, N = 30;
        var (logits, targets) = Logits(N, V, (r, c, t) => c == t ? -5f : 0f);

        var nll = LossAttributionAnalyzer.ComputeTokenNll(logits, V, targets);
        var s = LossAttributionAnalyzer.SummarizeTokenNll(nll, V);

        double expectedNll = Math.Log(3.0 + Math.Exp(-5.0)) + 5.0;
        Assert.Equal(expectedNll, s.MeanNllNats, 9);
        Assert.Equal(N * (2.0 - expectedNll / Math.Log(2.0)), s.StoredInformationBits, 6);
        Assert.True(s.StoredInformationBits < 0);
    }

    [Fact]
    public void FitInverseTemperature_RecoversTheScaleAndNeverExceedsLnV()
    {
        const int V = 6, N = 120;
        var rng = new Random(3);
        var (sharp, targets) = Logits(N, V, (r, c, t) => (c == t ? 2f : 0f) + (float)(rng.NextDouble() - 0.5));
        var damped = sharp.Select(z => z * 0.25f).ToArray();

        double beta = LossAttributionAnalyzer.FitInverseTemperature(damped, V, targets, out double refit);
        double atOne = LossAttributionAnalyzer.ComputeTokenNll(damped, V, targets).Average();
        LossAttributionAnalyzer.FitInverseTemperature(sharp, V, targets, out double refitSharp);

        Assert.True(beta > 1.0, $"beta {beta}");
        Assert.True(refit <= atOne + Tol);
        Assert.True(refit <= Math.Log(V) + Tol);
        Assert.Equal(refitSharp, refit, 6); // a rescaled model refits to the same NLL
    }

    [Fact]
    public void BitPlaneProbe_RestoresTheExactWeights()
    {
        const int V = 3, N = 16, D = 4;
        var rng = new Random(9);
        // Weights that are not FP16-representable, so restoring the FP16-rounded copy would be detected.
        var store = Enumerable.Range(0, D * V).Select(_ => (float)(rng.NextDouble() - 0.5) * 0.731f).ToArray();
        var original = (float[])store.Clone();
        var x = Enumerable.Range(0, N * D).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var targets = Enumerable.Range(0, N).Select(i => i % V).ToArray();
        int evaluations = 0;
        float[] Evaluate()
        {
            evaluations++;
            var z = new float[N * V];
            for (int r = 0; r < N; r++)
                for (int c = 0; c < V; c++)
                    for (int d = 0; d < D; d++) z[r * V + c] += x[r * D + d] * store[d * V + c];
            return z;
        }

        var result = LossAttributionAnalyzer.MeasureBitPlaneSensitivity(
            0, "linear", store, w => Array.Copy(w, store, w.Length), Evaluate, targets, V, seed: 5);

        Assert.Equal(17, evaluations);
        Assert.Equal(16, result.Bits.Count);
        for (int i = 0; i < store.Length; i++)
            Assert.Equal(BitConverter.ToInt32(BitConverter.GetBytes(original[i]), 0), BitConverter.ToInt32(BitConverter.GetBytes(store[i]), 0));
        Assert.Equal("sign", result.Bits[15].Field);
        Assert.Equal("exponent", result.Bits[14].Field);
        Assert.Equal("mantissa", result.Bits[0].Field);
        foreach (var b in result.Bits)
        {
            // Randomizing a high exponent bit turns weights into Inf/NaN; the refit must still be the finite beta = 0
            // fallback (NLL = ln V), never NaN.
            Assert.False(double.IsNaN(b.RefitNllNats) || double.IsInfinity(b.RefitNllNats), $"bit {b.BitIndex} refit is not finite");
            Assert.InRange(b.RefitNllNats, 0.0, Math.Log(V) + Tol);
            Assert.False(double.IsNaN(b.BoundedDeltaNllNats), $"bit {b.BitIndex} bounded delta is NaN");
        }
    }

    [Fact]
    public void FitInverseTemperature_NonFiniteLogits_FallsBackToTheUniformPredictor()
    {
        const int V = 4;
        var (logits, targets) = Logits(8, V, (r, c, t) => c == t ? 3f : 0f);
        logits[5] = float.NaN;
        logits[9] = float.PositiveInfinity;

        double beta = LossAttributionAnalyzer.FitInverseTemperature(logits, V, targets, out double refit);

        Assert.Equal(0.0, beta);
        Assert.Equal(Math.Log(V), refit, 12);
    }

    [Fact]
    public void HalfFromDouble_RoundsOnceAndMatchesTheSingleConversionOnSingles()
    {
        // 1 + 2^-11 is the tie between 1 and the next FP16 value; 2^-40 above it must round up. Through single
        // precision the 2^-40 is lost first, the tie goes to even, and the result is 1.0: the double rounding.
        double above = 1.0 + Math.Pow(2, -11) + Math.Pow(2, -40);
        Assert.Equal((ushort)0x3C01, HalfBits.FromDouble(above));
        Assert.Equal((ushort)0x3C00, HalfBits.FromSingle((float)above));
        Assert.Equal((ushort)0x3C00, HalfBits.FromDouble(1.0 + Math.Pow(2, -11)));
        // Subnormal tie 2^-25 goes to even (zero); just above it rounds to the smallest subnormal.
        Assert.Equal((ushort)0x0000, HalfBits.FromDouble(Math.Pow(2, -25)));
        Assert.Equal((ushort)0x0001, HalfBits.FromDouble(Math.Pow(2, -25) + Math.Pow(2, -60)));
        Assert.Equal((ushort)0x7C00, HalfBits.FromDouble(65520.0));
        Assert.Equal((ushort)0x7BFF, HalfBits.FromDouble(65519.99));
        Assert.Equal((ushort)0xFC00, HalfBits.FromDouble(double.NegativeInfinity));

        var rng = new Random(17);
        for (int i = 0; i < 200000; i++)
        {
            var bytes = new byte[4];
            rng.NextBytes(bytes);
            float f = BitConverter.ToSingle(bytes, 0);
            if (float.IsNaN(f)) continue;
            Assert.Equal(HalfBits.FromSingle(f), HalfBits.FromDouble(f));
        }
    }

    [Fact]
    public void NetworkProbes_RestoreEveryParameterBitForBit_AndFillEverySection()
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(4),
            new DenseLayer<float>(6, activationFunction: new TanhActivation<float>()),
            new DenseLayer<float>(3, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 4, outputSize: 3, layers: layers);
        using var net = new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        var rng = new Random(21);
        var x = new Tensor<float>(new[] { 20, 4 });
        var y = new Tensor<float>(new[] { 20 });
        for (int i = 0; i < 20; i++)
        {
            for (int d = 0; d < 4; d++) x[i * 4 + d] = (float)(rng.NextDouble() * 2 - 1);
            y[i] = i % 3;
        }

        _ = net.Predict(x);
        var before = net.GetParameters().ToArray();

        var report = net.ComputeLossAttribution(x, y, new LossAttributionRequest
        {
            TokenMetrics = true,
            WeightBitEntropy = true,
            BitPlaneSensitivity = true,
            MaxLayers = 8,
            MaxEvalSamples = 16,
        });

        var after = net.GetParameters().ToArray();
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
            Assert.Equal(BitConverter.ToInt32(BitConverter.GetBytes(before[i]), 0), BitConverter.ToInt32(BitConverter.GetBytes(after[i]), 0));

        Assert.Equal(16, report.EvaluatedSamples);
        var tokens = Assert.IsType<TokenNllSummary>(report.TokenNll);
        Assert.Equal(16, tokens.ScoredTokens);
        Assert.Equal(3, tokens.VocabularySize);
        var entropies = Assert.IsAssignableFrom<IReadOnlyList<WeightBitEntropy>>(report.WeightBitEntropies);
        Assert.Equal(before.Length, entropies.Sum(e => e.ParameterCount));
        var ablations = report.LayerContributions;
        Assert.Equal(2, ablations.Count);
        var planes = Assert.IsAssignableFrom<IReadOnlyList<LayerBitPlaneSensitivity>>(report.BitPlaneSensitivities);
        Assert.Equal(2, planes.Count);
        Assert.All(planes, p => Assert.Equal(16, p.Bits.Count));
        Assert.NotEmpty(report.TokenFrequencyBuckets);
        Assert.Empty(report.ContextPositionBuckets); // [batch, classes] output has no position axis
        Assert.Contains("Loss Attribution", report.FormatSummary());
    }

    [Fact]
    public void NetworkWithNonCategoricalLoss_LeavesTokenSectionsNull()
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(2),
            new DenseLayer<float>(2, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 2, outputSize: 2, layers: layers);
        using var net = new FeedForwardNeuralNetwork<float>(arch, lossFunction: new MeanSquaredErrorLoss<float>());
        var x = new Tensor<float>(new[] { 4, 2 });
        var y = new Tensor<float>(new[] { 4, 2 });

        var report = net.ComputeLossAttribution(x, y, new LossAttributionRequest { TokenMetrics = true, WeightBitEntropy = true });

        Assert.Null(report.TokenNll);
        Assert.Empty(report.LayerContributions);
        Assert.Null(report.EvaluatedSamples);
        Assert.NotNull(report.WeightBitEntropies);
    }

    [Fact]
    public void StratifyByBounds_AssignsBucketsAndLossShares()
    {
        var nll = new[] { 1.0, 2.0, 3.0, 4.0, double.NaN };
        var keys = new[] { 0, 5, 10, 500, 0 };

        var buckets = LossAttributionAnalyzer.StratifyByBounds(nll, keys, new[] { 0, 9, 99 }, new[] { "a", "b", "c" });

        Assert.Equal(3, buckets.Count);
        Assert.Equal(1, buckets[0].TokenCount);
        Assert.Equal(1.0, buckets[0].MeanNll, 12);
        Assert.Equal(1, buckets[1].TokenCount);
        Assert.Equal(2, buckets[2].TokenCount); // 10 and the overflow key 500
        Assert.Equal(3.5, buckets[2].MeanNll, 12);
        Assert.Equal(1.0, buckets.Sum(b => b.LossShare), 12);
        Assert.Equal(0.7, buckets[2].LossShare, 12);

        LossAttributionAnalyzer.StratifyByBounds(nll, keys, new[] { 0, 9, 99 }, new[] { "a", "b", "c" }, out long excluded);
        Assert.Equal(1, excluded);
    }

    [Fact]
    public void FrequencyRanks_FromReferenceCounts()
    {
        var reference = new Dictionary<int, long> { [3] = 10, [7] = 5 };

        var ranks = LossAttributionAnalyzer.FrequencyRanks(new[] { 7, 3, 9, 7 }, reference);

        Assert.Equal(new[] { 1, 0, 2, 1 }, ranks); // 9 is absent from the reference: ranked last
    }

    [Fact]
    public void FrequencyRanks_AndBuckets()
    {
        var ranks = LossAttributionAnalyzer.FrequencyRanks(new[] { 7, 3, 7, 3, 7, 1 });
        Assert.Equal(new[] { 0, 1, 0, 1, 0, 2 }, ranks);

        var (bounds, labels) = LossAttributionAnalyzer.BuildBuckets(50, new[] { 0, 9, 99, 999 }, "rank");
        Assert.Equal(new[] { 0, 9, 99 }, bounds);
        Assert.Equal(new[] { "rank 0-0", "rank 1-9", "rank 10-99" }, labels);

        var (open, openLabels) = LossAttributionAnalyzer.BuildBuckets(5000, new[] { 15, 63 }, "position");
        Assert.Equal(new[] { 15, 63, int.MaxValue }, open);
        Assert.Equal("position 64+", openLabels[2]);
    }

    private static (float[] Logits, int[] Targets) Logits(int n, int v, Func<int, int, int, float> value)
    {
        var logits = new float[n * v];
        var targets = new int[n];
        for (int r = 0; r < n; r++)
        {
            targets[r] = r % v;
            for (int c = 0; c < v; c++) logits[r * v + c] = value(r, c, targets[r]);
        }

        return (logits, targets);
    }
}
