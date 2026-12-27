using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Evaluation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Deployment;

/// <summary>
/// Unit and <see cref="AiModelBuilder{T, TInput, TOutput}"/> end-to-end integration tests for:
/// <list type="bullet">
/// <item><see cref="MixedPrecisionKnapsackSolver"/> and <see cref="ReasoningTraceKlWeighter"/></item>
/// <item><see cref="KvCacheSensitivityProfiler"/></item>
/// <item><see cref="MoeRouterAlignmentSolver"/></item>
/// <item><see cref="DequantGemvRooflineBenchmark"/></item>
/// <item><see cref="DownstreamEvaluationRunner"/></item>
/// </list>
/// </summary>
public class QuantizationDiagnosticsAndMckpToolsTests
{
    [Fact]
    public void MixedPrecisionKnapsackSolver_CertifiesExactGlobalIntegerOptimum_UnderTightAndLooseBudgets()
    {
        var groups = new List<MixedPrecisionGroup>
        {
            new("L00_Attn", new[] { new MixedPrecisionOption("INT2", 25, 0.042), new MixedPrecisionOption("INT3", 37.5, 0.015), new MixedPrecisionOption("INT4", 50, 0.004), new MixedPrecisionOption("FP16", 200, 0.0) }),
            new("L03_GQA", new[] { new MixedPrecisionOption("INT2", 30, 0.055), new MixedPrecisionOption("INT3", 45, 0.019), new MixedPrecisionOption("INT4", 60, 0.005), new MixedPrecisionOption("FP16", 240, 0.0) }),
            new("Hot_Experts", new[] { new MixedPrecisionOption("VQ-0.5b", 250, 0.088), new MixedPrecisionOption("INT2", 1000, 0.022), new MixedPrecisionOption("INT3", 1500, 0.008), new MixedPrecisionOption("INT4", 2000, 0.002) }),
            new("Mid_Experts", new[] { new MixedPrecisionOption("VQ-0.5b", 750, 0.062), new MixedPrecisionOption("PQ-6b", 1125, 0.036), new MixedPrecisionOption("INT2", 3000, 0.012), new MixedPrecisionOption("INT3", 4500, 0.004) }),
            new("Cold_Experts", new[] { new MixedPrecisionOption("VQ-0.5b", 1000, 0.014), new MixedPrecisionOption("PQ-6b", 1500, 0.009), new MixedPrecisionOption("INT2", 4000, 0.003) }),
            new("Aux_Table", new[] { new MixedPrecisionOption("PQ-6b", 1920, 0.049), new MixedPrecisionOption("Ternary-2b", 3200, 0.021), new MixedPrecisionOption("INT4", 10240, 0.004) }),
            new("KV_Cache", new[] { new MixedPrecisionOption("INT2", 94, 0.019), new MixedPrecisionOption("INT4", 178, 0.003), new MixedPrecisionOption("FP16", 671, 0.0) }),
            new("LM_Head", new[] { new MixedPrecisionOption("INT3", 380, 0.028), new MixedPrecisionOption("INT4", 510, 0.008), new MixedPrecisionOption("FP16", 2040, 0.0) })
        };

        var solSmall = MixedPrecisionKnapsackSolver.SolveExact(groups, 5500.0);
        var solLarge = MixedPrecisionKnapsackSolver.SolveExact(groups, 13500.0);

        Assert.True(solSmall.CertifiedExactIntegerOptimum);
        Assert.True(solLarge.CertifiedExactIntegerOptimum);
        Assert.True(solSmall.TotalBytes <= 5500.0 + 1e-9);
        Assert.True(solLarge.TotalBytes <= 13500.0 + 1e-9);
        Assert.True(solSmall.TotalDeltaKl >= solSmall.LpRelaxationLowerBound - 1e-12);
        Assert.True(solLarge.TotalDeltaKl <= solSmall.TotalDeltaKl + 1e-12);

        // Verify brute-force exact optimality on a 4-group subset.
        var subGroups = groups.Take(4).ToList();
        double subBudget = 2400.0;
        var exactSol = MixedPrecisionKnapsackSolver.SolveExact(subGroups, subBudget);
        double bruteBestKl = double.PositiveInfinity;
        for (int a = 0; a < subGroups[0].Options.Count; a++)
        for (int b = 0; b < subGroups[1].Options.Count; b++)
        for (int c = 0; c < subGroups[2].Options.Count; c++)
        for (int d = 0; d < subGroups[3].Options.Count; d++)
        {
            double bytes = subGroups[0].Options[a].Bytes + subGroups[1].Options[b].Bytes
                         + subGroups[2].Options[c].Bytes + subGroups[3].Options[d].Bytes;
            if (bytes <= subBudget + 1e-9)
            {
                double kl = subGroups[0].Options[a].DeltaKl + subGroups[1].Options[b].DeltaKl
                          + subGroups[2].Options[c].DeltaKl + subGroups[3].Options[d].DeltaKl;
                if (kl < bruteBestKl) bruteBestKl = kl;
            }
        }
        Assert.Equal(bruteBestKl, exactSol.TotalDeltaKl, 10);
    }

    [Fact]
    public void ReasoningTraceKlWeighter_NormalizesMeanToOne_AndUpweightsReasoningAndAnswerZones()
    {
        string[] tokens = { "The", "total", "is", "3", "*", "14", "=", "42", ".", "Therefore", "####", "42" };
        double[] weights = ReasoningTraceKlWeighter.ComputeTokenWeights(tokens, reasoningWeight: 3.0, answerWeight: 5.0, fillerWeight: 1.0);

        Assert.Equal(tokens.Length, weights.Length);
        Assert.Equal(1.0, weights.Average(), 12);
        Assert.True(weights[11] > weights[3]); // answer > reasoning
        Assert.True(weights[3] > weights[0]);  // reasoning > filler

        double[] kls = Enumerable.Repeat(0.25, tokens.Length).ToArray();
        Assert.Equal(0.25, ReasoningTraceKlWeighter.ComputeWeightedKl(kls, weights), 12);
    }

    [Fact]
    public void KvCacheSensitivityProfiler_AssignsHigherPrecisionToKeysAndBookendsUnderFixedBudget()
    {
        // Uniform-layer 28L: with K 2.3x more sensitive than V at K=4/V=2 budget, optimal assigns K=4, V=2 on all layers.
        var flatLayers = Enumerable.Range(0, 28)
            .Select(li => new KvLayerSensitivity(li, 8, 128, 0.0, 0.002, 0.014, 0.0, 0.0008, 0.006, Array.Empty<KvHeadSensitivity>()))
            .ToList();
        double budget = flatLayers.Sum(l =>
            KvCacheSensitivityProfiler.ComputeKvTensorBytes(l.KvHeads, l.HeadDim, 4096, 4) +
            KvCacheSensitivityProfiler.ComputeKvTensorBytes(l.KvHeads, l.HeadDim, 4096, 2));

        var flatPlan = KvCacheSensitivityProfiler.SolveOptimalAllocation("DenseGQA-28L", flatLayers, 4096, budget);
        Assert.True(flatPlan.AssignedBytes <= budget + 1e-6);
        Assert.All(flatPlan.Assignments, a =>
        {
            Assert.Equal(4, a.KeyBits);
            Assert.Equal(2, a.ValBits);
        });

        // Activation-driven profiling with strong outlier channel on keys.
        var rng = new Random(101);
        var kData = new float[2 * 64 * 16];
        var vData = new float[2 * 64 * 16];
        for (int i = 0; i < kData.Length; i++)
        {
            kData[i] = (float)((i % 16 == 0 ? 12.0 : 1.0) * (rng.NextDouble() * 2.0 - 1.0));
            vData[i] = (float)(0.7 * (rng.NextDouble() * 2.0 - 1.0));
        }

        var profiled = KvCacheSensitivityProfiler.ProfileLayerFromActivations(0, kvHeads: 2, headDim: 64, kData, vData);
        Assert.Equal(2, profiled.Heads.Count);
        Assert.True(profiled.KeyDeltaKlInt2 > profiled.KeyDeltaKlInt4);
        Assert.True(profiled.ValDeltaKlInt2 > profiled.ValDeltaKlInt4);
        Assert.True(profiled.KeyDeltaKlInt4 > profiled.ValDeltaKlInt4);
    }

    [Fact]
    public void MoeRouterAlignmentSolver_MatchesClosedFormNormalEquations_AndImprovesRoutingFidelity()
    {
        int tCount = 128;
        int experts = 16;
        int topK = 4;
        double lambda = 1e-2;
        var rng = new Random(101);

        var rRef = new double[tCount, experts];
        var rQuant = new double[tCount, experts];
        var trueBias = new double[experts];
        for (int e = 0; e < experts; e++) trueBias[e] = (rng.NextDouble() - 0.5) * 0.8;

        for (int t = 0; t < tCount; t++)
        {
            for (int e = 0; e < experts; e++)
            {
                double u1 = Math.Max(1e-12, rng.NextDouble());
                double g = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * rng.NextDouble());
                rRef[t, e] = 1.5 * g;
            }
        }

        for (int t = 0; t < tCount; t++)
        {
            for (int e = 0; e < experts; e++)
            {
                double u1 = Math.Max(1e-12, rng.NextDouble());
                double noise = 0.08 * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * rng.NextDouble());
                int nextE = (e + 1) % experts;
                rQuant[t, e] = 0.72 * rRef[t, e] + 0.18 * rRef[t, nextE] + trueBias[e] + noise;
            }
        }

        var res = MoeRouterAlignmentSolver.FitAlignment(rQuant, rRef, topK, lambda);

        Assert.True(res.FrobErrorAfter < res.FrobErrorBefore);
        Assert.True(res.TopKJaccardAfter > res.TopKJaccardBefore);
        Assert.True(res.RouterKlAfter < res.RouterKlBefore);
        Assert.True(res.OptimalTemperature >= 0.25 && res.OptimalTemperature <= 4.0);

        // Verify exact KKT normal equations residual ||(R_c^T R_c + lambda I) A - (R_c^T Y_c + lambda I)||_max <= 1e-10.
        var muR = new double[experts];
        var muY = new double[experts];
        for (int t = 0; t < tCount; t++)
        {
            for (int e = 0; e < experts; e++)
            {
                muR[e] += rQuant[t, e] / tCount;
                muY[e] += rRef[t, e] / tCount;
            }
        }

        double maxResidual = 0.0;
        for (int i = 0; i < experts; i++)
        {
            for (int j = 0; j < experts; j++)
            {
                double lhs = 0.0;
                for (int k = 0; k < experts; k++)
                {
                    double gik = (i == k) ? lambda : 0.0;
                    for (int t = 0; t < tCount; t++)
                    {
                        gik += (rQuant[t, i] - muR[i]) * (rQuant[t, k] - muR[k]);
                    }
                    lhs += gik * res.MatrixA[k, j];
                }

                double rhs = (i == j) ? lambda : 0.0;
                for (int t = 0; t < tCount; t++)
                {
                    rhs += (rQuant[t, i] - muR[i]) * (rRef[t, j] - muY[j]);
                }

                double err = Math.Abs(lhs - rhs);
                if (err > maxResidual) maxResidual = err;
            }
        }
        Assert.True(maxResidual <= 1e-10, $"Normal equation KKT residual too large: {maxResidual:E3}");
    }

    [Fact]
    public void DequantGemvRooflineBenchmark_ReportsPositiveRawMeasuredBandwidthAndValidClassification()
    {
        var measured = DequantGemvRooflineBenchmark.MeasureCpuInt2Gemv(outDim: 256, inDim: 256, iterations: 7);
        Assert.True(measured.MeasuredMedianMicroseconds > 0.0);
        Assert.True(measured.AchievedGbPerSec > 0.0);
        Assert.True(measured.TotalBytesRead > 0);
        Assert.True(measured.ArithmeticIntensityFlopPerByte > 0.0);
        Assert.False(string.IsNullOrWhiteSpace(measured.BottleneckClassification));

        var spec = new QuantizedKernelSpec("INT4_Blk64", effectiveBitsPerWeight: 4.25, unpackOpsPerWeight: 3.0, scaleReadBytesPerRow: 64.0);
        var gpuProj = DequantGemvRooflineBenchmark.EvaluateRoofline(spec, outDim: 2048, inDim: 2048, measuredMedianMicroseconds: 3.5, peakTflopsFp32: 35.6, peakBandwidthGbPerSec: 936.0);
        Assert.Equal("MEMORY_BANDWIDTH_BOUND", gpuProj.BottleneckClassification);
        Assert.True(gpuProj.PercentOfPeakBandwidth >= 65.0);
    }

    [Fact]
    public void DownstreamEvaluationRunner_GradesMathMultipleChoiceAndNeedleSuitesCorrectly()
    {
        Assert.Equal("42", DownstreamEvaluationRunner.ExtractFinalNumericAnswer("Step 1: 3*14=42.\n#### 42"));
        Assert.Equal("1250.5", DownstreamEvaluationRunner.ExtractFinalNumericAnswer("Final result: #### 1,250.50"));
        Assert.True(DownstreamEvaluationRunner.ScoreExactNumericMatch("Therefore #### 42.0", "#### 42"));
        Assert.False(DownstreamEvaluationRunner.ScoreExactNumericMatch("Therefore #### 41", "#### 42"));

        // Length-normalized log-prob picks index 0 (-10/10 = -1.0) over index 1 (-6/2 = -3.0).
        int chosen = DownstreamEvaluationRunner.SelectChoiceByNormalizedLogProb(
            new[] { -10.0, -6.0, -9.0, -12.0 },
            new[] { 10, 2, 3, 4 });
        Assert.Equal(0, chosen);

        var needles = DownstreamEvaluationRunner.BuildNeedleRetrievalSuite(
            trialsPerCell: 2,
            seed: 101,
            contextLengths: new[] { 512, 1024 },
            depthFractions: new[] { 0.25, 0.75 });
        Assert.Equal(8, needles.Count);
        Assert.All(needles, n => Assert.Contains(n.ExpectedNeedle, n.Prompt, StringComparison.Ordinal));

        // JSONL round-trip parsing check.
        string tmpDir = Path.Combine(Path.GetTempPath(), $"aidn_eval_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            string mathFile = Path.Combine(tmpDir, "math.jsonl");
            File.WriteAllText(mathFile, "{\"question\":\"What is 6*7?\",\"answer\":\"6*7 = 42. #### 42\"}\n");
            var mathItems = DownstreamEvaluationRunner.LoadMathJsonl(mathFile);
            Assert.Single(mathItems);
            Assert.Equal("42", mathItems[0].GoldNumber);

            string mcFile = Path.Combine(tmpDir, "mc.jsonl");
            File.WriteAllText(mcFile, "{\"id\":\"q1\",\"question\":\"Water freezes at?\",\"answerKey\":\"B\",\"choices\":{\"label\":[\"A\",\"B\"],\"text\":[\"100 C\",\"0 C\"]}}\n");
            var mcItems = DownstreamEvaluationRunner.LoadMultipleChoiceJsonl(mcFile);
            Assert.Single(mcItems);
            Assert.Equal(1, mcItems[0].GoldChoiceIdx);
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public async Task AiModelBuilder_ConfigureQuantization_WiresExactKnapsackAllocationAndRooflineReportEndToEnd()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 8,
            outputSize: 2,
            layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(16),
                new DenseLayer<float>(8),
                new DenseLayer<float>(2)
            });
        var model = new FeedForwardNeuralNetwork<float>(arch);

        var x = new Tensor<float>(new[] { 6, 8 });
        var y = new Tensor<float>(new[] { 6, 2 });
        var rng = new Random(42);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < y.Length; i++) y[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var quantConfig = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 4,
            EnableLayerSensitivityProfiling = true,
            UseExactKnapsackBitAllocation = true,
            SensitivityMinBitWidth = 2,
            SensitivityMaxBitWidth = 8,
            EnableRooflineBenchmark = true,
            CalibrationMethod = CalibrationMethod.MinMax,
            NumCalibrationSamples = 4
        };
        var quantizer = new Int4Quantizer<float, Tensor<float>, Tensor<float>>(quantConfig);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureQuantization(quantizer)
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo.IsQuantized);
        Assert.NotNull(result.QuantizationRooflineReport);
        Assert.Equal(2, result.QuantizationRooflineReport.Count);
        Assert.True(result.QuantizationRooflineReport[0].AchievedGbPerSec > 0.0);

        var pred = result.Predict(x);
        Assert.Equal(new[] { 6, 2 }, pred.Shape.ToArray());
    }
}
