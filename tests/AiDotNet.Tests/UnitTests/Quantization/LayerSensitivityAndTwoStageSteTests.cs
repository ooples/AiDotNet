using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Quantization;

public class LayerSensitivityAndTwoStageSteTests
{
    [Fact]
    public void QuantizationConfiguration_NewProperties_ValidateRanges()
    {
        var config = new QuantizationConfiguration();
        Assert.False(config.EnableLayerSensitivityProfiling);
        Assert.Equal(2, config.SensitivityMinBitWidth);
        Assert.Equal(8, config.SensitivityMaxBitWidth);
        Assert.False(config.EnableTwoStageScaleInvariantSte);
        Assert.Equal(10, config.SteRequantizeInterval);
        Assert.Equal(0.1, config.SteTrustRegionRadius, precision: 12);

        Assert.Throws<ArgumentOutOfRangeException>(() => config.SensitivityMinBitWidth = 1);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SensitivityMinBitWidth = 17);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SensitivityMaxBitWidth = 1);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SensitivityMaxBitWidth = 33);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SteRequantizeInterval = 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SteTrustRegionRadius = 0.0);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SteTrustRegionRadius = -0.5);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SteTrustRegionRadius = double.NaN);
    }

    [Fact]
    public void LayerSensitivityProfiler_AllocateBitWidths_PreservesBudgetAndProtectsSensitiveBookendLayers()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            SensitivityMinBitWidth = 2,
            SensitivityMaxBitWidth = 8
        };
        var profiler = new LayerSensitivityProfiler<double>(config);

        var scores = new List<LayerSensitivityScore>
        {
            new() { LayerName = "embed_first", LayerIndex = 0, ParameterOffset = 0, ParameterCount = 100, Sensitivity = 10.0, IsBookend = true },
            new() { LayerName = "mid_1", LayerIndex = 1, ParameterOffset = 100, ParameterCount = 100, Sensitivity = 0.05, IsBookend = false },
            new() { LayerName = "mid_2", LayerIndex = 2, ParameterOffset = 200, ParameterCount = 100, Sensitivity = 0.04, IsBookend = false },
            new() { LayerName = "mid_3", LayerIndex = 3, ParameterOffset = 300, ParameterCount = 100, Sensitivity = 0.06, IsBookend = false },
            new() { LayerName = "head_last", LayerIndex = 4, ParameterOffset = 400, ParameterCount = 100, Sensitivity = 12.0, IsBookend = true }
        };

        var allocation = profiler.AllocateBitWidths(scores, targetBitWidth: 4, minBitWidth: 2, maxBitWidth: 8);

        long totalParams = scores.Sum(s => s.ParameterCount);
        long totalBits = scores.Sum(s => (long)allocation[s.LayerName] * s.ParameterCount);
        Assert.True(totalBits <= 4L * totalParams, $"Budget exceeded: {totalBits} > {4L * totalParams}");

        // Sensitive bookend layers must receive strictly higher bit widths than tolerant middle layers.
        Assert.True(allocation["embed_first"] > allocation["mid_2"]);
        Assert.True(allocation["head_last"] > allocation["mid_2"]);

        // All bit widths must remain within [2, 8].
        foreach (var kvp in allocation)
        {
            Assert.InRange(kvp.Value, 2, 8);
        }

        // Non-uniform allocation must strictly reduce weighted distortion proxy vs uniform 4-bit.
        double uniformDistortion = scores.Sum(s => s.Sensitivity * Math.Pow(4.0, -4));
        double allocatedDistortion = scores.Sum(s => s.Sensitivity * Math.Pow(4.0, -allocation[s.LayerName]));
        Assert.True(allocatedDistortion < uniformDistortion,
            $"Expected allocated distortion ({allocatedDistortion}) < uniform ({uniformDistortion})");
    }

    [Fact]
    public void LayerSensitivityProfiler_AllocateBitWidths_UnequalLayerSizes_StrictlyRespectsBudget()
    {
        var config = new QuantizationConfiguration { TargetBitWidth = 4 };
        var profiler = new LayerSensitivityProfiler<double>(config);

        var scores = new List<LayerSensitivityScore>
        {
            new() { LayerName = "small_sensitive", LayerIndex = 0, ParameterOffset = 0, ParameterCount = 32, Sensitivity = 50.0, IsBookend = true },
            new() { LayerName = "large_tolerant", LayerIndex = 1, ParameterOffset = 32, ParameterCount = 256, Sensitivity = 0.01, IsBookend = false },
            new() { LayerName = "medium_sensitive", LayerIndex = 2, ParameterOffset = 288, ParameterCount = 128, Sensitivity = 8.0, IsBookend = true }
        };

        var allocation = profiler.AllocateBitWidths(scores, targetBitWidth: 4, minBitWidth: 2, maxBitWidth: 8);

        long totalParams = scores.Sum(s => s.ParameterCount);
        long totalBits = scores.Sum(s => (long)allocation[s.LayerName] * s.ParameterCount);
        Assert.True(totalBits <= 4L * totalParams, $"Budget exceeded: {totalBits} > {4L * totalParams}");
        Assert.True(allocation["small_sensitive"] > allocation["large_tolerant"]);

        profiler.ApplyAllocation(config, allocation);
        Assert.Equal(3, config.CustomLayerParams.Count);
        Assert.Equal(allocation["small_sensitive"], config.CustomLayerParams["small_sensitive"].BitWidth);
    }

    [Fact]
    public void EfficientQATOptimizer_Stage1_ExactIdentityAtStep0_AndScaleInvariantUpdate()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            GroupSize = 8,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            EnableTwoStageScaleInvariantSte = true,
            QATWarmupEpochs = 0
        };

        var optA = new EfficientQATOptimizer<double>(config);
        var optB = new EfficientQATOptimizer<double>(config);

        var wA = new Vector<double>(new[] { -1.4, -0.7, -0.2, 0.0, 0.3, 0.8, 1.1, 1.4 });
        var gA = new Vector<double>(new[] { 0.1, -0.2, 0.05, 0.0, -0.1, 0.15, -0.25, 0.3 });

        // Scale weights by 100x and gradients by 1/100x to verify scale invariance of log-multiplier updates.
        const double factor = 100.0;
        var wB = new Vector<double>(wA.ToArray().Select(v => v * factor).ToArray());
        var gB = new Vector<double>(gA.ToArray().Select(v => v / factor).ToArray());

        optA.SetQatStage(1);
        optB.SetQatStage(1);

        var qA0 = optA.ApplyBlockWiseQuantization(wA, "layer0");
        var qB0 = optB.ApplyBlockWiseQuantization(wB, "layer0");

        var stateA = optA.GetBlockState("layer0");
        var stateB = optB.GetBlockState("layer0");
        Assert.NotNull(stateA);
        Assert.NotNull(stateB);

        // Exact identity at step 0: LogScaleMultipliers == 0 and BlockScales == InitialBlockScales.
        Assert.Equal(0.0, stateA.LogScaleMultipliers[0], precision: 12);
        Assert.Equal(stateA.InitialBlockScales[0], stateA.BlockScales[0], precision: 12);

        var codesBefore = (int[])stateA.FrozenCodes.Clone();

        // Stage 1 weight gradient must be zero (codes stay frozen).
        var stage1Grad = optA.ComputeQuantizationAwareGradient(gA, wA, "layer0");
        for (int i = 0; i < stage1Grad.Length; i++)
        {
            Assert.Equal(0.0, stage1Grad[i], precision: 12);
        }

        // Apply multiplicative log-scale update on both A and B.
        optA.UpdateLogScaleMultipliers(gA, "layer0", learningRate: 0.2);
        optB.UpdateLogScaleMultipliers(gB, "layer0", learningRate: 0.2);

        Assert.NotEqual(0.0, stateA.LogScaleMultipliers[0]);
        Assert.Equal(stateA.LogScaleMultipliers[0], stateB.LogScaleMultipliers[0], precision: 9);

        // Forward pass in Stage 1 must keep discrete codes frozen while reflecting the updated scale.
        var qA1 = optA.ApplyBlockWiseQuantization(wA, "layer0");
        Assert.Equal(codesBefore, stateA.FrozenCodes);
        Assert.Equal(stateA.InitialBlockScales[0] * Math.Exp(stateA.LogScaleMultipliers[0]), stateA.BlockScales[0], precision: 10);

        // Output scales proportionally to exp(logMult).
        double expectedRatio = Math.Exp(stateA.LogScaleMultipliers[0]);
        for (int i = 0; i < qA0.Length; i++)
        {
            if (Math.Abs(qA0[i]) > 1e-9)
            {
                Assert.Equal(qA0[i] * expectedRatio, qA1[i], precision: 9);
            }
        }
    }

    [Fact]
    public void EfficientQATOptimizer_Stage2_ZeroStateTrustRegionSte_ConvergesAndRequantizesPeriodically()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            GroupSize = 8,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            EnableTwoStageScaleInvariantSte = true,
            SteRequantizeInterval = 5,
            SteTrustRegionRadius = 0.25,
            QATWarmupEpochs = 0
        };

        var opt = new EfficientQATOptimizer<double>(config);
        var latent = new Vector<double>(new[] { -1.2, -0.8, -0.3, 0.1, 0.4, 0.7, 1.0, 1.3 });
        var target = new Vector<double>(new[] { -0.9, -0.4, 0.2, 0.5, 0.8, 0.2, -0.5, 0.9 });

        // Stage 1 init
        opt.SetQatStage(1);
        var initialQuant = opt.ApplyBlockWiseQuantization(latent, "fc1");
        double initialMse = MeanSquaredError(initialQuant, target);

        // Transition to Stage 2: zero-state trust-region STE with periodic re-quantization every 5 steps.
        opt.SetQatStage(2);
        Vector<double> latestQuant = initialQuant;

        for (int step = 0; step < 25; step++)
        {
            latestQuant = opt.ApplyBlockWiseQuantization(latent, "fc1");
            var grad = new double[latent.Length];
            for (int i = 0; i < latent.Length; i++)
            {
                grad[i] = 2.0 * (latestQuant[i] - target[i]);
            }

            var prevLatent = latent;
            var state = opt.GetBlockState("fc1");
            Assert.NotNull(state);
            double maxAllowedStep = Math.Max(config.SteTrustRegionRadius * state.BlockScales[0], config.MinScaleFactor);

            latent = opt.ApplyTrustRegionSteStep(latent, new Vector<double>(grad), "fc1", learningRate: 0.5);

            // Verify trust-region bound on every element.
            for (int i = 0; i < latent.Length; i++)
            {
                Assert.True(Math.Abs(latent[i] - prevLatent[i]) <= maxAllowedStep + 1e-12,
                    $"Trust region violated at step {step}, idx {i}");
            }
        }

        var finalState = opt.GetBlockState("fc1");
        Assert.NotNull(finalState);
        Assert.Equal(25, finalState.StepCount);
        Assert.Equal(5, finalState.RequantizeCount);

        double finalMse = MeanSquaredError(latestQuant, target);
        Assert.True(finalMse < initialMse, $"Expected Stage 2 STE to reduce MSE: initial={initialMse}, final={finalMse}");
    }

    [Fact]
    public void QATTrainingHook_TwoStageScaleInvariantSte_Stage1IdentityAndStage2Convergence()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            EnableTwoStageScaleInvariantSte = true,
            SteRequantizeInterval = 3,
            SteTrustRegionRadius = 0.3,
            QATWarmupEpochs = 0
        };

        var hook = new QATTrainingHook<double>(config);
        Assert.Equal(1, hook.CurrentStage);

        var latent = new Vector<double>(new[] { -1.0, -0.5, 0.0, 0.5, 1.0, 1.5 });
        var target = new Vector<double>(new[] { -0.5, 0.0, 0.5, 1.0, 0.5, 1.0 });

        var q0 = hook.ApplyFakeQuantization(latent, "w1");
        var s0 = hook.GetLayerState("w1");
        Assert.NotNull(s0);
        Assert.Equal(0.0, s0.LogScaleMultiplier, precision: 12);
        Assert.Equal(s0.InitialScale, s0.Scale, precision: 12);

        double initMse = MeanSquaredError(q0, target);

        hook.SetStage(2);
        Assert.Equal(2, hook.CurrentStage);

        Vector<double> latestQ = q0;
        for (int step = 0; step < 12; step++)
        {
            latestQ = hook.ApplyFakeQuantization(latent, "w1");
            var grad = new double[latent.Length];
            for (int i = 0; i < latent.Length; i++)
            {
                grad[i] = 2.0 * (latestQ[i] - target[i]);
            }
            latent = hook.ApplyTrustRegionSteStep(latent, new Vector<double>(grad), "w1", learningRate: 0.4);
        }

        var sFinal = hook.GetLayerState("w1");
        Assert.NotNull(sFinal);
        Assert.Equal(12, sFinal.StepCount);
        Assert.Equal(4, sFinal.RequantizeCount);

        double finalMse = MeanSquaredError(latestQ, target);
        Assert.True(finalMse < initMse, $"Expected Stage 2 hook STE to reduce MSE: initial={initMse}, final={finalMse}");
    }

    private static double MeanSquaredError(Vector<double> a, Vector<double> b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return sum / Math.Max(1, a.Length);
    }
}
