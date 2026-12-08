using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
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
        Assert.Throws<ArgumentOutOfRangeException>(() => config.SensitivityMaxBitWidth = 17);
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
        long totalBits = scores.Sum(s => (long)allocation[s.LayerIndex] * s.ParameterCount);
        Assert.True(totalBits <= 4L * totalParams, $"Budget exceeded: {totalBits} > {4L * totalParams}");

        // Sensitive bookend layers must receive strictly higher bit widths than tolerant middle layers.
        Assert.True(allocation[0] > allocation[2]);
        Assert.True(allocation[4] > allocation[2]);

        // All bit widths must remain within [2, 8].
        foreach (var kvp in allocation)
        {
            Assert.InRange(kvp.Value, 2, 8);
        }

        // Non-uniform allocation must strictly reduce weighted distortion proxy vs uniform 4-bit.
        double uniformDistortion = scores.Sum(s => s.Sensitivity * Math.Pow(4.0, -4));
        double allocatedDistortion = scores.Sum(s => s.Sensitivity * Math.Pow(4.0, -allocation[s.LayerIndex]));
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
        long totalBits = scores.Sum(s => (long)allocation[s.LayerIndex] * s.ParameterCount);
        Assert.True(totalBits <= 4L * totalParams, $"Budget exceeded: {totalBits} > {4L * totalParams}");
        Assert.True(allocation[0] > allocation[1]);

        profiler.ApplyAllocation(config, allocation);
        Assert.Empty(config.CustomLayerParams);
        Assert.Equal(3, config.AllocatedLayerBitWidths.Count);
        Assert.Equal(allocation[0], config.AllocatedLayerBitWidths[0]);
        Assert.Equal(allocation[1], config.AllocatedLayerBitWidths[1]);
    }

    [Fact]
    public void LayerSensitivityProfiler_AllocateBitWidths_LayersSharingANameGetTheirOwnWidths()
    {
        var profiler = new LayerSensitivityProfiler<double>(new QuantizationConfiguration { TargetBitWidth = 4 });

        // Layers of one type share a name; only the index tells them apart.
        var scores = new List<LayerSensitivityScore>
        {
            new() { LayerName = "DenseLayer", LayerIndex = 0, ParameterOffset = 0, ParameterCount = 100, Sensitivity = 40.0, IsBookend = true },
            new() { LayerName = "DenseLayer", LayerIndex = 1, ParameterOffset = 100, ParameterCount = 100, Sensitivity = 0.01 },
            new() { LayerName = "DenseLayer", LayerIndex = 2, ParameterOffset = 200, ParameterCount = 100, Sensitivity = 0.01 }
        };

        var allocation = profiler.AllocateBitWidths(scores, targetBitWidth: 4, minBitWidth: 2, maxBitWidth: 8);

        Assert.Equal(3, allocation.Count);
        Assert.True(allocation[0] > allocation[1], $"Sensitive layer 0 got {allocation[0]} bits, tolerant layer 1 got {allocation[1]}.");
        Assert.True(scores.Sum(s => (long)allocation[s.LayerIndex] * s.ParameterCount) <= 4L * 300);
    }

    [Fact]
    public void LayerSensitivityProfiler_AllocateBitWidths_RejectsUnmeetableTargetAndDuplicateIndices()
    {
        var profiler = new LayerSensitivityProfiler<double>(new QuantizationConfiguration());
        var one = new List<LayerSensitivityScore>
        {
            new() { LayerName = "a", LayerIndex = 0, ParameterCount = 10, Sensitivity = 1.0 }
        };

        // A 2-bit average cannot be met when every layer needs at least 3 bits.
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            profiler.AllocateBitWidths(one, targetBitWidth: 2, minBitWidth: 3, maxBitWidth: 8));

        // A target above the maximum is met by giving every layer the maximum.
        var capped = profiler.AllocateBitWidths(one, targetBitWidth: 12, minBitWidth: 2, maxBitWidth: 8);
        Assert.Equal(8, capped[0]);

        var duplicate = new List<LayerSensitivityScore>
        {
            new() { LayerName = "a", LayerIndex = 3, ParameterCount = 10, Sensitivity = 1.0 },
            new() { LayerName = "b", LayerIndex = 3, ParameterOffset = 10, ParameterCount = 10, Sensitivity = 2.0 }
        };
        Assert.Throws<ArgumentException>(() =>
            profiler.AllocateBitWidths(duplicate, targetBitWidth: 4, minBitWidth: 2, maxBitWidth: 8));
    }

    [Fact]
    public void QuantizationConfiguration_GetBitWidthForLayer_NameOverrideThenSkipThenAllocationThenCategory()
    {
        var config = new QuantizationConfiguration { TargetBitWidth = 4 };
        var layer = new DenseLayer<double>(outputSize: 2);
        var first = new LayerInfo<double> { Index = 0, Name = "DenseLayer", Category = LayerCategory.Dense, Layer = layer };
        var second = new LayerInfo<double> { Index = 1, Name = "DenseLayer", Category = LayerCategory.Dense, Layer = layer };
        int categoryDefault = config.GetBitWidthForLayer(second);

        config.AllocatedLayerBitWidths[0] = 6;
        Assert.Equal(6, config.GetBitWidthForLayer(first));
        Assert.Equal(categoryDefault, config.GetBitWidthForLayer(second));

        config.SkipLayers.Add("DenseLayer");
        Assert.Equal(32, config.GetBitWidthForLayer(first));

        config.CustomLayerParams["DenseLayer"] = new LayerQuantizationParams { BitWidth = 3 };
        Assert.Equal(3, config.GetBitWidthForLayer(first));
        Assert.Equal(3, config.GetBitWidthForLayer(second));
    }

    [Fact]
    public void AsymmetricQuantization_ConstantWeights_RoundTripBecauseTheRangeHoldsZero()
    {
        var ones = new Vector<double>(new[] { 1.0, 1.0, 1.0, 1.0 });

        var hookConfig = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = false,
            UseQuantizationAwareTraining = true,
            EnableTwoStageScaleInvariantSte = true,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(hookConfig);
        var fromHook = hook.ApplyFakeQuantization(ones, "constant");
        for (int i = 0; i < ones.Length; i++)
        {
            Assert.Equal(1.0, fromHook[i], precision: 9);
        }

        var qatConfig = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            GroupSize = 4,
            UseSymmetricQuantization = false,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            QATWarmupEpochs = 0
        };
        var fromBlocks = new EfficientQATOptimizer<double>(qatConfig).ApplyBlockWiseQuantization(ones, "constant");
        for (int i = 0; i < ones.Length; i++)
        {
            Assert.Equal(1.0, fromBlocks[i], precision: 9);
        }
    }

    [Fact]
    public void TrustRegionSteStep_ZeroWeights_BoundIsRadiusTimesTheMinimumScale()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            GroupSize = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            EnableTwoStageScaleInvariantSte = true,
            SteTrustRegionRadius = 0.1,
            QATWarmupEpochs = 0
        };
        double bound = config.SteTrustRegionRadius * config.MinScaleFactor; // 1e-7, not the 1e-6 floor itself
        var zeros = new Vector<double>(new double[4]);
        var hugeGrad = new Vector<double>(new[] { 1e6, -1e6, 1e6, -1e6 });

        var hook = new QATTrainingHook<double>(config);
        hook.SetStage(2);
        var hookStep = hook.ApplyTrustRegionSteStep(zeros, hugeGrad, "zero", learningRate: 1.0);
        for (int i = 0; i < 4; i++)
        {
            Assert.InRange(Math.Abs(hookStep[i]), 0.0, bound * (1 + 1e-9));
        }

        var opt = new EfficientQATOptimizer<double>(config);
        opt.SetQatStage(1);
        opt.ApplyBlockWiseQuantization(zeros, "zero");
        opt.SetQatStage(2);
        var blockStep = opt.ApplyTrustRegionSteStep(zeros, hugeGrad, "zero", learningRate: 1.0);
        for (int i = 0; i < 4; i++)
        {
            Assert.InRange(Math.Abs(blockStep[i]), 0.0, bound * (1 + 1e-9));
        }
    }

    [Fact]
    public void QATTrainingHook_Stage2Ste_ClipsToTheScaleAndWidthItsForwardPassUsed()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            EnableTwoStageScaleInvariantSte = true,
            SteTrustRegionRadius = 0.2,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(config);
        // This layer runs at 8 bits, so its scale is about maxAbs / 127 rather than the global 4-bit maxAbs / 7.
        hook.SetLayerBitWidth("wide", 8);

        var weights = new Vector<double>(new[] { -1.0, -0.4, 0.3, 0.9 });
        hook.ApplyFakeQuantization(weights, "wide");
        hook.SetStage(2);
        var quantized = hook.ApplyFakeQuantization(weights, "wide");
        var state = hook.GetLayerState("wide");
        Assert.NotNull(state);
        Assert.Equal(8, state.BitWidth);
        Assert.True(state.Scale < 1.0 / 7.0 / 2.0, $"Expected an 8-bit scale, got {state.Scale}.");

        var hugeGrad = new Vector<double>(new[] { 1e6, -1e6, 1e6, -1e6 });
        var clipped = hook.StraightThroughEstimator(hugeGrad, quantized, weights);
        double expected = config.SteTrustRegionRadius * Math.Max(state.Scale, config.MinScaleFactor);
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(expected, Math.Abs(clipped[i]), precision: 12);
        }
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

        // No weight rounds to code 0, so every output position carries the scale and is checked below.
        var wA = new Vector<double>(new[] { -1.4, -0.7, -0.2, 0.25, 0.3, 0.8, 1.1, 1.4 });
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
            Assert.NotEqual(0.0, qA0[i]);
            Assert.Equal(qA0[i] * expectedRatio, qA1[i], precision: 9);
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
            double maxAllowedStep = config.SteTrustRegionRadius * Math.Max(state.BlockScales[0], config.MinScaleFactor);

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
