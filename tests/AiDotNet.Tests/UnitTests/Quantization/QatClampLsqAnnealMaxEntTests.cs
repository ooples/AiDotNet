using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// Unit and facade integration tests for clamp-aware LSQ+ STE with per-step shadow projection,
/// soft-to-hard QAT annealing (alpha: 0 -&gt; 1), and differentiable discrete code-entropy regularization.
/// </summary>
public class QatClampLsqAnnealMaxEntTests
{
    private readonly ITestOutputHelper _output;

    public QatClampLsqAnnealMaxEntTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void ClampAwareSte_MasksOutOfRangeGradients_AndPreservesInRangeFastPath()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.Standard,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(config);

        // Initialize scale from [-0.7, 0.7] -> qMin=-8, qMax=7, scale=0.1, representable box [-0.8, 0.7].
        var initWeights = new Vector<double>(new[] { -0.7, -0.3, 0.0, 0.3, 0.7 });
        var qInit = hook.ApplyFakeQuantization(initWeights, "fc1");
        var grad = new Vector<double>(new[] { 1.0, -2.0, 3.0, -4.0, 5.0 });

        // Fast path: all weights in-range returns the exact same vector instance.
        var inRangeGrad = hook.StraightThroughEstimator(grad, qInit, initWeights, "fc1", clampAware: true);
        Assert.Same(grad, inRangeGrad);

        // Drifted weights: index 0 (-1.5 < -0.8) and index 4 (1.2 > 0.7) are clamped.
        var driftedWeights = new Vector<double>(new[] { -1.5, -0.3, 0.0, 0.3, 1.2 });
        var qDrifted = hook.ApplyFakeQuantization(driftedWeights, "fc1");

        // The ordinary Standard STE adapts neither the range nor the shadow weights, so it passes every gradient
        // through: a masked weight past the range could never be moved back by an inward update.
        Assert.Same(grad, hook.StraightThroughEstimator(grad, qDrifted, driftedWeights));

        // At alpha = 1.0 (hard QAT), out-of-range gradients must be strictly 0.
        var hardGrad = hook.StraightThroughEstimator(grad, qDrifted, driftedWeights, "fc1", clampAware: true);
        Assert.Equal(0.0, hardGrad[0], precision: 12);
        Assert.Equal(-2.0, hardGrad[1], precision: 12);
        Assert.Equal(3.0, hardGrad[2], precision: 12);
        Assert.Equal(-4.0, hardGrad[3], precision: 12);
        Assert.Equal(0.0, hardGrad[4], precision: 12);

        // At alpha = 0.4 (soft-to-hard annealing), out-of-range gradients are attenuated by (1 - alpha) = 0.6.
        hook.SetAnnealingAlpha(0.4);
        var softGrad = hook.StraightThroughEstimator(grad, qDrifted, driftedWeights, "fc1", clampAware: true);
        Assert.Equal(1.0 * 0.6, softGrad[0], precision: 12);
        Assert.Equal(-2.0, softGrad[1], precision: 12);
        Assert.Equal(3.0, softGrad[2], precision: 12);
        Assert.Equal(-4.0, softGrad[3], precision: 12);
        Assert.Equal(5.0 * 0.6, softGrad[4], precision: 12);

        // At alpha = 0.0 (full precision), gradients pass unchanged.
        hook.SetAnnealingAlpha(0.0);
        Assert.Same(grad, hook.StraightThroughEstimator(grad, qDrifted, driftedWeights, "fc1", clampAware: true));
    }

    [Fact]
    public void LsqPlusScaleUpdate_MatchesAnalyticalScaleDerivative_AndReducesQuantizationMse()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.Standard,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(config);

        // Weights with one large outlier so initial absMax/qMax scale is overly coarse for the bulk.
        var weights = new Vector<double>(new[]
        {
            -0.22, -0.18, -0.15, -0.11, -0.07, -0.04, 0.03, 0.08,
             0.12,  0.16,  0.19,  0.23, -0.20,  0.14, -0.09, 2.10
        });

        var qBefore = hook.ApplyFakeQuantization(weights, "proj");
        var state = hook.GetLayerState("proj");
        Assert.NotNull(state);
        double scaleBefore = state.Scale;
        double mseBefore = MeanSquaredError(qBefore, weights);

        // Run LSQ+ scale updates minimizing 0.5 * ||Q(w) - w||^2.
        for (int step = 0; step < 80; step++)
        {
            var q = hook.ApplyFakeQuantization(weights, "proj");
            var grad = new double[weights.Length];
            for (int i = 0; i < weights.Length; i++)
            {
                grad[i] = q[i] - weights[i];
            }
            hook.UpdateScalesLsqPlus(new Vector<double>(grad), weights, "proj", learningRate: 0.05);
        }

        var qAfter = hook.ApplyFakeQuantization(weights, "proj");
        double mseAfter = MeanSquaredError(qAfter, weights);

        _output.WriteLine($"LSQ+ scale adaptation: scale {scaleBefore:F5} -> {state.Scale:F5}, MSE {mseBefore:F6} -> {mseAfter:F6}");
        Assert.NotEqual(scaleBefore, state.Scale);
        Assert.True(mseAfter < mseBefore, $"Expected LSQ+ scale optimization to reduce MSE: before={mseBefore:F6}, after={mseAfter:F6}");
    }

    [Fact]
    public void LsqPlusScaleUpdate_OneStep_MatchesTheNormalizedAnalyticalGradient()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.Standard,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(config);

        // absMax 0.7 at 4 bits: scale 0.1, codes [-8, 7].
        hook.ApplyFakeQuantization(new Vector<double>(new[] { -0.7, -0.26, 0.04, 0.33, 0.7 }), "l");
        Assert.Equal(0.1, hook.GetLayerState("l")!.Scale, 12);

        // u = w / s: -7, -2.6, 0.4, 3.3 and 10 (clamped at qMax). dQ/ds = round(u) - u inside the range and qMax - zp
        // (= 7) past it: 0, -0.4, -0.4, -0.3, 7.
        var weights = new Vector<double>(new[] { -0.7, -0.26, 0.04, 0.33, 1.0 });
        var grad = new Vector<double>(new[] { 1.0, 2.0, -1.0, 0.5, 0.1 });
        double gradS = 1.0 * 0.0 + 2.0 * -0.4 + -1.0 * -0.4 + 0.5 * -0.3 + 0.1 * 7.0;
        // Esser et al. normalization 1 / sqrt(N * qMax), with qMax the largest code magnitude (8) and N = 5.
        double expected = 0.1 - 0.01 * gradS / Math.Sqrt(5 * 8.0);

        hook.UpdateScalesLsqPlus(grad, weights, "l", learningRate: 0.01);

        Assert.Equal(expected, hook.GetLayerState("l")!.Scale, 12);
    }

    [Fact]
    public void ClampAwareLsqWithShadowProjection_EliminatesShadowDrift_AndImprovesConvergence()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.Standard,
            QATWarmupEpochs = 0
        };

        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        int n = 64;
        var initArr = new double[n];
        var targetArr = new double[n];
        for (int i = 0; i < n; i++)
        {
            initArr[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.6;
            // Some targets intentionally sit beyond initial scale range to stress shadow drift.
            targetArr[i] = (i % 8 == 0) ? (i % 16 == 0 ? 1.8 : -1.8) : (rng.NextDouble() * 2.0 - 1.0) * 0.5;
        }

        var target = new Vector<double>(targetArr);

        // Baseline (Before): naive unprojected STE with fixed scale.
        var hookNaive = new QATTrainingHook<double>(config);
        var wNaive = new Vector<double>((double[])initArr.Clone());
        hookNaive.ApplyFakeQuantization(wNaive, "w");
        var naiveState = hookNaive.GetLayerState("w");
        Assert.NotNull(naiveState);

        for (int step = 0; step < 60; step++)
        {
            var q = hookNaive.ApplyFakeQuantization(wNaive, "w");
            var next = new double[n];
            for (int i = 0; i < n; i++)
            {
                // Naive unconstrained STE passes gradient even outside [wMin, wMax] without projection.
                double g = 2.0 * (q[i] - target[i]);
                next[i] = wNaive[i] - 0.15 * g;
            }
            wNaive = new Vector<double>(next);
        }

        double naiveDrift = ComputeMaxShadowDrift(wNaive, naiveState);
        double naiveMse = MeanSquaredError(hookNaive.ApplyFakeQuantization(wNaive, "w"), target);

        // Candidate (After): clamp-aware LSQ+ STE + per-step shadow weight projection.
        var hookLsq = new QATTrainingHook<double>(config);
        var wLsq = new Vector<double>((double[])initArr.Clone());
        hookLsq.ApplyFakeQuantization(wLsq, "w");

        for (int step = 0; step < 60; step++)
        {
            var q = hookLsq.ApplyFakeQuantization(wLsq, "w");
            var grad = new double[n];
            for (int i = 0; i < n; i++)
            {
                grad[i] = 2.0 * (q[i] - target[i]);
            }
            wLsq = hookLsq.ApplyClampAwareLsqSteStep(
                wLsq,
                new Vector<double>(grad),
                "w",
                weightLearningRate: 0.15,
                scaleLearningRate: 0.05,
                entropyWeight: 0.0,
                projectShadowWeights: true);
        }

        var lsqState = hookLsq.GetLayerState("w");
        Assert.NotNull(lsqState);
        double lsqDrift = ComputeMaxShadowDrift(wLsq, lsqState);
        double lsqMse = MeanSquaredError(hookLsq.ApplyFakeQuantization(wLsq, "w"), target);

        _output.WriteLine(
            $"Shadow drift (Before naive vs After clamp-LSQ+proj): {naiveDrift:F5} -> {lsqDrift:F6}; " +
            $"Quantized MSE: {naiveMse:F5} -> {lsqMse:F5}");

        Assert.True(naiveDrift > 0.5, $"Expected naive STE to exhibit large shadow drift, got {naiveDrift:F5}");
        Assert.Equal(0.0, lsqDrift, precision: 12);
        Assert.True(lsqMse < naiveMse, $"Expected clamp-aware LSQ+ with projection to beat naive STE MSE: {lsqMse:F5} vs {naiveMse:F5}");
    }

    [Fact]
    public void SoftToHardAnnealing_IsMonotonicExactAtEndpoints_AndValidatesRange()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(config);
        Assert.Equal(1.0, hook.AnnealingAlpha, precision: 12);

        Assert.Throws<ArgumentOutOfRangeException>(() => hook.SetAnnealingAlpha(-0.01));
        Assert.Throws<ArgumentOutOfRangeException>(() => hook.SetAnnealingAlpha(1.01));
        Assert.Throws<ArgumentOutOfRangeException>(() => hook.SetAnnealingAlpha(double.NaN));

        // Cosine schedule monotonicity from 0 -> 1.
        double prev = -1.0;
        for (int step = 0; step <= 20; step++)
        {
            double alpha = hook.UpdateAnnealingProgress(step, 20, useCosineSchedule: true);
            Assert.InRange(alpha, 0.0, 1.0);
            Assert.True(alpha >= prev - 1e-12);
            prev = alpha;
        }
        Assert.Equal(1.0, prev, precision: 12);

        // Linear schedule midpoint check.
        Assert.Equal(0.5, hook.UpdateAnnealingProgress(5, 10, useCosineSchedule: false), precision: 12);

        var weights = new Vector<double>(new[] { -0.73, -0.21, 0.14, 0.47, 0.73 });

        // Initialize at alpha = 1.0 to record hard quantized values.
        hook.SetAnnealingAlpha(1.0);
        var hardQ = hook.ApplyFakeQuantization(weights, "anneal_layer");

        // At alpha = 0.0, output is exact full-precision identity.
        hook.SetAnnealingAlpha(0.0);
        var identityQ = hook.ApplyFakeQuantization(weights, "anneal_layer");
        for (int i = 0; i < weights.Length; i++)
        {
            Assert.Equal(weights[i], identityQ[i], precision: 12);
        }

        // At alpha = 0.35, output is exact linear interpolation (1 - 0.35) * w + 0.35 * hardQ.
        hook.SetAnnealingAlpha(0.35);
        var blendQ = hook.ApplyFakeQuantization(weights, "anneal_layer");
        for (int i = 0; i < weights.Length; i++)
        {
            double expected = 0.65 * weights[i] + 0.35 * hardQ[i];
            Assert.Equal(expected, blendQ[i], precision: 12);
        }
    }

    [Fact]
    public void DifferentiableCodeEntropyRegularizer_AnalyticalGradientMatchesFiniteDifferences()
    {
        double[] weights = { -0.55, -0.31, -0.12, -0.03, 0.04, 0.17, 0.39, 0.52 };
        double scale = 0.1;
        int zeroPoint = 0;
        double qMin = -8.0;
        double qMax = 7.0;
        double temperature = 0.5;

        var res = QatCodeEntropyRegularizer.ComputeLossAndGradient(weights, scale, zeroPoint, qMin, qMax, temperature);
        Assert.True(res.Loss >= 0.0);
        Assert.InRange(res.EntropyBits, 0.0, res.MaxEntropyBits + 1e-9);
        Assert.Equal(4.0, res.MaxEntropyBits, precision: 12);

        const double eps = 1e-6;
        double maxRelErr = 0.0;
        for (int i = 0; i < weights.Length; i++)
        {
            var wPlus = (double[])weights.Clone();
            var wMinus = (double[])weights.Clone();
            wPlus[i] += eps;
            wMinus[i] -= eps;

            double lPlus = QatCodeEntropyRegularizer.ComputeLossAndGradient(wPlus, scale, zeroPoint, qMin, qMax, temperature).Loss;
            double lMinus = QatCodeEntropyRegularizer.ComputeLossAndGradient(wMinus, scale, zeroPoint, qMin, qMax, temperature).Loss;
            double numGrad = (lPlus - lMinus) / (2.0 * eps);
            double anaGrad = res.Gradient[i];

            double denom = Math.Max(1e-6, Math.Max(Math.Abs(numGrad), Math.Abs(anaGrad)));
            double relErr = Math.Abs(numGrad - anaGrad) / denom;
            maxRelErr = Math.Max(maxRelErr, relErr);
        }

        _output.WriteLine($"Code-entropy gradient finite-difference max relative error: {maxRelErr:E3}");
        Assert.True(maxRelErr < 1e-5, $"Analytical gradient diverged from finite differences: maxRelErr={maxRelErr:E3}");
    }

    [Fact]
    public void DifferentiableCodeEntropyRegularization_RecoversCollapsedCodebook_AndIncreasesDiscreteEntropy()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATWarmupEpochs = 0
        };
        var hook = new QATTrainingHook<double>(config);

        // Construct a collapsed 4-bit weight vector: 62 weights clustered tightly near 0, 2 outliers at +/-0.7.
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        int n = 64;
        var collapsed = new double[n];
        for (int i = 0; i < n - 2; i++)
        {
            collapsed[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.04;
        }
        collapsed[n - 2] = -0.7;
        collapsed[n - 1] = 0.7;

        var weights = new Vector<double>(collapsed);
        hook.ApplyFakeQuantization(weights, "collapsed");
        double entropyBefore = hook.ComputeDiscreteCodeEntropyBits(weights, "collapsed");
        var zeroTaskGrad = new Vector<double>(new double[n]);

        for (int step = 0; step < 120; step++)
        {
            weights = hook.ApplyClampAwareLsqSteStep(
                weights,
                zeroTaskGrad,
                "collapsed",
                weightLearningRate: 0.4,
                scaleLearningRate: 0.0,
                entropyWeight: 1.0,
                entropyTemperature: 0.6,
                projectShadowWeights: true);
        }

        double entropyAfter = hook.ComputeDiscreteCodeEntropyBits(weights, "collapsed");
        var state = hook.GetLayerState("collapsed");
        Assert.NotNull(state);
        double drift = ComputeMaxShadowDrift(weights, state);

        _output.WriteLine($"4-bit discrete code entropy (Before vs After MaxEnt reg): {entropyBefore:F3} bits -> {entropyAfter:F3} bits (max 4.000 bits), shadow drift={drift:F6}");
        Assert.True(entropyBefore < 1.5, $"Expected collapsed initial entropy < 1.5 bits, got {entropyBefore:F3}");
        Assert.True(entropyAfter > entropyBefore + 1.0, $"Expected entropy regularization to recover codebook: {entropyBefore:F3} -> {entropyAfter:F3}");
        Assert.Equal(0.0, drift, precision: 12);
    }

    [Fact]
    public void EfficientQATOptimizer_BlockClampLsqAnnealAndEntropy_WorksPerBlock()
    {
        var config = new QuantizationConfiguration
        {
            TargetBitWidth = 4,
            GroupSize = 16,
            UseSymmetricQuantization = true,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            QATWarmupEpochs = 0
        };
        var opt = new EfficientQATOptimizer<double>(config, totalEpochs: 4);
        opt.OnEpochStart(4); // Reaches target 4-bit width

        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(99);
        int n = 32;
        var wArr = new double[n];
        var tArr = new double[n];
        for (int i = 0; i < n; i++)
        {
            wArr[i] = (rng.NextDouble() * 2.0 - 1.0) * (i < 16 ? 0.5 : 2.0);
            tArr[i] = (rng.NextDouble() * 2.0 - 1.0) * (i < 16 ? 0.6 : 2.2);
        }

        var weights = new Vector<double>(wArr);
        var target = new Vector<double>(tArr);

        opt.SetAnnealingAlpha(1.0);
        double initMse = MeanSquaredError(opt.ApplyBlockWiseQuantization(weights, "blk"), target);

        for (int step = 0; step < 30; step++)
        {
            opt.UpdateAnnealingProgress(step, 29, useCosineSchedule: true);
            var q = opt.ApplyBlockWiseQuantization(weights, "blk");
            var grad = new double[n];
            for (int i = 0; i < n; i++)
            {
                grad[i] = 2.0 * (q[i] - target[i]);
            }

            weights = opt.ApplyClampAwareLsqBlockStep(
                weights,
                new Vector<double>(grad),
                "blk",
                weightLearningRate: 0.1,
                scaleLearningRate: 0.02,
                entropyWeight: 0.02,
                entropyTemperature: 0.5,
                projectShadowWeights: true);
        }

        Assert.Equal(1.0, opt.AnnealingAlpha, precision: 12);
        double finalMse = MeanSquaredError(opt.ApplyBlockWiseQuantization(weights, "blk"), target);
        var (entLoss, entBits, maxEntBits, _) = opt.ComputeBlockCodeEntropyRegularization(weights, "blk");

        _output.WriteLine($"EfficientQAT block clamp-LSQ+anneal+maxent: MSE {initMse:F5} -> {finalMse:F5}, soft entropy={entBits:F3}/{maxEntBits:F3} bits (loss={entLoss:F4})");
        Assert.True(finalMse < initMse, $"Expected block QAT step to reduce MSE: {initMse:F5} -> {finalMse:F5}");
        Assert.True(entBits > 0.0 && entBits <= maxEntBits + 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task AiModelBuilder_WithInt4QatConfiguration_BuildsAndPredictsFinitely()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(123);
        const int samples = 48;
        const int features = 6;
        var x = new double[samples, features];
        var y = new double[samples, 1];
        double[] trueW = { 1.5, -1.2, 0.7, -0.4, 0.9, -0.8 };
        for (int i = 0; i < samples; i++)
        {
            double s = 0.1;
            for (int j = 0; j < features; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
                s += trueW[j] * x[i, j];
            }
            y[i, 0] = s;
        }

        var xTensor = Tensor<double>.FromMatrix(new Matrix<double>(x));
        var yTensor = Tensor<double>.FromMatrix(new Matrix<double>(y));

        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(outputSize: 12, activationFunction: new ReLUActivation<double>()) { RandomSeed = 11 },
            new DenseLayer<double>(outputSize: 1, activationFunction: new IdentityActivation<double>()) { RandomSeed = 13 }
        };
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: features,
            layers: layers)
        {
            RandomSeed = 7
        };
        var network = new FeedForwardNeuralNetwork<double>(arch);

        var qatConfig = QuantizationConfiguration.ForQAT(targetBitWidth: 4, method: QATMethod.Standard);
        qatConfig.Mode = QuantizationMode.Int4;
        qatConfig.QATWarmupEpochs = 0;

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(xTensor, yTensor))
            .ConfigureModel(network)
            .ConfigureQuantization(new Int4Quantizer<double, Tensor<double>, Tensor<double>>(qatConfig))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.True(result.QuantizationInfo?.UsedQAT);
        Assert.Equal(QATMethod.Standard, result.QuantizationInfo?.QATMethod);

        var preds = result.Predict(xTensor);
        Assert.Equal(samples, preds.Shape[0]);
        foreach (double v in preds.ToArray())
        {
            Assert.False(double.IsNaN(v) || double.IsInfinity(v));
        }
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

    private static double ComputeMaxShadowDrift(Vector<double> weights, QuantizationState state)
    {
        double wMin = (state.QuantMin - state.ZeroPoint) * state.Scale;
        double wMax = (state.QuantMax - state.ZeroPoint) * state.Scale;
        double maxDrift = 0.0;
        for (int i = 0; i < weights.Length; i++)
        {
            double w = weights[i];
            if (w < wMin)
            {
                maxDrift = Math.Max(maxDrift, wMin - w);
            }
            else if (w > wMax)
            {
                maxDrift = Math.Max(maxDrift, w - wMax);
            }
        }
        return maxDrift;
    }
}
