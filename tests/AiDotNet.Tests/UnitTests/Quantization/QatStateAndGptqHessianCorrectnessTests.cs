using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// Regression tests for QAT state handling (per-layer widths, cached ranges and layouts, the annealing factor, LSQ+
/// offsets, projection, the entropy regularizer's numeric range), the streaming QAT step (per-slice estimators, Stage 1
/// scale training, layout growth, resume) and the full-Hessian GPTQ calibration inputs.
/// </summary>
public class QatStateAndGptqHessianCorrectnessTests
{
    private static QuantizationConfiguration QatConfig(int bits, bool symmetric = true, QATMethod method = QATMethod.Standard)
        => new()
        {
            TargetBitWidth = bits,
            UseSymmetricQuantization = symmetric,
            UseQuantizationAwareTraining = true,
            QATMethod = method,
            QATWarmupEpochs = 0,
        };

    private static Vector<double> Linspace(double from, double to, int n)
    {
        var values = new double[n];
        for (int i = 0; i < n; i++) values[i] = from + (to - from) * i / (n - 1);
        return new Vector<double>(values);
    }

    private static int DistinctCount(Vector<double> v) => v.ToArray().Select(x => Math.Round(x, 12)).Distinct().Count();

    private static FeedForwardNeuralNetwork<double> CreateNetwork(params (int In, int Out)[] layers)
    {
        var list = new List<ILayer<double>>();
        foreach (var (inF, outF) in layers)
        {
            list.Add(new FullyConnectedLayer<double>(inF, outF, (IActivationFunction<double>)new IdentityActivation<double>()));
        }

        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: layers[0].In,
            layers: list)
        {
            RandomSeed = 31
        };
        var network = new FeedForwardNeuralNetwork<double>(arch);
        _ = network.Predict(new Tensor<double>(new[] { 1, layers[0].In }));
        return network;
    }

    // ---------------------------------------------------------------- entropy regularizer

    [Fact]
    public void CodeEntropy_RejectsTemperaturesBelowTheFiniteRange_AndStaysFiniteAtTheFloor()
    {
        // 1e-200 squares to zero: the centre logit became 0 * infinity and the loss and gradient NaN.
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            QatCodeEntropyRegularizer.ComputeLossAndGradient(new[] { 0.0 }, 1.0, 0, -1.0, 1.0, 1e-200));

        var res = QatCodeEntropyRegularizer.ComputeLossAndGradient(
            new[] { 0.0, 0.25, -0.5, 0.7 }, 1.0, 0, -1.0, 1.0, QatCodeEntropyRegularizer.MinTemperature);
        Assert.False(double.IsNaN(res.Loss) || double.IsInfinity(res.Loss));
        Assert.All(res.Gradient, g => Assert.False(double.IsNaN(g) || double.IsInfinity(g)));

        // Ordinary temperatures stay valid.
        var ordinary = QatCodeEntropyRegularizer.ComputeLossAndGradient(new[] { 0.0, 0.3 }, 0.1, 0, -8.0, 7.0, 0.5);
        Assert.True(ordinary.Loss >= 0.0);
    }

    // ---------------------------------------------------------------- QATTrainingHook

    [Fact]
    public void LsqPlus_ZeroGradientUpdate_KeepsTheAsymmetricCodebook()
    {
        // 4-bit asymmetric [-1, 2]: scale 0.2, zero point 5. The continuous offset used to start at 0, so the first
        // update reset the zero point to 0 and -1 then fake-quantized to 0.
        var hook = new QATTrainingHook<double>(QatConfig(4, symmetric: false));
        var weights = new Vector<double>(new[] { -1.0, 2.0 });
        var before = hook.ApplyFakeQuantization(weights, "l");
        Assert.Equal(-1.0, before[0], 12);
        Assert.Equal(2.0, before[1], 12);
        Assert.Equal(5, hook.GetLayerState("l")!.ZeroPoint);

        hook.UpdateScalesLsqPlus(new Vector<double>(new[] { 0.0, 0.0 }), weights, "l", learningRate: 0.1);

        Assert.Equal(5, hook.GetLayerState("l")!.ZeroPoint);
        var after = hook.ApplyFakeQuantization(weights, "l");
        Assert.Equal(before[0], after[0], 12);
        Assert.Equal(before[1], after[1], 12);
    }

    [Fact]
    public void ClampAwareStep_AtAlphaZero_LeavesShadowWeightsUnprojected()
    {
        var hook = new QATTrainingHook<double>(QatConfig(4));
        hook.ApplyFakeQuantization(new Vector<double>(new[] { -0.7, 0.0, 0.7 }), "l"); // box [-0.8, 0.7]
        var shadow = new Vector<double>(new[] { 1.2, 0.1, -0.3 });
        var zero = new Vector<double>(new double[3]);

        hook.SetAnnealingAlpha(0.0);
        var fullPrecision = hook.ApplyClampAwareLsqSteStep(shadow, zero, "l", projectShadowWeights: true);
        Assert.Equal(1.2, fullPrecision[0], 12);

        hook.SetAnnealingAlpha(1.0);
        var quantized = hook.ApplyClampAwareLsqSteStep(shadow, zero, "l", projectShadowWeights: true, scaleLearningRate: 0.0);
        Assert.Equal(0.7, quantized[0], 12);
    }

    [Fact]
    public void Hook_RefitsACachedRange_WhenTheLayerWidthChanges()
    {
        var hook = new QATTrainingHook<double>(QatConfig(8));
        var weights = Linspace(-1.0, 1.0, 64);
        hook.SetLayerBitWidth("l", 8);
        hook.ApplyFakeQuantization(weights, "l");

        hook.SetLayerBitWidth("l", 2);
        var narrow = hook.ApplyFakeQuantization(weights, "l");

        Assert.Equal(2, hook.GetLayerState("l")!.BitWidth);
        Assert.True(DistinctCount(narrow) <= 4, $"2-bit layer produced {DistinctCount(narrow)} levels");
    }

    // ---------------------------------------------------------------- EfficientQATOptimizer

    [Fact]
    public void EfficientQat_HonorsPerLayerWidths_AndRefitsRangesAsTheProgressiveWidthNarrows()
    {
        var config = QatConfig(8, method: QATMethod.EfficientQAT);
        config.GroupSize = 64;
        var opt = new EfficientQATOptimizer<double>(config, totalEpochs: 4);
        var weights = Linspace(-1.0, 1.0, 64);
        opt.SetLayerBitWidth("narrow", 2);

        // Start of the schedule: twice each layer's width (4 bits for the 2-bit layer, 16 for the 8-bit default).
        opt.OnEpochStart(0);
        Assert.True(DistinctCount(opt.ApplyBlockWiseQuantization(weights, "narrow")) <= 16);
        opt.ApplyBlockWiseQuantization(weights, "default");

        // End of the schedule: each layer at its own width, with ranges fit for that width.
        opt.OnEpochStart(4);
        var narrow = opt.ApplyBlockWiseQuantization(weights, "narrow");
        var wide = opt.ApplyBlockWiseQuantization(weights, "default");

        Assert.True(DistinctCount(narrow) <= 4, $"2-bit layer produced {DistinctCount(narrow)} levels");
        Assert.Equal(2, opt.GetBlockState("narrow")!.BitWidth);
        Assert.Equal(8, opt.GetBlockState("default")!.BitWidth);
        // A 16-bit scale kept on the 8-bit grid clamped every weight to about 127 / 32767.
        Assert.True(wide.ToArray().Max(Math.Abs) > 0.99, $"8-bit range was not refit: max |q| = {wide.ToArray().Max(Math.Abs)}");
    }

    [Fact]
    public void EfficientQat_ReadsItsAnnealingFactorFromTheHook()
    {
        var config = QatConfig(4);
        config.GroupSize = 4;
        var weights = new Vector<double>(new[] { -0.9, -0.2, 0.33, 0.71 });

        var opt = new EfficientQATOptimizer<double>(config);
        opt.SetAnnealingAlpha(0.5);
        opt.QATHook.Reset();

        Assert.Equal(1.0, opt.AnnealingAlpha, 12);
        var hard = new EfficientQATOptimizer<double>(config).ApplyBlockWiseQuantization(weights, "l");
        var afterReset = opt.ApplyBlockWiseQuantization(weights, "l");
        for (int i = 0; i < weights.Length; i++) Assert.Equal(hard[i], afterReset[i], 12);
    }

    [Fact]
    public void EfficientQat_EmptyEntropyCall_DoesNotCacheALayoutForLaterCalls()
    {
        var config = QatConfig(4);
        config.GroupSize = 4;
        var opt = new EfficientQATOptimizer<double>(config);

        var empty = opt.ComputeBlockCodeEntropyRegularization(new Vector<double>(0), "l");
        Assert.Equal(0.0, empty.Loss);
        Assert.Null(opt.GetBlockState("l"));

        var weights = new Vector<double>(new[] { -0.6, -0.1, 0.2, 0.5, 0.05, -0.3, 0.4, 0.6 });
        var q = opt.ApplyBlockWiseQuantization(weights, "l");
        Assert.Equal(2, opt.GetBlockState("l")!.BlockScales.Length);
        for (int i = 0; i < weights.Length; i++) Assert.True(Math.Abs(q[i] - weights[i]) < 0.1);

        // Projection used to return zeros through the zero-block layout.
        var projected = opt.ProjectBlockShadowWeights(weights, "l");
        for (int i = 0; i < weights.Length; i++) Assert.Equal(weights[i], projected[i], 12);

        // A vector the cached layout does not cover is left untouched rather than written through that layout.
        var longer = new Vector<double>(Enumerable.Repeat(5.0, 12).ToArray());
        Assert.Same(longer, opt.ProjectBlockShadowWeights(longer, "l"));
    }

    [Fact]
    public void EfficientQat_ClampAwareBlockStep_AtAlphaZero_LeavesShadowWeightsUnprojected()
    {
        var config = QatConfig(4);
        config.GroupSize = 4;
        var opt = new EfficientQATOptimizer<double>(config);
        opt.ApplyBlockWiseQuantization(new Vector<double>(new[] { -0.7, -0.1, 0.2, 0.7 }), "l");

        opt.SetAnnealingAlpha(0.0);
        var shadow = new Vector<double>(new[] { 1.2, 0.1, 0.2, -0.3 });
        var stepped = opt.ApplyClampAwareLsqBlockStep(shadow, new Vector<double>(new double[4]), "l", projectShadowWeights: true);

        Assert.Equal(1.2, stepped[0], 12);
    }

    // ---------------------------------------------------------------- streaming QAT session

    private static AiModelBuilder<double, Tensor<double>, Tensor<double>>.StreamingQatSession Session(
        QuantizationConfiguration config, int totalEpochs)
        => new(config, totalEpochs);

    [Fact]
    public void StreamingQat_ResumeAfterQuantizedSteps_IsRecognized()
    {
        var config = QatConfig(4);
        config.QATWarmupEpochs = 2;
        var session = Session(config, 5);

        Assert.False(session.ResumesPastQuantizedSteps(1, 4, 40));   // inside the warmup
        Assert.False(session.ResumesPastQuantizedSteps(2, 0, 0));    // start of the first quantized epoch
        Assert.True(session.ResumesPastQuantizedSteps(2, 3, 30));    // inside the first quantized epoch
        Assert.True(session.ResumesPastQuantizedSteps(3, 0, 0));     // after a quantized epoch
    }

    [Fact]
    public void StreamingQat_StageOne_TrainsTheScales_WithCodesFrozen()
    {
        var config = QatConfig(4);
        config.GroupSize = 4;
        config.EnableTwoStageScaleInvariantSte = true;
        var session = Session(config, 4);
        session.OnEpochStart(0); // Stage 1 for the first two epochs

        var model = CreateNetwork((3, 2), (2, 1));
        var shadow = model.GetParameters();
        var step = session.BeginStep(model);
        Assert.NotNull(step);
        var firstForward = model.GetParameters();

        // An optimizer step that grows every dequantized weight: the multipliers should grow the scales.
        var stepped = new double[firstForward.Length];
        for (int i = 0; i < stepped.Length; i++) stepped[i] = firstForward[i] * 1.05;
        model.SetParameters(new Vector<double>(stepped));
        session.CommitStep(model, step);

        var afterCommit = model.GetParameters();
        for (int i = 0; i < shadow.Length; i++) Assert.Equal(shadow[i], afterCommit[i], 12);
        Assert.Equal(1, session.AppliedStepCount);

        var next = session.BeginStep(model);
        var secondForward = model.GetParameters();
        session.CommitStep(model, next);
        bool grew = false;
        for (int i = 0; i < firstForward.Length; i++)
        {
            Assert.True(Math.Abs(secondForward[i]) >= Math.Abs(firstForward[i]) - 1e-12);
            grew |= Math.Abs(secondForward[i]) > Math.Abs(firstForward[i]) + 1e-12;
        }

        Assert.True(grew, "Stage 1 committed a step without changing any scale.");
    }

    [Fact]
    public void StreamingQat_StageTwo_BoundsEachLayerByItsOwnScale()
    {
        var config = QatConfig(4);
        config.GroupSize = 4;
        config.EnableTwoStageScaleInvariantSte = true;
        var session = Session(config, 4);
        session.OnEpochStart(2); // Stage 2

        var model = CreateNetwork((3, 2), (2, 1));
        var infos = model.GetAllLayerInfo();
        var values = new double[model.GetParameters().Length];
        for (int i = 0; i < values.Length; i++)
        {
            bool second = i >= infos[1].ParameterOffset;
            values[i] = (second ? 0.01 : 1.0) * (0.5 + 0.05 * (i % 7));
        }

        model.SetParameters(new Vector<double>(values));
        var step = session.BeginStep(model);
        var forward = model.GetParameters();
        var stepped = new double[forward.Length];
        for (int i = 0; i < stepped.Length; i++) stepped[i] = forward[i] + 1.0;
        model.SetParameters(new Vector<double>(stepped));
        session.CommitStep(model, step);

        var after = model.GetParameters();
        double maxFirst = 0, maxSecond = 0;
        for (int i = 0; i < after.Length; i++)
        {
            double moved = Math.Abs(after[i] - values[i]);
            if (i >= infos[1].ParameterOffset) maxSecond = Math.Max(maxSecond, moved);
            else maxFirst = Math.Max(maxFirst, moved);
        }

        // Each layer's trust region follows its own block scales, about 100x apart here; one bound taken over the whole
        // vector moved both layers alike.
        Assert.True(maxSecond > 0.0 && maxSecond < 0.05 * maxFirst,
            $"Second layer moved {maxSecond}, first layer {maxFirst}");
    }

    [Fact]
    public void StreamingQat_CommitAfterTheLayoutGrew_KeepsTheTrainedWeights()
    {
        var session = Session(QatConfig(4), 2);
        session.OnEpochStart(0);
        var model = CreateNetwork((3, 2));
        var shadow = model.GetParameters();
        var step = session.BeginStep(model);
        var forward = model.GetParameters();

        // The step materializes another trainable layer, so the parameter vector grows past the snapshot.
        model.InsertLayerIntoCollection(1, new FullyConnectedLayer<double>(2, 1, (IActivationFunction<double>)new IdentityActivation<double>()));
        var grown = model.GetParameters().ToArray();
        Assert.True(grown.Length > shadow.Length);
        for (int i = 0; i < shadow.Length; i++) grown[i] = forward[i] + 0.01;
        model.SetParameters(new Vector<double>(grown));

        session.CommitStep(model, step);

        var after = model.GetParameters();
        Assert.Equal(grown.Length, after.Length);
        for (int i = 0; i < shadow.Length; i++) Assert.Equal(shadow[i] + 0.01, after[i], 10);
        for (int i = shadow.Length; i < grown.Length; i++) Assert.Equal(grown[i], after[i], 12);
    }

    // ---------------------------------------------------------------- GPTQ calibration

    [Fact]
    public void InputHessian_ThatOverflows_IsRejected_SoTheDiagonalFallbackApplies()
    {
        var huge = new Tensor<double>(new[] { 512, 1 });
        for (int i = 0; i < 512; i++) huge[i, 0] = 1e153;
        var overflowing = new LayerActivationStats<double>();
        overflowing.AccumulateInputGram(huge);
        Assert.Null(overflowing.BuildNormalizedInputHessian());

        var ordinary = new Tensor<double>(new[] { 4, 2 });
        for (int i = 0; i < 8; i++) ordinary[i / 2, i % 2] = 0.1 * (i + 1);
        var finite = new LayerActivationStats<double>();
        finite.AccumulateInputGram(ordinary);
        var h = finite.BuildNormalizedInputHessian();
        Assert.NotNull(h);
        Assert.All(h!, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    public void FullHessian_IsLimitedToLayersWithAKnownLinearContract()
    {
        Assert.True(GPTQQuantizer<double, Tensor<double>, Tensor<double>>.SupportsFullHessian(
            new DenseLayer<double>(4, (IActivationFunction<double>)new IdentityActivation<double>())));
        Assert.True(GPTQQuantizer<double, Tensor<double>, Tensor<double>>.SupportsFullHessian(
            new FullyConnectedLayer<double>(4, 4, (IActivationFunction<double>)new IdentityActivation<double>())));
        // Stores [in, out] weights and modulates its input before the product: matrix shape alone would misread it.
        Assert.False(GPTQQuantizer<double, Tensor<double>, Tensor<double>>.SupportsFullHessian(
            new BatchEnsembleLayer<double>(4, 4, 1)));
    }

    [Fact]
    public void LayerInfo_FollowsParameterShapeChanges_AfterItWasCached()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(outputSize: 2, activationFunction: new IdentityActivation<double>()) { RandomSeed = 3 },
            new FullyConnectedLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>())
        };
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 2,
            layers: layers);
        var network = new FeedForwardNeuralNetwork<double>(arch);
        _ = network.Predict(new Tensor<double>(new[] { 1, 2 }));
        _ = network.GetAllLayerInfo(); // cached at the 2-wide shapes

        // A wider input resizes the Dense layer's weights (as a calibration forward over wider inputs does).
        int before = (int)network.Layers[0].ParameterCount;
        _ = network.Layers[0].Forward(new Tensor<double>(new[] { 1, 3 }));
        Assert.True(network.Layers[0].ParameterCount > before);

        var infos = network.GetAllLayerInfo();
        int offset = 0;
        for (int i = 0; i < infos.Count; i++)
        {
            Assert.Equal((int)network.Layers[i].ParameterCount, infos[i].ParameterCount);
            Assert.Equal(offset, infos[i].ParameterOffset);
            offset += (int)infos[i].ParameterCount;
        }

        Assert.Equal(network.GetParameters().Length, offset);
    }
}
