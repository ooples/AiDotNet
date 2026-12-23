using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.MixedPrecision;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.NeuralNetworks;
using AiDotNet.Training;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Optimizers;

/// <summary>
/// Clipping each gradient on its own, by element or by the tensor's norm, trains the same with and without compilation.
/// Where the installed AiDotNet.Tensors cannot clip each gradient inside a plan, such a model trains uncompiled.
/// </summary>
[Collection("FusedTrainingSerial")]
public class PerGradientClipTrainingTests
{
    private const int In = 8, Hidden = 16, Out = 4, Rows = 16;

    private static Tensor<float> Wave(int rows, int columns, double frequency, double scale) =>
        new(Enumerable.Range(0, rows * columns).Select(i => (float)(Math.Sin(frequency * i) * scale)).ToArray(), new[] { rows, columns });

    // Trains with the middle layer used twice, so one weight tensor collects two gradients.
    private static (float[] Weights, long FusedSteps) Train(
        GradientClippingMethod? method, double limit, bool compile, bool zeroInput = false, double? lossScale = null, bool overflowLastStep = false,
        int steps = 4)
    {
        var original = TensorCodecOptions.Current;
        using var engine = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            var net = new FusedOptimizerIntegrationTests.FusedTrainingTestNetwork(new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: In, outputSize: Out));
            var shared = new DenseLayer<float>(Hidden, activationFunction: new TanhActivation<float>());
            net.AddLayer(new DenseLayer<float>(Hidden, activationFunction: new TanhActivation<float>()));
            net.AddLayer(shared);
            net.AddLayer(shared);
            net.AddLayer(new DenseLayer<float>(Out, activationFunction: new IdentityActivation<float>()));
            net.SetMaxGradNormForTest(0);
            _ = net.Predict(new Tensor<float>(new[] { 1, In }));
            var parameters = net.GetParameters();
            for (int i = 0; i < parameters.Length; i++) parameters[i] = (float)(Math.Sin(0.7 * i + 0.3) * 0.4);
            net.UpdateParameters(parameters);
            if (lossScale is { } scale)
                net.EnableMixedPrecision(new MixedPrecisionConfig { PrecisionType = MixedPrecisionType.BF16, InitialLossScale = scale, EnableDynamicScaling = true });

            var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                Epsilon = 1e-2,   // a step that depends on the gradient's size, so a clip shows
                EnableGradientClipping = method is not null,
            };
            if (method is { } clipping)
            {
                options.GradientClippingMethod = clipping;
                options.MaxGradientNorm = limit;
                options.MaxGradientValue = limit;
            }
            var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options);
            var x = zeroInput ? new Tensor<float>(new[] { Rows, In }) : Wave(Rows, In, 0.37, 1.7);
            for (int step = 0; step < steps; step++)
            {
                // 1e30 squared does not fit a float: the loss and its gradients are infinite.
                bool overflow = overflowLastStep && step == steps - 1;
                net.TrainPublic(x, overflow ? Wave(Rows, Out, 0.9, 1e30) : Wave(Rows, Out, 0.9, 3.0), optimizer);
            }
            return (net.GetParameters().ToArray(), CompiledTapeTrainingStep<float>.GetFusedStepCount());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
        }
    }

    private static double Largest(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double largest = 0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.False(float.IsNaN(a[i]) || float.IsInfinity(a[i]) || float.IsNaN(b[i]) || float.IsInfinity(b[i]), $"parameter {i} is not finite");
            largest = Math.Max(largest, Math.Abs((double)a[i] - b[i]));
        }
        return largest;
    }

    [Theory]
    [InlineData(GradientClippingMethod.ByNorm, false)]
    [InlineData(GradientClippingMethod.ByNormPerTensor, false)]
    [InlineData(GradientClippingMethod.ByValue, false)]
    [InlineData(GradientClippingMethod.ByNorm, true)]
    [InlineData(GradientClippingMethod.ByNormPerTensor, true)]   // the first layer's weights have a zero gradient
    [InlineData(GradientClippingMethod.ByValue, true)]
    public void CompiledAndUncompiledTrainingClipAlike(GradientClippingMethod method, bool zeroInput)
    {
        const double limit = 0.01;
        var compiled = Train(method, limit, compile: true, zeroInput);
        var eager = Train(method, limit, compile: false, zeroInput);
        var unclipped = Train(null, 0, compile: false, zeroInput);
        Assert.Equal(method == GradientClippingMethod.ByNorm || CompiledTapeTrainingStep<float>.PlansClipEachGradient ? 4 : 0, compiled.FusedSteps);
        Assert.True(Largest(eager.Weights, unclipped.Weights) > 1e-3, "the clip changed nothing");
        double difference = Largest(compiled.Weights, eager.Weights);
        Assert.True(difference < 2e-6, $"{method}: compiled and uncompiled weights differ by {difference:E2}");
    }

    [Theory]
    [InlineData(GradientClippingMethod.ByNormPerTensor, true)]
    [InlineData(GradientClippingMethod.ByNormPerTensor, false)]
    [InlineData(GradientClippingMethod.ByValue, true)]
    [InlineData(GradientClippingMethod.ByValue, false)]
    public void ALimitThatIsNotReachedChangesNoBit(GradientClippingMethod method, bool compile)
    {
        // Both runs on the path the clipped one takes: a plan and the tape round differently.
        bool compiled = compile && CompiledTapeTrainingStep<float>.PlansClipEachGradient;
        Assert.Equal(Train(null, 0, compiled).Weights, Train(method, 1e6, compile).Weights);
    }

    [Theory]
    [InlineData(GradientClippingMethod.ByNormPerTensor, true, null)]
    [InlineData(GradientClippingMethod.ByNormPerTensor, false, null)]
    [InlineData(GradientClippingMethod.ByValue, true, null)]
    [InlineData(GradientClippingMethod.ByValue, false, null)]
    [InlineData(GradientClippingMethod.ByNormPerTensor, true, 1024.0)]
    [InlineData(GradientClippingMethod.ByNormPerTensor, false, 1024.0)]
    [InlineData(GradientClippingMethod.ByValue, true, 1024.0)]
    [InlineData(GradientClippingMethod.ByValue, false, 1024.0)]
    public void AStepWithInfiniteGradientsIsSkipped(GradientClippingMethod method, bool compile, double? lossScale)
    {
        var before = Train(method, 0.01, compile, lossScale: lossScale, steps: 3);
        var after = Train(method, 0.01, compile, lossScale: lossScale, steps: 4, overflowLastStep: true);
        Assert.Equal(before.Weights, after.Weights);
    }

    [Theory]
    [InlineData(GradientClippingMethod.ByNormPerTensor)]
    [InlineData(GradientClippingMethod.ByValue)]
    public void WithLossScaling_TheUnscaledGradientsAreClipped(GradientClippingMethod method)
    {
        // A power of two scales exactly, so the scaled run must take the unscaled run's steps.
        foreach (bool compile in new[] { true, false })
        {
            var scaled = Train(method, 0.01, compile, lossScale: 1024.0);
            var unscaled = Train(method, 0.01, compile, lossScale: 1.0);
            Assert.True(Largest(scaled.Weights, unscaled.Weights) < 2e-6, $"compile={compile}: the scaled gradients were clipped");
        }
    }
}
