using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Engines;

/// <summary>
/// Training a model on one engine and then on another: a new run starts a new compiled plan, which continues from the
/// optimizer state of the old one, and a compiled step on a GPU trains the weights it reports.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public sealed class TrainingAcrossEnginesTests
{
    private static NeuralNetwork<double> Network() => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputSize: 3, outputSize: 2, layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(8, (IActivationFunction<double>)new TanhActivation<double>()) { RandomSeed = 11 },
                new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()) { RandomSeed = 12 },
            }),
        lossFunction: new MeanSquaredErrorLoss<double>());

    private static Tensor<T> Values<T>(int columns, Func<int, double> value)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var result = new Tensor<T>(new[] { 16, columns });
        for (int i = 0; i < result.Length; i++) result[i] = ops.FromDouble(value(i));
        return result;
    }

    private static Tensor<T> Inputs<T>() => Values<T>(3, i => Math.Sin(0.7 * i));
    private static Tensor<T> Targets<T>() => Values<T>(2, i => 0.5 * Math.Cos(0.9 * i));

    private static void Train(NeuralNetwork<double> network, int steps)
    {
        for (int i = 0; i < steps; i++) network.Train(Inputs<double>(), Targets<double>());
    }

    [Fact(Timeout = 120000)]
    public async Task NewRunOnAnotherEngine_StartsANewPlanFromTheSameOptimizerState()
    {
        await Task.Yield();
        var original = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            using var uninterrupted = Network();
            Train(uninterrupted, 10);

            using var moved = Network();
            Train(moved, 5);
            var plan = Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(moved));
            moved.ContinueTrainingOnCurrentEngine();
            Assert.Same(plan, Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(moved)));   // same engine

            AiDotNetEngine.Current = new CpuEngine();
            moved.ContinueTrainingOnCurrentEngine();
            Train(moved, 5);

            Assert.NotSame(plan, Assert.Single(CompiledTapeTrainingStep<double>.ConfiguredPlansOf(moved)));
            var expected = uninterrupted.GetParameters().ToArray();
            var actual = moved.GetParameters().ToArray();
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);   // the moments carried over
        }
        finally { AiDotNetEngine.Current = original; }
    }

    [SkippableTheory(Timeout = 240000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BuildAfterTraining_WorksWhenTheEngineChanges(bool trainOnGpu)
    {
        await Task.Yield();
        var original = AiDotNetEngine.Current;
        using var gpu = Gpu();
        try
        {
            AiDotNetEngine.Current = trainOnGpu ? gpu : new CpuEngine();
            using var network = Network();
            Train(network, 5);
            double before = Error(network);
            AiDotNetEngine.Current = trainOnGpu ? new CpuEngine() : gpu;

            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureDataLoader(DataLoaders.FromTensors(Inputs<double>(), Targets<double>()))
                .ConfigureModel(network);
            if (trainOnGpu) builder = builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
            using var result = await builder.BuildAsync();

            Assert.True(Error(network) < before, $"The build did not train the model further: {before} -> {Error(network)}.");
        }
        finally { AiDotNetEngine.Current = original; }
    }

    [SkippableFact(Timeout = 120000)]
    public async Task CompiledStep_OnTheGpu_TrainsTheWeightsItReads()
    {
        await Task.Yield();
        var original = AiDotNetEngine.Current;
        using var gpu = Gpu();
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var expected = StepLosses();
            AiDotNetEngine.Current = gpu;
            var actual = StepLosses();

            Assert.True(expected[5] < expected[0]);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 4);   // a stuck step repeats the first loss
        }
        finally { AiDotNetEngine.Current = original; }
    }

    private static float[] StepLosses()
    {
        var hidden = new DenseLayer<float>(8, (IActivationFunction<float>)new ReLUActivation<float>()) { RandomSeed = 11 };
        var output = new DenseLayer<float>(2, (IActivationFunction<float>)new IdentityActivation<float>()) { RandomSeed = 12 };
        var layers = new List<DenseLayer<float>> { hidden, output };
        var input = Inputs<float>();
        var target = Targets<float>();
        Tensor<float> Forward(Tensor<float> x) => output.Forward(hidden.Forward(x));
        Tensor<float> Loss(Tensor<float> predicted, Tensor<float> expected)
        {
            var difference = AiDotNetEngine.Current.TensorSubtract(predicted, expected);
            return AiDotNetEngine.Current.ReduceSum(AiDotNetEngine.Current.TensorMultiply(difference, difference), null);
        }

        CompiledTapeTrainingStep<float>.Invalidate();
        try
        {
            Forward(input);
            return Enumerable.Range(0, 6).Select(_ => CompiledTapeTrainingStep<float>.Step(layers, input, target, 0.01f, Forward, Loss)).ToArray();
        }
        finally { CompiledTapeTrainingStep<float>.Invalidate(); }
    }

    private static double Error(NeuralNetwork<double> network)
        => network.Predict(Inputs<double>()).ToArray().Zip(Targets<double>().ToArray(), (p, t) => (p - t) * (p - t)).Average();

    private static DirectGpuTensorEngine Gpu()
    {
        DirectGpuTensorEngine? gpu = null;
        string reason = "no GPU backend is available";
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) { reason = $"the GPU engine did not start ({ex.GetType().Name}: {ex.Message})"; }
        if (gpu is { SupportsGpu: true }) return gpu;
        gpu?.Dispose();
        Skip.If(true, "Not run: " + reason);
        throw new InvalidOperationException(reason);   // not reached
    }
}
