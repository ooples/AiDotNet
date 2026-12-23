using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Engines;

/// <summary>
/// The GPU engine's device-only methods compute in single precision and refuse <c>double</c>. The layer and network
/// base classes must route double around them, to the engine operations that compute it on the CPU.
/// </summary>
[Collection(EngineCurrentGlobalStateCollection.Name)]
public class DoubleOnGpuEngineBaseClassTests
{
    private const double LearningRate = 0.1;

    private static T OnGpuEngine<T>(Func<T> action)
    {
        var saved = AiDotNetEngine.Current;
        // Without a device this engine computes on the CPU, but it still refuses double in the device-only methods.
        using var gpu = new DirectGpuTensorEngine();
        try
        {
            AiDotNetEngine.Current = gpu;
            return action();
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    private static Tensor<double> Values(params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = Math.Sin(0.7 * i + 0.3) / 3.0;
        return tensor;
    }

    private static FieldInfo Field(object target, string name) =>
        target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
        ?? throw new InvalidOperationException($"{target.GetType().Name} has no field {name}.");

    // Layers whose UpdateParameters has a device branch: a parameter field, and every gradient field with the
    // parameter it belongs to.
    public static TheoryData<string> LayersWithADeviceUpdate => new() { "Dense", "Convolutional", "GRU", "LayerNormalization" };

    private static (LayerBase<double> Layer, int[] Input, (string Parameter, string Gradient)[] Fields) Create(string kind) => kind switch
    {
        "Dense" => (new DenseLayer<double>(3), new[] { 2, 4 }, new[] { ("_weights", "_weightsGradient"), ("_biases", "_biasesGradient") }),
        "Convolutional" => (new ConvolutionalLayer<double>(outputDepth: 3, kernelSize: 3), new[] { 1, 2, 6, 6 },
            new[] { ("_kernels", "_kernelsGradient"), ("_biases", "_biasesGradient") }),
        "GRU" => (new GRULayer<double>(3), new[] { 1, 2, 4 }, new[]
        {
            ("_Wz", "_dWz"), ("_Wr", "_dWr"), ("_Wh", "_dWh"), ("_Uz", "_dUz"), ("_Ur", "_dUr"), ("_Uh", "_dUh"),
            ("_bz", "_dbz"), ("_br", "_dbr"), ("_bh", "_dbh"),
        }),
        "LayerNormalization" => (new LayerNormalizationLayer<double>(), new[] { 2, 4 },
            new[] { ("_gamma", "_gammaGradient"), ("_beta", "_betaGradient") }),
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown layer."),
    };

    [Theory]
    [MemberData(nameof(LayersWithADeviceUpdate))]
    public void LayerBase_UpdateParameters_KeepsDoublePrecision(string kind)
    {
        var (expected, actual) = OnGpuEngine(() =>
        {
            var (layer, inputShape, fields) = Create(kind);
            layer.Forward(Values(inputShape)); // Creates the parameters.
            var wanted = new List<double[]>();
            foreach (var (parameterName, gradientName) in fields)
            {
                var parameter = Assert.IsAssignableFrom<Tensor<double>>(Field(layer, parameterName).GetValue(layer));
                var gradient = Values(parameter.Shape.ToArray());
                Field(layer, gradientName).SetValue(layer, gradient);
                wanted.Add(parameter.ToArray().Zip(gradient.ToArray(), (p, g) => p - LearningRate * g).ToArray());
            }

            layer.UpdateParameters(LearningRate);

            var got = fields.Select(f => Assert.IsAssignableFrom<Tensor<double>>(Field(layer, f.Parameter).GetValue(layer)).ToArray()).ToList();
            return (wanted, got);
        });

        for (int i = 0; i < expected.Count; i++) AssertDoubleAccurate(expected[i], actual[i]);
    }

    [Fact]
    public void LayerBase_CanTrainOnGpu_IsFalseForDouble()
    {
        Assert.False(OnGpuEngine(() => new GRULayer<double>(3).CanTrainOnGpu));
        // The device path stays available to a caller who chose speed over precision.
        Assert.Equal(new GRULayer<double>(3).SupportsGpuTraining, OnGpuEngine(() =>
        {
            using var speedFirst = new GpuExecutionPolicyScope(GpuExecutionPolicy.Default);
            return new GRULayer<double>(3).CanTrainOnGpu;
        }));
    }

    [Fact]
    public void NeuralNetworkBase_GpuForwards_ReturnTheDoubleResult()
    {
        var (expected, eager, deferred, asynchronous) = OnGpuEngine(() =>
        {
            var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 2));
            var input = Values(1, 8);
            var predicted = network.Predict(input).ToArray();
            return (predicted, network.ForwardGpu(input).ToArray(), network.ForwardDeferred(input).ToArray(),
                network.ForwardDeferredAsync(input).GetAwaiter().GetResult().ToArray());
        });

        AssertDoubleAccurate(expected, eager);
        AssertDoubleAccurate(expected, deferred);
        AssertDoubleAccurate(expected, asynchronous);
    }

    private static void AssertDoubleAccurate(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        // A value that went through single precision is off by about 1e-8.
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }
}
