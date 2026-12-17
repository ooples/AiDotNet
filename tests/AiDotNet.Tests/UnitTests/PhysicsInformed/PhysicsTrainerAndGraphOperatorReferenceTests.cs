using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.PhysicsInformed;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.NeuralOperators;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.PhysicsInformed.PDEs;
using AiDotNet.PhysicsInformed.PINNs;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PhysicsInformed;

/// <summary>
/// Regression checks for issue #2975: the graph neural operator's output width and graph, and the PINN trainer's
/// learning rate.
/// </summary>
// Serialized: one test swaps the process-global AiDotNetEngine.Current and restores it.
[Collection("ConvergenceSensitive")]
public class PhysicsTrainerAndGraphOperatorReferenceTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int inputSize, int outputSize) =>
        new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: inputSize,
            outputSize: outputSize);

    private static GraphNeuralOperator<double> SmallOperator() =>
        new GraphNeuralOperator<double>(
            Architecture(2, 3), options: new GraphNeuralOperatorOptions { HiddenDim = 8, NumLayers = 2, InputDim = 2 });

    private static Tensor<double> Features() =>
        new Tensor<double>(new[] { 0.5, -0.2, 0.1, 0.9, -0.7, 0.3, 0.4, 0.4, -0.1, -0.6 }, new[] { 5, 2 });

    [Fact(Timeout = 120000)]
    public async Task GraphOperator_OutputHasTheArchitectureWidth_AndTrainsOnIt()
    {
        await Task.Yield();
        // Old code: outputs had the hidden width (8), so Predict gave [5, 8] and Train rejected a [5, 3] target.
        // Li et al. (2020) end with a pointwise projection Q from the hidden width to the output width.
        var gno = SmallOperator();
        var x = Features();

        var predicted = gno.Predict(x);
        Assert.Equal(new[] { 5, 3 }, predicted.Shape.ToArray());

        var target = new Tensor<double>(Enumerable.Range(0, 15).Select(i => 0.1 * i).ToArray(), new[] { 5, 3 });
        gno.Train(x, target);
        Assert.Equal(new[] { 5, 3 }, gno.Predict(x).Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task GraphOperator_SetAdjacencyMatrix_IsUsedByPredict()
    {
        await Task.Yield();
        // Old code: Train and Predict always used the identity graph, so edges never reached the operator.
        var gno = SmallOperator();
        var x = Features();
        var adjacency = new Tensor<double>(new double[]
        {
            0, 1, 0, 0, 1,
            1, 0, 1, 0, 0,
            0, 1, 0, 1, 0,
            0, 0, 1, 0, 1,
            1, 0, 0, 1, 0
        }, new[] { 5, 5 });

        var identityPrediction = gno.Predict(x).ToArray();
        var expected = gno.Forward(x, adjacency).ToArray();

        gno.SetAdjacencyMatrix(adjacency);
        var graphPrediction = gno.Predict(x).ToArray();

        Assert.Equal(expected.Length, graphPrediction.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], graphPrediction[i], 12);
        }

        Assert.True(identityPrediction.Zip(graphPrediction, (a, b) => Math.Abs(a - b)).Max() > 1e-9,
            "The graph must change the prediction.");
    }

    [Fact(Timeout = 120000)]
    public async Task GpuPinnTrainer_LearningRate_ReachesTheOptimizer()
    {
        await Task.Yield();
        // Old code: Train ignored learningRate, so 1e-9 and a large rate gave the same loss history.
        double tinyChange = RelativeLossChange(1e-9);
        double largeChange = RelativeLossChange(0.05);

        Assert.True(tinyChange < 1e-5, $"At lr 1e-9 the loss moved by {tinyChange:G4} (relative).");
        Assert.True(largeChange > 1e-3, $"At lr 0.05 the loss moved by only {largeChange:G4} (relative).");
    }

#if !NETFRAMEWORK
    [Fact(Timeout = 120000)]
    public async Task GpuPinnTrainer_EnableGpuFalse_TrainsOnTheCpuEngine()
    {
        await Task.Yield();
        // Old code: EnableGpu = false was ignored, and training ran on whatever engine the process had installed.
        // Here the installed engine throws on every call, so training only succeeds if it runs on the CPU engine.
        var pinn = SmallPinn();
        var trainer = new GpuPINNTrainer<double>(pinn, new GpuPINNTrainingOptions { EnableGpu = false });
        var (inputs, outputs) = PinnData();

        var priorEngine = AiDotNetEngine.Current;
        var installed = ThrowingEngineProxy.Create();
        GpuTrainingHistory<double> history;
        try
        {
            AiDotNetEngine.Current = installed;
            history = trainer.Train(inputs, outputs, epochs: 2, learningRate: 0.01);
            Assert.Same(installed, AiDotNetEngine.Current);
        }
        finally
        {
            AiDotNetEngine.Current = priorEngine;
        }

        Assert.False(history.UseGpuAcceleration);
        Assert.Equal(2, history.Losses.Count);
        Assert.All(history.Losses, loss => Assert.False(double.IsNaN(loss) || double.IsInfinity(loss)));
    }

    /// <summary>An engine that fails on any call: it stands in for an installed GPU engine training must not use.</summary>
    public class ThrowingEngineProxy : DispatchProxy
    {
        public static IEngine Create() => Create<IEngine, ThrowingEngineProxy>();

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
            => throw new NotSupportedException(
                $"'{targetMethod?.Name}' was called on the installed engine; EnableGpu = false must train on the CPU engine.");
    }
#endif

    private static PhysicsInformedNeuralNetwork<double> SmallPinn() =>
        new PhysicsInformedNeuralNetwork<double>(
            Architecture(2, 1),
            new HeatEquation<double>(thermalDiffusivity: 0.1),
            Array.Empty<IBoundaryCondition<double>>(),
            options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 16 });

    private static (Tensor<double> Inputs, Tensor<double> Outputs) PinnData() =>
        (new Tensor<double>(new[]
        {
            0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.75, 0.0,
            1.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.5, 1.0
        }, new[] { 8, 2 }),
        new Tensor<double>(new[] { 0.0, 0.7071, 1.0, 0.7071, 0.0, 0.0, 0.0, 0.5 }, new[] { 8, 1 }));

    private static double RelativeLossChange(double learningRate)
    {
        var pinn = new PhysicsInformedNeuralNetwork<double>(
            Architecture(2, 1),
            new HeatEquation<double>(thermalDiffusivity: 0.1),
            Array.Empty<IBoundaryCondition<double>>(),
            options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 16 });
        var trainer = new GpuPINNTrainer<double>(pinn);

        var inputs = new Tensor<double>(new[]
        {
            0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.75, 0.0,
            1.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.5, 1.0
        }, new[] { 8, 2 });
        var outputs = new Tensor<double>(new[] { 0.0, 0.7071, 1.0, 0.7071, 0.0, 0.0, 0.0, 0.5 }, new[] { 8, 1 });

        var history = trainer.Train(inputs, outputs, epochs: 6, learningRate: learningRate);

        Assert.Equal(6, history.Losses.Count);
        double first = history.Losses[0];
        double last = history.Losses[history.Losses.Count - 1];
        return Math.Abs(last - first) / Math.Max(Math.Abs(first), 1e-12);
    }

    private static GraphNeuralOperator<double> Operator(int outputSize, int hiddenDim) =>
        new GraphNeuralOperator<double>(
            Architecture(2, outputSize), options: new GraphNeuralOperatorOptions { HiddenDim = hiddenDim, NumLayers = 2, InputDim = 2 });

    // A checkpoint as saved before the output projection existed: the same graph layers, with no projection after
    // them, so the last graph layer's output was the model's output.
    private static byte[] CheckpointWithoutProjection(GraphNeuralOperator<double> model)
    {
        model.Layers.RemoveAt(model.Layers.Count - 1);
        Assert.All(model.Layers, layer => Assert.IsType<GraphConvolutionalLayer<double>>(layer));
        return model.Serialize();
    }

    [Fact(Timeout = 120000)]
    public async Task GraphOperator_CheckpointWithoutProjection_LoadsAndPredictsAsSaved()
    {
        await Task.Yield();
        var saved = Operator(outputSize: 8, hiddenDim: 8);
        var x = Features();
        // With an identity projection the current model predicts the graph layers' output, which is what the saved
        // model (no projection) predicted.
        var projection = Assert.IsType<FullyConnectedLayer<double>>(saved.Layers[saved.Layers.Count - 1]);
        var identity = new double[projection.ParameterCount];
        for (int i = 0; i < 8; i++) identity[(i * 8) + i] = 1.0;
        projection.SetParameters(new Vector<double>(identity));
        var expected = saved.Predict(x).ToArray();

        var restored = Operator(outputSize: 8, hiddenDim: 8);
        restored.Deserialize(CheckpointWithoutProjection(saved));

        Assert.IsType<FullyConnectedLayer<double>>(restored.Layers[restored.Layers.Count - 1]);
        var actual = restored.Predict(x).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact(Timeout = 120000)]
    public async Task GraphOperator_CheckpointWithoutProjection_OfAnotherWidth_IsRejected()
    {
        await Task.Yield();
        // Saved with output width 3 != hidden width 8: the projection-less checkpoint produced width 8, so no
        // identity projection can reproduce a width-3 model; the load must fail instead of the first Predict.
        var payload = CheckpointWithoutProjection(Operator(outputSize: 3, hiddenDim: 8));

        Exception? ex = Assert.ThrowsAny<Exception>(() => Operator(outputSize: 3, hiddenDim: 8).Deserialize(payload));
        while (ex is not null && ex is not System.IO.InvalidDataException) ex = ex.InnerException;
        Assert.NotNull(ex);
        Assert.Contains("Refit", ex?.Message ?? string.Empty);
    }
}
