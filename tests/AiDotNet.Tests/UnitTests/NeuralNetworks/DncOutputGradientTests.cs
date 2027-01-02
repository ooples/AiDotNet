using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The DNC wrote its output activation over the logits outside the gradient tape, so the gradient missed its derivative.
/// </summary>
public class DncOutputGradientTests
{
    private static DifferentiableNeuralComputer<double> NewDnc(NeuralNetworkTaskType task) =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, task, inputSize: 4, outputSize: 3),
            memorySize: 6, memoryWordSize: 4, controllerSize: 8, readHeads: 2,
            activationFunction: (IActivationFunction<double>?)null);

    private static Tensor<double> Input() => new(new[] { 0.4, -0.7, 0.2, 0.9 }, new[] { 1, 4 });

    [Theory]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification)]
    [InlineData(NeuralNetworkTaskType.MultiLabelClassification)]
    [InlineData(NeuralNetworkTaskType.ReinforcementLearning)]
    public void TheGradientContainsTheDerivativeOfTheOutputActivation(NeuralNetworkTaskType task)
    {
        var dnc = NewDnc(task);
        dnc.Predict(Input());
        var head = Assert.IsAssignableFrom<LayerBase<double>>(dnc.Layers[dnc.Layers.Count - 1]);
        var bias = Assert.Single(head.GetTrainableParameters(), p => p.Rank == 1);
        double[] weights = { 1.0, -2.0, 0.5 };
        var engine = AiDotNetEngine.Current;

        double[] output, gradient;
        using (var tape = new GradientTape<double>())
        {
            var result = dnc.ForwardForTraining(Input());
            var loss = engine.ReduceSum(engine.TensorMultiply(result, new Tensor<double>(weights, new[] { 1, 3 })), new[] { 0, 1 }, false);
            output = result.ToArray();
            gradient = tape.ComputeGradients(loss, new[] { bias })[bias].ToArray();
        }

        // d(sum w y)/d bias, from the closed form of each activation.
        double mean = weights.Zip(output, (w, y) => w * y).Sum();
        double[] expected = weights.Zip(output, (w, y) => task switch
        {
            NeuralNetworkTaskType.MultiClassClassification => y * (w - mean),
            NeuralNetworkTaskType.MultiLabelClassification => w * y * (1 - y),
            _ => w * (1 - y * y)
        }).ToArray();
        NetworkFaultChecks.AssertClose(expected, gradient, 1e-10, task.ToString());
    }

    [Fact]
    public void AClassifierTrainsReopensAndKeepsItsRowsApart()
    {
        var dnc = NewDnc(NeuralNetworkTaskType.MultiClassClassification);
        var batch = new Tensor<double>(new[] { 0.4, -0.7, 0.2, 0.9, -0.3, 0.8, 0.5, -0.1 }, new[] { 2, 4 });
        var labels = new Tensor<double>(new[] { 1.0, 0, 0, 0, 0, 1.0 }, new[] { 2, 3 });
        dnc.Predict(batch);
        NetworkFaultChecks.AssertEveryLayerTrains(dnc, () =>
        {
            for (int step = 0; step < 3; step++) dnc.Train(batch, labels);
        });

        double[] output = dnc.Predict(batch).ToArray();
        Assert.Equal(1.0, output.Take(3).Sum(), 10);
        Assert.Equal(1.0, output.Skip(3).Sum(), 10);
        NetworkFaultChecks.AssertBatchEqualsRows(dnc.Predict, batch);
        NetworkFaultChecks.AssertReopensIdentically(dnc, NewDnc(NeuralNetworkTaskType.MultiClassClassification), batch);
    }
}
