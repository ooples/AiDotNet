using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The write layer computed its attention over the memory and dropped it, so its query and key weights never trained and
/// the memory never reached its output.
/// </summary>
public class MemoryWriteAddressingTests
{
    private const int Vocabulary = 10, Answers = 4;

    private static MemoryNetwork<double> NewNetwork() =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: Vocabulary, outputSize: Answers), memorySize: 6, embeddingSize: 8);

    private static Tensor<double> Questions() =>
        new(new double[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 }, new[] { 3, 3 });

    private static Tensor<double> Labels() =>
        new(new double[] { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 }, new[] { 3, Answers });

    [Fact]
    public void EveryWeightOfTheMemoryLayersTrains()
    {
        var network = NewNetwork();
        network.Predict(Questions());
        var layers = network.Layers.OfType<LayerBase<double>>()
            .Where(layer => layer is MemoryReadLayer<double> || layer is MemoryWriteLayer<double>).ToList();
        Assert.Equal(2, layers.Count);
        var before = layers.Select(layer => layer.GetTrainableParameters().Select(p => p.ToArray()).ToList()).ToList();

        for (int step = 0; step < 5; step++) network.Train(Questions(), Labels());

        for (int l = 0; l < layers.Count; l++)
        {
            var after = layers[l].GetTrainableParameters();
            Assert.Equal(before[l].Count, after.Count);
            for (int p = 0; p < after.Count; p++)
                Assert.False(before[l][p].SequenceEqual(after[p].ToArray()),
                    $"{layers[l].GetType().Name}: parameter {p} never trained.");
        }
    }

    [Fact]
    public void WithoutAMemoryEveryRowGetsItsOwnAnswer()
    {
        // With no memory supplied the layer starts from an empty one. A slot per row made each row's share of the
        // readout 1 / batch, so the same row answered differently alone and in a batch.
        var layer = new MemoryWriteLayer<double>(2, (AiDotNet.Interfaces.IActivationFunction<double>?)null);
        var batch = new Tensor<double>(new[] { 0.5, -1.0, 2.0, 1.5, 0.25, -0.75, -2.0, 1.0, 0.5 }, new[] { 3, 3 });
        // The path without a memory is the traced forward that activation inspection and the layer chain call.
        var traced = typeof(MemoryWriteLayer<double>).GetMethod("ForwardTraced", BindingFlags.NonPublic | BindingFlags.Instance,
                null, new[] { typeof(Tensor<double>) }, null)
            ?? throw new InvalidOperationException("MemoryWriteLayer has no ForwardTraced(input).");
        NetworkFaultChecks.AssertBatchEqualsRows(
            input => Assert.IsType<Tensor<double>>(traced.Invoke(layer, new object[] { input })), batch, 1e-12);
    }

    [Fact]
    public void TheMemoryReachesTheOutput()
    {
        var layer = new MemoryWriteLayer<double>(2, (AiDotNet.Interfaces.IActivationFunction<double>?)null);
        var input = new Tensor<double>(new[] { 0.5, -1.0, 2.0 }, new[] { 1, 3 });
        double[] first = layer.Forward(input, new Tensor<double>(new[] { 1.0, 0.0, 0.0, 1.0 }, new[] { 2, 2 })).ToArray();
        double[] second = layer.Forward(input, new Tensor<double>(new[] { 3.0, 0.0, 0.0, -2.0 }, new[] { 2, 2 })).ToArray();
        Assert.False(first.SequenceEqual(second));
    }

    /// <summary>The output must equal the write and read carried out literally on one row's own copy of the memory.</summary>
    [Fact]
    public void TheOutputIsTheWrittenMemoryReadBack()
    {
        var layer = new MemoryWriteLayer<double>(2, (AiDotNet.Interfaces.IActivationFunction<double>?)null);
        double[] x = { 0.5, -1.0, 2.0 };
        double[,] memory = { { 1.0, 0.5 }, { -0.5, 2.0 } };
        var input = new Tensor<double>(x, new[] { 1, 3 });
        double[] actual = layer.Forward(input, new Tensor<double>(new[] { 1.0, 0.5, -0.5, 2.0 }, new[] { 2, 2 })).ToArray();

        double[] Weights(string field) => Assert.IsType<Tensor<double>>(
            typeof(MemoryWriteLayer<double>).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(layer)).ToArray();
        double[] Project(string field)
        {
            double[] weights = Weights(field);
            return new[] { 0, 1 }.Select(c => Enumerable.Range(0, 3).Sum(i => x[i] * weights[i * 2 + c])).ToArray();
        }

        double[] query = Project("_queryWeights"), key = Project("_keyWeights"), value = Project("_valueWeights");
        double[] outputWeights = Weights("_outputWeights"), bias = Weights("_outputBias");
        double[] Attend(double[] q, double[,] m)
        {
            double[] scores = { (q[0] * m[0, 0] + q[1] * m[0, 1]) / Math.Sqrt(2), (q[0] * m[1, 0] + q[1] * m[1, 1]) / Math.Sqrt(2) };
            double total = Math.Exp(scores[0]) + Math.Exp(scores[1]);
            return new[] { Math.Exp(scores[0]) / total, Math.Exp(scores[1]) / total };
        }

        double[] write = Attend(query, memory);
        var written = new double[2, 2];
        for (int slot = 0; slot < 2; slot++)
            for (int c = 0; c < 2; c++) written[slot, c] = memory[slot, c] + write[slot] * value[c];
        double[] read = Attend(key, written);
        double[] sum = new double[2];
        for (int c = 0; c < 2; c++) sum[c] = value[c] + read[0] * written[0, c] + read[1] * written[1, c];
        double[] expected = new double[2];
        for (int c = 0; c < 2; c++) expected[c] = sum[0] * outputWeights[c] + sum[1] * outputWeights[2 + c] + bias[c];

        NetworkFaultChecks.AssertClose(expected, actual, 1e-10, "output");
    }

    [Fact]
    public void ABatchGivesWhatItsRowsGiveAndAReopenedNetworkTheSame()
    {
        var network = NewNetwork();
        for (int step = 0; step < 3; step++) network.Train(Questions(), Labels());
        NetworkFaultChecks.AssertBatchEqualsRows(network.Predict, Questions());
        NetworkFaultChecks.AssertReopensIdentically(network, NewNetwork(), Questions());
    }

    /// <summary>Its write layer holds weights that never trained and never reached an answer.</summary>
    [Fact]
    public void AFileFromBeforeTheRepairIsRefused()
    {
        var network = NewNetwork();
        network.Predict(Questions());
        var fresh = NewNetwork();
        fresh.Predict(Questions());
        NetworkFaultChecks.AssertRefusesAFileWithout("MemoryNetwork.$memoryWrite", network, fresh);
    }
}
