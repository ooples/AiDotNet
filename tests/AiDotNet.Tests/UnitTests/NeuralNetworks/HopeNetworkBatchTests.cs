using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// HopeNetwork could not answer a batch, carried one example's recurrent state into the next while training, trained
/// without the context flow it answers with, and ignored the declared output width.
/// </summary>
public class HopeNetworkBatchTests
{
    private const int Features = 3, Classes = 2;

    private static HopeNetwork<double> NewNetwork() =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputSize: Features, outputSize: Classes),
            options: new HopeNetworkOptions { HiddenDim = 8, NumCMSLevels = 1, NumRecurrentLayers = 1, InContextLearningLevels = 2 });

    private static Tensor<double> Batch() =>
        new(new[] { 0.4, -0.7, 0.2, 0.9, 0.3, -0.8, -0.5, 0.1, 0.6, -0.2, -0.9, 0.7 }, new[] { 4, Features });

    private static Tensor<double> Labels() =>
        new(new[] { 1.0, 0, 0, 1, 1, 0, 0, 1 }, new[] { 4, Classes });

    [Fact]
    public void ABatchGivesWhatItsRowsGive()
    {
        var network = NewNetwork();
        Assert.Equal(new[] { 4, Classes }, network.Predict(Batch()).Shape.ToArray());
        NetworkFaultChecks.AssertBatchEqualsRows(network.Predict, Batch());
    }

    [Fact]
    public void TrainingRunsTheNetworkThatAnswers()
    {
        var network = NewNetwork();
        double[] answer = network.Predict(Batch()).ToArray();
        NetworkFaultChecks.AssertClose(answer, network.ForwardForTraining(Batch()).ToArray(), 1e-12, "training forward");
    }

    [Fact]
    public void ABatchOfSequencesKeepsItsSequencesApart()
    {
        var network = NewNetwork();
        var sequences = new Tensor<double>(Batch().ToArray(), new[] { 2, 2, Features });
        Assert.Equal(new[] { 2, 2, Classes }, network.Predict(sequences).Shape.ToArray());
        NetworkFaultChecks.AssertBatchEqualsRows(network.Predict, sequences);
    }

    [Fact]
    public void EveryLayerTrainsAndAReopenedNetworkAnswersTheSame()
    {
        var network = NewNetwork();
        NetworkFaultChecks.AssertEveryLayerTrains(network, () =>
        {
            for (int step = 0; step < 5; step++) network.Train(Batch(), Labels());
        });
        NetworkFaultChecks.AssertReopensIdentically(network, NewNetwork(), Batch());
    }

    [Fact]
    public void TrainingAdaptsTheMetaStateAndTheAnswerUsesIt()
    {
        var network = NewNetwork();
        Assert.All((network.GetMetaState() ?? throw new InvalidOperationException("no meta-state")).ToArray(), m => Assert.Equal(0.0, m));
        network.Train(Batch(), Labels());
        double[] first = (network.GetMetaState() ?? throw new InvalidOperationException("no meta-state")).ToArray();
        Assert.Contains(first, m => m != 0);
        network.Train(Batch(), Labels());
        double[] second = (network.GetMetaState() ?? throw new InvalidOperationException("no meta-state")).ToArray();
        Assert.NotEqual(first, second);
        Assert.Equal(2, network.AdaptationStep);

        // The meta-state modulates the input, in training as in an answer, and a prediction does not change it.
        double[] answer = network.Predict(Batch()).ToArray();
        NetworkFaultChecks.AssertClose(answer, network.ForwardForTraining(Batch()).ToArray(), 1e-12, "training forward");
        Assert.Equal(second, (network.GetMetaState() ?? throw new InvalidOperationException("no meta-state")).ToArray());
        network.SetSelfModificationRate(0);
        Assert.NotEqual(answer, network.Predict(Batch()).ToArray());
    }

    [Fact]
    public void AnAddedOutputLayerReplacesTheOneOfTheArchitecture()
    {
        var network = NewNetwork();
        int layers = network.Layers.Count;
        network.AddOutputLayer(5);
        Assert.Equal(layers, network.Layers.Count);
        Assert.Equal(new[] { 4, 5 }, network.Predict(Batch()).Shape.ToArray());
    }
}
