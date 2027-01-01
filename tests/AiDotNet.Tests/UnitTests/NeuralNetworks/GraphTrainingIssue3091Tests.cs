using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3091 graph training. Setup from the issue: 6 nodes, edges 0-1 1-2 2-3 3-0 1-3 4-5,
/// x[i] = sin(0.3 + 0.7548776662466927 i) as [6, 5], one-hot labels for class (2i + 1) mod 3.
/// </summary>
public class GraphTrainingIssue3091Tests
{
    private static readonly (int A, int B)[] Edges = { (0, 1), (1, 2), (2, 3), (3, 0), (1, 3), (4, 5) };

    private static NeuralNetworkArchitecture<double> Arch() => new(InputType.OneDimensional,
        NeuralNetworkTaskType.MultiClassClassification, inputSize: 5, outputSize: 3);

    private static Tensor<double> Features() => new(new[] { 6, 5 },
        new Vector<double>(Enumerable.Range(0, 30).Select(i => Math.Sin(0.3 + (0.7548776662466927 * i))).ToArray()));

    private static Tensor<double> Labels()
    {
        var y = new Tensor<double>(new[] { 6, 3 });
        for (int i = 0; i < 6; i++) y[i, ((2 * i) + 1) % 3] = 1.0;
        return y;
    }

    private static Tensor<double> Adjacency()
    {
        var a = new Tensor<double>(new[] { 6, 6 });
        foreach (var (u, v) in Edges) { a[u, v] = 1.0; a[v, u] = 1.0; }
        return a;
    }

    [Fact]
    public void GraphSAGE_TrainOnGraph_IsTheTapeTrainingStep()
    {
        var x = Features();
        var y = Labels();
        var a = Adjacency();
        var viaTrainOnGraph = new GraphSAGENetwork<double>(Arch());
        var viaTrain = new GraphSAGENetwork<double>(Arch());
        viaTrain.SetParameters(viaTrainOnGraph.GetParameters());

        viaTrainOnGraph.TrainOnGraph(x, a, y, epochs: 1);
        viaTrain.SetAdjacencyMatrix(a);
        viaTrain.Train(x, y);

        var p1 = viaTrainOnGraph.GetParameters().ToArray();
        var p2 = viaTrain.GetParameters().ToArray();
        Assert.Equal(p2.Length, p1.Length);
        for (int i = 0; i < p1.Length; i++) Assert.Equal(p2[i], p1[i], 12);
    }

    [Fact]
    public void GraphSAGE_MaskedTraining_WrapsTheActiveLoss()
    {
        // After SetLossFunction, an all-true mask must train the same objective as no mask. The mask used to wrap the
        // constructor's MSE instead of the configured loss.
        var x = Features();
        var y = Labels();
        var a = Adjacency();
        var unmasked = new GraphSAGENetwork<double>(Arch());
        var masked = new GraphSAGENetwork<double>(Arch());
        masked.SetParameters(unmasked.GetParameters());
        unmasked.SetLossFunction(new AiDotNet.LossFunctions.MeanAbsoluteErrorLoss<double>());
        masked.SetLossFunction(new AiDotNet.LossFunctions.MeanAbsoluteErrorLoss<double>());

        unmasked.TrainOnGraph(x, a, y, epochs: 1);
        masked.TrainOnGraph(x, a, y, trainMask: Enumerable.Repeat(true, 6).ToArray(), epochs: 1);

        var p1 = unmasked.GetParameters().ToArray();
        var p2 = masked.GetParameters().ToArray();
        for (int i = 0; i < p1.Length; i++) Assert.Equal(p1[i], p2[i], 12);
    }

    [Fact]
    public void GraphSAGE_MiniBatch_ScoresOnlyTheTargetRowsOfTheSampledSubgraph()
    {
        // Targets 0 and 4 sample neighbours 1, 3 and 5, so the subgraph forward predicts five rows for two labels; the
        // loss used to compare all five prediction rows with the two target label rows.
        var x = Features();
        var y = Labels();
        var a = Adjacency();
        var model = new GraphSAGENetwork<double>(Arch(), options: new GraphSAGEOptions { LearningRate = 0.05 });
        model.SetLossFunction(new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>());
        double TargetLoss()
        {
            model.SetAdjacencyMatrix(a);
            var prediction = model.Predict(x);
            double total = 0;
            foreach (int node in new[] { 0, 4 })
                for (int c = 0; c < 3; c++)
                {
                    double d = prediction[node, c] - y[node, c];
                    total += d * d;
                }
            return total;
        }

        double before = TargetLoss();
        model.TrainMiniBatch(x, a, y, new[] { 0, 4 }, batchSize: 2, epochs: 30);
        double after = TargetLoss();

        Assert.All(model.GetParameters().ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.True(after < before, $"target-node loss {before} -> {after}");
    }

    [Fact]
    public void GIN_LearnedEpsilon_IsATrainableParameterAndTrains()
    {
        var gin = new GraphIsomorphismNetwork<double>(Arch());
        var ginLayers = gin.Layers.OfType<GraphIsomorphismLayer<double>>().ToList();
        Assert.NotEmpty(ginLayers);
        var epsilons = ginLayers.Select(l => l.GetTrainableParameters()[^1]).ToList();
        Assert.All(epsilons, e => Assert.Equal(1, e.Length));
        Assert.All(epsilons, e => Assert.Equal(0.0, e[0]));

        gin.TrainOnGraph(Features(), Adjacency(), Labels(), epochs: 1);

        // Torch GIN-eps (Adam lr 0.01) moves every epsilon on the first step; they stayed at 0.0 before the fix.
        Assert.All(ginLayers, l => Assert.True(Math.Abs(l.GetTrainableParameters()[^1][0]) > 1e-6));
    }

    [Fact]
    public void GIN_CommittedPlan_RefusesAnotherTrainingMask()
    {
        // A compiled plan replays the masked loss it was traced with, so a second mask (or none) would keep the first split.
        var first = new[] { true, true, true, false, false, false };
        var gin = new GraphIsomorphismNetwork<double>(Arch());
        gin.TrainOnGraph(Features(), Adjacency(), Labels(), trainMask: first, epochs: 2);
        // The same mask again replays the plan it was traced with.
        gin.TrainOnGraph(Features(), Adjacency(), Labels(), trainMask: (bool[])first.Clone(), epochs: 1);
        if (!gin.FusedSession.IsCommitted) return;

        Assert.Throws<InvalidOperationException>(() =>
            gin.TrainOnGraph(Features(), Adjacency(), Labels(), trainMask: first.Select(b => !b).ToArray(), epochs: 1));
        Assert.Throws<InvalidOperationException>(() => gin.TrainOnGraph(Features(), Adjacency(), Labels(), epochs: 1));
    }

    [Fact]
    public void GIN_HiddenBatchNormalization_IsSizedToTheHiddenWidth()
    {
        var gin = new GraphIsomorphismNetwork<double>(Arch());
        var norms = gin.Layers.OfType<BatchNormalizationLayer<double>>().ToList();
        Assert.NotEmpty(norms);
        Assert.All(norms, n => Assert.Equal(gin.MlpHiddenDim, n.GetInputShape()[0]));
    }

    [Fact]
    public void GraphLayerFactories_RejectANonPositiveDepth()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            AiDotNet.Helpers.LayerHelper<double>.CreateDefaultGraphIsomorphismLayers(Arch(), numLayers: 0).ToList());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            AiDotNet.Helpers.LayerHelper<double>.CreateDefaultNodeClassificationLayers(Arch(), numLayers: 0).ToList());
    }

    [Fact]
    public void GIN_FixedEpsilon_IsNotAParameter()
    {
        var learned = new GraphIsomorphismLayer<double>(5, 4, learnEpsilon: true);
        var fixedEps = new GraphIsomorphismLayer<double>(5, 4, learnEpsilon: false);
        Assert.Equal(fixedEps.ParameterCount + 1, learned.ParameterCount);
    }

    [Fact]
    public void GCN_FirstLayerL2_RegularizesOnlyTheFirstWeightTensor()
    {
        const double strength = 5e-4;
        var gcn = new GraphNeuralNetwork<double>(Arch(), graphConvolutionalActivation: (AiDotNet.Interfaces.IActivationFunction<double>?)null, options: new GraphNeuralNetworkOptions
        {
            DropoutRate = 0.0, NodeFeatureSize = 5, NumClasses = 3, L2Regularization = strength,
        });
        var field = typeof(GraphNeuralNetwork<double>).GetField("_optimizer", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingFieldException("_optimizer");
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(field.GetValue(gcn));
        var regularization = optimizer.ActiveRegularization;

        var convs = gcn.Layers.OfType<GraphConvolutionalLayer<double>>().ToList();
        Assert.True(convs.Count >= 2);
        var tensors = convs.SelectMany(c => c.GetTrainableParameters()).ToList();

        // The training steps call the regularizer once per parameter tensor the network does not exempt.
        var exempt = gcn.DecayExcludedParameters(optimizer);
        foreach (var theta in tensors)
        {
            var gradient = new Tensor<double>(theta.Shape.ToArray(),
                new Vector<double>(Enumerable.Range(0, theta.Length).Select(i => Math.Cos(i)).ToArray()));
            var regularized = (exempt.Contains(theta) ? gradient : regularization.Regularize(gradient, theta)).ToArray();
            var g = gradient.ToArray();
            var w = theta.ToArray();
            bool isW1 = ReferenceEquals(theta, tensors[0]);
            for (int i = 0; i < g.Length; i++)
                Assert.Equal(isW1 ? g[i] + (strength * w[i]) : g[i], regularized[i], 15);
        }
    }
}
