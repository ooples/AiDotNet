using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tasks.Graph;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Issue #3005 items 1-2 (graph classification readout head, attentional pooling) and issue #3003 items 6-8
/// (GraphAttentionLayer.SetEdges, HopeNetwork deserialization, DifferentiableNeuralComputer batches).
/// </summary>
public class GraphMemoryNetworkCorrectnessIssue3003And3005Tests
{
    private const int Nodes = 5;
    private const int InFeatures = 3;
    private const int Hidden = 4;
    private const int Embedding = 6;
    private const int Classes = 3;

    private static double[] Cos(int count, double scale, double freq, double phase)
    {
        var v = new double[count];
        for (int k = 0; k < count; k++) v[k] = scale * Math.Cos(freq * k + phase);
        return v;
    }

    private static double[] Sin(int count, double scale, double freq, double phase)
    {
        var v = new double[count];
        for (int k = 0; k < count; k++) v[k] = scale * Math.Sin(freq * k + phase);
        return v;
    }

    private static Vector<double> Params(double[] weights, double[] bias)
    {
        var all = new double[weights.Length + bias.Length];
        Array.Copy(weights, all, weights.Length);
        Array.Copy(bias, 0, all, weights.Length, bias.Length);
        return new Vector<double>(all);
    }

    /// <summary>5-node ring with self-loops, symmetrically normalized: every degree is 3, so A_hat = (A + I) / 3.</summary>
    private static Tensor<double> RingAdjacency()
    {
        var a = new Tensor<double>([Nodes, Nodes]);
        for (int i = 0; i < Nodes; i++)
        {
            a[i, i] = 1.0 / 3.0;
            a[i, (i + 1) % Nodes] = 1.0 / 3.0;
            a[(i + 1) % Nodes, i] = 1.0 / 3.0;
        }
        return a;
    }

    private static Tensor<double> NodeFeatures()
    {
        var x = new Tensor<double>([Nodes, InFeatures]);
        for (int i = 0; i < Nodes; i++)
            for (int f = 0; f < InFeatures; f++)
                x[i, f] = Math.Sin(0.37 * (i * InFeatures + f) + 0.1);
        return x;
    }

    private static GraphClassificationModel<double> BuildGraphClassifier(GraphPooling pooling)
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InFeatures,
            outputSize: Classes);
        var model = new GraphClassificationModel<double>(arch, options: new GraphClassificationOptions
        {
            HiddenDim = Hidden, EmbeddingDim = Embedding, NumGnnLayers = 2, DropoutRate = 0.0, PoolingType = pooling,
        });
        model.SetAdjacencyMatrix(RingAdjacency());
        // Resolve the lazily shaped readout layers, then install the reference weights.
        model.Predict(NodeFeatures());

        // Layers: GCN(3->4), ReLU, GCN(4->6), [gate Dense(6->1)], head Dense(6->3). Weights are [in, out] row-major.
        var layers = model.Layers;
        layers[0].SetParameters(Params(Cos(InFeatures * Hidden, 1.2, 0.53, 0.2), Sin(Hidden, 0.05, 0.71, 0.3)));
        layers[2].SetParameters(Params(Cos(Hidden * Embedding, 1.5, 0.47, 1.1), Sin(Embedding, 0.05, 0.61, 0.9)));
        if (pooling == GraphPooling.Attention)
        {
            Assert.Equal(5, layers.Count);
            layers[3].SetParameters(Params(Cos(Embedding, 3.0, 0.83, 0.4), new[] { 0.07 }));
        }
        else
        {
            Assert.Equal(4, layers.Count);
        }

        layers[layers.Count - 1].SetParameters(Params(Cos(Embedding * Classes, 1.0, 0.29, 0.7), Sin(Classes, 0.02, 1.3, 0.5)));
        return model;
    }

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual.GetFlat(i)) <= tolerance,
                $"index {i}: expected {expected[i]:R}, got {actual.GetFlat(i):R}");
    }

    // Reference: scratchpad script graph_readout_ref.py, PyTorch Geometric 2.8.1 in float64:
    // GCNConv(normalize=False, add_self_loops=False) x2 with ReLU between, global_mean_pool, Linear(6, 3).
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GraphClassification_MeanPooling_HasLinearHeadToNumClasses_MatchesPyG()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = BuildGraphClassifier(GraphPooling.Mean);
        var logits = model.Predict(NodeFeatures());

        Assert.Equal(new[] { 1, Classes }, logits.Shape.ToArray());
        AssertClose(new[] { 0.1633666547511557, 0.13363284974016093, 0.06583184781236644 }, logits, 1e-12);
    }

    // Reference: same script, AttentionalAggregation(gate_nn=Linear(6, 1)) in place of global_mean_pool.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GraphClassification_AttentionPooling_IsGatedSoftmaxReadout_MatchesPyG()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = BuildGraphClassifier(GraphPooling.Attention);
        var logits = model.Predict(NodeFeatures());

        Assert.Equal(new[] { 1, Classes }, logits.Shape.ToArray());
        AssertClose(new[] { 0.20997420508971648, 0.15868962868785721, 0.06724530740721653 }, logits, 1e-12);
    }

    [Theory(Timeout = 120000)]
    [InlineData(GraphPooling.Mean)]
    [InlineData(GraphPooling.Attention)]
    public async System.Threading.Tasks.Task GraphClassification_TrainingForward_RunsTheReadoutTopology(GraphPooling pooling)
    {
        await System.Threading.Tasks.Task.Yield();
        // The training forward pools the node embeddings (through the gate for attention) before the head, exactly as
        // Predict does; chaining the layers in order would hand the head node rows or the gate's one-column scores.
        var model = BuildGraphClassifier(pooling);
        var head = model.Layers[model.Layers.Count - 1];
        var headBefore = head.GetParameters();
        var expected = model.Predict(NodeFeatures());

        model.SetTrainingMode(true);
        var training = model.ForwardForTraining(NodeFeatures());
        model.SetTrainingMode(false);

        Assert.Equal(expected.Shape.ToArray(), training.Shape.ToArray());
        AssertClose(expected.ToArray(), training, 1e-12);
        var headAfter = head.GetParameters();
        Assert.Equal(headBefore.Length, headAfter.Length);
        for (int i = 0; i < headBefore.Length; i++) Assert.Equal(headBefore[i], headAfter[i]);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GraphClassification_AttentionPooling_TrainsTheGate()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = BuildGraphClassifier(GraphPooling.Attention);
        var gateBefore = model.Layers[3].GetParameters();
        var target = new Tensor<double>([1, Classes]);
        target[0, 1] = 1.0;

        model.Train(NodeFeatures(), target);

        var gateAfter = model.Layers[3].GetParameters();
        double change = 0;
        for (int i = 0; i < gateBefore.Length; i++) change += Math.Abs(gateAfter[i] - gateBefore[i]);
        Assert.True(change > 0, "the attention gate received no gradient");
    }

    // An asymmetric directed graph: edge (source j -> target i) is adjacency[i, j].
    private static readonly int[] EdgeSources = { 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 2 };
    private static readonly int[] EdgeTargets = { 0, 1, 2, 3, 4, 5, 1, 2, 0, 1, 3, 4, 5, 4 };

    private static Tensor<int> IntTensor(int[] values)
    {
        var t = new Tensor<int>([values.Length]);
        for (int i = 0; i < values.Length; i++) t[i] = values[i];
        return t;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task GraphAttentionLayer_SetEdges_EqualsDenseAdjacencyPath(bool batched)
    {
        await System.Threading.Tasks.Task.Yield();
        const int gatNodes = 6;
        var dense = new GraphAttentionLayer<double>(4, 3, numHeads: 2,
            activationFunction: new IdentityActivation<double>(), concatenateHeads: true);
        var sparse = new GraphAttentionLayer<double>(4, 3, numHeads: 2,
            activationFunction: new IdentityActivation<double>(), concatenateHeads: true);
        sparse.SetParameters(dense.GetParameters());
        dense.SetTrainingMode(false);
        sparse.SetTrainingMode(false);

        var adjacency = new Tensor<double>([gatNodes, gatNodes]);
        for (int e = 0; e < EdgeSources.Length; e++) adjacency[EdgeTargets[e], EdgeSources[e]] = 1.0;
        dense.SetAdjacencyMatrix(adjacency);
        sparse.SetEdges(IntTensor(EdgeSources), IntTensor(EdgeTargets));

        var input = batched ? new Tensor<double>([2, gatNodes, 4]) : new Tensor<double>([gatNodes, 4]);
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, Math.Sin(0.29 * i + 0.4));

        var expected = dense.Forward(input);
        var actual = sparse.Forward(input);

        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected.GetFlat(i) - actual.GetFlat(i)) <= 1e-12,
                $"index {i}: dense {expected.GetFlat(i):R}, edge list {actual.GetFlat(i):R}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GraphAttentionLayer_SetEdges_DropoutRouteWeighsRepeatedEdgesLikeTheKernel()
    {
        await System.Threading.Tasks.Task.Yield();
        // A repeated (source, target) pair is one softmax term per copy in the edge-list kernel. The training route
        // with dropout must weigh it the same way: with a vanishing dropout rate (nothing is dropped and the scale is
        // 1 to 1e-15) the two routes agree.
        const int gatNodes = 6;
        var sources = System.Linq.Enumerable.ToArray(System.Linq.Enumerable.Concat(EdgeSources, new[] { 0, 0, 3 }));
        var targets = System.Linq.Enumerable.ToArray(System.Linq.Enumerable.Concat(EdgeTargets, new[] { 1, 1, 4 }));
        var layer = new GraphAttentionLayer<double>(4, 3, numHeads: 2, dropoutRate: 1e-15,
            activationFunction: new IdentityActivation<double>(), concatenateHeads: true);
        layer.SetEdges(IntTensor(sources), IntTensor(targets));
        var input = new Tensor<double>([2, gatNodes, 4]);
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, Math.Sin(0.29 * i + 0.4));

        layer.SetTrainingMode(false);
        var kernel = layer.Forward(input);
        layer.SetTrainingMode(true);
        var dropoutRoute = layer.Forward(input);

        Assert.Equal(kernel.Shape.ToArray(), dropoutRoute.Shape.ToArray());
        for (int i = 0; i < kernel.Length; i++)
            Assert.True(Math.Abs(kernel.GetFlat(i) - dropoutRoute.GetFlat(i)) <= 1e-12,
                $"index {i}: kernel {kernel.GetFlat(i):R}, dropout route {dropoutRoute.GetFlat(i):R}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GraphAttentionLayer_SetEdges_AppliesAttentionDropoutInTraining()
    {
        await System.Threading.Tasks.Task.Yield();
        const int gatNodes = 6;
        var layer = new GraphAttentionLayer<double>(4, 3, numHeads: 2, dropoutRate: 0.5,
            activationFunction: new IdentityActivation<double>(), concatenateHeads: true);
        layer.SetEdges(IntTensor(EdgeSources), IntTensor(EdgeTargets));
        var input = new Tensor<double>([gatNodes, 4]);
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, Math.Sin(0.29 * i + 0.4));

        layer.SetTrainingMode(false);
        var inference = layer.Forward(input);
        layer.SetTrainingMode(true);
        var training = layer.Forward(input);

        Assert.Equal(inference.Shape.ToArray(), training.Shape.ToArray());
        double diff = 0;
        for (int i = 0; i < inference.Length; i++) diff += Math.Abs(inference.GetFlat(i) - training.GetFlat(i));
        Assert.True(diff > 1e-9, "the edge-list path ignored the attention dropout in training mode");
        for (int i = 0; i < training.Length; i++) Assert.False(double.IsNaN(training.GetFlat(i)));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GraphClassification_TrainOnTask_UpdatesParametersAndLowersLoss()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = BuildGraphClassifier(GraphPooling.Mean);
        var task = new GraphClassificationTask<double>();
        var labels = new Tensor<double>([2, Classes]);
        for (int g = 0; g < 2; g++)
        {
            var x = NodeFeatures();
            for (int i = 0; i < x.Length; i++) x.SetFlat(i, g == 0 ? x.GetFlat(i) : -x.GetFlat(i));
            task.TrainGraphs.Add(new GraphData<double> { NodeFeatures = x, AdjacencyMatrix = RingAdjacency() });
            labels[g, g == 0 ? 0 : 2] = 1.0;
        }
        task.TrainLabels = labels;

        var before = model.GetParameters();
        var history = model.TrainOnTask(task, epochs: 30);
        var after = model.GetParameters();

        double change = 0;
        for (int i = 0; i < before.Length; i++) change += Math.Abs(after[i] - before[i]);
        Assert.True(change > 0, "TrainOnTask did not update any parameter");
        var losses = history["train_loss"];
        Assert.True(losses[losses.Count - 1] < losses[0],
            $"training loss did not decrease: first {losses[0]:R}, last {losses[losses.Count - 1]:R}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task HopeNetwork_DefaultOptions_RoundTripsThroughSerialize()
    {
        await System.Threading.Tasks.Task.Yield();
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, inputSize: 16, outputSize: 4);
        var original = new HopeNetwork<double>(arch);
        var bytes = original.Serialize();

        var restored = new HopeNetwork<double>(arch);
        restored.Deserialize(bytes);

        var expected = original.GetParameters();
        var actual = restored.GetParameters();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i]);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task HopeNetwork_Deserialized_PredictsLikeTheOriginal()
    {
        // The first CMS block reads the 16-wide input. The construction probe used to feed it a hiddenDim-wide
        // (256) tensor, so the block was sized for 256 inputs, the first Predict re-sized it to 16, and a
        // deserialized copy (sized 256 by the same probe) rejected the saved [16, 256] weights on its Predict.
        await System.Threading.Tasks.Task.Yield();
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, inputSize: 16, outputSize: 4);
        var original = new HopeNetwork<double>(arch);
        original.SetTrainingMode(false);
        var input = Row(3, width: 16);
        var expected = original.Predict(input);

        var restored = new HopeNetwork<double>(arch);
        restored.Deserialize(original.Serialize());
        restored.SetTrainingMode(false);
        var actual = restored.Predict(input);

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected.GetFlat(i), actual.GetFlat(i));
    }

    private static DifferentiableNeuralComputer<double> BuildDnc()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2);
        return new DifferentiableNeuralComputer<double>(arch, memorySize: 6, memoryWordSize: 4, controllerSize: 8,
            readHeads: 2, activationFunction: (IActivationFunction<double>?)null);
    }

    private static Tensor<double> Row(int seed, int width = 4)
    {
        var t = new Tensor<double>([1, width]);
        for (int i = 0; i < width; i++) t[0, i] = Math.Sin(0.61 * (seed * width + i) + 0.2);
        return t;
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DifferentiableNeuralComputer_Batch_GivesOneIndependentOutputPerRow()
    {
        await System.Threading.Tasks.Task.Yield();
        var dnc = BuildDnc();
        var a = dnc.Predict(Row(0));
        var b = dnc.Predict(Row(1));

        var batch = new Tensor<double>([2, 4]);
        for (int i = 0; i < 4; i++)
        {
            batch[0, i] = Row(0)[0, i];
            batch[1, i] = Row(1)[0, i];
        }

        var both = dnc.Predict(batch);

        Assert.Equal(new[] { 1, 2 }, a.Shape.ToArray());
        Assert.Equal(new[] { 2, 2 }, both.Shape.ToArray());
        for (int j = 0; j < 2; j++)
        {
            Assert.Equal(a[0, j], both[0, j], 14);
            Assert.Equal(b[0, j], both[1, j], 14);
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DifferentiableNeuralComputer_SingletonSequence_KeepsItsSequenceAxis()
    {
        await System.Threading.Tasks.Task.Yield();
        var dnc = BuildDnc();
        var row = Row(0);
        var sequence = new Tensor<double>([1, 1, 4]);
        for (int i = 0; i < 4; i++) sequence[0, 0, i] = row[0, i];

        var expected = dnc.Predict(row);
        var output = dnc.ForwardForTraining(sequence);

        // [batch, steps, features] in, [batch, steps, outputSize] out, even for one step of one sequence.
        Assert.Equal(new[] { 1, 1, 2 }, output.Shape.ToArray());
        for (int j = 0; j < 2; j++) Assert.Equal(expected[0, j], output[0, 0, j], 12);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DifferentiableNeuralComputer_OneFeaturePerStep_AcceptsSequenceBatches()
    {
        await System.Threading.Tasks.Task.Yield();
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 1, outputSize: 2);
        var dnc = new DifferentiableNeuralComputer<double>(arch, memorySize: 6, memoryWordSize: 4, controllerSize: 8,
            readHeads: 2, activationFunction: (IActivationFunction<double>?)null);

        var sequences = new Tensor<double>([2, 3, 1]);
        for (int i = 0; i < sequences.Length; i++) sequences[i / 3, i % 3, 0] = Math.Sin(0.7 * i);
        Assert.Equal(new[] { 2, 3, 2 }, dnc.Predict(sequences).Shape.ToArray());

        // [batch, 1] is a batch of one-step examples, not one sequence.
        var batch = new Tensor<double>([2, 1]);
        batch[0, 0] = 0.3;
        batch[1, 0] = -0.4;
        Assert.Equal(new[] { 2, 2 }, dnc.Predict(batch).Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DifferentiableNeuralComputer_TrainingSequence_BackpropagatesThroughTime()
    {
        await System.Threading.Tasks.Task.Yield();
        var dnc = BuildDnc();
        var input = new Tensor<double>([1, 2, 4]);
        for (int t = 0; t < 2; t++)
            for (int i = 0; i < 4; i++)
                input[0, t, i] = Row(t)[0, i];

        // A loss on the SECOND output only. Step 0's input reaches it solely through the carried controller state,
        // memory and read vectors, so its gradient is zero exactly when that state is detached between timesteps.
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>())
        {
            var output = dnc.ForwardForTraining(input);
            var second = engine.TensorSlice(output, new[] { 0, 1, 0 }, new[] { 1, 1, 2 });
            var loss = engine.ReduceSum(second, new[] { 0, 1, 2 }, keepDims: false);
            grads = tape.ComputeGradients(loss, sources: new[] { input });
        }

        Assert.True(grads.TryGetValue(input, out var gradient), "no gradient reached the input");
        double firstStep = 0;
        for (int i = 0; i < 4; i++) firstStep += Math.Abs(gradient[0, 0, i]);
        Assert.True(firstStep > 1e-10, $"d loss(step 1) / d input(step 0) = {firstStep}: the carried state was detached");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DifferentiableNeuralComputer_SequenceBatch_CarriesMemoryWithinEachSequenceOnly()
    {
        await System.Threading.Tasks.Task.Yield();
        var dnc = BuildDnc();
        var steps = new List<Tensor<double>> { Row(0), Row(1), Row(2) };
        var expected = dnc.ProcessSequence(steps);

        // Two sequences of three steps; the second is the first again, so it must not see the first's memory.
        var input = new Tensor<double>([2, 3, 4]);
        for (int s = 0; s < 2; s++)
            for (int t = 0; t < 3; t++)
                for (int i = 0; i < 4; i++)
                    input[s, t, i] = steps[t][0, i];

        var output = dnc.Predict(input);

        Assert.Equal(new[] { 2, 3, 2 }, output.Shape.ToArray());
        for (int s = 0; s < 2; s++)
            for (int t = 0; t < 3; t++)
                for (int j = 0; j < 2; j++)
                    Assert.Equal(expected[t][0, j], output[s, t, j], 14);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DifferentiableNeuralComputer_WrongInputWidth_Throws()
    {
        await System.Threading.Tasks.Task.Yield();
        var dnc = BuildDnc();
        Assert.Throws<ArgumentException>(() => dnc.Predict(Row(0, width: 8)));
    }
}
