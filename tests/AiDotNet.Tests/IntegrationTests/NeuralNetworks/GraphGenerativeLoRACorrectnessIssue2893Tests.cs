using System;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA.Adapters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Issue #2893: graph layers, graph / Delta / LoRETTA LoRA adapters and the default Autoencoder, checked against the
/// reference math (PyG-style empty-neighbourhood semantics, exact merge == forward, hand-computed contractions).
/// </summary>
public class GraphGenerativeLoRACorrectnessIssue2893Tests
{
    private const int Nodes = 5;
    private const int InFeatures = 3;
    private const int OutFeatures = 4;

    /// <summary>Path 0-1-2-3 with self-loops; node 4 has no edge at all (no self-loop).</summary>
    private static Tensor<double> PathGraphWithIsolatedNode()
    {
        var a = new Tensor<double>([Nodes, Nodes]);
        for (int i = 0; i < 4; i++)
        {
            a[i, i] = 1;
            if (i > 0) a[i, i - 1] = 1;
            if (i < 3) a[i, i + 1] = 1;
        }
        return a;
    }

    /// <summary>Path 0-1-2-3-4 with self-loops, every node connected.</summary>
    private static Tensor<double> ConnectedPathGraph()
    {
        var a = new Tensor<double>([Nodes, Nodes]);
        for (int i = 0; i < Nodes; i++)
        {
            a[i, i] = 1;
            if (i > 0) a[i, i - 1] = 1;
            if (i < Nodes - 1) a[i, i + 1] = 1;
        }
        return a;
    }

    private static Tensor<double> Features(int rows, int cols, double phase = 0.3)
    {
        var x = new Tensor<double>([rows, cols]);
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < cols; k++)
                x[i, k] = Math.Sin(1.3 * i + 0.7 * k + phase);
        return x;
    }

    private static double MaxAbsDiff(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Length, b.Length);
        var x = a.ToArray();
        var y = b.ToArray();
        double max = 0;
        for (int i = 0; i < x.Length; i++) max = Math.Max(max, Math.Abs(x[i] - y[i]));
        return max;
    }

    private static void Perturb(ILayer<double> layer, double amplitude)
    {
        var p = layer.GetParameters();
        var values = new double[p.Length];
        for (int i = 0; i < values.Length; i++)
            values[i] = p[i] + amplitude * Math.Sin(0.91 * i + 0.2);
        layer.SetParameters(new Vector<double>(values));
    }

    // ---------------------------------------------------------------- 1. GAT isolated node

    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(2, true)]
    public void GraphAttention_IsolatedNode_AggregatesNothing(int heads, bool concatenate)
    {
        var gat = new GraphAttentionLayer<double>(InFeatures, OutFeatures, numHeads: heads, alpha: 0.2,
            concatenateHeads: concatenate);
        gat.SetAdjacencyMatrix(PathGraphWithIsolatedNode());
        var x = Features(Nodes, InFeatures);
        var y = gat.Forward(x);

        // Changing any other node (or the isolated node itself: it has no self-loop) must not change node 4.
        var x2 = x.Clone();
        for (int i = 0; i < Nodes; i++)
            for (int k = 0; k < InFeatures; k++)
                x2[i, k] += 5;
        var y2 = gat.Forward(x2);

        int width = y.Shape[1];
        var bias = gat.GetParameters();
        for (int o = 0; o < width; o++)
        {
            Assert.Equal(y[4, o], y2[4, o], 12);
            // Empty neighbourhood -> zero aggregation -> output is the bias (identity activation).
            Assert.Equal(bias[bias.Length - width + o], y[4, o], 12);
        }
    }

    // ---------------------------------------------------------------- 2. GraphSAGE MaxPool isolated node

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GraphSAGE_MaxPool_IsolatedNode_IsSelfTermOnly(bool normalize)
    {
        var sage = new GraphSAGELayer<double>(InFeatures, OutFeatures, SAGEAggregatorType.MaxPool, normalize: normalize);
        sage.SetAdjacencyMatrix(PathGraphWithIsolatedNode());
        var x = Features(Nodes, InFeatures);
        var y = sage.Forward(x);

        // Parameters: self weights [in, out], neighbour weights [in, out], bias [out].
        var p = sage.GetParameters();
        int w = InFeatures * OutFeatures;
        var expected = new double[OutFeatures];
        double norm = 0;
        for (int o = 0; o < OutFeatures; o++)
        {
            double v = p[2 * w + o];
            for (int k = 0; k < InFeatures; k++) v += x[4, k] * p[k * OutFeatures + o];
            expected[o] = v;
            norm += v * v;
        }
        norm = Math.Sqrt(norm + 1e-12);
        for (int o = 0; o < OutFeatures; o++)
        {
            double reference = normalize ? expected[o] / norm : expected[o];
            Assert.Equal(reference, y[4, o], 9);
        }

        // A connected node still takes the element-wise max over its neighbours (node 0: neighbours 0 and 1).
        var expected0 = new double[OutFeatures];
        double norm0 = 0;
        for (int o = 0; o < OutFeatures; o++)
        {
            double v = p[2 * w + o];
            for (int k = 0; k < InFeatures; k++)
                v += x[0, k] * p[k * OutFeatures + o] + Math.Max(x[0, k], x[1, k]) * p[w + k * OutFeatures + o];
            expected0[o] = v;
            norm0 += v * v;
        }
        norm0 = Math.Sqrt(norm0 + 1e-12);
        for (int o = 0; o < OutFeatures; o++)
            Assert.Equal(normalize ? expected0[o] / norm0 : expected0[o], y[0, o], 9);
    }

    // ---------------------------------------------------------------- 3. graph LoRA merge == forward (GCN / SAGE)

    [Fact]
    public void GraphLoRA_OnGcn_ForwardIsPropagatedLowRankUpdate_AndMergeMatches()
    {
        var a = ConnectedPathGraph();
        var gcn = new GraphConvolutionalLayer<double>(InFeatures, OutFeatures, (IActivationFunction<double>?)null);
        gcn.SetAdjacencyMatrix(a);
        var adapter = new GraphConvolutionalLoRAAdapter<double>(gcn, 2, 4.0, true);
        adapter.SetAdjacencyMatrix(a);
        var x = Features(Nodes, InFeatures);

        // B = 0 at init: the adapter is the base layer.
        var baseOut = gcn.Forward(x);
        Assert.True(MaxAbsDiff(baseOut, adapter.Forward(x)) < 1e-12);

        Perturb(adapter, 0.3);
        var y = adapter.Forward(x);

        // Reference: Â X (W + s·A·B) + b = base(X) + Â (X ΔW).
        var delta = adapter.LoRALayer.MergeWeights();
        var basePost = gcn.Forward(x);
        double maxDelta = 0;
        for (int i = 0; i < Nodes; i++)
            for (int o = 0; o < OutFeatures; o++)
            {
                double prop = 0;
                for (int j = 0; j < Nodes; j++)
                {
                    if (a[i, j] == 0) continue;
                    double xd = 0;
                    for (int k = 0; k < InFeatures; k++) xd += x[j, k] * delta[k, o];
                    prop += a[i, j] * xd;
                }
                Assert.Equal(basePost[i, o] + prop, y[i, o], 9);
                maxDelta = Math.Max(maxDelta, Math.Abs(prop));
            }
        Assert.True(maxDelta > 1e-3, "the adapter delta should be non-trivial after perturbation");

        var merged = adapter.MergeToOriginalLayer();
        ((IGraphConvolutionLayer<double>)merged).SetAdjacencyMatrix(a);
        Assert.True(MaxAbsDiff(merged.Forward(x), y) < 1e-9);
    }

    [Theory]
    [InlineData(SAGEAggregatorType.Mean, true)]
    [InlineData(SAGEAggregatorType.MaxPool, false)]
    public void GraphLoRA_OnGraphSAGE_MergeMatchesForward(SAGEAggregatorType aggregator, bool normalize)
    {
        var a = ConnectedPathGraph();
        var sage = new GraphSAGELayer<double>(InFeatures, OutFeatures, aggregator, normalize);
        sage.SetAdjacencyMatrix(a);
        var adapter = new GraphConvolutionalLoRAAdapter<double>(sage, 2, 4.0, true);
        adapter.SetAdjacencyMatrix(a);
        var x = Features(Nodes, InFeatures);
        var baseOut = sage.Forward(x);

        Perturb(adapter, 0.3);
        var y = adapter.Forward(x);
        Assert.True(MaxAbsDiff(baseOut, y) > 1e-3);

        var merged = adapter.MergeToOriginalLayer();
        ((IGraphConvolutionLayer<double>)merged).SetAdjacencyMatrix(a);
        Assert.True(MaxAbsDiff(merged.Forward(x), y) < 1e-9);
    }

    // ---------------------------------------------------------------- 4. graph LoRA on GAT: dimensions + network

    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(2, true)]
    public void GraphLoRA_OnGat_UsesFeatureWidths_AndMergeMatchesForward(int heads, bool concatenate)
    {
        var a = ConnectedPathGraph();
        var gat = new GraphAttentionLayer<double>(InFeatures, OutFeatures, numHeads: heads, alpha: 0.2,
            concatenateHeads: concatenate);
        gat.SetAdjacencyMatrix(a);
        var adapter = new GraphConvolutionalLoRAAdapter<double>(gat, 2, 4.0, true);
        adapter.SetAdjacencyMatrix(a);

        // The low-rank factors span [inputFeatures, outputFeatures], not [inputFeatures, numHeads].
        var deltaShape = adapter.LoRALayer.MergeWeights();
        Assert.Equal(InFeatures, deltaShape.Rows);
        Assert.Equal(OutFeatures, deltaShape.Columns);

        var x = Features(Nodes, InFeatures);
        var baseOut = gat.Forward(x);
        Assert.True(MaxAbsDiff(baseOut, adapter.Forward(x)) < 1e-12);

        Perturb(adapter, 0.3);
        var y = adapter.Forward(x);
        Assert.Equal(baseOut.Shape, y.Shape);
        Assert.True(MaxAbsDiff(baseOut, y) > 1e-3);

        var merged = adapter.MergeToOriginalLayer();
        ((IGraphConvolutionLayer<double>)merged).SetAdjacencyMatrix(a);
        Assert.True(MaxAbsDiff(merged.Forward(x), y) < 1e-9);
    }

    [Fact]
    public void GraphAttentionNetwork_EnableLoRAFineTuning_InEvalMode_KeepsTheForwardDeterministicAndUnchanged()
    {
        // LoRA (Hu et al. 2021) starts with B = 0, so adding the adapters must not change the forward. A network in
        // eval mode must stay in eval mode: the adapters used to start in training mode and put the wrapped GAT
        // layers back into it, so attention dropout made two identical forwards differ.
        const int n = 12, features = 16, classes = 3;
        var network = new GraphAttentionNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: features, outputSize: classes));
        var adjacency = new Tensor<double>([n, n]);
        for (int i = 0; i < n; i++)
        {
            adjacency[i, i] = 1;
            adjacency[i, (i + 1) % n] = 1;
            adjacency[(i + 1) % n, i] = 1;
        }
        var x = Features(n, features);

        network.SetTrainingMode(false);
        var before = network.Forward(x, adjacency);
        network.EnableLoRAFineTuning();
        var first = network.Forward(x, adjacency);
        var second = network.Forward(x, adjacency);

        Assert.Equal(0.0, MaxAbsDiff(first, second));
        Assert.Equal(0.0, MaxAbsDiff(before, first));
    }

    [Fact]
    public void GraphAttentionNetwork_EnableLoRAFineTuning_DefaultRank_Trains()
    {
        const int n = 12, features = 16, classes = 3;
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: features, outputSize: classes);
        var network = new GraphAttentionNetwork<double>(arch);

        var adjacency = new Tensor<double>([n, n]);
        for (int i = 0; i < n; i++)
        {
            adjacency[i, i] = 1;
            adjacency[i, (i + 1) % n] = 1;
            adjacency[(i + 1) % n, i] = 1;
        }
        var x = Features(n, features);
        var labels = new Tensor<double>([n, classes]);
        for (int i = 0; i < n; i++) labels[i, i % classes] = 1;

        network.TrainOnGraph(x, adjacency, labels, epochs: 3);
        network.EnableLoRAFineTuning();
        Assert.True(network.IsLoRAEnabled);
        GraphConvolutionalLoRAAdapter<double>? found = null;
        foreach (var layer in network.Layers)
            if (layer is GraphConvolutionalLoRAAdapter<double> a) { found = a; break; }
        var adapter = found ?? throw new InvalidOperationException("no graph LoRA adapter");
        var beforeLoRA = adapter.LoRALayer.GetParameters().ToArray();
        var beforeBase = adapter.BaseLayer.GetParameters().ToArray();

        network.TrainOnGraph(x, adjacency, labels, epochs: 3);

        // The low-rank factors learn; the frozen base weights stay put.
        Assert.True(MaxAbsDiff(new Tensor<double>([beforeLoRA.Length], new Vector<double>(beforeLoRA)),
            new Tensor<double>([beforeLoRA.Length], adapter.LoRALayer.GetParameters())) > 0);
        Assert.Equal(beforeBase, adapter.BaseLayer.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(6)]
    public void GraphLoRA_OnGin_MergeMatchesForward(int mlpHidden)
    {
        var a = ConnectedPathGraph();
        var gin = new GraphIsomorphismLayer<double>(InFeatures, OutFeatures, mlpHiddenDim: mlpHidden);
        gin.SetAdjacencyMatrix(a);
        var adapter = new GraphConvolutionalLoRAAdapter<double>(gin, 2, 4.0, true);
        adapter.SetAdjacencyMatrix(a);
        var x = Features(Nodes, InFeatures);
        var baseOut = gin.Forward(x);
        Assert.True(MaxAbsDiff(baseOut, adapter.Forward(x)) < 1e-12);

        Perturb(adapter, 0.3);
        var y = adapter.Forward(x);
        Assert.True(MaxAbsDiff(baseOut, y) > 1e-3);

        var merged = adapter.MergeToOriginalLayer();
        ((IGraphConvolutionLayer<double>)merged).SetAdjacencyMatrix(a);
        Assert.True(MaxAbsDiff(merged.Forward(x), y) < 1e-9);
    }

    // ---------------------------------------------------------------- 5. DeltaLoRA forward

    [Theory]
    [InlineData(6, 5, 4)]
    [InlineData(6, 5, 0)]
    [InlineData(6, 6, 4)]
    public void DeltaLoRA_Forward_IsInputTimesDeltaWeights_ForBatchedAndNonSquare(int inSize, int outSize, int batch)
    {
        var dense = new DenseLayer<double>(outSize, (IActivationFunction<double>)new IdentityActivation<double>());
        dense.ResolveFromShape(new[] { inSize });
        var adapter = new DeltaLoRAAdapter<double>(dense, 2);
        Perturb(adapter, 0.3);

        // A non-zero accumulated delta [inputSize, outputSize].
        var field = typeof(DeltaLoRAAdapter<double>).GetField("_deltaWeights", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(field);
        var deltaWeights = (Tensor<double>?)field?.GetValue(adapter);
        Assert.NotNull(deltaWeights);
        var dw = deltaWeights ?? new Tensor<double>([inSize, outSize]);
        Assert.Equal(new[] { inSize, outSize }, dw.Shape.ToArray());
        for (int k = 0; k < inSize; k++)
            for (int o = 0; o < outSize; o++)
                dw[k, o] = 0.1 * Math.Cos(k + 2.0 * o);

        var x = batch == 0 ? new Tensor<double>([inSize]) : Features(batch, inSize);
        if (batch == 0)
            for (int k = 0; k < inSize; k++) x[k] = Math.Sin(0.5 * k + 0.1);

        var y = adapter.Forward(x);
        var baseOut = dense.Forward(x);
        var lora = adapter.LoRALayer.Forward(x);
        double scaling = adapter.DeltaScaling;

        int rows = batch == 0 ? 1 : batch;
        var yFlat = y.ToArray();
        var bFlat = baseOut.ToArray();
        var lFlat = lora.ToArray();
        var xFlat = x.ToArray();
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outSize; o++)
            {
                double d = 0;
                for (int k = 0; k < inSize; k++) d += xFlat[r * inSize + k] * dw[k, o];
                Assert.Equal(bFlat[r * outSize + o] + lFlat[r * outSize + o] + scaling * d, yFlat[r * outSize + o], 9);
            }

        // The merged layer folds the same [inputSize, outputSize] delta in.
        var merged = adapter.MergeToOriginalLayer();
        Assert.True(MaxAbsDiff(merged.Forward(x), y) < 1e-9);
    }

    // ---------------------------------------------------------------- 6. LoRETTA

    private static DenseLayer<double> LinearDense(int inSize, int outSize)
    {
        var dense = new DenseLayer<double>(outSize, (IActivationFunction<double>)new IdentityActivation<double>());
        dense.ResolveFromShape(new[] { inSize });
        return dense;
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void LoRETTA_IsIdentityAtInit_UsesEveryFeature_AndMergeMatchesForward(int cores)
    {
        var dense = LinearDense(6, 5);
        var adapter = new LoRETTAAdapter<double>(dense, 2, numCores: cores);
        var x = Features(4, 6);

        Assert.True(MaxAbsDiff(dense.Forward(x), adapter.Forward(x)) < 1e-12);

        Perturb(adapter, 0.3);
        var y = adapter.Forward(x);
        var delta = Delta(adapter, dense, x);
        Assert.True(MaxAbsOf(delta) > 1e-3);

        // Every input feature (not only feature 0) moves the adaptation.
        for (int feature = 0; feature < 6; feature++)
        {
            var x2 = x.Clone();
            for (int b = 0; b < 4; b++) x2[b, feature] += 1;
            Assert.True(MaxAbsDiff(Delta(adapter, dense, x2), delta) > 1e-6, $"feature {feature} has no effect");
        }

        var merged = adapter.MergeToOriginalLayer();
        Assert.True(MaxAbsDiff(merged.Forward(x), y) < 1e-9);
    }

    [Fact]
    public void LoRETTA_TwoCores_IsTheTensorTrainProduct()
    {
        const int inSize = 6, outSize = 5, rank = 2;
        var dense = LinearDense(inSize, outSize);
        var adapter = new LoRETTAAdapter<double>(dense, rank, numCores: 2, alpha: 3.0);
        Perturb(adapter, 0.3);

        // Two cores: G0 [1, inSize, r], G1 [r, outSize, 1]; ΔW[i, o] = (alpha / r) Σ_r G0[0, i, r] G1[r, o, 0].
        var p = adapter.GetParameters();
        long baseCount = dense.ParameterCount;
        int offset = p.Length - (inSize * rank + rank * outSize);
        Assert.True(offset >= 0 && (offset == 0 || offset == baseCount));
        var x = Features(3, inSize);
        var delta = Delta(adapter, dense, x);
        double scaling = 3.0 / rank;
        for (int b = 0; b < 3; b++)
            for (int o = 0; o < outSize; o++)
            {
                double expected = 0;
                for (int i = 0; i < inSize; i++)
                {
                    double w = 0;
                    for (int r = 0; r < rank; r++)
                        w += p[offset + i * rank + r] * p[offset + inSize * rank + r * outSize + o];
                    expected += x[b, i] * w * scaling;
                }
                Assert.Equal(expected, delta[b, o], 9);
            }
    }

    private static Tensor<double> Delta(ILayer<double> adapter, ILayer<double> dense, Tensor<double> x)
    {
        var y = adapter.Forward(x).ToArray();
        var b = dense.Forward(x).ToArray();
        var d = new Tensor<double>([x.Shape[0], y.Length / x.Shape[0]]);
        for (int i = 0; i < y.Length; i++) d[i / d.Shape[1], i % d.Shape[1]] = y[i] - b[i];
        return d;
    }

    private static double MaxAbsOf(Tensor<double> t)
    {
        double m = 0;
        foreach (var v in t.ToArray()) m = Math.Max(m, Math.Abs(v));
        return m;
    }

    // ---------------------------------------------------------------- 7. Autoencoder default output range

    [Fact]
    public void Autoencoder_DefaultLayers_OutputIsSigmoidOfLinearDense()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 8, outputSize: 8);
        var ae = new Autoencoder<double>(arch);

        // Every Dense layer of the default stack is linear; the nonlinearity comes from the ActivationLayers.
        DenseLayer<double>? last = null;
        foreach (var layer in ae.Layers)
            if (layer is DenseLayer<double> dense) last = dense;
        Assert.NotNull(last);
        var output = last ?? throw new InvalidOperationException("no dense layer");

        // Output Dense: weights 0, bias -3 => reconstruction = sigmoid(-3) (below the old 0.5 floor).
        var p = output.GetParameters();
        var values = new double[p.Length];
        int outWidth = 8;
        for (int i = p.Length - outWidth; i < p.Length; i++) values[i] = -3.0;
        output.SetParameters(new Vector<double>(values));

        var x = Features(4, 8);
        var y = ae.Predict(x).ToArray();
        double expected = 1.0 / (1.0 + Math.Exp(3.0));
        foreach (var v in y) Assert.Equal(expected, v, 9);
    }
}
