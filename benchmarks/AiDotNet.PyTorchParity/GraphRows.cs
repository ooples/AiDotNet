using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;

internal enum GraphFamily { Gcn, Gat, GraphSage, Gin }

/// <summary>
/// The graph rows: the shipped GCN, GAT, GraphSAGE and GIN with their default options, which are those of the authors'
/// training programs, and with the optimizer each network builds for itself. pytorch/graph_models.py describes the
/// settings and holds the PyTorch Geometric twins with the same parameter counts.
/// </summary>
/// <remarks>
/// The node rows train on one Cora-sized graph (a ring plus a chord i -> i+7 from every node, undirected: 5,416 edges
/// against Cora's 5,429) and score its first 140 nodes, or 512 for GraphSAGE. The GIN row classifies batches of 18-node
/// graphs, joined into one graph.
/// </remarks>
internal sealed class AiDotNetGraphModel : IBenchmarkModel
{
    private const int CoraNodes = 2708;
    private const int CoraFeatures = 1433;
    private const int CoraClasses = 7;
    private const int Words = 18;
    private const int SmallNodes = 18;
    private const int SmallFeatures = 7;
    private const int SmallClasses = 2;

    private readonly GraphFamily _family;
    private readonly Random _random;
    private readonly NeuralNetworkBase<float> _network;
    private readonly IGraphTrainable<float> _trainable;
    // The labelled nodes of the one graph; null when every graph of the batch has a label.
    private readonly int[]? _labelled;
    private Tensor<float> _graph = Tensor<float>.Empty();
    // What a prediction runs on: for a batch of equal graphs their common one. A training step replaces the network's graph.
    private readonly Tensor<float> _predictionGraph;
    private bool _predictionGraphIsSet;
    private int[] _sizes = [];
    private Tensor<float> _input = Tensor<float>.Empty();
    private Tensor<float> _label = Tensor<float>.Empty();
    private bool _trained;

    public AiDotNetGraphModel(int seed, GraphFamily family)
    {
        _family = family;
        _random = new Random(seed);
        bool wholeGraphs = family == GraphFamily.Gin;
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: wholeGraphs ? SmallFeatures : CoraFeatures,
            outputSize: wholeGraphs ? SmallClasses : CoraClasses);
        _network = family switch
        {
            GraphFamily.Gcn => new GraphNeuralNetwork<float>(architecture, options: new GraphNeuralNetworkOptions { Seed = seed }),
            GraphFamily.Gat => new GraphAttentionNetwork<float>(architecture, options: new GraphAttentionNetworkOptions { Seed = seed }),
            GraphFamily.GraphSage => new GraphSAGENetwork<float>(architecture, options: new GraphSAGEOptions { Seed = seed }),
            GraphFamily.Gin => new GraphIsomorphismNetwork<float>(architecture, options: new GraphIsomorphismNetworkOptions { Seed = seed }),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
        _trainable = (IGraphTrainable<float>)_network;
        _labelled = wholeGraphs ? null : [.. Enumerable.Range(0, family == GraphFamily.GraphSage ? 512 : 140)];

        _predictionGraph = wholeGraphs ? RingWithChords(SmallNodes, 5, 1) : RingWithChords(CoraNodes, 7, 1);

        // One prediction creates the weights of layers that wait for their input's width.
        LoadSyntheticBatch(1);
        Forward();
        ParameterCount = _network.TrainableParameterCount;
    }

    public long ParameterCount { get; }

    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch
    {
        get => (_input, _label);
        set => (_input, _label) = value;
    }

    /// <summary>
    /// A node row gets Cora-like features: 18 of the 1,433 words per node, scaled to sum to one, of which half on average
    /// belong to the node's class. A GIN batch gets standard-normal features, and a graph's class is whichever of its first
    /// two features has the larger sum over the nodes. So the loss can fall.
    /// </summary>
    public void LoadSyntheticBatch(int batchSize)
    {
        if (_family != GraphFamily.Gin && batchSize != 1)
        {
            throw new ArgumentException(
                "The node rows train and infer on one whole graph; run them with --batch-size 1 --inference-batches 1.", nameof(batchSize));
        }

        if (_sizes.Length != batchSize)
        {
            _graph = _family == GraphFamily.Gin ? RingWithChords(SmallNodes, 5, batchSize) : _predictionGraph;
            _sizes = [.. Enumerable.Repeat(_family == GraphFamily.Gin ? SmallNodes : CoraNodes, batchSize)];
        }

        (_input, _label) = _family == GraphFamily.Gin ? GraphBatch(batchSize) : CoraLikeNodes();
    }

    private (Tensor<float> Input, Tensor<float> Label) CoraLikeNodes()
    {
        var features = new float[CoraNodes * CoraFeatures];
        var labels = new float[CoraNodes * CoraClasses];
        for (int node = 0; node < CoraNodes; node++)
        {
            int label = _random.Next(CoraClasses);
            labels[(node * CoraClasses) + label] = 1f;
            var words = new HashSet<int>();
            for (int word = 0; word < Words; word++)
            {
                words.Add(_random.NextDouble() < 0.5
                    ? (_random.Next(CoraFeatures / CoraClasses) * CoraClasses) + label
                    : _random.Next(CoraFeatures));
            }

            foreach (int word in words) features[(node * CoraFeatures) + word] = 1f / words.Count;
        }

        return (new Tensor<float>(features, [CoraNodes, CoraFeatures]), new Tensor<float>(labels, [CoraNodes, CoraClasses]));
    }

    private (Tensor<float> Input, Tensor<float> Label) GraphBatch(int graphs)
    {
        var features = new float[graphs * SmallNodes * SmallFeatures];
        for (int i = 0; i < features.Length; i++)
        {
            features[i] = (float)(Math.Sqrt(-2.0 * Math.Log(1.0 - _random.NextDouble())) * Math.Cos(2.0 * Math.PI * _random.NextDouble()));
        }

        var labels = new float[graphs * SmallClasses];
        for (int graph = 0; graph < graphs; graph++)
        {
            double difference = 0.0;
            for (int node = graph * SmallNodes; node < (graph + 1) * SmallNodes; node++)
                difference += features[(node * SmallFeatures) + 1] - features[node * SmallFeatures];
            labels[(graph * SmallClasses) + (difference > 0.0 ? 1 : 0)] = 1f;
        }

        return (new Tensor<float>(features, [graphs * SmallNodes, SmallFeatures]), new Tensor<float>(labels, [graphs, SmallClasses]));
    }

    public void Forward() => _ = Predict(_input);

    public Tensor<float> Predict(Tensor<float> input)
    {
        if (!_predictionGraphIsSet) _trainable.UseGraph(_predictionGraph);
        _predictionGraphIsSet = true;
        return _network.Predict(
            _family == GraphFamily.Gin ? input.Reshape([input.Shape[0] / SmallNodes, SmallNodes, SmallFeatures]) : input);
    }

    /// <summary>The whole step: the loss with its L2 term, the gradients, the network's own clipping and Adam.</summary>
    public void Backward()
    {
        _predictionGraphIsSet = false;
        _trainable.TrainOnGraphStep(new GraphStep<float>(_input, _graph, _label, _labelled, _sizes));
        _trained = true;
    }

    public void Step()
    {
        // The optimizer ran inside Backward.
    }

    public double? LastLoss => _trained ? _network.GetLastLoss() : null;

    /// <summary>Separate copies of a ring with a chord from every node, undirected, as one [nodes, nodes] matrix.</summary>
    private static Tensor<float> RingWithChords(int nodes, int chord, int graphs)
    {
        int all = nodes * graphs;
        var connected = new float[all * all];
        for (int graph = 0; graph < graphs; graph++)
        {
            for (int i = 0; i < nodes; i++)
            {
                foreach (int step in new[] { 1, chord })
                {
                    int from = (graph * nodes) + i;
                    int to = (graph * nodes) + ((i + step) % nodes);
                    connected[(from * all) + to] = connected[(to * all) + from] = 1f;
                }
            }
        }

        return new Tensor<float>(connected, [all, all]);
    }
}
