using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements Graph Isomorphism Network (GIN) layer for powerful graph representation learning.
/// </summary>
/// <remarks>
/// <para>
/// Graph Isomorphism Networks (GIN), introduced by Xu et al., are provably as powerful as the
/// Weisfeiler-Lehman (WL) graph isomorphism test for distinguishing graph structures. GIN uses
/// a sum aggregation with a learnable epsilon parameter and applies a multi-layer perceptron (MLP)
/// to the aggregated features.
/// </para>
/// <para>
/// The layer computes MLP((1 + epsilon) * h_v + sum of h_u over the neighbours u of v). The neighbours can also be
/// averaged or reduced to their maximum. With a fixed epsilon the node then takes part in the average or the maximum
/// as one more neighbour, and with a learned one it is added afterwards, as in the authors' program.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = true, ChangesShape = true, TestInputShape = "4, 8", TestConstructorArgs = "8, 4, initializationStrategy: new global::AiDotNet.Initialization.EagerInitializationStrategy<double>(new System.Random(42))", TestSetupCode = "var adj = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 4, 4 }); for (int i = 0; i < 4; i++) { adj[i, i] = 1.0; if (i > 0) adj[i, i-1] = 1.0; if (i < 3) adj[i, i+1] = 1.0; } var m = layer.GetType().GetMethod(\"SetAdjacencyMatrix\"); if (m != null) m.Invoke(layer, new object[] { adj });")]
// Rank 2 - [numNodes, inputFeatures] - is what the forward's own restore branch names ("Original was 2D
// [N, F] -> return [N, outputFeatures]") and the only form [LayerProperty(TestInputShape = "4, 8")]
// exercises. Other ranks ARE handled, but their node count must agree with the separately-installed
// adjacency matrix, so a declaration there would be a claim about a tensor this layer never sees alone.
//
// The node axis is TensorAxis.Other: graph nodes are neither a sequence nor a spatial extent, and naming
// them Time or Length would licence a downstream causal or convolutional layer to read an ordering into
// them that does not exist.
[TensorLayout(TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Node features: the leading axis is the graph's nodes, sized by the installed adjacency matrix.")]
[TensorLayout(TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class GraphIsomorphismLayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract, ICompiledBindingSource, IPrimaryWeightDeltaGraphLayer<T>, IDirectedGraphLayer
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// HAND-WRITTEN because the emitted width is set by the MLP's LAST layer, which is configuration. A relation
    /// derived from the hidden dimension would be right only where the two happen to coincide.
    /// </para>
    /// <para>
    /// The node axis is Same: GIN sums each node's neighbourhood into that node, so nodes are neither
    /// created nor removed.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || _outputFeatures <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputFeatures)),
        };
    }

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly int _mlpHiddenDim;
    private readonly bool _learnEpsilon;
    private readonly int _numMlpLayers;
    private readonly GraphPooling _neighborPooling;
    private readonly bool _useBatchNormalization;
    private readonly GraphAggregationDirection _aggregationDirection;

    private bool HasHiddenLayer => _numMlpLayers > 1;

    // The width after the MLP's first linear map: the output's when that map is the only one.
    private int FirstWidth => HasHiddenLayer ? _mlpHiddenDim : _outputFeatures;

    /// <summary>The MLP's first linear map: [inputFeatures, FirstWidth].</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _mlpWeights1;

    /// <summary>The MLP's last linear map: [mlpHiddenDim, outputFeatures].</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(HasHiddenLayer))]
    private Tensor<T> _mlpWeights2;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _mlpBias1;

    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(HasHiddenLayer))]
    private Tensor<T> _mlpBias2;

    // The MLP's linear maps between the first and the last.
    private readonly DenseLayer<T>[] _innerLinears;

    // One after every linear map but the last.
    private readonly BatchNormalizationLayer<T>[] _innerNorms;

    /// <summary>
    /// The self-weight epsilon of (1 + epsilon) * h_v + sum h_u (Xu et al. 2019, Eq. 4.1), a one-element tensor. With
    /// learnEpsilon it is a trainable parameter on the tape (GIN-eps; torch_geometric GINConv(train_eps=True)),
    /// otherwise a fixed constant (GIN-0 at epsilon = 0). Declared after the MLP tensors so their order is unchanged.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Other, Condition = nameof(_learnEpsilon))]
    private Tensor<T> _epsilon;

    /// <summary>The current epsilon, read back as the <c>epsilon</c> constructor argument when the layer is saved.</summary>
    private double Epsilon => NumOps.ToDouble(_epsilon[0]);

    /// <summary>
    /// The adjacency matrix defining graph structure.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

    // The graph that is set, sparse or dense. The field keeps a sparse one as a table, which can be saved.
    private Tensor<T>? InstalledGraph => GraphEdges<T>.Restored(_adjacencyMatrix);

    /// <summary>
    /// Stores the original input shape for any-rank tensor support.
    /// </summary>
    private int[]? _originalInputShape;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public int InputFeatures => _inputFeatures;

    /// <inheritdoc/>
    public int OutputFeatures => _outputFeatures;

    /// <summary>
    /// Initializes a new instance of the <see cref="GraphIsomorphismLayer{T}"/> class.
    /// </summary>
    public GraphIsomorphismLayer(
        int inputFeatures,
        int outputFeatures,
        int mlpHiddenDim = -1,
        bool learnEpsilon = true,
        double epsilon = 0.0,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : this(inputFeatures, outputFeatures, mlpHiddenDim, learnEpsilon, epsilon, numMlpLayers: 2,
            neighborPooling: GraphPooling.Sum, useBatchNormalization: false,
            GraphAggregationDirection.EdgeTargets, activationFunction, initializationStrategy)
    {
    }

    /// <summary>Initializes the layer with every setting of the authors' program.</summary>
    /// <param name="inputFeatures">The width of a node's features.</param>
    /// <param name="outputFeatures">The width the layer returns.</param>
    /// <param name="mlpHiddenDim">The hidden width of the MLP; zero or less takes <paramref name="outputFeatures"/>.</param>
    /// <param name="learnEpsilon">Whether epsilon is trained.</param>
    /// <param name="epsilon">The value epsilon starts at, or keeps.</param>
    /// <param name="numMlpLayers">The number of linear maps in the MLP; 1 makes it a linear map.</param>
    /// <param name="neighborPooling">How the neighbours are combined: Sum, Mean or Max.</param>
    /// <param name="useBatchNormalization">Whether the MLP normalizes each hidden layer before its ReLU.</param>
    /// <param name="aggregationDirection">Which neighbours a node collects from.</param>
    /// <param name="activationFunction">The activation after the MLP; null for none.</param>
    /// <param name="initializationStrategy">The weight initialization; null for the default.</param>
    internal GraphIsomorphismLayer(
        [LayerState] int inputFeatures,
        [LayerState] int outputFeatures,
        [LayerState] int mlpHiddenDim,
        [LayerState] bool learnEpsilon,
        [LayerState] double epsilon,
        [LayerState] int numMlpLayers,
        [LayerState] GraphPooling neighborPooling,
        [LayerState] bool useBatchNormalization,
        [LayerState] GraphAggregationDirection aggregationDirection,
        IActivationFunction<T>? activationFunction,
        IInitializationStrategy<T>? initializationStrategy)
        : base([inputFeatures], [outputFeatures], activationFunction ?? new IdentityActivation<T>())
    {
        if (inputFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(inputFeatures));
        if (outputFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(outputFeatures));
        if (numMlpLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numMlpLayers));
        if (neighborPooling is not (GraphPooling.Sum or GraphPooling.Mean or GraphPooling.Max))
        {
            throw new ArgumentException(
                $"Neighbours are combined by Sum, Mean or Max; {neighborPooling} is not supported.", nameof(neighborPooling));
        }

        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        _inputFeatures = inputFeatures;
        _outputFeatures = outputFeatures;
        _mlpHiddenDim = mlpHiddenDim > 0 ? mlpHiddenDim : outputFeatures;
        _learnEpsilon = learnEpsilon;
        _numMlpLayers = numMlpLayers;
        _neighborPooling = neighborPooling;
        _useBatchNormalization = useBatchNormalization;
        _aggregationDirection = aggregationDirection;
        _epsilon = new Tensor<T>([1], new Vector<T>(new[] { NumOps.FromDouble(epsilon) }));

        _mlpWeights1 = new Tensor<T>([_inputFeatures, FirstWidth]);
        _mlpBias1 = new Tensor<T>([FirstWidth]);
        _mlpWeights2 = HasHiddenLayer ? new Tensor<T>([_mlpHiddenDim, _outputFeatures]) : new Tensor<T>([0]);
        _mlpBias2 = new Tensor<T>([HasHiddenLayer ? _outputFeatures : 0]);

        // The strategy may size a bias by the weight set just before it.
        InitializeLayerWeights(_mlpWeights1, _inputFeatures, FirstWidth);
        InitializeLayerBiases(_mlpBias1);
        RegisterTrainableParameter(_mlpWeights1, PersistentTensorRole.Weights);
        if (HasHiddenLayer)
        {
            InitializeLayerWeights(_mlpWeights2, _mlpHiddenDim, _outputFeatures);
            InitializeLayerBiases(_mlpBias2);
            RegisterTrainableParameter(_mlpWeights2, PersistentTensorRole.Weights);
        }

        RegisterTrainableParameter(_mlpBias1, PersistentTensorRole.Biases);
        if (HasHiddenLayer)
            RegisterTrainableParameter(_mlpBias2, PersistentTensorRole.Biases);
        if (_learnEpsilon)
            RegisterTrainableParameter(_epsilon, PersistentTensorRole.Other);

        _innerLinears = new DenseLayer<T>[Math.Max(0, _numMlpLayers - 2)];
        for (int i = 0; i < _innerLinears.Length; i++)
        {
            _innerLinears[i] = new DenseLayer<T>(_mlpHiddenDim, new IdentityActivation<T>() as IActivationFunction<T>, initializationStrategy);
            _innerLinears[i].ResolveFromShape([_mlpHiddenDim]);
            RegisterSubLayer(_innerLinears[i]);
        }

        _innerNorms = new BatchNormalizationLayer<T>[_useBatchNormalization ? _numMlpLayers - 1 : 0];
        for (int i = 0; i < _innerNorms.Length; i++)
        {
            _innerNorms[i] = new BatchNormalizationLayer<T>(_mlpHiddenDim);
            RegisterSubLayer(_innerNorms[i]);
        }
    }

    GraphAggregationDirection IDirectedGraphLayer.AggregationDirection => _aggregationDirection;

    bool IDirectedGraphLayer.CountsWeights => true;

    /// <inheritdoc/>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        _adjacencyMatrix = GraphEdges<T>.Stored(adjacencyMatrix);
    }

    /// <inheritdoc/>
    public Tensor<T>? GetAdjacencyMatrix()
    {
        return InstalledGraph;
    }

    /// <summary>The primary-weight delta of the forward in progress (see <see cref="IPrimaryWeightDeltaGraphLayer{T}"/>), else null.</summary>
    [Scratch]
    [KeepsActivation("Not an activation: the LoRA weight delta is read by this same forward and cleared when it returns.")]
    private Tensor<T>? _primaryWeightDelta;

    /// <inheritdoc/>
    (int Rows, int Columns) IPrimaryWeightDeltaGraphLayer<T>.PrimaryWeightShape => (_inputFeatures, FirstWidth);

    /// <inheritdoc/>
    Tensor<T> IPrimaryWeightDeltaGraphLayer<T>.ForwardWithPrimaryWeightDelta(Tensor<T> input, Tensor<T> weightDelta)
    {
        _primaryWeightDelta = weightDelta;
        try
        {
            return Forward(input);
        }
        finally
        {
            _primaryWeightDelta = null;
        }
    }

    /// <summary>The first MLP weight this forward uses: the stored one, plus the delta of a LoRA forward.</summary>
    private Tensor<T> EffectiveMlpWeights1 => _primaryWeightDelta is null ? _mlpWeights1 : Engine.TensorAdd(_mlpWeights1, _primaryWeightDelta);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (InstalledGraph == null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set using SetAdjacencyMatrix before calling Forward.");
        }

        var graph = GraphStepAdjacency<T>.IsStepData(InstalledGraph)
            ? InstalledGraph
            : GraphNeighborhood<T>.Directed(GraphNeighborhood<T>.InUse(InstalledGraph), _aggregationDirection);

        _originalInputShape = input._shape;
        int rank = input.Shape.Length;

        // Handle tensor shapes for graph processing:
        // - 2D input [N, F] = single graph with N nodes and F features -> reshape to [1, N, F]
        // - 3D input [B, N, F] = batch of B graphs with N nodes and F features
        Tensor<T> processInput;
        int batchSize;
        int numNodes;

        if (rank == 1)
        {
            // 1D: treat as single node with F features -> [1, 1, F]
            batchSize = 1;
            numNodes = 1;
            processInput = Engine.Reshape(input, [1, 1, input.Shape[0]]);
        }
        else if (rank == 2)
        {
            // 2D: [numNodes, features] -> reshape to [1, numNodes, features]
            batchSize = 1;
            numNodes = input.Shape[0];
            processInput = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1]]);
        }
        else
        {
            // 3D: [batch, numNodes, features]
            batchSize = input.Shape[0];
            numNodes = input.Shape[1];
            processInput = input;
        }

        // Reshape adjacency matrix to match batch dimension if needed
        Tensor<T> adjForBatch;
        if (graph is SparseTensor<T> || (graph.Shape.Length == 2 && batchSize == 1))
        {
            adjForBatch = GraphNeighborhood<T>.ForBatch(graph, batchSize);
        }
        else if (graph.Shape.Length == 2 && batchSize > 1)
        {
            // Tile adjacency matrix for batch
            int adjN = graph.Shape[0];
            // Each batch entry gets the leading [adjN, adjN] block (the whole matrix when square).
            var square = graph.Shape[1] == adjN
                ? graph
                : Engine.TensorSlice(graph, new[] { 0, 0 }, new[] { adjN, adjN });
            adjForBatch = Engine.TensorTile(Engine.Reshape(square, [1, adjN, adjN]), new[] { batchSize, 1, 1 });
        }
        else
        {
            adjForBatch = graph;
        }

        var aggregated = Aggregate(processInput, adjForBatch);
        var mlpOutput = RunMlp(Engine.Reshape(aggregated, [batchSize * numNodes, _inputFeatures]));
        var result = Engine.Reshape(ApplyActivation(mlpOutput), [batchSize, numNodes, _outputFeatures]);

        // Reshape output to match original input shape (except for feature dimension)
        if (_originalInputShape != null && _originalInputShape.Length == 2)
        {
            // Original was 2D [N, F] -> return [N, outputFeatures]
            return Engine.Reshape(result, [numNodes, _outputFeatures]);
        }
        else if (_originalInputShape != null && _originalInputShape.Length == 1)
        {
            // Original was 1D [F] -> return [outputFeatures]
            return Engine.Reshape(result, [_outputFeatures]);
        }

        return result;
    }

    private Tensor<T> Aggregate(Tensor<T> input, Tensor<T> adjacency)
    {
        // epsilon is a tape tensor, so a learned epsilon receives its gradient.
        var epsilonSelf = Engine.TensorMultiply(input,
            Engine.TensorBroadcastTo(Engine.Reshape(_epsilon, [1, 1, 1]), input._shape));

        Tensor<T> pooled;
        switch (_neighborPooling)
        {
            case GraphPooling.Max when _learnEpsilon:
                pooled = Engine.TensorAdd(input, GraphNeighborhood<T>.Max(input, adjacency));
                break;
            case GraphPooling.Max:
                pooled = GraphNeighborhood<T>.Max(input, GraphNeighborhood<T>.WithSelfLoops(adjacency));
                break;
            case GraphPooling.Mean when _learnEpsilon:
                pooled = Engine.TensorAdd(input, GraphNeighborhood<T>.Mean(input, adjacency));
                break;
            case GraphPooling.Mean:
                var total = Engine.TensorAdd(input, GraphNeighborhood<T>.Sum(input, adjacency));
                var count = Engine.TensorAddScalar(GraphNeighborhood<T>.Degrees(adjacency), NumOps.One);
                pooled = Engine.TensorDivide(total, Engine.TensorTile(count, [1, 1, _inputFeatures]));
                break;
            default:
                pooled = Engine.TensorAdd(input, GraphNeighborhood<T>.Sum(input, adjacency));
                break;
        }

        return Engine.TensorAdd(pooled, epsilonSelf);
    }

    // On [rows, features], so batch normalization sees every node as one example.
    private Tensor<T> RunMlp(Tensor<T> nodes)
    {
        var current = Linear(nodes, EffectiveMlpWeights1, _mlpBias1);
        for (int layer = 1; layer < _numMlpLayers; layer++)
        {
            if (_useBatchNormalization) current = _innerNorms[layer - 1].Forward(current);
            current = Engine.ReLU(current);
            current = layer == _numMlpLayers - 1
                ? Linear(current, _mlpWeights2, _mlpBias2)
                : _innerLinears[layer - 1].Forward(current);
        }

        return current;
    }

    private Tensor<T> Linear(Tensor<T> nodes, Tensor<T> weights, Tensor<T> bias)
        => Engine.TensorAdd(
            Engine.TensorMatMul(nodes, weights),
            Engine.TensorTile(Engine.Reshape(bias, [1, bias.Length]), [nodes.Shape[0], 1]));

    /// <inheritdoc/>
    int ICompiledBindingSource.CompiledBindingVersion
        => _bindingTracker.Observe<T, int>(_adjacencyMatrix, null, null, false);

    [Scratch]
    private CompiledBindingTracker _bindingTracker;

    /// <summary>Not supported: the weights are stepped by an optimizer from the recorded gradients.</summary>
    public override void UpdateParameters(T learningRate)
        => throw new NotSupportedException("GraphIsomorphismLayer is trained by an optimizer through its network's Train method.");

    /// <summary>
    /// Returns layer-specific metadata for serialization.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["MlpHiddenDim"] = _mlpHiddenDim.ToString();
        metadata["LearnEpsilon"] = _learnEpsilon.ToString();
        metadata["InitialEpsilon"] = NumOps.ToDouble(_epsilon[0]).ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <inheritdoc />
    public override void ClearGradients() => base.ClearGradients();

    /// <summary>The layer keeps nothing between forward passes; its graph is configuration and stays.</summary>
    public override void ResetState()
    {
        _originalInputShape = null;
        foreach (var norm in _innerNorms) norm.ResetState();
    }
}
