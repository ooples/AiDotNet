using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements GraphSAGE (Graph Sample and Aggregate) layer for inductive learning on graphs.
/// </summary>
/// <remarks>
/// <para>
/// GraphSAGE, introduced by Hamilton et al., is designed for inductive learning on graphs,
/// meaning it can generalize to unseen nodes and graphs. Instead of learning embeddings for
/// each node directly, it learns aggregator functions that generate embeddings by sampling
/// and aggregating features from a node's local neighborhood.
/// </para>
/// <para>
/// The layer performs: h_v = sigma(W_self * h_v + W_neigh * AGGREGATE({h_u : u in N(v)}) + b)
/// where h_v is the representation of node v, N(v) is the neighborhood of v,
/// AGGREGATE is an aggregation function (mean, max, sum), and sigma is an activation function.
/// </para>
/// <para>
/// <b>Production-Ready Features:</b>
/// <list type="bullet">
/// <item>Fully vectorized operations using IEngine for GPU acceleration</item>
/// <item>Tensor-based weights for all parameters</item>
/// <item>Dual backward pass: BackwardManual() for efficiency, BackwardViaAutodiff() for accuracy</item>
/// <item>Full gradient computation through aggregation paths</item>
/// <item>Complete GetParameters()/SetParameters() for model persistence</item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = true, ChangesShape = true, TestInputShape = "4, 8", TestConstructorArgs = "8, 4", TestSetupCode = "var adj = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 4, 4 }); for (int i = 0; i < 4; i++) { adj[i, i] = 1.0; if (i > 0) adj[i, i-1] = 1.0; if (i < 3) adj[i, i+1] = 1.0; } var m = layer.GetType().GetMethod(\"SetAdjacencyMatrix\"); if (m != null) m.Invoke(layer, new object[] { adj });")]
// Rank 2 - [numNodes, inputFeatures] - is what the forward's own restore branch names ("Was 2D, return
// [nodes, outputFeatures]") and the only form [LayerProperty(TestInputShape = "4, 8")] exercises. Other
// ranks ARE handled, but their node count must agree with the separately-installed adjacency matrix, so
// a declaration there would be a claim about a tensor this layer never sees on its own.
//
// The node axis is TensorAxis.Other: graph nodes are neither a sequence nor a spatial extent, and naming
// them Time or Length would licence a downstream causal or convolutional layer to read an ordering into
// them that does not exist.
[TensorLayout(TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Node features: the leading axis is the graph's nodes, sized by the installed adjacency matrix.")]
[TensorLayout(TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class GraphSAGELayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract, ICompiledBindingSource, IPrimaryWeightDeltaGraphLayer<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// HAND-WRITTEN because the emitted width is configuration - and, worth stating explicitly, it is NOT
    /// the sum of the two branches. The self and neighbour projections are both
    /// <c>[_inputFeatures, _outputFeatures]</c> and step 5 COMBINES them with
    /// <c>Engine.TensorAdd(selfTransformed, neighborTransformed)</c>, not a concatenation, so the width is
    /// <c>_outputFeatures</c> once. That factor-of-two question is exactly what a shape contract should
    /// settle rather than leave to the reader.
    /// </para>
    /// <para>
    /// The node axis is Same: aggregating a neighbourhood into each node changes what a node holds, never
    /// how many nodes there are. The optional L2 normalization is per-vector and does not resize anything.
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

    // Match GraphSAGEOptions for learned mean pooling. The original MaxPool overload pools raw features.
    private const int DefaultMeanPoolingHiddenSize = 512;

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly SAGEAggregatorType _aggregatorType;
    private readonly bool _normalize;
    private readonly bool _concatenate;
    private readonly bool _useBias;
    private readonly int _poolingHiddenSize;
    private readonly int _lstmHiddenSize;

    // The width of the node's part and of the neighbourhood's part.
    private int BranchFeatures => _concatenate ? _outputFeatures / 2 : _outputFeatures;
    private bool HasNeighborWeights => _aggregatorType != SAGEAggregatorType.Gcn;
    private bool HasPooling => _poolingHiddenSize > 0
        && (_aggregatorType == SAGEAggregatorType.MaxPool || _aggregatorType == SAGEAggregatorType.MeanPool);
    private bool HasLstm => _aggregatorType == SAGEAggregatorType.Lstm;
    private int AggregatedFeatures => HasPooling ? _poolingHiddenSize : HasLstm ? _lstmHiddenSize : _inputFeatures;

    /// <summary>
    /// Weight tensor for self features. Shape: [inputFeatures, outputFeatures].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _selfWeights;

    /// <summary>The weights of the aggregated neighbourhood. The Gcn aggregator shares <c>_selfWeights</c> instead.</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(HasNeighborWeights))]
    private Tensor<T> _neighborWeights;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(HasPooling))]
    private Tensor<T> _poolingWeights;

    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(HasPooling))]
    private Tensor<T> _poolingBias;

    // LSTM gates in the order input, forget, candidate, output.
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(HasLstm))]
    private Tensor<T> _lstmInputWeights;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(HasLstm))]
    private Tensor<T> _lstmRecurrentWeights;

    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(HasLstm))]
    private Tensor<T> _lstmBias;

    /// <summary>
    /// Bias tensor. Shape: [outputFeatures].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(_useBias))]
    private Tensor<T> _bias;

    /// <summary>
    /// The adjacency matrix defining graph structure.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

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
    /// Initializes a new instance of the <see cref="GraphSAGELayer{T}"/> class.
    /// </summary>
    public GraphSAGELayer(
        int inputFeatures,
        int outputFeatures,
        SAGEAggregatorType aggregatorType = SAGEAggregatorType.Mean,
        bool normalize = true,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : this(inputFeatures, outputFeatures, aggregatorType, normalize, concatenate: false, useBias: true,
            poolingHiddenSize: aggregatorType == SAGEAggregatorType.MeanPool ? DefaultMeanPoolingHiddenSize : 0,
            lstmHiddenSize: 128, activationFunction, initializationStrategy)
    {
    }

    /// <summary>Initializes the layer with every setting of the authors' aggregators.</summary>
    /// <param name="inputFeatures">The width of a node's features.</param>
    /// <param name="outputFeatures">The width the layer returns; with <paramref name="concatenate"/>, half of it per part.</param>
    /// <param name="aggregatorType">How the neighbours are combined.</param>
    /// <param name="normalize">Whether the output is L2-normalised, before the activation.</param>
    /// <param name="concatenate">Joins the node's part and the neighbourhood's part instead of adding them.</param>
    /// <param name="useBias">Whether the layer adds a bias.</param>
    /// <param name="poolingHiddenSize">The width of the pooling aggregators' dense layer; 0 pools the features as they are.</param>
    /// <param name="lstmHiddenSize">The state width of the Lstm aggregator.</param>
    /// <param name="activationFunction">The activation; null for none.</param>
    /// <param name="initializationStrategy">The weight initialization; null for the default.</param>
    internal GraphSAGELayer(
        [LayerState] int inputFeatures,
        [LayerState] int outputFeatures,
        [LayerState] SAGEAggregatorType aggregatorType,
        [LayerState] bool normalize,
        [LayerState] bool concatenate,
        [LayerState] bool useBias,
        [LayerState] int poolingHiddenSize,
        [LayerState] int lstmHiddenSize,
        IActivationFunction<T>? activationFunction,
        IInitializationStrategy<T>? initializationStrategy)
        : base([inputFeatures], [outputFeatures], activationFunction ?? new IdentityActivation<T>())
    {
        if (inputFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(inputFeatures));
        if (outputFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(outputFeatures));
        if (concatenate && (outputFeatures % 2 != 0 || aggregatorType == SAGEAggregatorType.Gcn))
        {
            throw new ArgumentException(
                "Concatenation needs an even output width and an aggregator with separate node and neighbour weights.", nameof(concatenate));
        }
        if (poolingHiddenSize < 0) throw new ArgumentOutOfRangeException(nameof(poolingHiddenSize));
        if (aggregatorType == SAGEAggregatorType.Lstm && lstmHiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(lstmHiddenSize));

        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        _inputFeatures = inputFeatures;
        _outputFeatures = outputFeatures;
        _aggregatorType = aggregatorType;
        _normalize = normalize;
        _concatenate = concatenate;
        _useBias = useBias;
        _poolingHiddenSize = poolingHiddenSize;
        _lstmHiddenSize = lstmHiddenSize;

        _selfWeights = new Tensor<T>([_inputFeatures, BranchFeatures]);
        _neighborWeights = HasNeighborWeights ? new Tensor<T>([AggregatedFeatures, BranchFeatures]) : new Tensor<T>([0]);
        _poolingWeights = HasPooling ? new Tensor<T>([_inputFeatures, _poolingHiddenSize]) : new Tensor<T>([0]);
        _poolingBias = new Tensor<T>([HasPooling ? _poolingHiddenSize : 0]);
        _lstmInputWeights = HasLstm ? new Tensor<T>([_inputFeatures, 4 * _lstmHiddenSize]) : new Tensor<T>([0]);
        _lstmRecurrentWeights = HasLstm ? new Tensor<T>([_lstmHiddenSize, 4 * _lstmHiddenSize]) : new Tensor<T>([0]);
        _lstmBias = new Tensor<T>([HasLstm ? 4 * _lstmHiddenSize : 0]);
        _bias = new Tensor<T>([_useBias ? _outputFeatures : 0]);

        InitializeParameters();
    }

    /// <summary>Glorot-uniform weights and zero biases (graphsage/inits.py), with the LSTM's forget gate opened at 1.</summary>
    private void InitializeParameters()
    {
        InitializeTensor(_selfWeights, _inputFeatures, BranchFeatures);
        RegisterTrainableParameter(_selfWeights, PersistentTensorRole.Weights);
        if (HasNeighborWeights)
        {
            InitializeTensor(_neighborWeights, AggregatedFeatures, BranchFeatures);
            RegisterTrainableParameter(_neighborWeights, PersistentTensorRole.Weights);
        }

        if (HasPooling)
        {
            InitializeTensor(_poolingWeights, _inputFeatures, _poolingHiddenSize);
            RegisterTrainableParameter(_poolingWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_poolingBias, PersistentTensorRole.Biases);
        }

        if (HasLstm)
        {
            InitializeTensor(_lstmInputWeights, _inputFeatures, 4 * _lstmHiddenSize);
            InitializeTensor(_lstmRecurrentWeights, _lstmHiddenSize, 4 * _lstmHiddenSize);
            _lstmBias.AsWritableSpan().Slice(_lstmHiddenSize, _lstmHiddenSize).Fill(NumOps.One);
            RegisterTrainableParameter(_lstmInputWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_lstmRecurrentWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_lstmBias, PersistentTensorRole.Biases);
        }

        if (_useBias)
            RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <summary>Whether the tensor belongs to the pooling aggregators' dense layer or to the LSTM.</summary>
    internal bool IsInnerAggregatorWeight(Tensor<T> tensor)
        => (HasPooling && (ReferenceEquals(tensor, _poolingWeights) || ReferenceEquals(tensor, _poolingBias)))
            || (HasLstm && (ReferenceEquals(tensor, _lstmInputWeights) || ReferenceEquals(tensor, _lstmRecurrentWeights)
                || ReferenceEquals(tensor, _lstmBias)));

    private void InitializeTensor(Tensor<T> tensor, int fanIn, int fanOut)
    {
        InitializeLayerWeights(tensor, fanIn, fanOut);
    }

    /// <inheritdoc/>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        _adjacencyMatrix = adjacencyMatrix;
    }

    /// <inheritdoc/>
    public Tensor<T>? GetAdjacencyMatrix()
    {
        return _adjacencyMatrix;
    }

    /// <summary>The primary-weight delta of the forward in progress (see <see cref="IPrimaryWeightDeltaGraphLayer{T}"/>), else null.</summary>
    [Scratch]
    [KeepsActivation("Not an activation: the LoRA weight delta is read by this same forward and cleared when it returns.")]
    private Tensor<T>? _primaryWeightDelta;

    /// <inheritdoc/>
    (int Rows, int Columns) IPrimaryWeightDeltaGraphLayer<T>.PrimaryWeightShape => (_inputFeatures, BranchFeatures);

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

    /// <summary>The primary weight this forward uses: the stored one, plus the delta of a LoRA forward.</summary>
    private Tensor<T> EffectiveSelfWeights => _primaryWeightDelta is null ? _selfWeights : Engine.TensorAdd(_selfWeights, _primaryWeightDelta);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (_adjacencyMatrix == null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set using SetAdjacencyMatrix before calling Forward.");
        }

        // Store original shape for any-rank tensor support
        _originalInputShape = input._shape;
        int rank = input.Shape.Length;

        // Graph layer expects 3D: [batchSize, numNodes, features]
        // Handle any-rank tensor: normalize to 3D for processing
        Tensor<T> processInput;
        int batchSize;

        if (rank == 2)
        {
            // 2D [nodes, features]: add batch dim
            batchSize = 1;
            processInput = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1]]);
        }
        else if (rank == 3)
        {
            // Standard 3D [batchSize, nodes, features]
            batchSize = input.Shape[0];
            processInput = input;
        }
        else if (rank > 3)
        {
            // Higher-rank: collapse leading dims into batch
            int flatBatch = 1;
            for (int d = 0; d < rank - 2; d++)
                flatBatch *= input.Shape[d];
            batchSize = flatBatch;
            processInput = Engine.Reshape(input, [flatBatch, input.Shape[rank - 2], input.Shape[rank - 1]]);
        }
        else
        {
            // 1D: treat as single node with features
            batchSize = 1;
            processInput = Engine.Reshape(input, [1, 1, input.Shape[0]]);
        }

        int numNodes = processInput.Shape[1];

        // Ensure adjacency matrix has matching rank for batch operation
        // If adjacency is 2D [nodes, nodes] and input is 3D [batch, nodes, features], reshape to 3D
        Tensor<T> adjForBatch;
        if (_adjacencyMatrix.Shape.Length == 2 && processInput.Shape.Length == 3)
        {
            // Reshape 2D adjacency [nodes, nodes] to 3D [1, nodes, nodes] and broadcast to [batchSize, nodes, nodes]
            if (batchSize == 1)
            {
                adjForBatch = Engine.Reshape(_adjacencyMatrix, [1, numNodes, numNodes]);
            }
            else
            {
                // Broadcast: repeat adjacency matrix for each batch item using Engine.TensorTile
                var adjReshaped = Engine.Reshape(_adjacencyMatrix, [1, numNodes, numNodes]);
                adjForBatch = Engine.TensorTile(adjReshaped, [batchSize, 1, 1]);
            }
        }
        else
        {
            adjForBatch = _adjacencyMatrix;
        }


        var preNorm = Combine(processInput, adjForBatch, batchSize, numNodes);

        Tensor<T> output;
        if (_normalize)
        {
            output = L2NormalizeVectorized(preNorm, batchSize, numNodes);
        }
        else
        {
            output = preNorm;
        }

        var result = ApplyActivation(output);

        // Restore original shape for any-rank tensor support
        if (_originalInputShape != null && _originalInputShape.Length != 3)
        {
            if (_originalInputShape.Length == 2)
            {
                // Was 2D, return [nodes, outputFeatures]
                return Engine.Reshape(result, [numNodes, _outputFeatures]);
            }
            else if (_originalInputShape.Length == 1)
            {
                // Was 1D, return [outputFeatures]
                return Engine.Reshape(result, [_outputFeatures]);
            }
            else
            {
                // Higher-rank: restore leading dimensions
                var newShape = new int[_originalInputShape.Length];
                for (int d = 0; d < _originalInputShape.Length - 1; d++)
                    newShape[d] = _originalInputShape[d];
                newShape[_originalInputShape.Length - 1] = _outputFeatures;
                return Engine.Reshape(result, newShape);
            }
        }

        return result;
    }

    private Tensor<T> Combine(Tensor<T> input, Tensor<T> adjacency, int batchSize, int numNodes)
    {
        Tensor<T> combined;
        if (_aggregatorType == SAGEAggregatorType.Gcn)
        {
            // One mean over the node and its neighbours, one weight matrix.
            var total = Engine.TensorAdd(input, Engine.BatchMatMul(adjacency, input));
            var count = Engine.TensorAddScalar(Engine.ReduceSum(adjacency, [2], keepDims: true), NumOps.One);
            var mean = Engine.TensorDivide(total, Engine.TensorTile(count, [1, 1, _inputFeatures]));
            combined = BatchedMatMul3Dx2D(mean, EffectiveSelfWeights, batchSize, numNodes, _inputFeatures, BranchFeatures);
        }
        else
        {
            var fromSelf = BatchedMatMul3Dx2D(input, EffectiveSelfWeights, batchSize, numNodes, _inputFeatures, BranchFeatures);
            var aggregated = Aggregate(input, adjacency, batchSize, numNodes);
            var fromNeighbors = BatchedMatMul3Dx2D(aggregated, _neighborWeights, batchSize, numNodes, AggregatedFeatures, BranchFeatures);
            combined = _concatenate
                ? Engine.Concat(new[] { fromSelf, fromNeighbors }, 2)
                : Engine.TensorAdd(fromSelf, fromNeighbors);
        }

        return _useBias ? Engine.TensorAdd(combined, BroadcastBias(_bias, batchSize, numNodes)) : combined;
    }

    private Tensor<T> Aggregate(Tensor<T> input, Tensor<T> adjacency, int batchSize, int numNodes)
    {
        if (HasLstm) return AggregateWithLstm(input, adjacency, batchSize, numNodes);

        var messages = input;
        if (HasPooling)
        {
            var projected = BatchedMatMul3Dx2D(input, _poolingWeights, batchSize, numNodes, _inputFeatures, _poolingHiddenSize);
            messages = Engine.ReLU(Engine.TensorAdd(projected, BroadcastBias(_poolingBias, batchSize, numNodes)));
        }

        switch (_aggregatorType)
        {
            case SAGEAggregatorType.MaxPool:
                return ComputeMaxAggregation(messages, adjacency);
            case SAGEAggregatorType.Mean:
            case SAGEAggregatorType.MeanPool:
                // Only an isolated node divides by 1. Clamping the sum at 1 would also catch fractional edge weights
                // that sum to less than 1, whose neighbourhood would then not be averaged.
                var degrees = Engine.ReduceSum(adjacency, [2], keepDims: true);
                var divisor = Engine.TensorAdd(degrees, Engine.TensorEquals(degrees, NumOps.Zero));
                return Engine.TensorDivide(
                    Engine.BatchMatMul(adjacency, messages), Engine.TensorTile(divisor, [1, 1, AggregatedFeatures]));
            default:
                return Engine.BatchMatMul(adjacency, messages);
        }
    }

    /// <summary>
    /// Reads each node's neighbours, in node order, with one shared LSTM and returns its last state: zero for a node
    /// without neighbours. Edge weights only say whether an edge exists.
    /// </summary>
    private Tensor<T> AggregateWithLstm(Tensor<T> input, Tensor<T> adjacency, int batchSize, int numNodes)
    {
        int rows = checked(batchSize * numNodes);
        var flatInput = Engine.Reshape(input, [rows, _inputFeatures]);
        var hidden = new Tensor<T>([rows, _lstmHiddenSize]);
        var cell = new Tensor<T>([rows, _lstmHiddenSize]);

        // While a training plan is traced the adjacency is the step's data, so the neighbour lists cannot be read on the
        // host: every node is then offered to every row, and the recorded adjacency column decides who takes it.
        bool graphIsReplayedData = AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsInferenceTrace
            && GraphStepAdjacency<T>.IsStepData(_adjacencyMatrix);
        if (graphIsReplayedData)
        {
            var isEdge = Engine.TensorSubtract(Tensor<T>.CreateDefault(adjacency._shape, NumOps.One), Engine.TensorEquals(adjacency, NumOps.Zero));
            for (int neighbor = 0; neighbor < numNodes; neighbor++)
            {
                var step = Engine.Reshape(
                    Engine.TensorTile(Engine.TensorSlice(input, [0, neighbor, 0], [batchSize, 1, _inputFeatures]), [1, numNodes, 1]),
                    [rows, _inputFeatures]);
                var active = Engine.Reshape(Engine.TensorSlice(isEdge, [0, 0, neighbor], [batchSize, numNodes, 1]), [rows, 1]);
                (hidden, cell) = LstmStep(step, active, hidden, cell);
            }

            return Engine.Reshape(hidden, [batchSize, numNodes, _lstmHiddenSize]);
        }

        var (sources, activeRows, steps) = NeighborSequences(adjacency, numNodes);
        for (int t = 0; t < steps; t++)
        {
            var step = Engine.TensorIndexSelect(flatInput, new Tensor<int>(sources[t], [rows]), 0);
            (hidden, cell) = LstmStep(step, new Tensor<T>([rows, 1], new Vector<T>(activeRows[t])), hidden, cell);
        }

        return Engine.Reshape(hidden, [batchSize, numNodes, _lstmHiddenSize]);
    }

    // Per step t, the t-th neighbour of every row (row 0 where there is none) and 1 where there is one.
    private (int[][] Sources, T[][] Active, int Steps) NeighborSequences(Tensor<T> adjacency, int numNodes)
    {
        var values = adjacency.ToVector().ToArray();
        int rows = values.Length / numNodes;
        var neighbors = new List<int>[rows];
        for (int row = 0; row < rows; row++)
        {
            int graphStart = row / numNodes * numNodes;
            var held = new List<int>();
            for (int column = 0; column < numNodes; column++)
            {
                if (!EqualityComparer<T>.Default.Equals(values[(row * numNodes) + column], NumOps.Zero))
                    held.Add(graphStart + column);
            }
            neighbors[row] = held;
        }

        int steps = neighbors.Max(held => held.Count);
        var sources = new int[steps][];
        var active = new T[steps][];
        for (int t = 0; t < steps; t++)
        {
            sources[t] = Array.ConvertAll(neighbors, held => t < held.Count ? held[t] : 0);
            active[t] = Array.ConvertAll(neighbors, held => t < held.Count ? NumOps.One : NumOps.Zero);
        }
        return (sources, active, steps);
    }

    private (Tensor<T> Hidden, Tensor<T> Cell) LstmStep(Tensor<T> input, Tensor<T> active, Tensor<T> hidden, Tensor<T> cell)
    {
        int rows = input.Shape[0];
        var gates = Engine.TensorAdd(
            Engine.TensorAdd(Engine.TensorMatMul(input, _lstmInputWeights), Engine.TensorMatMul(hidden, _lstmRecurrentWeights)),
            Engine.TensorTile(Engine.Reshape(_lstmBias, [1, 4 * _lstmHiddenSize]), [rows, 1]));
        Tensor<T> Gate(int index) => Engine.TensorSlice(gates, [0, index * _lstmHiddenSize], [rows, _lstmHiddenSize]);

        var nextCell = Engine.TensorAdd(
            Engine.TensorMultiply(Engine.Sigmoid(Gate(1)), cell),
            Engine.TensorMultiply(Engine.Sigmoid(Gate(0)), Engine.Tanh(Gate(2))));
        var nextHidden = Engine.TensorMultiply(Engine.Sigmoid(Gate(3)), Engine.Tanh(nextCell));

        // A row whose neighbours are used up keeps its state.
        var mask = Engine.TensorTile(active, [1, _lstmHiddenSize]);
        return (
            Engine.TensorAdd(hidden, Engine.TensorMultiply(mask, Engine.TensorSubtract(nextHidden, hidden))),
            Engine.TensorAdd(cell, Engine.TensorMultiply(mask, Engine.TensorSubtract(nextCell, cell))));
    }

    /// <summary>
    /// Performs batched matrix multiplication between a 3D tensor and a 2D weight matrix.
    /// Input: [batch, rows, cols] @ weights: [cols, output_cols] -> [batch, rows, output_cols]
    /// </summary>
    private Tensor<T> BatchedMatMul3Dx2D(Tensor<T> input3D, Tensor<T> weights2D, int batch, int rows, int cols, int outputCols)
    {
        // Flatten batch dimension: [batch, rows, cols] -> [batch * rows, cols]
        var flattened = Engine.Reshape(input3D, new[] { batch * rows, cols });
        // Standard 2D matmul: [batch * rows, cols] @ [cols, output_cols] -> [batch * rows, output_cols]
        var result = Engine.TensorMatMul(flattened, weights2D);
        // Unflatten: [batch * rows, output_cols] -> [batch, rows, output_cols]
        return Engine.Reshape(result, new[] { batch, rows, outputCols });
    }

    /// <summary>
    /// The largest message of each node's neighbours, per feature; zero for a node without neighbours.
    /// </summary>
    /// <remarks>
    /// Comparing every node with every other at once needs [batch, nodes, nodes, features] tensors, which the tape or a
    /// training plan would also keep. This is one recorded operation that works on a few nodes at a time instead.
    /// </remarks>
    private Tensor<T> ComputeMaxAggregation(Tensor<T> messages, Tensor<T> adjacency)
    {
        if (GraphMode.Current is { } scope)
        {
            scope.BindEngineIfUnset(Engine);
            return RecordNeighborMaximum(scope, messages, adjacency);
        }

        Tensor<T> result;
        using (new NoGradScope<T>()) result = NeighborMaximum(Engine, messages, adjacency);
        DifferentiableOps.RecordBinary("GraphSAGENeighborMaximum", result, messages, adjacency, NeighborMaximumBackward);
        return result;
    }

    // A method of its own: a plan compares everything the delegate captures, so it must not capture the engine or scope.
    private static Tensor<T> RecordNeighborMaximum(LazyTensorScope scope, Tensor<T> messages, Tensor<T> adjacency)
        => scope.RecordVariadic(LazyNodeType.Custom, "GraphSAGENeighborMaximum", new[] { messages, adjacency },
            messages.Shape.ToArray(),
            (replay, result) =>
            {
                using var noGrad = new NoGradScope<T>();
                DirectGpuTensorEngine.CopyResultInto(replay, NeighborMaximum(replay, messages, adjacency), result);
            },
            NeighborMaximumBackward, Array.Empty<object>());

    // The most values one of the node-pair tensors holds, unless a single node needs more.
    private const int MaxPairValues = 1 << 22;

    private static int NodesPerChunk(Tensor<T> messages)
        => (int)Math.Max(1, Math.Min(messages.Shape[1], MaxPairValues / Math.Max(1L, messages.Length)));

    private static Tensor<T> NeighborMaximum(IEngine engine, Tensor<T> messages, Tensor<T> adjacency)
    {
        int nodes = messages.Shape[1], chunk = NodesPerChunk(messages);
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < nodes; start += chunk)
        {
            var (maximum, hasNeighbor, _) = ChunkMaximum(engine, messages, adjacency, start, Math.Min(chunk, nodes - start));
            // MinValue is finite, so an empty neighbourhood gives MinValue * 0 = 0 (PyG and DGL do the same).
            parts.Add(engine.TensorMultiply(maximum, hasNeighbor));
        }

        return parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), 1);
    }

    // The maximum over the neighbours of nodes [start, start + count), whether each has any, and which one won.
    private static (Tensor<T> Maximum, Tensor<T> HasNeighbor, int[] Winners) ChunkMaximum(
        IEngine engine, Tensor<T> messages, Tensor<T> adjacency, int start, int count)
    {
        int batch = messages.Shape[0], nodes = messages.Shape[1], features = messages.Shape[2];
        var numOps = MathHelper.GetNumericOperations<T>();
        T zero = numOps.Zero;
        var edges = engine.TensorSlice(adjacency, [0, start, 0], [batch, count, nodes]);
        var isEdge = engine.TensorTile(
            engine.TensorGreaterThan(engine.Reshape(edges, [batch, count, nodes, 1]), zero), [1, 1, 1, features]);
        var candidates = engine.TensorTile(engine.Reshape(messages, [batch, 1, nodes, features]), [1, count, 1, 1]);
        var masked = engine.TensorWhere(isEdge, candidates, Tensor<T>.CreateDefault(candidates._shape, numOps.MinValue));
        var maximum = engine.ReduceMax(masked, [2], keepDims: false, out var winners);
        var hasNeighbor = engine.TensorTile(
            engine.TensorGreaterThan(engine.ReduceMax(edges, [2], keepDims: true), zero), [1, 1, features]);
        return (maximum, hasNeighbor, winners);
    }

    // The winners are found again from the step's own inputs, so nothing of [nodes, nodes, features] is kept for this.
    private static void NeighborMaximumBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> gradients)
    {
        var messages = inputs[0];
        int batch = messages.Shape[0], nodes = messages.Shape[1], features = messages.Shape[2], chunk = NodesPerChunk(messages);
        Tensor<T>? total = null;
        for (int start = 0; start < nodes; start += chunk)
        {
            int count = Math.Min(chunk, nodes - start);
            Tensor<T> hasNeighbor;
            int[] winners;
            using (new NoGradScope<T>()) (_, hasNeighbor, winners) = ChunkMaximum(engine, messages, inputs[1], start, count);
            var upstream = engine.TensorMultiply(
                engine.TensorSlice(gradOutput, [0, start, 0], [batch, count, features]), hasNeighbor);
            var routed = engine.ReduceSum(
                engine.ReduceMaxBackward(upstream, winners, [batch, count, nodes, features]), [1], keepDims: false);
            total = total is null ? routed : engine.TensorAdd(total, routed);
        }

        if (total is not null) DifferentiableOps.AccumulateGrad(gradients, messages, total, engine);
    }

    /// <summary>
    /// Broadcasts a bias tensor across batch and node dimensions using Engine operations.
    /// </summary>
    private Tensor<T> BroadcastBias(Tensor<T> bias, int batchSize, int numNodes)
    {
        int features = bias.Length;
        var biasReshaped = Engine.Reshape(bias, new[] { 1, 1, features });
        return Engine.TensorTile(biasReshaped, [batchSize, numNodes, 1]);
    }

    /// <summary>
    /// Applies L2 normalization using vectorized Engine operations.
    /// </summary>
    private Tensor<T> L2NormalizeVectorized(Tensor<T> features, int batchSize, int numNodes)
    {
        // Compute squared values
        var squared = Engine.TensorMultiply(features, features);

        // Sum over feature dimension to get squared norms
        var normSquared = Engine.ReduceSum(squared, [2], keepDims: true);

        // Add epsilon for numerical stability
        var epsilon = new Tensor<T>(normSquared._shape);
        epsilon.Fill(NumOps.FromDouble(1e-12));
        normSquared = Engine.TensorAdd(normSquared, epsilon);

        // Take square root
        var norm = Engine.TensorSqrt(normSquared);

        // Broadcast norm to match feature dimension: [batch, nodes, 1] -> [batch, nodes, features]
        int featureDim = features.Shape[2];
        var normBroadcast = Engine.TensorTile(norm, [1, 1, featureDim]);

        // Divide features by norm
        return Engine.TensorDivide(features, normBroadcast);
    }

    /// <inheritdoc/>
    int ICompiledBindingSource.CompiledBindingVersion
        => _bindingTracker.Observe<T, int>(_adjacencyMatrix, null, null, false);

    [Scratch]
    private CompiledBindingTracker _bindingTracker;

    /// <summary>Not supported: the weights are stepped by an optimizer from the recorded gradients.</summary>
    public override void UpdateParameters(T learningRate)
        => throw new NotSupportedException("GraphSAGELayer is trained by an optimizer through its network's Train method.");

    /// <summary>
    /// Returns layer-specific metadata for serialization (aggregatorType, normalize).
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["AggregatorType"] = ((int)_aggregatorType).ToString();
        metadata["Normalize"] = _normalize.ToString();
        return metadata;
    }

    /// <inheritdoc/>
    public override void ClearGradients() => base.ClearGradients();

    /// <summary>The layer keeps nothing between forward passes; its graph is configuration and stays.</summary>
    public override void ResetState()
    {
        _originalInputShape = null;
    }
}
