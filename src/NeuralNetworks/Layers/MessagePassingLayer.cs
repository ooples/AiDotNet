using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Defines the message function type for message passing neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="sourceFeatures">Features from the source node.</param>
/// <param name="targetFeatures">Features from the target node.</param>
/// <param name="edgeFeatures">Features from the edge (may be null).</param>
/// <returns>The computed message.</returns>
public delegate Vector<T> MessageFunction<T>(Vector<T> sourceFeatures, Vector<T> targetFeatures, Vector<T>? edgeFeatures);

/// <summary>
/// Defines the aggregation function type for combining messages.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="messages">Collection of messages to aggregate.</param>
/// <returns>The aggregated message.</returns>
public delegate Vector<T> AggregationFunction<T>(IEnumerable<Vector<T>> messages);

/// <summary>
/// Defines the update function type for updating node features.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <param name="nodeFeatures">Current node features.</param>
/// <param name="aggregatedMessage">Aggregated message from neighbors.</param>
/// <returns>Updated node features.</returns>
public delegate Vector<T> UpdateFunction<T>(Vector<T> nodeFeatures, Vector<T> aggregatedMessage);

/// <summary>
/// Implements a general Message Passing Neural Network (MPNN) layer.
/// </summary>
/// <remarks>
/// <para>
/// Message Passing Neural Networks provide a general framework for graph neural networks.
/// The framework consists of three key functions:
/// 1. Message: Computes messages from neighbors
/// 2. Aggregate: Combines messages from all neighbors
/// 3. Update: Updates node representations using aggregated messages
/// </para>
/// <para>
/// The layer performs the following computation for each node v:
/// - m_v = AGGREGATE({MESSAGE(h_u, h_v, e_uv) : u âˆˆ N(v)})
/// - h_v' = UPDATE(h_v, m_v)
///
/// UPDATE is the gated recurrent unit of Gilmer et al. (2017), as their code (brain-research/mpnn, GRUUpdate) has it:
/// z = sigmoid(W_z m + U_z h), r = sigmoid(W_r m + U_r h), c = tanh(W m + U (r * h)), h' = (1 - z) * h + z * c, here with a
/// bias in each of the three. As in the paper, node features narrower than the state are padded with zeros; wider ones
/// reach the gates in full, and their first <c>outputFeatures</c> values are the state.
///
/// where h_v are node features, e_uv are edge features, and N(v) is the neighborhood of v.
/// </para>
/// <para><b>For Beginners:</b> Think of message passing like spreading information through a network.
///
/// Imagine a social network where:
/// 1. **Message**: Each friend sends you a message (combining their info with yours)
/// 2. **Aggregate**: You collect and summarize all messages from friends
/// 3. **Update**: You update your own status based on the summary
///
/// This happens for all people simultaneously, allowing information to flow through the network.
///
/// Use cases:
/// - Molecule analysis: Atoms sharing information about chemical bonds
/// - Social networks: Users influenced by their connections
/// - Citation networks: Papers learning from papers they cite
/// - Recommendation systems: Items learning from similar items
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = true, ChangesShape = true, TestInputShape = "4, 8", TestConstructorArgs = "8, 4", TestSetupCode = "var adj = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 4, 4 }); for (int i = 0; i < 4; i++) { adj[i, i] = 1.0; if (i > 0) adj[i, i-1] = 1.0; if (i < 3) adj[i, i+1] = 1.0; } var m = layer.GetType().GetMethod(\"SetAdjacencyMatrix\"); if (m != null) m.Invoke(layer, new object[] { adj });")]
// Node axis is Other, not Time or Batch: it counts GRAPH NODES, whose order is defined by the adjacency
// matrix rather than by sequence position - the same call PointConvolutionLayer makes for its point axis.
//
// THE INPUT AND OUTPUT RANKS DO NOT MATCH, which is why rank 2 appears on the input side only. This
// layer's ForwardTraced normalises every input to [batch, nodes, features] and returns
// Reshape(outputFlat, [batchSize, numNodes, _outputFeatures]) unconditionally - it stores
// _originalInputShape but never reads it back. So an unbatched [nodes, features] input, which is exactly
// what [LayerProperty(TestInputShape = "4, 8")] exercises, comes back as rank-3 [1, nodes, out]. The
// rank-2 input layout is declared because that form really is accepted; no rank-2 output layout is
// declared because none is ever produced.
[TensorLayout(TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "Unbatched graph; note the output comes back rank-3 with a synthesised leading axis.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output,
    Note = "Node count is preserved; the feature width becomes the configured output width.")]
[AutoParameters]
public partial class MessagePassingLayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Rank 3 only, and both relations come off the single line that builds the result:
    /// <c>Engine.Reshape(outputFlat, [batchSize, numNodes, _outputFeatures])</c>. Batch and the node
    /// count are carried through; the trailing width becomes <c>Fixed(_outputFeatures)</c>, the
    /// constructor argument the GRU-style update gates are sized by.
    /// </para>
    /// <para>
    /// The node axis is <c>Same</c> even though this layer materialises an N x N message tile. That tile
    /// is an INTERMEDIATE: <c>ReduceSum</c> over axis 2 collapses the neighbour axis back out before the
    /// update gates run, so one node in is one node out. Neither <c>_messageFeatures</c> nor the
    /// adjacency matrix's dimensions ever reach an output axis.
    /// </para>
    /// <para>
    /// RANK 2 RETURNS NULL rather than a three-axis answer. The output for an unbatched input is
    /// <c>[1, nodes, out]</c>, and describing that would require <c>Fixed(1)</c> for the synthesised
    /// leading axis - a hardcoded literal, not a field, which is precisely the kind of contract that is
    /// right for one call and wrong for the layer. Declining is the honest answer until the forward
    /// restores the caller's rank.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3 || _outputFeatures <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputFeatures)),
        };
    }

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly int _messageFeatures;
    private readonly bool _useEdgeFeatures;

    /// <summary>
    /// Message computation network (MLP).
    /// Shape: [messageInputDim, messageFeatures] and [messageFeatures, messageFeatures]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _messageWeights1;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _messageWeights2;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _messageBias1;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _messageBias2;

    /// <summary>
    /// Update computation network (GRU-style update).
    /// Shape: [inputFeatures, outputFeatures] and [messageFeatures, outputFeatures]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _updateWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _updateMessageWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _updateBias;

    /// <summary>
    /// Reset gate weights (GRU-style).
    /// Shape: [inputFeatures, outputFeatures] and [messageFeatures, outputFeatures]
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _resetWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _resetMessageWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _resetBias;

    /// <summary>
    /// Candidate state weights: the message's [messageFeatures, outputFeatures] and the reset state's
    /// [outputFeatures, outputFeatures]. Empty in a layer of an earlier release (<see cref="_candidateState"/>).
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _candidateMessageWeights;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _candidateWeights;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _candidateBias;

    /// <summary>
    /// Whether the update builds a candidate state from the reset gate. Earlier releases computed that gate but
    /// mixed the state with the message itself; a layer they saved has no candidate weights and keeps that calculation.
    /// </summary>
    private readonly bool _candidateState;

    /// <summary>
    /// Edge feature weights of a layer saved by an earlier release, which never used them.
    /// Shape: [edgeFeatureDim, messageFeatures]
    /// </summary>
    private Tensor<T>? _edgeWeights;

    /// <summary>
    /// The adjacency matrix defining graph structure.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

    /// <summary>
    /// Edge features tensor (optional).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _edgeFeatures;

    /// <summary>
    /// Edge source node indices for sparse graph representation.
    /// </summary>
    private Tensor<int>? _edgeSourceIndices;

    /// <summary>
    /// Edge target node indices for sparse graph representation.
    /// </summary>
    private Tensor<int>? _edgeTargetIndices;

    /// <summary>
    /// Indicates whether to use sparse (edge-based) or dense (adjacency matrix) aggregation.
    /// </summary>
    private bool _useSparseAggregation = false;

    /// <summary>
    /// Stores the original input shape for any-rank tensor support.
    /// </summary>
    private int[]? _originalInputShape;

    /// <summary>
    /// Gradients for parameters.
    /// </summary>
    [Scratch]
    private Tensor<T>? _messageWeights1Gradient;

    /// <summary>
    /// Helper to get adjacency value - supports both 2D [nodes, nodes] and 3D [batch, nodes, nodes].
    /// </summary>
    private T GetAdjacency(int b, int i, int j)
    {
        if (_adjacencyMatrix == null)
            throw new InvalidOperationException("Adjacency matrix is not set.");
        return _adjacencyMatrix.Shape.Length == 3 ? _adjacencyMatrix[b, i, j] : _adjacencyMatrix[i, j];
    }
    [Scratch]
    private Tensor<T>? _messageWeights2Gradient;
    [Scratch]
    private Tensor<T>? _messageBias1Gradient;
    [Scratch]
    private Tensor<T>? _messageBias2Gradient;
    [Scratch]
    private Tensor<T>? _updateWeightsGradient;
    [Scratch]
    private Tensor<T>? _updateMessageWeightsGradient;
    [Scratch]
    private Tensor<T>? _updateBiasGradient;
    [Scratch]
    private Tensor<T>? _resetWeightsGradient;
    [Scratch]
    private Tensor<T>? _resetMessageWeightsGradient;
    [Scratch]
    private Tensor<T>? _resetBiasGradient;
    private IGpuBuffer? _gpuEdgeSrcIndices;
    private IGpuBuffer? _gpuEdgeTgtIndices;
    private IGpuBuffer? _gpuEdgeConcatCache;
    private IGpuBuffer? _gpuMsgHiddenCache;
    private IGpuBuffer? _gpuMsgCache;
    private IGpuBuffer? _gpuAggregatedCache;
    private IGpuBuffer? _gpuResetGateCache;
    private IGpuBuffer? _gpuUpdateGateCache;
    private IGpuBuffer? _gpuPreActivationCache;

    // GPU gradient fields
    private IGpuBuffer? _gpuMsgWeights1Gradient;
    private IGpuBuffer? _gpuMsgWeights2Gradient;
    private IGpuBuffer? _gpuMsgBias1Gradient;
    private IGpuBuffer? _gpuMsgBias2Gradient;
    private IGpuBuffer? _gpuUpdateWeightsGradient;
    private IGpuBuffer? _gpuUpdateMsgWeightsGradient;
    private IGpuBuffer? _gpuUpdateBiasGradient;
    private IGpuBuffer? _gpuResetWeightsGradient;
    private IGpuBuffer? _gpuResetMsgWeightsGradient;
    private IGpuBuffer? _gpuResetBiasGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public int InputFeatures => _inputFeatures;

    /// <inheritdoc/>
    public int OutputFeatures => _outputFeatures;

    /// <summary>Construction state: the 'edgeFeatureDim' the layer was built with.</summary>
    private readonly int _edgeFeatureDim;

    /// <summary>
    /// Initializes a new instance of the <see cref="MessagePassingLayer{T}"/> class.
    /// </summary>
    /// <param name="inputFeatures">Number of input features per node.</param>
    /// <param name="outputFeatures">Number of output features per node.</param>
    /// <param name="messageFeatures">Hidden dimension for message computation (default: same as outputFeatures).</param>
    /// <param name="useEdgeFeatures">Whether to incorporate edge features (default: false).</param>
    /// <param name="edgeFeatureDim">Dimension of edge features if used.</param>
    /// <param name="activationFunction">Activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// Creates a message passing layer with learnable message, aggregate, and update functions.
    /// The message function is implemented as a 2-layer MLP, aggregation uses sum,
    /// and update uses a GRU-style gated mechanism.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new message passing layer.
    ///
    /// Key parameters:
    /// - messageFeatures: Size of the messages exchanged between nodes
    /// - useEdgeFeatures: Whether connections (edges) have their own information
    ///   * true: Use edge properties (like "strength of friendship" in social networks)
    ///   * false: All connections are treated equally
    ///
    /// The layer learns three things:
    /// 1. How to create messages from node pairs
    /// 2. How to combine multiple messages
    /// 3. How to update nodes based on received messages
    /// </para>
    /// </remarks>
    public MessagePassingLayer(
        int inputFeatures,
        int outputFeatures,
        int messageFeatures = -1,
        bool useEdgeFeatures = false,
        int edgeFeatureDim = 0,
        IActivationFunction<T>? activationFunction = null)
        : this(inputFeatures, outputFeatures, messageFeatures, useEdgeFeatures, edgeFeatureDim, activationFunction,
            candidateState: true)
    {
    }

    /// <summary>Creates the layer, or with <paramref name="candidateState"/> off the one of earlier releases.</summary>
    internal MessagePassingLayer(
        int inputFeatures,
        int outputFeatures,
        int messageFeatures,
        bool useEdgeFeatures,
        int edgeFeatureDim,
        IActivationFunction<T>? activationFunction,
        bool candidateState)
        : base([inputFeatures], [outputFeatures], activationFunction ?? new IdentityActivation<T>())
    {
        _candidateState = candidateState;
        _edgeFeatureDim = edgeFeatureDim;
        _inputFeatures = inputFeatures;
        _outputFeatures = outputFeatures;
        _messageFeatures = messageFeatures > 0 ? messageFeatures : outputFeatures;
        _useEdgeFeatures = useEdgeFeatures;

        // Message network: takes concatenated node features (and optionally edge features)
        int messageInputDim = 2 * inputFeatures; // source + target features
        if (useEdgeFeatures && edgeFeatureDim > 0)
        {
            messageInputDim += edgeFeatureDim;
        }

        _messageWeights1 = new Tensor<T>([messageInputDim, _messageFeatures]);
        _messageWeights2 = new Tensor<T>([_messageFeatures, _messageFeatures]);
        _messageBias1 = new Tensor<T>([_messageFeatures]);
        _messageBias2 = new Tensor<T>([_messageFeatures]);

        // Update network (GRU-style)
        _updateWeights = new Tensor<T>([inputFeatures, outputFeatures]);
        _updateMessageWeights = new Tensor<T>([_messageFeatures, outputFeatures]);
        _updateBias = new Tensor<T>([outputFeatures]);

        // Reset gate
        _resetWeights = new Tensor<T>([inputFeatures, outputFeatures]);
        _resetMessageWeights = new Tensor<T>([_messageFeatures, outputFeatures]);
        _resetBias = new Tensor<T>([outputFeatures]);

        // Candidate state
        _candidateMessageWeights = new Tensor<T>(candidateState ? new[] { _messageFeatures, outputFeatures } : new[] { 0 });
        _candidateWeights = new Tensor<T>(candidateState ? new[] { outputFeatures, outputFeatures } : new[] { 0 });
        _candidateBias = new Tensor<T>(candidateState ? new[] { outputFeatures } : new[] { 0 });

        if (!candidateState && useEdgeFeatures && edgeFeatureDim > 0)
        {
            _edgeWeights = new Tensor<T>([edgeFeatureDim, _messageFeatures]);
        }

        InitializeParameters();

        // Register after initialization so tensor references are final
        RegisterTrainableParameter(_messageWeights1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_messageWeights2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_messageBias1, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_messageBias2, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_updateWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_updateMessageWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_updateBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_resetWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_resetMessageWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_resetBias, PersistentTensorRole.Biases);
        if (candidateState)
        {
            RegisterTrainableParameter(_candidateMessageWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_candidateWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_candidateBias, PersistentTensorRole.Biases);
        }

        if (_edgeWeights is not null) RegisterTrainableParameter(_edgeWeights, PersistentTensorRole.Weights);
    }

    /// <summary>
    /// Initializes layer parameters using Xavier initialization.
    /// </summary>
    private void InitializeParameters()
    {
        // Initialize message weights
        T scaleMsg1 = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_messageWeights1.Shape[0] + _messageWeights1.Shape[1])));
        InitializeTensor(_messageWeights1, scaleMsg1);

        T scaleMsg2 = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_messageWeights2.Shape[0] + _messageWeights2.Shape[1])));
        InitializeTensor(_messageWeights2, scaleMsg2);

        // Initialize update weights
        T scaleUpd = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_inputFeatures + _outputFeatures)));
        InitializeTensor(_updateWeights, scaleUpd);
        InitializeTensor(_updateMessageWeights, scaleUpd);

        // Initialize reset weights
        InitializeTensor(_resetWeights, scaleUpd);
        InitializeTensor(_resetMessageWeights, scaleUpd);

        if (_candidateState)
        {
            InitializeTensor(_candidateMessageWeights, scaleUpd);
            InitializeTensor(_candidateWeights, scaleUpd);
            _candidateBias.Fill(NumOps.Zero);
        }

        // Initialize edge weights if used
        if (_edgeWeights != null)
        {
            T scaleEdge = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_edgeWeights.Shape[0] + _edgeWeights.Shape[1])));
            InitializeTensor(_edgeWeights, scaleEdge);
        }

        // Initialize biases to zero
        _messageBias1.Fill(NumOps.Zero);
        _messageBias2.Fill(NumOps.Zero);
        _updateBias.Fill(NumOps.Zero);
        _resetBias.Fill(NumOps.Zero);
    }

    /// <summary>
    /// Initializes a tensor with scaled random values.
    /// </summary>
    /// <param name="tensor">The tensor to initialize.</param>
    /// <param name="scale">The scale factor for the random values.</param>
    private void InitializeTensor(Tensor<T> tensor, T scale)
    {
        // Create random tensor using Engine operations
        var randomTensor = Tensor<T>.CreateRandom(Random, tensor._shape);

        // Shift to [-0.5, 0.5] range: randomTensor - 0.5
        var halfTensor = new Tensor<T>(tensor._shape);
        halfTensor.Fill(NumOps.FromDouble(0.5));
        var shifted = Engine.TensorSubtract(randomTensor, halfTensor);

        // Scale by the scale factor
        var scaled = Engine.TensorMultiplyScalar(shifted, scale);

        // Copy to tensor in bulk
        Engine.TensorCopy(scaled, tensor);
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

    /// <summary>
    /// Sets the edge list representation of the graph structure for sparse aggregation.
    /// </summary>
    /// <param name="sourceIndices">Tensor containing source node indices for each edge. Shape: [numEdges].</param>
    /// <param name="targetIndices">Tensor containing target node indices for each edge. Shape: [numEdges].</param>
    /// <remarks>
    /// <para>
    /// This method provides an edge-list representation of the graph, enabling memory-efficient
    /// sparse message passing using scatter operations.
    /// </para>
    /// </remarks>
    public void SetEdges(Tensor<int> sourceIndices, Tensor<int> targetIndices)
    {
        if (sourceIndices == null)
            throw new ArgumentNullException(nameof(sourceIndices));

        if (targetIndices == null)
            throw new ArgumentNullException(nameof(targetIndices));

        if (sourceIndices.Length != targetIndices.Length)
            throw new ArgumentException($"Source and target index tensors must have the same length. Got {sourceIndices.Length} and {targetIndices.Length}.");

        _edgeSourceIndices = sourceIndices;
        _edgeTargetIndices = targetIndices;
        _useSparseAggregation = true;
    }

    /// <summary>
    /// Gets whether sparse (edge-based) aggregation is currently enabled.
    /// </summary>
    public bool UsesSparseAggregation => _useSparseAggregation;

    /// <summary>
    /// Clears the edge list and switches back to dense adjacency matrix aggregation.
    /// </summary>
    public void ClearEdges()
    {
        _edgeSourceIndices = null;
        _edgeTargetIndices = null;
        _useSparseAggregation = false;
    }

    /// <summary>
    /// Sets the edge features tensor.
    /// </summary>
    /// <param name="edgeFeatures">Tensor of edge features with shape [batch, numNodes * numNodes, edgeFeatureDim].
    /// Edge features are indexed by flattened source-target node indices: edgeIdx = sourceNode * numNodes + targetNode.</param>
    /// <remarks>
    /// <para><b>Shape Contract:</b> The tensor must have shape [batch, numNodes * numNodes, edgeFeatureDim]
    /// where numNodes is the number of nodes in the graph. Edge (i, j) is accessed at index i * numNodes + j.
    /// This dense representation includes slots for all possible edges; non-existent edges are ignored
    /// based on the adjacency matrix during forward computation.</para>
    /// <para><b>Design Note:</b> Dense edge feature storage is used for efficient random access during
    /// message computation. For sparse graphs, consider using attention-based layers (GAT) instead,
    /// which do not require explicit edge features.</para>
    /// </remarks>
    public void SetEdgeFeatures(Tensor<T> edgeFeatures)
    {
        if (!_useEdgeFeatures)
        {
            throw new InvalidOperationException("Layer was not configured to use edge features.");
        }
        if (edgeFeatures.Shape.Length != 3)
        {
            throw new ArgumentException(
                $"Edge features must be a 3D tensor [batch, numEdgeSlots, edgeFeatureDim], but got shape [{string.Join(", ", edgeFeatures._shape)}].");
        }
        _edgeFeatures = edgeFeatures;
    }

    private T ReLU(T x)
    {
        return NumOps.GreaterThan(x, NumOps.Zero) ? x : NumOps.Zero;
    }

    private T Sigmoid(T x)
    {
        return NumOps.Divide(NumOps.FromDouble(1.0),
            NumOps.Add(NumOps.FromDouble(1.0), NumOps.Exp(NumOps.Negate(x))));
    }

    /// <summary>
    /// Resizes the last axis of a 2D <c>[rows, fromWidth]</c> tensor to
    /// <c>toWidth</c>: slices when toWidth &lt; fromWidth, zero-pads when
    /// toWidth &gt; fromWidth, returns the input unchanged when equal.
    /// Mirrors the conditional <c>f &lt; inputFeatures ? input[f] : 0</c>
    /// guard in the original GRU output combiner without scalar dispatch.
    /// </summary>
    private Tensor<T> PadOrSliceLastAxis(Tensor<T> tensor2D, int fromWidth, int toWidth)
    {
        if (toWidth == fromWidth) return tensor2D;
        int rows = tensor2D.Shape[0];
        if (toWidth < fromWidth)
        {
            // Slice down: take the first toWidth columns.
            return Engine.TensorSlice(tensor2D, [0, 0], [rows, toWidth]);
        }
        // Pad up: concat a zero block of the missing width along the column axis.
        var zeros = new Tensor<T>([rows, toWidth - fromWidth]);
        return Engine.TensorConcatenate(new[] { tensor2D, zeros }, axis: 1);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Check that adjacency matrix is set
        // NOTE: Sparse aggregation via edge indices is not yet implemented for MessagePassingLayer
        if (_adjacencyMatrix == null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set using SetAdjacencyMatrix before calling Forward. " +
                "Sparse edge-based aggregation is not yet implemented for MessagePassingLayer.");
        }

        // Store original shape for any-rank tensor support
        _originalInputShape = input._shape;
        int rank = input.Shape.Length;

        // Handle any-rank tensor: need at least 2D for [nodes, features] or 3D for [batch, nodes, features]
        Tensor<T> processInput;
        int batchSize;
        int numNodes;

        if (rank == 2)
        {
            // 2D: [nodes, features] - single unbatched graph
            batchSize = 1;
            numNodes = input.Shape[0];
            processInput = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1]]);
        }
        else
        {
            // 3D+: [batch, nodes, features] or [..., nodes, features]
            batchSize = input.Shape[0];
            numNodes = input.Shape[1];
            processInput = input;
            if (rank > 3)
            {
                // Flatten extra dimensions into batch
                int flatBatch = 1;
                for (int d = 0; d < rank - 2; d++)
                    flatBatch *= input.Shape[d];
                batchSize = flatBatch;
                numNodes = input.Shape[rank - 2];
                processInput = Engine.Reshape(input, [flatBatch, input.Shape[rank - 2], input.Shape[rank - 1]]);
            }
        }

        // Steps 1+2 (message MLP + masked aggregation), bulk-vectorized.
        // ----------------------------------------------------------------
        // Original implementation walked every (b, i, j) edge in scalar:
        // built a per-edge messageInput vector, ran a 2-layer MLP on it, then
        // gated by adjacency before summing. That was
        //   O(B Â· NÂ² Â· (2Â·F + edgeF) Â· M)   per MLP-layer-1 NumOps.Add chain
        //   + O(B Â· NÂ² Â· MÂ²) for layer 2 + O(B Â· NÂ² Â· M) for aggregation
        // of virtual NumOps dispatches â€” JIT can't inline through INumericOps.
        //
        // Pytorch / torch_geometric handles this as bulk tensor ops:
        //   1. broadcast src/tgt features into [B, N, N, F] tiles
        //   2. concat with edge features along the feature axis
        //   3. flatten (BÂ·NÂ·N) edges into a 2D matrix and run the MLP
        //      via two TensorMatMul + bias + ReLU steps
        //   4. mask non-adjacent edges by multiplying by adjacency
        //   5. sum-aggregate over the j axis with ReduceSum
        // This keeps the layer's externally visible behavior identical
        // (skipped-edge messages stay zero post-mask) while replacing
        // ~10â¹ scalar dispatches with ~10 Engine ops on a typical graph.

        // Tile node features for source (j) and target (i) sides:
        //   src[B, i, j, F] = processInput[B, j, F]   (rows of i broadcast)
        //   tgt[B, i, j, F] = processInput[B, i, F]   (cols of j broadcast)
        var srcExpanded = Engine.Reshape(processInput, [batchSize, 1, numNodes, _inputFeatures]);
        var srcTile = Engine.TensorTile(srcExpanded, [1, numNodes, 1, 1]);
        var tgtExpanded = Engine.Reshape(processInput, [batchSize, numNodes, 1, _inputFeatures]);
        var tgtTile = Engine.TensorTile(tgtExpanded, [1, 1, numNodes, 1]);

        // Concat src + tgt (+ edge) along the feature axis to form per-edge input.
        Tensor<T> messageInput;
        if (_useEdgeFeatures && _edgeFeatureDim > 0)
        {
            if (_edgeFeatures is null)
                throw new InvalidOperationException("This layer was built with useEdgeFeatures. Call SetEdgeFeatures before Forward.");
            if (_edgeFeatures.Shape[0] != batchSize || _edgeFeatures.Shape[1] != numNodes * numNodes
                || _edgeFeatures.Shape[2] != _edgeFeatureDim)
            {
                throw new InvalidOperationException(
                    $"Edge features must have shape [{batchSize}, {numNodes * numNodes}, {_edgeFeatureDim}] for this input, " +
                    $"but have [{string.Join(", ", _edgeFeatures.Shape.ToArray())}].");
            }

            int edgeFeatDim = _edgeFeatures.Shape[2];
            // _edgeFeatures is stored as [batch, numNodes*numNodes, edgeFeatDim]
            // â€” reshape to [batch, numNodes, numNodes, edgeFeatDim] so it concats
            // cleanly with the [B, N, N, F] node tiles.
            var edgeTile = Engine.Reshape(_edgeFeatures, [batchSize, numNodes, numNodes, edgeFeatDim]);
            messageInput = Engine.TensorConcatenate(new[] { srcTile, tgtTile, edgeTile }, axis: 3);
        }
        else
        {
            messageInput = Engine.TensorConcatenate(new[] { srcTile, tgtTile }, axis: 3);
        }

        // Flatten (B, N, N) edges into 2D for the MLP: [B*N*N, MessageInputDim].
        int messageInputDim = messageInput.Shape[3];
        int totalEdges = batchSize * numNodes * numNodes;
        var inputFlat = Engine.Reshape(messageInput, [totalEdges, messageInputDim]);

        // Layer 1: input @ W1 + b1, ReLU.
        var bias1Broadcast = Engine.Reshape(_messageBias1, [1, _messageFeatures]);
        var hidden = Engine.TensorMatMul(inputFlat, _messageWeights1);
        hidden = Engine.TensorAdd(hidden, bias1Broadcast);
        hidden = Engine.ReLU(hidden);

        // Layer 2: hidden @ W2 + b2.
        var bias2Broadcast = Engine.Reshape(_messageBias2, [1, _messageFeatures]);
        var messagesFlat = Engine.TensorMatMul(hidden, _messageWeights2);
        messagesFlat = Engine.TensorAdd(messagesFlat, bias2Broadcast);

        // Mask non-adjacent edges by multiplying by adjacency. Reshape adjacency
        // to [B, N, N, 1] so it broadcasts across the message-feature axis. For
        // 2D adjacency, prepend a singleton batch dim.
        var messages4D = Engine.Reshape(messagesFlat, [batchSize, numNodes, numNodes, _messageFeatures]);
        var adjShape = _adjacencyMatrix.Shape.Length == 2
            ? new[] { 1, numNodes, numNodes, 1 }
            : new[] { batchSize, numNodes, numNodes, 1 };
        var adjBroadcastable = Engine.Reshape(_adjacencyMatrix, adjShape);
        var maskedMessages = Engine.TensorMultiply(messages4D, adjBroadcastable);

        // Step 2: aggregate by summing over the j axis (axis=2 of [B, N(i), N(j), M]).
        var aggregated = Engine.ReduceSum(maskedMessages, new[] { 2 }, keepDims: false);

        // Step 3: Update node features (GRU), bulk-vectorized.
        // ----------------------------------------------------------------
        // Original implementation walked every (b, i, f) cell in scalar to compute
        // reset = Ïƒ(b_r + inputÂ·W_r + aggÂ·W_mr), update = Ïƒ(b_u + inputÂ·W_u + aggÂ·W_mu),
        // and out = (1-update) * pad(input) + update * pad(agg). Each cell did
        // (inputFeatures + messageFeatures) NumOps.Multiply/Add dispatches â€”
        // (BÂ·NÂ·outputFeatures) cells per gate.
        //
        // The matmul / sigmoid / add chain is expressible as bulk Engine ops on
        // the full [B, N, *] tensors; the only complication is the conditional
        // slice/pad in the final output combiner when outputFeatures doesn't
        // match inputFeatures or messageFeatures.

        // Flatten [B, N, *] to [BÂ·N, *] so the projection matmuls work on 2D
        // operands and the broadcast-add on biases stays simple.
        int bn = batchSize * numNodes;
        var inputFlatBN = Engine.Reshape(processInput, [bn, _inputFeatures]);
        var aggFlatBN = Engine.Reshape(aggregated, [bn, _messageFeatures]);

        // Reset gate: Ïƒ(input @ W_r + agg @ W_mr + b_r)
        var resetBiasBcast = Engine.Reshape(_resetBias, [1, _outputFeatures]);
        var resetLogitsFlat = Engine.TensorMatMul(inputFlatBN, _resetWeights);
        resetLogitsFlat = Engine.TensorAdd(resetLogitsFlat, Engine.TensorMatMul(aggFlatBN, _resetMessageWeights));
        resetLogitsFlat = Engine.TensorAdd(resetLogitsFlat, resetBiasBcast);
        var resetFlat = Engine.Sigmoid(resetLogitsFlat);

        // Update gate: Ïƒ(input @ W_u + agg @ W_mu + b_u)
        var updateBiasBcast = Engine.Reshape(_updateBias, [1, _outputFeatures]);
        var updateLogitsFlat = Engine.TensorMatMul(inputFlatBN, _updateWeights);
        updateLogitsFlat = Engine.TensorAdd(updateLogitsFlat, Engine.TensorMatMul(aggFlatBN, _updateMessageWeights));
        updateLogitsFlat = Engine.TensorAdd(updateLogitsFlat, updateBiasBcast);
        var updateFlat = Engine.Sigmoid(updateLogitsFlat);

        // Output combiner: (1 - update) * input_padded + update * candidate.
        // The original conditional `f < inputFeatures ? processInput : 0` zeros
        // any feature-axis index that exceeds the input/message feature width.
        // Build padded versions explicitly so the elementwise multiply works on
        // matching [BÂ·N, outputFeatures] tensors.
        var inputPaddedFlat = PadOrSliceLastAxis(inputFlatBN, _inputFeatures, _outputFeatures);
        Tensor<T> candidateFlat;
        if (_candidateState)
        {
            // Candidate: tanh(agg @ W + (reset * state) @ U + b)
            candidateFlat = Engine.TensorMatMul(aggFlatBN, _candidateMessageWeights);
            candidateFlat = Engine.TensorAdd(candidateFlat,
                Engine.TensorMatMul(Engine.TensorMultiply(resetFlat, inputPaddedFlat), _candidateWeights));
            candidateFlat = Engine.TensorAdd(candidateFlat, Engine.Reshape(_candidateBias, [1, _outputFeatures]));
            candidateFlat = Engine.Tanh(candidateFlat);
        }
        else
        {
            candidateFlat = PadOrSliceLastAxis(aggFlatBN, _messageFeatures, _outputFeatures);
        }

        // out = (1 - update) * inputPadded + update * candidate
        var oneMinusUpdate = Engine.ScalarMinusTensor(NumOps.One, updateFlat);
        var oldContribution = Engine.TensorMultiply(oneMinusUpdate, inputPaddedFlat);
        var newContribution = Engine.TensorMultiply(updateFlat, candidateFlat);
        var outputFlat = Engine.TensorAdd(oldContribution, newContribution);
        var output = Engine.Reshape(outputFlat, [batchSize, numNodes, _outputFeatures]);

        return ApplyActivation(output);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (_messageWeights1Gradient == null || _messageWeights2Gradient == null ||
            _updateWeightsGradient == null || _updateMessageWeightsGradient == null ||
            _resetWeightsGradient == null || _resetMessageWeightsGradient == null ||
            _messageBias1Gradient == null || _messageBias2Gradient == null ||
            _updateBiasGradient == null || _resetBiasGradient == null)
        {
            throw new InvalidOperationException("Backward must be called before UpdateParameters.");
        }

        // Update all weights using Engine operations
        var scaledGrad = Engine.TensorMultiplyScalar(_messageWeights1Gradient, learningRate);
        Engine.TensorSubtractInPlace(_messageWeights1, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_messageWeights2Gradient, learningRate);
        Engine.TensorSubtractInPlace(_messageWeights2, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_updateWeightsGradient, learningRate);
        Engine.TensorSubtractInPlace(_updateWeights, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_updateMessageWeightsGradient, learningRate);
        Engine.TensorSubtractInPlace(_updateMessageWeights, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_resetWeightsGradient, learningRate);
        Engine.TensorSubtractInPlace(_resetWeights, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_resetMessageWeightsGradient, learningRate);
        Engine.TensorSubtractInPlace(_resetMessageWeights, scaledGrad);

        // Update biases
        scaledGrad = Engine.TensorMultiplyScalar(_messageBias1Gradient, learningRate);
        Engine.TensorSubtractInPlace(_messageBias1, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_messageBias2Gradient, learningRate);
        Engine.TensorSubtractInPlace(_messageBias2, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_updateBiasGradient, learningRate);
        Engine.TensorSubtractInPlace(_updateBias, scaledGrad);

        scaledGrad = Engine.TensorMultiplyScalar(_resetBiasGradient, learningRate);
        Engine.TensorSubtractInPlace(_resetBias, scaledGrad);
    }

    /// <summary>
    /// Gets all trainable parameters as a list of tensors.
    /// </summary>
    /// <returns>A list containing all trainable parameter tensors.</returns>
    public List<Tensor<T>> GetParameterTensors()
    {
        var parameters = new List<Tensor<T>>
        {
            _messageWeights1,
            _messageWeights2,
            _messageBias1,
            _messageBias2,
            _updateWeights,
            _updateMessageWeights,
            _updateBias,
            _resetWeights,
            _resetMessageWeights,
            _resetBias
        };

        if (_candidateState)
        {
            parameters.Add(_candidateMessageWeights);
            parameters.Add(_candidateWeights);
            parameters.Add(_candidateBias);
        }

        if (_edgeWeights != null)
        {
            parameters.Add(_edgeWeights);
        }

        return parameters;
    }

    /// <summary>
    /// Sets all trainable parameters from a list of tensors.
    /// </summary>
    /// <param name="parameters">The list of parameter tensors to set.</param>
    public void SetParameterTensors(List<Tensor<T>> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var current = GetParameterTensors();
        if (parameters.Count != current.Count)
            throw new ArgumentException($"Expected {current.Count} parameter tensors, but got {parameters.Count}");
        for (int i = 0; i < current.Count; i++)
        {
            if (!parameters[i].Shape.ToArray().SequenceEqual(current[i].Shape.ToArray()))
            {
                throw new ArgumentException(
                    $"Parameter tensor {i} has shape [{string.Join(", ", parameters[i].Shape.ToArray())}], expected " +
                    $"[{string.Join(", ", current[i].Shape.ToArray())}].", nameof(parameters));
            }
        }

        // Copied into the registered tensors, so training, saving and the parameter vector see the new values.
        for (int i = 0; i < current.Count; i++)
            Engine.TensorCopy(parameters[i], current[i]);
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        _messageWeights1Gradient = null;
        _messageWeights2Gradient = null;
        _messageBias1Gradient = null;
        _messageBias2Gradient = null;
        _updateWeightsGradient = null;
        _updateMessageWeightsGradient = null;
        _updateBiasGradient = null;
        _resetWeightsGradient = null;
        _resetMessageWeightsGradient = null;
        _resetBiasGradient = null;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _messageWeights1Gradient = null;
        _messageWeights2Gradient = null;
        _messageBias1Gradient = null;
        _messageBias2Gradient = null;
        _updateWeightsGradient = null;
        _updateMessageWeightsGradient = null;
        _updateBiasGradient = null;
        _resetWeightsGradient = null;
        _resetMessageWeightsGradient = null;
        _resetBiasGradient = null;

        // Clear GPU cache
        ClearGpuCache();
    }

    /// <summary>
    /// Clears GPU cache tensors and gradients.
    /// </summary>
    private void ClearGpuCache()
    {
        _gpuEdgeSrcIndices?.Dispose();
        _gpuEdgeSrcIndices = null;
        _gpuEdgeTgtIndices?.Dispose();
        _gpuEdgeTgtIndices = null;
        _gpuEdgeConcatCache?.Dispose();
        _gpuEdgeConcatCache = null;
        _gpuMsgHiddenCache?.Dispose();
        _gpuMsgHiddenCache = null;
        _gpuMsgCache?.Dispose();
        _gpuMsgCache = null;
        _gpuAggregatedCache?.Dispose();
        _gpuAggregatedCache = null;
        _gpuResetGateCache?.Dispose();
        _gpuResetGateCache = null;
        _gpuUpdateGateCache?.Dispose();
        _gpuUpdateGateCache = null;
        _gpuPreActivationCache?.Dispose();
        _gpuPreActivationCache = null;

        _gpuMsgWeights1Gradient?.Dispose();
        _gpuMsgWeights1Gradient = null;
        _gpuMsgWeights2Gradient?.Dispose();
        _gpuMsgWeights2Gradient = null;
        _gpuMsgBias1Gradient?.Dispose();
        _gpuMsgBias1Gradient = null;
        _gpuMsgBias2Gradient?.Dispose();
        _gpuMsgBias2Gradient = null;
        _gpuUpdateWeightsGradient?.Dispose();
        _gpuUpdateWeightsGradient = null;
        _gpuUpdateMsgWeightsGradient?.Dispose();
        _gpuUpdateMsgWeightsGradient = null;
        _gpuUpdateBiasGradient?.Dispose();
        _gpuUpdateBiasGradient = null;
        _gpuResetWeightsGradient?.Dispose();
        _gpuResetWeightsGradient = null;
        _gpuResetMsgWeightsGradient?.Dispose();
        _gpuResetMsgWeightsGradient = null;
        _gpuResetBiasGradient?.Dispose();
        _gpuResetBiasGradient = null;
    }

}
