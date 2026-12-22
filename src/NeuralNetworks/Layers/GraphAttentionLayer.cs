using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements Graph Attention Network (GAT) layer for processing graph-structured data with attention mechanisms.
/// </summary>
/// <remarks>
/// <para>
/// Graph Attention Networks (GAT) introduced by Veličković et al. use attention mechanisms to learn
/// the relative importance of neighboring nodes. Unlike standard GCN which treats all neighbors equally,
/// GAT can assign different weights to different neighbors, allowing the model to focus on the most
/// relevant connections. The layer uses multi-head attention for robustness and expressiveness.
/// </para>
/// <para>
/// The attention mechanism computes: α_ij = softmax(LeakyReLU(a^T [Wh_i || Wh_j]))
/// where α_ij is the attention coefficient from node j to node i, W is a weight matrix,
/// h_i and h_j are node features, a is the attention vector, and || denotes concatenation.
/// </para>
/// <para>
/// <b>Production-Ready Features:</b>
/// <list type="bullet">
/// <item>Fully vectorized operations using IEngine for GPU acceleration</item>
/// <item>Tensor-based weights for all parameters</item>
/// <item>Dual backward pass: BackwardManual() for efficiency, BackwardViaAutodiff() for accuracy</item>
/// <item>Full gradient computation through attention mechanism</item>
/// <item>Complete GetParameters()/SetParameters() for model persistence</item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = true, ChangesShape = true, Cost = ComputeCost.High, TestInputShape = "4, 8", TestConstructorArgs = "8, 4, 2", TestSetupCode = "var adj = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 4, 4 }); for (int i = 0; i < 4; i++) { adj[i, i] = 1.0; if (i > 0) adj[i, i-1] = 1.0; if (i < 3) adj[i, i+1] = 1.0; } var m = layer.GetType().GetMethod(\"SetAdjacencyMatrix\"); if (m != null) m.Invoke(layer, new object[] { adj });")]
// Rank 2 - [numNodes, inputFeatures] - is the form both forward paths name in their own comments
// ("Original was [numNodes, inputFeatures], output should be [numNodes, outputFeatures]") and the only
// one [LayerProperty(TestInputShape = "4, 8")] exercises. Higher ranks ARE handled, but their node count
// has to agree with the separately-installed adjacency matrix, so a declaration at those ranks would be
// making a claim about a tensor this layer never sees on its own; they are left undeclared deliberately.
//
// The node axis is TensorAxis.Other because there is no shared role for it: graph nodes are neither a
// sequence nor a spatial extent, and calling them Time or Length would licence a causal or convolutional
// layer to consume this output as if the ordering meant something. Other participates in rank checks and
// still resolves Same(), which is all this relation needs.
[TensorLayout(TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Node features: the leading axis is the graph's nodes, sized by the installed adjacency matrix.")]
[TensorLayout(TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class GraphAttentionLayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract, ICompiledBindingSource, IPrimaryWeightDeltaGraphLayer<T>, IGraphPreparingLayer<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// HAND-WRITTEN because the emitted width is not <c>outputFeatures</c> but
    /// <c>_combinedOutputFeatures</c>, and that difference is the whole point of multi-head attention:
    /// <c>concatenateHeads ? checked(outputFeatures * numHeads) : outputFeatures</c>. Both forward paths
    /// end at that field - the sparse one allocates <c>[batchSize, numNodes, _combinedOutputFeatures]</c>,
    /// the dense one concatenates the heads on axis 2 - so declaring <c>Fixed(_outputFeatures)</c> here
    /// would be wrong by a factor of numHeads for every concatenating configuration, which is the default.
    /// </para>
    /// <para>
    /// The node axis is Same: attention re-weights neighbours, it never adds or removes a node.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || _combinedOutputFeatures <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_combinedOutputFeatures)),
        };
    }

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly int _numHeads;
    private readonly bool _concatenateHeads;
    private readonly int _combinedOutputFeatures;
    private readonly T _alpha; // LeakyReLU negative slope
    private readonly double _dropoutRate;
    private readonly Random _random;

    // The parts of the authors' program that only the internal constructor switches on.
    private readonly double _featureDropoutRate;
    private readonly bool _addSelfLoops;
    private readonly bool _useResidual;
    private readonly bool _useAttentionBias;
    private readonly bool _useBiasPerHead;
    private readonly GraphAggregationDirection _aggregationDirection;
    private readonly GraphPreparationCache<T> _preparedGraph = new();

    private bool ProjectsResidual => _useResidual && _inputFeatures != _outputFeatures;

    private bool HasAuthorsParts => _featureDropoutRate > 0.0 || _addSelfLoops || _useResidual || _useAttentionBias || _useBiasPerHead
        || _aggregationDirection != GraphAggregationDirection.EdgeTargets;

    private GraphPreparation Preparation
        => new(_aggregationDirection, _addSelfLoops, GraphNormalization.None, 0.0, ConnectionsOnly: _addSelfLoops);

    /// <summary>Whether the layer adds a self-loop to every node.</summary>
    internal bool AddsSelfLoops => _addSelfLoops;

    GraphAggregationDirection IDirectedGraphLayer.AggregationDirection => _aggregationDirection;

    bool IDirectedGraphLayer.CountsWeights => false;

    object IGraphPreparingLayer<T>.PreparationKey => Preparation;

    Tensor<T> IGraphPreparingLayer<T>.PrepareGraph(Tensor<T> graph, bool isDirected)
        => _preparedGraph.Prepare(graph, isDirected, Preparation, custom: null);

    /// <summary>
    /// Weight tensor for each attention head. Shape: [numHeads, inputFeatures, outputFeatures].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _weights;

    /// <summary>
    /// Attention mechanism parameters tensor. Shape: [numHeads, 2 * outputFeatures].
    /// </summary>
    private Tensor<T> _attentionWeights;

    /// <summary>
    /// Bias tensor for the output transformation: one number per output, or per output of each head.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _bias;

    /// <summary>What each head adds to the collecting node's and the neighbour's score. Shape: [numHeads, 2].</summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(_useAttentionBias))]
    private Tensor<T> _attentionBias;

    /// <summary>The projection of the residual connection. Shape: [numHeads, inputFeatures, outputFeatures].</summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(ProjectsResidual))]
    private Tensor<T> _residualWeights;

    /// <summary>The bias of the residual projection. Shape: [numHeads * outputFeatures].</summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(ProjectsResidual))]
    private Tensor<T> _residualBias;

    /// <summary>
    /// The adjacency matrix defining graph structure.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

    /// <summary>
    /// Helper to get adjacency value - supports both 2D [nodes, nodes] and 3D [batch, nodes, nodes].
    /// </summary>
    private T GetAdjacencyValue(int b, int i, int j)
    {
        if (_adjacencyMatrix == null)
            throw new InvalidOperationException("Adjacency matrix is not set.");
        return _adjacencyMatrix.Shape.Length == 3 ? _adjacencyMatrix[b, i, j] : _adjacencyMatrix[i, j];
    }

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
    /// Gradients for weight parameters.
    /// </summary>
    [Scratch]
    private Tensor<T>? _weightsGradient;

    /// <summary>
    /// Gradients for attention parameters.
    /// </summary>
    [Scratch]
    private Tensor<T>? _attentionWeightsGradient;

    /// <summary>
    /// Gradients for bias parameters.
    /// </summary>
    [Scratch]
    private Tensor<T>? _biasGradient;
    private IGpuBuffer? _gpuTransformedCache;  // [numNodes * outputFeatures * numHeads]
    private IGpuBuffer? _gpuAttentionCache;    // [numNodes * numNodes * numHeads]
    private IGpuBuffer? _gpuPreActivationCache;  // [batchSize * numNodes * outputFeatures] - pre-activation output for backward
    private IGpuBuffer? _gpuPostActivationCache; // [batchSize * numNodes * outputFeatures] - post-activation output for backward
    private IGpuBuffer? _gpuPreLeakyReluCache;   // [batchSize * numHeads * numNodes * numNodes] - pre-LeakyReLU attention scores

    // GPU gradient fields
    private IGpuBuffer? _gpuWeightsGradient;
    private IGpuBuffer? _gpuAttentionWeightsGradient;
    private IGpuBuffer? _gpuBiasGradient;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public int InputFeatures => _inputFeatures;

    /// <inheritdoc/>
    public int OutputFeatures => _outputFeatures;

    /// <summary>
    /// Initializes a new instance of the <see cref="GraphAttentionLayer{T}"/> class.
    /// </summary>
    public GraphAttentionLayer(
        int inputFeatures,
        int outputFeatures,
        int numHeads = 1,
        double alpha = 0.2,
        double dropoutRate = 0.0,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        bool concatenateHeads = false)
        : this(
            inputFeatures,
            outputFeatures,
            numHeads,
            alpha,
            dropoutRate,
            activationFunction,
            initializationStrategy,
            concatenateHeads,
            featureDropoutRate: 0.0,
            addSelfLoops: false,
            useResidual: false,
            useAttentionBias: false,
            useBiasPerHead: false,
            GraphAggregationDirection.EdgeTargets)
    {
    }

    /// <summary>
    /// Initializes a layer with the parts of the authors' program that the other constructor leaves out.
    /// </summary>
    /// <param name="inputFeatures">The width of the input.</param>
    /// <param name="outputFeatures">The width of each head's output.</param>
    /// <param name="numHeads">The number of heads.</param>
    /// <param name="alpha">The slope of the LeakyReLU for negative attention scores.</param>
    /// <param name="dropoutRate">The dropout on the attention coefficients.</param>
    /// <param name="activationFunction">The activation of the combined heads.</param>
    /// <param name="initializationStrategy">The initial weights; null for the default.</param>
    /// <param name="concatenateHeads">Whether the heads are joined instead of averaged.</param>
    /// <param name="featureDropoutRate">The dropout on each head's input and on its projected features.</param>
    /// <param name="addSelfLoops">Whether every node also attends to itself.</param>
    /// <param name="useResidual">Whether each head adds its input, projected when the widths differ.</param>
    /// <param name="useAttentionBias">Whether each head adds two trained numbers to its attention scores.</param>
    /// <param name="useBiasPerHead">Whether averaged heads each have a bias instead of sharing one.</param>
    /// <param name="aggregationDirection">Which end of an edge collects.</param>
    internal GraphAttentionLayer(
        [LayerState] int inputFeatures,
        [LayerState] int outputFeatures,
        [LayerState] int numHeads,
        [LayerState] double alpha,
        [LayerState] double dropoutRate,
        IActivationFunction<T>? activationFunction,
        IInitializationStrategy<T>? initializationStrategy,
        [LayerState] bool concatenateHeads,
        [LayerState] double featureDropoutRate,
        [LayerState] bool addSelfLoops,
        [LayerState] bool useResidual,
        [LayerState] bool useAttentionBias,
        [LayerState] bool useBiasPerHead,
        [LayerState] GraphAggregationDirection aggregationDirection)
        : base(
            [inputFeatures],
            [concatenateHeads ? checked(outputFeatures * numHeads) : outputFeatures],
            activationFunction ?? new IdentityActivation<T>())
    {
        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        _inputFeatures = inputFeatures;
        _outputFeatures = outputFeatures;
        _numHeads = numHeads;
        _concatenateHeads = concatenateHeads;
        _combinedOutputFeatures = concatenateHeads ? checked(outputFeatures * numHeads) : outputFeatures;
        _alpha = NumOps.FromDouble(alpha);
        _dropoutRate = dropoutRate;
        _featureDropoutRate = featureDropoutRate;
        _addSelfLoops = addSelfLoops;
        _useResidual = useResidual;
        _useAttentionBias = useAttentionBias;
        _useBiasPerHead = useBiasPerHead;
        _aggregationDirection = aggregationDirection;
        // From the layer's seed when there is one, so that the weights and the dropout masks can be reproduced.
        _random = RandomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : RandomHelper.CreateSecureRandom();

        _weights = new Tensor<T>([_numHeads, _inputFeatures, _outputFeatures]);
        _attentionWeights = new Tensor<T>([_numHeads, 2 * _outputFeatures]);
        _bias = new Tensor<T>([_useBiasPerHead ? checked(_numHeads * _outputFeatures) : _combinedOutputFeatures]);
        _attentionBias = _useAttentionBias ? new Tensor<T>([_numHeads, 2]) : new Tensor<T>([0]);
        _residualWeights = ProjectsResidual ? new Tensor<T>([_numHeads, _inputFeatures, _outputFeatures]) : new Tensor<T>([0]);
        _residualBias = new Tensor<T>([ProjectsResidual ? checked(_numHeads * _outputFeatures) : 0]);

        InitializeParameters();
        if (HasAuthorsParts && initializationStrategy is null)
        {
            // tf.layers.conv1d: Glorot-uniform kernels, one per head, and biases of 0.
            FillGlorotUniform(_weights, _inputFeatures, _outputFeatures);
            FillGlorotUniform(_attentionWeights, _outputFeatures, 1);
        }

        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_attentionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        if (_useAttentionBias)
        {
            _attentionBias.Fill(NumOps.Zero);
            RegisterTrainableParameter(_attentionBias, PersistentTensorRole.Biases);
        }

        if (ProjectsResidual)
        {
            FillGlorotUniform(_residualWeights, _inputFeatures, _outputFeatures);
            _residualBias.Fill(NumOps.Zero);
            RegisterTrainableParameter(_residualWeights, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_residualBias, PersistentTensorRole.Biases);
        }
    }

    private void FillGlorotUniform(Tensor<T> tensor, int fanIn, int fanOut)
    {
        double limit = Math.Sqrt(6.0 / (fanIn + fanOut));
        var values = tensor.AsWritableSpan();
        for (int i = 0; i < values.Length; i++)
            values[i] = NumOps.FromDouble(((_random.NextDouble() * 2.0) - 1.0) * limit);
    }

    /// <summary>
    /// Initializes layer parameters using Xavier/Glorot initialization with Engine operations.
    /// </summary>
    private void InitializeParameters()
    {
        // Xavier initialization for weights
        InitializeTensor(_weights, _inputFeatures, _outputFeatures);

        // Initialize attention weights as (rand − 0.5)·scale, drawing the random tensor from the
        // SEEDED _random (CreateRandom(Random, …) — not the process-shared CreateRandom(shape)
        // overload that made this init order/platform-dependent). The vectorized Engine subtract +
        // scalar-multiply are kept as-is.
        T attentionScale = NumOps.Sqrt(NumOps.FromDouble(1.0 / _outputFeatures));
        var randomAttn = Tensor<T>.CreateRandom(_random, _attentionWeights._shape);
        var halfTensor = new Tensor<T>(_attentionWeights._shape);
        halfTensor.Fill(NumOps.FromDouble(0.5));
        var shiftedAttn = Engine.TensorSubtract(randomAttn, halfTensor);
        var scaledAttn = Engine.TensorMultiplyScalar(shiftedAttn, attentionScale);
        scaledAttn.CopyTo(_attentionWeights.AsWritableSpan());

        // Initialize bias to zero
        _bias.Fill(NumOps.Zero);
    }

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

    /// <summary>
    /// Sets the edge list representation of the graph structure for sparse aggregation.
    /// </summary>
    /// <param name="sourceIndices">Tensor containing source node indices for each edge. Shape: [numEdges].</param>
    /// <param name="targetIndices">Tensor containing target node indices for each edge. Shape: [numEdges].</param>
    /// <remarks>
    /// <para>
    /// This method provides an edge-list representation of the graph, enabling memory-efficient
    /// sparse attention computation using the Engine's GraphAttention operations. This is the
    /// recommended approach for production GAT workloads with large sparse graphs.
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

        if (HasAuthorsParts)
        {
            throw new NotSupportedException(
                "This layer was built by a network that prepares the graph itself. Use SetAdjacencyMatrix.");
        }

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

    /// <summary>The primary-weight delta of the forward in progress (see <see cref="IPrimaryWeightDeltaGraphLayer{T}"/>), else null.</summary>
    [Scratch]
    [KeepsActivation("Not an activation: the LoRA weight delta is read by this same forward and cleared when it returns.")]
    private Tensor<T>? _primaryWeightDelta;

    /// <inheritdoc/>
    (int Rows, int Columns) IPrimaryWeightDeltaGraphLayer<T>.PrimaryWeightShape => (_inputFeatures, _outputFeatures);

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
    private Tensor<T> EffectiveWeights => _primaryWeightDelta is null ? _weights : Engine.TensorAdd(_weights, Engine.Reshape(_primaryWeightDelta, [1, _inputFeatures, _outputFeatures]));

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Check that either adjacency matrix or edge indices are set
        if (_adjacencyMatrix == null && !_useSparseAggregation)
        {
            throw new InvalidOperationException(
                "Graph structure must be set using SetAdjacencyMatrix or SetEdges before calling Forward.");
        }

        var effectiveWeights = EffectiveWeights;

        // Store original shape for any-rank tensor support
        _originalInputShape = input._shape;
        int rank = input.Shape.Length;

        // Handle any-rank tensor: ensure 3D [batch, numNodes, inputFeatures]
        Tensor<T> processInput;
        int batchSize;
        int numNodes;

        if (rank == 1)
        {
            // [inputFeatures] -> [1, 1, inputFeatures]
            batchSize = 1;
            numNodes = 1;
            processInput = Engine.Reshape(input, [1, 1, input.Shape[0]]);
        }
        else if (rank == 2)
        {
            // [numNodes, inputFeatures] -> [1, numNodes, inputFeatures]
            batchSize = 1;
            numNodes = input.Shape[0];
            processInput = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1]]);
        }
        else
        {
            // [batch, numNodes, inputFeatures] or higher-rank
            int flatBatch = 1;
            for (int d = 0; d < rank - 2; d++)
                flatBatch *= input.Shape[d];
            batchSize = flatBatch;
            numNodes = input.Shape[rank - 2];
            processInput = Engine.Reshape(input, [flatBatch, input.Shape[rank - 2], input.Shape[rank - 1]]);
        }

        if (HasAuthorsParts)
        {
            var graph = GraphInUse();
            var attended = AttendWithAuthorsParts(processInput, effectiveWeights, graph, batchSize, numNodes);
            return RestoreDenseOutputRank(ApplyActivation(attended), rank, numNodes);
        }

        Tensor<T> output;
        Tensor<T> activatedOutput;

        // Attention dropout (Velickovic et al. 2018 §3.3) acts on the normalized coefficients. The edge-list kernel
        // has no dropout, so a training forward with dropout computes the same per-edge attention with Engine ops
        // over the edge list (EdgeListAttentionWithDropout): O(edges * heads) memory, never an [N, N] adjacency, and
        // each listed edge - a repeated pair included - is its own softmax term, exactly as in the kernel.
        bool edgeListDropout = _useSparseAggregation && _edgeSourceIndices != null && _edgeTargetIndices != null
            && _dropoutRate > 0.0 && IsTrainingMode;
        if (edgeListDropout)
        {
            var edgeOutput = EdgeListAttentionWithDropout(processInput, effectiveWeights, batchSize, numNodes);
            return RestoreDenseOutputRank(ApplyActivation(edgeOutput), rank, numNodes);
        }

        if (_useSparseAggregation && _edgeSourceIndices != null && _edgeTargetIndices != null && !edgeListDropout)
        {
            // Sparse aggregation using Engine.MultiHeadGraphAttention (production-recommended). An edge
            // (source j, target i) is the dense adjacency entry adjacency[i, j]: node i aggregates from j with
            // e_ij = LeakyReLU(a_self . Wh_i + a_neigh . Wh_j), softmax over i's incoming edges. _attentionWeights
            // is laid out as [numHeads, 2 * outputFeatures]: the self half [0, outputFeatures) scores the target
            // node, the neighbour half [outputFeatures, 2 * outputFeatures) the source node, exactly as the dense
            // path reads them, so the edge-list and dense-adjacency paths give the same output.
            var attnWeightsSelf = Engine.TensorSlice(_attentionWeights, [0, 0], [_numHeads, _outputFeatures]);
            var attnWeightsNeighbour = Engine.TensorSlice(_attentionWeights, [0, _outputFeatures], [_numHeads, _outputFeatures]);

            // The engine op is batched over [batch, nodes, features]: the whole batch goes in one call (a
            // per-graph slice would drop the batch axis the op requires).
            var aggregatedSparse = Engine.MultiHeadGraphAttention(
                processInput,
                _edgeSourceIndices,
                _edgeTargetIndices,
                effectiveWeights,
                attnWeightsNeighbour,
                attnWeightsSelf,
                NumOps.ToDouble(_alpha),
                concatenate: _concatenateHeads,
                out _);

            output = Engine.TensorAdd(aggregatedSparse, Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]));

            activatedOutput = ApplyActivation(output);

            // Reshape output to match original input rank
            Tensor<T> sparseReshaped;
            if (rank == 1)
            {
                sparseReshaped = Engine.Reshape(activatedOutput, [_combinedOutputFeatures]);
            }
            else if (rank == 2)
            {
                sparseReshaped = Engine.Reshape(activatedOutput, [numNodes, _combinedOutputFeatures]);
            }
            else
            {
                if (_originalInputShape == null)
                {
                    throw new InvalidOperationException("Original input shape was not captured.");
                }
                var originalShape = _originalInputShape;
                var outputShape = new int[rank];
                for (int d = 0; d < rank - 2; d++)
                    outputShape[d] = originalShape[d];
                outputShape[rank - 2] = numNodes;
                outputShape[rank - 1] = _combinedOutputFeatures;
                sparseReshaped = Engine.Reshape(activatedOutput, outputShape);
            }

            return sparseReshaped;
        }

        // Dense aggregation path — FULLY ON-TAPE (autodiff-differentiable). The prior
        // implementation ran the per-head transform, attention scores, softmax and
        // aggregation through raw Tensor.GetCpuData()/SetFlat round-trips (ExtractHeadWeight,
        // Set3DSliceIn4DForHead, ComputeAttentionScores, Get2DSliceFrom4D). That disconnected
        // the entire per-head computation from the autodiff tape: _weights and _attentionWeights
        // received ZERO gradient (frozen attention that never learns) and the tape reading the
        // raw-written leaf tensors corrupted training to NaN over many iterations
        // (GraphAttentionNetwork MoreData / Clone). This version keeps the paper-faithful GAT
        // mechanism (Velickovic et al. 2018: e_ij = LeakyReLU(a_self·Wh_i + a_neigh·Wh_j);
        // softmax over neighbours; dropout on the normalized coefficients, §3.3) but expresses
        // every step with Engine ops that reference the ACTUAL parameter tensors, so autodiff
        // derives exact gradients for _weights, _attentionWeights and _bias.
        var adjacency = _adjacencyMatrix;
        bool adjacency2D = (adjacency ?? throw new InvalidOperationException("adjacency is null where it is required.")).Shape.Length == 2;
        T maskNegInf = NumOps.FromDouble(-1e9);

        // The masked dense attention below, computed over the graph's edges only. A row's softmax over its stored
        // neighbours is exactly the dense softmax with the -1e9 additive mask: every masked entry contributes
        // exp(-1e9 - max) = 0, so the coefficients, the dropout on them and the aggregation agree, at O(edges * heads)
        // instead of O(nodes^2 * heads) work and memory (the dense path materializes several [N, N] tensors per head
        // and rebuilds the mask and the dropout mask on the host every forward). The CSR pattern is only used when every
        // row has an edge; a graph with an isolated node takes the dense path, which gives that node zero aggregation.
        // A training step's own adjacency (GraphStepAdjacency), while a compiled plan traces the step, is a plan input
        // that every replay refreshes: a CSR pattern or mask built from it on the host here would be frozen into the
        // plan with the traced step's graph. Such a forward takes the dense path with the mask recorded from the live
        // adjacency instead. A graph that stays fixed across steps (the layer's own) keeps the sparse kernel.
        bool graphIsReplayedData = IsReplayedData(adjacency);
        var csr = CsrAttentionOperations<T>.Available;
        var csrGraph = csr is not null && adjacency2D && adjacency.Shape[0] == numNodes && UseSparseAttention && !graphIsReplayedData
            ? GetCsrGraph(adjacency, csr) : null;
        if (csrGraph is not null && csr is not null)
        {
            // Wh for every head at once: [B*N, in] @ [in, H*F], laid out [B, N, H, F] as the CSR op reads it.
            var allHeadWeights = _numHeads == 1
                ? Engine.Reshape(effectiveWeights, [_inputFeatures, _outputFeatures])
                : Engine.Reshape(Engine.TensorPermute(effectiveWeights, [1, 0, 2]), [_inputFeatures, _numHeads * _outputFeatures]);
            var transformedAll = Engine.TensorMatMul(
                Engine.Reshape(processInput, [batchSize * numNodes, _inputFeatures]), allHeadWeights);
            bool dropoutActive = _dropoutRate > 0.0 && IsTrainingMode;
            var aggregatedAll = csr.Aggregate(Engine, transformedAll, _attentionWeights, csrGraph,
                NumOps.ToDouble(_alpha), dropoutActive ? _dropoutRate : 0.0, dropoutActive ? _random : null);
            var combinedSparse = _concatenateHeads || _numHeads == 1
                ? Engine.Reshape(aggregatedAll, [batchSize, numNodes, _combinedOutputFeatures])
                : Engine.ReduceMean(Engine.Reshape(aggregatedAll, [batchSize, numNodes, _numHeads, _outputFeatures]), [2], keepDims: false);
            var sparseBias = Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]);
            var activatedSparse = ApplyActivation(Engine.TensorAdd(combinedSparse, sparseBias));
            return RestoreDenseOutputRank(activatedSparse, rank, numNodes);
        }

        // The additive attention mask depends only on the batch element (adjacency[b]), not the
        // head, so build it once per batch element instead of recomputing the identical O(numNodes^2)
        // mask _numHeads times per element inside the (h, b) nest. It is a constant tensor (not a
        // tape parameter), so the same instance can be reused across heads.
        var perBatchMasks = new Tensor<T>[batchSize];
        // A node with no neighbour (an all-zero adjacency row, e.g. no self-loop) has every entry of its row masked,
        // and the softmax of a fully masked row is a uniform 1/N over ALL nodes - it would aggregate features of nodes
        // it is not connected to. Its neighbourhood is empty, so its aggregation must be zero (as in PyG / DGL with an
        // empty neighbourhood): [N, 1] row gates, 1 where the row has an edge (its mask row max is 0), else 0.
        var perBatchRowGates = new Tensor<T>[batchSize];
        for (int b = 0; b < batchSize; b++)
        {
            perBatchMasks[b] = graphIsReplayedData
                ? RecordedAttentionMask(adjacency, adjacency2D, b, numNodes, maskNegInf)
                : BuildAttentionMask(adjacency, adjacency2D, b, numNodes, maskNegInf);
            // Engine ops over the mask (no host read), so a compiled plan replays them on each step's adjacency.
            perBatchRowGates[b] = Engine.TensorEquals(
                Engine.ReduceMax(perBatchMasks[b], new[] { 1 }, true), NumOps.Zero);
        }

        // Retain every head output until the paper's head-combination operation. Hidden
        // GAT layers concatenate heads; the final prediction layer averages them.
        var denseHeadOutputs = new Tensor<T>[_numHeads];
        Tensor<T>? denseHeadSum = null;
        for (int h = 0; h < _numHeads; h++)
        {
            // Head weight [inputFeatures, outputFeatures] sliced from the real _weights tensor
            // ([numHeads, inputFeatures, outputFeatures]) via Engine so the tape connects to it.
            var headWeight = Engine.Reshape(
                Engine.TensorSlice(effectiveWeights, [h, 0, 0], [1, _inputFeatures, _outputFeatures]),
                [_inputFeatures, _outputFeatures]);
            // Wh for every graph in the batch: [batchSize, numNodes, outputFeatures] (on-tape).
            var transformedHead = BatchedMatMul3Dx2D(processInput, headWeight, batchSize, numNodes, _inputFeatures, _outputFeatures);

            // Attention-weight halves for this head, [outputFeatures, 1] (on-tape).
            var attnSelf = Engine.Reshape(
                Engine.TensorSlice(_attentionWeights, [h, 0], [1, _outputFeatures]), [_outputFeatures, 1]);
            var attnNeigh = Engine.Reshape(
                Engine.TensorSlice(_attentionWeights, [h, _outputFeatures], [1, _outputFeatures]), [_outputFeatures, 1]);

            var perBatchOutputs = new Tensor<T>[batchSize];
            for (int b = 0; b < batchSize; b++)
            {
                // Wh for this graph: [numNodes, outputFeatures] (on-tape).
                var wh = Engine.Reshape(
                    Engine.TensorSlice(transformedHead, [b, 0, 0], [1, numNodes, _outputFeatures]),
                    [numNodes, _outputFeatures]);
                // self_i = Wh_i · a_self -> [numNodes, 1]; neigh_j = Wh_j · a_neigh -> [numNodes, 1].
                var selfScores = Engine.TensorMatMul(wh, attnSelf);
                var neighborScores = Engine.TensorMatMul(wh, attnNeigh);
                var neighborRow = Engine.Reshape(neighborScores, [1, numNodes]);
                // e_ij = LeakyReLU(self_i + neigh_j): broadcast [N,1] + [1,N] -> [N,N].
                var scores = Engine.LeakyReLU(Engine.TensorAdd(selfScores, neighborRow), _alpha);
                // Additive mask: 0 where an edge exists, -1e9 where adj == 0, so masked
                // neighbours get ~0 softmax weight (constant tensor, not a tape parameter).
                // Precomputed once per batch element above (head-independent).
                var maskAdd = perBatchMasks[b];
                var maskedScores = Engine.TensorAdd(scores, maskAdd);
                // Softmax over the neighbour axis (axis 1); Engine.Softmax is max-subtracted.
                // A row without neighbours gets zero coefficients instead of the uniform softmax fallback.
                var coeff = Engine.TensorMultiply(Engine.Softmax(maskedScores, 1), perBatchRowGates[b]);
                // Dropout on the normalized attention coefficients (Velickovic 2018 §3.3):
                // inverted, seeded (reproducible), training only. A constant {0, 1/(1-p)} mask
                // multiplied on-tape keeps the aggregation differentiable.
                if (_dropoutRate > 0.0 && IsTrainingMode)
                {
                    var dropMask = BuildAttentionDropoutMask(numNodes, _dropoutRate);
                    coeff = Engine.TensorMultiply(coeff, dropMask);
                }
                // Aggregate neighbour features: [N,N] @ [N,F] -> [N,F] (on-tape).
                var aggregated = Engine.TensorMatMul(coeff, wh);
                perBatchOutputs[b] = Engine.Reshape(aggregated, [1, numNodes, _outputFeatures]);
            }

            var headOutput = batchSize == 1 ? perBatchOutputs[0] : Engine.Concat(perBatchOutputs, 0);
            denseHeadOutputs[h] = headOutput;
            if (!_concatenateHeads)
                denseHeadSum = denseHeadSum is null ? headOutput : Engine.TensorAdd(denseHeadSum, headOutput);
        }

        var combinedHeads = _concatenateHeads
            ? Engine.Concat(denseHeadOutputs, 2)
            : Engine.TensorDivideScalar((denseHeadSum ?? throw new InvalidOperationException("denseHeadSum is null where it is required.")), NumOps.FromDouble(_numHeads));
        var denseBias = Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]);
        output = Engine.TensorAdd(combinedHeads, denseBias);

        activatedOutput = ApplyActivation(output);
        return RestoreDenseOutputRank(activatedOutput, rank, numNodes);
    }

    /// <summary>Reshapes a [batch, nodes, combinedFeatures] output back to the input's rank.</summary>
    private static bool IsReplayedData(Tensor<T> graph)
        => AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsInferenceTrace
            && GraphStepAdjacency<T>.IsStepData(graph);

    // The network prepares the graphs of a training step before it runs.
    private Tensor<T> GraphInUse()
    {
        var graph = _adjacencyMatrix ?? throw new InvalidOperationException("The graph must be set before the layer runs.");
        return GraphStepAdjacency<T>.IsStepData(graph) ? graph : _preparedGraph.Prepare(graph, isDirected: false, Preparation, custom: null);
    }

    /// <summary>
    /// The authors' attn_head for every head at once: dropout on each head's own copy of the input, on the coefficients and
    /// on the values, scores from the projected features before that last dropout, and a residual connection.
    /// </summary>
    private Tensor<T> AttendWithAuthorsParts(Tensor<T> input, Tensor<T> weights, Tensor<T> graph, int batchSize, int numNodes)
    {
        int rows = batchSize * numNodes;
        bool dropsFeatures = _featureDropoutRate > 0.0 && IsTrainingMode;
        double coefficientDropout = IsTrainingMode ? _dropoutRate : 0.0;
        var nodes = Engine.Reshape(input, [rows, _inputFeatures]);
        var headInputs = dropsFeatures
            ? DropFeatures(Engine.TensorTile(Engine.Reshape(nodes, [1, rows, _inputFeatures]), [_numHeads, 1, 1]))
            : null;
        var projected = ProjectHeads(nodes, headInputs, weights);
        var (features, attention) = ScoredFeatures(projected, dropsFeatures ? DropFeatures(projected) : null);

        int width = features.Shape[2];
        var csr = CsrAttentionOperations<T>.Available;
        var pattern = csr is not null && graph.Rank == 2 && UseSparseAttention && !IsReplayedData(graph) ? GetCsrGraph(graph, csr) : null;
        Tensor<T> attended;
        if (csr is not null && pattern is not null)
        {
            attended = csr.Aggregate(
                Engine, Engine.Reshape(features, [rows, _numHeads * width]), attention, pattern, NumOps.ToDouble(_alpha),
                coefficientDropout, coefficientDropout > 0.0 ? _random : null);
        }
        else
        {
            var coefficients = Coefficients(features, attention, graph, batchSize, numNodes);
            if (coefficientDropout > 0.0)
            {
                coefficients = Engine.TensorMultiply(
                    coefficients, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(coefficients._shape, _random, coefficientDropout));
            }

            var byHead = Engine.TensorPermute(Engine.Reshape(features, [batchSize, numNodes, _numHeads, width]), [0, 2, 1, 3]);
            attended = Engine.BatchMatMul(
                Engine.Reshape(coefficients, [batchSize * _numHeads, numNodes, numNodes]),
                Engine.Reshape(byHead, [batchSize * _numHeads, numNodes, width]));
            attended = Engine.TensorPermute(Engine.Reshape(attended, [batchSize, _numHeads, numNodes, width]), [0, 2, 1, 3]);
        }

        // The values come first in the features; what follows them only entered the scores.
        attended = Engine.Reshape(attended, [rows, _numHeads, width]);
        if (width != _outputFeatures) attended = Engine.TensorSlice(attended, [0, 0, 0], [rows, _numHeads, _outputFeatures]);
        if (_useBiasPerHead) attended = Engine.TensorAdd(attended, Engine.Reshape(_bias, [1, _numHeads, _outputFeatures]));
        if (_useResidual) attended = Engine.TensorAdd(attended, Residual(nodes, headInputs, rows));

        var combined = _concatenateHeads || _numHeads == 1
            ? Engine.Reshape(attended, [batchSize, numNodes, _combinedOutputFeatures])
            : Engine.Reshape(Engine.ReduceMean(attended, [1], keepDims: false), [batchSize, numNodes, _outputFeatures]);
        return _useBiasPerHead ? combined : Engine.TensorAdd(combined, Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]));
    }

    private Tensor<T> DropFeatures(Tensor<T> values)
        => Engine.TensorMultiply(
            values, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(values._shape, _random, _featureDropoutRate));

    // [rows, heads, outputFeatures]
    private Tensor<T> ProjectHeads(Tensor<T> nodes, Tensor<T>? headInputs, Tensor<T> weights)
    {
        if (headInputs is not null) return Engine.TensorPermute(Engine.BatchMatMul(headInputs, weights), [1, 0, 2]);
        var allHeads = Engine.Reshape(Engine.TensorPermute(weights, [1, 0, 2]), [_inputFeatures, _numHeads * _outputFeatures]);
        return Engine.Reshape(Engine.TensorMatMul(nodes, allHeads), [nodes.Shape[0], _numHeads, _outputFeatures]);
    }

    private Tensor<T> Residual(Tensor<T> nodes, Tensor<T>? headInputs, int rows)
    {
        if (ProjectsResidual)
        {
            return Engine.TensorAdd(
                ProjectHeads(nodes, headInputs, _residualWeights), Engine.Reshape(_residualBias, [1, _numHeads, _outputFeatures]));
        }

        return headInputs is not null
            ? Engine.TensorPermute(headInputs, [1, 0, 2])
            : Engine.TensorTile(Engine.Reshape(nodes, [rows, 1, _inputFeatures]), [1, _numHeads, 1]);
    }

    // The attention operations score and aggregate the same features. Values that differ from the scored features, and the
    // attention bias, therefore become extra features: [values, scored features, 1] with the attention vector [0, a, bias].
    private (Tensor<T> Features, Tensor<T> Attention) ScoredFeatures(Tensor<T> projected, Tensor<T>? values)
    {
        var features = new List<Tensor<T>>();
        if (values is not null) features.Add(values);
        features.Add(projected);
        if (_useAttentionBias) features.Add(Constant([projected.Shape[0], _numHeads, 1], NumOps.One));
        if (features.Count == 1) return (projected, _attentionWeights);

        var attention = new List<Tensor<T>>();
        for (int half = 0; half < 2; half++)
        {
            if (values is not null) attention.Add(Constant([_numHeads, _outputFeatures], NumOps.Zero));
            attention.Add(Engine.TensorSlice(_attentionWeights, [0, half * _outputFeatures], [_numHeads, _outputFeatures]));
            if (_useAttentionBias) attention.Add(Engine.TensorSlice(_attentionBias, [0, half], [_numHeads, 1]));
        }

        return (Engine.TensorConcatenate(features.ToArray(), 2), Engine.TensorConcatenate(attention.ToArray(), 1));
    }

    private static Tensor<T> Constant(int[] shape, T value)
    {
        var tensor = new Tensor<T>(shape);
        tensor.Fill(value);
        return tensor;
    }

    // [batch, heads, nodes, nodes]: row i holds how much node i takes from each node, and only zeros without neighbours.
    private Tensor<T> Coefficients(Tensor<T> features, Tensor<T> attention, Tensor<T> graph, int batchSize, int numNodes)
    {
        int width = features.Shape[2];
        var byHead = Engine.TensorPermute(Engine.Reshape(features, [batchSize, numNodes, _numHeads, width]), [0, 2, 1, 3]);
        Tensor<T> Scores(int half) => Engine.ReduceSum(
            Engine.TensorMultiply(
                byHead, Engine.Reshape(Engine.TensorSlice(attention, [0, half * width], [_numHeads, width]), [1, _numHeads, 1, width])),
            [3], keepDims: false);

        var scores = Engine.LeakyReLU(
            Engine.TensorAdd(
                Engine.Reshape(Scores(0), [batchSize, _numHeads, numNodes, 1]),
                Engine.Reshape(Scores(1), [batchSize, _numHeads, 1, numNodes])),
            _alpha);
        // Recorded operations on the graph, so that a compiled step reads each step's own.
        var blocked = Engine.TensorMultiplyScalar(
            Engine.TensorEquals(Engine.Reshape(graph, [graph.Rank == 3 ? graph.Shape[0] : 1, 1, numNodes, numNodes]), NumOps.Zero),
            NumOps.FromDouble(-1e9));
        var hasNeighbour = Engine.TensorEquals(Engine.ReduceMax(blocked, new[] { 3 }, true), NumOps.Zero);
        return Engine.TensorMultiply(Engine.Softmax(Engine.TensorAdd(scores, blocked), 3), hasNeighbour);
    }

    /// <summary>
    /// How much each node takes from each other node for this input and the graph that is set, without dropout:
    /// [heads, nodes, nodes], or [batch, heads, nodes, nodes] for a batch.
    /// </summary>
    internal Tensor<T> AttentionCoefficients(Tensor<T> input, Tensor<T>? weightDelta = null)
    {
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int numNodes = input.Shape[input.Rank - 2];
        int batchSize = input.Rank == 3 ? input.Shape[0] : 1;
        var weights = weightDelta is null
            ? _weights
            : Engine.TensorAdd(_weights, Engine.Reshape(weightDelta, [1, _inputFeatures, _outputFeatures]));
        var projected = ProjectHeads(Engine.Reshape(input, [batchSize * numNodes, _inputFeatures]), null, weights);
        var (features, attention) = ScoredFeatures(projected, null);
        var coefficients = Coefficients(features, attention, GraphInUse(), batchSize, numNodes);
        return input.Rank == 3 ? coefficients : Engine.Reshape(coefficients, [_numHeads, numNodes, numNodes]);
    }

    private Tensor<T> RestoreDenseOutputRank(Tensor<T> activatedOutput, int rank, int numNodes)
    {
        if (rank == 1)
        {
            // Original was [inputFeatures], output should be [outputFeatures]
            return Engine.Reshape(activatedOutput, [_combinedOutputFeatures]);
        }
        if (rank == 2)
        {
            // Original was [numNodes, inputFeatures], output should be [numNodes, outputFeatures]
            return Engine.Reshape(activatedOutput, [numNodes, _combinedOutputFeatures]);
        }

        // Restore original batch dimensions
        var originalShape = _originalInputShape ?? throw new InvalidOperationException("Original input shape was not captured.");
        var outputShape = new int[rank];
        for (int d = 0; d < rank - 2; d++)
            outputShape[d] = originalShape[d];
        outputShape[rank - 2] = numNodes;
        outputShape[rank - 1] = _combinedOutputFeatures;
        return Engine.Reshape(activatedOutput, outputShape);
    }

    /// <summary>
    /// Whether a 2-D adjacency runs the sparse (edge-only) attention kernel - the default, and the same result as the
    /// dense masked path - rather than the dense [N, N] formulation. Tests compare the two.
    /// </summary>
    internal bool UseSparseAttention { get; set; } = true;

    // The CSR pattern of the installed 2-D adjacency, rebuilt only when the matrix (or its contents) changes.
    [Scratch]
    private object? _csrGraph;
    [Scratch]
    private Tensor<T>? _csrGraphSource;
    private int _csrGraphSourceVersion;

    /// <summary>
    /// GAT attention over the edge list with dropout on the normalized coefficients, <c>[batch, nodes, combined]</c>
    /// before the activation: per edge <c>(source j, target i)</c>, <c>e = LeakyReLU(a_self·Wh_i + a_neigh·Wh_j)</c>,
    /// a softmax over the target's incoming edges, inverted dropout on each coefficient, and a scatter-add of the
    /// weighted source features. Every listed edge is its own term (a repeated pair counts once per copy, as in the
    /// sparse kernel), and the work and memory are O(edges * heads * features), never O(nodes^2).
    /// </summary>
    private Tensor<T> EdgeListAttentionWithDropout(Tensor<T> processInput, Tensor<T> effectiveWeights, int batchSize, int numNodes)
    {
        var sources = _edgeSourceIndices ?? throw new InvalidOperationException("Edge list is not set.");
        var targets = _edgeTargetIndices ?? throw new InvalidOperationException("Edge list is not set.");
        var src = sources.ToArray();
        var dst = targets.ToArray();
        int edges = src.Length;
        for (int e = 0; e < edges; e++)
        {
            if ((uint)src[e] >= (uint)numNodes || (uint)dst[e] >= (uint)numNodes)
                throw new ArgumentException($"Edge {e} ({src[e]} -> {dst[e]}) is outside the graph's {numNodes} nodes.");
        }

        // Wh for every head at once: [B*N, in] @ [in, H*F] -> [B, N, H, F].
        var allHeadWeights = _numHeads == 1
            ? Engine.Reshape(effectiveWeights, [_inputFeatures, _outputFeatures])
            : Engine.Reshape(Engine.TensorPermute(effectiveWeights, [1, 0, 2]), [_inputFeatures, _numHeads * _outputFeatures]);
        var transformed = Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(processInput, [batchSize * numNodes, _inputFeatures]), allHeadWeights),
            [batchSize, numNodes, _numHeads, _outputFeatures]);
        var attnSelf = Engine.Reshape(
            Engine.TensorSlice(_attentionWeights, [0, 0], [_numHeads, _outputFeatures]), [1, 1, _numHeads, _outputFeatures]);
        var attnNeigh = Engine.Reshape(
            Engine.TensorSlice(_attentionWeights, [0, _outputFeatures], [_numHeads, _outputFeatures]), [1, 1, _numHeads, _outputFeatures]);
        var selfScores = Engine.ReduceSum(Engine.TensorMultiply(transformed, attnSelf), new[] { 3 }, keepDims: false);   // [B, N, H]
        var neighScores = Engine.ReduceSum(Engine.TensorMultiply(transformed, attnNeigh), new[] { 3 }, keepDims: false); // [B, N, H]

        var sourceIndex = new Tensor<int>(src, [edges]);
        var targetIndex = new Tensor<int>(dst, [edges]);
        var perGraph = new Tensor<T>[batchSize];
        for (int b = 0; b < batchSize; b++)
        {
            var self = Engine.Reshape(Engine.TensorSlice(selfScores, [b, 0, 0], [1, numNodes, _numHeads]), [numNodes, _numHeads]);
            var neigh = Engine.Reshape(Engine.TensorSlice(neighScores, [b, 0, 0], [1, numNodes, _numHeads]), [numNodes, _numHeads]);
            var wh = Engine.Reshape(
                Engine.TensorSlice(transformed, [b, 0, 0, 0], [1, numNodes, _numHeads, _outputFeatures]),
                [numNodes, _numHeads, _outputFeatures]);

            var scores = Engine.LeakyReLU(
                Engine.TensorAdd(Engine.TensorGather(self, targetIndex, axis: 0), Engine.TensorGather(neigh, sourceIndex, axis: 0)),
                _alpha);                                                                                          // [E, H]

            // The softmax is invariant to a per-target constant, so each target's maximum is subtracted as a constant
            // (off the tape) for stability; it does not change the coefficients or their gradient.
            var shift = TargetMaxShift(scores, dst, numNodes);
            var exps = Engine.TensorExp(Engine.TensorSubtract(scores, shift));                                    // [E, H]
            var totals = Engine.TensorScatterAdd(new Tensor<T>([numNodes, _numHeads]), targetIndex, exps, axis: 0); // [N, H]
            var coeff = Engine.TensorDivide(exps, Engine.TensorGather(totals, targetIndex, axis: 0));              // [E, H]
            coeff = Engine.TensorMultiply(coeff,
                AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask([edges, _numHeads], _random, _dropoutRate));

            var messages = Engine.TensorMultiply(
                Engine.TensorGather(wh, sourceIndex, axis: 0), Engine.Reshape(coeff, [edges, _numHeads, 1]));     // [E, H, F]
            var aggregated = Engine.TensorScatterAdd(
                new Tensor<T>([numNodes, _numHeads, _outputFeatures]), targetIndex, messages, axis: 0);           // [N, H, F]
            perGraph[b] = Engine.Reshape(
                _concatenateHeads || _numHeads == 1
                    ? Engine.Reshape(aggregated, [numNodes, _combinedOutputFeatures])
                    : Engine.ReduceMean(aggregated, new[] { 1 }, keepDims: false),
                [1, numNodes, _combinedOutputFeatures]);
        }

        var combined = batchSize == 1 ? perGraph[0] : Engine.Concat(perGraph, 0);
        return Engine.TensorAdd(combined, Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]));
    }

    /// <summary>Per edge and head, the maximum score over the edge's target's incoming edges, as a constant [E, H] tensor.</summary>
    private Tensor<T> TargetMaxShift(Tensor<T> scores, int[] targets, int numNodes)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int edges = targets.Length;
        var values = scores.Cast<double>().ToArray();
        var max = new double[numNodes * _numHeads];
        for (int i = 0; i < max.Length; i++) max[i] = double.NegativeInfinity;
        for (int e = 0; e < edges; e++)
        {
            int row = targets[e] * _numHeads;
            for (int h = 0; h < _numHeads; h++)
                max[row + h] = Math.Max(max[row + h], values[e * _numHeads + h]);
        }

        var shift = new double[edges * _numHeads];
        for (int e = 0; e < edges; e++)
            Array.Copy(max, targets[e] * _numHeads, shift, e * _numHeads, _numHeads);
        return new Tensor<double>(shift, [edges, _numHeads]).Cast<T>();
    }

    /// <summary>
    /// The nonzero pattern of <paramref name="adjacency"/> for the sparse attention kernel, or null when some node has
    /// no edge (the dense path, which zeroes an isolated node's aggregation, handles that graph).
    /// </summary>
    private object? GetCsrGraph(Tensor<T> adjacency, CsrAttentionOperations<T> csr)
    {
        // The storage epoch, not Version: Version does not advance for a write made in inference mode or through
        // another view of the same storage.
        if (ReferenceEquals(adjacency, _csrGraphSource) && adjacency.StorageMutationVersion == _csrGraphSourceVersion)
            return _csrGraph;
        _csrGraph = csr.CreatePattern(adjacency);
        _csrGraphSource = adjacency;
        _csrGraphSourceVersion = adjacency.StorageMutationVersion;
        return _csrGraph;
    }

    // What a compiled inference plan reads besides the weights: the adjacency (its CSR pattern or mask), or the edges.
    [Scratch]
    private CompiledBindingTracker _bindingTracker;

    /// <inheritdoc/>
    int ICompiledBindingSource.CompiledBindingVersion
        => _bindingTracker.Observe(_adjacencyMatrix, _edgeSourceIndices, _edgeTargetIndices, _useSparseAggregation);

    /// <summary>
    /// The additive attention mask for one graph, as recorded engine ops over the live adjacency: 0 on an edge, -1e9
    /// elsewhere, the same values as <see cref="BuildAttentionMask"/>. A compiled training plan replays these ops on
    /// each step's own adjacency.
    /// </summary>
    private Tensor<T> RecordedAttentionMask(Tensor<T> adjacency, bool adjacency2D, int b, int numNodes, T negInf)
    {
        var graph = adjacency2D
            ? adjacency
            : Engine.Reshape(Engine.TensorSlice(adjacency, [b, 0, 0], [1, numNodes, numNodes]), [numNodes, numNodes]);
        return Engine.TensorMultiplyScalar(Engine.TensorEquals(graph, NumOps.Zero), negInf);
    }

    private Tensor<T> ExtractHeadWeight(int h)
    {
        // A plain copy of head h's [inputFeatures, outputFeatures] block.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            return Engine.Reshape(
                Engine.TensorSlice(_weights, [h, 0, 0], [1, _inputFeatures, _outputFeatures]),
                [_inputFeatures, _outputFeatures]).Clone();
        }
    }

    /// <summary>
    /// Performs batched matrix multiplication for 3D × 2D tensors.
    /// Flattens the batch dimension, performs matmul, then reshapes.
    /// </summary>
    /// <param name="input3D">3D input tensor [batch, rows, cols]</param>
    /// <param name="weights2D">2D weight tensor [cols, outputCols]</param>
    /// <param name="batch">Batch size</param>
    /// <param name="rows">Number of rows per batch (nodes)</param>
    /// <param name="cols">Number of columns (input features)</param>
    /// <param name="outputCols">Number of output columns (output features)</param>
    /// <returns>3D output tensor [batch, rows, outputCols]</returns>
    private Tensor<T> BatchedMatMul3Dx2D(Tensor<T> input3D, Tensor<T> weights2D, int batch, int rows, int cols, int outputCols)
    {
        // Flatten batch dimension: [batch, rows, cols] -> [batch*rows, cols]
        var flattened = input3D.Reshape([batch * rows, cols]);
        // Standard 2D matmul: [batch*rows, cols] @ [cols, outputCols] -> [batch*rows, outputCols]
        var result = Engine.TensorMatMul(flattened, weights2D);
        // Reshape back: [batch*rows, outputCols] -> [batch, rows, outputCols]
        return result.Reshape([batch, rows, outputCols]);
    }

    /// <summary>
    /// Builds the additive attention mask for one graph: 0 where an edge exists in the
    /// adjacency matrix, -1e9 (<paramref name="negInf"/>) where there is no edge, so a
    /// subsequent softmax gives masked (non-neighbour) entries a ~0 coefficient. Constant
    /// data (not a tape parameter). Supports 2-D [nodes, nodes] adjacency (shared across the
    /// batch) and 3-D [batch, nodes, nodes] (per-graph).
    /// </summary>
    private Tensor<T> BuildAttentionMask(Tensor<T> adjacency, bool adjacency2D, int b, int numNodes, T negInf)
    {
        if (numNodes == 0) return new Tensor<T>([0, 0]);

        // negInf where the adjacency entry equals zero (NaN is not zero), else 0. Constant data, off the tape.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var graph = adjacency2D
                ? Engine.TensorSlice(adjacency, [0, 0], [numNodes, numNodes])
                : Engine.Reshape(Engine.TensorSlice(adjacency, [b, 0, 0], [1, numNodes, numNodes]), [numNodes, numNodes]);
            var blocked = new Tensor<T>([numNodes, numNodes]);
            blocked.Fill(negInf);
            return Engine.TensorWhere(Engine.TensorEquals(graph, NumOps.Zero), blocked, new Tensor<T>([numNodes, numNodes]));
        }
    }

    /// <summary>
    /// Builds an inverted-dropout mask over the [numNodes, numNodes] attention coefficients:
    /// each entry is 0 with probability <paramref name="dropoutRate"/>, otherwise 1/(1-rate)
    /// (Velickovic et al. 2018 §3.3 applies dropout to the normalized coefficients). Uses the
    /// layer's seeded <see cref="_random"/> so training is reproducible. Constant data.
    /// </summary>
    private Tensor<T> BuildAttentionDropoutMask(int numNodes, double dropoutRate)
    {
        // A per-step draw, so a compiled training plan redraws it on every replay.
        return AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask([numNodes, numNodes], _random, dropoutRate);
    }

    /// <summary>
    /// Sets a 2D slice in a 4D tensor at position [batchIdx, headIdx, :, :] using direct memory copy.
    /// </summary>
    private void Set2DSliceIn4D(Tensor<T> tensor4D, int batchIdx, int headIdx, Tensor<T> slice2D)
    {
        int numHeads = tensor4D.Shape[1];
        int numNodes = tensor4D.Shape[2];
        int features = tensor4D.Shape[3];
        int sliceSize = numNodes * features;

        // Calculate flat offset: batch * (heads * nodes * features) + head * (nodes * features)
        int offset = batchIdx * (numHeads * sliceSize) + headIdx * sliceSize;

        // Copy data directly using indexer for cross-assembly compatibility
        for (int i = 0; i < sliceSize; i++)
        {
            tensor4D.SetFlat(offset + i, slice2D.GetFlat(i));
        }
    }

    /// <summary>
    /// Extracts a 2D slice from a 4D tensor at position [batchIdx, headIdx, :, :] using direct memory copy.
    /// </summary>
    private Tensor<T> Get2DSliceFrom4D(Tensor<T> tensor4D, int batchIdx, int headIdx)
    {
        int numHeads = tensor4D.Shape[1];
        int numNodes = tensor4D.Shape[2];
        int features = tensor4D.Shape[3];
        int sliceSize = numNodes * features;

        // Calculate flat offset
        int offset = batchIdx * (numHeads * sliceSize) + headIdx * sliceSize;

        // Create result tensor and copy using indexer for cross-assembly compatibility
        var result = TensorAllocator.Rent<T>([numNodes, features]);
        for (int i = 0; i < sliceSize; i++)
        {
            result.SetFlat(i, tensor4D.GetFlat(offset + i));
        }

        return result;
    }

    /// <summary>
    /// Sets a 3D slice [h, :, :] into a 4D tensor at [b, h, :, :] for all batches.
    /// </summary>
    private void Set3DSliceIn4DForHead(Tensor<T> tensor4D, int headIdx, Tensor<T> slice3D)
    {
        int batchSize = tensor4D.Shape[0];
        for (int b = 0; b < batchSize; b++)
        {
            var batch2D = slice3D.Slice(b);
            Set2DSliceIn4D(tensor4D, b, headIdx, batch2D);
        }
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (_weightsGradient == null || _attentionWeightsGradient == null || _biasGradient == null)
        {
            throw new InvalidOperationException("Backward must be called before UpdateParameters.");
        }

        // Update using Engine operations
        Engine.TensorSubtractInPlace(_weights, Engine.TensorMultiplyScalar(_weightsGradient, learningRate));
        Engine.TensorSubtractInPlace(_attentionWeights,
            Engine.TensorMultiplyScalar(_attentionWeightsGradient, learningRate));
        Engine.TensorSubtractInPlace(_bias, Engine.TensorMultiplyScalar(_biasGradient, learningRate));

        // Notify GPU that tensor data has changed
        Engine.InvalidatePersistentTensor(_weights);
        Engine.InvalidatePersistentTensor(_attentionWeights);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <summary>
    /// Returns layer-specific metadata for serialization (numHeads, alpha, dropoutRate).
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["NumHeads"] = _numHeads.ToString();
        metadata["HeadOutputFeatures"] = _outputFeatures.ToString();
        metadata["ConcatenateHeads"] = _concatenateHeads.ToString();
        metadata["Alpha"] = NumOps.ToDouble(_alpha).ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["DropoutRate"] = _dropoutRate.ToString(System.Globalization.CultureInfo.InvariantCulture);

        // Store LeakyReLU alpha for proper deserialization
        if (ScalarActivation is LeakyReLUActivation<T> leakyRelu)
        {
            metadata["LeakyReLUAlpha"] = NumOps.ToDouble(leakyRelu.Alpha)
                .ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        return metadata;
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _weightsGradient = null; _attentionWeightsGradient = null; _biasGradient = null;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _weightsGradient = null;
        _attentionWeightsGradient = null;
        _biasGradient = null;

        // Clear GPU cache
        ClearGpuCache();
    }

    /// <summary>
    /// Clears GPU cache tensors and gradients.
    /// </summary>
    private void ClearGpuCache()
    {
        _gpuTransformedCache?.Dispose();
        _gpuTransformedCache = null;
        _gpuAttentionCache?.Dispose();
        _gpuAttentionCache = null;
        _gpuPreActivationCache?.Dispose();
        _gpuPreActivationCache = null;
        _gpuPostActivationCache?.Dispose();
        _gpuPostActivationCache = null;
        _gpuPreLeakyReluCache?.Dispose();
        _gpuPreLeakyReluCache = null;

        _gpuWeightsGradient?.Dispose();
        _gpuWeightsGradient = null;
        _gpuAttentionWeightsGradient?.Dispose();
        _gpuAttentionWeightsGradient = null;
        _gpuBiasGradient?.Dispose();
        _gpuBiasGradient = null;
    }

    /// <summary>
    /// Gets the number of attention heads used in multi-head attention.
    /// </summary>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Gets whether the per-head outputs are concatenated (hidden-layer GAT rule)
    /// instead of averaged (prediction-layer GAT rule).
    /// </summary>
    public bool ConcatenateHeads => _concatenateHeads;

    /// <summary>
    /// Gets the dropout rate applied to attention coefficients during training.
    /// </summary>
    public double DropoutRate => _dropoutRate;

    /// <summary>
    /// Gets the LeakyReLU negative-slope used inside the attention
    /// score computation. Exposed for deserialization round-trip
    /// verification.
    /// </summary>
    public double Alpha => NumOps.ToDouble(_alpha);
}
