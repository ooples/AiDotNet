using AiDotNet.Attributes;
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
public partial class GraphAttentionLayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract, ICompiledBindingSource, IPrimaryWeightDeltaGraphLayer<T>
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

    private static readonly int[] PermuteWeights = [1, 0, 2];
    private static readonly int[] Axis1 = [1];
    private static readonly int[] Axis2 = [2];
    private static readonly int[] Axis3 = [3];

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly int _numHeads;
    private readonly bool _concatenateHeads;
    private readonly int _combinedOutputFeatures;
    private readonly T _alpha; // LeakyReLU negative slope
    private readonly double _alphaDouble;
    private readonly T _maskNegInf;
    private readonly T _numHeadsT;
    private readonly double _dropoutRate;
    private readonly Random _random;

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
    /// Bias tensor for the output transformation. Shape: [outputFeatures].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _bias;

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
        [LayerState] int inputFeatures,
        [LayerState] int outputFeatures,
        [LayerState] int numHeads = 1,
        [LayerState] double alpha = 0.2,
        [LayerState] double dropoutRate = 0.0,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        [LayerState] bool concatenateHeads = false)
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
        _alphaDouble = alpha;
        _maskNegInf = NumOps.FromDouble(-1e9);
        _numHeadsT = NumOps.FromDouble(numHeads);
        _dropoutRate = dropoutRate;
        // Seed from the layer's RandomSeed (wired from architecture.RandomSeed via the
        // LayerInitializationSeedScope) so weight init AND the training-time dropout mask are
        // REPRODUCIBLE and order/platform-independent. The prior CreateSecureRandom() drew from a
        // non-deterministic source, so the attention weights (and dropout) differed every run —
        // which made training outcomes depend on the draw (some draws diverged to NaN) and
        // Clone/ScaledInput invariants pass on one machine but fail on another. Falls back to a
        // secure RNG only when no seed was requested (production default).
        _random = RandomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : RandomHelper.CreateSecureRandom();

        // Initialize weights as Tensors for GPU acceleration
        _weights = new Tensor<T>([_numHeads, _inputFeatures, _outputFeatures]);
        _attentionWeights = new Tensor<T>([_numHeads, 2 * _outputFeatures]);
        _bias = new Tensor<T>([_combinedOutputFeatures]);

        InitializeParameters();

        // Register trainable parameters for GPU memory optimization
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_attentionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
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
                _alphaDouble,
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
        T maskNegInf = _maskNegInf;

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
        bool graphIsReplayedData = AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsInferenceTrace
            && GraphStepAdjacency<T>.IsStepData(adjacency);
        var csr = CsrAttentionOperations<T>.Available;
        var csrGraph = csr is not null && adjacency2D && adjacency.Shape[0] == numNodes && UseSparseAttention && !graphIsReplayedData
            ? GetCsrGraph(adjacency, csr) : null;
        if (csrGraph is not null && csr is not null)
        {
            // Wh for every head at once: [B*N, in] @ [in, H*F], laid out [B, N, H, F] as the CSR op reads it.
            var allHeadWeights = _numHeads == 1
                ? Engine.Reshape(effectiveWeights, [_inputFeatures, _outputFeatures])
                : Engine.Reshape(Engine.TensorPermute(effectiveWeights, PermuteWeights), [_inputFeatures, _numHeads * _outputFeatures]);
            var transformedAll = Engine.TensorMatMul(
                Engine.Reshape(processInput, [batchSize * numNodes, _inputFeatures]), allHeadWeights);
            bool dropoutActive = _dropoutRate > 0.0 && IsTrainingMode;
            var aggregatedAll = csr.Aggregate(Engine, transformedAll, _attentionWeights, csrGraph,
                _alphaDouble, dropoutActive ? _dropoutRate : 0.0, dropoutActive ? _random : null);
            var combinedSparse = _concatenateHeads || _numHeads == 1
                ? Engine.Reshape(aggregatedAll, [batchSize, numNodes, _combinedOutputFeatures])
                : Engine.ReduceMean(Engine.Reshape(aggregatedAll, [batchSize, numNodes, _numHeads, _outputFeatures]), Axis2, keepDims: false);
            var sparseBias = Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]);
            var activatedSparse = ApplyActivation(Engine.TensorAdd(combinedSparse, sparseBias));
            return RestoreDenseOutputRank(activatedSparse, rank, numNodes);
        }

        // The additive attention mask depends only on the batch element (adjacency[b]), not the
        // head, so build it once per batch element instead of recomputing the identical O(numNodes^2)
        // mask _numHeads times per element inside the (h, b) nest. When adjacency is 2D, every batch
        // element shares the same graph, so compute it once and reuse across all batch elements.
        var perBatchMasks = new Tensor<T>[batchSize];
        // A node with no neighbour (an all-zero adjacency row, e.g. no self-loop) has every entry of its row masked,
        // and the softmax of a fully masked row is a uniform 1/N over ALL nodes - it would aggregate features of nodes
        // it is not connected to. Its neighbourhood is empty, so its aggregation must be zero (as in PyG / DGL with an
        // empty neighbourhood): [N, 1] row gates, 1 where the row has an edge (its mask row max is 0), else 0.
        var perBatchRowGates = new Tensor<T>[batchSize];
        if (adjacency2D)
        {
            var sharedMask = graphIsReplayedData
                ? RecordedAttentionMask(adjacency, true, 0, numNodes, maskNegInf)
                : BuildAttentionMask(adjacency, true, 0, numNodes, maskNegInf);
            var sharedRowGate = Engine.TensorEquals(
                Engine.ReduceMax(sharedMask, Axis1, true), NumOps.Zero);
            for (int b = 0; b < batchSize; b++)
            {
                perBatchMasks[b] = sharedMask;
                perBatchRowGates[b] = sharedRowGate;
            }
        }
        else
        {
            for (int b = 0; b < batchSize; b++)
            {
                perBatchMasks[b] = graphIsReplayedData
                    ? RecordedAttentionMask(adjacency, false, b, numNodes, maskNegInf)
                    : BuildAttentionMask(adjacency, false, b, numNodes, maskNegInf);
                // Engine ops over the mask (no host read), so a compiled plan replays them on each step's adjacency.
                perBatchRowGates[b] = Engine.TensorEquals(
                    Engine.ReduceMax(perBatchMasks[b], Axis1, true), NumOps.Zero);
            }
        }

        Tensor<T> combinedHeads;
        if (!(_dropoutRate > 0.0 && IsTrainingMode))
        {
            // Batched multi-head dense GAT path: fuses all heads and batch elements into
            // single 4D [B, H, N, F] / [B, H, N, N] Engine ops instead of H*B per-head/per-batch loops.
            var allHeadWeights = _numHeads == 1
                ? Engine.Reshape(effectiveWeights, [_inputFeatures, _outputFeatures])
                : Engine.Reshape(Engine.TensorPermute(effectiveWeights, PermuteWeights), [_inputFeatures, _numHeads * _outputFeatures]);
            var transformedAll = Engine.Reshape(
                Engine.TensorMatMul(Engine.Reshape(processInput, [batchSize * numNodes, _inputFeatures]), allHeadWeights),
                [batchSize, numNodes, _numHeads, _outputFeatures]);
            var whAll = _numHeads == 1
                ? Engine.Reshape(transformedAll, [batchSize, 1, numNodes, _outputFeatures])
                : Engine.TensorPermute(transformedAll, [0, 2, 1, 3]); // [B, H, N, F]

            var attnSelfAll = Engine.Reshape(
                Engine.TensorSlice(_attentionWeights, [0, 0], [_numHeads, _outputFeatures]),
                [1, _numHeads, 1, _outputFeatures]);
            var attnNeighAll = Engine.Reshape(
                Engine.TensorSlice(_attentionWeights, [0, _outputFeatures], [_numHeads, _outputFeatures]),
                [1, _numHeads, 1, _outputFeatures]);

            var selfScoresAll = Engine.ReduceSum(Engine.TensorMultiply(whAll, attnSelfAll), Axis3, keepDims: true); // [B, H, N, 1]
            var neighScoresAll = Engine.Reshape(
                Engine.ReduceSum(Engine.TensorMultiply(whAll, attnNeighAll), Axis3, keepDims: false),
                [batchSize, _numHeads, 1, numNodes]); // [B, H, 1, N]

            var scoresAll = Engine.LeakyReLU(Engine.TensorAdd(selfScoresAll, neighScoresAll), _alpha); // [B, H, N, N]

            var mask4D = adjacency2D
                ? Engine.Reshape(perBatchMasks[0], [1, 1, numNodes, numNodes])
                : Engine.Reshape(Engine.TensorStack(perBatchMasks, 0), [batchSize, 1, numNodes, numNodes]);
            var rowGate4D = adjacency2D
                ? Engine.Reshape(perBatchRowGates[0], [1, 1, numNodes, 1])
                : Engine.Reshape(Engine.TensorStack(perBatchRowGates, 0), [batchSize, 1, numNodes, 1]);

            var coeffAll = Engine.TensorMultiply(Engine.Softmax(Engine.TensorAdd(scoresAll, mask4D), 3), rowGate4D); // [B, H, N, N]
            var aggregatedAll = Engine.TensorMatMul(coeffAll, whAll); // [B, H, N, F]

            if (_concatenateHeads)
            {
                combinedHeads = _numHeads == 1
                    ? Engine.Reshape(aggregatedAll, [batchSize, numNodes, _combinedOutputFeatures])
                    : Engine.Reshape(Engine.TensorPermute(aggregatedAll, [0, 2, 1, 3]), [batchSize, numNodes, _combinedOutputFeatures]);
            }
            else
            {
                combinedHeads = _numHeads == 1
                    ? Engine.Reshape(aggregatedAll, [batchSize, numNodes, _outputFeatures])
                    : Engine.ReduceMean(aggregatedAll, Axis1, keepDims: false);
            }
        }
        else
        {
            // Retain every head output until the paper's head-combination operation. Hidden
            // GAT layers concatenate heads; the final prediction layer averages them.
            var denseHeadOutputs = _concatenateHeads ? new Tensor<T>[_numHeads] : null;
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

                var perBatchOutputs = batchSize == 1 ? null : new Tensor<T>[batchSize];
                Tensor<T>? singleBatchOutput = null;
                for (int b = 0; b < batchSize; b++)
                {
                    // Wh for this graph: [numNodes, outputFeatures] (on-tape).
                    var wh = batchSize == 1
                        ? Engine.Reshape(transformedHead, [numNodes, _outputFeatures])
                        : Engine.Reshape(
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
                    var dropMask = BuildAttentionDropoutMask(numNodes, _dropoutRate);
                    coeff = Engine.TensorMultiply(coeff, dropMask);
                    // Aggregate neighbour features: [N,N] @ [N,F] -> [N,F] (on-tape).
                    var aggregated = Engine.TensorMatMul(coeff, wh);
                    var batchOut = Engine.Reshape(aggregated, [1, numNodes, _outputFeatures]);
                    if (perBatchOutputs is null)
                        singleBatchOutput = batchOut;
                    else
                        perBatchOutputs[b] = batchOut;
                }

                var headOutput = perBatchOutputs is null
                    ? (singleBatchOutput ?? throw new InvalidOperationException("singleBatchOutput was not produced."))
                    : Engine.Concat(perBatchOutputs, 0);
                if (denseHeadOutputs is not null)
                    denseHeadOutputs[h] = headOutput;
                else
                    denseHeadSum = denseHeadSum is null ? headOutput : Engine.TensorAdd(denseHeadSum, headOutput);
            }

            combinedHeads = denseHeadOutputs is not null
                ? Engine.Concat(denseHeadOutputs, 2)
                : Engine.TensorDivideScalar((denseHeadSum ?? throw new InvalidOperationException("denseHeadSum is null where it is required.")), _numHeadsT);
        }
        var denseBias = Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]);
        output = Engine.TensorAdd(combinedHeads, denseBias);

        activatedOutput = ApplyActivation(output);
        return RestoreDenseOutputRank(activatedOutput, rank, numNodes);
    }

    /// <summary>Reshapes a [batch, nodes, combinedFeatures] output back to the input's rank.</summary>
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
        sources = sources.Contiguous();
        targets = targets.Contiguous();
        var srcSpan = sources.AsSpan();
        var dstSpan = targets.AsSpan();
        int edges = srcSpan.Length;
        for (int e = 0; e < edges; e++)
        {
            if ((uint)srcSpan[e] >= (uint)numNodes || (uint)dstSpan[e] >= (uint)numNodes)
                throw new ArgumentException($"Edge {e} ({srcSpan[e]} -> {dstSpan[e]}) is outside the graph's {numNodes} nodes.");
        }

        // Wh for every head at once: [B*N, in] @ [in, H*F] -> [B, N, H, F].
        var allHeadWeights = _numHeads == 1
            ? Engine.Reshape(effectiveWeights, [_inputFeatures, _outputFeatures])
            : Engine.Reshape(Engine.TensorPermute(effectiveWeights, PermuteWeights), [_inputFeatures, _numHeads * _outputFeatures]);
        var transformed = Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(processInput, [batchSize * numNodes, _inputFeatures]), allHeadWeights),
            [batchSize, numNodes, _numHeads, _outputFeatures]);
        var attnSelf = Engine.Reshape(
            Engine.TensorSlice(_attentionWeights, [0, 0], [_numHeads, _outputFeatures]), [1, 1, _numHeads, _outputFeatures]);
        var attnNeigh = Engine.Reshape(
            Engine.TensorSlice(_attentionWeights, [0, _outputFeatures], [_numHeads, _outputFeatures]), [1, 1, _numHeads, _outputFeatures]);
        var selfScores = Engine.ReduceSum(Engine.TensorMultiply(transformed, attnSelf), Axis3, keepDims: false);   // [B, N, H]
        var neighScores = Engine.ReduceSum(Engine.TensorMultiply(transformed, attnNeigh), Axis3, keepDims: false); // [B, N, H]

        var sourceIndex = sources._shape.Length == 1 ? sources : Engine.Reshape(sources, [edges]);
        var targetIndex = targets._shape.Length == 1 ? targets : Engine.Reshape(targets, [edges]);
        var perGraph = batchSize == 1 ? null : new Tensor<T>[batchSize];
        Tensor<T>? singleGraph = null;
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
            var shift = TargetMaxShift(scores, dstSpan, numNodes);
            var exps = Engine.TensorExp(Engine.TensorSubtract(scores, shift));                                    // [E, H]
            var totals = Engine.TensorScatterAdd(new Tensor<T>([numNodes, _numHeads]), targetIndex, exps, axis: 0); // [N, H]
            var coeff = Engine.TensorDivide(exps, Engine.TensorGather(totals, targetIndex, axis: 0));              // [E, H]
            coeff = Engine.TensorMultiply(coeff,
                AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask([edges, _numHeads], _random, _dropoutRate));

            var messages = Engine.TensorMultiply(
                Engine.TensorGather(wh, sourceIndex, axis: 0), Engine.Reshape(coeff, [edges, _numHeads, 1]));     // [E, H, F]
            var aggregated = Engine.TensorScatterAdd(
                new Tensor<T>([numNodes, _numHeads, _outputFeatures]), targetIndex, messages, axis: 0);           // [N, H, F]
            var graphOut = Engine.Reshape(
                _concatenateHeads || _numHeads == 1
                    ? Engine.Reshape(aggregated, [numNodes, _combinedOutputFeatures])
                    : Engine.ReduceMean(aggregated, Axis1, keepDims: false),
                [1, numNodes, _combinedOutputFeatures]);
            if (perGraph is null)
                singleGraph = graphOut;
            else
                perGraph[b] = graphOut;
        }

        var combined = perGraph is null
            ? (singleGraph ?? throw new InvalidOperationException("singleGraph was not produced."))
            : Engine.Concat(perGraph, 0);
        return Engine.TensorAdd(combined, Engine.Reshape(_bias, [1, 1, _combinedOutputFeatures]));
    }

    /// <summary>Per edge and head, the maximum score over the edge's target's incoming edges, as a constant [E, H] tensor.</summary>
    [AiDotNet.Attributes.ScalarKernel("Off-tape per-target max-shift over edge scores avoids LINQ Cast/ToArray boxing and intermediate Tensor<double> allocation.")]
    private Tensor<T> TargetMaxShift(Tensor<T> scores, ReadOnlySpan<int> targets, int numNodes)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int edges = targets.Length;
        var scoreSpan = scores.AsSpan();
        int maxLen = numNodes * _numHeads;
        var max = System.Buffers.ArrayPool<double>.Shared.Rent(maxLen);
        try
        {
            max.AsSpan(0, maxLen).Fill(double.NegativeInfinity);
            for (int e = 0; e < edges; e++)
            {
                int row = targets[e] * _numHeads;
                int scoreRow = e * _numHeads;
                for (int h = 0; h < _numHeads; h++)
                {
                    double v = NumOps.ToDouble(scoreSpan[scoreRow + h]);
                    if (v > max[row + h]) max[row + h] = v;
                }
            }

            var shiftTensor = new Tensor<T>([edges, _numHeads]);
            var shiftSpan = shiftTensor.AsWritableSpan();
            for (int e = 0; e < edges; e++)
            {
                int row = targets[e] * _numHeads;
                int shiftRow = e * _numHeads;
                for (int h = 0; h < _numHeads; h++)
                    shiftSpan[shiftRow + h] = NumOps.FromDouble(max[row + h]);
            }
            return shiftTensor;
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(max);
        }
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
    [AiDotNet.Attributes.ScalarKernel("Off-tape constant additive attention mask construction over a span avoids 3 intermediate [N, N] tensor allocations per forward.")]
    private Tensor<T> BuildAttentionMask(Tensor<T> adjacency, bool adjacency2D, int b, int numNodes, T negInf)
    {
        if (numNodes == 0) return new Tensor<T>([0, 0]);

        // negInf where the adjacency entry equals zero (NaN is not zero), else 0. Constant data, off the tape.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            Tensor<T> graph;
            if (adjacency2D && adjacency._shape[0] == numNodes && adjacency._shape[1] == numNodes)
            {
                graph = adjacency;
            }
            else if (adjacency2D)
            {
                graph = Engine.TensorSlice(adjacency, [0, 0], [numNodes, numNodes]);
            }
            else
            {
                graph = Engine.Reshape(Engine.TensorSlice(adjacency, [b, 0, 0], [1, numNodes, numNodes]), [numNodes, numNodes]);
            }

            var mask = new Tensor<T>([numNodes, numNodes]);
            graph = graph.Contiguous();
            var graphSpan = graph.AsSpan();
            var maskSpan = mask.AsWritableSpan();
            T zero = NumOps.Zero;
            for (int i = 0; i < maskSpan.Length; i++)
            {
                maskSpan[i] = NumOps.Equals(graphSpan[i], zero) ? negInf : zero;
            }
            return mask;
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
