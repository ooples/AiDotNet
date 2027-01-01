using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements Edge-Conditioned Convolution for incorporating edge features in graph convolutions.
/// </summary>
/// <remarks>
/// <para>
/// Edge-Conditioned Convolutions extend standard graph convolutions by incorporating edge features
/// into the aggregation process. Instead of treating all edges equally, this layer learns
/// edge-specific transformations based on edge attributes.
/// </para>
/// <para>
/// The layer computes: h_i' = σ(Σ_{j∈N(i)} θ(e_ij) · h_j + b)
/// where θ(e_ij) is an edge-specific transformation learned from edge features e_ij.
/// </para>
/// <para><b>For Beginners:</b> This layer lets connections (edges) have their own properties.
///
/// Think of a transportation network:
/// - Regular graph layers: All roads are treated the same
/// - Edge-conditioned layers: Each road has properties (speed limit, distance, traffic)
///
/// Examples where edge features matter:
/// - **Molecules**: Bond types (single/double/triple) affect how atoms interact
/// - **Social networks**: Relationship types (friend/colleague/family) influence information flow
/// - **Knowledge graphs**: Relationship types (is-a/part-of/located-in) determine connections
/// - **Transportation**: Road types (highway/street/path) affect travel patterns
///
/// This layer learns how to use these edge properties to better aggregate neighbor information.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = true, ChangesShape = true, TestInputShape = "4, 8", TestConstructorArgs = "8, 4, 2", TestSetupCode = "var adj = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 4, 4 }); for (int i = 0; i < 4; i++) { adj[i, i] = 1.0; if (i > 0) adj[i, i-1] = 1.0; if (i < 3) adj[i, i+1] = 1.0; } var m = layer.GetType().GetMethod(\"SetAdjacencyMatrix\"); if (m != null) m.Invoke(layer, new object[] { adj }); var ef = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 1, 10, 2 }); ef.Fill(1.0); var m2 = layer.GetType().GetMethod(\"SetEdgeFeatures\"); if (m2 != null) m2.Invoke(layer, new object[] { ef });")]
// Roles from ForwardTraced's own comments - "Graph layer expects 3D: [batchSize, numNodes,
// features]" and "2D [nodes, features]". The node axis is Other (an unordered vertex set indexed by
// the adjacency matrix, not a sequence); BatchOptional folds the two into one declaration.
//
// The EDGE FEATURES this layer is named for are a second input, set through SetEdgeFeatures, and
// they do NOT enter the contract: they modulate the values flowing along each edge, while the output
// shape stays [nodes, _outputFeatures] regardless of how many edges or edge features there are.
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input,
    Note = "Middle axis is the graph's node count; nodes are an unordered set, so no sequence role.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class EdgeConditionalConvolutionalLayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Read off the tail of <c>ForwardTraced</c>, which reshapes a rank-2 input's result to
    /// <c>[numNodes, _outputFeatures]</c>. The node count is carried through - edge-conditioned
    /// convolution aggregates ALONG the graph and never coarsens it - and the feature width is
    /// <c>Fixed</c> at the constructor's <c>_outputFeatures</c>, the width both
    /// <c>BatchedMatMul3Dx2D</c> calls project to.
    /// </para>
    /// <para>
    /// Ranks 2 and 3 only. The method does handle higher ranks, and correctly, restoring every
    /// leading axis with only the last replaced - but nothing in this file says what a fourth axis on
    /// a graph tensor would MEAN, and naming a role on no evidence is the one thing a contract must
    /// not do.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (2 or 3) || _outputFeatures <= 0) return null;

        var nodes = new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other));
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputFeatures));

        return inputRank == 2
            ? new[] { nodes, features }
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                nodes, features,
            };
    }

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly int _edgeFeaturesCount;
    private readonly int _edgeNetworkHiddenDim;

    /// <summary>
    /// Edge network: transforms edge features to weight matrices.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _edgeNetworkWeights1;
    private Tensor<T> _edgeNetworkWeights2;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _edgeNetworkBias1;
    private Tensor<T> _edgeNetworkBias2;

    /// <summary>
    /// Self-loop transformation weights.
    /// </summary>
    private Tensor<T> _selfWeights;

    /// <summary>
    /// Bias vector.
    /// </summary>
    private Tensor<T> _bias;

    /// <summary>
    /// The adjacency matrix defining graph structure.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

    /// <summary>
    /// Edge features tensor.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _edgeFeatures;

    /// <summary>
    /// Stores the original input shape for any-rank tensor support.
    /// </summary>
    private int[]? _originalInputShape;

    /// <summary>
    /// Gradients.
    /// </summary>
    [Scratch]
    private Tensor<T>? _edgeNetworkWeights1Gradient;
    [Scratch]
    private Tensor<T>? _edgeNetworkWeights2Gradient;
    [Scratch]
    private Tensor<T>? _edgeNetworkBias1Gradient;
    [Scratch]
    private Tensor<T>? _edgeNetworkBias2Gradient;
    [Scratch]
    private Tensor<T>? _selfWeightsGradient;
    [Scratch]
    private Tensor<T>? _biasGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public int InputFeatures => _inputFeatures;

    /// <inheritdoc/>
    public int OutputFeatures => _outputFeatures;

    /// <summary>
    /// Initializes a new instance of the <see cref="EdgeConditionalConvolutionalLayer{T}"/> class.
    /// </summary>
    /// <param name="inputFeatures">Number of input features per node.</param>
    /// <param name="outputFeatures">Number of output features per node.</param>
    /// <param name="edgeFeatures">Number of edge features.</param>
    /// <param name="edgeNetworkHiddenDim">Hidden dimension for edge network (default: 64).</param>
    /// <param name="activationFunction">Activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// Creates an edge-conditioned convolution layer. The edge network is a 2-layer MLP
    /// that transforms edge features into node feature transformation weights.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new edge-conditioned layer.
    ///
    /// Parameters:
    /// - edgeFeatures: How many properties each connection has
    /// - edgeNetworkHiddenDim: Size of the network that learns from edge properties
    ///   (bigger = more expressive but slower)
    ///
    /// Example: In a molecule
    /// - inputFeatures=32: Each atom has 32 properties
    /// - outputFeatures=64: Transform to 64 properties
    /// - edgeFeatures=4: Each bond has 4 properties (type, length, strength, angle)
    ///
    /// The layer learns to use bond properties to determine how atoms influence each other.
    /// </para>
    /// </remarks>
    public EdgeConditionalConvolutionalLayer(
        int inputFeatures,
        int outputFeatures,
        int edgeFeatures,
        int edgeNetworkHiddenDim = 64,
        IActivationFunction<T>? activationFunction = null)
        : base([inputFeatures], [outputFeatures], activationFunction ?? new IdentityActivation<T>())
    {
        _inputFeatures = inputFeatures;
        _outputFeatures = outputFeatures;
        _edgeFeaturesCount = edgeFeatures;
        _edgeNetworkHiddenDim = edgeNetworkHiddenDim;

        // Edge network: maps edge features to transformation weights
        // Output size = inputFeatures * outputFeatures (flattened weight matrix per edge)
        _edgeNetworkWeights1 = new Tensor<T>([edgeFeatures, edgeNetworkHiddenDim]);
        _edgeNetworkWeights2 = new Tensor<T>([edgeNetworkHiddenDim, inputFeatures * outputFeatures]);
        _edgeNetworkBias1 = new Tensor<T>([edgeNetworkHiddenDim]);
        _edgeNetworkBias2 = new Tensor<T>([inputFeatures * outputFeatures]);

        // Self-loop weights
        _selfWeights = new Tensor<T>([inputFeatures, outputFeatures]);

        // Bias
        _bias = new Tensor<T>([outputFeatures]);

        InitializeParameters();

        // Register trainable parameters for GPU memory persistence
        RegisterTrainableParameter(_edgeNetworkWeights1, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_edgeNetworkWeights2, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_edgeNetworkBias1, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_edgeNetworkBias2, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_selfWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    private void InitializeParameters()
    {
        // Xavier initialization for edge network
        T scale1 = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_edgeFeaturesCount + _edgeNetworkHiddenDim)));
        InitializeTensor(_edgeNetworkWeights1, scale1);

        T scale2 = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_edgeNetworkHiddenDim + (double)_inputFeatures * _outputFeatures)));
        InitializeTensor(_edgeNetworkWeights2, scale2);

        // Initialize self-loop weights
        T scaleSelf = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_inputFeatures + _outputFeatures)));
        InitializeTensor(_selfWeights, scaleSelf);

        // Initialize biases to zero
        _edgeNetworkBias1.Fill(NumOps.Zero);
        _edgeNetworkBias2.Fill(NumOps.Zero);
        _bias.Fill(NumOps.Zero);
    }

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

        // Copy to tensor
        scaled.CopyTo(tensor.AsWritableSpan());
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
    /// Sets the edge features for this layer.
    /// </summary>
    /// <param name="edgeFeatures">Edge features tensor with shape [batch, numEdges, edgeFeatureDim].</param>
    public void SetEdgeFeatures(Tensor<T> edgeFeatures)
    {
        _edgeFeatures = edgeFeatures;
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (_adjacencyMatrix == null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set using SetAdjacencyMatrix before calling Forward.");
        }

        if (_edgeFeatures == null)
        {
            throw new InvalidOperationException(
                "Edge features must be set using SetEdgeFeatures before calling Forward.");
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
        var normalizedAdjacency = NormalizeAdjacency(_adjacencyMatrix, batchSize, numNodes);
        var normalizedEdgeFeatures = NormalizeEdgeFeatures(_edgeFeatures, batchSize);
        int numEdges = normalizedEdgeFeatures.Shape[1];

        // Step 1: Compute edge-specific weights using edge network
        // Edge network layer 1: [batch, numEdges, edgeFeatures] @ [edgeFeatures, hiddenDim] = [batch, numEdges, hiddenDim]
        var hidden = BatchedMatMul3Dx2D(normalizedEdgeFeatures, _edgeNetworkWeights1, batchSize, numEdges, _edgeFeaturesCount, _edgeNetworkHiddenDim);

        // Add bias: broadcast [hiddenDim] to [batch, numEdges, hiddenDim]
        var bias1Broadcast = BroadcastBias(_edgeNetworkBias1, batchSize, numEdges);
        hidden = Engine.TensorAdd(hidden, bias1Broadcast);

        // Apply ReLU activation
        hidden = ApplyReLU(hidden);

        // Edge network layer 2: [batch, numEdges, hiddenDim] @ [hiddenDim, inF*outF] = [batch, numEdges, inF*outF]
        var flatWeights = BatchedMatMul3Dx2D(hidden, _edgeNetworkWeights2, batchSize, numEdges, _edgeNetworkHiddenDim, _inputFeatures * _outputFeatures);

        // Add bias: broadcast [inF*outF] to [batch, numEdges, inF*outF]
        var bias2Broadcast = BroadcastBias(_edgeNetworkBias2, batchSize, numEdges);
        flatWeights = Engine.TensorAdd(flatWeights, bias2Broadcast);

        // Reshape to [batch, numEdges, inputFeatures, outputFeatures]
        // Step 2: Aggregate neighbor features using edge-specific weights. The edges of sample b are its
        // non-zero adjacency entries in row-major order; edge e = (i, j) uses flatWeights[b, e] as an
        // [inputFeatures, outputFeatures] map and sends x_j through it to node i (Simonovsky & Komodakis
        // 2017, eq. 1). The messages stay on the tape so the edge network's weights receive gradient; only
        // the discrete edge list is computed off the tape.
        Tensor<T> output;
        int edgeWidth = _inputFeatures * _outputFeatures;
        {
            var perSample = new Tensor<T>[batchSize];
            for (int b = 0; b < batchSize; b++)
            {
                Tensor<int> edges;
                using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                {
                    var sampleAdjacency = Engine.Reshape(
                        Engine.TensorSlice(normalizedAdjacency, [b, 0, 0], [1, numNodes, numNodes]), [numNodes, numNodes]);
                    edges = Engine.TensorNonzero(Engine.TensorNotEquals(sampleAdjacency, NumOps.Zero));   // [E, 2]
                }

                int edgeCount = edges.Shape[0];
                if (edgeCount == 0 || edgeWidth == 0)
                {
                    perSample[b] = new Tensor<T>([1, numNodes, _outputFeatures]);
                    continue;
                }

                if (edgeCount > flatWeights.Shape[1])
                    throw new ArgumentOutOfRangeException(nameof(input),
                        $"Sample {b} has {edgeCount} edges in its adjacency matrix but only {flatWeights.Shape[1]} edge feature rows.");

                var edgeSpan = edges.AsSpan();
                var targetData = new int[edgeCount];
                var sourceData = new int[edgeCount];
                for (int e = 0; e < edgeCount; e++)
                {
                    targetData[e] = edgeSpan[2 * e];
                    sourceData[e] = edgeSpan[2 * e + 1];
                }
                var targets = new Tensor<int>(targetData, [edgeCount]);
                var sources = new Tensor<int>(sourceData, [edgeCount]);
                var edgeMaps = Engine.Reshape(
                    Engine.TensorSlice(flatWeights, [b, 0, 0], [1, edgeCount, edgeWidth]),
                    [edgeCount, _inputFeatures, _outputFeatures]);
                var sampleInput = Engine.Reshape(
                    Engine.TensorSlice(processInput, [b, 0, 0], [1, numNodes, _inputFeatures]), [numNodes, _inputFeatures]);
                var neighborFeatures = Engine.Reshape(
                    Engine.TensorGather(sampleInput, sources, axis: 0), [edgeCount, _inputFeatures, 1]);
                var messages = Engine.ReduceSum(
                    Engine.TensorMultiply(edgeMaps, neighborFeatures), new[] { 1 }, keepDims: false);   // [E, outF]
                perSample[b] = Engine.Reshape(
                    Engine.TensorScatterAdd(new Tensor<T>([numNodes, _outputFeatures]), targets, messages, axis: 0),
                    [1, numNodes, _outputFeatures]);
            }

            output = batchSize == 0
                ? new Tensor<T>([0, numNodes, _outputFeatures])
                : perSample.Length == 1 ? perSample[0] : Engine.TensorConcatenate(perSample, 0);
        }

        // Step 3: Add self-loop transformation
        var selfTransform = BatchedMatMul3Dx2D(processInput, _selfWeights, batchSize, numNodes, _inputFeatures, _outputFeatures);
        output = Engine.TensorAdd(output, selfTransform);

        // Step 4: Add bias via broadcast (avoids allocating [B, N, F] tiled tensor)
        output = Engine.TensorAdd(output, Engine.Reshape(_bias, [1, 1, _outputFeatures]));

        var result = ApplyActivation(output);

        if (_originalInputShape != null && _originalInputShape.Length != 3)
        {
            if (_originalInputShape.Length == 2)
            {
                return Engine.Reshape(result, [numNodes, _outputFeatures]);
            }

            if (_originalInputShape.Length == 1)
            {
                return Engine.Reshape(result, [_outputFeatures]);
            }

            var newShape = new int[_originalInputShape.Length];
            for (int d = 0; d < _originalInputShape.Length - 1; d++)
            {
                newShape[d] = _originalInputShape[d];
            }
            newShape[_originalInputShape.Length - 1] = _outputFeatures;
            return Engine.Reshape(result, newShape);
        }

        return result;
    }

    /// <summary>
    /// Computes edge-conditioned aggregation on CPU due to edge-specific indexing.
    /// </summary>
    private float[] ComputeEdgeConditionedAggregationCpu(
        float[] input, float[] flatEdgeWeights, Tensor<T> normalizedAdj,
        int batchSize, int numNodes, int numEdges, int inF, int outF)
    {
        var output = new float[batchSize * numNodes * outF];
        // 1 where the adjacency entry equals zero (no edge), read per node pair below.
        var noEdge = Engine.TensorEquals(normalizedAdj, NumOps.Zero).Cast<int>().ToVector().ToArray();
        int adjacencyBatchStride = normalizedAdj.Shape[1] * normalizedAdj.Shape[2];
        int adjacencyRowStride = normalizedAdj.Shape[2];

        for (int b = 0; b < batchSize; b++)
        {
            int edgeIdx = 0;
            for (int i = 0; i < numNodes; i++)
            {
                for (int j = 0; j < numNodes; j++)
                {
                    if (noEdge[(b * adjacencyBatchStride) + (i * adjacencyRowStride) + j] != 0)
                        continue;

                    // Get edge-specific transformation θ(e_ij) from flatEdgeWeights
                    int edgeOffset = (b * numEdges + edgeIdx) * (inF * outF);

                    // Apply transformation: θ(e_ij) · h_j and accumulate to h_i
                    for (int oF = 0; oF < outF; oF++)
                    {
                        float sum = 0f;
                        for (int iF = 0; iF < inF; iF++)
                        {
                            // Edge weight at [inF, outF]
                            float edgeWeight = flatEdgeWeights[edgeOffset + iF * outF + oF];
                            // Neighbor feature h_j[iF]
                            float neighborFeature = input[(b * numNodes + j) * inF + iF];
                            sum += edgeWeight * neighborFeature;
                        }
                        output[(b * numNodes + i) * outF + oF] += sum;
                    }

                    edgeIdx++;
                }
            }
        }

        return output;
    }

    /// <summary>
    /// Normalizes adjacency matrix by degree (row normalization) and ensures batch dimension.
    /// </summary>
    private Tensor<T> NormalizeAdjacency(Tensor<T> adjacency, int batchSize, int numNodes)
    {
        bool is2D = adjacency.Shape.Length == 2;
        int[] adjacencyShape = is2D
            ? [batchSize > 1 ? batchSize : 1, adjacency.Shape[0], adjacency.Shape[1]]
            : adjacency.Shape.ToArray();
        if (adjacencyShape.Length != 3)
            throw new ArgumentOutOfRangeException(nameof(adjacency), "Adjacency matrix must be rank 2 or 3.");
        if ((batchSize > 0 && numNodes > 0)
            && (adjacencyShape[0] < batchSize || adjacencyShape[1] < numNodes || adjacencyShape[2] < numNodes))
            throw new ArgumentOutOfRangeException(nameof(adjacency),
                $"Adjacency matrix of shape [{string.Join(", ", adjacencyShape)}] does not cover {batchSize} samples of {numNodes} nodes.");
        if (batchSize == 0 || numNodes == 0)
            return new Tensor<T>(adjacencyShape);

        // Row normalisation by degree (the count of non-zero entries; NaN counts), zero rows stay zero.
        // Entries outside [batchSize, numNodes, numNodes] stay zero. A plain value, off the tape.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var adj3D = is2D
                ? Engine.TensorBroadcastTo(
                    Engine.Reshape(adjacency, [1, adjacency.Shape[0], adjacency.Shape[1]]), adjacencyShape)
                : adjacency;
            var core = Engine.TensorSlice(adj3D, [0, 0, 0], [batchSize, numNodes, numNodes]);
            // The degree is counted in double (exact to 2^53) and rounded to T once, as the integer count
            // converted with FromDouble was: a count summed in Half stops at 2048 (2048 + 1 rounds to 2048).
            var degree = Engine.ReduceSum(
                Engine.TensorNotEquals(core, NumOps.Zero).Cast<double>(), new[] { 2 }, keepDims: true).Cast<T>();
            var isolated = Engine.TensorEquals(degree, NumOps.Zero);
            var ones = new Tensor<T>([batchSize, numNodes, 1]);
            ones.Fill(NumOps.One);
            var scale = Engine.TensorDivide(ones, Engine.TensorWhere(isolated, ones, degree));
            var normalized = Engine.TensorWhere(
                Engine.TensorBroadcastTo(isolated, [batchSize, numNodes, numNodes]),
                new Tensor<T>([batchSize, numNodes, numNodes]),
                Engine.TensorMultiply(core, scale));

            if (adjacencyShape[2] > numNodes)
                normalized = Engine.TensorConcatenate(
                    new[] { normalized, new Tensor<T>([batchSize, numNodes, adjacencyShape[2] - numNodes]) }, 2);
            if (adjacencyShape[1] > numNodes)
                normalized = Engine.TensorConcatenate(
                    new[] { normalized, new Tensor<T>([batchSize, adjacencyShape[1] - numNodes, adjacencyShape[2]]) }, 1);
            if (adjacencyShape[0] > batchSize)
                normalized = Engine.TensorConcatenate(
                    new[] { normalized, new Tensor<T>([adjacencyShape[0] - batchSize, adjacencyShape[1], adjacencyShape[2]]) }, 0);
            return normalized.Clone();
        }
    }

    /// <summary>
    /// Normalizes edge features to include batch dimension.
    /// </summary>
    private Tensor<T> NormalizeEdgeFeatures(Tensor<T> edgeFeatures, int batchSize)
    {
        if (edgeFeatures.Shape.Length == 3)
        {
            if (edgeFeatures.Shape[0] == batchSize)
            {
                return edgeFeatures;
            }

            if (edgeFeatures.Shape[0] == 1 && batchSize > 1)
            {
                return TileEdgeFeatures(edgeFeatures, batchSize);
            }

            return edgeFeatures;
        }

        if (edgeFeatures.Shape.Length == 2)
        {
            var reshaped = edgeFeatures.Reshape([1, edgeFeatures.Shape[0], edgeFeatures.Shape[1]]);
            if (batchSize == 1)
            {
                return reshaped;
            }

            return TileEdgeFeatures(reshaped, batchSize);
        }

        throw new ArgumentException("Edge features must be rank 2 or 3.");
    }

    /// <summary>Repeats a [1, edges, features] tensor batchSize times as a plain copy (off the tape).</summary>
    private Tensor<T> TileEdgeFeatures(Tensor<T> single, int batchSize)
    {
        if (batchSize == 0 || single.Length == 0)
            return new Tensor<T>([batchSize, single.Shape[1], single.Shape[2]]);

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            return Engine.TensorTile(single, [batchSize, 1, 1]).Clone();
        }
    }

    /// <summary>
    /// Applies ReLU activation element-wise to a tensor.
    /// </summary>
    private Tensor<T> ApplyReLU(Tensor<T> input)
    {
        // max(x, 0) with NaN mapped to 0, on the tape so the edge network's first layer trains.
        Tensor<T> positive;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            positive = Engine.TensorGreaterThan(input, NumOps.Zero);
        }

        return Engine.TensorWhere(positive, input, new Tensor<T>(input._shape));
    }

    /// <summary>
    /// Broadcasts a bias tensor across batch and node dimensions.
    /// </summary>
    private Tensor<T> BroadcastBias(Tensor<T> bias, int batchSize, int numNodes)
    {
        int outputFeatures = bias.Length;

        // Reshape bias from [outputFeatures] to [1, 1, outputFeatures]
        var biasReshaped = bias.Reshape([1, 1, outputFeatures]);

        // Tile across batch and node dimensions: [batchSize, numNodes, outputFeatures]
        var broadcast = Engine.TensorTile(biasReshaped, [batchSize, numNodes, 1]);

        return broadcast;
    }

    /// <summary>
    /// Performs batched matrix multiplication between a 3D tensor and a 2D weight matrix.
    /// Input: [batch, rows, cols] @ weights: [cols, output_cols] -> [batch, rows, output_cols]
    /// </summary>
    private Tensor<T> BatchedMatMul3Dx2D(Tensor<T> input3D, Tensor<T> weights2D, int batch, int rows, int cols, int outputCols)
    {
        // Flatten batch dimension: [batch, rows, cols] -> [batch * rows, cols]
        var flattened = input3D.Reshape([batch * rows, cols]);
        // Standard 2D matmul: [batch * rows, cols] @ [cols, output_cols] -> [batch * rows, output_cols]
        var result = Engine.TensorMatMul(flattened, weights2D);
        // Unflatten: [batch * rows, output_cols] -> [batch, rows, output_cols]
        return result.Reshape([batch, rows, outputCols]);
    }

    private Tensor<T> NormalizeOutputGradient(Tensor<T> outputGradient)
    {
        int rank = outputGradient.Shape.Length;
        if (rank == 3)
        {
            return outputGradient;
        }

        if (rank == 2)
        {
            return outputGradient.Reshape([1, outputGradient.Shape[0], outputGradient.Shape[1]]);
        }

        if (rank == 1)
        {
            return outputGradient.Reshape([1, 1, outputGradient.Shape[0]]);
        }

        int flatBatch = 1;
        for (int d = 0; d < rank - 2; d++)
        {
            flatBatch *= outputGradient.Shape[d];
        }

        int numNodes = outputGradient.Shape[rank - 2];
        int features = outputGradient.Shape[rank - 1];
        return outputGradient.Reshape([flatBatch, numNodes, features]);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (_edgeNetworkWeights1Gradient == null)
        {
            throw new InvalidOperationException("Backward must be called before UpdateParameters.");
        }

        // Use Engine operations for parameter updates
        var scaledW1Grad = Engine.TensorMultiplyScalar(_edgeNetworkWeights1Gradient, learningRate);
        Engine.TensorSubtractInPlace(_edgeNetworkWeights1, scaledW1Grad);

        var scaledW2Grad = Engine.TensorMultiplyScalar((_edgeNetworkWeights2Gradient ?? throw new InvalidOperationException("_edgeNetworkWeights2Gradient is null where it is required.")), learningRate);
        Engine.TensorSubtractInPlace(_edgeNetworkWeights2, scaledW2Grad);

        var scaledSelfGrad = Engine.TensorMultiplyScalar((_selfWeightsGradient ?? throw new InvalidOperationException("_selfWeightsGradient is null where it is required.")), learningRate);
        Engine.TensorSubtractInPlace(_selfWeights, scaledSelfGrad);

        var scaledBias1Grad = Engine.TensorMultiplyScalar((_edgeNetworkBias1Gradient ?? throw new InvalidOperationException("_edgeNetworkBias1Gradient is null where it is required.")), learningRate);
        Engine.TensorSubtractInPlace(_edgeNetworkBias1, scaledBias1Grad);

        var scaledBias2Grad = Engine.TensorMultiplyScalar((_edgeNetworkBias2Gradient ?? throw new InvalidOperationException("_edgeNetworkBias2Gradient is null where it is required.")), learningRate);
        Engine.TensorSubtractInPlace(_edgeNetworkBias2, scaledBias2Grad);

        var scaledBiasGrad = Engine.TensorMultiplyScalar((_biasGradient ?? throw new InvalidOperationException("_biasGradient is null where it is required.")), learningRate);
        Engine.TensorSubtractInPlace(_bias, scaledBiasGrad);

        // Invalidate GPU cache after parameter updates
        Engine.InvalidatePersistentTensor(_edgeNetworkWeights1);
        Engine.InvalidatePersistentTensor(_edgeNetworkWeights2);
        Engine.InvalidatePersistentTensor(_edgeNetworkBias1);
        Engine.InvalidatePersistentTensor(_edgeNetworkBias2);
        Engine.InvalidatePersistentTensor(_selfWeights);
        Engine.InvalidatePersistentTensor(_bias);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        _edgeNetworkWeights1Gradient = null;
        _edgeNetworkWeights2Gradient = null;
        _edgeNetworkBias1Gradient = null;
        _edgeNetworkBias2Gradient = null;
        _selfWeightsGradient = null;
        _biasGradient = null;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _edgeNetworkWeights1Gradient = null;
        _edgeNetworkWeights2Gradient = null;
        _edgeNetworkBias1Gradient = null;
        _edgeNetworkBias2Gradient = null;
        _selfWeightsGradient = null;
        _biasGradient = null;
    }
}
