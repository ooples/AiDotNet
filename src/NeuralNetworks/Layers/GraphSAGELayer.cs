using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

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
public partial class GraphSAGELayer<T> : LayerBase<T>, IGraphConvolutionLayer<T>, IShapeContract, IPrimaryWeightDeltaGraphLayer<T>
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

    private readonly int _inputFeatures;
    private readonly int _outputFeatures;
    private readonly SAGEAggregatorType _aggregatorType;
    private readonly bool _normalize;

    /// <summary>
    /// Weight tensor for self features. Shape: [inputFeatures, outputFeatures].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _selfWeights;

    /// <summary>
    /// Weight tensor for neighbor features. Shape: [inputFeatures, outputFeatures].
    /// </summary>
    private Tensor<T> _neighborWeights;

    /// <summary>
    /// Bias tensor. Shape: [outputFeatures].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _bias;

    /// <summary>
    /// The adjacency matrix defining graph structure.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

    /// <summary>
    /// Cached input from forward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastInput;

    /// <summary>
    /// Stores the original input shape for any-rank tensor support.
    /// </summary>
    private int[]? _originalInputShape;

    /// <summary>
    /// Cached aggregated neighbor features.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastAggregated;

    /// <summary>
    /// Cached degrees for each node.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastDegrees;

    /// <summary>
    /// Gradients for self weights.
    /// </summary>
    [Scratch]
    private Tensor<T>? _selfWeightsGradient;

    /// <summary>
    /// Gradients for neighbor weights.
    /// </summary>
    [Scratch]
    private Tensor<T>? _neighborWeightsGradient;

    /// <summary>
    /// Gradients for bias.
    /// </summary>
    [Scratch]
    private Tensor<T>? _biasGradient;

    /// <summary>
    /// Cached max indices from MaxPool aggregation for proper backward pass.
    /// </summary>
    private int[]? _lastMaxIndices;

    /// <summary>
    /// Cached input shape before max pooling for backward computation.
    /// </summary>
    private int[]? _lastMaxInputShape;

    /// <summary>[batch, nodes, 1] gate from the last MaxPool forward: 1 where a node has a neighbour, else 0.</summary>
    [Scratch]
    private Tensor<T>? _lastMaxRowGate;

    /// <summary>
    /// Cached reshaped adjacency matrix for backward pass.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _adjForBatch;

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
        [LayerState] int inputFeatures,
        [LayerState] int outputFeatures,
        SAGEAggregatorType aggregatorType = SAGEAggregatorType.Mean,
        [LayerState] bool normalize = true,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base([inputFeatures], [outputFeatures], activationFunction ?? new IdentityActivation<T>())
    {
        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        _inputFeatures = inputFeatures;
        _outputFeatures = outputFeatures;
        _aggregatorType = aggregatorType;
        _normalize = normalize;

        // Initialize weights as Tensors for GPU acceleration
        _selfWeights = new Tensor<T>([_inputFeatures, _outputFeatures]);
        _neighborWeights = new Tensor<T>([_inputFeatures, _outputFeatures]);
        _bias = new Tensor<T>([_outputFeatures]);

        InitializeParameters();
    }

    /// <summary>
    /// Initializes layer parameters using Xavier initialization with Engine operations.
    /// </summary>
    private void InitializeParameters()
    {
        // Xavier/Glorot initialization using Engine operations
        InitializeTensor(_selfWeights, _inputFeatures, _outputFeatures);
        InitializeTensor(_neighborWeights, _inputFeatures, _outputFeatures);

        // Initialize bias to zero
        _bias.Fill(NumOps.Zero);

        RegisterTrainableParameter(_selfWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_neighborWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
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

        SaveForBackward(ref _lastInput, processInput);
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

        SaveForBackward(ref _adjForBatch, adjForBatch);

        // Step 1: Compute degrees for normalization
        var degrees = Engine.ReduceSum(adjForBatch, [2], keepDims: false); // [batch, nodes]
        SaveForBackward(ref _lastDegrees, degrees);

        // Only an isolated node divides by 1. Clamping at 1 would also catch fractional edge weights that sum to less
        // than 1, whose neighbourhood would then not be averaged.
        var safeDegrees = Engine.TensorAdd(degrees, Engine.TensorEquals(degrees, NumOps.Zero));

        // Step 2: Aggregate neighbor features using vectorized operations
        var aggregated = ComputeVectorizedAggregation(processInput, safeDegrees, batchSize, numNodes, adjForBatch);
        SaveForBackward(ref _lastAggregated, aggregated);

        // Step 3: Transform self features (3D @ 2D requires reshape pattern)
        var selfTransformed = BatchedMatMul3Dx2D(processInput, EffectiveSelfWeights, batchSize, numNodes, _inputFeatures, _outputFeatures);

        // Step 4: Transform neighbor features (3D @ 2D requires reshape pattern)
        var neighborTransformed = BatchedMatMul3Dx2D(aggregated, _neighborWeights, batchSize, numNodes, _inputFeatures, _outputFeatures);

        // Step 5: Combine: self + neighbor + bias
        var combined = Engine.TensorAdd(selfTransformed, neighborTransformed);
        var biasBroadcast = BroadcastBias(_bias, batchSize, numNodes);
        var preNorm = Engine.TensorAdd(combined, biasBroadcast);

        // Step 6: Apply L2 normalization if enabled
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

    /// <summary>
    /// Computes vectorized aggregation using Engine operations.
    /// </summary>
    private Tensor<T> ComputeVectorizedAggregation(Tensor<T> input, Tensor<T> safeDegrees, int batchSize, int numNodes, Tensor<T> adjForBatch)
    {
        switch (_aggregatorType)
        {
            case SAGEAggregatorType.Sum:
                // Sum aggregation: A @ X (batched matmul: [batch, nodes, nodes] @ [batch, nodes, features])
                return Engine.BatchMatMul(adjForBatch, input);

            case SAGEAggregatorType.Mean:
                // Mean aggregation: (A @ X) / degree (batched matmul then divide)
                var sumAgg = Engine.BatchMatMul(adjForBatch, input);
                int features = input.Shape[2];
                var degreesExpanded = Engine.Reshape(safeDegrees, new[] { batchSize, numNodes, 1 });
                // Broadcast degrees to match feature dimension: [batch, nodes, 1] -> [batch, nodes, features]
                var degreesBroadcast = Engine.TensorTile(degreesExpanded, [1, 1, features]);
                return Engine.TensorDivide(sumAgg, degreesBroadcast);

            case SAGEAggregatorType.MaxPool:
                // Max aggregation requires masking non-neighbors with -inf then taking max
                return ComputeMaxAggregation(input, batchSize, numNodes, adjForBatch);

            default:
                return Engine.BatchMatMul(adjForBatch, input);
        }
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
    /// Computes max aggregation over neighbors using masked reduce.
    /// Stores max indices for proper backward pass gradient routing.
    /// </summary>
    private Tensor<T> ComputeMaxAggregation(Tensor<T> input, int batchSize, int numNodes, Tensor<T> adjForBatch)
    {
        int features = input.Shape[2];

        // Expand input for broadcasting: [batch, 1, nodes, features]
        var expanded = Engine.Reshape(input, new[] { batchSize, 1, numNodes, features });

        // Tile to [batch, nodes, nodes, features]
        var tiled = Engine.TensorTile(expanded, [1, numNodes, 1, 1]);

        // Create mask from adjacency: [batch, nodes, nodes, 1]
        var adjExpanded = Engine.Reshape(adjForBatch, new[] { batchSize, numNodes, numNodes, 1 });

        // Mask non-neighbors with -inf
        var negInf = new Tensor<T>(tiled._shape);
        negInf.Fill(NumOps.MinValue);

        var zeroTensor = new Tensor<T>(adjExpanded._shape);
        zeroTensor.Fill(NumOps.Zero);
        var mask = Engine.TensorGreaterThan(adjExpanded, zeroTensor);

        // Broadcast mask to feature dimension
        var maskBroadcast = Engine.TensorTile(mask, [1, 1, 1, features]);
        var masked = Engine.TensorWhere(maskBroadcast, tiled, negInf);

        // Store input shape for backward pass
        _lastMaxInputShape = masked._shape;

        // Reduce max over neighbors axis (axis 2) and store indices for backward
        var result = Engine.ReduceMax(masked, [2], keepDims: false, out int[] maxIndices);
        _lastMaxIndices = maxIndices;

        // A node with no neighbour has every candidate masked, so its max is the MinValue fill (~-1.8e308 for
        // double), which the neighbour weights would then scale to ~1e308. An empty neighbourhood aggregates to
        // zero (PyG / DGL), so gate each row by whether it has any edge: [batch, nodes, 1], 1 or 0.
        var rowHasNeighbor = Engine.TensorGreaterThan(Engine.ReduceMax(adjForBatch, [2], keepDims: true), NumOps.Zero);
        SaveForBackward(ref _lastMaxRowGate, rowHasNeighbor);
        // MinValue is finite, so MinValue * 0 is 0 (no inf * 0 NaN).
        return Engine.TensorMultiply(result, rowHasNeighbor);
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

    /// <summary>
    /// Backpropagates through L2 normalization.
    /// </summary>
    private Tensor<T> BackpropThroughL2Norm(Tensor<T> gradient, Tensor<T> preNorm, int batchSize, int numNodes)
    {
        // For L2 norm: y = x / ||x||
        // Gradient: dy/dx = (I - y * y^T) / ||x||

        int featureDim = preNorm.Shape[2];

        // Compute squared values and norms
        var squared = Engine.TensorMultiply(preNorm, preNorm);
        var normSquared = Engine.ReduceSum(squared, [2], keepDims: true);
        var epsilon = new Tensor<T>(normSquared._shape);
        epsilon.Fill(NumOps.FromDouble(1e-12));
        normSquared = Engine.TensorAdd(normSquared, epsilon);
        var norm = Engine.TensorSqrt(normSquared);

        // Broadcast norm to match feature dimension: [batch, nodes, 1] -> [batch, nodes, features]
        var normBroadcast = Engine.TensorTile(norm, [1, 1, featureDim]);

        // Normalized output
        var normalized = Engine.TensorDivide(preNorm, normBroadcast);

        // Compute dot product of gradient and normalized output
        var dotProduct = Engine.TensorMultiply(gradient, normalized);
        var dotSum = Engine.ReduceSum(dotProduct, [2], keepDims: true);

        // Broadcast dotSum to match feature dimension
        var dotSumBroadcast = Engine.TensorTile(dotSum, [1, 1, featureDim]);

        // Gradient: (gradient - normalized * dot_sum) / norm
        var scaled = Engine.TensorMultiply(normalized, dotSumBroadcast);
        var diff = Engine.TensorSubtract(gradient, scaled);
        return Engine.TensorDivide(diff, normBroadcast);
    }

    /// <summary>
    /// Backpropagates through aggregation operation.
    /// </summary>
    private Tensor<T> BackpropThroughAggregation(Tensor<T> aggGradient, int batchSize, int numNodes)
    {
        // Use the stored batched adjacency matrix for backward pass
        var adjBatched = _adjForBatch ?? _adjacencyMatrix ?? throw new InvalidOperationException("_adjacencyMatrix has not been initialized.");

        switch (_aggregatorType)
        {
            case SAGEAggregatorType.Sum:
                // For sum: gradient flows back through A^T (batched transpose)
                var adjT = Engine.TensorPermute(adjBatched, [0, 2, 1]); // [batch, nodes, nodes] -> transpose last 2 dims
                return Engine.BatchMatMul(adjT, aggGradient);

            case SAGEAggregatorType.Mean:
                // For mean: gradient flows back through A^T and is divided by degree
                var adjTMean = Engine.TensorPermute(adjBatched, [0, 2, 1]);
                var gradThroughAdj = Engine.BatchMatMul(adjTMean, aggGradient);
                var safeDegrees = Engine.TensorMax((_lastDegrees ?? throw new InvalidOperationException("_lastDegrees is null where it is required.")), NumOps.One);
                var degExpanded = safeDegrees.Reshape([batchSize, numNodes, 1]);
                // Broadcast degree to match feature dimension
                int featureDim = aggGradient.Shape[2];
                var degBroadcast = Engine.TensorTile(degExpanded, [1, 1, featureDim]);
                return Engine.TensorDivide(gradThroughAdj, degBroadcast);

            case SAGEAggregatorType.MaxPool:
                // For max pooling: gradient only flows to the max elements
                // Use stored indices from forward pass for proper gradient routing
                if (_lastMaxIndices != null && _lastMaxInputShape != null)
                {
                    // Use ReduceMaxBackward to route gradients to correct positions
                    // An isolated node's aggregation is the constant 0, so none of its gradient reaches the inputs.
                    var gatedAggGradient = _lastMaxRowGate is null ? aggGradient : Engine.TensorMultiply(aggGradient, _lastMaxRowGate);
                    var maxGradExpanded = Engine.ReduceMaxBackward(gatedAggGradient, _lastMaxIndices, _lastMaxInputShape);

                    // The expanded gradient has shape [batch, nodes, nodes, features]
                    // We need to sum over the target node dimension to get [batch, nodes, features]
                    return Engine.ReduceSum(maxGradExpanded, [2], keepDims: false);
                }
                else
                {
                    // Fallback if indices not available (shouldn't happen in normal flow)
                    var adjTMax = Engine.TensorPermute(adjBatched, [0, 2, 1]);
                    return Engine.BatchMatMul(adjTMax, aggGradient);
                }

            default:
                var adjTDefault = Engine.TensorPermute(adjBatched, [0, 2, 1]);
                return Engine.BatchMatMul(adjTDefault, aggGradient);
        }
    }

    /// <summary>
    /// Computes gradients using fully vectorized Engine operations as fallback.
    /// </summary>
    private void ComputeGradientsViaEngine(Tensor<T> gradient, int batchSize, int numNodes)
    {
        // Self weights gradient: input^T @ gradient (batched matmul then sum)
        // Use permute for batched transpose: [batch, nodes, features] -> [batch, features, nodes]
        var inputBatchedT = Engine.TensorPermute((_lastInput ?? throw new InvalidOperationException("_lastInput is null where it is required.")), [0, 2, 1]);
        // Batched matmul: [batch, features, nodes] @ [batch, nodes, output] -> [batch, features, output]
        var selfWeightsGradBatched = Engine.BatchMatMul(inputBatchedT, gradient);
        // Sum over batch dimension
        _selfWeightsGradient = Engine.ReduceSum(selfWeightsGradBatched, [0], keepDims: false);

        // Neighbor weights gradient: aggregated^T @ gradient (batched matmul then sum)
        // Use permute for batched transpose: [batch, nodes, features] -> [batch, features, nodes]
        var aggBatchedT = Engine.TensorPermute((_lastAggregated ?? throw new InvalidOperationException("_lastAggregated is null where it is required.")), [0, 2, 1]);
        // Batched matmul: [batch, features, nodes] @ [batch, nodes, output] -> [batch, features, output]
        var neighborWeightsGradBatched = Engine.BatchMatMul(aggBatchedT, gradient);
        // Sum over batch dimension
        _neighborWeightsGradient = Engine.ReduceSum(neighborWeightsGradBatched, [0], keepDims: false);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        if (_selfWeightsGradient == null || _neighborWeightsGradient == null || _biasGradient == null)
        {
            throw new InvalidOperationException("Backward must be called before UpdateParameters.");
        }

        // Update using vectorized Engine operations
        Engine.TensorSubtractInPlace(_selfWeights,
            Engine.TensorMultiplyScalar(_selfWeightsGradient, learningRate));
        Engine.TensorSubtractInPlace(_neighborWeights,
            Engine.TensorMultiplyScalar(_neighborWeightsGradient, learningRate));
        Engine.TensorSubtractInPlace(_bias,
            Engine.TensorMultiplyScalar(_biasGradient, learningRate));
    }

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

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _selfWeightsGradient = null; _neighborWeightsGradient = null; _biasGradient = null;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _lastInput = null;
        _lastAggregated = null;
        _lastDegrees = null;
        _lastMaxIndices = null;
        _lastMaxInputShape = null;
        _lastMaxRowGate = null;
        _adjForBatch = null;
        _selfWeightsGradient = null;
        _neighborWeightsGradient = null;
        _biasGradient = null;
    }

#region GPU Helper Methods

    /// <summary>
    /// CPU fallback for copying data to an offset in a destination buffer.
    /// </summary>
    private static void CopyToOffsetCpu(IDirectGpuBackend backend, IGpuBuffer sourceBuffer, IGpuBuffer destBuffer, int destOffset, int size)
    {
        float[] source = backend.DownloadBuffer(sourceBuffer);
        float[] dest = backend.DownloadBuffer(destBuffer);
        Array.Copy(source, 0, dest, destOffset, size);
        using var tempBuffer = backend.AllocateBuffer(dest);
        backend.Copy(tempBuffer, destBuffer, dest.Length);
    }

    /// <summary>
    /// CPU fallback for applying activation function.
    /// </summary>
    private static void ApplyActivationCpu(IDirectGpuBackend backend, IGpuBuffer buffer, int size, FusedActivationType activationType)
    {
        switch (activationType)
        {
            case FusedActivationType.ReLU:
                backend.Relu(buffer, buffer, size);
                break;
            case FusedActivationType.Sigmoid:
                backend.Sigmoid(buffer, buffer, size);
                break;
            case FusedActivationType.Tanh:
                backend.Tanh(buffer, buffer, size);
                break;
            case FusedActivationType.GELU:
                backend.Gelu(buffer, buffer, size);
                break;
                // None/Identity does nothing
        }
    }

    #endregion
}
