using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements edge convolution for mesh-based neural networks (MeshCNN style).
/// </summary>
/// <remarks>
/// <para>
/// MeshEdgeConvLayer processes triangle meshes by treating edges as the fundamental unit.
/// Each edge connects two triangular faces, and the layer learns to extract features
/// from the geometric relationship between these faces.
/// </para>
/// <para><b>For Beginners:</b> Think of a mesh as a surface made of connected triangles.
/// Each triangle edge is shared by (at most) two triangles. This layer examines each edge
/// and the two triangles it connects to learn meaningful features about the shape.
/// 
/// Key concepts:
/// - Edge: A line segment connecting two vertices, shared by up to 2 faces
/// - Dihedral angle: The angle between two faces sharing an edge
/// - Edge features: Properties like length, angles, and face normals
/// 
/// The layer learns to recognize patterns in how faces connect, enabling recognition
/// of shapes, surface curvature, and other geometric properties.
/// </para>
/// <para>
/// Reference: "MeshCNN: A Network with an Edge" by Hanocka et al., SIGGRAPH 2019
/// </para>
/// <para>
/// <b>Breaking change:</b> the convolution now acts on MeshCNN's order-invariant neighbour features
/// (<c>e, a + c, b + d, |a - c|, |b - d|</c>). The weight shape is unchanged, so a checkpoint saved by the earlier
/// layer (which convolved the raw neighbour features) would load into the same shapes but compute a different
/// operation. Checkpoints therefore record the feature-basis version (at the head of the layer payload, and as
/// the layout version of <see cref="AiDotNet.NeuralNetworks.MeshCNN{T}"/>), and loading one without it throws
/// <see cref="System.IO.InvalidDataException"/> asking for the model to be retrained instead of silently running the
/// old weights on the new features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Graph)]
[LayerTask(LayerTask.GraphProcessing)]
[LayerProperty(ApiShape = LayerApiShape.GraphWithSetup, IsTrainable = true, ChangesShape = true, TestInputShape = "8, 3", TestConstructorArgs = "3, 6, 4, (AiDotNet.Interfaces.IActivationFunction<double>?)null", TestSetupCode = "var e = new int[8, 4]; for (int i = 0; i < 8; i++) for (int j = 0; j < 4; j++) e[i, j] = (i * 3 + j + 1) % 8; ((AiDotNet.NeuralNetworks.Layers.MeshEdgeConvLayer<double>)layer).SetEdgeAdjacency(e);")]
// Rank 2 ONLY, and the layer says so itself: ForwardTraced opens with
// `if (input.Rank != 2 || input.Shape[1] != InputChannels) throw`, quoting the expected shape as
// [numEdges, InputChannels]. No other rank is reachable.
//
// The leading axis is Other, following PointConvolutionLayer's reasoning: it counts MESH EDGES. Edges are
// an unordered set indexed by an adjacency table, not a sequence and not a batch, so naming it Time or
// Batch would claim a role a downstream layer could then check against and be wrong about.
[TensorLayout(TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Input,
    Note = "Leading axis is the mesh edge count; edges are an unordered set, so it takes no sequence role.")]
[TensorLayout(TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
[CustomSerializationFormat]
public partial class MeshEdgeConvLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// One output row per input edge, with the channel width becoming <see cref="OutputChannels"/>. Read
    /// off <c>ForwardTraced</c>: <c>AggregateEdgeFeatures</c> returns <c>[numEdges, aggregatedFeatures]</c>
    /// and the matmul against the transposed <c>_weights</c> (declared
    /// <c>[OutputChannels, InputChannels * (1 + NumNeighbors)]</c>) yields <c>[numEdges, OutputChannels]</c>.
    /// </para>
    /// <para>
    /// The edge axis is <c>Same</c>, not a window and not a reduction. Neighbour features are GATHERED
    /// into each edge's own row - the aggregation widens the FEATURE axis by <c>1 + NumNeighbors</c>
    /// internally and the projection collapses it again - so the edge count that goes in is the edge count
    /// that comes out. <c>NumNeighbors</c> therefore never appears in this contract: it sizes an
    /// intermediate, not an output axis.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || OutputChannels <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other)),
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(OutputChannels)),
        };
    }

    #region Properties

    /// <summary>
    /// Gets the number of input feature channels per edge.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Input channels represent features associated with each edge. Initial edge features
    /// typically include dihedral angle, edge length ratios, and inner angles (5 features).
    /// After processing, this can be any number of learned features.
    /// </para>
    /// </remarks>
    public int InputChannels { get; private set; }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["NumNeighbors"] = NumNeighbors.ToString();
        return metadata;
    }

    /// <summary>
    /// Version of the neighbour-feature basis the weights act on: 1 is the order-invariant basis
    /// <c>e, a + c, b + d, |a - c|, |b - d|</c>. Written at the head of the layer payload; checkpoints from before it
    /// (raw-neighbour basis) carry no version.
    /// </summary>
    internal const int FeatureBasisVersion = 1;

    // Prefix of the layer payload. A legacy payload (raw-neighbour basis) starts directly with the base
    // layer-parameter magic, so the two formats are told apart by their first word.
    private const int FeatureBasisPayloadMagic = unchecked((int)0x4D454331); // "MEC1"

    internal const string LegacyFeatureBasisMessage =
        "This MeshEdgeConvLayer checkpoint was saved before the convolution switched to MeshCNN's order-invariant " +
        "neighbour features (e, a + c, b + d, |a - c|, |b - d|). Its weights were trained on the raw neighbour " +
        "features and would compute a different operation, so it cannot be loaded: retrain the model.";

    /// <summary>
    /// Gets the number of output feature channels per edge.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each output channel corresponds to a learned filter that detects specific
    /// edge patterns. More channels allow learning more diverse patterns.
    /// </para>
    /// </remarks>
    public int OutputChannels { get; private set; }

    /// <summary>
    /// Gets the number of neighboring edges to consider for each edge convolution.
    /// </summary>
    /// <remarks>
    /// <para>
    /// In MeshCNN, each edge has 4 neighboring edges (2 from each adjacent face), stored as
    /// <c>(a, b, c, d)</c> with <c>(a, b)</c> from the first face and <c>(c, d)</c> from the second.
    /// The count must be even: neighbor <c>i</c> is paired with neighbor <c>i + NumNeighbors / 2</c>
    /// in the order-invariant symmetric features <c>a + c</c> and <c>|a - c|</c>.
    /// </para>
    /// </remarks>
    public int NumNeighbors { get; private set; }

    /// <summary>
    /// Gets a value indicating whether this layer supports training (backpropagation).
    /// </summary>
    /// <value>Always <c>true</c> for MeshEdgeConvLayer as it has learnable parameters.</value>
    public override bool SupportsTraining => true;

    #endregion

    #region Private Fields

    /// <summary>
    /// Learnable weights for edge convolution [OutputChannels, InputChannels * (1 + NumNeighbors)].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _weights;

    /// <summary>
    /// Learnable bias values [OutputChannels].
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _biases;

    /// <summary>
    /// Cached weight gradients from backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _weightsGradient;

    /// <summary>
    /// Cached bias gradients from backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _biasesGradient;

    /// <summary>
    /// Cached edge adjacency from the last forward pass.
    /// </summary>
    private int[,]? _lastEdgeAdjacency;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the <see cref="MeshEdgeConvLayer{T}"/> class.
    /// </summary>
    /// <param name="inputChannels">Number of input feature channels per edge.</param>
    /// <param name="outputChannels">Number of output feature channels per edge.</param>
    /// <param name="numNeighbors">Number of neighboring edges per edge. Default is 4 (standard MeshCNN).</param>
    /// <param name="activation">The activation function to apply. Defaults to ReLU.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when parameters are non-positive.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates an edge convolution layer for processing mesh data.</para>
    /// <para>
    /// Typical usage:
    /// - inputChannels: 5 for initial edge features (dihedral angle, ratios, inner angles)
    /// - outputChannels: 32, 64, 128, etc. depending on network depth
    /// - numNeighbors: 4 (each edge has 4 neighboring edges in a triangular mesh)
    /// </para>
    /// </remarks>
    public MeshEdgeConvLayer(
        int inputChannels,
        int outputChannels,
        int numNeighbors = 4,
        IActivationFunction<T>? activationFunction = null)
        : base(
            [inputChannels],
            [outputChannels],
            activationFunction ?? new ReLUActivation<T>())
    {
        ValidateParameters(inputChannels, outputChannels, numNeighbors);

        InputChannels = inputChannels;
        OutputChannels = outputChannels;
        NumNeighbors = numNeighbors;

        int weightInputSize = inputChannels * (1 + numNeighbors);
        _weights = new Tensor<T>([outputChannels, weightInputSize]);
        _biases = new Tensor<T>([outputChannels]);

        InitializeWeights();
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MeshEdgeConvLayer{T}"/> class with vector activation.
    /// </summary>
    /// <param name="inputChannels">Number of input feature channels per edge.</param>
    /// <param name="outputChannels">Number of output feature channels per edge.</param>
    /// <param name="numNeighbors">Number of neighboring edges per edge. Default is 4.</param>
    /// <param name="vectorActivation">The vector activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// Vector activation functions operate on entire vectors at once, which can be more efficient
    /// for operations like Softmax that need to consider all elements together.
    /// </para>
    /// </remarks>
    public MeshEdgeConvLayer(
        int inputChannels,
        int outputChannels,
        int numNeighbors = 4,
        IVectorActivationFunction<T>? vectorActivation = null)
        : base(
            [inputChannels],
            [outputChannels],
            vectorActivation ?? new ReLUActivation<T>())
    {
        ValidateParameters(inputChannels, outputChannels, numNeighbors);

        InputChannels = inputChannels;
        OutputChannels = outputChannels;
        NumNeighbors = numNeighbors;

        int weightInputSize = inputChannels * (1 + numNeighbors);
        _weights = new Tensor<T>([outputChannels, weightInputSize]);
        _biases = new Tensor<T>([outputChannels]);

        InitializeWeights();
    }

    #endregion

    #region Static Helper Methods

    /// <summary>
    /// Validates constructor parameters.
    /// </summary>
    /// <param name="inputChannels">Number of input channels.</param>
    /// <param name="outputChannels">Number of output channels.</param>
    /// <param name="numNeighbors">Number of neighbors.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when any parameter is invalid.</exception>
    private static void ValidateParameters(int inputChannels, int outputChannels, int numNeighbors)
    {
        if (inputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputChannels), "Input channels must be positive.");
        if (outputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputChannels), "Output channels must be positive.");
        if (numNeighbors <= 0 || numNeighbors % 2 != 0)
            throw new ArgumentOutOfRangeException(nameof(numNeighbors),
                "Number of neighbors must be a positive even number: MeshCNN pairs neighbor i of the first face " +
                "with neighbor i + NumNeighbors / 2 of the second face (4 for a triangle mesh).");
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes weights using He (Kaiming) uniform initialization and biases to zero.
    /// </summary>
    /// <remarks>
    /// <para>
    /// He initialization scales weights based on fan-in to prevent vanishing/exploding gradients.
    /// Formula: weight ~ U(-sqrt(2 / fan_in), sqrt(2 / fan_in))
    /// </para>
    /// </remarks>
    private void InitializeWeights()
    {
        // Weights outlive any caller's TensorArena, which would reissue an engine result's buffer after Reset/Dispose.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        int fanIn = InputChannels * (1 + NumNeighbors);
        // === Vectorized: He initialization using TensorRandomUniformRange (Phase C: New IEngine methods) ===
        T scale = NumOps.Sqrt(NumericalStabilityHelper.SafeDiv(
            NumOps.FromDouble(2.0),
            NumOps.FromDouble(fanIn)));

        // Initialize weights in [-scale, scale] range
        _weights = ArenaOwnership.Owned(Engine.TensorRandomUniformRange<T>(_weights._shape, NumOps.Negate(scale), scale, Random.Next()));

        // Initialize biases to zero
        _biases = new Tensor<T>(_biases._shape);
        Engine.TensorFill(_biases, NumOps.Zero);

        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    }

    #endregion

    #region Forward Pass

    /// <summary>
    /// Performs the forward pass of edge convolution.
    /// </summary>
    /// <param name="input">
    /// Edge features tensor of shape [numEdges, InputChannels].
    /// </param>
    /// <returns>
    /// Output tensor of shape [numEdges, OutputChannels] after convolution and activation.
    /// </returns>
    /// <exception cref="ArgumentException">Thrown when input has invalid shape.</exception>
    /// <exception cref="InvalidOperationException">Thrown when edge adjacency is not set.</exception>
    /// <remarks>
    /// <para>
    /// This method requires edge adjacency to be set via <see cref="SetEdgeAdjacency"/> before calling.
    /// The convolution aggregates features from each edge and its neighbors.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != InputChannels)
        {
            throw new ArgumentException(
                $"MeshEdgeConvLayer expects input shape [numEdges, {InputChannels}], got [{string.Join(", ", input._shape)}].",
                nameof(input));
        }

        if (_lastEdgeAdjacency == null)
        {
            throw new InvalidOperationException(
                "Edge adjacency must be set via SetEdgeAdjacency before calling Forward.");
        }

        int numEdges = input.Shape[0];
        var aggregatedInput = AggregateEdgeFeatures(input, _lastEdgeAdjacency, numEdges);

        // Forward: output = aggregatedInput @ weights.T + biases
        var weightsTransposed = Engine.TensorTranspose(_weights);
        var preActivation = Engine.TensorMatMul(aggregatedInput, weightsTransposed);
        preActivation = AddBiases(preActivation);

        var output = ApplyActivation(preActivation);

        return output;
    }

    /// <summary>
    /// Sets the edge adjacency information for the current mesh.
    /// </summary>
    /// <param name="edgeAdjacency">
    /// A 2D array of shape [numEdges, NumNeighbors] containing neighbor edge indices.
    /// Use -1 for boundary edges with fewer neighbors.
    /// </param>
    /// <exception cref="ArgumentNullException">Thrown when edgeAdjacency is null.</exception>
    /// <exception cref="ArgumentException">Thrown when second dimension doesn't match NumNeighbors.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells the layer how edges are connected in your mesh.</para>
    /// <para>
    /// For each edge, provide the indices of its neighboring edges. In a standard triangular mesh,
    /// each edge has 4 neighbors (2 per adjacent face). For boundary edges with fewer neighbors,
    /// use -1 as a placeholder.
    /// </para>
    /// </remarks>
    public void SetEdgeAdjacency(int[,] edgeAdjacency)
    {
        if (edgeAdjacency == null)
            throw new ArgumentNullException(nameof(edgeAdjacency));

        if (edgeAdjacency.GetLength(1) != NumNeighbors)
        {
            throw new ArgumentException(
                $"Edge adjacency must have {NumNeighbors} neighbors per edge, got {edgeAdjacency.GetLength(1)}.",
                nameof(edgeAdjacency));
        }

        _lastEdgeAdjacency = edgeAdjacency;
    }

    /// <summary>
    /// Builds MeshCNN's order-invariant neighborhood features for every edge.
    /// </summary>
    /// <param name="input">Input edge features [numEdges, InputChannels].</param>
    /// <param name="adjacency">Edge adjacency [numEdges, NumNeighbors] in MeshCNN order.</param>
    /// <param name="numEdges">Number of edges.</param>
    /// <returns>Aggregated features [numEdges, InputChannels * (1 + NumNeighbors)].</returns>
    /// <remarks>
    /// <para>
    /// MeshCNN (Hanocka et al. 2019, eq. 2) orders an edge's one-ring <c>(a, b, c, d)</c> only up to the
    /// swap <c>(a, b, c, d) &lt;-&gt; (c, d, a, b)</c> of its two faces. The convolution is applied to the
    /// symmetric features <c>[e, a + c, b + d, |a - c|, |b - d|]</c>, which are identical under that swap,
    /// exactly as the reference <c>MeshConv.create_GeMM</c>. For a general even <c>NumNeighbors = 2k</c>
    /// neighbor <c>i</c> of the first face is paired with neighbor <c>i + k</c> of the second face, giving
    /// <c>[e, n_0 + n_k, ..., n_(k-1) + n_(2k-1), |n_0 - n_k|, ..., |n_(k-1) - n_(2k-1)|]</c>.
    /// A missing neighbor (index -1 or out of range) contributes a zero row, as the reference's zero padding.
    /// </para>
    /// </remarks>
    private Tensor<T> AggregateEdgeFeatures(Tensor<T> input, int[,] adjacency, int numEdges)
    {
        // The parts are joined with one Concat rather than written into a rented buffer with
        // TensorSetSlice in a loop: the mutating pattern does not compose with GraphMode /
        // compiled-plan lazy recording, while Concat realizes correctly in eager and lazy mode.
        var neighbors = new Tensor<T>[NumNeighbors];
        for (int n = 0; n < NumNeighbors; n++)
        {
            // Per-edge neighbor index at this position + a validity mask that zeros out
            // missing neighbors (clamped to index 0, masked to 0 below).
            var neighborIndices = new int[numEdges];
            var maskData = new T[numEdges];
            for (int e = 0; e < numEdges; e++)
            {
                int idx = adjacency[e, n];
                bool valid = idx >= 0 && idx < numEdges;
                neighborIndices[e] = valid ? idx : 0;
                maskData[e] = valid ? NumOps.One : NumOps.Zero;
            }

            var indicesTensor = new Tensor<int>(neighborIndices, [numEdges]);
            var gathered = Engine.TensorGather(input, indicesTensor, axis: 0);          // [E, C]
            var mask = new Tensor<T>(maskData, [numEdges, 1]);
            neighbors[n] = Engine.TensorMultiply(gathered, Engine.TensorTile(mask, [1, InputChannels]));
        }

        int half = NumNeighbors / 2;
        var parts = new Tensor<T>[1 + NumNeighbors];
        parts[0] = input; // self-features [numEdges, InputChannels]
        for (int i = 0; i < half; i++)
        {
            parts[1 + i] = Engine.TensorAdd(neighbors[i], neighbors[i + half]);
            parts[1 + half + i] = Engine.TensorAbs(Engine.TensorSubtract(neighbors[i], neighbors[i + half]));
        }

        return Engine.Concat(parts, 1);
    }

    /// <summary>
    /// Adds bias values to each output channel using vectorized operations.
    /// </summary>
    /// <param name="convOutput">The convolution output tensor [numEdges, OutputChannels].</param>
    /// <returns>Tensor with biases added to each channel.</returns>
    private Tensor<T> AddBiases(Tensor<T> convOutput)
    {
        int numEdges = convOutput.Shape[0];
        var biasExpanded = Engine.Reshape(_biases, new[] { 1, OutputChannels });
        return Engine.TensorAdd(convOutput, biasExpanded);
    }

    #endregion

    #region Parameter Management

    /// <summary>
    /// Updates the layer parameters using the computed gradients and learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate for gradient descent.</param>
    /// <exception cref="InvalidOperationException">Thrown when Backward has not been called.</exception>
    public override void UpdateParameters(T learningRate)
    {
        if (_weightsGradient == null || _biasesGradient == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        var scaledWeightGrad = Engine.TensorMultiplyScalar(_weightsGradient, learningRate);
        Engine.TensorSubtractInPlace(_weights, scaledWeightGrad);

        var scaledBiasGrad = Engine.TensorMultiplyScalar(_biasesGradient, learningRate);
        Engine.TensorSubtractInPlace(_biases, scaledBiasGrad);
    }

    /// <summary>
    /// Gets the weight tensor.
    /// </summary>
    /// <returns>The weights tensor.</returns>
    public override Tensor<T> GetWeights() => _weights;

    /// <summary>
    /// Gets the bias tensor.
    /// </summary>
    /// <returns>The bias tensor.</returns>
    public override Tensor<T> GetBiases() => _biases;

    #endregion

    #region State Management

    /// <summary>
    /// Resets the cached state from forward/backward passes.
    /// </summary>
    public override void ResetState()
    {
        _weightsGradient = null;
        _biasesGradient = null;
    }

    #endregion

    #region Serialization

    /// <summary>
    /// Writes the feature-basis header, then the standard layer payload.
    /// </summary>
    public override void Serialize(BinaryWriter writer)
    {
        if (writer is null) throw new ArgumentNullException(nameof(writer));
        writer.Write(FeatureBasisPayloadMagic);
        writer.Write(FeatureBasisVersion);
        base.Serialize(writer);
    }

    /// <summary>
    /// Validates the feature-basis header before restoring weights; a legacy (raw-neighbour basis) payload is
    /// rejected with a message asking for retraining.
    /// </summary>
    public override void Deserialize(BinaryReader reader)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        int magic = reader.ReadInt32();
        if (magic != FeatureBasisPayloadMagic)
        {
            throw new System.IO.InvalidDataException(LegacyFeatureBasisMessage);
        }

        int version = reader.ReadInt32();
        if (version != FeatureBasisVersion)
        {
            throw new System.IO.InvalidDataException(
                $"Unsupported MeshEdgeConvLayer payload version {version}; expected {FeatureBasisVersion}.");
        }

        base.Deserialize(reader);
    }

    #endregion

    #region JIT Compilation

    #endregion
}
