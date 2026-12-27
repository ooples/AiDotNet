using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.PointCloud.Interfaces;
using AiDotNet.PointCloud.Layers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors;

namespace AiDotNet.PointCloud.Models;

/// <summary>
/// Implements Dynamic Graph CNN (DGCNN) for point cloud processing.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DGCNN treats point clouds as graphs and uses edge convolutions to learn features.
/// </para>
/// <para>
/// Key innovations of DGCNN:
/// - Dynamic graph construction: Rebuilds neighborhood graph at each layer based on learned features
/// - Edge convolution: Learns features from edges connecting nearby points
/// - Captures local geometric structure more effectively than PointNet
/// - Adapts to the feature space, not just spatial coordinates
/// </para>
/// <para>
/// How DGCNN differs from PointNet:
/// - PointNet: Processes each point independently, then aggregates
/// - DGCNN: Explicitly models relationships between neighboring points
/// - Dynamic graphs: Neighborhoods change as features evolve through layers
/// </para>
/// <para>
/// Edge Convolution explained:
/// 1. For each point, find K nearest neighbors (in feature space or spatial)
/// 2. Compute edge features: combine point feature with neighbor features
/// 3. Apply MLP to edge features
/// 4. Aggregate (max pool) edge features for each point
/// 5. Result: New features that incorporate local structure
/// </para>
/// <para>
/// Why dynamic graphs are powerful:
/// - Early layers: Use spatial proximity (XYZ coordinates)
/// - Later layers: Use semantic similarity (learned features)
/// - Example: Points on same chair leg become neighbors even if spatially distant
/// </para>
/// <para>
/// Architecture:
/// 1. Multiple EdgeConv layers with increasing feature dimensions
/// 2. Each layer rebuilds k-NN graph based on current features
/// 3. Concatenate features from all EdgeConv layers
/// 4. A shared layer of 1024 channels, then maximum and average pooling for global features
/// 5. Fully connected layers for classification/segmentation
/// </para>
/// <para>
/// Applications:
/// - Classification: Achieves state-of-the-art on ModelNet40
/// - Part segmentation: Excellent for identifying object parts
/// - Semantic segmentation: Captures fine-grained geometric details
/// - Better than PointNet at capturing local structure
/// </para>
/// <para>
/// Example - chair classification:
/// - Layer 1: Find spatial neighbors (nearby points)
/// - Layer 2: Find points with similar low-level features (edges, corners)
/// - Layer 3: Find points with similar mid-level features (vertical bars, flat surfaces)
/// - Layer 4: Find points with similar high-level features (legs, back, seat)
/// - Final: Combine all levels to recognize "chair"
/// </para>
/// <para>
/// Reference: "Dynamic Graph CNN for Learning on Point Clouds"
/// by Wang et al., ACM Transactions on Graphics 2019
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DGCNN model for point cloud classification with dynamic edge convolution
/// var dgcnn = new DGCNN&lt;float&gt;(new DGCNNOptions { NumClasses = 40, EdgeConvChannels = new[] { 64, 64, 128, 256 }, KnnK = 20, UseDropout = true, DropoutRate = 0.5 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Vector<>))]
[ResearchPaper("Dynamic Graph CNN for Learning on Point Clouds", "https://doi.org/10.1145/3326362", Year = 2019, Authors = "Yue Wang, Yongbin Sun, Ziwei Liu, Sanjay E. Sarma, Michael M. Bronstein, Justin M. Solomon")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Classes,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class DGCNN<T> : NeuralNetworkBase<T>, IPointCloudModel<T>, IPointCloudClassification<T>, IPointCloudSegmentation<T>
{
    private readonly DGCNNOptions _options;

    private int _numClasses;
    private int _inputFeatureDim;
    private int _knnK; // Number of nearest neighbors
    private int[] _edgeConvChannels; // Output channels for each EdgeConv layer
    private int[] _classifierChannels;
    private bool _useDropout;
    private double _dropoutRate;
    private T _learningRate;

    /// <summary>Channels of the shared layer that joins the features of every EdgeConv layer (Wang et al. 2019, Sec. 4.1).</summary>
    private const int EmbeddingChannels = 1024;

    [Scratch]
    private Vector<T>? _globalFeatures;

    /// <summary>
    /// Initializes a new instance of the DGCNN class with default options.
    /// </summary>
    public DGCNN()
        : this(new DGCNNOptions(), null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the DGCNN class with configurable options.
    /// </summary>
    /// <param name="options">Configuration options for the DGCNN model.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    public DGCNN(DGCNNOptions options, ILossFunction<T>? lossFunction = null)
        // Default to CrossEntropyWithLogitsLoss (fused LogSoftmax + NLL, = PyTorch F.cross_entropy,
        // the loss the reference DGCNN trains with) rather than the generic MultiClassClassification
        // default (CategoricalCrossEntropyLoss, which has RequiresProbabilityInputs = true). The head
        // emits raw logits, so the loss must be the logits form; pairing raw logits with the
        // probability-input loss made the per-class gradient ill-posed and drove the logits to grow
        // without bound (training loss climbed instead of falling).
        : base(CreateArchitecture(options), lossFunction ?? new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>())
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }
        _options = options;
        Options = _options;
        if (options.NumClasses <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.NumClasses), "Number of classes must be positive.");
        }
        if (options.InputFeatureDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.InputFeatureDim), "InputFeatureDim must be positive.");
        }
        if (options.KnnK <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.KnnK), "KnnK must be positive.");
        }
        if (options.DropoutRate < 0.0 || options.DropoutRate >= 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), "DropoutRate must be in [0, 1).");
        }

        _numClasses = options.NumClasses;
        _inputFeatureDim = options.InputFeatureDim;
        _knnK = options.KnnK;
        _edgeConvChannels = ValidatePositiveArray(options.EdgeConvChannels, nameof(options.EdgeConvChannels));
        _classifierChannels = options.ClassifierChannels == null || options.ClassifierChannels.Length == 0
            ? []
            : ValidatePositiveArray(options.ClassifierChannels, nameof(options.ClassifierChannels));
        _useDropout = options.UseDropout;
        _dropoutRate = options.DropoutRate;
        _learningRate = NumOps.FromDouble(options.LearningRate);

        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> CreateArchitecture(DGCNNOptions options)
    {
        if (options is null)
            throw new ArgumentNullException(nameof(options));

        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputHeight: 1,
            inputWidth: 1,
            inputDepth: options.InputFeatureDim,
            outputSize: options.NumClasses)
        {
            // Bind the caller's reproducibility contract before NeuralNetworkBase starts
            // the per-layer initialization sequence. Reading Seed later in the derived
            // constructor is too late: EdgeConv/classifier weights are initialized from
            // the architecture-scoped stream established by the base constructor.
            RandomSeed = options.Seed
        };
    }

    protected override void InitializeLayers()
    {
        ClearLayers();

        if (Architecture?.Layers != null && Architecture.Layers.Count > 0)
        {
            foreach (var layer in Architecture.Layers)
            {
                AddLayerToCollection(layer);
            }

            return;
        }

        // Build EdgeConv layers
        int inputChannels = _inputFeatureDim; // Start with XYZ coordinates

        foreach (var outChannels in _edgeConvChannels)
        {
            var edgeConvLayer = new EdgeConvLayer<T>(inputChannels, outChannels, _knnK);
            AddLayerToCollection(edgeConvLayer);

            inputChannels = outChannels;
        }

        // Concatenate features from all EdgeConv layers
        int totalFeatures = _edgeConvChannels.Sum();

        AddLayerToCollection(new PointConvolutionLayer<T>(totalFeatures, EmbeddingChannels, new IdentityActivation<T>()));
        AddNormalizedActivation(EmbeddingChannels);

        // Global feature aggregation. The forward pass puts the average of every channel beside its maximum.
        AddLayerToCollection(new AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>(EmbeddingChannels));

        int classifierInput = 2 * EmbeddingChannels;
        if (_classifierChannels.Length == 0)
        {
            // Raw-logit classification head: DGCNN's loss is CrossEntropyWithLogitsLoss (see ctor),
            // which fuses LogSoftmax + NLL internally (PyTorch nn.CrossEntropyLoss / F.cross_entropy —
            // exactly what the reference DGCNN uses). So the output layer must emit RAW LOGITS, not a
            // pre-softmaxed distribution: applying softmax here then LogSoftmax in the loss would
            // double-normalize.
            var outputLayer = new DenseLayer<T>(
                _numClasses,
                activationFunction: new IdentityActivation<T>());
            outputLayer.ResolveShapesOnly([1, classifierInput]);
            AddLayerToCollection(outputLayer);
            return;
        }

        foreach (var hidden in _classifierChannels)
        {
            var dense = new DenseLayer<T>(
                hidden,
                activationFunction: new IdentityActivation<T>());
            // The pooling layer alone names half of this width.
            dense.ResolveShapesOnly([1, classifierInput]);
            AddLayerToCollection(dense);
            AddNormalizedActivation(hidden);
            classifierInput = hidden;

            if (_useDropout && _dropoutRate > 0.0)
            {
                var dropout = new DropoutLayer<T>(_dropoutRate);
                AddLayerToCollection(dropout);
            }
        }

        // Raw-logit output (see the no-hidden-layer branch above): CrossEntropyWithLogitsLoss fuses
        // LogSoftmax + NLL, so the head must emit logits, not probabilities.
        var output = new DenseLayer<T>(
            _numClasses,
            activationFunction: new IdentityActivation<T>());
        AddLayerToCollection(output);
    }

    /// <summary>
    /// Adds the batch normalization and the leaky ReLU that follow every layer but the last in the paper. A hard ReLU can
    /// turn a deterministic small-fixture initialization into an all-zero classifier, making every point cloud produce the
    /// zero logit vector.
    /// </summary>
    private void AddNormalizedActivation(int channels)
    {
        AddLayerToCollection(PointNormalization.Create<T>(channels));
        AddLayerToCollection(new ActivationLayer<T>((IActivationFunction<T>)new LeakyReLUActivation<T>(0.2)));
    }

    /// <summary>Refuses anything but one cloud <c>[points, features]</c> or a batch of them <c>[clouds, points, features]</c>.</summary>
    private void ThrowIfNoClouds(Tensor<T> input, string name)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _inputFeatureDim)
        {
            throw new ArgumentException($"Input must have shape [N, {_inputFeatureDim}] or [clouds, N, {_inputFeatureDim}].", name);
        }
    }

    /// <summary>The methods that answer with one vector take one cloud.</summary>
    private static void ThrowIfSeveralClouds(Tensor<T> input)
    {
        if (input.Rank == 3 && input.Shape[0] != 1)
        {
            throw new ArgumentException("This method takes one point cloud. Use Predict for a batch.", nameof(input));
        }
    }

    /// <summary>
    /// Routes the tape-based training forward through <see cref="ForwardWithMemory"/> — the
    /// DGCNN architecture (multi-scale EdgeConv skip-concatenation → global max-pool → head)
    /// is NOT a plain sequential layer stack, so the base's default sequential
    /// <c>ForwardForTraining</c> ran the wrong graph (and the wrong global-pool input width).
    /// With the EdgeConv gather/aggregate and the skip-concatenation now built from
    /// tape-tracked Engine ops, this makes training use the same differentiable graph as
    /// inference, so the gradient reaches every EdgeConv/head parameter.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => ForwardWithMemory(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardWithMemory(Tensor<T> input)
    {
        ThrowIfNoClouds(input, nameof(input));

        var x = JoinEdgeFeatures(input, out int next);
        bool withAverage = PoolsAverage(next);

        // Continue through the shared layer, the pooling and the classification head
        for (int i = next; i < Layers.Count; i++)
        {
            if (Layers[i] is not AiDotNet.PointCloud.Layers.MaxPoolingLayer<T> pooling)
            {
                x = Layers[i].Forward(x);
                continue;
            }

            var maximum = pooling.Forward(x);
            x = withAverage
                ? Engine.Concat(new[] { maximum, Engine.ReduceMean(x, new[] { x.Rank - 2 }, keepDims: x.Rank == 2) }, 1)
                : maximum;

            // Capture global features after pooling
            _globalFeatures = new Vector<T>(x.Data.ToArray());
        }

        return x;
    }

    /// <summary>Runs the EdgeConv layers, which come first, and joins what each of them found.</summary>
    /// <param name="next">The index of the first layer after them.</param>
    private Tensor<T> JoinEdgeFeatures(Tensor<T> input, out int next)
    {
        var edgeFeatures = new List<Tensor<T>>();
        var x = input;
        for (next = 0; next < Layers.Count && Layers[next] is EdgeConvLayer<T> edgeConvLayer; next++)
        {
            x = edgeConvLayer.Forward(x);
            edgeFeatures.Add(x);
        }

        return ConcatenateFeatures(edgeFeatures);
    }

    /// <summary>
    /// Whether the average of the points goes to the head beside their maximum. A network saved before it had the shared
    /// layer of 1024 channels pools right after the EdgeConv layers, and its head only knows the maximum.
    /// </summary>
    private bool PoolsAverage(int next) =>
        next < Layers.Count && Layers[next] is not AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>;

    private Tensor<T> ConcatenateFeatures(List<Tensor<T>> features)
    {
        if (features.Count == 0)
        {
            throw new ArgumentException("No features to concatenate.");
        }

        // Concatenate the per-EdgeConv features along the channel axis with a tape-tracked
        // Engine.Concat. The prior scalar-loop copy into a fresh new Tensor severed the
        // autodiff tape, blocking the gradient from flowing back into the EdgeConv layers
        // (DGCNN's multi-scale skip aggregation, Wang et al. 2019).
        return features.Count == 1 ? features[0] : Engine.Concat(features, features[0].Rank - 1);
    }

    /// <inheritdoc />
    public Vector<T> ExtractGlobalFeatures(Tensor<T> pointCloud)
    {
        ThrowIfSeveralClouds(pointCloud);
        bool originalMode = IsTrainingMode;
        SetTrainingMode(false);

        try
        {
            _ = ForwardWithMemory(pointCloud);

            if (_globalFeatures == null)
            {
                throw new InvalidOperationException("Global features not extracted.");
            }

            return _globalFeatures;
        }
        finally
        {
            SetTrainingMode(originalMode);
        }
    }

    /// <inheritdoc />
    public Tensor<T> ExtractPointFeatures(Tensor<T> pointCloud)
    {
        ThrowIfNoClouds(pointCloud, nameof(pointCloud));
        return JoinEdgeFeatures(pointCloud, out _);
    }

    /// <inheritdoc />
    public Vector<T> ClassifyPointCloud(Tensor<T> pointCloud)
    {
        ThrowIfSeveralClouds(pointCloud);
        var output = Predict(pointCloud);

        // The head emits raw logits (it trains with CrossEntropyWithLogitsLoss); the contract returns class
        // probabilities summing to 1.
        var probabilities = Engine.Softmax(output.Reshape(new[] { 1, output.Length }), axis: 1);
        return new Vector<T>(probabilities.Data.ToArray());
    }

    /// <inheritdoc />
    public Tensor<T> SegmentPointCloud(Tensor<T> pointCloud)
    {
        bool originalMode = IsTrainingMode;
        SetTrainingMode(false);

        try
        {
            ThrowIfNoClouds(pointCloud, nameof(pointCloud));
            var x = JoinEdgeFeatures(pointCloud, out int next);
            bool withAverage = PoolsAverage(next);
            for (int i = next; i < Layers.Count; i++)
            {
                // Every point goes through the head as a cloud of its own: it is its own maximum and average.
                if (Layers[i] is not AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>) x = Layers[i].Forward(x);
                else if (withAverage) x = Engine.Concat(new[] { x, x }, x.Rank - 1);
            }

            return x;
        }
        finally
        {
            SetTrainingMode(originalMode);
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        return ForwardWithMemory(input);
    }

    /// <inheritdoc />
    private protected override double? DefaultBaseOptimizerLearningRate => _options.LearningRate;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "DGCNN" },
                { "NumClasses", _numClasses },
                { "InputFeatureDim", _inputFeatureDim },
                { "KnnK", _knnK },
                { "EdgeConvChannels", _edgeConvChannels },
                { "ClassifierChannels", _classifierChannels },
                { "UseDropout", _useDropout },
                { "DropoutRate", _dropoutRate },
                { "LearningRate", NumOps.ToDouble(_learningRate) },
                { "TotalParameters", ParameterCount },
                { "TotalLayers", Layers.Count },
                { "TaskType", Architecture.TaskType.ToString() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }





    private static int[] ValidatePositiveArray(int[]? values, string paramName)
    {
        if (values == null)
        {
            throw new ArgumentNullException(paramName);
        }
        if (values.Length == 0)
        {
            throw new ArgumentException("Array must not be empty.", paramName);
        }
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] <= 0)
            {
                throw new ArgumentOutOfRangeException(paramName, "Values must be positive.");
            }
        }

        return values;
    }

    private static void WriteIntArray(BinaryWriter writer, int[] values)
    {
        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            writer.Write(values[i]);
        }
    }

    private static int[] ReadIntArray(BinaryReader reader, string paramName, bool allowEmpty)
    {
        int length = reader.ReadInt32();
        if (length < 0)
        {
            throw new InvalidOperationException("Serialized array length must be non-negative.");
        }
        if (length == 0 && !allowEmpty)
        {
            throw new InvalidOperationException($"Serialized array '{paramName}' must not be empty.");
        }
        var values = new int[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = reader.ReadInt32();
        }

        if (length == 0)
        {
            return values;
        }

        return ValidatePositiveArray(values, paramName);
    }
}

/// <summary>
/// Implements an Edge Convolution layer for DGCNN.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <b>For Beginners:</b> EdgeConv is the key building block of DGCNN.
///
/// What EdgeConv does:
/// 1. Build a graph: Connect each point to its K nearest neighbors
/// 2. Compute edge features: For each edge, combine features from both endpoints
/// 3. Transform: Apply MLP to edge features
/// 4. Aggregate: Max pool edge features for each point
///
/// Edge feature computation:
/// - For point i with neighbor j: edge_ij = MLP(concat(feature_i, feature_j - feature_i))
/// - This captures both the point's feature and its relationship to neighbors
///
/// Example:
/// - Point at chair leg: High features, neighbors also high (smooth region)
/// - Point at edge: High features, neighbors vary (captures edge information)
/// - The difference (feature_j - feature_i) captures local geometry
///
/// Dynamic aspect:
/// - Early layers: Neighbors are spatially close points
/// - Later layers: Neighbors are semantically similar points
/// - Graph structure adapts as features evolve
/// </remarks>
// Rank 2 [points, channels] - the shape the base constructor declares, `[0, inputChannels]` in and
// `[0, outputChannels]` out, and the shape ForwardTraced threads end to end (its own comments track
// it: [P*k, 2C] -> [P*k, outC] -> [P, outC]).
//
// The leading axis is Other for the same reason PointConvolutionLayer gives it that role: it counts
// POINTS of an unordered set, so naming it Length or Time would claim a sequence position the data
// does not have. It survives here despite the k-NN graph because the aggregation is a max over the
// neighbour axis alone, which is exactly DGCNN's permutation invariance.
// A batch of clouds of the same size has one more axis in front. Points only find neighbors in their own cloud.
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Input,
    BatchOptional = true, Note = "The point axis counts the points of an unordered cloud, so it takes no sequence role.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Output,
    BatchOptional = true)]
[AutoParameters]
public partial class EdgeConvLayer<T> : LayerBase<T>, ILayerSerializationExtras<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written because the emitted width is configuration. The k neighbours are materialised and
    /// then removed again inside a single forward: <c>ComputeEdgeFeatures</c> expands to
    /// <c>[P*k, 2C]</c>, the shared MLP maps that to <c>[P*k, _outputChannels]</c>, and
    /// <c>AggregateEdgeFeatures</c> reshapes to <c>[P, k, _outputChannels]</c> and reduces the
    /// neighbour axis away with <c>Engine.ReduceMax(..., new[] { 1 }, keepDims: false)</c>. So <c>k</c>
    /// appears nowhere in the result and needs no relation - a contract that carried it would describe
    /// an intermediate, not the output.
    /// </para>
    /// <para>
    /// <c>Fixed(_outputChannels)</c> reads the field rather than a literal, and it is the right source
    /// rather than the MLP's width by coincidence: <c>AggregateEdgeFeatures</c> reshapes against
    /// <c>_outputChannels</c> directly, so that field is what the output is literally shaped by.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (2 or 3) || _outputChannels <= 0) return null;

        var points = new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other));
        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels));
        return inputRank == 2
            ? new[] { points, channels }
            : new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), points, channels };
    }

    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _k; // Number of nearest neighbors
    private readonly PointConvolutionLayer<T> _mlp;
    private readonly BatchNormalizationLayer<T> _bn;
    private int[,]? _knnIndices; // Store k-NN indices for backward pass
    private int[,]? _maxIndices; // Store max neighbor indices for backward pass

    public EdgeConvLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int k)
        : base([0, inputChannels], [0, outputChannels])
    {
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _k = k;

        // EdgeConv (Wang et al. 2019) is a COMPOSITE block: a shared MLP over the per-edge
        // features [x_i, x_j - x_i] -> BatchNorm -> ReLU -> max-pool over the k neighbors.
        // Register the MLP and BN as SUB-LAYERS (the ResNet BasicBlock composite pattern)
        // so the tape recurses into them to train their parameters, ParameterCount includes
        // them, and SetTrainingMode propagates to BN. BN is essential for stable training —
        // without it the multi-scale concatenated features grow and the loss diverges. The
        // MLP carries no activation of its own (Conv -> BN -> ReLU order).
        _mlp = new PointConvolutionLayer<T>(2 * inputChannels, outputChannels, new IdentityActivation<T>());
        _bn = new BatchNormalizationLayer<T>(outputChannels);
        RegisterSubLayer(_mlp);
        RegisterSubLayer(_bn);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // From here on the points of all clouds are one list. Only the graph keeps the clouds apart.
        bool isBatch = input.Rank == 3;
        int clouds = isBatch ? input.Shape[0] : 1;
        int perCloud = input.Shape[input.Rank - 2];
        int numPoints = clouds * perCloud;
        if (isBatch) input = Engine.Reshape(input, [numPoints, _inputChannels]);

        // Build k-NN graph based on current features
        _knnIndices = clouds == 1 ? BuildKNNGraph(input, _k) : BuildKNNGraphs(input, clouds, perCloud);

        // Edge features [x_i, x_j - x_i] -> shared MLP -> BatchNorm -> ReLU, then max-pool
        // over the k neighbors. All tape-tracked; the sub-layers are trained via the tape.
        var edgeFeatures = ComputeEdgeFeatures(input, _knnIndices);   // [P*k, 2C]
        var transformedEdges = _mlp.Forward(edgeFeatures);           // [P*k, outC] (linear)
        var normalized = _bn.Forward(transformedEdges);             // [P*k, outC] BN per channel
        // DGCNN uses a leaky rectifier in each EdgeConv block. Besides matching the paper, the
        // non-zero negative slope prevents an unlucky deterministic initialization from turning
        // the whole dynamic-graph feature path into a dead all-zero basin.
        var activated = Engine.LeakyReLU(normalized, NumOps.FromDouble(0.2)); // tape-tracked
        var output = AggregateEdgeFeatures(activated, numPoints);  // [P, outC] max over k

        return isBatch ? Engine.Reshape(output, [clouds, perCloud, _outputChannels]) : output;
    }

    /// <summary>The graph of every cloud, with the places of its points in the list of all points.</summary>
    private int[,] BuildKNNGraphs(Tensor<T> points, int clouds, int perCloud)
    {
        int k = Math.Min(_k, perCloud);
        var all = new int[clouds * perCloud, k];
        for (int cloud = 0; cloud < clouds; cloud++)
        {
            int first = cloud * perCloud;
            var graph = BuildKNNGraph(Engine.TensorSlice(points, [first, 0], [perCloud, _inputChannels]), k);
            for (int point = 0; point < perCloud; point++)
                for (int neighbor = 0; neighbor < k; neighbor++)
                    all[first + point, neighbor] = first + graph[point, neighbor];
        }

        return all;
    }

    private int[,] BuildKNNGraph(Tensor<T> features, int k)
    {
        int numPoints = features.Shape[0];
        // A cloud smaller than k has only numPoints candidates (the point itself included).
        k = Math.Min(k, numPoints);
        var knnIndices = new int[numPoints, k];

        // Vectorized k-NN using IEngine operations
        // Compute pairwise squared distances: [numPoints, numPoints]
        var distancesSq = Engine.PairwiseDistanceSquared(features, features);

        // The graph INCLUDES the self-loop (Wang et al. 2019, Sec. 3.1: "the graph includes self-loop"),
        // exactly as the reference knn() does: topk of -||x_i - x_j||^2 over every j, so point i is its
        // own first neighbour and contributes the PointNet-style edge feature [x_i, 0]. The diagonal is
        // pinned to its exact value 0 so rounding in the ||a||^2 + ||b||^2 - 2ab expansion can never push
        // a point behind a near-duplicate neighbour. Excluding it (the former 1e30 diagonal) replaced the
        // self term with the (k+1)-th neighbour and changed every EdgeConv output.
        var distanceValues = distancesSq.AsWritableSpan();
        var zero = NumOps.Zero;
        for (int i = 0; i < numPoints; i++)
        {
            distanceValues[(i * numPoints) + i] = zero;
        }

        // Get k smallest distances per row (largest=false)
        var (_, indices) = Engine.TopK(distancesSq, k, axis: 1, largest: false);

        // Copy to int[,] result array
        var flatIndices = indices.ToArray();
        Buffer.BlockCopy(flatIndices, 0, knnIndices, 0, numPoints * k * sizeof(int));

        return knnIndices;
    }

    private Tensor<T> ComputeEdgeFeatures(Tensor<T> input, int[,] knnIndices)
    {
        int numPoints = input.Shape[0];
        int k = knnIndices.GetLength(1);
        int total = numPoints * k;

        // Flattened gather indices [numPoints*k]: for each point, its own index repeated
        // k times (self), and its k neighbor indices. The kNN indices themselves are
        // NON-differentiable (an arg-sort in feature space — exactly as DGCNN / PyTorch
        // treat them), but GATHERING the point features by them IS differentiable, so the
        // gradient flows back to the input point features through the edge features.
        var selfIndices = new int[total];
        var neighborIndices = new int[total];
        for (int i = 0; i < numPoints; i++)
        {
            for (int kk = 0; kk < k; kk++)
            {
                selfIndices[i * k + kk] = i;
                neighborIndices[i * k + kk] = knnIndices[i, kk];
            }
        }

        var xi = Engine.TensorGather(input, new Tensor<int>(selfIndices, [total]), axis: 0);      // [P*k, C]
        var xj = Engine.TensorGather(input, new Tensor<int>(neighborIndices, [total]), axis: 0);  // [P*k, C]
        var diff = Engine.TensorSubtract(xj, xi);                                                 // [P*k, C]

        // DGCNN edge feature (Wang et al. 2019): concat([x_i, x_j - x_i]) -> [P*k, 2C].
        // Tape-tracked Engine ops throughout; the prior scalar-loop build detached the
        // tape (a fresh new Tensor from Data.Span reads), so no gradient reached the
        // input or, downstream, the MLP weights — training diverged.
        return Engine.Concat(new[] { xi, diff }, 1);                                              // [P*k, 2C]
    }

    private Tensor<T> AggregateEdgeFeatures(Tensor<T> edgeFeatures, int numPoints)
    {
        int k = edgeFeatures.Shape[0] / numPoints;

        // Symmetric max-pool over the k neighbors per point (DGCNN's permutation-
        // invariant aggregation): reshape [P*k, outC] -> [P, k, outC], max over the k
        // axis -> [P, outC]. Engine.ReduceMax is tape-tracked (its backward routes the
        // gradient to the arg-max neighbor), so the whole EdgeConv is differentiable
        // end-to-end. The prior scalar-loop max wrote a fresh new Tensor, severing the
        // tape so the MLP weights received zero gradient and the loss diverged.
        var reshaped = Engine.Reshape(edgeFeatures, [numPoints, k, _outputChannels]);
        _ = Engine.ReduceMax(reshaped, new[] { 1 }, keepDims: false, out var argMax);

        // Build the exact max value through primitive tape operations. ReduceMax's returned
        // argmax is discrete supervision (like TopK indices), so the mask is deliberately detached;
        // multiply + ReduceSum then routes the gradient to precisely the selected neighbour. The
        // package-level ReduceMax backward currently misroutes this rank-3/axis-1 case: the forward
        // changes under finite differences while its analytical gradient points at different edge
        // slots. Keeping ReduceMax only as the selector preserves exact DGCNN max aggregation while
        // making the differentiable path explicit and independently checkable.
        var maskValues = new T[numPoints * k * _outputChannels];
        var one = NumOps.One;
        for (int point = 0; point < numPoints; point++)
        {
            for (int channel = 0; channel < _outputChannels; channel++)
            {
                // ReduceMax reports a flat SOURCE-tensor index (not the local
                // coordinate on the reduced axis). Decode [point, neighbor,
                // channel] before building the mask. Treating the flat offset
                // as a neighbor index rejected nearly every winner as >= k and
                // collapsed every seeded DGCNN EdgeConv output to exact zero.
                int sourceFlatIndex = argMax[point * _outputChannels + channel];
                int selectedNeighbor = (sourceFlatIndex / _outputChannels) % k;
                if ((uint)selectedNeighbor < (uint)k)
                    maskValues[((point * k) + selectedNeighbor) * _outputChannels + channel] = one;
            }
        }

        var maxMask = new Tensor<T>(maskValues, new[] { numPoints, k, _outputChannels });
        var pooled = Engine.ReduceSum(
            Engine.TensorMultiply(reshaped, maxMask), new[] { 1 }, keepDims: false); // [P, outC]

        // Preserve the per-(point,channel) arg-max neighbor index for the legacy manual
        // ComputeGradients path (unused by the tape training path, kept for compatibility).
        _maxIndices = new int[numPoints, _outputChannels];
        if (argMax is not null && argMax.Length >= numPoints * _outputChannels)
        {
            for (int i = 0; i < numPoints; i++)
                for (int c = 0; c < _outputChannels; c++)
                {
                    int sourceFlatIndex = argMax[i * _outputChannels + c];
                    _maxIndices[i, c] = (sourceFlatIndex / _outputChannels) % k;
                }
        }

        return pooled;
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _mlp.UpdateParameters(learningRate);
        _bn.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        _mlp.ClearGradients();
        _bn.ClearGradients();
    }

    // UpdateParameters delegated straight to SetParameters. The base does that now.
    // ILayerSerializationExtras: the BatchNorm sub-layer's running mean / variance are
    // non-trainable state that GetParameters() deliberately excludes, so without round-tripping
    // them here the clone loses its BN statistics and eval-mode inference diverges from the trained
    // original (Clone_AfterTraining_ShouldPreserveLearnedWeights). Delegate to the BN sub-layer,
    // mirroring the ResNet BasicBlock composite.
    int ILayerSerializationExtras<T>.ExtraParameterCount =>
        _bn is ILayerSerializationExtras<T> ex ? ex.ExtraParameterCount : 0;

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters() =>
        _bn is ILayerSerializationExtras<T> ex ? ex.GetExtraParameters() : new Vector<T>(0);

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        if (_bn is ILayerSerializationExtras<T> ex)
        {
            ex.SetExtraParameters(extraParameters);
        }
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _knnIndices = null;
        _maxIndices = null;
        _mlp.ResetState();
        _bn.ResetState();
    }

    // ParameterCount is derived by the base from the registered sub-layers (_mlp + _bn).

    /// <inheritdoc />
    public override bool SupportsTraining => true;
}
