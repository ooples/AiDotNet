using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the MeshCNN architecture for processing 3D triangle meshes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// MeshCNN is a deep learning architecture that operates directly on 3D mesh data
/// by treating edges as the fundamental unit of computation. This enables learning
/// from the mesh structure itself rather than converting to voxels or point clouds.
/// </para>
/// <para><b>For Beginners:</b> MeshCNN processes 3D shapes represented as triangle meshes.
/// 
/// Key concepts:
/// - Mesh: A 3D surface made of connected triangles (vertices + faces)
/// - Edge: A line segment connecting two vertices, shared by up to 2 faces
/// - Edge features: Properties like dihedral angle, edge ratios, face angles
/// 
/// How it works:
/// 1. Extract edge features from the mesh (5 features per edge by default)
/// 2. Apply edge convolutions to learn patterns in edge neighborhoods
/// 3. Pool edges by removing less important ones (simplifies the mesh)
/// 4. Repeat conv + pool to build hierarchical features
/// 5. Aggregate edge features for classification/segmentation
/// 
/// Applications:
/// - 3D shape classification (e.g., recognize chair vs table)
/// - Mesh segmentation (label each part of a 3D model)
/// - Shape retrieval (find similar 3D models)
/// </para>
/// <para>
/// Reference: "MeshCNN: A Network with an Edge" by Hanocka et al., SIGGRAPH 2019
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new MeshCNNOptions { InputFeatures = 5};
/// var edgeFeatures = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 500, 5 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MeshCNN&lt;float&gt;(options))
///     .Build(trainX, trainY);
/// var output = result.Predict(edgeFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MeshCNN: A Network with an Edge", "https://arxiv.org/abs/1809.05910", Year = 2019, Authors = "Rana Hanocka, Amir Hertz, Noa Fish, Raja Giryes, Shachar Fleishman, Daniel Cohen-Or")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.0002,
                Source = "Hanocka et al. 2019, Sec. 5: Adam optimization at a learning rate of 0.0002 "
                        + "with group normalization.")]
public partial class MeshCNN<T> : GraphModelLayoutBase<T>
{
    /// <summary>
    /// The loss function used to compute training loss.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The optimizer used to update network parameters.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The configuration options for this MeshCNN instance.
    /// </summary>
    private readonly MeshCNNOptions _options;

    /// <summary>
    /// Cached edge adjacency for the current mesh being processed.
    /// </summary>
    private int[,]? _currentEdgeAdjacency;

    /// <summary>
    /// Gets the number of output classes for classification.
    /// </summary>
    public int NumClasses => _options.NumClasses;

    /// <summary>
    /// Gets the number of input features per edge.
    /// </summary>
    public int InputFeatures => _options.InputFeatures;

    /// <summary>
    /// Gets the channel configuration for edge convolution layers.
    /// </summary>
    public int[] ConvChannels => _options.ConvChannels;

    /// <summary>
    /// Gets the pooling targets for mesh simplification.
    /// </summary>
    public int[] PoolTargets => _options.PoolTargets;

    /// <summary>
    /// Initializes a new instance of the <see cref="MeshCNN{T}"/> class with default options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Creates a MeshCNN with default configuration suitable for ModelNet40 classification.
    /// </para>
    /// </remarks>
    public MeshCNN()
        : this(new MeshCNNOptions(), null, null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MeshCNN{T}"/> class with specified options.
    /// </summary>
    /// <param name="options">Configuration options for the MeshCNN.</param>
    /// <param name="optimizer">The optimizer for training. Defaults to Adam if null.</param>
    /// <param name="lossFunction">The loss function. Defaults based on task type if null.</param>
    /// <exception cref="ArgumentNullException">Thrown when options is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a MeshCNN with custom configuration.</para>
    /// </remarks>
    public MeshCNN(
        MeshCNNOptions options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            CreateArchitecture(options),
            lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            maxGradNorm: 0.0)
    {
        if (options == null)
            throw new ArgumentNullException(nameof(options));

        ValidateOptions(options);

        _options = options;
        Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification);
        // mesh_classifier.py: Adam at the configured rate, and no gradient clipping.
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    EnableGradientClipping = false,
                }));

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MeshCNN{T}"/> class with simple parameters.
    /// </summary>
    /// <param name="numClasses">Number of output classes for classification.</param>
    /// <param name="lossFunction">The loss function. Defaults based on task type if null.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a MeshCNN with default architecture settings.</para>
    /// </remarks>
    public MeshCNN(
        int numClasses,
        ILossFunction<T>? lossFunction = null)
        : this(
            new MeshCNNOptions
            {
                NumClasses = numClasses
            },
            null,
            lossFunction)
    {
    }

    /// <summary>
    /// Creates the neural network architecture for MeshCNN.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <returns>The architecture specification.</returns>
    private static NeuralNetworkArchitecture<T> CreateArchitecture(MeshCNNOptions options)
    {
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputHeight: 1,
            inputWidth: 1,
            inputDepth: options.InputFeatures,
            outputSize: options.NumClasses);
    }

    /// <summary>
    /// Validates configuration options.
    /// </summary>
    /// <param name="options">Options to validate.</param>
    /// <exception cref="ArgumentException">Thrown when options are invalid.</exception>
    private static void ValidateOptions(MeshCNNOptions options)
    {
        if (options.NumClasses <= 0)
            throw new ArgumentException("NumClasses must be positive.", nameof(options));
        if (options.InputFeatures <= 0)
            throw new ArgumentException("InputFeatures must be positive.", nameof(options));
        if (options.ConvChannels == null || options.ConvChannels.Length == 0)
            throw new ArgumentException("ConvChannels must not be empty.", nameof(options));
        if (options.PoolTargets == null)
            throw new ArgumentException("PoolTargets must not be null.", nameof(options));
        if (options.PoolTargets.Length > options.ConvChannels.Length)
            throw new ArgumentException("PoolTargets must have at most ConvChannels.Length elements.", nameof(options));
        if (options.NumNeighbors <= 0 || options.NumNeighbors % 2 != 0)
            throw new ArgumentException(
                "NumNeighbors must be a positive even number (MeshCNN pairs the two faces' neighbors; 4 for a triangle mesh).",
                nameof(options));
        if (options.PoolTargets.Length > 0 && options.NumNeighbors != 4)
            throw new ArgumentException(
                "MeshCNN edge-collapse pooling needs the 4-edge one-ring of a triangle mesh: NumNeighbors must be 4 when PoolTargets is set.",
                nameof(options));
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            throw new ArgumentException("DropoutRate must be in [0, 1).", nameof(options));
    }

    /// <summary>
    /// Initializes the layers of the MeshCNN network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// If the architecture provides custom layers, those are used. Otherwise,
    /// default layers are created using <see cref="LayerHelper{T}.CreateDefaultMeshCNNLayers"/>.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultMeshCNNLayers(
                Architecture,
                _options.InputFeatures,
                _options.ConvChannels,
                _options.PoolTargets,
                _options.FullyConnectedSizes,
                _options.NumNeighbors,
                _options.UseBatchNorm,
                _options.DropoutRate,
                _options.UseGlobalAveragePooling));
        }

        // Version 1 are MeshCNN's order-invariant edge features and its edge collapse. The name and the bytes are those of
        // the entry that files saved since then carry; files without it are refused before any weight is replaced.
        DeclaredState.DeclareLayoutVersion(FeatureEntry, MeshEdgeConvLayer<T>.FeatureBasisVersion, _ => { });
        DeclaredState.RefuseLayoutsBelow(FeatureEntry, MeshEdgeConvLayer<T>.FeatureBasisVersion, _ =>
            "This MeshCNN file was saved by AiDotNet 0.237.1 or earlier. Those versions convolved the raw features of the "
            + "neighboring edges and pooled by a learned edge score; this version computes the features and the edge collapse of "
            + "the MeshCNN paper, for which the old weights are not valid. The file cannot be converted: train the model again "
            + "with this version and save it.");
    }

    private const string FeatureEntry = "MeshCNN._edgeConvFeatureBasis";

    /// <summary>
    /// Sets the edge adjacency for the current mesh being processed.
    /// </summary>
    /// <param name="edgeAdjacency">
    /// A 2D array of shape [numEdges, NumNeighbors] containing neighbor edge indices.
    /// </param>
    /// <exception cref="ArgumentNullException">Thrown when edgeAdjacency is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Before processing a mesh, you must tell the network
    /// how edges are connected. This method sets that connectivity information.</para>
    /// <para>
    /// Call this method before each Forward pass with a new mesh.
    /// </para>
    /// </remarks>
    public void SetEdgeAdjacency(int[,] edgeAdjacency)
    {
        if (edgeAdjacency == null)
            throw new ArgumentNullException(nameof(edgeAdjacency));

        _currentEdgeAdjacency = edgeAdjacency;
        PropagateAdjacencyToLayers();
    }

    /// <summary>
    /// Propagates edge adjacency to all MeshEdgeConv and MeshPool layers.
    /// </summary>
    private void PropagateAdjacencyToLayers()
    {
        if (_currentEdgeAdjacency == null) return;

        var currentAdjacency = _currentEdgeAdjacency;

        foreach (var layer in Layers)
        {
            if (layer is MeshEdgeConvLayer<T> convLayer)
            {
                convLayer.SetEdgeAdjacency(currentAdjacency);
            }
            else if (layer is MeshPoolLayer<T> poolLayer)
            {
                poolLayer.SetEdgeAdjacency(currentAdjacency);
            }
        }
    }

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    /// <param name="input">
    /// Edge features tensor with shape [numEdges, InputFeatures].
    /// </param>
    /// <returns>Classification logits with shape [NumClasses].</returns>
    /// <exception cref="InvalidOperationException">Thrown when edge adjacency is not set.</exception>
    /// <remarks>
    /// <para>
    /// Call <see cref="SetEdgeAdjacency"/> before calling this method.
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {

        return WalkLayersWithMeshReshape(input, activations: null);
    }

    /// <summary>
    /// Walks <see cref="NeuralNetworkBase{T}.Layers"/> applying the MeshCNN-specific
    /// rank promotion required by <see cref="GlobalPoolingLayer{T}"/>. MeshCNN data is
    /// shaped <c>[numEdges, channels]</c> (rank-2), but <see cref="GlobalPoolingLayer{T}"/>
    /// requires rank-3+. Rather than touching the pooling layer's contract — which
    /// would impact every other consumer — we reshape locally to
    /// <c>[1, numEdges, channels]</c> right before the pooling layer runs.
    /// </summary>
    /// <param name="input">Edge-feature tensor.</param>
    /// <param name="activations">Optional dictionary that receives a clone of every
    /// layer's output (keyed <c>Layer_{i}_{TypeName}</c>) — used by
    /// <see cref="GetNamedLayerActivations"/> so its walk goes through the same
    /// reshape path. Pass <c>null</c> to skip recording.</param>
    private Tensor<T> WalkLayersWithMeshReshape(Tensor<T> input, Dictionary<string, Tensor<T>>? activations)
    {
        if (_currentEdgeAdjacency == null)
        {
            throw new InvalidOperationException(
                "Edge adjacency must be set via SetEdgeAdjacency before calling Forward.");
        }

        // Guard the empty-mesh case up front: MeshCNN data is [numEdges, channels], and an
        // edge count of 0 produces a degenerate [1, 0, channels] tensor at the GlobalPooling
        // reshape that fails downstream with an opaque pooling error. Fail fast with a clear
        // message instead.
        if (input.Rank >= 1 && input.Shape[0] == 0)
            throw new ArgumentException("Cannot pool over empty edge dimension (0 edges).", nameof(input));

        PropagateAdjacencyToLayers();

        Tensor<T> output = input;
        var currentAdjacency = _currentEdgeAdjacency;

        for (int i = 0; i < Layers.Count; i++)
        {
            var layer = Layers[i];

            // GlobalPoolingLayer expects 3D+ input. MeshCNN data is [edges, channels] (2D).
            // Reshape to [1, edges, channels] so GlobalPoolingLayer processes it normally
            // and caches the input for backward pass gradient computation.
            if (layer is GlobalPoolingLayer<T> && output.Rank == 2)
            {
                // Issue #1678: Engine.Reshape (tape-safe). A raw tensor.Reshape here severs the autodiff
                // tape between the prior layer and GlobalPooling, so the upstream layers receive no gradient.
                output = Engine.Reshape(output, [1, output.Shape[0], output.Shape[1]]);
            }

            output = layer.Forward(output);

            if (activations is not null)
                activations[$"Layer_{i}_{layer.GetType().Name}"] = output.Clone();

            if (layer is MeshPoolLayer<T> poolLayer && poolLayer.UpdatedAdjacency != null)
            {
                currentAdjacency = poolLayer.UpdatedAdjacency;
                UpdateSubsequentLayerAdjacency(layer, currentAdjacency);
            }
        }

        return output;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Override to route through <see cref="WalkLayersWithMeshReshape"/> so the tape
    /// path sees the same rank-2 → rank-3 promotion before <see cref="GlobalPoolingLayer{T}"/>
    /// that the eager <see cref="Forward"/> applies. The base implementation walks
    /// <c>Layers</c> directly and would fail with "GlobalPoolingLayer requires rank-3+".
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        return WalkLayersWithMeshReshape(input, activations: null);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();
        WalkLayersWithMeshReshape(input, activations);
        return activations;
    }

    /// <summary>
    /// Updates adjacency for layers following a pooling operation.
    /// </summary>
    /// <param name="poolLayer">The pooling layer that was just executed.</param>
    /// <param name="newAdjacency">The updated adjacency after pooling.</param>
    private void UpdateSubsequentLayerAdjacency(ILayer<T> poolLayer, int[,] newAdjacency)
    {
        bool foundPool = false;
        foreach (var layer in Layers)
        {
            if (layer == poolLayer)
            {
                foundPool = true;
                continue;
            }

            if (foundPool)
            {
                if (layer is MeshEdgeConvLayer<T> convLayer)
                {
                    convLayer.SetEdgeAdjacency(newAdjacency);
                }
                else if (layer is MeshPoolLayer<T> nextPoolLayer)
                {
                    nextPoolLayer.SetEdgeAdjacency(newAdjacency);
                    break;
                }
            }
        }
    }

    /// <summary>
    /// Generates predictions for the given input.
    /// </summary>
    /// <param name="input">Edge features tensor.</param>
    /// <returns>Classification logits.</returns>
    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        bool wasTraining = IsTrainingMode;

        // Disable training mode on all layers (disables dropout)
        foreach (var layer in Layers)
            layer.SetTrainingMode(false);
        IsTrainingMode = false;

        try
        {
            return Forward(input);
        }
        finally
        {
            // Restore prior training state even if Forward throws
            foreach (var layer in Layers)
                layer.SetTrainingMode(wasTraining);
            IsTrainingMode = wasTraining;
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Gets metadata about this model.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumClasses", _options.NumClasses },
                { "InputFeatures", _options.InputFeatures },
                { "ConvChannels", _options.ConvChannels },
                { "PoolTargets", _options.PoolTargets },
                { "NumNeighbors", _options.NumNeighbors },
                { "UseBatchNorm", _options.UseBatchNorm },
                { "DropoutRate", _options.DropoutRate },
                { "LayerCount", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
