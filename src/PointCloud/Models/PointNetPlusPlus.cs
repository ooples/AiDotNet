using AiDotNet.Helpers;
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

namespace AiDotNet.PointCloud.Models;

/// <summary>
/// Implements the PointNet++ architecture for hierarchical point cloud processing.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> PointNet++ extends PointNet by adding hierarchical feature learning at multiple scales.
/// </para>
/// <para>
/// Key improvements over PointNet:
/// - Hierarchical structure: Processes point clouds at multiple resolutions
/// - Local context: Captures fine-grained local patterns
/// - Multi-scale grouping: Learns features at different scales simultaneously
/// - Better generalization: More robust to non-uniform point density
/// </para>
/// <para>
/// Architecture components:
/// 1. Set Abstraction Layers: Hierarchically group points and extract features
///    - Sampling: Select subset of points as centroids
///    - Grouping: Find neighboring points around each centroid
///    - PointNet layer: Extract features from each local region
/// 2. Feature Propagation Layers: Upsample features for segmentation tasks
///    - Interpolation: Propagate features from coarse to fine levels
///    - Skip connections: Combine with features from encoder
/// </para>
/// <para>
/// Why hierarchical learning matters:
/// - Different patterns exist at different scales (like edges vs. shapes in images)
/// - Local context provides detailed geometry information
/// - Global context provides overall shape understanding
/// - Combining both gives comprehensive understanding
/// </para>
/// <para>
/// Applications:
/// - Fine-grained classification
/// - Part segmentation (identifying specific parts of objects)
/// - Semantic segmentation (labeling each point)
/// - Better performance on complex, detailed shapes
/// </para>
/// <para>
/// Example use case - autonomous driving:
/// - Coarse level: Identify general object shapes (car, pedestrian)
/// - Medium level: Recognize object parts (wheels, windows)
/// - Fine level: Detect details (door handles, mirrors)
/// </para>
/// <para>
/// Reference: "PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"
/// by Qi et al., NeurIPS 2017
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PointNet++ model for hierarchical point cloud classification
/// var options = new AiDotNet.Models.Options.PointNetPlusPlusOptions
/// {
///     NumClasses = 40,
///     UseMultiScaleGrouping = true
/// };
/// var pointNetPP = new PointNetPlusPlus&lt;float&gt;(options);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Vector<>))]
[ResearchPaper("PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space", "https://doi.org/10.48550/arXiv.1706.02413", Year = 2017, Authors = "Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Classes,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class PointNetPlusPlus<T> : NeuralNetworkBase<T>, IPointCloudModel<T>, IPointCloudClassification<T>, IPointCloudSegmentation<T>
{
    private readonly PointNetPlusPlusOptions _options;

    private int _numClasses;
    private int _inputFeatureDim;
    private int[] _samplingRates; // Number of points at each hierarchy level
    private double[] _searchRadii; // Search radius for neighborhood at each level
    private int[] _neighborSamples;
    private int[][] _mlpDimensions; // MLP dimensions for each set abstraction layer
    private bool _useMultiScaleGrouping;
    private double[][]? _multiScaleRadii;
    private int[][][]? _multiScaleMlpDimensions;
    private int[][]? _multiScaleNeighborSamples;
    private int[] _classifierChannels;
    private bool _useDropout;
    private double _dropoutRate;
    private T _learningRate;

    [Scratch]
    private Vector<T>? _globalFeatures;

    /// <summary>
    /// Initializes a new instance of the PointNetPlusPlus class with default options.
    /// </summary>
    public PointNetPlusPlus()
        : this(new PointNetPlusPlusOptions(), null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the PointNetPlusPlus class with configurable options.
    /// </summary>
    /// <param name="options">Configuration options for the PointNet++ model.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <param name="optimizer">Optional user-supplied optimizer. Defaults to the paper's Adam configuration.</param>
#pragma warning disable RS0026 // This overload existed already; its first argument keeps every call unambiguous.
    public PointNetPlusPlus(
        PointNetPlusPlusOptions options,
        ILossFunction<T>? lossFunction = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
#pragma warning restore RS0026
        : base(CreateArchitecture((options ?? throw new ArgumentNullException(nameof(options))).NumClasses, options.InputFeatureDim), lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification), maxGradNorm: 0.0)
    {
        if (options.NumClasses <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.NumClasses), "Number of classes must be positive.");
        }
        if (options.InputFeatureDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.InputFeatureDim), "InputFeatureDim must be positive.");
        }
        if (options.DropoutRate < 0.0 || options.DropoutRate >= 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), "DropoutRate must be in [0, 1).");
        }

        _options = options;
        Options = _options;

        _numClasses = options.NumClasses;
        _inputFeatureDim = options.InputFeatureDim;
        _samplingRates = ValidatePositiveArray(options.SamplingRates, nameof(options.SamplingRates));
        _searchRadii = ValidatePositiveArray(options.SearchRadii, nameof(options.SearchRadii));
        _neighborSamples = ValidatePositiveArray(options.NeighborSamples, nameof(options.NeighborSamples));
        _mlpDimensions = ValidateMlpDimensions(options.MlpDimensions, nameof(options.MlpDimensions));
        _useMultiScaleGrouping = options.UseMultiScaleGrouping;
        _classifierChannels = options.ClassifierChannels == null || options.ClassifierChannels.Length == 0
            ? []
            : ValidatePositiveArray(options.ClassifierChannels, nameof(options.ClassifierChannels));
        _useDropout = options.UseDropout;
        _dropoutRate = options.DropoutRate;
        _learningRate = NumOps.FromDouble(options.LearningRate);

        // Qi et al. train PointNet++ with Adam at an initial learning rate of 1e-3. Route that
        // option (or the caller's fully custom optimizer) into the optimizer actually used by
        // TrainWithTape; previously LearningRate was metadata-only and the user setting was ignored.
        SetBaseTrainOptimizer(optimizer ?? new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = options.LearningRate,
                UseAMSGrad = false,
                // The official training script doesn't clip gradients; the network's own clipping is off as well.
                EnableGradientClipping = false
            }));

        _multiScaleRadii = options.MultiScaleRadii;
        _multiScaleMlpDimensions = options.MultiScaleMlpDimensions;
        _multiScaleNeighborSamples = options.MultiScaleNeighborSamples;

        if (_samplingRates.Length == 0)
        {
            throw new ArgumentException("At least one sampling rate is required.", nameof(options.SamplingRates));
        }
        if (_samplingRates.Length != _searchRadii.Length || _samplingRates.Length != _mlpDimensions.Length)
        {
            throw new ArgumentException("SamplingRates, SearchRadii, and MlpDimensions must have the same length.");
        }
        if (_neighborSamples.Length != _samplingRates.Length)
        {
            throw new ArgumentException("NeighborSamples must have the same length as SamplingRates.", nameof(options.NeighborSamples));
        }

        if (_useMultiScaleGrouping)
        {
            _multiScaleRadii = BuildMultiScaleRadii(_searchRadii, _multiScaleRadii);
            _multiScaleMlpDimensions = BuildMultiScaleMlpDimensions(_mlpDimensions, _multiScaleRadii, _multiScaleMlpDimensions);
            _multiScaleNeighborSamples = BuildMultiScaleNeighborSamples(_neighborSamples, _multiScaleRadii, _multiScaleNeighborSamples);
        }
        else
        {
            _multiScaleRadii = null;
            _multiScaleMlpDimensions = null;
            _multiScaleNeighborSamples = null;
        }

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of the PointNetPlusPlus class.
    /// </summary>
    /// <param name="numClasses">Number of output classes.</param>
    /// <param name="samplingRates">Number of points to sample at each hierarchy level.</param>
    /// <param name="searchRadii">Search radius for finding neighbors at each level.</param>
    /// <param name="mlpDimensions">MLP layer dimensions for each set abstraction level.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <remarks>
    /// <b>For Beginners:</b> Creates a PointNet++ model with hierarchical feature learning.
    ///
    /// Parameters explained:
    /// - numClasses: How many categories to classify into
    /// - samplingRates: How many points to keep at each level
    ///   Example: [512, 128, 32] means:
    ///   - Level 1: Sample 512 points from input
    ///   - Level 2: Sample 128 points from the 512
    ///   - Level 3: Sample 32 points from the 128
    /// - searchRadii: How far to look for neighbors at each level
    ///   Example: [0.1, 0.2, 0.4] means:
    ///   - Level 1: Look 0.1 units around each point
    ///   - Level 2: Look 0.2 units (larger neighborhood)
    ///   - Level 3: Look 0.4 units (even larger)
    /// - mlpDimensions: Feature dimensions for processing at each level
    ///   Example: [[64,64,128], [128,128,256], [256,512,1024]]
    /// - useMultiScaleGrouping: Process each level at multiple scales (more robust but slower)
    ///
    /// Example configuration for ModelNet40:
    /// - samplingRates: [512, 128, null] (null means use all remaining points)
    /// - searchRadii: [0.2, 0.4, null]
    /// - mlpDimensions: [[64,64,128], [128,128,256], [256,512,1024]]
    /// </remarks>
    public PointNetPlusPlus(
        int numClasses,
        int[] samplingRates,
        double[] searchRadii,
        int[][] mlpDimensions,
        ILossFunction<T>? lossFunction = null)
        : this(new PointNetPlusPlusOptions
        {
            NumClasses = numClasses,
            SamplingRates = samplingRates,
            SearchRadii = searchRadii,
            MlpDimensions = mlpDimensions,
            // The options default holds exactly three levels, so a hierarchy of any other depth used to
            // fail validation ("NeighborSamples must have the same length as SamplingRates"). Custom
            // neighbor counts go through the options constructor (PointNetPlusPlusOptions.NeighborSamples).
            NeighborSamples = DefaultNeighborSamples(samplingRates)
        },
            lossFunction)
    {
    }

    /// <summary>
    /// <c>32 * 2^level</c> neighbors per level (32, 64, 128, ...), the progression of the reference
    /// configuration and of <see cref="PointNetPlusPlusOptions.NeighborSamples"/>'s default.
    /// </summary>
    private static int[] DefaultNeighborSamples(int[]? samplingRates)
    {
        int levels = samplingRates?.Length ?? 0;
        var samples = new int[levels];
        for (int i = 0; i < levels; i++)
        {
            samples[i] = 32 << Math.Min(i, 20);
        }

        return samples;
    }

    private static NeuralNetworkArchitecture<T> CreateArchitecture(int numClasses, int inputFeatureDim = 3)
    {
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputHeight: 1,
            inputWidth: 1,
            inputDepth: inputFeatureDim,
            outputSize: numClasses);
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

        int inputChannels = _inputFeatureDim;

        for (int i = 0; i < _samplingRates.Length; i++)
        {
            SetAbstractionLayer<T> saLayer;
            if (_useMultiScaleGrouping)
            {
                if (_multiScaleRadii == null || _multiScaleMlpDimensions == null || _multiScaleNeighborSamples == null)
                {
                    throw new InvalidOperationException("Multi-scale grouping configuration is missing.");
                }

                saLayer = new SetAbstractionLayer<T>(
                    numPoints: _samplingRates[i],
                    radii: _multiScaleRadii[i],
                    inputChannels: inputChannels,
                    mlpDimensions: _multiScaleMlpDimensions[i],
                    neighborSamples: _multiScaleNeighborSamples[i]);
            }
            else
            {
                saLayer = new SetAbstractionLayer<T>(
                    numPoints: _samplingRates[i],
                    searchRadius: _searchRadii[i],
                    inputChannels: inputChannels,
                    mlpDimensions: _mlpDimensions[i],
                    neighborSamples: _neighborSamples[i]);
            }

            AddLayerToCollection(saLayer);
            // The next level takes [centroid xyz | features] and groups on the xyz.
            inputChannels = saLayer.OutputChannels;
        }

        // The global feature pools the last level's FEATURES; the pooling layer drops its centroid coordinates
        // first, so the classifier stays invariant to translating the cloud. Keeping the drop inside a layer makes
        // the classifier one plain layer chain, which the base training forward (and gradient checkpointing) walks.
        inputChannels -= SetAbstractionLayer<T>.CoordinateChannels;
        AddLayerToCollection(new AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>(
            inputChannels, SetAbstractionLayer<T>.CoordinateChannels));

        int classifierInput = inputChannels;
        if (_classifierChannels.Length == 0)
        {
            var outputLayer = new DenseLayer<T>(
                _numClasses,
                activationFunction: new SoftmaxActivation<T>());
            AddLayerToCollection(outputLayer);
            return;
        }

        foreach (var hidden in _classifierChannels)
        {
            var dense = new DenseLayer<T>(
                hidden,
                activationFunction: new IdentityActivation<T>());
            AddLayerToCollection(dense);
            AddLayerToCollection(PointNormalization.Create<T>(hidden));
            AddLayerToCollection(new ActivationLayer<T>((IActivationFunction<T>)new ReLUActivation<T>()));
            classifierInput = hidden;

            if (_useDropout && _dropoutRate > 0.0)
            {
                var dropout = new DropoutLayer<T>(_dropoutRate);
                AddLayerToCollection(dropout);
            }
        }

        var output = new DenseLayer<T>(
            _numClasses,
            activationFunction: new SoftmaxActivation<T>());
        AddLayerToCollection(output);
    }

    /// <summary>
    /// The set-abstraction levels, read from the layers themselves: a network that was opened from a file has other layers
    /// than the ones its constructor made.
    /// </summary>
    private List<SetAbstractionLayer<T>> SetAbstractionLevels() => Layers.OfType<SetAbstractionLayer<T>>().ToList();

    /// <summary>Refuses anything but one cloud <c>[points, features]</c> or a batch of them <c>[clouds, points, features]</c>.</summary>
    private void ThrowIfNoClouds(Tensor<T> input, string name)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _inputFeatureDim)
        {
            throw new ArgumentException($"Input must have shape [N, {_inputFeatureDim}] or [clouds, N, {_inputFeatureDim}].", name);
        }
    }

    /// <summary>The methods that answer about one cloud take one cloud.</summary>
    private static void ThrowIfSeveralClouds(Tensor<T> input)
    {
        if (input.Rank == 3 && input.Shape[0] != 1)
        {
            throw new ArgumentException("This method takes one point cloud. Use Predict for a batch.", nameof(input));
        }
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardWithMemory(Tensor<T> input)
    {
        ThrowIfNoClouds(input, nameof(input));

        Tensor<T> x = input;

        // Forward through all layers
        for (int i = 0; i < Layers.Count; i++)
        {
            if (DropsCoordinatesBefore(i))
            {
                x = DropCoordinates(x);
            }

            x = Layers[i].Forward(x);

            // Capture global features after max pooling
            if (Layers[i] is AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>)
            {
                _globalFeatures = new Vector<T>(x.Data.ToArray());
            }
        }

        return x;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The built-in graph drops the last level's centroid xyz inside its pooling layer, so it is a plain layer chain
    /// and trains through the base forward, gradient checkpointing included. Only a custom layer stack that follows a
    /// set-abstraction level with a layer that does not drop the coordinates itself needs the manual drop of
    /// <see cref="ForwardWithMemory"/>.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        for (int i = 0; i < Layers.Count; i++)
        {
            if (DropsCoordinatesBefore(i)) return ForwardWithMemory(input);
        }

        return base.ForwardForTraining(input);
    }

    /// <summary>
    /// Rejects a restored layer list from before set-abstraction levels carried their centroid xyz.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Set-abstraction levels now pass their centroid xyz in front of their features, so a level reads
    /// <c>3 + C</c> channels from the level before it. A multi-level checkpoint saved before that change declares each
    /// later level with the old <c>C</c>-channel input; its weights were trained on the old geometry (later levels
    /// grouped on learned activations rather than coordinates), so no mapping onto the new graph exists.
    /// </para>
    /// <para>
    /// This hook runs once deserialization (or a clone) has restored the layers, so loading such a checkpoint throws
    /// <see cref="InvalidDataException"/> naming the mismatched levels, instead of failing later inside a forward
    /// pass. The instance that attempted the load holds the rejected layers and should be discarded. To recover,
    /// retrain on this version and save again. Single-level checkpoints and checkpoints from this version load
    /// unchanged.
    /// </para>
    /// </remarks>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (LegacySetAbstractionLayout() is { } problem) throw new InvalidDataException(problem);
    }

    /// <summary>
    /// Describes the first pair of consecutive set-abstraction levels whose channel counts disagree - the signature of
    /// a checkpoint written before levels carried their centroid xyz - or returns null when the chain is consistent.
    /// </summary>
    private string? LegacySetAbstractionLayout()
    {
        for (int i = 1; i < Layers.Count; i++)
        {
            if (Layers[i - 1] is not SetAbstractionLayer<T> previous || Layers[i] is not SetAbstractionLayer<T> next)
                continue;

            int produced = previous.GetOutputShape()[^1];
            int expected = next.GetInputShape()[^1];
            if (produced == expected) continue;

            return $"This PointNet++ checkpoint predates set-abstraction levels carrying their centroid coordinates: "
                + $"layer {i} expects {expected} input channels but layer {i - 1} produces {produced} "
                + $"({SetAbstractionLayer<T>.CoordinateChannels} xyz + features). Its weights were trained on the old "
                + "geometry and cannot be migrated; retrain the model on this version and save it again.";
        }

        return null;
    }

    /// <summary>
    /// True when layer <paramref name="index"/> follows a set-abstraction level but neither is one nor drops the
    /// level's centroid xyz itself, so the forward has to drop them first.
    /// </summary>
    private bool DropsCoordinatesBefore(int index)
        => index > 0
           && Layers[index - 1] is SetAbstractionLayer<T>
           && Layers[index] is not SetAbstractionLayer<T>
           && Layers[index] is not AiDotNet.PointCloud.Layers.MaxPoolingLayer<T> { LeadingChannelsDropped: > 0 };

    /// <summary>
    /// Removes the leading xyz channels of a set-abstraction output <c>[M, 3 + C]</c> or <c>[clouds, M, 3 + C]</c>, leaving the features.
    /// </summary>
    private Tensor<T> DropCoordinates(Tensor<T> levelOutput)
    {
        int coordinates = SetAbstractionLayer<T>.CoordinateChannels;
        return levelOutput.Rank == 3
            ? Engine.TensorSlice(levelOutput, [0, 0, coordinates],
                [levelOutput.Shape[0], levelOutput.Shape[1], levelOutput.Shape[2] - coordinates])
            : Engine.TensorSlice(levelOutput, [0, coordinates],
                [levelOutput.Shape[0], levelOutput.Shape[1] - coordinates]);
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

        // Extract hierarchical features from intermediate layers
        Tensor<T> x = pointCloud;

        var levels = SetAbstractionLevels();
        foreach (var layer in levels)
        {
            x = layer.Forward(x);
        }

        // The deepest level's features, without the centroid coordinates that travel with them.
        return levels.Count > 0 ? DropCoordinates(x) : x;
    }

    /// <inheritdoc />
    public Vector<T> ClassifyPointCloud(Tensor<T> pointCloud)
    {
        ThrowIfSeveralClouds(pointCloud);
        var output = Predict(pointCloud);
        return new Vector<T>(output.Data.ToArray());
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The deepest level's features are carried back to every input point by PointNet++'s feature
    /// propagation (Qi et al. 2017, Sec. 3.4, Eq. 2): at each level, every point of the finer level takes
    /// the inverse-squared-distance weighted average of its three nearest coarser-level points
    /// (<c>w_i = 1 / d(x, x_i)^2</c>, k = 3, p = 2), level by level down to the input cloud. All distances
    /// are between real xyz coordinates, which every set-abstraction level now carries.
    /// </para>
    /// <para>
    /// The per-point classifier is the classification head applied to each point's propagated
    /// feature (the shared-head convention DGCNN's segmentation also uses); the reference segmentation
    /// network's skip-link unit PointNets would need their own segmentation objective to train.
    /// </para>
    /// </remarks>
    public Tensor<T> SegmentPointCloud(Tensor<T> pointCloud)
    {
        if (pointCloud.Shape.Length != 2 || pointCloud.Shape[1] != _inputFeatureDim)
        {
            throw new ArgumentException($"Input must have shape [N, {_inputFeatureDim}].", nameof(pointCloud));
        }
        var setAbstractionLevels = SetAbstractionLevels();
        if (setAbstractionLevels.Count == 0)
        {
            throw new InvalidOperationException("Segmentation needs the built-in set-abstraction hierarchy.");
        }
        if (pointCloud.Shape[0] == 0)
        {
            // A fresh and a reused instance must answer alike: there is no point to label and no centroid to
            // interpolate from, and the set-abstraction levels would otherwise expose an earlier call's coordinates.
            throw new ArgumentException("Segmentation needs at least one point.", nameof(pointCloud));
        }

        bool originalMode = IsTrainingMode;
        SetTrainingMode(false);

        try
        {
            // Level l's xyz (as a tensor for the weights, as doubles for the neighbour search).
            int levels = setAbstractionLevels.Count;
            var levelXyz = new Tensor<T>[levels + 1];
            var levelCoordinates = new double[levels + 1][];
            levelXyz[0] = Engine.TensorSlice(pointCloud, [0, 0], [pointCloud.Shape[0], SetAbstractionLayer<T>.CoordinateChannels]);

            Tensor<T> output = pointCloud;
            for (int l = 0; l < levels; l++)
            {
                var layer = setAbstractionLevels[l];
                output = layer.Forward(output);
                if (l == 0)
                {
                    levelCoordinates[0] = layer.InputCoordinates
                        ?? throw new InvalidOperationException("Set abstraction did not record its input coordinates.");
                }

                levelCoordinates[l + 1] = layer.CentroidCoordinates
                    ?? throw new InvalidOperationException("Set abstraction did not record its centroid coordinates.");
                levelXyz[l + 1] = Engine.TensorSlice(output, [0, 0], [output.Shape[0], SetAbstractionLayer<T>.CoordinateChannels]);
            }

            Tensor<T> features = DropCoordinates(output);
            for (int l = levels; l > 0; l--)
            {
                features = PropagateFeatures(
                    levelXyz[l - 1], levelCoordinates[l - 1], levelXyz[l], levelCoordinates[l], features);
            }

            Tensor<T> x = features;
            // The head is everything behind the levels and the pooling.
            foreach (var layer in Layers.SkipWhile(l => l is SetAbstractionLayer<T> or AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>))
            {
                x = layer.Forward(x);
            }

            return x;
        }
        finally
        {
            SetTrainingMode(originalMode);
        }
    }

    /// <summary>Neighbours each finer point interpolates from (k in Eq. 2 of Qi et al. 2017).</summary>
    private const int PropagationNeighbors = 3;

    /// <summary>
    /// PointNet++ feature propagation (Eq. 2): <c>f(x) = sum_i w_i f_i / sum_i w_i</c> over the three nearest
    /// coarse points, <c>w_i = 1 / max(d(x, x_i)^2, 1e-10)</c>, as engine operations on the tape.
    /// </summary>
    /// <param name="targetXyz">Finer level's xyz, <c>[n, 3]</c>.</param>
    /// <param name="targetCoordinates">The same coordinates as doubles, flattened, for the neighbour search.</param>
    /// <param name="sourceXyz">Coarser level's xyz, <c>[m, 3]</c>.</param>
    /// <param name="sourceCoordinates">The same coordinates as doubles, flattened.</param>
    /// <param name="sourceFeatures">Coarser level's features, <c>[m, C]</c>.</param>
    /// <returns>The interpolated features of the finer level, <c>[n, C]</c>.</returns>
    private Tensor<T> PropagateFeatures(
        Tensor<T> targetXyz, double[] targetCoordinates, Tensor<T> sourceXyz, double[] sourceCoordinates,
        Tensor<T> sourceFeatures)
    {
        int n = targetCoordinates.Length / 3;
        int m = sourceCoordinates.Length / 3;
        int k = Math.Min(PropagationNeighbors, m);
        int channels = sourceFeatures.Shape[1];
        if (k == 0)
        {
            return new Tensor<T>([n, channels]);
        }

        var neighbors = new int[n * k];
        var targets = new int[n * k];
        var best = new double[k];
        var bestIndex = new int[k];

        // The k nearest coarse points by squared distance; the indices are discrete and detached.
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < k; j++)
            {
                best[j] = double.PositiveInfinity;
                bestIndex[j] = 0;
            }

            for (int c = 0; c < m; c++)
            {
                double dx = targetCoordinates[i * 3] - sourceCoordinates[c * 3];
                double dy = targetCoordinates[i * 3 + 1] - sourceCoordinates[c * 3 + 1];
                double dz = targetCoordinates[i * 3 + 2] - sourceCoordinates[c * 3 + 2];
                double d = dx * dx + dy * dy + dz * dz;
                if (!(d < best[k - 1])) continue;

                int slot = k - 1;
                while (slot > 0 && d < best[slot - 1])
                {
                    best[slot] = best[slot - 1];
                    bestIndex[slot] = bestIndex[slot - 1];
                    slot--;
                }

                best[slot] = d;
                bestIndex[slot] = c;
            }

            for (int j = 0; j < k; j++)
            {
                neighbors[i * k + j] = bestIndex[j];
                targets[i * k + j] = i;
            }
        }

        var neighborIndex = new Tensor<int>(neighbors, [n * k]);
        var targetIndex = new Tensor<int>(targets, [n * k]);

        // Squared distances from the coordinates themselves, so the weights are exact in T.
        var offsets = Engine.TensorSubtract(
            Engine.TensorGather(targetXyz, targetIndex, axis: 0),
            Engine.TensorGather(sourceXyz, neighborIndex, axis: 0));
        var squared = Engine.ReduceSum(Engine.TensorMultiply(offsets, offsets), [1], keepDims: true); // [n*k, 1]
        // Floored so a target sitting on a coarse point gets a finite weight; 1e-10 rounds to zero in Half, where the
        // reciprocal became infinite and the normalization infinity / infinity = NaN, so Half floors at its smallest normal.
        var clamped = Engine.TensorMax(squared, AiDotNet.Extensions.MatrixExtensions.SafeTolerance<T>(1e-10));
        var ones = new Tensor<T>([n * k, 1]);
        ones.Fill(NumOps.One);
        var inverse = Engine.Reshape(Engine.TensorDivide(ones, clamped), [n, k, 1]);
        var normalizer = Engine.TensorBroadcastTo(Engine.ReduceSum(inverse, [1], keepDims: true), [n, k, 1]);
        var weights = Engine.TensorBroadcastTo(Engine.TensorDivide(inverse, normalizer), [n, k, channels]);

        var gathered = Engine.Reshape(Engine.TensorGather(sourceFeatures, neighborIndex, axis: 0), [n, k, channels]);
        return Engine.ReduceSum(Engine.TensorMultiply(gathered, weights), [1], keepDims: false);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        return ForwardWithMemory(input);
    }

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
                { "ModelName", "PointNetPlusPlus" },
                { "NumClasses", _numClasses },
                { "InputFeatureDim", _inputFeatureDim },
                { "SamplingRates", _samplingRates },
                { "SearchRadii", _searchRadii },
                { "NeighborSamples", _neighborSamples },
                { "UseMultiScaleGrouping", _useMultiScaleGrouping },
                { "MultiScaleRadii", _multiScaleRadii ?? Array.Empty<double[]>() },
                { "MultiScaleMlpDimensions", _multiScaleMlpDimensions ?? Array.Empty<int[][]>() },
                { "MultiScaleNeighborSamples", _multiScaleNeighborSamples ?? Array.Empty<int[]>() },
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

    private static double[] ValidatePositiveArray(double[]? values, string paramName)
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
            if (values[i] <= 0.0)
            {
                throw new ArgumentOutOfRangeException(paramName, "Values must be positive.");
            }
        }

        return values;
    }

    private static int[][] ValidateMlpDimensions(int[][]? values, string paramName)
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
            if (values[i] == null || values[i].Length == 0)
            {
                throw new ArgumentException("Each MLP dimension array must be non-empty.", paramName);
            }
            ValidatePositiveArray(values[i], paramName);
        }

        return values;
    }

    private static double[][] BuildMultiScaleRadii(double[] baseRadii, double[][]? radii)
    {
        if (radii == null || radii.Length == 0)
        {
            var generated = new double[baseRadii.Length][];
            for (int i = 0; i < baseRadii.Length; i++)
            {
                generated[i] = new[] { baseRadii[i], baseRadii[i] * 2.0 };
            }
            return generated;
        }
        if (radii.Length != baseRadii.Length)
        {
            throw new ArgumentException("MultiScaleRadii must match the number of abstraction layers.");
        }
        for (int i = 0; i < radii.Length; i++)
        {
            if (radii[i] == null || radii[i].Length == 0)
            {
                throw new ArgumentException("Each MultiScaleRadii entry must be non-empty.");
            }
            for (int j = 0; j < radii[i].Length; j++)
            {
                if (radii[i][j] <= 0.0)
                {
                    throw new ArgumentOutOfRangeException(nameof(radii), "Multi-scale radii must be positive.");
                }
            }
        }

        return radii;
    }

    private static int[][][] BuildMultiScaleMlpDimensions(
        int[][] baseDims,
        double[][] radii,
        int[][][]? multiScaleMlp)
    {
        if (multiScaleMlp == null || multiScaleMlp.Length == 0)
        {
            var generated = new int[baseDims.Length][][];
            for (int i = 0; i < baseDims.Length; i++)
            {
                generated[i] = new int[radii[i].Length][];
                for (int s = 0; s < radii[i].Length; s++)
                {
                    generated[i][s] = baseDims[i];
                }
            }
            return generated;
        }

        if (multiScaleMlp.Length != baseDims.Length)
        {
            throw new ArgumentException("MultiScaleMlpDimensions must match the number of abstraction layers.");
        }
        for (int i = 0; i < multiScaleMlp.Length; i++)
        {
            if (multiScaleMlp[i] == null || multiScaleMlp[i].Length != radii[i].Length)
            {
                throw new ArgumentException("MultiScaleMlpDimensions must match the number of scales per layer.");
            }
            for (int s = 0; s < multiScaleMlp[i].Length; s++)
            {
                if (multiScaleMlp[i][s] == null || multiScaleMlp[i][s].Length == 0)
                {
                    throw new ArgumentException("Each multi-scale MLP dimension array must be non-empty.");
                }
                ValidatePositiveArray(multiScaleMlp[i][s], nameof(multiScaleMlp));
            }
        }

        return multiScaleMlp;
    }

    private static int[][] BuildMultiScaleNeighborSamples(
        int[] baseSamples,
        double[][] radii,
        int[][]? multiScaleSamples)
    {
        if (multiScaleSamples == null || multiScaleSamples.Length == 0)
        {
            var generated = new int[baseSamples.Length][];
            for (int i = 0; i < baseSamples.Length; i++)
            {
                generated[i] = new int[radii[i].Length];
                for (int s = 0; s < radii[i].Length; s++)
                {
                    generated[i][s] = baseSamples[i];
                }
            }
            return generated;
        }

        if (multiScaleSamples.Length != baseSamples.Length)
        {
            throw new ArgumentException("MultiScaleNeighborSamples must match the number of abstraction layers.");
        }
        for (int i = 0; i < multiScaleSamples.Length; i++)
        {
            if (multiScaleSamples[i] == null || multiScaleSamples[i].Length != radii[i].Length)
            {
                throw new ArgumentException("MultiScaleNeighborSamples must match the number of scales per layer.");
            }
            ValidatePositiveArray(multiScaleSamples[i], nameof(multiScaleSamples));
        }

        return multiScaleSamples;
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

    private static void WriteDoubleArray(BinaryWriter writer, double[] values)
    {
        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            writer.Write(values[i]);
        }
    }

    private static double[] ReadDoubleArray(BinaryReader reader, string paramName, bool allowEmpty)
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
        var values = new double[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = reader.ReadDouble();
        }

        if (length == 0)
        {
            return values;
        }

        return ValidatePositiveArray(values, paramName);
    }

    private static void WriteIntJagged(BinaryWriter writer, int[][] values)
    {
        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            WriteIntArray(writer, values[i]);
        }
    }

    private static int[][] ReadIntJagged(BinaryReader reader, string paramName, bool allowEmpty)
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
        var values = new int[length][];
        for (int i = 0; i < length; i++)
        {
            values[i] = ReadIntArray(reader, paramName, allowEmpty: false);
        }

        return values;
    }

    private static void WriteDoubleJagged(BinaryWriter writer, double[][] values)
    {
        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            WriteDoubleArray(writer, values[i]);
        }
    }

    private static double[][]? ReadDoubleJagged(BinaryReader reader, string paramName)
    {
        int length = reader.ReadInt32();
        if (length <= 0)
        {
            return null;
        }
        var values = new double[length][];
        for (int i = 0; i < length; i++)
        {
            values[i] = ReadDoubleArray(reader, paramName, allowEmpty: false);
        }

        return values;
    }

    private static void WriteIntJagged3(BinaryWriter writer, int[][][] values)
    {
        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            WriteIntJagged(writer, values[i]);
        }
    }

    private static int[][][]? ReadIntJagged3(BinaryReader reader, string paramName)
    {
        int length = reader.ReadInt32();
        if (length <= 0)
        {
            return null;
        }
        var values = new int[length][][];
        for (int i = 0; i < length; i++)
        {
            values[i] = ReadIntJagged(reader, paramName, allowEmpty: false);
        }

        return values;
    }
}

/// <summary>
/// Implements a Set Abstraction layer for PointNet++.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <b>For Beginners:</b> Set Abstraction is the core building block of PointNet++.
///
/// It performs three operations:
/// 1. Sampling: Select representative points (centroids)
/// 2. Grouping: Find neighbors around each centroid
/// 3. PointNet: Apply mini-PointNet to each local region
///
/// Think of it like this:
/// - You have 1000 points representing a chair
/// - Sampling: Select 100 important points (e.g., corners, edges)
/// - Grouping: For each of the 100 points, find nearby points within radius r
/// - PointNet: Process each local neighborhood to extract features
/// - Result: 100 points with rich features describing local geometry
///
/// This creates a hierarchical representation:
/// - Input: Many points, basic features (XYZ)
/// - Output: Fewer points, rich features (learned patterns)
/// </remarks>
// One cloud as [points, channels], or a batch of clouds of the same size with one more axis in front. The point axis is
// Other because it counts POINTS of an unordered set - the same call PointConvolutionLayer and MeshPoolLayer make for
// their point and edge axes. Every cloud is sampled and grouped on its own.
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Input,
    BatchOptional = true, Note = "The point axis counts the points of an unordered cloud, so it takes no sequence role.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Channels, Direction = TensorLayoutDirection.Output,
    BatchOptional = true)]
[AutoParameters]
public partial class SetAbstractionLayer<T> : LayerBase<T>, ILayerSerializationExtras<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The channel axis is a real claim; the point axis deliberately is not.
    /// </para>
    /// <para>
    /// Channels: <c>Fixed(_outputChannels)</c>. Every branch's mini-PointNet ends at its own
    /// <c>MlpDimensions[^1]</c> and the multi-scale path concatenates them, which is exactly what
    /// <c>_outputChannels</c> is computed as (<c>3 + _branches.Sum(b =&gt; b.OutputChannels)</c>). The
    /// forward then shapes its result with that same field - <c>[numCentroids, _outputChannels]</c> -
    /// so this reads the layer's own arithmetic rather than a width observed once. It includes the
    /// three centroid coordinates that lead every output row.
    /// </para>
    /// <para>
    /// Points: <c>Unknown</c>, and that is the accurate answer rather than a cautious one. The count is
    /// <c>Math.Min(_numPoints, numPoints)</c> - it SATURATES, because farthest-point sampling cannot
    /// produce more centroids than there are points. <c>Fixed(_numPoints)</c> would be wrong for any
    /// cloud smaller than the target, and nothing in the vocabulary saturates: <c>Window</c>,
    /// <c>Scaled</c> and <c>Product</c> are all monotonically unbounded in the input. This is the same
    /// boundary MeshPoolLayer names for its <c>min(TargetEdges, numEdges)</c> pooling.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (2 or 3) || _outputChannels <= 0) return null;

        var points = new OutputAxisContract(
            TensorAxis.Other,
            AxisRelation.Unknown(
                $"Centroid count is min({_numPoints}, numPoints) - farthest-point sampling saturates "
                + "at the point count, and no relation in the vocabulary saturates."));
        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels));
        return inputRank == 2
            ? new[] { points, channels }
            : new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), points, channels };
    }

    private sealed class ScaleBranch
    {
        private readonly int[] _mlpDimensions;

        public ScaleBranch(double radius, int neighborSamples, int inputChannels, int[] mlpDimensions)
        {
            if (radius <= 0.0)
            {
                throw new ArgumentOutOfRangeException(nameof(radius), "Search radius must be positive.");
            }
            if (neighborSamples <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(neighborSamples), "NeighborSamples must be positive.");
            }

            _mlpDimensions = ValidateChannelArray(mlpDimensions, nameof(mlpDimensions));
            Radius = radius;
            NeighborSamples = neighborSamples;
            MlpLayers = [];

            int inChannels = inputChannels;
            foreach (var outChannels in _mlpDimensions)
            {
                // Every layer is normalized before its rectifier, as in the paper.
                MlpLayers.Add(new PointConvolutionLayer<T>(inChannels, outChannels, new IdentityActivation<T>()));
                MlpLayers.Add(PointNormalization.Create<T>(outChannels));
                MlpLayers.Add(new ActivationLayer<T>((IActivationFunction<T>)new ReLUActivation<T>()));
                inChannels = outChannels;
            }
        }

        public double Radius { get; }
        public int NeighborSamples { get; }
        public List<ILayer<T>> MlpLayers { get; }

        // Exposed so the layer's serialization metadata can record the exact MLP
        // widths that built this branch's PointConvolution stack, which is what a
        // clone/deserialize needs to rebuild the branch with the same parameter
        // count instead of a default-shaped shell.
        public int[] MlpDimensions => _mlpDimensions;

        public int OutputChannels => _mlpDimensions[^1];
        public int[]? NeighborCounts { get; set; }
        public int[,]? NeighborIndices { get; set; }
        public int[]? MaxIndices { get; set; }
    }

    private readonly int _numPoints;
    private readonly int _inputChannels;
    /// <summary>Construction state: kept so the generated clone factory can rebuild this layer.</summary>
    private readonly double[] _radii;

    /// <summary>Construction state: kept so the generated clone factory can rebuild this layer.</summary>
    private readonly int[][] _mlpDimensions;

    /// <summary>Construction state: kept so the generated clone factory can rebuild this layer.</summary>
    private readonly int[] _neighborSamples;

    private readonly List<ScaleBranch> _branches;

    /// <summary>
    /// Every branch's mini-PointNet, flattened, so the generator can SEE them.
    /// </summary>
    /// <remarks>
    /// The MLPs are owned by <c>_branches[i].MlpLayers</c>, but <c>ScaleBranch</c> is a plain nested
    /// class, and TrainableParameterGenerator recognises children only in a field whose TYPE is a layer
    /// or a collection of layers. A <c>List&lt;ScaleBranch&gt;</c> is opaque to it, so it concluded this
    /// layer had no parameters at all and emitted <c>IsDeclaredParameterFree =&gt; true</c> -- a
    /// COMPILE-TIME assertion that no amount of runtime RegisterSubLayer can outvote. Every
    /// PointConvolution weight was therefore absent from GetParameters, never saved, and unreachable by
    /// SetParameters, so a rebuilt layer silently kept its random initialisation.
    /// <para>
    /// This field holds the same layer instances (not copies), so it is a VIEW for the generator rather
    /// than a second owner: registering it is what makes ParameterCount, GetParameters and
    /// SetParameters fold the branch weights in.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _branchLayers = [];
    private int[]? _centroidIndices;
    [Scratch]
    private Tensor<T>? _lastCentroidPositions;
    private double[]? _inputCoordinates;
    private double[]? _centroidCoordinates;
    private readonly int _outputChannels;

    /// <summary>The xyz of the centroids the most recent forward sampled, <c>[M, 3]</c>.</summary>
    public Tensor<T>? LastCentroidPositions => _lastCentroidPositions;

    /// <summary>
    /// Width of each output row: the centroid's three coordinates followed by the pooled features of
    /// every scale (<c>3 + sum of each branch's last MLP width</c>).
    /// </summary>
    public int OutputChannels => _outputChannels;

    /// <summary>The input points' xyz the most recent forward grouped on, flattened <c>[N * 3]</c>.</summary>
    internal double[]? InputCoordinates => _inputCoordinates;

    /// <summary>The sampled centroids' xyz from the most recent forward, flattened <c>[M * 3]</c>.</summary>
    internal double[]? CentroidCoordinates => _centroidCoordinates;

    /// <summary>Single-scale construction, expressed as the one-branch case of the multi-scale form.</summary>
    /// <remarks>
    /// Delegating rather than duplicating leaves exactly ONE constructor holding construction
    /// state, which is what lets the clone factory rebuild this layer: two constructors describing
    /// the same layer with different parameter types (double vs double[], int[] vs int[][]) cannot
    /// both be backed by one set of fields, and the generator declined the layer entirely.
    /// Behaviour is unchanged -- for a single branch CalculateOutputChannels([mlp]) == mlp[^1],
    /// the extra array validations pass trivially, and the branch list and output channels are
    /// built identically.
    /// </remarks>
    public SetAbstractionLayer(
        int numPoints,
        double searchRadius,
        int inputChannels,
        int[] mlpDimensions,
        int neighborSamples)
        : this(numPoints, [searchRadius], inputChannels, [mlpDimensions], [neighborSamples])
    {
    }

    public SetAbstractionLayer(
        int numPoints,
        double[] radii,
        int inputChannels,
        int[][] mlpDimensions,
        int[] neighborSamples)
        : base([0, inputChannels], [0, CoordinateChannels + CalculateOutputChannels(mlpDimensions)])
    {
        if (numPoints <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numPoints), "Number of points must be positive.");
        }
        if (inputChannels < 3)
        {
            throw new ArgumentOutOfRangeException(nameof(inputChannels), "InputChannels must be at least 3.");
        }
        if (radii == null || radii.Length == 0)
        {
            throw new ArgumentException("Radii must not be empty.", nameof(radii));
        }
        if (mlpDimensions == null || mlpDimensions.Length != radii.Length)
        {
            throw new ArgumentException("MlpDimensions must match the number of radii.", nameof(mlpDimensions));
        }
        if (neighborSamples == null || neighborSamples.Length != radii.Length)
        {
            throw new ArgumentException("NeighborSamples must match the number of radii.", nameof(neighborSamples));
        }

        _radii = radii;
        _mlpDimensions = mlpDimensions;
        _neighborSamples = neighborSamples;
        _numPoints = numPoints;
        _inputChannels = inputChannels;
        _branches = [];

        for (int i = 0; i < radii.Length; i++)
        {
            _branches.Add(new ScaleBranch(radii[i], neighborSamples[i], inputChannels, mlpDimensions[i]));
        }

        // The centroids' xyz travel with their features (Qi et al. 2017: every set-abstraction level
        // outputs (new_xyz, new_points)), so the next level samples and groups on real coordinates.
        _outputChannels = CoordinateChannels + _branches.Sum(branch => branch.OutputChannels);
        RegisterBranchLayers();
        Parameters = GetParameters();
    }

    /// <summary>
    /// Registers every branch's mini-PointNet as a CHILD layer, which is what puts their weights into
    /// this layer's parameter surface at all.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The MLPs live in <c>_branches[i].MlpLayers</c>, and <c>ScaleBranch</c> is a plain nested class
    /// rather than a layer. TrainableParameterGenerator collects children only from a field whose TYPE
    /// is a layer or a collection of layers, so a <c>List&lt;ScaleBranch&gt;</c> is opaque to it and the
    /// generated file for this type collected NO tensors at all.
    /// </para>
    /// <para>
    /// The consequence was silent and total: every PointConvolution weight in every branch sat OUTSIDE
    /// GetParameters, so it was never saved, <c>SetParameters</c> could not reach it, and a rebuilt
    /// layer kept its fresh random initialisation. The saved vector still compared bit-identical
    /// because it only ever held the classification head -- the whole model reported 1652 parameters.
    /// A clone's three set-abstraction layers therefore computed different outputs from provably
    /// identical weights.
    /// </para>
    /// <para>
    /// Registration is the entire fix: <see cref="LayerBase{T}"/> folds <c>GetSubLayers()</c> into
    /// ParameterCount, GetParameters and SetParameters, so no override and no hand-written
    /// serialization is needed here. This is the same mechanism CifAlignmentLayer uses for its alpha
    /// predictor.
    /// </para>
    /// </remarks>
    private void RegisterBranchLayers()
    {
        foreach (var branch in _branches)
        {
            foreach (var mlp in branch.MlpLayers)
            {
                _branchLayers.Add(mlp);
                RegisterSubLayer(mlp);
            }
        }
    }

    /// <summary>
    /// Records the structural configuration a clone/deserialize needs to rebuild
    /// this layer with the same parameter count. The generic layer serialization
    /// only carries a type name, input/output shapes and a flat parameter vector;
    /// none of those encode the per-branch MLP widths, radii, neighbour counts or
    /// centroid count that determine how many parameters a set-abstraction layer
    /// has. Without this, DeserializationHelper rebuilt a default-shaped shell and
    /// SetParameters rejected the saved vector ("Expected 4 parameters, but got
    /// 248") on every Clone/DeepCopy. Every scale is stored uniformly as one
    /// branch, so a single-scale layer round-trips as a one-branch multi-scale
    /// layer, which produces the identical branch set.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata["SA_NumPoints"] = _numPoints.ToString(ci);
        metadata["SA_InputChannels"] = _inputChannels.ToString(ci);
        metadata["SA_Radii"] = string.Join("|", _branches.Select(b => b.Radius.ToString(ci)));
        metadata["SA_NeighborSamples"] = string.Join("|", _branches.Select(b => b.NeighborSamples.ToString(ci)));
        // Branches separated by ';', the widths within a branch by ','.
        metadata["SA_Mlp"] = string.Join(";",
            _branches.Select(b => string.Join(",", b.MlpDimensions.Select(d => d.ToString(ci)))));
        metadata[NormalizedKey] = bool.TrueString;
        return metadata;
    }

    /// <summary>Written with every level since its layers are normalized. A level saved without it holds other layers.</summary>
    internal const string NormalizedKey = "SA_BatchNormalization";

    // The running statistics of the batch normalizations are not trainable, so the parameter vector does not carry them.
    // Without them a saved or copied level would answer differently from the trained one.
    /// <inheritdoc/>
    int ILayerSerializationExtras<T>.ExtraParameterCount => Statistics().Sum(s => s.ExtraParameterCount);

    /// <inheritdoc/>
    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters() =>
        new(Statistics().SelectMany(s => s.GetExtraParameters().ToArray()).ToArray());

    /// <inheritdoc/>
    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        int expected = Statistics().Sum(s => s.ExtraParameterCount);
        if (extraParameters.Length != expected)
        {
            throw new ArgumentException($"A set-abstraction level of this size has {expected} running statistics, but {extraParameters.Length} were given.", nameof(extraParameters));
        }

        int offset = 0;
        foreach (var layer in Statistics())
        {
            int count = layer.ExtraParameterCount;
            layer.SetExtraParameters(extraParameters.SubVector(offset, count));
            offset += count;
        }
    }

    private IEnumerable<ILayerSerializationExtras<T>> Statistics() => _branchLayers.OfType<BatchNormalizationLayer<T>>();

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _inputChannels)
        {
            throw new ArgumentException($"Input must have shape [N, {_inputChannels}] or [clouds, N, {_inputChannels}].", nameof(input));
        }

        bool isBatch = input.Rank == 3;
        int clouds = isBatch ? input.Shape[0] : 1;
        int numPoints = input.Shape[input.Rank - 2];
        if (numPoints == 0)
        {
            // Nothing was sampled: drop the previous call's coordinates so no caller can read them as this call's.
            _inputCoordinates = null;
            _centroidCoordinates = null;
            _centroidIndices = null;
            _lastCentroidPositions = null;
            return new Tensor<T>([], isBatch ? new[] { clouds, 0, _outputChannels } : new[] { 0, _outputChannels });
        }

        // Channels 0-2 are xyz at EVERY level: the raw cloud's coordinates for the first layer, and the
        // previous layer's centroid coordinates after that (its output is [centroid xyz | features]).
        // Sampling and grouping therefore always run in Euclidean space. Before, each layer returned only
        // its pooled ReLU features and the next layer read the first three as positions, so from the
        // second level on farthest-point sampling, the ball query radius and the "relative
        // coordinates" all operated on learned activations.

        // From here on the points of all clouds are one list. Only sampling and grouping keep the clouds apart.
        if (isBatch) input = Engine.Reshape(input, [clouds * numPoints, _inputChannels]);
        int perCloud = Math.Min(_numPoints, numPoints);
        int numCentroids = clouds * perCloud;
        var positions = ExtractPositions(input);
        _inputCoordinates = positions;
        _centroidIndices = new int[numCentroids];
        for (int cloud = 0; cloud < clouds; cloud++)
        {
            var sampled = FarthestPointSampling(PositionsOf(positions, cloud, numPoints), perCloud);
            for (int c = 0; c < perCloud; c++) _centroidIndices[cloud * perCloud + c] = cloud * numPoints + sampled[c];
        }

        _centroidCoordinates = GatherCoordinates(positions, _centroidIndices);
        _lastCentroidPositions = BuildCentroidPositions(input, _centroidIndices);

        var outputs = new List<Tensor<T>>
        {
            // Gathered rather than rebuilt, so the coordinates are the input's own values on the tape.
            Engine.TensorSlice(
                Engine.TensorGather(input, new Tensor<int>((int[])_centroidIndices.Clone(), [numCentroids]), axis: 0),
                [0, 0], [numCentroids, CoordinateChannels])
        };
        foreach (var branch in _branches)
        {
            outputs.Add(ProcessBranch(branch, input, positions, _centroidIndices, clouds));
        }

        // Concatenate through the engine so every scale remains connected to its MLP parameters on
        // the autodiff tape. Scalar copies into a fresh tensor preserve forward values but make every
        // earlier branch look constant to reverse-mode autodiff.
        var levelOutput = Engine.Concat(outputs.ToArray(), 1);
        return isBatch ? Engine.Reshape(levelOutput, [clouds, perCloud, _outputChannels]) : levelOutput;
    }

    /// <summary>The coordinates of one cloud out of the list of all points.</summary>
    private static double[] PositionsOf(double[] positions, int cloud, int numPoints)
    {
        var own = new double[numPoints * 3];
        Array.Copy(positions, cloud * own.Length, own, 0, own.Length);
        return own;
    }

    /// <summary>Number of leading coordinate channels (xyz) in this layer's input and output rows.</summary>
    internal const int CoordinateChannels = 3;

    private static double[] GatherCoordinates(double[] positions, int[] indices)
    {
        var gathered = new double[indices.Length * 3];
        for (int i = 0; i < indices.Length; i++)
        {
            Array.Copy(positions, indices[i] * 3, gathered, i * 3, 3);
        }

        return gathered;
    }


    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var branch in _branches)
        {
            foreach (var layer in branch.MlpLayers)
            {
                layer.UpdateParameters(learningRate);
            }
        }
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        foreach (var branch in _branches)
        {
            foreach (var layer in branch.MlpLayers)
            {
                layer.ClearGradients();
            }
        }
    }

    // UpdateParameters walked Layers by hand, distributing the flat vector slice by
    // slice. That is the base implementation, restated.
    /// <inheritdoc />
    public override void ResetState()
    {
        _centroidIndices = null;
        _lastCentroidPositions = null;
        _inputCoordinates = null;
        _centroidCoordinates = null;

        foreach (var branch in _branches)
        {
            foreach (var layer in branch.MlpLayers)
            {
                layer.ResetState();
            }
            branch.NeighborCounts = null;
            branch.NeighborIndices = null;
            branch.MaxIndices = null;
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    private static int[] ValidateChannelArray(int[] values, string paramName)
    {
        if (values.Length == 0)
        {
            throw new ArgumentException("Channel array must not be empty.", paramName);
        }
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] <= 0)
            {
                throw new ArgumentOutOfRangeException(paramName, "Channel sizes must be positive.");
            }
        }

        return values;
    }

    private static int CalculateOutputChannels(int[][] mlpDimensions)
    {
        int total = 0;
        for (int i = 0; i < mlpDimensions.Length; i++)
        {
            total += mlpDimensions[i][^1];
        }
        return total;
    }

    private double[] ExtractPositions(Tensor<T> input)
    {
        int numPoints = input.Shape[0];
        var data = input.Data.Span;

        // Gather only the xyz channels of each row (the feature width does not matter), then convert those 3*N values
        // in one bulk call.
        var xyz = new T[numPoints * 3];
        for (int i = 0; i < numPoints; i++)
        {
            int baseIdx = i * _inputChannels;
            xyz[i * 3] = data[baseIdx];
            xyz[i * 3 + 1] = data[baseIdx + 1];
            xyz[i * 3 + 2] = data[baseIdx + 2];
        }

        return ConversionsHelper.ToDoubles<T>(xyz);
    }

    private Tensor<T> BuildCentroidPositions(Tensor<T> input, int[] centroidIndices)
    {
        var data = input.Data.Span;
        var centroidData = new T[centroidIndices.Length * 3];
        for (int i = 0; i < centroidIndices.Length; i++)
        {
            int pointIdx = centroidIndices[i];
            int srcBase = pointIdx * _inputChannels;
            int dstBase = i * 3;
            centroidData[dstBase] = data[srcBase];
            centroidData[dstBase + 1] = data[srcBase + 1];
            centroidData[dstBase + 2] = data[srcBase + 2];
        }

        return new Tensor<T>(centroidData, [centroidIndices.Length, 3]);
    }

    private Tensor<T> ProcessBranch(
        ScaleBranch branch,
        Tensor<T> input,
        double[] positions,
        int[] centroidIndices,
        int clouds)
    {
        int numCentroids = centroidIndices.Length;
        int numPoints = input.Shape[0] / clouds;
        int maxNeighbors = Math.Min(branch.NeighborSamples, numPoints);
        if (maxNeighbors <= 0)
        {
            maxNeighbors = 1;
        }

        var neighborIndices = new int[numCentroids, maxNeighbors];
        var neighborCounts = new int[numCentroids];
        int perCloud = numCentroids / clouds;
        for (int cloud = 0; cloud < clouds; cloud++)
        {
            int firstPoint = cloud * numPoints;
            int firstCentroid = cloud * perCloud;
            var ownCentroids = new int[perCloud];
            for (int c = 0; c < perCloud; c++) ownCentroids[c] = centroidIndices[firstCentroid + c] - firstPoint;

            BuildNeighborIndices(PositionsOf(positions, cloud, numPoints), ownCentroids, branch.Radius, maxNeighbors,
                out int[,] ownNeighbors, out int[] ownCounts);
            for (int c = 0; c < perCloud; c++)
            {
                neighborCounts[firstCentroid + c] = ownCounts[c];
                for (int k = 0; k < maxNeighbors; k++) neighborIndices[firstCentroid + c, k] = firstPoint + ownNeighbors[c, k];
            }
        }

        branch.NeighborIndices = neighborIndices;
        branch.NeighborCounts = neighborCounts;

        var grouped = BuildGroupedFeatures(input, centroidIndices, neighborIndices, neighborCounts, maxNeighbors);
        Tensor<T> features = grouped;
        foreach (var layer in branch.MlpLayers)
        {
            features = layer.Forward(features);
        }

        int outChannels = branch.OutputChannels;
        // Select max-pool winners using the same first-maximum rule as the original
        // scalar implementation, but express the selected values as mask * features + ReduceSum.
        // The indices are deliberately detached (the choice is discrete); the values must remain
        // tape-connected so gradients reach every shared MLP in the abstraction hierarchy.
        var reshaped = Engine.Reshape(features, [numCentroids, maxNeighbors, outChannels]);
        var maskValues = new T[numCentroids * maxNeighbors * outChannels];
        var maxIndices = new int[numCentroids * outChannels];
        // The winners are chosen in T itself (ConversionsHelper.ArgMaxStrided), not on a double copy: decimal
        // features that round to the same double must still pick the true maximum, as the original scalar code did.
        var featureValues = features.IsContiguous ? features : features.Contiguous();
        var one = NumOps.One;

        // ARGMAX in plain loops is fine -- an index is not differentiable and never carried a
        // gradient. Only the SELECTION has to stay on the tape, and it used to be written straight
        // into a new T[] and wrapped in a new Tensor<T>, which produced the right numbers with no
        // GradFn. Every branch MLP weight upstream of this pooling was therefore unreachable from
        // the loss and got exactly zero gradient: Gradients_MatchFiniteDifference reported
        // analytic=0.0000E+000 against a numeric gradient of -1.6212E-003 that was stable across
        // the entire step ladder. It looked intermittent only because the check samples 12
        // parameters at random, so whether a run happened to draw a dead slot varied while the
        // defect did not.
        for (int c = 0; c < numCentroids; c++)
        {
            int count = neighborCounts[c];
            for (int ch = 0; ch < outChannels; ch++)
            {
                int baseIdx = (c * maxNeighbors) * outChannels + ch;
                int maxIdx = ConversionsHelper.ArgMaxStrided<T>(featureValues.AsSpan(), baseIdx, count, outChannels);
                maxIndices[c * outChannels + ch] = maxIdx;
                maskValues[((c * maxNeighbors) + maxIdx) * outChannels + ch] = one;
            }
        }

        branch.MaxIndices = maxIndices;
        var maxMask = new Tensor<T>(maskValues, new[] { numCentroids, maxNeighbors, outChannels });
        return Engine.ReduceSum(
            Engine.TensorMultiply(reshaped, maxMask), [1], keepDims: false);
    }
    private Tensor<T> BuildGroupedFeatures(
        Tensor<T> input,
        int[] centroidIndices,
        int[,] neighborIndices,
        int[] neighborCounts,
        int maxNeighbors)
    {
        int numCentroids = centroidIndices.Length;
        int rows = numCentroids * maxNeighbors;
        var flattenedNeighborIndices = new int[rows];
        var flattenedCentroidIndices = new int[rows];

        for (int c = 0; c < numCentroids; c++)
        {
            int centroidIdx = centroidIndices[c];
            int count = neighborCounts[c];

            for (int k = 0; k < maxNeighbors; k++)
            {
                int row = c * maxNeighbors + k;
                // A ball with fewer points repeats its first one, like the paper's code. The pooling only looks at the
                // points before the repetitions, but the batch normalization would count rows of zeros as points.
                flattenedNeighborIndices[row] = neighborIndices[c, k < count ? k : 0];
                flattenedCentroidIndices[row] = centroidIdx;
            }
        }

        // Group membership and centroid selection are discrete, but TensorGather keeps the
        // selected feature values differentiable. This is essential for stacked abstraction
        // layers: a raw Data.Span copy here severs gradients to the preceding abstraction.
        var neighbors = Engine.TensorGather(
            input, new Tensor<int>(flattenedNeighborIndices, [rows]), axis: 0);
        var centroids = Engine.TensorGather(
            input, new Tensor<int>(flattenedCentroidIndices, [rows]), axis: 0);
        var relativeCoordinates = Engine.TensorSubtract(
            Engine.TensorSlice(neighbors, [0, 0], [rows, 3]),
            Engine.TensorSlice(centroids, [0, 0], [rows, 3]));

        Tensor<T> grouped = relativeCoordinates;
        if (_inputChannels > 3)
        {
            var neighborFeatures = Engine.TensorSlice(
                neighbors, [0, 3], [rows, _inputChannels - 3]);
            grouped = Engine.Concat([relativeCoordinates, neighborFeatures], 1);
        }

        return grouped;
    }

    private static void BuildNeighborIndices(
        double[] positions,
        int[] centroidIndices,
        double radius,
        int maxNeighbors,
        out int[,] neighborIndices,
        out int[] neighborCounts)
    {
        int numCentroids = centroidIndices.Length;
        int numPoints = positions.Length / 3;
        neighborIndices = new int[numCentroids, maxNeighbors];
        neighborCounts = new int[numCentroids];
        double radiusSq = radius * radius;

        for (int c = 0; c < numCentroids; c++)
        {
            int centroidIdx = centroidIndices[c];
            double cx = positions[centroidIdx * 3];
            double cy = positions[centroidIdx * 3 + 1];
            double cz = positions[centroidIdx * 3 + 2];
            var neighbors = new List<(double dist, int idx)>();

            for (int p = 0; p < numPoints; p++)
            {
                double dx = positions[p * 3] - cx;
                double dy = positions[p * 3 + 1] - cy;
                double dz = positions[p * 3 + 2] - cz;
                double dist = dx * dx + dy * dy + dz * dz;
                if (dist <= radiusSq)
                {
                    neighbors.Add((dist, p));
                }
            }

            if (neighbors.Count == 0)
            {
                neighbors.Add((0.0, centroidIdx));
            }

            if (neighbors.Count > maxNeighbors)
            {
                neighbors = neighbors.OrderBy(n => n.dist).Take(maxNeighbors).ToList();
            }

            neighborCounts[c] = neighbors.Count;
            for (int k = 0; k < maxNeighbors; k++)
            {
                neighborIndices[c, k] = k < neighbors.Count ? neighbors[k].idx : centroidIdx;
            }
        }
    }

    private static int[] FarthestPointSampling(double[] positions, int numCentroids)
    {
        int numPoints = positions.Length / 3;
        numCentroids = Math.Min(numCentroids, numPoints);
        var centroids = new int[numCentroids];
        var distances = new double[numPoints];
        for (int i = 0; i < distances.Length; i++)
        {
            distances[i] = double.PositiveInfinity;
        }

        int farthest = 0;
        for (int i = 0; i < numCentroids; i++)
        {
            centroids[i] = farthest;
            double cx = positions[farthest * 3];
            double cy = positions[farthest * 3 + 1];
            double cz = positions[farthest * 3 + 2];

            for (int p = 0; p < numPoints; p++)
            {
                double dx = positions[p * 3] - cx;
                double dy = positions[p * 3 + 1] - cy;
                double dz = positions[p * 3 + 2] - cz;
                double dist = dx * dx + dy * dy + dz * dz;
                if (dist < distances[p])
                {
                    distances[p] = dist;
                }
            }

            farthest = 0;
            double maxDist = distances[0];
            for (int p = 1; p < numPoints; p++)
            {
                if (distances[p] > maxDist)
                {
                    maxDist = distances[p];
                    farthest = p;
                }
            }
        }

        return centroids;
    }
}
