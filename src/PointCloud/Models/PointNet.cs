using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Interfaces;
using AiDotNet.PointCloud.Layers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using PointNetModelOptions = AiDotNet.PointCloud.Options.PointNetOptions;

namespace AiDotNet.PointCloud.Models;

/// <summary>
/// Implements the PointNet architecture for processing point cloud data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> PointNet is a pioneering deep learning architecture designed to directly process point clouds.
/// </para>
/// <para>
/// Key innovations of PointNet:
/// - Directly processes unordered point sets (no need to convert to voxels or images)
/// - Permutation invariant: output doesn't change if you shuffle the input points
/// - Learns both local and global features
/// - Uses spatial transformer networks (T-Net) for alignment
/// </para>
/// <para>
/// Architecture overview:
/// 1. Input transformation: T-Net learns to align input points
/// 2. Multi-layer perceptron (MLP): Processes each point independently
/// 3. Feature transformation: Another T-Net aligns learned features
/// 4. More MLPs: Further feature extraction
/// 5. Max pooling: Aggregates information from all points
/// 6. Global feature vector: Represents the entire point cloud
/// 7. Classification/Segmentation: Task-specific layers
/// </para>
/// <para>
/// Why it's important:
/// - First successful deep learning approach for raw point clouds
/// - Achieves state-of-the-art results on ModelNet40 classification
/// - Foundation for many subsequent point cloud methods
/// - Widely used in robotics, autonomous driving, and 3D vision
/// </para>
/// <para>
/// Reference: "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"
/// by Qi et al., CVPR 2017
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PointNet model for 3D object classification with 40 classes
/// var pointNet = new PointNet&lt;float&gt;(new AiDotNet.Models.Options.PointNetOptions { NumClasses = 40, UseInputTransform = true, UseFeatureTransform = true });
/// // Process a point cloud (1024 points, 3 coordinates each)
/// var pointCloud = new Tensor&lt;float&gt;(new[] { 1, 1024, 3 });
/// Vector&lt;float&gt; classProbabilities = pointNet.ClassifyPointCloud(pointCloud);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Vector<>))]
[ResearchPaper("PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation", "https://doi.org/10.48550/arXiv.1612.00593", Year = 2017, Authors = "Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, Beta1 = 0.9, MaxGradientNorm = 0,
    Source = "Qi et al. 2017, supplementary: Adam with initial learning rate 0.001, momentum 0.9 and batch size "
        + "32. The rate is halved every 20 epochs, which is not declared because it depends on the length of the run. "
        + "The authors' code (train.py) applies the gradients unclipped.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Classes, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Classes,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class PointNet<T> : NeuralNetworkBase<T>, IPointCloudModel<T>, IPointCloudClassification<T>
{
    private readonly PointNetModelOptions _options;

    private int _numClasses;
    private int _inputFeatureDim;
    private int _inputTransformDim;
    private bool _useInputTransform;
    private bool _useFeatureTransform;
    private bool _useDropout;
    private double _dropoutRate;
    private double _featureTransformRegularizationWeight;
    private T _learningRate;
    private int[] _inputMlpChannels;
    private int[] _featureMlpChannels;
    private int[] _classifierChannels;
    private int[] _inputTransformMlpChannels;
    private int[] _inputTransformFcChannels;
    private int[] _featureTransformMlpChannels;
    private int[] _featureTransformFcChannels;
    [Scratch]
    private Vector<T>? _globalFeatures;
    private readonly List<ILayer<T>> _classificationHeadLayers;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <inheritdoc/>
    /// <remarks>The paper's Adam unless one was configured.</remarks>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer =>
        _optimizer ??= PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this);

    /// <summary>
    /// Initializes a new instance of the PointNet class with default options.
    /// </summary>
    public PointNet()
        : this(new PointNetOptions(), null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the PointNet class with configurable options.
    /// </summary>
    /// <param name="options">Configuration options for the PointNet model.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    public PointNet(PointNetOptions options, ILossFunction<T>? lossFunction = null, PointNetModelOptions? modelOptions = null)
        : base(CreateArchitecture(options.NumClasses, options.InputFeatureDim), lossFunction ?? new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>())
        // The head ends in an identity Dense layer (raw logits), so the default must be the logits form of
        // cross-entropy (PyTorch F.cross_entropy), as for DGCNN. CategoricalCrossEntropyLoss expects
        // probabilities: on logits it clamps a negative true-class logit to eps and the gradient vanishes.
    {
        _options = modelOptions ?? new PointNetModelOptions();
        Options = _options;

        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }
        if (options.NumClasses <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.NumClasses), "Number of classes must be positive.");
        }
        if (options.InputFeatureDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.InputFeatureDim), "InputFeatureDim must be positive.");
        }
        if (options.InputTransformDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.InputTransformDim), "InputTransformDim must be positive.");
        }
        if (options.InputTransformDim > options.InputFeatureDim)
        {
            throw new ArgumentOutOfRangeException(nameof(options.InputTransformDim), "InputTransformDim must be <= InputFeatureDim.");
        }
        if (options.DropoutRate < 0.0 || options.DropoutRate >= 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), "DropoutRate must be in [0, 1).");
        }
        // Written so NaN fails: every comparison with NaN is false.
        if (!(options.FeatureTransformRegularizationWeight >= 0.0) || double.IsInfinity(options.FeatureTransformRegularizationWeight))
        {
            throw new ArgumentOutOfRangeException(nameof(options.FeatureTransformRegularizationWeight),
                "FeatureTransformRegularizationWeight must be a finite, non-negative number.");
        }

        _numClasses = options.NumClasses;
        _featureTransformRegularizationWeight = options.FeatureTransformRegularizationWeight;
        _inputFeatureDim = options.InputFeatureDim;
        _inputTransformDim = options.InputTransformDim;
        _useInputTransform = options.UseInputTransform;
        _useFeatureTransform = options.UseFeatureTransform;
        _useDropout = options.UseDropout;
        _dropoutRate = options.DropoutRate;
        _learningRate = NumOps.FromDouble(options.LearningRate);

        _inputMlpChannels = ValidateChannelArray(options.InputMlpChannels, nameof(options.InputMlpChannels));
        _featureMlpChannels = ValidateChannelArray(options.FeatureMlpChannels, nameof(options.FeatureMlpChannels));
        _classifierChannels = options.ClassifierChannels == null ? [] : ValidateNonNegativeArray(options.ClassifierChannels, nameof(options.ClassifierChannels));
        _inputTransformMlpChannels = ValidateChannelArray(options.InputTransformMlpChannels, nameof(options.InputTransformMlpChannels));
        _inputTransformFcChannels = ValidateChannelArray(options.InputTransformFcChannels, nameof(options.InputTransformFcChannels));
        _featureTransformMlpChannels = ValidateChannelArray(options.FeatureTransformMlpChannels, nameof(options.FeatureTransformMlpChannels));
        _featureTransformFcChannels = ValidateChannelArray(options.FeatureTransformFcChannels, nameof(options.FeatureTransformFcChannels));

        _classificationHeadLayers = [];
        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of the PointNet class.
    /// </summary>
    /// <param name="numClasses">Number of output classes for classification.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <remarks>
    /// <b>For Beginners:</b> Creates a PointNet model for point cloud classification.
    /// </remarks>
    public PointNet(
        int numClasses,
        ILossFunction<T>? lossFunction = null)
        : this(new PointNetOptions
        {
            NumClasses = numClasses
        },
            lossFunction)
    {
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
        _classificationHeadLayers.Clear();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            foreach (var layer in Architecture.Layers)
                AddLayerToCollection(layer);
            return;
        }

        int inputChannels = _inputFeatureDim;

        if (_useInputTransform)
        {
            AddLayerToCollection(new TNetLayer<T>(
                _inputTransformDim,
                inputChannels,
                _inputTransformMlpChannels,
                _inputTransformFcChannels));
        }

        foreach (var outChannels in _inputMlpChannels)
        {
            AddLayerToCollection(new PointConvolutionLayer<T>(
                inputChannels,
                outChannels,
                new ReLUActivation<T>()));
            inputChannels = outChannels;
        }

        if (_useFeatureTransform)
        {
            AddLayerToCollection(new TNetLayer<T>(
                inputChannels,
                inputChannels,
                _featureTransformMlpChannels,
                _featureTransformFcChannels));
        }

        foreach (var outChannels in _featureMlpChannels)
        {
            AddLayerToCollection(new PointConvolutionLayer<T>(
                inputChannels,
                outChannels,
                new ReLUActivation<T>()));
            inputChannels = outChannels;
        }

        AddLayerToCollection(new AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>(inputChannels));

        int classifierInput = inputChannels;
        if (_classifierChannels.Length == 0)
        {
            var outputLayer = new DenseLayer<T>(
                _numClasses,
                activationFunction: new IdentityActivation<T>());
            AddLayerToCollection(outputLayer);
            _classificationHeadLayers.Add(outputLayer);
            return;
        }

        foreach (var hidden in _classifierChannels)
        {
            var dense = new DenseLayer<T>(
                hidden,
                activationFunction: new ReLUActivation<T>());
            AddLayerToCollection(dense);
            _classificationHeadLayers.Add(dense);
            classifierInput = hidden;

            if (_useDropout && _dropoutRate > 0.0)
            {
                var dropout = new DropoutLayer<T>(_dropoutRate);
                AddLayerToCollection(dropout);
                _classificationHeadLayers.Add(dropout);
            }
        }

        var output = new DenseLayer<T>(
            _numClasses,
            activationFunction: new IdentityActivation<T>());
        AddLayerToCollection(output);
        _classificationHeadLayers.Add(output);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardWithMemory(Tensor<T> input)
    {
        if (input.Shape.Length != 2 || input.Shape[1] != _inputFeatureDim)
        {
            throw new ArgumentException($"Input must have shape [N, {_inputFeatureDim}].", nameof(input));
        }

        Tensor<T> x = input;

        // Process through all layers
        for (int i = 0; i < Layers.Count; i++)
        {
            x = Layers[i].Forward(x);

            // Capture global features after max pooling
            if (Layers[i] is AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>)
            {
                // Convert tensor to vector for global features
                _globalFeatures = new Vector<T>(x.Data.ToArray());
            }
        }

        return x;
    }

    /// <inheritdoc />
    public Vector<T> ExtractGlobalFeatures(Tensor<T> pointCloud)
    {
        bool originalMode = IsTrainingMode;
        SetTrainingMode(false);

        try
        {
            _ = ForwardWithMemory(pointCloud);

            if (_globalFeatures == null)
            {
                throw new InvalidOperationException("Global features not extracted. Ensure forward pass completed.");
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
        if (pointCloud.Shape.Length != 2 || pointCloud.Shape[1] != _inputFeatureDim)
        {
            throw new ArgumentException($"Input must have shape [N, {_inputFeatureDim}].", nameof(pointCloud));
        }

        Tensor<T> x = pointCloud;

        // Process through layers up to (but not including) max pooling
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is AiDotNet.PointCloud.Layers.MaxPoolingLayer<T>)
            {
                // Return features before global pooling
                return x;
            }

            x = Layers[i].Forward(x);
        }

        return x;
    }

    /// <inheritdoc />
    public Vector<T> ClassifyPointCloud(Tensor<T> pointCloud)
    {
        var output = Predict(pointCloud);

        // The head emits raw logits ([1, numClasses]); the contract returns class probabilities summing to 1.
        var probabilities = Engine.Softmax(output.Reshape(new[] { 1, output.Length }), axis: 1);
        return new Vector<T>(probabilities.Data.ToArray());
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        var output = ForwardWithMemory(input);
        return output;
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    /// <remarks>
    /// A T-Net's orthogonality term belongs to the training forward that produced it. One left in a T-Net by an
    /// earlier training forward whose objective never consumed it is discarded here, before this forward runs: the
    /// checkpointed forward reads pending auxiliary terms before its own segments, so a stale term would otherwise
    /// join this step's objective. The eager forward overwrites the slot anyway, so it is unchanged.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        foreach (var layer in Layers)
        {
            if (layer is TNetLayer<T> tnet) tnet.TakeOrthogonalityRegularizer();
        }

        return base.ForwardForTraining(input);
    }

    /// <inheritdoc />
    /// <remarks>
    /// PointNet's training objective is the classification loss plus
    /// <c>FeatureTransformRegularizationWeight * ||I - A A^T||_F^2</c> for the feature transform <c>A</c>
    /// (Qi et al. 2017, Sec. 4.2; 0.001 in the reference). The term is produced on the tape by the feature
    /// T-Net's training forward and added here, on every tape-loss path. The input (spatial) T-Net is not
    /// regularized, as in the paper; its pending term is read and discarded so it can never go stale.
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
    {
        Tensor<T>? total = null;
        T weight = NumOps.FromDouble(_featureTransformRegularizationWeight);
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is not TNetLayer<T> tnet || tnet.TakeOrthogonalityRegularizer() is not { } term) continue;

            // InitializeLayers puts the input T-Net first; any other T-Net is the feature transform.
            bool isInputTransform = _useInputTransform && i == 0;
            if (isInputTransform || !(_featureTransformRegularizationWeight > 0.0)) continue;

            var weighted = Engine.TensorMultiplyScalar(term, weight);
            total = total is null ? weighted : Engine.TensorAdd(total, weighted);
        }

        return total;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "PointNet" },
                { "NumClasses", _numClasses },
                { "InputFeatureDim", _inputFeatureDim },
                { "InputTransformDim", _inputTransformDim },
                { "UseInputTransform", _useInputTransform },
                { "UseFeatureTransform", _useFeatureTransform },
                { "InputMlpChannels", _inputMlpChannels },
                { "FeatureMlpChannels", _featureMlpChannels },
                { "ClassifierChannels", _classifierChannels },
                { "UseDropout", _useDropout },
                { "DropoutRate", _dropoutRate },
                { "FeatureTransformRegularizationWeight", _featureTransformRegularizationWeight },
                { "LearningRate", NumOps.ToDouble(_learningRate) },
                { "TotalParameters", ParameterCount },
                { "TotalLayers", Layers.Count },
                { "TaskType", Architecture.TaskType.ToString() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }





    private static int[] ValidateChannelArray(int[]? values, string paramName)
    {
        if (values == null)
        {
            throw new ArgumentNullException(paramName);
        }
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

    private static int[] ValidateNonNegativeArray(int[] values, string paramName)
    {
        if (values.Length == 0)
        {
            return values;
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

        return ValidateNonNegativeArray(values, paramName);
    }
}
