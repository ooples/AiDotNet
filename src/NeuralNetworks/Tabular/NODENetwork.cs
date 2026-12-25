using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// NODE (Neural Oblivious Decision Ensembles) neural network for tabular data.
/// </summary>
/// <remarks>
/// <para>
/// NODE combines differentiable oblivious decision trees with neural network training.
/// Oblivious trees use the same splitting feature at all nodes of the same depth,
/// making them both interpretable and efficient.
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Engine-based tensor operations for CPU/GPU acceleration
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> NODE brings the interpretability of decision trees to deep learning:
///
/// Architecture:
/// 1. **Oblivious trees**: every tree asks a few questions, the same ones for all rows at the same depth
/// 2. **Soft splits**: each question has a learned threshold and a learned temperature, which says how sharp the split is
/// 3. **Average**: the answers of all trees are averaged into the prediction
///
/// The thresholds and temperatures start from the first 32 rows of the first training batch.
///
/// Key insight: Traditional trees are hard to train with gradient descent.
/// NODE uses soft, differentiable splits that allow end-to-end training
/// while maintaining tree-like interpretability.
/// </para>
/// <para>
/// Reference: "Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data" (2019)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var options = new NODEOptions&lt;double&gt; { NumFeatures = 20, NumTrees = 1024, TreeDepth = 6 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 20 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new NODENetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data",
    "https://arxiv.org/abs/1909.06312",
    Year = 2020,
    Authors = "Popov, S., Morozov, S., & Babenko, A.")]
public partial class NODENetwork<T> : TabularNeuralNetworkBase<T>
{
    private readonly NODEOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the NODE-specific options.
    /// </summary>
    public new NODEOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of trees in the ensemble.
    /// </summary>
    public int NumTrees => _options.NumTrees;

    /// <summary>
    /// Gets the tree depth.
    /// </summary>
    public int TreeDepth => _options.TreeDepth;

    /// <summary>
    /// Gets the number of leaf nodes per tree.
    /// </summary>
    public int NumLeaves => _options.NumLeaves;

    /// <summary>
    /// Initializes a new NODE network with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">NODE-specific options for tree ensemble configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public NODENetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public NODENetwork(NeuralNetworkArchitecture<T> architecture,
        NODEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new NODEOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultNODELayers(
                Architecture,
                numFeatures: Architecture.CalculatedInputSize,
                numTrees: _options.NumTrees,
                treeDepth: _options.TreeDepth,
                treeOutputDim: _options.TreeOutputDimension,
                outputSize: Architecture.OutputSize,
                useBatchNorm: _options.UseBatchNorm,
                dropoutRate: _options.DropoutRate));
        }
    }

    // Set once the thresholds have values, so later steps don't read them again.
    [Scratch]
    private bool _treesHaveStarted;

    /// <inheritdoc/>
    private protected override bool PreparesWholeBatch => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Before the first step, the thresholds and temperatures of the trees start from the batch, as in the authors' code. A
    /// prediction never starts them, and trees that were trained, loaded or given weights keep theirs.
    /// </remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        if (_treesHaveStarted || input.Length == 0) return;
        if (Layers.Count > 0 && Layers[0] is ObliviousTreesLayer<T> trees && !trees.HasStarted)
        {
            trees.StartFromRows(input);
            InvalidateWeightCachesAfterSuccessfulWeightUpdate();
        }
        _treesHaveStarted = true;
    }

    /// <inheritdoc/>
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        _treesHaveStarted = false;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        return Accelerate(input, () =>
        {
            Tensor<T> currentOutput = input;
            foreach (var layer in Layers)
            {
                currentOutput = layer.Forward(currentOutput);
            }

            return currentOutput;
        });
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        int numFeatures = Architecture.CalculatedInputSize;

        if (Layers.Count > 0 && Layers[0] is ObliviousTreesLayer<T> trees)
        {
            var weights = trees.ColumnWeights().ToArray();
            for (int f = 0; f < weights.Length; f++) importance[$"feature_{f}"] = weights[f];
            return importance;
        }

        var featureScores = new Tensor<T>(new[] { numFeatures });

        int treeCount = 0;
        foreach (var layer in Layers)
        {
            if (layer is SoftTreeLayer<T> treeLayer)
            {
                var treeImportance = treeLayer.GetFeatureImportance();
                int shared = Math.Min(numFeatures, treeImportance.Length);
                var contribution = Tensor<T>.FromVector(Vector<T>.Wrap(treeImportance, 0, shared));
                if (shared < numFeatures)
                {
                    contribution = Engine.TensorConcatenate(
                        new[] { contribution, new Tensor<T>(new[] { numFeatures - shared }) }, 0);
                }

                featureScores = Engine.TensorAdd(featureScores, contribution);
                treeCount++;
            }
        }

        T[] scores = treeCount > 0
            ? Engine.TensorDivideScalar(featureScores, NumOps.FromDouble(treeCount)).ToArray()
            : Engine.TensorFullLike(featureScores, NumOps.FromDouble(1.0 / numFeatures)).ToArray();

        for (int f = 0; f < numFeatures; f++)
        {
            importance[$"feature_{f}"] = scores[f];
        }

        return importance;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "NODE" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumTrees", _options.NumTrees },
                { "TreeDepth", _options.TreeDepth },
                { "TreeOutputDimension", _options.TreeOutputDimension },
                { "Temperature", _options.Temperature },
                { "EntmaxAlpha", _options.EntmaxAlpha },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>

}
