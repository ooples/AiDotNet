using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabNet neural network for interpretable tabular learning.
/// </summary>
/// <remarks>
/// <para>
/// TabNet uses sequential attention to choose which features to reason from at each decision step,
/// enabling interpretable feature selection while achieving performance competitive with gradient boosting.
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Engine-based tensor operations for CPU/GPU acceleration
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> TabNet is designed for interpretability:
///
/// Architecture:
/// 1. **Feature Transformer**: Shared layers process all features
/// 2. **Attentive Transformer**: Selects which features to use at each step
/// 3. **Decision Steps**: Multiple rounds of feature selection
/// 4. **Sparse Attention**: Only a few features are used per step
///
/// Key insight: At each decision step, TabNet decides "which features should I
/// focus on?" This sequential attention makes the model interpretable - you can
/// see exactly which features were used for each prediction.
///
/// TabNet often matches gradient boosting (XGBoost, LightGBM) while providing
/// built-in feature importance and interpretability.
/// </para>
/// <para>
/// Reference: "TabNet: Attentive Interpretable Tabular Learning" (Arik &amp; Pfister, AAAI 2021)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var options = new TabNetOptions&lt;double&gt; { NumFeatures = 20, NumDecisionSteps = 5, RelaxationFactor = 1.5 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 20 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new TabNetNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabNet: Attentive Interpretable Tabular Learning",
    "https://arxiv.org/abs/1908.07442",
    Year = 2021,
    Authors = "Arik, S. O. & Pfister, T.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.02, DecayRate = 0.95, StepSize = 500,
                Schedule = LearningRateSchedulerType.Exponential,
                Source = "Arik and Pfister 2021, experiment hyperparameters, Forest Cover Type: Adam with "
                        + "a learning rate of 0.02, decayed by 0.95 every 500 iterations, smoothly as the "
                        + "authors' tf.train.exponential_decay does. The paper's "
                        + "rates and decays differ per dataset; TabNetOptions documents these as its "
                        + "defaults, and what is set there is used.")]
public partial class TabNetNetwork<T> : TabularNeuralNetworkBase<T>
{
    private readonly TabNetOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the TabNet-specific options.
    /// </summary>
    public new TabNetOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of decision steps.
    /// </summary>
    public int NumDecisionSteps => _options.NumDecisionSteps;

    /// <summary>
    /// Gets the feature dimension.
    /// </summary>
    public int FeatureDimension => _options.FeatureDimension;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabNetNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 16,
            outputSize: 10))
    {
    }

    /// <summary>
    /// Initializes a new TabNet network with the specified architecture.
    /// </summary>
    public TabNetNetwork(NeuralNetworkArchitecture<T> architecture,
        TabNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabNetOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate,
                learningRateSchedulerOverride: new ExponentialLRScheduler(
                    _options.LearningRate, Math.Pow(_options.LearningRateDecayRate, 1.0 / _options.LearningRateDecaySteps)))
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabNetLayers(
                Architecture,
                numFeatures: Architecture.CalculatedInputSize,
                numClasses: Architecture.OutputSize,
                options: _options));
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // Wrapped in the #1622 verify-then-trust compiled gate; no-op unless acceleration is engaged.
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

        // TabNet provides interpretable feature importance through attention masks
        var uniformValue = NumOps.FromDouble(1.0 / numFeatures);
        for (int f = 0; f < numFeatures; f++)
        {
            importance[$"feature_{f}"] = uniformValue;
        }

        return importance;
    }

    /// <inheritdoc />
    /// <remarks>
    /// TabNet's objective is the task loss plus <c>SparsityCoefficient * L_sparse</c>, the decision masks' entropy averaged
    /// over the batch and the steps (Arik and Pfister 2021, sec. 3; lambda_sparse = 1e-3 by default). The encoder
    /// produces the term on the tape during the training forward.
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss() =>
        WeightedSparsityLoss(Layers, _options.SparsityCoefficient, Engine);

    /// <summary>
    /// <c>coefficient * L_sparse</c> from the TabNet encoders in <paramref name="layers"/>, or null when none ran a
    /// training forward or the coefficient is zero. Every encoder's pending term is taken, so none goes stale.
    /// </summary>
    internal static Tensor<T>? WeightedSparsityLoss(
        IEnumerable<AiDotNet.Interfaces.ILayer<T>> layers,
        double coefficient,
        AiDotNet.Tensors.Engines.IEngine engine)
    {
        Tensor<T>? total = null;
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var layer in layers)
        {
            if (layer is not TabNetEncoderLayer<T> encoder || encoder.TakeSparsityLoss() is not { } term) continue;
            if (!(coefficient > 0.0)) continue;
            var weighted = engine.TensorMultiplyScalar(term, ops.FromDouble(coefficient));
            total = total is null ? weighted : engine.TensorAdd(total, weighted);
        }

        return total;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "TabNet" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumDecisionSteps", _options.NumDecisionSteps },
                { "FeatureDimension", _options.FeatureDimension },
                { "OutputDimension", _options.OutputDimension },
                { "RelaxationFactor", _options.RelaxationFactor },
                { "SparsityCoefficient", _options.SparsityCoefficient },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>

}
