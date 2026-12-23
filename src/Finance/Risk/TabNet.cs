using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Risk;

/// <summary>
/// Predicts a value at risk from a table with the layers of <see cref="NeuralNetworks.Tabular.TabNetNetwork{T}"/>, which uses a
/// few columns in each of several steps.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>Targets are losses: positive for a loss, negative for a gain. See <see cref="QuantileRiskModelBase{T}"/>.</para>
/// <para>
/// <b>For Beginners:</b> The model learns by itself which columns to look at. The prediction is a limit that the loss should stay
/// below in most cases.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Ten columns, of which the last two are categorical: 11 sectors and 7 ratings. One loss per row.
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 10, outputSize: 1);
/// var options = new TabNetRiskOptions&lt;double&gt; { NumFeatures = 10, ConfidenceLevel = 0.99 };
/// options.Network.CategoricalCardinalities = new[] { 11, 7 };
/// var model = new TabNet&lt;double&gt;(architecture, options);
/// await new AiModelBuilder&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;()
///     .ConfigureModel(model)
///     .ConfigureDataLoader(DataLoaders.FromTensors(features, losses))
///     .BuildAsync();
/// var check = model.BacktestCoverage(laterFeatures, laterLosses);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Tabular)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.TabularModel)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabNet: Attentive Interpretable Tabular Learning", "https://arxiv.org/abs/1908.07442", Year = 2021, Authors = "Sercan O. Arik, Tomas Pfister")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.02, DecayRate = 0.95, StepSize = 500, ReferenceBatchSize = 16384,
                Schedule = LearningRateSchedulerType.Exponential,
                Source = "Arik and Pfister 2021, Appendix, Forest Cover Type: Adam with a learning rate of 0.02, decayed by 0.95 "
                        + "every 500 iterations with an exponential decay, and batches of 16384.")]
[TaskVariantOf(typeof(AiDotNet.NeuralNetworks.Tabular.TabNetNetwork<>), "financial risk scoring")]
public partial class TabNet<T> : QuantileRiskModelBase<T>
{
    private readonly TabNetRiskOptions<T> _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>Initializes a model for ten numeric features and one loss.</summary>
    public TabNet()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 1))
    {
    }

    /// <summary>Initializes a model that is trained here.</summary>
    /// <param name="architecture">The number of features and outputs.</param>
    /// <param name="options">The settings, or null for the defaults with the architecture's number of features.</param>
    /// <param name="optimizer">The optimizer, or null for Adam with the learning rate and its decay of the network's settings.</param>
    public TabNet(
        NeuralNetworkArchitecture<T> architecture,
        TabNetRiskOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ??= DefaultOptionsFor<TabNetRiskOptions<T>>(architecture))
    {
        _options = options;
        InitializeLayers();
        _optimizer = optimizer ?? CreateAdam();
        base.SetBaseTrainOptimizer(_optimizer);
    }

    /// <summary>Initializes a model from an ONNX file, whose network must predict the same quantile.</summary>
    /// <param name="architecture">The number of features and outputs.</param>
    /// <param name="onnxModelPath">The path of the file.</param>
    /// <param name="options">The settings, or null for the defaults with the architecture's number of features.</param>
    public TabNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TabNetRiskOptions<T>? options = null)
        : base(architecture, onnxModelPath, options ??= DefaultOptionsFor<TabNetRiskOptions<T>>(architecture))
    {
        _options = options;
        InitializeLayers();
        _optimizer = CreateAdam();
        base.SetBaseTrainOptimizer(_optimizer);
    }

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreateAdam()
        => new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.Network.LearningRate,
            LearningRateScheduler = _options.Network.CreateSchedule(),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });

    /// <inheritdoc/>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
        => NeuralNetworks.Tabular.TabNetNetwork<T>.WeightedSparsityLoss(Layers, _options.Network.SparsityCoefficient, Engine);

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else if (UseNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabNetLayers(NetworkArchitecture(), _options.Network));
        }
    }
}
