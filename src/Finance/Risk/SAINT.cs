using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Risk;

/// <summary>
/// Predicts a value at risk from a table with the layers of <see cref="NeuralNetworks.Tabular.SAINTNetwork{T}"/>, which
/// compares the columns of a row and the rows of a batch.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>Targets are losses: positive for a loss, negative for a gain. See <see cref="QuantileRiskModelBase{T}"/>.</para>
/// <para>
/// By default the prediction for a row depends on the rows it is passed in with, so <c>CalculateRisk</c> of a single row can
/// differ from <c>Predict</c> on many. Set <c>Network.Attention</c> to <see cref="TabularAttention.Columns"/> to predict every
/// row on its own.
/// </para>
/// <para>
/// <b>For Beginners:</b> The model can look at similar cases while it judges one. The prediction is a limit that the loss
/// should stay below in most cases.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Ten columns, of which the last two are categorical: 11 sectors and 7 ratings. One loss per row.
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 10, outputSize: 1);
/// var options = new SAINTRiskOptions&lt;double&gt; { NumFeatures = 10, ConfidenceLevel = 0.99 };
/// options.Network.CategoricalCardinalities = new[] { 11, 7 };
/// var model = new SAINT&lt;double&gt;(architecture, options);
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
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TabularModel)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training", "https://arxiv.org/abs/2106.01342", Year = 2021, Authors = "Gowthami Somepalli, Micah Goldblum, Avi Schwarzschild, C. Bayan Bruss, Tom Goldstein")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.01,
                LearningRate = 0.0001, ReferenceBatchSize = 256,
                Source = "Somepalli et al. 2021, Training: AdamW with beta1 0.9, beta2 0.999, decay 0.01 and a learning rate of 0.0001 with batches of size 256.")]
[TaskVariantOf(typeof(AiDotNet.NeuralNetworks.Tabular.SAINTNetwork<>), "financial risk scoring")]
public partial class SAINT<T> : QuantileRiskModelBase<T>
{
    private readonly SAINTRiskOptions<T> _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>Initializes a model for ten numeric features and one loss.</summary>
    public SAINT()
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
    /// <param name="optimizer">The optimizer, or null for AdamW with the rate and weight decay of the network's settings.</param>
    public SAINT(
        NeuralNetworkArchitecture<T> architecture,
        SAINTRiskOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ??= DefaultOptionsFor<SAINTRiskOptions<T>>(architecture))
    {
        _options = options;
        InitializeLayers();
        _optimizer = optimizer ?? CreateAdamW();
        base.SetBaseTrainOptimizer(_optimizer);
    }

    /// <summary>Initializes a model from an ONNX file, whose network must predict the same quantile.</summary>
    /// <param name="architecture">The number of features and outputs.</param>
    /// <param name="onnxModelPath">The path of the file.</param>
    /// <param name="options">The settings, or null for the defaults with the architecture's number of features.</param>
    public SAINT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SAINTRiskOptions<T>? options = null)
        : base(architecture, onnxModelPath, options ??= DefaultOptionsFor<SAINTRiskOptions<T>>(architecture))
    {
        _options = options;
        InitializeLayers();
        _optimizer = CreateAdamW();
        base.SetBaseTrainOptimizer(_optimizer);
    }

    private AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateAdamW()
        => new(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.Network.LearningRate,
            WeightDecay = _options.Network.WeightDecay,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });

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
            Layers.AddRange(LayerHelper<T>.CreateDefaultSAINTLayers(NetworkArchitecture(), _options.Network));
        }
    }
}
