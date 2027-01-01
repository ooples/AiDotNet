using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Risk;

/// <summary>
/// SAINT (Self-Attention and Intersample Attention Transformer) for tabular data.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SAINT improves on standard transformers for tabular data by paying attention
/// not just to the relationships between columns (features) but also between rows (samples).
/// This allows it to learn from similar examples in the batch, much like a nearest-neighbor approach
/// but fully learnable.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for tabular risk assessment (50 features, binary classification)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputSize: 50, outputSize: 2);
///
/// // Training mode: self-attention over features + intersample attention over rows
/// var model = new SAINT&lt;double&gt;(architecture);
///
/// // Parameterless constructor with default 50-feature regression architecture
/// var defaultModel = new SAINT&lt;double&gt;();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Tabular)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TabularModel)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training", "https://arxiv.org/abs/2106.01342", Year = 2021, Authors = "Gowthami Somepalli, Micah Goldblum, Avi Schwarzschild, C. Bayan Bruss, Tom Goldstein")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.01,
                LearningRate = 0.0001, ReferenceBatchSize = 256,
                Source = "Somepalli et al. 2021, Training: AdamW with beta1 0.9, beta2 0.999, decay 0.01 and a learning rate of 0.0001 with batches of size 256.")]
[TaskVariantOf(typeof(AiDotNet.NeuralNetworks.Tabular.SAINTNetwork<>), "financial risk scoring")]
public partial class SAINT<T> : RiskModelBase<T>
{
    #region Shared Fields

    private readonly SAINTOptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;

    #endregion

    /// <summary>
    /// Initializes a new instance of the SAINT model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when training SAINT from scratch.
    /// SAINT learns both column relationships (features) and row relationships (samples).
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public SAINT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 50,
            outputSize: 1))
    {
    }

    public SAINT(
        NeuralNetworkArchitecture<T> architecture,
        SAINTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            (options ?? DefaultOptionsFor<SAINTOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1,
            lossFunction)
    {
        _options = options ?? DefaultOptionsFor<SAINTOptions<T>>(architecture);
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        // 0 means no clipping, as in the authors' training loop.
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance from ONNX.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you already have a pretrained
    /// SAINT model saved as an ONNX file. This is best for inference.
    /// </para>
    /// </remarks>
    public SAINT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SAINTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            (options ?? DefaultOptionsFor<SAINTOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1)
    {
        _options = options ?? DefaultOptionsFor<SAINTOptions<T>>(architecture);
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        // 0 means no clipping, as in the authors' training loop.
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);

        InitializeLayers();
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for SAINT.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> SAINT combines attention over features and over samples.
    /// This method builds those layers using defaults unless you provide custom layers.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else if (UseNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateSAINTLayers(Architecture, _options.NumFeatures, 1, _options));
        }
    }

    #endregion

    /// <inheritdoc/>
    /// <remarks>
    /// Rows attend to the rows they are predicted with, so a long table is predicted in batches of
    /// <see cref="SAINTOptions{T}.BatchSize"/> rows.
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => UseNativeMode
            ? AiDotNet.NeuralNetworks.Tabular.SaintArchitecture.InBlocks(input, _options.BatchSize, base.PredictCore)
            : base.PredictCore(input);

    /// <summary>
    /// Not available: this network predicts the mean of its target, which is not a risk measure.
    /// </summary>
    /// <param name="input">Unused.</param>
    /// <returns>Nothing; the method always throws.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A risk measure answers "how bad can it get?"; an average prediction doesn't. Use
    /// <see cref="NeuralVaR{T}"/>, which is trained to predict the loss that is exceeded only rarely.
    /// </remarks>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override T CalculateRisk(Tensor<T> input) => throw NoRiskMeasure();

    /// <summary>
    /// Not available, because <see cref="CalculateRisk"/> isn't.
    /// </summary>
    /// <param name="action">Unused.</param>
    /// <param name="riskBudget">Unused.</param>
    /// <returns>Nothing; the method always throws.</returns>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget) => throw NoRiskMeasure();

    private static NotSupportedException NoRiskMeasure() => new(
        "SAINT predicts an expected value by default, which is not a risk measure. "
        + "Use NeuralVaR or NeuralCVaR for a value at risk or an expected shortfall.");

    #region NeuralNetworkBase Overrides

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
