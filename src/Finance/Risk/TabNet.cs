using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Models.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Risk;

/// <summary>
/// TabNet model for tabular data learning, combining tree-based interpretability with deep learning performance.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> TabNet is designed specifically for data that comes in tables (rows and columns),
/// like spreadsheets or databases. Traditional neural networks struggle with this kind of data compared to
/// decision trees (like XGBoost). TabNet tries to get the best of both worlds: the accuracy of trees
/// and the end-to-end learning of neural networks.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for tabular risk prediction (50 features, single risk score)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 50, outputSize: 1);
///
/// // Training mode: attentive feature selection with sequential decision steps
/// var model = new TabNet&lt;double&gt;(architecture);
///
/// // Parameterless constructor with default 50-feature regression architecture
/// var defaultModel = new TabNet&lt;double&gt;();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Tabular)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.TabularModel)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabNet: Attentive Interpretable Tabular Learning", "https://arxiv.org/abs/1908.07442", Year = 2021, Authors = "Sercan O. Arik, Tomas Pfister")]
[TaskVariantOf(typeof(AiDotNet.NeuralNetworks.Tabular.TabNetNetwork<>), "financial risk scoring")]
public partial class TabNet<T> : RiskModelBase<T>
{
    #region Shared Fields

    private readonly TabNetOptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;

    #endregion

    /// <summary>
    /// Initializes a new instance of the TabNet model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you want to TRAIN TabNet from scratch.
    /// You provide a network blueprint (<paramref name="architecture"/>) and a set of options
    /// that describe how TabNet should behave (like how wide the hidden layers are and how
    /// many decision steps it takes).
    /// </para>
    /// <para>
    /// In simple terms, this sets up a TabNet model that can learn from your data:
    /// <list type="number">
    /// <item>Create the default TabNet layers (if you didn’t provide your own)</item>
    /// <item>Attach an optimizer so the model can update its weights</item>
    /// <item>Attach a loss function so the model knows how "wrong" it is</item>
    /// </list>
    /// </para>
    /// <para>
    /// If you already have custom layers in the architecture, those layers are used instead.
    /// This keeps the model flexible while still following the golden pattern.
    /// </para>
    /// </remarks>
    private const int DefaultInputSize = 50;
    private const int DefaultOutputSize = 1;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabNet()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: DefaultInputSize,
            outputSize: DefaultOutputSize),
            new TabNetOptions<T>
            {
                NumFeatures = DefaultInputSize
            })
    {
    }

    public TabNet(
        NeuralNetworkArchitecture<T> architecture,
        TabNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            (options ?? DefaultOptionsFor<TabNetOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1,
            lossFunction)
    {
        _options = options ?? DefaultOptionsFor<TabNetOptions<T>>(architecture);
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? CreatePaperOptimizer();

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of the TabNet model from a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you ALREADY have a trained TabNet
    /// model saved as an ONNX file. ONNX is a standard file format that lets you load
    /// pretrained models quickly for inference (predictions).
    /// </para>
    /// <para>
    /// This mode is meant for running predictions, not training. The model weights are
    /// loaded from the ONNX file, and the architecture + options are used to keep input
    /// and output shapes consistent with the training setup.
    /// </para>
    /// <para>
    /// If you want to train a model, use the other constructor instead.
    /// </para>
    /// </remarks>
    public TabNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TabNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            (options ?? DefaultOptionsFor<TabNetOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1)
    {
        _options = options ?? DefaultOptionsFor<TabNetOptions<T>>(architecture);
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? CreatePaperOptimizer();

        InitializeLayers();
    }

    /// <summary>
    /// The optimizer TabNet trains with when the caller supplies none: Adam at <see cref="TabNetOptions{T}.LearningRate"/>,
    /// decayed by <see cref="TabNetOptions{T}.LearningRateDecayRate"/> every
    /// <see cref="TabNetOptions{T}.LearningRateDecaySteps"/> optimizer steps (Arik &amp; Pfister 2019).
    /// </summary>
    /// <remarks>
    /// This used to be <c>new AdamOptimizer(this)</c> with no options, which trained on the library defaults
    /// (learning rate 1e-3, no schedule) rather than the paper's recipe. The decay counts iterations, as the paper
    /// does, so the scheduler steps per batch.
    /// </remarks>
    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer() =>
        new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            LearningRateScheduler = new AiDotNet.LearningRateSchedulers.StepLRScheduler(
                _options.LearningRate, _options.LearningRateDecaySteps, _options.LearningRateDecayRate),
            SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
        });

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TabNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method builds the "assembly line" of TabNet.
    /// TabNet works by repeatedly selecting which features matter most, step by step.
    /// That’s why it uses multiple decision steps instead of a single monolithic layer.
    /// </para>
    /// <para>
    /// The default setup creates:
    /// <list type="number">
    /// <item><b>Feature Transformer:</b> Turns raw feature values into richer hidden representations.</item>
    /// <item><b>Decision Steps:</b> Repeats the "feature selection + processing" cycle to refine the answer.</item>
    /// <item><b>Output Layer:</b> Produces the final risk score.</item>
    /// </list>
    /// </para>
    /// <para>
    /// If you already supplied layers in the architecture, this method just uses them
    /// and validates they are compatible.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabNetLayers(
                Architecture,
                numFeatures: _options.NumFeatures,
                numClasses: 1,
                options: _options));
        }
    }

    #endregion

    /// <summary>
    /// Calculates risk using the TabNet model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Risk metric.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method runs the model forward and turns its output
    /// into a single "risk number." Higher values mean more risk. The absolute value
    /// is used so the score is always positive and easier to interpret.
    /// </para>
    /// <para>
    /// TabNet is especially useful here because it focuses on the most important
    /// columns in your data (for example, leverage ratios or volatility measures),
    /// which makes the risk estimate more interpretable than a generic black box.
    /// </para>
    /// </remarks>
    public override T CalculateRisk(Tensor<T> input)
    {
        var prediction = Predict(input);
        return NumOps.Abs(prediction.ToVector()[0]);
    }

    /// <summary>
    /// Adjusts action for risk.
    /// </summary>
    /// <param name="action">Proposed action.</param>
    /// <param name="riskBudget">Risk budget.</param>
    /// <returns>Adjusted action.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Think of this like a safety governor on a car engine.
    /// If the model predicts that the action is too risky (above the budget),
    /// this method scales the action down to stay within limits.
    /// </para>
    /// <para>
    /// Example: If the budget is "risk = 1.0" but the prediction says the action
    /// has risk "2.0", the action is scaled by 1.0 / 2.0 = 0.5.
    /// This keeps your system from taking oversized or dangerous positions.
    /// </para>
    /// </remarks>
    public override Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget)
    {
        var risk = CalculateRisk(action);
        if (NumOps.GreaterThan(risk, riskBudget))
        {
            return action.Multiply(NumOps.Divide(riskBudget, risk));
        }
        return action;
    }

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Trains with the paper's optimizer (Adam with step decay, Arik &amp; Pfister 2019) or the one the caller passed.
    /// </summary>
    /// <remarks>
    /// The constructors built this optimizer, but nothing handed it to the training step, so every <c>Train</c> call ran
    /// on the base network's fallback optimizer and a caller's optimizer was silently ignored.
    /// </remarks>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc />
    /// <remarks>
    /// TabNet's objective is the task loss plus <c>SparsityCoefficient * L_sparse</c>, the decision masks' entropy averaged
    /// over the batch and the steps (Arik and Pfister 2021, sec. 3; lambda_sparse = 1e-3 by default). The encoder
    /// produces the term on the tape during the training forward.
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss() =>
        AiDotNet.NeuralNetworks.Tabular.TabNetNetwork<T>.WeightedSparsityLoss(Layers, _options.SparsityCoefficient, Engine);

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
