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
/// Neural network model for generating and evaluating stress test scenarios.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Neural Stress Testing learns to predict how a portfolio behaves under
/// extreme market conditions. Unlike traditional stress testing which uses fixed historical scenarios,
/// this model can generate new, plausible crisis scenarios (like a "Deep Fake" market crash)
/// to test portfolio resilience against events that haven't happened yet.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for stress test scenario generation (10 market factors)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 10, outputSize: 1);
///
/// // Training mode: learns to generate plausible extreme market scenarios
/// var model = new NeuralStressTest&lt;double&gt;(architecture);
///
/// // Parameterless constructor with default architecture
/// var defaultModel = new NeuralStressTest&lt;double&gt;();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Machine Learning for Financial Stress Testing", "https://doi.org/10.1016/j.jbankfin.2021.106131")]
public partial class NeuralStressTest<T> : RiskModelBase<T>
{
    #region Shared Fields

    private readonly NeuralStressTestOptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;

    #endregion

    /// <summary>
    /// Initializes a new instance of the NeuralStressTest model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when training a stress test model
    /// from scratch. The model learns to simulate extreme scenarios for your portfolio.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public NeuralStressTest()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            // One impact per stress scenario: the default 10 scenarios (#2147).
            outputSize: 10))
    {
    }

    public NeuralStressTest(
        NeuralNetworkArchitecture<T> architecture,
        NeuralStressTestOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            (options ?? DefaultOptionsFor<NeuralStressTestOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1,
            lossFunction ?? options?.LossFunction)
    {
        _options = options ?? DefaultOptionsFor<NeuralStressTestOptions<T>>(architecture);
        Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _lossFunction = lossFunction ?? _options.LossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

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
    /// <b>For Beginners:</b> Use this when you already have a pretrained stress-test
    /// model saved as an ONNX file and want to run predictions.
    /// </para>
    /// </remarks>
    public NeuralStressTest(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NeuralStressTestOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            (options ?? DefaultOptionsFor<NeuralStressTestOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1)
    {
        _options = options ?? DefaultOptionsFor<NeuralStressTestOptions<T>>(architecture);
        Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _lossFunction = lossFunction ?? _options.LossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for NeuralStressTest.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up the default layers that generate or
    /// evaluate multiple stress scenarios. If you provided custom layers, those
    /// are used instead.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultNeuralStressTestLayers(
                _options.NumFeatures,
                _options.HiddenDimension,
                _options.NumScenarios,
                _options.DropoutRate));
        }
    }

    #endregion

    /// <summary>
    /// Calculates aggregate risk across generated stress scenarios.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The model outputs multiple "bad day" scenarios.
    /// This method averages the size of those losses into one risk score.
    /// </para>
    /// </remarks>
    public override T CalculateRisk(Tensor<T> input)
    {
        var scenarios = Predict(input);
        // Average loss across scenarios
        T sum = scenarios.Length == 0 ? NumOps.Zero : Engine.TensorSum(Engine.TensorAbs(scenarios));
        return NumOps.Divide(sum, NumOps.FromDouble(scenarios.Length));
    }

    /// <summary>
    /// Adjusts action based on stress test results.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If the stress-test risk is too high, this scales
    /// the action down so it stays within the allowed budget.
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

    /// <summary>
    /// Evaluates the market state under each supplied stress scenario.
    /// </summary>
    /// <param name="input">Market state, shape [features] or [1, features].</param>
    /// <param name="stressScenarios">Scenario shocks, shape [scenarios, features] (or [features] for one scenario): each
    /// row is added to the market state.</param>
    /// <returns>The model's risk under each scenario, shape [scenarios]: the mean absolute predicted impact
    /// (<see cref="CalculateRisk"/>) of the shocked state.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each scenario is a "what if" shift of the market inputs (for example, every equity
    /// feature down 20%). The network predicts the impacts of the shifted state, and the result holds one risk
    /// number per scenario, so a harsher scenario gives a different answer. The scenarios used to be ignored, so
    /// mild and extreme scenarios returned the same output.
    /// </para>
    /// </remarks>
    public override Tensor<T> StressTest(Tensor<T> input, Tensor<T> stressScenarios)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (stressScenarios is null) throw new ArgumentNullException(nameof(stressScenarios));

        int features = input.Length;
        if (input.Rank > 1 && input.Shape[0] != 1)
        {
            throw new ArgumentException(
                $"StressTest takes one market state ([features] or [1, features]); got shape [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        }

        var scenarios = stressScenarios.Rank == 1
            ? stressScenarios.Reshape(new[] { 1, stressScenarios.Length })
            : stressScenarios;
        if (scenarios.Rank != 2 || scenarios.Shape[1] != features)
        {
            throw new ArgumentException(
                $"Stress scenarios must have shape [scenarios, {features}] (one shock per market feature).",
                nameof(stressScenarios));
        }

        int count = scenarios.Shape[0];
        var state = input.Reshape(new[] { 1, features });
        var shocked = Engine.TensorAdd(scenarios, Engine.TensorBroadcastTo(state, new[] { count, features }));
        var impacts = Predict(shocked);
        int perScenario = impacts.Length / count;
        var rows = impacts.Reshape(new[] { count, perScenario });
        return Engine.TensorDivideScalar(Engine.ReduceSum(Engine.TensorAbs(rows), new[] { 1 }, false),
            NumOps.FromDouble(perScenario));
    }

    #region NeuralNetworkBase Overrides

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
