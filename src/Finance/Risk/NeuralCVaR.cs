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
/// A neural network model for estimating Conditional Value at Risk (CVaR), also known as Expected Shortfall.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> CVaR (Conditional Value at Risk) answers the question: "If things get really bad (worse than VaR),
/// how much will I lose on average?"
///
/// While VaR (Value at Risk) gives you a threshold (e.g., "I'm 95% sure I won't lose more than $100"),
/// CVaR tells you the average loss in that remaining 5% of worst-case scenarios (e.g., "$150").
///
/// This model uses a neural network to predict this value based on market conditions. It's often considered
/// a better risk measure than VaR because it accounts for the magnitude of extreme losses ("fat tails").
/// </para>
/// <para>
/// The network has two heads, the conditional VaR and the conditional expected shortfall of the loss target, trained
/// jointly (see <see cref="DefineTrainingObjectives"/>). <c>Predict</c> returns the
/// expected-shortfall head, one value per row, so the architecture's output size is 1.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for CVaR estimation (10 risk factors, single CVaR output)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 10, outputSize: 1);
///
/// // Training mode: neural network learns expected shortfall from market data
/// var model = new NeuralCVaR&lt;double&gt;(architecture);
///
/// // Parameterless constructor with default 10-feature, single-output architecture
/// var defaultModel = new NeuralCVaR&lt;double&gt;();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Optimization of Conditional Value-at-Risk", "https://doi.org/10.21314/JOR.2000.038", Year = 2000, Authors = "R. Tyrrell Rockafellar and Stanislav Uryasev")]
[ResearchPaper("Statistical Learning of Value-at-Risk and Expected Shortfall", "https://doi.org/10.1111/mafi.70000", Year = 2026, Authors = "Barrera, Crépey, Gobet, Nguyen, and Saadeddine")]
public partial class NeuralCVaR<T> : RiskModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Shared Fields

    private readonly NeuralCVaROptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>The loss the ES head regresses its Rockafellar-Uryasev target with (squared error by default).</summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>Pinball loss at the confidence level: the VaR head's objective.</summary>
    private readonly QuantileLoss<T> _quantileLoss;

    /// <summary>The network's two heads: column 0 is VaR, column 1 is expected shortfall (CVaR).</summary>
    private const int HeadCount = 2;

    #endregion

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public NeuralCVaR()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Initializes a new instance of the NeuralCVaR model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">The loss the expected-shortfall head regresses its Rockafellar-Uryasev target with
    /// (squared error when null). The VaR head always trains on the pinball loss at the confidence level.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when training a NeuralCVaR model from scratch.
    /// It sets up a small feed-forward network that predicts expected shortfall.
    /// </para>
    /// </remarks>
    public NeuralCVaR(
        NeuralNetworkArchitecture<T> architecture,
        NeuralCVaROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            (options ?? DefaultOptionsFor<NeuralCVaROptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1,
            lossFunction)
    {
        _options = options ?? DefaultOptionsFor<NeuralCVaROptions<T>>(architecture);
        _options.Validate();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _quantileLoss = new QuantileLoss<T>(_confidenceLevel);
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of the NeuralCVaR model from a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">The loss the expected-shortfall head regresses its Rockafellar-Uryasev target with
    /// (squared error when null). The VaR head always trains on the pinball loss at the confidence level.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when you already have a pretrained NeuralCVaR
    /// model in ONNX format and want to run predictions.
    /// </para>
    /// </remarks>
    public NeuralCVaR(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NeuralCVaROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            (options ?? DefaultOptionsFor<NeuralCVaROptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1)
    {
        _options = options ?? DefaultOptionsFor<NeuralCVaROptions<T>>(architecture);
        _options.Validate();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _quantileLoss = new QuantileLoss<T>(_confidenceLevel);
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for NeuralCVaR.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This builds a simple feed-forward network that maps
    /// input features to a single CVaR risk number. If you provided custom layers,
    /// those are used instead.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultLayers(
                Architecture,
                _options.HiddenLayers,
                _options.HiddenDimension,
                HeadCount));
        }
    }

    #endregion

    /// <summary>
    /// Calculates the Conditional Value at Risk for the given input.
    /// </summary>
    /// <param name="input">Input tensor representing market conditions.</param>
    /// <returns>The estimated CVaR (expected shortfall) of the loss, with its sign.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method asks the neural network: "Given these market conditions,
    /// what is the average loss in the worst-case scenarios?"
    /// A positive number is an expected loss; a negative one means even the worst cases are expected to gain.
    /// </para>
    /// </remarks>
    public override T CalculateRisk(Tensor<T> input)
    {
        var prediction = Predict(input);
        return prediction.Data.Span[0];
    }

    /// <summary>
    /// Adjusts a proposed action to satisfy CVaR constraints.
    /// </summary>
    /// <param name="action">The proposed trading action.</param>
    /// <param name="riskBudget">The maximum allowable CVaR.</param>
    /// <returns>The risk-adjusted action.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If the predicted risk (CVaR) of an action is too high,
    /// this method scales down the action (e.g., reduces position size) until the
    /// risk is within your budget.
    /// </para>
    /// </remarks>
    public override Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget)
    {
        // Scaling assumes the risk is positively homogeneous in the position size, as expected shortfall is.
        var currentRisk = CalculateRisk(action);

        if (NumOps.GreaterThan(currentRisk, riskBudget) && NumOps.GreaterThan(currentRisk, NumOps.Zero))
        {
            var ratio = NumOps.Divide(riskBudget, currentRisk);
            return action.Multiply(ratio);
        }

        return action;
    }

    /// <summary>
    /// The network's VaR head for the portfolio's recent returns.
    /// </summary>
    /// <param name="portfolioReturns">Return history, shape [samples, assets], oldest first.</param>
    /// <param name="weights">Portfolio weights, one per asset.</param>
    /// <returns>The conditional VaR of the next-period portfolio loss.</returns>
    /// <remarks>
    /// <para>
    /// The model conditions on the trailing <see cref="FinancialModelBase{T}.NumFeatures"/> portfolio returns
    /// Σ_i w_i·r_(t,i) (oldest first), so it must be trained on windows of past portfolio returns against the
    /// next-period loss. The VaR is the network's own quantile head, trained jointly with the shortfall head.
    /// </para>
    /// </remarks>
    public override T CalculateVaR(Tensor<T> portfolioReturns, Tensor<T> weights)
        => PredictHeads(TrailingPortfolioWindow(portfolioReturns, weights)).Data.Span[0];

    /// <summary>
    /// The network's expected-shortfall head for the portfolio's recent returns.
    /// </summary>
    /// <param name="portfolioReturns">Return history, shape [samples, assets], oldest first.</param>
    /// <param name="weights">Portfolio weights, one per asset.</param>
    /// <returns>The conditional CVaR of the next-period portfolio loss.</returns>
    /// <remarks>The conditioning input is the one <see cref="CalculateVaR"/> describes.</remarks>
    public override T CalculateCVaR(Tensor<T> portfolioReturns, Tensor<T> weights)
        => PredictHeads(TrailingPortfolioWindow(portfolioReturns, weights)).Data.Span[1];

    /// <summary>
    /// The probability that the next-period portfolio loss exceeds <paramref name="lossThreshold"/>, from the
    /// return history.
    /// </summary>
    /// <remarks>
    /// The two heads fix one point of the conditional loss distribution (its α-quantile) and the mean beyond it; they
    /// do not identify the probability of exceeding an arbitrary threshold. This is the empirical exceedance frequency
    /// of the base class, not a network estimate.
    /// </remarks>
    public override T EstimateExceedanceProbability(Tensor<T> portfolioReturns, Tensor<T> weights, T lossThreshold)
        => base.EstimateExceedanceProbability(portfolioReturns, weights, lossThreshold);

    /// <summary>
    /// Both heads, [batch, 2] (VaR, expected shortfall), in inference mode.
    /// </summary>
    private Tensor<T> PredictHeads(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var heads = InInferenceMode(() => UseNativeMode ? ForwardHeads(input) : ForecastOnnx(input));
        RequireTwoHeads(heads);
        return heads;
    }

    /// <summary>The layer stack's raw output: the VaR and expected-shortfall heads.</summary>
    private Tensor<T> ForwardHeads(Tensor<T> input)
    {
        var current = input;
        foreach (var layer in Layers) current = layer.Forward(current);
        RequireTwoHeads(current);
        return current;
    }

    private static void RequireTwoHeads(Tensor<T> heads)
    {
        if (heads.Rank == 0 || heads.Shape[heads.Rank - 1] != HeadCount)
            throw new InvalidOperationException(
                "NeuralCVaR's network must end in two outputs per row, the VaR head and the expected-shortfall head; " +
                $"it produced shape [{string.Join(", ", heads.Shape.ToArray())}].");
    }

    /// <inheritdoc/>
    /// <remarks>The prediction is the expected-shortfall head; the VaR head is read by <see cref="CalculateVaR"/>.</remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
        => RiskHead(ForwardHeads(input), 1);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// The joint VaR / expected-shortfall objective of Barrera et al. (2026), built on the Rockafellar-Uryasev (2000)
    /// representation ES_α = VaR_α + E[(L − VaR_α)⁺] / (1 − α):
    /// </para>
    /// <code>loss = mean ρ_α(L − v(x)) + mean ℓ(e(x), sg[v(x)] + (L − sg[v(x)])⁺ / (1 − α))</code>
    /// <para>
    /// ρ_α is the pinball loss, so the VaR head v converges to the conditional α-quantile; ℓ is the configured loss
    /// (squared error by default) and sg stops the gradient, so the ES head e regresses the Rockafellar-Uryasev
    /// variable, whose conditional mean at the true quantile is the conditional expected shortfall. Mean squared error
    /// on the loss itself, the previous objective, learns E[L | x] instead.
    /// </para>
    /// <para>
    /// Each call holds out <see cref="NeuralCVaROptions{T}.ValidationFraction"/> of its rows, evenly spaced, takes one
    /// optimizer step on the rest, and keeps as the model's parameters whichever of the best iterate so far and the new
    /// one has the lower joint loss on the held-out rows. The optimizer itself continues from its own iterate, so this
    /// is best-iterate selection (early stopping with the best weights restored), not a restart. The selection guards
    /// against the network fitting individual training rows: the VaR head can raise its quantile on the few rows in
    /// the tail, which shrinks the Rockafellar-Uryasev target there and drags the expected-shortfall head below the
    /// conditional expected shortfall. That selection is this library's guard; Barrera et al. regularize with a
    /// squared-norm penalty instead (Algorithm 2) and score on an independent test sample.
    /// </para>
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!UseNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        int rows = input.Rank > 0 ? input.Shape[0] : 0;
        int heldOut = (int)Math.Floor(rows * _options.ValidationFraction);
        if (heldOut < 1 || heldOut >= rows || target.Length != rows)
        {
            // Too few rows to hold any out: one plain step on the joint objective, and no selection.
            _trajectoryParameters = null;
            _bestParameters = null;
            StepOnJointObjective(input, target);
            return true;
        }

        var (trainRows, validationRows) = SplitRows(rows, heldOut);
        var trainInput = Engine.TensorIndexSelect(input, trainRows, 0);
        var trainTarget = Engine.TensorIndexSelect(target, trainRows, 0);
        var validationInput = Engine.TensorIndexSelect(input, validationRows, 0);
        var validationTarget = Engine.TensorIndexSelect(target, validationRows, 0);

        // The optimizer steps from its own iterate, not from the best one the model currently exposes.
        var current = GetParameters();
        var trajectory = _trajectoryParameters is { } kept && kept.Length == current.Length ? kept : current;
        var best = _bestParameters is { } saved && saved.Length == current.Length ? saved : current;
        UpdateParameters(trajectory);
        StepOnJointObjective(trainInput, trainTarget);
        var stepped = GetParameters();
        _trajectoryParameters = stepped;

        // Both candidates are scored on this call's held-out rows, so the comparison never spans different data.
        double steppedLoss = ValidationLoss(validationInput, validationTarget);
        UpdateParameters(best);
        double bestLoss = ValidationLoss(validationInput, validationTarget);
        if (IsFinite(steppedLoss) && (!IsFinite(bestLoss) || steppedLoss <= bestLoss))
        {
            _bestParameters = stepped;
            UpdateParameters(stepped);
        }
        else
        {
            _bestParameters = best;
        }

        return true;
    }

    /// <summary>The optimizer's own iterate, which may differ from the best one the model exposes.</summary>
    [Scratch]
    private Vector<T>? _trajectoryParameters;

    /// <summary>The iterate with the lowest held-out joint loss so far.</summary>
    [Scratch]
    private Vector<T>? _bestParameters;

    private void StepOnJointObjective(Tensor<T> input, Tensor<T> target)
    {
        SetTrainingMode(true);
        TrainDeclaredObjective(new Training.TrainingObjective<T>(
            new[] { input, target },
            data => JointLoss(data[0], data[1]))
        { Optimizer = _optimizer });
    }

    /// <summary>
    /// Splits rows 0..n-1 into training rows and <paramref name="heldOut"/> evenly spaced validation rows: row i is held
    /// out when floor((i + 1) * heldOut / n) exceeds floor(i * heldOut / n).
    /// </summary>
    private static (Tensor<int> Train, Tensor<int> Validation) SplitRows(int rows, int heldOut)
    {
        var train = new int[rows - heldOut];
        var validation = new int[heldOut];
        int t = 0, v = 0;
        for (int i = 0; i < rows; i++)
        {
            bool held = (long)(i + 1) * heldOut / rows > (long)i * heldOut / rows;
            if (held) validation[v++] = i;
            else train[t++] = i;
        }

        return (new Tensor<int>(train, new[] { train.Length }), new Tensor<int>(validation, new[] { validation.Length }));
    }

    private double ValidationLoss(Tensor<T> input, Tensor<T> target)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var heads = InInferenceMode(() => ForwardHeads(input));
            return NumOps.ToDouble(JointQuantileShortfallLoss(heads, target, _quantileLoss, _lossFunction).GetFlat(0));
        }
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>Supervised: the heads train on the observed losses.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>
    /// The joint quantile and expected-shortfall loss the model trains on. Predict returns the expected-shortfall head,
    /// which estimates a tail mean of the loss, not the loss itself, so its squared error against the losses is not
    /// what training lowers.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => NumOps.FromDouble(ValidationLoss(input, target));

    private Tensor<T> JointLoss(Tensor<T> input, Tensor<T> target)
        => JointQuantileShortfallLoss(ForwardHeads(input), target, _quantileLoss, _lossFunction);

    #region NeuralNetworkBase Overrides

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
