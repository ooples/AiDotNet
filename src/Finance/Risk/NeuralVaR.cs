using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Risk;

/// <summary>
/// Neural Value-at-Risk (VaR) model for non-linear market risk assessment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// NeuralVaR uses deep neural networks to estimate the potential loss of a portfolio
/// under various market conditions, accounting for complex non-linear dependencies.
/// </para>
/// <para><b>For Beginners:</b> Value-at-Risk (VaR) is a way to answer the question:
/// "What is the most I could lose on this investment tomorrow with 95% confidence?"
/// Traditional methods often assume simple patterns, but this AI model "learns"
/// from historical market crashes and complex trends to give a more realistic
/// estimate of risk.
/// </para>
/// <para>
/// Reference: Barrera et al., "Statistical Learning of Value-at-Risk and Expected Shortfall", 2026.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for Value-at-Risk estimation (10 market risk factors)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 10, outputSize: 1);
///
/// // Training mode: neural network learns non-linear VaR from historical data
/// var model = new NeuralVaR&lt;double&gt;(architecture);
///
/// // ONNX inference mode: load pre-trained VaR model
/// var onnxModel = new NeuralVaR&lt;double&gt;(architecture, "neural_var.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Statistical Learning of Value-at-Risk and Expected Shortfall",
    "https://doi.org/10.1111/mafi.70000",
    Year = 2026,
    Authors = "Barrera, Crépey, Gobet, Nguyen, and Saadeddine")]
public partial class NeuralVaR<T> : RiskModelBase<T>
{
    #region Shared Fields

    private readonly NeuralVaROptions<T> _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly ILossFunction<T> _shortfallLoss = new MeanSquaredErrorLoss<T>();

    /// <summary>
    /// Routes the optimizer selected for NeuralVaR through the shared tape-training path.
    /// </summary>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    #endregion

    #region Constructors

    private static ILossFunction<T> ResolveTrainingLoss(
        NeuralVaROptions<T>? options,
        ILossFunction<T>? lossFunction)
    {
        // A VaR forecast is a conditional quantile, not a conditional mean.
        // Barrera et al. learn VaR with neural-network quantile regression;
        // MSE would instead estimate E[Y|X] and is therefore the wrong objective.
        var configuredLoss = options?.LossFunction;
        return lossFunction
            ?? configuredLoss
            ?? new QuantileLoss<T>(options?.ConfidenceLevel ?? 0.95);
    }

    /// <summary>
    /// Creates a NeuralVaR model using a pretrained ONNX model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when you already have a trained NeuralVaR
    /// model saved as an ONNX file and want to run predictions quickly.
    /// </para>
    /// </remarks>
    public NeuralVaR(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NeuralVaROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, onnxModelPath, (options ?? DefaultOptionsFor<NeuralVaROptions<T>>(architecture)).NumFeatures,
               options?.ConfidenceLevel ?? 0.95, options?.TimeHorizon ?? 1)
    {
        options ??= DefaultOptionsFor<NeuralVaROptions<T>>(architecture);
        _options = options;
        Options = _options;
        options.Validate();

        _lossFunction = ResolveTrainingLoss(_options, lossFunction);
        _options.LossFunction = _lossFunction;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a NeuralVaR model in native mode for training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you want to train NeuralVaR
    /// from scratch on your own data.
    /// </para>
    /// </remarks>
    public NeuralVaR(
        NeuralNetworkArchitecture<T> architecture,
        NeuralVaROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, (options ?? DefaultOptionsFor<NeuralVaROptions<T>>(architecture)).NumFeatures,
               options?.ConfidenceLevel ?? 0.95, options?.TimeHorizon ?? 1,
               ResolveTrainingLoss(options, lossFunction))
    {
        options ??= DefaultOptionsFor<NeuralVaROptions<T>>(architecture);
        _options = options;
        Options = _options;
        options.Validate();

        _lossFunction = LossFunction;
        _options.LossFunction = _lossFunction;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Executes InitializeLayers for the NeuralVaR.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NeuralVaR model, InitializeLayers builds and wires up model components. This sets up the NeuralVaR architecture before use.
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
            // This overload reads the architecture's input width; without it the call binds to the unrelated
            // (numFeatures, hiddenDimension, sequenceLength) recurrent factory.
            Layers.AddRange(LayerHelper<T>.CreateDefaultNeuralVaRLayers(
                Architecture,
                NumFeatures,
                _options.HiddenLayers,
                _options.HiddenDimension));
        }
    }

    #endregion

    #region Risk Calculation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NeuralVaR model, CalculateRisk estimates risk values. This is the core signal the NeuralVaR architecture focuses on.
    /// </para>
    /// </remarks>
    public override T CalculateRisk(Tensor<T> input)
    {
        var output = Predict(input);
        return output.Data.Span[0];
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NeuralVaR model, AdjustForRisk estimates risk values. This is the core signal the NeuralVaR architecture focuses on.
    /// </para>
    /// </remarks>
    public override Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget)
    {
        // For Beginners: If the calculated risk exceeds the budget, scale down the action.
        T currentRisk = CalculateRisk(action);
        if (NumOps.GreaterThan(currentRisk, riskBudget))
        {
            T scale = NumOps.Divide(riskBudget, currentRisk);
            return Engine.TensorMultiplyScalar(action, scale);
        }

        return action;
    }

    /// <summary>
    /// The network's conditional VaR of the next-period portfolio loss, given the portfolio's recent returns.
    /// </summary>
    /// <param name="portfolioReturns">Return history, shape [samples, assets], oldest first.</param>
    /// <param name="weights">Portfolio weights, one per asset.</param>
    /// <returns>The learned <see cref="RiskModelBase{T}.ConfidenceLevel"/>-quantile of the next-period loss.</returns>
    /// <remarks>
    /// The model conditions on the trailing <see cref="FinancialModelBase{T}.NumFeatures"/> portfolio returns
    /// Σ_i w_i·r_(t,i) (oldest first), so it must be trained on windows of past portfolio returns against the
    /// next-period loss.
    /// </remarks>
    public override T CalculateVaR(Tensor<T> portfolioReturns, Tensor<T> weights)
        => Predict(TrailingPortfolioWindow(portfolioReturns, weights)).Data.Span[0];

    /// <summary>
    /// The network's conditional expected shortfall of the next-period portfolio loss, E[L | L ≥ VaR_α, x], given the
    /// portfolio's recent returns.
    /// </summary>
    /// <param name="portfolioReturns">Return history, shape [samples, assets], oldest first.</param>
    /// <param name="weights">Portfolio weights, one per asset.</param>
    /// <returns>The expected shortfall head's estimate.</returns>
    /// <remarks>
    /// <para>
    /// A quantile regression alone does not determine the tail mean, so the default network carries a second head
    /// trained jointly with the VaR head on the Rockafellar-Uryasev variable <c>VaR + (L − VaR)⁺ / (1 − α)</c>, whose
    /// conditional mean at the true quantile is the expected shortfall (the second step of Barrera et al.). That
    /// regression is consistent; integrating a finite grid of tail quantiles would add a discretization bias that grows
    /// with the tail weight.
    /// </para>
    /// <para>A custom network with a single output has no shortfall head; for it this is the historical (empirical)
    /// expected shortfall of the supplied portfolio losses.</para>
    /// </remarks>
    public override T CalculateCVaR(Tensor<T> portfolioReturns, Tensor<T> weights)
    {
        var window = TrailingPortfolioWindow(portfolioReturns, weights);
        var heads = InInferenceMode(() => ForwardHeads(window));
        return HasShortfallHead(heads)
            ? RiskHead(heads, 1).Contiguous().Data.Span[0]
            : base.CalculateCVaR(portfolioReturns, weights);
    }

    private Tensor<T> ForwardHeads(Tensor<T> input)
    {
        var current = input;
        foreach (var layer in Layers) current = layer.Forward(current);
        return current;
    }

    private static bool HasShortfallHead(Tensor<T> heads) => heads.Rank > 0 && heads.Shape[heads.Rank - 1] == 2;

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Executes Predict for the NeuralVaR.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NeuralVaR model, Predict produces predictions from input data. This is the main inference step of the NeuralVaR architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Inference mode is REQUIRED here: the stack contains
        // BatchNormalizationLayers, which in training mode normalize across the
        // batch axis. A single-instance prediction (batch = 1) then has each
        // feature's batch-mean equal to its own value, so the normalized output
        // is ~0 regardless of input and every constant input collapses to the
        // same VaR estimate. Inference mode uses the running statistics instead.
        SetTrainingMode(false);

        // The prediction is the VaR head; the expected-shortfall head is read by CalculateCVaR.
        var heads = ForwardHeads(input);
        return HasShortfallHead(heads) ? RiskHead(heads, 0).Contiguous() : heads;
    }

    /// <summary>
    /// Executes Train for the NeuralVaR.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NeuralVaR model, Train performs a training step. This updates the NeuralVaR architecture so it learns from data.
    /// </para>
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!UseNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        // The paper's reference training restores the iterate with the best
        // validation quantile loss. Preserve that property at the incremental
        // Train API boundary: a single-observation pinball gradient is constant
        // on either side of its kink, so Adam can otherwise step across the
        // optimum and finish a short training budget worse than its best iterate.
        // This is parameter selection, not a replacement objective: the candidate
        // step is still computed by the configured optimizer and quantile loss.
        // With a shortfall head the step descends the joint objective, so the iterate is judged on that objective: judged
        // on the quantile loss alone, every step that improved the shortfall head at a small cost to the VaR head was
        // rolled back, and the shortfall head froze wherever the VaR head stopped improving.
        var parametersBefore = GetParameters();
        var headsBefore = InInferenceMode(() => ForwardHeads(input));
        bool joint = HasShortfallHead(headsBefore);
        // The Rockafellar-Uryasev target of the shortfall head is formed from the VaR head, and its gradient treats it
        // as a constant. It is fixed at the pre-step VaR for the step AND for judging the candidates: recomputed from
        // each candidate's VaR it is a moving target the gradient never saw, and a step that improved both heads
        // against the fixed target could raise the recomputed loss at every scale, so backtracking undid every update.
        Tensor<T>? shortfallTarget = joint ? ShortfallTarget(headsBefore, target) : null;
        double lossBefore = NumOps.ToDouble(SelectionLoss(input, target, shortfallTarget));

        if (joint)
        {
            // One optimizer step on the joint objective: the configured quantile loss on the VaR head plus the
            // Rockafellar-Uryasev regression of the expected-shortfall head (RiskModelBase.JointQuantileShortfallLoss).
            SetTrainingMode(true);
            TrainDeclaredObjective(new Training.TrainingObjective<T>(
                // The fixed shortfall target travels as an input, not a captured constant, so a compiled objective
                // replays it per call.
                new[] { input, target, shortfallTarget! },
                data => JointLossAgainst(ForwardHeads(data[0]), data[1], data[2]))
            { Optimizer = _optimizer });
        }
        else
        {
            TrainStandardStep(input, target);
        }

        double lossAfter = NumOps.ToDouble(SelectionLoss(input, target, shortfallTarget));
        if (double.IsNaN(lossAfter) || double.IsInfinity(lossAfter) || lossAfter > lossBefore)
        {
            var candidateParameters = GetParameters();
            bool accepted = false;

            // Backtrack along the optimizer's proposed direction. Pinball loss is
            // locally affine away from its kink, so a sufficiently small step in
            // the computed descent direction must improve the objective; retaining
            // a smaller improving update is preferable to turning the call into a
            // no-op by restoring the old iterate outright.
            var direction = Engine.Subtract(candidateParameters, parametersBefore);
            var half = NumOps.FromDouble(0.5);
            var step = direction;
            for (double scale = 0.5; scale >= 1.0 / 65536.0; scale *= 0.5)
            {
                // before + direction * scale, with the step halved each round.
                step = Engine.Multiply(step, half);
                UpdateParameters(Engine.Add(parametersBefore, step));
                if (ImprovesOn(SelectionLoss(input, target, shortfallTarget), lossBefore))
                {
                    accepted = true;
                    break;
                }
            }

            if (!accepted)
                UpdateParameters(parametersBefore);
        }

        return true;
    }

    /// <summary>
    /// The loss a step is accepted on: the joint quantile and expected-shortfall objective the step descended when the
    /// network has a shortfall head, otherwise the quantile loss of the VaR prediction.
    /// </summary>
    private T SelectionLoss(Tensor<T> input, Tensor<T> target, Tensor<T>? shortfallTarget)
    {
        if (shortfallTarget is null)
            return _lossFunction.CalculateLoss(Predict(input).ToVector(), target.ToVector());

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var heads = InInferenceMode(() => ForwardHeads(input));
            return JointLossAgainst(heads, target, shortfallTarget).GetFlat(0);
        }
    }

    /// <summary>
    /// The Rockafellar-Uryasev regression target of the shortfall head at the VaR of <paramref name="heads"/>:
    /// VaR + (L - VaR)+ / (1 - alpha) (RiskModelBase.JointQuantileShortfallLoss), detached.
    /// </summary>
    private Tensor<T> ShortfallTarget(Tensor<T> heads, Tensor<T> target)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var valueAtRisk = Engine.StopGradient(RiskHead(heads, 0));
            if (target.Length != valueAtRisk.Length)
                throw new ArgumentException(
                    $"{GetType().Name} trains on one loss per input row: {valueAtRisk.Length} rows, {target.Length} targets.",
                    nameof(target));
            var loss = Engine.Reshape(target, valueAtRisk.Shape.ToArray());
            var excess = Engine.TensorReLU(Engine.TensorSubtract(loss, valueAtRisk));
            return Engine.TensorAdd(valueAtRisk,
                Engine.TensorMultiplyScalar(excess, NumOps.FromDouble(1.0 / (1.0 - _confidenceLevel)))).Contiguous();
        }
    }

    /// <summary>
    /// The joint objective with the shortfall head regressed on a fixed <paramref name="shortfallTarget"/>: the
    /// configured quantile loss of the VaR head plus the shortfall loss.
    /// </summary>
    private Tensor<T> JointLossAgainst(Tensor<T> heads, Tensor<T> target, Tensor<T> shortfallTarget)
    {
        var valueAtRisk = RiskHead(heads, 0);
        var quantileTerm = _lossFunction.ComputeTapeLoss(valueAtRisk, Engine.Reshape(target, valueAtRisk.Shape.ToArray()));
        var shortfallTerm = _shortfallLoss.ComputeTapeLoss(RiskHead(heads, 1), shortfallTarget);
        return Engine.TensorAdd(quantileTerm, shortfallTerm);
    }

    /// <summary>True when a trial loss is finite and strictly below the loss before the step.</summary>
    private bool ImprovesOn(T trialLoss, double lossBefore)
    {
        double trial = NumOps.ToDouble(trialLoss);
        return !double.IsNaN(trial) && !double.IsInfinity(trial) && trial < lossBefore;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Executes GetModelMetadata for the NeuralVaR.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NeuralVaR model, GetModelMetadata performs a supporting step in the workflow. It keeps the NeuralVaR architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelType", "NeuralVaR" },
                { "ConfidenceLevel", _confidenceLevel },
                { "TimeHorizon", _timeHorizon },
                { "ParameterCount", GetParameterCount() }
            }
        };
    }

    #endregion
}
