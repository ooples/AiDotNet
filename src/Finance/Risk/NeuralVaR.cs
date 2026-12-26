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
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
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
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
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

        // Barrera et al. score their learners on an independent sample. At the incremental Train API boundary the
        // model holds out NeuralVaROptions.ValidationFraction of each call's rows and exposes the iterate with the lowest
        // held-out loss (RiskModelBase.TrainWithHeldOutSelection), while the optimizer continues along its own
        // trajectory. The previous rule rolled the optimizer's step back whenever it raised the training loss; Adam's
        // step is not a descent direction for every call, so with some initializations most steps were refused and the
        // shortfall head stopped short of the expected shortfall.
        bool joint = HasShortfallHead(InInferenceMode(() => ForwardHeads(input)));
        TrainWithHeldOutSelection(
            input,
            target,
            _options.ValidationFraction,
            (rows, rowTargets) =>
            {
                if (joint)
                {
                    // One optimizer step on the joint objective: the configured quantile loss on the VaR head plus the
                    // Rockafellar-Uryasev regression of the expected-shortfall head
                    // (RiskModelBase.JointQuantileShortfallLoss).
                    SetTrainingMode(true);
                    TrainDeclaredObjective(new Training.TrainingObjective<T>(
                        new[] { rows, rowTargets },
                        data => JointQuantileShortfallLoss(ForwardHeads(data[0]), data[1], _lossFunction, _shortfallLoss))
                    { Optimizer = _optimizer });
                }
                else
                {
                    TrainStandardStep(rows, rowTargets);
                }
            },
            (rows, rowTargets) => NumOps.ToDouble(SelectionLoss(rows, rowTargets, joint)));

        return true;
    }

    /// <inheritdoc />
    // Without held-out selection and without a shortfall head, the rule above is the standard step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
    {
        // The condition of RiskModelBase.TrainWithHeldOutSelection: a small batch may leave no row to hold out.
        int rows = input.Rank > 0 ? input.Shape[0] : 0;
        int heldOut = (int)Math.Floor(rows * _options.ValidationFraction);
        bool selects = heldOut >= 1 && heldOut < rows && target.Rank > 0 && target.Shape[0] == rows;
        return selects || HasShortfallHead(InInferenceMode(() => ForwardHeads(input)));
    }

    /// <summary>
    /// The held-out score an iterate is selected on: with a shortfall head, the configured quantile loss of the VaR head
    /// plus a strictly consistent Fissler-Ziegel score of the shortfall head; otherwise the quantile loss of the VaR
    /// prediction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The training objective regresses the shortfall head onto z = v + (L - v)+ / (1 - alpha) with the candidate's own
    /// VaR v held fixed. That is the right gradient for the two-step estimator, but it is not a score: its squared
    /// error includes the spread of z, and the spread vanishes once v sits above every loss (z = v there). A VaR
    /// raised toward the data's top with an ES head beside it could score better than the trained pair, and selection
    /// adopted it: NeuralVaRExpectedShortfallTests missed the N(0, 1) expected shortfall 2.063 for seeds 1 and 3 (ES
    /// 1.57 and 1.61) and passed for all five seeds once selection used this score.
    /// </para>
    /// <para>
    /// The shortfall is scored with phi(e) = s exp(-e / s), which is strictly convex and decreasing:
    /// S = exp(-e / s) (z - e - s). Its expectation over L is exp(-e / s) (RU(v) - e - s), where RU(v) = v + E(L - v)+ /
    /// (1 - alpha) is minimized at the VaR with minimum value the expected shortfall (Rockafellar and Uryasev 2000). For
    /// any e it is minimized in v at the VaR, and at the VaR it is minimized in e at the expected shortfall, so the pair
    /// (VaR, ES) is the unique minimizer: the score is strictly consistent for it (Fissler and Ziegel 2016), and the
    /// quantile loss adds a second consistent term for the VaR. s is the standard deviation of the held-out losses,
    /// so the score has the losses' units, and both candidates of a selection are scored on the same rows with the same s.
    /// </para>
    /// </remarks>
    private T SelectionLoss(Tensor<T> input, Tensor<T> target, bool joint)
    {
        if (!joint)
            return _lossFunction.CalculateLoss(Predict(input).ToVector(), target.ToVector());

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var heads = InInferenceMode(() => ForwardHeads(input));
            var valueAtRisk = RiskHead(heads, 0);
            var shortfall = RiskHead(heads, 1);
            var losses = Engine.Reshape(target, valueAtRisk.Shape.ToArray());
            double quantileScore = NumOps.ToDouble(_lossFunction.CalculateLoss(valueAtRisk.ToVector(), losses.ToVector()));

            double mean = NumOps.ToDouble(Engine.TensorMean(losses));
            double variance = NumOps.ToDouble(Engine.TensorMean(Engine.TensorSquare(
                Engine.TensorAddScalar(losses, NumOps.FromDouble(-mean)))));
            double scale = Math.Sqrt(variance);
            if (!(scale > 0.0) || double.IsInfinity(scale)) scale = 1.0;

            var excess = Engine.TensorReLU(Engine.TensorSubtract(losses, valueAtRisk));
            var regressand = Engine.TensorAdd(valueAtRisk,
                Engine.TensorMultiplyScalar(excess, NumOps.FromDouble(1.0 / (1.0 - _confidenceLevel))));
            var weight = Engine.TensorExp(Engine.TensorMultiplyScalar(shortfall, NumOps.FromDouble(-1.0 / scale)));
            var gap = Engine.TensorAddScalar(Engine.TensorSubtract(regressand, shortfall), NumOps.FromDouble(-scale));
            double shortfallScore = NumOps.ToDouble(Engine.TensorMean(Engine.TensorMultiply(weight, gap)));

            return NumOps.FromDouble(quantileScore + shortfallScore);
        }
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
