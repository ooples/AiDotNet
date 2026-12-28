using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using System.IO;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Base class for risk management models, providing common infrastructure for risk assessment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This abstract base class implements the <see cref="IRiskModel{T}"/> interface and provides the
/// foundation for neural network-based risk models. It handles common tasks like model configuration,
/// serialization, and basic metric tracking.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the "parent" for all risk models. It handles the boring stuff
/// (like saving settings to a file or checking input shapes) so that specific models (like NeuralVaR)
/// can focus on the actual math of predicting risk.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract partial class RiskModelBase<T> : FinancialModelBase<T>, IRiskModel<T>
{
    /// <summary>
    /// The confidence level used for risk calculations (e.g., 0.95 or 0.99).
    /// </summary>
    protected double _confidenceLevel;

    /// <summary>
    /// The time horizon for risk calculations in days.
    /// </summary>
    protected int _timeHorizon;

    /// <summary>
    /// The options a risk model built without any takes: the options' defaults, with the feature count the
    /// architecture states when it states one.
    /// </summary>
    /// <remarks>
    /// A risk model sizes its layers from its options, so the feature count the base records and the one its layers are
    /// built for must be the same number. Constructors used to hand the base a literal fallback (50 for SAINT, TabNet and
    /// TabTransformer) while the options they created defaulted to 10, so the layers took 10 features under an
    /// architecture stating 50, and rebuilding the model from its own options was refused.
    /// </remarks>
    /// <typeparam name="TOptions">The model's options type.</typeparam>
    /// <param name="architecture">The architecture the model is built with.</param>
    protected static TOptions DefaultOptionsFor<TOptions>(NeuralNetworkArchitecture<T> architecture)
        where TOptions : RiskModelOptions<T>, new()
    {
        var options = new TOptions();
        if (architecture is not null && architecture.InputSize > 0)
            options.NumFeatures = architecture.InputSize;
        return options;
    }

    /// <summary>
    /// Gets the confidence level for risk calculations.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This number represents how sure we want to be.
    /// A confidence level of 0.95 (95%) means we want to be safe 19 days out of 20.
    /// Only on 1 day out of 20 do we expect losses to potentially exceed our estimate.
    /// </para>
    /// </remarks>
    public double ConfidenceLevel => _confidenceLevel;

    /// <summary>The clipping norm of the model's options, when they set one.</summary>
    private protected override double OwnMaxGradNorm
        => GetOptions() is ModelHyperparameterOptions { MaxGradNormWasSet: true } own ? own.MaxGradNorm : base.OwnMaxGradNorm;

    /// <summary>
    /// Gets the time horizon for risk calculations.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the "prediction window" for risk.
    /// A value of 1 means "what's the risk for tomorrow?".
    /// A value of 10 means "what's the risk over the next 10 days?".
    /// </para>
    /// </remarks>
    public int TimeHorizon => _timeHorizon;

    /// <summary>
    /// The risk-adjusted-performance calculator used by <see cref="ComputeRiskRatios"/>. Defaults to the
    /// closed-form <see cref="AiDotNet.Finance.Risk.RiskRatios{T}"/>; assign a custom
    /// <see cref="AiDotNet.Finance.Interfaces.IRiskRatioCalculator{T}"/> to change the Sharpe/Sortino/
    /// Calmar conventions (annualization, downside threshold, …) without subclassing.
    /// </summary>
    public AiDotNet.Finance.Interfaces.IRiskRatioCalculator<T> RiskRatioCalculator { get; set; }
        = AiDotNet.Finance.Risk.RiskRatios<T>.Default;

    /// <summary>
    /// Scores a realized periodic return series with the configured <see cref="RiskRatioCalculator"/>,
    /// returning the annualized Sharpe, Sortino, and Calmar ratios.
    /// </summary>
    /// <remarks><b>For Beginners:</b> Given a list of period-by-period returns, this reports three
    /// "reward per unit of risk" scores; higher is better. The default uses the standard formulas, but
    /// you can plug in your own <see cref="AiDotNet.Finance.Interfaces.IRiskRatioCalculator{T}"/>.</remarks>
    public (T Sharpe, T Sortino, T Calmar) ComputeRiskRatios(
        System.Collections.Generic.IReadOnlyList<T> returns,
        double riskFreePerPeriod = 0.0,
        int periodsPerYear = 252)
        => (RiskRatioCalculator.Sharpe(returns, riskFreePerPeriod, periodsPerYear),
            RiskRatioCalculator.Sortino(returns, riskFreePerPeriod, periodsPerYear),
            RiskRatioCalculator.Calmar(returns, periodsPerYear));

    /// <summary>
    /// Initializes a new instance of the RiskModelBase class for training.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="confidenceLevel">Confidence level (default 0.95).</param>
    /// <param name="timeHorizon">Time horizon in days (default 1).</param>
    /// <param name="lossFunction">Loss function for training.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a risk model ready to be trained.
    /// You specify the network shape, what kind of data goes in, and your risk preferences.
    /// </para>
    /// </remarks>
    protected RiskModelBase(NeuralNetworkArchitecture<T> architecture, int numFeatures, double confidenceLevel = 0.95, int timeHorizon = 1, ILossFunction<T>? lossFunction = null)
        : base(architecture, 1, 1, numFeatures, lossFunction)
    {
        if (confidenceLevel <= 0 || confidenceLevel >= 1)
            throw new ArgumentOutOfRangeException(nameof(confidenceLevel), "Confidence level must be between 0 and 1 (exclusive).");
        if (timeHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(timeHorizon), "Time horizon must be at least 1.");
        _confidenceLevel = confidenceLevel;
        _timeHorizon = timeHorizon;
        Options = new RiskModelOptions<T>();
    }

    /// <summary>
    /// Initializes a new instance of the RiskModelBase class from a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="confidenceLevel">Confidence level (default 0.95).</param>
    /// <param name="timeHorizon">Time horizon in days (default 1).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a risk model that has already been trained.
    /// This is used when you want to calculate risk immediately without training a new network.
    /// </para>
    /// </remarks>
    protected RiskModelBase(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, int numFeatures, double confidenceLevel = 0.95, int timeHorizon = 1)
        : base(architecture, onnxModelPath, 1, 1, numFeatures)
    {
        if (confidenceLevel <= 0 || confidenceLevel >= 1)
            throw new ArgumentOutOfRangeException(nameof(confidenceLevel), "Confidence level must be between 0 and 1 (exclusive).");
        if (timeHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(timeHorizon), "Time horizon must be at least 1.");
        _confidenceLevel = confidenceLevel;
        _timeHorizon = timeHorizon;
        Options = new RiskModelOptions<T>();
    }

    /// <summary>
    /// Calculates the primary risk metric for the given input.
    /// </summary>
    /// <param name="input">Input tensor representing market conditions or portfolio state.</param>
    /// <returns>The calculated risk value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main "danger meter" method.
    /// You give it the current market situation, and it returns a single number representing risk.
    /// Higher numbers usually mean more danger/potential loss.
    /// </para>
    /// </remarks>
    public abstract T CalculateRisk(Tensor<T> input);

    /// <summary>
    /// Declares the cross-sectional geometry a risk model accepts.
    /// </summary>
    /// <remarks>
    /// A risk model reads one market state - a row of per-asset returns - and reports a number
    /// for it; a matrix of historical returns is a batch of such rows, not a window this model
    /// convolves over. The tabular members of this family (TabNet, SAINT, TabTransformer) take
    /// exactly that geometry from their own papers.
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => CrossSectionalInputConstraint;

    /// <summary>
    /// Adjusts a proposed action to satisfy risk constraints.
    /// </summary>
    /// <param name="action">The proposed trading action (e.g., portfolio weights).</param>
    /// <param name="riskBudget">The maximum allowable risk.</param>
    /// <returns>The risk-adjusted action.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This acts as a "safety filter" or "governor".
    /// If a trading bot wants to make a trade that is too risky (exceeds the budget),
    /// this method scales it back to a safe level. It ensures you don't bet the farm.
    /// </para>
    /// </remarks>
    public abstract Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget);

    /// <summary>
    /// Calculates Value at Risk (VaR).
    /// </summary>
    /// <param name="portfolioReturns">Historical portfolio returns.</param>
    /// <param name="weights">Portfolio weights.</param>
    /// <returns>The Value at Risk estimate.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> VaR answers: "What is the worst loss I expect to see in normal markets?"
    /// If 95% VaR is $1000, it means you are 95% confident you won't lose more than $1000.
    /// It helps set aside enough "rainy day" money.
    /// </para>
    /// <para>
    /// The base estimate is historical simulation: the empirical <see cref="ConfidenceLevel"/>-quantile of the
    /// portfolio losses L_t = −Σ_i w_i·r_(t,i), i.e. the smallest loss ℓ with at least that fraction of the sample
    /// at or below it. A model with a learned conditional estimate overrides it.
    /// </para>
    /// </remarks>
    public virtual T CalculateVaR(Tensor<T> portfolioReturns, Tensor<T> weights)
        => NumOps.FromDouble(HistoricalValueAtRisk(SortedLosses(portfolioReturns, weights), _confidenceLevel));

    /// <summary>
    /// Calculates Conditional Value at Risk (CVaR).
    /// </summary>
    /// <param name="portfolioReturns">Historical portfolio returns.</param>
    /// <param name="weights">Portfolio weights.</param>
    /// <returns>The Expected Shortfall estimate.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> CVaR answers: "If things DO go wrong (beyond normal markets), how bad will it be?"
    /// While VaR is the threshold, CVaR is the average of the losses *beyond* that threshold.
    /// It measures the disaster scenario.
    /// </para>
    /// <para>
    /// The base estimate is historical simulation, the Rockafellar-Uryasev form evaluated on the sample:
    /// ES = VaR + Σ_t (L_t − VaR)⁺ / (n·(1 − α)), with VaR the empirical quantile of <see cref="CalculateVaR"/>.
    /// It is the expected shortfall of the empirical loss distribution, exact even when nα is not an integer.
    /// </para>
    /// </remarks>
    public virtual T CalculateCVaR(Tensor<T> portfolioReturns, Tensor<T> weights)
        => NumOps.FromDouble(HistoricalExpectedShortfall(SortedLosses(portfolioReturns, weights), _confidenceLevel));

    /// <summary>
    /// Performs stress testing under specific scenarios.
    /// </summary>
    /// <param name="portfolioWeights">Current portfolio weights.</param>
    /// <param name="stressScenarios">Tensor of stress scenarios.</param>
    /// <returns>Estimated loss for each scenario.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Stress testing is asking "What if?".
    /// What if the stock market crashes 20%? What if interest rates double?
    /// This method calculates your portfolio's value in these hypothetical disaster situations.
    /// </para>
    /// <para>
    /// The base result is the exact linear revaluation: each scenario row holds one return per asset, and the loss
    /// under it is −Σ_i w_i·s_i (positive when the portfolio loses).
    /// </para>
    /// </remarks>
    public virtual Tensor<T> StressTest(Tensor<T> portfolioWeights, Tensor<T> stressScenarios)
    {
        if (portfolioWeights is null) throw new ArgumentNullException(nameof(portfolioWeights));
        if (stressScenarios is null) throw new ArgumentNullException(nameof(stressScenarios));
        var scenarios = AsSamplesByAssets(stressScenarios, portfolioWeights.Length, nameof(stressScenarios));
        var pnl = Engine.TensorMatMul(scenarios, Engine.Reshape(portfolioWeights, new[] { portfolioWeights.Length, 1 }));
        return Engine.TensorNegate(Engine.Reshape(pnl, new[] { scenarios.Shape[0] }));
    }

    /// <summary>
    /// Decomposes total risk into contributions from individual assets.
    /// </summary>
    /// <param name="portfolioReturns">Historical returns.</param>
    /// <param name="weights">Portfolio weights.</param>
    /// <returns>Risk contribution for each asset.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This breaks down the risk pie.
    /// It tells you which specific investments are causing the most danger in your portfolio.
    /// Useful for finding the "bad apples" to remove if you need to lower risk.
    /// </para>
    /// <para>
    /// The base result is the Euler decomposition of portfolio volatility under the sample covariance Σ of the
    /// returns: RC_i = w_i·(Σw)_i / √(wᵀΣw). The contributions sum to the portfolio volatility; a portfolio with
    /// zero sample variance has zero contributions.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> DecomposeRisk(Tensor<T> portfolioReturns, Tensor<T> weights)
    {
        if (portfolioReturns is null) throw new ArgumentNullException(nameof(portfolioReturns));
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        int assets = weights.Length;
        var returns = AsSamplesByAssets(portfolioReturns, assets, nameof(portfolioReturns));
        int samples = returns.Shape[0];
        if (samples < 2)
            throw new ArgumentException("A sample covariance needs at least two return observations.", nameof(portfolioReturns));

        double[] r = returns.Contiguous().Cast<double>().ToArray();
        double[] w = weights.Contiguous().Cast<double>().ToArray();

        // Centre each asset's column, then Σw = Xᵀ(Xw) / (n − 1) with X the centred returns.
        var means = new double[assets];
        for (int t = 0; t < samples; t++)
            for (int i = 0; i < assets; i++) means[i] += r[(t * assets) + i];
        for (int i = 0; i < assets; i++) means[i] /= samples;

        var covarianceTimesWeights = new double[assets];
        for (int t = 0; t < samples; t++)
        {
            double portfolio = 0.0;
            for (int i = 0; i < assets; i++) portfolio += (r[(t * assets) + i] - means[i]) * w[i];
            for (int i = 0; i < assets; i++) covarianceTimesWeights[i] += (r[(t * assets) + i] - means[i]) * portfolio;
        }

        double variance = 0.0;
        for (int i = 0; i < assets; i++)
        {
            covarianceTimesWeights[i] /= samples - 1;
            variance += w[i] * covarianceTimesWeights[i];
        }

        double volatility = Math.Sqrt(Math.Max(variance, 0.0));
        var contributions = new double[assets];
        if (volatility > 0.0)
        {
            for (int i = 0; i < assets; i++) contributions[i] = w[i] * covarianceTimesWeights[i] / volatility;
        }

        return new Tensor<double>(contributions, new[] { assets }).Cast<T>();
    }

    /// <summary>
    /// Estimates the probability of losses exceeding a threshold.
    /// </summary>
    /// <param name="portfolioReturns">Historical returns.</param>
    /// <param name="weights">Portfolio weights.</param>
    /// <param name="lossThreshold">The loss amount to check against.</param>
    /// <returns>Probability of exceeding the loss.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This calculates the odds of a specific bad event.
    /// For example: "What is the % chance I lose more than $10,000?"
    /// </para>
    /// <para>
    /// The base estimate is the empirical exceedance frequency #{t : L_t &gt; threshold} / n of the portfolio losses
    /// L_t = −Σ_i w_i·r_(t,i).
    /// </para>
    /// </remarks>
    public virtual T EstimateExceedanceProbability(Tensor<T> portfolioReturns, Tensor<T> weights, T lossThreshold)
    {
        double[] losses = SortedLosses(portfolioReturns, weights);
        double threshold = NumOps.ToDouble(lossThreshold);
        int exceed = 0;
        for (int t = 0; t < losses.Length; t++)
        {
            if (losses[t] > threshold) exceed++;
        }

        return NumOps.FromDouble((double)exceed / losses.Length);
    }

    /// <summary>
    /// The portfolio returns Σ_i w_i·r_(t,i) of a [samples, assets] return history, in sample order.
    /// </summary>
    /// <param name="portfolioReturns">Returns, shape [samples, assets] (a rank-1 tensor is one asset).</param>
    /// <param name="weights">Weights, one per asset.</param>
    private protected double[] PortfolioReturnSeries(Tensor<T> portfolioReturns, Tensor<T> weights)
    {
        if (portfolioReturns is null) throw new ArgumentNullException(nameof(portfolioReturns));
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        var returns = AsSamplesByAssets(portfolioReturns, weights.Length, nameof(portfolioReturns));
        if (returns.Shape[0] == 0)
            throw new ArgumentException("The return history is empty.", nameof(portfolioReturns));
        var pnl = Engine.TensorMatMul(returns, Engine.Reshape(weights, new[] { weights.Length, 1 }));
        return pnl.Contiguous().Cast<double>().ToArray();
    }

    /// <summary>
    /// The conditioning input of a model that forecasts the next-period portfolio loss from its recent returns: the
    /// last <see cref="FinancialModelBase{T}.NumFeatures"/> portfolio returns, oldest first, shape [1, NumFeatures].
    /// </summary>
    /// <exception cref="ArgumentException">The history holds fewer than NumFeatures observations.</exception>
    private protected Tensor<T> TrailingPortfolioWindow(Tensor<T> portfolioReturns, Tensor<T> weights)
    {
        double[] series = PortfolioReturnSeries(portfolioReturns, weights);
        int window = NumFeatures;
        if (series.Length < window)
            throw new ArgumentException(
                $"{GetType().Name} conditions on the last {window} portfolio returns, but the history holds {series.Length}.",
                nameof(portfolioReturns));
        var recent = new double[window];
        Array.Copy(series, series.Length - window, recent, 0, window);
        return new Tensor<double>(recent, new[] { 1, window }).Cast<T>();
    }

    /// <summary>Column <paramref name="head"/> of a network output whose last axis holds the [VaR, expected shortfall]
    /// heads, keeping the other axes (an engine slice, so it is on the gradient tape).</summary>
    private protected Tensor<T> RiskHead(Tensor<T> heads, int head)
    {
        int rank = heads.Rank;
        var start = new int[rank];
        var length = heads.Shape.ToArray();
        start[rank - 1] = head;
        length[rank - 1] = 1;
        return Engine.TensorSlice(heads, start, length);
    }

    /// <summary>The optimizer's own iterate, which may differ from the best one the model exposes.</summary>
    [Scratch]
    private Vector<T>? _trajectoryParameters;

    /// <summary>The iterate with the lowest held-out loss so far.</summary>
    [Scratch]
    private Vector<T>? _bestParameters;

    /// <summary>
    /// One training step with held-out best-iterate selection: holds out <paramref name="validationFraction"/> of the
    /// rows (evenly spaced), runs <paramref name="step"/> on the rest from the optimizer's own iterate, and exposes
    /// whichever of the best iterate so far and the new one has the lower <paramref name="heldOutLoss"/> on the held-out
    /// rows.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is early stopping with the best weights restored, evaluated at every call, so the incremental Train API
    /// always exposes the best iterate while the optimizer continues along its own trajectory. A trained risk network
    /// otherwise starts fitting individual rows: the quantile head raises its value on the few tail rows, which also
    /// shrinks the Rockafellar-Uryasev target of an expected-shortfall head. Both candidates are scored on the same
    /// call's held-out rows, so the comparison never spans different data.
    /// </para>
    /// <para>
    /// With fewer rows than one held-out row needs, the step runs on every row and nothing is selected.
    /// </para>
    /// </remarks>
    private protected void TrainWithHeldOutSelection(
        Tensor<T> input,
        Tensor<T> target,
        double validationFraction,
        Action<Tensor<T>, Tensor<T>> step,
        Func<Tensor<T>, Tensor<T>, double> heldOutLoss)
    {
        int rows = input.Rank > 0 ? input.Shape[0] : 0;
        int heldOut = (int)Math.Floor(rows * validationFraction);
        if (heldOut < 1 || heldOut >= rows || target.Rank == 0 || target.Shape[0] != rows)
        {
            _trajectoryParameters = null;
            _bestParameters = null;
            step(input, target);
            return;
        }

        var (trainRows, validationRows) = SplitHeldOutRows(rows, heldOut);
        var trainInput = Engine.TensorIndexSelect(input, trainRows, 0);
        var trainTarget = Engine.TensorIndexSelect(target, trainRows, 0);
        var validationInput = Engine.TensorIndexSelect(input, validationRows, 0);
        var validationTarget = Engine.TensorIndexSelect(target, validationRows, 0);

        var current = GetParameters();
        var trajectory = _trajectoryParameters is { } kept && kept.Length == current.Length ? kept : current;
        var best = _bestParameters is { } saved && saved.Length == current.Length ? saved : current;
        UpdateParameters(trajectory);
        step(trainInput, trainTarget);
        var stepped = GetParameters();
        _trajectoryParameters = stepped;

        double steppedLoss = heldOutLoss(validationInput, validationTarget);
        UpdateParameters(best);
        double bestLoss = heldOutLoss(validationInput, validationTarget);
        if (IsFiniteLoss(steppedLoss) && (!IsFiniteLoss(bestLoss) || steppedLoss <= bestLoss))
        {
            _bestParameters = stepped;
            UpdateParameters(stepped);
        }
        else
        {
            _bestParameters = best;
        }
    }

    /// <summary>
    /// Rows 0..n-1 split into training rows and <paramref name="heldOut"/> evenly spaced validation rows: row i is held
    /// out when floor((i + 1) * heldOut / n) exceeds floor(i * heldOut / n).
    /// </summary>
    private static (Tensor<int> Train, Tensor<int> Validation) SplitHeldOutRows(int rows, int heldOut)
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

    private static bool IsFiniteLoss(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>
    /// The joint VaR / expected-shortfall training loss for a two-head network output [rows, 2]:
    /// <c>quantileLoss(v, L) + shortfallLoss(e, sg[v] + (L − sg[v])⁺ / (1 − α))</c>.
    /// </summary>
    /// <remarks>
    /// The VaR head v minimizes the pinball loss at α and so converges to the conditional α-quantile. The shortfall
    /// head e regresses the Rockafellar-Uryasev variable with v held fixed (sg stops the gradient); at the true
    /// quantile its conditional mean is the conditional expected shortfall E[L | L ≥ VaR_α, x] (Rockafellar and
    /// Uryasev 2000; the two-step estimator of Barrera et al.). Shared by every model that learns both.
    /// </remarks>
    private protected Tensor<T> JointQuantileShortfallLoss(
        Tensor<T> heads, Tensor<T> target, ILossFunction<T> quantileLoss, ILossFunction<T> shortfallLoss)
    {
        var valueAtRisk = RiskHead(heads, 0);
        var shortfall = RiskHead(heads, 1);
        if (target.Length != valueAtRisk.Length)
            throw new ArgumentException(
                $"{GetType().Name} trains on one loss per input row: {valueAtRisk.Length} rows, {target.Length} targets.",
                nameof(target));
        var loss = Engine.Reshape(target, valueAtRisk.Shape.ToArray());

        var quantileTerm = quantileLoss.ComputeTapeLoss(valueAtRisk, loss);

        var frozenVaR = Engine.StopGradient(valueAtRisk);
        var excess = Engine.TensorReLU(Engine.TensorSubtract(loss, frozenVaR));
        var shortfallTarget = Engine.StopGradient(
            Engine.TensorAdd(frozenVaR, Engine.TensorMultiplyScalar(excess, NumOps.FromDouble(1.0 / (1.0 - _confidenceLevel)))));
        var shortfallTerm = shortfallLoss.ComputeTapeLoss(shortfall, shortfallTarget);

        return Engine.TensorAdd(quantileTerm, shortfallTerm);
    }

    /// <summary>The portfolio losses −Σ_i w_i·r_(t,i), sorted ascending.</summary>
    private protected double[] SortedLosses(Tensor<T> portfolioReturns, Tensor<T> weights)
    {
        double[] series = PortfolioReturnSeries(portfolioReturns, weights);
        var losses = new double[series.Length];
        for (int t = 0; t < series.Length; t++) losses[t] = -series[t];
        Array.Sort(losses);
        return losses;
    }

    /// <summary>The empirical α-quantile of ascending losses: the ⌈nα⌉-th smallest.</summary>
    private protected static double HistoricalValueAtRisk(double[] sortedLosses, double confidenceLevel)
    {
        int n = sortedLosses.Length;
        int rank = (int)Math.Ceiling((n * confidenceLevel) - 1e-12);
        return sortedLosses[Math.Min(Math.Max(rank, 1), n) - 1];
    }

    /// <summary>Expected shortfall of the empirical distribution: VaR + Σ (L − VaR)⁺ / (n(1 − α)).</summary>
    private protected static double HistoricalExpectedShortfall(double[] sortedLosses, double confidenceLevel)
    {
        double valueAtRisk = HistoricalValueAtRisk(sortedLosses, confidenceLevel);
        double excess = 0.0;
        for (int t = 0; t < sortedLosses.Length; t++)
        {
            if (sortedLosses[t] > valueAtRisk) excess += sortedLosses[t] - valueAtRisk;
        }

        return valueAtRisk + (excess / (sortedLosses.Length * (1.0 - confidenceLevel)));
    }

    /// <summary>A [samples, assets] view of a return history whose last axis must match the weights.</summary>
    private static Tensor<T> AsSamplesByAssets(Tensor<T> returns, int assets, string parameterName)
    {
        if (returns.Rank == 1)
        {
            if (assets != 1)
                throw new ArgumentException(
                    $"A rank-1 return series is one asset, but {assets} weights were given.", parameterName);
            return returns.Reshape(new[] { returns.Length, 1 });
        }

        if (returns.Rank != 2 || returns.Shape[1] != assets)
            throw new ArgumentException(
                $"Returns must have shape [samples, {assets}] to match the weights; got [{string.Join(", ", returns.Shape.ToArray())}].",
                parameterName);
        return returns;
    }

    /// <summary>
    /// Gets metrics for risk model evaluation.
    /// </summary>
    /// <returns>Dictionary of risk metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a report card for the risk model.
    /// It lists settings like confidence level and performance stats like the last training error.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> GetRiskMetrics()
    {
        var metrics = base.GetFinancialMetrics();
        metrics["ConfidenceLevel"] = NumOps.FromDouble(_confidenceLevel);
        return metrics;
    }

    /// <summary>
    /// Gets overall financial metrics for the model.
    /// </summary>
    /// <returns>Dictionary of financial metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Consolidates all model metrics. For risk models,
    /// this just redirects to the risk-specific metrics.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics() => GetRiskMetrics();

    /// <summary>
    /// Generates a forecast using the native model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="quantiles">Optional quantiles.</param>
    /// <returns>Forecasted risk value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Adapts the risk calculation to the standard forecasting interface.
    /// It treats "future risk" as the thing being forecasted.
    /// This method uses Forward directly instead of CalculateRisk to avoid
    /// infinite recursion (Predict → Forecast → ForecastNative → CalculateRisk → Predict).
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // Default forecasting implementation for risk models
        // Uses Forward directly to avoid recursion with CalculateRisk
        // (CalculateRisk calls Predict which calls Forecast which calls ForecastNative)
        //
        // No training-mode switch here: Forecast already runs in inference mode (running batch-norm statistics,
        // no dropout), and the training forward reaches this method too, where batch normalization has to use
        // the batch's statistics and update its running ones.

        var current = input;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        return current;
    }

    /// <summary>
    /// Validates the input tensor shape.
    /// </summary>
    /// <param name="input">Input tensor to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks if the input data has the right "shape" (dimensions)
    /// before the model tries to process it. Prevents errors from mismatched data.
    /// </para>
    /// </remarks>
    protected override void ValidateInputShape(Tensor<T> input)
    {
        if (input.Rank < 2) throw new ArgumentException("Input must be at least 2D.");
    }

    /// <summary>
    /// Serializes risk-specific model data.
    /// </summary>
    /// <param name="writer">Binary writer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves the risk settings (confidence level, time horizon) to a file
    /// so the model remembers them when loaded later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes risk-specific model data.
    /// </summary>
    /// <param name="reader">Binary reader.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads the saved risk settings from a file.
    /// </para>
    /// </remarks>


}
