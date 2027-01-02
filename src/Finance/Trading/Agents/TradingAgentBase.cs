using AiDotNet.Attributes;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.LossFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Validation;

namespace AiDotNet.Finance.Trading.Agents;

/// <summary>
/// Base class for financial trading agents using reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// TradingAgentBase extends the standard RL agent infrastructure with financial-specific
/// functionality. It provides common implementation for portfolio tracking, risk management,
/// and financial metrics that all trading agents share.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation for AI trading agents:
///
/// <b>The Key Insight:</b>
/// Trading is a sequential decision-making problem perfectly suited for RL.
/// The agent observes market conditions, makes trading decisions, and learns from
/// the resulting profits or losses. Over many training episodes, it learns strategies
/// that maximize risk-adjusted returns.
///
/// <b>Architecture:</b>
/// - Inherits from ReinforcementLearningAgentBase (standard RL functionality)
/// - Implements ITradingAgent (financial-specific methods)
/// - Adds portfolio tracking (values, returns, drawdown)
/// - Adds financial metrics (Sharpe ratio, win rate)
/// - Integrates risk management (position limits, VaR constraints)
///
/// <b>How Trading Agents Learn:</b>
/// 1. Observe market state (prices, volumes, indicators)
/// 2. Take action (buy, sell, adjust positions)
/// 3. Receive reward (returns, risk-adjusted returns)
/// 4. Store experience in replay buffer
/// 5. Sample experiences and update neural network
/// 6. Repeat thousands of times until convergence
/// </para>
/// </remarks>
public abstract partial class TradingAgentBase<T> : ReinforcementLearningAgentBase<T>, ITradingAgent<T>
{
    #region Fields

    /// <summary>
    /// Options specific to financial trading.
    /// </summary>
    protected readonly TradingAgentOptions<T> TradingOptions;

    /// <summary>
    /// Position-sizing strategy used to translate a signal/edge into a capital fraction. Defaults to the
    /// Kelly criterion (<see cref="AiDotNet.Finance.Portfolio.KellyCriterion{T}"/>); assign a custom
    /// <see cref="IPositionSizer{T}"/> (fixed-fraction, volatility-target, …) to change sizing behavior.
    /// </summary>
    public IPositionSizer<T> PositionSizer { get; set; } = AiDotNet.Finance.Portfolio.KellyCriterion<T>.Default;

    /// <summary>
    /// Option-pricing strategy for options-aware agents (valuation / Greeks / implied vol). Defaults to
    /// closed-form Black-Scholes (<see cref="AiDotNet.Finance.Options.BlackScholes{T}"/>); assign a custom
    /// <see cref="IOptionPricer{T}"/> (binomial tree, Heston, a learned surface, …) to change pricing.
    /// </summary>
    public IOptionPricer<T> OptionPricer { get; set; } = AiDotNet.Finance.Options.BlackScholes<T>.Default;

    /// <summary>
    /// History of portfolio values over time.
    /// </summary>
    protected readonly List<T> PortfolioHistory;

    /// <summary>
    /// History of individual trade P&amp;L values.
    /// </summary>
    protected readonly List<T> TradeHistory;

    /// <summary>
    /// Current portfolio value.
    /// </summary>
    protected T _portfolioValue;

    /// <summary>
    /// Initial capital at the start of trading.
    /// </summary>
    protected T _initialCapital;

    /// <summary>
    /// Tracks peak portfolio value for drawdown calculation.
    /// </summary>
    protected T _peakValue;

    /// <summary>
    /// Count of profitable trades.
    /// </summary>
    protected int _winningTrades;

    /// <summary>
    /// Total number of trades executed.
    /// </summary>
    protected int _totalTrades;

    /// <summary>
    /// The neural networks this agent owns: policy, value, Q and target networks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This mirrors <see cref="DeepReinforcementLearningAgentBase{T}"/>'s <c>Networks</c> list. A trading
    /// agent derives from <see cref="ReinforcementLearningAgentBase{T}"/> directly, whose
    /// <see cref="ReinforcementLearningAgentBase{T}.Dispose"/> releases nothing, so without this list a
    /// disposed PPO/DQN/A2C/SAC agent left every network it had built -- with its pooled weight
    /// buffers, GPU allocations and compiled training plans -- alive until the garbage collector ran.
    /// Every concrete agent adds each network it constructs here, and <see cref="Dispose"/> releases them.
    /// </para>
    /// <para>
    /// This is lifecycle bookkeeping only, not a parameter surface. The concrete agents' own fields
    /// declare whether each network is trainable or a target buffer; registering this mixed-role
    /// aggregate as trainable would alias the target networks under the wrong role.
    /// </para>
    /// </remarks>
    [ExternalState]
    protected readonly List<INeuralNetwork<T>> Networks = new List<INeuralNetwork<T>>();

    /// <summary>
    /// Makes <paramref name="network"/>'s own <c>Train</c> / fused training steps use Adam at
    /// <see cref="TradingAgentOptions{T}.LearningRate"/>.
    /// </summary>
    /// <remarks>
    /// A network built without an optimizer falls back to its own default (Adam at 5e-4), and an agent that then
    /// calls <c>network.Train(...)</c> never read <c>LearningRate</c>: FinancialA2CAgent, MarketMakingAgent and
    /// FinRLAgent(A2C) gave identical updates at learning rates 1e-6 and 0.1 (#3004). Agents that train networks
    /// through their <c>Train</c> methods install the configured rate here, as FinancialPPOAgent and
    /// FinancialSACAgent do with their own Adam instances.
    /// </remarks>
    protected void UseConfiguredLearningRate(INeuralNetwork<T> network)
    {
        if (network is not NeuralNetworkBase<T> trainable)
        {
            return;
        }

        trainable.SetBaseTrainOptimizer(new AiDotNet.Optimizers.AdamOptimizer<T, AiDotNet.Tensors.LinearAlgebra.Tensor<T>, AiDotNet.Tensors.LinearAlgebra.Tensor<T>>(trainable,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, AiDotNet.Tensors.LinearAlgebra.Tensor<T>, AiDotNet.Tensors.LinearAlgebra.Tensor<T>>
            {
                InitialLearningRate = NumOps.ToDouble(TradingOptions.LearningRate),
            }));
    }

    #endregion

    #region ITradingAgent Properties

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This summarizes how much extra return the strategy gets
    /// per unit of risk. Higher values mean better risk-adjusted performance.
    /// </para>
    /// </remarks>
    public T SharpeRatio => CalculateSharpeRatio();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the largest drop from a previous peak in portfolio
    /// value. It tells you the worst loss the strategy experienced.
    /// </para>
    /// </remarks>
    public T MaxDrawdown => CalculateMaxDrawdown();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the total growth (or loss) of the portfolio since
    /// trading started, expressed as a percentage.
    /// </para>
    /// </remarks>
    public T CumulativeReturn => CalculateCumulativeReturn();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the percentage of trades that made money.
    /// It measures consistency, but not how big the wins or losses were.
    /// </para>
    /// </remarks>
    public T WinRate => CalculateWinRate();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The total count of trades the agent has executed so far.
    /// </para>
    /// </remarks>
    public int TotalTrades => _totalTrades;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The current dollar (or unit) value of the portfolio.
    /// </para>
    /// </remarks>
    public T PortfolioValue => _portfolioValue;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The starting amount of capital the agent began trading with.
    /// </para>
    /// </remarks>
    public T InitialCapital => _initialCapital;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the TradingAgentBase class.
    /// </summary>
    /// <param name="options">Configuration options for the trading agent.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The constructor sets up everything the trading agent needs:
    /// - Initializes the base RL agent (neural networks, replay buffer)
    /// - Sets initial capital for portfolio tracking
    /// - Creates empty histories for metrics calculation
    /// - Configures trading-specific parameters (transaction costs, position limits)
    /// </para>
    /// </remarks>
    protected TradingAgentBase(TradingAgentOptions<T> options)
        : this(options, new MeanSquaredErrorLoss<T>())
    {
    }

    /// <summary>
    /// For an agent whose loss is not squared error when the options name none. The caller's options stay as they are, so
    /// two agents can share them.
    /// </summary>
    private protected TradingAgentBase(TradingAgentOptions<T> options, ILossFunction<T> defaultLoss)
        : base(CreateBaseOptions(options, defaultLoss))
    {
        Guard.NotNull(options);
        TradingOptions = options;
        _initialCapital = options.InitialCapital;
        _portfolioValue = options.InitialCapital;
        _peakValue = options.InitialCapital;
        _winningTrades = 0;
        _totalTrades = 0;
        PortfolioHistory = new List<T> { options.InitialCapital };
        TradeHistory = new List<T>();
    }

    /// <summary>
    /// Ensures a trading network architecture has valid input/output sizes and default layers.
    /// </summary>
    /// <param name="architecture">The user-provided neural network architecture.</param>
    /// <param name="expectedInputSize">Expected input size for the agent network.</param>
    /// <param name="expectedOutputSize">Expected output size for the agent network.</param>
    /// <param name="hiddenLayerCount">Optional uniform hidden-layer count (default 2 when only the width is
    /// given). Passing either this or <paramref name="hiddenLayerSize"/> overrides
    /// <see cref="TradingAgentOptions{T}.HiddenLayers"/> for this network.</param>
    /// <param name="hiddenLayerSize">Optional uniform hidden-layer width (default 64 when only the count is
    /// given); see <paramref name="hiddenLayerCount"/>.</param>
    /// <remarks>
    /// <para>
    /// When the architecture carries no layers, the agent builds a ReLU multilayer perceptron with one hidden
    /// layer per entry of <see cref="TradingAgentOptions{T}.HiddenLayers"/> (default <c>[64, 64]</c>) and a
    /// task-typed output layer (linear for the <c>Regression</c> task type every trading network uses).
    /// Caller-supplied layers are used as-is. The network's weight-initialization seed is derived from
    /// <see cref="TradingAgentOptions{T}.Seed"/> (see <see cref="ApplyNetworkSeed"/>).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Trading agents need a neural network with the right input and output sizes:
    /// </para>
    /// <para>
    /// - The <b>input size</b> must match the number of features in the market state.
    /// - The <b>output size</b> must match the number of actions the agent can take.
    /// </para>
    /// <para>
    /// If you don't provide custom layers in the architecture, this method fills in a sensible
    /// default multilayer perceptron, sized by <c>HiddenLayers</c>, so the agent can start learning immediately.
    /// </para>
    /// </remarks>
    protected void EnsureDefaultLayers(
        NeuralNetworkArchitecture<T> architecture,
        int expectedInputSize,
        int expectedOutputSize,
        int? hiddenLayerCount = null,
        int? hiddenLayerSize = null)
    {
        if (architecture is null)
            throw new ArgumentNullException(nameof(architecture));
        if (hiddenLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenLayerCount), "Hidden-layer count cannot be negative.");

        if (architecture.CalculatedInputSize != expectedInputSize)
            throw new ArgumentException($"Architecture input size {architecture.CalculatedInputSize} does not match expected {expectedInputSize}.", nameof(architecture));

        if (architecture.OutputSize != expectedOutputSize)
            throw new ArgumentException($"Architecture output size {architecture.OutputSize} does not match expected {expectedOutputSize}.", nameof(architecture));

        ApplyNetworkSeed(architecture);

        if (architecture.Layers.Count == 0)
        {
            // An explicit (legacy) uniform count/size from a derived agent wins; otherwise the option applies.
            var hiddenSizes = hiddenLayerCount.HasValue || hiddenLayerSize.HasValue
                ? Enumerable.Repeat(hiddenLayerSize ?? 64, hiddenLayerCount ?? 2).ToArray()
                : GetHiddenLayerSizes();
            AddSeededDefaultLayers(architecture, () => LayerHelper<T>.CreateFeedForwardLayers(
                architecture,
                hiddenSizes,
                expectedOutputSize));
        }
    }

    /// <summary>
    /// The hidden-layer widths for agent-built networks, from <see cref="TradingAgentOptions{T}.HiddenLayers"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The option is null or contains a non-positive width.</exception>
    protected int[] GetHiddenLayerSizes()
    {
        var sizes = TradingOptions.HiddenLayers
            ?? throw new ArgumentException("TradingAgentOptions.HiddenLayers must not be null.", nameof(TradingOptions));
        foreach (int size in sizes)
        {
            if (size <= 0)
            {
                throw new ArgumentException(
                    $"TradingAgentOptions.HiddenLayers contains a non-positive width ({size}).", nameof(TradingOptions));
            }
        }

        return (int[])sizes.Clone();
    }

    /// <summary>
    /// Counts the networks this agent has seeded, so each one (actor, critic, Q-network, ...) derives a
    /// distinct weight-initialization seed from the single options seed.
    /// </summary>
    private int _networkSeedOrdinal;

    /// <summary>
    /// Pins a reproducible weight-initialization seed on an agent network's architecture.
    /// </summary>
    /// <param name="architecture">The architecture the agent is about to build a network from.</param>
    /// <remarks>
    /// <para>
    /// When <see cref="TradingAgentOptions{T}.Seed"/> is set and the architecture carries no
    /// <see cref="NeuralNetworkArchitecture{T}.RandomSeed"/> of its own, the architecture gets a seed derived
    /// from the options seed and the network's construction ordinal. Weight initialization then no longer
    /// depends on the process-shared RNG, so two agents built with the same options seed start from
    /// bit-identical weights. An explicit architecture seed always wins; with no seed at all the
    /// production (non-reproducible) initialization is unchanged.
    /// </para>
    /// <para>
    /// Call once per network, in construction order, before the network is created. Layers the caller
    /// constructed before handing the architecture over were already initialized-or-seeded by the caller;
    /// seed those through the architecture or the layers themselves if they must be reproducible.
    /// </para>
    /// </remarks>
    protected void ApplyNetworkSeed(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture is null)
            throw new ArgumentNullException(nameof(architecture));

        int ordinal = _networkSeedOrdinal++;
        // An agent's own options seed is more specific than the process-wide fallback a test harness may set, so
        // only a seed set on this architecture suppresses the derivation.
        if (!architecture.HasExplicitRandomSeed && TradingOptions.Seed is int seed)
        {
            architecture.RandomSeed = unchecked((int)(((uint)seed * 2654435761u) ^ ((uint)(ordinal + 1) * 40503u)));
        }
    }

    /// <summary>
    /// Builds an agent's default layers under the architecture's weight-initialization seed and appends them.
    /// </summary>
    /// <remarks>
    /// Layer constructors take their per-layer seed from the ambient initialization-seed scope, which a model
    /// normally resets when IT is constructed. Default layers are built before the network exists, so without
    /// resetting the scope here they would inherit whatever scope the previously constructed model left
    /// behind — making their weights depend on unrelated, earlier work.
    /// </remarks>
    protected static void AddSeededDefaultLayers(
        NeuralNetworkArchitecture<T> architecture,
        Func<IEnumerable<ILayer<T>>> buildLayers)
    {
        if (architecture is null)
            throw new ArgumentNullException(nameof(architecture));
        if (buildLayers is null)
            throw new ArgumentNullException(nameof(buildLayers));

        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(architecture.RandomSeed);
        architecture.Layers.AddRange(buildLayers().ToList());
    }

    /// <summary>
    /// Creates base RL options from trading options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, CreateBaseOptions builds and wires up model components. This sets up the TradingAgentBase architecture before use.
    /// </para>
    /// </remarks>
    private static ReinforcementLearningOptions<T> CreateBaseOptions(TradingAgentOptions<T> options, ILossFunction<T> defaultLoss)
    {
        if (options == null) throw new ArgumentNullException(nameof(options));
        options.Validate();

        return new ReinforcementLearningOptions<T>
        {
            LearningRate = options.LearningRate,
            DiscountFactor = options.DiscountFactor,
            LossFunction = options.LossFunction ?? defaultLoss,
            Seed = options.Seed,
            BatchSize = options.BatchSize,
            ReplayBufferSize = options.ReplayBufferSize,
            TargetUpdateFrequency = options.TargetUpdateFrequency,
            WarmupSteps = options.WarmupSteps,
            EpsilonStart = options.EpsilonStart,
            EpsilonEnd = options.EpsilonEnd,
            EpsilonDecay = options.EpsilonDecay
        };
    }

    #endregion

    #region ITradingAgent Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, SelectTradingAction performs a supporting step in the workflow. It keeps the TradingAgentBase architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public virtual Vector<T> SelectTradingAction(Vector<T> marketState, bool training = true)
    {
        return SelectAction(marketState, training);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, ExecuteTradeWithRiskManagement estimates risk values. This is the core signal the TradingAgentBase architecture focuses on.
    /// </para>
    /// </remarks>
    public virtual Vector<T> ExecuteTradeWithRiskManagement(Vector<T> marketState, T riskBudget)
    {
        var baseAction = SelectTradingAction(marketState, training: false);

        // Apply position size limits based on risk budget
        return ApplyRiskConstraints(baseAction, riskBudget);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, ResetTrading performs a supporting step in the workflow. It keeps the TradingAgentBase architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public virtual void ResetTrading(T initialCapital)
    {
        _initialCapital = initialCapital;
        _portfolioValue = initialCapital;
        _peakValue = initialCapital;
        _winningTrades = 0;
        _totalTrades = 0;
        PortfolioHistory.Clear();
        PortfolioHistory.Add(initialCapital);
        TradeHistory.Clear();
        ResetEpisode();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, GetTradingMetrics calculates evaluation metrics. This summarizes how the TradingAgentBase architecture is performing.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> GetTradingMetrics()
    {
        var baseMetrics = base.GetMetrics();

        // Add financial metrics
        baseMetrics["SharpeRatio"] = SharpeRatio;
        baseMetrics["MaxDrawdown"] = MaxDrawdown;
        baseMetrics["CumulativeReturn"] = CumulativeReturn;
        baseMetrics["WinRate"] = WinRate;
        baseMetrics["TotalTrades"] = NumOps.FromDouble(_totalTrades);
        baseMetrics["PortfolioValue"] = _portfolioValue;
        baseMetrics["InitialCapital"] = _initialCapital;

        return baseMetrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, StoreTradingExperience performs a supporting step in the workflow. It keeps the TradingAgentBase architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public virtual void StoreTradingExperience(Vector<T> marketState, Vector<T> action, T reward,
        Vector<T> nextMarketState, bool done, T pnl)
        => StoreTradingExperience(marketState, action, reward, nextMarketState, done, pnl, null);

    /// <summary>Stores a trade with a snapshot of the legal actions at its resulting state.</summary>
    public virtual void StoreTradingExperience(Vector<T> marketState, Vector<T> action, T reward,
        Vector<T> nextMarketState, bool done, T pnl, bool[]? nextLegalActions)
    {
        StoreExperience(marketState, action, reward, nextMarketState, done, nextLegalActions);

        // Track trade P&L
        if (!NumOps.Equals(pnl, NumOps.Zero))
        {
            TradeHistory.Add(pnl);
            _totalTrades++;
            if (NumOps.GreaterThan(pnl, NumOps.Zero))
            {
                _winningTrades++;
            }
        }

        // Update portfolio value
        _portfolioValue = NumOps.Add(_portfolioValue, pnl);
        PortfolioHistory.Add(_portfolioValue);

        // Update peak for drawdown calculation
        if (NumOps.GreaterThan(_portfolioValue, _peakValue))
        {
            _peakValue = _portfolioValue;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, TrainOnExperiences performs a training step. This updates the TradingAgentBase architecture so it learns from data.
    /// </para>
    /// </remarks>
    public virtual T TrainOnExperiences()
    {
        return Train();
    }

    #endregion

    #region Financial Metrics Calculation

    /// <summary>
    /// Calculates the Sharpe ratio from portfolio history.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Sharpe ratio is calculated as:
    /// (Average Return - Risk-Free Rate) / Standard Deviation of Returns
    ///
    /// This measures how much excess return you get per unit of risk.
    /// We annualize assuming 252 trading days per year.
    /// </para>
    /// </remarks>
    protected virtual T CalculateSharpeRatio() => ComputeSharpeRatio(PortfolioHistory, TradingOptions.RiskFreeRate);

    /// <summary>
    /// Annualized Sharpe ratio of the simple returns of <paramref name="history"/> over steps whose previous value is
    /// positive: <c>(mean - riskFreeRate / 252) / std * sqrt(252)</c> with the sample (n - 1) standard deviation;
    /// zero with fewer than two valid returns or a degenerate standard deviation.
    /// </summary>
    /// <remarks>
    /// The number of valid returns is counted in <c>int</c>: a 0/1 sum in Half stops growing at 2048, which would
    /// skew the mean and the variance of any longer history.
    /// </remarks>
    internal static T ComputeSharpeRatio(IReadOnlyList<T> history, double riskFreeRate)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (history.Count < 2) return ops.Zero;

        // Simple returns over steps whose previous value is positive.
        var engine = AiDotNetEngine.Current;
        int steps = history.Count - 1;
        var values = new Tensor<T>(history.ToArray(), new[] { history.Count });
        var prev = engine.TensorSlice(values, new[] { 0 }, new[] { steps });
        var curr = engine.TensorSlice(values, new[] { 1 }, new[] { steps });
        var valid = engine.TensorGreaterThan(prev, ops.Zero);
        int count = (int)engine.TensorCountNonzero(valid);
        if (count < 2) return ops.Zero;

        var zeros = new Tensor<T>(new[] { steps });
        var safePrev = engine.TensorWhere(valid, prev, engine.TensorAddScalar(zeros, ops.One));
        var returns = engine.TensorWhere(valid, engine.TensorDivide(engine.TensorSubtract(curr, prev), safePrev), zeros);

        // Widen returns before centering and reducing; the count remains an integer even for Half histories.
        var wideReturns = returns.Cast<double>();
        double meanReturn = engine.TensorSum(wideReturns) / count;
        var deviations = engine.TensorWhere(valid.Cast<double>(), engine.TensorSubtractScalar(wideReturns, meanReturn),
            new Tensor<double>(new[] { steps }));
        double stdDev = Math.Sqrt(TensorReductionHelper.SumOfSquares(engine, deviations) / (count - 1));
        return stdDev < 1e-10 ? ops.Zero
            : ops.FromDouble((meanReturn - riskFreeRate / 252.0) / stdDev * Math.Sqrt(252));
    }

    /// <summary>
    /// Calculates the maximum drawdown from portfolio history.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Maximum drawdown measures the worst loss from a peak.
    /// It's calculated by finding the largest percentage decline from any historical
    /// high point. This tells you the worst-case scenario an investor would have faced.
    /// </para>
    /// </remarks>
    protected virtual T CalculateMaxDrawdown()
    {
        if (PortfolioHistory.Count < 2) return NumOps.Zero;

        // Running peak (cumulative max), drawdown (peak - value) / peak where the peak is positive.
        var engine = AiDotNetEngine.Current;
        var history = new Tensor<T>(PortfolioHistory.ToArray(), new[] { PortfolioHistory.Count });
        var peak = engine.TensorCumMax(history, 0);
        var positive = engine.TensorGreaterThan(peak, NumOps.Zero);
        var safePeak = engine.TensorWhere(positive, peak, engine.TensorAddScalar(new Tensor<T>(new[] { history.Length }), NumOps.One));
        var drawdown = engine.TensorWhere(
            positive, engine.TensorDivide(engine.TensorSubtract(peak, history), safePeak), new Tensor<T>(new[] { history.Length }));
        T maxDrawdown = engine.TensorMaxValue(drawdown);
        return NumOps.GreaterThan(maxDrawdown, NumOps.Zero) ? maxDrawdown : NumOps.Zero;
    }

    /// <summary>
    /// Calculates the cumulative return since trading began.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Cumulative return is simply:
    /// (Current Portfolio Value - Initial Capital) / Initial Capital
    ///
    /// A return of 0.5 means 50% profit, -0.2 means 20% loss.
    /// </para>
    /// </remarks>
    protected virtual T CalculateCumulativeReturn()
    {
        if (!NumOps.GreaterThan(_initialCapital, NumOps.Zero)) return NumOps.Zero;

        return NumOps.Divide(
            NumOps.Subtract(_portfolioValue, _initialCapital),
            _initialCapital);
    }

    /// <summary>
    /// Calculates the win rate (percentage of profitable trades).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Win rate is simply the number of winning trades
    /// divided by total trades. A 60% win rate means 6 out of 10 trades were
    /// profitable. Note that win rate alone doesn't determine profitability -
    /// the size of wins vs losses matters too.
    /// </para>
    /// </remarks>
    protected virtual T CalculateWinRate()
    {
        if (_totalTrades == 0) return NumOps.Zero;

        return NumOps.FromDouble((double)_winningTrades / _totalTrades);
    }

    #endregion

    #region Warmup

    /// <summary>
    /// Whether a replay-based agent is still in its <see cref="TradingAgentOptions{T}.WarmupSteps"/> warmup and
    /// must skip this gradient update.
    /// </summary>
    /// <param name="storedTransitions">Transitions currently held in the agent's replay buffer.</param>
    /// <remarks>
    /// The threshold is capped at <see cref="TradingAgentOptions{T}.ReplayBufferSize"/> so a warmup larger than
    /// the buffer cannot block training forever. A one-shot supervised <c>Train(state, target)</c> update is
    /// never gated, matching the library's other replay agents.
    /// </remarks>
    protected bool IsInWarmup(int storedTransitions)
    {
        if (SupervisedUpdateRequested)
        {
            return false;
        }

        int threshold = Math.Min(Math.Max(0, TradingOptions.WarmupSteps), Math.Max(1, TradingOptions.ReplayBufferSize));
        return storedTransitions < threshold;
    }

    #endregion

    #region Exploration

    /// <summary>
    /// Draws a standard-normal sample N(0, 1) from the agent's seeded <see cref="ReinforcementLearningAgentBase{T}.Random"/>
    /// stream (Box-Muller), so exploration noise is zero-mean, symmetric, and reproducible under
    /// <see cref="TradingAgentOptions{T}.Seed"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Exploration noise must be as likely to push a position down as up; a
    /// one-sided draw (for example a uniform value in [0, 0.1)) silently biases every exploratory trade.</para>
    /// </remarks>
    protected double NextStandardNormal()
    {
        // 1 - U maps [0, 1) to (0, 1], so the logarithm is always finite.
        double u1 = 1.0 - Random.NextDouble();
        double u2 = Random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>
    /// Returns <paramref name="action"/> plus independent zero-mean Gaussian noise with standard deviation
    /// <paramref name="standardDeviation"/> in every component, drawn from the agent's seeded stream.
    /// </summary>
    protected Vector<T> AddGaussianExplorationNoise(Vector<T> action, double standardDeviation)
    {
        // The noise sigma * z, one standard-normal draw per component in master's order, each formed in double and
        // rounded to T once (rounding z and sigma to T first would add two roundings); then action + noise.
        var raw = new double[action.Length];
        for (int i = 0; i < raw.Length; i++)
        {
            raw[i] = standardDeviation * NextStandardNormal();
        }
        var noise = new Tensor<T>(new[] { action.Length }, new Vector<T>(Array.ConvertAll(raw, NumOps.FromDouble)));

        return AiDotNetEngine.Current.TensorAdd(Tensor<T>.FromVector(action), noise).ToVector();
    }

    /// <summary>
    /// Returns <paramref name="action"/> plus independent zero-mean Gaussian noise whose standard deviation
    /// is <paramref name="standardDeviations"/>[i] in component i, drawn from the agent's seeded stream.
    /// </summary>
    /// <remarks>
    /// The per-component overload exists for agents whose exploration width is itself learned (the SAC
    /// actor's state-independent log-std), where a single scalar sigma would throw that parameter away.
    /// </remarks>
    protected Vector<T> AddGaussianExplorationNoise(Vector<T> action, Vector<T> standardDeviations)
    {
        if (action is null) throw new ArgumentNullException(nameof(action));
        if (standardDeviations is null) throw new ArgumentNullException(nameof(standardDeviations));
        if (standardDeviations.Length != action.Length)
        {
            throw new ArgumentException(
                $"Expected {action.Length} standard deviations, got {standardDeviations.Length}.",
                nameof(standardDeviations));
        }

        // Unit-variance noise from the scalar overload (one standard-normal draw per component, in order),
        // then action + sigma_i * z_i on the whole vector.
        var draws = Tensor<T>.FromVector(AddGaussianExplorationNoise(new Vector<T>(action.Length), 1.0));
        var engine = AiDotNetEngine.Current;
        return engine.TensorAdd(
            Tensor<T>.FromVector(action), engine.TensorMultiply(draws, Tensor<T>.FromVector(standardDeviations))).ToVector();
    }

    /// <summary>
    /// Log-density of a diagonal Gaussian N(mean, diag(exp(logStd)^2)) at <paramref name="action"/>, summed
    /// over action dimensions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the log-probability of the behaviour policy an agent with a deterministic actor head plus
    /// Gaussian exploration actually follows, which is exactly the <c>log pi(a|s)</c> the SAC soft value
    /// target needs. Computed with engine operations in double and rounded to <typeparamref name="T"/> once: in
    /// Half <c>exp(logStd)</c> underflows to zero below about -17.3 (inside SAC's [-20, 2] log-std range), and
    /// dividing by it gave NaN or infinity where the density is finite (about 19.08 at logStd = -20).
    /// </para>
    /// </remarks>
    protected T GaussianLogProbability(Vector<T> action, Vector<T> mean, Vector<T> logStds)
        => GaussianLogDensity(action, mean, logStds);

    /// <summary>The computation behind <see cref="GaussianLogProbability"/>, which holds no agent state.</summary>
    internal static T GaussianLogDensity(Vector<T> action, Vector<T> mean, Vector<T> logStds)
    {
        if (action is null) throw new ArgumentNullException(nameof(action));
        if (mean is null) throw new ArgumentNullException(nameof(mean));
        if (logStds is null) throw new ArgumentNullException(nameof(logStds));

        // sum_i -0.5 * z_i^2 - logStd_i - 0.5 * log(2 pi), z = (a - mu) / exp(logStd).
        var engine = AiDotNetEngine.Current;
        var logStd = Tensor<T>.FromVector(logStds).Cast<double>();
        var z = engine.TensorMultiply(
            engine.TensorSubtract(Tensor<T>.FromVector(action).Cast<double>(), Tensor<T>.FromVector(mean).Cast<double>()),
            engine.TensorExp(engine.TensorNegate(logStd)));
        double quadratic = -0.5 * engine.TensorSum(engine.TensorMultiply(z, z));
        double normalizer = 0.5 * Math.Log(2.0 * Math.PI) * action.Length;
        return MathHelper.GetNumericOperations<T>().FromDouble(quadratic - engine.TensorSum(logStd) - normalizer);
    }

    /// <summary>
    /// Differential entropy of a diagonal Gaussian with the given log standard deviations, summed over
    /// action dimensions: <c>sum_i (logStd_i + 0.5*log(2*pi*e))</c>.
    /// </summary>
    protected static double GaussianEntropy(IReadOnlyList<double> logStds)
    {
        if (logStds is null) throw new ArgumentNullException(nameof(logStds));

        double half = 0.5 * (1.0 + Math.Log(2.0 * Math.PI));
        double total = 0.0;
        for (int i = 0; i < logStds.Count; i++)
        {
            total += logStds[i] + half;
        }

        return total;
    }

    #endregion

    #region Target Networks

    /// <summary>
    /// Polyak (soft) update of a target network: <c>target &lt;- tau*source + (1-tau)*target</c>.
    /// </summary>
    /// <param name="source">The online network being trained.</param>
    /// <param name="target">The target network to move toward it.</param>
    /// <param name="tau">Interpolation coefficient in [0, 1]; 1 is a hard copy.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> A target network is a slowly-moving copy of the network being trained. It
    /// supplies the bootstrap value in the temporal-difference target, and moving it slowly is what keeps
    /// that target from chasing its own updates.</para>
    /// </remarks>
    protected void SoftUpdateTargetNetwork(INeuralNetwork<T> source, INeuralNetwork<T> target, double tau)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (tau < 0.0 || tau > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(tau), tau, "Tau must be in [0, 1].");
        }

        var sourceParameters = source.GetParameters();
        var targetParameters = target.GetParameters();
        if (sourceParameters.Length != targetParameters.Length)
        {
            throw new InvalidOperationException(
                $"Target network has {targetParameters.Length} parameters but the online network has "
                + $"{sourceParameters.Length}; they must share an architecture.");
        }

        T tauT = NumOps.FromDouble(tau);
        T oneMinusTau = NumOps.FromDouble(1.0 - tau);
        var engine = AiDotNetEngine.Current;
        var blended = engine.TensorAdd(
            engine.TensorMultiplyScalar(Tensor<T>.FromVector(sourceParameters), tauT),
            engine.TensorMultiplyScalar(Tensor<T>.FromVector(targetParameters), oneMinusTau)).ToVector();

        target.UpdateParameters(blended);
    }

    #endregion

    #region Reward Shaping

    /// <summary>
    /// Applies <see cref="TradingAgentOptions{T}.RewardScale"/> to a reward before it is stored.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Trading rewards are fractional returns — often 1e-4 or smaller — which leaves a critic regressing on
    /// targets far below the scale its initialization and learning rate assume. RewardScale multiplies the
    /// reward so the value function trains in a sane numeric range. Scaling the reward rescales the value
    /// function and the advantages by the same constant; it does not change which policy is optimal.
    /// </para>
    /// <para><b>For Beginners:</b> If your rewards are tiny numbers the agent barely notices them. Turning
    /// RewardScale up makes the same signal bigger without changing what counts as a good trade.</para>
    /// </remarks>
    protected T ScaleReward(T reward)
    {
        // Scaling unconditionally rather than short-circuiting an exactly-1.0 scale: RewardScale is
        // validated positive and finite, and multiplying by one is an identity, so the guard only
        // traded a negligible multiply for an exact floating-point comparison.
        double scale = TradingOptions.RewardScale;
        return NumOps.Multiply(reward, NumOps.FromDouble(scale));
    }

    /// <summary>
    /// Rejects a transition whose vectors do not match the configured state and action widths, before it
    /// can reach the replay buffer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="ReplayBuffer"/> performs no shape validation, and every batched update derives its
    /// dimensions from the FIRST sampled experience and then indexes every other row with those
    /// dimensions. One short vector stored today therefore surfaces much later as an out-of-range index or
    /// a network shape error inside an unrelated training step, with nothing pointing back at the call that
    /// stored it. Validating at the public entry point keeps the failure at its cause.
    /// </para>
    /// <para><b>For Beginners:</b> This checks that the numbers you hand the agent are the size it was
    /// built for, and complains immediately if not, instead of failing confusingly much later.</para>
    /// </remarks>
    protected void ValidateTransitionShape(Vector<T> state, Vector<T> action, Vector<T> nextState)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (action is null) throw new ArgumentNullException(nameof(action));
        if (nextState is null) throw new ArgumentNullException(nameof(nextState));

        if (state.Length != TradingOptions.StateSize)
        {
            throw new ArgumentException(
                $"State length {state.Length} must match StateSize {TradingOptions.StateSize}.", nameof(state));
        }

        if (nextState.Length != TradingOptions.StateSize)
        {
            throw new ArgumentException(
                $"NextState length {nextState.Length} must match StateSize {TradingOptions.StateSize}.",
                nameof(nextState));
        }

        if (action.Length != TradingOptions.ActionSize)
        {
            throw new ArgumentException(
                $"Action length {action.Length} must match ActionSize {TradingOptions.ActionSize}.",
                nameof(action));
        }
    }

    #endregion

    #region Risk Management

    /// <summary>
    /// Applies risk constraints to a trading action.
    /// </summary>
    /// <param name="action">Raw trading action from the policy.</param>
    /// <param name="riskBudget">Maximum risk allowed.</param>
    /// <returns>Risk-constrained trading action.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method ensures the agent doesn't take on too much risk.
    /// Even if the neural network wants to go 100% long, risk limits might scale this down.
    /// This is crucial in real trading to prevent catastrophic losses.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ApplyRiskConstraints(Vector<T> action, T riskBudget)
    {
        // Default implementation: scale positions if they exceed risk budget
        T maxPositionSize = TradingOptions.MaxPositionSize;
        // Clip each position to [-max, max] (|v| > max -> sign(v) * max), then scale by min(riskBudget, 1).
        var engine = AiDotNetEngine.Current;
        var values = Tensor<T>.FromVector(action);
        var tooLarge = engine.TensorGreaterThan(engine.TensorAbs(values), maxPositionSize);
        var negative = engine.TensorLessThan(values, NumOps.Zero);
        var cap = engine.TensorAddScalar(new Tensor<T>(new[] { action.Length }), maxPositionSize);
        var signedCap = engine.TensorWhere(negative, engine.TensorNegate(cap), cap);
        var clipped = engine.TensorWhere(tooLarge, signedCap, values);

        T riskMultiplier = NumOps.LessThan(riskBudget, NumOps.One) ? riskBudget : NumOps.One;
        return engine.TensorMultiplyScalar(clipped, riskMultiplier).ToVector();
    }

    /// <summary>
    /// Calculates reward with optional risk adjustment.
    /// </summary>
    /// <param name="rawReturn">Raw return from the trade.</param>
    /// <returns>Risk-adjusted reward for training.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The reward signal tells the agent how well it did.
    /// Using raw returns can lead to high-risk strategies. Risk-adjusted rewards
    /// penalize variance, encouraging the agent to find stable profitable strategies.
    /// </para>
    /// </remarks>
    protected virtual T CalculateReward(T rawReturn)
    {
        if (!TradingOptions.UseRiskAdjustedReward)
        {
            return rawReturn;
        }

        // Subtract penalty for variance (encourages stable returns)
        // This is a simple approximation; more sophisticated methods exist
        T variancePenalty = NumOps.Multiply(
            NumOps.FromDouble(TradingOptions.VariancePenalty),
            NumOps.Multiply(rawReturn, rawReturn));

        return NumOps.Subtract(rawReturn, variancePenalty);
    }

    #endregion

    #region Override Base Class

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, ResetEpisode performs a supporting step in the workflow. It keeps the TradingAgentBase architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        Episodes++;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TradingAgentBase model, GetMetrics calculates evaluation metrics. This summarizes how the TradingAgentBase architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetMetrics()
    {
        return GetTradingMetrics();
    }

    /// <summary>
    /// Disposes the agent and every network it owns.
    /// </summary>
    /// <remarks>
    /// Each network is released at most once, even when two of the agent's fields (or two agents)
    /// hold the same instance, and calling this method again is harmless: disposal goes through
    /// the same process-wide once-only guard that <see cref="NeuralNetworkBase{T}"/> uses for its layers.
    /// A network whose <c>Dispose</c> throws does not stop the others from being released; every
    /// failure is reported afterwards: a single failure is rethrown unchanged (same type and stack), two or
    /// more together in one <see cref="AggregateException"/>.
    /// </remarks>
    /// <exception cref="AggregateException">Two or more networks threw from <c>Dispose</c>.</exception>
    public override void Dispose()
    {
        try
        {
            DisposeOnceGuard.DisposeAll(Networks, GetType().Name);
        }
        finally
        {
            base.Dispose();
        }
    }

    #endregion
}
