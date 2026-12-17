using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.ReinforcementLearning;
using AiDotNet.Tensors;
using AiDotNet.Validation;

namespace AiDotNet.Finance.Trading.Environments;

/// <summary>
/// Base environment for financial trading simulations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TradingEnvironment implements common portfolio bookkeeping for RL trading:
/// positions, cash balance, portfolio value, and windowed market observations.
/// Derived environments specialize how actions are interpreted.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the "market simulator" shared by all trading
/// environments. It feeds price data to agents, executes trades, and computes
/// rewards based on portfolio changes.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var NumOps = MathHelper.GetNumericOperations&lt;double&gt;();
/// // TradingEnvironment is abstract; use StockTradingEnvironment or MarketMakingEnvironment
/// // Example with StockTradingEnvironment for single-asset discrete trading:
/// var marketData = new Tensor&lt;double&gt;(new[] { 1000, 1 });
/// var env = new StockTradingEnvironment&lt;double&gt;(
///     marketData, windowSize: 20, initialCapital: NumOps.FromDouble(10000.0),
///     tradeSize: NumOps.FromDouble(1.0));
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation corrected. arXiv 2011.09607 is the FinRL LIBRARY paper, a different work; this title is the
// ICAIF 2020 ensemble-strategy paper (Yang, Liu, Zhong & Walid), whose arXiv posting is 2511.12120 —
// the late id is genuine, the paper was only posted to arXiv well after publication.
[ResearchPaper("Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy",
    "https://arxiv.org/abs/2511.12120",
    Year = 2020,
    Authors = "Hongyang Yang, Xiao-Yang Liu, Shan Zhong, Anwar Walid")]
public abstract partial class TradingEnvironment<T> : IEnvironment<T>, IMaskedActionEnvironment<T>
{
    protected readonly INumericOperations<T> NumOps;
    protected IEngine Engine => AiDotNetEngine.Current;
    protected readonly Tensor<T> MarketData;
    protected readonly int WindowSize;
    protected readonly int NumAssets;
    protected readonly T InitialCapital;
    /// <summary>
    /// Cost per unit of trade value actually in force.
    /// </summary>
    /// <remarks>
    /// Seeded from the constructor's <c>transactionCost</c> argument and REPLACED (never added to) by
    /// <see cref="ApplyAgentOverrides"/> when an agent supplies its own. Not readonly for exactly that
    /// reason; there is only ever one cost in force.
    /// </remarks>
    protected double TransactionCost;
    protected readonly bool AllowShortSelling;
    protected readonly bool RandomStart;
    protected readonly int MaxEpisodeLength;

    private Random _random;
    private int _currentStep;
    private int _episodeStep;
    [AiDotNet.Attributes.TrainableParameter]
    protected Vector<T> _positions;
    protected T _cash;
    protected T _portfolioValue;

    /// <inheritdoc/>
    public int ObservationSpaceDimension => (WindowSize * NumAssets) + NumAssets + 1;

    /// <inheritdoc/>
    public abstract int ActionSpaceSize { get; }

    /// <inheritdoc/>
    public abstract bool IsContinuousActionSpace { get; }

    /// <summary>
    /// Gets the environment random number generator.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Environments sometimes need randomness (like random starts).
    /// This property exposes the RNG so derived environments can stay consistent with seeding.
    /// </para>
    /// </remarks>
    protected Random Random => _random;

    /// <summary>
    /// Initializes a new trading environment.
    /// </summary>
    /// <param name="marketData">Market data tensor shaped [time, assets].</param>
    /// <param name="windowSize">Number of historical steps in each observation.</param>
    /// <param name="initialCapital">Starting cash for the portfolio.</param>
    /// <param name="transactionCost">Transaction cost rate (e.g., 0.001).</param>
    /// <param name="allowShortSelling">Whether negative positions are allowed.</param>
    /// <param name="randomStart">Whether to start episodes at random indices.</param>
    /// <param name="maxEpisodeLength">Maximum steps per episode (0 = full data).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You provide the price history, choose how many
    /// past steps the agent sees, and set basic trading rules (capital, costs, shorts).
    /// </para>
    /// </remarks>
    protected TradingEnvironment(
        Tensor<T> marketData,
        int windowSize,
        T initialCapital,
        double transactionCost = 0.001,
        bool allowShortSelling = true,
        bool randomStart = false,
        int maxEpisodeLength = 0,
        int? seed = null)
    {
        Guard.NotNull(marketData);
        MarketData = marketData;
        WindowSize = windowSize;
        InitialCapital = initialCapital;
        TransactionCost = transactionCost;
        AllowShortSelling = allowShortSelling;
        RandomStart = randomStart;
        MaxEpisodeLength = maxEpisodeLength;

        NumOps = MathHelper.GetNumericOperations<T>();
        _random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();

        ValidateMarketData();
        NumAssets = MarketData.Shape[1];
        _positions = new Vector<T>(NumAssets);
        _cash = InitialCapital;
        _portfolioValue = InitialCapital;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Reset starts a fresh trading episode. It clears
    /// positions, restores cash, and returns the initial market observation.
    /// </para>
    /// </remarks>
    public Vector<T> Reset()
    {
        _positions = new Vector<T>(NumAssets);
        _cash = InitialCapital;
        _portfolioValue = InitialCapital;
        _episodeStep = 0;

        _currentStep = WindowSize;
        if (RandomStart)
        {
            int maxStart = MarketData.Shape[0] - 1;
            if (maxStart > WindowSize)
            {
                _currentStep = _random.Next(WindowSize, maxStart);
            }
        }

        // Derived environments reset their own per-episode state here, after the base bookkeeping is
        // fresh and BEFORE the first observation of the new episode is built from it.
        OnReset();

        return BuildObservation(_currentStep);
    }

    /// <summary>
    /// Applies an agent's friction settings to this environment, where the agent's value REPLACES the
    /// environment's own.
    /// </summary>
    /// <param name="options">The agent's options. Only the properties it actually set are applied.</param>
    /// <remarks>
    /// <para>
    /// <b>Precedence, in one sentence:</b> an option left <c>null</c> means "unset" and the environment keeps
    /// the value it was constructed with; an option that is set REPLACES that value. The two are never summed,
    /// so a cost or penalty configured in both places is applied exactly once.
    /// </para>
    /// <para>
    /// This exists because the agent and the environment are separate objects with no other seam between
    /// them: <c>TradingAgentOptions.TransactionCost</c> looks authoritative but the environment is what
    /// actually charges the cost. Rather than leave the agent-side setting silently unread, or add it on top
    /// of the environment's (which would charge twice), calling this makes the agent's value win explicitly.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Configure frictions in whichever place is convenient. If you set them on the
    /// agent, they win; if you leave them alone, whatever the environment was built with applies.
    /// </para>
    /// </remarks>
    internal virtual void ApplyAgentOverrides(AiDotNet.Models.Options.TradingAgentOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));

        if (options.TransactionCost is double transactionCost)
        {
            TransactionCost = transactionCost;
        }
    }

    /// <summary>
    /// Resets per-episode state owned by a derived environment. Called by <see cref="Reset"/> after the base
    /// positions, cash, portfolio value and start index have been reset, and before the first observation of
    /// the new episode is built.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Override this when a subclass keeps its own episode state (reward statistics, drawdown peaks,
    /// turnover, inventory, ...) so that every episode starts from the same baseline without callers having
    /// to remember a separate reset call. The base implementation does nothing. The base
    /// <see cref="Random"/> stream has already been used for the random start (if any), so drawing from it
    /// here stays reproducible under a fixed seed.
    /// </para>
    /// <para><b>For Beginners:</b> <see cref="Reset"/> clears the shared portfolio bookkeeping; this hook is
    /// where a specialized environment clears anything extra it remembers between steps.</para>
    /// </remarks>
    protected virtual void OnReset()
    {
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Step executes one trading decision: it applies the
    /// agent's action, updates the portfolio, and returns the next observation
    /// with a reward and done flag.
    /// </para>
    /// </remarks>
    public virtual (Vector<T> NextState, T Reward, bool Done, Dictionary<string, object> Info) Step(Vector<T> action)
    {
        if (action == null)
        {
            throw new ArgumentNullException(nameof(action));
        }

        var prices = GetPricesAt(_currentStep);
        T previousValue = _portfolioValue;

        // Execute at day t's prices, then advance and mark the portfolio at day t + 1 (FinRL StockTradingEnv), so
        // the reward is the consequence of this action: its costs plus the price move of the exposure it created.
        // Revaluing at day t credited each action's price move to the NEXT step's reward, whatever action was
        // taken there, and never rewarded the exposure of an episode's last action.
        ApplyAction(action, prices);

        _currentStep++;
        _episodeStep++;

        var valuationPrices = _currentStep < MarketData.Shape[0] ? GetPricesAt(_currentStep) : prices;
        UpdatePortfolioValue(valuationPrices);

        T reward = ComputeReward(previousValue, _portfolioValue);

        bool done = _currentStep >= MarketData.Shape[0]
            || (MaxEpisodeLength > 0 && _episodeStep >= MaxEpisodeLength);

        int observationStep = Math.Min(_currentStep, MarketData.Shape[0] - 1);
        var nextState = BuildObservation(observationStep);

        var info = new Dictionary<string, object>
        {
            ["step"] = _currentStep,
            ["portfolioValue"] = (_portfolioValue ?? throw new InvalidOperationException("_portfolioValue is null where it is required.")),
            ["cash"] = (_cash ?? throw new InvalidOperationException("_cash is null where it is required.")),
            ["positions"] = _positions
        };

        // Mirror the legal-action mask into the info dictionary under the conventional key, so a consumer
        // holding only the step result can read it without a reference to the environment. The property
        // remains the authority; this is the PettingZoo/Shimmy/RLlib convention, and the entry is simply
        // absent when the environment does not restrict actions.
        //
        // CLONED, not aliased. LegalActionMask is an overridable property, and the natural override returns a
        // reusable bool[] field recomputed in place each step. Storing that reference would leave every info
        // dictionary ever returned pointing at the SAME array, so a replay buffer or trajectory log would find
        // every past step wearing the CURRENT step's legality — a corruption that reads as a plausible mask
        // rather than as an error. An info entry is a snapshot of one step by construction, so it owns a copy.
        var mask = LegalActionMask;
        if (mask is not null)
        {
            info[ActionMasking.ActionMaskKey] = (bool[])mask.Clone();
        }

        return (nextState, reward, done, info);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Seeding lets you get reproducible randomness,
    /// which is helpful for debugging trading strategies.
    /// </para>
    /// </remarks>
    public void Seed(int seed)
    {
        _random = RandomHelper.CreateSeededRandom(seed);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is a placeholder for cleanup. Most simple
    /// environments do not need special disposal logic.
    /// </para>
    /// </remarks>
    public void Close()
    {
        // No unmanaged resources to release.
    }

    /// <summary>
    /// Applies the trading action to update positions and cash.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each environment interprets actions differently.
    /// This method is where "buy/sell/hold" or "target weights" becomes real trades.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Which discrete actions are legal in the current state, or <see langword="null"/> when every action is.
    /// </summary>
    /// <remarks>
    /// <para><b>Defaults to no restriction, so no existing environment changes behaviour.</b> A subclass that
    /// models legality — an options book where the account is cleared only for certain structures, a venue
    /// that cannot short a given name — overrides this, and the mask reaches the policy through both this
    /// property and the <c>action_mask</c> entry in <see cref="Step"/>'s info dictionary.</para>
    ///
    /// <para>The property exists ALONGSIDE the info entry because <see cref="Reset"/> returns only an
    /// observation: an agent choosing its first action of an episode has no step result to read, and
    /// "the mask applies from the second action onward" would be a quietly wrong contract.</para>
    ///
    /// <para>Meaningful only for discrete action spaces; see
    /// <see cref="IMaskedActionEnvironment{T}.LegalActionMask"/> for why a continuous space returns null
    /// rather than pretending an index set exists.</para>
    /// </remarks>
    public virtual bool[]? LegalActionMask => null;

    protected abstract void ApplyAction(Vector<T> action, Vector<T> prices);

    /// <summary>
    /// Builds an observation vector for a specific time step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The observation includes recent prices plus the
    /// current portfolio state so the agent knows what it holds.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> BuildObservation(int step)
    {
        // Layout: the WindowSize rows ending at step (rows outside the data stay zero), then the positions, then cash.
        var observation = new Vector<T>(ObservationSpaceDimension);
        var target = observation.AsWritableSpan();

        int start = step - WindowSize + 1;
        int first = Math.Max(start, 0);
        int last = Math.Min(step, MarketData.Shape[0] - 1);
        if (last >= first)
        {
            MarketData.Data.Span.Slice(first * NumAssets, (last - first + 1) * NumAssets)
                .CopyTo(target.Slice((first - start) * NumAssets));
        }

        int positionsOffset = WindowSize * NumAssets;
        _positions.AsSpan().CopyTo(target.Slice(positionsOffset, NumAssets));
        target[positionsOffset + NumAssets] = _cash;
        return observation;
    }

    /// <summary>
    /// Computes the reward from portfolio value changes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> By default, reward is the percentage change in portfolio value.
    /// Positive rewards mean the strategy made money, negative rewards mean losses.
    /// </para>
    /// </remarks>
    protected virtual T ComputeReward(T previousValue, T currentValue)
    {
        if (NumOps.Compare(previousValue, NumOps.Zero) == 0)
        {
            return NumOps.Zero;
        }

        return NumOps.Divide(NumOps.Subtract(currentValue, previousValue), previousValue);
    }

    /// <summary>
    /// Gets current prices at the specified time step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This extracts the price vector for all assets at a single time step.
    /// </para>
    /// </remarks>
    protected Vector<T> GetPricesAt(int step)
    {
        var prices = new Vector<T>(NumAssets);
        MarketData.Data.Span.Slice(step * NumAssets, NumAssets).CopyTo(prices.AsWritableSpan());
        return prices;
    }

    /// <summary>
    /// Updates the portfolio value based on current prices.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Portfolio value = cash + sum(positions * prices).
    /// This keeps track of how much the account is worth after each step.
    /// </para>
    /// </remarks>
    protected void UpdatePortfolioValue(Vector<T> prices)
    {
        T value = _cash;
        value = NumOps.Add(value, Engine.DotProduct(_positions, prices));
        _portfolioValue = value;
    }

    /// <summary>
    /// Executes a trade for a specific asset.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This helper applies trading costs and adjusts cash/positions
    /// for a buy or sell action.
    /// </para>
    /// </remarks>
    protected void ExecuteTrade(int assetIndex, T quantity, T price)
    {
        T tradeValue = NumOps.Multiply(quantity, price);
        bool isBuy = NumOps.Compare(quantity, NumOps.Zero) > 0;

        if (!AllowShortSelling && !isBuy)
        {
            T newPosition = NumOps.Add(_positions[assetIndex], quantity);
            if (NumOps.Compare(newPosition, NumOps.Zero) < 0)
            {
                quantity = NumOps.Negate(_positions[assetIndex]);
                tradeValue = NumOps.Multiply(quantity, price);
            }
        }

        if (isBuy)
        {
            T cost = NumOps.Multiply(tradeValue, NumOps.FromDouble(1.0 + TransactionCost));
            if (NumOps.Compare(_cash, cost) < 0)
            {
                return;
            }
            _cash = NumOps.Subtract(_cash, cost);
            _positions[assetIndex] = NumOps.Add(_positions[assetIndex], quantity);
        }
        else
        {
            T proceeds = NumOps.Multiply(NumOps.Abs(tradeValue), NumOps.FromDouble(1.0 - TransactionCost));
            _cash = NumOps.Add(_cash, proceeds);
            _positions[assetIndex] = NumOps.Add(_positions[assetIndex], quantity);
        }
    }

    /// <summary>
    /// Validates that market data is usable for trading.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The environment needs a 2D tensor with time and asset dimensions.
    /// This check prevents shape errors during simulation.
    /// </para>
    /// </remarks>
    private void ValidateMarketData()
    {
        if (MarketData.Rank != 2)
        {
            throw new ArgumentException("Market data must be 2D [time, assets].", nameof(MarketData));
        }

        if (WindowSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(WindowSize));
        }

        if (MarketData.Shape[0] <= WindowSize)
        {
            throw new ArgumentException("Market data must have more rows than the window size.", nameof(MarketData));
        }
    }
}
