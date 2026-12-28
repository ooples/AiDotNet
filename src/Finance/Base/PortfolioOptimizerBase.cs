using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.LossFunctions;
using System.IO;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Base class for portfolio optimization models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class implements the <see cref="IPortfolioOptimizer{T}"/> interface
/// and provides common functionality for neural portfolio optimization. It handles
/// asset tracking, metric calculation, and integration with the financial model hierarchy.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation for models that manage investment portfolios.
/// It provides the basic tools needed to decide how much money to put into different assets
/// (stocks, bonds, etc.) to achieve the best balance of risk and return.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Length, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract partial class PortfolioOptimizerBase<T> : FinancialModelBase<T>, IPortfolioOptimizer<T>
{
    /// <inheritdoc/>
    /// <remarks>An architecture may state the feature count, the asset count, or both together (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        NumFeatures > 0 && NumAssets > 0 ? new[] { NumFeatures, NumAssets, NumFeatures * NumAssets } : base.ArchitectureInputSizesFromOptions;

    /// <summary>
    /// The number of assets in the portfolio universe.
    /// </summary>
    protected int _numAssets;

    /// <summary>
    /// Gets the number of assets in the portfolio universe.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The total number of different investments available to choose from.
    /// If you are optimizing a portfolio of 10 tech stocks, this would be 10.
    /// </para>
    /// </remarks>
    public int NumAssets => _numAssets;

    /// <summary>
    /// Closed-form analytic mean-variance optimizer available as a training-free baseline / warm start
    /// alongside the learned weights. Defaults to <see cref="AiDotNet.Finance.Portfolio.MarkowitzOptimizer{T}"/>;
    /// assign a custom <see cref="IMeanVarianceOptimizer{T}"/> (shrinkage covariance, constrained QP, …)
    /// to change the analytic solver.
    /// </summary>
    public IMeanVarianceOptimizer<T> AnalyticOptimizer { get; set; }
        = AiDotNet.Finance.Portfolio.MarkowitzOptimizer<T>.Default;

    /// <summary>
    /// Initializes a new instance of the PortfolioOptimizerBase class for training.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="numAssets">The number of assets.</param>
    /// <param name="numFeatures">The number of input features per asset.</param>
    /// <param name="lossFunction">The loss function for training.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Sets up a new portfolio optimizer from scratch, defining
    /// how many assets it will manage and what data it will use to make decisions.
    /// </para>
    /// </remarks>
    protected PortfolioOptimizerBase(NeuralNetworkArchitecture<T> architecture, int numAssets, int numFeatures = 10, ILossFunction<T>? lossFunction = null)
        : base(architecture, 1, 1, numFeatures, lossFunction)
    {
        if (numAssets <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(numAssets),
                numAssets,
                "numAssets must be greater than 0 to create valid tensor shapes.");
        }
        _numAssets = numAssets;
        Options = new PortfolioOptimizerOptions<T>();
    }

    /// <summary>
    /// Initializes a new instance of the PortfolioOptimizerBase class from a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="numAssets">The number of assets.</param>
    /// <param name="numFeatures">The number of input features per asset.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a portfolio optimizer that has already been trained.
    /// Useful for deploying a strategy without having to re-train it.
    /// </para>
    /// </remarks>
    protected PortfolioOptimizerBase(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, int numAssets, int numFeatures = 10)
        : base(architecture, onnxModelPath, 1, 1, numFeatures)
    {
        if (numAssets <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(numAssets),
                numAssets,
                "numAssets must be greater than 0 to create valid tensor shapes.");
        }
        _numAssets = numAssets;
        Options = new PortfolioOptimizerOptions<T>();
    }

    /// <summary>
    /// Optimizes the portfolio to determine the best asset allocation.
    /// </summary>
    /// <param name="marketData">Input tensor containing market data (prices, volumes, indicators).</param>
    /// <returns>Vector of optimal weights for each asset.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main "decision maker". It looks at the market data
    /// and outputs a list of percentages (weights) summing to 100%.
    /// E.g., [0.4, 0.6] means put 40% in Asset A and 60% in Asset B.
    /// </para>
    /// </remarks>
    public abstract Vector<T> OptimizePortfolio(Tensor<T> marketData);

    /// <summary>
    /// Declares the market-data panel geometry a portfolio optimizer accepts.
    /// </summary>
    /// <remarks>
    /// The constructors above pass a sequence length of 1 because the numeric base requires one,
    /// not because an optimizer reads a sequence split: <see cref="OptimizePortfolio"/> takes a
    /// [lookback, assets] panel and returns one weight per asset, so there is no batch axis to
    /// carry either. Publishing the base sequence split handed every generic caller a rank-3
    /// geometry the allocation surface has no value to supply.
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => new(MinimumRank: 1, MinimumElementCount: 0, ExactRank: 0, MaximumRank: 3);

    /// <summary>
    /// Calculates optimal weights given expected returns and covariance (Traditional optimization).
    /// </summary>
    /// <param name="expectedReturns">Tensor of expected returns for each asset.</param>
    /// <param name="covariance">Covariance matrix tensor representing asset risk relationships.</param>
    /// <returns>Tensor of optimal weights.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses standard financial math (Mean-Variance Optimization) to find weights.
    /// This relies on statistical inputs rather than raw market data. It tries to maximize return
    /// for a given level of risk.
    /// </para>
    /// <para>
    /// The base result is the closed-form mean-variance allocation of <see cref="AnalyticOptimizer"/> for the given
    /// moments: the maximum-Sharpe (tangency) portfolio at a zero risk-free rate, w ∝ Σ⁻¹μ normalized to sum to 1
    /// (Markowitz by default; short positions allowed). A model that allocates from market data does so through
    /// <see cref="OptimizePortfolio"/>; a model whose method consumes the moments overrides this.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> OptimizeWeights(Tensor<T> expectedReturns, Tensor<T> covariance)
    {
        int n = ValidateMoments(expectedReturns, covariance);
        var weights = AnalyticOptimizer.Tangency(expectedReturns.Reshape(new[] { n }).ToVector(), covariance.ToMatrix(), NumOps.Zero);
        return Tensor<T>.FromVector(weights);
    }

    /// <summary>
    /// Computes the risk contribution of each asset to the total portfolio risk.
    /// </summary>
    /// <param name="weights">Current portfolio weights.</param>
    /// <param name="covariance">Covariance matrix.</param>
    /// <returns>Tensor of risk contributions.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Calculates how much risk each asset adds to the portfolio.
    /// This helps you see if one volatile stock is dominating your risk profile,
    /// even if you don't own much of it.
    /// </para>
    /// <para>
    /// The Euler decomposition of portfolio volatility: RC_i = w_i·(Σw)_i / √(wᵀΣw). The contributions sum to the
    /// portfolio volatility; a zero-variance portfolio has zero contributions.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> ComputeRiskContribution(Tensor<T> weights, Tensor<T> covariance)
    {
        var w = ValidateWeights(weights, covariance);
        var covarianceTimesWeights = CovarianceTimes(covariance, w);
        T volatility = NumOps.Sqrt(ClampNonNegative(Engine.TensorSum(Engine.TensorMultiply(w, covarianceTimesWeights))));
        if (!NumOps.GreaterThan(volatility, NumOps.Zero))
            return new Tensor<T>(new[] { w.Length });
        return Engine.TensorDivideScalar(Engine.TensorMultiply(w, covarianceTimesWeights), volatility);
    }

    /// <summary>
    /// Calculates the expected return of the portfolio.
    /// </summary>
    /// <param name="weights">Portfolio weights.</param>
    /// <param name="expectedReturns">Expected returns for each asset.</param>
    /// <returns>The expected total return.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A simple weighted average. If you own 50% of Stock A (return 10%)
    /// and 50% of Stock B (return 20%), your expected return is 15%.
    /// </para>
    /// <para>The portfolio's expected return wᵀμ.</para>
    /// </remarks>
    public virtual T CalculateExpectedReturn(Tensor<T> weights, Tensor<T> expectedReturns)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (expectedReturns is null) throw new ArgumentNullException(nameof(expectedReturns));
        if (expectedReturns.Length != weights.Length)
            throw new ArgumentException(
                $"expectedReturns has {expectedReturns.Length} entries for {weights.Length} weights.", nameof(expectedReturns));
        return Engine.TensorSum(Engine.TensorMultiply(
            weights.Reshape(new[] { weights.Length }), expectedReturns.Reshape(new[] { weights.Length })));
    }

    /// <summary>
    /// Calculates the volatility (standard deviation) of the portfolio.
    /// </summary>
    /// <param name="weights">Portfolio weights.</param>
    /// <param name="covariance">Covariance matrix.</param>
    /// <returns>The portfolio volatility.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Measures the overall "bounciness" of the portfolio value.
    /// Because assets can move in opposite directions (hedging), the portfolio volatility
    /// is usually less than the sum of individual volatilities.
    /// </para>
    /// <para>The portfolio's volatility √(wᵀΣw).</para>
    /// </remarks>
    public virtual T CalculateVolatility(Tensor<T> weights, Tensor<T> covariance)
    {
        var w = ValidateWeights(weights, covariance);
        return NumOps.Sqrt(ClampNonNegative(Engine.TensorSum(Engine.TensorMultiply(w, CovarianceTimes(covariance, w)))));
    }

    /// <summary>
    /// Calculates the Sharpe Ratio of the portfolio.
    /// </summary>
    /// <param name="weights">Portfolio weights.</param>
    /// <param name="expectedReturns">Expected returns.</param>
    /// <param name="covariance">Covariance matrix.</param>
    /// <param name="riskFreeRate">The risk-free rate of return.</param>
    /// <returns>The Sharpe Ratio.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The single most common metric for portfolio quality.
    /// It asks: "Is the extra return I'm getting worth the extra risk I'm taking?"
    /// A ratio > 1 is generally considered good.
    /// </para>
    /// <para>The ex-ante Sharpe ratio (wᵀμ − r_f) / √(wᵀΣw).</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The portfolio has zero variance, so the ratio is undefined.</exception>
    public virtual T CalculateSharpeRatio(Tensor<T> weights, Tensor<T> expectedReturns, Tensor<T> covariance, T riskFreeRate)
    {
        T volatility = CalculateVolatility(weights, covariance);
        if (!NumOps.GreaterThan(volatility, NumOps.Zero))
            throw new ArgumentException("The portfolio has zero variance under this covariance; its Sharpe ratio is undefined.", nameof(weights));
        return NumOps.Divide(NumOps.Subtract(CalculateExpectedReturn(weights, expectedReturns), riskFreeRate), volatility);
    }

    /// <summary>Checks the moments and returns the number of assets.</summary>
    private static int ValidateMoments(Tensor<T> expectedReturns, Tensor<T> covariance)
    {
        if (expectedReturns is null) throw new ArgumentNullException(nameof(expectedReturns));
        int n = RequireSquare(covariance);
        if (expectedReturns.Length != n)
            throw new ArgumentException(
                $"expectedReturns has {expectedReturns.Length} entries for a {n}x{n} covariance.", nameof(expectedReturns));
        return n;
    }

    /// <summary>Checks the weights against the covariance and returns them as a rank-1 tensor.</summary>
    private static Tensor<T> ValidateWeights(Tensor<T> weights, Tensor<T> covariance)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        int n = RequireSquare(covariance);
        if (weights.Length != n)
            throw new ArgumentException($"{weights.Length} weights for a {n}x{n} covariance.", nameof(weights));
        return weights.Reshape(new[] { n });
    }

    private static int RequireSquare(Tensor<T> covariance)
    {
        if (covariance is null) throw new ArgumentNullException(nameof(covariance));
        if (covariance.Rank != 2 || covariance.Shape[0] != covariance.Shape[1] || covariance.Shape[0] == 0)
            throw new ArgumentException("covariance must be a non-empty square [assets, assets] matrix.", nameof(covariance));
        return covariance.Shape[0];
    }

    /// <summary>Σw as a rank-1 tensor.</summary>
    private Tensor<T> CovarianceTimes(Tensor<T> covariance, Tensor<T> weights)
    {
        int n = weights.Length;
        return Engine.Reshape(Engine.TensorMatMul(covariance, Engine.Reshape(weights, new[] { n, 1 })), new[] { n });
    }

    private T ClampNonNegative(T value) => NumOps.GreaterThan(value, NumOps.Zero) ? value : NumOps.Zero;

    /// <summary>
    /// Gets metrics for portfolio optimizer evaluation.
    /// </summary>
    /// <returns>Dictionary of portfolio metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary of the optimizer's status, including
    /// the number of assets it manages and the most recent training error.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> GetPortfolioMetrics()
    {
        var metrics = base.GetFinancialMetrics();
        metrics["NumAssets"] = NumOps.FromDouble(_numAssets);
        return metrics;
    }

    /// <summary>
    /// Gets overall financial metrics for the model.
    /// </summary>
    /// <returns>Dictionary of financial metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Consolidates metrics. For portfolio optimizers,
    /// this returns the portfolio-specific metrics defined above.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics() => GetPortfolioMetrics();

    /// <summary>
    /// Generates a forecast using the native model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="quantiles">Optional quantiles.</param>
    /// <returns>Forecasted weights as a tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Adapts the optimizer to the standard forecasting interface.
    /// In this context, the "forecast" is the set of optimal portfolio weights for the next period.
    /// This method uses Forward directly instead of OptimizePortfolio to avoid
    /// infinite recursion (Predict → Forecast → ForecastNative → OptimizePortfolio → Predict).
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // Uses Forward directly to avoid recursion with OptimizePortfolio
        // (OptimizePortfolio may call Predict which calls Forecast which calls ForecastNative)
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
    /// Scores every asset of a <c>[lookback, assets]</c> window (or each window of a <c>[batch, lookback, assets]</c>
    /// batch) from its own token: <paramref name="assetTokens"/> turns a window into <c>[assets, features]</c>, the
    /// layers run with the assets as the sequence axis, and the result is one score per asset, <c>[assets]</c> (or
    /// <c>[batch, assets]</c>).
    /// </summary>
    /// <remarks>
    /// The layers act on each token with shared weights and attend across assets without positions, so permuting
    /// the assets permutes the scores the same way, and every token carries the window's most recent observations.
    /// A trunk that embedded each time row instead scored the assets from the oldest row and tied each output to an
    /// asset's column index (#3004).
    /// </remarks>
    protected Tensor<T> ScoreAssetTokens(Tensor<T> input, Func<Tensor<T>, Tensor<T>> assetTokens)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (assetTokens is null) throw new ArgumentNullException(nameof(assetTokens));
        if (input.Rank == 2)
            return ScoreWindow(input, assetTokens);
        if (input.Rank != 3)
            throw new ArgumentException(
                $"Expected a [lookback, assets] window or a [batch, lookback, assets] batch; got rank {input.Rank}.",
                nameof(input));

        int batch = input.Shape[0];
        var rows = new Tensor<T>[batch];
        for (int b = 0; b < batch; b++)
        {
            var window = Engine.Reshape(Engine.TensorNarrow(input, 0, b, 1).Contiguous(), new[] { input.Shape[1], input.Shape[2] });
            rows[b] = ScoreWindow(window, assetTokens);
        }

        return Engine.TensorStack(rows, 0);
    }

    private Tensor<T> ScoreWindow(Tensor<T> window, Func<Tensor<T>, Tensor<T>> assetTokens)
    {
        var current = assetTokens(window);
        foreach (var layer in Layers)
            current = layer.Forward(current);

        // The stack reads one token per asset and must emit one score per asset ([assets] or [assets, 1]): a custom
        // head with several channels would otherwise be flattened and its channels read as other assets' scores.
        int assets = window.Shape[1];
        bool perAssetScore = current.Shape[0] == assets
            && (current.Rank == 1 || (current.Rank == 2 && current.Shape[1] == 1));
        if (!perAssetScore)
            throw new InvalidOperationException(
                $"The layer stack must map {assets} asset tokens to one score per asset ([{assets}] or [{assets}, 1]); " +
                $"got [{string.Join(", ", current.Shape.ToArray())}].");
        return Engine.Reshape(current, new[] { assets });
    }

    /// <summary>
    /// Validates the input tensor shape.
    /// </summary>
    /// <param name="input">Input tensor to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks if the input data has the correct dimensions (e.g., correct
    /// number of features) before optimization begins, preventing crashes.
    /// </para>
    /// </remarks>
    protected override void ValidateInputShape(Tensor<T> input)
    {
        // Basic validation
        if (input.Rank < 2) throw new ArgumentException("Input must be at least 2D.");
    }

    /// <summary>
    /// Serializes portfolio-specific model data.
    /// </summary>
    /// <param name="writer">Binary writer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves portfolio settings (like the number of assets) to a file
    /// so the model configuration can be restored later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes portfolio-specific model data.
    /// </summary>
    /// <param name="reader">Binary reader.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads portfolio settings from a file.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Core training logic for the portfolio optimizer.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="target">Target tensor.</param>
    /// <param name="output">Model output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the learning step. It calculates how far the model's
    /// proposed weights were from the ideal weights (or utility), and updates the model.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Tensor<T> input, Tensor<T> target, Tensor<T> output)
    {
        // Default training implementation
        SetTrainingMode(true);
        try
        {
            // Backward pass would be implemented here or in derived classes
        }
        finally
        {
            SetTrainingMode(false);
        }
    }
}
