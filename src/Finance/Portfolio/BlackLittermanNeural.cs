using AiDotNet.Attributes;
using AiDotNet.Finance.Base;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.LinearAlgebra;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Portfolio;

/// <summary>
/// Neural network adaptation of the Black-Litterman model.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Black-Litterman model combines "market equilibrium" (what everyone thinks)
/// with "investor views" (your specific predictions). This neural version learns to generate
/// these "views" and "confidence levels" from data automatically, blending them with the
/// market baseline to produce robust portfolios.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Neural Black-Litterman model for view-based portfolio optimization
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 10, inputDepth: 1, outputSize: 10);
/// var model = new BlackLittermanNeural&lt;double&gt;(architecture);
///
/// // Or load a pre-trained ONNX model for Bayesian portfolio optimization
/// var onnxModel = new BlackLittermanNeural&lt;double&gt;(architecture, "blacklitterman.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Global Portfolio Optimization", "https://doi.org/10.2469/faj.v48.n5.28")]
public partial class BlackLittermanNeural<T> : PortfolioOptimizerBase<T>
{
    #region Shared Fields

    private readonly BlackLittermanNeuralOptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly int _hiddenDimension;
    private readonly double _dropout;

    #endregion

    /// <summary>
    /// Initializes a new instance of the BlackLittermanNeural model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the BlackLittermanNeural model, BlackLittermanNeural sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public BlackLittermanNeural()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            // The head emits an expected return and a confidence per asset: 2 x the default 10 assets (#2147).
            outputSize: 2 * 10))
    {
    }

    public BlackLittermanNeural(
        NeuralNetworkArchitecture<T> architecture,
        BlackLittermanNeuralOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options?.NumAssets ?? 10, architecture.CalculatedInputSize, lossFunction)
    {
        _options = options ?? new BlackLittermanNeuralOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        SetBaseTrainOptimizer(_optimizer);

        _hiddenDimension = _options.HiddenDimension;
        _dropout = _options.DropoutRate;

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance from ONNX.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the BlackLittermanNeural model, BlackLittermanNeural sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public BlackLittermanNeural(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        BlackLittermanNeuralOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, onnxModelPath, options?.NumAssets ?? 10, architecture.CalculatedInputSize)
    {
        _options = options ?? new BlackLittermanNeuralOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        SetBaseTrainOptimizer(_optimizer);

        _hiddenDimension = _options.HiddenDimension;
        _dropout = _options.DropoutRate;

        InitializeLayers();
    }

    #region Initialization

    /// <summary>
    /// Executes InitializeLayers for the BlackLittermanNeural.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the BlackLittermanNeural model, InitializeLayers builds and wires up model components. This sets up the BlackLittermanNeural architecture before use.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultBlackLittermanNeuralLayers(
                NumFeatures,
                _hiddenDimension,
                _numAssets,
                _dropout));
        }
    }

    #endregion

    /// <summary>He and Litterman's (1999) risk-aversion coefficient δ, the default for the equilibrium returns.</summary>
    public const double DefaultRiskAversion = 2.5;

    /// <summary>He and Litterman's (1999) prior-uncertainty scale τ, the default.</summary>
    public const double DefaultTau = 0.05;

    /// <summary>
    /// The Black-Litterman allocation when only the market data is at hand: the asset covariance is the Ledoit-Wolf
    /// shrinkage estimate from the data's return history, and the equilibrium portfolio is equally weighted.
    /// </summary>
    /// <param name="marketData">The asset return history, [observations, features] with at least two observations;
    /// the first <c>NumAssets</c> columns are the asset returns. It is also the network's input, whose last row gives
    /// the views.</param>
    /// <returns>The posterior weights, summing to 1.</returns>
    /// <remarks>
    /// <para>
    /// The sample covariance of a short history is noisy and often singular, so it is shrunk toward a scaled identity
    /// with the Ledoit-Wolf (2004) optimal intensity, exactly as sklearn's <c>LedoitWolf</c> and PyPortfolioOpt's
    /// <c>CovarianceShrinkage.ledoit_wolf</c> do; the shrunk matrix is always positive definite. Without
    /// market-capitalization data the equilibrium weights are 1/N. Pass both explicitly with
    /// <see cref="OptimizePortfolio(Tensor{T}, Tensor{T}, Tensor{T}, double, double)"/> to override either.
    /// </para>
    /// </remarks>
    public override Vector<T> OptimizePortfolio(Tensor<T> marketData)
    {
        if (marketData is null) throw new ArgumentNullException(nameof(marketData));
        int n = _options.NumAssets;
        int rows = marketData.Rank >= 2 ? marketData.Length / marketData.Shape[marketData.Rank - 1] : 1;
        int columns = marketData.Rank >= 2 ? marketData.Shape[marketData.Rank - 1] : marketData.Length;
        if (rows < 2 || columns < n)
            throw new ArgumentException(
                $"Estimating the covariance needs a return history of at least 2 observations of the {n} assets " +
                $"([observations, >= {n}]); got [{string.Join(", ", marketData.Shape.ToArray())}].",
                nameof(marketData));

        double[] data = marketData.Contiguous().Cast<double>().ToArray();
        var returns = new double[rows * n];
        for (int r = 0; r < rows; r++)
            Array.Copy(data, r * columns, returns, r * n, n);

        double[] covariance = LedoitWolfCovariance(returns, rows, n, out _);
        var market = new double[n];
        for (int i = 0; i < n; i++) market[i] = 1.0 / n;

        return OptimizePortfolio(
            marketData,
            new Tensor<double>(covariance, new[] { n, n }).Cast<T>(),
            new Tensor<double>(market, new[] { n }).Cast<T>());
    }

    /// <summary>
    /// The Ledoit-Wolf shrunk covariance of <paramref name="samples"/> ([rows, features], row-major), as sklearn's
    /// <c>LedoitWolf(assume_centered=False)</c>: <c>(1 − s)·S + s·μ·I</c>, with S the maximum-likelihood sample
    /// covariance (divisor <c>rows</c>), μ = tr(S)/p and s the Ledoit-Wolf (2004) optimal intensity.
    /// </summary>
    internal static double[] LedoitWolfCovariance(double[] samples, int rows, int features, out double shrinkage)
    {
        int p = features;
        var centered = new double[rows * p];
        for (int j = 0; j < p; j++)
        {
            double mean = 0.0;
            for (int r = 0; r < rows; r++) mean += samples[(r * p) + j];
            mean /= rows;
            for (int r = 0; r < rows; r++) centered[(r * p) + j] = samples[(r * p) + j] - mean;
        }

        // S = XᵀX / n and Σ_ij (Σ_k x_ki² x_kj²), sklearn's beta_.
        var scatter = new double[p * p];
        double fourthMoments = 0.0;
        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j < p; j++)
            {
                double cross = 0.0, squares = 0.0;
                for (int r = 0; r < rows; r++)
                {
                    double a = centered[(r * p) + i], b = centered[(r * p) + j];
                    cross += a * b;
                    squares += a * a * b * b;
                }
                scatter[(i * p) + j] = cross;
                fourthMoments += squares;
            }
        }

        var empirical = new double[p * p];
        double trace = 0.0, squaredScatter = 0.0;
        for (int k = 0; k < empirical.Length; k++)
        {
            empirical[k] = scatter[k] / rows;
            squaredScatter += scatter[k] * scatter[k];
        }
        for (int i = 0; i < p; i++) trace += empirical[(i * p) + i];
        double mu = trace / p;

        // sklearn.covariance.ledoit_wolf_shrinkage.
        double delta = squaredScatter / ((double)rows * rows);
        double beta = (1.0 / ((double)p * rows)) * ((fourthMoments / rows) - delta);
        delta = (delta - (2.0 * mu * trace) + (p * mu * mu)) / p;
        beta = Math.Min(beta, delta);
        shrinkage = beta == 0.0 ? 0.0 : beta / delta;

        var shrunk = new double[p * p];
        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j < p; j++)
                shrunk[(i * p) + j] = (1.0 - shrinkage) * empirical[(i * p) + j];
            shrunk[(i * p) + i] += shrinkage * mu;
        }

        return shrunk;
    }

    /// <summary>
    /// The Black-Litterman allocation with the network's views: the posterior expected returns of He and Litterman
    /// (1999), and the unconstrained mean-variance weights they imply.
    /// </summary>
    /// <param name="marketData">The network's input features for one observation (with several rows, the last is
    /// used).</param>
    /// <param name="covariance">The asset covariance Σ, [NumAssets, NumAssets], symmetric positive definite.</param>
    /// <param name="marketWeights">The market-capitalization weights w_mkt, [NumAssets].</param>
    /// <param name="riskAversion">The risk-aversion coefficient δ &gt; 0.</param>
    /// <param name="tau">The scale τ &gt; 0 of the uncertainty of the equilibrium prior, τΣ.</param>
    /// <returns>The weights w* = (δΣ)⁻¹μ_BL, normalized to sum to 1.</returns>
    /// <remarks>
    /// <para>
    /// The network emits 2·NumAssets values: an absolute view Q_i on each asset's return, then a raw uncertainty whose
    /// softplus is the view variance Ω_ii (so Ω is positive definite whatever the network outputs). With the pick
    /// matrix P = I:
    /// </para>
    /// <code>
    /// Π    = δ·Σ·w_mkt
    /// μ_BL = [(τΣ)⁻¹ + Ω⁻¹]⁻¹·[(τΣ)⁻¹Π + Ω⁻¹Q] = Π + τΣ·(τΣ + Ω)⁻¹·(Q − Π)
    /// w*   = (δΣ)⁻¹·μ_BL / 1ᵀ(δΣ)⁻¹·μ_BL
    /// </code>
    /// <para>
    /// The second form of μ_BL is the same matrix identity with one symmetric positive-definite solve instead of
    /// three inverses. Confident views (small Ω_ii) pull μ_BL to Q; uncertain ones leave it at Π, whose weights are
    /// the market weights.
    /// </para>
    /// </remarks>
    public Vector<T> OptimizePortfolio(
        Tensor<T> marketData,
        Tensor<T> covariance,
        Tensor<T> marketWeights,
        double riskAversion = DefaultRiskAversion,
        double tau = DefaultTau)
    {
        if (marketData is null) throw new ArgumentNullException(nameof(marketData));
        int n = _options.NumAssets;
        double[] sigma = CovarianceArray(covariance, n);
        double[] market = VectorArray(marketWeights, n, nameof(marketWeights));

        double[] heads = Predict(marketData).Contiguous().Cast<double>().ToArray();
        if (heads.Length < 2 * n || heads.Length % (2 * n) != 0)
            throw new InvalidOperationException(
                $"The network produced {heads.Length} values; Black-Litterman needs a view and an uncertainty for each " +
                $"of the {n} assets per row (2 x {n}).");
        int offset = heads.Length - (2 * n);
        var views = new double[n];
        var viewVariance = new double[n];
        for (int i = 0; i < n; i++)
        {
            views[i] = heads[offset + i];
            viewVariance[i] = Softplus(heads[offset + n + i]);
        }

        return ToVector(Posterior(sigma, market, views, viewVariance, riskAversion, tau, n));
    }

    /// <summary>
    /// The Black-Litterman allocation with <paramref name="expectedReturns"/> as absolute views on every asset.
    /// </summary>
    /// <param name="expectedReturns">The views Q, [NumAssets].</param>
    /// <param name="covariance">The asset covariance Σ.</param>
    /// <returns>The weights (δΣ)⁻¹μ_BL normalized to sum to 1.</returns>
    /// <remarks>
    /// The moments alone carry no market portfolio or view confidence, so this uses He and Litterman's conventions:
    /// equal market weights, δ = <see cref="DefaultRiskAversion"/>, τ = <see cref="DefaultTau"/>, and view variances
    /// Ω = diag(τΣ), each view as uncertain as the prior. The network is not used: its views come from market data,
    /// through <see cref="OptimizePortfolio(Tensor{T}, Tensor{T}, Tensor{T}, double, double)"/>.
    /// </remarks>
    public override Tensor<T> OptimizeWeights(Tensor<T> expectedReturns, Tensor<T> covariance)
    {
        if (covariance is null) throw new ArgumentNullException(nameof(covariance));
        int n = covariance.Rank == 2 ? covariance.Shape[0] : -1;
        double[] sigma = CovarianceArray(covariance, n);
        double[] views = VectorArray(expectedReturns, n, nameof(expectedReturns));
        var market = new double[n];
        var viewVariance = new double[n];
        for (int i = 0; i < n; i++)
        {
            market[i] = 1.0 / n;
            viewVariance[i] = DefaultTau * sigma[(i * n) + i];
        }

        double[] weights = Posterior(sigma, market, views, viewVariance, DefaultRiskAversion, DefaultTau, n);
        return new Tensor<double>(weights, new[] { n }).Cast<T>();
    }

    /// <summary>The normalized weights (δΣ)⁻¹μ_BL of the Black-Litterman posterior with P = I.</summary>
    private static double[] Posterior(
        double[] sigma, double[] market, double[] views, double[] viewVariance, double riskAversion, double tau, int n)
    {
        if (!(riskAversion > 0.0) || double.IsInfinity(riskAversion))
            throw new ArgumentOutOfRangeException(nameof(riskAversion), riskAversion, "The risk aversion must be positive and finite.");
        if (!(tau > 0.0) || double.IsInfinity(tau))
            throw new ArgumentOutOfRangeException(nameof(tau), tau, "tau must be positive and finite.");

        // Π = δΣw_mkt.
        var prior = new double[n];
        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < n; j++) sum += sigma[(i * n) + j] * market[j];
            prior[i] = riskAversion * sum;
        }

        // μ_BL = Π + τΣ(τΣ + Ω)⁻¹(Q − Π).
        var blended = new double[n * n];
        for (int k = 0; k < blended.Length; k++) blended[k] = tau * sigma[k];
        for (int i = 0; i < n; i++)
        {
            if (!(viewVariance[i] > 0.0))
                throw new ArgumentException("Every view variance must be positive.", nameof(viewVariance));
            blended[(i * n) + i] += viewVariance[i];
        }

        var surprise = new double[n];
        for (int i = 0; i < n; i++) surprise[i] = views[i] - prior[i];
        double[] solved = SolvePositiveDefinite(blended, surprise, n, "tau * covariance + Omega");
        var posterior = new double[n];
        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < n; j++) sum += sigma[(i * n) + j] * solved[j];
            posterior[i] = prior[i] + (tau * sum);
        }

        // w* = (δΣ)⁻¹μ_BL, normalized to the budget 1ᵀw = 1.
        double[] weights = SolvePositiveDefinite(sigma, posterior, n, "covariance");
        double total = 0.0;
        for (int i = 0; i < n; i++) total += weights[i];
        if (!(Math.Abs(total) > 1e-300) || double.IsNaN(total) || double.IsInfinity(total))
            throw new InvalidOperationException(
                "The Black-Litterman weights sum to zero, so they cannot be normalized to a fully invested portfolio.");
        for (int i = 0; i < n; i++) weights[i] /= total; // δ cancels in the normalization
        return weights;
    }

    /// <summary>Solves A·x = b for a symmetric positive-definite A (row-major, n x n) by Cholesky.</summary>
    private static double[] SolvePositiveDefinite(double[] a, double[] b, int n, string name)
    {
        var lower = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = a[(i * n) + j];
                for (int k = 0; k < j; k++) sum -= lower[(i * n) + k] * lower[(j * n) + k];
                if (i == j)
                {
                    if (!(sum > 0.0))
                        throw new ArgumentException($"The {name} matrix is not positive definite.", nameof(a));
                    lower[(i * n) + i] = Math.Sqrt(sum);
                }
                else
                {
                    lower[(i * n) + j] = sum / lower[(j * n) + j];
                }
            }
        }

        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            double sum = b[i];
            for (int k = 0; k < i; k++) sum -= lower[(i * n) + k] * y[k];
            y[i] = sum / lower[(i * n) + i];
        }

        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            double sum = y[i];
            for (int k = i + 1; k < n; k++) sum -= lower[(k * n) + i] * x[k];
            x[i] = sum / lower[(i * n) + i];
        }

        return x;
    }

    private static double[] CovarianceArray(Tensor<T> covariance, int n)
    {
        if (covariance is null) throw new ArgumentNullException(nameof(covariance));
        if (n <= 0 || covariance.Rank != 2 || covariance.Shape[0] != n || covariance.Shape[1] != n)
            throw new ArgumentException($"covariance must be a square [{n}, {n}] matrix (one row per asset).", nameof(covariance));
        return covariance.Contiguous().Cast<double>().ToArray();
    }

    private static double[] VectorArray(Tensor<T> values, int n, string name)
    {
        if (values is null) throw new ArgumentNullException(name);
        if (values.Length != n)
            throw new ArgumentException($"{name} must hold one value per asset ({n}); it holds {values.Length}.", name);
        return values.Contiguous().Cast<double>().ToArray();
    }

    /// <summary>log(1 + eˣ), without overflow for large x.</summary>
    private static double Softplus(double x) => x > 0.0 ? x + Math.Log(1.0 + Math.Exp(-x)) : Math.Log(1.0 + Math.Exp(x));

    private static Vector<T> ToVector(double[] values) => new Tensor<double>(values, new[] { values.Length }).Cast<T>().ToVector();

    #region NeuralNetworkBase Overrides

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
