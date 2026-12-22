using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using Newtonsoft.Json;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Represents a Generalized Autoregressive Conditional Heteroskedasticity (GARCH) model for time series with changing volatility.
/// </summary>
/// <remarks>
/// <para>
/// The GARCH model is specifically designed for time series data that exhibits volatility clustering, where periods of high 
/// volatility are followed by periods of high volatility, and periods of low volatility are followed by periods of low volatility.
/// It combines a mean model (typically an ARIMA model) with a variance model that captures the conditional heteroskedasticity.
/// </para>
/// <para><b>For Beginners:</b> GARCH models help predict both the value and the uncertainty of financial data.
/// 
/// Think of it like weather forecasting:
/// - Regular forecasting predicts the temperature (the mean value)
/// - GARCH also predicts how much the temperature might vary (the volatility)
/// 
/// For example, with stock prices:
/// - Some days, prices barely change (low volatility)
/// - Other days, prices swing wildly up and down (high volatility)
/// - Often, volatile periods tend to cluster together (volatility clustering)
/// 
/// GARCH helps model this behavior by:
/// - Using one model to predict the average price (mean model)
/// - Using another model to predict how much prices might fluctuate (volatility model)
/// 
/// This is especially useful for financial risk management, option pricing, and trading strategies.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var returnsMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var returnsVector = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a GARCH(1,1) model for modeling financial volatility clustering
/// var options = new GARCHModelOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GARCHModel&lt;double&gt;(options))
///     .Build(returnsMatrix, returnsVector);
/// // Predict gives the conditional mean; PredictVariance gives the conditional variance of the next steps.
/// Vector&lt;double&gt; meanForecast = result.Predict(inputMatrix);
/// Vector&lt;double&gt; volatilityForecast = result.PredictVariance(4);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Generalized Autoregressive Conditional Heteroskedasticity", "https://doi.org/10.1016/0304-4076(86)90063-1", Year = 1986, Authors = "Tim Bollerslev")]
public partial class GARCHModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// The configuration options for the GARCH model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Contains the settings for the GARCH model, such as the orders of the ARCH and GARCH components,
    /// the mean model to use, and other configuration parameters that control the model's behavior.
    /// </para>
    /// <para><b>For Beginners:</b> This holds all the settings that define how the model works.
    /// 
    /// These options include:
    /// - How many past squared errors to consider (ARCH order)
    /// - How many past volatilities to consider (GARCH order)
    /// - What model to use for predicting average values
    /// - Other technical settings that control the model's behavior
    /// 
    /// It's like a recipe that specifies all the ingredients and proportions
    /// needed to create the model.
    /// </para>
    /// </remarks>
    private GARCHModelOptions<T> _garchOptions;

    /// <summary>
    /// The model used to forecast the mean (average value) of the time series.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is typically an ARIMA model that captures the average behavior of the time series.
    /// The GARCH model then models the variance of the residuals (errors) from this mean model.
    /// </para>
    /// <para><b>For Beginners:</b> This predicts the expected value, not the volatility.
    /// 
    /// The mean model:
    /// - Forecasts the average or expected value at each time point
    /// - Is usually an ARIMA model, which captures patterns in the data values
    /// - Works independently of the volatility modeling
    /// 
    /// For example, with stock prices, the mean model might predict that
    /// tomorrow's price will be $100, while the GARCH component predicts
    /// how much that price might vary from the $100 prediction.
    /// </para>
    /// </remarks>
    private ITimeSeriesModel<T> _meanModel;

    /// <summary>
    /// The constant term in the GARCH variance equation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This parameter represents the baseline level of variance in the GARCH model.
    /// It ensures that the conditional variance always has a minimum level, even when
    /// past squared residuals and past variances are close to zero.
    /// </para>
    /// <para><b>For Beginners:</b> This is the minimum level of volatility in the model.
    /// 
    /// Omega (Ï‰):
    /// - Sets a baseline or minimum level of volatility
    /// - Ensures the model never predicts zero volatility
    /// - Represents the long-term average contribution to volatility
    /// 
    /// Think of it as the "background" volatility that's always present,
    /// even during the calmest market periods.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _omega; // Constant term in variance equation

    /// <summary>
    /// The coefficients for the ARCH terms in the variance equation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These coefficients determine how much the conditional variance depends on past squared residuals.
    /// Higher values indicate a stronger reaction of volatility to recent shocks or surprises in the data.
    /// </para>
    /// <para><b>For Beginners:</b> These determine how much recent surprises affect volatility.
    /// 
    /// Alpha (Î±) coefficients:
    /// - Measure how sensitive volatility is to recent surprises or shocks
    /// - Higher values mean volatility reacts strongly to new information
    /// - Lower values mean volatility is more stable
    /// 
    /// For example, if a stock has high alpha values, a sudden price jump
    /// will cause the model to predict higher volatility in the near future.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _alpha; // ARCH coefficients

    /// <summary>
    /// The coefficients for the GARCH terms in the variance equation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These coefficients determine how much the conditional variance depends on past conditional variances.
    /// Higher values indicate a stronger persistence of volatility over time.
    /// </para>
    /// <para><b>For Beginners:</b> These determine how persistent volatility is over time.
    /// 
    /// Beta (Î²) coefficients:
    /// - Measure how much current volatility depends on past volatility
    /// - Higher values mean volatility persists for longer periods
    /// - Lower values mean volatility dissipates more quickly
    /// 
    /// For example, if a stock has high beta values, a period of high volatility
    /// will likely be followed by more periods of high volatility.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _beta;  // GARCH coefficients

    /// <summary>
    /// The residuals (errors) from the mean model's predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the differences between the actual observations and the mean model's predictions.
    /// The GARCH model focuses on modeling the variance of these residuals.
    /// </para>
    /// <para><b>For Beginners:</b> These are the prediction errors from the mean model.
    /// 
    /// Residuals:
    /// - The differences between actual values and predicted values
    /// - Represent the "surprises" or unpredicted components
    /// - The GARCH model studies how these surprises vary over time
    /// 
    /// For example, if the mean model predicted $100 for a stock price
    /// but the actual price was $103, the residual would be $3.
    /// </para>
    /// </remarks>
    [Buffer]
    private Vector<T> _residuals;

    /// <summary>
    /// The estimated conditional variances for each time point in the series.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the estimated variances for each time point based on the GARCH model.
    /// They represent the expected level of volatility at each point in the time series.
    /// </para>
    /// <para><b>For Beginners:</b> These are the estimated volatility levels at each time point.
    /// 
    /// Conditional variances:
    /// - Measure how much uncertainty exists at each time point
    /// - Higher values indicate higher expected volatility
    /// - Change over time based on recent data patterns
    /// 
    /// These values answer the question "How much might the actual value
    /// differ from our prediction?" at each point in time.
    /// </para>
    /// </remarks>
    [Buffer]
    private Vector<T> _conditionalVariances;

    // The training series and the times its rows were labelled with, which the uncertainty of a forecast continues from.
    [Buffer]
    private Vector<T> _trainingSeries = new Vector<T>(0);

    private bool _timeIndexKnown;
    private double _timeIndexStart;
    private double _timeIndexStep;

    /// <summary>
    /// Initializes a new instance of the <see cref="GARCHModel{T}"/> class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the GARCH model. If null, default options are used.</param>
    /// <remarks>
    /// <para>
    /// This constructor initializes the GARCH model with the provided configuration options or default options if none
    /// are specified. The options determine parameters such as the ARCH and GARCH orders, the mean model to use,
    /// and various other settings that control the model's behavior.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up your GARCH model with your chosen settings.
    /// 
    /// When creating the model, you can specify:
    /// - ARCHOrder: How many past squared errors to consider
    /// - GARCHOrder: How many past volatilities to consider
    /// - MeanModel: The model used to predict the average value
    /// 
    /// For example:
    /// - GARCH(1,1) is common, meaning 1 past error term and 1 past volatility term
    /// - Higher orders (like GARCH(2,2)) capture more complex patterns but need more data
    /// 
    /// If you don't provide options, the model uses sensible defaults.
    /// </para>
    /// </remarks>
    public GARCHModel(GARCHModelOptions<T>? options = null) : base(options ?? new GARCHModelOptions<T>())
    {
        _garchOptions = (GARCHModelOptions<T>)Options;
        _meanModel = _garchOptions.MeanModel ?? new ARIMAModel<T>();
        _omega = new Vector<T>(1);
        _alpha = new Vector<T>(_garchOptions.ARCHOrder);
        _beta = new Vector<T>(_garchOptions.GARCHOrder);
        _residuals = new Vector<T>(0);
        _conditionalVariances = new Vector<T>(0);
    }

    /// <summary>
    /// Generates the conditional-mean predictions for the given input data.
    /// </summary>
    /// <param name="xNew">The input features matrix for the forecast period.</param>
    /// <returns>The mean model's predictions.</returns>
    /// <remarks>
    /// <para>
    /// The point forecast of a GARCH model is the conditional mean: the mean model's prediction. The conditional
    /// variance of each step is given by <see cref="ForecastVariance"/>.
    /// </para>
    /// <para><b>For Beginners:</b> This predicts the expected value of each future period; how uncertain each of
    /// those predictions is (the volatility) comes from ForecastVariance.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> xNew)
    {
        EnsureFitted();

        // The point forecast is the conditional mean (the mean model's prediction); the conditional variance of
        // each step is ForecastVariance's.
        return _meanModel.Predict(xNew);
    }

    /// <summary>
    /// Rejects use of a model whose variance equation has not been fitted: never trained, reset (which clears the
    /// variance cache but not the separately trained mean model), or stopped before any candidate fit completed.
    /// </summary>
    /// <exception cref="InvalidOperationException">The GARCH fit is not available.</exception>
    private void EnsureFitted()
    {
        if (!IsTrained || _conditionalVariances.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before predicting.");
        }
    }

    /// <summary>
    /// Forecasts the conditional variance of the next <paramref name="steps"/> innovations from the end of the
    /// training series.
    /// </summary>
    /// <param name="steps">The number of steps ahead.</param>
    /// <returns>E[sigma^2 at n + h | data to n] for h = 1..steps.</returns>
    /// <remarks>
    /// <para>
    /// sigma^2(n+1) = omega + sum_i alpha_i e(n+1-i)^2 + sum_j beta_j sigma^2(n+1-j), from the last residuals and
    /// variances; further ahead an unknown squared innovation is replaced by its expectation, the variance forecast
    /// for its time (Bollerslev 1986), so for GARCH(1,1) sigma^2(n+h) = omega + (alpha + beta) sigma^2(n+h-1).
    /// </para>
    /// <para><b>For Beginners:</b> This says how volatile each of the next few values is expected to be. Far
    /// ahead the forecast settles at the long-run variance omega / (1 - sum alpha - sum beta).
    /// </para>
    /// <para>
    /// Callers reach this through <c>AiModelResult.PredictVariance(steps)</c>, which also carries the variance
    /// back through a fitted target scaling.
    /// </para>
    /// </remarks>
    public Vector<T> ForecastVariance(int steps)
    {
        if (!IsTrained || _conditionalVariances.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before forecasting its variance.");
        }

        if (steps < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(steps), "The number of steps cannot be negative.");
        }

        double omega = NumOps.ToDouble(_omega[0]);
        double[] alpha = ArimaEstimation.ToDoubles(_alpha);
        double[] beta = ArimaEstimation.ToDoubles(_beta);
        double[] e = ArimaEstimation.ToDoubles(_residuals);
        double[] s2 = ArimaEstimation.ToDoubles(_conditionalVariances);
        int n = e.Length;
        // Squared innovations and variances, past then forecast; a forecast time's squared innovation is its variance.
        var squared = new double[n + steps];
        var variance = new double[n + steps];
        for (int t = 0; t < n; t++)
        {
            squared[t] = e[t] * e[t];
            variance[t] = s2[t];
        }

        var forecast = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            int t = n + h;
            double v = omega;
            for (int i = 0; i < alpha.Length; i++)
            {
                if (t - i - 1 >= 0) v += alpha[i] * squared[t - i - 1];
            }

            for (int j = 0; j < beta.Length; j++)
            {
                if (t - j - 1 >= 0) v += beta[j] * variance[t - j - 1];
            }

            variance[t] = v;
            squared[t] = v;
            forecast[h] = v;
        }

        return ArimaEstimation.ToVector<T>(forecast);
    }

    /// <summary>
    /// Initializes the GARCH model parameters with reasonable starting values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets initial values for the GARCH parameters (omega, alpha, beta) before the optimization process.
    /// The values are chosen to be consistent with commonly observed patterns in financial time series, with a small
    /// positive value for omega, a moderate value for alpha, and a larger value for beta.
    /// </para>
    /// <para><b>For Beginners:</b> This sets starting values for the model before fine-tuning.
    /// 
    /// The method sets:
    /// - Omega (the constant term): A small positive value (0.01)
    /// - Alpha (the ARCH coefficients): Moderate values (0.05)
    /// - Beta (the GARCH coefficients): Larger values (0.85)
    /// 
    /// These starting values are inspired by typical patterns seen in financial data,
    /// where current volatility depends heavily on recent volatility (high beta)
    /// and somewhat on recent shocks (moderate alpha).
    /// 
    /// Think of it as giving the model a head start in the right direction
    /// before it begins finding the optimal parameters.
    /// </para>
    /// </remarks>
    private void InitializeParameters()
    {
        // Initialize omega (constant term) to a small positive value
        _omega[0] = NumOps.FromDouble(0.01);

        // Initialize alpha (ARCH) coefficients to small positive values
        Engine.Fill(_alpha.Length, NumOps.FromDouble(0.05)).CopyTo(_alpha.AsWritableSpan());

        // Initialize beta (GARCH) coefficients to larger positive values
        Engine.Fill(_beta.Length, NumOps.FromDouble(0.85)).CopyTo(_beta.AsWritableSpan());
    }

    // The smallest variance the model allows: a hundred-millionth of the variance of the residuals (a hundred-thousandth in
    // half precision), so it means the same whatever unit the series is in. A series without any variance gets the
    // fraction itself.
    private static double VarianceFloor(double sampleVariance)
    {
        double fraction = typeof(T) == typeof(Half) ? 1e-5 : 1e-8;
        return sampleVariance > 0.0 ? fraction * sampleVariance : fraction;
    }

    private void EstimateParameters(Vector<T> y)
    {
        double[] yDouble = ArimaEstimation.ToDoubles(y);
        foreach (double value in yDouble)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new InvalidOperationException("Cannot estimate GARCH parameters from non-finite residuals.");
            }
        }

        double sampleVariance = yDouble.Length > 1 ? StatisticsHelper<double>.CalculateVariance(new Vector<double>(yDouble)) : 0.0;
        if (double.IsNaN(sampleVariance) || double.IsInfinity(sampleVariance))
        {
            throw new InvalidOperationException("GARCH unconditional variance is non-finite.");
        }

        double minOmega = VarianceFloor(sampleVariance);
        double unconditionalVariance = Math.Max(sampleVariance, minOmega);

        // Gaussian maximum likelihood (Bollerslev 1986), conditional on the first max(p, q) residuals with the
        // pre-sample variances at the residuals' sample variance. The search runs over unconstrained coordinates
        // that keep every iterate admissible: omega = floor + exp(u0), and (alpha, beta) = exp(u_k) / (1 + sum exp(u))
        // on the open simplex alpha, beta > 0, sum alpha + sum beta < 1 (covariance stationarity). BFGS is run from
        // several starting points (the likelihood of GARCH can have more than one local maximum, and a start near
        // persistence 1 or near 0 can stall on a flat ridge) and the highest likelihood is kept.
        int p = _alpha.Length, q = _beta.Length;
        int n = yDouble.Length;
        // The likelihood is conditional on the first max(p, q) residuals: with no residual after them there is
        // nothing to fit, and the "estimates" would be the search's starting values.
        if (n <= Math.Max(p, q))
        {
            throw new ArgumentException(
                $"GARCH({p},{q}) needs more than max(ARCHOrder, GARCHOrder) = {Math.Max(p, q)} observations to fit " +
                $"its variance equation, but got {n}.", nameof(y));
        }

        // A training deadline or a caller's cancellation stops an evaluation; the shared optimiser then keeps the
        // last iterate whose evaluation completed.
        var cancellation = TrainingCancellationToken;
        Func<double[], double> objective = u =>
        {
            cancellation.ThrowIfCancellationRequested();
            Unpack(u, p, q, minOmega, out double w, out double[] a, out double[] b);
            double ll = CalculateLogLikelihoodDouble(yDouble, unconditionalVariance, w, a, b, minOmega);
            return double.IsNaN(ll) || double.IsInfinity(ll) ? double.PositiveInfinity : -ll / Math.Max(1, n);
        };

        double tolerance = _garchOptions.Tolerance > 0 ? _garchOptions.Tolerance : 1e-8;
        int maxIterations = Math.Max(1, _garchOptions.MaxIterations);
        var starts = new List<(double[] U, double Value)>();
        foreach (var (a0, b0) in new[] { (0.05, 0.90), (0.10, 0.80), (0.20, 0.60), (0.30, 0.30), (0.50, 0.10) })
        {
            double[] u0 = Pack(unconditionalVariance * (1 - a0 - b0), a0, b0, p, q, minOmega);
            double f0;
            try
            {
                f0 = objective(u0);
            }
            catch (OperationCanceledException)
            {
                break;
            }

            if (double.IsInfinity(f0) || double.IsNaN(f0)) continue;
            starts.Add((u0, f0));
        }

        // MaxIterations bounds the whole search, not each start: the budget is shared evenly over the starts, the
        // start with the lowest objective first taking any remainder. A start left without iterations (or reached
        // after cancellation) is still a candidate at its starting point.
        starts = starts.OrderBy(start => start.Value).ToList();
        double[]? best = null;
        double bestValue = double.PositiveInfinity;
        for (int k = 0; k < starts.Count; k++)
        {
            var (u0, f0) = starts[k];
            int budget = maxIterations / starts.Count + (k < maxIterations % starts.Count ? 1 : 0);
            // Tolerance is an improvement of the log-likelihood; the objective is per residual.
            var (u, value) = budget > 0 && !cancellation.IsCancellationRequested
                ? ArimaMaximumLikelihood.Minimize(objective, u0, f0, budget, tolerance / Math.Max(1, n))
                : (u0, f0);
            if (value < bestValue)
            {
                bestValue = value;
                best = u;
            }
        }

        if (best is null)
        {
            // Cancelled before any candidate was evaluated: nothing was fitted, so the variance cache stays empty
            // and the model rejects predictions rather than reporting the starting values as a fit.
            cancellation.ThrowIfCancellationRequested();
            throw new InvalidOperationException("Initial GARCH Gaussian log-likelihood is non-finite.");
        }

        Unpack(best, p, q, minOmega, out double omega, out double[] alpha, out double[] beta);
        _omega[0] = NumOps.FromDouble(omega);
        _alpha = ArimaEstimation.ToVector<T>(alpha);
        _beta = ArimaEstimation.ToVector<T>(beta);
        ConstrainParameters(minOmega);
    }

    private static double[] Pack(double omega, double alpha, double beta, int p, int q, double minOmega)
    {
        // Equal shares of alpha over the ARCH lags and of beta over the GARCH lags.
        var u = new double[1 + p + q];
        u[0] = Math.Log(Math.Max(omega - minOmega, 1e-12));
        double rest = 1 - alpha - beta;
        for (int i = 0; i < p; i++) u[1 + i] = Math.Log(alpha / p / rest);
        for (int j = 0; j < q; j++) u[1 + p + j] = Math.Log(beta / q / rest);
        return u;
    }

    private static void Unpack(double[] u, int p, int q, double minOmega, out double omega, out double[] alpha, out double[] beta)
    {
        omega = minOmega + Math.Exp(u[0]);
        double max = 0;
        for (int k = 1; k < u.Length; k++) max = Math.Max(max, u[k]);
        double denominator = Math.Exp(-max);
        var shares = new double[u.Length - 1];
        for (int k = 1; k < u.Length; k++)
        {
            shares[k - 1] = Math.Exp(u[k] - max);
            denominator += shares[k - 1];
        }

        alpha = new double[p];
        beta = new double[q];
        for (int i = 0; i < p; i++) alpha[i] = shares[i] / denominator;
        for (int j = 0; j < q; j++) beta[j] = shares[p + j] / denominator;
    }

    /// <summary>
    /// Evaluates the Gaussian log-likelihood <c>-0.5 · Σ (log σ²_t + y_t² / σ²_t)</c> in double precision
    /// without clamping non-finite values to the variance floor.
    /// </summary>
    private double CalculateLogLikelihoodDouble(
        double[] y,
        double unconditionalVariance,
        double omega,
        double[] alpha,
        double[] beta,
        double minVariance)
    {
        if (double.IsNaN(omega) || double.IsInfinity(omega))
        {
            return double.NaN;
        }

        int n = y.Length;
        int p = _garchOptions.ARCHOrder;
        int q = _garchOptions.GARCHOrder;
        int start = Math.Max(p, q);
        if (n <= start)
        {
            return 0.0;
        }

        var sigma2 = new double[n];
        for (int t = 0; t < start; t++)
        {
            sigma2[t] = unconditionalVariance;
        }

        for (int t = start; t < n; t++)
        {
            double variance = omega;
            for (int i = 0; i < p; i++)
            {
                double r = y[t - i - 1];
                variance += alpha[i] * (r * r);
            }

            for (int i = 0; i < q; i++)
            {
                variance += beta[i] * sigma2[t - i - 1];
            }

            if (double.IsNaN(variance) || double.IsInfinity(variance))
            {
                return double.NaN;
            }

            sigma2[t] = variance < minVariance ? minVariance : variance;
        }

        double sum = 0.0;
        for (int t = start; t < n; t++)
        {
            double v = sigma2[t];
            double r = y[t];
            sum += Math.Log(v) + (r * r) / v;
        }

        return -0.5 * sum;
    }

    /// <summary>
    /// Constrains the GARCH parameters to ensure they remain within valid ranges.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method enforces constraints on the GARCH parameters to ensure they remain within valid ranges.
    /// Specifically, it ensures that all parameters are non-negative and that the sum of ARCH and GARCH
    /// coefficients is less than 1, which is a necessary condition for the model to be stationary.
    /// </para>
    /// <para><b>For Beginners:</b> This keeps the model parameters within sensible limits.
    /// 
    /// The constraints ensure:
    /// - All parameters are positive (negative values wouldn't make statistical sense)
    /// - The sum of alpha and beta coefficients is less than 1 (typically 0.99)
    /// 
    /// The second constraint is particularly important:
    /// - If the sum exceeds 1, the model becomes "non-stationary"
    /// - Non-stationary models can produce forecasts with infinitely increasing volatility
    /// - This constraint keeps the model well-behaved and realistic
    /// 
    /// Think of it like guardrails that prevent the optimization process
    /// from wandering into invalid or unstable territory.
    /// </para>
    /// </remarks>
    private void ConstrainParameters(double minOmega)
    {
        EnsureFiniteVector(_omega, nameof(_omega));
        EnsureFiniteVector(_alpha, nameof(_alpha));
        EnsureFiniteVector(_beta, nameof(_beta));

        // Bollerslev (1986) eq. (2): omega > 0 (strictly positive variance floor), alpha >= 0, beta >= 0
        _omega = ClampMinimum(_omega, NumOps.FromDouble(minOmega));
        _alpha = PositivePart(_alpha);
        _beta = PositivePart(_beta);

        // Ensure sum of alpha and beta is less than 1 for stationarity
        T alphaSum = Engine.Sum(_alpha);
        T betaSum = Engine.Sum(_beta);
        T sum = NumOps.Add(alphaSum, betaSum);

        if (!NumOps.LessThan(sum, NumOps.One))
        {
            T scaleFactor = NumOps.Divide(NumOps.FromDouble(0.99), sum);
            _alpha = Engine.Multiply(_alpha, scaleFactor);
            _beta = Engine.Multiply(_beta, scaleFactor);
        }

        EnsureFiniteVector(_omega, nameof(_omega));
        EnsureFiniteVector(_alpha, nameof(_alpha));
        EnsureFiniteVector(_beta, nameof(_beta));
    }

    private void EnsureFiniteVector(Vector<T> v, string name)
    {
        if (v.Length == 0)
        {
            return;
        }

        if (Engine.TensorCountNonzero(Helpers.TensorFiniteness.NonFiniteMask(Tensor<T>.FromVector(v))) > 0)
        {
            throw new InvalidOperationException($"GARCH parameter '{name}' became non-finite.");
        }
    }

    /// <summary><c>v &lt; min ? min : v</c> element-wise (preserving NaN instead of masking it as <paramref name="minimum"/>).</summary>
    private Vector<T> ClampMinimum(Vector<T> v, T minimum)
    {
        if (v.Length == 0)
        {
            return v;
        }

        var t = Tensor<T>.FromVector(v);
        return Engine.TensorWhere(Engine.TensorLessThan(t, minimum), Engine.TensorFullLike(t, minimum), t).ToVector();
    }

    /// <summary><c>v &lt; 0 ? 0 : v</c> element-wise (preserving NaN instead of masking it as zero).</summary>
    private Vector<T> PositivePart(Vector<T> v)
    {
        if (v.Length == 0)
        {
            return v;
        }

        var t = Tensor<T>.FromVector(v);
        return Engine.TensorWhere(Engine.TensorLessThan(t, NumOps.Zero), Engine.TensorZerosLike(t), t).ToVector();
    }

    /// <summary>
    /// Calculates the final residuals and conditional variances based on the trained model parameters.
    /// </summary>
    /// <param name="residuals">The residuals from the mean model.</param>
    /// <remarks>
    /// <para>
    /// This method calculates the final residuals and conditional variances for the time series based on the
    /// trained model parameters. These values are stored for use during forecasting and evaluation.
    /// </para>
    /// <para><b>For Beginners:</b> This computes the final volatility estimates based on the trained model.
    /// 
    /// After finding the best parameters (omega, alpha, beta), this method:
    /// - Calculates the final volatility estimate for each time point in your data
    /// - Stores these estimates for later use in forecasting
    /// 
    /// These volatility estimates show:
    /// - Where volatility was high in your historical data
    /// - Where volatility was low
    /// - How volatility patterns changed over time
    /// 
    /// These patterns provide the foundation for forecasting future volatility.
    /// </para>
    /// </remarks>
    private void CalculateResidualsAndVariances(Vector<T> residuals)
    {
        double[] e = ArimaEstimation.ToDoubles(residuals);
        int n = e.Length;
        double sampleVariance = n > 1 ? StatisticsHelper<double>.CalculateVariance(new Vector<double>(e)) : 0.0;
        double minVariance = VarianceFloor(sampleVariance);
        double unconditionalVariance = Math.Max(sampleVariance, minVariance);

        double omega = NumOps.ToDouble(_omega[0]);
        double[] alpha = ArimaEstimation.ToDoubles(_alpha);
        double[] beta = ArimaEstimation.ToDoubles(_beta);
        int start = Math.Min(n, Math.Max(alpha.Length, beta.Length));
        var s2 = new double[n];
        for (int t = 0; t < start; t++)
        {
            s2[t] = unconditionalVariance;
        }

        // The same recursion (and floor) as the likelihood.
        for (int t = start; t < n; t++)
        {
            double variance = omega;
            for (int i = 0; i < alpha.Length; i++) variance += alpha[i] * e[t - i - 1] * e[t - i - 1];
            for (int j = 0; j < beta.Length; j++) variance += beta[j] * s2[t - j - 1];
            s2[t] = variance < minVariance ? minVariance : variance;
        }

        _conditionalVariances = ArimaEstimation.ToVector<T>(s2);
    }

    /// <summary>
    /// Calculates the unconditional variance of the time series data.
    /// </summary>
    /// <param name="y">The residuals from the mean model.</param>
    /// <returns>The unconditional variance of the time series.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the unconditional variance of the time series, which represents the long-term average
    /// level of volatility in the data. It is used for initializing the conditional variances at the beginning of the series.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates the average long-term volatility in your data.
    /// 
    /// Unconditional variance:
    /// - Is the average or baseline volatility in your data
    /// - Doesn't change over time (unlike conditional variance)
    /// - Serves as a starting point for variance calculations
    /// 
    /// Think of it as the "normal" level of variability in your data.
    /// For example, a stock might have an unconditional variance corresponding to
    /// about 1% daily price changes on average, but the conditional variance
    /// might be higher during market stress or lower during calm periods.
    /// </para>
    /// </remarks>
    private T CalculateUnconditionalVariance(Vector<T> y)
    {
        return StatisticsHelper<T>.CalculateVariance(y);
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">The test input features matrix.</param>
    /// <param name="yTest">The test target values vector.</param>
    /// <returns>A dictionary containing various evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method evaluates the model's performance on test data by generating predictions and calculating
    /// various error metrics. The returned metrics include Mean Squared Error (MSE), Root Mean Squared Error (RMSE),
    /// Mean Absolute Error (MAE), and Mean Absolute Percentage Error (MAPE).
    /// </para>
    /// <para><b>For Beginners:</b> This measures how accurate the model's predictions are.
    /// 
    /// The evaluation:
    /// - Makes predictions for data the model hasn't seen before
    /// - Compares these predictions to the actual values
    /// - Calculates different types of error measurements:
    ///   - MSE (Mean Squared Error): Average of squared differences
    ///   - RMSE (Root Mean Squared Error): Square root of MSE, in the same units as your data
    ///   - MAE (Mean Absolute Error): Average of absolute differences
    ///   - MAPE (Mean Absolute Percentage Error): Average percentage difference
    /// 
    /// These metrics help you understand how well your model is likely to perform
    /// when forecasting new data. Lower values indicate better performance.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>
        {
            ["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions),
            ["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions),
            ["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions),
            ["MAPE"] = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(yTest, predictions)
        };

        return metrics;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This method writes the model's essential parameters to a binary stream, allowing the model to be saved
    /// to a file or database. The serialized parameters include the GARCH parameters (omega, alpha, beta),
    /// the residuals, the conditional variances, and the model options.
    /// </para>
    /// <para><b>For Beginners:</b> This saves the model so you can use it later.
    /// 
    /// The method:
    /// - Converts the model's parameters to a format that can be saved
    /// - Writes these values to a file or database
    /// - Includes all the information needed to recreate the model exactly
    /// 
    /// This allows you to:
    /// - Save a trained model for future use
    /// - Share the model with others
    /// - Use the model in other applications
    /// 
    /// It's like saving a document so you can open it again later without
    /// having to start from scratch.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This method reads the model's essential parameters from a binary stream, allowing a previously saved model
    /// to be loaded from a file or database. The deserialized parameters include the GARCH parameters (omega, alpha, beta),
    /// the residuals, the conditional variances, and the model options.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a previously saved model.
    /// 
    /// The method:
    /// - Reads the saved model data from a file or database
    /// - Converts this data back into the model's parameters
    /// - Reconstructs the model exactly as it was when saved
    /// 
    /// This is particularly useful when:
    /// - You want to use a model that took a long time to train
    /// - You want to ensure consistent results across different runs
    /// - You need to deploy the model in a production environment
    /// 
    /// Think of it like opening a document you previously saved, allowing you
    /// to continue using the model without having to train it again.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the GARCH model to its initial state, clearing any learned parameters and returning to the
    /// initial configuration provided in the options. This is useful when you want to retrain the model from scratch.
    /// </para>
    /// <para><b>For Beginners:</b> This resets the model to start fresh.
    /// 
    /// Resetting the model:
    /// - Clears all learned parameters (omega, alpha, beta)
    /// - Reinitializes the mean model
    /// - Empties stored residuals and variances
    /// - Returns the model to its original state before training
    /// 
    /// This is useful when you want to:
    /// - Train the model on different data
    /// - Try different settings or approaches
    /// - Start with a clean slate after experimentation
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        // Clears the trained flag too: the mean model keeps its own fit, so without this a reset model would still
        // answer Predict and Forecast from the discarded training.
        base.Reset();
        _omega = new Vector<T>(1);
        _alpha = new Vector<T>(_garchOptions.ARCHOrder);
        _beta = new Vector<T>(_garchOptions.GARCHOrder);
        _residuals = new Vector<T>(0);
        _conditionalVariances = new Vector<T>(0);
        _trainingSeries = new Vector<T>(0);
        _timeIndexKnown = false;

        // Initialize with reasonable default values
        InitializeParameters();
    }

    /// <summary>
    /// Rebuilds the conditional-variance cache from the training residuals after the variance coefficients were
    /// restored (<see cref="TimeSeriesModelBase{T}.SetParameters"/>), with the recursion training uses, so a
    /// variance forecast never combines new coefficients with variances computed from the old ones. Without
    /// residuals (an untrained model) the cache stays empty and the model still rejects variance forecasts.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_residuals.Length > 0 && _omega.Length == 1)
        {
            CalculateResidualsAndVariances(_residuals);
        }
    }

    /// <summary>
    /// Creates a new instance of the GARCH model with the same options.
    /// </summary>
    /// <returns>A new instance of the GARCH model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the GARCH model with the same configuration options as the current instance.
    /// This is useful for creating copies or clones of the model for purposes like cross-validation or ensemble modeling.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new copy of the model with the same settings.
    /// 
    /// Creating a new instance:
    /// - Makes a fresh copy of the model with the same configuration
    /// - The new copy hasn't been trained yet
    /// - You can train and use the copy independently from the original
    /// 
    /// This is helpful when you want to:
    /// - Train multiple versions of the same model on different data subsets
    /// - Compare different training approaches while keeping the base configuration the same
    /// - Create an ensemble of similar models
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // The copy gets a mean model of its own: sharing it, training one of the two would change the other's predictions.
        return new GARCHModel<T>(_garchOptions) { _meanModel = (ITimeSeriesModel<T>)_meanModel.DeepCopy() };
    }

    /// <summary>
    /// Returns metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the GARCH model, including its type, current parameters (omega, alpha, beta),
    /// and configuration options. This metadata can be used for model selection, comparison, documentation, and serialization purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This provides information about your model's settings and state.
    /// 
    /// The metadata includes:
    /// - The type of model (GARCH)
    /// - Current parameter values (omega, alpha, beta)
    /// - Information about the mean model
    /// - Configuration settings from when you created the model
    /// - A serialized version of the entire model
    /// 
    /// This information is useful for:
    /// - Keeping track of different models you've created
    /// - Comparing model configurations
    /// - Documenting which settings worked best
    /// - Sharing model information with others
    /// - Storing model details in a database or registry
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "Omega", _omega },
                { "Alpha", _alpha },
                { "Beta", _beta },
                { "MeanModel", _meanModel.GetType().Name },
            
                // Include model configuration as well
                { "ARCHOrder", _garchOptions.ARCHOrder },
                { "GARCHOrder", _garchOptions.GARCHOrder },
                { "UseMeanModel", _meanModel != null },
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        return metadata;
    }

    /// <summary>
    /// Core implementation of the training logic for the GARCH model.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector (the time series data to model).</param>
    /// <remarks>
    /// <para>
    /// This method implements the core training mechanism for the GARCH model, which involves
    /// training the mean model first, then estimating the parameters of the variance equation
    /// based on the residuals. It follows a multi-step process that captures both the average
    /// behavior of the series and its changing volatility patterns.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine that powers the model's learning process.
    /// 
    /// This method:
    /// 1. Trains the model that predicts the average values (mean model)
    /// 2. Calculates the errors in these predictions (residuals)
    /// 3. Sets up initial GARCH parameters to model the volatility
    /// 4. Finds the optimal parameter values to best explain the volatility patterns
    /// 5. Calculates the final volatility estimates for the historical data
    /// 
    /// It's the actual "learning" part of the model, where it discovers patterns
    /// in both the values and the volatility of your time series data.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Step 1: Train the mean model
        _meanModel.Train(x, y);

        // Step 2: Calculate residuals from the mean model
        Vector<T> meanPredictions = _meanModel.Predict(x);
        _residuals = (Vector<T>)Engine.Subtract(y, meanPredictions);
        _trainingSeries = y.Clone();
        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);

        // A mean with differencing does not know the level the series starts from: that is no shock to its variance.
        int startUp = _meanModel is TimeSeriesModelBase<T> mean ? Math.Min(mean.StartUpRows, _residuals.Length) : 0;
        _residuals.AsWritableSpan().Slice(0, startUp).Fill(NumOps.Zero);

        // Step 3: Initialize GARCH parameters
        InitializeParameters();

        // Step 4: Estimate GARCH parameters using Maximum Likelihood Estimation
        EstimateParameters(_residuals);

        // Step 5: Calculate final residuals and conditional variances
        CalculateResidualsAndVariances(_residuals);

        // Store learned GARCH parameters as ModelParameters for GetParameters() / serialization
        // Layout: [omega_0, alpha_0..alpha_p, beta_0..beta_q]
        ModelParameters = Vector<T>.Concatenate(_omega, _alpha, _beta);
    }

    /// <summary>
    /// Forecasts the conditional mean <paramref name="steps"/> past the end of <paramref name="history"/>.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <returns>The mean model's forecast; the volatility model says how uncertain it is, not where it lies.</returns>
    /// <exception cref="NotSupportedException">The mean model cannot forecast from a history.</exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        EnsureFitted();

        if (_meanModel is TimeSeriesModelBase<T> mean)
        {
            return mean.Forecast(history, steps);
        }

        throw new NotSupportedException(
            $"The mean model ({_meanModel.GetType().Name}) cannot forecast from a history; " +
            "use Predict with the times to forecast, or a mean model derived from TimeSeriesModelBase.");
    }

    /// <summary>
    /// Gets the variance the model gives each value of the training series, from the values before it.
    /// </summary>
    /// <returns>One variance per training value, in order.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> A variance is the square of a typical deviation. Large values mark the turbulent stretches of
    /// your data; the square root is what is usually called volatility.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The model is not trained.</exception>
    public Vector<T> GetConditionalVariance()
    {
        EnsureFitted();
        return _conditionalVariances.Clone();
    }

    /// <summary>
    /// Forecasts the values after a history as quantiles: the levels each value stays below with the given probabilities.
    /// </summary>
    /// <param name="history">The observed values, oldest first.</param>
    /// <param name="quantiles">The probabilities, each between 0 and 1; 0.5 gives the forecast itself.</param>
    /// <param name="steps">How many values to forecast.</param>
    /// <returns>For each probability, the levels 1 to <paramref name="steps"/> steps after the history.</returns>
    /// <remarks>
    /// <para>
    /// The next value is normal with the model's variance. Later values depend on shocks still to come, so their quantiles are
    /// averaged over simulated variance paths with a fixed seed: the same call always returns the same numbers.
    /// </para>
    /// <para><b>For Beginners:</b> With the quantiles 0.05 and 0.95, about 90 of 100 future values should fall between the two.
    /// After a turbulent stretch the two lie further apart than after a calm one.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">There are no quantiles, or one is not between 0 and 1.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="steps"/> is not positive.</exception>
    public Dictionary<double, Vector<T>> ForecastWithQuantiles(Vector<T> history, double[] quantiles, int steps)
    {
        EnsureFitted();
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (quantiles is null) throw new ArgumentNullException(nameof(quantiles));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), steps, "The number of steps must be positive.");
        if (quantiles.Length == 0 || quantiles.Any(probability => !(probability > 0.0 && probability < 1.0)))
        {
            throw new ArgumentException("Give at least one quantile, each between 0 and 1.", nameof(quantiles));
        }

        double[] mean = ArimaEstimation.ToDoubles(Forecast(history, steps));
        GarchForecastDistribution distribution = DistributionAfter(history, steps);
        var forecasts = new Dictionary<double, Vector<T>>();
        foreach (double probability in quantiles)
        {
            forecasts[probability] = ArimaEstimation.ToVector<T>(
                mean.Select((value, step) => value + distribution.Quantile(step, probability)).ToArray());
        }

        return forecasts;
    }

    /// <summary>
    /// Predicts the times the rows of the input ask for, with the range each value should fall in.
    /// </summary>
    /// <param name="input">One row per time, as for <see cref="Predict"/>.</param>
    /// <param name="confidence">The share of values the range should contain, between 0 and 1. Default is 0.95.</param>
    /// <returns>The predictions and the lower and upper end of each range.</returns>
    /// <remarks>
    /// <para>
    /// A training time gets the variance the model gave it from the values before it; a later time gets the quantiles of
    /// <see cref="ForecastWithQuantiles"/>.
    /// </para>
    /// <para><b>For Beginners:</b> With 0.95, about 95 of 100 values should fall inside the range. It widens after a turbulent
    /// stretch and narrows after a calm one.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The confidence is not between 0 and 1.</exception>
    public (Vector<T> Predictions, Vector<T> LowerBound, Vector<T> UpperBound) PredictWithIntervals(Matrix<T> input, double confidence = 0.95)
    {
        double normal = NormalDistribution.TwoSidedQuantile(confidence);
        Vector<T> predictions = Predict(input);
        int trained = _conditionalVariances.Length;
        int[] positions = ArimaEstimation.ResolvePositions(
            ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep, trained);
        int steps = positions.Length == 0 ? 0 : positions.Max() - trained + 1;
        GarchForecastDistribution? ahead = steps > 0 ? DistributionAfter(_trainingSeries, steps) : null;

        var half = new Dictionary<int, double>();
        var lower = new Vector<T>(positions.Length);
        var upper = new Vector<T>(positions.Length);
        for (int i = 0; i < positions.Length; i++)
        {
            int position = positions[i];
            if (!half.TryGetValue(position, out double width))
            {
                width = ahead is not null && position >= trained
                    ? ahead.Quantile(position - trained, 0.5 + (confidence / 2.0))
                    : normal * Math.Sqrt(NumOps.ToDouble(_conditionalVariances[position]));
                half[position] = width;
            }

            double prediction = NumOps.ToDouble(predictions[i]);
            lower[i] = NumOps.FromDouble(prediction - width);
            upper[i] = NumOps.FromDouble(prediction + width);
        }

        return (predictions, lower, upper);
    }

    // The distribution of the values after a history, around their forecasts.
    private GarchForecastDistribution DistributionAfter(Vector<T> history, int steps)
    {
        ArimaEstimation.EnsureHorizon(steps);
        double[] alpha = ArimaEstimation.ToDoubles(_alpha), beta = ArimaEstimation.ToDoubles(_beta);
        (double[] shocks, double[] variances) = ShocksOf(history, alpha, beta);

        // What a shock adds to the later values, from the forecasts with and without one in the last observation.
        var response = new double[steps];
        response[0] = 1.0;
        if (steps > 1 && _meanModel is not ARIMAModel<T> { IsConstant: true })
        {
            double size = Math.Sqrt(variances.Length > 0 ? variances[variances.Length - 1] : NumOps.ToDouble(_omega[0]));
            var shifted = history.Clone();
            shifted[shifted.Length - 1] = NumOps.Add(shifted[shifted.Length - 1], NumOps.FromDouble(size));
            double applied = NumOps.ToDouble(shifted[shifted.Length - 1]) - NumOps.ToDouble(history[history.Length - 1]);
            double[] plain = ArimaEstimation.ToDoubles(Forecast(history, steps - 1)), moved = ArimaEstimation.ToDoubles(Forecast(shifted, steps - 1));
            for (int step = 1; step < steps; step++) response[step] = (moved[step - 1] - plain[step - 1]) / applied;
        }

        return new GarchForecastDistribution(NumOps.ToDouble(_omega[0]), alpha, beta, shocks, variances, response, _garchOptions.Seed ?? 0);
    }

    // The one-step errors of the mean model over a history and their variances. Those of the training series are known; of
    // the values after it, or of another series, as many are computed as still weigh in the variance equation.
    private (double[] Shocks, double[] Variances) ShocksOf(Vector<T> history, double[] alpha, double[] beta)
    {
        const int Longest = 500;
        double omega = NumOps.ToDouble(_omega[0]);
        int trained = _trainingSeries.Length;
        bool continues = history.Length >= trained
            && Enumerable.Range(0, trained).All(t => NumOps.Equals(history[t], _trainingSeries[t]));
        var shocks = continues ? ArimaEstimation.ToDoubles(_residuals).ToList() : new List<double>();
        var variances = continues ? ArimaEstimation.ToDoubles(_conditionalVariances).ToList() : new List<double>();

        int first = continues ? trained : Math.Max(1, history.Length - Longest);
        double unconditional = omega / Math.Max(1e-6, 1.0 - alpha.Sum() - beta.Sum());
        for (int t = first; t < history.Length; t++)
        {
            double expected = NumOps.ToDouble(Forecast(history.Slice(0, t), 1)[0]);
            double variance = omega;
            for (int i = 0; i < alpha.Length; i++)
            {
                double past = shocks.Count - 1 - i >= 0 ? shocks[shocks.Count - 1 - i] : Math.Sqrt(unconditional);
                variance += alpha[i] * past * past;
            }

            for (int j = 0; j < beta.Length; j++)
            {
                variance += beta[j] * (variances.Count - 1 - j >= 0 ? variances[variances.Count - 1 - j] : unconditional);
            }

            shocks.Add(NumOps.ToDouble(history[t]) - expected);
            variances.Add(variance);
        }

        return (shocks.ToArray(), variances.ToArray());
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes the mean model's input),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on the input vector.
    /// </summary>
    /// <param name="input">The input of the mean model's own <c>PredictSingle</c>, in the layout that model documents (for the default ARIMA mean model, recent values of the series, newest first). The returned value is the conditional mean.</param>
    /// <returns>The predicted value for the given input.</returns>
    /// <remarks>
    /// <para>
    /// This method generates a single prediction by combining the mean prediction from the mean model
    /// with a simulated residual based on the estimated volatility. It creates appropriate context
    /// for the prediction and ensures consistency with the model's learned patterns.
    /// </para>
    /// <para><b>For Beginners:</b> This generates a prediction for a single point in time.
    /// 
    /// The method:
    /// 1. Creates a context for generating a single prediction
    /// 2. Gets the mean prediction (expected value) from the mean model
    /// 3. Estimates the volatility (uncertainty) for this time point
    /// 4. Generates a realistic random variation based on this volatility
    /// 5. Combines the mean prediction with the random variation
    /// 
    /// This approach provides not just an expected value, but also incorporates
    /// the appropriate level of randomness based on current volatility conditions.
    /// It's like predicting that tomorrow's temperature will be 75Â°F, but with 
    /// a range of Â±3Â° because weather conditions are currently stable.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        // Make sure we have some volatility estimate to work with
        EnsureFitted();

        // Get the mean prediction from the mean model
        // A constant mean, the default, uses no past values.
        T meanPrediction = _meanModel.PredictSingle(_meanModel is ARIMAModel<T> { IsConstant: true } ? new Vector<T>(0) : input);

        // The point prediction is the conditional mean, as in Predict. The conditional variance says how far an
        // observation may fall from it; adding a random draw of that size here, as this did, made every call
        // return a different number and Forecast, which feeds each prediction back, a random walk.
        return meanPrediction;
    }
}
