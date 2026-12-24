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
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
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
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _conditionalVariances;

    // The training series and the times its rows were labelled with, which the uncertainty of a forecast continues from.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = new Vector<T>(0);

    private bool _timeIndexKnown;
    private double _timeIndexStart;
    private double _timeIndexStep;

    // The variance taken for the time before the first shock, how many training values have no shock (the mean needs them),
    // and the log-likelihood.
    private double _backcast;
    private int _rowsWithoutShock;
    private double _logLikelihood;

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

    // The smallest omega, as a share of the variance of the shocks, so that it means the same whatever unit the series is in.
    private static double FloorShare => typeof(T) == typeof(Half) ? 1e-5 : 1e-8;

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

    // The variances of the shocks under the current coefficients: the recursion of the likelihood.
    private void CalculateVariances()
    {
        double[] shocks = ArimaEstimation.ToDoubles(_residuals).Skip(_rowsWithoutShock).ToArray();
        double[] variances = GarchEstimation.Variances(
            shocks, NumOps.ToDouble(_omega[0]), ArimaEstimation.ToDoubles(_alpha), ArimaEstimation.ToDoubles(_beta),
            _backcast, FloorShare * _backcast);
        _conditionalVariances = ArimaEstimation.ToVector<T>(Enumerable.Repeat(_backcast, _rowsWithoutShock).Concat(variances).ToArray());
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
        _backcast = 0.0;
        _rowsWithoutShock = 0;
        _logLikelihood = 0.0;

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
            bool earlierFile = _backcast == 0.0;
            if (earlierFile) RestoreFromResiduals();
            CalculateVariances();
            if (earlierFile) _logLikelihood = LogLikelihoodOfResiduals();
        }
    }

    // A file of an earlier version may lack these; whatever this instance held before must not stand in for them.
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        _trainingSeries = new Vector<T>(0);
        _timeIndexKnown = false;
        _backcast = 0.0;
        _rowsWithoutShock = 0;
        _logLikelihood = 0.0;
    }

    // What a file of 0.237.1 or earlier does not carry. Its mean model returned the first training values unchanged, so
    // their errors are zero and say nothing about the variance.
    private void RestoreFromResiduals()
    {
        double[] residuals = ArimaEstimation.ToDoubles(_residuals);
        _rowsWithoutShock = residuals.TakeWhile(residual => residual == 0.0).Count() % residuals.Length;
        _backcast = GarchEstimation.BackcastOf(residuals.Skip(_rowsWithoutShock).ToArray());
        if (_meanModel is ARIMAModel<T> { SeriesOfEarlierFile: { } series }) _trainingSeries = series.Clone();
    }

    private double LogLikelihoodOfResiduals()
        => ArimaEstimation.ToDoubles(_residuals).Zip(ArimaEstimation.ToDoubles(_conditionalVariances), (error, variance) =>
            -0.5 * (Math.Log(2.0 * Math.PI * variance) + (error * error / variance))).Skip(_rowsWithoutShock).Sum();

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
                { "LogLikelihood", _logLikelihood },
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
        _meanModel.Train(x, y);
        _trainingSeries = y.Clone();
        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);

        double[] series = ArimaEstimation.ToDoubles(y);
        GarchEstimation.Fit fit = FitWithMean(series, out double[] shocks) ?? FitAroundMean(x, series, out shocks);
        _rowsWithoutShock = series.Length - shocks.Length;
        _residuals = ArimaEstimation.ToVector<T>(new double[_rowsWithoutShock].Concat(shocks).ToArray());
        _backcast = fit.Backcast;
        _logLikelihood = fit.LogLikelihood;
        _omega = ArimaEstimation.ToVector<T>(new[] { fit.Omega });
        _alpha = ArimaEstimation.ToVector<T>(fit.Alpha);
        _beta = ArimaEstimation.ToVector<T>(fit.Beta);
        ConstrainParameters(FloorShare * fit.Backcast);
        CalculateVariances();

        // Store learned GARCH parameters as ModelParameters for GetParameters() / serialization
        // Layout: [omega_0, alpha_0..alpha_p, beta_0..beta_q]
        ModelParameters = Vector<T>.Concatenate(_omega, _alpha, _beta);
    }

    // A constant or autoregressive mean is fitted together with the variance equation, as in Python's arch: the turbulent
    // stretches of the series then count less for the mean than the calm ones.
    private GarchEstimation.Fit? FitWithMean(double[] series, out double[] shocks)
    {
        shocks = Array.Empty<double>();
        if (_meanModel is not ARIMAModel<T> arima || arima.PlainAutoregression is not (int lags, bool constant)) return null;

        GarchEstimation.Fit fit = Fitted(series, lags, constant);
        double[] ar = fit.Autoregression;

        // An explosive mean has no level to return to, which the mean model needs; the variance is then fitted around it.
        if (!ArimaEstimation.IsInvertibleMa(Array.ConvertAll(ar, weight => -weight))) return null;

        double variance = fit.Omega / Math.Max(1e-6, 1.0 - fit.Alpha.Sum() - fit.Beta.Sum());
        arima.SetAutoregression(fit.Constant, ar, variance);
        shocks = Enumerable.Range(lags, series.Length - lags)
            .Select(t => series[t] - fit.Constant - ar.Select((weight, i) => weight * series[t - 1 - i]).Sum()).ToArray();
        return fit;
    }

    // Any other mean model keeps its own fit, and the variance equation describes its one-step errors.
    private GarchEstimation.Fit FitAroundMean(Matrix<T> x, double[] series, out double[] shocks)
    {
        double[] expected = ArimaEstimation.ToDoubles(_meanModel.Predict(x));
        int startUp = _meanModel is TimeSeriesModelBase<T> model ? Math.Min(model.StartUpRows, series.Length) : 0;
        shocks = Enumerable.Range(startUp, series.Length - startUp).Select(t => series[t] - expected[t]).ToArray();
        return Fitted(shocks, 0, false);
    }

    private GarchEstimation.Fit Fitted(double[] series, int lags, bool constant) => GarchEstimation.Estimate(
        series, lags, constant, _garchOptions.ARCHOrder, _garchOptions.GARCHOrder, FloorShare, _garchOptions.MaxIterations,
        _garchOptions.Tolerance > 0 ? _garchOptions.Tolerance : 1e-8, TrainingCancellationToken);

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
        int[] positions = _meanModel is ARIMAModel<T> { SeriesOfEarlierFile: not null }
            ? Enumerable.Range(0, input.Rows).ToArray()
            : ArimaEstimation.ResolvePositions(
                ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep, trained);
        int steps = positions.Length == 0 ? 0 : positions.Max() - trained + 1;
        if (steps > 0 && _trainingSeries.Length == 0)
        {
            throw new InvalidOperationException(
                "This model comes from a file of an earlier version, which does not hold the training series that the range of a " +
                "forecast needs. Train the model again, or use ForecastWithQuantiles with the series.");
        }

        GarchForecastDistribution? ahead = steps > 0 ? DistributionAfter(_trainingSeries, steps) : null;

        var half = new Dictionary<int, double>();
        double[] centers = ArimaEstimation.ToDoubles(predictions), variances = ArimaEstimation.ToDoubles(_conditionalVariances);
        var lower = new double[positions.Length];
        var upper = new double[positions.Length];
        for (int i = 0; i < positions.Length; i++)
        {
            int position = positions[i];
            if (!half.TryGetValue(position, out double width))
            {
                width = ahead is not null && position >= trained
                    ? ahead.Quantile(position - trained, 0.5 + (confidence / 2.0))
                    : normal * Math.Sqrt(variances[position]);
                half[position] = width;
            }

            lower[i] = centers[i] - width;
            upper[i] = centers[i] + width;
        }

        return (predictions, ArimaEstimation.ToVector<T>(lower), ArimaEstimation.ToVector<T>(upper));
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

    private double NextMean(Vector<T> history) => NumOps.ToDouble(Forecast(history, 1)[0]);

    // The one-step errors of the mean model over a history and their variances. Those of the training series are known; of
    // the values after it, or of another series, as many are computed as still weigh in the variance equation.
    private (double[] Shocks, double[] Variances) ShocksOf(Vector<T> history, double[] alpha, double[] beta)
    {
        const int Longest = 500;
        double omega = NumOps.ToDouble(_omega[0]);
        int trained = _trainingSeries.Length;
        bool continues = trained > 0 && history.Length >= trained
            && history.AsSpan().Slice(0, trained).SequenceEqual(_trainingSeries.AsSpan());
        var shocks = continues ? ArimaEstimation.ToDoubles(_residuals).ToList() : new List<double>();
        var variances = continues ? ArimaEstimation.ToDoubles(_conditionalVariances).ToList() : new List<double>();

        int first = continues ? trained : Math.Max(1, history.Length - Longest);
        double[] values = ArimaEstimation.ToDoubles(history);
        double unconditional = omega / Math.Max(1e-6, 1.0 - alpha.Sum() - beta.Sum());
        for (int t = first; t < history.Length; t++)
        {
            double expected = NextMean(history.Slice(0, t));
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

            shocks.Add(values[t] - expected);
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

        if (input is null) throw new ArgumentNullException(nameof(input));

        // Get the mean prediction from the mean model
        // A constant mean, the default, uses no past values.
        T meanPrediction = _meanModel.PredictSingle(_meanModel is ARIMAModel<T> { IsConstant: true } ? new Vector<T>(0) : input);

        // The point prediction is the conditional mean, as in Predict. The conditional variance says how far an
        // observation may fall from it; adding a random draw of that size here, as this did, made every call
        // return a different number and Forecast, which feeds each prediction back, a random walk.
        return meanPrediction;
    }
}
