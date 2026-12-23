using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Dynamic Regression model with ARIMA errors for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// This model combines regression analysis with ARIMA (AutoRegressive Integrated Moving Average) error modeling.
/// It first models the relationship between the target variable and external predictors using regression,
/// then applies ARIMA modeling to the residuals to capture temporal patterns in the error terms.
/// </para>
/// 
/// <para>
/// For Beginners:
/// Dynamic Regression with ARIMA Errors is like having two powerful forecasting tools working together:
/// 
/// 1. Regression Component: This part captures how external factors (like temperature, price changes,
///    or marketing campaigns) affect what you're trying to predict. For example, if you're forecasting
///    ice cream sales, this component would measure how much each degree of temperature increases sales.
/// 
/// 2. ARIMA Error Component: After accounting for external factors, there are often still patterns
///    in the data that the regression alone can't explain. The ARIMA component captures these patterns
///    by looking at:
///    - Past values (AR - AutoRegressive)
///    - Trends removed through differencing (I - Integrated)
///    - Past prediction errors (MA - Moving Average)
/// 
/// When combined, these components create a powerful forecasting model that can:
/// - Account for the impact of known external factors
/// - Capture complex temporal patterns in the data
/// - Handle both stationary and non-stationary time series
/// - Provide more accurate forecasts than either approach alone
/// 
/// This model is particularly useful when you have both:
/// - External variables that influence your target variable
/// - Temporal patterns that persist in the data after accounting for these external influences
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a dynamic regression with ARIMA errors for exogenous-variable forecasting
/// var options = new DynamicRegressionWithARIMAErrorsOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DynamicRegressionWithARIMAErrors&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// // future values of the exogenous drivers, one row per period ahead
/// var futureExogenous = new Matrix&lt;double&gt;(new double[,] { { 9.0, 10.0 }, { 11.0, 12.0 } });
/// Vector&lt;double&gt; forecast = result.Predict(futureExogenous);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Regression)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting: Principles and Practice", "https://otexts.com/fpp3/", Year = 2021, Authors = "Rob J. Hyndman, George Athanasopoulos")]
public partial class DynamicRegressionWithARIMAErrors<T> : TimeSeriesModelBase<T>, IExogenousForecastModel<T>
{
    /// <summary>
    /// Forecasts from future exogenous regressors (the unified facade-forecast entry point).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Produces a genuine OUT-OF-SAMPLE forecast of the periods right after the training data. With
    /// <c>d = DifferenceOrder</c> the series and the regressors are differenced together: each step's
    /// differenced value is the regression on the differenced future regressors (the first <c>d</c>
    /// against the last training rows) plus the ARMA forecast of the regression error, seeded from the
    /// in-sample errors and innovations (future innovations are zero in expectation), and the result is
    /// integrated back from the last observed values, as R's <c>forecast(Arima(y, xreg = x), xreg = newx)</c>
    /// does. This is distinct from <see cref="Predict(Matrix{T})"/>, which
    /// returns the in-sample fitted values when the requested span fits inside the training window —
    /// correct for backtesting, but not for forecasting ahead of the trained series.
    /// </para>
    /// <para><b>For Beginners:</b> This answers "what comes next?" given the future values of your
    /// external factors. It applies the learned regression to those future factors and adds the
    /// model's best guess of the remaining auto-correlated error, which fades out as it gets further
    /// from the data the model has actually seen.
    /// </para>
    /// </remarks>
    public Vector<T> ForecastWithExogenous(Matrix<T> futureExogenous)
    {
        if (futureExogenous is null)
        {
            throw new ArgumentNullException(nameof(futureExogenous));
        }

        EnsureForecastReady();
        return ForecastFrom(_trainingSeries, ExogenousTailMatrix(), _trainingResiduals, futureExogenous);
    }

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public DynamicRegressionWithARIMAErrors()
        : this(new DynamicRegressionWithARIMAErrorsOptions<T>())
    {
    }

    /// <summary>
    /// Configuration options for the Dynamic Regression with ARIMA Errors model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These options control how the model works, including:
    /// - How many past values to consider (AR order)
    /// - How many past prediction errors to consider (MA order)
    /// - How many times to difference the data (difference order)
    /// - How many external factors to include in the regression
    /// - Which regularization method to use (to prevent overfitting)
    /// - Which matrix decomposition to use for solving linear systems
    /// </remarks>
    private DynamicRegressionWithARIMAErrorsOptions<T> _arimaOptions;

    /// <summary>
    /// Regularization method to prevent overfitting in the regression component.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// Regularization helps prevent the model from becoming too complex and overfitting the training data.
    /// It's like putting constraints on the model so it focuses on the most important patterns
    /// rather than trying to explain every little fluctuation (which might just be noise).
    /// 
    /// Common regularization methods include:
    /// - L1 (Lasso): Can set some coefficients to exactly zero, effectively removing less important variables
    /// - L2 (Ridge): Shrinks all coefficients toward zero, but rarely makes them exactly zero
    /// - ElasticNet: A combination of L1 and L2 regularization
    /// </remarks>
    private IRegularization<T, Matrix<T>, Vector<T>> _regularization;

    /// <summary>
    /// Coefficients for the regression component, representing the impact of external variables.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients measure how much each external factor affects your target variable.
    /// 
    /// For example, if you're forecasting sales:
    /// - A coefficient of 5 for advertising spend means every additional $1 spent on ads results in 5 more units sold
    /// - A coefficient of -2 for price means every $1 price increase results in 2 fewer units sold
    /// 
    /// The model learns these coefficients from your historical data to quantify relationships
    /// between external factors and what you're predicting.
    /// </remarks>
    /// <para>
    /// Predict and every forecast multiply the regressors by this vector. Its length follows the regressor columns seen
    /// in training.
    /// </para>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _regressionCoefficients;

    /// <summary>
    /// Coefficients for the autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past value influences the prediction.
    /// 
    /// For example, if the AR coefficient for yesterday's value is 0.7, it means yesterday's
    /// value has a strong influence on today's prediction. A negative coefficient would mean
    /// the value tends to move in the opposite direction.
    /// 
    /// These coefficients are applied to the regression residuals (errors), not to the original time series.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    /// <summary>
    /// Coefficients for the moving average (MA) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past prediction error influences the forecast.
    /// 
    /// For example, if the MA coefficient for yesterday's error is 0.3, it means if yesterday's
    /// prediction was too high by 10 units, today's prediction will be adjusted downward by 3 units.
    /// 
    /// This helps the model correct for systematic errors in its predictions.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// The last <c>DifferenceOrder</c> rows of the training regressors, row-major.
    /// </summary>
    /// <remarks>
    /// The regression is fitted on the differenced regressors, so the first <c>DifferenceOrder</c> future rows are
    /// differenced against these when the model forecasts past the end of the training data.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _exogenousTail = Vector<T>.Empty();

    /// <summary>
    /// The constant term (intercept) in the regression equation.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// The intercept represents the baseline value when all other factors are zero.
    /// It's like the starting point before applying the effects of external factors
    /// and time series patterns.
    /// 
    /// For example, if you're predicting ice cream sales, the intercept might represent
    /// the baseline daily sales you'd expect regardless of temperature, promotions, etc.
    /// </remarks>
    private T _intercept;

    /// <summary>
    /// The differencing order the stored coefficients, residuals and regressor tail were fitted with. Forecasts use this
    /// order, not the options object (which the caller can still change), until the next successful fit.
    /// </summary>
    private int _fittedDifferenceOrder;

    /// <summary>
    /// Whether the last fit completed: the final slopes, mean, errors and regressor tail all belong to one fit. Cleared
    /// by <see cref="Reset"/> and when a fit starts, set only as the last step of a fit, so a fit that throws or is
    /// cancelled part-way cannot be forecast from.
    /// </summary>
    private bool _forecastReady;

    /// <summary>Stored training series for in-sample predictions.</summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    /// <summary>
    /// The in-sample regression residuals (the ARIMA error term y - intercept - beta . x), retained
    /// so <see cref="ForecastWithExogenous"/> can seed its AR error forecast from the tail of the
    /// data the model was actually fit on.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingResiduals = Vector<T>.Empty();

    /// <summary>
    /// The training regressors, one row per observation: replaced slopes leave different residuals. Empty in a model
    /// loaded from a checkpoint that did not keep them, whose residuals stay as they were fitted.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _trainingRegressors = new Matrix<T>(0, 0);

    /// <summary>
    /// Creates a new Dynamic Regression with ARIMA Errors model with the specified options.
    /// </summary>
    /// <param name="options">Options for configuring the model, including AR order, MA order, 
    /// differencing order, and external regressors.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor creates a new instance of the model with the specified settings.
    /// 
    /// The options include:
    /// - AROrder: How many past values to consider (like using yesterday and the day before to predict today)
    /// - MAOrder: How many past prediction errors to consider
    /// - DifferenceOrder: How many times to difference the data to remove trends
    /// - ExternalRegressors: How many external variables to include in the model
    /// - Regularization: What method to use to prevent the model from becoming too complex
    /// 
    /// These settings should be chosen based on your specific data and forecasting needs.
    /// </remarks>
    public DynamicRegressionWithARIMAErrors(DynamicRegressionWithARIMAErrorsOptions<T> options) : base(options)
    {
        _arimaOptions = options;
        _regressionCoefficients = new Vector<T>(options.ExternalRegressors);
        _arCoefficients = new Vector<T>(options.AROrder);
        _maCoefficients = new Vector<T>(options.MAOrder);
        _intercept = NumOps.Zero;
        _regularization = options.Regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
    }

    /// <summary>
    /// Makes predictions using the trained model.
    /// </summary>
    /// <param name="xNew">Matrix of external regressors for the periods to be predicted.</param>
    /// <returns>Vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// The rows of <paramref name="xNew"/> are read as starting at the first training period. Rows inside the
    /// training span return the observed values; each row past it is a forecast:
    /// 1. The regression on that period's external factors (differenced as many times as the series was)
    /// 2. Plus the ARMA forecast of the regression error (AR and MA terms)
    /// 3. If differencing was used in training, the forecast is integrated back from the last observed values
    /// 
    /// The combination of regression and ARIMA components allows the model to make forecasts
    /// that account for both external influences and internal time-dependent patterns.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> xNew)
    {
        if (xNew is null)
        {
            throw new ArgumentNullException(nameof(xNew));
        }

        int horizon = xNew.Rows;
        int n = _trainingSeries.Length;

        if (n == 0)
        {
            // Untrained: the regression mean alone.
            int columns = Math.Min(xNew.Columns, _regressionCoefficients.Length);
            Vector<T> regression = columns == 0
                ? new Vector<T>(horizon)
                : xNew.GetSubMatrix(0, 0, horizon, columns) * _regressionCoefficients.GetSubVector(0, columns);
            return Engine.Add(regression, Engine.Fill(horizon, _intercept));
        }

        // Rows inside the training span are the observed values; rows past it are forecast from the end of the
        // training data: the regression on the future regressors plus the ARIMA error forecast.
        int inSample = Math.Min(horizon, n);
        Vector<T> fitted = _trainingSeries.GetSubVector(0, inSample);
        if (horizon == inSample)
        {
            return fitted;
        }

        Vector<T> ahead = ForecastWithExogenous(xNew.GetSubMatrix(inSample, 0, horizon - inSample, xNew.Columns));
        return Vector<T>.Concatenate(fitted, ahead);
    }

    /// <summary>
    /// Applies differencing to the time series to make it stationary.
    /// </summary>
    /// <param name="y">The original time series.</param>
    /// <param name="order">The number of times to apply differencing.</param>
    /// <returns>The differenced time series.</returns>
    /// <remarks>
    /// For Beginners:
    /// Differencing is a technique that transforms the data to remove trends. Instead of looking at
    /// absolute values, it looks at changes from one period to the next.
    /// 
    /// For example:
    /// - Original data: [10, 15, 14, 18]
    /// - After first-order differencing: [5, -1, 4] (the differences between consecutive values)
    /// - After second-order differencing: [-6, 5] (the differences of the differences)
    /// 
    /// This helps make the data "stationary," which means its statistical properties don't change over time.
    /// Many time series models work better with stationary data.
    /// 
    /// The "order" parameter tells the method how many times to apply this differencing operation.
    /// </remarks>
    private static Vector<T> DifferenceTimeSeries(Vector<T> y, int order)
        => TimeSeriesEngineOps<T>.Difference(y, 1, order);

    /// <summary>
    /// Reverses the differencing process to convert predictions back to the original scale.
    /// </summary>
    /// <param name="differencedForecast">The forecast on the scale differenced <paramref name="order"/> times.</param>
    /// <param name="history">The observed series the forecast continues.</param>
    /// <param name="order">The number of differences to undo.</param>
    /// <returns>Predictions in the original scale.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method "undoes" the differencing that was applied during training. Since differencing
    /// looks at changes rather than absolute values, we need the original starting values to
    /// convert back.
    /// 
    /// For example:
    /// - If original data was [10, 15, 14, 18]
    /// - And differenced data was [5, -1, 4]
    /// - To predict the next value in the original scale, we need both the prediction in the differenced scale
    ///   (let's say 2) and the last value of the original series (18)
    /// - The prediction in the original scale would be 18 + 2 = 20
    /// 
    /// This method handles this conversion process, potentially through multiple levels of differencing.
    /// </remarks>
    private static Vector<T> InverseDifferenceTimeSeries(Vector<T> differencedForecast, Vector<T> history, int order)
    {
        // Undo one difference at a time, innermost first: level k of the forecast continues from the last value of
        // the k-times-differenced history.
        Vector<T> result = differencedForecast;
        for (int k = order - 1; k >= 0; k--)
        {
            Vector<T> level = TimeSeriesEngineOps<T>.Difference(history, 1, k);
            result = TimeSeriesEngineOps<T>.Integrate(result, level.GetSubVector(level.Length - 1, 1));
        }

        return result;
    }

    /// <summary>
    /// Forecasts past the end of <paramref name="history"/> from the regression on the future regressors and the
    /// ARMA forecast of the differenced regression errors, then undoes the differencing.
    /// </summary>
    /// <param name="history">The observed series the forecast continues.</param>
    /// <param name="exogenousTail">The last <c>DifferenceOrder</c> regressor rows of the history.</param>
    /// <param name="regressionErrors">The differenced regression errors of the history.</param>
    /// <param name="futureExogenous">The regressors of the periods to forecast, one row per period.</param>
    /// <remarks>
    /// With <c>d</c> differences the model is <c>(1-B)^d y_t = beta . (1-B)^d x_t + eta_t</c> with <c>eta_t</c>
    /// ARMA(p, q), as R's <c>forecast::Arima(y, xreg = x, order = c(p, d, q))</c> fits it (Hyndman and Athanasopoulos,
    /// Forecasting: Principles and Practice, section 10.1). The forecast of <c>(1-B)^d y</c> is integrated back to the
    /// level of <paramref name="history"/>.
    /// </remarks>
    private Vector<T> ForecastFrom(Vector<T> history, Matrix<T> exogenousTail, Vector<T> regressionErrors, Matrix<T> futureExogenous)
    {
        int order = _fittedDifferenceOrder;
        int horizon = futureExogenous.Rows;
        if (horizon == 0)
        {
            return new Vector<T>(0);
        }

        int columns = _regressionCoefficients.Length;
        if (futureExogenous.Columns != columns)
        {
            throw new ArgumentException(
                $"The future regressors have {futureExogenous.Columns} columns; the model was fitted on {columns}.",
                nameof(futureExogenous));
        }

        Matrix<T> differencedFuture = order == 0
            ? futureExogenous
            : TimeSeriesEngineOps<T>.DifferenceRows(StackRows(exogenousTail, futureExogenous), order);
        Vector<T> mean = Engine.Add(differencedFuture * _regressionCoefficients, Engine.Fill(horizon, _intercept));
        Vector<T> differencedForecast = Engine.Add(mean, ForecastRegressionErrors(regressionErrors, horizon));

        return order == 0 ? differencedForecast : InverseDifferenceTimeSeries(differencedForecast, history, order);
    }

    /// <summary>
    /// The ARMA(p, q) forecast of the regression errors: the past errors and the in-sample innovations seed the
    /// recursion, and the innovations of the forecast periods are zero, their expectation.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("ARMA forecast recursion: each step's error is a short p- and q-term sum over the steps before it, "
        + "including the step just forecast, so the steps cannot run as one engine op.")]
    private Vector<T> ForecastRegressionErrors(Vector<T> errors, int horizon)
    {
        // The exact forecast from the Kalman-filtered state of the stationary error model, the one that goes with
        // the maximum-likelihood fit; the conditional recursion below (innovations started at zero) is kept for a
        // non-stationary error model, which has no stationary state to filter from.
        var exact = ArimaMaximumLikelihood.Forecast(
            new ArmaFit
            {
                ArLags = Enumerable.Range(1, _arCoefficients.Length).ToArray(),
                Ar = ArimaEstimation.ToDoubles(_arCoefficients),
                MaLags = Enumerable.Range(1, _maCoefficients.Length).ToArray(),
                Ma = ArimaEstimation.ToDoubles(_maCoefficients),
            },
            ArimaEstimation.ToDoubles(errors),
            horizon);
        if (exact is not null) return ArimaEstimation.ToVector<T>(exact);

        int n = errors.Length;
        int p = Math.Min(_arimaOptions.AROrder, _arCoefficients.Length);
        int q = Math.Min(_arimaOptions.MAOrder, _maCoefficients.Length);
        Vector<T> innovations = ComputeModelResiduals(errors);
        Vector<T> path = Vector<T>.Concatenate(errors, new Vector<T>(horizon));

        for (int t = n; t < n + horizon; t++)
        {
            T value = NumOps.Zero;
            for (int i = 1; i <= p && t - i >= 0; i++)
            {
                value = NumOps.Add(value, NumOps.Multiply(_arCoefficients[i - 1], path[t - i]));
            }

            for (int j = 1; j <= q; j++)
            {
                int s = t - j;
                if (s >= 0 && s < n)
                {
                    value = NumOps.Add(value, NumOps.Multiply(_maCoefficients[j - 1], innovations[s]));
                }
            }

            path[t] = value;
        }

        return path.GetSubVector(n, horizon);
    }

    /// <summary>Throws unless the last fit completed (see <see cref="_forecastReady"/>).</summary>
    private void EnsureForecastReady()
    {
        if (!_forecastReady)
        {
            throw new InvalidOperationException(
                "The model has no completed fit to forecast from. Train it (a fit that failed or was cancelled does not count).");
        }
    }

    /// <summary>The rows of <paramref name="top"/> followed by the rows of <paramref name="bottom"/>.</summary>
    private Matrix<T> StackRows(Matrix<T> top, Matrix<T> bottom)
    {
        if (top.Rows == 0)
        {
            return bottom;
        }

        return Engine.TensorConcatenate(new[] { Tensor<T>.FromMatrix(top), Tensor<T>.FromMatrix(bottom) }, 0).ToMatrix();
    }

    /// <summary><see cref="_exogenousTail"/> as a matrix of <c>DifferenceOrder</c> rows.</summary>
    private Matrix<T> ExogenousTailMatrix()
    {
        int order = _fittedDifferenceOrder;
        int columns = _regressionCoefficients.Length;
        if (order == 0 || columns == 0 || _exogenousTail.Length != order * columns)
        {
            return new Matrix<T>(0, columns);
        }

        return Engine.Reshape(Tensor<T>.FromVector(_exogenousTail), new[] { order, columns }).ToMatrix();
    }

    /// <summary>
    /// Fits the regression component of the model to the data.
    /// </summary>
    /// <param name="x">Feature matrix of external regressors.</param>
    /// <param name="y">Target vector of time series values.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method fits the regression part of the model, which captures how external
    /// factors affect your target variable.
    /// 
    /// It uses Ordinary Least Squares (OLS) regression, which is a standard statistical technique
    /// for estimating relationships between variables. The method:
    /// 
    /// 1. Calculates how external factors relate to your target variable
    /// 2. Finds the coefficient values that minimize prediction errors
    /// 3. Computes an intercept (baseline value)
    /// 
    /// The result is a set of coefficients that tell you how much each external factor
    /// influences your time series.
    /// </remarks>
    // Fits the slopes, the mean (with d = 0) and the ARMA errors by exact maximum likelihood; false when the
    // likelihood cannot be evaluated (too few values, a perfect fit), leaving the two-step fit to the caller.
    private bool FitByMaximumLikelihood(Matrix<T> x, Vector<T> y)
    {
        bool includeMean = _arimaOptions.DifferenceOrder == 0;
        var columns = new List<double[]>();
        if (includeMean)
        {
            var ones = new double[y.Length];
            for (int t = 0; t < ones.Length; t++) ones[t] = 1.0;
            columns.Add(ones);
        }

        for (int j = 0; j < x.Columns; j++) columns.Add(ArimaEstimation.ToDoubles(x.GetColumn(j)));
        var fit = ArimaMaximumLikelihood.FitRegression(
            ArimaEstimation.ToDoubles(y), columns.ToArray(), Math.Max(0, _arimaOptions.AROrder), Math.Max(0, _arimaOptions.MAOrder),
            ArmaFitMaxIterations, ArmaFitTolerance, TrainingCancellationToken);
        if (fit is null) return false;

        int offset = includeMean ? 1 : 0;
        _intercept = includeMean ? NumOps.FromDouble(fit.Beta[0]) : NumOps.Zero;
        _regressionCoefficients = ArimaEstimation.ToVector<T>(fit.Beta.Skip(offset).ToArray());
        _arCoefficients = ArimaEstimation.ToVector<T>(fit.Ar);
        _maCoefficients = ArimaEstimation.ToVector<T>(fit.Ma);
        return true;
    }

    private void FitRegressionModel(Matrix<T> x, Vector<T> y)
    {
        // With d = 0 the regression carries a mean: least squares on the centred data, the intercept passing through
        // the centroid. With d >= 1 differencing removes any constant and the regression has none, as R's Arima fits
        // a mean only when d = 0 (include.mean).
        bool includeMean = _arimaOptions.DifferenceOrder == 0;
        Matrix<T> design = x;
        Vector<T> target = y;
        Vector<T> columnMeans = new Vector<T>(x.Columns);
        T meanY = NumOps.Zero;
        if (includeMean)
        {
            meanY = NumOps.Divide(Engine.Sum(y), NumOps.FromDouble(y.Length));
            var columnMeansTensor = Engine.TensorDivideScalar(
                Engine.ReduceSum(Tensor<T>.FromMatrix(x), new[] { 0 }, keepDims: false), NumOps.FromDouble(x.Rows));
            columnMeans = columnMeansTensor.ToVector();
            design = Engine.TensorSubtract(Tensor<T>.FromMatrix(x),
                Engine.TensorBroadcastTo(Engine.Reshape(columnMeansTensor, new[] { 1, x.Columns }), new[] { x.Rows, x.Columns })).ToMatrix();
            target = Engine.Subtract(y, Engine.Fill(y.Length, meanY));
        }

        // A column with no variation in the design (a constant regressor, which the intercept already carries, or one
        // that differencing turns into zeros) has no slope to identify and would make the normal equations singular.
        // Its slope is zero; the other columns are solved alone and their slopes scattered back to their positions.
        // With a mean, "no variation" is a column whose values are all equal (tested on the raw column: its centred
        // values can be rounding residue rather than exact zeros); without one, a column that is all zeros.
        var columns = Tensor<T>.FromMatrix(x);
        var variation = includeMean
            ? Engine.TensorSubtract(Engine.ReduceMax(columns, new[] { 0 }, false), Engine.TensorAmin(columns, new[] { 0 }, keepDims: false))
            : Engine.ReduceSum(Engine.TensorAbs(columns), new[] { 0 }, keepDims: false);
        int[] varying = x.Columns == 0 || x.Rows == 0 ? Array.Empty<int>() : Engine.TensorNonzero(variation).ToArray();
        _regressionCoefficients = new Vector<T>(design.Columns);
        if (varying.Length > 0)
        {
            var varyingIndex = new Tensor<int>(varying, new[] { varying.Length });
            Matrix<T> solved = varying.Length == design.Columns
                ? design
                : Engine.TensorIndexSelect(Tensor<T>.FromMatrix(design), varyingIndex, 1).ToMatrix();
            Matrix<T> xT = solved.Transpose();
            Vector<T> slopes = MatrixSolutionHelper.SolveLinearSystem(xT * solved, xT * target, _arimaOptions.DecompositionType);
            _regressionCoefficients = Engine.TensorScatter(
                Tensor<T>.FromVector(_regressionCoefficients), varyingIndex, Tensor<T>.FromVector(slopes), 0).ToVector();
        }

        _intercept = includeMean
            ? NumOps.Subtract(meanY, Engine.DotProduct(_regressionCoefficients, columnMeans))
            : NumOps.Zero;
    }

    /// <summary>
    /// Calculates the residuals from the regression model.
    /// </summary>
    /// <param name="x">Feature matrix of external regressors.</param>
    /// <param name="y">Target vector of time series values.</param>
    /// <returns>Vector of residuals (prediction errors).</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how much of your time series the regression model
    /// couldn't explain. These "leftovers" are called residuals.
    /// 
    /// For each time point, it:
    /// 1. Uses the regression model to make a prediction
    /// 2. Subtracts this prediction from the actual value
    /// 3. The difference is the residual
    /// 
    /// These residuals often still contain time-dependent patterns that the ARIMA
    /// component will try to capture. For example, even after accounting for temperature
    /// effects on ice cream sales, there might still be weekly patterns in the residuals.
    /// </remarks>
    private Vector<T> ExtractResiduals(Matrix<T> x, Vector<T> y)
    {
        // residual = y - Xβ - intercept
        Vector<T> predictions = x * _regressionCoefficients;
        return Engine.Subtract(Engine.Subtract(y, predictions), Engine.Fill(y.Length, _intercept));
    }

    /// <summary>
    /// Fits an ARIMA model to the residuals from the regression component.
    /// </summary>
    /// <param name="residuals">Vector of residuals from the regression model.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method fits the ARIMA part of the model to capture patterns in what
    /// the regression couldn't explain.
    /// 
    /// The process involves:
    /// 1. Calculating how residuals correlate with past residuals (autocorrelations)
    /// 2. Estimating AR coefficients (how past values affect future values)
    /// 3. Estimating MA coefficients (how past errors affect future values)
    /// 4. Fine-tuning these coefficients to best match the observed patterns
    /// 
    /// This helps the model capture cyclical patterns, momentum effects, and other
    /// time-dependent structures that remain after accounting for external factors.
    /// </remarks>
    private void FitARIMAModel(Vector<T> residuals)
    {
        int p = _arimaOptions.AROrder;
        int q = _arimaOptions.MAOrder;
        int maxLag = Math.Max(p, q);

        // Residuals without variation (the regression explains the differenced series exactly, or leaves a constant)
        // have no autocorrelation to estimate: the sample autocorrelations divide by their zero variance. The error
        // process is then zero-coefficient ARMA, and the forecast is the regression's.
        if (NumOps.Equals(StatisticsHelper<T>.CalculateVariance(residuals), NumOps.Zero))
        {
            _arCoefficients = new Vector<T>(p);
            _maCoefficients = new Vector<T>(q);
            return;
        }

        // Calculate autocorrelations
        Vector<T> autocorrelations = CalculateAutocorrelations(residuals, maxLag);

        // Estimate AR coefficients using Yule-Walker equations
        EstimateARCoefficients(autocorrelations, p);

        // Estimate MA coefficients using innovation algorithm
        EstimateMACoefficients(residuals, autocorrelations, q);

        // Perform joint optimization of AR and MA coefficients
        OptimizeARMACoefficients(residuals);
    }

    /// <summary>
    /// Estimates the AR coefficients using the Yule-Walker equations.
    /// </summary>
    /// <param name="autocorrelations">Array of autocorrelations.</param>
    /// <param name="p">The AR order.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method estimates how past values influence future values in the time series.
    /// 
    /// It uses the Yule-Walker equations, which are a set of mathematical formulas that:
    /// 1. Use the autocorrelations (how values relate to past values) as input
    /// 2. Solve a system of linear equations to find the optimal AR coefficients
    /// 
    /// The result is a set of coefficients that capture how each past value contributes
    /// to the prediction of future values. For example, an AR(2) model might show that
    /// yesterday's value has a strong positive effect while the day before has a weaker
    /// negative effect.
    /// 
    /// The method also includes error handling for cases where the equations can't be
    /// solved reliably (which can happen with certain data patterns).
    /// </remarks>
    private void EstimateARCoefficients(Vector<T> autocorrelations, int p)
    {
        // Yule-Walker: R φ = r with R[i, j] = ρ(|i - j|) and r[i] = ρ(i + 1)
        Matrix<T> R = TimeSeriesEngineOps<T>.Toeplitz(autocorrelations, p);
        Vector<T> r = autocorrelations.GetSubVector(1, p);

        try
        {
            _arCoefficients = MatrixSolutionHelper.SolveLinearSystem(R, r, _arimaOptions.DecompositionType);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning($"Error in AR coefficient estimation: {ex}");
            _arCoefficients = new Vector<T>(p); // Initialize with zeros
        }
    }

    /// <summary>
    /// Estimates the MA coefficients using the innovation algorithm.
    /// </summary>
    /// <param name="residuals">Vector of residuals from the regression model.</param>
    /// <param name="autocorrelations">Array of autocorrelations.</param>
    /// <param name="q">The MA order.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method estimates how past prediction errors influence future values.
    /// 
    /// It uses an approach called the "innovation algorithm" that:
    /// 1. Uses both the residuals and their autocorrelations
    /// 2. Iteratively builds up the MA model, starting from simpler to more complex
    /// 3. Calculates coefficients that best explain the pattern of errors
    /// 
    /// The result is a set of coefficients that capture how each past prediction error
    /// contributes to future predictions. For example, an MA(1) model might show that
    /// if yesterday's prediction was too high, today's prediction should be adjusted downward.
    /// 
    /// This helps the model correct for systematic patterns in its errors over time.
    /// </remarks>
    private void EstimateMACoefficients(Vector<T> residuals, T[] autocorrelations, int q)
    {
        _maCoefficients = new Vector<T>(q);
        Vector<T> v = new Vector<T>(q + 1);
        v[0] = autocorrelations[0];

        for (int k = 1; k <= q; k++)
        {
            T sum = NumOps.Zero;
            for (int j = 1; j < k; j++)
            {
                sum = NumOps.Add(sum, NumOps.Multiply(_maCoefficients[j - 1], v[k - j]));
            }
            _maCoefficients[k - 1] = NumOps.Divide(NumOps.Subtract(autocorrelations[k], sum), v[0]);

            for (int j = 1; j <= k; j++)
            {
                v[j] = NumOps.Subtract(v[j], NumOps.Multiply(_maCoefficients[k - 1], v[k - j]));
            }
            v[k] = NumOps.Multiply(_maCoefficients[k - 1], v[0]);
        }
    }

    /// <summary>
    /// Optimizes the AR and MA coefficients jointly to improve model fit.
    /// </summary>
    /// <param name="residuals">Vector of residuals from the regression model.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method fine-tunes both the AR and MA coefficients together to get
    /// the best possible model fit.
    /// 
    /// While the previous methods estimated AR and MA coefficients separately, this method:
    /// 1. Starts with those initial estimates
    /// 2. Uses an iterative approach to refine them together
    /// 3. Repeatedly calculates model residuals and likelihood
    /// 4. Updates coefficients to improve the model fit
    /// 5. Stops when improvements become small enough
    /// 
    /// This joint optimization is important because AR and MA components interact with each other,
    /// and optimizing them together can produce better results than optimizing them separately.
    /// 
    /// The method uses a form of gradient descent, which is like finding the bottom of a valley
    /// by taking small steps downhill from your current position.
    /// </remarks>
    private void OptimizeARMACoefficients(Vector<T> residuals)
    {
        int maxIterations = 100;
        T tolerance = NumOps.FromDouble(1e-6);

        // Track the best (highest-likelihood) coefficients so a worsening step can be rolled back.
        Vector<T> bestAr = _arCoefficients.Clone();
        Vector<T> bestMa = _maCoefficients.Clone();
        T bestLikelihood = ComputeLogLikelihood(ComputeModelResiduals(residuals));
        if (!IsFiniteValue(bestLikelihood))
        {
            return; // degenerate residuals (e.g. zero variance); keep the closed-form estimates
        }

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            Vector<T> modelResiduals = ComputeModelResiduals(residuals);

            UpdateARCoefficients(modelResiduals);
            UpdateMACoefficients(modelResiduals);
            EnforceErrorStationarity();

            T likelihood = ComputeLogLikelihood(ComputeModelResiduals(residuals));
            if (IsWorseLikelihood(likelihood, bestLikelihood))
            {
                _arCoefficients = bestAr;
                _maCoefficients = bestMa;
                break;
            }

            bool converged = HasConverged(likelihood, bestLikelihood, tolerance);
            bestLikelihood = likelihood;
            bestAr = _arCoefficients.Clone();
            bestMa = _maCoefficients.Clone();
            if (converged) break;
        }
    }

    /// <summary>A non-finite likelihood or one below the best so far is a worsening step.</summary>
    private bool IsWorseLikelihood(T likelihood, T bestLikelihood)
        => !IsFiniteValue(likelihood) || NumOps.LessThan(likelihood, bestLikelihood);

    /// <summary>Whether the likelihood changed by less than the tolerance.</summary>
    private bool HasConverged(T likelihood, T bestLikelihood, T tolerance)
        => NumOps.LessThan(NumOps.Abs(NumOps.Subtract(likelihood, bestLikelihood)), tolerance);

    /// <summary>
    /// Clamps the AR and MA error-model coefficients into the stable/invertible region so the error
    /// forecast (and the optimization that fits it) cannot diverge.
    /// </summary>
    /// <remarks>
    /// A sufficient condition for the AR (resp. MA) operator 1 - sum(a_i z^i) to have all roots
    /// outside the unit disk — i.e. a stationary, non-explosive recursion — is sum(|a_i|) &lt; 1.
    /// When the combined absolute weight exceeds that, every coefficient is scaled down uniformly.
    /// </remarks>
    private void EnforceErrorStationarity()
    {
        ClampToStableRegion(_arCoefficients);
        ClampToStableRegion(_maCoefficients);
    }

    private void ClampToStableRegion(Vector<T> coefficients)
    {
        // Scale down in place when Σ|c| exceeds 0.99 (same cap as the other ARIMA-family models).
        T cap = NumOps.FromDouble(0.99);
        TimeSeriesEngineOps<T>.ShrinkAbsSum(coefficients, cap, cap);
    }

    private static bool IsFiniteValue(T value)
    {
        double d = Convert.ToDouble(value);
        return !double.IsNaN(d) && !double.IsInfinity(d);
    }

    /// <summary>
    /// Computes residuals using the current ARMA model.
    /// </summary>
    /// <param name="residuals">Vector of residuals from the regression model.</param>
    /// <returns>Vector of model residuals.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how well the current ARIMA model explains
    /// the residuals from the regression.
    /// 
    /// For each time point, it:
    /// 1. Uses the AR and MA components to make a prediction
    /// 2. Subtracts this prediction from the actual residual
    /// 3. The difference is the "model residual" (error in explaining the error!)
    /// 
    /// These model residuals help measure how well the ARIMA component is capturing
    /// the time-dependent patterns. Smaller model residuals indicate a better fit.
    /// 
    /// This is used during optimization to assess how changes to the AR and MA
    /// coefficients impact model performance.
    /// </remarks>
    private Vector<T> ComputeModelResiduals(Vector<T> residuals)
    {
        int n = residuals.Length;
        Vector<T> modelResiduals = new Vector<T>(n);

        for (int t = 0; t < n; t++)
        {
            T prediction = NumOps.Zero;

            for (int i = 0; i < _arimaOptions.AROrder && t - i - 1 >= 0; i++)
            {
                prediction = NumOps.Add(prediction, NumOps.Multiply(_arCoefficients[i], residuals[t - i - 1]));
            }

            for (int i = 0; i < _arimaOptions.MAOrder && t - i - 1 >= 0; i++)
            {
                prediction = NumOps.Add(prediction, NumOps.Multiply(_maCoefficients[i], modelResiduals[t - i - 1]));
            }

            modelResiduals[t] = NumOps.Subtract(residuals[t], prediction);
        }

        return modelResiduals;
    }

    /// <summary>
    /// Computes the log-likelihood of the current ARMA model.
    /// </summary>
    /// <param name="modelResiduals">Vector of model residuals.</param>
    /// <returns>The log-likelihood value.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates a score that measures how well the current model
    /// fits the data. Higher log-likelihood values indicate better fit.
    /// 
    /// The calculation:
    /// 1. Sums the squares of the model residuals
    /// 2. Computes the variance (average squared residual)
    /// 3. Uses this variance in a formula to compute the log-likelihood
    /// 
    /// Log-likelihood is a standard statistical measure used to compare different models
    /// or different parameter settings within the same model. During optimization,
    /// the goal is to find parameters that maximize this value.
    /// 
    /// Think of it as a score card for your model - the higher the score, the better
    /// your model explains the observed data.
    /// </remarks>
    private T ComputeLogLikelihood(Vector<T> modelResiduals)
    {
        // In double: in Half the sum of squared residuals passes 65504 long before the variance does, and the
        // infinite sum made the log-likelihood -inf.
        int n = modelResiduals.Length;
        double variance = (n > 0 ? TensorReductionHelper.SumOfSquaresAsDouble(Engine, modelResiduals.AsTensor()) : 0.0) / n;
        return NumOps.FromDouble(-0.5 * n * (Math.Log(2 * Math.PI * variance) + 1.0));
    }

    /// <summary>
    /// Updates the AR coefficients using gradient descent.
    /// </summary>
    /// <param name="modelResiduals">Vector of model residuals.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method adjusts the AR coefficients to improve model fit.
    /// 
    /// It uses gradient descent, which is an optimization technique that:
    /// 1. Calculates the direction of steepest improvement (the gradient)
    /// 2. Takes a small step in that direction
    /// 3. This gradually moves toward better coefficient values
    /// 
    /// The learning rate controls the size of these steps:
    /// - Too small: Progress is slow but safe
    /// - Too large: Progress is fast but might overshoot the best solution
    /// 
    /// The method calls another function to calculate the gradients for each AR coefficient,
    /// then updates all coefficients accordingly.
    /// </remarks>
    private void UpdateARCoefficients(Vector<T> modelResiduals)
    {
        // Gradient ascent step φ_i += lr · ∂ℓ/∂φ_i for every lag (the gradients do not depend on φ).
        int p = _arimaOptions.AROrder;
        if (p == 0)
        {
            return;
        }

        T learningRate = NumOps.FromDouble(0.01);
        var gradients = ARGradients(modelResiduals, p);
        Engine.Add(_arCoefficients.GetSubVector(0, p), Engine.Multiply(gradients, learningRate))
            .CopyTo(_arCoefficients.AsWritableSpan());
    }

    /// <summary>
    /// ∂ℓ/∂φ_i = -2 / (n - i - 1) · Σ_t r[t] r[t - i - 1] for lags i = 0..p-1 (zero when no pair exists).
    /// </summary>
    private Vector<T> ARGradients(Vector<T> modelResiduals, int p)
    {
        int n = modelResiduals.Length;
        var sums = TimeSeriesEngineOps<T>.LagProductSums(modelResiduals, p).GetSubVector(1, p);
        var counts = Engine.ScalarMinusTensor(NumOps.FromDouble(n - 1), Engine.TensorArange<T>(0, p, 1));
        var scale = Engine.TensorWhere(
            Engine.TensorGreaterThan(counts, NumOps.Zero),
            Engine.TensorDivide(Engine.TensorFullLike(counts, NumOps.FromDouble(-2.0)), counts),
            Engine.TensorZerosLike(counts));
        return Engine.Multiply(scale.ToVector(), sums);
    }

    /// <summary>
    /// Updates the MA coefficients using gradient descent.
    /// </summary>
    /// <param name="modelResiduals">Vector of model residuals.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method adjusts the MA coefficients to improve model fit.
    /// 
    /// Similar to the AR coefficient update, it:
    /// 1. Calculates the gradient for each MA coefficient
    /// 2. Takes a small step in the direction of improvement
    /// 3. This gradually refines the coefficients
    /// 
    /// The MA coefficients capture how past prediction errors influence future predictions.
    /// Optimizing these coefficients helps the model better correct for systematic errors
    /// in its forecasts.
    /// 
    /// Both AR and MA coefficient updates together help the model find the optimal
    /// representation of time-dependent patterns in the data.
    /// </remarks>
    private void UpdateMACoefficients(Vector<T> modelResiduals)
    {
        // Gauss-Seidel gradient ascent: each θ_i step uses the coefficients already updated before it.
        T learningRate = NumOps.FromDouble(0.01);
        int q = _arimaOptions.MAOrder;
        for (int i = 0; i < q; i++)
        {
            T gradient = ComputeMAGradient(modelResiduals, i);
            var step = Engine.Multiply(Engine.Multiply(Vector<T>.CreateStandardBasis(_maCoefficients.Length, i), gradient), learningRate);
            Engine.Add(_maCoefficients, step).CopyTo(_maCoefficients.AsWritableSpan());
        }
    }

    /// <summary>
    /// Computes the gradient for an AR coefficient.
    /// </summary>
    /// <param name="modelResiduals">Vector of model residuals.</param>
    /// <param name="lag">The lag index for which to compute the gradient.</param>
    /// <returns>The gradient value.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how much and in which direction to adjust a specific
    /// AR coefficient to improve the model.
    /// 
    /// The gradient indicates:
    /// - The direction of adjustment (positive or negative)
    /// - The magnitude of adjustment (large or small)
    /// 
    /// It measures how changing the coefficient would affect the model residuals.
    /// A large gradient means changing the coefficient would have a big impact on model fit.
    /// 
    /// The calculation examines how residuals at each time point relate to residuals at
    /// the specified lag. This helps determine how important that particular lag is for
    /// prediction.
    /// </remarks>
    private T ComputeARGradient(Vector<T> modelResiduals, int lag)
    {
        // -2 / count · Σ_{t > lag} r[t] r[t - lag - 1]
        int count = modelResiduals.Length - (lag + 1);
        if (count <= 0) return NumOps.Zero;

        T gradient = Engine.DotProduct(modelResiduals.GetSubVector(lag + 1, count), modelResiduals.GetSubVector(0, count));
        return NumOps.Multiply(NumOps.FromDouble(-2.0 / count), gradient);
    }

    /// <summary>
    /// Computes the gradient for an MA coefficient.
    /// </summary>
    /// <param name="modelResiduals">Vector of model residuals.</param>
    /// <param name="lag">The lag index for which to compute the gradient.</param>
    /// <returns>The gradient value.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how much and in which direction to adjust a specific
    /// MA coefficient to improve the model.
    /// 
    /// Similar to the AR gradient, it measures the potential effect of changing the
    /// MA coefficient on model fit. However, the calculation is more complex because:
    /// 
    /// 1. MA terms involve previous model residuals (not observed residuals)
    /// 2. Changes to MA coefficients have cascading effects on all subsequent predictions
    /// 
    /// The gradient weighs how much each residual is influenced by previous errors,
    /// helping determine the optimal MA coefficient values for capturing patterns
    /// in the prediction errors.
    /// </remarks>
    private T ComputeMAGradient(Vector<T> modelResiduals, int lag)
    {
        // -2 / count · Σ_{t > lag} r[t] · Σ_i θ_i r[t - i - 1] (MA terms truncated at the series start)
        int count = modelResiduals.Length - (lag + 1);
        if (count <= 0) return NumOps.Zero;

        int q = _arimaOptions.MAOrder;
        var padded = Vector<T>.Concatenate(new Vector<T>(q), modelResiduals);
        var lags = TimeSeriesEngineOps<T>.LagMatrix(padded, q, q + lag + 1, count);
        var prevError = Engine.MatrixVectorMultiply(lags, _maCoefficients.GetSubVector(0, q));
        T gradient = Engine.DotProduct(modelResiduals.GetSubVector(lag + 1, count), prevError);
        return NumOps.Multiply(NumOps.FromDouble(-2.0 / count), gradient);
    }

    /// <summary>
    /// Calculates autocorrelations of a time series up to a specified lag.
    /// </summary>
    /// <param name="y">The time series.</param>
    /// <param name="maxLag">The maximum lag to calculate autocorrelations for.</param>
    /// <returns>Array of autocorrelations from lag 0 to maxLag.</returns>
    /// <remarks>
    /// For Beginners:
    /// Autocorrelation measures how similar a time series is to a delayed version of itself.
    /// It helps identify patterns and dependencies over time.
    /// 
    /// For example:
    /// - An autocorrelation of 0.8 at lag 1 means values tend to be very similar to the previous day's values
    /// - An autocorrelation of -0.4 at lag 7 means values tend to be opposite of values from a week ago
    /// - An autocorrelation near 0 means there's no relationship between values at that time lag
    /// 
    /// The result is an array where:
    /// - Position 0 contains the autocorrelation at lag 0 (always 1.0)
    /// - Position 1 contains the autocorrelation at lag 1 (correlation with previous value)
    /// - Position 2 contains the autocorrelation at lag 2 (correlation with value from 2 periods ago)
    /// And so on...
    /// 
    /// These autocorrelations help determine the appropriate structure for the ARIMA model.
    /// </remarks>
    private Vector<T> CalculateAutocorrelations(Vector<T> y, int maxLag)
    {
        return TimeSeriesEngineOps<T>.Autocorrelations(y, maxLag);
    }

    /// <summary>
    /// Updates and optimizes model parameters before making predictions.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This private method applies several adjustments to ensure the model is stable
    /// and will generate reliable forecasts.
    /// 
    /// The adjustments include:
    /// 
    /// 1. Ensuring AR stationarity - This prevents the AR component from generating
    ///    predictions that explode or oscillate wildly
    /// 
    /// 2. Ensuring MA invertibility - This ensures the MA component behaves in a stable
    ///    and predictable way
    /// 
    /// 3. Normalizing regression coefficients - This helps prevent any single external
    ///    factor from dominating the model
    /// 
    /// 4. Applying regularization - This prevents overfitting by constraining coefficient values
    /// 
    /// 5. Updating the intercept - This adjusts the baseline prediction level based on
    ///    the differencing that was applied
    /// 
    /// These adjustments work together to ensure the model makes reasonable, stable predictions.
    /// </remarks>
    private void UpdateModelParameters()
    {
        // 1. Ensure stationarity of AR process
        EnsureARStationarity();

        // 2. Ensure invertibility of MA process
        EnsureMAInvertibility();

        // NOTE: regression coefficients are intentionally NOT renormalized. Rescaling the fitted
        // OLS slopes to unit norm destroys the regression scale (e.g. a lone slope of 0.5066 becomes
        // exactly 1.0), so y = intercept + beta . x would forecast at the wrong magnitude. The
        // coefficients must keep the scale OLS fit them at; optional shrinkage is handled by the
        // configured regularizer below, which preserves scale when no regularization is configured.

        // 3. Apply regularization to prevent overfitting
        ApplyRegularization();

    }

    /// <summary>
    /// Applies regularization to the regression coefficients.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This private method helps prevent overfitting by applying constraints to the
    /// regression coefficients.
    /// 
    /// Overfitting happens when a model learns to explain noise or random fluctuations
    /// in the training data instead of the true underlying patterns. This makes the model
    /// perform well on training data but poorly on new data.
    /// 
    /// Regularization helps by:
    /// - Shrinking coefficient values toward zero
    /// - Potentially eliminating less important variables
    /// - Balancing model complexity against accuracy
    /// 
    /// The specific regularization method used depends on what was specified in the model options
    /// (L1/Lasso, L2/Ridge, ElasticNet, or none).
    /// </remarks>
    private void ApplyRegularization()
    {
        _regressionCoefficients = _regularization.Regularize(_regressionCoefficients);
    }

    /// <summary>
    /// Ensures the AR process is stationary by scaling coefficients if necessary.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This private method ensures that the AR component will produce stable predictions.
    /// 
    /// A "stationary" AR process means that predictions won't explode to infinity or
    /// oscillate wildly over time. This is important for making reliable forecasts.
    /// 
    /// The method uses a simple but effective approach:
    /// 1. Calculates the sum of absolute values of AR coefficients
    /// 2. If this sum exceeds 1, scales all coefficients down proportionally
    /// 
    /// For example, if coefficients are [0.7, 0.5], their sum is 1.2, which exceeds 1.
    /// They would be scaled down to approximately [0.58, 0.41] to ensure stationarity.
    /// 
    /// This constraint helps ensure the model's long-term behavior is reasonable.
    /// </remarks>
    private void EnsureARStationarity()
    {
        // When Σ|φ| > 1, scale in place so that Σ|φ| = 0.99
        TimeSeriesEngineOps<T>.ShrinkAbsSum(_arCoefficients, NumOps.One, NumOps.FromDouble(0.99));
    }

    /// <summary>
    /// Ensures the MA process is invertible by scaling coefficients if necessary.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This private method ensures that the MA component will produce stable and
    /// well-behaved predictions.
    /// 
    /// "Invertibility" is a technical property that ensures the MA process can be
    /// equivalently represented as an infinite AR process. This makes the model more
    /// interpretable and better behaved.
    /// 
    /// Similar to ensuring AR stationarity, the method:
    /// 1. Calculates the sum of absolute values of MA coefficients
    /// 2. If this sum exceeds 1, scales all coefficients down proportionally
    /// 
    /// This constraint helps ensure the model will make sensible predictions and
    /// that coefficient estimates are unique and meaningful.
    /// </remarks>
    private void EnsureMAInvertibility()
    {
        // When Σ|θ| > 1, scale in place so that Σ|θ| = 0.99
        TimeSeriesEngineOps<T>.ShrinkAbsSum(_maCoefficients, NumOps.One, NumOps.FromDouble(0.99));
    }

    /// <summary>
    /// Normalizes the regression coefficients to have unit norm.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This private method adjusts the regression coefficients to prevent any single
    /// external factor from dominating the model.
    /// 
    /// Normalization works by:
    /// 1. Calculating the "norm" of the coefficient vector (a measure of its total size)
    /// 2. Dividing each coefficient by this norm
    /// 
    /// The result is a set of coefficients that maintain their relative importance
    /// to each other, but have a combined "weight" of 1.
    /// 
    /// This can help with numerical stability and prevent one variable with a large
    /// scale from overwhelming the influence of other variables.
    /// </remarks>
    private void NormalizeRegressionCoefficients()
    {
        T norm = NumOps.Sqrt(_regressionCoefficients.DotProduct(_regressionCoefficients));
        if (!NumOps.Equals(norm, NumOps.Zero))
        {
            Engine.Divide(_regressionCoefficients, norm).CopyTo(_regressionCoefficients.AsWritableSpan());
        }
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Matrix of external regressors for testing.</param>
    /// <param name="yTest">Actual target values for testing.</param>
    /// <returns>A dictionary of evaluation metrics (MSE, RMSE, MAE, MAPE).</returns>
    /// <remarks>
    /// For Beginners:
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.
    /// 
    /// It calculates several common error metrics:
    /// 
    /// - MSE (Mean Squared Error): Average of squared differences between predictions and actual values.
    ///   Lower is better, but squaring emphasizes large errors.
    /// 
    /// - RMSE (Root Mean Squared Error): Square root of MSE, which gives errors in the same units
    ///   as your original data. For example, if forecasting sales in dollars, RMSE is also in dollars.
    /// 
    /// - MAE (Mean Absolute Error): Average of absolute differences between predictions and actual values.
    ///   Easier to interpret than MSE and treats all error sizes equally.
    /// 
    /// - MAPE (Mean Absolute Percentage Error): Average of percentage differences between predictions
    ///   and actual values. Useful for understanding relative size of errors. For example, MAPE = 5%
    ///   means predictions are off by 5% on average.
    /// 
    /// Lower values for all these metrics indicate better performance.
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
    /// Serializes the model's state to a binary stream.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// For Beginners:
    /// This protected method saves the model's internal state to a file or stream.
    /// 
    /// Serialization allows you to:
    /// 1. Save a trained model to disk
    /// 2. Load it later without having to retrain
    /// 3. Share the model with others
    /// 
    /// The method saves all essential components of the model:
    /// - Regression coefficients
    /// - AR coefficients
    /// - MA coefficients
    /// - Differencing information
    /// - Intercept value
    /// - Model options
    /// 
    /// This allows the model to be fully reconstructed later.
    /// </remarks>


    /// <summary>
    /// Deserializes the model's state from a binary stream.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// For Beginners:
    /// This protected method loads a previously saved model from a file or stream.
    /// 
    /// Deserialization allows you to:
    /// 1. Load a previously trained model
    /// 2. Use it immediately without retraining
    /// 3. Apply the exact same model to new data
    /// 
    /// The method loads all essential components that were saved during serialization:
    /// - Regression coefficients
    /// - AR coefficients
    /// - MA coefficients
    /// - Differencing information
    /// - Intercept value
    /// - Model options
    /// 
    /// After deserialization, the model is ready to make predictions as if it had just been trained.
    /// </remarks>


    /// <summary>
    /// Resets the model to its untrained state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears all trained parameters, effectively resetting the model to its initial state.
    /// </para>
    /// <para><b>For Beginners:</b> This method erases all the learned patterns from your model.
    /// 
    /// After calling this method:
    /// - All regression coefficients are reset to zero
    /// - All AR coefficients are reset to zero
    /// - All MA coefficients are reset to zero
    /// - The differencing information is cleared
    /// - The intercept is reset to zero
    /// 
    /// The model behaves as if it was never trained, and you would need to train it again before
    /// making predictions. This is useful when you want to:
    /// - Experiment with different training data on the same model
    /// - Retrain a model from scratch with new parameters
    /// - Reset a model that might have been trained incorrectly
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        // Reset regression coefficients
        _regressionCoefficients = new Vector<T>(_arimaOptions.ExternalRegressors);

        // Reset AR coefficients
        _arCoefficients = new Vector<T>(_arimaOptions.AROrder);

        // Reset MA coefficients
        _maCoefficients = new Vector<T>(_arimaOptions.MAOrder);

        // Reset the stored training state
        _forecastReady = false;
        _fittedDifferenceOrder = 0;
        _exogenousTail = Vector<T>.Empty();
        _trainingSeries = Vector<T>.Empty();
        _trainingResiduals = Vector<T>.Empty();
        _trainingRegressors = new Matrix<T>(0, 0);

        // Reset intercept
        _intercept = NumOps.Zero;
    }

    /// <summary>
    /// Creates a new instance of the model with the same options.
    /// </summary>
    /// <returns>A new instance of the model with the same configuration options.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new, uninitialized instance of the model with the same options.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a fresh copy of the model with the same settings.
    /// 
    /// Think of this like creating a new blank notebook with the same paper quality, size, and number of pages
    /// as another notebook, but without copying any of the written content.
    /// 
    /// This is used internally by the framework to create new model instances when needed,
    /// such as when cloning a model or creating ensemble models.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a clone of the options
        var optionsClone = new DynamicRegressionWithARIMAErrorsOptions<T>
        {
            AROrder = _arimaOptions.AROrder,
            MAOrder = _arimaOptions.MAOrder,
            DifferenceOrder = _arimaOptions.DifferenceOrder,
            ExternalRegressors = _arimaOptions.ExternalRegressors,
            Regularization = _arimaOptions.Regularization,
            DecompositionType = _arimaOptions.DecompositionType
        };

        return new DynamicRegressionWithARIMAErrors<T>(optionsClone);
    }

    /// <summary>
    /// Forecasts the periods after <paramref name="history"/> from the regressors observed with it and the regressors of
    /// the periods to forecast, with the fitted coefficients.
    /// </summary>
    /// <param name="history">The observed series the forecast continues.</param>
    /// <param name="historyExogenous">The regressors of <paramref name="history"/>, one row per observation.</param>
    /// <param name="futureExogenous">The regressors of the periods to forecast, one row per period.</param>
    /// <returns>One forecast per row of <paramref name="futureExogenous"/>, on the scale of <paramref name="history"/>.</returns>
    /// <remarks>
    /// <para>
    /// The history and its regressors are differenced together <c>DifferenceOrder</c> times, the regression errors of
    /// the differenced history seed the ARMA error forecast, and the forecast is integrated back to the level of the
    /// history, as R's <c>forecast(Arima(y, xreg = x, ...), xreg = newx)</c> forecasts a model refitted to new data.
    /// </para>
    /// <para><b>For Beginners:</b> Give the model a stretch of the series together with the external factors that
    /// went with it, and the external factors of the periods you want predicted; it continues the series from the end
    /// of that stretch.</para>
    /// <para><b>Migrating from <c>Forecast(history, horizon, exogenousVariables)</c>:</b> that overload was removed (an
    /// intentional break; there is no forwarding overload). The horizon is now the number of rows of
    /// <paramref name="futureExogenous"/>, and the regressors observed with the history are passed separately, one row
    /// per value of <paramref name="history"/> and in the same order, because differencing pairs each observation with
    /// its own regressors:</para>
    /// <code>
    /// // Before: model.Forecast(history, horizon: 12, exogenousVariables: futureX);
    /// // After:  historyX has history.Length rows; futureX has one row for each of the 12 periods to forecast.
    /// Vector&lt;double&gt; forecast = model.Forecast(history, historyX, futureX);
    /// </code>
    /// </remarks>
    public Vector<T> Forecast(Vector<T> history, Matrix<T> historyExogenous, Matrix<T> futureExogenous)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (historyExogenous is null) throw new ArgumentNullException(nameof(historyExogenous));
        if (futureExogenous is null) throw new ArgumentNullException(nameof(futureExogenous));

        EnsureForecastReady();
        int order = _fittedDifferenceOrder;
        int columns = _regressionCoefficients.Length;
        if (historyExogenous.Rows != history.Length || historyExogenous.Columns != columns)
        {
            throw new ArgumentException(
                $"The history regressors must have {history.Length} rows and {columns} columns.", nameof(historyExogenous));
        }

        if (history.Length <= order)
        {
            throw new ArgumentException(
                $"A history of {history.Length} values cannot be differenced {order} times.", nameof(history));
        }

        Vector<T> errors = ExtractResiduals(
            TimeSeriesEngineOps<T>.DifferenceRows(historyExogenous, order), DifferenceTimeSeries(history, order));
        Matrix<T> tail = historyExogenous.GetSubMatrix(history.Length - order, 0, order, columns);
        return ForecastFrom(history, tail, errors, futureExogenous);
    }

    /// <summary>
    /// Gets metadata about the trained model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides comprehensive information about the model, including its type, parameters, and configuration.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns a complete description of your trained model.
    /// 
    /// The metadata includes:
    /// - The type of model (Dynamic Regression with ARIMA Errors)
    /// - The coefficients for external factors (regression component)
    /// - The coefficients for time-dependent patterns (AR and MA components)
    /// - The configuration options you specified when creating the model
    /// - A serialized version of the entire model that can be saved
    /// 
    /// This is useful for:
    /// - Understanding what patterns the model has learned
    /// - Documenting how the model was configured
    /// - Saving the model's state for later analysis
    /// - Comparing different models to choose the best one
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var options = (DynamicRegressionWithARIMAErrorsOptions<T>)Options;
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "RegressionCoefficients", _regressionCoefficients },
                { "ARCoefficients", _arCoefficients },
                { "MACoefficients", _maCoefficients },
                { "Intercept", Convert.ToDouble(_intercept) },
        
                // Include model configuration as well
                { "AROrder", options.AROrder },
                { "MAOrder", options.MAOrder },
                { "DifferenceOrder", options.DifferenceOrder },
                { "ExternalRegressors", options.ExternalRegressors },
                { "DecompositionType", options.DecompositionType },
                { "Regularization", options.Regularization?.GetType().Name ?? "None" }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Implements the core training algorithm for the Dynamic Regression with ARIMA Errors model.
    /// </summary>
    /// <param name="x">Feature matrix of external regressors.</param>
    /// <param name="y">Target vector of time series values.</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process, handling differencing,
    /// regression modeling, and ARIMA parameter estimation.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method provides a high-level interface, this method does the actual work:
    /// 1. Performs differencing to remove trends (if specified)
    /// 2. Fits the regression model to capture external factor effects
    /// 3. Calculates residuals (what the regression couldn't explain)
    /// 4. Fits the ARIMA model to these residuals
    /// 5. Finalizes all model parameters
    /// 
    /// Think of it as the detailed step-by-step recipe that the chef follows when you order a meal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        int order = _arimaOptions.DifferenceOrder;
        if (order < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(x), order, "The difference order cannot be negative.");
        }

        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"The regressors have {x.Rows} rows for {y.Length} observations.", nameof(x));
        }

        // Widened: an order near int.MaxValue would wrap the int sum negative and pass the check.
        if (y.Length <= (long)order + Math.Max(_arimaOptions.AROrder, _arimaOptions.MAOrder))
        {
            throw new ArgumentException(
                $"{y.Length} observations are too few for an ARIMA({_arimaOptions.AROrder}, {order}, {_arimaOptions.MAOrder}) error model.",
                nameof(y));
        }

        // A fit that throws or is cancelled from here on leaves no forecastable state behind.
        _forecastReady = false;
        _fittedDifferenceOrder = order;

        // Store training series for in-sample predictions
        _trainingSeries = y.Clone();
        _trainingRegressors = x.Clone();

        // Step 1: difference the series and the regressors together, so the regression relates the differenced
        // series to the differenced regressors (Hyndman and Athanasopoulos, FPP section 10.1; R's Arima with xreg).
        Vector<T> diffY = DifferenceTimeSeries(y, order);
        Matrix<T> diffX = TimeSeriesEngineOps<T>.DifferenceRows(x, order);
        _exogenousTail = order == 0
            ? Vector<T>.Empty()
            : Tensor<T>.FromMatrix(x.GetSubMatrix(x.Rows - order, 0, order, x.Columns)).ToVector();

        // Steps 2-4: the regression and the ARMA errors together by exact maximum likelihood (statsmodels'
        // SARIMAX(y, exog, order=(p, d, q)), R's Arima with xreg): the slopes (and with d = 0 the mean) are profiled
        // out by generalised least squares inside the likelihood. Least squares for the slopes and a separate fit of
        // its residuals, as this did before, ignores the errors' correlation; on US consumption against GDP growth
        // its forecast was 0.02 standard deviations off the likelihood's. A configured regularizer shrinks the
        // slopes, which is not this estimator, so that keeps the two-step fit.
        bool regularized = _regularization.GetType() != typeof(NoRegularization<T, Matrix<T>, Vector<T>>);
        if (regularized || !FitByMaximumLikelihood(diffX, diffY))
        {
            FitRegressionModel(diffX, diffY);
            FitARIMAModel(ExtractResiduals(diffX, diffY));
            UpdateModelParameters();
        }

        // A configured regularizer has just shrunk the slopes, so the mean and the errors computed from the OLS slopes no
        // longer belong to the fitted coefficients. Recompute both from the final slopes: with d = 0 the mean is the
        // least-squares one for those slopes, and the forecast seeds its ARMA recursion with the errors of the model it
        // reports (the same errors Forecast(history, ...) computes from the training data).
        if (order == 0 && regularized)
        {
            Vector<T> unexplained = Engine.Subtract(diffY, diffX * _regressionCoefficients);
            _intercept = NumOps.Divide(Engine.Sum(unexplained), NumOps.FromDouble(unexplained.Length));
        }

        _trainingResiduals = ExtractResiduals(diffX, diffY);

        // Populate ModelParameters for GetParameters()
        // [intercept, regression..., AR..., MA...]
        ModelParameters = Vector<T>.Concatenate(
            new Vector<T>(new[] { _intercept }), _regressionCoefficients, _arCoefficients, _maCoefficients);

        // Last: the slopes, mean, errors and regressor tail above now all belong to this fit.
        _forecastReady = true;
    }

    /// <summary>
    /// Recomputes the regression residuals for the restored slopes: the forecast starts from them, so residuals of the
    /// previous slopes would mix two models.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_forecastReady && _trainingRegressors.Rows == _trainingSeries.Length
            && _trainingRegressors.Columns == _regressionCoefficients.Length)
        {
            _trainingResiduals = ExtractResiduals(
                TimeSeriesEngineOps<T>.DifferenceRows(_trainingRegressors, _fittedDifferenceOrder),
                DifferenceTimeSeries(_trainingSeries, _fittedDifferenceOrder));
        }
    }

    /// <inheritdoc/>
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        _trainingRegressors = new Matrix<T>(0, 0);
    }

    /// <summary>
    /// Predicts a single value based on a single input vector of external regressors.
    /// </summary>
    /// <param name="input">One row of external regressors for the time to predict, one value per regression coefficient (the columns of the training regressors).</param>
    /// <returns>The predicted value for that time point.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a convenient way to get a prediction for a single time point without
    /// having to create a matrix with a single row.
    /// </para>
    /// <para><b>For Beginners:</b> This is a shortcut for getting just one prediction.
    /// 
    /// Instead of providing a table of inputs for multiple time periods, you can provide
    /// just one set of external factors and get back a single prediction.
    /// 
    /// For example, if you want to predict tomorrow's sales based on tomorrow's promotions, 
    /// weather forecast, and other factors, this method lets you do that directly.
    /// 
    /// Under the hood, it:
    /// 1. Takes your single set of inputs
    /// 2. Creates a small table with just one row
    /// 3. Gets a prediction using the main prediction engine
    /// 4. Returns that single prediction to you
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length != _regressionCoefficients.Length)
        {
            throw new ArgumentException(
                $"Input length ({input.Length}) must equal the number of regressors ({_regressionCoefficients.Length}): PredictSingle takes one row of external regressors.",
                nameof(input));
        }

        // Compute regression component: y_reg = intercept + sum(coeff[i] * x[i])
        T prediction = _intercept;
        int regLen = Math.Min(input.Length, _regressionCoefficients.Length);
        prediction = NumOps.Add(prediction, Engine.DotProduct(_regressionCoefficients, input));

        return GuardPrediction(prediction);
    }
}
