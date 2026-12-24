using AiDotNet.Attributes;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements an ARIMAX (AutoRegressive Integrated Moving Average with eXogenous variables) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// ARIMAX extends the ARIMA model by including external (exogenous) variables that might influence the time series.
/// The model combines:
/// - AR (AutoRegressive): Uses the dependent relationship between an observation and lagged observations
/// - I (Integrated): Uses differencing to make the time series stationary
/// - MA (Moving Average): Uses the dependency between an observation and residual errors
/// - X (eXogenous): Incorporates external variables that may influence the time series
/// </para>
/// 
/// <para>
/// For Beginners:
/// ARIMAX is an advanced technique for forecasting time series data (data collected over time like
/// daily temperatures, stock prices, or monthly sales) that takes into account both the history of
/// the series itself AND external factors that might influence it.
/// 
/// Think of it like this:
/// - Basic forecasting might just look at past sales to predict future sales
/// - ARIMAX also considers things like holidays, promotions, or economic indicators that might affect sales
/// 
/// The model has four components:
/// 1. AutoRegressive (AR): Uses past values of the series itself (like yesterday's temperature to predict today's)
/// 2. Integrated (I): Transforms the data by looking at differences between values to remove trends
/// 3. Moving Average (MA): Looks at past prediction errors to improve future predictions
/// 4. eXogenous (X): Includes external factors that might affect the series (like whether it's a holiday)
/// 
/// The "X" is what makes ARIMAX different from ARIMA - it can include information from outside the time series itself.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var futureExogenousData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an ARIMAX model with exogenous variables (e.g., weather affecting sales)
/// var options = new ARIMAXModelOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ARIMAXModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels); // matrix includes exogenous columns
/// Vector&lt;double&gt; forecast = result.Predict(futureExogenousData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193", Year = 1970, Authors = "George E. P. Box, Gwilym M. Jenkins")]
public partial class ARIMAXModel<T> : TimeSeriesModelBase<T>, IExogenousForecastModel<T>
{
    /// <summary>
    /// Forecasts from future exogenous regressors (the unified facade-forecast entry point).
    /// ARIMAX forecasts via <see cref="Predict(Matrix{T})"/>, whose input matrix is the
    /// per-future-step exogenous values, so this simply delegates.
    /// </summary>
    public Vector<T> ForecastWithExogenous(Matrix<T> futureExogenous) => Predict(futureExogenous);

    /// <summary>
    /// Options specific to the ARIMAX model including AR order, MA order, differencing order, and exogenous variables count.
    /// </summary>
    private ARIMAXModelOptions<T> _arimaxOptions;

    /// <summary>
    /// Coefficients for the autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past value influences the prediction.
    /// For example, if the AR order is 2, there will be two coefficients that define how strongly
    /// yesterday's value and the day before's value affect today's prediction.
    /// Larger coefficients mean stronger influence from that time period.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    /// <summary>
    /// Coefficients for the moving average (MA) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past prediction error influences the forecast.
    /// For example, if we consistently underpredicted in the past, these coefficients help the
    /// model learn to adjust future predictions upward. They help the model correct systematic
    /// errors in its forecasts.
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// Coefficients for the exogenous variables in the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each external factor affects the prediction.
    /// For example, if one of your exogenous variables is "is_holiday" (1 if it's a holiday, 0 otherwise),
    /// its coefficient might be negative for a workplace attendance model (fewer people come to work on holidays)
    /// or positive for a retail sales model (more people shop on holidays).
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _exogenousCoefficients;

    /// <summary>
    /// The training series, which the forecast continues (and integrates back to when differencing was used).
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// Differencing is a technique that transforms the data by calculating the change from one period to the next,
    /// rather than using the absolute values. This helps remove trends from the data.
    /// 
    /// For example, instead of using temperatures [68, 70, 73, 71], differencing would transform this to [2, 3, -2].
    /// 
    /// To convert predictions back to the original scale, we need to "undo" this differencing,
    /// and these stored values help with that process.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _differenced;

    /// <summary>The regression errors over training, on the differenced scale: the ARMA forecast starts from them.</summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingErrors = Vector<T>.Empty();

    /// <summary>The last DifferenceOrder rows of the training regressors, row by row, to difference the future ones.</summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _exogenousTail = Vector<T>.Empty();

    /// <summary>
    /// The training regressors, one row per observation: replaced coefficients leave different regression errors. Empty
    /// in a model loaded from a checkpoint that did not keep them, whose errors stay as they were fitted.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _trainingRegressors = new Matrix<T>(0, 0);

    /// <summary>
    /// The differencing order the stored coefficients, errors and regressor tail were fitted with, or -1 when no fit
    /// recorded one. Forecasts use this order, not the options object (which the caller can still change), until the
    /// next successful fit. A checkpoint saved before the order was kept leaves it at -1, and the options' order,
    /// which that checkpoint restored and its state was fitted with, is used instead.
    /// </summary>
    private int _fittedDifferenceOrder = -1;

    /// <summary>
    /// The constant term (intercept) in the ARIMAX equation.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// The intercept is like the "baseline" value in the prediction, before considering the effects of
    /// past values, errors, and external factors. It's similar to the y-intercept in a linear equation.
    /// 
    /// If all other factors were zero, the prediction would equal this intercept value.
    /// </remarks>
    // The generated manifest defines flat offsets by stable field identity and source readiness.
    [AiDotNet.Attributes.FittedParameter]
    private T _intercept;

    /// <summary>
    /// The slope of the linear time trend on the differenced scale: one value when <c>Trend</c> is
    /// <see cref="AutoRegressiveTrend.ConstantAndLinear"/>, empty (no slope) otherwise.
    /// </summary>
    /// <remarks>
    /// The slope is one value of the parameter vector when the model has one and adds nothing to it otherwise. The
    /// serialized state format (<see cref="CurrentStateFormat"/>) records whether a checkpoint can hold it.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _trendSlope = Vector<T>.Empty();

    /// <summary>Marks the start of ARIMAX's state-format block ("ARXF").</summary>
    internal const int StateFormatMarker = 0x41525846;

    /// <summary>
    /// The state format this version writes. Format 1 (no marker) predates <c>Trend</c> and the linear trend slope;
    /// format 2 adds the slope buffer.
    /// </summary>
    internal const int CurrentStateFormat = 2;

    /// <summary>
    /// Creates a new ARIMAX model with the specified options.
    /// </summary>
    /// <param name="options">Options for the ARIMAX model, including AR order, MA order, differencing order, and exogenous variables. 
    /// If null, default options are used.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor creates a new ARIMAX model. You can customize the model by providing options:
    /// - AROrder: How many past values to consider (like using yesterday and the day before to predict today)
    /// - MAOrder: How many past prediction errors to consider
    /// - DifferenceOrder: How many times to difference the data to remove trends
    /// - ExogenousVariables: How many external factors to include in the model
    /// 
    /// If you don't provide options, default values will be used, but it's usually best
    /// to choose values that make sense for your specific data.
    /// </remarks>
    public ARIMAXModel(ARIMAXModelOptions<T>? options = null) : base(options ?? new ARIMAXModelOptions<T>())
    {
        _arimaxOptions = options ?? new();
        _arCoefficients = new Vector<T>(_arimaxOptions.AROrder);
        _maCoefficients = new Vector<T>(_arimaxOptions.MAOrder);
        _exogenousCoefficients = new Vector<T>(_arimaxOptions.ExogenousVariables);
        _differenced = new Vector<T>(0);
        _intercept = NumOps.Zero;
    }

    /// <summary>
    /// Makes predictions using the trained ARIMAX model.
    /// </summary>
    /// <param name="xNew">Matrix of exogenous variables for the periods to be predicted.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method uses the trained model to forecast future values of your time series.
    /// The prediction process:
    /// 1. Starts with the intercept (baseline value)
    /// 2. Adds the effects of external factors (like holidays, promotions, etc.)
    /// 3. Adds the effects of past observations (AR component)
    /// 4. Adds the effects of past prediction errors (MA component)
    /// 5. If differencing was used in training, "undoes" the differencing to get predictions in the original scale
    /// 
    /// The xNew parameter must contain the external factors for the future periods you want to predict.
    /// If you don't know these future external factors, you would need to predict them separately or
    /// make reasonable assumptions.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> xNew)
    {
        if (xNew is null)
        {
            throw new ArgumentNullException(nameof(xNew));
        }

        int k = _exogenousCoefficients.Length;
        if (_differenced.Length == 0)
        {
            // Untrained: the regression mean alone.
            int columns = Math.Min(xNew.Columns, k);
            Vector<T> mean = Engine.Fill(xNew.Rows, _intercept);
            if (columns > 0 && xNew.Rows > 0)
            {
                mean = Engine.Add(mean, Engine.MatrixVectorMultiply(
                    xNew.GetSubMatrix(0, 0, xNew.Rows, columns), _exogenousCoefficients.GetSubVector(0, columns)));
            }

            return mean;
        }

        if (xNew.Columns != k)
        {
            throw new ArgumentException(
                $"The future regressors have {xNew.Columns} columns; the model was fitted on {k}.", nameof(xNew));
        }

        int horizon = xNew.Rows;
        if (horizon == 0)
        {
            return new Vector<T>(0);
        }

        // The rows are the periods right after the training series. On the differenced scale the forecast is the
        // regression on the (differenced) future regressors plus the forecast of the ARMA errors from the
        // Kalman-filtered state at the end of training; integrating restores the original scale. The order is the one
        // the stored state was fitted with: the tail holds exactly that many rows.
        int d = _fittedDifferenceOrder >= 0 ? _fittedDifferenceOrder : Math.Max(0, _arimaxOptions.DifferenceOrder);
        double[] polynomial = ArimaEstimation.DifferencingPolynomial(d, 0, 0);
        double[] beta = ArimaEstimation.ToDoubles(_exogenousCoefficients);
        double[] tail = ArimaEstimation.ToDoubles(_exogenousTail);
        int tailRows = k == 0 ? 0 : tail.Length / k;
        var differencedFuture = new double[horizon];
        for (int j = 0; j < k; j++)
        {
            var column = new double[tailRows + horizon];
            for (int i = 0; i < tailRows; i++) column[i] = tail[i * k + j];
            Array.Copy(ArimaEstimation.ToDoubles(xNew.GetColumn(j)), 0, column, tailRows, horizon);
            double[] differenced = ArimaEstimation.ApplyDifferencing(column, polynomial);
            for (int i = 0; i < horizon; i++) differencedFuture[i] += beta[j] * differenced[differenced.Length - horizon + i];
        }

        ArmaFit errors = CurrentErrors();
        double[] history = ArimaEstimation.ToDoubles(_trainingErrors);
        double[] errorForecast = ArimaMaximumLikelihood.Forecast(errors, history, horizon)
            ?? ArimaEstimation.ForecastArma(errors, history, ArimaEstimation.InnovationsOf(errors, history), horizon);
        var forecast = new double[horizon];
        double intercept = NumOps.ToDouble(_intercept);
        double slope = _trendSlope.Length > 0 ? ArimaEstimation.ToDoubles(_trendSlope)[0] : 0.0;
        int fittedLength = _trainingErrors.Length;
        for (int i = 0; i < horizon; i++)
        {
            forecast[i] = intercept + slope * (fittedLength + 1 + i) + differencedFuture[i] + errorForecast[i];
        }

        return ArimaEstimation.ToVector<T>(d == 0 ? forecast : ArimaEstimation.Integrate(forecast, ArimaEstimation.ToDoubles(_differenced), polynomial));
    }

    // The fitted error model in the form the shared ARMA recursion takes it.
    private ArmaFit CurrentErrors() => new ArmaFit
    {
        ArLags = Enumerable.Range(1, _arCoefficients.Length).ToArray(),
        Ar = ArimaEstimation.ToDoubles(_arCoefficients),
        MaLags = Enumerable.Range(1, _maCoefficients.Length).ToArray(),
        Ma = ArimaEstimation.ToDoubles(_maCoefficients),
    };
    /// <summary>Writes the state-format marker after the base payload.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(CurrentStateFormat);
    }

    /// <summary>
    /// Reads the state format. A checkpoint without the marker is format 1, written before <c>Trend</c> was read: it
    /// has no trend slope (its deterministic part is the intercept alone, a drift when it was differenced), so it
    /// loads with no slope and forecasts exactly as it did. A format newer than this version is refused with a
    /// versioned error rather than read into the wrong fields.
    /// </summary>
    /// <exception cref="InvalidDataException">The checkpoint was written in a newer, unknown state format.</exception>
    protected override void DeserializeCore(BinaryReader reader)
    {
        int format = 1;
        if (reader.BaseStream.Length - reader.BaseStream.Position >= 2 * sizeof(int))
        {
            long start = reader.BaseStream.Position;
            if (reader.ReadInt32() == StateFormatMarker)
            {
                format = reader.ReadInt32();
            }
            else
            {
                reader.BaseStream.Position = start;
            }
        }

        if (format < 1 || format > CurrentStateFormat)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} checkpoint is in ARIMAX state format {format}; this version reads formats 1 to " +
                $"{CurrentStateFormat}. Load it with the version that saved it, or retrain the model and save it again.");
        }

        if (format == 1)
        {
            // Format 1 had no trend slope.
            _trendSlope = Vector<T>.Empty();
        }
    }

    private void FitARIMAXModel(Matrix<T> x, Vector<T> y)
    {
        if (x == null)
            throw new ArgumentNullException(nameof(x), "Exogenous variables matrix cannot be null");
        if (y == null)
            throw new ArgumentNullException(nameof(y), "Time series vector cannot be null");
        if (x.Rows != y.Length)
            throw new ArgumentException($"Number of rows in exogenous variables matrix ({x.Rows}) must match the length of the time series vector ({y.Length})");
        if (x.Columns != _arimaxOptions.ExogenousVariables)
            throw new ArgumentException($"Number of columns in exogenous variables matrix ({x.Columns}) must match the number of exogenous variables ({_arimaxOptions.ExogenousVariables})");

        int d = Math.Max(0, _arimaxOptions.DifferenceOrder);
        int p = Math.Max(0, _arimaxOptions.AROrder);
        int q = Math.Max(0, _arimaxOptions.MAOrder);
        int k = x.Columns;
        if (y.Length <= (long)d + Math.Max(p, q) + k + 1)
        {
            throw new ArgumentException(
                $"{y.Length} observations are too few for an ARIMAX({p}, {d}, {q}) model with {k} exogenous variables.", nameof(y));
        }

        // The series and every regressor are differenced alike, so the regression relates the differenced series to
        // the differenced regressors (statsmodels' SARIMAX with exog, R's Arima with xreg). On that scale the
        // deterministic terms, the slopes and the ARMA errors are fitted together by exact maximum likelihood, the
        // slopes profiled out by generalised least squares.
        //
        // The deterministic terms follow Trend on the differenced scale. Auto fits a constant only when d = 0, as
        // statsmodels' ARIMA (trend 'c' for d = 0, 'n' otherwise) and R's Arima (include.mean) do; a constant after
        // differencing is a drift, which neither adds unasked and which ARIMAX always added before (issue #2969).
        // Constant asks for it explicitly (statsmodels trend='t' with d = 1), None fits no constant even with d = 0,
        // and ConstantAndLinear adds a linear time trend 1, 2, ... to the constant.
        double[] polynomial = ArimaEstimation.DifferencingPolynomial(d, 0, 0);
        double[] w = ArimaEstimation.ApplyDifferencing(ArimaEstimation.ToDoubles(y), polynomial);
        var trend = _arimaxOptions.Trend;
        bool constant = trend == AutoRegressiveTrend.Constant || trend == AutoRegressiveTrend.ConstantAndLinear
            || (trend == AutoRegressiveTrend.Auto && d == 0);
        bool linear = trend == AutoRegressiveTrend.ConstantAndLinear;
        var columnList = new List<double[]>();
        if (constant)
        {
            columnList.Add(Enumerable.Repeat(1.0, w.Length).ToArray());
        }

        if (linear)
        {
            columnList.Add(Enumerable.Range(1, w.Length).Select(t => (double)t).ToArray());
        }

        int deterministic = columnList.Count;
        for (int j = 0; j < k; j++) columnList.Add(ArimaEstimation.ApplyDifferencing(ArimaEstimation.ToDoubles(x.GetColumn(j)), polynomial));
        var columns = columnList.ToArray();

        var fit = ArimaMaximumLikelihood.FitRegression(w, columns, p, q, ArmaFitMaxIterations, ArmaFitTolerance, TrainingCancellationToken);
        double[] beta, ar, ma;
        if (fit is null)
        {
            // Too few values or a perfect fit: least squares, and the Hannan-Rissanen fit of what it leaves.
            beta = ArimaEstimation.LeastSquares(columns, w);
            var unexplained = new double[w.Length];
            for (int t = 0; t < w.Length; t++)
            {
                unexplained[t] = w[t];
                for (int j = 0; j < columns.Length; j++) unexplained[t] -= beta[j] * columns[j][t];
            }

            var first = ArimaEstimation.FitArma(unexplained, Enumerable.Range(1, p).ToArray(), Enumerable.Range(1, q).ToArray(), constant: false);
            ar = new double[p];
            ma = new double[q];
            Array.Copy(first.Ar, ar, Math.Min(p, first.Ar.Length));
            Array.Copy(first.Ma, ma, Math.Min(q, first.Ma.Length));
        }
        else
        {
            beta = fit.Beta;
            ar = fit.Ar;
            ma = fit.Ma;
        }

        _intercept = NumOps.FromDouble(constant ? beta[0] : 0.0);
        _trendSlope = linear ? ArimaEstimation.ToVector<T>(new[] { beta[deterministic - 1] }) : Vector<T>.Empty();
        _exogenousCoefficients = ArimaEstimation.ToVector<T>(beta.Skip(deterministic).ToArray());
        _arCoefficients = ArimaEstimation.ToVector<T>(ar);
        _maCoefficients = ArimaEstimation.ToVector<T>(ma);

        _differenced = y.Clone();
        _trainingRegressors = x.Clone();
        var tail = new double[d * k];
        for (int j = 0; j < k; j++)
        {
            double[] column = ArimaEstimation.ToDoubles(x.GetColumn(j));
            for (int i = 0; i < d; i++) tail[i * k + j] = column[column.Length - d + i];
        }
        _exogenousTail = ArimaEstimation.ToVector<T>(tail);
        _fittedDifferenceOrder = d;
        _trainingErrors = RegressionErrors(d);
    }

    /// <summary>
    /// What the current intercept, slope and regression coefficients leave of the differenced training series.
    /// </summary>
    private Vector<T> RegressionErrors(int d)
    {
        double[] polynomial = ArimaEstimation.DifferencingPolynomial(d, 0, 0);
        double[] errors = ArimaEstimation.ApplyDifferencing(ArimaEstimation.ToDoubles(_differenced), polynomial);
        double intercept = NumOps.ToDouble(_intercept);
        double slope = _trendSlope.Length > 0 ? ArimaEstimation.ToDoubles(_trendSlope)[0] : 0.0;
        for (int t = 0; t < errors.Length; t++) errors[t] = errors[t] - intercept - slope * (t + 1);

        double[] beta = ArimaEstimation.ToDoubles(_exogenousCoefficients);
        for (int j = 0; j < beta.Length; j++)
        {
            double[] column = ArimaEstimation.ApplyDifferencing(ArimaEstimation.ToDoubles(_trainingRegressors.GetColumn(j)), polynomial);
            for (int t = 0; t < errors.Length; t++) errors[t] -= beta[j] * column[t];
        }

        return ArimaEstimation.ToVector<T>(errors);
    }

    /// <summary>
    /// Recomputes the regression errors for the restored coefficients: the forecast starts from them, so errors of the
    /// previous coefficients would mix two models.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_differenced.Length > 0 && _trainingRegressors.Rows == _differenced.Length
            && _trainingRegressors.Columns == _exogenousCoefficients.Length)
        {
            _trainingErrors = RegressionErrors(
                _fittedDifferenceOrder >= 0 ? _fittedDifferenceOrder : Math.Max(0, _arimaxOptions.DifferenceOrder));
        }
    }

    /// <inheritdoc/>
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        _trainingRegressors = new Matrix<T>(0, 0);
    }
    /// <summary>
    /// Updates model parameters after fitting.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This private method can be used to apply constraints or transformations to the model parameters
    /// after they've been estimated. This might include:
    /// 
    /// - Enforcing stability conditions (ensuring predictions won't explode)
    /// - Applying regularization (preventing the model from becoming too complex)
    /// - Making final adjustments based on domain knowledge
    /// 
    /// In this implementation, it's a placeholder for potential future enhancements.
    /// </remarks>
    private void UpdateModelParameters()
    {
        // The generated registry owns the layout; keep the auxiliary packed view in that same order.
        ModelParameters = GetParameters();
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Matrix of exogenous variables for testing.</param>
    /// <param name="yTest">Actual values for testing.</param>
    /// <returns>A dictionary of evaluation metrics.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.
    /// 
    /// It calculates several common error metrics:
    /// - MSE (Mean Squared Error): Average of squared differences between predictions and actual values.
    ///   Lower is better, but squares the errors, so large errors have a bigger impact.
    /// 
    /// - RMSE (Root Mean Squared Error): Square root of MSE, which gives errors in the same units as the original data.
    ///   For example, if your data is in dollars, RMSE is also in dollars.
    /// 
    /// - MAE (Mean Absolute Error): Average of absolute differences between predictions and actual values.
    ///   Easier to interpret than MSE and treats all sizes of errors equally.
    /// 
    /// - MAPE (Mean Absolute Percentage Error): Average of percentage differences between predictions and actual values.
    ///   Useful for understanding the relative size of errors compared to the actual values.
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
    /// This private method saves the model's internal state to a file or stream.
    /// 
    /// Serialization allows you to:
    /// 1. Save a trained model to disk
    /// 2. Load it later without having to retrain
    /// 3. Share the model with others
    /// 
    /// The method saves all essential components: AR coefficients, MA coefficients,
    /// exogenous coefficients, differencing information, intercept value, and
    /// model options. This allows the model to be fully reconstructed later.
    /// </remarks>


    /// <summary>
    /// Deserializes the model's state from a binary stream.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method loads a previously saved model from a file or stream.
    /// 
    /// Deserialization allows you to:
    /// 1. Load a previously trained model
    /// 2. Use it immediately without retraining
    /// 3. Apply the exact same model to new data
    /// 
    /// The method loads all components that were saved during serialization:
    /// AR coefficients, MA coefficients, exogenous coefficients, differencing information,
    /// intercept value, and model options. This fully reconstructs the model exactly
    /// as it was when saved.
    /// </remarks>


    /// <summary>
    /// Creates a new instance of the ARIMAX model.
    /// </summary>
    /// <returns>A new ARIMAX model with the same options as this one.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method creates a blank copy of this ARIMAX model.
    /// It's used internally by methods like DeepCopy and Clone to create a new model
    /// with the same configuration but without copying the trained parameters.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        var arimaxOptions = (ARIMAXModelOptions<T>)Options;
        // Create a clone of the options
        var optionsClone = new ARIMAXModelOptions<T>
        {
            AROrder = arimaxOptions.AROrder,
            MAOrder = arimaxOptions.MAOrder,
            DifferenceOrder = arimaxOptions.DifferenceOrder,
            ExogenousVariables = arimaxOptions.ExogenousVariables,
            DecompositionType = arimaxOptions.DecompositionType,
            // Copy base options
            LagOrder = Options.LagOrder,
            IncludeTrend = Options.IncludeTrend,
            SeasonalPeriod = Options.SeasonalPeriod,
            AutocorrelationCorrection = Options.AutocorrelationCorrection,
            ModelType = Options.ModelType
        };

        return new ARIMAXModel<T>(optionsClone);
    }


    /// <summary>
    /// Gets metadata about the ARIMAX model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method provides important information about the ARIMAX model
    /// that can help you understand its characteristics and behavior.
    /// 
    /// The metadata includes:
    /// - The type of model (ARIMAX)
    /// - The actual coefficients and parameters the model has learned
    /// - State information needed for predictions
    /// 
    /// This complete picture of the model is useful for analysis, debugging, and potentially
    /// transferring the model's knowledge to other systems.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var arimaxOptions = (ARIMAXModelOptions<T>)Options;

        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // The model state, as copies: a caller may write to what it is given, and that write must not
                // reach the state the model forecasts with.
                { "ARCoefficients", _arCoefficients.Clone() },
                { "MACoefficients", _maCoefficients.Clone() },
                { "ExogenousCoefficients", _exogenousCoefficients.Clone() },
                { "Differenced", _differenced.Clone() },
                { "Intercept", Convert.ToDouble(_intercept) },
            
                // Include model configuration as well
                { "AROrder", arimaxOptions.AROrder },
                { "MAOrder", arimaxOptions.MAOrder },
                { "DifferenceOrder", _differenced.Length > 0 && _fittedDifferenceOrder >= 0 ? _fittedDifferenceOrder : arimaxOptions.DifferenceOrder },
                { "ExogenousVariables", arimaxOptions.ExogenousVariables },
                { "DecompositionType", arimaxOptions.DecompositionType }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Gets the indices of exogenous features actively used by the model.
    /// </summary>
    /// <returns>A collection of indices representing the active features.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method tells you which external factors have the strongest
    /// influence on the model's predictions.
    /// </para>
    /// </remarks>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        // Features whose coefficient magnitude exceeds 0.01
        var active = TimeSeriesEngineOps<T>.GreaterThan(Engine.Abs(_exogenousCoefficients), NumOps.FromDouble(0.01));
        return Enumerable.Range(0, active.Length).Where(i => active[i]).ToList();
    }

    /// <summary>
    /// Determines if a specific exogenous feature is actively used by the model.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to check.</param>
    /// <returns>True if the feature is actively used; otherwise, false.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method tells you whether a specific external factor
    /// has a meaningful influence on the model's predictions.
    /// </para>
    /// </remarks>
    public override bool IsFeatureUsed(int featureIndex)
    {
        // Check if the feature index is valid
        if (featureIndex < 0 || featureIndex >= _exogenousCoefficients.Length)
        {
            return false;
        }

        // Define a threshold for "active" features
        T threshold = NumOps.FromDouble(0.01);

        // Check if the coefficient's absolute value exceeds the threshold
        return NumOps.GreaterThan(NumOps.Abs(_exogenousCoefficients[featureIndex]), threshold);
    }

    /// <summary>
    /// Makes predictions using the trained ARIMAX model with tensor input.
    /// </summary>
    /// <param name="input">Tensor containing exogenous variables for the periods to be predicted.</param>
    /// <returns>A tensor of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This overload allows the model to work with tensor data formats.
    /// It converts the tensor to a matrix and then uses the standard prediction method.
    /// </para>
    /// </remarks>
    public Tensor<T> Predict(Tensor<T> input)
    {
        if (input.Rank != 2)
        {
            throw new ArgumentException("Input tensor must be 2-dimensional (equivalent to a matrix)");
        }

        var predictions = Predict(input.ToMatrix());
        return Tensor<T>.FromVector(predictions);
    }

    /// <summary>
    /// Trains the ARIMAX model with tensor input data.
    /// </summary>
    /// <param name="input">Tensor containing exogenous variables.</param>
    /// <param name="expectedOutput">Tensor containing time series values to model.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method allows the model to be trained with tensor data formats.
    /// It converts the tensors to matrix and vector formats and then uses the standard training method.
    /// </para>
    /// </remarks>
    public void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input.Rank != 2)
        {
            throw new ArgumentException("Input tensor must be 2-dimensional (equivalent to a matrix)");
        }

        var matrix = input.ToMatrix();

        if (expectedOutput.Rank != 1)
        {
            throw new ArgumentException("Expected output tensor must be 1-dimensional (equivalent to a vector)");
        }

        Train(matrix, expectedOutput.ToVector());
    }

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
    /// - All coefficients are reset to zero
    /// - The intercept is reset to zero
    /// - The differencing information is cleared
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
        // Reset AR coefficients
        _arCoefficients = new Vector<T>(_arimaxOptions.AROrder);

        // Reset MA coefficients
        _maCoefficients = new Vector<T>(_arimaxOptions.MAOrder);

        // Reset exogenous coefficients
        _exogenousCoefficients = new Vector<T>(_arimaxOptions.ExogenousVariables);

        // Reset differencing information
        _differenced = new Vector<T>(0);
        _trainingErrors = Vector<T>.Empty();
        _exogenousTail = Vector<T>.Empty();
        _trainingRegressors = new Matrix<T>(0, 0);
        _fittedDifferenceOrder = -1;

        // Reset the deterministic terms
        _intercept = NumOps.Zero;
        _trendSlope = Vector<T>.Empty();
    }

    /// <summary>
    /// Implements the core training algorithm for the ARIMAX model.
    /// </summary>
    /// <param name="x">Matrix of exogenous variables (external factors that may influence the time series).</param>
    /// <param name="y">Vector of time series values to be modeled and predicted.</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process, handling differencing,
    /// model fitting, and parameter updates.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method provides a high-level interface, this method does the actual work:
    /// 1. Differences the data (if needed) to remove trends
    /// 2. Fits the ARIMAX model components (external factors, AR, and MA)
    /// 3. Updates model parameters as needed
    /// 
    /// Think of it as the detailed step-by-step recipe that the chef follows when you order a meal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Difference the series and the regressors, and fit the regression with ARIMA errors
        FitARIMAXModel(x, y);

        // Step 3: Update model parameters
        UpdateModelParameters();
    }

    /// <summary>
    /// Predicts a single value based on a single vector of exogenous variables.
    /// </summary>
    /// <param name="input">Vector of exogenous variables for a single time point.</param>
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
    /// For example, if you want to predict tomorrow's sales based on tomorrow's weather, 
    /// promotions, and other factors, this method lets you do that directly.
    /// 
    /// Under the hood, it:
    /// 1. Takes your single set of external factors
    /// 2. Creates a small table with just one row
    /// 3. Gets a prediction using the main prediction engine
    /// 4. Returns that single prediction to you
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        // Validate input dimensions
        if (input.Length != _exogenousCoefficients.Length)
        {
            throw new ArgumentException(
                $"Input vector length ({input.Length}) must match the number of exogenous variables ({_exogenousCoefficients.Length}).",
                nameof(input));
        }

        // Create a matrix with a single row
        Matrix<T> singleRowMatrix = Matrix<T>.CreateFromVector(input);

        // Use the existing Predict method
        Vector<T> predictions = Predict(singleRowMatrix);

        // Return the single prediction
        return predictions[0];
    }
}
