using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Transfer Function Model for time series analysis, which combines ARIMA modeling with
/// external input variables to capture dynamic relationships between multiple time series.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Transfer Function Model extends traditional ARIMA models by incorporating the effects of
/// external input variables. It models the relationship between an output time series and one or more
/// input time series, accounting for both immediate and lagged effects.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// A Transfer Function Model helps you understand how one time series affects another over time.
/// 
/// For example, you might want to know:
/// - How advertising spending affects sales (with delays of days or weeks)
/// - How temperature changes affect energy consumption
/// - How interest rate changes impact housing prices
/// 
/// This model captures both:
/// - The internal patterns of your target variable (like sales following their own seasonal patterns)
/// - The external influence of input variables (like how advertising boosts sales)
/// 
/// It's particularly useful when you know there are external factors influencing your target variable
/// and you want to quantify their effects, including any time delays in those effects.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputOutputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var outputVector = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var futureInputs = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Model how advertising spend (input) affects sales (output) with time delays
/// var options = new TransferFunctionOptions&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new TransferFunctionModel&lt;double&gt;(options))
///     .Build(inputOutputMatrix, outputVector);
/// Vector&lt;double&gt; forecast = result.Predict(futureInputs);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193", Year = 1970, Authors = "George E. P. Box, Gwilym M. Jenkins")]
public partial class TransferFunctionModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options specific to the Transfer Function Model.
    /// </summary>
    private readonly TransferFunctionOptions<T, Matrix<T>, Vector<T>> _tfOptions;

    /// <summary>
    /// Autoregressive (AR) parameters that capture the dependency on past values of the output series.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _arParameters;

    /// <summary>
    /// Moving Average (MA) parameters that capture the dependency on past error terms.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _maParameters;

    /// <summary>
    /// Parameters that capture the effect of input variables at different lags.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _inputLags;

    /// <summary>
    /// Parameters that capture the effect of output variables at different lags.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _outputLags;

    /// <summary>
    /// Residuals (errors) from the model fit.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _residuals;

    /// <summary>
    /// Fitted values from the model.
    /// </summary>
    [Scratch]
    private Vector<T> _fitted;

    /// <summary>
    /// The original output time series data.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _y;

    // The input series the model was trained on: the first column of the training matrix.
    private Vector<T> _x;

    /// <summary>
    /// Initializes a new instance of the TransferFunctionModel class with optional configuration options.
    /// </summary>
    /// <param name="options">The configuration options for the Transfer Function Model. If null, default options are used.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// When you create a Transfer Function Model, you can customize it with various options:
    /// 
    /// - AR Order: How many past values of the output series to consider
    /// - MA Order: How many past error terms to consider
    /// - Input Lag Order: How many past values of the input series to consider
    /// - Output Lag Order: How many additional past values of the output to consider
    /// - Optimizer: The algorithm used to find the best parameter values
    /// 
    /// The constructor initializes all the parameters that will be estimated during training.
    /// These parameters start empty and will be filled with values during the training process.
    /// </para>
    /// </remarks>
    public TransferFunctionModel(TransferFunctionOptions<T, Matrix<T>, Vector<T>>? options = null) : base(options ?? new())
    {
        _tfOptions = options ?? new TransferFunctionOptions<T, Matrix<T>, Vector<T>>();
        _y = Vector<T>.Empty();
        // At their fitted sizes from the start: a copy of a trained model has its coefficients written into these.
        _arParameters = new Vector<T>(Math.Max(0, _tfOptions.AROrder));
        _maParameters = new Vector<T>(Math.Max(0, _tfOptions.MAOrder));
        _inputLags = new Vector<T>(Math.Max(0, _tfOptions.InputLagOrder) + 1);
        _outputLags = new Vector<T>(Math.Max(0, _tfOptions.OutputLagOrder));
        _x = Vector<T>.Empty();
        _residuals = Vector<T>.Empty();
        _fitted = Vector<T>.Empty();
    }

    /// <summary>
    /// Generates forecasts using the trained Transfer Function Model.
    /// </summary>
    /// <param name="input">The input features matrix containing external variables.</param>
    /// <returns>A vector of forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method uses the trained model to predict values for new input data.
    /// 
    /// For each time point, it:
    /// 1. Considers the AR terms (past values of the output)
    /// 2. Adds the MA terms (past prediction errors)
    /// 3. Adds the effects of the input variables at various lags
    /// 4. Adds the effects of additional output lags
    /// 
    /// The result is a forecast that accounts for both:
    /// - The internal patterns of the output series
    /// - The influence of the input variables
    /// 
    /// This is useful for scenarios like predicting sales based on advertising spend,
    /// where you want to account for both the natural sales patterns and the boost from ads.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _y.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        // Each row asks about a time (its own time index when training was given one, otherwise its row number)
        // and carries the input at that time in its first column. A time inside training gets the one-step
        // prediction from the observations before it (this returned the training values themselves); a time past
        // the end gets the forecast that many steps ahead.
        int[] positions = TimePositions(input);
        int furthest = positions.Length == 0 ? -1 : positions.Max();
        double[] given = ArimaEstimation.FirstColumn(input);
        double[] inputs = InputsThrough(Math.Max(furthest, _y.Length - 1), positions, given);
        double[] explained = ExplainedBy(inputs);
        double[] values = ArimaEstimation.PredictAt(CurrentNoise(), NoDifferencing, NoiseOf(ArimaEstimation.ToDoubles(_y), explained), positions, exact: true);
        for (int i = 0; i < values.Length; i++) values[i] += explained[positions[i]];
        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// start where the training series started.
    /// </summary>
    /// <param name="history">The output series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <exception cref="InvalidOperationException">
    /// The input series is not a time index, so its future values are not known here; use <see cref="Predict"/>
    /// with one row per future time carrying the input at that time.
    /// </exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history is null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        int horizon = ArimaEstimation.EnsureHorizon(steps);
        int last = history.Length + horizon - 1;
        if (!HasTimeAxis && _inputLags.Length > 0 && last >= _x.Length)
        {
            throw new InvalidOperationException(
                "A transfer function forecast needs the input series at the future times, and a history of the " +
                "output does not carry it. Call Predict with one row per future time holding the input at that time.");
        }

        double[] explained = ExplainedBy(InputsThrough(last, Array.Empty<int>(), Array.Empty<double>()));
        double[] forecast = ArimaEstimation.ForecastSeries(
            CurrentNoise(), NoDifferencing, NoiseOf(ArimaEstimation.ToDoubles(history), explained), horizon, exact: true);
        for (int h = 0; h < forecast.Length; h++) forecast[h] += explained[history.Length + h];
        return ArimaEstimation.ToVector<T>(forecast);
    }

    // The differencing polynomial of a series that is not differenced.
    private static readonly double[] NoDifferencing = { 1.0 };

    // The input at every time from the start of training through `last`: the training inputs, then the inputs the
    // rows to predict carry at their times. A time nobody gave an input for takes the time index itself when the
    // input is one (it is then known exactly), and otherwise the last input known before it.
    private double[] InputsThrough(int last, int[] positions, double[] given)
    {
        double[] training = ArimaEstimation.ToDoubles(_x);
        var inputs = new double[Math.Max(last + 1, 0)];
        var known = new bool[inputs.Length];
        for (int t = 0; t < inputs.Length && t < training.Length; t++)
        {
            inputs[t] = training[t];
            known[t] = true;
        }

        for (int i = 0; i < positions.Length && i < given.Length; i++)
        {
            if (positions[i] >= training.Length && positions[i] < inputs.Length)
            {
                inputs[positions[i]] = given[i];
                known[positions[i]] = true;
            }
        }

        for (int t = 0; t < inputs.Length; t++)
        {
            if (!known[t]) inputs[t] = HasTimeAxis ? TimeAxisValueAt(t) : t > 0 ? inputs[t - 1] : 0.0;
        }

        return inputs;
    }

    // The input passed through the transfer function, one column per input lag: column i at time t is
    // x[t - i] + sum_k delta[k] * column_i[t - k - 1], the input before the first observation taken as the first
    // input and the filter started at rest.
    private static double[][] FilteredInputs(double[] inputs, int inputLags, double[] outputLags)
    {
        var columns = new double[inputLags][];
        for (int i = 0; i < inputLags; i++)
        {
            var column = new double[inputs.Length];
            for (int t = 0; t < inputs.Length; t++)
            {
                double value = inputs.Length == 0 ? 0.0 : inputs[Math.Max(t - i, 0)];
                for (int k = 0; k < outputLags.Length && t - k - 1 >= 0; k++) value += outputLags[k] * column[t - k - 1];
                column[t] = value;
            }

            columns[i] = column;
        }

        return columns;
    }

    // What the baseline and the transfer function explain at every time the inputs cover.
    private double[] ExplainedBy(double[] inputs)
    {
        double[] weights = ArimaEstimation.ToDoubles(_inputLags);
        double[][] filtered = FilteredInputs(inputs, weights.Length, ArimaEstimation.ToDoubles(_outputLags));
        var explained = new double[inputs.Length];
        for (int t = 0; t < explained.Length; t++)
        {
            double value = DeterministicBaselineAt(t);
            for (int i = 0; i < weights.Length; i++) value += weights[i] * filtered[i][t];
            explained[t] = value;
        }

        return explained;
    }

    // A series that starts where training started, less what is explained at each of its times: the noise the
    // ARMA part describes.
    private static double[] NoiseOf(double[] series, double[] explained)
    {
        var noise = new double[series.Length];
        for (int t = 0; t < noise.Length; t++) noise[t] = series[t] - (t < explained.Length ? explained[t] : 0.0);
        return noise;
    }

    // The fitted noise model in the form the shared ARMA recursion takes it.
    private ArmaFit CurrentNoise() => new ArmaFit
    {
        ArLags = Enumerable.Range(1, _arParameters.Length).ToArray(),
        Ar = ArimaEstimation.ToDoubles(_arParameters),
        MaLags = Enumerable.Range(1, _maParameters.Length).ToArray(),
        Ma = ArimaEstimation.ToDoubles(_maParameters),
    };

    // A fit that drops a lag it could not use returns fewer coefficients than the order; the rest are zero.
    private static double[] PadTo(double[] values, int length)
    {
        if (values.Length == length)
        {
            return values;
        }

        var padded = new double[length];
        Array.Copy(values, padded, Math.Min(values.Length, length));
        return padded;
    }

    /// <summary>
    /// Evaluates the performance of the trained model on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual target values for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tests how well the model performs on data it hasn't seen during training.
    /// 
    /// It works by:
    /// 1. Using the model to make predictions on the test data
    /// 2. Comparing these predictions to the actual test values
    /// 3. Calculating various error metrics to quantify the accuracy
    /// 
    /// The metrics calculated include:
    /// 
    /// - MAE (Mean Absolute Error): The average absolute difference between predictions and actual values
    ///   - Lower is better
    ///   - Easy to interpret: "On average, predictions are off by X units"
    /// 
    /// - MSE (Mean Squared Error): The average squared difference
    ///   - Lower is better
    ///   - Penalizes large errors more heavily
    /// 
    /// - RMSE (Root Mean Squared Error): The square root of MSE
    ///   - Lower is better
    ///   - In the same units as the original data
    /// 
    /// - R² (R-squared): The proportion of variance explained by the model
    ///   - Ranges from 0 to 1 (higher is better)
    ///   - 0.7 means the model explains 70% of the variation in the data
    /// 
    /// These metrics help you understand how accurate your model is and compare it to other models.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Mean Absolute Error (MAE)
        metrics["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions);

        // Mean Squared Error (MSE)
        metrics["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions);

        // Root Mean Squared Error (RMSE)
        metrics["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions);

        // R-squared (R2)
        metrics["R2"] = StatisticsHelper<T>.CalculateR2(yTest, predictions);

        return metrics;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Serialization is the process of converting the model's state into a format that can be saved to disk.
    /// This allows you to save a trained model and load it later without having to retrain it.
    /// 
    /// This method saves:
    /// - The AR parameters (how past output values affect current values)
    /// - The MA parameters (how past errors affect current values)
    /// - The input lag parameters (how past input values affect current output)
    /// - The output lag parameters (how additional past output values affect current output)
    /// - The model configuration options (AR order, MA order, etc.)
    /// 
    /// After serializing, you can store the model and later deserialize it to make predictions
    /// without repeating the training process, which can save significant time for complex models.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Deserialization is the process of loading a previously saved model from disk.
    /// This method reads the model's parameters from a file and reconstructs the model
    /// exactly as it was when it was saved.
    /// 
    /// It reads:
    /// - The AR parameters
    /// - The MA parameters
    /// - The input lag parameters
    /// - The output lag parameters
    /// - The model configuration options
    /// 
    /// After deserialization, the model is ready to make predictions without needing to be retrained.
    /// This is particularly useful for:
    /// - Deploying models to production environments
    /// - Sharing models between different applications
    /// - Saving computation time by not having to retrain complex models
    /// </para>
    /// </remarks>


    /// <summary>
    /// The core implementation of the training process for the Transfer Function Model.
    /// </summary>
    /// <param name="x">The input features matrix containing external variables.</param>
    /// <param name="y">The output time series data to model.</param>
    /// <exception cref="ArgumentException">Thrown when the input matrix rows don't match the output vector length.</exception>
    /// <remarks>
    /// <para>
    /// This method implements the training process for the Transfer Function Model, handling validation,
    /// initialization, parameter optimization, and residual computation.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the engine that powers the training process. It follows these steps:
    /// 
    /// 1. First, it checks that your input and output data have the right dimensions
    /// 2. Then, it stores the output data for later use
    /// 3. Next, it creates initial values for all model parameters
    /// 4. It then finds the optimal values for these parameters to best fit your data
    /// 5. Finally, it calculates how well these parameters worked by computing the errors
    /// 
    /// Each step builds on the previous one to create a model that understands both:
    /// - How your target variable changes over time on its own
    /// - How your input variables influence your target variable
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Validate input dimensions
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Input matrix rows must match output vector length.");
        }

        int p = Math.Max(0, _tfOptions.AROrder);
        int q = Math.Max(0, _tfOptions.MAOrder);
        int r = Math.Max(0, _tfOptions.InputLagOrder);
        int outputOrder = Math.Max(0, _tfOptions.OutputLagOrder);

        // Store the output series and the input series (the first column of x)
        _y = y.Clone();
        _x = x.Columns > 0 ? x.GetColumn(0).Clone() : new Vector<T>(y.Length);
        double[] series = ArimaEstimation.ToDoubles(y);
        double[] inputs = ArimaEstimation.ToDoubles(_x);
        int period = Options.SeasonalPeriod >= 2
            ? Options.SeasonalPeriod
            : Options.Trend == AiDotNet.Enums.AutoRegressiveTrend.Auto ? ArimaEstimation.DetectSeasonalPeriod(series) : 0;

        // Box and Jenkins' transfer function model: the output is a baseline, plus the input passed through
        // omega(B) / delta(B) (weights on the input at lags 0 to InputLagOrder, over the output lag weights), plus
        // ARMA noise. For given delta the model is a regression with ARMA errors, so the baseline, omega and the
        // noise are fitted together by exact maximum likelihood (statsmodels' SARIMAX with the filtered input lags
        // as exog), and delta is searched over that likelihood. Before, omega came from least squares that ignored
        // the noise and the input lags stopped one short of InputLagOrder (the default of 1 fitted no lagged
        // effect at all), so the forecasts matched no standard estimator.
        int columns = r + 1;
        int maxIterations = ArmaFitMaxIterations;
        double tolerance = ArmaFitTolerance;
        double NegativeLikelihood(double[] delta)
        {
            // The filter has to be stable for the transfer function to mean anything.
            double size = 0.0;
            foreach (double value in delta) size += Math.Abs(value);
            if (size >= 0.98 || double.IsNaN(size)) return double.PositiveInfinity;

            double[][] filtered = FilteredInputs(inputs, columns, delta);
            var terms = ArimaEstimation.ChooseBaselineTerms(series, Options.Trend, period, Math.Max(1, p), filtered);
            var fit = ArimaMaximumLikelihood.FitRegression(
                series, ArimaEstimation.BaselineColumns(series.Length, terms.Constant, terms.Linear, terms.Period, filtered),
                p, q, maxIterations, tolerance, TrainingCancellationToken);
            return fit is null || double.IsNaN(fit.LogLikelihood) ? double.PositiveInfinity : -fit.LogLikelihood;
        }

        var fittedDelta = new double[outputOrder];
        if (outputOrder > 0 && series.Length > 2 * (columns + outputOrder) + 4)
        {
            var steps = new double[outputOrder];
            for (int k = 0; k < outputOrder; k++) steps[k] = 0.2 / outputOrder;
            fittedDelta = HoltWintersEstimation.Minimize(NegativeLikelihood, fittedDelta, steps);
        }

        var (noise, ar, ma) = FitBaselineWithArmaErrors(
            series, p, q, FilteredInputs(inputs, columns, fittedDelta), maxIterations, tolerance);
        _inputLags = ArimaEstimation.ToVector<T>(PadTo(BaselineRegressorCoefficients, columns));
        _outputLags = ArimaEstimation.ToVector<T>(fittedDelta);
        _arParameters = ArimaEstimation.ToVector<T>(PadTo(ar, p));
        _maParameters = ArimaEstimation.ToVector<T>(PadTo(ma, q));
        _residuals = ArimaEstimation.ToVector<T>(ArimaEstimation.InnovationsOf(CurrentNoise(), noise));
        _fitted = (Vector<T>)Engine.Subtract(y, _residuals);

        // Populate ModelParameters for GetParameters()
        ModelParameters = Vector<T>.Concatenate(_arParameters, _maParameters);
    }

    /// <summary>Recomputes the residuals the model reports for the restored parameters.</summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_y.Length == 0) return;
        double[] noise = NoiseOf(ArimaEstimation.ToDoubles(_y), ExplainedBy(ArimaEstimation.ToDoubles(_x)));
        _residuals = ArimaEstimation.ToVector<T>(ArimaEstimation.InnovationsOf(CurrentNoise(), noise));
        _fitted = (Vector<T>)Engine.Subtract(_y, _residuals);
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Generates a prediction for a single input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained.</exception>
    /// <remarks>
    /// <para>
    /// This method generates a single prediction based on the input vector, using the trained model parameters
    /// to combine autoregressive, moving average, and transfer function components.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a prediction for a single point in time based on your input data.
    /// 
    /// It combines several components to make this prediction:
    /// 
    /// 1. The effect of past values of the output variable (AR component)
    /// 2. The effect of past prediction errors (MA component)
    /// 3. The effect of the input variables at different time lags
    /// 4. The effect of additional past output values
    /// 
    /// The method checks if the model has been trained first and then carefully
    /// applies each component to generate an accurate prediction. This is particularly
    /// useful when you need just one prediction rather than a whole series.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        // One row: the time it asks about and the input at that time.
        return Predict(Matrix<T>.CreateFromVector(input))[0];
    }

    /// <summary>
    /// Gets metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the Transfer Function Model, including its type,
    /// parameters (AR, MA, input lags, output lags), and configuration options. This metadata can be used
    /// for model selection, comparison, documentation, and serialization purposes.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides a summary of your model's settings and what it has learned.
    /// 
    /// The metadata includes:
    /// - The type of model (Transfer Function Model)
    /// - Information about each set of parameters and how many there are
    /// - Configuration settings like AR order, MA order, etc.
    /// - A serialized version of the entire model
    /// 
    /// This information is useful for:
    /// - Keeping track of different models you've created
    /// - Comparing model configurations
    /// - Documenting which settings worked best
    /// - Sharing model information with others
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Model structure information
                { "AROrder", _tfOptions.AROrder },
                { "MAOrder", _tfOptions.MAOrder },
                { "InputLagOrder", _tfOptions.InputLagOrder },
                { "OutputLagOrder", _tfOptions.OutputLagOrder },
            
                // Parameter information
                { "ARParametersCount", _arParameters.Length },
                { "MAParametersCount", _maParameters.Length },
                { "InputLagsCount", _inputLags.Length },
                { "OutputLagsCount", _outputLags.Length },
            
                // Model fit information (if available)
                { "ResidualsMean", _residuals.Length > 0 ? Convert.ToDouble(_residuals.Mean()) : 0.0 },
                { "ResidualsStdDev", _residuals.Length > 0 ? Convert.ToDouble(_residuals.StandardDeviation()) : 0.0 }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <inheritdoc/>
    private protected override string? FaultOfEarlierVersions =>
        "returned the training values as its predictions for the training rows.";

    /// <summary>
    /// Creates a new instance of the Transfer Function Model with the same options.
    /// </summary>
    /// <returns>A new instance of the Transfer Function Model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the Transfer Function Model with the same configuration options
    /// as the current instance. This new instance is not trained and will need to be trained on data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of the model with the same settings but no training.
    /// 
    /// It's useful when you want to:
    /// - Create multiple versions of the same model
    /// - Train models on different data sets
    /// - Experiment with ensemble models (combining multiple models)
    /// - Compare different training approaches with the same model structure
    /// 
    /// The new model copy will have identical configuration options but will need to be
    /// trained from scratch on your data.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options
        return new TransferFunctionModel<T>(_tfOptions);
    }
}
