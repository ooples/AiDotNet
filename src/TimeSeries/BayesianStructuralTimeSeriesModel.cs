using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Bayesian Structural Time Series model for flexible time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// The Bayesian Structural Time Series (BSTS) model is a powerful and flexible approach for analyzing
/// and forecasting time series data. It decomposes a time series into interpretable components
/// including level, trend, seasonality, and regression effects, using Bayesian methods to handle
/// uncertainty and combine information from different sources.
/// </para>
/// 
/// <para>
/// For Beginners:
/// A Bayesian Structural Time Series model is like having a flexible toolkit for forecasting time series data.
/// Unlike simpler models like AR or ARIMA that use fixed patterns, BSTS breaks down your data into
/// meaningful components:
/// 
/// 1. Level: The current "baseline" value of your series
/// 2. Trend: Whether your data is generally increasing or decreasing over time
/// 3. Seasonal patterns: Regular cycles in your data (daily, weekly, yearly, etc.)
/// 4. Effects of external factors: How other variables influence your data
/// 
/// The "Bayesian" part means the model handles uncertainty well. Instead of making single point predictions,
/// it gives you a range of possible outcomes with probabilities attached. It uses something called a
/// "Kalman filter" to continually update its understanding as new data arrives.
/// 
/// BSTS models are especially powerful because they:
/// - Can handle missing data
/// - Allow you to incorporate external information
/// - Provide predictions with uncertainty ranges
/// - Let you see which components are driving your forecast
/// 
/// This makes them ideal for analyzing complex time series where you want to understand
/// what's driving changes in addition to making predictions.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129 });
///
/// // Create a BSTS model for causal impact analysis with structural components
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BayesianStructuralTimeSeriesModel&lt;double&gt;(
///         new BayesianStructuralTimeSeriesOptions&lt;double&gt;()))
///     .Build(trainingMatrix, trainingLabels);
///
/// var history = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129 });
/// Vector&lt;double&gt; forecast = result.Forecast(history, horizon: 30);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Predicting the Present with Bayesian Structural Time Series", "https://doi.org/10.1214/14-AOAS788", Year = 2015, Authors = "Steven L. Scott, Hal R. Varian")]
public partial class BayesianStructuralTimeSeriesModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options for the Bayesian Structural Time Series model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These options control how the model works, including which components to include
    /// (trend, seasonal patterns, regression effects) and various technical settings
    /// that determine how the model learns from data.
    /// </remarks>
    private readonly BayesianStructuralTimeSeriesOptions<T> _bayesianOptions;

    /// <summary>
    /// The current level (baseline value) of the time series.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// The level represents the current baseline value of your time series after
    /// removing seasonal effects and other patterns. It's like the "average" value
    /// around which other components fluctuate. In a business context, it might
    /// represent your baseline sales before seasonal peaks and special events.
    /// </remarks>
    private T _level;

    /// <summary>
    /// The current trend (rate of change) of the time series.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// The trend indicates whether your time series is generally increasing or decreasing
    /// and by how much. A positive trend means values are typically growing over time,
    /// while a negative trend means they're declining. For example, in sales data,
    /// a positive trend might indicate growing market share or increased demand.
    /// </remarks>
    private T _trend;

    /// <summary>
    /// The seasonal components of the time series, representing cyclical patterns.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// Seasonal components capture cyclical patterns that repeat at fixed intervals.
    /// For example:
    /// - Retail sales often peak during holidays
    /// - Energy usage might be higher in summer and winter
    /// - Website traffic could spike on weekends
    /// 
    /// Each seasonal component represents a different cycle length (daily, weekly, yearly, etc.).
    /// The model learns these patterns from your data and uses them to make better predictions.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private List<Vector<T>> _seasonalComponents;

    /// <summary>
    /// The uncertainty in the state estimates, represented as a covariance matrix.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This tracks how uncertain the model is about its estimates of level, trend, and
    /// seasonal components. Higher values mean more uncertainty. As the model processes
    /// more data, this uncertainty typically decreases as the model becomes more confident.
    /// 
    /// Think of it like error bars around the model's internal estimates - they tend to
    /// get smaller as more data confirms the patterns.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _stateCovariance;

    /// <summary>Stored training series for in-sample predictions.</summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    /// <summary>
    /// The estimated variance (uncertainty) in observations.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This represents the "noise" or random fluctuations in your data that can't be
    /// explained by the model's components. Higher values mean your data has more
    /// unexplained variability or randomness.
    /// 
    /// For example, daily sales might fluctuate randomly even after accounting for
    /// trends and seasonal patterns. This parameter measures the size of those
    /// unexplained fluctuations.
    /// </remarks>
    private T _observationVariance;

    /// <summary>
    /// Coefficients for the regression component (impact of external variables).
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients measure how external factors affect your time series.
    /// For example, if you're forecasting ice cream sales, temperature might be
    /// an external factor. A positive coefficient would indicate that higher
    /// temperatures are associated with higher sales.
    /// 
    /// Each coefficient quantifies the effect of one external variable. The model
    /// learns these coefficients from your data to improve predictions.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _regression;

    /// <summary>
    /// Creates a new Bayesian Structural Time Series model with the specified options.
    /// </summary>
    /// <param name="options">Options for configuring the BSTS model. If null, default options are used.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor creates a new BSTS model, initializing all its components.
    /// You can provide options to customize the model, such as:
    /// - Whether to include a trend component
    /// - What seasonal patterns to look for (weekly, monthly, etc.)
    /// - Whether to include external factors (regression)
    /// - Technical parameters that control how the model learns
    /// 
    /// If you don't provide options, the model will use default settings, but it's
    /// usually better to configure it specifically for your data.
    /// </remarks>
    public BayesianStructuralTimeSeriesModel(BayesianStructuralTimeSeriesOptions<T>? options = null)
    : base(options ??= new BayesianStructuralTimeSeriesOptions<T>())
    {
        _bayesianOptions = options;

        // Initialize model components
        _level = NumOps.FromDouble(_bayesianOptions.InitialLevelValue);
        _trend = _bayesianOptions.IncludeTrend ? NumOps.FromDouble(_bayesianOptions.InitialTrendValue) : NumOps.Zero;
        _seasonalComponents = new List<Vector<T>>();
        foreach (int period in _bayesianOptions.SeasonalPeriods)
        {
            _seasonalComponents.Add(new Vector<T>(period));
        }
        _observationVariance = NumOps.FromDouble(_bayesianOptions.InitialObservationVariance);

        int stateSize = GetStateSize();
        _stateCovariance = new Matrix<T>(stateSize, stateSize);

        // Initialize regression component if included
        if (_bayesianOptions.IncludeRegression)
        {
            // The feature count is unknown until training, but an empty vector represents that
            // allocation-free state without making the whole checkpoint manifest shape-deferred.
            _regression = Vector<T>.Empty();
        }
        else
        {
            _regression = Vector<T>.Empty();
        }
    }

    /// <summary>
    /// Makes predictions using the trained BSTS model.
    /// </summary>
    /// <param name="input">Matrix of exogenous variables for the periods to predict.</param>
    /// <returns>Vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method uses the trained model to forecast future values of your time series.
    /// 
    /// For each future time point in your input:
    /// 1. It predicts the state of all model components
    /// 2. Combines these components to generate a prediction
    /// 
    /// The prediction includes:
    /// - The level (baseline value)
    /// - Trend projections (if enabled)
    /// - Seasonal effects appropriate for that time point
    /// - Effects of external variables (if regression is enabled)
    /// 
    /// Unlike simpler models, BSTS accounts for all these components separately,
    /// giving you more accurate and interpretable forecasts.
    /// 
    /// If you need uncertainty intervals around these predictions, you would typically
    /// use additional methods that build on this prediction process.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _variances.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // Each row asks about a time: its own time index when training was given one, otherwise its row number.
        // A time inside training gets the fitted signal (the smoothed one, or the one-step prediction when
        // PerformBackwardSmoothing is off; this returned the training values themselves), and a time past the
        // end gets the final state carried forward that many steps. Regressors of a future time are the ones
        // its row carries.
        int[] positions = TimePositions(input);
        double[] series = ArimaEstimation.ToDoubles(_trainingSeries);
        int n = series.Length;
        double[][] training = RegressorColumns(_trainingRegressors, timeAxis: false);
        double[][] given = RegressorColumns(input, HasTimeAxis);
        if (given.Length != training.Length)
        {
            throw new ArgumentException(
                $"The model was trained with {training.Length} regressor(s); the input carries {given.Length}.", nameof(input));
        }

        var trace = new FilterTrace(n);
        Filter(series, training, _variances, trace, out double[] state, out _);
        double[] inside = _bayesianOptions.PerformBackwardSmoothing ? SmoothedSignal(trace, training) : trace.Predictions;

        int furthest = positions.Max();
        var ahead = new double[Math.Max(furthest - n + 1, 0)];
        if (ahead.Length > 0)
        {
            var rowOf = new Dictionary<int, int>();
            for (int i = 0; i < positions.Length; i++) rowOf[positions[i]] = i;
            for (int h = 0; h < ahead.Length; h++)
            {
                Advance(state);
                double[] loading = Loading(state.Length, Array.Empty<double[]>(), 0);
                if (given.Length > 0 && rowOf.TryGetValue(n + h, out int row))
                {
                    for (int c = 0; c < given.Length; c++) loading[state.Length - given.Length + c] = given[c][row];
                }

                // A future time no row was given for has no regressors here; its value only matters as a step
                // on the way to the times that were asked about, and it is not returned.
                ahead[h] = Dot(loading, state);
            }
        }

        var values = new double[positions.Length];
        for (int i = 0; i < values.Length; i++) values[i] = positions[i] < n ? inside[positions[i]] : ahead[positions[i] - n];
        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// start where the training series started.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <exception cref="InvalidOperationException">
    /// The model has regressors, and a history of the series does not carry their values; use
    /// <see cref="Predict"/> with one row per future time.
    /// </exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained || _variances.Length == 0)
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

        if (_regressorScales.Length > 0)
        {
            throw new InvalidOperationException(
                "The model has regressors, and a history of the series does not carry their values. " +
                "Call Predict with one row per future time holding the regressors at that time.");
        }

        int horizon = ArimaEstimation.EnsureHorizon(steps);
        Filter(ArimaEstimation.ToDoubles(history), Array.Empty<double[]>(), _variances, null, out double[] state, out _);
        double[] loading = Loading(state.Length, Array.Empty<double[]>(), 0);
        var forecast = new double[horizon];
        for (int h = 0; h < horizon; h++)
        {
            Advance(state);
            forecast[h] = Dot(loading, state);
        }

        return ArimaEstimation.ToVector<T>(forecast);
    }

    // ----- The structural model: a level, a slope, a seasonal per period and regression coefficients as the
    // state of a Kalman filter, with the variances at their posterior mode -----

    // The seasonal periods the fit uses (those the training series completes twice), the variances
    // [observation, level, slope when there is one, then one per period], the scale of the training series and
    // of each regressor (they size the priors), and the training regressors.
    private int[] _periods = Array.Empty<int>();
    [AiDotNet.Attributes.FittedParameter]
    private double[] _variances = Array.Empty<double>();
    private double _seriesScale = 1.0;
    private double[] _regressorScales = Array.Empty<double>();
    private Matrix<T> _trainingRegressors = new Matrix<T>(0, 0);

    // The weight of each variance's prior, in observations (Scott and Varian's default).
    private const double PriorWeight = 0.01;

    // One with a slope, zero without, minus one until a fit or a file sets it: nullable fields are not saved.
    private int _fittedTrend = -1;
    private bool HasSlope => _fittedTrend < 0 ? _bayesianOptions.IncludeTrend : _fittedTrend == 1;

    /// <inheritdoc/>
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        _fittedTrend = -1;
    }

    // Where the states of seasonal `index` start; with the number of periods, where the regression starts.
    private int SeasonalStart(int index)
    {
        int start = HasSlope ? 2 : 1;
        for (int i = 0; i < index; i++) start += _periods[i] - 1;
        return start;
    }

    private static double Dot(double[] a, double[] b)
    {
        double total = 0.0;
        for (int i = 0; i < a.Length; i++) total += a[i] * b[i];
        return total;
    }

    // The regressors of each row, one array per regressor: every column, less the time index when the rows
    // carry one. None unless IncludeRegression is on.
    private double[][] RegressorColumns(Matrix<T> x, bool timeAxis)
    {
        if (!_bayesianOptions.IncludeRegression || x.Columns == 0)
        {
            return Array.Empty<double[]>();
        }

        int first = timeAxis ? 1 : 0;
        var columns = new double[Math.Max(x.Columns - first, 0)][];
        for (int c = 0; c < columns.Length; c++) columns[c] = ArimaEstimation.ToDoubles(x.GetColumn(first + c));
        return columns;
    }

    // One step of the transition, in place: the level takes the slope, each seasonal's states shift down with
    // minus their sum on top (so a season sums to zero), and the regression coefficients stay.
    private void Advance(double[] state)
    {
        if (HasSlope) state[0] += state[1];
        int k = HasSlope ? 2 : 1;
        foreach (int period in _periods)
        {
            int width = period - 1;
            double sum = 0.0;
            for (int j = 0; j < width; j++) sum += state[k + j];
            for (int j = width - 1; j >= 1; j--) state[k + j] = state[k + j - 1];
            state[k] = -sum;
            k += width;
        }
    }

    // The transposed transition, in place.
    private void AdvanceTransposed(double[] state)
    {
        if (HasSlope) state[1] += state[0];
        int k = HasSlope ? 2 : 1;
        foreach (int period in _periods)
        {
            int width = period - 1;
            double head = state[k];
            for (int j = 0; j < width - 1; j++) state[k + j] = state[k + j + 1] - head;
            state[k + width - 1] = -head;
            k += width;
        }
    }

    // What an observation loads on: the level, the first state of each seasonal and the regressors at that time.
    private double[] Loading(int size, double[][] regressors, int time)
    {
        var loading = new double[size];
        loading[0] = 1.0;
        for (int i = 0; i < _periods.Length; i++) loading[SeasonalStart(i)] = 1.0;
        for (int c = 0; c < regressors.Length; c++) loading[size - regressors.Length + c] = regressors[c][time];
        return loading;
    }

    // What a filter pass leaves for the smoother: per time, the one-step prediction, its error and variance, the
    // gain, and the state and covariance before the observation.
    private sealed class FilterTrace
    {
        internal FilterTrace(int length)
        {
            Predictions = new double[length];
            Innovations = new double[length];
            Spreads = new double[length];
            Gains = new double[length][];
            States = new double[length][];
            Covariances = new double[length][][];
        }

        internal double[] Predictions { get; }
        internal double[] Innovations { get; }
        internal double[] Spreads { get; }
        internal double[][] Gains { get; }
        internal double[][] States { get; }
        internal double[][][] Covariances { get; }
    }

    // The Kalman filter over a series that starts where training started. Returns the log-likelihood of the
    // observations after the first `state size` (which only locate the vaguely known starting state), and the
    // state and covariance after the last observation.
    private double Filter(
        double[] series, double[][] regressors, double[] variances, FilterTrace? trace, out double[] state, out double[][] covariance)
    {
        int size = SeasonalStart(_periods.Length) + regressors.Length;
        int regression = size - regressors.Length;
        state = new double[size];
        state[0] = _bayesianOptions.InitialLevelValue;
        if (HasSlope) state[1] = _bayesianOptions.InitialTrendValue;

        // The starting state is all but unknown: a variance far above the data's. A regression coefficient has
        // the ridge prior, in units that do not depend on the scale of its regressor.
        double vague = 1e6 * (_seriesScale * _seriesScale + 1e-12);
        covariance = new double[size][];
        for (int i = 0; i < size; i++)
        {
            covariance[i] = new double[size];
            covariance[i][i] = vague;
        }

        for (int c = 0; c < regressors.Length; c++)
        {
            double scale = c < _regressorScales.Length ? _regressorScales[c] : 1.0;
            covariance[regression + c][regression + c] = _bayesianOptions.RidgeParameter > 0.0
                ? _seriesScale * _seriesScale / (_bayesianOptions.RidgeParameter * scale * scale)
                : vague / (scale * scale);
        }

        double likelihood = 0.0;
        var column = new double[size];
        var cross = new double[size];
        for (int t = 0; t < series.Length; t++)
        {
            // Predict: state = T state, covariance = T covariance T' + Q.
            Advance(state);
            for (int i = 0; i < size; i++) Advance(covariance[i]);
            for (int j = 0; j < size; j++)
            {
                for (int i = 0; i < size; i++) column[i] = covariance[i][j];
                Advance(column);
                for (int i = 0; i < size; i++) covariance[i][j] = column[i];
            }

            covariance[0][0] += variances[1];
            if (HasSlope) covariance[1][1] += variances[2];
            for (int i = 0; i < _periods.Length; i++)
            {
                int start = SeasonalStart(i);
                covariance[start][start] += variances[(HasSlope ? 3 : 2) + i];
            }

            double[] loading = Loading(size, regressors, t);
            double prediction = Dot(loading, state);
            double innovation = series[t] - prediction;
            for (int i = 0; i < size; i++) cross[i] = Dot(covariance[i], loading);
            double spread = Dot(loading, cross) + variances[0];
            if (!(spread > 0.0) || double.IsInfinity(spread))
            {
                return double.NegativeInfinity;
            }

            if (trace is not null)
            {
                trace.Predictions[t] = prediction;
                trace.Innovations[t] = innovation;
                trace.Spreads[t] = spread;
                trace.States[t] = (double[])state.Clone();
                trace.Covariances[t] = covariance.Select(row => (double[])row.Clone()).ToArray();
                trace.Gains[t] = cross.Select(value => value / spread).ToArray();
            }

            // Update: state += K innovation, covariance -= K (loading' covariance).
            for (int i = 0; i < size; i++) state[i] += cross[i] / spread * innovation;
            for (int i = 0; i < size; i++)
            {
                double gain = cross[i] / spread;
                for (int j = 0; j < size; j++) covariance[i][j] -= gain * cross[j];
            }

            if (t >= size) likelihood -= 0.5 * (Math.Log(2.0 * Math.PI * spread) + innovation * innovation / spread);
        }

        return double.IsNaN(likelihood) ? double.NegativeInfinity : likelihood;
    }

    // The signal (the observation less its noise) at every time given all the observations: the backward pass
    // of de Jong's smoother over what the filter left.
    private double[] SmoothedSignal(FilterTrace trace, double[][] regressors)
    {
        int n = trace.Predictions.Length;
        var signal = new double[n];
        if (n == 0)
        {
            return signal;
        }

        int size = trace.States[0].Length;
        var carried = new double[size];
        for (int t = n - 1; t >= 0; t--)
        {
            double[] loading = Loading(size, regressors, t);
            AdvanceTransposed(carried);
            double weight = trace.Innovations[t] / trace.Spreads[t] - Dot(trace.Gains[t], carried);
            for (int i = 0; i < size; i++) carried[i] += loading[i] * weight;

            double value = 0.0;
            for (int i = 0; i < size; i++) value += loading[i] * (trace.States[t][i] + Dot(trace.Covariances[t][i], carried));
            signal[t] = value;
        }

        return signal;
    }

    // The log prior of the variances: each an inverse gamma around its guess, with the weight of a hundredth of
    // an observation, on the log scale the search works in.
    private double LogPrior(double[] variances, double[] guesses)
    {
        double total = 0.0;
        for (int i = 0; i < variances.Length; i++)
        {
            total -= 0.5 * PriorWeight * (Math.Log(variances[i]) + guesses[i] * guesses[i] / variances[i]);
        }

        return total;
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Matrix of exogenous variables for testing.</param>
    /// <param name="yTest">Vector of actual target values for testing.</param>
    /// <returns>Dictionary of evaluation metrics (MSE, RMSE, MAE, MAPE).</returns>
    /// <remarks>
    /// For Beginners:
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.
    /// 
    /// It calculates several common error metrics:
    /// 
    /// - MSE (Mean Squared Error): Average of squared differences between predictions and actual values.
    ///   Lower is better, but squaring emphasizes large errors. MSE is useful for comparing models
    ///   but harder to interpret directly.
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
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Calculate Mean Squared Error (MSE)
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions);
        metrics["MSE"] = mse;

        // Calculate Root Mean Squared Error (RMSE)
        T rmse = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions);
        metrics["RMSE"] = rmse;

        // Calculate Mean Absolute Error (MAE)
        T mae = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions);
        metrics["MAE"] = mae;

        // Calculate Mean Absolute Percentage Error (MAPE)
        T mape = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(yTest, predictions);
        metrics["MAPE"] = mape;

        return metrics;
    }

    /// <summary>
    /// Gets the total size of the state vector.
    /// </summary>
    /// <returns>The size of the state vector.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates how many components the model is tracking in total.
    /// 
    /// The state size includes:
    /// - Level component (always included)
    /// - Trend component (if enabled)
    /// - All seasonal components (for each period specified)
    /// - Regression coefficients (if included)
    /// 
    /// This total determines the size of vectors and matrices used in the Kalman filter calculations.
    /// A larger state size means the model is tracking more components, which can make it more
    /// flexible but also more complex and potentially slower to train.
    /// </remarks>
    private int GetStateSize()
    {
        int size = 1; // Always include level
        if (HasSlope) size++;
        size += _seasonalComponents.Sum(s => s.Length);
        if (_bayesianOptions.IncludeRegression && _regression != null) size += _regression.Length;

        return size;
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
    /// The method saves all essential components:
    /// - The level and trend values
    /// - Seasonal components
    /// - State covariance matrix
    /// - Observation variance
    /// - Key model options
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
    /// - The level and trend values
    /// - Seasonal components
    /// - State covariance matrix
    /// - Observation variance
    /// - Key model options
    /// 
    /// After deserialization, the model is ready to make predictions as if it had just been trained.
    /// </remarks>


    /// <summary>
    /// Creates a new instance of the BSTS model with the same options.
    /// </summary>
    /// <returns>A new instance of the BSTS model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new, uninitialized instance of the BSTS model with the same configuration options.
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
        var options = TimeSeriesRegressionOptions<T>.CopyForModel(_bayesianOptions);
        options.SeasonalPeriods = new List<int>(_bayesianOptions.SeasonalPeriods);
        return new BayesianStructuralTimeSeriesModel<T>(options);
    }

    /// <summary>
    /// Gets metadata about the trained model, including its type, components, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides comprehensive information about the model, including its type, parameters, components,
    /// and serialized state. This metadata can be used for model inspection, selection, or persistence.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns a complete description of your trained model.
    /// 
    /// The metadata includes:
    /// - The type of model (BSTS in this case)
    /// - The current values for level, trend, and seasonal components
    /// - The configuration options you specified when creating the model
    /// - A serialized version of the entire model that can be saved
    /// 
    /// This is useful for:
    /// - Comparing different models to choose the best one
    /// - Documenting what model was used for a particular analysis
    /// - Saving model details for future reference
    /// - Understanding which components are most important in your forecasts
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var bstsOptions = (BayesianStructuralTimeSeriesOptions<T>)Options;
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "Level", Convert.ToDouble(_level) },
                { "Trend", HasSlope ? Convert.ToDouble(_trend) : 0.0 },
                { "SeasonalComponents", _seasonalComponents.Select(c => c.ToArray()).ToArray() },
                { "ObservationVariance", Convert.ToDouble(_observationVariance) },
                { "StateCovariance", _stateCovariance.ToArray() },
                { "RegressionCoefficients", _regression?.ToArray() ?? [] },
            
                // Include model configuration as well
                { "IncludeTrend", HasSlope },
                { "IncludeRegression", bstsOptions.IncludeRegression },
                { "SeasonalPeriods", IsTrained ? _periods.ToList() : bstsOptions.SeasonalPeriods.ToList() },
                { "LevelSmoothingPrior", bstsOptions.LevelSmoothingPrior },
                { "TrendSmoothingPrior", bstsOptions.TrendSmoothingPrior },
                { "SeasonalSmoothingPrior", bstsOptions.SeasonalSmoothingPrior },
                { "PerformBackwardSmoothing", bstsOptions.PerformBackwardSmoothing },
                { "MaxIterations", bstsOptions.MaxIterations },
                { "ConvergenceTolerance", bstsOptions.ConvergenceTolerance },
                { "RidgeParameter", bstsOptions.RidgeParameter }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        return metadata;
    }

    /// <summary>
    /// Forecasts future values based on a history of time series data and optional exogenous variables.
    /// </summary>
    /// <param name="history">The historical time series data.</param>
    /// <param name="horizon">The number of future periods to predict.</param>
    /// <param name="exogenousVariables">Optional matrix of external variables for future periods.</param>
    /// <returns>A vector of predicted values for future periods.</returns>
    /// <remarks>
    /// <para>
    /// This method generates forecasts for future time periods based on the trained model, historical data,
    /// and optional external variables.
    /// </para>
    /// <para><b>For Beginners:</b> This method forecasts future values based on past data.
    /// 
    /// Given:
    /// - A series of past observations (the "history")
    /// - The number of future periods to predict (the "horizon")
    /// - Optional external factors that might affect predictions
    /// 
    /// This method projects each component of the model forward:
    /// - The level continues at its current value with possible trend adjustments
    /// - Seasonal patterns repeat as expected
    /// - External variables influence the forecast according to learned relationships
    /// 
    /// For example, if forecasting retail sales, this method might predict:
    /// - Continuing the overall upward trend
    /// - Adding holiday peaks in appropriate months
    /// - Adjusting for planned promotions or price changes (if included as external variables)
    /// </para>
    /// </remarks>
    public Vector<T> Forecast(Vector<T> history, int horizon, Matrix<T>? exogenousVariables = null)
    {
        if (_regressorScales.Length == 0)
        {
            return ((TimeSeriesModelBase<T>)this).Forecast(history, horizon);
        }

        if (!IsTrained || _variances.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history is null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (horizon <= 0)
        {
            throw new ArgumentException("Forecast horizon must be greater than zero.", nameof(horizon));
        }

        // The regressors of the future times have to be given (missing ones were taken as zeros), and those of
        // the history are the training ones, so the history cannot run past the training series.
        int count = _regressorScales.Length;
        if (exogenousVariables is null || exogenousVariables.Rows != horizon || exogenousVariables.Columns != count)
        {
            throw new ArgumentException(
                $"The model has {count} regressor(s): exogenousVariables must have {horizon} row(s), one per step, and {count} column(s).",
                nameof(exogenousVariables));
        }

        if (history.Length > _trainingRegressors.Rows)
        {
            throw new ArgumentException(
                $"The history has {history.Length} values, but the regressors are known for the {_trainingRegressors.Rows} training times only.",
                nameof(history));
        }

        var past = new double[count][];
        var future = new double[count][];
        for (int c = 0; c < count; c++)
        {
            past[c] = ArimaEstimation.ToDoubles(_trainingRegressors.GetColumn(c));
            future[c] = ArimaEstimation.ToDoubles(exogenousVariables.GetColumn(c));
        }

        Filter(ArimaEstimation.ToDoubles(history), past, _variances, null, out double[] state, out _);
        var forecast = new double[horizon];
        for (int h = 0; h < horizon; h++)
        {
            Advance(state);
            forecast[h] = Dot(Loading(state.Length, future, h), state);
        }

        return ArimaEstimation.ToVector<T>(forecast);
    }

    /// <summary>
    /// Resets the model to its untrained state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears the trained components, effectively resetting the model to its initial state.
    /// </para>
    /// <para><b>For Beginners:</b> This method erases all the learned patterns from your model.
    /// 
    /// After calling this method:
    /// - The level returns to its initial value
    /// - The trend (if included) returns to its initial value
    /// - All seasonal components are reset to zero
    /// - Regression coefficients (if included) are cleared
    /// - All variance parameters return to their initial values
    /// 
    /// The model behaves as if it was never trained, and you would need to train it again before
    /// making predictions.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        _fittedTrend = -1;
        _periods = Array.Empty<int>();
        _variances = Array.Empty<double>();
        _regressorScales = Array.Empty<double>();
        _trainingRegressors = new Matrix<T>(0, 0);
        _seriesScale = 1.0;

        // Reset level and trend to initial values
        _level = NumOps.FromDouble(_bayesianOptions.InitialLevelValue);
        _trend = _bayesianOptions.IncludeTrend ? NumOps.FromDouble(_bayesianOptions.InitialTrendValue) : NumOps.Zero;

        // Reset seasonal components
        _seasonalComponents.Clear();
        foreach (int period in _bayesianOptions.SeasonalPeriods)
        {
            _seasonalComponents.Add(new Vector<T>(period));
        }

        // Reset observation variance
        _observationVariance = NumOps.FromDouble(_bayesianOptions.InitialObservationVariance);

        // Reset state covariance 
        int stateSize = GetStateSize();
        _stateCovariance = new Matrix<T>(stateSize, stateSize);

        // Reset regression component if included
        if (_bayesianOptions.IncludeRegression && _regression != null)
        {
            _regression = new Vector<T>(_regression.Length);
        }
    }

    /// <summary>
    /// Implements the core training algorithm for the Bayesian Structural Time Series model.
    /// </summary>
    /// <param name="x">Feature matrix of external variables.</param>
    /// <param name="y">Target vector of time series values.</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process, handling initialization,
    /// Kalman filtering, smoothing, and parameter estimation.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method provides a high-level interface, this method does the actual work:
    /// 1. Initializes regression coefficients for external factors (if included)
    /// 2. Runs the Kalman filter to estimate model components based on historical data
    /// 3. Optionally performs backward smoothing to improve estimates using all available information
    /// 4. Estimates optimal parameters to balance fit and flexibility
    /// 
    /// Think of it as the detailed step-by-step recipe that the chef follows when you order a meal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        int n = y.Length;
        if (x.Rows != n)
        {
            throw new ArgumentException("Input matrix rows must match output vector length.");
        }

        _fittedTrend = _bayesianOptions.IncludeTrend ? 1 : 0;
        _trainingSeries = y.Clone();
        double[] series = ArimaEstimation.ToDoubles(y);
        double[][] regressors = RegressorColumns(x, HasTimeAxis);
        _trainingRegressors = new Matrix<T>(n, regressors.Length);
        for (int c = 0; c < regressors.Length; c++) _trainingRegressors.SetColumn(c, ArimaEstimation.ToVector<T>(regressors[c]));

        // The configured periods; with none, the base SeasonalPeriod, and failing that the period the series
        // itself shows when the trend option leaves the choice to the data: a slope that follows a cycle nobody
        // modelled carries the cycle's last direction straight on. A period the series does not complete twice
        // cannot be told from the trend and is left out.
        var configured = new List<int>(_bayesianOptions.SeasonalPeriods);
        if (configured.Count == 0)
        {
            configured.Add(Options.SeasonalPeriod >= 2
                ? Options.SeasonalPeriod
                : Options.Trend == AiDotNet.Enums.AutoRegressiveTrend.Auto ? ArimaEstimation.DetectSeasonalPeriod(series) : 0);
        }

        _periods = configured.Where(period => period >= 2 && 2 * period <= n).Distinct().OrderBy(period => period).ToArray();
        int size = SeasonalStart(_periods.Length) + regressors.Length;
        if (n < size + 3)
        {
            throw new ArgumentException(
                $"The model has {size} states and needs at least {size + 3} observations; the series has {n}.", nameof(y));
        }

        double mean = series.Average();
        double spread = 0.0, steps = 0.0;
        for (int t = 0; t < n; t++) spread += (series[t] - mean) * (series[t] - mean) / n;
        for (int t = 1; t < n; t++) steps += (series[t] - series[t - 1]) * (series[t] - series[t - 1]) / (n - 1);
        _seriesScale = spread > 0.0 ? Math.Sqrt(spread) : 1.0;
        _regressorScales = new double[regressors.Length];
        for (int c = 0; c < regressors.Length; c++)
        {
            double square = 0.0;
            for (int t = 0; t < n; t++) square += regressors[c][t] * regressors[c][t] / n;
            _regressorScales[c] = square > 0.0 ? Math.Sqrt(square) : 1.0;
        }

        // Each variance has a prior around a guess: with automatic priors the guesses are in units of the
        // series' standard deviation (the observation noise at one, the states at their smoothing priors, as
        // Scott and Varian set them); otherwise they are the configured values themselves.
        int count = (HasSlope ? 3 : 2) + _periods.Length;
        var guesses = new double[count];
        double unit = _bayesianOptions.UseAutomaticPriors ? _seriesScale : 1.0;
        guesses[0] = _bayesianOptions.UseAutomaticPriors ? _seriesScale : Math.Sqrt(Math.Max(_bayesianOptions.InitialObservationVariance, 0.0));
        guesses[1] = _bayesianOptions.LevelSmoothingPrior * unit;
        if (HasSlope) guesses[2] = _bayesianOptions.TrendSmoothingPrior * unit;
        for (int i = 0; i < _periods.Length; i++) guesses[(HasSlope ? 3 : 2) + i] = _bayesianOptions.SeasonalSmoothingPrior * unit;

        // The variances are put at the mode of their posterior. (They were never estimated: the filter ran once
        // with the priors as variances, summed the level twice, and predict returned the training values.)
        double floor = 1e-12 * (_seriesScale * _seriesScale + 1e-300);
        double NegativeLogPosterior(double[] logs)
        {
            var variances = new double[logs.Length];
            for (int i = 0; i < logs.Length; i++)
            {
                if (!(Math.Abs(logs[i]) < 80.0)) return double.PositiveInfinity;
                variances[i] = Math.Exp(logs[i]) + floor;
            }

            double likelihood = Filter(series, regressors, variances, null, out _, out _);
            double value = -(likelihood + LogPrior(variances, guesses));
            return double.IsNaN(value) ? double.PositiveInfinity : value;
        }

        var start = new double[count];
        var moves = new double[count];
        start[0] = Math.Log(Math.Max(0.5 * steps, floor) + floor);
        moves[0] = 2.0;
        for (int i = 1; i < count; i++)
        {
            start[i] = Math.Log(Math.Max(guesses[i] * guesses[i], floor) + floor);
            moves[i] = 2.0;
        }

        double[] best = HoltWintersEstimation.Minimize(
            NegativeLogPosterior, start, moves, Math.Max(1, _bayesianOptions.MaxIterations) * count,
            Math.Max(_bayesianOptions.ConvergenceTolerance, 0.0));
        _variances = best.Select(value => Math.Exp(value) + floor).ToArray();

        EstimateStates(series, regressors);

        ModelParameters = ArimaEstimation.ToVector<T>(_variances);
    }

    // The level, slope, seasonal effects and regression coefficients the current variances give at the end of training.
    private void EstimateStates(double[] series, double[][] regressors)
    {
        Filter(series, regressors, _variances, null, out double[] state, out double[][] covariance);
        int size = state.Length;
        _level = NumOps.FromDouble(state[0]);
        _trend = NumOps.FromDouble(HasSlope ? state[1] : 0.0);
        _observationVariance = NumOps.FromDouble(_variances[0]);
        _seasonalComponents = new List<Vector<T>>(_periods.Length);
        for (int i = 0; i < _periods.Length; i++)
        {
            var seasonal = new double[_periods[i] - 1];
            Array.Copy(state, SeasonalStart(i), seasonal, 0, seasonal.Length);
            _seasonalComponents.Add(ArimaEstimation.ToVector<T>(seasonal));
        }

        var coefficients = new double[regressors.Length];
        Array.Copy(state, size - regressors.Length, coefficients, 0, coefficients.Length);
        _regression = ArimaEstimation.ToVector<T>(coefficients);
        _stateCovariance = new Matrix<T>(size, size);
        for (int i = 0; i < size; i++) _stateCovariance.SetRow(i, ArimaEstimation.ToVector<T>(covariance[i]));
    }

    /// <summary>
    /// Recomputes the states for the restored variances, so the components the model reports are the ones it forecasts
    /// from.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_variances.Length > 0 && _trainingSeries.Length > 0)
        {
            EstimateStates(ArimaEstimation.ToDoubles(_trainingSeries), RegressorColumns(_trainingRegressors, timeAxis: false));
        }
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on a single input vector of external regressors.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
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
        ValidateFeatureRow(input);
        // One row: the time it asks about and the regressors at that time.
        return Predict(Matrix<T>.CreateFromVector(input))[0];
    }
}
