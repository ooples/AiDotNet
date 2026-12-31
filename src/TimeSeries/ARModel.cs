using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements an AR (AutoRegressive) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// The AR model is a time series forecasting method that uses the relationship between 
/// an observation and a number of lagged observations to predict future values.
/// </para>
/// 
/// <para>
/// For Beginners:
/// The AR (AutoRegressive) model is one of the simplest and most intuitive time series
/// forecasting methods. It's similar to how we naturally predict things in everyday life.
/// 
/// Think of it this way: If you want to guess tomorrow's temperature, you might look at today's
/// temperature. If it's hot today, it's likely to be hot tomorrow. That's essentially what an
/// AR model does - it uses past values to predict future values.
/// 
/// For example, if you want to predict today's stock price, an AR model might look at the 
/// prices from the last few days. If the stock has been trending upward, the model will likely
/// predict that it continues to rise.
/// 
/// The key parameter is the "AR order" (p), which determines how many past values to consider.
/// For example:
/// - AR(1): Only looks at the previous value (yesterday to predict today)
/// - AR(2): Looks at the previous two values (yesterday and the day before to predict today)
/// - AR(7): Looks at values from the past week to make predictions
/// 
/// Unlike more complex models like ARMA or ARIMA, the AR model only contains the autoregressive
/// component and doesn't account for moving average errors or trends that require differencing.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an AR(3) model for univariate time series forecasting
/// var options = new ARModelOptions&lt;double&gt; { AROrder = 3 };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ARModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193", Year = 1970, Authors = "George E. P. Box, Gwilym M. Jenkins")]
public partial class ARModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ARModel()
        : this(new ARModelOptions<T>())
    {
    }

    /// <summary>
    /// Coefficients for the autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These coefficients determine how much each past value influences the prediction.
    /// 
    /// For example, if you have an AR(2) model (looking at the past 2 values):
    /// - A coefficient of 0.7 for the first lag means yesterday's value has a strong influence
    /// - A coefficient of 0.2 for the second lag means the day before yesterday has a weaker influence
    /// 
    /// Larger coefficients mean stronger influence from that time period.
    /// These values are learned during training to best fit your historical data.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    // Intercept c of y[t] = c + δ·t + s[t mod m] + Σ φ_i y[t-i], fitted jointly with the AR coefficients by
    // least squares (statsmodels AutoReg with trend 'c' / 'ct' and seasonal dummies).
    // InputSized = true registers the fitted intercept for generated state persistence and cloning
    // without adding a slot to the flat AR coefficient parameter vector.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private T _intercept;

    /// <summary>
    /// The time series values from training, used for in-sample predictions via Predict(Matrix).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainedSeries;

    // The deterministic terms of the regression, δ (_trendSlope) and s (_seasonalEffects, s[0] = 0), with t counted
    // from the first training observation. With no trend and no seasonal pattern the intercept is the only one.
    private double _trendSlope;
    private double[] _seasonalEffects = Array.Empty<double>();

    // The mean of the training series in a file of release 0.237.1 or older, zero otherwise. Those fitted
    // y[t] - mean = Σ φ_i (y[t-i] - mean), which is the present equation with the intercept mean · (1 - Σ φ_i).
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private T _seriesMean;

    // The time index the training rows were labelled with (the first column of X), so Predict can tell which
    // time a row asks for.
    private bool _timeIndexKnown;
    private double _timeIndexStart;
    private double _timeIndexStep;

    /// <summary>
    /// The number of past observations to consider (the AR order).
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This determines how far back in time the model looks when considering past values.
    /// 
    /// For example:
    /// - AR order = 1: Only considers yesterday's value to predict today
    /// - AR order = 7: Considers values from the past week to predict today
    /// 
    /// Choosing the right AR order is important:
    /// - Too small: The model might miss important patterns
    /// - Too large: The model might overfit or become unnecessarily complex
    /// 
    /// The appropriate order often depends on the natural cycle of your data
    /// (daily, weekly, monthly, etc.).
    /// </remarks>
    private int _arOrder;

    /// <summary>
    /// Creates a new AR model with the specified options.
    /// </summary>
    /// <param name="options">Options for the AR model, including AR order and training parameters.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor creates a new AR model. You need to provide options to customize the model:
    /// 
    /// - AROrder: How many past values to consider (like using yesterday and the day before to predict today)
    /// 
    /// Choosing good values for these options depends on your specific data and requirements.
    /// </remarks>
    public ARModel(ARModelOptions<T> options) : base(options)
    {
        _arOrder = options.AROrder;
        _arCoefficients = Vector<T>.Empty();
        _trainedSeries = Vector<T>.Empty();
        _intercept = NumOps.Zero;
        _seriesMean = NumOps.Zero;
    }

    /// <summary>Clears what a file of release 0.237.1 or older does not hold, so that nothing of an earlier fit stays.</summary>
    private protected override void ClearStateBeforeRestore()
    {
        _intercept = NumOps.Zero;
        _seriesMean = NumOps.Zero;
        _trendSlope = 0.0;
        _seasonalEffects = Array.Empty<double>();
        _timeIndexKnown = false;
    }

    /// <summary>Turns the series mean of a file of release 0.237.1 or older into the intercept; nothing is ever missing.</summary>
    private protected override string? MissingFittedState()
    {
        double mean = NumOps.ToDouble(_seriesMean);
        if (mean != 0.0)
        {
            _intercept = NumOps.FromDouble(mean * (1.0 - ArimaEstimation.ToDoubles(_arCoefficients).Sum()));
            _seriesMean = NumOps.Zero;
        }

        return null;
    }

    /// <summary>
    /// Makes predictions using the trained AR model.
    /// </summary>
    /// <param name="input">Input matrix for prediction (typically just time indices for future periods).</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method uses the trained AR model to forecast future values.
    /// 
    /// For each time point in the input, it calls the prediction helper method to generate
    /// a forecast based on the AR component (effect of past values).
    /// 
    /// The result is a vector of predicted values, one for each time point in the input.
    /// 
    /// Note: For pure time series forecasting, the input parameter might just indicate
    /// how many future periods to predict, and the actual values used will be from the
    /// training data or previous predictions.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_trainedSeries.Length == 0)
        {
            throw new InvalidOperationException(
                "Model has not been trained. Call Train() before Predict().");
        }

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        var series = _trainedSeries;
        int n = series.Length;
        int[] positions = ArimaEstimation.ResolvePositions(
            ArimaEstimation.FirstColumn(input), input.Rows, _timeIndexKnown, _timeIndexStart, _timeIndexStep, n);

        // One forecast path covers every row past the end of training.
        int furthest = -1;
        bool needsMean = false;
        int effectiveOrder = Math.Min(_arOrder, _arCoefficients.Length);
        for (int i = 0; i < positions.Length; i++)
        {
            int pos = positions[i];
            if (pos > furthest) furthest = pos;
            if (pos < effectiveOrder) needsMean = true;
        }

        Vector<T>? forecast = furthest >= n ? Forecast(series, ArimaEstimation.EnsureHorizon((long)furthest - n + 1)) : null;

        double[]? phi = null;
        (double Level, double Slope, double[] Seasonal) mean = default;
        if (needsMean)
        {
            phi = ArimaEstimation.ToDoubles(_arCoefficients);
            mean = MeanPath(_intercept, _trendSlope, _seasonalEffects, phi);
        }

        var predictions = new Vector<T>(positions.Length);
        if (series is Vector<double> dSeries && _arCoefficients is Vector<double> dCoeffs && predictions is Vector<double> dPreds)
        {
            var seriesSpan = dSeries.AsSpan();
            var coeffSpan = dCoeffs.AsSpan();
            var predSpan = dPreds.AsWritableSpan();
            ReadOnlySpan<double> forecastSpan = forecast is Vector<double> dForecast ? dForecast.AsSpan() : ReadOnlySpan<double>.Empty;
            double interceptVal = NumOps.ToDouble(_intercept);
            int period = _seasonalEffects.Length;

            for (int i = 0; i < positions.Length; i++)
            {
                int position = positions[i];
                if (position >= n && forecast is not null)
                {
                    predSpan[i] = forecastSpan[position - n];
                    continue;
                }

                int availableHistory = Math.Min(effectiveOrder, position);
                double pred = interceptVal + _trendSlope * position;
                if (period > 0) pred += _seasonalEffects[((position % period) + period) % period];
                for (int k = 0; k < availableHistory; k++)
                {
                    pred += coeffSpan[k] * seriesSpan[position - 1 - k];
                }
                if (availableHistory < effectiveOrder && phi is not null)
                {
                    for (int lag = availableHistory + 1; lag <= effectiveOrder; lag++)
                        pred += phi[lag - 1] * TermsAt(mean, position - lag);
                }
                predSpan[i] = pred;
            }
            return predictions;
        }

        if (series is Vector<float> fSeries && _arCoefficients is Vector<float> fCoeffs && predictions is Vector<float> fPreds)
        {
            var seriesSpan = fSeries.AsSpan();
            var coeffSpan = fCoeffs.AsSpan();
            var predSpan = fPreds.AsWritableSpan();
            ReadOnlySpan<float> forecastSpan = forecast is Vector<float> fForecast ? fForecast.AsSpan() : ReadOnlySpan<float>.Empty;
            double interceptVal = NumOps.ToDouble(_intercept);
            int period = _seasonalEffects.Length;

            for (int i = 0; i < positions.Length; i++)
            {
                int position = positions[i];
                if (position >= n && forecast is not null)
                {
                    predSpan[i] = forecastSpan[position - n];
                    continue;
                }

                int availableHistory = Math.Min(effectiveOrder, position);
                double pred = interceptVal + _trendSlope * position;
                if (period > 0) pred += _seasonalEffects[((position % period) + period) % period];
                float dot = 0f;
                for (int k = 0; k < availableHistory; k++)
                {
                    dot += coeffSpan[k] * seriesSpan[position - 1 - k];
                }
                pred += dot;
                if (availableHistory < effectiveOrder && phi is not null)
                {
                    for (int lag = availableHistory + 1; lag <= effectiveOrder; lag++)
                        pred += phi[lag - 1] * TermsAt(mean, position - lag);
                }
                predSpan[i] = (float)pred;
            }
            return predictions;
        }

        var predOutSpan = predictions.AsWritableSpan();
        var forecastInSpan = forecast is not null ? forecast.AsSpan() : ReadOnlySpan<T>.Empty;
        for (int i = 0; i < positions.Length; i++)
        {
            int position = positions[i];
            // Inside training: the one-step prediction from the observations before that time, never the
            // observation itself. Past it: that many steps ahead.
            predOutSpan[i] = position < n || forecast is null
                ? PredictAtIndex(series, position, 0, phi, mean)
                : forecastInSpan[position - n];
        }

        return predictions;
    }

    /// <summary>
    /// Helper method that predicts a single value at a specific time point.
    /// </summary>
    /// <param name="y">Vector of time series values.</param>
    /// <param name="t">The time index to predict.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates a single prediction for a specific time point.
    /// 
    /// The prediction uses the AR component, which is the effect of past values.
    /// For example, if yesterday's temperature was high, today's might also be high.
    /// 
    /// The prediction is calculated as:
    /// prediction = (coefficient1 × value1) + (coefficient2 × value2) + ... + (coefficientp × valuep)
    /// 
    /// Where:
    /// - coefficientn is the importance of each past value
    /// - valuen is the actual value at that past time point
    /// 
    /// The method handles cases where we don't have enough history (e.g., at the beginning
    /// of the series) by only using the available information.
    /// </remarks>
    private T PredictAtIndex(Vector<T> y, int t, int timeOffset, double[]? cachedPhi = null, (double Level, double Slope, double[] Seasonal) cachedMean = default)
    {
        // ŷ[t] = c + δ·t + s[t mod m] + Σ φ_i y[t-i] (statsmodels AutoReg). A lag before the start of the history
        // takes the process mean at that time, so with no history at all the prediction is the mean itself.
        int effectiveOrder = Math.Min(_arOrder, _arCoefficients.Length);
        int availableHistory = Math.Min(effectiveOrder, t);
        int time = t + timeOffset;
        T prediction = NumOps.FromDouble(DeterministicAt(time));
        if (availableHistory > 0)
        {
            // Past values y[t-1], ..., y[t-availableHistory] (most recent first)
            Vector<T> pastVector = TimeSeriesEngineOps<T>.Reverse(y.GetSubVector(t - availableHistory, availableHistory));
            Vector<T> coeffSlice = availableHistory < _arCoefficients.Length
                ? _arCoefficients.Slice(0, availableHistory)
                : _arCoefficients;
            prediction = NumOps.Add(prediction, Engine.DotProduct(coeffSlice, pastVector));
        }

        if (availableHistory < effectiveOrder)
        {
            double[] phi = cachedPhi ?? ArimaEstimation.ToDoubles(_arCoefficients);
            var mean = cachedPhi is not null ? cachedMean : MeanPath(_intercept, _trendSlope, _seasonalEffects, phi);
            double missing = 0.0;
            for (int i = availableHistory + 1; i <= effectiveOrder; i++) missing += phi[i - 1] * TermsAt(mean, time - i);
            prediction = NumOps.Add(prediction, NumOps.FromDouble(missing));
        }

        return prediction;
    }

    // The deterministic part of the regression, c + δ·t + s[t mod m], at absolute time t.
    private double DeterministicAt(int time) =>
        TermsAt((NumOps.ToDouble(_intercept), _trendSlope, _seasonalEffects), time);

    private static double TermsAt((double Level, double Slope, double[] Seasonal) terms, int time)
    {
        double value = terms.Level + terms.Slope * time;
        int period = terms.Seasonal.Length;
        if (period > 0) value += terms.Seasonal[((time % period) + period) % period];
        return value;
    }

    // The process mean m(t) = a + b·t + q[t mod m] of y[t] = d(t) + Σ φ_i y[t-i]: the solution of
    // m(t) - Σ φ_i m(t-i) = d(t), found by least squares over enough times to fix every term.
    private (double Level, double Slope, double[] Seasonal) MeanPath(
        T intercept, double slope, double[] seasonal, double[] phi)
    {
        var regression = (NumOps.ToDouble(intercept), slope, seasonal);
        return FitTerms(seasonal.Length, slope != 0.0, phi, t => TermsAt(regression, t));
    }

    // Least squares of f(t) on the deterministic terms (constant, optionally t, a dummy per phase after the first),
    // each passed through the AR filter g(t) - Σ φ_i g(t-i) when φ is given.
    private static (double Level, double Slope, double[] Seasonal) FitTerms(
        int period, bool trend, double[] phi, Func<int, double> target)
    {
        int count = Math.Max(2 * Math.Max(period, 1), 2) + phi.Length + 2;
        var times = Enumerable.Range(0, count).ToArray();
        double[][] columns = TermColumns(times, true, trend, period, phi);
        double[] beta = ArimaEstimation.LeastSquares(columns, times.Select(target).ToArray());
        return Terms(beta, true, trend, period);
    }

    // The deterministic regressors at the given times, optionally filtered by φ.
    private static double[][] TermColumns(int[] times, bool level, bool trend, int period, double[] phi)
    {
        var bases = new List<Func<int, double>>();
        if (level) bases.Add(_ => 1.0);
        if (trend) bases.Add(t => t);
        for (int phase = 1; phase < period; phase++)
        {
            int k = phase;
            bases.Add(t => ((t % period) + period) % period == k ? 1.0 : 0.0);
        }

        return bases.Select(basis => times.Select(t =>
        {
            double value = basis(t);
            for (int i = 1; i <= phi.Length; i++) value -= phi[i - 1] * basis(t - i);
            return value;
        }).ToArray()).ToArray();
    }

    // Reads (constant, slope, seasonal) back out of a coefficient vector laid out as TermColumns lays it out.
    private static (double Level, double Slope, double[] Seasonal) Terms(double[] beta, bool level, bool trend, int period)
    {
        int index = 0;
        double constant = level ? beta[index++] : 0.0;
        double slope = trend ? beta[index++] : 0.0;
        var seasonal = new double[period];
        for (int phase = 1; phase < period; phase++) seasonal[phase] = beta[index++];
        return (constant, slope, seasonal);
    }

    // A history as long as the training series (or longer) starts where training started. A shorter one is taken
    // to be the most recent observations, ending where training ended. Only a trend or a seasonal pattern makes
    // the difference matter.
    private int TimeOffsetOf(int historyLength) =>
        historyLength >= _trainedSeries.Length ? 0 : _trainedSeries.Length - historyLength;

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Feature matrix for testing.</param>
    /// <param name="yTest">Actual target values for testing.</param>
    /// <returns>A dictionary of evaluation metrics (MSE, RMSE, MAE, MAPE).</returns>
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
    /// This protected method saves the model's internal state to a file or stream.
    /// 
    /// Serialization allows you to:
    /// 1. Save a trained model to disk
    /// 2. Load it later without having to retrain
    /// 3. Share the model with others
    /// 
    /// The method saves the essential components of the model:
    /// - The AR order (how many coefficients)
    /// - The AR coefficients (how past values affect predictions)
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
    /// The method loads:
    /// - The AR order (how many coefficients)
    /// - The AR coefficients (how past values affect predictions)
    /// 
    /// After deserialization, the model is ready to make predictions as if it had just been trained.
    /// </remarks>


    /// <summary>
    /// Creates a new instance of the AR model with the same options.
    /// </summary>
    /// <returns>A new instance of the AR model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new, uninitialized instance of the AR model with the same configuration options.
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
        return new ARModel<T>((ARModelOptions<T>)Options);
    }

    /// <summary>
    /// Gets metadata about the trained model, including its type, coefficients, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides comprehensive information about the model, including its type, parameters, coefficients,
    /// and serialized state. This metadata can be used for model inspection, selection, or persistence.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns a complete description of your trained model.
    /// 
    /// The metadata includes:
    /// - The type of model (AR in this case)
    /// - The trained coefficients that determine predictions
    /// - The configuration options you specified when creating the model
    /// - A serialized version of the entire model that can be saved
    /// 
    /// This is useful for:
    /// - Comparing different models to choose the best one
    /// - Documenting what model was used for a particular analysis
    /// - Saving model details for future reference
    /// 
    /// Think of it like creating a detailed ID card for your model that contains
    /// all the important information about how it works and was configured.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var arOptions = (ARModelOptions<T>)Options;
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include the actual model state variables
                { "ARCoefficients", _arCoefficients },
            
                // Include model configuration as well
                { "AROrder", arOptions.AROrder }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
        return metadata;
    }

    /// <summary>
    /// Predicts future values based on a history of time series data.
    /// </summary>
    /// <param name="history">The historical time series data.</param>
    /// <param name="horizon">The number of future periods to predict.</param>
    /// <returns>A vector of predicted values for future periods.</returns>
    /// <remarks>
    /// <para>
    /// This method generates forecasts for future time periods based on the trained model and historical data.
    /// It uses a rolling prediction approach where each prediction becomes part of the history for subsequent predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method forecasts future values based on past data.
    /// 
    /// Given:
    /// - A series of past observations (the "history")
    /// - The number of future periods to predict (the "horizon")
    /// 
    /// This method:
    /// 1. Uses the model to predict the next value after the history
    /// 2. Adds that prediction to the extended history
    /// 3. Uses the extended history to predict the next value
    /// 4. Repeats until it has made predictions for the entire horizon
    /// 
    /// For example, if you have sales data for Jan-Jun and want to predict Jul-Sep (horizon=3),
    /// this method will predict Jul, then use Jan-Jul to predict Aug, then use Jan-Aug to predict Sep.
    /// 
    /// This approach is common in time series forecasting as it allows each prediction to build on previous predictions.
    /// </para>
    /// </remarks>
    public override Vector<T> Forecast(Vector<T> history, int horizon)
    {
        if (horizon <= 0)
        {
            throw new ArgumentException("Forecast horizon must be greater than zero.", nameof(horizon));
        }

        if (_arCoefficients.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before making forecasts.");
        }

        int effectiveOrder = Math.Min(_arOrder, _arCoefficients.Length);
        int timeOffset = TimeOffsetOf(history.Length);
        int keepHistory = Math.Min(history.Length, effectiveOrder);
        double[]? phi = null;
        (double Level, double Slope, double[] Seasonal) mean = default;
        if (history.Length < effectiveOrder)
        {
            phi = ArimaEstimation.ToDoubles(_arCoefficients);
            mean = MeanPath(_intercept, _trendSlope, _seasonalEffects, phi);
        }

        if (history is Vector<double> dHist && _arCoefficients is Vector<double> dCoeffs)
        {
            var histSpan = dHist.AsSpan();
            var coeffSpan = dCoeffs.AsSpan();
            double interceptVal = NumOps.ToDouble(_intercept);
            int period = _seasonalEffects.Length;

            var buf = new double[keepHistory + horizon];
            if (keepHistory > 0)
            {
                histSpan.Slice(history.Length - keepHistory, keepHistory).CopyTo(buf);
            }

            for (int h = 0; h < horizon; h++)
            {
                int bufIdx = keepHistory + h;
                int t = history.Length + h;
                int time = t + timeOffset;
                int availableHistory = Math.Min(effectiveOrder, t);
                double pred = interceptVal + _trendSlope * time;
                if (period > 0) pred += _seasonalEffects[((time % period) + period) % period];
                for (int k = 0; k < availableHistory; k++)
                {
                    pred += coeffSpan[k] * buf[bufIdx - 1 - k];
                }
                if (availableHistory < effectiveOrder && phi is not null)
                {
                    for (int lag = availableHistory + 1; lag <= effectiveOrder; lag++)
                        pred += phi[lag - 1] * TermsAt(mean, time - lag);
                }
                buf[bufIdx] = pred;
            }

            var result = new double[horizon];
            Array.Copy(buf, keepHistory, result, 0, horizon);
            return (Vector<T>)(object)new Vector<double>(result);
        }

        if (history is Vector<float> fHist && _arCoefficients is Vector<float> fCoeffs)
        {
            var histSpan = fHist.AsSpan();
            var coeffSpan = fCoeffs.AsSpan();
            double interceptVal = NumOps.ToDouble(_intercept);
            int period = _seasonalEffects.Length;

            var buf = new float[keepHistory + horizon];
            if (keepHistory > 0)
            {
                histSpan.Slice(history.Length - keepHistory, keepHistory).CopyTo(buf);
            }

            for (int h = 0; h < horizon; h++)
            {
                int bufIdx = keepHistory + h;
                int t = history.Length + h;
                int time = t + timeOffset;
                int availableHistory = Math.Min(effectiveOrder, t);
                double pred = interceptVal + _trendSlope * time;
                if (period > 0) pred += _seasonalEffects[((time % period) + period) % period];
                float dot = 0f;
                for (int k = 0; k < availableHistory; k++)
                {
                    dot += coeffSpan[k] * buf[bufIdx - 1 - k];
                }
                pred += dot;
                if (availableHistory < effectiveOrder && phi is not null)
                {
                    for (int lag = availableHistory + 1; lag <= effectiveOrder; lag++)
                        pred += phi[lag - 1] * TermsAt(mean, time - lag);
                }
                buf[bufIdx] = (float)pred;
            }

            var result = new float[horizon];
            Array.Copy(buf, keepHistory, result, 0, horizon);
            return (Vector<T>)(object)new Vector<float>(result);
        }

        // Create an extended history that will include predictions
        Vector<T> extendedHistory = new Vector<T>(history.Length + horizon);
        for (int i = 0; i < history.Length; i++)
        {
            extendedHistory[i] = history[i];
        }

        // Generate predictions one by one
        for (int t = history.Length; t < extendedHistory.Length; t++)
        {
            extendedHistory[t] = PredictAtIndex(extendedHistory, t, timeOffset, phi, mean);
        }

        // Extract just the forecasted values
        Vector<T> forecast = new Vector<T>(horizon);
        for (int i = 0; i < horizon; i++)
        {
            forecast[i] = extendedHistory[history.Length + i];
        }

        return forecast;
    }

    /// <summary>
    /// Returns a string representation of the AR model.
    /// </summary>
    /// <returns>A string describing the model and its parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a human-readable description of the AR model, including its order and coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method gives you a text description of your model.
    /// 
    /// The returned string includes:
    /// - The type of model (AR)
    /// - The AR order (how many past values the model uses)
    /// - The actual coefficient values (if the model has been trained)
    /// 
    /// This is useful for printing or logging model details, or for quickly seeing
    /// the structure of the model without examining all its properties individually.
    /// </para>
    /// </remarks>
    public override string ToString()
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"AR({_arOrder}) Model");

        if (_arCoefficients.Length > 0)
        {
            sb.AppendLine("AR Coefficients:");
            foreach (var line in TimeSeriesEngineOps<T>.FormatCoefficients(_arCoefficients, "AR"))
            {
                sb.AppendLine(line);
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Resets the model to its untrained state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears the trained coefficients, effectively resetting the model to its initial state.
    /// </para>
    /// <para><b>For Beginners:</b> This method erases all the learned patterns from your model.
    /// 
    /// After calling this method:
    /// - All coefficients are cleared
    /// - The model behaves as if it was never trained
    /// - You would need to train it again before making predictions
    /// 
    /// This is useful when you want to:
    /// - Experiment with different training data on the same model
    /// - Retrain a model from scratch with new parameters
    /// - Reset a model that might have been trained incorrectly
    /// 
    /// Think of it like erasing a whiteboard so you can start fresh with new calculations.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        _arCoefficients = Vector<T>.Empty();
        _trainedSeries = Vector<T>.Empty();
        _intercept = NumOps.Zero;
        _trendSlope = 0.0;
        _seasonalEffects = Array.Empty<double>();
        _timeIndexKnown = false;
        _timeIndexStart = 0.0;
        _timeIndexStep = 0.0;
    }

    /// <summary>
    /// Implements the core training algorithm for the AR model.
    /// </summary>
    /// <param name="x">Feature matrix (typically just time indices for AR models).</param>
    /// <param name="y">Target vector (the time series values to be modeled).</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process, handling coefficient
    /// initialization, gradient calculation, and parameter updates.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method provides a high-level interface, this method does the actual work:
    /// 1. Initializes the model coefficients for each past time period
    /// 2. Calculates prediction errors with the current model
    /// 3. Determines how to adjust coefficients to improve predictions
    /// 4. Updates the coefficients accordingly
    /// 5. Repeats until the improvements become very small
    /// 
    /// Think of it as the detailed step-by-step recipe that the chef follows when you order a meal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Store defensive copy of training series for in-sample predictions via Predict(Matrix<T>)
        _trainedSeries = y.Clone();
        _timeIndexKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeIndexStart, out _timeIndexStep);

        // y[t] = c + δ·t + s[t mod m] + Σ φ_i y[t-i], all terms fitted together by least squares as statsmodels
        // AutoReg does; which deterministic terms enter is chosen by ChooseFit.
        var arOptions = (ARModelOptions<T>)Options;
        double[] series = ArimaEstimation.ToDoubles(y);
        var fit = ChooseFit(series, arOptions);
        _intercept = NumOps.FromDouble(fit.Terms.Level);
        _trendSlope = fit.Terms.Slope;
        _seasonalEffects = fit.Terms.Seasonal;
        _arCoefficients = ArimaEstimation.ToVector<T>(fit.Phi);

        // Store learned coefficients as ModelParameters for GetParameters() / serialization
        ModelParameters = _arCoefficients.GetSubVector(0, _arOrder);
    }

    /// <summary>
    /// Chooses the deterministic terms and fits them with the autoregression. A configured trend is used as given;
    /// on Auto, and for the seasonal pattern, each candidate is fitted and the one with the lowest BIC is kept, so a
    /// trend or a seasonal level is added only when it explains more than it costs.
    /// </summary>
    private ((double Level, double Slope, double[] Seasonal) Terms, double[] Phi) ChooseFit(
        double[] series, ARModelOptions<T> options)
    {
        int n = series.Length;
        if (options.Trend == AutoRegressiveTrend.None)
        {
            return JointFit(series, false, false, 0).Fit;
        }

        int period = options.SeasonalPeriod >= 2
            ? options.SeasonalPeriod
            : options.AutoDetectSeasonality ? ArimaEstimation.DetectSeasonalPeriod(series) : 0;

        // A seasonal level per phase needs at least two full cycles to be more than a copy of the data.
        bool seasonalPossible = period >= 2 && n >= 2L * period + _arOrder + 2;
        var trends = options.Trend switch
        {
            AutoRegressiveTrend.Constant => new[] { false },
            AutoRegressiveTrend.ConstantAndLinear => new[] { true },
            // A trend cannot be told from noise on a handful of points.
            _ => n >= 10 + _arOrder ? new[] { false, true } : new[] { false },
        };

        ((double Level, double Slope, double[] Seasonal) Terms, double[] Phi) best = default;
        double bestScore = double.NaN;
        foreach (bool seasonal in seasonalPossible ? new[] { false, true } : new[] { false })
        {
            foreach (bool trend in trends)
            {
                var candidate = JointFit(series, true, trend, seasonal ? period : 0);
                if (double.IsNaN(bestScore) || candidate.Bic < bestScore)
                {
                    bestScore = candidate.Bic;
                    best = candidate.Fit;
                }
            }
        }

        return best;
    }

    /// <summary>
    /// Conditional least squares of y[t] on the deterministic terms and y[t-1..t-p] for t = p..n-1, as
    /// statsmodels AutoReg fits. A rank-deficient design (a constant series) takes the minimum-norm solution, as
    /// statsmodels' pinv does. The coefficients are kept as fitted when they are not stationary, as AutoReg
    /// (statsmodels.tsa.ar_model.AutoReg.fit) and R's ar.ols keep them: a growing series such as real GDP has a
    /// coefficient just above 1, and shrinking it to 0.95 sent the forecast back towards values long past. Too few rows
    /// for the regression fall back to fitting the terms first and the autoregression on what they leave.
    /// </summary>
    private (((double Level, double Slope, double[] Seasonal) Terms, double[] Phi) Fit, double Bic) JointFit(
        double[] series, bool level, bool trend, int period)
    {
        int n = series.Length;
        int p = _arOrder;
        int rows = n - p;
        int termCount = (level ? 1 : 0) + (trend ? 1 : 0) + Math.Max(0, period - 1);
        if (rows < termCount + p)
        {
            return (TwoStepFit(series, level, trend, period), double.PositiveInfinity);
        }

        var times = Enumerable.Range(p, rows).ToArray();
        var columns = TermColumns(times, level, trend, period, Array.Empty<double>()).ToList();
        for (int i = 1; i <= p; i++)
        {
            int lag = i;
            columns.Add(times.Select(t => series[t - lag]).ToArray());
        }

        double[] target = times.Select(t => series[t]).ToArray();
        double[] beta = SolveMinimumNorm(columns, target);
        double[] phi = beta.Skip(termCount).ToArray();
        var terms = Terms(beta, level, trend, period);

        double sumSquares = 0.0;
        foreach (int t in times)
        {
            double fitted = TermsAt(terms, t);
            for (int i = 1; i <= p; i++) fitted += phi[i - 1] * series[t - i];
            sumSquares += (series[t] - fitted) * (series[t] - fitted);
        }

        // A perfect fit has no residual variance to compare; the floor leaves the choice to the parameter count.
        double variance = Math.Max(sumSquares / rows, 1e-300);
        return ((terms, phi), rows * Math.Log(variance) + (termCount + p) * Math.Log(rows));
    }

    // Least squares by QR, or the minimum-norm solution by SVD when the design is rank deficient.
    private static double[] SolveMinimumNorm(List<double[]> columns, double[] target)
    {
        var design = Matrix<double>.FromColumnVectors(columns.Select(column => new Vector<double>(column)));
        var rhs = new Vector<double>(target);
        try
        {
            return MatrixSolutionHelper.SolveLinearSystem(design, rhs, MatrixDecompositionType.Qr).ToArray();
        }
        catch (AiDotNet.Exceptions.MatrixFactorizationException)
        {
            return new SvdDecomposition<double>(design).Solve(rhs).ToArray();
        }
    }

    // Terms by least squares on the whole series, the autoregression on the deviations from them, then the
    // terms rewritten in regression form, d(t) = m(t) - Σ φ_i m(t-i).
    private ((double Level, double Slope, double[] Seasonal) Terms, double[] Phi) TwoStepFit(
        double[] series, bool level, bool trend, int period)
    {
        int n = series.Length;
        var allTimes = Enumerable.Range(0, n).ToArray();
        var mean = level || trend || period > 1
            ? Terms(ArimaEstimation.LeastSquares(TermColumns(allTimes, level, trend, period, Array.Empty<double>()), series), level, trend, period)
            : (0.0, 0.0, new double[period]);
        var deviations = ArimaEstimation.ToVector<T>(allTimes.Select(t => series[t] - TermsAt(mean, t)).ToArray());
        double[] phi = ArimaEstimation.ToDoubles(TimeSeriesHelper<T>.EstimateARCoefficients(deviations, _arOrder, MatrixDecompositionType.Qr));
        if (!level && !trend && period <= 1)
        {
            return ((0.0, 0.0, new double[period]), phi);
        }

        return (FitTerms(period, trend, Array.Empty<double>(), t =>
        {
            double value = TermsAt(mean, t);
            for (int i = 1; i <= phi.Length; i++) value -= phi[i - 1] * TermsAt(mean, t - i);
            return value;
        }), phi);
    }

    /// <summary>
    /// Predicts a single value based on a single input vector.
    /// </summary>
    /// <param name="input">The observed history, oldest first, at least AROrder values: the value after its last one is predicted. A history shorter than the training series is taken to end where training ended (its next value is at the training length), and one at least as long is taken to start at time zero (its next value is at <c>input.Length</c>); the trend and seasonal terms are evaluated at that time.</param>
    /// <returns>The predicted value for that time point.</returns>
    /// <remarks>
    /// <para>
    /// This method provides a convenient way to get a prediction for a single time point without
    /// having to create a matrix with a single row.
    /// </para>
    /// <para><b>For Beginners:</b> This is a shortcut for getting just one prediction.
    /// 
    /// Instead of providing a table of inputs for multiple time periods, you can provide
    /// just one set of inputs and get back a single prediction.
    /// 
    /// For AR models, the input typically represents a sequence of past values. This method
    /// looks at those past values and predicts what the next value will be, based on the
    /// patterns the model learned during training.
    /// 
    /// Under the hood, it:
    /// 1. Takes your single input vector
    /// 2. Creates a small table with just one row
    /// 3. Gets a prediction using the main prediction engine
    /// 4. Returns that single prediction to you
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (input.Length < _arOrder)
        {
            throw new ArgumentException(
                $"Input vector must contain at least {_arOrder} elements for an AR({_arOrder}) model.",
                nameof(input));
        }

        // Interpret the input as the complete history up to the current time
        // and predict the next value using the vectorized helper
        return PredictAtIndex(input, input.Length, TimeOffsetOf(input.Length));
    }
}
