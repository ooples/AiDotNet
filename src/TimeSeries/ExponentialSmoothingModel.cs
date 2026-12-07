using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Represents a model that implements exponential smoothing for time series forecasting.
/// </summary>
/// <remarks>
/// <para>
/// Exponential smoothing is a time series forecasting method that assigns exponentially decreasing weights
/// to past observations, giving more importance to recent data while still considering older observations.
/// This model supports simple, double (with trend), and triple (with trend and seasonality) exponential smoothing.
/// </para>
/// <para><b>For Beginners:</b> Exponential smoothing helps predict future values based on past data.
/// 
/// Think of it like predicting tomorrow's weather:
/// - Recent weather (yesterday, today) is more important than weather from weeks ago
/// - You can identify trends (getting warmer over time)
/// - You can account for seasons (summer is usually warmer than winter)
/// 
/// For example, if you're forecasting daily sales:
/// - Simple smoothing: Uses a weighted average of past values, giving more weight to recent sales
/// - Double smoothing: Also captures if sales are trending up or down
/// - Triple smoothing: Adds seasonal patterns (e.g., higher sales on weekends)
/// 
/// Exponential smoothing is called "exponential" because the weight given to older data
/// decreases exponentially as the data gets older.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a Holt-Winters exponential smoothing model for seasonal data
/// var options = new ExponentialSmoothingOptions&lt;double&gt;
/// {
///     SeasonalPeriod = 12
/// };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ExponentialSmoothingModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting Methods and Applications", "https://doi.org/10.1002/9781118619193", Year = 1998, Authors = "Spyros Makridakis, Steven C. Wheelwright, Rob J. Hyndman")]
public partial class ExponentialSmoothingModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ExponentialSmoothingModel()
        : this(new ExponentialSmoothingOptions<T>())
    {
    }

    /// <summary>
    /// The smoothing factor for the level component (alpha).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Alpha controls how much weight is given to recent observations versus historical level values.
    /// Values range from 0 to 1, where higher values give more weight to recent observations.
    /// </para>
    /// <para><b>For Beginners:</b> Think of alpha as a "sensitivity dial" for your forecast.
    /// 
    /// - A high alpha (close to 1) means the model responds quickly to changes in your data.
    ///   It's like saying "what happened yesterday matters a lot more than what happened last month."
    /// 
    /// - A low alpha (close to 0) makes the model more stable and less reactive to sudden changes.
    ///   It's like saying "let's look at the long-term average and not overreact to yesterday's data."
    /// 
    /// For example, if you're forecasting ice cream sales:
    /// - High alpha (0.9): If yesterday was unusually hot and sales spiked, your forecast will predict high sales today too
    /// - Low alpha (0.1): Even if yesterday was unusually hot, your forecast will only adjust slightly upward
    /// </para>
    /// </remarks>
    private T _alpha; // Smoothing factor for level

    /// <summary>
    /// The smoothing factor for the trend component (beta).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Beta controls how much weight is given to recent trend changes versus historical trend values.
    /// This is only used when trend analysis is enabled in the model options.
    /// Values range from 0 to 1, where higher values make the trend more responsive to recent changes.
    /// </para>
    /// <para><b>For Beginners:</b> Beta controls how quickly your model adapts to changing trends.
    /// 
    /// - A high beta (close to 1) means the model quickly adjusts its trend estimates when the data direction changes.
    ///   For example, if sales have been growing by 5 units per day but suddenly start growing by 10 units per day,
    ///   the model will quickly adjust to the new growth rate.
    /// 
    /// - A low beta (close to 0) means the model is slower to adjust its trend estimates.
    ///   It will hold onto the established trend and only gradually change if new data consistently shows a different trend.
    /// 
    /// Think of it like steering a ship:
    /// - High beta: Responsive steering that quickly changes direction
    /// - Low beta: Steady steering that maintains course with only gradual adjustments
    /// </para>
    /// </remarks>
    private T _beta;  // Smoothing factor for trend (if applicable)

    /// <summary>
    /// The smoothing factor for the seasonal component (gamma).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gamma controls how much weight is given to recent seasonal observations versus historical seasonal patterns.
    /// This is only used when seasonal analysis is enabled in the model options.
    /// Values range from 0 to 1, where higher values make the seasonal pattern more responsive to recent observations.
    /// </para>
    /// <para><b>For Beginners:</b> Gamma determines how quickly your model updates its understanding of seasonal patterns.
    /// 
    /// - A high gamma (close to 1) means the model quickly adjusts its seasonal estimates based on recent observations.
    ///   If this December's holiday sales are much higher than previous Decembers, the model will quickly adapt.
    /// 
    /// - A low gamma (close to 0) means the model sticks more closely to established seasonal patterns.
    ///   It assumes that this December will be similar to previous Decembers, even if early sales figures suggest otherwise.
    /// 
    /// For example, in retail sales forecasting:
    /// - High gamma: "This holiday season seems different from past years, let's adjust our expectations"
    /// - Low gamma: "Holiday patterns are pretty consistent year to year, let's not overreact to early signals"
    /// </para>
    /// </remarks>
    private T _gamma; // Smoothing factor for seasonality (if applicable)

    /// <summary>
    /// The initial values for level, trend, and seasonal components.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector stores the starting values for the exponential smoothing algorithm:
    /// - Index 0: Initial level value
    /// - Index 1: Initial trend value (if trend is enabled)
    /// - Index 2 and above: Initial seasonal factors (if seasonality is enabled)
    /// 
    /// These values are estimated from the training data and provide the foundation for the forecasting process.
    /// </para>
    /// <para><b>For Beginners:</b> These are the starting points for your forecasting model.
    /// 
    /// Think of these as the "first day" values that the model needs to get started:
    /// 
    /// - Initial level: The baseline value of your time series (like average daily sales)
    /// - Initial trend: How much your values are typically increasing or decreasing per period
    /// - Initial seasonal factors: How each season typically differs from the average
    /// 
    /// For example, if forecasting monthly ice cream sales, your initial values might include:
    /// - A base level of 1000 sales per month
    /// - An upward trend of +50 sales per month
    /// - Seasonal factors showing summer months at 150% of average and winter months at 50% of average
    /// 
    /// The model uses these as starting points and then updates them as it processes more data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _initialValues;

    /// <summary>
    /// The level value at the end of training, used as the starting point for forecasting.
    /// </summary>
    private T _trainedLevel;

    /// <summary>
    /// The trend value at the end of training, used as the starting point for forecasting.
    /// </summary>
    private T _trainedTrend;

    /// <summary>
    /// The seasonal factors at the end of training, used as the starting point for forecasting.
    /// </summary>
    private Vector<T> _trainedSeasonalFactors;
    [Buffer]
    private Vector<T> _fittedValues = Vector<T>.Empty();

    /// <summary>
    /// The number of observations seen during training, used to correctly align
    /// the seasonal index when forecasting.
    /// </summary>
    private int _trainingLength;

    /// <summary>
    /// Gets the typed options for this model, providing access to ExponentialSmoothing-specific settings.
    /// </summary>
    private ExponentialSmoothingOptions<T> EsOptions => (ExponentialSmoothingOptions<T>)Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="ExponentialSmoothingModel{T}"/> class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the exponential smoothing model.</param>
    /// <remarks>
    /// <para>
    /// This constructor initializes the exponential smoothing model with the provided configuration options.
    /// The options specify parameters such as smoothing factors, whether to include trend and seasonality
    /// components, and the seasonal period if applicable.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up your forecasting model with your chosen settings.
    /// 
    /// When creating the model, you can specify:
    /// - Alpha: How much weight to give to recent data vs. older data (0-1)
    /// - Beta: How much to consider trends in your data (0-1)
    /// - Gamma: How much to consider seasonal patterns (0-1)
    /// - Whether to include trend analysis
    /// - Whether to include seasonal analysis
    /// 
    /// Higher values (closer to 1) make the model respond quickly to changes.
    /// Lower values (closer to 0) make the model more stable and less reactive to short-term fluctuations.
    /// </para>
    /// </remarks>
    public ExponentialSmoothingModel(ExponentialSmoothingOptions<T> options) : base(options)
    {
        _alpha = NumOps.FromDouble(options.InitialAlpha);
        _beta = options.UseTrend ? NumOps.FromDouble(options.InitialBeta) : NumOps.Zero;
        _gamma = options.UseSeasonal ? NumOps.FromDouble(options.InitialGamma) : NumOps.Zero;
        _initialValues = Vector<T>.Empty();
        _trainedLevel = NumOps.Zero;
        _trainedTrend = NumOps.Zero;
        _trainedSeasonalFactors = Vector<T>.Empty();
        _trainingLength = 0;
    }

    /// <summary>
    /// Estimates the smoothing factors and the initial level and trend by minimizing the sum of
    /// squared one-step-ahead errors over the training data.
    /// </summary>
    /// <param name="y">The target values vector (the time series data).</param>
    /// <remarks>
    /// <para>
    /// This is the estimator statsmodels' <c>ExponentialSmoothing(...).fit()</c> uses with its default
    /// <c>initialization_method="estimated"</c>: alpha, beta (bounded by alpha), gamma, the initial level
    /// and the initial trend are chosen together to minimize the in-sample SSE of the one-step-ahead
    /// forecasts produced by exactly the recursion that training and forecasting replay. A 0.1 grid over
    /// the smoothing factors picks the starting point and Nelder-Mead refines them all. The seasonal
    /// factors keep their heuristic starting values.
    /// </para>
    /// <para>
    /// The previous grid search scored the forecast of y[i + 1] against y[i], which rewarded a lagging
    /// fit, and kept the heuristic initial trend y[1] - y[0]. On the airline passengers series that
    /// picked a trend that turned negative at the end of training, and the forecast drifted down
    /// (issue #2766).
    /// </para>
    /// <para><b>For Beginners:</b> This finds the settings that would have predicted each training value
    /// best from the values before it. It first tries a grid of settings, then fine-tunes the best one
    /// together with the starting level and trend.
    /// </para>
    /// </remarks>
    private void FitSmoothingParameters(Vector<T> y)
    {
        Vector<T> start = EstimateInitialValues(y);
        T level0 = start[0];
        T trend0 = start[1];
        Vector<T> seasonal0 = start.Length > 2 ? start.GetSubVector(2, start.Length - 2) : Vector<T>.Empty();
        bool useTrend = EsOptions.UseTrend;
        bool useSeasonal = seasonal0.Length > 0;

        // Coarse grid over the smoothing factors, beta <= alpha as in statsmodels' bounds.
        const double step = 0.1;
        int count = (int)Math.Round(1.0 / step);
        double[] grid = Enumerable.Range(0, count + 1).Select(i => Math.Min(1.0, i * step)).ToArray();
        T[] gridT = Array.ConvertAll(grid, NumOps.FromDouble);
        int betaCount = useTrend ? grid.Length : 1;
        int gammaCount = useSeasonal ? grid.Length : 1;
        double bestSse = double.MaxValue, bestAlpha = 0.5, bestBeta = 0.0, bestGamma = 0.0;
        for (int ai = 0; ai < grid.Length; ai++)
        {
            for (int bi = 0; bi < betaCount && bi <= ai; bi++)
            {
                for (int gi = 0; gi < gammaCount; gi++)
                {
                    double sse = RunSmoothing(y, gridT[ai], useTrend ? gridT[bi] : NumOps.Zero, useSeasonal ? gridT[gi] : NumOps.Zero,
                        level0, trend0, seasonal0, null).Sse;
                    if (sse < bestSse)
                    {
                        (bestSse, bestAlpha, bestBeta, bestGamma) = (sse, grid[ai], useTrend ? grid[bi] : 0.0, useSeasonal ? grid[gi] : 0.0);
                    }
                }
            }
        }

        // Nelder-Mead over unconstrained coordinates:
        // [logit(alpha), logit(beta / alpha)?, logit(gamma)?, (level0' - level0) / scale, (trend0' - trend0) / scale?]
        double scale = DataScale(y);
        var startPoint = new List<double> { Logit(bestAlpha) };
        if (useTrend)
        {
            startPoint.Add(Logit(bestAlpha > 0 ? bestBeta / bestAlpha : 0));
        }

        if (useSeasonal)
        {
            startPoint.Add(Logit(bestGamma));
        }

        startPoint.Add(0.0);
        if (useTrend)
        {
            startPoint.Add(0.0);
        }

        (double alpha, double beta, double gamma, T level, T trend) Decode(Vector<T> u)
        {
            int k = 0;
            double alpha = Sigmoid(NumOps.ToDouble(u[k++]));
            double beta = useTrend ? alpha * Sigmoid(NumOps.ToDouble(u[k++])) : 0.0;
            double gamma = useSeasonal ? Sigmoid(NumOps.ToDouble(u[k++])) : 0.0;
            T level = NumOps.Add(level0, NumOps.FromDouble(NumOps.ToDouble(u[k++]) * scale));
            T trend = useTrend ? NumOps.Add(trend0, NumOps.FromDouble(NumOps.ToDouble(u[k++]) * scale)) : NumOps.Zero;
            return (alpha, beta, gamma, level, trend);
        }

        double cap = Math.Min(1e300, NumOps.ToDouble(NumOps.MaxValue));
        T Objective(Vector<T> u)
        {
            var (a, b, g, l, t) = Decode(u);
            double sse = RunSmoothing(y, NumOps.FromDouble(a), NumOps.FromDouble(b), NumOps.FromDouble(g), l, t, seasonal0, null).Sse;
            return NumOps.FromDouble(Math.Min(sse, cap));
        }

        var optimizer = new NelderMeadOptimizer<T, Matrix<T>, Vector<T>>(
            new NelderMeadOptimizerOptions<T, Matrix<T>, Vector<T>>
            {
                InitialSimplexStep = 0.1,
                ZeroCoordinateSimplexStep = 0.1,
                ZeroCoordinateThreshold = 1e-6,
                UseAdaptiveParameters = false,
            });
        var best = optimizer.Minimize(
            new Vector<T>(startPoint.Select(NumOps.FromDouble).ToArray()), Objective, 2000, NumOps.FromDouble(1e-10));

        var fit = Decode(best);
        double fitSse = RunSmoothing(y, NumOps.FromDouble(fit.alpha), NumOps.FromDouble(fit.beta), NumOps.FromDouble(fit.gamma),
            fit.level, fit.trend, seasonal0, null).Sse;
        if (fitSse <= bestSse)
        {
            (_alpha, _beta, _gamma) = (NumOps.FromDouble(fit.alpha), NumOps.FromDouble(fit.beta), NumOps.FromDouble(fit.gamma));
            (level0, trend0) = (fit.level, fit.trend);
        }
        else
        {
            (_alpha, _beta, _gamma) = (NumOps.FromDouble(bestAlpha), NumOps.FromDouble(bestBeta), NumOps.FromDouble(bestGamma));
        }

        // [level, trend, seasonal factors...]
        _initialValues = Vector<T>.Concatenate(new Vector<T>(new[] { level0, trend0 }), seasonal0);
    }

    private static double Sigmoid(double u) => 1.0 / (1.0 + Math.Exp(-u));

    private static double Logit(double p)
    {
        const double eps = 1e-4;
        p = Math.Min(1 - eps, Math.Max(eps, p));
        return Math.Log(p / (1 - p));
    }

    /// <summary>Standard deviation of the series (1 when it is constant), the step unit for the initial level and trend.</summary>
    private double DataScale(Vector<T> y)
    {
        double sd = y.Length > 1 ? NumOps.ToDouble(StatisticsHelper<T>.CalculateStandardDeviation(y)) : 0.0;
        return sd > 0 && !double.IsNaN(sd) && !double.IsInfinity(sd) ? sd : 1.0;
    }

    /// <summary>
    /// Runs the smoothing recursion over <paramref name="y"/> from the given starting state.
    /// </summary>
    /// <remarks>
    /// For each observation the one-step-ahead forecast <c>(level + trend) · season</c> is made before
    /// the observation is seen, then level, trend and season are updated with it, the season against the
    /// level and trend before the update (statsmodels' Holt-Winters recursion; dividing by the updated
    /// level instead leaves the season unchanged whenever alpha is 1). Training, the
    /// parameter search and <see cref="Forecast"/> all use this one recursion, so the parameters are
    /// scored on the same forecasts the model later makes.
    /// </remarks>
    /// <returns>The final level, trend and seasonal factors, and the sum of squared one-step-ahead errors.</returns>
    [AiDotNet.Attributes.ScalarKernel("The smoothing recursion is sequential: every step's level, trend and season depend on the previous step's.")]
    private (T Level, T Trend, Vector<T> Seasonal, double Sse) RunSmoothing(
        Vector<T> y, T alpha, T beta, T gamma, T level, T trend, Vector<T> seasonal, Vector<T>? fitted)
    {
        bool useTrend = EsOptions.UseTrend;
        int period = seasonal.Length;
        seasonal = period > 0 ? seasonal.Clone() : seasonal;
        T oneMinusAlpha = NumOps.Subtract(NumOps.One, alpha);
        T oneMinusBeta = NumOps.Subtract(NumOps.One, beta);
        T oneMinusGamma = NumOps.Subtract(NumOps.One, gamma);
        double sse = 0;

        for (int i = 0; i < y.Length; i++)
        {
            T season = period > 0 ? seasonal[i % period] : NumOps.One;
            T oneStep = NumOps.Multiply(NumOps.Add(level, trend), season);
            if (fitted is not null)
            {
                fitted[i] = oneStep;
            }

            T observation = y[i];
            double error = NumOps.ToDouble(NumOps.Subtract(observation, oneStep));
            sse += error * error;

            T oldLevel = level;
            T oldLevelPlusTrend = NumOps.Add(oldLevel, trend);
            level = NumOps.Add(
                NumOps.Multiply(alpha, period > 0 ? NumOps.Divide(observation, season) : observation),
                NumOps.Multiply(oneMinusAlpha, oldLevelPlusTrend));

            if (useTrend)
            {
                trend = NumOps.Add(
                    NumOps.Multiply(beta, NumOps.Subtract(level, oldLevel)),
                    NumOps.Multiply(oneMinusBeta, trend));
            }

            if (period > 0)
            {
                seasonal[i % period] = NumOps.Add(
                    NumOps.Multiply(gamma, NumOps.Divide(observation, oldLevelPlusTrend)),
                    NumOps.Multiply(oneMinusGamma, season));
            }
        }

        return (level, trend, seasonal, !double.IsNaN(sse) && !double.IsInfinity(sse) ? sse : double.MaxValue);
    }

    /// <summary>
    /// Projects the smoothed state forward: <c>forecast[h] = (level + h · trend) · season[(phase + h - 1) mod m]</c>
    /// for h = 1..steps, where <paramref name="phase"/> is the number of observations already smoothed.
    /// </summary>
    private Vector<T> ProjectForward(T level, T trend, Vector<T> seasonal, int phase, int steps)
    {
        var horizons = Engine.TensorArange<T>(1, steps + 1, 1).ToVector();
        var predictions = Engine.Add(Engine.Fill(steps, level), Engine.Multiply(horizons, trend));
        if (seasonal.Length > 0)
        {
            // Rotate the factors so the first forecast step uses season[phase mod m].
            int period = seasonal.Length;
            int offset = phase % period;
            var aligned = offset == 0
                ? seasonal
                : Vector<T>.Concatenate(seasonal.GetSubVector(offset, period - offset), seasonal.GetSubVector(0, offset));

            predictions = Engine.Multiply(predictions, TimeSeriesEngineOps<T>.RepeatPeriodic(aligned, steps));
        }

        return predictions;
    }

    /// <summary>
    /// Estimates the initial values for level, trend, and seasonal components.
    /// </summary>
    /// <param name="y">The target values vector (the time series data).</param>
    /// <returns>A vector containing the initial values for level, trend, and seasonal components.</returns>
    /// <remarks>
    /// <para>
    /// This method estimates the initial values for the level, trend, and seasonal components based on
    /// the observed time series data. These initial values are important for starting the exponential
    /// smoothing algorithm and can significantly impact forecast accuracy.
    /// </para>
    /// <para><b>For Beginners:</b> This determines the starting point for the forecasting model.
    /// 
    /// The method sets up:
    /// - Initial level: The base value (like the average)
    /// - Initial trend: How much the value is increasing or decreasing per period
    /// - Initial seasonal factors: How much each season typically differs from the average
    /// 
    /// This is like establishing a baseline before making predictions.
    /// For example, if forecasting ice cream sales, you might start with:
    /// - Base level of 100 sales per day
    /// - Upward trend of +5 sales per day
    /// - Summer months having 50% higher sales than average
    /// </para>
    /// </remarks>
    private Vector<T> EstimateInitialValues(Vector<T> y)
    {
        // [level, trend, seasonal factors...]
        T level = y[0];
        T trend = EsOptions.UseTrend ? NumOps.Subtract(y[1], y[0]) : NumOps.Zero;
        var head = new Vector<T>(new[] { level, trend });

        return Options.SeasonalPeriod > 0
            ? Vector<T>.Concatenate(head, EstimateInitialSeasonalFactors(y).GetSubVector(0, Options.SeasonalPeriod))
            : head;
    }

    /// <summary>
    /// Estimates the initial seasonal factors for time series with seasonality.
    /// </summary>
    /// <param name="y">The target values vector (the time series data).</param>
    /// <returns>A vector containing the initial seasonal factors.</returns>
    /// <remarks>
    /// <para>
    /// This method estimates the initial seasonal factors by averaging the observations for each season
    /// across multiple seasonal cycles. The seasonal factors are then normalized so that they sum to the
    /// seasonal period, ensuring they represent relative deviations from the level.
    /// </para>
    /// <para><b>For Beginners:</b> This identifies the typical seasonal patterns in your data.
    /// 
    /// The method:
    /// - Groups data by season (e.g., all January values, all February values)
    /// - Calculates the average value for each season
    /// - Adjusts these averages so they represent how much each season differs from normal
    /// 
    /// For example, in retail sales data:
    /// - December might have a factor of 1.5 (50% higher than normal)
    /// - January might have a factor of 0.8 (20% lower than normal)
    /// - These factors help the model account for predictable seasonal variations
    /// </para>
    /// </remarks>
    private Vector<T> EstimateInitialSeasonalFactors(Vector<T> y)
    {
        int period = Options.SeasonalPeriod;
        int seasons = y.Length / period;

        if (seasons <= 0)
        {
            throw new InvalidOperationException(
                $"Cannot estimate initial seasonal factors: " +
                $"time series length ({y.Length}) is shorter than one seasonal period ({period}).");
        }

        // Average of each phase over the complete seasons: the [seasons, period] phase grid's column means.
        var grid = Tensor<T>.FromVector(y.GetSubVector(0, seasons * period), new[] { seasons, period });
        var seasonalFactors = Engine.TensorDivideScalar(
            Engine.ReduceSum(grid, new[] { 0 }, keepDims: false), NumOps.FromDouble(seasons)).ToVector();

        // Normalize so the factors average to 1: s_i · period / Σ s.
        T seasonalSum = Engine.Sum(seasonalFactors);
        seasonalFactors = Engine.Multiply(seasonalFactors, NumOps.FromDouble(period));
        return Engine.Divide(seasonalFactors, seasonalSum);
    }

    /// <summary>
    /// Generates predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A vector containing the predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method generates forecasts for future time periods based on the trained model parameters.
    /// It applies the exponential smoothing algorithm using the optimized smoothing parameters (alpha, beta, gamma)
    /// and the initial values for level, trend, and seasonal components.
    /// </para>
    /// <para><b>For Beginners:</b> This makes predictions for future time periods.
    /// 
    /// After the model is trained:
    /// - It uses the best alpha, beta, and gamma values it found
    /// - It starts with the established level, trend, and seasonal patterns
    /// - It calculates predictions for each requested future time period
    /// - It updates its components after each prediction to stay accurate
    /// 
    /// This is like a weather forecast that uses current conditions and patterns
    /// to predict what will happen in the coming days.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        int steps = input.Rows;

        // If predicting the same length as training data, return in-sample fitted values
        if (_fittedValues.Length > 0 && steps == _fittedValues.Length)
            return new Vector<T>(_fittedValues);

        // Otherwise, forecast forward from the trained state:
        // prediction[i] = (level + trend · (i + 1)) · season[(n + i) mod m]
        T trend = EsOptions.UseTrend ? _trainedTrend : NumOps.Zero;
        if (steps <= 0)
        {
            return new Vector<T>(Math.Max(steps, 0));
        }

        return ProjectForward(_trainedLevel, trend, _trainedSeasonalFactors, _trainingLength, steps);
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">The test input features matrix.</param>
    /// <param name="yTest">The test target values vector.</param>
    /// <returns>A dictionary containing various evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method evaluates the model's performance on test data by generating predictions and
    /// calculating various error metrics. The returned metrics include Mean Squared Error (MSE),
    /// Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE).
    /// </para>
    /// <para><b>For Beginners:</b> This measures how accurate the model's predictions are.
    /// 
    /// The evaluation:
    /// - Makes predictions for data the model hasn't seen before
    /// - Compares these predictions to the actual values
    /// - Calculates different types of error measurements:
    ///   - MSE (Mean Squared Error): Average of squared differences
    ///   - RMSE (Root Mean Squared Error): Square root of MSE, in the same units as your data
    ///   - MAPE (Mean Absolute Percentage Error): Average percentage difference
    /// 
    /// Lower values indicate better performance. For example, a MAPE of 5% means
    /// predictions are off by 5% on average.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Calculate MSE
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(predictions, yTest);
        metrics["MSE"] = mse;

        // Calculate RMSE
        T rmse = NumOps.Sqrt(mse);
        metrics["RMSE"] = rmse;

        // Calculate MAPE
        T mape = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(predictions, yTest);
        metrics["MAPE"] = mape;

        return metrics;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This method writes the model's essential parameters to a binary stream, allowing the model
    /// to be saved to a file or database. The serialized parameters include the smoothing factors
    /// (alpha, beta, gamma) and the initial values for level, trend, and seasonal components.
    /// </para>
    /// <para><b>For Beginners:</b> This saves the model so you can use it later.
    /// 
    /// The method:
    /// - Converts the model's parameters to a format that can be saved
    /// - Writes these values to a file or database
    /// - Includes all the information needed to recreate the model exactly
    /// 
    /// This is like saving a document so you can open it again later without
    /// having to start from scratch.
    /// </para>
    /// </remarks>
    private const byte SerializationVersion = 2;



    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This method reads the model's essential parameters from a binary stream, allowing a previously
    /// saved model to be loaded from a file or database. The deserialized parameters include the smoothing
    /// factors (alpha, beta, gamma) and the initial values for level, trend, and seasonal components.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a previously saved model.
    /// 
    /// The method:
    /// - Reads the saved model data from a file or database
    /// - Converts this data back into the model's parameters
    /// - Reconstructs the model exactly as it was when saved
    /// 
    /// This is like opening a document you previously saved, allowing you
    /// to continue using the model without having to train it again.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the exponential smoothing model to its initial state, clearing any learned
    /// parameters and returning to the initial smoothing factors provided in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This resets the model to start fresh.
    /// 
    /// Resetting the model:
    /// - Clears any learning that has happened
    /// - Returns to the initial settings you provided
    /// - Allows you to train the model again from scratch
    /// 
    /// This is useful if you want to re-train the model with different data
    /// or if you want to compare different training approaches.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        _alpha = NumOps.Zero;
        _beta = NumOps.Zero;
        _gamma = NumOps.Zero;
        _initialValues = Vector<T>.Empty();
        _trainedLevel = NumOps.Zero;
        _trainedTrend = NumOps.Zero;
        _trainedSeasonalFactors = Vector<T>.Empty();
        _trainingLength = 0;
    }

    /// <summary>
    /// Creates a new instance of the exponential smoothing model with the same options.
    /// </summary>
    /// <returns>A new instance of the exponential smoothing model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the exponential smoothing model with the same configuration
    /// options as the current instance. This is useful for creating copies or clones of the model.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new copy of the model with the same settings.
    ///
    /// Creating a new instance:
    /// - Makes a fresh copy of the model with the same configuration
    /// - The new copy hasn't been trained yet
    /// - You can train and use the copy independently from the original
    ///
    /// This is helpful when you want to experiment with different training data
    /// while preserving your original model.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new ExponentialSmoothingModel<T>((ExponentialSmoothingOptions<T>)Options);
    }

    /// <summary>
    /// Returns metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the exponential smoothing model, including its type,
    /// current parameters (alpha, beta, gamma, initial values), and configuration options. This metadata
    /// can be used for model selection, comparison, and documentation purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This provides information about your model's settings and state.
    /// 
    /// The metadata includes:
    /// - The type of model (Exponential Smoothing)
    /// - Current smoothing parameters (alpha, beta, gamma)
    /// - Initial values for level, trend, and seasonal components
    /// - Configuration settings from when you created the model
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
                // Include the actual model state variables
                { "Alpha", Convert.ToDouble(_alpha) },
                { "Beta", Convert.ToDouble(_beta) },
                { "Gamma", Convert.ToDouble(_gamma) },
                { "InitialValues", _initialValues },

                // Include model configuration as well
                { "InitialAlpha", EsOptions.InitialAlpha },
                { "InitialBeta", EsOptions.InitialBeta },
                { "InitialGamma", EsOptions.InitialGamma },
                { "UseTrend", EsOptions.UseTrend },
                { "UseSeasonal", EsOptions.UseSeasonal },
                { "SeasonalPeriod", EsOptions.SeasonalPeriod }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Implements the core training logic for the exponential smoothing model.
    /// </summary>
    /// <param name="x">The input features matrix (typically time indicators or related variables).</param>
    /// <param name="y">The target values vector (the time series data to forecast).</param>
    /// <remarks>
    /// <para>
    /// This method contains the implementation details of the training process for the exponential
    /// smoothing model. It estimates the optimal smoothing parameters and initial values using the
    /// provided time series data.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine that powers the training process.
    /// 
    /// While the public Train method handles input validation and high-level logic,
    /// this method does the actual work of:
    /// - Finding the best alpha, beta, and gamma values through grid search
    /// - Calculating the initial level, trend, and seasonal components
    /// 
    /// It's like the detailed work that happens in a car engine when you press
    /// the accelerator pedal.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Estimate alpha, beta, gamma and the initial level and trend together by minimizing the
        // one-step-ahead SSE; this also sets _initialValues = [level, trend, seasonal factors...].
        FitSmoothingParameters(y);

        // Run through the training data to compute the final level/trend/seasonal state
        SaveTrainedState(y);

        // Store learned parameters as ModelParameters for GetParameters() / serialization
        // Layout: [alpha, beta, gamma, level, trend, seasonal_0, seasonal_1, ...]
        ModelParameters = Vector<T>.Concatenate(
            new Vector<T>(new[] { _alpha, _beta, _gamma, _trainedLevel, _trainedTrend }),
            _trainedSeasonalFactors);
    }

    /// <summary>
    /// Runs through the training data with the optimized parameters to compute
    /// the final level, trend, and seasonal state for use in forecasting.
    /// </summary>
    private void SaveTrainedState(Vector<T> y)
    {
        // Store one-step-ahead fitted values during training replay
        _fittedValues = new Vector<T>(y.Length);
        var (level, trend, seasonal, _) = ReplayFromInitialValues(y, _fittedValues);

        // Save the final state
        _trainedLevel = level;
        _trainedTrend = trend;
        _trainedSeasonalFactors = seasonal.Length > 0 ? seasonal.Clone() : Vector<T>.Empty();
        _trainingLength = y.Length;
    }

    /// <summary>Runs the smoothing recursion over <paramref name="y"/> from the fitted initial state.</summary>
    private (T Level, T Trend, Vector<T> Seasonal, double Sse) ReplayFromInitialValues(Vector<T> y, Vector<T>? fitted)
    {
        T level = _initialValues.Length > 0 ? _initialValues[0] : y[0];
        T trend = EsOptions.UseTrend && _initialValues.Length > 1 ? _initialValues[1] : NumOps.Zero;
        Vector<T> seasonal = Options.SeasonalPeriod > 0 && _initialValues.Length > 2
            ? _initialValues.GetSubVector(2, _initialValues.Length - 2)
            : Vector<T>.Empty();

        return RunSmoothing(y, _alpha, _beta, _gamma, level, trend, seasonal, fitted);
    }

    /// <summary>
    /// Predicts a single value based on the input features vector.
    /// </summary>
    /// <param name="input">The input features vector.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// This method generates a single forecast value based on the provided input features.
    /// It uses the trained model parameters (alpha, beta, gamma) and the established level,
    /// trend, and seasonal components to make the prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This is a shortcut for getting just one prediction.
    /// 
    /// Instead of making multiple predictions at once, this method:
    /// - Takes a single set of input features
    /// - Uses the model's learned patterns
    /// - Returns a single predicted value
    /// 
    /// It's like asking for tomorrow's forecast specifically, rather than
    /// getting the forecast for the whole week ahead.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        // Create a single-row matrix from the input vector
        Matrix<T> singleRowMatrix = Matrix<T>.CreateFromVector(input);

        // Use the existing Predict method
        Vector<T> predictions = Predict(singleRowMatrix);

        // Return the first (and only) prediction
        if (predictions.Length > 0)
        {
            return predictions[0];
        }

        return NumOps.Zero;
    }

    /// <summary>
    /// Forecasts future values by first replaying smoothing updates over the provided
    /// history to align state, then projecting forward for the requested number of steps.
    /// </summary>
    /// <param name="history">The historical time series values to align state from.</param>
    /// <param name="steps">The number of future steps to forecast.</param>
    /// <returns>A vector of forecasted values.</returns>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history == null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        // Compute state purely from the provided history using the fitted initial values, with the
        // same recursion training used. This avoids double-counting if history overlaps with
        // training data.
        var (level, trend, seasonal, _) = ReplayFromInitialValues(history, null);

        // Project forward from the history-derived state: (level + h · trend) · season. Feeding each
        // forecast back through the update leaves level + trend and the season unchanged, so this is
        // the closed form of the recursive forecast.
        return ProjectForward(level, EsOptions.UseTrend ? trend : NumOps.Zero, seasonal, history.Length, steps);
    }
}
