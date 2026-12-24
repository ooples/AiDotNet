using AiDotNet.Attributes;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements the TBATS (Trigonometric, Box-Cox transform, ARMA errors, Trend, and Seasonal components) model
/// for complex time series forecasting with multiple seasonal patterns.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The TBATS model is an advanced exponential smoothing method that can handle multiple seasonal patterns
/// of different lengths. It uses trigonometric functions to model seasonality, Box-Cox transformations
/// to handle non-linearity, and ARMA processes to model residual correlations.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// TBATS is like a Swiss Army knife for time series forecasting. It can handle complex data with:
/// 
/// - Multiple seasonal patterns (e.g., daily, weekly, and yearly patterns all at once)
/// - Non-linear growth (using Box-Cox transformations)
/// - Autocorrelated errors (using ARMA models)
/// 
/// For example, if you're analyzing hourly electricity demand, TBATS can simultaneously model:
/// - Daily patterns (people use more electricity during the day than at night)
/// - Weekly patterns (usage differs on weekdays versus weekends)
/// - Yearly patterns (more electricity is used for heating in winter or cooling in summer)
/// 
/// This makes TBATS particularly useful for complex forecasting problems where simpler methods fail.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a TBATS model for complex seasonal patterns (e.g., daily + weekly)
/// var options = new TBATSModelOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new TBATSModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting time series with complex seasonal patterns using exponential smoothing", "https://doi.org/10.1198/jasa.2011.tm09771", Year = 2011, Authors = "Alysha M. De Livera, Rob J. Hyndman, Ralph D. Snyder")]
public partial class TBATSModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options for the TBATS model.
    /// </summary>
    private TBATSModelOptions<T> _tbatsOptions;

    /// <summary>
    /// The level component of the time series, representing the current base value.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _level;

    /// <summary>Stored training series for in-sample predictions.</summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    /// <summary>
    /// The trend component of the time series, representing the rate of change.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trend;

    // The share of a one-step error that corrects each component: [alpha, beta, then gamma1 and gamma2 per period].
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _smoothingWeights = Vector<T>.Empty();

    /// <summary>
    /// The autoregressive (AR) coefficients for the ARMA error model.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arCoefficients;

    /// <summary>
    /// The moving average (MA) coefficients for the ARMA error model.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maCoefficients;

    /// <summary>
    /// Initializes a new instance of the TBATSModel class with optional configuration options.
    /// </summary>
    /// <param name="options">The configuration options for the TBATS model. If null, default options are used.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// When you create a TBATS model, you can customize it with various options:
    /// 
    /// - Seasonal periods: The lengths of different seasonal patterns (e.g., 7 for weekly, 12 for monthly)
    /// - ARMA order: How many past observations and errors to consider for the error model (chosen by AIC unless set)
    /// - Box-Cox lambda: A parameter that controls the non-linear transformation (0 = log transform)
    /// - Max iterations: How long the model should try to improve its estimates
    /// - Tolerance: When to stop training (when improvements become smaller than this value)
    /// 
    /// The constructor initializes all the components that will be estimated during training.
    /// </para>
    /// </remarks>
    public TBATSModel(TBATSModelOptions<T>? options = null) : base(options ?? new TBATSModelOptions<T>())
    {
        _tbatsOptions = (TBATSModelOptions<T>)Options;

        _level = new Vector<T>(1);
        _trend = new Vector<T>(1);
        _arCoefficients = new Vector<T>(Math.Max(0, _tbatsOptions.ARMAOrder));
        _maCoefficients = new Vector<T>(Math.Max(0, _tbatsOptions.ARMAOrder));
    }

    /// <summary>
    /// Generates forecasts using the trained TBATS model.
    /// </summary>
    /// <param name="input">The input matrix specifying the forecast horizon.</param>
    /// <returns>A vector of forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts future values based on the patterns learned during training.
    /// For each future time point, it:
    /// 
    /// 1. Starts with the current level (base value)
    /// 2. Adds the trend component (growth or decline)
    /// 3. Multiplies by each seasonal component (for daily, weekly, yearly patterns, etc.)
    /// 4. Adds the ARMA effects (patterns in the errors)
    /// 
    /// The result is a forecast that captures multiple seasonal patterns and trends.
    /// For example, if forecasting retail sales, it might predict higher values during
    /// weekends and holiday seasons while still capturing the overall growth trend.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _seedState.Length == 0)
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
        // A time inside training gets the one-step prediction from the observations before it (this returned
        // the training values themselves); a time past the end gets the forecast that many steps ahead.
        int[] positions = TimePositions(input);
        double[] series = Transformed(ArimaEstimation.ToDoubles(_trainingSeries));
        int n = series.Length;
        var state = (double[])_seedState.Clone();
        var fitted = new double[n];
        var errors = new double[n];
        Filter(series, new Rotation(_activePeriods, _harmonics), Damping, ArimaEstimation.ToDoubles(_smoothingWeights), state, fitted, errors);
        int beyond = Math.Max(positions.Max() - n + 1, 0);
        double[] ahead = beyond > 0 ? Ahead(state, errors, ArimaEstimation.EnsureHorizon(beyond)) : Array.Empty<double>();
        double[] correction = ExpectedErrors(errors, 0);
        var values = new double[positions.Length];
        double lambda = Lambda;
        for (int i = 0; i < values.Length; i++)
        {
            int position = positions[i];
            values[i] = InverseBoxCox(position < n ? fitted[position] + correction[position] : ahead[position - n], lambda);
        }

        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// start where the training series started.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained || _seedState.Length == 0)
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
        double[] series = Transformed(ArimaEstimation.ToDoubles(history));
        var state = (double[])_seedState.Clone();
        var errors = new double[series.Length];
        Filter(series, new Rotation(_activePeriods, _harmonics), Damping, ArimaEstimation.ToDoubles(_smoothingWeights), state, null, errors);
        double[] forecast = Ahead(state, errors, horizon);
        double lambda = Lambda;
        for (int h = 0; h < horizon; h++) forecast[h] = InverseBoxCox(forecast[h], lambda);
        return ArimaEstimation.ToVector<T>(forecast);
    }

    // ----- The fitted model -----
    // The seasonal periods the fit uses (those the training series completes twice), the harmonics each one
    // has, and the state [level, trend, then s and s* per harmonic of each period] before the first training observation.
    private double[] _activePeriods = Array.Empty<double>();
    private int[] _harmonics = Array.Empty<int>();
    private double[] _seedState = Array.Empty<double>();

    private double Lambda => _tbatsOptions.BoxCoxLambda;

    private double Damping => _tbatsOptions.TrendDampingFactor;

    private static double BoxCox(double value, double lambda) =>
        lambda == 1.0 ? value : lambda == 0.0 ? Math.Log(value) : (Math.Pow(value, lambda) - 1.0) / lambda;

    private static double InverseBoxCox(double value, double lambda) =>
        lambda == 1.0 ? value
        : lambda == 0.0 ? Math.Exp(value)
        : Math.Pow(Math.Max(lambda * value + 1.0, 0.0), 1.0 / lambda);

    // The series on the scale the model works in.
    private double[] Transformed(double[] series)
    {
        double lambda = Lambda;
        if (lambda == 1.0)
        {
            return series;
        }

        var transformed = new double[series.Length];
        for (int t = 0; t < series.Length; t++)
        {
            if (!(series[t] > 0.0))
            {
                throw new InvalidOperationException(
                    $"A Box-Cox transformation with lambda {lambda} needs a series that stays above zero; " +
                    $"the value at index {t} is {series[t]}. Use BoxCoxLambda = 1 for no transformation.");
            }

            transformed[t] = BoxCox(series[t], lambda);
        }

        return transformed;
    }

    // What the state says the next observation is: level + phi * trend + the first component of every harmonic.
    private static double Observe(double[] state, double phi)
    {
        double value = state[0] + phi * state[1];
        for (int k = 2; k < state.Length; k += 2) value += state[k];
        return value;
    }

    // How far each harmonic turns in a step, and which period it belongs to.
    private sealed class Rotation
    {
        internal Rotation(double[] periods, int[] harmonics)
        {
            var turns = new List<(double Cos, double Sin, int Period)>();
            for (int i = 0; i < periods.Length; i++)
            {
                for (int j = 1; j <= harmonics[i]; j++)
                {
                    double frequency = 2.0 * Math.PI * j / periods[i];
                    turns.Add((Math.Cos(frequency), Math.Sin(frequency), i));
                }
            }

            Turns = turns.ToArray();
        }

        internal (double Cos, double Sin, int Period)[] Turns { get; }

        internal int States => 2 + (2 * Turns.Length);
    }

    // Moves the state one step on, given the error of the prediction it made (its expectation when forecasting): the level
    // takes the trend, the trend is damped, and every harmonic turns by its frequency.
    private static void Advance(double[] state, Rotation rotation, double phi, double[] smoothing, double error)
    {
        double level = state[0], trend = state[1];
        state[0] = level + phi * trend + smoothing[0] * error;
        state[1] = phi * trend + smoothing[1] * error;
        for (int h = 0, k = 2; h < rotation.Turns.Length; h++, k += 2)
        {
            var (cos, sin, period) = rotation.Turns[h];
            double first = state[k], second = state[k + 1];
            state[k] = first * cos + second * sin + smoothing[2 + 2 * period] * error;
            state[k + 1] = -first * sin + second * cos + smoothing[3 + 2 * period] * error;
        }
    }

    // Walks a series from a state, which is advanced in place. Returns the sum of squared one-step errors, or
    // infinity when the walk leaves the finite numbers.
    private static double Filter(
        double[] series, Rotation rotation, double phi, double[] smoothing, double[] state, double[]? predictions, double[]? errors)
    {
        double total = 0.0;
        for (int t = 0; t < series.Length; t++)
        {
            double prediction = Observe(state, phi);
            double error = series[t] - prediction;
            if (predictions is not null) predictions[t] = prediction;
            if (errors is not null) errors[t] = error;
            total += error * error;
            Advance(state, rotation, phi, smoothing, error);
        }

        return double.IsNaN(total) || double.IsInfinity(total) ? double.PositiveInfinity : total;
    }

    // The sum of squared innovations of a full set of coefficients [smoothing weights, AR, MA], with the starting state that
    // makes it smallest. The errors are linear in that state, so it is a regression (De Livera, Hyndman and Snyder, section 3):
    // the errors from a zero state on what each state component alone adds to them, both freed of the ARMA model.
    private static double Concentrated(
        double[] series, Rotation rotation, double phi, double[] coefficients, int p, int q, out double[] seed)
    {
        seed = Array.Empty<double>();
        int n = series.Length, weights = coefficients.Length - p - q;
        double[] smoothing = coefficients.Take(weights).ToArray();
        double[] ar = coefficients.Skip(weights).Take(p).ToArray(), ma = coefficients.Skip(weights + p).ToArray();
        if (!Admissible(smoothing) || !Forgets(rotation, phi, smoothing) || !ArimaEstimation.IsInvertibleMa(ma) ||
            !ArimaEstimation.IsInvertibleMa(Array.ConvertAll(ar, value => -value)))
        {
            return double.PositiveInfinity;
        }

        double[]? Innovations(double[] values, double[] state)
        {
            var errors = new double[n];
            if (double.IsInfinity(Filter(values, rotation, phi, smoothing, state, null, errors))) return null;
            var innovations = new double[n];
            for (int t = 0; t < n; t++)
            {
                double value = errors[t];
                for (int i = 1; i <= Math.Min(p, t); i++) value -= ar[i - 1] * errors[t - i];
                for (int i = 1; i <= Math.Min(q, t); i++) value -= ma[i - 1] * innovations[t - i];
                innovations[t] = value;
            }

            return innovations;
        }

        double[]? target = Innovations(series, new double[rotation.States]);
        if (target is null) return double.PositiveInfinity;
        var columns = new double[rotation.States][];
        var zeros = new double[n];
        for (int k = 0; k < columns.Length; k++)
        {
            var unit = new double[rotation.States];
            unit[k] = -1.0;
            double[]? column = Innovations(zeros, unit);
            if (column is null) return double.PositiveInfinity;
            columns[k] = column;
        }

        seed = ArimaEstimation.LeastSquares(columns, target);
        double total = 0.0;
        for (int t = 0; t < n; t++)
        {
            double innovation = target[t];
            for (int k = 0; k < columns.Length; k++) innovation -= seed[k] * columns[k][t];
            total += innovation * innovation;
        }

        return double.IsNaN(total) || double.IsInfinity(total) ? double.PositiveInfinity : total;
    }

    // Whether the effect of the starting state on the errors does not grow, the paper's forecastibility condition: no eigenvalue
    // of the error recursion's state matrix lies outside the unit circle. There a fitted starting state would absorb the shocks
    // of the whole series, and the 1.01 that Python's tbats allows for a fixed one already lets it. The largest eigenvalue
    // is read off a high power of the matrix.
    private static bool Forgets(Rotation rotation, double phi, double[] smoothing)
    {
        const int doublings = 20;
        int states = rotation.States;
        var power = new double[states, states];
        var state = new double[states];
        for (int column = 0; column < states; column++)
        {
            Array.Clear(state, 0, states);
            state[column] = 1.0;
            Advance(state, rotation, phi, smoothing, -Observe(state, phi));
            for (int row = 0; row < states; row++) power[row, column] = state[row];
        }

        // power = exp(logarithm) * (matrix scaled to largest entry 1), squared each time.
        double logarithm = 0.0;
        for (int doubling = 0; doubling <= doublings; doubling++)
        {
            if (doubling > 0)
            {
                var square = new double[states, states];
                for (int i = 0; i < states; i++)
                {
                    for (int k = 0; k < states; k++)
                    {
                        double weight = power[i, k];
                        for (int j = 0; j < states; j++) square[i, j] += weight * power[k, j];
                    }
                }

                power = square;
                logarithm *= 2.0;
            }

            double largest = 0.0;
            foreach (double value in power) largest = Math.Max(largest, Math.Abs(value));
            if (largest == 0.0) return true;
            if (double.IsNaN(largest) || double.IsInfinity(largest)) return false;
            for (int i = 0; i < states; i++)
            {
                for (int j = 0; j < states; j++) power[i, j] /= largest;
            }

            logarithm += Math.Log(largest);
        }

        return logarithm / (1 << doublings) < 1e-4;
    }

    // Level and trend weights between 0 and 1, seasonal ones between -1 and 1.
    private static bool Admissible(double[] smoothing)
    {
        for (int k = 0; k < smoothing.Length; k++)
        {
            if (!(smoothing[k] >= (k < 2 ? 0.0 : -1.0) && smoothing[k] <= 1.0)) return false;
        }

        return true;
    }

    // The state before the first observation, read off a regression of the series on a line and each harmonic's
    // cosine and sine, and the residual sum of squares of that regression.
    private static (double[] State, double Residual) SeedState(double[] series, double[] periods, int[] harmonics, double phi)
    {
        int n = series.Length;
        var columns = new List<double[]>();
        var ones = new double[n];
        var time = new double[n];
        for (int t = 0; t < n; t++)
        {
            ones[t] = 1.0;
            time[t] = t;
        }

        columns.Add(ones);
        columns.Add(time);
        for (int i = 0; i < periods.Length; i++)
        {
            for (int j = 1; j <= harmonics[i]; j++)
            {
                double frequency = 2.0 * Math.PI * j / periods[i];
                var cos = new double[n];
                var sin = new double[n];
                for (int t = 0; t < n; t++)
                {
                    cos[t] = Math.Cos(frequency * t);
                    sin[t] = Math.Sin(frequency * t);
                }

                columns.Add(cos);
                columns.Add(sin);
            }
        }

        double[] beta = ArimaEstimation.LeastSquares(columns.ToArray(), series);
        double residual = 0.0;
        for (int t = 0; t < n; t++)
        {
            double fitted = 0.0;
            for (int c = 0; c < beta.Length; c++) fitted += beta[c] * columns[c][t];
            residual += (series[t] - fitted) * (series[t] - fitted);
        }

        // The state predicts the next observation as level + phi * trend + the harmonics' first components, so
        // the level sits one damped trend step behind the line's value at the first observation.
        var state = (double[])beta.Clone();
        state[0] = beta[0] - phi * beta[1];
        return (state, residual);
    }

    private double[] SeasonalPeriodsFor(int count)
    {
        double[] periods = _tbatsOptions.SeasonalPeriods;
        if (periods.Length == 0) periods = _tbatsOptions.SeasonalPeriod > 1 ? new double[] { _tbatsOptions.SeasonalPeriod } : periods;
        foreach (double period in periods)
        {
            if (!(period >= 2.0))
            {
                throw new ArgumentException($"A seasonal period must be at least 2 time steps, but one is {period}.");
            }

            if (2.0 * period > count)
            {
                throw new ArgumentException(
                    $"The seasonal period {period} needs at least {Math.Ceiling(2.0 * period)} observations, two full cycles, to be told " +
                    $"from the trend; the series has {count}. Use a longer series, or leave this period out.");
            }
        }

        return periods.Distinct().OrderBy(period => period).ToArray();
    }

    // The harmonics of each period, each raised while the regression's AIC improves (De Livera, Hyndman and
    // Snyder's selection).
    private static int[] ChooseHarmonics(double[] series, double[] periods, double phi)
    {
        var harmonics = new int[periods.Length];
        for (int i = 0; i < harmonics.Length; i++) harmonics[i] = 1;
        int n = series.Length;
        double Aic(int[] candidate)
        {
            int parameters = 2;
            foreach (int count in candidate) parameters += 2 * count;
            if (n <= parameters + 1) return double.PositiveInfinity;
            double residual = SeedState(series, periods, candidate, phi).Residual;
            return n * Math.Log(Math.Max(residual / n, 1e-300)) + 2.0 * parameters;
        }

        double best = Aic(harmonics);
        for (int i = 0; i < periods.Length; i++)
        {
            int limit = Math.Max(1, (int)((periods[i] - 1.0) / 2.0));
            while (harmonics[i] < limit)
            {
                harmonics[i]++;
                double score = Aic(harmonics);
                if (score < best)
                {
                    best = score;
                }
                else
                {
                    harmonics[i]--;
                    break;
                }
            }
        }

        return harmonics;
    }

    // What the ARMA model expects of each error from those before it, none being known before the first, and of the `steps`
    // errors that follow. The fit measures its innovations from the same expectations.
    private double[] ExpectedErrors(double[] errors, int steps)
    {
        double[] ar = ArimaEstimation.ToDoubles(_arCoefficients), ma = ArimaEstimation.ToDoubles(_maCoefficients);
        int n = errors.Length;
        var known = new double[n + steps];
        var innovations = new double[n + steps];
        var expected = new double[n + steps];
        for (int t = 0; t < expected.Length; t++)
        {
            for (int i = 1; i <= Math.Min(ar.Length, t); i++) expected[t] += ar[i - 1] * known[t - i];
            for (int i = 1; i <= Math.Min(ma.Length, t); i++) expected[t] += ma[i - 1] * innovations[t - i];
            known[t] = t < n ? errors[t] : expected[t];
            innovations[t] = known[t] - expected[t];
        }

        return expected;
    }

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

    // The forecasts 1 to `steps` ahead of a state, on the model's scale. The errors the ARMA model still expects move the state
    // as observed ones do.
    private double[] Ahead(double[] state, double[] errors, int steps)
    {
        double[] expected = ExpectedErrors(errors, steps).Skip(errors.Length).ToArray();
        var working = (double[])state.Clone();
        var rotation = new Rotation(_activePeriods, _harmonics);
        var forecast = new double[steps];
        double phi = Damping;
        double[] smoothing = ArimaEstimation.ToDoubles(_smoothingWeights);
        for (int h = 0; h < steps; h++)
        {
            forecast[h] = Observe(working, phi) + expected[h];
            Advance(working, rotation, phi, smoothing, expected[h]);
        }

        return forecast;
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual target values for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tests how well the model performs by comparing its predictions to actual values.
    /// It calculates several error metrics:
    /// 
    /// - MSE (Mean Squared Error): Average of squared differences between predictions and actual values
    /// - RMSE (Root Mean Squared Error): Square root of MSE, in the same units as the original data
    /// - MAE (Mean Absolute Error): Average of absolute differences, less sensitive to outliers than MSE
    /// - MAPE (Mean Absolute Percentage Error): Average percentage difference, useful for comparing across different scales
    /// 
    /// Lower values for these metrics indicate better model performance. They help you understand
    /// how accurate your forecasts are likely to be and compare different models or parameter settings.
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
    /// <b>For Beginners:</b>
    /// Serialization is the process of converting the model's state into a format that can be saved to disk.
    /// This allows you to save a trained model and load it later without having to retrain it.
    /// 
    /// This method saves:
    /// - The level and trend components
    /// - All seasonal components
    /// - The ARMA coefficients
    /// - The Box-Cox transformation parameter
    /// - All configuration options
    /// 
    /// After serializing, you can store the model and later deserialize it to make predictions
    /// or continue analysis without repeating the training process.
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
    /// This allows you to:
    /// - Load a previously trained model without retraining
    /// - Make predictions with consistent results
    /// - Continue analysis from where you left off
    /// 
    /// It's like saving your work in a document and opening it later to continue editing.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears all learned parameters and returns the model to its initial state,
    /// as if it had just been created with the same options but not yet trained.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Resetting a model is like erasing what it has learned while keeping its configuration.
    /// 
    /// This is useful when you want to:
    /// - Retrain the model on different data
    /// - Try different initial values
    /// - Compare training results with the same configuration
    /// - Start fresh after experimenting
    /// 
    /// It's similar to keeping your recipe (the configuration) but throwing away the dish you've
    /// already cooked (the learned parameters) to start cooking again from scratch.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        _trainingSeries = Vector<T>.Empty();
        _activePeriods = Array.Empty<double>();
        _harmonics = Array.Empty<int>();
        _smoothingWeights = Vector<T>.Empty();
        _seedState = Array.Empty<double>();
        _level = new Vector<T>(1);
        _trend = new Vector<T>(1);


        _arCoefficients = new Vector<T>(Math.Max(0, _tbatsOptions.ARMAOrder));
        _maCoefficients = new Vector<T>(Math.Max(0, _tbatsOptions.ARMAOrder));
    }

    /// <inheritdoc/>
    private protected override string? FaultOfEarlierVersions =>
        "returned the training values as its predictions for the training rows.";

    /// <summary>
    /// Creates a new instance of the TBATS model with the same options.
    /// </summary>
    /// <returns>A new TBATS model instance with the same configuration.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the TBATS model with the same configuration options
    /// as the current instance. The new instance is not trained and will need to be trained on data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of your model with the same settings but no training.
    /// 
    /// It's useful when you want to:
    /// - Create multiple models with the same configuration
    /// - Train models on different subsets of data
    /// - Create ensemble models (combining multiple models)
    /// - Compare training results with identical starting points
    /// 
    /// Think of it like copying a recipe to share with a friend. They get the same instructions
    /// but will need to do their own cooking (training) to create the dish.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options
        return new TBATSModel<T>(_tbatsOptions);
    }

    /// <summary>
    /// Gets metadata about the model, including its type, configuration, and learned parameters.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the model, including its type, configuration options,
    /// and information about the learned components. This metadata can be used for model selection,
    /// comparison, and documentation.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides a summary of your model's configuration and what it has learned.
    /// 
    /// It includes information like:
    /// - The type of model (TBATS)
    /// - The configuration settings (seasonal periods, ARMA order, etc.)
    /// - Details about the learned components (level, trend, seasonal patterns)
    /// - Performance statistics
    /// 
    /// This metadata is useful for:
    /// - Comparing different models
    /// - Documenting your analysis
    /// - Understanding what the model has learned
    /// - Sharing model information with others
    /// 
    /// Think of it like getting a detailed report card for your model.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include configuration options
                { "SeasonalPeriods", (double[])_activePeriods.Clone() },
                { "ARMAOrder", _tbatsOptions.ARMAOrder },
                { "AutoregressiveOrder", _arCoefficients.Length },
                { "MovingAverageOrder", _maCoefficients.Length },
                { "BoxCoxLambda", _tbatsOptions.BoxCoxLambda },
                { "MaxIterations", _tbatsOptions.MaxIterations },
                { "Tolerance", _tbatsOptions.Tolerance },
            
                // Include information about learned components
                { "LevelSize", _level.Length },
                { "TrendSize", _trend.Length },
                { "SeasonalComponentsCount", _activePeriods.Length },
                { "LastLevel", _level.Length > 0 ? Convert.ToDouble(_level[_level.Length - 1]) : 0 },
                { "LastTrend", _trend.Length > 0 ? Convert.ToDouble(_trend[_trend.Length - 1]) : 0 }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Performs the core training logic for the TBATS model.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The time series data to model.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method implements the core training algorithm for the TBATS model.
    /// It handles the actual mathematical operations that help the model learn
    /// patterns from your time series data.
    /// 
    /// While the model primarily uses the time series values themselves (y) to learn patterns,
    /// this method takes both an input matrix (x) and a target vector (y) to maintain
    /// consistency with other models in the framework.
    /// 
    /// Think of this as the "engine" of the training process that coordinates all the
    /// individual learning steps like initializing components, updating coefficients,
    /// and checking for convergence.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        double phi = Damping;
        if (!(phi > 0.0 && phi <= 1.0))
        {
            throw new InvalidOperationException(
                $"TrendDampingFactor must be above 0 and at most 1 (1 leaves the trend undamped); it is {phi}.");
        }

        if (_tbatsOptions.ARMAOrder < -1)
        {
            throw new InvalidOperationException(
                $"ARMAOrder must be -1 (chosen from the data), 0 (no ARMA errors) or a positive order; it is {_tbatsOptions.ARMAOrder}.");
        }

        _trainingSeries = y.Clone();
        double[] series = Transformed(ArimaEstimation.ToDoubles(y));
        int n = series.Length;
        if (n < 4)
        {
            throw new ArgumentException($"TBATS needs at least 4 observations; the series has {n}.", nameof(y));
        }

        // De Livera, Hyndman and Snyder's model: a level and a damped trend, each seasonal period as a few
        // harmonics that turn by their frequency every step, all corrected by a share of the one-step error, and
        // ARMA errors.
        // (The components were smoothed with fixed weights 0.1 and 0.01 whatever the data, on vectors that grew
        // by a copy per observation, and predict returned the training values themselves.)
        _activePeriods = SeasonalPeriodsFor(n);
        _harmonics = ChooseHarmonics(series, _activePeriods, phi);
        _seedState = SeedState(series, _activePeriods, _harmonics, phi).State;

        // First the smoothing weights with the least one-step squared error from that starting state.
        var rotation = new Rotation(_activePeriods, _harmonics);
        double[] seed = _seedState;
        double OneStepError(double[] weights) => Admissible(weights)
            ? Filter(series, rotation, phi, weights, (double[])seed.Clone(), null, null)
            : double.PositiveInfinity;

        // The objective has several basins (on the airline series one start stopped 5.5% above the minimum, with
        // forecasts up to 15% off), so the search runs from a spread of starts and keeps the best (issue #2969). The
        // first start is the one this used alone, so the result is never worse than it was.
        var steps = new double[2 + 2 * _activePeriods.Length];
        steps[0] = 0.1;
        steps[1] = 0.02;
        for (int k = 2; k < steps.Length; k++) steps[k] = 0.01;

        var starts = new List<double[]>();
        foreach (double level in new[] { 0.1, 0.3, 0.6, 0.9 })
        {
            foreach (var (first, second) in new[] { (0.001, 0.001), (0.1, -0.1), (-0.1, 0.1), (0.1, 0.1), (-0.1, -0.1) })
            {
                var start = new double[steps.Length];
                start[0] = level;
                start[1] = 0.01;
                for (int k = 2; k < start.Length; k += 2)
                {
                    start[k] = first;
                    start[k + 1] = second;
                }

                starts.Add(start);
            }
        }

        double[] smoothing = HoltWintersEstimation.MinimizeFromStarts(
            OneStepError, starts, steps, Math.Max(1, _tbatsOptions.MaxIterations), Math.Max(_tbatsOptions.Tolerance, 0.0));

        var errors = new double[n];
        Filter(series, rotation, phi, smoothing, (double[])seed.Clone(), null, errors);

        // What the state recursion leaves is described by an ARMA model of the configured order. Without one the paper's two
        // steps choose it (De Livera, Hyndman and Snyder 2011, "Selecting the ARMA orders p and q for the models"): a search on
        // the errors of the model fitted without ARMA errors, and the model fitted with the orders it finds is kept only if its
        // AIC is lower.
        double[] none = Array.Empty<double>();
        var fitted = FitTogether(series, rotation, phi, steps, new[] { smoothing, starts[0] }, none, none, _seedState);
        if (_tbatsOptions.ARMAOrder != 0)
        {
            bool choose = _tbatsOptions.ARMAOrder < 0;
            var left = new double[n];
            Filter(series, rotation, phi, fitted.Smoothing, (double[])fitted.Seed.Clone(), null, left);
            double squares = SumOfSquares(left);
            double[] ar, ma;
            if (choose)
            {
                // Rounding errors have no structure to model.
                (ar, ma) = squares > 1e-24 * SumOfSquares(series) ? ChooseErrorModel(left, n - steps.Length - rotation.States - 1) : (none, none);
            }
            else
            {
                (ar, ma, _) = FitErrorModel(left, _tbatsOptions.ARMAOrder, _tbatsOptions.ARMAOrder);
            }

            if (ar.Length + ma.Length > 0)
            {
                // The model without ARMA errors is the special case of zero coefficients, so the fit is never worse than it.
                var (firstAr, firstMa, _) = FitErrorModel(errors, ar.Length, ma.Length);
                var with = FitTogether(
                    series, rotation, phi, steps,
                    new[]
                    {
                        fitted.Smoothing.Concat(ar).Concat(ma).ToArray(),
                        fitted.Smoothing.Concat(new double[ar.Length + ma.Length]).ToArray(),
                        smoothing.Concat(firstAr).Concat(firstMa).ToArray(),
                    },
                    ar, ma, fitted.Seed);
                if (!choose || (n * Math.Log(with.Squares)) + (2.0 * (ar.Length + ma.Length)) < n * Math.Log(squares)) fitted = with;
            }
        }

        _smoothingWeights = ArimaEstimation.ToVector<T>(fitted.Smoothing);
        _seedState = fitted.Seed;
        _arCoefficients = ArimaEstimation.ToVector<T>(fitted.Ar);
        _maCoefficients = ArimaEstimation.ToVector<T>(fitted.Ma);
        RunComponents(series);
        ModelParameters = Vector<T>.Concatenate(_smoothingWeights, _arCoefficients, _maCoefficients);
    }

    // The level and trend after every observation, under the current smoothing weights.
    private void RunComponents(double[] series)
    {
        var rotation = new Rotation(_activePeriods, _harmonics);
        double phi = Damping;
        double[] smoothing = ArimaEstimation.ToDoubles(_smoothingWeights);
        var state = (double[])_seedState.Clone();
        var levels = new double[series.Length];
        var trends = new double[series.Length];
        for (int t = 0; t < series.Length; t++)
        {
            Advance(state, rotation, phi, smoothing, series[t] - Observe(state, phi));
            levels[t] = state[0];
            trends[t] = state[1];
        }

        _level = ArimaEstimation.ToVector<T>(levels);
        _trend = ArimaEstimation.ToVector<T>(trends);
    }

    /// <summary>
    /// Runs the level and trend through the training series again with the restored smoothing weights, so they belong to
    /// the same parameters as the forecast.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_trainingSeries.Length > 0 && _seedState.Length >= 2 && _smoothingWeights.Length == 2 + (2 * _activePeriods.Length))
        {
            RunComponents(Transformed(ArimaEstimation.ToDoubles(_trainingSeries)));
        }
    }

    private static double SumOfSquares(double[] values)
    {
        double total = 0.0;
        foreach (double value in values) total += value * value;
        return total;
    }

    // Smoothing weights, ARMA coefficients and starting state together, for the least squared innovations: the model's
    // likelihood. A series with fewer values than that needs keeps the given ones, whose squared innovations are infinite.
    private (double[] Smoothing, double[] Ar, double[] Ma, double[] Seed, double Squares) FitTogether(
        double[] series, Rotation rotation, double phi, double[] steps, double[][] starts, double[] ar, double[] ma, double[] seed)
    {
        int weights = steps.Length, p = ar.Length, q = ma.Length;
        double[] together = starts[0], smoothing = together.Take(weights).ToArray();
        if (series.Length <= together.Length + rotation.States) return (smoothing, ar, ma, seed, double.PositiveInfinity);

        // The optimum often lies on the edge of the forecastible region, where a simplex flattens and stops early: it is
        // set up again around its best point, with ARMA coefficients of either sign beside it, while that still gains.
        double Innovations(double[] candidate) => Concentrated(series, rotation, phi, candidate, p, q, out _);
        double[] sizes = steps.Concat(Enumerable.Repeat(0.05, p + q)).ToArray();
        double reached = double.PositiveInfinity;
        for (int round = 0; round < 10; round++)
        {
            var candidates = new List<double[]> { together };
            if (round == 0) candidates.AddRange(starts.Skip(1));
            foreach (double shift in p + q > 0 ? new[] { 0.3, -0.3 } : Array.Empty<double>())
            {
                var beside = (double[])together.Clone();
                if (p > 0) beside[weights] = Math.Max(-0.9, Math.Min(0.9, beside[weights] + shift));
                if (q > 0) beside[weights + p] = Math.Max(-0.9, Math.Min(0.9, beside[weights + p] - shift));
                candidates.Add(beside);
            }

            double[] next = HoltWintersEstimation.MinimizeFromStarts(
                Innovations, candidates, sizes, Math.Max(1, _tbatsOptions.MaxIterations), Math.Max(_tbatsOptions.Tolerance, 0.0));
            double value = Innovations(next);
            if (!(value < reached)) break;
            bool settled = reached - value <= 1e-6 * value;
            (together, reached) = (next, value);
            if (settled) break;
        }

        double squares = Concentrated(series, rotation, phi, together, p, q, out double[] seeded);
        return double.IsInfinity(squares)
            ? (smoothing, ar, ma, seed, squares)
            : (together.Take(weights).ToArray(), together.Skip(weights).Take(p).ToArray(), together.Skip(weights + p).ToArray(), seeded, squares);
    }

    // The ARMA(p, q) model of the errors by exact maximum likelihood, or by its first estimate where that
    // cannot be evaluated (its log-likelihood is then minus infinity).
    private static (double[] Ar, double[] Ma, double LogLikelihood) FitErrorModel(double[] errors, int p, int q)
    {
        double[] none = Array.Empty<double>();
        var start = ArimaEstimation.FitArma(errors, Enumerable.Range(1, p).ToArray(), Enumerable.Range(1, q).ToArray(), constant: false);
        var fit = ArimaMaximumLikelihood.Fit(errors, start.Ar, none, start.Ma, none, 0, constant: false, maxIterations: 200, tolerance: 1e-8);
        return fit is null
            ? (PadTo(start.Ar, p), PadTo(start.Ma, q), double.NegativeInfinity)
            : (fit.Ar, fit.Ma, fit.LogLikelihood);
    }

    // The ARMA model of the errors by the stepwise procedure of Hyndman and Khandakar, "Automatic Time Series Forecasting: The
    // forecast Package for R", Journal of Statistical Software 27(3), 2008, section 3.2, for m = 1 and d = 0. The constant, one
    // of the paper's variations, is left out: the errors have mean zero by the model's definition. `available` is the number of
    // coefficients the series still has room for.
    internal static (double[] Ar, double[] Ma) ChooseErrorModel(double[] errors, int available)
    {
        // "The values of p and q are not allowed to exceed specified upper bounds (with default values of 5 in each case)", and
        // a model is rejected if a root of either polynomial "is smaller than 1.001 in absolute value".
        const int limit = 5;
        const double closest = 1.001;
        int n = errors.Length;
        var tried = new HashSet<(int, int)>();
        double best = double.PositiveInfinity;
        double[] bestAr = Array.Empty<double>(), bestMa = Array.Empty<double>();
        bool Clear(double[] ma) => ArimaEstimation.IsInvertibleMa(ma.Select((value, i) => value * Math.Pow(closest, i + 1)).ToArray());
        bool Improves(int p, int q)
        {
            if (p < 0 || q < 0 || p > limit || q > limit || p + q > available || !tried.Add((p, q))) return false;
            double[] ar = Array.Empty<double>(), ma = ar;
            double likelihood = -0.5 * n * (Math.Log(2.0 * Math.PI * SumOfSquares(errors) / n) + 1.0);
            if (p + q > 0)
            {
                (ar, ma, likelihood) = FitErrorModel(errors, p, q);
                if (!Clear(ma) || !Clear(Array.ConvertAll(ar, value => -value))) return false;
            }

            // AIC = -2 log(L) + 2(p + q). A fit that failed has no likelihood and is rejected, as in the paper.
            double aic = (2.0 * (p + q)) - (2.0 * likelihood);
            if (!(aic < best)) return false;
            (best, bestAr, bestMa) = (aic, ar, ma);
            return true;
        }

        // Step 1: the best of the four starting models is the current one.
        foreach (var (p, q) in new[] { (2, 2), (0, 0), (1, 0), (0, 1) }) Improves(p, q);

        // Step 2: one of p and q varies by 1, or both do, up or down together (the paper counts thirteen variations with P, Q and
        // the constant, which leaves two for p and q). "Whenever a model with lower AIC is found, it becomes the new current
        // model and the procedure is repeated", until no variation is better. The paper doesn't order the variations: here
        // smaller models come before larger ones.
        var moves = new[] { (-1, -1), (-1, 0), (0, -1), (1, 0), (0, 1), (1, 1) };
        while (moves.Any(move => Improves(bestAr.Length + move.Item1, bestMa.Length + move.Item2)))
        {
        }

        return (bestAr, bestMa);
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value for the given input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts a single future value based on the model's learned patterns.
    /// 
    /// In TBATS models, we generally don't use external features (like temperature or
    /// day of week) because predictions are based on the time series patterns themselves.
    /// 
    /// This method is required by the framework's interface, and it works by:
    /// 1. Taking the input vector (which might represent time or other factors)
    /// 2. Creating a simplified prediction request
    /// 3. Getting the predicted value from the model
    /// 
    /// For example, if you want to predict tomorrow's sales, this method would give
    /// you a single number representing the expected sales value.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        // Create a matrix with a single row for the prediction request
        Matrix<T> inputMatrix = Matrix<T>.CreateFromVector(input);

        // Generate the prediction
        Vector<T> predictions = Predict(inputMatrix);

        // Check if we got any predictions
        if (predictions.Length == 0)
        {
            throw new InvalidOperationException("No predictions were generated by the model.");
        }

        // Return the first (and only) predicted value
        return predictions[0];
    }

}
