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
    /// - ARMA order: How many past observations and errors to consider for the error model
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
        _arCoefficients = new Vector<T>(_tbatsOptions.ARMAOrder);
        _maCoefficients = new Vector<T>(_tbatsOptions.ARMAOrder);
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
        if (!IsTrained || StartingState.Length == 0)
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
        var state = (double[])StartingState.Clone();
        var fitted = new double[n];
        double[] disturbances = Disturbances();
        var trig = PrecomputeHarmonics(_activePeriods, _harmonics);
        Filter(series, trig, Damping, Weights(), state, disturbances, fitted);
        int beyond = Math.Max(positions.Max() - n + 1, 0);
        double[] ahead = beyond > 0 ? Ahead(state, disturbances, ArimaEstimation.EnsureHorizon(beyond), trig) : Array.Empty<double>();
        double[] correction = SeparateErrors
            ? ArimaEstimation.PredictAt(ErrorModel(), NoDifferencing, Errors(series, fitted), positions)
            : new double[positions.Length];
        var values = new double[positions.Length];
        double lambda = Lambda;
        for (int i = 0; i < values.Length; i++)
        {
            int position = positions[i];
            values[i] = InverseBoxCox((position < n ? fitted[position] : ahead[position - n]) + correction[i], lambda);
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
        if (!IsTrained || StartingState.Length == 0)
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
        var state = (double[])StartingState.Clone();
        var fitted = new double[series.Length];
        double[] disturbances = Disturbances();
        var trig = PrecomputeHarmonics(_activePeriods, _harmonics);
        Filter(series, trig, Damping, Weights(), state, disturbances, fitted);
        double[] forecast = Ahead(state, disturbances, horizon, trig);
        if (SeparateErrors)
        {
            double[] correction = ArimaEstimation.ForecastSeries(ErrorModel(), NoDifferencing, Errors(series, fitted), horizon);
            for (int h = 0; h < horizon; h++) forecast[h] += correction[h];
        }

        double lambda = Lambda;
        for (int h = 0; h < horizon; h++) forecast[h] = InverseBoxCox(forecast[h], lambda);
        return ArimaEstimation.ToVector<T>(forecast);
    }

    // ----- The fitted model -----
    // The seasonal periods the fit uses (those the training series completes twice), the harmonics each one
    // has, the smoothing weights [alpha, beta, then gamma1 and gamma2 per period], and the state
    // [level, trend, then s and s* per harmonic of each period] before the first training observation.
    private int[] _activePeriods = Array.Empty<int>();
    private int[] _harmonics = Array.Empty<int>();
    private double[] _smoothing = Array.Empty<double>();
    private double[] _seedState = Array.Empty<double>();

    // The same starting state for a fit whose ARMA disturbances move the state (Filter); _seedState is then empty.
    // Up to 0.238.0-beta.20261223.4 an ARMA model of the finished errors was added to the forecast instead, and its
    // files hold their starting state in _seedState. So the field that is filled says which recursion the
    // coefficients belong to, and those versions refuse a new file with ARMA errors as untrained instead of
    // forecasting from it with the other recursion. Without ARMA errors both are the same.
    private double[] _jointSeedState = Array.Empty<double>();

    private double[] StartingState => _jointSeedState.Length > 0 ? _jointSeedState : _seedState;

    private bool SeparateErrors => _jointSeedState.Length == 0 && _arCoefficients.Length + _maCoefficients.Length > 0;

    // The differencing polynomial of a series that is not differenced.
    private static readonly double[] NoDifferencing = { 1.0 };

    private ArmaFit ErrorModel() => new()
    {
        ArLags = Enumerable.Range(1, _arCoefficients.Length).ToArray(),
        Ar = ArimaEstimation.ToDoubles(_arCoefficients),
        MaLags = Enumerable.Range(1, _maCoefficients.Length).ToArray(),
        Ma = ArimaEstimation.ToDoubles(_maCoefficients),
    };

    private static double[] Errors(double[] series, double[] fitted) =>
        series.Zip(fitted, (value, prediction) => value - prediction).ToArray();

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // An earlier fit of this instance must not decide how an older file is read.
        state.ResetWhenAbsent("TBATSModel._jointSeedState", () => _jointSeedState = Array.Empty<double>());
        state.DeclareLayoutVersion("TBATSModel.SeasonalPeriods", 1, saved =>
        {
            // A file without ARMA errors has no coefficients to replace those of an earlier fit of this instance.
            if (_jointSeedState.Length == 0 && _tbatsOptions.ARMAOrder <= 0) _arCoefficients = _maCoefficients = Vector<T>.Empty();

            // Older files do not hold the seasonal periods, whose default was 7, 30 and 365. Training goes on with those of the fit.
            if (saved == 0 && _tbatsOptions.SeasonalPeriods.Length == 0) _tbatsOptions.SeasonalPeriods = (int[])_activePeriods.Clone();
        });
    }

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

    private readonly struct HarmonicTrig
    {
        internal readonly double[] Cos;
        internal readonly double[] Sin;
        internal readonly int[] SmoothingOffset;

        internal HarmonicTrig(double[] cos, double[] sin, int[] smoothingOffset)
        {
            Cos = cos;
            Sin = sin;
            SmoothingOffset = smoothingOffset;
        }
    }

    private static HarmonicTrig PrecomputeHarmonics(int[] periods, int[] harmonics)
    {
        int total = 0;
        for (int i = 0; i < harmonics.Length; i++) total += harmonics[i];
        var cos = new double[total];
        var sin = new double[total];
        var smoothingOffset = new int[total];
        int idx = 0;
        for (int i = 0; i < periods.Length; i++)
        {
            double step = 2.0 * Math.PI / periods[i];
            int offset = 2 + 2 * i;
            for (int j = 1; j <= harmonics[i]; j++)
            {
                double frequency = step * j;
                cos[idx] = Math.Cos(frequency);
                sin[idx] = Math.Sin(frequency);
                smoothingOffset[idx] = offset;
                idx++;
            }
        }

        return new HarmonicTrig(cos, sin, smoothingOffset);
    }

    // Moves the state one step on, given the error of the prediction it made (zero when forecasting): the level
    // takes the trend, the trend is damped, and every harmonic turns by its frequency.
    private static void Advance(double[] state, in HarmonicTrig trig, double phi, double[] smoothing, double error)
    {
        double level = state[0], trend = state[1];
        double dampedTrend = phi * trend;
        state[0] = level + dampedTrend + smoothing[0] * error;
        state[1] = dampedTrend + smoothing[1] * error;
        double[] cosArr = trig.Cos;
        double[] sinArr = trig.Sin;
        int[] offsets = trig.SmoothingOffset;
        int k = 2;
        for (int h = 0; h < cosArr.Length; h++)
        {
            double cos = cosArr[h], sin = sinArr[h];
            int off = offsets[h];
            double first = state[k], second = state[k + 1];
            state[k] = first * cos + second * sin + smoothing[off] * error;
            state[k + 1] = -first * sin + second * cos + smoothing[off + 1] * error;
            k += 2;
        }
    }

    // The smoothing weights followed by the ARMA coefficients: everything the recursion reads besides its state.
    private double[] Weights() => SeparateErrors ? _smoothing :
        _smoothing.Concat(ArimaEstimation.ToDoubles(_arCoefficients)).Concat(ArimaEstimation.ToDoubles(_maCoefficients)).ToArray();

    // The last disturbances d and innovations e, newest first, that the ARMA part reads: none before the first observation.
    private double[] Disturbances() => new double[SeparateErrors ? 0 : _arCoefficients.Length + _maCoefficients.Length];

    // The ARMA part's prediction of the next disturbance, d[t] = sum ar[i] d[t-i] + sum ma[j] e[t-j] + e[t].
    private static double ExpectedDisturbance(double[] weights, double[] disturbances)
    {
        int offset = weights.Length - disturbances.Length;
        double value = 0.0;
        for (int i = 0; i < disturbances.Length; i++) value += weights[offset + i] * disturbances[i];
        return value;
    }

    private static void Remember(double[] disturbances, double disturbance, double innovation)
    {
        int order = disturbances.Length / 2;
        if (order == 0) return;
        for (int i = order - 1; i > 0; i--)
        {
            disturbances[i] = disturbances[i - 1];
            disturbances[order + i] = disturbances[order + i - 1];
        }

        disturbances[0] = disturbance;
        disturbances[order] = innovation;
    }

    // Walks a series from a state, which is advanced in place. Equations 2c to 2g and 3 of De Livera, Hyndman and Snyder
    // (2011), as in R's forecast::tbats and the Python package tbats: the observation is the state's value plus the ARMA
    // disturbance d, and d, not the innovation e alone, moves the level, the trend and the harmonics. Returns the sum of the
    // squared innovations, or infinity when the walk leaves the finite numbers.
    private static double Filter(
        double[] series, in HarmonicTrig trig, double phi, double[] weights, double[] state, double[] disturbances,
        double[]? predictions)
    {
        double total = 0.0;
        bool hasArma = disturbances.Length > 0;
        for (int t = 0; t < series.Length; t++)
        {
            double expected = hasArma ? ExpectedDisturbance(weights, disturbances) : 0.0;
            double prediction = Observe(state, phi) + expected;
            double innovation = series[t] - prediction;
            if (predictions is not null) predictions[t] = prediction;
            total += innovation * innovation;
            double disturbance = expected + innovation;
            if (hasArma) Remember(disturbances, disturbance, innovation);
            Advance(state, trig, phi, weights, disturbance);
        }

        return double.IsNaN(total) || double.IsInfinity(total) ? double.PositiveInfinity : total;
    }

    private static readonly double[] AdmissibleZeros = new double[200];
    private static readonly double AdmissibleGrowthLimit = Math.Pow(1.01, 200);

    // Whether a wrong starting state is forgotten: every eigenvalue of D = F - g w' lies inside the unit circle, up to the
    // 1.01 the reference packages allow (some seasonal states always sit on it). It is read off the growth of a state that is
    // carried on over observations of zero, x -> D x, which costs no more than walking the series. The ARMA coefficients
    // must be stationary and invertible.
    private static bool IsAdmissible(
        in HarmonicTrig trig, double phi, double[] weights, int order,
        double[] stateBuf, double[] distBuf, double[] arBuf, double[] maBuf)
    {
        if (order > 0)
        {
            int smoothing = weights.Length - 2 * order;
            for (int i = 0; i < order; i++)
            {
                arBuf[i] = -weights[smoothing + i];
                maBuf[i] = weights[smoothing + order + i];
            }
            if (!ArimaEstimation.IsInvertibleMa(arBuf) || !ArimaEstimation.IsInvertibleMa(maBuf)) return false;
        }

        for (int i = 0; i < stateBuf.Length; i++) stateBuf[i] = 1.0;
        for (int i = 0; i < distBuf.Length; i++) distBuf[i] = 1.0;
        Filter(AdmissibleZeros, trig, phi, weights, stateBuf, distBuf, null);
        double beforeSq = 0.0;
        for (int i = 0; i < stateBuf.Length; i++) beforeSq += stateBuf[i] * stateBuf[i];
        for (int i = 0; i < distBuf.Length; i++) beforeSq += distBuf[i] * distBuf[i];
        double before = Math.Sqrt(beforeSq);
        Filter(AdmissibleZeros, trig, phi, weights, stateBuf, distBuf, null);
        double afterSq = 0.0;
        for (int i = 0; i < stateBuf.Length; i++) afterSq += stateBuf[i] * stateBuf[i];
        for (int i = 0; i < distBuf.Length; i++) afterSq += distBuf[i] * distBuf[i];
        double after = Math.Sqrt(afterSq);
        return !double.IsNaN(after) && !double.IsInfinity(after) && after <= before * AdmissibleGrowthLimit;
    }

    // The starting state of the reference packages (De Livera, Hyndman and Snyder, section 3.1): the errors a zero state
    // leaves at the starting weights are linear in the true state, so a regression of them gives it.
    private static double[] SeedByRegression(double[] series, in HarmonicTrig trig, double phi, double[] weights)
    {
        int n = series.Length;
        int states = 2 + 2 * trig.Cos.Length;
        var predictions = new double[n];
        var unit = new double[states];
        Filter(series, trig, phi, weights, unit, Array.Empty<double>(), predictions);
        var target = new double[n];
        for (int t = 0; t < n; t++) target[t] = series[t] - predictions[t];

        var zeros = new double[n];
        var columns = new double[states][];
        for (int k = 0; k < states; k++)
        {
            Array.Clear(unit, 0, states);
            unit[k] = 1.0;
            Filter(zeros, trig, phi, weights, unit, Array.Empty<double>(), predictions);
            var col = new double[n];
            Array.Copy(predictions, col, n);
            columns[k] = col;
        }

        return ArimaEstimation.LeastSquares(columns, target);
    }

    // The state before the first observation, read off a regression of the series on a line and each harmonic's
    // cosine and sine, and the residual sum of squares of that regression.
    private static (double[] State, double Residual) SeedState(double[] series, int[] periods, int[] harmonics, double phi)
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

    // The harmonics of each period, each raised while the regression's AIC improves (De Livera, Hyndman and
    // Snyder's selection).
    private static int[] ChooseHarmonics(double[] series, int[] periods, double phi)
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
            int limit = Math.Max(1, (periods[i] - 1) / 2);
            while (harmonics[i] < limit)
            {
                if (AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested) return harmonics;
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

    // The forecasts 1 to `steps` ahead of a state, on the model's scale.
    private double[] Ahead(double[] state, double[] disturbances, int steps, in HarmonicTrig trig)
    {
        var working = (double[])state.Clone();
        var remembered = (double[])disturbances.Clone();
        var forecast = new double[steps];
        double phi = Damping;
        double[] weights = Weights();
        for (int h = 0; h < steps; h++)
        {
            // The innovations ahead are zero, but the disturbance the ARMA part still expects moves the state too.
            double expected = ExpectedDisturbance(weights, remembered);
            forecast[h] = Observe(working, phi) + expected;
            Remember(remembered, expected, 0.0);
            Advance(working, trig, phi, weights, expected);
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
        _activePeriods = Array.Empty<int>();
        _harmonics = Array.Empty<int>();
        _smoothing = Array.Empty<double>();
        _seedState = Array.Empty<double>();
        _jointSeedState = Array.Empty<double>();
        _level = new Vector<T>(1);
        _trend = new Vector<T>(1);


        _arCoefficients = new Vector<T>(_tbatsOptions.ARMAOrder);
        _maCoefficients = new Vector<T>(_tbatsOptions.ARMAOrder);
    }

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
                { "SeasonalPeriods", _tbatsOptions.SeasonalPeriods },
                { "ARMAOrder", _tbatsOptions.ARMAOrder },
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

        _trainingSeries = y.Clone();
        double[] series = Transformed(ArimaEstimation.ToDoubles(y));
        int n = series.Length;
        if (n < 4)
        {
            throw new ArgumentException($"TBATS needs at least 4 observations; the series has {n}.", nameof(y));
        }

        // De Livera, Hyndman and Snyder's model: a level and a damped trend, each seasonal period as a few
        // harmonics that turn by their frequency every step, all corrected by a share of the one-step error, and
        // ARMA errors. A period the series does not complete twice cannot be told from the trend and is left out.
        // (The components were smoothed with fixed weights 0.1 and 0.01 whatever the data, on vectors that grew
        // by a copy per observation, and predict returned the training values themselves.)
        _activePeriods = _tbatsOptions.SeasonalPeriods.Where(period => period >= 2 && 2 * period <= n).Distinct().OrderBy(period => period).ToArray();
        _harmonics = ChooseHarmonics(series, _activePeriods, phi);
        int[] periods = _activePeriods;
        int[] harmonics = _harmonics;
        int order = Math.Max(0, _tbatsOptions.ARMAOrder);
        int smoothing = 2 + 2 * periods.Length;

        // The reference packages' starting weights: alpha 0.09, beta 0.05, no seasonal smoothing, no ARMA part.
        var initial = new double[smoothing];
        initial[0] = 0.09;
        initial[1] = 0.05;
        HarmonicTrig trig = PrecomputeHarmonics(periods, harmonics);
        double[] seed = SeedByRegression(series, trig, phi, initial);

        // The smoothing weights and the ARMA coefficients are estimated together: the likelihood of equation 9 is, for a given
        // Box-Cox parameter, the sum of squared innovations. (The ARMA part was fitted afterwards to errors the weights had
        // already been chosen to make small, and did not reach the level and the season it forecast.)
        double bestObjective = double.PositiveInfinity;
        double[]? bestCheckpoint = null;
        var stateScratch = new double[seed.Length];
        var distScratch = new double[2 * order];
        var admissibleState = new double[seed.Length];
        var admissibleDist = new double[2 * order];
        var arBuf = new double[order];
        var maBuf = new double[order];
        double InnovationSquares(double[] weights)
        {
            Array.Copy(seed, stateScratch, seed.Length);
            if (distScratch.Length > 0) Array.Clear(distScratch, 0, distScratch.Length);
            double total = Filter(series, trig, phi, weights, stateScratch, distScratch, null);
            double score = double.IsInfinity(total) || double.IsNaN(total) || !IsAdmissible(trig, phi, weights, order, admissibleState, admissibleDist, arBuf, maBuf)
                ? double.PositiveInfinity
                : total;
            if (score < bestObjective)
            {
                bestObjective = score;
                bestCheckpoint = (double[])weights.Clone();
            }
            return score;
        }

        // The objective has several basins (on the airline series one start stopped 5.5% above the minimum, with
        // forecasts up to 15% off), so the search runs from a spread of starts and keeps the best (issue #2969).
        double[] WithArma(double[] weights) => weights.Concat(new double[2 * order]).ToArray();
        var steps = new double[smoothing + 2 * order];
        steps[0] = 0.1;
        steps[1] = 0.02;
        for (int k = 2; k < smoothing; k++) steps[k] = 0.01;
        for (int k = smoothing; k < steps.Length; k++) steps[k] = 0.1;

        var starts = new List<double[]> { WithArma(initial) };
        foreach (double level in new[] { 0.1, 0.3, 0.6, 0.9 })
        {
            foreach (var (first, second) in new[] { (0.001, 0.001), (0.1, -0.1), (-0.1, 0.1), (0.1, 0.1), (-0.1, -0.1) })
            {
                var start = new double[smoothing];
                start[0] = level;
                start[1] = 0.01;
                for (int k = 2; k < start.Length; k += 2)
                {
                    start[k] = first;
                    start[k + 1] = second;
                }

                starts.Add(WithArma(start));
            }
        }

        double[] best;
        try
        {
            best = HoltWintersEstimation.MinimizeFromStarts(
                InnovationSquares, starts, steps, Math.Max(1, _tbatsOptions.MaxIterations), Math.Max(_tbatsOptions.Tolerance, 0.0));
        }
        catch (OperationCanceledException) when (AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested)
        {
            // Keep the lowest finite InnovationSquares checkpoint evaluated before cancellation without re-evaluating.
            best = bestCheckpoint ?? starts[0];
        }

        _smoothing = best.Take(smoothing).ToArray();
        _arCoefficients = ArimaEstimation.ToVector<T>(best.Skip(smoothing).Take(order).ToArray());
        _maCoefficients = ArimaEstimation.ToVector<T>(best.Skip(smoothing + order).ToArray());
        _seedState = order == 0 ? seed : Array.Empty<double>();
        _jointSeedState = order == 0 ? Array.Empty<double>() : seed;

        var state = (double[])seed.Clone();
        var disturbances = new double[2 * order];
        var levels = new double[n];
        var trends = new double[n];
        bool hasArma = disturbances.Length > 0;
        for (int t = 0; t < n; t++)
        {
            double expected = hasArma ? ExpectedDisturbance(best, disturbances) : 0.0;
            double prediction = Observe(state, phi) + expected;
            double innovation = series[t] - prediction;
            double disturbance = expected + innovation;
            if (hasArma) Remember(disturbances, disturbance, innovation);
            Advance(state, trig, phi, best, disturbance);
            levels[t] = state[0];
            trends[t] = state[1];
        }

        _level = ArimaEstimation.ToVector<T>(levels);
        _trend = ArimaEstimation.ToVector<T>(trends);

        ModelParameters = Vector<T>.Concatenate(_arCoefficients, _maCoefficients);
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
