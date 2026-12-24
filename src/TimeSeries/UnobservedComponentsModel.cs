using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements an Unobserved Components Model (UCM) for time series decomposition and forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// The Unobserved Components Model decomposes a time series into several distinct components:
/// trend, seasonal, cycle, and irregular components. It uses state-space modeling and Kalman filtering
/// to estimate these components, which can then be used for forecasting or understanding the
/// underlying patterns in the data.
/// </para>
/// 
/// <para>
/// For Beginners:
/// An Unobserved Components Model is like having X-ray vision for your time series data.
/// It helps you see the hidden patterns that make up your data by breaking it down into
/// several meaningful parts:
/// 
/// 1. Trend Component: The long-term direction of your data. Is it generally going up,
///    down, or staying level over time? This is like the "big picture" movement.
/// 
/// 2. Seasonal Component: Regular patterns that repeat at fixed intervals, such as
///    daily, weekly, monthly, or yearly cycles. For example, retail sales might
///    spike every December for holiday shopping.
/// 
/// 3. Cycle Component: Longer-term ups and downs that don't have a fixed period, often
///    related to business or economic cycles. Unlike seasonal patterns, these aren't tied
///    to the calendar and can vary in length and intensity.
/// 
/// 4. Irregular Component: The random "noise" or unexpected fluctuations that don't fit
///    into the other components. This captures events like unusual weather, one-time promotions,
///    or other unpredictable factors.
/// 
/// The model uses a mathematical technique called Kalman filtering (a bit like a sophisticated
/// version of moving averages) to separate these components from your data. Once separated,
/// you can examine each component individually to better understand what's driving your time series,
/// or recombine them to make forecasts.
/// 
/// This approach is particularly valuable because it:
/// - Helps you understand the "why" behind your data's behavior
/// - Allows you to forecast each component separately, improving accuracy
/// - Makes it easier to spot unusual patterns or anomalies
/// - Provides insights that simpler models might miss
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129 });
///
/// // Decompose time series into unobserved trend, cycle, and seasonal components
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new UnobservedComponentsModel&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;(
///         new UnobservedComponentsOptions&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()))
///     .Build(trainingMatrix, trainingLabels);
///
/// Vector&lt;double&gt; forecast = result.Forecast(horizon: 24);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis by State Space Methods", "https://doi.org/10.1093/acprof:oso/9780199641178.001.0001", Year = 2012, Authors = "James Durbin, Siem Jan Koopman")]
public partial class UnobservedComponentsModel<T, TInput, TOutput> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options for the Unobserved Components Model.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// These options control how the model works, such as whether to include
    /// a cycle component, how many seasonal periods to consider, how many iterations
    /// to run, and whether to optimize the model parameters automatically.
    /// </remarks>
    private readonly UnobservedComponentsOptions<T, TInput, TOutput> _ucOptions;

    /// <summary>
    /// The estimated trend component of the time series.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This represents the long-term direction or movement in your data.
    /// Think of it as the "backbone" of your time series, showing where
    /// the data is generally headed over the long run, ignoring seasonal
    /// fluctuations and short-term noise.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trend;

    /// <summary>
    /// The original time series data.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This stores the actual data you're analyzing, like daily sales numbers
    /// or monthly temperature readings.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _y;

    /// <summary>
    /// The estimated seasonal component of the time series.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This captures the regular, calendar-related patterns in your data.
    /// For example, retail sales might always peak during holidays, or
    /// energy usage might be higher during summer and winter months.
    /// These patterns repeat at fixed intervals (like weekly, monthly, or yearly).
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _seasonal;

    /// <summary>
    /// The estimated cycle component of the time series.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This represents longer-term ups and downs that aren't tied to the calendar.
    /// Unlike seasonal patterns, cycles don't have a fixed length and can vary
    /// in duration and intensity. Business cycles or economic booms and busts
    /// are examples of cyclical patterns.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _cycle;

    /// <summary>
    /// The estimated irregular component of the time series.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This captures the random "noise" or unexpected fluctuations in your data
    /// that can't be explained by trend, seasonal, or cyclical patterns.
    /// These might be caused by one-time events, measurement errors, or
    /// truly random variations.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _irregular;

    /// <summary>
    /// Fast Fourier Transform utility for frequency analysis.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This is a mathematical tool that helps identify cyclical patterns in your data
    /// by breaking down the signal into different frequency components. It's like
    /// how a prism breaks white light into different colors - the FFT helps separate
    /// your time series into different cycle lengths.
    /// </remarks>
    private readonly FastFourierTransform<T> _fft;

    /// <summary>
    /// The state transition matrix for the Kalman filter.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This matrix describes how the different components (trend, seasonal, cycle)
    /// are expected to evolve from one time step to the next. It's like a set of
    /// rules that tell the model how each component should normally behave over time
    /// if no new information is observed.
    /// </remarks>
    // Fitted structure sized by the data, persisted like _observationModel: as a trainable parameter it was left
    // out of the serialized state, so a restored model could not Forecast (issue #2969).
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _stateTransition;

    /// <summary>
    /// The observation model matrix for the Kalman filter.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This matrix defines how the hidden components combine to produce the observed
    /// values in your time series. It's like a recipe that tells the model which
    /// ingredients (components) to mix together and in what proportions to get the
    /// final dish (observed value).
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _observationModel;

    /// <summary>
    /// The process noise covariance matrix for the Kalman filter.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This represents the uncertainty or randomness in how the components evolve
    /// over time. Higher values mean the model expects more random changes in
    /// the components, making it more responsive to new data but potentially
    /// less smooth.
    /// </remarks>
    // Fitted structure sized by the data, persisted like _observationModel: as a trainable parameter it was left
    // out of the serialized state, so a restored model could not Forecast (issue #2969).
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _processNoise;

    /// <summary>
    /// The observation noise variance for the Kalman filter.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This represents the uncertainty or randomness in your measurements.
    /// Higher values mean the model treats the observed data as noisier or
    /// less reliable, putting more weight on its own internal understanding
    /// of how the components should behave.
    /// </remarks>
    private T _observationNoise;

    /// <summary>
    /// The current state vector for the Kalman filter.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This vector stores the current best estimates of all the components
    /// the model is tracking (like trend, seasonal factors, and cycle).
    /// It's like a snapshot of the model's current understanding of what's
    /// happening in your time series.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _state;

    /// <summary>
    /// The current state covariance matrix for the Kalman filter.
    /// </summary>
    /// <remarks>
    /// For Beginners:
    /// This matrix represents how confident the model is about its estimates
    /// of each component, and how these uncertainties might be related.
    /// Lower values mean more confidence. As the model processes more data,
    /// this uncertainty typically decreases as the model becomes more sure
    /// of its estimates.
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _stateCovariance;

    /// <summary>
    /// The fitted parameters of the structural model, in statsmodels' order: the variances of the irregular, the
    /// level, the trend (slope), the seasonal (when there is a seasonal period) and the cycle (when there is a cycle),
    /// then the cycle's frequency in radians per step. Empty before training.
    /// </summary>
    [FittedParameter]
    private Vector<T> _parameters = Vector<T>.Empty();

    // The number of training values it took to determine the starting level, slope and pattern.
    private int _startUpRows;

    // The prediction of every training value from the values before it; rebuilt when the parameters change.
    [Scratch]
    private double[]? _oneStep;

    /// <summary>
    /// Creates a new Unobserved Components Model with the specified options.
    /// </summary>
    /// <param name="options">Options for configuring the model. If null, default options are used.</param>
    /// <remarks>
    /// For Beginners:
    /// This constructor sets up a new Unobserved Components Model with your chosen settings.
    /// It initializes all the internal structures needed for the model to work.
    /// 
    /// You can customize:
    /// - Whether to include cyclical patterns
    /// - How many seasonal periods to use (e.g., 7 for weekly, 12 for monthly, 4 for quarterly)
    /// - How many iterations to run when fitting the model
    /// - Whether to automatically optimize the model parameters
    /// 
    /// If you don't provide options, the model will use reasonable default settings.
    /// </remarks>
    public UnobservedComponentsModel(UnobservedComponentsOptions<T, TInput, TOutput>? options = null)
        : base(options ??= new UnobservedComponentsOptions<T, TInput, TOutput>())
    {
        _ucOptions = (UnobservedComponentsOptions<T, TInput, TOutput>)Options;

        // Initialize model components
        _trend = new Vector<T>(_ucOptions.MaxIterations);
        _y = new Vector<T>(_ucOptions.MaxIterations);
        _seasonal = new Vector<T>(_ucOptions.MaxIterations);
        _cycle = new Vector<T>(_ucOptions.MaxIterations);
        _irregular = new Vector<T>(_ucOptions.MaxIterations);
        _fft = new FastFourierTransform<T>();
        _stateCovariance = Matrix<T>.Empty();
        _state = new Vector<T>(_ucOptions.MaxIterations);
        _stateTransition = Matrix<T>.Empty();
        _observationModel = Matrix<T>.Empty();
        _processNoise = Matrix<T>.Empty();
        _observationNoise = NumOps.Zero;
    }

    /// <summary>
    /// Initializes the trend, seasonal, cycle, and irregular components.
    /// </summary>
    /// <param name="y">The time series data.</param>
    /// <remarks>
    /// For Beginners:
    /// This private method creates the initial estimates for each component in your time series.
    /// These are educated guesses that give the model a starting point:
    /// 
    /// - For trend, it uses a simple moving average to capture the general direction
    /// - For seasonal components, it looks for patterns that repeat at regular intervals
    /// - For cycles, it identifies longer-term patterns that aren't tied to fixed periods
    /// - The irregular component is whatever remains after accounting for the other components
    /// 
    /// These initial estimates are rough approximations that will be refined during the 
    /// Kalman filtering and smoothing steps. Think of them as a first draft that gives
    /// the model something to work with before it starts its more sophisticated analysis.
    /// </remarks>
    private void InitializeComponents(Vector<T> y)
    {
        int n = y.Length;

        // Initialize trend using simple moving average
        int windowSize = Math.Min(n, 7); // Use a 7-day window or less if data is shorter
        _trend = MovingAverage(y, windowSize);

        // Initialize seasonal component
        if (_ucOptions.SeasonalPeriod > 1)
        {
            _seasonal = InitializeSeasonal(y, _trend);
        }
        else
        {
            _seasonal = new Vector<T>(n);
        }

        // Initialize cycle component (if applicable)
        if (_ucOptions.IncludeCycle)
        {
            _cycle = InitializeCycle(y, _trend, _seasonal);
        }
        else
        {
            _cycle = new Vector<T>(n);
        }

        // Initialize irregular component
        _irregular = Irregular(y);
    }

    /// <summary>
    /// Calculates a simple moving average of the data.
    /// </summary>
    /// <param name="data">The time series data.</param>
    /// <param name="windowSize">The size of the moving average window.</param>
    /// <returns>Vector of moving average values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method calculates a moving average, which is a simple way to smooth out
    /// short-term fluctuations and highlight longer-term trends.
    /// 
    /// For each point in your data, it takes the average of that point and several surrounding
    /// points (determined by the windowSize). For example, with a window size of 7, each value
    /// would be the average of itself and the 6 preceding values.
    /// 
    /// This helps identify the general direction of your data by reducing the impact of
    /// day-to-day or other short-term variations. The result is a smoother line that
    /// approximates the trend component.
    /// </remarks>
    private Vector<T> MovingAverage(Vector<T> data, int windowSize)
    {
        var engine = AiDotNetEngine.Current;
        int n = data.Length;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Trailing window sums: the series plus its copies delayed by 1 .. windowSize - 1 steps (zeros shifted in);
        // the first windowSize - 1 points average over the i + 1 points they have.
        int width = Math.Min(windowSize, n);
        var values = data.AsTensor();
        var sum = values;
        for (int lag = 1; lag < width; lag++)
        {
            var delayed = engine.TensorConcatenate(new[]
            {
                new Tensor<T>(new[] { lag }),
                engine.TensorSlice(values, new[] { 0 }, new[] { n - lag })
            }, 0);
            sum = engine.TensorAdd(sum, delayed);
        }

        var counts = engine.TensorClamp(
            engine.TensorArange<T>(1, n + 1, 1), NumOps.One, NumOps.FromDouble(width));
        return HeapVector(engine.TensorDivide(sum, counts));
    }

    /// <summary>
    /// Initializes the seasonal component using averaging across periods.
    /// </summary>
    /// <param name="y">The time series data.</param>
    /// <param name="trend">The estimated trend component.</param>
    /// <returns>Vector of initial seasonal component values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method estimates the initial seasonal pattern in your data.
    /// 
    /// It works by:
    /// 1. Subtracting the trend from your data to get the "de-trended" series
    /// 2. Grouping these values by their position in the seasonal cycle (e.g., by day of week)
    /// 3. Calculating the average value for each position
    /// 4. Adjusting these averages so they sum to zero (ensuring the seasonal component
    ///    doesn't affect the overall level)
    /// 
    /// For example, if you have weekly seasonality, it might find that Mondays are typically
    /// 5% below average, while Saturdays are 10% above average. These patterns repeat
    /// every period (e.g., every week), creating the seasonal component.
    /// </remarks>
    internal Vector<T> InitializeSeasonal(Vector<T> y, Vector<T> trend)
    {
        var engine = AiDotNetEngine.Current;
        int n = y.Length;
        int period = _ucOptions.SeasonalPeriod;
        int cycles = (n + period - 1) / period;
        int padded = cycles * period;
        var shape = new[] { cycles, period };

        // Seasonal index i: the mean detrended value over positions i, i + period, ...; laid out as [cycle, position]
        // with the incomplete last cycle zero-padded. Position i occurs in every cycle but the last unless the last
        // reaches it; the counts are integers (a 0/1 sum in a narrow T stops at 2048 in Half).
        var detrended = engine.TensorSubtract(y.AsTensor(), trend.AsTensor());
        var pad = new Tensor<T>(new[] { padded - n });
        var columns = engine.Reshape(PadEnd(detrended, pad), shape);
        int lastCycle = n - ((cycles - 1) * period);
        var counts = new Tensor<int>(
            Enumerable.Range(0, period).Select(i => i < lastCycle ? cycles : cycles - 1).ToArray(), new[] { period });

        // A narrow T (Half, BFloat16) sums in float: the sum over a long series of large values passes 65504 and turns
        // infinite, and a running Half sum drops every increment below its spacing. Only the means come back to T.
        Tensor<T> seasonalIndices;
        if (typeof(T) == typeof(Half) || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
        {
            var sums = engine.ReduceSum(columns.Cast<float>(), new[] { 0 }, false);
            seasonalIndices = engine.TensorDivide(sums, counts.Cast<float>()).Cast<T>();
        }
        else
        {
            var sums = engine.ReduceSum(columns, new[] { 0 }, false);
            seasonalIndices = engine.TensorDivide(sums, counts.Cast<T>());
        }

        // Normalize seasonal indices to sum to zero
        seasonalIndices = engine.TensorSubtractScalar(seasonalIndices, engine.TensorMean(seasonalIndices));

        // Apply seasonal indices to the full series
        var tiled = engine.Reshape(
            engine.TensorBroadcastTo(engine.Reshape(seasonalIndices, new[] { 1, period }), shape), new[] { padded });
        return HeapVector(engine.TensorSlice(tiled, new[] { 0 }, new[] { n }));
    }

    /// <summary>
    /// Initializes the cycle component using filtering techniques.
    /// </summary>
    /// <param name="y">The time series data.</param>
    /// <param name="trend">The estimated trend component.</param>
    /// <param name="seasonal">The estimated seasonal component.</param>
    /// <returns>Vector of initial cycle component values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method identifies longer-term cyclical patterns in your data after
    /// removing the trend and seasonal components.
    /// 
    /// It uses several steps:
    /// 1. First, it calculates what's left after removing trend and seasonal patterns
    /// 2. Then it applies a special filter (Hodrick-Prescott) to separate smooth changes from noise
    /// 3. Next, it uses a band-pass filter to focus on cycles within a specific length range
    /// 4. Finally, it normalizes the cycles to have a consistent scale
    /// 
    /// Cycles differ from seasonal patterns because they don't have fixed lengths -
    /// they might stretch or shrink over time. Think of business cycles with booms and busts
    /// that can last for varying periods, rather than calendar-based patterns like weekends or holidays.
    /// </remarks>
    private Vector<T> InitializeCycle(Vector<T> y, Vector<T> trend, Vector<T> seasonal)
    {
        var engine = AiDotNetEngine.Current;

        // Step 1: Calculate residuals after removing trend and seasonal components
        var residual = engine.TensorSubtract(y.AsTensor(), engine.TensorAdd(trend.AsTensor(), seasonal.AsTensor()));
        Vector<T> cycle = HeapVector(residual);

        // Step 2: Apply Hodrick-Prescott filter to separate cycle from noise
        cycle = HodrickPrescottFilter(cycle, _ucOptions.CycleLambda);

        // Step 3: Apply band-pass filter to isolate cycle frequencies
        cycle = BandPassFilter(cycle, _ucOptions.CycleMinPeriod, _ucOptions.CycleMaxPeriod);

        // Step 4: Normalize the cycle component
        T cycleMean = cycle.Average();
        T cycleStd = cycle.StandardDeviation();
        return HeapVector(engine.TensorDivideScalar(engine.TensorSubtractScalar(cycle.AsTensor(), cycleMean), cycleStd));
    }

    /// <summary>
    /// Applies a Hodrick-Prescott filter to separate trend and cyclical components.
    /// </summary>
    /// <param name="data">The time series data to filter.</param>
    /// <param name="lambda">The smoothing parameter.</param>
    /// <returns>The filtered data.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method applies the Hodrick-Prescott filter, which is a common technique
    /// for separating a time series into trend and cyclical components.
    /// 
    /// The filter works like a special kind of smoothing that balances two goals:
    /// 1. Making the trend component fit the data reasonably well
    /// 2. Making the trend component smooth (not too wiggly)
    /// 
    /// The lambda parameter controls this balance:
    /// - Higher values make the trend smoother but potentially less accurate
    /// - Lower values make the trend follow the data more closely but potentially less smooth
    /// 
    /// This filter is often used in economics to separate business cycles from long-term trends,
    /// but it's useful for many types of time series data.
    /// </remarks>
    internal Vector<T> HodrickPrescottFilter(Vector<T> data, double lambda)
        => ArimaEstimation.ToVector<T>(HodrickPrescottTrend(ArimaEstimation.ToDoubles(data), lambda));

    // Hodrick & Prescott (1997), statsmodels hpfilter: the trend solves (I + lambda D'D) trend = data, with D the
    // (n - 2) x n second-difference operator (rows [1, -2, 1]). The system is symmetric, positive definite and has two
    // bands below its diagonal, so its LDL' factor does too and the solution takes a few operations per value.
    private static double[] HodrickPrescottTrend(double[] data, double lambda)
    {
        int n = data.Length;
        double[] diagonal = new double[n], first = new double[n], second = new double[n];
        for (int i = 0; i < n; i++) diagonal[i] = 1.0;
        for (int row = 0; row + 2 < n; row++)
        {
            diagonal[row] += lambda;
            diagonal[row + 1] += 4.0 * lambda;
            diagonal[row + 2] += lambda;
            first[row + 1] -= 2.0 * lambda;
            first[row + 2] -= 2.0 * lambda;
            second[row + 2] += lambda;
        }

        // first[i] and second[i] are the entries (i, i - 1) and (i, i - 2), of the system and then of its factor.
        var trend = (double[])data.Clone();
        for (int i = 0; i < n; i++)
        {
            double far = i >= 2 ? second[i] / diagonal[i - 2] : 0.0;
            double near = i >= 1 ? (first[i] - (i >= 2 ? second[i] * first[i - 1] : 0.0)) / diagonal[i - 1] : 0.0;
            if (i >= 2)
            {
                diagonal[i] -= far * far * diagonal[i - 2];
                trend[i] -= far * trend[i - 2];
            }

            if (i >= 1)
            {
                diagonal[i] -= near * near * diagonal[i - 1];
                trend[i] -= near * trend[i - 1];
            }

            (first[i], second[i]) = (near, far);
        }

        for (int i = n - 1; i >= 0; i--)
        {
            trend[i] /= diagonal[i];
            if (i + 1 < n) trend[i] -= first[i + 1] * trend[i + 1];
            if (i + 2 < n) trend[i] -= second[i + 2] * trend[i + 2];
        }

        return trend;
    }

    /// <summary>
    /// Applies a band-pass filter to isolate specific frequency components.
    /// </summary>
    /// <param name="data">The time series data to filter.</param>
    /// <param name="minPeriod">The minimum period length to include.</param>
    /// <param name="maxPeriod">The maximum period length to include.</param>
    /// <returns>The filtered data.</returns>
    /// <remarks>
    /// For Beginners:
    /// This private method acts like a specialized music equalizer for your time series.
    /// Just as an equalizer can isolate certain sound frequencies (like bass or treble),
    /// this filter isolates cyclical patterns within a specific range of lengths.
    /// 
    /// It works by:
    /// 1. Converting your time series from the time domain to the frequency domain using
    ///    a mathematical technique called Fast Fourier Transform (FFT)
    /// 2. Keeping only the frequencies that correspond to cycles between minPeriod and maxPeriod
    /// 3. Converting back to the time domain
    /// 
    /// For example, you might use this to focus on economic cycles that last between 2 and 8 years,
    /// while removing shorter fluctuations and longer trends.
    /// </remarks>
    internal Vector<T> BandPassFilter(Vector<T> data, int minPeriod, int maxPeriod)
    {
        int n = data.Length;

        // Apply FFT
        Vector<Complex<T>> spectrum = _fft.Forward(data);

        // Keep the bins whose frequency lies in [1 / maxPeriod, 1 / minPeriod]. Bin i of a length-n transform is
        // frequency i / n for i <= n / 2 and the negative frequency -(n - i) / n above it; a real series needs both
        // halves kept or dropped together, so the test is on min(i, n - i) / n.
        double minFreq = 1.0 / maxPeriod;
        double maxFreq = 1.0 / minPeriod;
        var keep = Enumerable.Range(0, n)
            .Select(i => Math.Min(i, n - i) / (double)n)
            .Select(freq => freq >= minFreq && freq <= maxFreq)
            .ToArray();
        var passed = AiDotNetEngine.Current.TensorWhere(
            keep, spectrum.AsTensor(),
            new Tensor<Complex<T>>(Enumerable.Repeat(new Complex<T>(NumOps.Zero, NumOps.Zero), n).ToArray(), new[] { n })).ToVector();

        // Apply inverse FFT
        return _fft.Inverse(passed);
    }

    /// <summary>The series less the trend, seasonal and cycle components.</summary>
    private Vector<T> Irregular(Vector<T> y)
    {
        var engine = AiDotNetEngine.Current;
        return HeapVector(engine.TensorSubtract(
            y.AsTensor(), engine.TensorAdd(_trend.AsTensor(), engine.TensorAdd(_seasonal.AsTensor(), _cycle.AsTensor()))));
    }

    private static Tensor<T> PadEnd(Tensor<T> values, Tensor<T> padding)
        => padding.Length == 0 ? values : AiDotNetEngine.Current.TensorConcatenate(new[] { values, padding }, 0);

    /// <summary>A plain-heap copy of a 1-D engine result (training-arena buffers are recycled when training ends).</summary>
    private static Vector<T> HeapVector(Tensor<T> values)
    {
        var vector = new Vector<T>(values.Length);
        values.CopyTo(vector.AsWritableSpan());
        return vector;
    }

    /// <summary>The structure the options describe: a local linear trend, the seasonal and the cycle.</summary>
    private StructuralTimeSeriesLikelihood.Structure Structure()
    {
        // statsmodels bounds the cycle's frequency by the periods it allows: 2 pi / longest to 2 pi / shortest.
        int shortest = Math.Max(2, Math.Min(_ucOptions.CycleMinPeriod, _ucOptions.CycleMaxPeriod));
        int longest = Math.Max(shortest, Math.Max(_ucOptions.CycleMinPeriod, _ucOptions.CycleMaxPeriod));
        return new StructuralTimeSeriesLikelihood.Structure(
            _ucOptions.SeasonalPeriod, _ucOptions.IncludeCycle, 2.0 * Math.PI / longest, 2.0 * Math.PI / shortest);
    }

    /// <summary>
    /// The structure the model was fitted with, read off the fitted state rather than the options: the options
    /// object can be changed after training (setting <c>IncludeCycle</c> on a model fitted without a cycle used to
    /// make the filter read a cycle frequency past the end of the three fitted parameters). The parameter count
    /// (3, plus 1 for a seasonal, plus 2 for a cycle) fixes which components were fitted, and the transition's size
    /// (2 + period - 1, plus 2 for a cycle) the seasonal period. The frequency bounds only matter to the search.
    /// </summary>
    /// <exception cref="InvalidOperationException">The fitted parameters and transition do not describe one structure.</exception>
    private StructuralTimeSeriesLikelihood.Structure FittedStructure()
    {
        int count = _parameters.Length, k = _stateTransition.Rows;
        bool cycle = count >= 5;
        bool seasonal = count == 4 || count == 6;
        int period = seasonal ? k - 1 - (cycle ? 2 : 0) : 0;
        var s = new StructuralTimeSeriesLikelihood.Structure(period, cycle, 0.0, 0.0);
        if (count < 3 || count > 6 || s.ParameterCount != count || s.StateCount != k)
        {
            throw new InvalidOperationException(
                $"The fitted state ({count} parameters, {k} states) does not describe a structural model; retrain the model.");
        }

        return s;
    }

    /// <summary>
    /// The variances the likelihood search starts from, read off the moving-average decomposition: the irregular's
    /// variance, the variances of the first and second differences of the trend, of the seasonal's sum over a
    /// period, and of the cycle; the cycle's frequency in the middle of its bounds.
    /// </summary>
    private double[] DecompositionStart(StructuralTimeSeriesLikelihood.Structure s, double scale)
    {
        double[] trend = ArimaEstimation.ToDoubles(_trend);
        double[] seasonal = ArimaEstimation.ToDoubles(_seasonal);
        double[] cycle = ArimaEstimation.ToDoubles(_cycle);
        double[] irregular = ArimaEstimation.ToDoubles(_irregular);
        double floor = 1e-4 * scale;
        var start = new double[s.ParameterCount];
        start[0] = Math.Max(Variance(irregular), floor);
        double[] slope = ArimaEstimation.Difference(trend, 1);
        start[1] = Math.Max(Variance(slope), floor);
        start[2] = Math.Max(Variance(ArimaEstimation.Difference(slope, 1)), floor);
        if (s.Period >= 2)
        {
            var sums = new double[Math.Max(0, seasonal.Length - s.Period + 1)];
            for (int t = 0; t < sums.Length; t++) sums[t] = seasonal.Skip(t).Take(s.Period).Sum();
            start[s.SeasonalVarianceIndex] = Math.Max(Variance(sums), floor);
        }

        if (s.Cycle)
        {
            start[s.CycleVarianceIndex] = Math.Max(Variance(cycle), floor);
            start[s.FrequencyIndex] = 0.5 * (s.MinFrequency + s.MaxFrequency);
        }

        return start;
    }

    // The series with a line through every gap, for the starting values of the search only; the likelihood steps over gaps.
    private static double[] WithoutGaps(double[] series)
    {
        int[] seen = Enumerable.Range(0, series.Length).Where(t => !double.IsNaN(series[t])).ToArray();
        var complete = (double[])series.Clone();
        for (int t = 0, next = 0; t < series.Length; t++)
        {
            while (next < seen.Length - 1 && seen[next] < t) next++;
            if (!double.IsNaN(series[t])) continue;
            int after = seen[next], before = seen[Math.Max(next - 1, 0)];
            double share = t < after && t > before ? (t - before) / (double)(after - before) : t <= before ? 0.0 : 1.0;
            complete[t] = series[before] + share * (series[after] - series[before]);
        }

        return complete;
    }

    private static double Variance(double[] x)
    {
        if (x.Length < 2) return 0.0;
        double mean = x.Average();
        return x.Sum(v => (v - mean) * (v - mean)) / x.Length;
    }

    // Over the observed values: the remainder of a missing one is not known.
    private double IrregularDeviation()
    {
        var known = new Vector<T>(ArimaEstimation.ToDoubles(_irregular).Where(value => !double.IsNaN(value)).Select(NumOps.FromDouble).ToArray());
        return NumOps.ToDouble(known.StandardDeviation());
    }

    /// <summary>The fitted structural parameters as doubles.</summary>
    private double[] FittedParameters() => ArimaEstimation.ToDoubles(_parameters);

    private double ParameterOrZero(int index) => index < _parameters.Length ? FittedParameters()[index] : 0.0;

    /// <summary>
    /// Fills the smoothed components, the fitted state-space matrices and the state after the last observation from
    /// the fitted parameters.
    /// </summary>
    private void ApplyFit(StructuralTimeSeriesLikelihood.Structure s, double[] parameters, double[] y)
    {
        int k = s.StateCount, n = y.Length;
        _parameters = ArimaEstimation.ToVector<T>(parameters);

        // The smoothed states give the components; the filter is started from a variance a million times the
        // series' (numerically diffuse) because the backward recursion needs a proper start.
        double vague = 1e6 * (Math.Max(Variance(WithoutGaps(y)), 1e-12) + parameters.Take(s.VarianceCount).Sum());
        double[][] smoothed = StructuralTimeSeriesLikelihood.Smooth(s, parameters, y, vague);
        var trend = new double[n];
        var seasonal = new double[n];
        var cycle = new double[n];
        for (int t = 0; t < n; t++)
        {
            trend[t] = smoothed[t][0];
            if (s.Period >= 2) seasonal[t] = smoothed[t][2];
            if (s.Cycle) cycle[t] = smoothed[t][s.CycleStart];
        }

        _trend = ArimaEstimation.ToVector<T>(trend);
        _seasonal = ArimaEstimation.ToVector<T>(seasonal);
        _cycle = ArimaEstimation.ToVector<T>(cycle);
        _irregular = Irregular(_y);

        // The system matrices, for inspection: the transition column by column, the loading, the disturbance
        // variances, and the exact filter's prediction of the state after the last observation.
        _stateTransition = new Matrix<T>(k, k);
        var columns = new double[k][];
        for (int j = 0; j < k; j++)
        {
            columns[j] = new double[k];
            columns[j][j] = 1.0;
            StructuralTimeSeriesLikelihood.Advance(s, parameters, columns[j]);
        }

        for (int i = 0; i < k; i++) _stateTransition.SetRow(i, ArimaEstimation.ToVector<T>(columns.Select(column => column[i]).ToArray()));
        _observationModel = new Matrix<T>(1, k);
        _observationModel.SetRow(0, ArimaEstimation.ToVector<T>(StructuralTimeSeriesLikelihood.Loading(s)));
        var noise = new double[k];
        noise[0] = parameters[1];
        noise[1] = parameters[2];
        if (s.Period >= 2) noise[2] = parameters[s.SeasonalVarianceIndex];
        if (s.Cycle)
        {
            noise[s.CycleStart] = parameters[s.CycleVarianceIndex];
            noise[s.CycleStart + 1] = parameters[s.CycleVarianceIndex];
        }

        _processNoise = new Matrix<T>(k, k);
        for (int i = 0; i < k; i++)
        {
            var row = new double[k];
            row[i] = noise[i];
            _processNoise.SetRow(i, ArimaEstimation.ToVector<T>(row));
        }

        _observationNoise = NumOps.FromDouble(parameters[0]);
        _oneStep = null;
        StructuralTimeSeriesLikelihood.Filter(s, parameters, y, null, out double[] state, out double[][] covariance, out _startUpRows);
        _state = ArimaEstimation.ToVector<T>(state);
        _stateCovariance = new Matrix<T>(k, k);
        for (int i = 0; i < k; i++) _stateCovariance.SetRow(i, ArimaEstimation.ToVector<T>(covariance[i]));
    }

    private double[] OneStepPredictions()
    {
        var predictions = new double[_y.Length];
        StructuralTimeSeriesLikelihood.Filter(
            FittedStructure(), FittedParameters(), ArimaEstimation.ToDoubles(_y), predictions, out _, out _, out _);
        return predictions;
    }

    internal override int StartUpRows => _ucOptions.SmoothTrainingPredictions ? 0 : _startUpRows;

    /// <summary>
    /// Recomputes the components, the system matrices and the final state for the restored parameters, so the fitted
    /// span and the forecast belong to the same parameters.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        // A fitted model keeps the structure it was fitted with, even if its options changed since.
        var s = _stateTransition.Rows > 0 ? FittedStructure() : Structure();
        if (_y.Length > s.StateCount && _parameters.Length == s.ParameterCount)
        {
            ApplyFit(s, FittedParameters(), ArimaEstimation.ToDoubles(_y));
        }
    }

    /// <summary>The forecasts after the first <paramref name="length"/> values of a series, under the fitted model.</summary>
    private Vector<T> ForecastAfter(double[] series, int length, int steps)
    {
        var s = FittedStructure();
        double[] parameters = FittedParameters();
        StructuralTimeSeriesLikelihood.LogLikelihood(s, parameters, series.Take(length).ToArray(), out double[] state, out _);
        return ArimaEstimation.ToVector<T>(StructuralTimeSeriesLikelihood.Forecast(s, parameters, state, steps));
    }

    /// <summary>
    /// Makes predictions using the trained model.
    /// </summary>
    /// <param name="input">Input matrix containing time indices for prediction.</param>
    /// <returns>Vector of predicted values.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method generates predictions for future time points based on the decomposed
    /// components identified during training.
    /// 
    /// For each time point in the input:
    /// 1. It calls the PredictSingle method to generate a single prediction
    /// 2. It combines the trend, seasonal, cycle, and irregular components
    /// 
    /// The predictions incorporate all the patterns identified in your data, including:
    /// - The long-term trend direction
    /// - Seasonal patterns that repeat at fixed intervals
    /// - Cyclical patterns with varying periods
    /// - A reasonable amount of random variation
    /// 
    /// These comprehensive predictions reflect the full structure of your time series.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        int n = input.Rows;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        if (_trend.Length == 0 || _parameters.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        if (input.Columns == 0)
        {
            throw new ArgumentException("Input vector must contain at least one element (time index).", nameof(input));
        }

        // Each row's time, counted from the first training observation: its time index when training was given one.
        var engine = AiDotNetEngine.Current;
        int[] positions = TimePositions(input);
        int last = positions.Max();

        // In-sample: the one-step predictions, or the smoothed signal (trend + seasonal + cycle) when asked for. Beyond the
        // fitted span: the model's forecast from the end of training.
        int fitted = _trend.Length;
        var series = _ucOptions.SmoothTrainingPredictions
            ? engine.TensorAdd(_trend.AsTensor(), engine.TensorAdd(_seasonal.AsTensor(), _cycle.AsTensor()))
            : ArimaEstimation.ToVector<T>(_oneStep ??= OneStepPredictions()).AsTensor();
        if (last >= fitted)
        {
            series = engine.TensorConcatenate(new[] { series, Forecast(last - (fitted - 1), fitted - 1).AsTensor() }, 0);
        }

        return engine.TensorTake(series, new Tensor<int>(positions, new[] { n })).ToVector();
    }

    /// <summary>
    /// Evaluates the model's performance on test data.
    /// </summary>
    /// <param name="xTest">Test input matrix containing time indices.</param>
    /// <param name="yTest">Test target vector containing actual values.</param>
    /// <returns>Dictionary of evaluation metrics.</returns>
    /// <remarks>
    /// For Beginners:
    /// This method measures how well the model performs by comparing its predictions
    /// against actual values from a test dataset.
    /// 
    /// It calculates several common error metrics:
    /// 
    /// - MAE (Mean Absolute Error): The average absolute difference between predictions and actual values.
    ///   Lower is better. If MAE = 5, your predictions are off by 5 units on average.
    /// 
    /// - MSE (Mean Squared Error): The average of squared differences between predictions and actual values.
    ///   Lower is better, but squaring emphasizes large errors. MSE is useful for optimization.
    /// 
    /// - RMSE (Root Mean Squared Error): The square root of MSE, which gives errors in the same units
    ///   as your original data. For example, if forecasting sales in dollars, RMSE is also in dollars.
    /// 
    /// - R² (R-squared): The proportion of variance in the dependent variable explained by the model.
    ///   Values range from 0 to 1, with higher values indicating better fit. An R² of 0.75 means
    ///   the model explains 75% of the variation in the data.
    /// 
    /// These metrics together provide a comprehensive assessment of model performance.
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>
        {
            // Mean Absolute Error (MAE)
            ["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions),

            // Mean Squared Error (MSE)
            ["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions),

            // Root Mean Squared Error (RMSE)
            ["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions),

            // R-squared (R2)
            ["R2"] = StatisticsHelper<T>.CalculateR2(yTest, predictions)
        };

        return metrics;
    }
    /// <summary>
    /// Implements the model-specific training logic for the Unobserved Components Model.
    /// </summary>
    /// <param name="x">The input features matrix (typically time indices).</param>
    /// <param name="y">The target values (time series data).</param>
    /// <exception cref="ArgumentException">Thrown when the input data is invalid.</exception>
    /// <remarks>
    /// <para>
    /// This method handles the core training process for the UCM model, orchestrating
    /// the initialization, Kalman filtering, smoothing, and parameter optimization steps.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method coordinates the learning process for the model. It manages the different
    /// steps that transform your raw time series data into separate components (trend, seasonal,
    /// cycle, and irregular).
    /// 
    /// The process follows these main steps:
    /// 1. It makes initial guesses about the components using simple techniques
    /// 2. It sets up the mathematical structures needed for the Kalman filter
    /// 3. It runs the Kalman filter to refine these initial estimates 
    /// 4. It applies the Kalman smoother to further improve the estimates using future information
    /// 5. It checks if the estimates have stabilized (converged)
    /// 6. If requested, it optimizes the model parameters to better fit your specific data
    /// 
    /// When the training completes, your time series will be fully decomposed into its 
    /// component parts, which can then be used for analysis or forecasting.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        _y = y.Clone();
        int n = _y.Length;

        if (n < 2)
        {
            throw new ArgumentException("Time series must contain at least 2 observations for training.", nameof(y));
        }

        if (_ucOptions.SeasonalPeriod >= n)
        {
            throw new ArgumentException($"Seasonal period ({_ucOptions.SeasonalPeriod}) must be less than the number of observations ({n}).", nameof(_ucOptions));
        }

        var s = Structure();
        double[] series = ArimaEstimation.ToDoubles(_y);
        if (Array.Exists(series, double.IsInfinity))
        {
            throw new ArgumentException("The series holds an infinite value. Use NaN for a missing value.", nameof(y));
        }

        int observed = series.Count(value => !double.IsNaN(value));
        if (observed <= s.StateCount)
        {
            throw new ArgumentException(
                $"The model has {s.StateCount} diffuse states and needs more observations than that; the series has {observed}.", nameof(y));
        }

        // A first decomposition (moving-average trend, seasonal indices, filtered cycle) gives the variances the
        // likelihood search starts from.
        double[] complete = WithoutGaps(series);
        InitializeComponents(ArimaEstimation.ToVector<T>(complete));
        double scale = Variance(complete);
        if (!(scale > 0.0)) scale = 1.0;
        double[] decomposition = DecompositionStart(s, scale);
        double[] parameters = decomposition;

        if (_ucOptions.OptimizeParameters)
        {
            // The variances (and the cycle's frequency) that maximise the exact diffuse Gaussian likelihood, the
            // estimate statsmodels' UnobservedComponents makes, from the decomposition's start and from equal
            // variances of a tenth of the series', and from each variance in turn at a tenth with the others a hundred
            // times smaller: the likelihood of a structural model often has a second mode that trades the trend's
            // variance for the level's, and a single start can end in either.
            var starts = new List<double[]> { decomposition };
            for (int dominant = -1; dominant < s.VarianceCount; dominant++)
            {
                var start = new double[s.ParameterCount];
                for (int i = 0; i < s.VarianceCount; i++) start[i] = (dominant < 0 || i == dominant ? 0.1 : 1e-3) * scale;
                if (s.Cycle) start[s.FrequencyIndex] = decomposition[s.FrequencyIndex];
                starts.Add(start);
            }

            parameters = StructuralTimeSeriesLikelihood.Estimate(
                s, series, starts, scale, Math.Max(1, _ucOptions.MaxIterations), LikelihoodTolerance)
                ?? decomposition;
        }

        ApplyFit(s, parameters, series);
    }

    /// <summary>
    /// The improvement of the log-likelihood below which the search stops: the order of statsmodels' own stopping
    /// point, so the forecasts are within rounding of the maximum's.
    /// </summary>
    private const double LikelihoodTolerance = 1e-9;

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Generates a prediction for a single input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value for the specified time point.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentException">Thrown when the input index is invalid or out of range.</exception>
    /// <remarks>
    /// <para>
    /// This method combines the trend, seasonal, cycle, and irregular components to produce
    /// a prediction for a single time point.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method makes a prediction for a single point in time by adding together
    /// all the components the model has identified in your data:
    /// 
    /// - Trend component: The long-term direction (going up, down, or flat)
    /// - Seasonal component: Regular patterns tied to the calendar (like weekly or yearly cycles)
    /// - Cycle component: Longer-term patterns not tied to fixed periods (like business cycles)
    /// - Irregular component: Random variations or "noise" in the data
    /// 
    /// For example, if forecasting retail sales, the prediction might combine:
    /// - An upward trend (business growth)
    /// - A seasonal peak (December holiday shopping)
    /// - A downward cycle (current economic recession)
    /// - Some random variation
    /// 
    /// The result gives you a comprehensive forecast that accounts for all identified patterns.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        if (input.Length == 0)
        {
            throw new ArgumentException("Input vector must contain at least one element (time index).", nameof(input));
        }

        var row = new Matrix<T>(1, input.Length);
        row.SetRow(0, input);
        return Predict(row)[0];
    }

    /// <summary>
    /// Creates a new instance of the UnobservedComponentsModel class.
    /// </summary>
    /// <returns>A new instance of the UnobservedComponentsModel class.</returns>
    /// <remarks>
    /// <para>
    /// This factory method creates a new instance of the model with the same options
    /// as the current instance. It's used by Clone and DeepCopy methods.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of the model with the same settings
    /// but no trained components. It's like getting a blank copy of the original
    /// model's template.
    /// 
    /// This is used internally when you clone a model or make a deep copy.
    /// It ensures that the copy is of the exact same type as the original,
    /// with all the same configuration options.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options
        return new UnobservedComponentsModel<T, TInput, TOutput>(new UnobservedComponentsOptions<T, TInput, TOutput>(_ucOptions));
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <returns>The forecast values.</returns>
    /// <remarks>
    /// The training series is continued from the components fitted to it. Any other history is filtered and
    /// smoothed with the fitted transition and noise variances, on a copy of the model, and continued from the
    /// components that gives. (The inherited forecast handed <see cref="PredictSingle"/> lag features, which this
    /// model reads as a time index: on a series rising from 50 to 59 it forecast 25 falling to 5.)
    /// </remarks>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained || _y.Length == 0)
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

        if (history.Length == 0)
        {
            // An empty history leaves the filter at its zero starting mean, which is no forecast of anything.
            throw new ArgumentException("History must contain at least one observation.", nameof(history));
        }

        // The exact diffuse Kalman filter over the history at the fitted variances, carried forward.
        double[] values = ArimaEstimation.ToDoubles(history);
        return ForecastAfter(values, values.Length, steps);
    }

    /// <summary>
    /// Forecasts multiple steps into the future using the decomposed components.
    /// </summary>
    /// <param name="horizon">The number of time steps to forecast.</param>
    /// <param name="startIndex">The time index to start forecasting from (defaults to the end of the training data).</param>
    /// <returns>A vector containing the forecasted values.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentException">Thrown when horizon is not positive or startIndex is invalid.</exception>
    /// <remarks>
    /// <para>
    /// This method generates forecasts for multiple future time points by extending each component
    /// (trend, seasonal, cycle) based on its natural pattern and properties.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts values for multiple future time points by:
    /// 
    /// 1. Extending the trend component using its growth pattern
    /// 2. Repeating the seasonal component based on its period
    /// 3. Continuing the cycle component based on its frequency
    /// 4. Adding small random variations to represent the irregular component
    /// 
    /// For example, a 12-month forecast of retail sales might:
    /// - Continue the upward trend line
    /// - Repeat the December sales peak and summer slump
    /// - Account for the current phase of the business cycle
    /// - Include small random variations
    /// 
    /// The result is a comprehensive forecast that captures all the patterns
    /// identified in your historical data.
    /// </para>
    /// </remarks>
    // This published overload has an optional parameter and as many parameters as Forecast(history, steps); the
    // two cannot be confused, since their first arguments are an int and a vector.
#pragma warning disable RS0027
    public Vector<T> Forecast(int horizon, int startIndex = -1)
#pragma warning restore RS0027
    {
        if (_trend.Length == 0 || _parameters.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before forecasting.");
        }

        if (horizon <= 0)
        {
            throw new ArgumentException("Forecast horizon must be positive.", nameof(horizon));
        }

        // If startIndex is not specified, use the last point in the training data
        if (startIndex < 0)
        {
            startIndex = _trend.Length - 1;
        }

        if (startIndex < 0 || startIndex >= _trend.Length)
        {
            throw new ArgumentException($"Start index {startIndex} is out of range [0, {_trend.Length - 1}].", nameof(startIndex));
        }

        // The filter over the training values up to and including startIndex, carried forward.
        return ForecastAfter(ArimaEstimation.ToDoubles(_y), startIndex + 1, horizon);
    }

    /// <summary>
    /// Gets the decomposed components of the time series.
    /// </summary>
    /// <returns>A dictionary containing the trend, seasonal, cycle, and irregular components.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// This method provides access to the individual decomposed components identified by the model.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method gives you the separate pieces that make up your time series, like
    /// looking inside a watch to see all the gears and springs. You can examine:
    /// 
    /// - The trend component: The overall direction (going up, down, or flat)
    /// - The seasonal component: Regular patterns tied to the calendar
    /// - The cycle component: Longer-term patterns not tied to fixed periods
    /// - The irregular component: Random variations or "noise"
    /// 
    /// This decomposition helps you understand what's really driving your data and
    /// makes it easier to interpret and forecast.
    /// </para>
    /// </remarks>
    public Dictionary<string, Vector<T>> GetComponents()
    {
        if (_trend.Length == 0 || _seasonal.Length == 0 || _cycle.Length == 0 || _irregular.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before getting components.");
        }

        Dictionary<string, Vector<T>> components = new Dictionary<string, Vector<T>>
        {
            ["Trend"] = _trend.Clone(),
            ["Seasonal"] = _seasonal.Clone(),
            ["Cycle"] = _cycle.Clone(),
            ["Irregular"] = _irregular.Clone()
        };

        return components;
    }

    /// <summary>
    /// Resets the model to its untrained state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears all trained parameters and decomposed components,
    /// returning the model to its initial state.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method clears all the learning the model has done, basically
    /// giving you a fresh start. It's like erasing the whiteboard so you
    /// can use the same model to analyze a different time series.
    /// 
    /// After calling this method, you'll need to train the model again
    /// before making predictions.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();

        // Reset decomposed components
        _trend = new Vector<T>(0);
        _seasonal = new Vector<T>(0);
        _cycle = new Vector<T>(0);
        _irregular = new Vector<T>(0);
        _y = new Vector<T>(0);

        // Reset Kalman filter state
        _stateCovariance = Matrix<T>.Empty();
        _state = new Vector<T>(0);
        _stateTransition = Matrix<T>.Empty();
        _observationModel = Matrix<T>.Empty();
        _processNoise = Matrix<T>.Empty();
        _observationNoise = NumOps.Zero;
        _parameters = Vector<T>.Empty();
        _startUpRows = 0;
        _oneStep = null;
    }

    /// <summary>
    /// Gets metadata about the model, including its type, components, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the Unobserved Components Model, including its type,
    /// trained components (trend, seasonal, cycle), and configuration options. This metadata can be used
    /// for model selection, comparison, documentation, and serialization purposes.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This provides a summary of your model's settings and what it has learned.
    /// 
    /// The metadata includes:
    /// - The type of model (Unobserved Components Model)
    /// - Information about each component (trend, seasonal, cycle, irregular)
    /// - Configuration settings like seasonal period and whether cycles are included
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
                // Include information about model components
                { "HasTrend", _trend.Length > 0 },
                { "HasSeasonal", _seasonal.Length > 0 && _ucOptions.SeasonalPeriod > 1 },
                { "HasCycle", _cycle.Length > 0 && _ucOptions.IncludeCycle },
                { "TrendLength", _trend.Length },
                { "DataLength", _y.Length },
            
                // Include information about model configuration
                { "SeasonalPeriod", _ucOptions.SeasonalPeriod },
                { "IncludeCycle", _ucOptions.IncludeCycle },
                { "CycleMinPeriod", _ucOptions.CycleMinPeriod },
                { "CycleMaxPeriod", _ucOptions.CycleMaxPeriod },
                { "MaxIterations", _ucOptions.MaxIterations },
                { "OptimizeParameters", _ucOptions.OptimizeParameters },
            
                // Include statistical information if available
                { "TrendMean", _trend.Length > 0 ? Convert.ToDouble(_trend.Average()) : 0.0 },
                { "SeasonalAmplitude", _seasonal.Length > 0 ? Convert.ToDouble(NumOps.Subtract(_seasonal.Max(), _seasonal.Min())) : 0.0 },
                { "IrregularStdDev", _irregular.Length > 0 ? IrregularDeviation() : 0.0 },

                // The fitted variances (statsmodels' names), and the cycle's frequency when there is a cycle.
                { "IrregularVariance", ParameterOrZero(0) },
                { "LevelVariance", ParameterOrZero(1) },
                { "TrendVariance", ParameterOrZero(2) },
                { "SeasonalVariance", _ucOptions.SeasonalPeriod >= 2 ? ParameterOrZero(3) : 0.0 },
                { "CycleVariance", _ucOptions.IncludeCycle ? ParameterOrZero(_ucOptions.SeasonalPeriod >= 2 ? 4 : 3) : 0.0 },
                { "CycleFrequency", _ucOptions.IncludeCycle ? ParameterOrZero(_ucOptions.SeasonalPeriod >= 2 ? 5 : 4) : 0.0 }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }
}
