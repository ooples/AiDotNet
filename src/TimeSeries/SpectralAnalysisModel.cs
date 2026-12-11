using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements spectral analysis for time series data, which transforms time domain signals into the frequency domain.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Spectral analysis is a technique used to analyze the frequency content of time series data. It helps identify
/// periodic patterns and dominant frequencies in the data by transforming it from the time domain to the frequency domain.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Spectral analysis is like breaking down a song into its individual notes. Just as a song is made up of different
/// notes played at different times, time series data can contain different patterns that repeat at different frequencies.
/// 
/// For example, if you analyze temperature data over several years, spectral analysis might reveal:
/// - A strong yearly cycle (frequency = 1/365 days) due to seasonal changes
/// - A daily cycle (frequency = 1/24 hours) due to day/night temperature differences
/// - Other cycles you might not notice just by looking at the raw data
/// 
/// This model uses the Fast Fourier Transform (FFT) algorithm to convert time data into frequency information,
/// showing you how strong each frequency component is in your data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var signalMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 } });
/// var signalVector = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
///
/// // Analyze frequency components in a time series signal
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SpectralAnalysisModel&lt;double&gt;(new SpectralAnalysisOptions&lt;double&gt;()))
///     .Build(signalMatrix, signalVector);
///
/// Vector&lt;double&gt; frequencies = result.GetFrequencies();
/// Vector&lt;double&gt; periodogram = result.GetPeriodogram();
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Spectral Analysis and Time Series", "https://doi.org/10.1016/C2013-0-03566-2", Year = 1981, Authors = "M. B. Priestley")]
public partial class SpectralAnalysisModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options for the spectral analysis model.
    /// </summary>
    private SpectralAnalysisOptions<T> _spectralOptions;

    /// <summary>
    /// The frequency values corresponding to each point in the periodogram.
    /// </summary>
    [Buffer]
    private Vector<T> _frequencies;

    /// <summary>
    /// The power spectral density (periodogram) values for each frequency.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _periodogram;

    /// <summary>
    /// The harmonic the predictions follow, fitted by least squares at the dominant frequency:
    /// [mean, cosine coefficient, sine coefficient, frequency in cycles per observation].
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _harmonic = new Vector<T>(0);

    /// <summary>
    /// Initializes a new instance of the SpectralAnalysisModel class with optional configuration options.
    /// </summary>
    /// <param name="options">The configuration options for spectral analysis. If null, default options are used.</param>
    public SpectralAnalysisModel(SpectralAnalysisOptions<T>? options = null) : base(options ?? new SpectralAnalysisOptions<T>())
    {
        _spectralOptions = (SpectralAnalysisOptions<T>)Options;
        _frequencies = new Vector<T>(1);
        _periodogram = new Vector<T>(1);
    }

    /// <summary>
    /// Returns the periodogram (power spectral density) as the prediction result.
    /// </summary>
    /// <param name="input">The input features matrix (not used in spectral analysis).</param>
    /// <returns>The periodogram (power spectral density) of the trained model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Unlike most prediction models, spectral analysis doesn't predict future values.
    /// Instead, it analyzes the frequency content of your data. This method simply returns
    /// the periodogram (the strength of each frequency component) that was calculated during training.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // Generate sinusoidal predictions using the dominant frequency component
        // for each input row (time index). This provides a time-domain reconstruction
        // from the spectral analysis.
        if (_harmonic == null || _harmonic.Length != 4)
        {
            throw new InvalidOperationException("Model must be trained before making predictions");
        }

        // Each row's time, counted from the first training observation (its time index when training had one).
        return ArimaEstimation.ToVector<T>(TimePositions(input).Select(t => HarmonicAt(t)).ToArray());
    }

    /// <summary>
    /// Gets the frequency values corresponding to each point in the periodogram.
    /// </summary>
    /// <returns>A vector of frequency values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method returns the frequencies that were analyzed in your data.
    /// Each value represents a frequency (how often a pattern repeats).
    /// For example, a frequency of 0.5 means the pattern repeats every 2 time units.
    /// </para>
    /// </remarks>
    public Vector<T> GetFrequencies()
    {
        return _frequencies;
    }

    /// <summary>
    /// Gets the periodogram (power spectral density) values for each frequency.
    /// </summary>
    /// <returns>A vector of periodogram values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method returns the "strength" of each frequency in your data.
    /// Higher values mean that frequency is more prominent in your data.
    /// By looking at which frequencies have the highest values, you can identify
    /// the most important repeating patterns in your time series.
    /// </para>
    /// </remarks>
    public Vector<T> GetPeriodogram()
    {
        return _periodogram;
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
    /// - The spectral analysis options (like FFT size and window function settings)
    /// - The calculated frequencies
    /// - The calculated periodogram (power spectral density)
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
    /// This allows you to train a model once and then use it many times without retraining.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Evaluates the performance of the trained model on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing (not used directly).</param>
    /// <param name="yTest">The actual time series data for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method compares the spectral analysis of your training data with the spectral analysis
    /// of your test data to see how similar they are. It calculates several metrics:
    /// 
    /// - MSE (Mean Squared Error): The average squared difference between the training and test periodograms
    /// - RMSE (Root Mean Squared Error): The square root of MSE, giving an error in the same units
    /// - MAE (Mean Absolute Error): The average absolute difference between the periodograms
    /// - R2 (R-squared): How well the training periodogram explains the variation in the test periodogram
    /// - Peak Frequency Difference: The difference between the dominant frequencies in both datasets
    /// 
    /// Lower values for MSE, RMSE, MAE, and Peak Frequency Difference indicate better model performance.
    /// Higher values for R2 (closer to 1) indicate better model performance.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        var results = new Dictionary<string, T>();

        // Compute spectral analysis for the test data
        var testSpectralAnalysis = new SpectralAnalysisModel<T>(_spectralOptions);
        testSpectralAnalysis.Train(xTest, yTest);

        // Calculate Mean Squared Error (MSE) between training and test periodograms
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(_periodogram, testSpectralAnalysis._periodogram);
        results["MSE"] = mse;

        // Calculate Root Mean Squared Error (RMSE)
        T rmse = StatisticsHelper<T>.CalculateRootMeanSquaredError(_periodogram, testSpectralAnalysis._periodogram);
        results["RMSE"] = rmse;

        // Calculate Mean Absolute Error (MAE)
        T mae = StatisticsHelper<T>.CalculateMeanAbsoluteError(_periodogram, testSpectralAnalysis._periodogram);
        results["MAE"] = mae;

        // Calculate R-squared
        T r2 = StatisticsHelper<T>.CalculateR2(_periodogram, testSpectralAnalysis._periodogram);
        results["R2"] = r2;

        // Calculate peak frequency difference
        T peakFreqDiff = StatisticsHelper<T>.CalculatePeakDifference(_frequencies, _periodogram,
                                                                     testSpectralAnalysis._frequencies,
                                                                     testSpectralAnalysis._periodogram);
        results["PeakFrequencyDifference"] = peakFreqDiff;

        return results;
    }

    /// <summary>
    /// Core implementation of the training logic for the spectral analysis model.
    /// </summary>
    /// <param name="x">The input features matrix (not used in spectral analysis).</param>
    /// <param name="y">The time series data to analyze.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method contains the actual implementation of the spectral analysis process.
    /// It takes your time series data and breaks it down into its frequency components,
    /// similar to how a prism breaks light into different colors. This helps identify
    /// which patterns (frequencies) are most prominent in your data.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Validate input
        if (y == null || y.Length == 0)
        {
            throw new ArgumentException("Time series data cannot be null or empty", nameof(y));
        }

        int n = y.Length;
        int nfft = _spectralOptions.NFFT;

        // If NFFT wasn't specified or is invalid, use the next power of 2 >= n
        if (nfft <= 0)
        {
            nfft = 1;
            while (nfft < n)
            {
                nfft *= 2;
            }
            _spectralOptions.NFFT = nfft;
        }

        // The periodogram of a series is the spectrum of its fluctuations: the mean is removed first (scipy's and
        // statsmodels' detrend='constant'), or its power swamps the zero-frequency bin and leaks into its neighbours.
        double[] values = ArimaEstimation.ToDoubles(y);
        double mean = values.Average();
        double[] centred = Array.ConvertAll(values, v => v - mean);

        double[] window = _spectralOptions.UseWindowFunction
            ? ArimaEstimation.ToDoubles(_spectralOptions.WindowFunction.Create(n))
            : Enumerable.Repeat(1.0, n).ToArray();
        double windowEnergy = window.Sum(w => w * w);

        // nfft points: zero-padded when longer than the series, truncated when shorter.
        var segment = new double[nfft];
        for (int i = 0; i < Math.Min(n, nfft); i++)
        {
            segment[i] = centred[i] * window[i];
        }

        Complex<double>[] spectrum = new FastFourierTransform<double>().Forward(new Vector<double>(segment)).ToArray();

        // One-sided power spectral density (scipy.signal.periodogram, scaling='density'):
        // P_k = c_k |X_k|^2 / (fs * sum w^2), with c_k = 2 for the bins whose negative-frequency twin is folded in
        // (all but zero frequency and, for an even nfft, the Nyquist frequency) and 1 otherwise.
        double fs = _spectralOptions.SamplingRate > 0 ? _spectralOptions.SamplingRate : 1.0;
        int bins = nfft / 2 + 1;
        var power = new double[bins];
        for (int k = 0; k < bins; k++)
        {
            double re = spectrum[k].Real, im = spectrum[k].Imaginary;
            bool folded = k > 0 && !(nfft % 2 == 0 && k == nfft / 2);
            power[k] = (folded ? 2.0 : 1.0) * (re * re + im * im) / (fs * windowEnergy);
        }

        _periodogram = ArimaEstimation.ToVector<T>(power);
        _frequencies = ArimaEstimation.ToVector<T>(Enumerable.Range(0, bins).Select(k => k * fs / nfft).ToArray());

        _harmonic = ArimaEstimation.ToVector<T>(FitHarmonic(values, power, nfft));

        // Populate ModelParameters from periodogram for GetParameters()
        ModelParameters = _periodogram.Clone();
    }

    /// <summary>
    /// Predicts a single value based on the dominant frequency component.
    /// </summary>
    /// <param name="input">The input vector containing a time index.</param>
    /// <returns>A predicted value based on the dominant frequency component.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Unlike traditional forecasting models, spectral analysis doesn't really predict future values.
    /// Instead, it identifies patterns in the data. This method tries to provide a prediction by:
    /// 1. Finding the strongest frequency component in your data
    /// 2. Using that frequency to generate a value at the time index you specified
    /// 
    /// This is primarily useful for synthetic data generation or simplified predictions
    /// based on the dominant cycle in your data.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        if (_harmonic == null || _harmonic.Length != 4)
        {
            throw new InvalidOperationException("Model must be trained before making predictions");
        }

        if (input == null || input.Length < 1)
        {
            throw new ArgumentException("Input vector must contain at least one element (time index)", nameof(input));
        }

        return NumOps.FromDouble(HarmonicAt(NumOps.ToDouble(input[0])));
    }

    /// <summary>
    /// Forecasts the <paramref name="steps"/> observations that follow <paramref name="history"/>, taken to start
    /// where the training series started: the fitted harmonic at times history.Length, history.Length + 1, ...
    /// </summary>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (_harmonic == null || _harmonic.Length != 4)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history == null) throw new ArgumentNullException(nameof(history));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");
        return ArimaEstimation.ToVector<T>(Enumerable.Range(history.Length, steps).Select(t => HarmonicAt(t)).ToArray());
    }

    // mean + a cos(2 pi f t) + b sin(2 pi f t).
    private double HarmonicAt(double time)
    {
        double[] h = ArimaEstimation.ToDoubles(_harmonic);
        double angle = 2.0 * Math.PI * h[3] * time;
        return h[0] + h[1] * Math.Cos(angle) + h[2] * Math.Sin(angle);
    }

    /// <summary>
    /// The harmonic regression at the periodogram's peak: the frequency is refined (golden-section search within one
    /// FFT bin either side of the peak bin) to the one whose least-squares fit of [1, cos, sin] leaves the smallest
    /// residual sum of squares, and the mean and the cosine and sine coefficients are that fit's. A pure sinusoid
    /// is reproduced exactly (amplitude, phase and level), which sqrt of the periodogram peak, with no phase and no
    /// mean, did not.
    /// </summary>
    private static double[] FitHarmonic(double[] values, double[] power, int nfft)
    {
        int n = values.Length;
        int peak = 1;
        for (int k = 2; k < power.Length; k++)
        {
            if (power[k] > power[peak]) peak = k;
        }

        if (power.Length <= 1 || n < 3)
        {
            return new[] { n > 0 ? values.Average() : 0.0, 0.0, 0.0, 0.0 };
        }

        double low = Math.Max((peak - 1.0) / nfft, 1e-12), high = Math.Min((peak + 1.0) / nfft, 0.5);
        double phi = (Math.Sqrt(5.0) - 1.0) / 2.0;
        double c = high - phi * (high - low), d = low + phi * (high - low);
        double fc = Residual(values, c, out _), fd = Residual(values, d, out _);
        for (int iteration = 0; iteration < 200 && high - low > 1e-15; iteration++)
        {
            if (fc < fd)
            {
                high = d; d = c; fd = fc; c = high - phi * (high - low); fc = Residual(values, c, out _);
            }
            else
            {
                low = c; c = d; fc = fd; d = low + phi * (high - low); fd = Residual(values, d, out _);
            }
        }

        double frequency = (low + high) / 2.0;
        Residual(values, frequency, out double[] beta);
        return new[] { beta[0], beta[1], beta[2], frequency };
    }

    // The residual sum of squares of the least-squares fit of values on [1, cos(2 pi f t), sin(2 pi f t)].
    private static double Residual(double[] values, double frequency, out double[] beta)
    {
        int n = values.Length;
        var columns = new double[3][];
        for (int c = 0; c < 3; c++) columns[c] = new double[n];
        for (int t = 0; t < n; t++)
        {
            double angle = 2.0 * Math.PI * frequency * t;
            columns[0][t] = 1.0;
            columns[1][t] = Math.Cos(angle);
            columns[2][t] = Math.Sin(angle);
        }

        beta = ArimaEstimation.LeastSquares(columns, values);
        double sum = 0.0;
        for (int t = 0; t < n; t++)
        {
            double residual = values[t] - beta[0] - beta[1] * columns[1][t] - beta[2] * columns[2][t];
            sum += residual * residual;
        }

        return sum;
    }

    /// <summary>
    /// Gets metadata about the model, including its type, parameters, and characteristics of the spectral analysis.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides a summary of the spectral analysis, including:
    /// - The configuration settings used (FFT size, window function type, etc.)
    /// - Statistics about the frequency analysis (dominant frequencies, frequency range, etc.)
    /// - Overall metrics that describe the spectrum
    /// 
    /// This information is useful for comparing different analyses, documenting your process,
    /// or sharing your findings with others.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        // Create a new metadata object
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>()
        };

        // Add configuration parameters
        metadata.AdditionalInfo["NFFT"] = _spectralOptions.NFFT;
        metadata.AdditionalInfo["UseWindowFunction"] = _spectralOptions.UseWindowFunction;
        metadata.AdditionalInfo["WindowFunctionType"] = _spectralOptions.WindowFunction?.GetWindowFunctionType().ToString() ?? "None";
        metadata.AdditionalInfo["OverlapPercentage"] = _spectralOptions.OverlapPercentage;

        // Only include sampling rate if it was specified
        if (NumOps.GreaterThan(NumOps.FromDouble(_spectralOptions.SamplingRate), NumOps.Zero))
        {
            metadata.AdditionalInfo["SamplingRate"] = Convert.ToDouble(_spectralOptions.SamplingRate);
        }

        // Add metadata about the frequencies and periodogram
        if (_frequencies != null && _frequencies.Length > 0 && _periodogram != null && _periodogram.Length > 0)
        {
            // Find dominant frequency (excluding DC component at index 0)
            int dominantIndex = 0;
            T maxPower = NumOps.Zero;
            int strongest = TimeSeriesEngineOps<T>.FirstStrictMaximumAbove(
                _periodogram.GetSubVector(1, _periodogram.Length - 1), maxPower);
            if (strongest >= 0)
            {
                dominantIndex = strongest + 1;
                maxPower = _periodogram[dominantIndex];
            }

            // Add frequency statistics
            metadata.AdditionalInfo["FrequencyCount"] = _frequencies.Length;
            metadata.AdditionalInfo["MinFrequency"] = Convert.ToDouble(_frequencies[0]);
            metadata.AdditionalInfo["MaxFrequency"] = Convert.ToDouble(_frequencies[_frequencies.Length - 1]);
            metadata.AdditionalInfo["DominantFrequency"] = Convert.ToDouble(_frequencies[dominantIndex]);
            metadata.AdditionalInfo["DominantFrequencyPower"] = Convert.ToDouble(maxPower);

            // Calculate the total power (sum of periodogram)
            T totalPower = Engine.Sum(_periodogram);
            metadata.AdditionalInfo["TotalPower"] = Convert.ToDouble(totalPower);

            // Calculate the spectral entropy as a measure of randomness: -Σ_{p > 0} q log q with q = p / total
            T logSum = NumOps.Zero;
            var powers = Tensor<T>.FromVector(_periodogram);
            var positive = Engine.TensorGreaterThan(powers, NumOps.Zero);
            if (Engine.TensorCountNonzero(positive) > 0)
            {
                // Non-positive powers are replaced by the total (q = 1, q log q = 0) and then masked out.
                var safe = Engine.TensorWhere(positive, powers, Engine.TensorFullLike(powers, totalPower));
                var normalizedPower = Engine.TensorDivideScalar(safe, totalPower);
                var terms = Engine.TensorMultiply(normalizedPower, Engine.TensorLog(normalizedPower));
                var masked = Engine.TensorWhere(positive, terms, Engine.TensorZerosLike(terms));
                logSum = NumOps.Subtract(logSum, Engine.TensorSum(masked));
            }
            metadata.AdditionalInfo["SpectralEntropy"] = Convert.ToDouble(logSum);
        }

        // Add the serialized model data
        // Deferred: the metadata object already exists here, so this is the
        // SetModelDataProvider form of ModelDataProvider = () => ... (#2096).
        metadata.SetModelDataProvider(() => SerializeForMetadata());

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the SpectralAnalysisModel with the same options.
    /// </summary>
    /// <returns>A new instance of the SpectralAnalysisModel.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of the spectral analysis model with the same
    /// configuration settings but no trained data. It's useful when you want to:
    /// - Analyze a different dataset with the same settings
    /// - Create multiple models with similar configurations
    /// - Reset the model to start fresh with the same options
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a deep copy of the options
        var newOptions = new SpectralAnalysisOptions<T>
        {
            NFFT = _spectralOptions.NFFT,
            UseWindowFunction = _spectralOptions.UseWindowFunction,
            OverlapPercentage = _spectralOptions.OverlapPercentage,
            SamplingRate = _spectralOptions.SamplingRate
        };

        // Copy the window function if one is specified
        if (_spectralOptions.WindowFunction != null)
        {
            newOptions.WindowFunction = WindowFunctionFactory.CreateWindowFunction<T>(
                _spectralOptions.WindowFunction.GetWindowFunctionType());
        }

        // Create a new instance with the copied options
        return new SpectralAnalysisModel<T>(newOptions);
    }
}
