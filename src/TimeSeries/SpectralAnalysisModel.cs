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
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _frequencies;

    /// <summary>
    /// The power spectral density (periodogram) values for each frequency.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _periodogram;

    /// <summary>
    /// The harmonic the predictions follow, fitted by least squares at the dominant frequency:
    /// [mean, cosine coefficient, sine coefficient, frequency in cycles per observation]. It is fitted when a prediction first
    /// needs it, because it takes longer than the spectrum itself; null until then.
    /// </summary>
    [Scratch]
    private double[]? _harmonic;

    /// <summary>The training series, which the harmonic is fitted to; empty before training.</summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _series = new Vector<T>(0);

    /// <summary>
    /// The time axis the harmonic is evaluated on, saved with the fitted model:
    /// [1 when the training rows carried an evenly spaced time index in their first column (else 0), its first
    /// value, its step, the number of training observations]; empty before training. Kept in double precision
    /// because time stamps can be far larger than <typeparamref name="T"/> resolves.
    /// </summary>
    private double[] _timeAxis = Array.Empty<double>();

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
        EnsureFitted();
        if (input == null) throw new ArgumentNullException(nameof(input));

        // Each row's time, counted from the first training observation (its time index when training had one).
        return ArimaEstimation.ToVector<T>(
            Positions(ArimaEstimation.FirstColumn(input), input.Rows).Select(t => HarmonicAt(t)).ToArray());
    }

    /// <summary>
    /// The time of each of <paramref name="rows"/> rows whose first column is <paramref name="column"/>, counted
    /// from the first training observation: with a time index learned in training, a row's own time index mapped
    /// through that axis's start and step; without one (or for a placeholder column of several equal values)
    /// row <c>i</c> is the <c>i</c>-th time from the start of training. The same mapping as
    /// <see cref="TimeSeriesModelBase{T}"/>'s time positions, from the time axis saved with this model, so it
    /// survives a save and load.
    /// </summary>
    private int[] Positions(double[] column, int rows)
    {
        bool known = _timeAxis.Length == 4 && _timeAxis[0] != 0.0;
        bool placeholder = column.Length > 1 && column.All(v => v == column[0]);
        if (!known || column.Length != rows || placeholder)
        {
            return Enumerable.Range(0, rows).ToArray();
        }

        return ArimaEstimation.ResolvePositions(column, rows, true, _timeAxis[1], _timeAxis[2], (int)_timeAxis[3]);
    }

    /// <exception cref="InvalidOperationException">The model has not been trained, or has been reset.</exception>
    private void EnsureFitted()
    {
        if (!IsTrained || _series.Length == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions");
        }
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
    /// Clears the fitted spectrum, harmonic and time axis, so no prediction method can use a discarded fit.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _frequencies = new Vector<T>(1);
        _periodogram = new Vector<T>(1);
        _harmonic = null;
        _series = new Vector<T>(0);
        _timeAxis = Array.Empty<double>();
    }

    /// <summary>
    /// Names the training series as missing when a trained checkpoint carries none, so the load fails with a retrain
    /// message.
    /// </summary>
    /// <remarks>
    /// An older checkpoint restores its periodogram and skips the series it does not contain. A periodogram has no phase, so the harmonic cannot be rebuilt from it, and the old prediction (the
    /// square root of the peak power on a sine with no phase or mean) was wrong; loading such a checkpoint as a
    /// trained model that rejects every prediction would only defer the failure, so the load fails instead.
    /// </remarks>
    private protected override string? MissingFittedState() =>
        _series.Length == 0 ? "the training series its predictions are fitted to (a periodogram has no phase to rebuild it from)" : null;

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
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual time series data for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tells you how close the model's predictions are to the actual values (MAE, MSE, RMSE and the other measures
    /// every time series model reports). PeakFrequencyDifference is the distance between the strongest frequency of the
    /// training series and that of the test series.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Dictionary<string, T> results = base.EvaluateModel(xTest, yTest);
        var testSpectralAnalysis = new SpectralAnalysisModel<T>(_spectralOptions);
        testSpectralAnalysis.Train(xTest, yTest);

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
        double[] values = ArimaEstimation.ToDoubles(y);
        bool finite = true;
        foreach (double value in values) finite &= Math.Abs(value) <= double.MaxValue;
        if (!finite)
        {
            throw new ArgumentException("A spectrum needs every value of the series; fill the missing or infinite values first.", nameof(y));
        }

        // scipy.signal.welch: segments of nfft samples, each with its own mean removed; their densities are averaged. A
        // series no longer than nfft is one segment, zero-padded: scipy.signal.periodogram.
        int nfft = _spectralOptions.NFFT == 0 ? n : _spectralOptions.NFFT;
        if (nfft < 1 || _spectralOptions.NFFT == 1)
        {
            throw new ArgumentException($"NFFT must be 0 (the whole series) or at least 2, but is {_spectralOptions.NFFT}.");
        }

        if (_spectralOptions.OverlapPercentage < 0 || _spectralOptions.OverlapPercentage > 99)
        {
            throw new ArgumentException($"OverlapPercentage must lie between 0 and 99, but is {_spectralOptions.OverlapPercentage}.");
        }

        double fs = _spectralOptions.SamplingRate;
        if (!(fs > 0.0) || double.IsInfinity(fs))
        {
            throw new ArgumentException($"SamplingRate must be positive and finite, but is {fs}.");
        }

        int m = Math.Min(n, nfft);
        int hop = Math.Max(1, m - (int)((long)m * _spectralOptions.OverlapPercentage / 100));
        double[] window = AnalysisWindow(m);
        int bins = nfft / 2 + 1;
        double[] power = Density(values, hop, window, nfft, fs);

        _periodogram = ArimaEstimation.ToVector<T>(power);
        _frequencies = ArimaEstimation.ToVector<T>(Enumerable.Range(0, bins).Select(k => k * fs / nfft).ToArray());

        _series = y.Clone();
        _harmonic = null;

        // The time axis Predict maps time stamps through, saved with the fit.
        var (known, start, step) = LearnedTimeAxis;
        _timeAxis = new[] { known ? 1.0 : 0.0, start, step, n };

        // Populate ModelParameters from periodogram for GetParameters()
        ModelParameters = _periodogram.Clone();
    }

    /// <summary>
    /// The taper for <paramref name="length"/> analysed samples: the configured window function, or a rectangular
    /// (boxcar) window when none is used. A tapering window is zero at both ends, so for one or two samples it
    /// has no energy (a two-sample Hann window is [0, 0]) and every density would be 0 / 0; such a short segment
    /// is analysed with the rectangular window instead. Any other window whose energy is not positive and finite
    /// is rejected before the model's output is touched.
    /// </summary>
    /// <exception cref="InvalidOperationException">The configured window has no usable energy.</exception>
    private double[] AnalysisWindow(int length)
    {
        var rectangular = Enumerable.Repeat(1.0, length).ToArray();
        if (!_spectralOptions.UseWindowFunction || _spectralOptions.WindowFunction == null)
        {
            return rectangular;
        }

        if (length == 1) return rectangular;

        // The periodic window of spectral analysis, as in scipy.signal.get_window: the symmetric one of length + 1 samples
        // without its last.
        double[] window = ArimaEstimation.ToDoubles(_spectralOptions.WindowFunction.Create(length + 1)).Take(length).ToArray();
        double energy = 0.0;
        bool finite = window.Length == length;
        foreach (double w in window)
        {
            finite &= !double.IsNaN(w) && !double.IsInfinity(w);
            energy += w * w;
        }

        if (finite && energy > 0.0 && !double.IsInfinity(energy))
        {
            return window;
        }

        throw new InvalidOperationException(
            $"The {_spectralOptions.WindowFunction.GetWindowFunctionType()} window of {length} samples has no " +
            "usable energy (its squared values do not sum to a positive finite number), so it cannot normalise a " +
            "power spectral density. Use another window, or set UseWindowFunction to false.");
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
        EnsureFitted();

        if (input == null || input.Length < 1)
        {
            throw new ArgumentException("Input vector must contain at least one element (time index)", nameof(input));
        }

        // The time index goes through the same mapping as a one-row Predict, so a series trained on time stamps
        // 1..120 evaluates stamp 121 at observation 120 either way. Without a learned time axis the value is
        // taken as the observation position itself.
        double time = NumOps.ToDouble(input[0]);
        bool known = _timeAxis.Length == 4 && _timeAxis[0] != 0.0;
        return NumOps.FromDouble(HarmonicAt(known ? Positions(new[] { time }, 1)[0] : time));
    }

    /// <summary>
    /// Forecasts the <paramref name="steps"/> observations that follow <paramref name="history"/>, taken to start
    /// where the training series started: the fitted harmonic at times history.Length, history.Length + 1, ...
    /// </summary>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained || _series.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history == null) throw new ArgumentNullException(nameof(history));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");
        return ArimaEstimation.ToVector<T>(Enumerable.Range(history.Length, steps).Select(t => HarmonicAt(t)).ToArray());
    }

    // The mean one-sided power spectral density of the segments that start every `hop` samples (scipy's scaling='density'):
    // P_k = c_k |X_k|^2 / (fs * sum w^2), with c_k = 2 for the bins whose negative-frequency twin is folded in (all but zero
    // frequency and, for an even nfft, the Nyquist frequency) and 1 otherwise. Each segment's mean is removed first, or its power
    // swamps the zero-frequency bin and leaks into its neighbours.
    private static double[] Density(double[] values, int hop, double[] window, int nfft, double fs)
    {
        double energy = 0.0;
        foreach (double w in window) energy += w * w;
        int segments = ((values.Length - window.Length) / hop) + 1, bins = (nfft / 2) + 1;
        var power = new double[bins];
        if (nfft == 1)
        {
            return power;
        }

        void Load(int segment, double[] into, int at)
        {
            int from = segment * hop;
            double mean = 0.0;
            for (int i = 0; i < window.Length; i++) mean += values[from + i];
            mean /= window.Length;
            for (int i = 0; i < window.Length; i++) into[at + i] = (values[from + i] - mean) * window[i];
        }

        // A few transforms go in one call.
        if ((nfft & (nfft - 1)) == 0)
        {
            int block = (int)Math.Max(1, Math.Min(segments, 8192L / nfft));
            for (int first = 0; first < segments; first += block)
            {
                int count = Math.Min(block, segments - first);
                var padded = new double[count * nfft];
                for (int row = 0; row < count; row++) Load(first + row, padded, row * nfft);
                ReadOnlySpan<double> half = AiDotNetEngine.Current.RFFT(new Tensor<double>(padded, new[] { count, nfft })).AsSpan();
                for (int row = 0; row < count; row++)
                {
                    ReadOnlySpan<double> pairs = half.Slice(row * 2 * bins, 2 * bins);
                    for (int k = 0; k < bins; k++) power[k] += (pairs[2 * k] * pairs[2 * k]) + (pairs[(2 * k) + 1] * pairs[(2 * k) + 1]);
                }
            }
        }
        else
        {
            // Two segments share a complex transform Z, one as its real and one as its imaginary part. Their spectra then satisfy
            // |A_k|^2 + |B_k|^2 = (|Z_k|^2 + |Z_(nfft-k)|^2) / 2, and only that sum is needed.
            int pairs = (segments + 1) / 2, block = (int)Math.Max(1, Math.Min(pairs, 65536L / nfft));
            for (int first = 0; first < pairs; first += block)
            {
                int count = Math.Min(block, pairs - first);
                var real = new double[count * nfft];
                var imaginary = new double[count * nfft];
                for (int pair = 0; pair < count; pair++)
                {
                    int segment = 2 * (first + pair);
                    Load(segment, real, pair * nfft);
                    if (segment + 1 < segments) Load(segment + 1, imaginary, pair * nfft);
                }

                AiDotNetEngine.Current.FFT(
                    new Tensor<double>(real, new[] { count, nfft }), new Tensor<double>(imaginary, new[] { count, nfft }),
                    out Tensor<double> outReal, out Tensor<double> outImaginary);
                ReadOnlySpan<double> re = outReal.AsSpan(), im = outImaginary.AsSpan();
                for (int pair = 0; pair < count; pair++)
                {
                    int at = pair * nfft;
                    for (int k = 0; k < bins; k++)
                    {
                        int a = at + k, b = at + (k == 0 ? 0 : nfft - k);
                        power[k] += 0.5 * ((re[a] * re[a]) + (im[a] * im[a]) + (re[b] * re[b]) + (im[b] * im[b]));
                    }
                }
            }
        }

        double scale = 1.0 / (fs * energy * segments);
        for (int k = 0; k < bins; k++)
        {
            bool folded = k > 0 && !(nfft % 2 == 0 && k == nfft / 2);
            power[k] *= folded ? 2.0 * scale : scale;
        }

        return power;
    }

    // mean + a cos(2 pi f t) + b sin(2 pi f t).
    private double HarmonicAt(double time)
    {
        double[] h = _harmonic ??= FitHarmonic(ArimaEstimation.ToDoubles(_series));
        double angle = 2.0 * Math.PI * h[3] * time;
        return h[0] + h[1] * Math.Cos(angle) + h[2] * Math.Sin(angle);
    }

    /// <summary>
    /// The harmonic regression at the periodogram's peak: the frequency, within one FFT bin either side of the peak bin, whose
    /// least-squares fit of [1, cos, sin] leaves the smallest residual sum of squares, with that fit's mean and coefficients. A
    /// golden-section search closes in on it and Gauss-Newton steps finish, so a pure sinusoid is reproduced to rounding error.
    /// </summary>
    private double[] FitHarmonic(double[] values)
    {
        int n = values.Length;

        // The search starts from the peak of the whole series' spectrum on a grid at least four times finer than its bins,
        // whatever NFFT was asked for.
        int nfft = 1;
        while (nfft < 4L * n && nfft < 1 << 30) nfft *= 2;
        double[] power = Density(values, 1, AnalysisWindow(n), nfft, 1.0);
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
        double mean = values.Average();
        double[] centered = Array.ConvertAll(values, value => value - mean);
        double fc = ResidualAt(centered, c, out bool sharpC), fd = ResidualAt(centered, d, out bool sharpD);
        for (int iteration = 0; iteration < 200 && high - low > 1e-15 && !(iteration >= 10 && sharpC && sharpD); iteration++)
        {
            if (fc < fd)
            {
                high = d; d = c; fd = fc; sharpD = sharpC; c = high - phi * (high - low); fc = ResidualAt(centered, c, out sharpC);
            }
            else
            {
                low = c; c = d; fc = fd; sharpC = sharpD; d = low + phi * (high - low); fd = ResidualAt(centered, d, out sharpD);
            }
        }

        double frequency = (low + high) / 2.0;
        if (sharpC && sharpD) frequency = Polished(centered, frequency, 1.0 / nfft);
        Residual(values, frequency, out double[] beta);
        return new[] { beta[0], beta[1], beta[2], frequency };
    }

    // The sums a harmonic regression of centred values needs, about their means: of cos and sin, their products and theirs with
    // the values. The angle is stepped by a rotation, taken afresh every 64 steps so that rounding errors do not build up.
    private static void HarmonicSums(double[] values, double frequency, out double cc, out double cs, out double ss, out double yc, out double ys)
    {
        double omega = 2.0 * Math.PI * frequency, turnCos = Math.Cos(omega), turnSin = Math.Sin(omega);
        double cos = 1.0, sin = 0.0, sumC = 0.0, sumS = 0.0;
        cc = cs = ss = yc = ys = 0.0;
        for (int t = 0; t < values.Length; t++)
        {
            if ((t & 63) == 0) (cos, sin) = (Math.Cos(omega * t), Math.Sin(omega * t));
            sumC += cos;
            sumS += sin;
            cc += cos * cos;
            cs += cos * sin;
            ss += sin * sin;
            yc += values[t] * cos;
            ys += values[t] * sin;
            (cos, sin) = ((cos * turnCos) - (sin * turnSin), (sin * turnCos) + (cos * turnSin));
        }

        cc -= sumC * sumC / values.Length;
        cs -= sumC * sumS / values.Length;
        ss -= sumS * sumS / values.Length;
    }

    // The residual sum of squares of the harmonic regression of centred values, up to a constant. `sharp` is false when the
    // frequency is too close to 0 or to one half for the sums to tell cos, sin and the mean apart; the slower orthogonal fit is
    // used there.
    private static double ResidualAt(double[] centered, double frequency, out bool sharp)
    {
        HarmonicSums(centered, frequency, out double cc, out double cs, out double ss, out double yc, out double ys);
        double determinant = (cc * ss) - (cs * cs);
        sharp = determinant > 1e-8 * centered.Length * centered.Length;
        double total = 0.0;
        for (int t = 0; t < centered.Length; t++) total += centered[t] * centered[t];
        return sharp
            ? total - (((yc * yc * ss) - (2.0 * yc * ys * cs) + (ys * ys * cc)) / determinant)
            : Residual(centered, frequency, out _);
    }

    // Gauss-Newton steps on the frequency, the regression solved anew at each, from a start within a small part of a bin.
    private static double Polished(double[] centered, double start, double limit)
    {
        int n = centered.Length;
        double best = start, bestResidual = double.PositiveInfinity, frequency = start;
        for (int iteration = 0; iteration < 20; iteration++)
        {
            HarmonicSums(centered, frequency, out double cc, out double cs, out double ss, out double yc, out double ys);
            double determinant = (cc * ss) - (cs * cs);
            double a = ((yc * ss) - (ys * cs)) / determinant, b = ((ys * cc) - (yc * cs)) / determinant;

            // The residuals, and the fit's slope in the frequency with its projection on [1, cos, sin] taken out.
            double omega = 2.0 * Math.PI * frequency, turnCos = Math.Cos(omega), turnSin = Math.Sin(omega), middle = (n - 1) / 2.0;
            double cos = 1.0, sin = 0.0, sumC = 0.0, sumS = 0.0, sumG = 0.0, sumR = 0.0;
            double gc = 0.0, gs = 0.0, gg = 0.0, rg = 0.0, rr = 0.0;
            for (int t = 0; t < n; t++)
            {
                if ((t & 63) == 0) (cos, sin) = (Math.Cos(omega * t), Math.Sin(omega * t));
                double slope = 2.0 * Math.PI * (t - middle) * ((b * cos) - (a * sin));
                double residual = centered[t] - (a * cos) - (b * sin);
                sumC += cos;
                sumS += sin;
                sumG += slope;
                sumR += residual;
                gc += slope * cos;
                gs += slope * sin;
                gg += slope * slope;
                rg += residual * slope;
                rr += residual * residual;
                (cos, sin) = ((cos * turnCos) - (sin * turnSin), (sin * turnCos) + (cos * turnSin));
            }

            double left = rr - (sumR * sumR / n);
            if (!(left < bestResidual)) break;
            (best, bestResidual) = (frequency, left);
            gc -= sumG * sumC / n;
            gs -= sumG * sumS / n;
            double curvature = gg - (sumG * sumG / n) - (((gc * gc * ss) - (2.0 * gc * gs * cs) + (gs * gs * cc)) / determinant);
            double step = (rg - (sumR * sumG / n)) / curvature;
            if (!(curvature > 0.0) || double.IsNaN(step) || Math.Abs(frequency + step - start) > limit) break;
            frequency += step;
        }

        return best;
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
        if (_frequencies != null && _frequencies.Length > 1 && _periodogram != null && _periodogram.Length > 0)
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

            // The total power is the integral of the density over frequency: the sum of the bins times the bin width
            // fs / nfft (the spacing of the frequencies training produced), so it does not grow with zero padding.
            // The plain sum still normalises the spectral entropy below.
            T totalPower = Engine.Sum(_periodogram);
            double binWidth = _frequencies.Length > 1
                ? Convert.ToDouble(_frequencies[1]) - Convert.ToDouble(_frequencies[0])
                : (_spectralOptions.SamplingRate > 0 ? _spectralOptions.SamplingRate : 1.0) / Math.Max(1, _spectralOptions.NFFT);
            metadata.AdditionalInfo["TotalPower"] = Convert.ToDouble(totalPower) * binWidth;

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
        return new SpectralAnalysisModel<T>(_spectralOptions);
    }
}
