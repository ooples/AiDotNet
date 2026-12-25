using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies in time series using Spectral Residual method.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Spectral Residual is inspired by visual saliency detection in images.
/// It transforms the time series to the frequency domain, finds what's "unusual" in the
/// spectrum (the saliency), and transforms back to identify anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Apply FFT to convert time series to frequency domain
/// 2. Compute the log amplitude spectrum
/// 3. Extract spectral residual by subtracting smoothed spectrum
/// 4. Transform back to get saliency map (anomaly scores)
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Time series with recurring patterns at multiple frequencies
/// - When anomalies disrupt the normal frequency pattern
/// - Large-scale time series (efficient O(n log n) complexity)
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Window size: 3 (for spectrum smoothing)
/// - Score threshold: Based on contamination
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Microsoft's SR-CNN: Spectral Residual based anomaly detection.
/// Originally from Hou, X., Zhang, L. (2007). "Saliency Detection: A Spectral Residual Approach."
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Saliency Detection: A Spectral Residual Approach", "https://doi.org/10.1109/CVPR.2007.383267", Year = 2007, Authors = "Xiaodi Hou, Liqing Zhang")]
public class SpectralResidualDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _windowSize;

    /// <summary>
    /// Gets the window size for spectrum smoothing.
    /// </summary>
    public int WindowSize => _windowSize;

    // 1: the saliency map of Ren et al. (2019) as msanomalydetector computes it (SaliencyMap). Checkpoints written
    // before it carry no version; their threshold was calibrated on the earlier saliency and is refused on load.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "The series was padded with zeros before the transform, which adds a jump that is not in the data.";

    /// <summary>
    /// Creates a new Spectral Residual anomaly detector.
    /// </summary>
    /// <param name="windowSize">
    /// Window size for smoothing the log amplitude spectrum. Default is 3.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public SpectralResidualDetector(int windowSize = 3, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (windowSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(windowSize),
                "WindowSize must be at least 1. Recommended is 3.");
        }

        _windowSize = windowSize;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "Spectral Residual expects univariate time series (1 column).",
                nameof(X));
        }

        // Compute baseline statistics from training data
        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "Spectral Residual expects univariate time series (1 column).",
                nameof(X));
        }

        double[] values = X.GetColumn(0).AsTensor().Cast<double>().ToArray();
        return new Vector<double>(SaliencyMap(values, _windowSize)).AsTensor().Cast<T>().ToVector();
    }

    /// <summary>
    /// The spectral-residual saliency map of Ren et al. (2019), as Microsoft's reference implementation
    /// (msanomalydetector.spectral_residual_transform) computes it: with F the DFT of the series (no padding),
    /// A = |F| (amplitudes at or below 1e-8 set to 1e-8 and their log to 0), L = log A, R = L minus its trailing
    /// average over <paramref name="window"/> frequencies (fewer at the start), the saliency is
    /// |IDFT(F exp(R) / A)| (the spectrum with amplitude exp(R) and the original phase; the bins at or below 1e-8
    /// set to 0).
    /// </summary>
    internal static double[] SaliencyMap(double[] values, int window)
    {
        const double eps = 1e-8;
        int n = values.Length;
        if (n == 0) return Array.Empty<double>();

        var fft = new FastFourierTransform<double>();
        Complex<double>[] spectrum = fft.Forward(new Vector<double>(values)).ToArray();
        var magnitude = new double[n];
        var logMagnitude = new double[n];
        var tiny = new bool[n];
        for (int k = 0; k < n; k++)
        {
            double re = spectrum[k].Real, im = spectrum[k].Imaginary;
            magnitude[k] = Math.Sqrt(re * re + im * im);
            tiny[k] = magnitude[k] <= eps;
            if (tiny[k]) magnitude[k] = eps;
            logMagnitude[k] = tiny[k] ? 0 : Math.Log(magnitude[k]);
        }

        // Trailing average of the log amplitudes: the mean of the last min(k + 1, q) values, q = min(window, n).
        int q = Math.Min(window, n);
        var average = new double[n];
        double running = 0;
        for (int k = 0; k < n; k++)
        {
            running += logMagnitude[k];
            if (k >= q) running -= logMagnitude[k - q];
            average[k] = running / Math.Min(k + 1, q);
        }

        // The rescaled spectrum (amplitude exp(R), the original phase; the tiny bins 0), and its one complex inverse
        // transform. It has no conjugate symmetry once the residual reweights the bins, so the imaginary part counts.
        var rescaled = new Complex<double>[n];
        for (int k = 0; k < n; k++)
        {
            if (tiny[k])
            {
                rescaled[k] = new Complex<double>(0, 0);
                continue;
            }

            double factor = Math.Exp(logMagnitude[k] - average[k]) / magnitude[k];
            rescaled[k] = new Complex<double>(spectrum[k].Real * factor, spectrum[k].Imaginary * factor);
        }

        Complex<double>[] inverse = fft.InverseComplex(new Vector<Complex<double>>(rescaled)).ToArray();
        var saliency = new double[n];
        for (int t = 0; t < n; t++)
        {
            double re = inverse[t].Real, im = inverse[t].Imaginary;
            saliency[t] = Math.Sqrt(re * re + im * im);
        }

        return saliency;
    }
}
