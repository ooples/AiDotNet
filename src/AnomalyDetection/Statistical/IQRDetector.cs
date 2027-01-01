using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies using the Interquartile Range (IQR) method.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The IQR method is based on quartiles, which divide your data into four parts:
/// - Q1 (25th percentile): 25% of data is below this value
/// - Q3 (75th percentile): 75% of data is below this value
/// - IQR = Q3 - Q1: The range containing the middle 50% of data
///
/// Outliers are points below Q1 - k*IQR or above Q3 + k*IQR, where k is the multiplier (typically 1.5).
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Your data may not be normally distributed
/// - You want a robust method that isn't affected by extreme outliers
/// - This is the same method used in box plots
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Multiplier: 1.5 (identifies "mild" outliers)
/// - Use 3.0 for "extreme" outliers only
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Exploratory Data Analysis", "https://doi.org/10.1002/bimj.4710230408")]
public partial class IQRDetector<T> : AnomalyDetectorBase<T>
{
    // True for a detector from a file of a version that ignored features without spread. It keeps scoring that way.
    private bool _skipsConstantFeatures;

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        RegisterSkippedConstantFeatures(state, "IQRDetector._skipsConstantFeatures", skips => _skipsConstantFeatures = skips);
    };

    private protected override bool HasOwnThreshold => true;

    // The score is the distance outside the fences, so any positive score is an anomaly.
    private protected override double OwnThreshold => 0.0;

    // Not readonly: an ensemble builds this detector in Fit, so a fresh instance must learn its configuration from the saved state.
    private double _multiplier;
    [Buffer]
    private Vector<T>? _q1;
    [Buffer]
    private Vector<T>? _q3;
    [Buffer]
    private Vector<T>? _iqr;
    [Buffer]
    private Vector<T>? _lowerBounds;
    [Buffer]
    private Vector<T>? _upperBounds;

    /// <summary>
    /// Gets the IQR multiplier for determining outlier boundaries.
    /// </summary>
    public double Multiplier => _multiplier;

    /// <summary>
    /// Gets the Q1 (25th percentile) values for each feature.
    /// </summary>
    public Vector<T>? Q1 => _q1;

    /// <summary>
    /// Gets the Q3 (75th percentile) values for each feature.
    /// </summary>
    public Vector<T>? Q3 => _q3;

    /// <summary>
    /// Gets the IQR values for each feature.
    /// </summary>
    public Vector<T>? IQR => _iqr;

    /// <summary>
    /// Gets the lower bounds (Q1 - multiplier * IQR) for each feature.
    /// </summary>
    public Vector<T>? LowerBounds => _lowerBounds;

    /// <summary>
    /// Gets the upper bounds (Q3 + multiplier * IQR) for each feature.
    /// </summary>
    public Vector<T>? UpperBounds => _upperBounds;

    /// <summary>
    /// Creates a new IQR-based anomaly detector.
    /// </summary>
    /// <param name="multiplier">
    /// The multiplier applied to the IQR to determine outlier boundaries. Default is 1.5 (industry standard).
    /// Common values:
    /// - 1.5: "Mild" outliers (standard for box plots)
    /// - 3.0: "Extreme" outliers only
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by the fences set by <paramref name="multiplier"/> instead.
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility.</param>
    public IQRDetector(double multiplier = 1.5, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        RequirePositive(multiplier, nameof(multiplier), "Common values are 1.5 (mild outliers) or 3.0 (extreme outliers).");

        _multiplier = multiplier;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int nRows = X.Rows;
        int nFeatures = X.Columns;

        if (nRows > 0 && nFeatures > 0 && AnomalyTensorOps.IsDirectCpu<T>()
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                FitQuartilesDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(X.AsSpan())), nRows, nFeatures, _multiplier);
            }
            else
            {
                FitQuartilesFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(X.AsSpan())), nRows, nFeatures, (float)_multiplier);
            }
        }
        else
        {
            T multiplierT = NumOps.FromDouble(_multiplier);

            // Calculate quartiles for each feature
            var engine = Engine;
            var (sorted, _) = engine.TensorSort(AnomalyTensorOps.ToTensor(X), 0, false);
            var q1 = AnomalyTensorOps.SortedColumnQuantile(sorted, 0.25);
            var q3 = AnomalyTensorOps.SortedColumnQuantile(sorted, 0.75);
            var iqr = engine.TensorSubtract(q3, q1);
            var spread = engine.TensorMultiplyScalar(iqr, multiplierT);
            _q1 = q1.ToVector();
            _q3 = q3.ToVector();
            _iqr = iqr.ToVector();

            // Lower bound = Q1 - k * IQR, upper bound = Q3 + k * IQR
            _lowerBounds = engine.TensorSubtract(q1, spread).ToVector();
            _upperBounds = engine.TensorAdd(q3, spread).ToVector();
        }

        _skipsConstantFeatures = false;
        // Calculate anomaly scores for training data and set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    private void FitQuartilesDouble(ref double srcBase, int rows, int cols, double multiplier)
    {
        var q1Arr = new double[cols];
        var q3Arr = new double[cols];
        var iqrArr = new double[cols];
        var loArr = new double[cols];
        var hiArr = new double[cols];
        var colBuf = ArrayPool<double>.Shared.Rent(rows);
        try
        {
            double pos1 = (rows - 1) * 0.25;
            int idx1 = (int)Math.Floor(pos1);
            double frac1 = pos1 - idx1;

            double pos3 = (rows - 1) * 0.75;
            int idx3 = (int)Math.Floor(pos3);
            double frac3 = pos3 - idx3;

            for (int c = 0; c < cols; c++)
            {
                for (int r = 0; r < rows; r++)
                {
                    colBuf[r] = Unsafe.Add(ref srcBase, r * cols + c);
                }
                Array.Sort(colBuf, 0, rows);

                double q1 = idx1 + 1 >= rows ? colBuf[idx1] : colBuf[idx1] * (1.0 - frac1) + colBuf[idx1 + 1] * frac1;
                double q3 = idx3 + 1 >= rows ? colBuf[idx3] : colBuf[idx3] * (1.0 - frac3) + colBuf[idx3 + 1] * frac3;
                double iqr = q3 - q1;
                double spread = iqr * multiplier;
                q1Arr[c] = q1;
                q3Arr[c] = q3;
                iqrArr[c] = iqr;
                loArr[c] = q1 - spread;
                hiArr[c] = q3 + spread;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
        }

        _q1 = Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref q1Arr));
        _q3 = Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref q3Arr));
        _iqr = Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref iqrArr));
        _lowerBounds = Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref loArr));
        _upperBounds = Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref hiArr));
    }

    private void FitQuartilesFloat(ref float srcBase, int rows, int cols, float multiplier)
    {
        var q1Arr = new float[cols];
        var q3Arr = new float[cols];
        var iqrArr = new float[cols];
        var loArr = new float[cols];
        var hiArr = new float[cols];
        var colBuf = ArrayPool<float>.Shared.Rent(rows);
        try
        {
            float pos1 = (rows - 1) * 0.25f;
            int idx1 = (int)Math.Floor(pos1);
            float frac1 = pos1 - idx1;

            float pos3 = (rows - 1) * 0.75f;
            int idx3 = (int)Math.Floor(pos3);
            float frac3 = pos3 - idx3;

            for (int c = 0; c < cols; c++)
            {
                for (int r = 0; r < rows; r++)
                {
                    colBuf[r] = Unsafe.Add(ref srcBase, r * cols + c);
                }
                Array.Sort(colBuf, 0, rows);

                float q1 = idx1 + 1 >= rows ? colBuf[idx1] : colBuf[idx1] * (1.0f - frac1) + colBuf[idx1 + 1] * frac1;
                float q3 = idx3 + 1 >= rows ? colBuf[idx3] : colBuf[idx3] * (1.0f - frac3) + colBuf[idx3 + 1] * frac3;
                float iqr = q3 - q1;
                float spread = iqr * multiplier;
                q1Arr[c] = q1;
                q3Arr[c] = q3;
                iqrArr[c] = iqr;
                loArr[c] = q1 - spread;
                hiArr[c] = q3 + spread;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colBuf);
        }

        _q1 = Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref q1Arr));
        _q3 = Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref q3Arr));
        _iqr = Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref iqrArr));
        _lowerBounds = Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref loArr));
        _upperBounds = Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref hiArr));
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

        var iqr = _iqr ?? throw new InvalidOperationException("_iqr has not been initialized.");
        var lowerBounds = _lowerBounds ?? throw new InvalidOperationException("_lowerBounds has not been initialized.");
        var upperBounds = _upperBounds ?? throw new InvalidOperationException("_upperBounds has not been initialized.");

        // Score = max deviation outside the IQR bounds normalized by IQR (constant, zero-IQR features skipped)
        return AnomalyTensorOps.MaxOutsideBand(X, lowerBounds.AsTensor(), upperBounds.AsTensor(), iqr.AsTensor(),
            _skipsConstantFeatures);
    }
}
