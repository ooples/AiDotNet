using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Preprocessing.Scalers;

namespace AiDotNet.Preprocessing.OutlierHandling;

/// <summary>
/// Clips outliers based on Z-score (standard deviation) bounds.
/// </summary>
/// <remarks>
/// <para>
/// ZScoreClipper identifies outliers as values that deviate from the mean by more than
/// a specified number of standard deviations. Values beyond this threshold are clipped
/// to the boundary values.
/// </para>
/// <para>
/// <b>How It Works:</b>
/// For each feature:
/// 1. Calculate the mean and standard deviation
/// 2. Compute bounds: [mean - threshold*std, mean + threshold*std]
/// 3. Clip values outside these bounds
/// </para>
/// <para>
/// <b>For Beginners:</b> Z-score measures how many standard deviations a value is from the mean.
/// - A Z-score of 0 means the value equals the mean
/// - A Z-score of 2 means the value is 2 standard deviations above the mean
/// - A Z-score of -3 means the value is 3 standard deviations below the mean
///
/// This clipper replaces extreme values (those with high absolute Z-scores) with
/// the boundary values, reducing the impact of outliers while preserving data size.
/// </para>
/// <para>
/// <b>Common Thresholds:</b>
/// - 2.0: Aggressive (clips ~5% of normally distributed data)
/// - 3.0: Standard (clips ~0.3% of normally distributed data)
/// - 3.5: Conservative (clips ~0.05% of normally distributed data)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ZScoreClipper<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _threshold;

    // Fitted parameters
    private Vector<T>? _means;
    private Vector<T>? _stds;
    private Vector<T>? _lowerBounds;
    private Vector<T>? _upperBounds;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the Z-score threshold for clipping.
    /// </summary>
    public double Threshold => _threshold;

    /// <summary>
    /// Gets the computed means for each feature.
    /// </summary>
    public Vector<T>? Means => _means;

    /// <summary>
    /// Gets the computed standard deviations for each feature.
    /// </summary>
    public Vector<T>? StandardDeviations => _stds;

    /// <summary>
    /// Gets the computed lower bounds for each feature.
    /// </summary>
    public Vector<T>? LowerBounds => _lowerBounds;

    /// <summary>
    /// Gets the computed upper bounds for each feature.
    /// </summary>
    public Vector<T>? UpperBounds => _upperBounds;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="ZScoreClipper{T}"/>.
    /// </summary>
    /// <param name="threshold">The Z-score threshold. Values beyond mean +/- threshold*std are clipped. Defaults to 3.0.</param>
    /// <param name="columnIndices">The column indices to clip, or null for all columns.</param>
    public ZScoreClipper(double threshold = 3.0, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold <= 0)
        {
            throw new ArgumentException("Threshold must be positive.", nameof(threshold));
        }

        _threshold = threshold;
    }

    /// <summary>
    /// Computes the mean and standard deviation for each feature.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && data.Rows > 0 && _nInputFeatures > 0)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, GetColumnsToProcess(_nInputFeatures));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, GetColumnsToProcess(_nInputFeatures));
                return;
            }
        }

        var mask = ScalerTensorOps.ColumnMask<T>(_nInputFeatures, GetColumnsToProcess(_nInputFeatures));

        // Mean and population standard deviation of each column (NaN is treated as missing).
        Tensor<T> mean;
        Tensor<T> std;
        if (data.Rows == 0 || _nInputFeatures == 0)
        {
            mean = new Tensor<T>(new[] { _nInputFeatures });
            std = new Tensor<T>(new[] { _nInputFeatures });
        }
        else
        {
            Tensor<T> constant;
            (mean, std, constant) = ScalerTensorOps.NanColumnMoments(Tensor<T>.FromMatrix(data));

            // A constant column (variance within floating-point error of zero, scikit-learn's _is_constant_feature)
            // has std 0: its ~1e-17 rounding-noise std otherwise gave every value a Z-score of +/-1.
            std = Engine.TensorWhere(constant, new Tensor<T>(std.Shape.ToArray()), std);
        }

        _means = ScalerTensorOps.MaskedParameters(mask, mean, NumOps.Zero);
        _stds = ScalerTensorOps.MaskedParameters(mask, std, NumOps.One);

        // Bounds mean -/+ threshold * std; a zero std (all values the same) and the pass-through columns get
        // the widest bounds (no clipping).
        var spread = Engine.TensorMultiplyScalar(std, NumOps.FromDouble(_threshold));
        var clips = Engine.TensorMultiply(mask, Engine.TensorGreaterThan(std, NumOps.Zero));
        _lowerBounds = ScalerTensorOps.MaskedParameters(clips, Engine.TensorSubtract(mean, spread), NumOps.MinValue);
        _upperBounds = ScalerTensorOps.MaskedParameters(clips, Engine.TensorAdd(mean, spread), NumOps.MaxValue);
    }

    /// <summary>
    /// Clips values to the computed Z-score bounds.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with outliers clipped.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("ZScoreClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _lowerBounds.Length);
        if (data.Rows == 0 || data.Columns == 0)
        {
            return new Matrix<T>(data.Rows, data.Columns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _lowerBounds, _upperBounds, GetColumnsToProcess(data.Columns));
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _lowerBounds, _upperBounds, GetColumnsToProcess(data.Columns));
            }
        }

        // Clip to bounds on the processed columns; the other columns pass through.
        var clipped = ScalerTensorOps.ClipColumns(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds);
        var mask = ScalerTensorOps.ColumnMask<T>(data.Columns, GetColumnsToProcess(data.Columns));
        return ScalerTensorOps.MergeColumns(mask, clipped, data);
    }

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ZScoreClipper does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }

    /// <summary>
    /// Calculates the Z-scores for all values in the data.
    /// </summary>
    /// <param name="data">The data to calculate Z-scores for.</param>
    /// <returns>A matrix of Z-scores.</returns>
    public Matrix<T> GetZScores(Matrix<T> data)
    {
        if (_means is null || _stds is null)
        {
            throw new InvalidOperationException("ZScoreClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _means.Length);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return GetZScoresDouble(data, _means, _stds, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return GetZScoresFloat(data, _means, _stds, GetColumnsToProcess(numColumns));
            }
        }

        // (x - mean) / std on processed columns with std > 0, otherwise 0.
        var std = Tensor<T>.FromVector(_stds);
        var positive = Engine.TensorGreaterThan(std, NumOps.Zero);
        var scored = Engine.TensorMultiply(
            ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns)), positive);
        var safeStd = Engine.TensorWhere(positive, std, PreprocessingTensorOps.Filled(std.Shape.ToArray(), NumOps.One));
        var z = Tensor<T>.FromMatrix(ScalerTensorOps.ShiftThenScale(data, _means, safeStd.ToVector()));
        return Engine.TensorWhere(
            ScalerTensorOps.BroadcastRow(scored, numRows), z, new Tensor<T>(new[] { numRows, numColumns })).ToMatrix();
    }

    /// <summary>
    /// Gets a boolean mask indicating which values are outliers.
    /// </summary>
    /// <param name="data">The data to check for outliers.</param>
    /// <returns>A 2D boolean array where true indicates an outlier.</returns>
    public bool[,] GetOutlierMask(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("ZScoreClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _lowerBounds.Length);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new bool[numRows, numColumns];
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return GetOutlierMaskDouble(data, _lowerBounds, _upperBounds, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return GetOutlierMaskFloat(data, _lowerBounds, _upperBounds, GetColumnsToProcess(numColumns));
            }
        }

        var outside = ScalerTensorOps.OutsideMask(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds);
        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        return ScalerTensorOps.ToBoolMatrix(Engine.TensorMultiply(outside, ScalerTensorOps.BroadcastRow(mask, numRows)));
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var meanVec = new Vector<T>(cols);
        var stdVec = new Vector<T>(cols);
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref double mDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
        ref double sDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdVec.AsWritableSpan()));
        ref double lDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref double uDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref mDst, c) = 0.0;
            Unsafe.Add(ref sDst, c) = 1.0;
            Unsafe.Add(ref lDst, c) = double.MinValue;
            Unsafe.Add(ref uDst, c) = double.MaxValue;
        }

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[] sums = ArrayPool<double>.Shared.Rent(cols);
        double[] sqSums = ArrayPool<double>.Shared.Rent(cols);
        int[] counts = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            Array.Clear(sums, 0, cols);
            Array.Clear(sqSums, 0, cols);
            Array.Clear(counts, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (!double.IsNaN(v))
                    {
                        sums[c] += v;
                        counts[c]++;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                Unsafe.Add(ref mDst, c) = n > 0 ? sums[c] / n : double.NaN;
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c] || counts[c] == 0) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (!double.IsNaN(v))
                    {
                        double diff = v - Unsafe.Add(ref mDst, c);
                        sqSums[c] += diff * diff;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                if (n == 0)
                {
                    Unsafe.Add(ref sDst, c) = 0.0; // NanColumnMoments: no observation -> std 0 (bounds stay inactive)
                    continue;
                }
                double mean = Unsafe.Add(ref mDst, c);
                double variance = sqSums[c] / n;
                double nEps = n * ScalerTensorOps.Float64Epsilon;
                double bound = nEps * variance + (nEps * mean) * (nEps * mean);
                double std = variance <= bound ? 0.0 : Math.Sqrt(variance > 0.0 ? variance : 0.0);
                Unsafe.Add(ref sDst, c) = std;
                if (std > 0.0)
                {
                    double spread = std * _threshold;
                    Unsafe.Add(ref lDst, c) = mean - spread;
                    Unsafe.Add(ref uDst, c) = mean + spread;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(sums);
            ArrayPool<double>.Shared.Return(sqSums);
            ArrayPool<int>.Shared.Return(counts);
        }

        _means = meanVec;
        _stds = stdVec;
        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var meanVec = new Vector<T>(cols);
        var stdVec = new Vector<T>(cols);
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref float mDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
        ref float sDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdVec.AsWritableSpan()));
        ref float lDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref float uDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref mDst, c) = 0f;
            Unsafe.Add(ref sDst, c) = 1f;
            Unsafe.Add(ref lDst, c) = float.MinValue;
            Unsafe.Add(ref uDst, c) = float.MaxValue;
        }

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[] sums = ArrayPool<double>.Shared.Rent(cols);
        double[] means = ArrayPool<double>.Shared.Rent(cols);
        double[] sqSums = ArrayPool<double>.Shared.Rent(cols);
        int[] counts = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            Array.Clear(sums, 0, cols);
            Array.Clear(sqSums, 0, cols);
            Array.Clear(counts, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (!float.IsNaN(v))
                    {
                        sums[c] += v;
                        counts[c]++;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                double m = n > 0 ? sums[c] / n : double.NaN;
                means[c] = m;
                Unsafe.Add(ref mDst, c) = (float)m;
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c] || counts[c] == 0) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (!float.IsNaN(v))
                    {
                        double diff = v - means[c];
                        sqSums[c] += diff * diff;
                    }
                }
            }

            float threshF = (float)_threshold;
            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                if (n == 0)
                {
                    Unsafe.Add(ref sDst, c) = 0f; // NanColumnMoments: no observation -> std 0 (bounds stay inactive)
                    continue;
                }
                double mean = means[c];
                double variance = sqSums[c] / n;
                double nEps = n * ScalerTensorOps.Float64Epsilon;
                double bound = nEps * variance + (nEps * mean) * (nEps * mean);
                float std = variance <= bound ? 0f : (float)Math.Sqrt(variance > 0.0 ? variance : 0.0);
                Unsafe.Add(ref sDst, c) = std;
                if (std > 0f)
                {
                    float meanF = Unsafe.Add(ref mDst, c);
                    float spread = std * threshF;
                    Unsafe.Add(ref lDst, c) = meanF - spread;
                    Unsafe.Add(ref uDst, c) = meanF + spread;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(sums);
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(sqSums);
            ArrayPool<int>.Shared.Return(counts);
        }

        _means = meanVec;
        _stds = stdVec;
        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool allCols = PreprocessingFastPath.CoversAllColumns(selectedCols, cols);
        bool[]? selected = allCols ? null : ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            if (selected is not null)
            {
                Array.Clear(selected, 0, cols);
                for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (selected is null || selected[c])
                    {
                        double hi = Unsafe.Add(ref uRef, c);
                        double lo = Unsafe.Add(ref lRef, c);
                        if (v > hi) v = hi;
                        if (v < lo) v = lo;
                    }
                    Unsafe.Add(ref dst, rowOff + c) = v;
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool allCols = PreprocessingFastPath.CoversAllColumns(selectedCols, cols);
        bool[]? selected = allCols ? null : ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            if (selected is not null)
            {
                Array.Clear(selected, 0, cols);
                for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (selected is null || selected[c])
                    {
                        float hi = Unsafe.Add(ref uRef, c);
                        float lo = Unsafe.Add(ref lRef, c);
                        if (v > hi) v = hi;
                        if (v < lo) v = lo;
                    }
                    Unsafe.Add(ref dst, rowOff + c) = v;
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static Matrix<T> GetZScoresDouble(Matrix<T> data, Vector<T> meanVec, Vector<T> stdVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsSpan()));
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdVec.AsSpan()));
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (Unsafe.Add(ref sRef, col) > 0.0) active[col] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = active[c]
                        ? (Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref sRef, c)
                        : 0.0;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    private static Matrix<T> GetZScoresFloat(Matrix<T> data, Vector<T> meanVec, Vector<T> stdVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsSpan()));
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdVec.AsSpan()));
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (Unsafe.Add(ref sRef, col) > 0f) active[col] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = active[c]
                        ? (Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref sRef, c)
                        : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    private static bool[,] GetOutlierMaskDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new bool[rows, cols];
        bool allCols = PreprocessingFastPath.CoversAllColumns(selectedCols, cols);
        bool[]? selected = allCols ? null : ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            if (selected is not null)
            {
                Array.Clear(selected, 0, cols);
                for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (selected is not null && !selected[c]) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    result[r, c] = v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c);
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static bool[,] GetOutlierMaskFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new bool[rows, cols];
        bool allCols = PreprocessingFastPath.CoversAllColumns(selectedCols, cols);
        bool[]? selected = allCols ? null : ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            if (selected is not null)
            {
                Array.Clear(selected, 0, cols);
                for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (selected is not null && !selected[c]) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    result[r, c] = v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c);
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }
}
