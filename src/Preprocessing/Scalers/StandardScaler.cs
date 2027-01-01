using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.Scalers;

/// <summary>
/// Standardizes features by removing the mean and scaling to unit variance.
/// </summary>
/// <remarks>
/// <para>
/// Standard scaling (Z-score normalization) transforms data to have a mean of 0 and a
/// standard deviation of 1. This is important for many machine learning algorithms as
/// it puts different features on comparable scales.
/// </para>
/// <para><b>For Beginners:</b> This scaler converts your data to a standard scale:
/// - The center of your data (mean) becomes 0
/// - The spread of your data (standard deviation) becomes 1
///
/// This is like converting different currencies to a common one - it makes
/// different features comparable and helps many ML algorithms work better.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class StandardScaler<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _mean;
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _stdDev;
    [JsonProperty]
    private readonly bool _withMean;
    [JsonProperty]
    private readonly bool _withStd;

    /// <summary>
    /// Gets the mean of each feature computed during fitting.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? Mean => _mean;

    /// <summary>
    /// Gets the standard deviation of each feature computed during fitting.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? StandardDeviation => _stdDev;

    /// <summary>
    /// Gets whether this scaler centers the data (subtracts mean).
    /// </summary>
    [JsonIgnore]
    public bool WithMean => _withMean;

    /// <summary>
    /// Gets whether this scaler scales the data (divides by std).
    /// </summary>
    [JsonIgnore]
    public bool WithStd => _withStd;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="StandardScaler{T}"/>.
    /// </summary>
    /// <param name="withMean">If true, center the data before scaling (subtract mean). Default is true.</param>
    /// <param name="withStd">If true, scale the data to unit variance. Default is true.</param>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    public StandardScaler(bool withMean = true, bool withStd = true, int[]? columnIndices = null)
        : base(columnIndices)
    {
        _withMean = withMean;
        _withStd = withStd;
    }

    /// <summary>
    /// Computes the mean and standard deviation of each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (data.Rows == 0 || numColumns == 0)
        {
            _mean = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
            _stdDev = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
            return;
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, GetColumnsToProcess(numColumns));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, GetColumnsToProcess(numColumns));
                return;
            }
        }

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));

        // scikit-learn semantics: NaN is missing (ignored by the statistics), the variance is the biased
        // (ddof = 0) estimator, and a column whose variance is within floating-point error of zero is constant.
        var x = Tensor<T>.FromMatrix(data);
        if (!_withStd)
        {
            _mean = ScalerTensorOps.MaskedParameters(mask, ScalerTensorOps.NanColumnMean(x), NumOps.Zero);
            _stdDev = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
            return;
        }

        var (mean, std, constant) = ScalerTensorOps.NanColumnMoments(x);
        _mean = ScalerTensorOps.MaskedParameters(mask, mean, NumOps.Zero);
        _stdDev = ScalerTensorOps.MaskedParameters(mask, ScalerTensorOps.HandleZerosInScale(std, constant), NumOps.One);
    }

    /// <summary>
    /// Transforms the data by applying the computed mean and standard deviation.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The standardized data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_mean is null || _stdDev is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _mean, _stdDev, _withMean, _withStd);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _mean, _stdDev, _withMean, _withStd);
            }
        }

        // Unprocessed columns have mean 0 and scale 1, so (x - 0) / 1 leaves them exactly unchanged.
        var shift = _withMean ? _mean : ScalerTensorOps.FilledVector(_mean.Length, NumOps.Zero);
        var scale = _withStd ? _stdDev : ScalerTensorOps.FilledVector(_stdDev.Length, NumOps.One);
        return ScalerTensorOps.ShiftThenScale(data, shift, scale);
    }

    /// <summary>
    /// Reverses the standardization transformation.
    /// </summary>
    /// <param name="data">The standardized data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_mean is null || _stdDev is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return InverseTransformCoreDouble(data, _mean, _stdDev, _withMean, _withStd);
            }
            if (typeof(T) == typeof(float))
            {
                return InverseTransformCoreFloat(data, _mean, _stdDev, _withMean, _withStd);
            }
        }

        // Reverse standardization: x = z * std + mean
        var shift = _withMean ? _mean : ScalerTensorOps.FilledVector(_mean.Length, NumOps.Zero);
        var scale = _withStd ? _stdDev : ScalerTensorOps.FilledVector(_stdDev.Length, NumOps.One);
        return ScalerTensorOps.ScaleThenShift(data, scale, shift);
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var meanVec = new Vector<T>(cols);
        var stdVec = new Vector<T>(cols);
        ref double mDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
        ref double sDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref mDst, c) = 0.0;
            Unsafe.Add(ref sDst, c) = 1.0;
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
            for (int i = 0; i < selectedCols.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            bool allSelected = true;
            for (int c = 0; c < cols; c++)
            {
                if (!selected[c])
                {
                    allSelected = false;
                    break;
                }
            }
            if (allSelected)
            {
                double[] countsD = ArrayPool<double>.Shared.Rent(cols);
                try
                {
                    Array.Clear(countsD, 0, cols);
                    ref double sumRef = ref MemoryMarshal.GetReference(sums.AsSpan());
                    ref double cntRef = ref MemoryMarshal.GetReference(countsD.AsSpan());
                    int vecSize = System.Numerics.Vector<double>.Count;
                    int simdEnd = cols - (cols % vecSize);
                    var zeroVec = System.Numerics.Vector<double>.Zero;
                    var oneVec = System.Numerics.Vector<double>.One;

                    for (int r = 0; r < rows; r++)
                    {
                        int rowOff = r * cols;
                        int c = 0;
                        for (; c < simdEnd; c += vecSize)
                        {
                            var vVec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                            var validMask = System.Numerics.Vector.Equals(vVec, vVec);
                            var curSum = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, c)));
                            var curCnt = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, c)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, c)), curSum + System.Numerics.Vector.ConditionalSelect(validMask, vVec, zeroVec));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, c)), curCnt + System.Numerics.Vector.ConditionalSelect(validMask, oneVec, zeroVec));
                        }
                        for (; c < cols; c++)
                        {
                            double v = Unsafe.Add(ref src, rowOff + c);
                            if (!double.IsNaN(v))
                            {
                                Unsafe.Add(ref sumRef, c) += v;
                                Unsafe.Add(ref cntRef, c) += 1.0;
                            }
                        }
                    }

                    for (int c = 0; c < cols; c++)
                    {
                        counts[c] = (int)Unsafe.Add(ref cntRef, c);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(countsD);
                }
            }
            else
            {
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
            }

            for (int c = 0; c < cols; c++)
            {
                if (!allSelected && !selected[c]) continue;
                int n = counts[c];
                Unsafe.Add(ref mDst, c) = n > 0 ? sums[c] / n : double.NaN;
            }

            if (_withStd)
            {
                if (allSelected)
                {
                    ref double sqRef = ref MemoryMarshal.GetReference(sqSums.AsSpan());
                    int vecSize = System.Numerics.Vector<double>.Count;
                    int simdEnd = cols - (cols % vecSize);
                    var zeroVec = System.Numerics.Vector<double>.Zero;

                    for (int r = 0; r < rows; r++)
                    {
                        int rowOff = r * cols;
                        int c = 0;
                        for (; c < simdEnd; c += vecSize)
                        {
                            var vVec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                            var mVec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mDst, c)));
                            var validMask = System.Numerics.Vector.Equals(vVec, vVec);
                            var diff = vVec - mVec;
                            var curSq = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sqRef, c)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sqRef, c)), curSq + System.Numerics.Vector.ConditionalSelect(validMask, diff * diff, zeroVec));
                        }
                        for (; c < cols; c++)
                        {
                            double v = Unsafe.Add(ref src, rowOff + c);
                            if (!double.IsNaN(v))
                            {
                                double diff = v - Unsafe.Add(ref mDst, c);
                                Unsafe.Add(ref sqRef, c) += diff * diff;
                            }
                        }
                    }
                }
                else
                {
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
                }

                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    int n = counts[c];
                    if (n == 0)
                    {
                        Unsafe.Add(ref sDst, c) = 0.0; // as NanColumnMoments + HandleZerosInScale: no observation -> scale 0
                        continue;
                    }
                    double mean = Unsafe.Add(ref mDst, c);
                    double variance = sqSums[c] / n;
                    double nEps = n * ScalerTensorOps.Float64Epsilon;
                    double bound = nEps * variance + (nEps * mean) * (nEps * mean);
                    if (variance <= bound)
                    {
                        Unsafe.Add(ref sDst, c) = 1.0;
                    }
                    else
                    {
                        Unsafe.Add(ref sDst, c) = Math.Sqrt(variance > 0.0 ? variance : 0.0);
                    }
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

        _mean = meanVec;
        _stdDev = stdVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var meanVec = new Vector<T>(cols);
        var stdVec = new Vector<T>(cols);
        ref float mDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
        ref float sDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref mDst, c) = 0f;
            Unsafe.Add(ref sDst, c) = 1f;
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
            for (int i = 0; i < selectedCols.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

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

            if (_withStd)
            {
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

                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    int n = counts[c];
                    if (n == 0)
                    {
                        Unsafe.Add(ref sDst, c) = 0f; // as NanColumnMoments + HandleZerosInScale: no observation -> scale 0
                        continue;
                    }
                    double mean = means[c];
                    double variance = sqSums[c] / n;
                    double nEps = n * ScalerTensorOps.Float64Epsilon;
                    double bound = nEps * variance + (nEps * mean) * (nEps * mean);
                    if (variance <= bound)
                    {
                        Unsafe.Add(ref sDst, c) = 1f;
                    }
                    else
                    {
                        Unsafe.Add(ref sDst, c) = (float)Math.Sqrt(variance > 0.0 ? variance : 0.0);
                    }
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

        _mean = meanVec;
        _stdDev = stdVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> meanVec, Vector<T> stdVec, bool withMean, bool withStd)
    {
        ScalerTensorOps.EnsureColumnCount(data, meanVec.Length);
        PreprocessingFastPath.EnsureParameterWidth(stdVec, data.Columns, nameof(stdVec));
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsSpan()));
        ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdVec.AsSpan()));

        int simdWidth = System.Numerics.Vector<double>.Count;
        if (withMean && withStd)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c <= cols - simdWidth; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                    var s = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), (v - m) / s);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = (Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref sRef, c);
                }
            }
        }
        else if (withMean)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c <= cols - simdWidth; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), v - m);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref mRef, c);
                }
            }
        }
        else if (withStd)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c <= cols - simdWidth; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var s = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), v / s);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) / Unsafe.Add(ref sRef, c);
                }
            }
        }
        else
        {
            data.AsSpan().CopyTo(result.AsWritableSpan());
        }

        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> meanVec, Vector<T> stdVec, bool withMean, bool withStd)
    {
        ScalerTensorOps.EnsureColumnCount(data, meanVec.Length);
        PreprocessingFastPath.EnsureParameterWidth(stdVec, data.Columns, nameof(stdVec));
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsSpan()));
        ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdVec.AsSpan()));

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref src, rowOff + c);
                if (withMean) v -= Unsafe.Add(ref mRef, c);
                if (withStd) v /= Unsafe.Add(ref sRef, c);
                Unsafe.Add(ref dst, rowOff + c) = v;
            }
        }

        return result;
    }

    private static Matrix<T> InverseTransformCoreDouble(Matrix<T> data, Vector<T> meanVec, Vector<T> stdVec, bool withMean, bool withStd)
    {
        ScalerTensorOps.EnsureColumnCount(data, meanVec.Length);
        PreprocessingFastPath.EnsureParameterWidth(stdVec, data.Columns, nameof(stdVec));
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsSpan()));
        ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdVec.AsSpan()));

        int simdWidth = System.Numerics.Vector<double>.Count;
        if (withStd && withMean)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c <= cols - simdWidth; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var s = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, c)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), v * s + m);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) * Unsafe.Add(ref sRef, c) + Unsafe.Add(ref mRef, c);
                }
            }
        }
        else if (withStd)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c <= cols - simdWidth; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var s = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), v * s);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) * Unsafe.Add(ref sRef, c);
                }
            }
        }
        else if (withMean)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c <= cols - simdWidth; c += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), v + m);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) + Unsafe.Add(ref mRef, c);
                }
            }
        }
        else
        {
            data.AsSpan().CopyTo(result.AsWritableSpan());
        }

        return result;
    }

    private static Matrix<T> InverseTransformCoreFloat(Matrix<T> data, Vector<T> meanVec, Vector<T> stdVec, bool withMean, bool withStd)
    {
        ScalerTensorOps.EnsureColumnCount(data, meanVec.Length);
        PreprocessingFastPath.EnsureParameterWidth(stdVec, data.Columns, nameof(stdVec));
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsSpan()));
        ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdVec.AsSpan()));

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref src, rowOff + c);
                if (withStd) v *= Unsafe.Add(ref sRef, c);
                if (withMean) v += Unsafe.Add(ref mRef, c);
                Unsafe.Add(ref dst, rowOff + c) = v;
            }
        }

        return result;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (StandardScaler doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
