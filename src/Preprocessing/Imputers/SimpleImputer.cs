using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SNVector = System.Numerics.Vector;
using SNVectorD = System.Numerics.Vector<double>;
using SNVectorF = System.Numerics.Vector<float>;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Preprocessing.Imputers;

/// <summary>
/// Specifies the strategy for imputing missing values.
/// </summary>
public enum ImputationStrategy
{
    /// <summary>
    /// Replace missing values with the mean of each feature.
    /// </summary>
    Mean,

    /// <summary>
    /// Replace missing values with the median of each feature.
    /// </summary>
    Median,

    /// <summary>
    /// Replace missing values with the most frequent value of each feature.
    /// </summary>
    MostFrequent,

    /// <summary>
    /// Replace missing values with a constant value.
    /// </summary>
    Constant
}

/// <summary>
/// Imputes missing values using simple strategies like mean, median, or constant.
/// </summary>
/// <remarks>
/// <para>
/// SimpleImputer fills in missing values (represented as NaN) using simple strategies:
/// - Mean: Replace with column mean
/// - Median: Replace with column median
/// - MostFrequent: Replace with most common value
/// - Constant: Replace with a specified value
/// </para>
/// <para><b>For Beginners:</b> This transformer fills in gaps in your data:
/// - If you have missing ages, replace them with average age (Mean)
/// - If you have missing incomes with outliers, use median income (Median)
/// - If you have missing categories, use most common category (MostFrequent)
/// - Or fill with a specific value like 0 or -1 (Constant)
///
/// Example with Mean strategy:
/// [1, 2, NaN, 4, 5] → [1, 2, 3, 4, 5] (NaN replaced with mean=3)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SimpleImputer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    private readonly ImputationStrategy _strategy;
    [JsonProperty]
    private readonly T? _fillValue;
    [JsonProperty]
    private readonly T _missingValue;

    // Fitted parameters: statistics for each column
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _statistics;

    /// <summary>
    /// Gets the imputation strategy used.
    /// </summary>
    [JsonIgnore]
    public ImputationStrategy Strategy => _strategy;

    /// <summary>
    /// Gets the fill value used for Constant strategy.
    /// </summary>
    [JsonIgnore]
    public T? FillValue => _fillValue;

    /// <summary>
    /// Gets the value considered as missing.
    /// </summary>
    [JsonIgnore]
    public T MissingValue => _missingValue;

    /// <summary>
    /// Gets the computed statistics for each feature.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? Statistics => _statistics;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// Inverse transform is not supported because we don't know which values were originally missing.
    /// </remarks>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="SimpleImputer{T}"/>.
    /// </summary>
    /// <param name="strategy">The imputation strategy. Defaults to Mean.</param>
    /// <param name="fillValue">The fill value for Constant strategy. Ignored for other strategies.</param>
    /// <param name="columnIndices">The column indices to impute, or null for all columns.</param>
    public SimpleImputer(
        ImputationStrategy strategy = ImputationStrategy.Mean,
        T? fillValue = default,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _strategy = strategy;
        _fillValue = fillValue;
        _missingValue = NumOps.FromDouble(double.NaN);
        // Note: For value types with unconstrained generics, fillValue defaults to
        // default(T) when not explicitly provided. The nullable pattern (T?) doesn't
        // work as Nullable<T> for unconstrained generics, so if no fillValue is
        // provided, the imputer falls back to NumOps.Zero in the transform logic.
    }

    /// <summary>
    /// Computes the statistics for each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        T emptyValue = _strategy == ImputationStrategy.Constant && _fillValue is not null ? _fillValue : NumOps.Zero;
        if (data.Rows == 0 || numColumns == 0)
        {
            var emptyCols = GetColumnsToProcess(numColumns);
            var emptyMask = ScalerTensorOps.ColumnMask<T>(numColumns, emptyCols);
            _statistics = ScalerTensorOps.MaskedParameters(
                emptyMask, PreprocessingTensorOps.Filled(new[] { numColumns }, emptyValue), NumOps.Zero);
            return;
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int[]? selectedCols = ColumnIndices is null ? null : GetColumnsToProcess(numColumns);
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, selectedCols, NumOps.ToDouble(emptyValue));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, selectedCols, (float)NumOps.ToDouble(emptyValue));
                return;
            }
        }

        var columnsToProcess = GetColumnsToProcess(numColumns);
        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, columnsToProcess);

        // Statistics of the non-missing (non-NaN) values; a column with no observed value gets 0 (the fill
        // value for the constant strategy), like scikit-learn with keep_empty_features=True.
        var x = Tensor<T>.FromMatrix(data);
        Tensor<T> stats;
        switch (_strategy)
        {
            case ImputationStrategy.Mean:
                stats = ScalerTensorOps.NanColumnMean(x);
                break;
            case ImputationStrategy.Median:
                stats = Engine.TensorNanQuantile(x, 0.5, 0, false, QuantileInterpolation.Linear);
                break;
            case ImputationStrategy.MostFrequent:
                stats = ScalerTensorOps.ColumnModes(data, columnsToProcess);
                break;
            case ImputationStrategy.Constant:
                stats = PreprocessingTensorOps.Filled(new[] { numColumns }, _fillValue ?? NumOps.Zero);
                break;
            default:
                throw new ArgumentException($"Unknown imputation strategy: {_strategy}");
        }

        var empty = Engine.TensorEquals(ScalerTensorOps.NanColumnCount(x), NumOps.Zero);
        stats = Engine.TensorWhere(empty, PreprocessingTensorOps.Filled(new[] { numColumns }, emptyValue), stats);
        _statistics = ScalerTensorOps.MaskedParameters(mask, stats, NumOps.Zero);
    }

    /// <summary>
    /// Transforms the data by imputing missing values.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with missing values imputed.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_statistics is null)
        {
            throw new InvalidOperationException("Imputer has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _statistics.Length);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int[]? selectedCols = ColumnIndices is null ? null : GetColumnsToProcess(numColumns);
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _statistics, selectedCols);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _statistics, selectedCols);
            }
        }

        // Missing (NaN) entries of the processed columns take the column statistic.
        var x = Tensor<T>.FromMatrix(data);
        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        var fill = Engine.TensorMultiply(ScalerTensorOps.NanMask(x), ScalerTensorOps.BroadcastRow(mask, numRows));
        return Engine.TensorWhere(fill, ScalerTensorOps.BroadcastRow(_statistics, numRows), x).ToMatrix();
    }

    private void FitCoreDouble(Matrix<T> data, int[]? selectedCols, double emptyValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var statsVec = new Vector<T>(cols);
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(statsVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = 0.0;

        bool allCols = selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols);

        if (_strategy == ImputationStrategy.Constant)
        {
            if (allCols)
            {
                for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = emptyValue;
            }
            else
            {
                for (int i = 0; i < selectedCols!.Length; i++) Unsafe.Add(ref dst, selectedCols[i]) = emptyValue;
            }
            _statistics = statsVec;
            return;
        }

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        if (_strategy == ImputationStrategy.Mean)
        {
            double[] sums = ArrayPool<double>.Shared.Rent(cols);
            if (allCols)
            {
                double[] counts = ArrayPool<double>.Shared.Rent(cols);
                try
                {
                    Array.Clear(sums, 0, cols);
                    Array.Clear(counts, 0, cols);

                    ref double sumRef = ref MemoryMarshal.GetReference(sums.AsSpan());
                    ref double cntRef = ref MemoryMarshal.GetReference(counts.AsSpan());
                    int vecSize = SNVectorD.Count;
                    int simdEnd = cols - (cols % vecSize);
                    var zeroVec = SNVectorD.Zero;
                    var oneVec = SNVectorD.One;

                    for (int r = 0; r < rows; r++)
                    {
                        int rowOff = r * cols;
                        int c = 0;
                        for (; c < simdEnd; c += vecSize)
                        {
                            var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                            var validMask = SNVector.Equals(vVec, vVec);
                            var curSum = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, c)));
                            var curCnt = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, c)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, c)), curSum + SNVector.ConditionalSelect(validMask, vVec, zeroVec));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, c)), curCnt + SNVector.ConditionalSelect(validMask, oneVec, zeroVec));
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
                        double cnt = Unsafe.Add(ref cntRef, c);
                        Unsafe.Add(ref dst, c) = cnt > 0.0 ? Unsafe.Add(ref sumRef, c) / cnt : emptyValue;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(sums);
                    ArrayPool<double>.Shared.Return(counts);
                }
            }
            else
            {
                bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
                int[] counts = ArrayPool<int>.Shared.Rent(cols);
                try
                {
                    Array.Clear(selected, 0, cols);
                    Array.Clear(sums, 0, cols);
                    Array.Clear(counts, 0, cols);
                    for (int i = 0; i < selectedCols!.Length; i++) selected[selectedCols[i]] = true;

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
                        Unsafe.Add(ref dst, c) = counts[c] > 0 ? sums[c] / counts[c] : emptyValue;
                    }
                }
                finally
                {
                    ArrayPool<bool>.Shared.Return(selected);
                    ArrayPool<double>.Shared.Return(sums);
                    ArrayPool<int>.Shared.Return(counts);
                }
            }
        }
        else if (_strategy == ImputationStrategy.Median || _strategy == ImputationStrategy.MostFrequent)
        {
            double[] buf = ArrayPool<double>.Shared.Rent(rows);
            try
            {
                int colCount = allCols ? cols : selectedCols!.Length;
                for (int i = 0; i < colCount; i++)
                {
                    int col = allCols ? i : selectedCols![i];
                    int count = 0;
                    for (int r = 0; r < rows; r++)
                    {
                        double v = Unsafe.Add(ref src, r * cols + col);
                        if (!double.IsNaN(v)) buf[count++] = v;
                    }

                    if (count == 0)
                    {
                        Unsafe.Add(ref dst, col) = emptyValue;
                        continue;
                    }

                    Array.Sort(buf, 0, count);
                    if (_strategy == ImputationStrategy.Median)
                    {
                        double pos = 0.5 * (count - 1);
                        int lo = (int)pos;
                        int hi = (int)Math.Ceiling(pos); // reference TensorNanQuantile form: (1 - w) * x[floor] + w * x[ceil]
                        Unsafe.Add(ref dst, col) = (1 - (pos - lo)) * buf[lo] + (pos - lo) * buf[hi];
                    }
                    else
                    {
                        double bestVal = buf[0];
                        int bestCount = 1;
                        int curCount = 1;
                        for (int k = 1; k < count; k++)
                        {
                            if (buf[k] == buf[k - 1])
                            {
                                curCount++;
                            }
                            else
                            {
                                if (curCount > bestCount)
                                {
                                    bestCount = curCount;
                                    bestVal = buf[k - 1];
                                }
                                curCount = 1;
                            }
                        }
                        if (curCount > bestCount)
                        {
                            bestVal = buf[count - 1];
                        }
                        Unsafe.Add(ref dst, col) = bestVal;
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buf);
            }
        }
        else
        {
            throw new ArgumentException($"Unknown imputation strategy: {_strategy}");
        }

        _statistics = statsVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[]? selectedCols, float emptyValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var statsVec = new Vector<T>(cols);
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(statsVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = 0f;

        bool allCols = selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols);

        if (_strategy == ImputationStrategy.Constant)
        {
            if (allCols)
            {
                for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = emptyValue;
            }
            else
            {
                for (int i = 0; i < selectedCols!.Length; i++) Unsafe.Add(ref dst, selectedCols[i]) = emptyValue;
            }
            _statistics = statsVec;
            return;
        }

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        if (_strategy == ImputationStrategy.Mean)
        {
            double[] sums = ArrayPool<double>.Shared.Rent(cols);
            if (allCols)
            {
                double[] counts = ArrayPool<double>.Shared.Rent(cols);
                try
                {
                    Array.Clear(sums, 0, cols);
                    Array.Clear(counts, 0, cols);

                    ref double sumRef = ref MemoryMarshal.GetReference(sums.AsSpan());
                    ref double cntRef = ref MemoryMarshal.GetReference(counts.AsSpan());
                    int vecSizeF = SNVectorF.Count;
                    int vecSizeD = SNVectorD.Count;
                    int simdEnd = cols - (cols % vecSizeF);
                    var zeroVecD = SNVectorD.Zero;
                    var oneVecD = SNVectorD.One;

                    for (int r = 0; r < rows; r++)
                    {
                        int rowOff = r * cols;
                        int c = 0;
                        for (; c < simdEnd; c += vecSizeF)
                        {
                            var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                            SNVector.Widen(vVec, out SNVectorD lo, out SNVectorD hi);

                            var validLo = SNVector.Equals(lo, lo);
                            var curSumLo = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, c)));
                            var curCntLo = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, c)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, c)), curSumLo + SNVector.ConditionalSelect(validLo, lo, zeroVecD));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, c)), curCntLo + SNVector.ConditionalSelect(validLo, oneVecD, zeroVecD));

                            int cHi = c + vecSizeD;
                            var validHi = SNVector.Equals(hi, hi);
                            var curSumHi = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, cHi)));
                            var curCntHi = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, cHi)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumRef, cHi)), curSumHi + SNVector.ConditionalSelect(validHi, hi, zeroVecD));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cntRef, cHi)), curCntHi + SNVector.ConditionalSelect(validHi, oneVecD, zeroVecD));
                        }
                        for (; c < cols; c++)
                        {
                            float v = Unsafe.Add(ref src, rowOff + c);
                            if (!float.IsNaN(v))
                            {
                                Unsafe.Add(ref sumRef, c) += v;
                                Unsafe.Add(ref cntRef, c) += 1.0;
                            }
                        }
                    }

                    for (int c = 0; c < cols; c++)
                    {
                        double cnt = Unsafe.Add(ref cntRef, c);
                        Unsafe.Add(ref dst, c) = cnt > 0.0 ? (float)(Unsafe.Add(ref sumRef, c) / cnt) : emptyValue;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(sums);
                    ArrayPool<double>.Shared.Return(counts);
                }
            }
            else
            {
                bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
                int[] counts = ArrayPool<int>.Shared.Rent(cols);
                try
                {
                    Array.Clear(selected, 0, cols);
                    Array.Clear(sums, 0, cols);
                    Array.Clear(counts, 0, cols);
                    for (int i = 0; i < selectedCols!.Length; i++) selected[selectedCols[i]] = true;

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
                        Unsafe.Add(ref dst, c) = counts[c] > 0 ? (float)(sums[c] / counts[c]) : emptyValue;
                    }
                }
                finally
                {
                    ArrayPool<bool>.Shared.Return(selected);
                    ArrayPool<double>.Shared.Return(sums);
                    ArrayPool<int>.Shared.Return(counts);
                }
            }
        }
        else if (_strategy == ImputationStrategy.Median || _strategy == ImputationStrategy.MostFrequent)
        {
            float[] buf = ArrayPool<float>.Shared.Rent(rows);
            try
            {
                int colCount = allCols ? cols : selectedCols!.Length;
                for (int i = 0; i < colCount; i++)
                {
                    int col = allCols ? i : selectedCols![i];
                    int count = 0;
                    for (int r = 0; r < rows; r++)
                    {
                        float v = Unsafe.Add(ref src, r * cols + col);
                        if (!float.IsNaN(v)) buf[count++] = v;
                    }

                    if (count == 0)
                    {
                        Unsafe.Add(ref dst, col) = emptyValue;
                        continue;
                    }

                    Array.Sort(buf, 0, count);
                    if (_strategy == ImputationStrategy.Median)
                    {
                        double pos = 0.5 * (count - 1);
                        int lo = (int)pos;
                        int hi = (int)Math.Ceiling(pos); // reference TensorNanQuantile form, evaluated in double
                        Unsafe.Add(ref dst, col) = (float)((1 - (pos - lo)) * (double)buf[lo] + (pos - lo) * (double)buf[hi]);
                    }
                    else
                    {
                        float bestVal = buf[0];
                        int bestCount = 1;
                        int curCount = 1;
                        for (int k = 1; k < count; k++)
                        {
                            if (buf[k] == buf[k - 1])
                            {
                                curCount++;
                            }
                            else
                            {
                                if (curCount > bestCount)
                                {
                                    bestCount = curCount;
                                    bestVal = buf[k - 1];
                                }
                                curCount = 1;
                            }
                        }
                        if (curCount > bestCount)
                        {
                            bestVal = buf[count - 1];
                        }
                        Unsafe.Add(ref dst, col) = bestVal;
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buf);
            }
        }
        else
        {
            throw new ArgumentException($"Unknown imputation strategy: {_strategy}");
        }

        _statistics = statsVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> statsVec, int[]? selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool allCols = selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols);

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double stRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(statsVec.AsSpan()));

        if (allCols)
        {
            int vecSize = SNVectorD.Count;
            int simdEnd = cols - (cols % vecSize);

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var stVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref stRef, c)));
                    var notNanMask = SNVector.Equals(vVec, vVec);
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), SNVector.ConditionalSelect(notNanMask, vVec, stVec));
                }
                for (; c < cols; c++)
                {
                    double v = Unsafe.Add(ref src, rowOff + c);
                    Unsafe.Add(ref dst, rowOff + c) = double.IsNaN(v) ? Unsafe.Add(ref stRef, c) : v;
                }
            }

            return result;
        }

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols!.Length; i++) selected[selectedCols[i]] = true;

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    double v = Unsafe.Add(ref src, rowOff + c);
                    Unsafe.Add(ref dst, rowOff + c) = selected[c] && double.IsNaN(v)
                        ? Unsafe.Add(ref stRef, c)
                        : v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }

        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> statsVec, int[]? selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool allCols = selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols);

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref float stRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(statsVec.AsSpan()));

        if (allCols)
        {
            int vecSize = SNVectorF.Count;
            int simdEnd = cols - (cols % vecSize);

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var stVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref stRef, c)));
                    var notNanMask = SNVector.Equals(vVec, vVec);
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, rowOff + c)), SNVector.ConditionalSelect(notNanMask, vVec, stVec));
                }
                for (; c < cols; c++)
                {
                    float v = Unsafe.Add(ref src, rowOff + c);
                    Unsafe.Add(ref dst, rowOff + c) = float.IsNaN(v) ? Unsafe.Add(ref stRef, c) : v;
                }
            }

            return result;
        }

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols!.Length; i++) selected[selectedCols[i]] = true;

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    float v = Unsafe.Add(ref src, rowOff + c);
                    Unsafe.Add(ref dst, rowOff + c) = selected[c] && float.IsNaN(v)
                        ? Unsafe.Add(ref stRef, c)
                        : v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }

        return result;
    }

    /// <summary>
    /// Inverse transformation is not supported for imputation.
    /// </summary>
    /// <param name="data">The imputed data.</param>
    /// <returns>Never returns - always throws.</returns>
    /// <exception cref="NotSupportedException">Always thrown because we don't track which values were missing.</exception>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException(
            "SimpleImputer does not support inverse transformation. " +
            "We don't track which values were originally missing.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (SimpleImputer doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
