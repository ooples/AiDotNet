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

namespace AiDotNet.Preprocessing.PowerTransforms;

/// <summary>
/// Specifies the target output distribution for quantile transformation.
/// </summary>
public enum OutputDistributionType
{
    /// <summary>
    /// Map to a uniform distribution in [0, 1].
    /// </summary>
    Uniform,

    /// <summary>
    /// Map to a standard normal distribution (Gaussian).
    /// </summary>
    Normal
}

/// <summary>
/// Transforms features to follow a uniform or normal distribution using quantile information.
/// </summary>
/// <remarks>
/// <para>
/// QuantileTransformer applies a non-linear transformation that maps the input distribution to
/// either a uniform or normal (Gaussian) distribution. This is effective at reducing the impact
/// of outliers and normalizing non-Gaussian distributions.
/// </para>
/// <para><b>For Beginners:</b> This transformer redistributes your data to match a desired pattern:
/// - Uniform: Spreads values evenly across [0, 1]
/// - Normal: Creates a bell curve distribution
///
/// Example with uniform output:
/// [1, 1, 2, 3, 5, 8, 13, 100, 1000] → [0.0, 0.0, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
/// (values equal to the fitted minimum map to 0, as in scikit-learn)
/// Notice how extreme values (100, 1000) no longer dominate.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class QuantileTransformer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly OutputDistributionType _outputDistribution;
    private readonly int _nQuantiles;

    // Fitted parameters: quantiles for each column
    private List<T[]>? _quantiles;

    /// <summary>
    /// Gets the target output distribution.
    /// </summary>
    public OutputDistributionType OutputDistribution => _outputDistribution;

    /// <summary>
    /// Gets the number of quantiles used.
    /// </summary>
    public int NQuantiles => _nQuantiles;

    /// <summary>
    /// Gets the quantiles for each feature computed during fitting.
    /// </summary>
    public List<T[]>? Quantiles => _quantiles;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="QuantileTransformer{T}"/>.
    /// </summary>
    /// <param name="outputDistribution">The target distribution. Defaults to Uniform.</param>
    /// <param name="nQuantiles">The number of quantiles to compute. Defaults to 1000.</param>
    /// <param name="columnIndices">The column indices to transform, or null for all columns.</param>
    public QuantileTransformer(
        OutputDistributionType outputDistribution = OutputDistributionType.Uniform,
        int nQuantiles = 1000,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nQuantiles < 10)
        {
            throw new ArgumentException("nQuantiles must be at least 10.", nameof(nQuantiles));
        }

        _outputDistribution = outputDistribution;
        _nQuantiles = nQuantiles;
    }

    /// <summary>
    /// Computes the quantiles for each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        var columnsToProcess = GetColumnsToProcess(numColumns);

        // scikit-learn: n_quantiles_ = max(1, min(n_quantiles, n_samples)), references_ = linspace(0, 1, n_quantiles_),
        // quantiles_ = nanpercentile(X, references_ * 100) (linear) made non-decreasing (maximum.accumulate).
        // All samples are used (subsample=None).
        int nQuantiles = Math.Max(1, Math.Min(_nQuantiles, data.Rows));

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, columnsToProcess, nQuantiles);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, columnsToProcess, nQuantiles);
                return;
            }
        }

        var references = ReferencePositions(nQuantiles);
        var x = data.Rows == 0 ? null : Tensor<T>.FromMatrix(data);
        T nan = NumOps.FromDouble(double.NaN);

        _quantiles = new List<T[]>();
        for (int col = 0; col < numColumns; col++)
        {
            if (!columnsToProcess.Contains(col))
            {
                _quantiles.Add(Array.Empty<T>());
                continue;
            }

            var quantiles = x is null
                ? PreprocessingTensorOps.Filled(new[] { nQuantiles }, nan)
                : ColumnQuantiles(PreprocessingTensorOps.ColumnVector(x, col), references);
            _quantiles.Add(quantiles.AsSpan().ToArray());
        }
    }

    private void FitCoreDouble(Matrix<T> data, int[] columnsToProcess, int nQuantiles)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        bool[]? processMask = null;
        if (ColumnIndices is not null)
        {
            processMask = new bool[cols];
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                processMask[columnsToProcess[i]] = true;
            }
        }

        var quantilesList = new List<T[]>(cols);
        double[] refs = ArrayPool<double>.Shared.Rent(nQuantiles);
        double[] buf = rows > 0 ? ArrayPool<double>.Shared.Rent(rows) : Array.Empty<double>();
        try
        {
            if (nQuantiles == 1)
            {
                refs[0] = 0.0;
            }
            else
            {
                double step = 1.0 / (nQuantiles - 1);
                for (int k = 0; k < nQuantiles - 1; k++) refs[k] = k * step;
                refs[nQuantiles - 1] = 1.0;
            }

            ref double src = ref rows > 0
                ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()))
                : ref Unsafe.NullRef<double>();

            for (int col = 0; col < cols; col++)
            {
                if (processMask is not null && !processMask[col])
                {
                    quantilesList.Add(Array.Empty<T>());
                    continue;
                }

                var qArr = new T[nQuantiles];
                ref double qDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(qArr.AsSpan()));

                int count = 0;
                for (int r = 0; r < rows; r++)
                {
                    double v = Unsafe.Add(ref src, r * cols + col);
                    if (!double.IsNaN(v))
                    {
                        buf[count++] = v;
                    }
                }

                if (count == 0)
                {
                    for (int k = 0; k < nQuantiles; k++) Unsafe.Add(ref qDst, k) = double.NaN;
                    quantilesList.Add(qArr);
                    continue;
                }

                Array.Sort(buf, 0, count);
                double scale = count - 1;
                double runningMax = double.NegativeInfinity;
                for (int k = 0; k < nQuantiles; k++)
                {
                    double pos = refs[k] * scale;
                    int lo = (int)Math.Floor(pos);
                    int hi = lo + 1 < count ? lo + 1 : count - 1;
                    double frac = pos - lo;
                    double lower = buf[lo];
                    double upper = buf[hi];
                    double diff = upper - lower;
                    double val = frac >= 0.5
                        ? upper - diff * (1.0 - frac)
                        : lower + diff * frac;
                    if (k == 0 || val > runningMax) runningMax = val;
                    Unsafe.Add(ref qDst, k) = runningMax;
                }

                quantilesList.Add(qArr);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(refs);
            if (rows > 0) ArrayPool<double>.Shared.Return(buf);
        }

        _quantiles = quantilesList;
    }

    private void FitCoreFloat(Matrix<T> data, int[] columnsToProcess, int nQuantiles)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        bool[]? processMask = null;
        if (ColumnIndices is not null)
        {
            processMask = new bool[cols];
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                processMask[columnsToProcess[i]] = true;
            }
        }

        var quantilesList = new List<T[]>(cols);
        double[] refs = ArrayPool<double>.Shared.Rent(nQuantiles);
        float[] buf = rows > 0 ? ArrayPool<float>.Shared.Rent(rows) : Array.Empty<float>();
        try
        {
            if (nQuantiles == 1)
            {
                refs[0] = 0.0;
            }
            else
            {
                double step = 1.0 / (nQuantiles - 1);
                for (int k = 0; k < nQuantiles - 1; k++) refs[k] = k * step;
                refs[nQuantiles - 1] = 1.0;
            }

            ref float src = ref rows > 0
                ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()))
                : ref Unsafe.NullRef<float>();

            for (int col = 0; col < cols; col++)
            {
                if (processMask is not null && !processMask[col])
                {
                    quantilesList.Add(Array.Empty<T>());
                    continue;
                }

                var qArr = new T[nQuantiles];
                ref float qDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(qArr.AsSpan()));

                int count = 0;
                for (int r = 0; r < rows; r++)
                {
                    float v = Unsafe.Add(ref src, r * cols + col);
                    if (!float.IsNaN(v))
                    {
                        buf[count++] = v;
                    }
                }

                if (count == 0)
                {
                    for (int k = 0; k < nQuantiles; k++) Unsafe.Add(ref qDst, k) = float.NaN;
                    quantilesList.Add(qArr);
                    continue;
                }

                Array.Sort(buf, 0, count);
                double scale = count - 1;
                float runningMax = float.NegativeInfinity;
                for (int k = 0; k < nQuantiles; k++)
                {
                    double pos = refs[k] * scale;
                    int lo = (int)Math.Floor(pos);
                    int hi = lo + 1 < count ? lo + 1 : count - 1;
                    float frac = (float)(pos - lo);
                    float lower = buf[lo];
                    float upper = buf[hi];
                    float diff = upper - lower;
                    float val = frac >= 0.5f
                        ? upper - diff * (1.0f - frac)
                        : lower + diff * frac;
                    if (k == 0 || val > runningMax) runningMax = val;
                    Unsafe.Add(ref qDst, k) = runningMax;
                }

                quantilesList.Add(qArr);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(refs);
            if (rows > 0) ArrayPool<float>.Shared.Return(buf);
        }

        _quantiles = quantilesList;
    }

    /// <summary>numpy's <c>linspace(0, 1, count)</c> as a [count] tensor.</summary>
    private Tensor<T> References(int count) => ReferencePositions(count).Cast<T>();

    /// <summary>
    /// numpy's <c>linspace(0, 1, count)</c> in float64, as numpy computes it. These are positions (they become
    /// the virtual indices <c>q (n - 1)</c> of the percentiles), so they are not computed in T: for Half the
    /// integers past 2048 are not exact and <c>q (n - 1)</c> overflows past 65504, giving wrong or invalid
    /// indices.
    /// </summary>
    private Tensor<double> ReferencePositions(int count)
    {
        if (count == 1)
        {
            return new Tensor<double>(new[] { 1 });
        }

        var references = Engine.TensorMultiplyScalar(PreprocessingTensorOps.Range<double>(count), 1.0 / (count - 1));
        return Engine.TensorSetSlice(references, PreprocessingTensorOps.Filled(new[] { 1 }, 1.0), new[] { count - 1 });
    }

    /// <summary>
    /// numpy's <c>nanpercentile</c> (method "linear") of a column at the given references, made non-decreasing:
    /// virtual index <c>h = q (n - 1)</c> over the sorted non-NaN values, interpolated as numpy's <c>_lerp</c>.
    /// </summary>
    private Tensor<T> ColumnQuantiles(Tensor<T> column, Tensor<double> references)
    {
        var valid = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(ScalerTensorOps.NanMask(column)));
        int count = valid.Length;
        if (count == 0)
        {
            return PreprocessingTensorOps.Filled(new[] { references.Length }, NumOps.FromDouble(double.NaN));
        }

        var sorted = Engine.TensorSort(
            Engine.TensorIndexSelect(column, new Tensor<int>(valid, new[] { count }), 0), 0, false).Item1;
        var position = Engine.TensorMultiplyScalar(references, (double)(count - 1));
        var below = Engine.TensorFloor(position);
        var fraction = Engine.TensorSubtract(position, below).Cast<T>();
        var belowIndex = below.Cast<int>().AsSpan().ToArray();
        var aboveIndex = belowIndex.Select(index => Math.Min(index + 1, count - 1)).ToArray();
        var lower = Engine.TensorIndexSelect(sorted, new Tensor<int>(belowIndex, new[] { belowIndex.Length }), 0);
        var upper = Engine.TensorIndexSelect(sorted, new Tensor<int>(aboveIndex, new[] { aboveIndex.Length }), 0);

        // numpy _lerp: a + (b - a) t, computed as b - (b - a)(1 - t) when t >= 0.5
        var diff = Engine.TensorSubtract(upper, lower);
        var fromBelow = Engine.TensorAdd(lower, Engine.TensorMultiply(diff, fraction));
        var fromAbove = Engine.TensorSubtract(upper, Engine.TensorMultiply(diff, PreprocessingTensorOps.OneMinus(fraction)));
        var half = PreprocessingTensorOps.Filled(new[] { references.Length }, NumOps.FromDouble(0.5));
        var quantiles = Engine.TensorWhere(Engine.TensorGreaterEqual(fraction, half), fromAbove, fromBelow);
        return Engine.TensorCumMax(quantiles, 0);
    }

    /// <summary>
    /// Transforms the data by mapping to the target distribution.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data following the target distribution.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_quantiles is null)
        {
            throw new InvalidOperationException("Transformer has not been fitted.");
        }

        return MapColumns(data, inverse: false);
    }

    /// <summary>
    /// Applies scikit-learn's <c>_transform_col</c> to every processed, fitted column; the other columns pass
    /// through unchanged.
    /// </summary>
    private Matrix<T> MapColumns(Matrix<T> data, bool inverse)
    {
        var fitted = _quantiles ?? new List<T[]>();
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (_outputDistribution == OutputDistributionType.Uniform
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return MapColumnsUniformDouble(data, fitted, inverse);
            if (typeof(T) == typeof(float))
                return MapColumnsUniformFloat(data, fitted, inverse);
        }

        var x = Tensor<T>.FromMatrix(data);
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);
        for (int col = 0; col < numColumns; col++)
        {
            var column = PreprocessingTensorOps.ColumnVector(x, col);
            bool mapped = processSet.Contains(col) && col < fitted.Count && fitted[col].Length > 0;
            columns.Add(mapped ? MapColumn(column, fitted[col], inverse) : column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> MapColumnsUniformDouble(Matrix<T> data, List<T[]> fitted, bool inverse)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int col = 0; col < numCols; col++)
        {
            if (!processSet.Contains(col) || col >= fitted.Count || fitted[col].Length == 0)
            {
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + col;
                    Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                }
                continue;
            }

            T[] qArrT = fitted[col];
            int m = qArrT.Length;
            ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(qArrT.AsSpan()));

            double[] refs = ArrayPool<double>.Shared.Rent(m);
            double[] negQRev = inverse ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(m);
            double[] negRRev = inverse ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(m);
            try
            {
                if (m == 1)
                {
                    refs[0] = 0.0;
                }
                else
                {
                    double step = 1.0 / (m - 1);
                    for (int k = 0; k < m - 1; k++) refs[k] = k * step;
                    refs[m - 1] = 1.0;
                }

                ref double rRef = ref MemoryMarshal.GetReference(refs.AsSpan());
                double q0 = Unsafe.Add(ref qRef, 0);
                double qLast = Unsafe.Add(ref qRef, m - 1);

                if (inverse)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        double x = Unsafe.Add(ref src, pos);
                        if (double.IsNaN(x))
                        {
                            Unsafe.Add(ref dst, pos) = x;
                        }
                        else if (x == 0.0)
                        {
                            Unsafe.Add(ref dst, pos) = q0;
                        }
                        else if (x == 1.0)
                        {
                            Unsafe.Add(ref dst, pos) = qLast;
                        }
                        else
                        {
                            Unsafe.Add(ref dst, pos) = InterpDouble(x, ref rRef, ref qRef, m);
                        }
                    }
                }
                else
                {
                    for (int k = 0; k < m; k++)
                    {
                        negQRev[k] = -Unsafe.Add(ref qRef, m - 1 - k);
                        negRRev[k] = -refs[m - 1 - k];
                    }
                    ref double nqRef = ref MemoryMarshal.GetReference(negQRev.AsSpan());
                    ref double nrRef = ref MemoryMarshal.GetReference(negRRev.AsSpan());

                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        double x = Unsafe.Add(ref src, pos);
                        if (double.IsNaN(x))
                        {
                            Unsafe.Add(ref dst, pos) = x;
                        }
                        else if (x == q0)
                        {
                            Unsafe.Add(ref dst, pos) = 0.0;
                        }
                        else if (x == qLast)
                        {
                            Unsafe.Add(ref dst, pos) = 1.0;
                        }
                        else
                        {
                            double fwd = InterpDouble(x, ref qRef, ref rRef, m);
                            double bwd = InterpDouble(-x, ref nqRef, ref nrRef, m);
                            Unsafe.Add(ref dst, pos) = 0.5 * (fwd - bwd);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(refs);
                if (!inverse)
                {
                    ArrayPool<double>.Shared.Return(negQRev);
                    ArrayPool<double>.Shared.Return(negRRev);
                }
            }
        }

        return result;
    }

    private Matrix<T> MapColumnsUniformFloat(Matrix<T> data, List<T[]> fitted, bool inverse)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int col = 0; col < numCols; col++)
        {
            if (!processSet.Contains(col) || col >= fitted.Count || fitted[col].Length == 0)
            {
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + col;
                    Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                }
                continue;
            }

            T[] qArrT = fitted[col];
            int m = qArrT.Length;
            ref float qRefT = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(qArrT.AsSpan()));

            double[] qBuf = ArrayPool<double>.Shared.Rent(m);
            double[] refs = ArrayPool<double>.Shared.Rent(m);
            double[] negQRev = inverse ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(m);
            double[] negRRev = inverse ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(m);
            try
            {
                for (int k = 0; k < m; k++) qBuf[k] = Unsafe.Add(ref qRefT, k);
                if (m == 1)
                {
                    refs[0] = 0.0;
                }
                else
                {
                    double step = 1.0 / (m - 1);
                    // The tensor path casts the linspace references to T, so the float knots are float-rounded.
                    for (int k = 0; k < m - 1; k++) refs[k] = (float)(k * step);
                    refs[m - 1] = 1.0;
                }

                ref double qRef = ref MemoryMarshal.GetReference(qBuf.AsSpan());
                ref double rRef = ref MemoryMarshal.GetReference(refs.AsSpan());
                double q0 = qBuf[0];
                double qLast = qBuf[m - 1];

                if (inverse)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        float fx = Unsafe.Add(ref src, pos);
                        if (float.IsNaN(fx))
                        {
                            Unsafe.Add(ref dst, pos) = fx;
                        }
                        else if (fx == 0.0f)
                        {
                            Unsafe.Add(ref dst, pos) = (float)q0;
                        }
                        else if (fx == 1.0f)
                        {
                            Unsafe.Add(ref dst, pos) = (float)qLast;
                        }
                        else
                        {
                            Unsafe.Add(ref dst, pos) = (float)InterpDouble(fx, ref rRef, ref qRef, m);
                        }
                    }
                }
                else
                {
                    for (int k = 0; k < m; k++)
                    {
                        negQRev[k] = -qBuf[m - 1 - k];
                        negRRev[k] = -refs[m - 1 - k];
                    }
                    ref double nqRef = ref MemoryMarshal.GetReference(negQRev.AsSpan());
                    ref double nrRef = ref MemoryMarshal.GetReference(negRRev.AsSpan());

                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        float fx = Unsafe.Add(ref src, pos);
                        if (float.IsNaN(fx))
                        {
                            Unsafe.Add(ref dst, pos) = fx;
                        }
                        else if (fx == q0)
                        {
                            Unsafe.Add(ref dst, pos) = 0.0f;
                        }
                        else if (fx == qLast)
                        {
                            Unsafe.Add(ref dst, pos) = 1.0f;
                        }
                        else
                        {
                            double fwd = InterpDouble(fx, ref qRef, ref rRef, m);
                            double bwd = InterpDouble(-fx, ref nqRef, ref nrRef, m);
                            Unsafe.Add(ref dst, pos) = (float)(0.5 * (fwd - bwd));
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(qBuf);
                ArrayPool<double>.Shared.Return(refs);
                if (!inverse)
                {
                    ArrayPool<double>.Shared.Return(negQRev);
                    ArrayPool<double>.Shared.Return(negRRev);
                }
            }
        }

        return result;
    }

    private static double InterpDouble(double x, ref double xp, ref double fp, int m)
    {
        if (m == 1 || x < Unsafe.Add(ref xp, 0)) return Unsafe.Add(ref fp, 0);
        if (x >= Unsafe.Add(ref xp, m - 1)) return Unsafe.Add(ref fp, m - 1);

        // Upper-bound binary search: first index with xp[idx] > x
        int lo = 0;
        int hi = m;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (Unsafe.Add(ref xp, mid) <= x) lo = mid + 1;
            else hi = mid;
        }

        int lower = lo - 1;
        if (lower < 0) lower = 0;
        else if (lower > m - 2) lower = m - 2;
        int upper = lower + 1;

        double x0 = Unsafe.Add(ref xp, lower);
        double x1 = Unsafe.Add(ref xp, upper);
        double f0 = Unsafe.Add(ref fp, lower);
        double f1 = Unsafe.Add(ref fp, upper);
        double dx = x1 - x0;
        return dx == 0.0 ? f0 : f0 + ((f1 - f0) / dx) * (x - x0);
    }

    /// <summary>
    /// scikit-learn's <c>QuantileTransformer._transform_col</c>. Forward: the mean of the interpolations from
    /// both ends, <c>0.5 (interp(x, q, r) - interp(-x, -q[::-1], -r[::-1]))</c>, with values at (uniform) or
    /// within 1e-7 beyond (normal) the bounds set to 0 / 1, then <c>norm.ppf</c> clipped to
    /// <c>norm.ppf(1e-7 - eps)</c> for normal output. Inverse: <c>norm.cdf</c> for normal output, then
    /// <c>interp(x, r, q)</c> with the same bound rules. NaN passes through.
    /// </summary>
    private Tensor<T> MapColumn(Tensor<T> column, T[] quantileValues, bool inverse)
    {
        int count = quantileValues.Length;
        var quantiles = new Tensor<T>((T[])quantileValues.Clone(), new[] { count });
        var references = References(count);
        bool normal = _outputDistribution == OutputDistributionType.Normal;

        var nanMask = ScalerTensorOps.NanMask(column);
        var x = ScalerTensorOps.FillNan(column, NumOps.Zero);
        if (inverse && normal)
        {
            // norm.cdf(x) = (1 + erf(x / sqrt(2))) / 2
            var erf = Engine.TensorErf(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.0 / Math.Sqrt(2.0))));
            x = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(erf, NumOps.One), NumOps.FromDouble(0.5));
        }

        T lowerX = inverse ? NumOps.Zero : quantileValues[0];
        T upperX = inverse ? NumOps.One : quantileValues[count - 1];
        T lowerY = inverse ? quantileValues[0] : NumOps.Zero;
        T upperY = inverse ? quantileValues[count - 1] : NumOps.One;
        var threshold = NumOps.FromDouble(BoundsThreshold);
        var lowerMask = normal
            ? Engine.TensorLessThan(Engine.TensorSubtractScalar(x, threshold), lowerX)
            : Engine.TensorEquals(x, lowerX);
        var upperMask = normal
            ? Engine.TensorGreaterThan(Engine.TensorAddScalar(x, threshold), upperX)
            : Engine.TensorEquals(x, upperX);

        Tensor<T> y;
        if (inverse)
        {
            y = Interp(x, references, quantiles);
        }
        else
        {
            var forward = Interp(x, quantiles, references);
            var backward = Interp(Engine.TensorNegate(x), Engine.TensorNegate(Reverse(quantiles)), Engine.TensorNegate(Reverse(references)));
            y = Engine.TensorMultiplyScalar(Engine.TensorSubtract(forward, backward), NumOps.FromDouble(0.5));
        }

        int n = column.Length;
        y = Engine.TensorWhere(upperMask, PreprocessingTensorOps.Filled(new[] { n }, upperY), y);
        y = Engine.TensorWhere(lowerMask, PreprocessingTensorOps.Filled(new[] { n }, lowerY), y);

        if (!inverse && normal)
        {
            // scikit-learn computes the clip bounds in float64 (+/-5.1993...) and clips the T data to them. In T,
            // 1 - (1e-7 - eps) rounds to 1 for Half (an infinite upper bound) and to 1 - 2^-23 for float (5.16).
            var clipBounds = Engine.TensorNdtri(new Tensor<double>(
                new[] { BoundsThreshold - Float64Spacing, 1 - (BoundsThreshold - Float64Spacing) }, new[] { 2 }))
                .AsSpan().ToArray();
            y = Engine.TensorClamp(Engine.TensorNdtri(y), NumOps.FromDouble(clipBounds[0]), NumOps.FromDouble(clipBounds[1]));
        }

        return Engine.TensorWhere(nanMask, column, y);
    }

    /// <summary>
    /// numpy's <c>interp(x, xp, fp)</c> for an increasing <paramref name="xp"/>: <c>fp[0]</c> below the range,
    /// <c>fp[-1]</c> at or above its end, otherwise the line through the bracketing points
    /// <c>xp[j] &lt;= x &lt; xp[j + 1]</c>.
    /// </summary>
    private Tensor<T> Interp(Tensor<T> x, Tensor<T> xp, Tensor<T> fp)
    {
        int n = x.Length;
        int m = xp.Length;
        var points = xp.AsSpan().ToArray();
        var values = fp.AsSpan().ToArray();
        if (m == 1)
        {
            return PreprocessingTensorOps.Filled(new[] { n }, values[0]);
        }

        var right = Engine.TensorSearchSorted(xp, x, true).AsSpan().ToArray();
        var lowerIndex = right.Select(index => Math.Min(Math.Max(index - 1, 0), m - 2)).ToArray();
        var upperIndex = lowerIndex.Select(index => index + 1).ToArray();
        var lowerTensor = new Tensor<int>(lowerIndex, new[] { n });
        var upperTensor = new Tensor<int>(upperIndex, new[] { n });
        var x0 = Engine.TensorIndexSelect(xp, lowerTensor, 0);
        var x1 = Engine.TensorIndexSelect(xp, upperTensor, 0);
        var f0 = Engine.TensorIndexSelect(fp, lowerTensor, 0);
        var f1 = Engine.TensorIndexSelect(fp, upperTensor, 0);

        var dx = Engine.TensorSubtract(x1, x0);
        var safeDx = Engine.TensorWhere(Engine.TensorEquals(dx, NumOps.Zero), PreprocessingTensorOps.Filled(new[] { n }, NumOps.One), dx);
        var slope = Engine.TensorDivide(Engine.TensorSubtract(f1, f0), safeDx);
        var y = Engine.TensorAdd(Engine.TensorMultiply(slope, Engine.TensorSubtract(x, x0)), f0);

        y = Engine.TensorWhere(Engine.TensorLessThan(x, points[0]), PreprocessingTensorOps.Filled(new[] { n }, values[0]), y);
        var atOrAboveEnd = PreprocessingTensorOps.Not(Engine.TensorLessThan(x, points[m - 1]));
        return Engine.TensorWhere(atOrAboveEnd, PreprocessingTensorOps.Filled(new[] { n }, values[m - 1]), y);
    }

    /// <summary>scikit-learn's <c>BOUNDS_THRESHOLD</c>.</summary>
    private const double BoundsThreshold = 1e-7;

    /// <summary>numpy's <c>spacing(1)</c> (the float64 machine epsilon).</summary>
    private const double Float64Spacing = 2.220446049250313e-16;

    /// <summary>The elements of a 1-D tensor in reverse order.</summary>
    private Tensor<T> Reverse(Tensor<T> values)
    {
        var reversed = values.AsSpan().ToArray();
        Array.Reverse(reversed);
        return new Tensor<T>(reversed, new[] { reversed.Length });
    }

    /// <summary>
    /// Reverses the quantile transformation.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_quantiles is null)
        {
            throw new InvalidOperationException("Transformer has not been fitted.");
        }

        return MapColumns(data, inverse: true);
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (QuantileTransformer doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
