using System.Buffers;
using System.Runtime.CompilerServices;
using SysVector = System.Numerics.Vector;
using VecDouble = System.Numerics.Vector<double>;
using VecFloat = System.Numerics.Vector<float>;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.Discretizers;

/// <summary>
/// Specifies the strategy for defining bin widths.
/// </summary>
public enum BinningStrategy
{
    /// <summary>
    /// All bins have the same width (equal-width binning).
    /// </summary>
    Uniform,

    /// <summary>
    /// Each bin contains approximately the same number of samples (quantile-based binning).
    /// </summary>
    Quantile,

    /// <summary>
    /// Uses K-means clustering to determine bin edges.
    /// </summary>
    KMeans
}

/// <summary>
/// Specifies how to encode the discretized features.
/// </summary>
public enum EncodeMode
{
    /// <summary>
    /// Returns ordinal integers (0, 1, 2, ..., n_bins-1).
    /// </summary>
    Ordinal,

    /// <summary>
    /// Returns bin indices as float values scaled to [0, 1].
    /// </summary>
    Normalized
}

/// <summary>
/// Bins continuous features into discrete intervals.
/// </summary>
/// <remarks>
/// <para>
/// KBinsDiscretizer discretizes features into k equal-width or quantile-based bins.
/// This is useful for transforming continuous features into categorical features,
/// which can help certain models like decision trees and reduce sensitivity to outliers.
/// </para>
/// <para><b>For Beginners:</b> This transformer groups continuous values into bins (categories):
/// - Uniform strategy: Divides the range into equal-width intervals
/// - Quantile strategy: Divides so each bin has roughly equal number of samples
///
/// Example with 3 bins using uniform strategy:
/// [1, 5, 10, 15, 20, 25] with range 1-25 creates bins:
/// - Bin 0: 1-9 → values 1, 5
/// - Bin 1: 9-17 → values 10, 15
/// - Bin 2: 17-25 → values 20, 25
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KBinsDiscretizer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int _nBins;
    private readonly BinningStrategy _strategy;
    private readonly EncodeMode _encode;

    // Fitted parameters: bin edges for each column
    private List<T[]>? _binEdges;

    /// <summary>
    /// Gets the number of bins used for discretization.
    /// </summary>
    public int NBins => _nBins;

    /// <summary>
    /// Gets the binning strategy used.
    /// </summary>
    public BinningStrategy Strategy => _strategy;

    /// <summary>
    /// Gets the encoding mode used.
    /// </summary>
    public EncodeMode Encode => _encode;

    /// <summary>
    /// Gets the bin edges for each feature computed during fitting.
    /// </summary>
    public List<T[]>? BinEdges => _binEdges;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// Inverse transform returns bin midpoints, as exact original values cannot be recovered.
    /// </remarks>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="KBinsDiscretizer{T}"/>.
    /// </summary>
    /// <param name="nBins">The number of bins to use. Defaults to 5.</param>
    /// <param name="strategy">The strategy for determining bin edges. Defaults to Quantile.</param>
    /// <param name="encode">The encoding mode for output. Defaults to Ordinal.</param>
    /// <param name="columnIndices">The column indices to discretize, or null for all columns.</param>
    public KBinsDiscretizer(
        int nBins = 5,
        BinningStrategy strategy = BinningStrategy.Quantile,
        EncodeMode encode = EncodeMode.Ordinal,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nBins < 2)
        {
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));
        }

        _nBins = nBins;
        _strategy = strategy;
        _encode = encode;
    }

    /// <summary>
    /// Computes the bin edges for each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        var columnsToProcess = GetColumnsToProcess(numColumns);

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (_strategy != BinningStrategy.Uniform
                || PreprocessingFastPath.CoversAllColumns(columnsToProcess, numColumns)))
        {
            if (typeof(T) == typeof(double))
            {
                _binEdges = FitCoreDouble(data, columnsToProcess, _nBins, _strategy);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                _binEdges = FitCoreFloat(data, columnsToProcess, _nBins, _strategy);
                return;
            }
        }

        _binEdges = new List<T[]>();

        for (int col = 0; col < numColumns; col++)
        {
            if (!columnsToProcess.Contains(col))
            {
                // For columns not processed, store null edges (will pass through)
                _binEdges.Add(Array.Empty<T>());
                continue;
            }

            var column = data.GetColumn(col);
            T[] edges;

            switch (_strategy)
            {
                case BinningStrategy.Uniform:
                    edges = ComputeUniformBinEdges(column);
                    break;
                case BinningStrategy.Quantile:
                    edges = ComputeQuantileBinEdges(column);
                    break;
                case BinningStrategy.KMeans:
                    edges = ComputeKMeansBinEdges(column);
                    break;
                default:
                    throw new ArgumentException($"Unknown binning strategy: {_strategy}");
            }

            _binEdges.Add(edges);
        }
    }

    private T[] ComputeUniformBinEdges(Vector<T> column)
    {
        // Find min and max
        // As master's NumOps.Compare scan (double.CompareTo orders NaN below every number): any NaN is the
        // minimum, so every edge is NaN, and the maximum is the largest number (NaN when there is none).
        var values = Tensor<T>.FromVector(column);
        var numbers = Numbers(values);
        T nan = NumOps.FromDouble(double.NaN);
        T min = numbers.Length < values.Length ? nan : Engine.TensorMinValue(values);
        T max = numbers.Length == 0 ? nan : Engine.TensorMaxValue(numbers);

        // Create uniform edges: min + (i / nBins) * (max - min)
        T range = NumOps.Subtract(max, min);
        var fraction = Engine.TensorDivideScalar(PreprocessingTensorOps.Range<T>(_nBins + 1), NumOps.FromDouble(_nBins));
        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(fraction, range), min).AsSpan().ToArray();
    }

    private T[] ComputeQuantileBinEdges(Vector<T> column)
    {
        // Sort the column
        // NaNs first, as master's Array.Sort with NumOps.Compare (double.CompareTo) orders them
        var values = Tensor<T>.FromVector(column);
        var numbers = Numbers(values);
        int nanCount = values.Length - numbers.Length;
        var nans = PreprocessingTensorOps.Filled(new[] { nanCount }, NumOps.FromDouble(double.NaN));
        var sortedValues = numbers.Length == 0 ? nans : nanCount == 0
            ? Engine.TensorSort(numbers).Item1
            : Engine.TensorConcatenate(new[] { nans, Engine.TensorSort(numbers).Item1 }, 0);

        // Compute quantile edges
        var index = new int[_nBins + 1];
        for (int i = 0; i <= _nBins; i++)
        {
            double quantile = (double)i / _nBins;
            index[i] = (int)(quantile * (sortedValues.Length - 1));
        }

        return Engine.TensorIndexSelect(sortedValues, new Tensor<int>(index, new[] { _nBins + 1 }), 0).AsSpan().ToArray();
    }

    private T[] ComputeKMeansBinEdges(Vector<T> column)
    {
        // Simplified K-means: use quantile initialization and iterate
        // For production use, this would need a proper K-means implementation
        // For now, fall back to quantile-based edges
        return ComputeQuantileBinEdges(column);
    }

    /// <summary>
    /// Transforms the data by discretizing each feature into bins.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The discretized data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_binEdges is null)
        {
            throw new InvalidOperationException("Discretizer has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _binEdges, GetColumnsToProcess(numColumns), _nBins, _encode);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _binEdges, GetColumnsToProcess(numColumns), _nBins, _encode);
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j) && _binEdges[j].Length > 0)
            {
                var binIndex = FindBins(column, _binEdges[j]).Cast<T>();
                column = _encode == EncodeMode.Ordinal
                    ? binIndex
                    : engine.TensorDivideScalar(binIndex, NumOps.FromDouble(_nBins - 1)); // Normalized
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    /// <summary>
    /// The bin of each value: the first bin whose upper edge is at least the value, or the last bin for values
    /// above every edge.
    /// </summary>
    private Tensor<int> FindBins(Tensor<T> values, T[] edges)
    {
        if (values.Length == 0)
            return new Tensor<int>(new[] { 0 });

        // Master's scan compares with NumOps.Compare (double.CompareTo, NaN below every number): a NaN value is at
        // most the first edge (bin 0), and no number is at most a NaN edge. The fitted NaN edges lead the edges.
        int upperEdges = edges.Length - 1;
        var upper = new Tensor<T>(edges.Skip(1).ToArray(), new[] { upperEdges });
        var numericEdges = Numbers(upper);
        int nanEdges = upperEdges - numericEdges.Length;
        var bins = numericEdges.Length == 0
            ? new int[values.Length]
            : Engine.TensorSearchSorted(numericEdges, values, false).AsSpan().ToArray();
        var isNumber = IsNumber(values).Cast<int>().AsSpan().ToArray();
        for (int i = 0; i < bins.Length; i++)
            bins[i] = isNumber[i] == 0 ? 0 : Math.Min(bins[i] + nanEdges, _nBins - 1);
        return new Tensor<int>(bins, new[] { bins.Length });
    }

    /// <summary>A 0/1 mask of the entries of <paramref name="values"/> that are numbers (not NaN).</summary>
    private Tensor<T> IsNumber(Tensor<T> values)
    {
        var shape = values.Shape.ToArray();
        return Engine.TensorWhere(Engine.TensorIsNan(values), new Tensor<T>(shape), PreprocessingTensorOps.Filled(shape, NumOps.One));
    }

    /// <summary>The entries of a 1-D <paramref name="values"/> that are numbers (not NaN), in order.</summary>
    private Tensor<T> Numbers(Tensor<T> values)
    {
        var positions = PreprocessingTensorOps.MaskPositions(IsNumber(values));
        if (positions.Length == 0)
            return new Tensor<T>(new[] { 0 });
        return positions.Length == values.Length
            ? values
            : Engine.TensorIndexSelect(values, new Tensor<int>(positions, new[] { positions.Length }), 0);
    }

    /// <summary>
    /// Reverses the discretization by returning bin midpoints.
    /// </summary>
    /// <param name="data">The discretized data.</param>
    /// <returns>The approximate original-scale data using bin midpoints.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_binEdges is null)
        {
            throw new InvalidOperationException("Discretizer has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int[] selectedCols = GetColumnsToProcess(numColumns);
            // The typed inverses read edges[lo] unchecked with lo clamped only to nBins - 1. Fitted edges always
            // have nBins + 1 entries, but BinEdges is a public mutable list: a shortened non-empty array takes
            // the reference path, which reports the bad index through its managed checks.
            if (EdgesCoverBins(_binEdges, selectedCols, _nBins))
            {
                return typeof(T) == typeof(double)
                    ? InverseTransformCoreDouble(data, _binEdges, selectedCols, _nBins, _encode)
                    : InverseTransformCoreFloat(data, _binEdges, selectedCols, _nBins, _encode);
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);
        T bins = NumOps.FromDouble(_nBins - 1);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            var edgeValues = _binEdges[j];
            if (processSet.Contains(j) && edgeValues.Length > 0 && numRows > 0)
            {
                // Get bin index from value (truncated for ordinal codes, rounded for normalized ones)
                var binIndex = _encode == EncodeMode.Ordinal
                    ? engine.TensorTrunc(column)
                    : engine.TensorRound(engine.TensorMultiplyScalar(column, bins));

                // (int)NaN clamps to bin 0 in master (int.MinValue on net8, 0 on net9+)
                binIndex = engine.TensorWhere(engine.TensorIsNan(binIndex), new Tensor<T>(binIndex.Shape.ToArray()), binIndex);

                // Clamp to valid range
                var lower = engine.TensorClamp(binIndex, NumOps.Zero, bins);
                var lowerIndex = lower.Cast<int>();
                var upperIndex = engine.TensorClamp(engine.TensorAddScalar(lower, NumOps.One), NumOps.Zero,
                    NumOps.FromDouble(edgeValues.Length - 1)).Cast<int>();

                // Return bin midpoint
                var edges = new Tensor<T>(edgeValues, new[] { edgeValues.Length });
                column = engine.TensorDivideScalar(
                    engine.TensorAdd(engine.TensorIndexSelect(edges, lowerIndex, 0), engine.TensorIndexSelect(edges, upperIndex, 0)),
                    NumOps.FromDouble(2.0));
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private static List<T[]> FitCoreDouble(Matrix<T> data, int[] selectedCols, int nBins, BinningStrategy strategy)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new List<T[]>(cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                active[selectedCols[i]] = true;
            }

            if (strategy == BinningStrategy.Uniform)
            {
                double[] mins = ArrayPool<double>.Shared.Rent(cols);
                double[] maxs = ArrayPool<double>.Shared.Rent(cols);
                bool[] hasNan = ArrayPool<bool>.Shared.Rent(cols);
                try
                {
                    for (int c = 0; c < cols; c++)
                    {
                        mins[c] = double.PositiveInfinity;
                        maxs[c] = double.NegativeInfinity;
                        hasNan[c] = rows == 0;
                    }

                    if (rows > 0 && cols > 0)
                    {
                        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                        ref double minRef = ref MemoryMarshal.GetReference(mins.AsSpan());
                        ref double maxRef = ref MemoryMarshal.GetReference(maxs.AsSpan());
                        int vecCount = VecDouble.Count;
                        bool useSimd = SysVector.IsHardwareAccelerated && cols >= vecCount;

                        for (int r = 0; r < rows; r++)
                        {
                            int rowOff = r * cols;
                            int c = 0;
                            if (useSimd)
                            {
                                int limit = cols - vecCount;
                                for (; c <= limit; c += vecCount)
                                {
                                    var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                                    if (SysVector.EqualsAll(v, v))
                                    {
                                        var vMin = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref minRef, c)));
                                        var vMax = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref maxRef, c)));
                                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref minRef, c)), SysVector.Min(vMin, v));
                                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref maxRef, c)), SysVector.Max(vMax, v));
                                    }
                                    else
                                    {
                                        for (int k = 0; k < vecCount; k++)
                                        {
                                            double val = Unsafe.Add(ref src, rowOff + c + k);
                                            if (double.IsNaN(val))
                                            {
                                                hasNan[c + k] = true;
                                            }
                                            else
                                            {
                                                if (val < mins[c + k]) mins[c + k] = val;
                                                if (val > maxs[c + k]) maxs[c + k] = val;
                                            }
                                        }
                                    }
                                }
                            }
                            for (; c < cols; c++)
                            {
                                double val = Unsafe.Add(ref src, rowOff + c);
                                if (double.IsNaN(val))
                                {
                                    hasNan[c] = true;
                                }
                                else
                                {
                                    if (val < mins[c]) mins[c] = val;
                                    if (val > maxs[c]) maxs[c] = val;
                                }
                            }
                        }
                    }

                    double invBins = 1.0 / nBins;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!active[c])
                        {
                            result.Add(Array.Empty<T>());
                            continue;
                        }

                        var edges = new T[nBins + 1];
                        ref double edgeRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(edges.AsSpan()));
                        if (hasNan[c])
                        {
                            for (int i = 0; i <= nBins; i++)
                                Unsafe.Add(ref edgeRef, i) = double.NaN;
                        }
                        else
                        {
                            double min = mins[c];
                            double range = maxs[c] - min;
                            for (int i = 0; i <= nBins; i++)
                                Unsafe.Add(ref edgeRef, i) = min + (i * invBins) * range;
                        }
                        result.Add(edges);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(mins);
                    ArrayPool<double>.Shared.Return(maxs);
                    ArrayPool<bool>.Shared.Return(hasNan);
                }
            }
            else if (strategy == BinningStrategy.Quantile || strategy == BinningStrategy.KMeans)
            {
                double[] colBuf = rows > 0 ? ArrayPool<double>.Shared.Rent(rows) : Array.Empty<double>();
                try
                {
                    ref double src = ref (rows > 0 && cols > 0
                        ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()))
                        : ref Unsafe.NullRef<double>());

                    for (int c = 0; c < cols; c++)
                    {
                        if (!active[c])
                        {
                            result.Add(Array.Empty<T>());
                            continue;
                        }

                        for (int r = 0; r < rows; r++)
                            colBuf[r] = Unsafe.Add(ref src, r * cols + c);

                        Array.Sort(colBuf, 0, rows);

                        var edges = new T[nBins + 1];
                        ref double edgeRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(edges.AsSpan()));
                        int lastIdx = rows - 1;
                        for (int i = 0; i <= nBins; i++)
                        {
                            int idx = (int)(((double)i / nBins) * lastIdx);
                            Unsafe.Add(ref edgeRef, i) = rows > 0 ? colBuf[idx] : double.NaN;
                        }
                        result.Add(edges);
                    }
                }
                finally
                {
                    if (rows > 0) ArrayPool<double>.Shared.Return(colBuf);
                }
            }
            else
            {
                throw new ArgumentException($"Unknown binning strategy: {strategy}");
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }

        return result;
    }

    private static List<T[]> FitCoreFloat(Matrix<T> data, int[] selectedCols, int nBins, BinningStrategy strategy)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new List<T[]>(cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                active[selectedCols[i]] = true;
            }

            if (strategy == BinningStrategy.Uniform)
            {
                float[] mins = ArrayPool<float>.Shared.Rent(cols);
                float[] maxs = ArrayPool<float>.Shared.Rent(cols);
                bool[] hasNan = ArrayPool<bool>.Shared.Rent(cols);
                try
                {
                    for (int c = 0; c < cols; c++)
                    {
                        mins[c] = float.PositiveInfinity;
                        maxs[c] = float.NegativeInfinity;
                        hasNan[c] = rows == 0;
                    }

                    if (rows > 0 && cols > 0)
                    {
                        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                        ref float minRef = ref MemoryMarshal.GetReference(mins.AsSpan());
                        ref float maxRef = ref MemoryMarshal.GetReference(maxs.AsSpan());
                        int vecCount = VecFloat.Count;
                        bool useSimd = SysVector.IsHardwareAccelerated && cols >= vecCount;

                        for (int r = 0; r < rows; r++)
                        {
                            int rowOff = r * cols;
                            int c = 0;
                            if (useSimd)
                            {
                                int limit = cols - vecCount;
                                for (; c <= limit; c += vecCount)
                                {
                                    var v = Unsafe.ReadUnaligned<VecFloat>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                                    if (SysVector.EqualsAll(v, v))
                                    {
                                        var vMin = Unsafe.ReadUnaligned<VecFloat>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref minRef, c)));
                                        var vMax = Unsafe.ReadUnaligned<VecFloat>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref maxRef, c)));
                                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref minRef, c)), SysVector.Min(vMin, v));
                                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref maxRef, c)), SysVector.Max(vMax, v));
                                    }
                                    else
                                    {
                                        for (int k = 0; k < vecCount; k++)
                                        {
                                            float val = Unsafe.Add(ref src, rowOff + c + k);
                                            if (float.IsNaN(val))
                                            {
                                                hasNan[c + k] = true;
                                            }
                                            else
                                            {
                                                if (val < mins[c + k]) mins[c + k] = val;
                                                if (val > maxs[c + k]) maxs[c + k] = val;
                                            }
                                        }
                                    }
                                }
                            }
                            for (; c < cols; c++)
                            {
                                float val = Unsafe.Add(ref src, rowOff + c);
                                if (float.IsNaN(val))
                                {
                                    hasNan[c] = true;
                                }
                                else
                                {
                                    if (val < mins[c]) mins[c] = val;
                                    if (val > maxs[c]) maxs[c] = val;
                                }
                            }
                        }
                    }

                    float invBins = 1f / nBins;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!active[c])
                        {
                            result.Add(Array.Empty<T>());
                            continue;
                        }

                        var edges = new T[nBins + 1];
                        ref float edgeRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(edges.AsSpan()));
                        if (hasNan[c])
                        {
                            for (int i = 0; i <= nBins; i++)
                                Unsafe.Add(ref edgeRef, i) = float.NaN;
                        }
                        else
                        {
                            float min = mins[c];
                            float range = maxs[c] - min;
                            for (int i = 0; i <= nBins; i++)
                                Unsafe.Add(ref edgeRef, i) = min + (i * invBins) * range;
                        }
                        result.Add(edges);
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(mins);
                    ArrayPool<float>.Shared.Return(maxs);
                    ArrayPool<bool>.Shared.Return(hasNan);
                }
            }
            else if (strategy == BinningStrategy.Quantile || strategy == BinningStrategy.KMeans)
            {
                float[] colBuf = rows > 0 ? ArrayPool<float>.Shared.Rent(rows) : Array.Empty<float>();
                try
                {
                    ref float src = ref (rows > 0 && cols > 0
                        ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()))
                        : ref Unsafe.NullRef<float>());

                    for (int c = 0; c < cols; c++)
                    {
                        if (!active[c])
                        {
                            result.Add(Array.Empty<T>());
                            continue;
                        }

                        for (int r = 0; r < rows; r++)
                            colBuf[r] = Unsafe.Add(ref src, r * cols + c);

                        Array.Sort(colBuf, 0, rows);

                        var edges = new T[nBins + 1];
                        ref float edgeRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(edges.AsSpan()));
                        int lastIdx = rows - 1;
                        for (int i = 0; i <= nBins; i++)
                        {
                            int idx = (int)(((double)i / nBins) * lastIdx);
                            Unsafe.Add(ref edgeRef, i) = rows > 0 ? colBuf[idx] : float.NaN;
                        }
                        result.Add(edges);
                    }
                }
                finally
                {
                    if (rows > 0) ArrayPool<float>.Shared.Return(colBuf);
                }
            }
            else
            {
                throw new ArgumentException($"Unknown binning strategy: {strategy}");
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }

        return result;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, List<T[]> binEdges, int[] selectedCols, int nBins, EncodeMode encode)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (binEdges[col].Length > 0) active[col] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            double invDenom = encode == EncodeMode.Normalized ? 1.0 / (nBins - 1) : 1.0;
            int maxBin = nBins - 1;

            for (int c = 0; c < cols; c++)
            {
                if (!active[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var edgeArr = binEdges[c];
                ref double edges = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(edgeArr.AsSpan()));
                int edgeCount = edgeArr.Length;
                int firstNum = 1;
                while (firstNum < edgeCount && double.IsNaN(Unsafe.Add(ref edges, firstNum))) firstNum++;
                int nanEdges = firstNum - 1;
                int numCount = edgeCount - firstNum;

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    double v = Unsafe.Add(ref src, idx);
                    int bin;
                    if (double.IsNaN(v))
                    {
                        bin = 0;
                    }
                    else if (numCount == 0)
                    {
                        bin = nanEdges < maxBin ? nanEdges : maxBin;
                    }
                    else
                    {
                        int lo = 0;
                        int hi = numCount;
                        while (lo < hi)
                        {
                            int mid = lo + ((hi - lo) >> 1);
                            if (Unsafe.Add(ref edges, firstNum + mid) < v)
                            {
                                lo = mid + 1;
                            }
                            else
                            {
                                hi = mid;
                            }
                        }
                        int b = lo + nanEdges;
                        bin = b < maxBin ? b : maxBin;
                    }
                    Unsafe.Add(ref dst, idx) = encode == EncodeMode.Normalized ? bin * invDenom : bin;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, List<T[]> binEdges, int[] selectedCols, int nBins, EncodeMode encode)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (binEdges[col].Length > 0) active[col] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            float invDenom = encode == EncodeMode.Normalized ? 1f / (nBins - 1) : 1f;
            int maxBin = nBins - 1;

            for (int c = 0; c < cols; c++)
            {
                if (!active[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var edgeArr = binEdges[c];
                ref float edges = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(edgeArr.AsSpan()));
                int edgeCount = edgeArr.Length;
                int firstNum = 1;
                while (firstNum < edgeCount && float.IsNaN(Unsafe.Add(ref edges, firstNum))) firstNum++;
                int nanEdges = firstNum - 1;
                int numCount = edgeCount - firstNum;

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    float v = Unsafe.Add(ref src, idx);
                    int bin;
                    if (float.IsNaN(v))
                    {
                        bin = 0;
                    }
                    else if (numCount == 0)
                    {
                        bin = nanEdges < maxBin ? nanEdges : maxBin;
                    }
                    else
                    {
                        int lo = 0;
                        int hi = numCount;
                        while (lo < hi)
                        {
                            int mid = lo + ((hi - lo) >> 1);
                            if (Unsafe.Add(ref edges, firstNum + mid) < v)
                            {
                                lo = mid + 1;
                            }
                            else
                            {
                                hi = mid;
                            }
                        }
                        int b = lo + nanEdges;
                        bin = b < maxBin ? b : maxBin;
                    }
                    Unsafe.Add(ref dst, idx) = encode == EncodeMode.Normalized ? bin * invDenom : bin;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    /// <summary>
    /// True when every selected column's edge array is empty (pass-through) or long enough for every bin code the
    /// typed inverse can produce (0..nBins - 1).
    /// </summary>
    private static bool EdgesCoverBins(List<T[]> binEdges, int[] selectedCols, int nBins)
    {
        for (int i = 0; i < selectedCols.Length; i++)
        {
            int col = selectedCols[i];
            if ((uint)col >= (uint)binEdges.Count)
            {
                return false;
            }

            var edges = binEdges[col];
            if (edges is null || (edges.Length > 0 && edges.Length < nBins))
            {
                return false;
            }
        }

        return true;
    }

    private static Matrix<T> InverseTransformCoreDouble(Matrix<T> data, List<T[]> binEdges, int[] selectedCols, int nBins, EncodeMode encode)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (binEdges[col].Length > 0) active[col] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            int maxBin = nBins - 1;

            for (int c = 0; c < cols; c++)
            {
                if (!active[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var edgeArr = binEdges[c];
                ref double edges = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(edgeArr.AsSpan()));
                int maxEdge = edgeArr.Length - 1;

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    double v = Unsafe.Add(ref src, idx);
                    double bVal = encode == EncodeMode.Ordinal ? Math.Truncate(v) : Math.Round(v * maxBin);
                    // Clamp in double before the cast, as the reference TensorClamp does: an out-of-range code
                    // (e.g. +Infinity) converts to int.MinValue before .NET 9 and would select bin 0.
                    int lo = double.IsNaN(bVal) || bVal <= 0.0 ? 0 : bVal >= maxBin ? maxBin : (int)bVal;
                    int hi = lo + 1 <= maxEdge ? lo + 1 : maxEdge;
                    Unsafe.Add(ref dst, idx) = 0.5 * (Unsafe.Add(ref edges, lo) + Unsafe.Add(ref edges, hi));
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    private static Matrix<T> InverseTransformCoreFloat(Matrix<T> data, List<T[]> binEdges, int[] selectedCols, int nBins, EncodeMode encode)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (binEdges[col].Length > 0) active[col] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            int maxBin = nBins - 1;

            for (int c = 0; c < cols; c++)
            {
                if (!active[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var edgeArr = binEdges[c];
                ref float edges = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(edgeArr.AsSpan()));
                int maxEdge = edgeArr.Length - 1;

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    float v = Unsafe.Add(ref src, idx);
                    double bVal = encode == EncodeMode.Ordinal ? Math.Truncate(v) : Math.Round(v * maxBin);
                    // Clamp in double before the cast, as the reference TensorClamp does: an out-of-range code
                    // (e.g. +Infinity) converts to int.MinValue before .NET 9 and would select bin 0.
                    int lo = double.IsNaN(bVal) || bVal <= 0.0 ? 0 : bVal >= maxBin ? maxBin : (int)bVal;
                    int hi = lo + 1 <= maxEdge ? lo + 1 : maxEdge;
                    Unsafe.Add(ref dst, idx) = 0.5f * (Unsafe.Add(ref edges, lo) + Unsafe.Add(ref edges, hi));
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (KBinsDiscretizer doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
