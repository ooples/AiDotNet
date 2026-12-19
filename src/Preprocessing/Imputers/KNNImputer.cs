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

namespace AiDotNet.Preprocessing.Imputers;

/// <summary>
/// Imputes missing values using K-Nearest Neighbors.
/// </summary>
/// <remarks>
/// <para>
/// KNNImputer replaces missing values with the mean (or weighted mean) of the K nearest
/// neighbors found in the training set. Each sample's missing values are imputed using
/// the values from the K most similar samples that have non-missing values for that feature.
/// </para>
/// <para><b>For Beginners:</b> This imputer fills in missing values by looking at similar data points:
/// - Finds the K most similar rows that have the value you need
/// - Uses their average to fill in the missing value
/// - "Similar" is measured using Euclidean distance on non-missing features
///
/// Example: If you're missing someone's income, KNN finds K similar people
/// (same age, education, etc.) and uses their average income.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KNNImputer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int _nNeighbors;
    private readonly KNNWeights _weights;
    private readonly double _missingValue;

    // Fitted parameters
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _fitData;

    /// <summary>
    /// Gets the number of neighbors to use for imputation.
    /// </summary>
    public int NNeighbors => _nNeighbors;

    /// <summary>
    /// Gets the weighting scheme used for neighbors.
    /// </summary>
    public KNNWeights Weights => _weights;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="KNNImputer{T}"/>.
    /// </summary>
    /// <param name="nNeighbors">Number of neighbors to use. Defaults to 5.</param>
    /// <param name="weights">Weight function used in prediction. Defaults to Uniform.</param>
    /// <param name="missingValue">The value to treat as missing. Defaults to NaN.</param>
    /// <param name="columnIndices">The column indices to impute, or null for all columns.</param>
    public KNNImputer(
        int nNeighbors = 5,
        KNNWeights weights = KNNWeights.Uniform,
        double missingValue = double.NaN,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nNeighbors < 1)
        {
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));
        }

        _nNeighbors = nNeighbors;
        _weights = weights;
        _missingValue = missingValue;
    }

    /// <summary>
    /// Stores the training data for neighbor lookup.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        // Store a copy of the training data for neighbor lookup
        _fitData = data.Clone();
    }

    /// <summary>
    /// Imputes missing values using K-nearest neighbors.
    /// </summary>
    /// <param name="data">The data to impute.</param>
    /// <returns>The data with missing values imputed.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_fitData is null)
        {
            throw new InvalidOperationException("Imputer has not been fitted.");
        }

        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        ScalerTensorOps.EnsureColumnCount(data, _fitData.Columns);

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformCoreDouble(data, _fitData);
            if (typeof(T) == typeof(float))
                return TransformCoreFloat(data, _fitData);
        }

        var x = Tensor<T>.FromMatrix(data);
        var fit = Tensor<T>.FromMatrix(_fitData);
        var missing = MissingMask(x);
        var fitMissing = MissingMask(fit);

        // scikit-learn KNNImputer: nan_euclidean distances between the query rows and the training rows;
        // for each missing entry the donors are the n_neighbors nearest training rows that have that
        // column, averaged uniformly or by inverse distance. The distances are computed in float64, as
        // scikit-learn's euclidean_distances does for float32 data (_euclidean_distances_upcast): the
        // a^2 + b^2 - 2ab expansion cancels catastrophically in a narrow T, and for Half the squares of
        // values past 256 overflow (inf - inf is NaN, which left every donor unusable).
        var distances = _fitData.Rows == 0
            ? null
            : NanEuclideanDistances(AsDouble(x), AsDouble(missing), AsDouble(fit), AsDouble(fitMissing));
        var columns = new List<Tensor<T>>(numColumns);
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        for (int col = 0; col < numColumns; col++)
        {
            var column = PreprocessingTensorOps.ColumnVector(x, col);
            var receivers = processSet.Contains(col)
                ? PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.ColumnVector(missing, col))
                : Array.Empty<int>();
            if (receivers.Length == 0)
            {
                columns.Add(column);
                continue;
            }

            var imputed = ImputeColumn(col, receivers, distances, fit, fitMissing);
            var receiverIndex = new Tensor<int>(receivers, new[] { receivers.Length });
            columns.Add(Engine.TensorScatter(column.Clone(), receiverIndex, imputed, 0));
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data, Matrix<T> fitData)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        int nFit = fitData.Rows;
        var result = new Matrix<T>(numRows, numCols);
        data.AsSpan().CopyTo(result.AsWritableSpan());

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        bool[] isProcessed = new bool[numCols];
        for (int c = 0; c < numCols; c++) isProcessed[c] = processSet.Contains(c);

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double fit = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fitData.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        bool missingIsNaN = double.IsNaN(_missingValue);
        double missingVal = _missingValue;
        int kMax = _nNeighbors;
        bool distanceWeighted = _weights == KNNWeights.Distance;

        double[] colMeans = ArrayPool<double>.Shared.Rent(numCols);
        double[] dists = nFit > 0 ? ArrayPool<double>.Shared.Rent(nFit) : Array.Empty<double>();
        double[] topDists = ArrayPool<double>.Shared.Rent(kMax);
        double[] topVals = ArrayPool<double>.Shared.Rent(kMax);
        try
        {
            for (int c = 0; c < numCols; c++)
            {
                double sum = 0.0;
                int cnt = 0;
                for (int f = 0; f < nFit; f++)
                {
                    double fv = Unsafe.Add(ref fit, f * numCols + c);
                    if (!IsMissingDouble(fv, missingIsNaN, missingVal))
                    {
                        sum += fv;
                        cnt++;
                    }
                }
                colMeans[c] = cnt > 0 ? sum / cnt : 0.0;
            }

            for (int r = 0; r < numRows; r++)
            {
                int rowOff = r * numCols;
                bool hasMissing = false;
                for (int c = 0; c < numCols; c++)
                {
                    if (isProcessed[c] && IsMissingDouble(Unsafe.Add(ref src, rowOff + c), missingIsNaN, missingVal))
                    {
                        hasMissing = true;
                        break;
                    }
                }
                if (!hasMissing) continue;

                if (nFit == 0)
                {
                    for (int c = 0; c < numCols; c++)
                    {
                        if (isProcessed[c] && IsMissingDouble(Unsafe.Add(ref src, rowOff + c), missingIsNaN, missingVal))
                            Unsafe.Add(ref dst, rowOff + c) = 0.0;
                    }
                    continue;
                }

                // Compute nan_euclidean distances from query row r to all training rows
                for (int f = 0; f < nFit; f++)
                {
                    int fOff = f * numCols;
                    double sumSq = 0.0;
                    int overlap = 0;
                    for (int c = 0; c < numCols; c++)
                    {
                        double qv = Unsafe.Add(ref src, rowOff + c);
                        double fv = Unsafe.Add(ref fit, fOff + c);
                        if (!IsMissingDouble(qv, missingIsNaN, missingVal) && !IsMissingDouble(fv, missingIsNaN, missingVal))
                        {
                            double diff = qv - fv;
                            sumSq += diff * diff;
                            overlap++;
                        }
                    }
                    dists[f] = overlap == 0 ? double.NaN : Math.Sqrt((numCols * sumSq) / overlap);
                }

                for (int c = 0; c < numCols; c++)
                {
                    if (!isProcessed[c] || !IsMissingDouble(Unsafe.Add(ref src, rowOff + c), missingIsNaN, missingVal))
                        continue;

                    int found = 0;
                    for (int f = 0; f < nFit; f++)
                    {
                        double d = dists[f];
                        if (double.IsNaN(d)) continue;
                        double fv = Unsafe.Add(ref fit, f * numCols + c);
                        if (IsMissingDouble(fv, missingIsNaN, missingVal)) continue;

                        if (found < kMax)
                        {
                            int pos = found;
                            while (pos > 0 && d < topDists[pos - 1])
                            {
                                topDists[pos] = topDists[pos - 1];
                                topVals[pos] = topVals[pos - 1];
                                pos--;
                            }
                            topDists[pos] = d;
                            topVals[pos] = fv;
                            found++;
                        }
                        else if (d < topDists[kMax - 1])
                        {
                            int pos = kMax - 1;
                            while (pos > 0 && d < topDists[pos - 1])
                            {
                                topDists[pos] = topDists[pos - 1];
                                topVals[pos] = topVals[pos - 1];
                                pos--;
                            }
                            topDists[pos] = d;
                            topVals[pos] = fv;
                        }
                    }

                    if (found == 0)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = colMeans[c];
                    }
                    else if (!distanceWeighted)
                    {
                        double sum = 0.0;
                        for (int i = 0; i < found; i++) sum += topVals[i];
                        Unsafe.Add(ref dst, rowOff + c) = sum / found;
                    }
                    else
                    {
                        if (topDists[0] == 0.0)
                        {
                            double sum = 0.0;
                            int zCnt = 0;
                            for (int i = 0; i < found && topDists[i] == 0.0; i++)
                            {
                                sum += topVals[i];
                                zCnt++;
                            }
                            Unsafe.Add(ref dst, rowOff + c) = sum / zCnt;
                        }
                        else
                        {
                            double num = 0.0;
                            double den = 0.0;
                            for (int i = 0; i < found; i++)
                            {
                                double w = 1.0 / topDists[i];
                                num += w * topVals[i];
                                den += w;
                            }
                            Unsafe.Add(ref dst, rowOff + c) = num / den;
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colMeans);
            if (nFit > 0) ArrayPool<double>.Shared.Return(dists);
            ArrayPool<double>.Shared.Return(topDists);
            ArrayPool<double>.Shared.Return(topVals);
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data, Matrix<T> fitData)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        int nFit = fitData.Rows;
        var result = new Matrix<T>(numRows, numCols);
        data.AsSpan().CopyTo(result.AsWritableSpan());

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        bool[] isProcessed = new bool[numCols];
        for (int c = 0; c < numCols; c++) isProcessed[c] = processSet.Contains(c);

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float fit = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fitData.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        bool missingIsNaN = double.IsNaN(_missingValue);
        float missingVal = (float)_missingValue;
        int kMax = _nNeighbors;
        bool distanceWeighted = _weights == KNNWeights.Distance;

        double[] colMeans = ArrayPool<double>.Shared.Rent(numCols);
        double[] dists = nFit > 0 ? ArrayPool<double>.Shared.Rent(nFit) : Array.Empty<double>();
        double[] topDists = ArrayPool<double>.Shared.Rent(kMax);
        double[] topVals = ArrayPool<double>.Shared.Rent(kMax);
        try
        {
            for (int c = 0; c < numCols; c++)
            {
                double sum = 0.0;
                int cnt = 0;
                for (int f = 0; f < nFit; f++)
                {
                    float fv = Unsafe.Add(ref fit, f * numCols + c);
                    if (!IsMissingFloat(fv, missingIsNaN, missingVal))
                    {
                        sum += fv;
                        cnt++;
                    }
                }
                colMeans[c] = cnt > 0 ? sum / cnt : 0.0;
            }

            for (int r = 0; r < numRows; r++)
            {
                int rowOff = r * numCols;
                bool hasMissing = false;
                for (int c = 0; c < numCols; c++)
                {
                    if (isProcessed[c] && IsMissingFloat(Unsafe.Add(ref src, rowOff + c), missingIsNaN, missingVal))
                    {
                        hasMissing = true;
                        break;
                    }
                }
                if (!hasMissing) continue;

                if (nFit == 0)
                {
                    for (int c = 0; c < numCols; c++)
                    {
                        if (isProcessed[c] && IsMissingFloat(Unsafe.Add(ref src, rowOff + c), missingIsNaN, missingVal))
                            Unsafe.Add(ref dst, rowOff + c) = 0.0f;
                    }
                    continue;
                }

                for (int f = 0; f < nFit; f++)
                {
                    int fOff = f * numCols;
                    double sumSq = 0.0;
                    int overlap = 0;
                    for (int c = 0; c < numCols; c++)
                    {
                        float qv = Unsafe.Add(ref src, rowOff + c);
                        float fv = Unsafe.Add(ref fit, fOff + c);
                        if (!IsMissingFloat(qv, missingIsNaN, missingVal) && !IsMissingFloat(fv, missingIsNaN, missingVal))
                        {
                            double diff = (double)qv - (double)fv;
                            sumSq += diff * diff;
                            overlap++;
                        }
                    }
                    dists[f] = overlap == 0 ? double.NaN : Math.Sqrt((numCols * sumSq) / overlap);
                }

                for (int c = 0; c < numCols; c++)
                {
                    if (!isProcessed[c] || !IsMissingFloat(Unsafe.Add(ref src, rowOff + c), missingIsNaN, missingVal))
                        continue;

                    int found = 0;
                    for (int f = 0; f < nFit; f++)
                    {
                        double d = dists[f];
                        if (double.IsNaN(d)) continue;
                        float fv = Unsafe.Add(ref fit, f * numCols + c);
                        if (IsMissingFloat(fv, missingIsNaN, missingVal)) continue;

                        if (found < kMax)
                        {
                            int pos = found;
                            while (pos > 0 && d < topDists[pos - 1])
                            {
                                topDists[pos] = topDists[pos - 1];
                                topVals[pos] = topVals[pos - 1];
                                pos--;
                            }
                            topDists[pos] = d;
                            topVals[pos] = fv;
                            found++;
                        }
                        else if (d < topDists[kMax - 1])
                        {
                            int pos = kMax - 1;
                            while (pos > 0 && d < topDists[pos - 1])
                            {
                                topDists[pos] = topDists[pos - 1];
                                topVals[pos] = topVals[pos - 1];
                                pos--;
                            }
                            topDists[pos] = d;
                            topVals[pos] = fv;
                        }
                    }

                    if (found == 0)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = (float)colMeans[c];
                    }
                    else if (!distanceWeighted)
                    {
                        double sum = 0.0;
                        for (int i = 0; i < found; i++) sum += topVals[i];
                        Unsafe.Add(ref dst, rowOff + c) = (float)(sum / found);
                    }
                    else
                    {
                        if (topDists[0] == 0.0)
                        {
                            double sum = 0.0;
                            int zCnt = 0;
                            for (int i = 0; i < found && topDists[i] == 0.0; i++)
                            {
                                sum += topVals[i];
                                zCnt++;
                            }
                            Unsafe.Add(ref dst, rowOff + c) = (float)(sum / zCnt);
                        }
                        else
                        {
                            double num = 0.0;
                            double den = 0.0;
                            for (int i = 0; i < found; i++)
                            {
                                double w = 1.0 / topDists[i];
                                num += w * topVals[i];
                                den += w;
                            }
                            Unsafe.Add(ref dst, rowOff + c) = (float)(num / den);
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colMeans);
            if (nFit > 0) ArrayPool<double>.Shared.Return(dists);
            ArrayPool<double>.Shared.Return(topDists);
            ArrayPool<double>.Shared.Return(topVals);
        }

        return result;
    }

    private static bool IsMissingDouble(double value, bool missingIsNaN, double missingVal) =>
        double.IsNaN(value) || (!missingIsNaN && value == missingVal);

    private static bool IsMissingFloat(float value, bool missingIsNaN, float missingVal) =>
        float.IsNaN(value) || (!missingIsNaN && value == missingVal);

    /// <summary>
    /// The imputed values of column <paramref name="col"/> for the <paramref name="receivers"/> rows.
    /// </summary>
    private Tensor<T> ImputeColumn(int col, int[] receivers, Tensor<double>? distances, Tensor<T> fit, Tensor<T> fitMissing)
    {
        var fitColumn = PreprocessingTensorOps.ColumnVector(fit, col);
        var donors = PreprocessingTensorOps.MaskPositions(
            PreprocessingTensorOps.Not(PreprocessingTensorOps.ColumnVector(fitMissing, col)));
        var columnMean = CalculateColumnMean(fitColumn, donors);
        if (distances is null || donors.Length == 0)
        {
            return PreprocessingTensorOps.Filled(new[] { receivers.Length }, columnMean);
        }

        var donorIndex = new Tensor<int>(donors, new[] { donors.Length });
        var donorValues = Engine.TensorIndexSelect(fitColumn, donorIndex, 0);
        var donorDistances = Engine.TensorIndexSelect(
            Engine.TensorIndexSelect(distances, new Tensor<int>(receivers, new[] { receivers.Length }), 0), donorIndex, 1);

        var values = new Tensor<T>[receivers.Length];
        for (int r = 0; r < receivers.Length; r++)
        {
            values[r] = ImputeValue(PreprocessingTensorOps.RowVector(donorDistances, r), donorValues, columnMean);
        }

        return Engine.TensorConcatenate(values, 0);
    }

    /// <summary>
    /// 1 where an entry is missing: NaN when the missing value is NaN, otherwise an entry exactly equal to it
    /// (scikit-learn compares with <c>X == missing_values</c>, no tolerance).
    /// </summary>
    private Tensor<T> MissingMask(Tensor<T> x)
    {
        if (double.IsNaN(_missingValue))
        {
            return ScalerTensorOps.NanMask(x);
        }

        return Engine.TensorMax(ScalerTensorOps.NanMask(x), Engine.TensorEquals(x, NumOps.FromDouble(_missingValue)));
    }

    /// <summary>
    /// scikit-learn's <c>nan_euclidean_distances</c> between every query row and every training row:
    /// <c>sqrt(p / present * sum over coordinates present in both of (a - b)^2)</c>, NaN when the rows share no
    /// present coordinate. Returns [queries, training rows].
    /// </summary>
    private Tensor<double> NanEuclideanDistances(
        Tensor<double> x, Tensor<double> missing, Tensor<double> fit, Tensor<double> fitMissing)
    {
        const double zero = 0.0;
        var present = PreprocessingTensorOps.Not(missing);
        var fitPresent = PreprocessingTensorOps.Not(fitMissing);
        var x0 = Engine.TensorWhere(missing, new Tensor<double>(x.Shape.ToArray()), x);
        var f0 = Engine.TensorWhere(fitMissing, new Tensor<double>(fit.Shape.ToArray()), fit);

        // sum present(a)present(b)(a - b)^2 = (a0^2) . present(b) + present(a) . (b0^2) - 2 a0 . b0
        var sumSq = Engine.TensorAdd(
            Engine.TensorMatMul(Engine.TensorSquare(x0), Engine.TensorTranspose(fitPresent)),
            Engine.TensorMatMul(present, Engine.TensorTranspose(Engine.TensorSquare(f0))));
        sumSq = Engine.TensorSubtract(
            sumSq, Engine.TensorMultiplyScalar(Engine.TensorMatMul(x0, Engine.TensorTranspose(f0)), 2.0));
        sumSq = Engine.TensorMax(sumSq, zero);

        var count = Engine.TensorMatMul(present, Engine.TensorTranspose(fitPresent));
        var noOverlap = Engine.TensorEquals(count, zero);
        var safeCount = Engine.TensorWhere(noOverlap, PreprocessingTensorOps.Filled(count.Shape.ToArray(), 1.0), count);
        var scaled = Engine.TensorDivide(Engine.TensorMultiplyScalar(sumSq, (double)x.Shape[1]), safeCount);
        return Engine.TensorWhere(
            noOverlap, PreprocessingTensorOps.Filled(count.Shape.ToArray(), double.NaN), Engine.TensorSqrt(scaled));
    }

    /// <summary>
    /// <paramref name="t"/> as float64. Only called on freshly built tensors: <see cref="Tensor{T}.Cast{TOut}"/>
    /// reads the backing storage from its start, which is wrong for slice and broadcast views.
    /// </summary>
    private static Tensor<double> AsDouble(Tensor<T> t) =>
        t is Tensor<double> d ? d : t.Cast<double>();

    /// <summary>
    /// One imputed value (as a [1] tensor) from the distances to the donors and their values: the
    /// n_neighbors nearest donors (ties to the lower row), excluding donors at NaN distance; uniform mean, or
    /// inverse-distance weights where donors at distance 0 get weight 1 and the others 0 (scikit-learn's
    /// <c>_get_weights</c>). With no usable donor, the column mean.
    /// </summary>
    private Tensor<T> ImputeValue(Tensor<double> donorDistances, Tensor<T> donorValues, T columnMean)
    {
        var usable = PreprocessingTensorOps.Not(ScalerTensorOps.NanMask(donorDistances));
        if (PreprocessingTensorOps.CountNonZero(usable) == 0)
        {
            return PreprocessingTensorOps.Filled(new[] { 1 }, columnMean);
        }

        int k = Math.Min(_nNeighbors, donorDistances.Length);
        var order = PreprocessingTensorOps.StableOrder(ScalerTensorOps.FillNan(donorDistances, double.MaxValue), descending: false);
        var nearest = new Tensor<int>(order.AsSpan().Slice(0, k).ToArray(), new[] { k });
        var distances = Engine.TensorIndexSelect(donorDistances, nearest, 0);
        var values = AsDouble(Engine.TensorIndexSelect(donorValues, nearest, 0));
        var weights = Engine.TensorIndexSelect(usable, nearest, 0);

        if (_weights == KNNWeights.Distance)
        {
            var atZero = Engine.TensorMultiply(weights, Engine.TensorEquals(distances, 0.0));
            if (PreprocessingTensorOps.CountNonZero(atZero) > 0)
            {
                weights = atZero;
            }
            else
            {
                var safe = Engine.TensorWhere(weights, distances, PreprocessingTensorOps.Filled(new[] { k }, 1.0));
                weights = Engine.TensorMultiply(weights, Engine.TensorReciprocal(safe));
            }
        }

        // The weighted mean in float64 too: Half sums of a few large donor values overflow past 65504
        double numerator = Engine.TensorSum(Engine.TensorMultiply(weights, values));
        double denominator = Engine.TensorSum(weights);
        return PreprocessingTensorOps.Filled(new[] { 1 }, NumOps.FromDouble(numerator / denominator));
    }

    /// <summary>Mean of the training column over its non-missing rows (0 when there are none).</summary>
    private T CalculateColumnMean(Tensor<T> fitColumn, int[] donors)
    {
        if (donors.Length == 0)
        {
            return NumOps.Zero;
        }

        return ScalerTensorOps.Mean(
            Engine.TensorIndexSelect(fitColumn, new Tensor<int>(donors, new[] { donors.Length }), 0));
    }

    /// <summary>
    /// Inverse transformation is not supported for KNN imputation.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("KNNImputer does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}

/// <summary>
/// Weight function used in KNN prediction.
/// </summary>
public enum KNNWeights
{
    /// <summary>
    /// All neighbors are weighted equally.
    /// </summary>
    Uniform,

    /// <summary>
    /// Neighbors are weighted by the inverse of their distance.
    /// </summary>
    Distance
}
