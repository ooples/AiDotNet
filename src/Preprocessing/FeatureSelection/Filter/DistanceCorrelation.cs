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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Distance Correlation for detecting nonlinear relationships between features and target.
/// </summary>
/// <remarks>
/// <para>
/// Distance correlation measures both linear and nonlinear dependencies between variables.
/// Unlike Pearson correlation which only detects linear relationships, distance correlation
/// equals zero if and only if the variables are statistically independent.
/// </para>
/// <para><b>For Beginners:</b> Pearson correlation can miss relationships where one variable
/// depends on another in a curved or complex way. Distance correlation catches all types
/// of relationships. If it's zero, the variables are truly independent; if it's high,
/// there's some kind of relationship (linear or not).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DistanceCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minCorrelation;

    private Vector<T>? _distanceCorrelations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DistanceCorrelations => _distanceCorrelations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DistanceCorrelation(
        int nFeaturesToSelect = 10,
        double minCorrelation = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minCorrelation = minCorrelation;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DistanceCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Distance correlation dCor = sqrt(dCov^2 / sqrt(dVar^2(x) dVar^2(y))) (Szekely, Rizzo and Bakirov 2007),
        // 0 when the denominator is not above 1e-10. The statistics are computed and normalized in double and only
        // the correlations cast to T: in Half, x = y = [0, 1024, 0, 1024] has dCov^2 = dVar^2 = 262144, which
        // overflowed to inf / inf = NaN instead of 1.
        var dcov2 = FeatureScoringTensorOps.SquaredDistanceCovariances(
            Tensor<T>.FromMatrix(data).Cast<double>(), Tensor<T>.FromVector(target).Cast<double>(),
            out var xVariances, out double yVariance);
        var zeros = new Tensor<double>(new[] { p });
        var denominators = engine.TensorMultiplyScalar(engine.TensorSqrt(xVariances), Math.Sqrt(yVariance));
        var usable = engine.TensorGreaterThan(denominators, 1e-10);
        var safe = engine.TensorWhere(usable, denominators, PreprocessingTensorOps.Filled(new[] { p }, 1.0));
        var distanceCorrelations = engine.TensorWhere(usable,
            engine.TensorSqrt(engine.TensorMax(engine.TensorDivide(dcov2, safe), 0.0)), zeros).Cast<T>();
        _distanceCorrelations = distanceCorrelations.ToVector();

        // Select features above threshold or top by distance correlation
        var candidates = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            PreprocessingTensorOps.AtLeast(distanceCorrelations, NumOps.FromDouble(_minCorrelation))));

        if (candidates.Count >= _nFeaturesToSelect)
        {
            _selectedIndices = PreprocessingTensorOps.StableOrder(distanceCorrelations, descending: true)
                .Where(j => candidates.Contains(j))
                .Take(_nFeaturesToSelect)
                .OrderBy(x => x)
                .ToArray();
        }
        else
        {
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(distanceCorrelations, Math.Min(_nFeaturesToSelect, p));
        }

        IsFitted = true;
    }
    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DistanceCorrelation has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        long cells = (long)n * n;
        if (cells > int.MaxValue)
            throw new ArgumentException("The distance matrix is too large to index.", nameof(data));
        int nn = (int)cells;
        double invN = 1.0 / n;
        double invNN = 1.0 / ((double)n * n);

        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] rowMeans = ArrayPool<double>.Shared.Rent(n);
        double[] centeredY = ArrayPool<double>.Shared.Rent(nn);
        double[] xCol = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref yRef, i);
            }

            Array.Clear(rowMeans, 0, n);
            double totalSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double yi = yVals[i];
                double acc = 0.0;
                for (int j = i + 1; j < n; j++)
                {
                    double d = Math.Abs(yi - yVals[j]);
                    acc += d;
                    rowMeans[j] += d;
                }
                rowMeans[i] += acc;
                totalSum += rowMeans[i];
            }

            for (int i = 0; i < n; i++) rowMeans[i] *= invN;
            double grandMeanY = totalSum * invNN;

            double yVarSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double rmi = rowMeans[i];
                double yi = yVals[i];
                int rowOff = i * n;
                double bii = -2.0 * rmi + grandMeanY;
                centeredY[rowOff + i] = bii;
                yVarSum += bii * bii;
                for (int j = i + 1; j < n; j++)
                {
                    double bij = Math.Abs(yi - yVals[j]) - rmi - rowMeans[j] + grandMeanY;
                    centeredY[rowOff + j] = bij;
                    yVarSum += 2.0 * bij * bij;
                }
            }

            double yVariance = yVarSum * invNN;
            double sqrtYVar = Math.Sqrt(yVariance);
            double minCorr = isDouble ? _minCorrelation : (float)_minCorrelation;
            Array.Clear(scores, 0, p);
            int candCount = 0;

            if (sqrtYVar > 0.0)
            {
                var dataSpan = data.AsSpan();
                for (int f = 0; f < p; f++)
                {
                    if (isDouble)
                    {
                        ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++) xCol[i] = Unsafe.Add(ref dRef, i * p + f);
                    }
                    else
                    {
                        ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++) xCol[i] = Unsafe.Add(ref dRef, i * p + f);
                    }

                    Array.Clear(rowMeans, 0, n);
                    double sumX = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double xi = xCol[i];
                        double acc = 0.0;
                        for (int j = i + 1; j < n; j++)
                        {
                            double d = Math.Abs(xi - xCol[j]);
                            acc += d;
                            rowMeans[j] += d;
                        }
                        rowMeans[i] += acc;
                        sumX += rowMeans[i];
                    }

                    for (int i = 0; i < n; i++) rowMeans[i] *= invN;
                    double grandMeanX = sumX * invNN;

                    double xVarSum = 0.0;
                    double dcovSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double rmi = rowMeans[i];
                        double xi = xCol[i];
                        int rowOff = i * n;
                        double aii = -2.0 * rmi + grandMeanX;
                        xVarSum += aii * aii;
                        dcovSum += aii * centeredY[rowOff + i];
                        for (int j = i + 1; j < n; j++)
                        {
                            double aij = Math.Abs(xi - xCol[j]) - rmi - rowMeans[j] + grandMeanX;
                            xVarSum += 2.0 * aij * aij;
                            dcovSum += 2.0 * aij * centeredY[rowOff + j];
                        }
                    }

                    double xVariance = xVarSum * invNN;
                    double denom = Math.Sqrt(xVariance) * sqrtYVar;
                    double score = 0.0;
                    if (denom > 1e-10)
                    {
                        double dcov2 = dcovSum * invNN;
                        double ratio = dcov2 / denom;
                        score = ratio > 0.0 ? Math.Sqrt(ratio) : 0.0;
                    }
                    double scoreKey = isDouble ? score : (float)score;
                    scores[f] = scoreKey;
                    if (scoreKey >= minCorr) candCount++;
                }
            }
            else if (0.0 >= minCorr)
            {
                candCount = p;
            }

            var corrVec = new Vector<T>(p);
            var corrSpan = corrVec.AsWritableSpan();
            if (isDouble)
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref cRef, f) = scores[f];
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref cRef, f) = (float)scores[f];
            }

            _distanceCorrelations = corrVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            if (candCount >= _nFeaturesToSelect)
            {
                int[] order = ArrayPool<int>.Shared.Rent(candCount);
                try
                {
                    int idx = 0;
                    for (int f = 0; f < p; f++)
                        if (scores[f] >= minCorr) order[idx++] = f;
                    Array.Sort(order, 0, candCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = scores[b].CompareTo(scores[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    var selected = new int[numToSelect];
                    Array.Copy(order, 0, selected, 0, numToSelect);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                }
            }
            else
            {
                _selectedIndices = SelectTopKIndicesSorted(scores, p, numToSelect);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(centeredY);
            ArrayPool<double>.Shared.Return(xCol);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DistanceCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DistanceCorrelation has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
