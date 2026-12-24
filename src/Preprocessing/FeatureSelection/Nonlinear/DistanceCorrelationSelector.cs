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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Nonlinear;

/// <summary>
/// Distance Correlation based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on distance correlation with the target,
/// which detects all types of dependence including nonlinear.
/// </para>
/// <para><b>For Beginners:</b> Distance correlation measures dependence between
/// variables using pairwise distances. Unlike Pearson correlation which only
/// detects linear relationships, distance correlation equals zero if and only if
/// the variables are truly independent. It ranges from 0 to 1.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DistanceCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _dcorValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DCorValues => _dcorValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DistanceCorrelationSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DistanceCorrelationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        T pairCount = NumOps.FromDouble((double)n * n);

        // Double-centred distance matrix of the target and its distance variance
        var yCentered = FeatureSelectionTensorOps.DoubleCenteredDistances(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }));
        T yVar = NumOps.Divide(engine.TensorSum(engine.TensorSquare(yCentered)), pairCount);

        // Per feature: sum A .* B (distance covariance) and sum A .* A (distance variance)
        var sums = FeatureSelectionTensorOps.KernelWeightedSums(
            Tensor<T>.FromMatrix(data),
            column => FeatureSelectionTensorOps.DoubleCenteredDistances(column),
            new[] { yCentered },
            new[] { PreprocessingTensorOps.Filled(new[] { n, n }, NumOps.One) });
        var dcovSquared = engine.TensorDivideScalar(engine.Reshape(engine.TensorSlice(sums, new[] { 0, 0 }, new[] { p, 1 }), new[] { p }), pairCount);
        var xVar = engine.TensorDivideScalar(engine.Reshape(engine.TensorSlice(sums, new[] { 0, 1 }, new[] { p, 1 }), new[] { p }), pairCount);

        // dCor = dCov / sqrt(sqrt(dVar(X) dVar(Y))); 0 when either distance variance is below 1e-10
        var scores = new Tensor<T>(new[] { p });
        if (!NumOps.LessThan(yVar, NumOps.FromDouble(1e-10)))
        {
            var defined = PreprocessingTensorOps.OneMinus(engine.TensorLessThan(xVar, NumOps.FromDouble(1e-10)));
            var safeXVar = engine.TensorWhere(defined, xVar, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
            var dcor = engine.TensorDivide(
                engine.TensorSqrt(dcovSquared), engine.TensorSqrt(engine.TensorSqrt(engine.TensorMultiplyScalar(safeXVar, yVar))));
            scores = engine.TensorWhere(defined, dcor, scores);
        }

        _dcorValues = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int nSq = n * n;
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] rowMeans = ArrayPool<double>.Shared.Rent(n);
        double[] bMat = ArrayPool<double>.Shared.Rent(nSq);
        double[] aMat = ArrayPool<double>.Shared.Rent(nSq);

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref tRef, i);
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref tRef, i);
            }

            double invN = 1.0 / n;
            double invNSq = 1.0 / ((double)n * n);
            double yVar = BuildDoubleCenteredDistances(yVals, n, invN, invNSq, rowMeans, bMat);

            if (yVar < 1e-10)
            {
                scoresArr.Clear();
                _dcorValues = scoresVec;
                _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
                return true;
            }

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                    double xVar = BuildDoubleCenteredDistances(colBuf, n, invN, invNSq, rowMeans, aMat);
                    if (xVar < 1e-10)
                    {
                        Unsafe.Add(ref sRef, j) = 0.0;
                        continue;
                    }

                    double dot = 0.0;
                    for (int idx = 0; idx < nSq; idx++)
                    {
                        dot += aMat[idx] * bMat[idx];
                    }

                    double dcovSq = dot * invNSq;
                    Unsafe.Add(ref sRef, j) = dcovSq > 0.0
                        ? Math.Sqrt(dcovSq) / Math.Sqrt(Math.Sqrt(xVar * yVar))
                        : 0.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                    double xVar = BuildDoubleCenteredDistances(colBuf, n, invN, invNSq, rowMeans, aMat);
                    if (xVar < 1e-10)
                    {
                        Unsafe.Add(ref sRef, j) = 0f;
                        continue;
                    }

                    double dot = 0.0;
                    for (int idx = 0; idx < nSq; idx++)
                    {
                        dot += aMat[idx] * bMat[idx];
                    }

                    double dcovSq = dot * invNSq;
                    Unsafe.Add(ref sRef, j) = dcovSq > 0.0
                        ? (float)(Math.Sqrt(dcovSq) / Math.Sqrt(Math.Sqrt(xVar * yVar)))
                        : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(bMat);
            ArrayPool<double>.Shared.Return(aMat);
        }

        _dcorValues = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static double BuildDoubleCenteredDistances(
        double[] vals,
        int n,
        double invN,
        double invNSq,
        double[] rowMeans,
        double[] mat)
    {
        Array.Clear(rowMeans, 0, n);
        for (int i = 0; i < n; i++)
        {
            double vi = vals[i];
            mat[i * n + i] = 0.0;
            for (int k = i + 1; k < n; k++)
            {
                double d = Math.Abs(vi - vals[k]);
                mat[i * n + k] = d;
                mat[k * n + i] = d;
                rowMeans[i] += d;
                rowMeans[k] += d;
            }
        }

        double grandSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            grandSum += rowMeans[i];
            rowMeans[i] *= invN;
        }

        double grandMean = grandSum * invNSq;
        double sumSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            int rowBase = i * n;
            double rmi = rowMeans[i];
            for (int k = 0; k < n; k++)
            {
                double c = mat[rowBase + k] - rmi - rowMeans[k] + grandMean;
                mat[rowBase + k] = c;
                sumSq += c * c;
            }
        }

        return sumSq * invNSq;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
        }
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
            throw new InvalidOperationException("DistanceCorrelationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            if (rows > 0)
            {
                for (int k = 0; k < dstCols; k++)
                {
                    if ((uint)_selectedIndices[k] >= (uint)srcCols)
                        throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[k]} is out of range [0, {srcCols}).");
                }
            }
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DistanceCorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DistanceCorrelationSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
