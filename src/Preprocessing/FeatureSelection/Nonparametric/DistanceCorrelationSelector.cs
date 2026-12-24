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

namespace AiDotNet.Preprocessing.FeatureSelection.Nonparametric;

/// <summary>
/// Distance Correlation based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on distance correlation with the target, which can
/// detect both linear and nonlinear dependencies between variables.
/// </para>
/// <para><b>For Beginners:</b> Unlike Pearson correlation that only finds linear
/// relationships, distance correlation can find any type of relationship. If two
/// variables are truly independent, distance correlation will be zero, but it can
/// also detect complex nonlinear patterns.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DistanceCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _dcorScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DcorScores => _dcorScores;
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

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        var engine = Engine;
        T pairCount = NumOps.FromDouble((double)n * n);

        // Double-centred distance matrix of the target and its distance variance
        var centeredY = FeatureSelectionTensorOps.DoubleCenteredDistances(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }));
        T dcovYY = NumOps.Divide(engine.TensorSum(engine.TensorSquare(centeredY)), pairCount);

        // Per feature: sum A .* B (distance covariance) and sum A .* A (distance variance)
        var sums = FeatureSelectionTensorOps.KernelWeightedSums(
            Tensor<T>.FromMatrix(data),
            column => FeatureSelectionTensorOps.DoubleCenteredDistances(column),
            new[] { centeredY },
            new[] { PreprocessingTensorOps.Filled(new[] { n, n }, NumOps.One) });
        var dcovXY = engine.TensorDivideScalar(engine.Reshape(engine.TensorSlice(sums, new[] { 0, 0 }, new[] { p, 1 }), new[] { p }), pairCount);
        var dcovXX = engine.TensorDivideScalar(engine.Reshape(engine.TensorSlice(sums, new[] { 0, 1 }, new[] { p, 1 }), new[] { p }), pairCount);

        // dCor = sqrt(max(0, dCov^2(X, Y))) / sqrt(sqrt(dVar^2(X)) sqrt(dVar^2(Y))); 0 when that is not above 1e-10
        var denominator = engine.TensorMultiplyScalar(engine.TensorSqrt(dcovXX), NumOps.Sqrt(dcovYY));
        var defined = engine.TensorGreaterThan(denominator, NumOps.FromDouble(1e-10));
        var safeDenominator = engine.TensorWhere(defined, denominator, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        var dcor = engine.TensorDivide(engine.TensorSqrt(engine.TensorMax(dcovXY, NumOps.Zero)), engine.TensorSqrt(safeDenominator));
        var scores = engine.TensorWhere(defined, dcor, new Tensor<T>(new[] { p }));
        _dcorScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        int nn = n * n;

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] rowMeans = ArrayPool<double>.Shared.Rent(n);
        double[] distY = ArrayPool<double>.Shared.Rent(nn);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double invNN = invN * invN;

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
            }

            double dcovYY = BuildDoubleCenteredDistances(colBuf, n, invN, invNN, rowMeans, distY);
            double sqrtDcovYY = Math.Sqrt(dcovYY);

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    double sc = ComputeDcor(colBuf, distY, rowMeans, n, invN, invNN, sqrtDcovYY);
                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = sc;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    double sc = ComputeDcor(colBuf, distY, rowMeans, n, invN, invNN, sqrtDcovYY);
                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = (float)sc;
                }
            }

            _dcorScores = scoreVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKIndicesSorted(scores, p, numToSelect);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(distY);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static double BuildDoubleCenteredDistances(double[] v, int n, double invN, double invNN, double[] rowMeans, double[] centered)
    {
        double grandSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double vi = v[i];
            double rSum = 0.0;
            int rowBase = i * n;
            for (int k = 0; k < n; k++)
            {
                double d = Math.Abs(vi - v[k]);
                centered[rowBase + k] = d;
                rSum += d;
            }
            rowMeans[i] = rSum * invN;
            grandSum += rSum;
        }

        double grandMean = grandSum * invNN;
        double sumSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            double rmi = rowMeans[i];
            int rowBase = i * n;
            for (int k = 0; k < n; k++)
            {
                double a = centered[rowBase + k] - rmi - rowMeans[k] + grandMean;
                centered[rowBase + k] = a;
                sumSq += a * a;
            }
        }
        return sumSq * invNN;
    }

    private static double ComputeDcor(double[] v, double[] distY, double[] rowMeans, int n, double invN, double invNN, double sqrtDcovYY)
    {
        if (sqrtDcovYY <= 0.0)
            return 0.0;

        double grandSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double vi = v[i];
            double rSum = 0.0;
            for (int k = 0; k < n; k++)
                rSum += Math.Abs(vi - v[k]);
            rowMeans[i] = rSum * invN;
            grandSum += rSum;
        }
        double grandMean = grandSum * invNN;

        double sumXY = 0.0;
        double sumXX = 0.0;
        for (int i = 0; i < n; i++)
        {
            double vi = v[i];
            double rmi = rowMeans[i];
            int rowBase = i * n;
            for (int k = 0; k < n; k++)
            {
                double a = Math.Abs(vi - v[k]) - rmi - rowMeans[k] + grandMean;
                sumXX += a * a;
                sumXY += a * distY[rowBase + k];
            }
        }

        double dcovXX = sumXX * invNN;
        double dcovXY = sumXY * invNN;
        double denom = Math.Sqrt(dcovXX) * sqrtDcovYY;
        if (denom <= 1e-10)
            return 0.0;

        double num = dcovXY > 0.0 ? Math.Sqrt(dcovXY) : 0.0;
        return num / Math.Sqrt(denom);
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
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

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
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
