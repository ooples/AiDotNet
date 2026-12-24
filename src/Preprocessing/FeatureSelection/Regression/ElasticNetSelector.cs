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

namespace AiDotNet.Preprocessing.FeatureSelection.Regression;

/// <summary>
/// Elastic Net Regularization based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses Elastic Net regularization (combination of L1 and L2 penalties) to select
/// features by identifying those with non-zero coefficients after regularized regression.
/// </para>
/// <para><b>For Beginners:</b> Elastic Net combines Lasso (which sets unimportant
/// features to zero) and Ridge (which handles correlated features well). Features
/// that survive this double penalty are likely important.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ElasticNetSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly double _l1Ratio;
    private readonly int _maxIterations;
    private readonly double _tolerance;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public double L1Ratio => _l1Ratio;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ElasticNetSelector(
        int nFeaturesToSelect = 10,
        double alpha = 1.0,
        double l1Ratio = 0.5,
        int maxIterations = 1000,
        double tolerance = 1e-4,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _l1Ratio = l1Ratio;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ElasticNetSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        if (n == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        var engine = Engine;

        // Standardize (population std; a constant column is only centred) and centre the target
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = FeatureSelectionTensorOps.CenteredColumnStd(centered);
        var safeStd = engine.TensorWhere(engine.TensorLessThan(std, NumOps.FromDouble(1e-10)), PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), std);
        var X = engine.TensorDivide(centered, engine.Reshape(safeStd, new[] { 1, p }));
        var yColumn = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
        var y = engine.TensorSubtract(yColumn, engine.ReduceMean(yColumn, new[] { 0 }, true));

        // Coordinate descent for Elastic Net, (1/2n)||y - Xb||^2 + alpha * l1Ratio * ||b||_1
        // + alpha * (1 - l1Ratio) / 2 * ||b||^2, with rho_j = (X'y)_j / n - sum_{k != j} (X'X)_jk b_k / n
        var nT = FeatureSelectionTensorOps.Count<T>(n);
        var gram = engine.TensorDivideScalar(engine.TensorMatMul(engine.TensorTranspose(X), X), nT); // [p, p]
        var correlation = engine.TensorDivideScalar(engine.TensorMatMul(engine.TensorTranspose(X), y), nT); // [p, 1]
        var eye = engine.TensorEye<T>(p);
        T l1Penalty = NumOps.FromDouble(_alpha * _l1Ratio);
        T negativeL1Penalty = NumOps.Negate(l1Penalty);
        T shrinkage = NumOps.FromDouble(1 + _alpha * (1 - _l1Ratio));
        T tolerance = NumOps.FromDouble(_tolerance);

        var coefficients = new Tensor<T>(new[] { p, 1 });
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            var maxChange = new Tensor<T>(new[] { 1, 1 });
            for (int j = 0; j < p; j++)
            {
                var oldCoef = engine.TensorSlice(coefficients, new[] { j, 0 }, new[] { 1, 1 });
                var fit = engine.TensorMatMul(engine.TensorSlice(gram, new[] { j, 0 }, new[] { 1, p }), coefficients);
                var own = engine.TensorMultiply(engine.TensorSlice(gram, new[] { j, j }, new[] { 1, 1 }), oldCoef);
                var rhoJ = engine.TensorAdd(engine.TensorSubtract(engine.TensorSlice(correlation, new[] { j, 0 }, new[] { 1, 1 }), fit), own);

                // Soft thresholding: S(rho, l1) / (1 + l2), with S(z, l) = z - clamp(z, -l, l)
                var newCoef = engine.TensorDivideScalar(
                    engine.TensorSubtract(rhoJ, engine.TensorClamp(rhoJ, negativeL1Penalty, l1Penalty)), shrinkage);
                var change = engine.TensorSubtract(newCoef, oldCoef);
                coefficients = engine.TensorAdd(coefficients,
                    engine.TensorMultiply(engine.TensorSlice(eye, new[] { 0, j }, new[] { p, 1 }), engine.TensorBroadcastTo(change, new[] { p, 1 })));
                maxChange = engine.TensorMax(maxChange, engine.TensorAbs(change));
            }

            if (engine.TensorCountNonzero(engine.TensorLessThan(maxChange, tolerance)) > 0)
                break;
        }

        var flat = engine.Reshape(coefficients, new[] { p });
        _coefficients = flat.ToVector();

        // Select features with largest coefficients
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(flat), numToSelect);

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] xStd = ArrayPool<double>.Shared.Rent(n * p);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] xMeans = ArrayPool<double>.Shared.Rent(p);
        double[] xInvStds = ArrayPool<double>.Shared.Rent(p);
        double[] gram = ArrayPool<double>.Shared.Rent(p * p);
        double[] corr = ArrayPool<double>.Shared.Rent(p);
        double[] coef = ArrayPool<double>.Shared.Rent(p);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(xMeans, 0, p);
            Array.Clear(xInvStds, 0, p);
            Array.Clear(gram, 0, p * p);
            Array.Clear(corr, 0, p);
            Array.Clear(coef, 0, p);

            double invN = 1.0 / n;
            double yMean = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    yCentered[i] = Unsafe.Add(ref yRef, i) - yMean;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    yCentered[i] = Unsafe.Add(ref yRef, i) - yMean;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
                    }
                }
            }

            for (int j = 0; j < p; j++)
            {
                double s = Math.Sqrt(xInvStds[j] * invN);
                xInvStds[j] = s < 1e-10 ? 1.0 : (1.0 / s);
            }

            for (int i = 0; i < n; i++)
            {
                int rowBase = i * p;
                double yi = yCentered[i];
                for (int j = 0; j < p; j++)
                {
                    double xij = xStd[rowBase + j] * xInvStds[j];
                    xStd[rowBase + j] = xij;
                    corr[j] += xij * yi;
                }

                for (int j = 0; j < p; j++)
                {
                    double xij = xStd[rowBase + j];
                    int gRow = j * p;
                    for (int k = j; k < p; k++)
                        gram[gRow + k] += xij * xStd[rowBase + k];
                }
            }

            for (int j = 0; j < p; j++)
            {
                corr[j] *= invN;
                int gRow = j * p;
                for (int k = j; k < p; k++)
                {
                    double g = gram[gRow + k] * invN;
                    gram[gRow + k] = g;
                    gram[k * p + j] = g;
                }
            }

            double l1Penalty = _alpha * _l1Ratio;
            double invShrinkage = 1.0 / (1.0 + _alpha * (1.0 - _l1Ratio));
            double tol = _tolerance;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                double maxChange = 0.0;
                for (int j = 0; j < p; j++)
                {
                    double oldC = coef[j];
                    int gRow = j * p;
                    double fit = 0.0;
                    for (int k = 0; k < p; k++)
                        fit += gram[gRow + k] * coef[k];

                    double rhoJ = corr[j] - fit + gram[gRow + j] * oldC;
                    double shrunk;
                    if (rhoJ > l1Penalty)
                        shrunk = (rhoJ - l1Penalty) * invShrinkage;
                    else if (rhoJ < -l1Penalty)
                        shrunk = (rhoJ + l1Penalty) * invShrinkage;
                    else
                        shrunk = 0.0;

                    double delta = Math.Abs(shrunk - oldC);
                    if (delta > maxChange)
                        maxChange = delta;
                    coef[j] = shrunk;
                }

                if (maxChange < tol)
                    break;
            }

            var coefVec = new Vector<T>(p);
            var coefSpan = coefVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = coef[j];
                    absScores[j] = Math.Abs(c);
                    Unsafe.Add(ref dstRef, j) = c;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = coef[j];
                    absScores[j] = Math.Abs(c);
                    Unsafe.Add(ref dstRef, j) = (float)c;
                }
            }

            _coefficients = coefVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKIndicesSorted(absScores, p, numToSelect);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xMeans);
            ArrayPool<double>.Shared.Return(xInvStds);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(coef);
            ArrayPool<double>.Shared.Return(absScores);
        }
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
            throw new InvalidOperationException("ElasticNetSelector has not been fitted.");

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
        throw new NotSupportedException("ElasticNetSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ElasticNetSelector has not been fitted.");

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
