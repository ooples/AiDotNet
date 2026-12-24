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

namespace AiDotNet.Preprocessing.FeatureSelection.Unsupervised;

/// <summary>
/// Variance Inflation Factor (VIF) Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Removes features with high multicollinearity by computing the Variance
/// Inflation Factor for each feature and removing those above a threshold.
/// </para>
/// <para><b>For Beginners:</b> VIF measures how much a feature can be predicted
/// by other features. A high VIF means that feature is highly correlated with
/// others (redundant). We remove features with high VIF to keep only the
/// independent, non-redundant ones.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class VarianceInflationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _vifThreshold;

    private Vector<T>? _vifScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double VIFThreshold => _vifThreshold;
    public Vector<T>? VIFScores => _vifScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public VarianceInflationSelector(
        double vifThreshold = 5.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (vifThreshold <= 1)
            throw new ArgumentException("VIF threshold must be greater than 1.", nameof(vifThreshold));

        _vifThreshold = vifThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 1 && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        var engine = Engine;

        // Standardize features (sample std + 1e-10)
        var x = Tensor<T>.FromMatrix(data);
        var centered = FilterStatisticTensorOps.CenterColumns(x);
        var stds = engine.TensorAddScalar(
            engine.TensorSqrt(engine.TensorDivideScalar(
                SelectorTensorOps.ColumnSumOfSquares(centered), NumOps.FromDouble(n - 1))),
            NumOps.FromDouble(1e-10));
        var z = engine.TensorDivide(centered, engine.Reshape(stds, new[] { 1, p }));

        var vifScores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        var selected = new List<int>(Enumerable.Range(0, p));
        const double ridge = 1e-6;
        T threshold = NumOps.FromDouble(_vifThreshold);

        // Iteratively remove features with highest VIF above threshold
        bool changed = true;
        while (changed && selected.Count > 1)
        {
            changed = false;

            // VIF of every remaining feature, regressed (ridge 1e-6, no intercept) on the others
            var columns = new Tensor<int>(selected.ToArray(), new[] { selected.Count });
            var vif = ComputeVIF(engine.TensorIndexSelect(z, columns, 1), ridge);
            vifScores = engine.TensorIndexCopy(vifScores, 0, columns, vif);

            // Remove feature with highest VIF if above threshold
            int maxPosition = PreprocessingTensorOps.FirstArgMax(vif);
            if (PreprocessingTensorOps.IsAbove(engine.TensorMaxValue(vif), threshold))
            {
                selected.RemoveAt(maxPosition);
                changed = true;
            }
        }

        _vifScores = vifScores.ToVector();
        _selectedIndices = selected.OrderBy(index => index).ToArray();
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        double invNm1 = 1.0 / (n - 1);
        const double ridge = 1e-6;

        var zCols = ArrayPool<double>.Shared.Rent(p * n);
        var gramFull = ArrayPool<double>.Shared.Rent(p * p);
        var ssTot = ArrayPool<double>.Shared.Rent(p);
        var vifScores = ArrayPool<double>.Shared.Rent(p);
        var selected = ArrayPool<int>.Shared.Rent(p);
        var chol = ArrayPool<double>.Shared.Rent(p * p);
        var inv = ArrayPool<double>.Shared.Rent(p * p);
        var rhs = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(vifScores, 0, p);
            var dataSpan = data.AsSpan();

            // Standardize columns (sample std + 1e-10) into column-major zCols [p, n]
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double mean = 0.0;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        zCols[colOff + i] = v;
                        mean += v;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        zCols[colOff + i] = v;
                        mean += v;
                    }
                }
                mean *= invN;
                double sumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = zCols[colOff + i] - mean;
                    zCols[colOff + i] = c;
                    sumSq += c * c;
                }
                double std = Math.Sqrt(sumSq * invNm1) + 1e-10;
                double invStd = 1.0 / std;
                double zSumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double zv = zCols[colOff + i] * invStd;
                    zCols[colOff + i] = zv;
                    zSumSq += zv * zv;
                }
                ssTot[j] = zSumSq;
            }

            // Compute full symmetric Gram matrix G = Z'Z once
            for (int i = 0; i < p; i++)
            {
                int offI = i * n;
                for (int j = 0; j <= i; j++)
                {
                    int offJ = j * n;
                    double dot = 0.0;
                    for (int r = 0; r < n; r++)
                        dot += zCols[offI + r] * zCols[offJ + r];
                    gramFull[i * p + j] = dot;
                    gramFull[j * p + i] = dot;
                }
            }

            int selCount = p;
            for (int j = 0; j < p; j++) selected[j] = j;

            bool changed = true;
            while (changed && selCount > 1)
            {
                changed = false;

                // Extract k x k principal submatrix (G_sub + ridge * I) and Cholesky-invert
                for (int r = 0; r < selCount; r++)
                {
                    int gr = selected[r] * p;
                    int cr = r * selCount;
                    for (int c = 0; c <= r; c++)
                    {
                        double v = gramFull[gr + selected[c]];
                        if (r == c) v += ridge;
                        chol[cr + c] = v;
                    }
                }

                // Cholesky L (lower triangular)
                for (int r = 0; r < selCount; r++)
                {
                    int cr = r * selCount;
                    for (int c = 0; c < r; c++)
                    {
                        int cc = c * selCount;
                        double sum = chol[cr + c];
                        for (int m = 0; m < c; m++)
                            sum -= chol[cr + m] * chol[cc + m];
                        chol[cr + c] = sum / chol[cc + c];
                    }
                    double diag = chol[cr + r];
                    for (int m = 0; m < r; m++)
                    {
                        double lrm = chol[cr + m];
                        diag -= lrm * lrm;
                    }
                    chol[cr + r] = Math.Sqrt(diag > 1e-18 ? diag : 1e-18);
                }

                // Compute inverse columns via forward/back solve
                for (int col = 0; col < selCount; col++)
                {
                    Array.Clear(rhs, 0, selCount);
                    rhs[col] = 1.0;
                    for (int r = col; r < selCount; r++)
                    {
                        int cr = r * selCount;
                        double sum = rhs[r];
                        for (int m = col; m < r; m++)
                            sum -= chol[cr + m] * rhs[m];
                        rhs[r] = sum / chol[cr + r];
                    }
                    for (int r = selCount - 1; r >= 0; r--)
                    {
                        double sum = rhs[r];
                        for (int m = r + 1; m < selCount; m++)
                            sum -= chol[m * selCount + r] * inv[m * selCount + col];
                        inv[r * selCount + col] = sum / chol[r * selCount + r];
                    }
                }

                int maxPos = 0;
                double maxVif = double.NegativeInfinity;
                for (int col = 0; col < selCount; col++)
                {
                    double hjj = inv[col * selCount + col];
                    double colNormSq = 0.0;
                    for (int r = 0; r < selCount; r++)
                    {
                        double v = inv[r * selCount + col];
                        colNormSq += v * v;
                    }
                    double offDiagSq = colNormSq - hjj * hjj;
                    double betaNormSq = offDiagSq / (hjj * hjj);
                    double ssRes = (1.0 / hjj) - ridge - ridge * betaNormSq;
                    int origCol = selected[col];
                    double tot = ssTot[origCol];
                    double vif;
                    if (isDouble)
                    {
                        double rSq = tot > 1e-10 ? 1.0 - ssRes / tot : 0.0;
                        if (rSq < 0.0) rSq = 0.0;
                        else if (rSq > 0.9999) rSq = 0.9999;
                        vif = 1.0 / (1.0 - rSq);
                    }
                    else
                    {
                        float rSqF = (float)tot > 1e-10f ? 1.0f - (float)ssRes / (float)tot : 0.0f;
                        if (rSqF < 0.0f) rSqF = 0.0f;
                        else if (rSqF > 0.9999f) rSqF = 0.9999f;
                        vif = 1.0f / (1.0f - rSqF);
                    }
                    vifScores[origCol] = vif;
                    if (vif > maxVif)
                    {
                        maxVif = vif;
                        maxPos = col;
                    }
                }

                if (isDouble ? maxVif > _vifThreshold : (float)maxVif > (float)_vifThreshold)
                {
                    for (int idx = maxPos; idx < selCount - 1; idx++)
                        selected[idx] = selected[idx + 1];
                    selCount--;
                    changed = true;
                }
            }

            var vifVec = new Vector<T>(p);
            var vvSpan = vifVec.AsWritableSpan();
            if (isDouble)
            {
                ref double vvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref vvD, j) = vifScores[j];
            }
            else
            {
                ref float vvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref vvF, j) = (float)vifScores[j];
            }
            _vifScores = vifVec;

            var finalSel = new int[selCount];
            Array.Copy(selected, 0, finalSel, 0, selCount);
            Array.Sort(finalSel);
            _selectedIndices = finalSel;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(zCols);
            ArrayPool<double>.Shared.Return(gramFull);
            ArrayPool<double>.Shared.Return(ssTot);
            ArrayPool<double>.Shared.Return(vifScores);
            ArrayPool<int>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(chol);
            ArrayPool<double>.Shared.Return(inv);
            ArrayPool<double>.Shared.Return(rhs);
        }
    }

    /// <summary>
    /// Variance inflation factor of each column of <paramref name="z"/> ([n, k], k &gt;= 2): 1 / (1 - R^2) for the
    /// ridge regression (penalty <paramref name="ridge"/> on the predictors, no intercept) of the column on the
    /// other k - 1, with R^2 clamped to [0, 0.9999].
    /// </summary>
    /// <remarks>
    /// With H = (Z'Z + ridge I)^-1, block inversion gives the ridge coefficients of column j as
    /// beta = -H[-j, j] / H[j, j] and its residual sum of squares as
    /// 1 / H[j, j] - ridge - ridge * |beta|^2, so one k x k inverse yields every column's fit.
    /// </remarks>
    private Tensor<T> ComputeVIF(Tensor<T> scores, double ridge)
    {
        var engine = Engine;
        // In double: single precision loses the ridge against the row count, and then dependent columns have no inverse.
        var z = scores.Cast<double>();
        int k = z.Shape[1];
        var gram = engine.TensorAdd(
            engine.TensorMatMul(engine.TensorTranspose(z), z), engine.TensorMultiplyScalar(engine.TensorEye<double>(k), ridge));
        var inverse = PreprocessingTensorOps.Inverse(gram);
        var diagonal = engine.TensorDiagonal(inverse);
        var diagonalSquared = engine.TensorMultiply(diagonal, diagonal);
        var offDiagonalSquared = engine.TensorSubtract(
            engine.ReduceSum(engine.TensorMultiply(inverse, inverse), new[] { 0 }, false), diagonalSquared);
        var betaNormSquared = engine.TensorDivide(offDiagonalSquared, diagonalSquared);
        var ssRes = engine.TensorSubtract(
            engine.TensorSubtractScalar(engine.TensorDivide(PreprocessingTensorOps.Filled(new[] { k }, 1.0), diagonal), ridge),
            engine.TensorMultiplyScalar(betaNormSquared, ridge));
        var ssTot = SelectorTensorOps.ColumnSumOfSquares(FilterStatisticTensorOps.CenterColumns(z));

        var rSquared = SelectorTensorOps.ZeroUnless(
            engine.TensorGreaterThan(ssTot, 1e-10),
            engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { k }, 1.0), engine.TensorDivide(ssRes, ssTot)));
        rSquared = engine.TensorClamp(rSquared, 0.0, 0.9999);
        return engine.TensorDivide(PreprocessingTensorOps.Filled(new[] { k }, 1.0),
            PreprocessingTensorOps.OneMinus(rSquared)).Cast<T>();
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VarianceInflationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("VarianceInflationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VarianceInflationSelector has not been fitted.");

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
