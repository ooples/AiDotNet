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

namespace AiDotNet.Preprocessing.FeatureSelection.Sparse;

/// <summary>
/// Fused Lasso (Total Variation) for feature selection with smoothness constraints.
/// </summary>
/// <remarks>
/// <para>
/// Fused Lasso adds a penalty on the differences between consecutive coefficients,
/// encouraging nearby features to have similar coefficients. This is useful when
/// features have a natural ordering (e.g., spectral data, time series).
/// </para>
/// <para><b>For Beginners:</b> When features are ordered (like wavelengths or time points),
/// you often expect nearby features to behave similarly. Fused Lasso encourages smooth
/// coefficient patterns while still allowing for sparse solutions where coefficients
/// jump abruptly only at important boundaries.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FusedLasso<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly double _fusedPenalty;
    private readonly int _maxIterations;
    private readonly double _tolerance;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public double FusedPenalty => _fusedPenalty;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FusedLasso(
        int nFeaturesToSelect = 10,
        double alpha = 1.0,
        double fusedPenalty = 1.0,
        int maxIterations = 1000,
        double tolerance = 1e-4,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _fusedPenalty = fusedPenalty;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FusedLasso requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        // Standardize features (population std, 1 for a constant column) and centre the target
        var x = SelectorTensorOps.StandardizeColumns(Tensor<T>.FromMatrix(data));
        var y = SelectorTensorOps.CenteredColumn(target);

        // Fused lasso (Tibshirani et al., 2005): minimise 1/2 ||y - X b||^2 + alpha ||b||_1
        // + fusedPenalty sum_j |b_j+1 - b_j| by scaled ADMM (Boyd et al., 2011, section 6.4.1) on z = D b,
        // where D stacks the identity and the first-difference operator.
        var difference = DifferenceOperator(p);
        var dt = Engine.TensorTranspose(difference);
        T rho = NumOps.One; // ADMM penalty parameter
        var xt = Engine.TensorTranspose(x);
        var system = Engine.TensorAdd(Engine.TensorMatMul(xt, x),
            Engine.TensorMultiplyScalar(Engine.TensorMatMul(dt, difference), rho));
        var inverse = PreprocessingTensorOps.Inverse(system);
        var xty = Engine.TensorMatMul(xt, y);

        int rows = difference.Shape[0];
        var thresholds = PreprocessingTensorOps.Filled(new[] { p, 1 }, NumOps.Divide(NumOps.FromDouble(_alpha), rho));
        if (rows > p)
        {
            thresholds = Engine.TensorConcatenate(new[]
            {
                thresholds,
                PreprocessingTensorOps.Filled(new[] { rows - p, 1 }, NumOps.Divide(NumOps.FromDouble(_fusedPenalty), rho))
            }, 0);
        }
        var z = new Tensor<T>(new[] { rows, 1 });
        var u = new Tensor<T>(new[] { rows, 1 });
        var coefficients = new Tensor<T>(new[] { p, 1 });
        T tolerance = NumOps.FromDouble(_tolerance);

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            var oldCoef = coefficients;

            // b = (X'X + rho D'D)^-1 (X'y + rho D'(z - u))
            coefficients = Engine.TensorMatMul(inverse, Engine.TensorAdd(xty,
                Engine.TensorMultiplyScalar(Engine.TensorMatMul(dt, Engine.TensorSubtract(z, u)), rho)));

            // z = soft-threshold(D b + u): alpha / rho on the coefficients, fusedPenalty / rho on the differences
            var db = Engine.TensorMatMul(difference, coefficients);
            var shifted = Engine.TensorAdd(db, u);
            z = Engine.TensorMultiply(Engine.TensorSign(shifted),
                Engine.TensorMax(Engine.TensorSubtract(Engine.TensorAbs(shifted), thresholds), NumOps.Zero));

            // Update scaled dual variables
            u = Engine.TensorAdd(u, Engine.TensorSubtract(db, z));

            // Check convergence
            if (PreprocessingTensorOps.IsBelow(
                    Engine.TensorMaxValue(Engine.TensorAbs(Engine.TensorSubtract(coefficients, oldCoef))), tolerance))
                break;
        }

        var flat = Engine.Reshape(coefficients, new[] { p });
        _coefficients = flat.ToVector();

        // Select features by absolute coefficient magnitude
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(Engine.TensorAbs(flat), Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int rows = p >= 2 ? 2 * p - 1 : p;
        var xStd = ArrayPool<double>.Shared.Rent(n * p);
        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var chol = ArrayPool<double>.Shared.Rent(p * p);
        var xty = ArrayPool<double>.Shared.Rent(p);
        var z = ArrayPool<double>.Shared.Rent(rows);
        var u = ArrayPool<double>.Shared.Rent(rows);
        var b = ArrayPool<double>.Shared.Rent(p);
        var oldB = ArrayPool<double>.Shared.Rent(p);
        var rhs = ArrayPool<double>.Shared.Rent(p);
        var db = ArrayPool<double>.Shared.Rent(rows);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            bool isDouble = typeof(T) == typeof(double);
            double minStd = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;

            if (isDouble)
            {
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++)
                    yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                    yCentered[i] = Unsafe.Add(ref ySpan, i) - yMean;

                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int i = 0; i < n; i++)
                        mean += Unsafe.Add(ref dSpan, i * p + j);
                    mean *= invN;

                    double varSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref dSpan, i * p + j) - mean;
                        xStd[j * n + i] = d;
                        varSum += d * d;
                    }
                    double std = Math.Sqrt(varSum * invN);
                    if (std >= minStd)
                    {
                        double invStd = 1.0 / std;
                        int colOff = j * n;
                        for (int i = 0; i < n; i++)
                            xStd[colOff + i] *= invStd;
                    }
                }
            }
            else
            {
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++)
                    yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                    yCentered[i] = Unsafe.Add(ref ySpan, i) - yMean;

                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int i = 0; i < n; i++)
                        mean += Unsafe.Add(ref dSpan, i * p + j);
                    mean *= invN;

                    double varSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref dSpan, i * p + j) - mean;
                        xStd[j * n + i] = d;
                        varSum += d * d;
                    }
                    double std = Math.Sqrt(varSum * invN);
                    if (std >= minStd)
                    {
                        double invStd = 1.0 / std;
                        int colOff = j * n;
                        for (int i = 0; i < n; i++)
                            xStd[colOff + i] *= invStd;
                    }
                }
            }

            // Build symmetric system = X'X + rho * D'D (rho = 1) and xty = X'y
            for (int j = 0; j < p; j++)
            {
                int colJ = j * n;
                double dotY = 0.0;
                for (int i = 0; i < n; i++)
                    dotY += xStd[colJ + i] * yCentered[i];
                xty[j] = dotY;

                for (int k = 0; k <= j; k++)
                {
                    int colK = k * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xStd[colJ + i] * xStd[colK + i];
                    chol[j * p + k] = dot;
                    chol[k * p + j] = dot;
                }
            }

            for (int j = 0; j < p; j++)
            {
                double dDiag = 1.0;
                if (p >= 2)
                {
                    if (j > 0) dDiag += 1.0;
                    if (j < p - 1) dDiag += 1.0;
                }
                chol[j * p + j] += dDiag;
            }
            for (int j = 0; j < p - 1; j++)
            {
                chol[j * p + (j + 1)] -= 1.0;
                chol[(j + 1) * p + j] -= 1.0;
            }

            // In-place Cholesky factorization L (lower triangular) of SPD matrix (X'X + D'D)
            for (int j = 0; j < p; j++)
            {
                int rowJ = j * p;
                for (int k = 0; k < j; k++)
                {
                    int rowK = k * p;
                    double sum = chol[rowJ + k];
                    for (int m = 0; m < k; m++)
                        sum -= chol[rowJ + m] * chol[rowK + m];
                    chol[rowJ + k] = sum / chol[rowK + k];
                }
                double diag = chol[rowJ + j];
                for (int m = 0; m < j; m++)
                {
                    double ljm = chol[rowJ + m];
                    diag -= ljm * ljm;
                }
                chol[rowJ + j] = Math.Sqrt(diag > 1e-18 ? diag : 1e-18);
            }

            Array.Clear(z, 0, rows);
            Array.Clear(u, 0, rows);
            Array.Clear(b, 0, p);

            double alpha = _alpha;
            double fused = _fusedPenalty;
            double tol = _tolerance;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                Array.Copy(b, 0, oldB, 0, p);

                for (int j = 0; j < p; j++)
                    rhs[j] = xty[j] + (z[j] - u[j]);
                for (int j = 0; j < p - 1; j++)
                {
                    double diff = z[p + j] - u[p + j];
                    rhs[j] -= diff;
                    rhs[j + 1] += diff;
                }

                // Forward solve L * y = rhs
                for (int j = 0; j < p; j++)
                {
                    int rowJ = j * p;
                    double sum = rhs[j];
                    for (int m = 0; m < j; m++)
                        sum -= chol[rowJ + m] * rhs[m];
                    rhs[j] = sum / chol[rowJ + j];
                }

                // Back solve L' * b = y
                for (int j = p - 1; j >= 0; j--)
                {
                    double sum = rhs[j];
                    for (int m = j + 1; m < p; m++)
                        sum -= chol[m * p + j] * b[m];
                    b[j] = sum / chol[j * p + j];
                }

                // db = D * b, z = soft-threshold(db + u), u = u + db - z
                for (int j = 0; j < p; j++)
                {
                    double dbj = b[j];
                    db[j] = dbj;
                    double s = dbj + u[j];
                    double zj = s > alpha ? s - alpha : (s < -alpha ? s + alpha : 0.0);
                    z[j] = zj;
                    u[j] += dbj - zj;
                }
                for (int j = 0; j < p - 1; j++)
                {
                    int r = p + j;
                    double dbr = b[j + 1] - b[j];
                    db[r] = dbr;
                    double s = dbr + u[r];
                    double zr = s > fused ? s - fused : (s < -fused ? s + fused : 0.0);
                    z[r] = zr;
                    u[r] += dbr - zr;
                }

                double maxDiff = 0.0;
                for (int j = 0; j < p; j++)
                {
                    double diff = Math.Abs(b[j] - oldB[j]);
                    if (diff > maxDiff) maxDiff = diff;
                }
                if (maxDiff < tol)
                    break;
            }

            var coefVec = new Vector<T>(p);
            var cvSpan = coefVec.AsWritableSpan();
            if (isDouble)
            {
                ref double cvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cvSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref cvD, j) = b[j];
            }
            else
            {
                ref float cvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cvSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref cvF, j) = (float)b[j];
            }
            _coefficients = coefVec;

            int selCount = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                double a1 = Math.Abs(b[i1]);
                double a2 = Math.Abs(b[i2]);
                int cmp = a2.CompareTo(a1);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            var selected = new int[selCount];
            Array.Copy(idxBuf, 0, selected, 0, selCount);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(chol);
            ArrayPool<double>.Shared.Return(xty);
            ArrayPool<double>.Shared.Return(z);
            ArrayPool<double>.Shared.Return(u);
            ArrayPool<double>.Shared.Return(b);
            ArrayPool<double>.Shared.Return(oldB);
            ArrayPool<double>.Shared.Return(rhs);
            ArrayPool<double>.Shared.Return(db);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <summary>
    /// The [2p - 1, p] operator D stacking the identity (rows 0 .. p - 1) over the first differences
    /// (row p + j is <c>e_{j+1} - e_j</c>).
    /// </summary>
    private Tensor<T> DifferenceOperator(int p)
    {
        var identity = Engine.TensorEye<T>(p);
        if (p < 2)
            return identity;

        var differences = Engine.TensorSubtract(
            Engine.TensorSlice(identity, new[] { 1, 0 }, new[] { p - 1, p }),
            Engine.TensorSlice(identity, new[] { 0, 0 }, new[] { p - 1, p }));
        return Engine.TensorConcatenate(new[] { identity, differences }, 0);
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
            throw new InvalidOperationException("FusedLasso has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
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
        throw new NotSupportedException("FusedLasso does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FusedLasso has not been fitted.");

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
