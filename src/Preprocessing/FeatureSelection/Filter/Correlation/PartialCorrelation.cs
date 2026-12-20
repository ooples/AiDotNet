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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;

/// <summary>
/// Partial Correlation for feature selection controlling for other variables.
/// </summary>
/// <remarks>
/// <para>
/// Partial correlation measures the relationship between two variables while
/// controlling for (removing the effect of) other variables. Helps identify
/// direct relationships vs those mediated by confounders.
/// </para>
/// <para><b>For Beginners:</b> Regular correlation can be misleading if two
/// variables are both caused by a third (confounder). Partial correlation
/// "holds constant" other variables to find the true direct relationship.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PartialCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _controlForAllOthers;

    private Vector<T>? _partialCorrelations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? PartialCorrelations => _partialCorrelations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PartialCorrelation(
        int nFeaturesToSelect = 10,
        bool controlForAllOthers = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _controlForAllOthers = controlForAllOthers;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "PartialCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        Tensor<T> partialCorrelations;

        if (_controlForAllOthers && p > 1)
        {
            // Correlation matrix of [X | y] (a column whose population std is below 1e-10 correlates 0).
            // The engine LU factorizations run only in float and double; for Half, BFloat16 or decimal, forming the
            // correlation matrix in double as well avoids amplifying Half rounding (~5e-4) when inverting near-collinear
            // correlation matrices.
            var fullMatrix = engine.TensorConcatenate(new[] { X, engine.Reshape(y, new[] { n, 1 }) }, 1);
            Tensor<T> targetColumn;
            Tensor<T>? precisionPartials;
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                var corrMatrix = FeatureScoringTensorOps.CorrelationMatrix(fullMatrix, n * 1e-20);
                targetColumn = engine.Reshape(
                    engine.TensorSlice(corrMatrix, new[] { 0, p }, new[] { p, 1 }), new[] { p });
                precisionPartials = PrecisionPartialCorrelations(corrMatrix, p);
            }
            else
            {
                var wideCorr = FeatureScoringTensorOps.CorrelationMatrix(fullMatrix.Cast<double>(), n * 1e-20);
                targetColumn = engine.Reshape(
                    engine.TensorSlice(wideCorr, new[] { 0, p }, new[] { p, 1 }), new[] { p }).Cast<T>();
                precisionPartials = PrecisionPartialCorrelations(wideCorr, p)?.Cast<T>();
            }

            // Fallback to simple correlation if matrix inversion fails
            partialCorrelations = precisionPartials ?? engine.TensorAbs(targetColumn);
        }
        else
        {
            // Simple correlation when not controlling for others
            partialCorrelations = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(X, y));
        }

        _partialCorrelations = partialCorrelations.ToVector();

        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(partialCorrelations), nToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        int size = p + 1;
        double ssEps = (_controlForAllOthers && p > 1)
            ? n * 1e-20
            : (isDouble ? 1e-10 : 1e-10f);

        double[] centered = ArrayPool<double>.Shared.Rent(size * n);
        double[] normInv = ArrayPool<double>.Shared.Rent(size);
        bool[] usableCol = ArrayPool<bool>.Shared.Rent(size);
        double[] partials = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            // Center feature columns 0..p-1 (stored column-major in centered[col * n + row])
            for (int j = 0; j < p; j++)
            {
                double sum = 0.0;
                int colOff = j * n;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        centered[colOff + i] = v;
                        sum += v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        centered[colOff + i] = v;
                        sum += v;
                    }
                }

                double mean = sum * invN;
                double ss = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = centered[colOff + i] - mean;
                    centered[colOff + i] = d;
                    ss += d * d;
                }
                if (ss > ssEps)
                {
                    usableCol[j] = true;
                    normInv[j] = 1.0 / Math.Sqrt(ss);
                }
                else
                {
                    usableCol[j] = false;
                    normInv[j] = 0.0;
                }
            }

            // Center target column at index p
            {
                int yOff = p * n;
                double sum = 0.0;
                if (isDouble)
                {
                    ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref yRef, i);
                        centered[yOff + i] = v;
                        sum += v;
                    }
                }
                else
                {
                    ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref yRef, i);
                        centered[yOff + i] = v;
                        sum += v;
                    }
                }

                double mean = sum * invN;
                double ss = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = centered[yOff + i] - mean;
                    centered[yOff + i] = d;
                    ss += d * d;
                }
                if (ss > ssEps)
                {
                    usableCol[p] = true;
                    normInv[p] = 1.0 / Math.Sqrt(ss);
                }
                else
                {
                    usableCol[p] = false;
                    normInv[p] = 0.0;
                }
            }

            if (_controlForAllOthers && p > 1)
            {
                double[] corr = ArrayPool<double>.Shared.Rent(size * size);
                double[] lu = ArrayPool<double>.Shared.Rent(size * size);
                int[] piv = ArrayPool<int>.Shared.Rent(size);
                double[] rhs = ArrayPool<double>.Shared.Rent(size);
                double[] pDiag = ArrayPool<double>.Shared.Rent(size);
                double[] pLastCol = ArrayPool<double>.Shared.Rent(size);

                try
                {
                    for (int a = 0; a < size; a++)
                    {
                        corr[a * size + a] = 1.0;
                        int aOff = a * n;
                        bool aOk = usableCol[a];
                        double aInv = normInv[a];
                        for (int b = a + 1; b < size; b++)
                        {
                            double rVal = 0.0;
                            if (aOk && usableCol[b])
                            {
                                int bOff = b * n;
                                double dot = 0.0;
                                for (int i = 0; i < n; i++)
                                    dot += centered[aOff + i] * centered[bOff + i];
                                rVal = dot * aInv * normInv[b];
                            }
                            corr[a * size + b] = rVal;
                            corr[b * size + a] = rVal;
                        }
                    }

                    // Partially pivoted LU factorization on corr -> lu
                    Array.Copy(corr, 0, lu, 0, size * size);
                    for (int i = 0; i < size; i++)
                        piv[i] = i;

                    double tol = isDouble ? 1e-10 : 1e-10;
                    bool singular = false;
                    for (int k = 0; k < size; k++)
                    {
                        int maxRow = k;
                        double maxVal = Math.Abs(lu[k * size + k]);
                        for (int i = k + 1; i < size; i++)
                        {
                            double av = Math.Abs(lu[i * size + k]);
                            if (av > maxVal)
                            {
                                maxVal = av;
                                maxRow = i;
                            }
                        }

                        if (maxVal < tol)
                        {
                            singular = true;
                            break;
                        }

                        if (maxRow != k)
                        {
                            int tmpP = piv[k];
                            piv[k] = piv[maxRow];
                            piv[maxRow] = tmpP;
                            int kRow = k * size;
                            int mRow = maxRow * size;
                            for (int j = 0; j < size; j++)
                            {
                                double tmp = lu[kRow + j];
                                lu[kRow + j] = lu[mRow + j];
                                lu[mRow + j] = tmp;
                            }
                        }

                        double pivotVal = lu[k * size + k];
                        int pivotRow = k * size;
                        for (int i = k + 1; i < size; i++)
                        {
                            int iRow = i * size;
                            double factor = lu[iRow + k] / pivotVal;
                            lu[iRow + k] = factor;
                            for (int j = k + 1; j < size; j++)
                                lu[iRow + j] -= factor * lu[pivotRow + j];
                        }
                    }

                    if (!singular)
                    {
                        // Solve LU * col = e_c for c = 0..size-1; keep diagonal pDiag[c] and full last column pLastCol
                        for (int c = 0; c < size; c++)
                        {
                            for (int i = 0; i < size; i++)
                                rhs[i] = piv[i] == c ? 1.0 : 0.0;

                            // Forward substitution (L * y = P * e_c)
                            for (int i = 1; i < size; i++)
                            {
                                int iRow = i * size;
                                double acc = rhs[i];
                                for (int j = 0; j < i; j++)
                                    acc -= lu[iRow + j] * rhs[j];
                                rhs[i] = acc;
                            }

                            // Back substitution (U * x = y)
                            for (int i = size - 1; i >= 0; i--)
                            {
                                int iRow = i * size;
                                double acc = rhs[i];
                                for (int j = i + 1; j < size; j++)
                                    acc -= lu[iRow + j] * rhs[j];
                                rhs[i] = acc / lu[iRow + i];
                            }

                            pDiag[c] = rhs[c];
                            if (c == p)
                                Array.Copy(rhs, 0, pLastCol, 0, size);
                        }

                        double pyy = pDiag[p];
                        if (pyy > tol)
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double pjj = pDiag[j];
                                partials[j] = pjj > tol ? (-pLastCol[j] / Math.Sqrt(pjj * pyy)) : 0.0;
                            }
                        }
                        else
                        {
                            Array.Clear(partials, 0, p);
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                            partials[j] = Math.Abs(corr[j * size + p]);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(pLastCol);
                    ArrayPool<double>.Shared.Return(pDiag);
                    ArrayPool<double>.Shared.Return(rhs);
                    ArrayPool<int>.Shared.Return(piv);
                    ArrayPool<double>.Shared.Return(lu);
                    ArrayPool<double>.Shared.Return(corr);
                }
            }
            else
            {
                int yOff = p * n;
                bool yOk = usableCol[p];
                double yInv = normInv[p];
                for (int j = 0; j < p; j++)
                {
                    if (usableCol[j] && yOk)
                    {
                        int jOff = j * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += centered[jOff + i] * centered[yOff + i];
                        partials[j] = Math.Abs(dot * normInv[j] * yInv);
                    }
                    else
                    {
                        partials[j] = 0.0;
                    }
                }
            }

            var partialVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(partialVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = partials[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(partialVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)partials[j];
            }
            _partialCorrelations = partialVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = Math.Abs(isDouble ? partials[a] : (float)partials[a]);
                double vb = Math.Abs(isDouble ? partials[b] : (float)partials[b]);
                if (double.IsNaN(va)) return double.IsNaN(vb) ? a.CompareTo(b) : 1;
                if (double.IsNaN(vb)) return -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(partials);
            ArrayPool<bool>.Shared.Return(usableCol);
            ArrayPool<double>.Shared.Return(normInv);
            ArrayPool<double>.Shared.Return(centered);
        }
    }
    /// <summary>
    /// Partial correlations <c>-P_jy / sqrt(P_jj P_yy)</c> of the first <paramref name="p"/> variables with the last
    /// one, from the precision (inverse) of the [p + 1, p + 1] correlation matrix; null when a pivot of its
    /// partially pivoted LU factorization is below 1e-10 (singular matrix).
    /// </summary>
    private static Tensor<TS>? PrecisionPartialCorrelations<TS>(Tensor<TS> corrMatrix, int p)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TS>();
        int size = p + 1;
        TS tolerance = PreprocessingTensorOps.Tolerance<TS>(1e-10);
        var (lu, pivots) = AiDotNet.Helpers.LinalgDispatch<TS>.LuFactor(corrMatrix);
        var pivotMagnitudes = engine.TensorAbs(AiDotNet.Helpers.LinalgDispatch<TS>.Diagonal(lu));
        if (PreprocessingTensorOps.CountNonZero(PreprocessingTensorOps.AtLeast(pivotMagnitudes, tolerance)) != size)
            return null;

        var precision = AiDotNet.Helpers.LinalgDispatch<TS>.LuSolve(lu, pivots, engine.TensorEye<TS>(size));
        var diagonal = AiDotNet.Helpers.LinalgDispatch<TS>.Diagonal(precision);
        var pjj = engine.TensorSlice(diagonal, new[] { 0 }, new[] { p });
        TS pyy = engine.TensorMaxValue(engine.TensorSlice(diagonal, new[] { p }, new[] { 1 }));
        var pjy = engine.Reshape(engine.TensorSlice(precision, new[] { 0, p }, new[] { p, 1 }), new[] { p });
        var zeros = new Tensor<TS>(new[] { p });
        var usable = ops.GreaterThan(pyy, tolerance) ? engine.TensorGreaterThan(pjj, tolerance) : zeros;
        var safe = engine.TensorWhere(usable, pjj, PreprocessingTensorOps.Filled(new[] { p }, ops.One));
        return engine.TensorWhere(usable, engine.TensorNegate(engine.TensorDivide(pjy,
            engine.TensorSqrt(engine.TensorMultiplyScalar(safe, pyy)))), zeros);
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
            throw new InvalidOperationException("PartialCorrelation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedIndices[c]} is out of range for input with {cols} columns.");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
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
        throw new NotSupportedException("PartialCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PartialCorrelation has not been fitted.");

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
