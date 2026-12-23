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

namespace AiDotNet.Preprocessing.FeatureSelection.Embedded;

/// <summary>
/// Ridge Regression (L2) based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Ridge regression adds L2 regularization to linear regression, shrinking
/// coefficients toward zero. Features with larger absolute coefficients
/// after regularization are considered more important.
/// </para>
/// <para><b>For Beginners:</b> Unlike Lasso (L1), Ridge doesn't set coefficients
/// exactly to zero. Instead, it shrinks all coefficients proportionally.
/// Features with larger coefficients after shrinking are more important.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RidgeSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RidgeSelector(int nFeaturesToSelect = 10, double alpha = 1.0, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (alpha < 0)
            throw new ArgumentException("Alpha must be non-negative.", nameof(alpha));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RidgeSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            TryFitDirectCpu(data, target, n, p))
        {
            return;
        }

        var engine = Engine;

        // Standardize features (population std; a near-zero std is replaced by 1) and center the target
        var X = FeatureScoringTensorOps.Standardize(Tensor<T>.FromMatrix(data), out _);
        var y = FeatureScoringTensorOps.Center(Tensor<T>.FromVector(target));

        // Solve (X^T * X + alpha * I) * beta = X^T * y
        var coefficients = FeatureScoringTensorOps.RegularizedNormalSolve(X, y, _alpha);
        _coefficients = coefficients.ToVector();

        // Select features by absolute coefficient magnitude
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(coefficients), nToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] gram = ArrayPool<double>.Shared.Rent(p * p);
        double[] rhs = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double yMean = 0.0;
            for (int i = 0; i < n; i++)
                yMean += isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
            yMean /= n;
            for (int i = 0; i < n; i++)
                yCentered[i] = (isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i)) - yMean;

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double mean = 0.0;
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        xCols[colOff + i] = v;
                        mean += v;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref fData, i * p + j);
                        xCols[colOff + i] = v;
                        mean += v;
                    }
                }
                mean *= invN;

                double varSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = xCols[colOff + i] - mean;
                    xCols[colOff + i] = c;
                    varSum += c * c;
                }
                double std = Math.Sqrt(varSum * invN);
                if (std >= 1e-10)
                {
                    double invStd = 1.0 / std;
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] *= invStd;
                }
            }

            // Build (X^T X + alpha I) and X^T y
            for (int j = 0; j < p; j++)
            {
                int offJ = j * n;
                double xy = 0.0;
                for (int i = 0; i < n; i++)
                    xy += xCols[offJ + i] * yCentered[i];
                rhs[j] = xy;

                for (int c = j; c < p; c++)
                {
                    int offC = c * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xCols[offJ + i] * xCols[offC + i];
                    if (j == c) dot += _alpha;
                    gram[j * p + c] = dot;
                    gram[c * p + j] = dot;
                }
            }

            // Gaussian elimination with partial pivoting (fall back to SVD path if singular)
            for (int col = 0; col < p; col++)
            {
                int pivotRow = col;
                double maxVal = Math.Abs(gram[col * p + col]);
                for (int r = col + 1; r < p; r++)
                {
                    double v = Math.Abs(gram[r * p + col]);
                    if (v > maxVal)
                    {
                        maxVal = v;
                        pivotRow = r;
                    }
                }

                if (maxVal <= 1e-10)
                    return false;

                if (pivotRow != col)
                {
                    int rowA = col * p;
                    int rowB = pivotRow * p;
                    for (int c = col; c < p; c++)
                    {
                        double tmp = gram[rowA + c];
                        gram[rowA + c] = gram[rowB + c];
                        gram[rowB + c] = tmp;
                    }
                    double tmpR = rhs[col];
                    rhs[col] = rhs[pivotRow];
                    rhs[pivotRow] = tmpR;
                }

                double pivot = gram[col * p + col];
                int pRow = col * p;
                for (int r = col + 1; r < p; r++)
                {
                    int rOff = r * p;
                    double factor = gram[rOff + col] / pivot;
                    if (factor == 0.0) continue;
                    for (int c = col + 1; c < p; c++)
                        gram[rOff + c] -= factor * gram[pRow + c];
                    rhs[r] -= factor * rhs[col];
                }
            }

            for (int r = p - 1; r >= 0; r--)
            {
                double sum = rhs[r];
                int rOff = r * p;
                for (int c = r + 1; c < p; c++)
                    sum -= gram[rOff + c] * rhs[c];
                rhs[r] = sum / gram[rOff + r];
            }

            var coefVec = new Vector<T>(p);
            var coefSpan = coefVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = rhs[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)rhs[j];
            }
            _coefficients = coefVec;

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = Math.Abs(rhs[bIdx]).CompareTo(Math.Abs(rhs[aIdx]));
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[nToSelect];
                Array.Copy(order, 0, selected, 0, nToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(rhs);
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
            throw new InvalidOperationException("RidgeSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("RidgeSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RidgeSelector has not been fitted.");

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
