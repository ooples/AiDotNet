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
/// Ridge Regression-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Ridge Regression uses L2 regularization which shrinks all coefficients but
/// doesn't set them to exactly zero. Feature selection is done by selecting
/// features with the largest absolute coefficients.
/// </para>
/// <para><b>For Beginners:</b> Ridge regression shrinks all feature weights
/// towards zero but never quite reaches it. Unlike LASSO, it keeps all features
/// but makes less important ones smaller. We select features by choosing those
/// with the biggest weights after shrinkage.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RidgeFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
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

    public RidgeFS(
        int nFeaturesToSelect = 10,
        double alpha = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (alpha <= 0)
            throw new ArgumentException("Alpha must be positive.", nameof(alpha));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RidgeFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Solve (Xc'Xc + alpha*I) * beta = Xc'yc on centered features and target by Cholesky decomposition
        var coefficients = FeatureScoringTensorOps.RidgeCoefficients(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target), _alpha);
        _coefficients = coefficients.ToVector();

        // Select features with largest absolute coefficients
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(coefficients), numToSelect);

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
                for (int i = 0; i < n; i++)
                    xCols[colOff + i] -= mean;
            }

            // Build (Xc^T Xc + alpha I) and Xc^T yc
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

            // Cholesky factorization: G = L L^T (stored in lower triangle of gram)
            for (int i = 0; i < p; i++)
            {
                int rowI = i * p;
                for (int j = 0; j <= i; j++)
                {
                    int rowJ = j * p;
                    double sum = gram[rowI + j];
                    for (int k = 0; k < j; k++)
                        sum -= gram[rowI + k] * gram[rowJ + k];

                    if (i == j)
                    {
                        if (sum <= 1e-15)
                            return false;
                        gram[rowI + i] = Math.Sqrt(sum);
                    }
                    else
                    {
                        gram[rowI + j] = sum / gram[rowJ + j];
                    }
                }
            }

            // Forward substitution: L z = rhs
            for (int i = 0; i < p; i++)
            {
                int rowI = i * p;
                double sum = rhs[i];
                for (int k = 0; k < i; k++)
                    sum -= gram[rowI + k] * rhs[k];
                rhs[i] = sum / gram[rowI + i];
            }

            // Back substitution: L^T beta = z
            for (int i = p - 1; i >= 0; i--)
            {
                double sum = rhs[i];
                for (int k = i + 1; k < p; k++)
                    sum -= gram[k * p + i] * rhs[k];
                rhs[i] = sum / gram[i * p + i];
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

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = Math.Abs(rhs[bIdx]).CompareTo(Math.Abs(rhs[aIdx]));
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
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
            throw new InvalidOperationException("RidgeFS has not been fitted.");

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
        throw new NotSupportedException("RidgeFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RidgeFS has not been fitted.");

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
