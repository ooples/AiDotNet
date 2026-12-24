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

namespace AiDotNet.Preprocessing.FeatureSelection.Kernel;

/// <summary>
/// Hilbert-Schmidt Independence Criterion (HSIC) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses HSIC to measure the statistical dependency between features and target
/// in a reproducing kernel Hilbert space, capturing non-linear dependencies.
/// </para>
/// <para><b>For Beginners:</b> HSIC is a powerful way to measure if two variables
/// are related, even in complex non-linear ways. By computing HSIC between each
/// feature and the target, we find features that are truly informative, even when
/// the relationship isn't a straight line.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HSICSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _gammaX;
    private readonly double _gammaY;

    private Vector<T>? _hsicScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double GammaX => _gammaX;
    public double GammaY => _gammaY;
    public Vector<T>? HSICScores => _hsicScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HSICSelector(
        int nFeaturesToSelect = 10,
        double gammaX = 1.0,
        double gammaY = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _gammaX = gammaX;
        _gammaY = gammaY;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "HSICSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var x = Tensor<T>.FromMatrix(data);

        // Centred RBF kernel of the target: H Ky H with H = I - 11'/n
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
        var ky = FeatureSelectionTensorOps.RbfColumnKernel(y, NumOps.FromDouble(-_gammaY));
        var centering = engine.TensorSubtract(
            engine.TensorEye<T>(n), PreprocessingTensorOps.Filled(new[] { n, n }, NumOps.FromDouble(1.0 / n)));
        var centeredKy = engine.TensorMatMul(engine.TensorMatMul(centering, ky), centering);

        // Biased HSIC = trace(Kx H Ky H) / (n-1)^2 = sum(Kx .* (H Ky H)') / (n-1)^2, clamped at 0
        T negativeGammaX = NumOps.FromDouble(-_gammaX);
        var sums = FeatureSelectionTensorOps.KernelWeightedSums(
            x,
            column => FeatureSelectionTensorOps.RbfColumnKernel(column, negativeGammaX),
            new[] { engine.TensorTranspose(centeredKy) },
            Array.Empty<Tensor<T>>());
        var hsic = engine.TensorMax(
            engine.TensorDivideScalar(engine.Reshape(sums, new[] { p }), NumOps.FromDouble((double)(n - 1) * (n - 1))), NumOps.Zero);
        _hsicScores = hsic.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(hsic, numToSelect);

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

        if (n <= 1 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] cKy = ArrayPool<double>.Shared.Rent(n * n);
        double[] rowMeans = ArrayPool<double>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);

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

            // Build symmetric Ky and center H Ky H in O(n^2)
            double negGammaY = -_gammaY;
            Array.Clear(rowMeans, 0, n);
            for (int i = 0; i < n; i++)
            {
                double yi = yVals[i];
                cKy[i * n + i] = 1.0;
                rowMeans[i] += 1.0;
                for (int k = i + 1; k < n; k++)
                {
                    double diff = yi - yVals[k];
                    double kv = Math.Exp(negGammaY * diff * diff);
                    cKy[i * n + k] = kv;
                    cKy[k * n + i] = kv;
                    rowMeans[i] += kv;
                    rowMeans[k] += kv;
                }
            }

            double invN = 1.0 / n;
            double grandSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                grandSum += rowMeans[i];
                rowMeans[i] *= invN;
            }

            double grandMean = grandSum * invN * invN;
            double diagSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                int rowBase = i * n;
                double rmi = rowMeans[i];
                for (int k = 0; k < n; k++)
                {
                    cKy[rowBase + k] = cKy[rowBase + k] - rmi - rowMeans[k] + grandMean;
                }

                diagSum += cKy[rowBase + i];
            }

            double negGammaX = -_gammaX;
            double invDenom = 1.0 / ((double)(n - 1) * (n - 1));

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);

                    double offDiag = 0.0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double xi = colBuf[i];
                        int rowBase = i * n;
                        for (int k = i + 1; k < n; k++)
                        {
                            double diff = xi - colBuf[k];
                            offDiag += Math.Exp(negGammaX * diff * diff) * cKy[rowBase + k];
                        }
                    }

                    double hsic = (diagSum + 2.0 * offDiag) * invDenom;
                    Unsafe.Add(ref sRef, j) = hsic > 0.0 ? hsic : 0.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);

                    double offDiag = 0.0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double xi = colBuf[i];
                        int rowBase = i * n;
                        for (int k = i + 1; k < n; k++)
                        {
                            double diff = xi - colBuf[k];
                            offDiag += Math.Exp(negGammaX * diff * diff) * cKy[rowBase + k];
                        }
                    }

                    double hsic = (diagSum + 2.0 * offDiag) * invDenom;
                    Unsafe.Add(ref sRef, j) = hsic > 0.0 ? (float)hsic : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(cKy);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(colBuf);
        }

        _hsicScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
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
            throw new InvalidOperationException("HSICSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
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
        throw new NotSupportedException("HSICSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HSICSelector has not been fitted.");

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
