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

namespace AiDotNet.Preprocessing.FeatureSelection.Transfer;

/// <summary>
/// Transfer Learning-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses feature importance learned from a source domain to guide feature
/// selection in a target domain. Particularly useful when the target domain
/// has limited data but the source domain has abundant labeled data.
/// </para>
/// <para><b>For Beginners:</b> Sometimes we have lots of data from one situation
/// (like medical records from one hospital) but little data from another
/// (a new hospital). Transfer learning uses what we learned about important
/// features from the first situation to help with the second.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TransferLearningSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly Vector<T>? _sourceImportances;
    private readonly double _transferWeight;

    private Vector<T>? _targetImportances;
    private Vector<T>? _combinedImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double TransferWeight => _transferWeight;
    public Vector<T>? TargetImportances => _targetImportances;
    public Vector<T>? CombinedImportances => _combinedImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TransferLearningSelector(
        int nFeaturesToSelect = 10,
        Vector<T>? sourceImportances = null,
        double transferWeight = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (transferWeight < 0 || transferWeight > 1)
            throw new ArgumentException("Transfer weight must be between 0 and 1.", nameof(transferWeight));

        _nFeaturesToSelect = nFeaturesToSelect;
        _sourceImportances = sourceImportances;
        _transferWeight = transferWeight;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TransferLearningSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Compute target domain importances: |Pearson r| with the target (0 for a constant column or target)
        var targetImportances = Engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)));
        _targetImportances = targetImportances.ToVector();

        // Combine with source importances if available
        var combined = targetImportances;
        if (_sourceImportances is not null && _sourceImportances.Length == p && p > 0)
        {
            // Normalize both by their maximum (+1e-10)
            var source = Tensor<T>.FromVector(_sourceImportances);
            T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
            var normSource = Engine.TensorDivideScalar(source, NumOps.Add(Engine.TensorMaxValue(source), eps));
            var normTarget = Engine.TensorDivideScalar(targetImportances, NumOps.Add(Engine.TensorMaxValue(targetImportances), eps));
            combined = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(normSource, NumOps.FromDouble(_transferWeight)),
                Engine.TensorMultiplyScalar(normTarget, NumOps.FromDouble(1 - _transferWeight)));
        }

        _combinedImportances = combined.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(combined, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        double invN = 1.0 / n;

        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var targetImp = ArrayPool<double>.Shared.Rent(p);
        var combined = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double syy = 0.0;

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = dy;
                    syy += dy * dy;
                }

                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        sxx += dx * dx;
                        sxy += dx * yCentered[i];
                    }
                    targetImp[j] = (sxx > eps && syy > eps) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = dy;
                    syy += dy * dy;
                }

                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        sxx += dx * dx;
                        sxy += dx * yCentered[i];
                    }
                    targetImp[j] = (sxx > eps && syy > eps) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                }
            }

            if (_sourceImportances is not null && _sourceImportances.Length == p)
            {
                var srcSpan = _sourceImportances.AsSpan();
                double maxSrc = double.NegativeInfinity;
                double maxTgt = targetImp[0];
                for (int j = 1; j < p; j++)
                    if (targetImp[j] > maxTgt) maxTgt = targetImp[j];

                double invTgtMax = 1.0 / (maxTgt + eps);
                double wSrc = _transferWeight;
                double wTgt = 1.0 - wSrc;

                if (isDouble)
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref sRef, j);
                        if (v > maxSrc) maxSrc = v;
                    }
                    double invSrcMax = 1.0 / (maxSrc + eps);
                    for (int j = 0; j < p; j++)
                        combined[j] = (Unsafe.Add(ref sRef, j) * invSrcMax) * wSrc + (targetImp[j] * invTgtMax) * wTgt;
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref sRef, j);
                        if (v > maxSrc) maxSrc = v;
                    }
                    double invSrcMax = 1.0 / (maxSrc + eps);
                    for (int j = 0; j < p; j++)
                        combined[j] = (Unsafe.Add(ref sRef, j) * invSrcMax) * wSrc + (targetImp[j] * invTgtMax) * wTgt;
                }
            }
            else
            {
                Array.Copy(targetImp, 0, combined, 0, p);
            }

            var tVec = new Vector<T>(p);
            var cVec = new Vector<T>(p);
            var tvSpan = tVec.AsWritableSpan();
            var cvSpan = cVec.AsWritableSpan();
            if (isDouble)
            {
                ref double tvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tvSpan));
                ref double cvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref tvD, j) = targetImp[j];
                    Unsafe.Add(ref cvD, j) = combined[j];
                }
            }
            else
            {
                ref float tvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tvSpan));
                ref float cvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref tvF, j) = (float)targetImp[j];
                    Unsafe.Add(ref cvF, j) = (float)combined[j];
                }
            }
            _targetImportances = tVec;
            _combinedImportances = cVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = combined[b].CompareTo(combined[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(targetImp);
            ArrayPool<double>.Shared.Return(combined);
            ArrayPool<int>.Shared.Return(idxBuf);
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
            throw new InvalidOperationException("TransferLearningSelector has not been fitted.");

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
        throw new NotSupportedException("TransferLearningSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TransferLearningSelector has not been fitted.");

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
