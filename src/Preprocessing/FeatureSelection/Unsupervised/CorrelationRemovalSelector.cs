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
/// Correlation-based Feature Removal.
/// </summary>
/// <remarks>
/// <para>
/// Removes highly correlated features to reduce multicollinearity, keeping
/// one feature from each group of highly correlated features.
/// </para>
/// <para><b>For Beginners:</b> When two features are highly correlated, they
/// provide similar information. This method finds pairs of highly correlated
/// features and removes one from each pair, keeping your dataset compact
/// without losing much information.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CorrelationRemovalSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _threshold;

    private Matrix<T>? _correlationMatrix;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double Threshold => _threshold;
    public Matrix<T>? CorrelationMatrix => _correlationMatrix;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CorrelationRemovalSelector(
        double threshold = 0.9,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold < 0 || threshold > 1)
            throw new ArgumentException("Threshold must be between 0 and 1.", nameof(threshold));

        _threshold = threshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n >= 2 &&
            p > 0)
        {
            FitCpuDirect(data, n, p);
            IsFitted = true;
            return;
        }

        // Correlation matrix (sample covariance over sample std + 1e-10, unit diagonal)
        var correlation = SelectorTensorOps.SampleCorrelationMatrix(Tensor<T>.FromMatrix(data), 1e-10);
        _correlationMatrix = correlation.ToMatrix();

        // Walking the features in order, each kept feature removes every later one correlated above the threshold
        var redundant = engine.TensorGreaterThan(engine.TensorAbs(correlation), NumOps.FromDouble(_threshold));
        _selectedIndices = SelectorTensorOps.KeepFirstOfRedundantPairs(redundant);

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationRemovalSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p)
    {
        var colMajor = ArrayPool<double>.Shared.Rent(p * n);
        var means = ArrayPool<double>.Shared.Rent(p);
        var stds = ArrayPool<double>.Shared.Rent(p);
        var removed = ArrayPool<byte>.Shared.Rent(p);

        try
        {
            Array.Clear(means, 0, p);
            Array.Clear(removed, 0, p);

            var dataSpan = data.AsSpan();
            double invN = 1.0 / n;
            double invNm1 = 1.0 / (n - 1);

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        means[j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                for (int j = 0; j < p; j++)
                    means[j] *= invN;

                for (int j = 0; j < p; j++)
                {
                    double m = means[j];
                    double ss = 0.0;
                    int colBase = j * n;
                    for (int i = 0; i < n; i++)
                    {
                        double c = Unsafe.Add(ref xRef, i * p + j) - m;
                        colMajor[colBase + i] = c;
                        ss += c * c;
                    }
                    stds[j] = Math.Sqrt(ss * invNm1) + 1e-10;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        means[j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                for (int j = 0; j < p; j++)
                    means[j] *= invN;

                for (int j = 0; j < p; j++)
                {
                    double m = means[j];
                    double ss = 0.0;
                    int colBase = j * n;
                    for (int i = 0; i < n; i++)
                    {
                        double c = Unsafe.Add(ref xRef, i * p + j) - m;
                        colMajor[colBase + i] = c;
                        ss += c * c;
                    }
                    stds[j] = Math.Sqrt(ss * invNm1) + 1e-10;
                }
            }

            var corrMat = new Matrix<T>(p, p);
            var corrSpan = corrMat.AsWritableSpan();
            double thresh = typeof(T) == typeof(float) ? (double)(float)_threshold : _threshold;

            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrSpan));
                for (int j1 = 0; j1 < p; j1++)
                {
                    Unsafe.Add(ref cRef, j1 * p + j1) = 1.0;
                    int base1 = j1 * n;
                    double s1 = stds[j1];
                    bool keep1 = removed[j1] == 0;
                    for (int j2 = j1 + 1; j2 < p; j2++)
                    {
                        int base2 = j2 * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += colMajor[base1 + i] * colMajor[base2 + i];
                        double r = (dot * invNm1) / (s1 * stds[j2]);
                        Unsafe.Add(ref cRef, j1 * p + j2) = r;
                        Unsafe.Add(ref cRef, j2 * p + j1) = r;
                        if (keep1 && Math.Abs(r) > thresh)
                            removed[j2] = 1;
                    }
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrSpan));
                for (int j1 = 0; j1 < p; j1++)
                {
                    Unsafe.Add(ref cRef, j1 * p + j1) = 1.0f;
                    int base1 = j1 * n;
                    double s1 = stds[j1];
                    bool keep1 = removed[j1] == 0;
                    for (int j2 = j1 + 1; j2 < p; j2++)
                    {
                        int base2 = j2 * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += colMajor[base1 + i] * colMajor[base2 + i];
                        float rf = (float)((dot * invNm1) / (s1 * stds[j2]));
                        Unsafe.Add(ref cRef, j1 * p + j2) = rf;
                        Unsafe.Add(ref cRef, j2 * p + j1) = rf;
                        if (keep1 && Math.Abs(rf) > thresh)
                            removed[j2] = 1;
                    }
                }
            }

            _correlationMatrix = corrMat;

            int keptCount = 0;
            for (int j = 0; j < p; j++)
                if (removed[j] == 0)
                    keptCount++;

            var selected = new int[keptCount];
            int idx = 0;
            for (int j = 0; j < p; j++)
                if (removed[j] == 0)
                    selected[idx++] = j;
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colMajor);
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(stds);
            ArrayPool<byte>.Shared.Return(removed);
        }
    }

    private static Matrix<T> SelectColumnsDirect(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = columns.Length;
        var result = new Matrix<T>(rows, dstCols);
        if (rows == 0 || dstCols == 0)
            return result;

        for (int j = 0; j < dstCols; j++)
        {
            if ((uint)columns[j] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(columns), $"Column index {columns[j]} is out of range [0, {srcCols}).");
        }

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * srcCols;
            int dstRow = i * dstCols;
            for (int j = 0; j < dstCols; j++)
                dstSpan[dstRow + j] = srcSpan[srcRow + columns[j]];
        }
        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("CorrelationRemovalSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationRemovalSelector has not been fitted.");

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
