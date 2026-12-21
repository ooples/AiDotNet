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
/// Correlation Filter for removing highly correlated features.
/// </summary>
/// <remarks>
/// <para>
/// Identifies pairs of features with correlation above a threshold and removes
/// one from each pair. This reduces multicollinearity and feature redundancy.
/// </para>
/// <para><b>For Beginners:</b> If two features are very similar (highly correlated),
/// keeping both is redundant. This filter finds such pairs and keeps only one,
/// reducing data size without losing much information.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CorrelationFilter<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _threshold;
    private readonly KeepStrategy _strategy;

    public enum KeepStrategy { KeepFirst, KeepHigherVariance }

    private Matrix<T>? _correlationMatrix;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double Threshold => _threshold;
    public Matrix<T>? CorrelationMatrix => _correlationMatrix;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CorrelationFilter(
        double threshold = 0.9,
        KeepStrategy strategy = KeepStrategy.KeepHigherVariance,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold < 0 || threshold > 1)
            throw new ArgumentException("Threshold must be between 0 and 1.", nameof(threshold));

        _threshold = threshold;
        _strategy = strategy;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        // Compute population variances and standard deviations (1 for a constant column)
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var variances = SelectorTensorOps.ColumnMeanOfSquares(centered, n);
        var stds = Engine.TensorSqrt(variances);
        stds = Engine.TensorWhere(Engine.TensorLessThan(stds, PreprocessingTensorOps.Tolerance<T>(1e-10)),
            PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), stds);

        // Compute correlation matrix (unit diagonal)
        var covariance = SelectorTensorOps.CenteredCovariance(centered);
        var correlation = Engine.TensorWhere(Engine.TensorEye<T>(p), PreprocessingTensorOps.Filled(new[] { p, p }, NumOps.One),
            Engine.TensorDivide(covariance, Engine.TensorOuter(stds, stds)));
        _correlationMatrix = correlation.ToMatrix();

        // Pairs (i < j) whose |correlation| exceeds the threshold, in (i, j) order, and the pairs whose first
        // feature has at least the second's variance
        var pairs = PreprocessingTensorOps.MaskPositions(Engine.TensorMultiply(
            Engine.TensorGreaterThan(Engine.TensorAbs(correlation), NumOps.FromDouble(_threshold)),
            SelectorTensorOps.StrictUpperMask<T>(p)));
        var shape = new[] { p, p };
        var firstHasMoreVariance = new HashSet<int>(PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(
            Engine.TensorLessThan(
                Engine.TensorBroadcastTo(Engine.Reshape(variances, new[] { p, 1 }), shape),
                Engine.TensorBroadcastTo(Engine.Reshape(variances, new[] { 1, p }), shape)))));

        // Find features to drop: walk the pairs in order; a feature that has been dropped no longer removes others
        var toDrop = new HashSet<int>();
        foreach (int position in pairs)
        {
            int i = position / p;
            int j = position % p;
            if (toDrop.Contains(i) || toDrop.Contains(j)) continue;

            // Drop one of the pair
            if (_strategy == KeepStrategy.KeepFirst || firstHasMoreVariance.Contains(position))
                toDrop.Add(j);
            else
                toDrop.Add(i); // Keep higher variance
        }

        _selectedIndices = Enumerable.Range(0, p)
            .Where(i => !toDrop.Contains(i))
            .ToArray();

        if (_selectedIndices.Length == 0)
            _selectedIndices = new[] { 0 };

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        double invN = 1.0 / n;

        var centeredCols = ArrayPool<double>.Shared.Rent(p * n);
        var variances = ArrayPool<double>.Shared.Rent(p);
        var invStds = ArrayPool<double>.Shared.Rent(p);
        var toDrop = ArrayPool<bool>.Shared.Rent(p);
        try
        {
            Array.Clear(toDrop, 0, p);
            var dataSpan = data.AsSpan();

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
                        centeredCols[colOff + i] = v;
                        mean += v;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        centeredCols[colOff + i] = v;
                        mean += v;
                    }
                }

                mean *= invN;
                double sumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = centeredCols[colOff + i] - mean;
                    centeredCols[colOff + i] = c;
                    sumSq += c * c;
                }
                double varJ = sumSq * invN;
                variances[j] = varJ;
                double stdJ = Math.Sqrt(varJ);
                invStds[j] = stdJ < eps ? 1.0 : 1.0 / stdJ;
            }

            var corrMat = new Matrix<T>(p, p);
            var cSpan = corrMat.AsWritableSpan();

            if (isDouble)
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cSpan));
                for (int i = 0; i < p; i++)
                {
                    Unsafe.Add(ref cRef, i * p + i) = 1.0;
                    int offI = i * n;
                    double invSi = invStds[i];
                    for (int j = i + 1; j < p; j++)
                    {
                        int offJ = j * n;
                        double dot = 0.0;
                        for (int r = 0; r < n; r++)
                            dot += centeredCols[offI + r] * centeredCols[offJ + r];
                        double corr = (dot * invN) * invSi * invStds[j];
                        Unsafe.Add(ref cRef, i * p + j) = corr;
                        Unsafe.Add(ref cRef, j * p + i) = corr;

                        if (Math.Abs(corr) > _threshold && !toDrop[i] && !toDrop[j])
                        {
                            if (_strategy == KeepStrategy.KeepFirst || variances[i] >= variances[j])
                                toDrop[j] = true;
                            else
                                toDrop[i] = true;
                        }
                    }
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cSpan));
                for (int i = 0; i < p; i++)
                {
                    Unsafe.Add(ref cRef, i * p + i) = 1.0f;
                    int offI = i * n;
                    double invSi = invStds[i];
                    for (int j = i + 1; j < p; j++)
                    {
                        int offJ = j * n;
                        double dot = 0.0;
                        for (int r = 0; r < n; r++)
                            dot += centeredCols[offI + r] * centeredCols[offJ + r];
                        double corr = (dot * invN) * invSi * invStds[j];
                        float corrF = (float)corr;
                        Unsafe.Add(ref cRef, i * p + j) = corrF;
                        Unsafe.Add(ref cRef, j * p + i) = corrF;

                        if (Math.Abs(corr) > _threshold && !toDrop[i] && !toDrop[j])
                        {
                            if (_strategy == KeepStrategy.KeepFirst || variances[i] >= variances[j])
                                toDrop[j] = true;
                            else
                                toDrop[i] = true;
                        }
                    }
                }
            }

            _correlationMatrix = corrMat;

            int keepCount = 0;
            for (int i = 0; i < p; i++)
                if (!toDrop[i]) keepCount++;

            if (keepCount == 0)
            {
                _selectedIndices = new[] { 0 };
            }
            else
            {
                var selected = new int[keepCount];
                int pos = 0;
                for (int i = 0; i < p; i++)
                    if (!toDrop[i]) selected[pos++] = i;
                _selectedIndices = selected;
            }
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(centeredCols);
            ArrayPool<double>.Shared.Return(variances);
            ArrayPool<double>.Shared.Return(invStds);
            ArrayPool<bool>.Shared.Return(toDrop);
        }
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        FitCore(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationFilter has not been fitted.");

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
        throw new NotSupportedException("CorrelationFilter does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationFilter has not been fitted.");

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
