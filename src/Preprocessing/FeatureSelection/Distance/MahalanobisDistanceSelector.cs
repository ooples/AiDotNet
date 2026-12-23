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

namespace AiDotNet.Preprocessing.FeatureSelection.Distance;

/// <summary>
/// Mahalanobis Distance based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the Mahalanobis distance contribution, which accounts
/// for correlations between features and class-specific covariances.
/// </para>
/// <para><b>For Beginners:</b> Mahalanobis distance is like Euclidean distance but
/// adjusted for how data is spread out. It's useful when features are correlated
/// or have different scales. Features that contribute more to class separation
/// considering the data's shape are selected.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MahalanobisDistanceSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _distanceContributions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DistanceContributions => _distanceContributions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MahalanobisDistanceSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MahalanobisDistanceSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            FitDirectCpu(data, target, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        // Compute class means for each feature
        var membership = PreprocessingTensorOps.ClassOneHot<T>(classIndex, k);
        var classMeans = FeatureScoringTensorOps.GroupMeans(membership, X, out _);

        // Compute pooled within-class variance for each feature
        var withinClass = engine.TensorSubtract(X, engine.TensorMatMul(membership, classMeans));
        var sumSq = engine.ReduceSum(engine.TensorSquare(withinClass), new[] { 0 }, false);
        var pooledVariance = n > k
            ? engine.TensorDivideScalar(sumSq, NumOps.FromDouble(n - k))
            : PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);

        // Compute Mahalanobis-like contribution for each feature: mean squared class-mean difference over variance
        var variance = engine.TensorMax(pooledVariance, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var contributions = engine.TensorDivide(
            FeatureScoringTensorOps.MeanPairwiseDifference(classMeans, squared: true), variance);
        _distanceContributions = contributions.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(contributions, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] uniqueBuf = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] sumSq = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(sumSq, 0, p);
            Array.Clear(scores, 0, p);

            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
            }
            Array.Sort(uniqueBuf, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || uniqueBuf[i] != uniqueBuf[i - 1])
                    uniqueBuf[k++] = uniqueBuf[i];
            }

            if (k >= 2)
            {
                int[] counts = ArrayPool<int>.Shared.Rent(k);
                double[] classMeans = ArrayPool<double>.Shared.Rent(k * p);
                try
                {
                    Array.Clear(counts, 0, k);
                    Array.Clear(classMeans, 0, k * p);

                    for (int i = 0; i < n; i++)
                    {
                        int c = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]);
                        classIndex[i] = c;
                        counts[c]++;
                        int rowOff = i * p;
                        int cOff = c * p;
                        if (isDouble)
                        {
                            for (int j = 0; j < p; j++)
                                classMeans[cOff + j] += Unsafe.Add(ref dData, rowOff + j);
                        }
                        else
                        {
                            for (int j = 0; j < p; j++)
                                classMeans[cOff + j] += Unsafe.Add(ref fData, rowOff + j);
                        }
                    }

                    for (int c = 0; c < k; c++)
                    {
                        if (counts[c] > 0)
                        {
                            double invC = 1.0 / counts[c];
                            int cOff = c * p;
                            for (int j = 0; j < p; j++)
                                classMeans[cOff + j] *= invC;
                        }
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        int cOff = classIndex[i] * p;
                        if (isDouble)
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double diff = Unsafe.Add(ref dData, rowOff + j) - classMeans[cOff + j];
                                sumSq[j] += diff * diff;
                            }
                        }
                        else
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double diff = Unsafe.Add(ref fData, rowOff + j) - classMeans[cOff + j];
                                sumSq[j] += diff * diff;
                            }
                        }
                    }

                    int pairs = 0;
                    for (int c1 = 0; c1 < k; c1++)
                    {
                        int off1 = c1 * p;
                        for (int c2 = c1 + 1; c2 < k; c2++)
                        {
                            int off2 = c2 * p;
                            for (int j = 0; j < p; j++)
                            {
                                double dm = classMeans[off1 + j] - classMeans[off2 + j];
                                scores[j] += dm * dm;
                            }
                            pairs++;
                        }
                    }

                    double invPairs = pairs > 0 ? 1.0 / pairs : 0.0;
                    double invDof = n > k ? 1.0 / (n - k) : 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double pooledVar = n > k ? sumSq[j] * invDof : 1.0;
                        if (pooledVar < 1e-10) pooledVar = 1e-10;
                        scores[j] = (scores[j] * invPairs) / pooledVar;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(counts);
                    ArrayPool<double>.Shared.Return(classMeans);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _distanceContributions = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = scores[bIdx].CompareTo(scores[aIdx]);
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
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(uniqueBuf);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(sumSq);
            ArrayPool<double>.Shared.Return(scores);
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
            throw new InvalidOperationException("MahalanobisDistanceSelector has not been fitted.");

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
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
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
        throw new NotSupportedException("MahalanobisDistanceSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MahalanobisDistanceSelector has not been fitted.");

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
