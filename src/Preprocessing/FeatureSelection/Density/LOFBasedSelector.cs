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

namespace AiDotNet.Preprocessing.FeatureSelection.Density;

/// <summary>
/// Local Outlier Factor (LOF) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Local Outlier Factor concept to select features that best preserve
/// local density structure, helping maintain meaningful neighborhoods.
/// </para>
/// <para><b>For Beginners:</b> LOF measures how "outlying" each point is compared
/// to its neighbors. This selector chooses features that help distinguish normal
/// points from outliers, preserving the local density patterns in your data.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LOFBasedSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;

    private Vector<T>? _lofContributions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public Vector<T>? LOFContributions => _lofContributions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LOFBasedSelector(
        int nFeaturesToSelect = 10,
        int nNeighbors = 20,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 1 && p > 0 && Math.Min(_nNeighbors, n - 1) > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);

        int k = Math.Min(_nNeighbors, n - 1);

        // Compute LOF scores using all features
        var lofVarianceAll = ComputeVariance(ComputeLOF(X, n, k));

        // For each feature, compute LOF without it and measure change
        var contributions = new Tensor<T>[p];
        for (int excludeJ = 0; excludeJ < p; excludeJ++)
        {
            int excluded = excludeJ;
            var kept = Enumerable.Range(0, p).Where(j => j != excluded).ToArray();
            var XReduced = engine.TensorIndexSelect(X, new Tensor<int>(kept, new[] { kept.Length }), 1);

            var lofVarianceReduced = ComputeVariance(ComputeLOF(XReduced, n, k));

            // Feature importance = how much LOF variance changes when removed
            contributions[excludeJ] = engine.TensorAbs(engine.TensorSubtract(lofVarianceAll, lofVarianceReduced));
        }

        var scores = p == 0 ? new Tensor<T>(new[] { 0 }) : engine.TensorConcatenate(contributions, 0);
        _lofContributions = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int k = Math.Min(_nNeighbors, n - 1);
        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        int nn = n * n;
        double[] fullSqDist = ArrayPool<double>.Shared.Rent(nn);
        double[] dist = ArrayPool<double>.Shared.Rent(nn);
        double[] rowBuf = ArrayPool<double>.Shared.Rent(n);
        int[] rowIdx = ArrayPool<int>.Shared.Rent(n);
        int[] nbrIdx = ArrayPool<int>.Shared.Rent(n * k);
        double[] kDist = ArrayPool<double>.Shared.Rent(n);
        double[] lrd = ArrayPool<double>.Shared.Rent(n);
        double[] lof = ArrayPool<double>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] contributions = ArrayPool<double>.Shared.Rent(p);

        try
        {
            // Precompute full pairwise squared distances once: O(n^2 * p)
            for (int i = 0; i < n; i++)
            {
                fullSqDist[i * n + i] = 0.0;
                dist[i * n + i] = 0.0;
                int rowI = i * p;
                for (int m = i + 1; m < n; m++)
                {
                    int rowM = m * p;
                    double sq = 0.0;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dData, rowI + j) - Unsafe.Add(ref dData, rowM + j);
                            sq += diff * diff;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref fData, rowI + j) - Unsafe.Add(ref fData, rowM + j);
                            sq += diff * diff;
                        }
                    }
                    fullSqDist[i * n + m] = sq;
                    fullSqDist[m * n + i] = sq;
                    double d = Math.Sqrt(sq);
                    dist[i * n + m] = d;
                    dist[m * n + i] = d;
                }
            }

            double lofVarAll = ComputeLofVarianceDirect(dist, n, k, rowBuf, rowIdx, nbrIdx, kDist, lrd, lof);

            // For each excluded feature j, subtract only (x[i,j] - x[m,j])^2 in O(n^2)
            for (int excludeJ = 0; excludeJ < p; excludeJ++)
            {
                if (p == 1)
                {
                    Array.Clear(dist, 0, nn);
                }
                else
                {
                    if (isDouble)
                    {
                        for (int i = 0; i < n; i++)
                            colBuf[i] = Unsafe.Add(ref dData, i * p + excludeJ);
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            colBuf[i] = Unsafe.Add(ref fData, i * p + excludeJ);
                    }

                    for (int i = 0; i < n; i++)
                    {
                        dist[i * n + i] = 0.0;
                        double ci = colBuf[i];
                        int offI = i * n;
                        for (int m = i + 1; m < n; m++)
                        {
                            double dj = ci - colBuf[m];
                            double dj2 = dj * dj;
                            double full = fullSqDist[offI + m];
                            double sq = full - dj2;
                            if (dj2 > 0.5 * full || double.IsInfinity(full))
                            {
                                sq = 0.0;
                                int rowI = i * p;
                                int rowM = m * p;
                                if (isDouble)
                                {
                                    for (int j = 0; j < p; j++)
                                    {
                                        if (j == excludeJ) continue;
                                        double diff = Unsafe.Add(ref dData, rowI + j) - Unsafe.Add(ref dData, rowM + j);
                                        sq += diff * diff;
                                    }
                                }
                                else
                                {
                                    for (int j = 0; j < p; j++)
                                    {
                                        if (j == excludeJ) continue;
                                        double diff = Unsafe.Add(ref fData, rowI + j) - Unsafe.Add(ref fData, rowM + j);
                                        sq += diff * diff;
                                    }
                                }
                            }
                            double d = sq > 0.0 ? Math.Sqrt(sq) : 0.0;
                            dist[offI + m] = d;
                            dist[m * n + i] = d;
                        }
                    }
                }

                double lofVarReduced = ComputeLofVarianceDirect(dist, n, k, rowBuf, rowIdx, nbrIdx, kDist, lrd, lof);
                contributions[excludeJ] = Math.Abs(lofVarAll - lofVarReduced);
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = contributions[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)contributions[j];
            }
            _lofContributions = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = contributions[bIdx].CompareTo(contributions[aIdx]);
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
            ArrayPool<double>.Shared.Return(fullSqDist);
            ArrayPool<double>.Shared.Return(dist);
            ArrayPool<double>.Shared.Return(rowBuf);
            ArrayPool<int>.Shared.Return(rowIdx);
            ArrayPool<int>.Shared.Return(nbrIdx);
            ArrayPool<double>.Shared.Return(kDist);
            ArrayPool<double>.Shared.Return(lrd);
            ArrayPool<double>.Shared.Return(lof);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(contributions);
        }
    }

    private static double ComputeLofVarianceDirect(
        double[] dist,
        int n,
        int k,
        double[] rowBuf,
        int[] rowIdx,
        int[] nbrIdx,
        double[] kDist,
        double[] lrd,
        double[] lof)
    {
        var idxComparer = Comparer<int>.Create((aIdx, bIdx) =>
        {
            int cmp = rowBuf[aIdx].CompareTo(rowBuf[bIdx]);
            return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
        });

        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            for (int m = 0; m < n; m++)
            {
                rowBuf[m] = (m == i) ? double.MaxValue : dist[rowOff + m];
                rowIdx[m] = m;
            }
            Array.Sort(rowIdx, 0, n, idxComparer);

            int nOff = i * k;
            for (int r = 0; r < k; r++)
                nbrIdx[nOff + r] = rowIdx[r];
            kDist[i] = dist[rowOff + rowIdx[k - 1]];
        }

        double kDouble = k;
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            int nOff = i * k;
            double reachSum = 0.0;
            for (int r = 0; r < k; r++)
            {
                int nb = nbrIdx[nOff + r];
                double d = dist[rowOff + nb];
                double kd = kDist[nb];
                reachSum += kd > d ? kd : d;
            }
            lrd[i] = kDouble / (reachSum + 1e-10);
        }

        double lofSum = 0.0;
        double invK = 1.0 / k;
        for (int i = 0; i < n; i++)
        {
            int nOff = i * k;
            double nbrLrdSum = 0.0;
            for (int r = 0; r < k; r++)
                nbrLrdSum += lrd[nbrIdx[nOff + r]];
            double val = (nbrLrdSum / (lrd[i] + 1e-10)) * invK;
            lof[i] = val;
            lofSum += val;
        }

        double mean = lofSum / n;
        double varSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double diff = lof[i] - mean;
            varSum += diff * diff;
        }
        return varSum / n;
    }

    private Tensor<T> ComputeLOF(Tensor<T> X, int n, int k)
    {
        var engine = Engine;

        // Compute distance matrix
        var distances = X.Shape[1] == 0
            ? new Tensor<T>(new[] { n, n })
            : engine.TensorSqrt(FeatureScoringTensorOps.SquaredDistances(X, X));

        // Find k-nearest neighbors (closest first, lower index among ties) and k-distance
        var maxed = engine.TensorWhere(engine.TensorEye<T>(n),
            PreprocessingTensorOps.Filled(new[] { n, n }, NumOps.MaxValue), distances);
        var neighborFlags = new int[n * n];
        var kthNeighbor = new int[n];
        for (int i = 0; i < n; i++)
        {
            var order = PreprocessingTensorOps.StableOrder(PreprocessingTensorOps.RowVector(maxed, i), descending: false);
            for (int r = 0; r < k; r++)
                neighborFlags[i * n + order[r]] = 1;
            kthNeighbor[i] = i * n + order[k - 1];
        }

        var neighbors = new Tensor<int>(neighborFlags, new[] { n, n }).Cast<T>();
        var kDistances = engine.TensorIndexSelect(
            engine.Reshape(distances, new[] { n * n }), new Tensor<int>(kthNeighbor, new[] { n }), 0);

        // Compute reachability distances: max(k-distance of j, d(i, j))
        var reachDist = engine.TensorMax(
            engine.TensorBroadcastTo(engine.Reshape(kDistances, new[] { 1, n }), new[] { n, n }), distances);

        // Compute local reachability density (LRD)
        T kScalar = NumOps.FromDouble(k);
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var reachSums = engine.ReduceSum(engine.TensorMultiply(neighbors, reachDist), new[] { 1 }, false);
        var lrd = engine.TensorDivide(
            PreprocessingTensorOps.Filled(new[] { n }, kScalar), engine.TensorAddScalar(reachSums, epsilon));

        // Compute LOF
        var neighborLrd = engine.Reshape(engine.TensorMatMul(neighbors, engine.Reshape(lrd, new[] { n, 1 })), new[] { n });
        return engine.TensorDivideScalar(engine.TensorDivide(neighborLrd, engine.TensorAddScalar(lrd, epsilon)), kScalar);
    }

    private Tensor<T> ComputeVariance(Tensor<T> values)
    {
        var engine = Engine;
        var deviations = engine.TensorSubtract(values, engine.TensorBroadcastTo(
            engine.ReduceMean(values, new[] { 0 }, true), values.Shape.ToArray()));
        return engine.ReduceMean(engine.TensorSquare(deviations), new[] { 0 }, true);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LOFBasedSelector has not been fitted.");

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
        throw new NotSupportedException("LOFBasedSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LOFBasedSelector has not been fitted.");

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
