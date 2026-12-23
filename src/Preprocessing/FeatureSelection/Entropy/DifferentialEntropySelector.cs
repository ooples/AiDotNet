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

namespace AiDotNet.Preprocessing.FeatureSelection.Entropy;

/// <summary>
/// Differential Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their differential (continuous) entropy,
/// estimated using nearest-neighbor methods.
/// </para>
/// <para><b>For Beginners:</b> Differential entropy measures uncertainty in
/// continuous distributions. Unlike discrete entropy, it can be negative.
/// Features with higher differential entropy contain more unpredictable
/// information, which may indicate useful variability.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DifferentialEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _kNeighbors;

    private Vector<T>? _entropyValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int KNeighbors => _kNeighbors;
    public Vector<T>? EntropyValues => _entropyValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DifferentialEntropySelector(
        int nFeaturesToSelect = 10,
        int kNeighbors = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (kNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(kNeighbors));

        _nFeaturesToSelect = nFeaturesToSelect;
        _kNeighbors = kNeighbors;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n <= _kNeighbors)
            throw new ArgumentException($"Number of samples ({n}) must be greater than k ({_kNeighbors}).");

        if (p > 0 &&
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

        // Kozachenko-Leonenko estimator for 1D differential entropy
        // H = log(n-1) - digamma(k) + log(2) + (1/n) * sum(log(2 * epsilon_i))
        T offset = NumOps.FromDouble(Math.Log(n - 1) - Digamma(_kNeighbors));
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        T two = NumOps.FromDouble(2);
        // Each point's distances are taken against the whole column in bounded row blocks ([rows, n], not [n, n]:
        // 800 MB of doubles for 10,000 rows). A point's own distance 0 is the smallest of its row, so the k-th
        // nearest other point is the k-th entry after it in the sorted row (index k), duplicates included.
        int blockRows = Math.Max(1, DistanceBlockElements / n);
        var entropies = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            // k-th nearest neighbour distance of every point (itself excluded), at least 1e-10
            var col = PreprocessingTensorOps.ColumnVector(X, j);
            var colRow = engine.Reshape(col, new[] { 1, n });
            var kthDistances = new List<Tensor<T>>();
            for (int start = 0; start < n; start += blockRows)
            {
                int rows = Math.Min(blockRows, n - start);
                var shape = new[] { rows, n };
                var block = engine.TensorSlice(col, new[] { start }, new[] { rows });
                var distances = engine.TensorAbs(engine.TensorSubtract(
                    engine.TensorBroadcastTo(engine.Reshape(block, new[] { rows, 1 }), shape),
                    engine.TensorBroadcastTo(colRow, shape)));
                var sorted = engine.TensorSort(distances, 1, false).Item1;
                kthDistances.Add(engine.TensorSlice(sorted, new[] { 0, _kNeighbors }, new[] { rows, 1 }));
            }

            var kth = kthDistances.Count == 1 ? kthDistances[0] : engine.TensorConcatenate(kthDistances.ToArray(), 0);
            var epsilon = engine.TensorMax(kth, floor);

            entropies[j] = engine.TensorAddScalar(
                engine.ReduceMean(engine.TensorLog(engine.TensorMultiplyScalar(epsilon, two)), new[] { 0 }, false), offset);
        }

        var entropyValues = engine.Reshape(p == 0 ? new Tensor<T>(new[] { 0 }) : engine.TensorConcatenate(entropies, 0), new[] { p });
        _entropyValues = entropyValues.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(entropyValues, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int k = _kNeighbors;
        double offset = Math.Log(n - 1) - Digamma(k);
        double invN = 1.0 / n;

        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] col = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            // Exact O(n log n + n * k) 1-D Kozachenko-Leonenko k-th nearest neighbor via sorted two-pointer scan
            for (int j = 0; j < p; j++)
            {
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                        col[i] = Unsafe.Add(ref dData, i * p + j);
                }
                else
                {
                    for (int i = 0; i < n; i++)
                        col[i] = Unsafe.Add(ref fData, i * p + j);
                }

                Array.Sort(col, 0, n);

                double logSum = 0.0;
                for (int pos = 0; pos < n; pos++)
                {
                    double x = col[pos];
                    int lo = pos - 1;
                    int hi = pos + 1;
                    double kthDist = 0.0;
                    for (int step = 0; step < k; step++)
                    {
                        if (lo < 0)
                        {
                            kthDist = col[hi++] - x;
                        }
                        else if (hi >= n)
                        {
                            kthDist = x - col[lo--];
                        }
                        else
                        {
                            double dl = x - col[lo];
                            double dh = col[hi] - x;
                            if (dl <= dh)
                            {
                                kthDist = dl;
                                lo--;
                            }
                            else
                            {
                                kthDist = dh;
                                hi++;
                            }
                        }
                    }

                    if (kthDist < 1e-10) kthDist = 1e-10;
                    logSum += Math.Log(2.0 * kthDist);
                }

                scores[j] = logSum * invN + offset;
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
            _entropyValues = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = isDouble
                        ? scores[bIdx].CompareTo(scores[aIdx])
                        : ((float)scores[bIdx]).CompareTo((float)scores[aIdx]);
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
            ArrayPool<double>.Shared.Return(col);
            ArrayPool<double>.Shared.Return(scores);
        }
    }
    // Upper bound on the elements of one block of points against the whole column ([rows, n]).
    private const int DistanceBlockElements = 1 << 22;

    private double Digamma(int k)
    {
        // Approximation of digamma function for positive integers
        // psi(k) = -gamma + sum(1/i for i in 1..k-1) where gamma ≈ 0.5772
        if (k == 1) return -0.5772156649;
        double result = -0.5772156649;
        for (int i = 1; i < k; i++)
            result += 1.0 / i;
        return result;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DifferentialEntropySelector has not been fitted.");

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
        throw new NotSupportedException("DifferentialEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DifferentialEntropySelector has not been fitted.");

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
