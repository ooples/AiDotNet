using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Relief;

/// <summary>
/// Relief algorithm for instance-based feature weighting.
/// </summary>
/// <remarks>
/// <para>
/// Relief estimates feature quality by sampling instances and comparing
/// to nearest hits (same class) and misses (different class). Features
/// differentiating classes get higher weights.
/// </para>
/// <para><b>For Beginners:</b> For each sample, Relief looks at its nearest
/// neighbor from the same class (hit) and different class (miss). Good features
/// should be similar to hits and different from misses. This builds up a score
/// for each feature.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Relief<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly int? _randomState;

    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public Relief(
        int nFeaturesToSelect = 10,
        int nIterations = -1,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "Relief requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int m = _nIterations > 0 ? Math.Min(_nIterations, n) : n;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p, m, random);
            IsFitted = true;
            return;
        }

        // Features scaled to [0, 1] by their range; a constant feature never differs between instances
        var scaled = FeatureScoringTensorOps.RangeScaled(FilterStatisticTensorOps.AsTensor(data));
        var classOneHot = StatisticalTestHelper.ClassOneHot(target, out _);

        // Sample m instances (without replacement), in the same random order as before
        var sampleIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(m).ToArray();

        // W += (diff(nearest miss) - diff(nearest hit)) / m under the Euclidean distance, for the instances that have
        // both; the instance itself is no neighbour
        var weights = FeatureScoringTensorOps.ReliefWeights(scaled, classOneHot, sampleIndices, 2.0, m);
        _featureWeights = weights.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(weights, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p, int m, Random random)
    {
        bool isDouble = typeof(T) == typeof(double);
        var sampleIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(m).ToArray();

        double[] classVal = ArrayPool<double>.Shared.Rent(n);
        double[] scaled = ArrayPool<double>.Shared.Rent(n * p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                    classVal[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                    classVal[i] = Unsafe.Add(ref yRef, i);
            }

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int f = 0; f < p; f++)
            {
                double minVal = double.PositiveInfinity;
                double maxVal = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }

                double scale = 1.0;
                double range = maxVal - minVal;
                if (double.IsInfinity(range))
                {
                    scale = 0.5;
                    minVal *= 0.5;
                    maxVal *= 0.5;
                    range = maxVal - minVal;
                }
                if (range > 1e-10)
                {
                    if (isDouble)
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                        for (int i = 0; i < n; i++)
                            scaled[i * p + f] = (Unsafe.Add(ref xRef, i * p + f) * scale - minVal) / range;
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                        for (int i = 0; i < n; i++)
                            scaled[i * p + f] = (Unsafe.Add(ref xRef, i * p + f) * scale - minVal) / range;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                        scaled[i * p + f] = 0.0;
                }
            }

            Array.Clear(weights, 0, p);

            if (m > 0)
            {
                for (int sIdx = 0; sIdx < m; sIdx++)
                {
                    int s = sampleIndices[sIdx];
                    double sClass = classVal[s];
                    int sOff = s * p;

                    int bestHit = -1;
                    double bestHitDist = double.PositiveInfinity;
                    int bestMiss = -1;
                    double bestMissDist = double.PositiveInfinity;

                    for (int j = 0; j < n; j++)
                    {
                        if (j == s)
                            continue;

                        int jOff = j * p;
                        double distSq = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double d = scaled[sOff + f] - scaled[jOff + f];
                            distSq += d * d;
                        }

                        if (classVal[j] == sClass)
                        {
                            if (distSq < bestHitDist)
                            {
                                bestHitDist = distSq;
                                bestHit = j;
                            }
                        }
                        else
                        {
                            if (distSq < bestMissDist)
                            {
                                bestMissDist = distSq;
                                bestMiss = j;
                            }
                        }
                    }

                    if (bestHit >= 0 && bestMiss >= 0)
                    {
                        int hitOff = bestHit * p;
                        int missOff = bestMiss * p;
                        for (int f = 0; f < p; f++)
                        {
                            double sv = scaled[sOff + f];
                            weights[f] += Math.Abs(sv - scaled[missOff + f]) - Math.Abs(sv - scaled[hitOff + f]);
                        }
                    }
                }

                double invM = 1.0 / m;
                for (int f = 0; f < p; f++)
                    weights[f] *= invM;
            }

            var weightVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double wDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(weightVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref wDst, f) = weights[f];
            }
            else
            {
                ref float wDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(weightVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref wDst, f) = (float)weights[f];
            }
            _featureWeights = weightVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int f = 0; f < p; f++)
                order[f] = f;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? weights[a] : (float)weights[a];
                double vb = isDouble ? weights[b] : (float)weights[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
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
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(scaled);
            ArrayPool<double>.Shared.Return(classVal);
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
            throw new InvalidOperationException("Relief has not been fitted.");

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
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[c]} is out of range [0, {cols}).");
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

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("Relief does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("Relief has not been fitted.");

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
