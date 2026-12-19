using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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
/// RReliefF algorithm for regression problems.
/// </summary>
/// <remarks>
/// <para>
/// RReliefF extends ReliefF to handle continuous targets (regression), following Robnik-Sikonja and
/// Kononenko (1997): over the k nearest neighbours of each sampled instance it accumulates the probability of a
/// different target (N_dC), of a different feature value (N_dA) and of both (N_dC&amp;dA), every neighbour having the
/// same influence 1/k, and weights each feature by
/// <c>W = N_dC&amp;dA / N_dC - (N_dA - N_dC&amp;dA) / (m - N_dC)</c>.
/// </para>
/// <para><b>For Beginners:</b> Standard Relief uses class labels (hit/miss).
/// RReliefF works with numeric targets by weighting neighbors based on
/// how similar their target values are to the sample's target.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RReliefF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    // The neighbour mass N_dC and the rest m - N_dC are treated as zero at or below this: then the matching term of
    // the weight update (Robnik-Sikonja and Kononenko 1997) has no evidence and contributes 0.
    private const double MassTolerance = 1e-10;

    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly int _nIterations;
    private readonly int? _randomState;

    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RReliefF(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        int nIterations = -1,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RReliefF requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;
        if (n > 1 && p > 0 && m > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p, m, random);
            IsFitted = true;
            return;
        }

        T infinity = NumOps.FromDouble(double.PositiveInfinity);

        // Features and target scaled to [0, 1] by their range (a constant one never differs)
        var scaled = FeatureScoringTensorOps.RangeScaled(FilterStatisticTensorOps.AsTensor(data));
        var y = engine.Reshape(FeatureScoringTensorOps.RangeScaled(
            engine.Reshape(FilterStatisticTensorOps.AsTensor(target), new[] { n, 1 })), new[] { n });

        // Sample m instances, in the same random order as before
        var sampleIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(m).ToArray();
        int sampled = sampleIndices.Length;

        // N_dC = sum d diff(target), N_dA = sum d diff(A), N_dC&dA = sum d diff(target) diff(A), summed over the
        // sampled instances one block of rows at a time (see RowBlocks)
        var nD = new Tensor<T>(new[] { 1 });
        var nDa = new Tensor<T>(new[] { p });
        var nDcDa = new Tensor<T>(new[] { p });
        T zero = NumOps.Zero;
        foreach (var block in FeatureScoringTensorOps.RowBlocks(sampleIndices, n))
        {
            var sampledRows = FeatureScoringTensorOps.Rows(scaled, block);
            var sampledY = FeatureScoringTensorOps.Entries(y, block);

            // k nearest neighbours by the sum of feature differences, the instance itself excluded
            var distance = FeatureScoringTensorOps.KeepOrFill(
                engine.TensorCDist(sampledRows, scaled, 1.0),
                PreprocessingTensorOps.OneMinus(FeatureScoringTensorOps.SelfMask<T>(block, n)), infinity);
            var neighbours = FeatureScoringTensorOps.NearestPerRow(distance, _nNeighbors);

            // every one of an instance's neighbours has the same influence d = 1 / (number of neighbours)
            var neighbourCount = new Tensor<T>(new[] { block.Length });
            foreach (var (_, found) in neighbours)
                neighbourCount = engine.TensorAdd(neighbourCount, found);

            foreach (var (index, found) in neighbours)
            {
                var influence = FilterStatisticTensorOps.GuardedDivide(found, neighbourCount, 0.0, zero);
                var yDiff = engine.TensorAbs(engine.TensorSubtract(sampledY, FeatureScoringTensorOps.Entries(y, index)));
                var featureDiff = FeatureScoringTensorOps.NeighbourDifference(sampledRows, scaled, index);
                nD = engine.TensorAdd(nD, engine.ReduceSum(engine.TensorMultiply(influence, yDiff), new[] { 0 }, true));
                nDa = engine.TensorAdd(nDa, FeatureScoringTensorOps.WeightedRowSum(influence, featureDiff));
                nDcDa = engine.TensorAdd(nDcDa, FeatureScoringTensorOps.WeightedRowSum(
                    engine.TensorMultiply(influence, yDiff), featureDiff));
            }
        }

        // W[A] = N_dC&dA / N_dC - (N_dA - N_dC&dA) / (m - N_dC)  (Robnik-Sikonja and Kononenko 1997)
        var nDGrid = engine.TensorBroadcastTo(nD, new[] { p });
        var different = FilterStatisticTensorOps.GuardedDivide(nDcDa, nDGrid, MassTolerance, NumOps.Zero);
        var restMass = engine.TensorAddScalar(engine.TensorNegate(nDGrid), NumOps.FromDouble(sampled));
        var same = FilterStatisticTensorOps.GuardedDivide(engine.TensorSubtract(nDa, nDcDa), restMass, MassTolerance, NumOps.Zero);
        var weights = engine.TensorSubtract(different, same);
        _featureWeights = weights.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(weights, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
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
            throw new InvalidOperationException("RReliefF has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p, int m, Random random)
    {
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        double[] xNorm = ArrayPool<double>.Shared.Rent(n * p);
        double[] yNorm = ArrayPool<double>.Shared.Rent(n);
        int[] randKeys = ArrayPool<int>.Shared.Rent(n);
        int[] sampleOrder = ArrayPool<int>.Shared.Rent(n);
        double[] nDa = ArrayPool<double>.Shared.Rent(p);
        double[] nDcDa = ArrayPool<double>.Shared.Rent(p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        int k = Math.Min(_nNeighbors, n - 1);
        double[] neighDist = ArrayPool<double>.Shared.Rent(k);
        int[] neighIdx = ArrayPool<int>.Shared.Rent(k);

        try
        {
            var dataSpan = data.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = 0.0;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = 0.0;
                    }
                }
            }

            var ySpan = target.AsSpan();
            double yMin;
            double yMax;
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                yMin = Unsafe.Add(ref yRef, 0);
                yMax = yMin;
                for (int i = 1; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
                double yRange = yMax - yMin;
                if (yRange > tol)
                {
                    double invYRange = 1.0 / yRange;
                    for (int i = 0; i < n; i++)
                        yNorm[i] = (Unsafe.Add(ref yRef, i) - yMin) * invYRange;
                }
                else
                {
                    Array.Clear(yNorm, 0, n);
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                yMin = Unsafe.Add(ref yRef, 0);
                yMax = yMin;
                for (int i = 1; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
                double yRange = yMax - yMin;
                if (yRange > tol)
                {
                    double invYRange = 1.0 / yRange;
                    for (int i = 0; i < n; i++)
                        yNorm[i] = (Unsafe.Add(ref yRef, i) - yMin) * invYRange;
                }
                else
                {
                    Array.Clear(yNorm, 0, n);
                }
            }

            for (int i = 0; i < n; i++)
            {
                randKeys[i] = random.Next();
                sampleOrder[i] = i;
            }
            Array.Sort(sampleOrder, 0, n, Comparer<int>.Create((a, b) =>
            {
                int cmp = randKeys[a].CompareTo(randKeys[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            double nD = 0.0;
            Array.Clear(nDa, 0, p);
            Array.Clear(nDcDa, 0, p);
            double influence = 1.0 / k;

            for (int s = 0; s < m; s++)
            {
                int sIdx = sampleOrder[s];
                int sOff = sIdx * p;
                double sY = yNorm[sIdx];
                int found = 0;

                for (int j = 0; j < n; j++)
                {
                    if (j == sIdx) continue;
                    int jOff = j * p;
                    double l1 = 0.0;
                    for (int f = 0; f < p; f++)
                        l1 += Math.Abs(xNorm[sOff + f] - xNorm[jOff + f]);

                    if (found < k)
                    {
                        int pos = found;
                        while (pos > 0)
                        {
                            double prevD = neighDist[pos - 1];
                            int prevI = neighIdx[pos - 1];
                            if (l1 < prevD || (l1 == prevD && j < prevI))
                            {
                                neighDist[pos] = prevD;
                                neighIdx[pos] = prevI;
                                pos--;
                            }
                            else
                            {
                                break;
                            }
                        }
                        neighDist[pos] = l1;
                        neighIdx[pos] = j;
                        found++;
                    }
                    else
                    {
                        int last = k - 1;
                        if (l1 < neighDist[last] || (l1 == neighDist[last] && j < neighIdx[last]))
                        {
                            int pos = last;
                            while (pos > 0)
                            {
                                double prevD = neighDist[pos - 1];
                                int prevI = neighIdx[pos - 1];
                                if (l1 < prevD || (l1 == prevD && j < prevI))
                                {
                                    neighDist[pos] = prevD;
                                    neighIdx[pos] = prevI;
                                    pos--;
                                }
                                else
                                {
                                    break;
                                }
                            }
                            neighDist[pos] = l1;
                            neighIdx[pos] = j;
                        }
                    }
                }

                for (int ni = 0; ni < found; ni++)
                {
                    int nb = neighIdx[ni];
                    int nbOff = nb * p;
                    double yDiff = Math.Abs(sY - yNorm[nb]);
                    double wy = influence * yDiff;
                    nD += wy;
                    for (int f = 0; f < p; f++)
                    {
                        double fDiff = Math.Abs(xNorm[sOff + f] - xNorm[nbOff + f]);
                        nDa[f] += influence * fDiff;
                        nDcDa[f] += wy * fDiff;
                    }
                }
            }

            double restMass = m - nD;
            bool hasNd = nD > MassTolerance;
            bool hasRest = restMass > MassTolerance;
            double invNd = hasNd ? 1.0 / nD : 0.0;
            double invRest = hasRest ? 1.0 / restMass : 0.0;

            for (int f = 0; f < p; f++)
            {
                double diffTerm = hasNd ? nDcDa[f] * invNd : 0.0;
                double sameTerm = hasRest ? (nDa[f] - nDcDa[f]) * invRest : 0.0;
                weights[f] = diffTerm - sameTerm;
            }

            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref wRef, f) = weights[f];
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref wRef, f) = (float)weights[f];
            }

            _featureWeights = wVec;
            _selectedIndices = SelectTopKIndicesSorted(weights, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xNorm);
            ArrayPool<double>.Shared.Return(yNorm);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(sampleOrder);
            ArrayPool<double>.Shared.Return(nDa);
            ArrayPool<double>.Shared.Return(nDcDa);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(neighDist);
            ArrayPool<int>.Shared.Return(neighIdx);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("RReliefF does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RReliefF has not been fitted.");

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
