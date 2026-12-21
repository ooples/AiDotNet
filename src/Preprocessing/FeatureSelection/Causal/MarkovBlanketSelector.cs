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

namespace AiDotNet.Preprocessing.FeatureSelection.Causal;

/// <summary>
/// Markov Blanket Feature Selection for finding causal features.
/// </summary>
/// <remarks>
/// <para>
/// Identifies the Markov blanket of the target variable - the minimal set of
/// features that makes the target conditionally independent of all other
/// features. These features are the most relevant for prediction.
/// </para>
/// <para><b>For Beginners:</b> Imagine the target variable has a "blanket" of
/// features around it that shields it from all other features. If you know
/// the blanket features, knowing any other feature doesn't help predict the
/// target. This method finds that protective blanket of features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MarkovBlanketSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _maxFeatures;
    private readonly double _threshold;
    private readonly int _nBins;

    private Vector<T>? _relevanceScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int MaxFeatures => _maxFeatures;
    public Vector<T>? RelevanceScores => _relevanceScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MarkovBlanketSelector(
        int maxFeatures = 20,
        double threshold = 0.01,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (maxFeatures < 1)
            throw new ArgumentException("Max features must be at least 1.", nameof(maxFeatures));
        if (nBins < 1)
            throw new ArgumentException("nBins must be at least 1.", nameof(nBins));

        _maxFeatures = maxFeatures;
        _threshold = threshold;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MarkovBlanketSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Discretize data (one-hot bins per feature) and the target
        var engine = Engine;
        var xBins = PreprocessingTensorOps.RangeScaledBinOneHot(Tensor<T>.FromMatrix(data), _nBins);
        var yBins = PreprocessingTensorOps.RangeScaledBinOneHot(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins);

        // Mutual information with target for each feature
        var relevance = engine.Reshape(
            PreprocessingTensorOps.HistogramMutualInformation(xBins, yBins, _nBins, bits: false, logEpsilon: 0, clampAtZero: false),
            new[] { p });
        _relevanceScores = relevance.ToVector();

        // Grow-Shrink algorithm for Markov blanket
        var blanket = new HashSet<int>();
        var candidates = PreprocessingTensorOps.StableOrder(relevance, descending: true);
        T threshold = NumOps.FromDouble(_threshold);

        // Growing phase: add features that increase conditional MI
        foreach (int candidate in candidates)
        {
            if (blanket.Count >= _maxFeatures) break;

            if (PreprocessingTensorOps.IsAbove(ConditionalMutualInformation(xBins, yBins, candidate, blanket, n), threshold))
                blanket.Add(candidate);
        }

        // Shrinking phase: remove features that become redundant
        var blanketList = blanket.ToList();
        for (int i = blanketList.Count - 1; i >= 0; i--)
        {
            int feature = blanketList[i];
            var others = blanket.Where(f => f != feature).ToHashSet();

            if (!PreprocessingTensorOps.IsAbove(ConditionalMutualInformation(xBins, yBins, feature, others, n), threshold))
                blanket.Remove(feature);
        }

        _selectedIndices = blanket.OrderBy(x => x).ToArray();

        // If blanket is empty, select top features by MI
        if (_selectedIndices.Length == 0)
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(relevance, Math.Min(Math.Min(5, p), _maxFeatures));

        IsFitted = true;
    }

    private Tensor<T> FeatureBins(Tensor<T> bins, int feature) =>
        Engine.TensorSlice(bins, new[] { 0, feature * _nBins }, new[] { bins.Shape[0], _nBins });

    private T ConditionalMutualInformation(Tensor<T> xBins, Tensor<T> yBins, int feature, HashSet<int> conditionSet, int n)
    {
        var engine = Engine;
        var featureBins = FeatureBins(xBins, feature);
        var unconditioned = engine.Reshape(
            PreprocessingTensorOps.HistogramMutualInformation(featureBins, yBins, _nBins, bits: false, logEpsilon: 0, clampAtZero: false),
            new[] { 1 });
        if (conditionSet.Count == 0)
            return engine.TensorSum(unconditioned);

        // MI conditioned on each conditioning variable, averaged over the variables that have a group of more than 5 rows
        Tensor<T>? total = null;
        int condCount = 0;
        foreach (int condFeature in conditionSet)
        {
            var groupMI = GroupedMutualInformation(FeatureBins(xBins, condFeature), featureBins, yBins, n, out bool anyGroup);
            if (!anyGroup)
                continue;

            total = total is null ? groupMI : engine.TensorAdd(total, groupMI);
            condCount++;
        }

        return total is null
            ? engine.TensorSum(unconditioned)
            : NumOps.Divide(engine.TensorSum(total), NumOps.FromDouble(condCount));
    }

    /// <summary>
    /// The sum over groups g with more than 5 rows of MI_g(x; y) * |g| / n, where the groups are the values of
    /// the conditioning variable and MI_g uses the probabilities within the group. Returns a [1] tensor.
    /// </summary>
    /// <remarks>
    /// The bin counts and the MI are computed in double (exact counts up to 2^53) and only the result is converted
    /// to T: a 0/1 count summed in a narrow T such as Half stops growing at 2048, as in
    /// <see cref="PreprocessingTensorOps.HistogramMutualInformation{T}"/>.
    /// </remarks>
    private Tensor<T> GroupedMutualInformation(Tensor<T> groupBins, Tensor<T> featureBins, Tensor<T> yBins, int n, out bool anyGroup)
    {
        var engine = Engine;
        int b = _nBins;
        var cube = new[] { b, b, b };

        // joint[g, x, y] counts from the row-wise outer product of the group and feature one-hots
        var groupFeature = engine.TensorMultiply(
            engine.TensorBroadcastTo(engine.Reshape(groupBins.Cast<double>(), new[] { n, b, 1 }), new[] { n, b, b }),
            engine.TensorBroadcastTo(engine.Reshape(featureBins.Cast<double>(), new[] { n, 1, b }), new[] { n, b, b }));
        var joint = engine.Reshape(
            engine.TensorMatMul(engine.TensorTranspose(engine.Reshape(groupFeature, new[] { n, b * b })), yBins.Cast<double>()), cube);

        var groupSize = engine.ReduceSum(joint, new[] { 1, 2 }, true);   // [b, 1, 1]
        var xCounts = engine.ReduceSum(joint, new[] { 2 }, true);        // [b, b, 1]
        var yCounts = engine.ReduceSum(joint, new[] { 1 }, true);        // [b, 1, b]
        var size = engine.TensorBroadcastTo(groupSize, cube);
        var pxy = engine.TensorDivide(joint, size);
        var px = engine.TensorDivide(engine.TensorBroadcastTo(xCounts, cube), size);
        var py = engine.TensorDivide(engine.TensorBroadcastTo(yCounts, cube), size);
        var terms = engine.TensorMultiply(pxy, engine.TensorLog(engine.TensorDivide(pxy, engine.TensorMultiply(px, py))));
        var cells = engine.TensorWhere(engine.TensorGreaterThan(joint, 0.0), terms, new Tensor<double>(cube));
        var miPerGroup = engine.ReduceSum(cells, new[] { 1, 2 }, false);  // [b]

        var sizes = engine.Reshape(groupSize, new[] { b });
        var large = engine.TensorGreaterThan(sizes, 5.0);
        anyGroup = PreprocessingTensorOps.CountNonZero(large) > 0;
        var weighted = engine.TensorMultiply(engine.TensorMultiply(miPerGroup, large), engine.TensorDivideScalar(sizes, (double)n));
        return engine.ReduceSum(engine.Reshape(weighted, new[] { 1, b }), new[] { 1 }, false).Cast<T>();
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
            throw new InvalidOperationException("MarkovBlanketSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int b = _nBins;
        int b2 = b * b;
        int b3 = b2 * b;
        int[] xBins = ArrayPool<int>.Shared.Rent(p * n);
        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] joint2 = ArrayPool<int>.Shared.Rent(b2);
        int[] xCnt = ArrayPool<int>.Shared.Rent(b);
        int[] yCnt = ArrayPool<int>.Shared.Rent(b);
        int[] joint3 = ArrayPool<int>.Shared.Rent(b3);
        int[] gCnt = ArrayPool<int>.Shared.Rent(b);
        int[] gxCnt = ArrayPool<int>.Shared.Rent(b2);
        int[] gyCnt = ArrayPool<int>.Shared.Rent(b2);
        double[] relevance = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double scaleBins = b - 1.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));

                double yMin = double.PositiveInfinity, yMax = double.NegativeInfinity;
                for (int r = 0; r < n; r++)
                {
                    double v = Unsafe.Add(ref tRef, r);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
                double yRange = yMax - yMin;
                if (yRange > 1e-10)
                {
                    for (int r = 0; r < n; r++)
                    {
                        int idx = (int)Math.Floor((Unsafe.Add(ref tRef, r) - yMin) / yRange * scaleBins);
                        yBins[r] = idx < 0 ? 0 : (idx >= b ? b - 1 : idx);
                    }
                }
                else
                {
                    Array.Clear(yBins, 0, n);
                }

                for (int j = 0; j < p; j++)
                {
                    double xMin = double.PositiveInfinity, xMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        if (v < xMin) xMin = v;
                        if (v > xMax) xMax = v;
                    }
                    int colOff = j * n;
                    double xRange = xMax - xMin;
                    if (xRange > 1e-10)
                    {
                        for (int r = 0; r < n; r++)
                        {
                            int idx = (int)Math.Floor((Unsafe.Add(ref dRef, r * p + j) - xMin) / xRange * scaleBins);
                            xBins[colOff + r] = idx < 0 ? 0 : (idx >= b ? b - 1 : idx);
                        }
                    }
                    else
                    {
                        Array.Clear(xBins, colOff, n);
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

                float yMin = float.PositiveInfinity, yMax = float.NegativeInfinity;
                for (int r = 0; r < n; r++)
                {
                    float v = Unsafe.Add(ref tRef, r);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
                float yRange = yMax - yMin;
                float scaleBinsF = (float)scaleBins;
                if (yRange > 1e-10f)
                {
                    for (int r = 0; r < n; r++)
                    {
                        float scaled = (Unsafe.Add(ref tRef, r) - yMin) / yRange * scaleBinsF;
                        int idx = (int)Math.Floor(scaled);
                        yBins[r] = idx < 0 ? 0 : (idx >= b ? b - 1 : idx);
                    }
                }
                else
                {
                    Array.Clear(yBins, 0, n);
                }

                for (int j = 0; j < p; j++)
                {
                    float xMin = float.PositiveInfinity, xMax = float.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        float v = Unsafe.Add(ref dRef, r * p + j);
                        if (v < xMin) xMin = v;
                        if (v > xMax) xMax = v;
                    }
                    int colOff = j * n;
                    float xRange = xMax - xMin;
                    if (xRange > 1e-10f)
                    {
                        for (int r = 0; r < n; r++)
                        {
                            float scaled = (Unsafe.Add(ref dRef, r * p + j) - xMin) / xRange * scaleBinsF;
                            int idx = (int)Math.Floor(scaled);
                            xBins[colOff + r] = idx < 0 ? 0 : (idx >= b ? b - 1 : idx);
                        }
                    }
                    else
                    {
                        Array.Clear(xBins, colOff, n);
                    }
                }
            }

            Array.Clear(yCnt, 0, b);
            for (int r = 0; r < n; r++) yCnt[yBins[r]]++;
            double invN = 1.0 / n;

            for (int j = 0; j < p; j++)
            {
                Array.Clear(joint2, 0, b2);
                Array.Clear(xCnt, 0, b);
                int colOff = j * n;
                for (int r = 0; r < n; r++)
                {
                    int xb = xBins[colOff + r];
                    int yb = yBins[r];
                    xCnt[xb]++;
                    joint2[xb * b + yb]++;
                }
                double mi = 0.0;
                for (int xb = 0; xb < b; xb++)
                {
                    if (xCnt[xb] == 0) continue;
                    double px = xCnt[xb] * invN;
                    int rowOff = xb * b;
                    for (int yb = 0; yb < b; yb++)
                    {
                        int cnt = joint2[rowOff + yb];
                        if (cnt > 0)
                        {
                            double pxy = cnt * invN;
                            double py = yCnt[yb] * invN;
                            mi += pxy * Math.Log(pxy / (px * py));
                        }
                    }
                }
                relevance[j] = mi;
                order[j] = j;
            }

            var relVec = new Vector<T>(p);
            var relSpan = relVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(relSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref rRef, j) = relevance[j];
            }
            else
            {
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(relSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref rRef, j) = (float)relevance[j];
            }
            _relevanceScores = relVec;

            Array.Sort(order, 0, p, Comparer<int>.Create((a, bb) =>
            {
                int cmp = relevance[bb].CompareTo(relevance[a]);
                return cmp != 0 ? cmp : a.CompareTo(bb);
            }));

            var blanket = new List<int>();
            // Growing phase
            for (int ci = 0; ci < p; ci++)
            {
                if (blanket.Count >= _maxFeatures) break;
                int cand = order[ci];
                double cmi = ComputeConditionalMICpuFast(
                    xBins, yBins, cand, blanket, -1, n, b, relevance[cand], joint3, gCnt, gxCnt, gyCnt);
                if (cmi > _threshold)
                    blanket.Add(cand);
            }

            // Shrinking phase
            for (int i = blanket.Count - 1; i >= 0; i--)
            {
                int feat = blanket[i];
                double cmi = ComputeConditionalMICpuFast(
                    xBins, yBins, feat, blanket, feat, n, b, relevance[feat], joint3, gCnt, gxCnt, gyCnt);
                if (!(cmi > _threshold))
                    blanket.RemoveAt(i);
            }

            if (blanket.Count > 0)
            {
                var selected = blanket.ToArray();
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                int take = Math.Min(Math.Min(5, p), _maxFeatures);
                var selected = new int[take];
                Array.Copy(order, selected, take);
                Array.Sort(selected);
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(xBins);
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(joint2);
            ArrayPool<int>.Shared.Return(xCnt);
            ArrayPool<int>.Shared.Return(yCnt);
            ArrayPool<int>.Shared.Return(joint3);
            ArrayPool<int>.Shared.Return(gCnt);
            ArrayPool<int>.Shared.Return(gxCnt);
            ArrayPool<int>.Shared.Return(gyCnt);
            ArrayPool<double>.Shared.Return(relevance);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static double ComputeConditionalMICpuFast(
        int[] xBins, int[] yBins, int feature, List<int> blanket, int skipFeature, int n, int b, double uncondMi,
        int[] joint3, int[] gCnt, int[] gxCnt, int[] gyCnt)
    {
        int condUsed = 0;
        double total = 0.0;
        int b2 = b * b;
        int b3 = b2 * b;
        int fOff = feature * n;
        double invN = 1.0 / n;

        for (int ci = 0; ci < blanket.Count; ci++)
        {
            int condFeat = blanket[ci];
            if (condFeat == skipFeature) continue;

            Array.Clear(joint3, 0, b3);
            Array.Clear(gCnt, 0, b);
            Array.Clear(gxCnt, 0, b2);
            Array.Clear(gyCnt, 0, b2);

            int gOff = condFeat * n;
            for (int r = 0; r < n; r++)
            {
                int gb = xBins[gOff + r];
                int xb = xBins[fOff + r];
                int yb = yBins[r];
                gCnt[gb]++;
                gxCnt[gb * b + xb]++;
                gyCnt[gb * b + yb]++;
                joint3[(gb * b + xb) * b + yb]++;
            }

            bool anyGroup = false;
            double weightedSum = 0.0;
            for (int gb = 0; gb < b; gb++)
            {
                int gs = gCnt[gb];
                if (gs <= 5) continue;
                anyGroup = true;
                double invGs = 1.0 / gs;
                double miG = 0.0;
                int gBase = gb * b;
                for (int xb = 0; xb < b; xb++)
                {
                    int xc = gxCnt[gBase + xb];
                    if (xc == 0) continue;
                    double px = xc * invGs;
                    int gxBase = (gBase + xb) * b;
                    for (int yb = 0; yb < b; yb++)
                    {
                        int c = joint3[gxBase + yb];
                        if (c > 0)
                        {
                            double pxy = c * invGs;
                            double py = gyCnt[gBase + yb] * invGs;
                            miG += pxy * Math.Log(pxy / (px * py));
                        }
                    }
                }
                weightedSum += miG * (gs * invN);
            }

            if (anyGroup)
            {
                total += weightedSum;
                condUsed++;
            }
        }

        return condUsed == 0 ? uncondMi : total / condUsed;
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MarkovBlanketSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MarkovBlanketSelector has not been fitted.");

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
