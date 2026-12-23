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

namespace AiDotNet.Preprocessing.FeatureSelection.Boundary;

/// <summary>
/// Margin based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the margin they create between classes,
/// preferring features with larger class separation margins.
/// </para>
/// <para><b>For Beginners:</b> The margin is the distance between classes.
/// Features with larger margins make it easier to separate classes with
/// more confidence, similar to how SVM maximizes margins.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MarginSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _marginScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MarginScores => _marginScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MarginSelector(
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
            "MarginSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var X = Tensor<T>.FromMatrix(data);
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);

        // Half and BFloat16 are scored in float and the scores cast back once: squaring centred values past 256
        // overflows Half, which made the standard deviation inf and collapsed the standardized column to 0
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            var wideScores = ComputeMarginScores(X.Cast<float>(), classIndex, classes.Length);
            _marginScores = wideScores.Cast<T>().ToVector();
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(wideScores, numToSelect);
        }
        else
        {
            var scores = ComputeMarginScores(X, classIndex, classes.Length);
            _marginScores = scores.ToVector();
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);
        }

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
        double[] mean = ArrayPool<double>.Shared.Rent(p);
        double[] std = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(mean, 0, p);
            Array.Clear(std, 0, p);
            Array.Clear(scores, 0, p);

            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
                int rowOff = i * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                        mean[j] += Unsafe.Add(ref dData, rowOff + j);
                }
                else
                {
                    for (int j = 0; j < p; j++)
                        mean[j] += Unsafe.Add(ref fData, rowOff + j);
                }
            }

            Array.Sort(uniqueBuf, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || uniqueBuf[i] != uniqueBuf[i - 1])
                    uniqueBuf[k++] = uniqueBuf[i];
            }
            for (int i = 0; i < n; i++)
                classIndex[i] = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]);

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
                mean[j] *= invN;

            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref dData, rowOff + j) - mean[j];
                        std[j] += diff * diff;
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref fData, rowOff + j) - mean[j];
                        std[j] += diff * diff;
                    }
                }
            }
            for (int j = 0; j < p; j++)
                std[j] = Math.Sqrt(std[j] * invN);

            if (k >= 2)
            {
                double[] classMin = ArrayPool<double>.Shared.Rent(k * p);
                double[] classMax = ArrayPool<double>.Shared.Rent(k * p);
                try
                {
                    for (int idx = 0; idx < k * p; idx++)
                    {
                        classMin[idx] = double.PositiveInfinity;
                        classMax[idx] = double.NegativeInfinity;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int rowOff = i * p;
                        if (isDouble)
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double raw = Unsafe.Add(ref dData, rowOff + j);
                                double v = std[j] > 1e-10 ? (raw - mean[j]) / std[j] : raw;
                                if (v < classMin[cOff + j]) classMin[cOff + j] = v;
                                if (v > classMax[cOff + j]) classMax[cOff + j] = v;
                            }
                        }
                        else
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double raw = Unsafe.Add(ref fData, rowOff + j);
                                double v = std[j] > 1e-10 ? (raw - mean[j]) / std[j] : raw;
                                if (v < classMin[cOff + j]) classMin[cOff + j] = v;
                                if (v > classMax[cOff + j]) classMax[cOff + j] = v;
                            }
                        }
                    }

                    int pairs = 0;
                    for (int ci = 0; ci < k; ci++)
                    {
                        int off1 = ci * p;
                        for (int cj = ci + 1; cj < k; cj++)
                        {
                            int off2 = cj * p;
                            for (int j = 0; j < p; j++)
                            {
                                double min1 = classMin[off1 + j];
                                double max1 = classMax[off1 + j];
                                double min2 = classMin[off2 + j];
                                double max2 = classMax[off2 + j];

                                double g1 = min2 - max1;
                                double g2 = min1 - max2;
                                double gap = g1 > g2 ? g1 : g2;
                                if (gap < 0.0) gap = 0.0;

                                double margin;
                                if (gap == 0.0)
                                {
                                    double overlap = (max1 < max2 ? max1 : max2) - (min1 > min2 ? min1 : min2);
                                    margin = -overlap;
                                }
                                else
                                {
                                    margin = gap;
                                }

                                double avgSpread = 0.5 * ((max1 - min1) + (max2 - min2));
                                if (avgSpread > 1e-10)
                                    margin /= avgSpread;

                                scores[j] += margin;
                            }
                            pairs++;
                        }
                    }

                    if (pairs > 0)
                    {
                        double invPairs = 1.0 / pairs;
                        for (int j = 0; j < p; j++)
                            scores[j] *= invPairs;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(classMin);
                    ArrayPool<double>.Shared.Return(classMax);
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
            _marginScores = scoreVec;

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
            ArrayPool<double>.Shared.Return(mean);
            ArrayPool<double>.Shared.Return(std);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    /// <summary>
    /// The mean normalized margin between the per-class ranges of every standardized column of <paramref name="X"/>
    /// ([n, p]) over all class pairs.
    /// </summary>
    private static Tensor<TC> ComputeMarginScores<TC>(Tensor<TC> X, int[] classIndex, int k)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int n = X.Shape[0];
        int p = X.Shape[1];
        var membership = engine.TensorTranspose(PreprocessingTensorOps.ClassOneHot<TC>(classIndex, k)); // [k, n]
        // Standardize each feature (population std); near-constant features stay as they are
        TC eps = PreprocessingTensorOps.Tolerance<TC>(1e-10);
        var mean = engine.ReduceMean(X, new[] { 0 }, true);
        var centered = engine.TensorSubtract(X, mean);
        var std = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered), new[] { 0 }, true));
        var standardized = engine.TensorWhere(
            engine.TensorBroadcastTo(engine.TensorGreaterThan(std, eps), new[] { n, p }),
            engine.TensorDivide(centered, std),
            X);

        // Per-class range of every feature
        var classMin = new Tensor<TC>[k];
        var classMax = new Tensor<TC>[k];
        for (int c = 0; c < k; c++)
            (classMin[c], classMax[c]) = PreprocessingTensorOps.MaskedColumnRange(
                standardized, PreprocessingTensorOps.RowVector(membership, c));

        // For each pair of classes, compute the margin between their ranges
        var totalMargin = new Tensor<TC>(new[] { p });
        var zeros = new Tensor<TC>(new[] { p });
        int pairs = 0;
        TC half = ops.FromDouble(0.5);
        for (int ci = 0; ci < k; ci++)
        {
            for (int cj = ci + 1; cj < k; cj++)
            {
                var min1 = classMin[ci];
                var max1 = classMax[ci];
                var min2 = classMin[cj];
                var max2 = classMax[cj];

                // Margin = gap between closest edges; overlapping ranges give the negative overlap
                var gap = engine.TensorMax(
                    engine.TensorMax(engine.TensorSubtract(min2, max1), engine.TensorSubtract(min1, max2)), zeros);
                var overlap = engine.TensorSubtract(engine.TensorMin(max1, max2), engine.TensorMax(min1, min2));
                var margin = engine.TensorWhere(engine.TensorEquals(gap, zeros), engine.TensorNegate(overlap), gap);

                // Normalize by average spread
                var avgSpread = engine.TensorMultiplyScalar(
                    engine.TensorAdd(engine.TensorSubtract(max1, min1), engine.TensorSubtract(max2, min2)), half);
                margin = engine.TensorWhere(engine.TensorGreaterThan(avgSpread, eps), engine.TensorDivide(margin, avgSpread), margin);

                totalMargin = engine.TensorAdd(totalMargin, margin);
                pairs++;
            }
        }

        return pairs > 0 ? engine.TensorDivideScalar(totalMargin, ops.FromDouble(pairs)) : zeros;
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
            throw new InvalidOperationException("MarginSelector has not been fitted.");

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
        throw new NotSupportedException("MarginSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MarginSelector has not been fitted.");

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
