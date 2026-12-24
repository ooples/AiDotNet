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

namespace AiDotNet.Preprocessing.FeatureSelection.Texture;

/// <summary>
/// Haralick Texture Features based Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their texture characteristics computed from
/// co-occurrence statistics, useful for image-derived or spatial data features.
/// </para>
/// <para><b>For Beginners:</b> Haralick features describe patterns like contrast,
/// homogeneity, and correlation in data. This selector identifies features
/// with strong textural patterns that often indicate meaningful structure.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HaralickSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nLevels;

    private Vector<T>? _textureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NLevels => _nLevels;
    public Vector<T>? TextureScores => _textureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HaralickSelector(
        int nFeaturesToSelect = 10,
        int nLevels = 16,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nLevels = nLevels;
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
            n > 0 &&
            p > 0 &&
            _nLevels > 0)
        {
            FitCpuDirect(data, n, p);
            IsFitted = true;
            return;
        }

        var x = Tensor<T>.FromMatrix(data);
        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (n > 0 && p > 0)
        {
            // Entropy (bits) of the equal-width level histogram; constant columns contribute 0
            var levels = PreprocessingTensorOps.EqualWidthBinOneHot(x, _nLevels, out var varying);
            var counts = engine.TensorTranspose(
                engine.Reshape(engine.ReduceSum(levels, new[] { 0 }, false), new[] { p, _nLevels }));
            var entropy = engine.TensorMultiply(SelectorTensorOps.ColumnEntropyBits(counts, 0, 0), varying);
            scores = entropy;

            if (n >= 2)
            {
                // Contrast (mean squared step) and homogeneity (mean 1 / (1 + |step|)) between consecutive rows
                var steps = engine.TensorDiff(x, 1, 0);
                var contrast = engine.TensorDivideScalar(
                    SelectorTensorOps.ColumnSumOfSquares(steps), NumOps.FromDouble(n - 1));
                var similarity = engine.TensorDivide(
                    PreprocessingTensorOps.Filled(new[] { n - 1, p }, NumOps.One),
                    engine.TensorAddScalar(engine.TensorAbs(steps), NumOps.One));
                var homogeneity = engine.TensorDivideScalar(
                    engine.ReduceSum(similarity, new[] { 0 }, false), NumOps.FromDouble(n - 1));
                scores = engine.TensorAdd(engine.TensorAdd(contrast, homogeneity), entropy);
            }
        }

        _textureScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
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
            throw new InvalidOperationException("HaralickSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p)
    {
        var colVals = ArrayPool<double>.Shared.Rent(n);
        var counts = ArrayPool<int>.Shared.Rent(_nLevels);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var dataSpan = data.AsSpan();
            double invN = 1.0 / n;
            double invLn2 = 1.0 / Math.Log(2.0);
            int maxBin = _nLevels - 1;

            for (int j = 0; j < p; j++)
            {
                double min = double.PositiveInfinity;
                double max = double.NegativeInfinity;
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        colVals[i] = v;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        colVals[i] = v;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                }

                double entropy = 0.0;
                double range = max - min;
                if (range >= 1e-10)
                {
                    Array.Clear(counts, 0, _nLevels);
                    double width = range / _nLevels + 1e-10;
                    for (int i = 0; i < n; i++)
                    {
                        int b = (int)Math.Floor((colVals[i] - min) / width);
                        if (b > maxBin) b = maxBin;
                        else if (b < 0) b = 0;
                        counts[b]++;
                    }

                    for (int b = 0; b < _nLevels; b++)
                    {
                        int c = counts[b];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            entropy -= prob * (Math.Log(prob) * invLn2);
                        }
                    }
                }

                double totalScore = entropy;
                if (n >= 2)
                {
                    double contrastSum = 0.0;
                    double homSum = 0.0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double diff = colVals[i + 1] - colVals[i];
                        contrastSum += diff * diff;
                        homSum += 1.0 / (1.0 + Math.Abs(diff));
                    }
                    double invSteps = 1.0 / (n - 1);
                    totalScore += (contrastSum + homSum) * invSteps;
                }

                scores[j] = totalScore;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref outRef, j) = scores[j];
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float s = (float)scores[j];
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }

            _textureScores = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(counts);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] TopKIndicesSortedDirect(double[] scores, int p, int k)
    {
        if (k <= 0 || p <= 0)
            return Array.Empty<int>();
        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heapVal = ArrayPool<double>.Shared.Rent(k);
        var heapIdx = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < k; i++)
            {
                double v = scores[i];
                int pos = i;
                while (pos > 0)
                {
                    int parent = (pos - 1) >> 1;
                    double pv = heapVal[parent];
                    int pi = heapIdx[parent];
                    if (pv < v || (pv == v && pi > i))
                        break;
                    heapVal[pos] = pv;
                    heapIdx[pos] = pi;
                    pos = parent;
                }
                heapVal[pos] = v;
                heapIdx[pos] = i;
            }

            for (int i = k; i < p; i++)
            {
                double v = scores[i];
                double rootV = heapVal[0];
                int rootI = heapIdx[0];
                if (v > rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int smallest = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] < heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            smallest = right;
                        double sv = heapVal[smallest];
                        int si = heapIdx[smallest];
                        if (v < sv || (v == sv && i > si))
                            break;
                        heapVal[pos] = sv;
                        heapIdx[pos] = si;
                        pos = smallest;
                    }
                    heapVal[pos] = v;
                    heapIdx[pos] = i;
                }
            }

            var result = new int[k];
            Array.Copy(heapIdx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapVal);
            ArrayPool<int>.Shared.Return(heapIdx);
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
        throw new NotSupportedException("HaralickSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HaralickSelector has not been fitted.");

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
