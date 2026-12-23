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
/// Sample Entropy (SampEn) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their sample entropy, an improved version of
/// approximate entropy that is less biased for short time series.
/// </para>
/// <para><b>For Beginners:</b> Sample entropy is like approximate entropy but
/// doesn't count self-matches, making it more reliable for shorter sequences.
/// It measures unpredictability - low SampEn means regular, predictable patterns;
/// high SampEn means complex, chaotic behavior.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SampleEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _embeddingDimension;
    private readonly double _tolerance;

    private Vector<T>? _sampenValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int EmbeddingDimension => _embeddingDimension;
    public double Tolerance => _tolerance;
    public Vector<T>? SampEnValues => _sampenValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SampleEntropySelector(
        int nFeaturesToSelect = 10,
        int embeddingDimension = 2,
        double tolerance = 0.2,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (embeddingDimension < 1)
            throw new ArgumentException("Embedding dimension must be at least 1.", nameof(embeddingDimension));
        if (tolerance <= 0)
            throw new ArgumentException("Tolerance must be positive.", nameof(tolerance));

        _nFeaturesToSelect = nFeaturesToSelect;
        _embeddingDimension = embeddingDimension;
        _tolerance = tolerance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n < _embeddingDimension + 2)
            throw new ArgumentException($"Need at least {_embeddingDimension + 2} samples.");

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

        // Tolerance r = tolerance * population std per feature; features with r below 1e-10 score 0
        var tolerances = engine.TensorMultiplyScalar(FeatureScoringTensorOps.ColumnStd(X), NumOps.FromDouble(_tolerance));
        var degenerate = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            engine.TensorLessThan(tolerances, PreprocessingTensorOps.Tolerance<T>(1e-10))));

        // Richman and Moorman (2000): B and A count the matching pairs among the same n - m templates
        int templates = n - _embeddingDimension;
        var bCounts = new Tensor<double>[p];
        var aCounts = new Tensor<double>[p];
        for (int j = 0; j < p; j++)
        {
            if (degenerate.Contains(j))
            {
                bCounts[j] = new Tensor<double>(new[] { 1 });
                aCounts[j] = new Tensor<double>(new[] { 1 });
                continue;
            }

            var col = PreprocessingTensorOps.ColumnVector(X, j);
            var r = engine.TensorSlice(tolerances, new[] { j }, new[] { 1 });

            // Count matches for m and m+1 (excluding self-matches)
            bCounts[j] = CountMatches(col, _embeddingDimension, templates, r);
            aCounts[j] = CountMatches(col, _embeddingDimension + 1, templates, r);
        }

        // SampEn = -ln(A/B), 0 when either count is 0. The pair counts reach (n - m)^2 / 2, past Half's exact
        // integers (2048) and its maximum (65504), so they are counted in int and the ratio is taken in double.
        var shape = new[] { p };
        var b = p == 0 ? new Tensor<double>(shape) : engine.TensorConcatenate(bCounts, 0);
        var a = p == 0 ? new Tensor<double>(shape) : engine.TensorConcatenate(aCounts, 0);
        var defined = engine.TensorMultiply(engine.TensorGreaterThan(b, 0.0), engine.TensorGreaterThan(a, 0.0));
        var ones = PreprocessingTensorOps.Filled(shape, 1.0);
        var sampen = engine.TensorWhere(defined, engine.TensorNegate(engine.TensorLog(engine.TensorDivide(
            engine.TensorWhere(defined, a, ones), engine.TensorWhere(defined, b, ones)))), new Tensor<double>(shape)).Cast<T>();
        _sampenValues = sampen.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(sampen, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int m = _embeddingDimension;
        int templates = n - m;

        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] col = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;

            for (int j = 0; j < p; j++)
            {
                double mean = 0.0;
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        col[i] = v;
                        mean += v;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref fData, i * p + j);
                        col[i] = v;
                        mean += v;
                    }
                }
                mean *= invN;

                double varSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = col[i] - mean;
                    varSum += d * d;
                }
                double std = Math.Sqrt(varSum * invN);
                double r = isDouble ? std * _tolerance : (float)std * (float)_tolerance;

                if (r < 1e-10)
                {
                    scores[j] = 0.0;
                    continue;
                }

                long bCount = 0;
                long aCount = 0;
                for (int i = 0; i < templates; i++)
                {
                    for (int k = i + 1; k < templates; k++)
                    {
                        bool okM = true;
                        for (int l = 0; l < m; l++)
                        {
                            if (Math.Abs(col[i + l] - col[k + l]) > r)
                            {
                                okM = false;
                                break;
                            }
                        }

                        if (okM)
                        {
                            bCount++;
                            if (Math.Abs(col[i + m] - col[k + m]) <= r)
                                aCount++;
                        }
                    }
                }

                scores[j] = (bCount > 0 && aCount > 0) ? -Math.Log((double)aCount / bCount) : 0.0;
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
            _sampenValues = scoreVec;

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

    /// <summary>Number of template pairs i &lt; k (of the first <paramref name="count"/> templates) within r. Returns [1].</summary>
    private Tensor<double> CountMatches(Tensor<T> data, int m, int count, Tensor<T> r)
    {
        // Every template matches itself, so the pairs are (all matches - count) / 2. The per-row counts come from
        // bounded blocks (not a [count, count] match matrix) and are totalled in double, past int at 46,341 templates.
        var matches = Engine.ReduceSum(
            FeatureScoringTensorOps.TemplateMatchCounts(data, m, count, r).Cast<double>(), new[] { 0 }, true);
        return Engine.TensorDivideScalar(Engine.TensorSubtractScalar(matches, (double)count), 2.0);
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
            throw new InvalidOperationException("SampleEntropySelector has not been fitted.");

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
        throw new NotSupportedException("SampleEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SampleEntropySelector has not been fitted.");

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
