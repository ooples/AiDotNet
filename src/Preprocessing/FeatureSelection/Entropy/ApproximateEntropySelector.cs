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
/// Approximate Entropy (ApEn) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their approximate entropy, which quantifies
/// the unpredictability and complexity of time series data.
/// </para>
/// <para><b>For Beginners:</b> Approximate entropy measures how likely it is
/// that similar patterns in a sequence remain similar when extended by one point.
/// Low ApEn means the sequence is predictable (patterns repeat); high ApEn means
/// it's complex and hard to predict. Often used for physiological signals.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ApproximateEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _embeddingDimension;
    private readonly double _tolerance;

    private Vector<T>? _apenValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int EmbeddingDimension => _embeddingDimension;
    public double Tolerance => _tolerance;
    public Vector<T>? ApEnValues => _apenValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ApproximateEntropySelector(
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

        var apenValues = new Tensor<double>[p];
        for (int j = 0; j < p; j++)
        {
            if (degenerate.Contains(j))
            {
                apenValues[j] = new Tensor<double>(new[] { 1 });
                continue;
            }

            var col = PreprocessingTensorOps.ColumnVector(X, j);
            var r = engine.TensorSlice(tolerances, new[] { j }, new[] { 1 });

            // ApEn = phi(m) - phi(m+1)
            apenValues[j] = engine.TensorSubtract(
                ComputePhi(col, _embeddingDimension, r), ComputePhi(col, _embeddingDimension + 1, r));
        }

        var apen = (p == 0 ? new Tensor<double>(new[] { 0 }) : engine.TensorConcatenate(apenValues, 0)).Cast<T>();
        _apenValues = apen.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(apen, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int m = _embeddingDimension;
        int m1 = m + 1;
        int countM = n - m + 1;
        int countM1 = n - m1 + 1;

        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] col = ArrayPool<double>.Shared.Rent(n);
        int[] matchM = ArrayPool<int>.Shared.Rent(countM);
        int[] matchM1 = ArrayPool<int>.Shared.Rent(countM1);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double invCountM = 1.0 / countM;
            double invCountM1 = 1.0 / countM1;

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

                // Every template matches itself
                for (int i = 0; i < countM; i++) matchM[i] = 1;
                for (int i = 0; i < countM1; i++) matchM1[i] = 1;

                // Symmetric pair loop: check m coordinates with early exit, then (m+1)-th coordinate
                for (int i = 0; i < countM; i++)
                {
                    for (int k = i + 1; k < countM; k++)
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
                            matchM[i]++;
                            matchM[k]++;
                            if (k < countM1 && Math.Abs(col[i + m] - col[k + m]) <= r)
                            {
                                matchM1[i]++;
                                matchM1[k]++;
                            }
                        }
                    }
                }

                double phiM = 0.0;
                for (int i = 0; i < countM; i++)
                    phiM += Math.Log(matchM[i] * invCountM);
                phiM *= invCountM;

                double phiM1 = 0.0;
                for (int i = 0; i < countM1; i++)
                    phiM1 += Math.Log(matchM1[i] * invCountM1);
                phiM1 *= invCountM1;

                scores[j] = phiM - phiM1;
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
            _apenValues = scoreVec;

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
            ArrayPool<int>.Shared.Return(matchM);
            ArrayPool<int>.Shared.Return(matchM1);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    /// <summary>
    /// phi(m) = mean over the n - m + 1 templates of ln(C_i), C_i the fraction of templates (self included) within
    /// r of template i (Pincus 1991). Returns [1].
    /// </summary>
    private Tensor<double> ComputePhi(Tensor<T> data, int m, Tensor<T> r)
    {
        int n = data.Length;
        int count = n - m + 1;
        if (count <= 0) return new Tensor<double>(new[] { 1 });

        // Counted in int (a Half sum of the 0/1 matches stops at 2048); the fractions and logs are taken in double
        // Counted per template row in bounded blocks, not from a [count, count] match matrix
        var matches = FeatureScoringTensorOps.TemplateMatchCounts(data, m, count, r);
        var logs = Engine.TensorLog(Engine.TensorDivideScalar(matches.Cast<double>(), (double)count));
        return Engine.ReduceMean(logs, new[] { 0 }, true);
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
            throw new InvalidOperationException("ApproximateEntropySelector has not been fitted.");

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
        throw new NotSupportedException("ApproximateEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ApproximateEntropySelector has not been fitted.");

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
