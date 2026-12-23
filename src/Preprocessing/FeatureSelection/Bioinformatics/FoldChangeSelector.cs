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

namespace AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;

/// <summary>
/// Fold Change-based feature selection for differential analysis.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on fold change (ratio of means) between two conditions.
/// Commonly used in gene expression analysis to identify differentially expressed genes.
/// </para>
/// <para><b>For Beginners:</b> Fold change measures how much a feature's average value
/// changes between two groups. A fold change of 2 means the feature is twice as high
/// in one group. Large fold changes indicate features that behave very differently
/// between conditions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FoldChangeSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minFoldChange;
    private readonly bool _logTransform;

    private Vector<T>? _foldChanges;
    private Vector<T>? _log2FoldChanges;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FoldChanges => _foldChanges;
    public Vector<T>? Log2FoldChanges => _log2FoldChanges;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FoldChangeSelector(
        int nFeaturesToSelect = 100,
        double minFoldChange = 1.5,
        bool logTransform = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minFoldChange < 1)
            throw new ArgumentException("Minimum fold change must be at least 1.", nameof(minFoldChange));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minFoldChange = minFoldChange;
        _logTransform = logTransform;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FoldChangeSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Separate samples by class
        var class1Mask = PreprocessingTensorOps.Not(engine.TensorLessThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5)));
        var class0Mask = PreprocessingTensorOps.Not(class1Mask);
        int class1Count = PreprocessingTensorOps.CountNonZero(class1Mask);
        int class0Count = n - class1Count;

        if (class0Count == 0 || class1Count == 0)
            throw new ArgumentException("Both classes must have at least one sample.");

        // Class means, floored at a small value to avoid division by zero. Half and BFloat16 sums are formed in float
        // and only the means cast back: two Half rows of 40000 sum past 65504 though their mean does not.
        T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var mean0 = engine.TensorMax(PreprocessingTensorOps.IsNarrowFloat<T>()
            ? ClassMean(X.Cast<float>(), class0Mask.Cast<float>(), class0Count).Cast<T>()
            : ClassMean(X, class0Mask, class0Count), eps);
        var mean1 = engine.TensorMax(PreprocessingTensorOps.IsNarrowFloat<T>()
            ? ClassMean(X.Cast<float>(), class1Mask.Cast<float>(), class1Count).Cast<T>()
            : ClassMean(X, class1Mask, class1Count), eps);

        // Fold change (larger / smaller) and its signed log2
        T ln2 = NumOps.FromDouble(Math.Log(2));
        var up = PreprocessingTensorOps.Not(engine.TensorLessThan(mean1, mean0));
        var upRatio = engine.TensorDivide(mean1, mean0);
        var downRatio = engine.TensorDivide(mean0, mean1);
        var foldChanges = engine.TensorWhere(up, upRatio, downRatio);
        var log2FoldChanges = engine.TensorWhere(up,
            engine.TensorDivideScalar(engine.TensorLog(upRatio), ln2),
            engine.TensorNegate(engine.TensorDivideScalar(engine.TensorLog(downRatio), ln2)));
        _foldChanges = foldChanges.ToVector();
        _log2FoldChanges = log2FoldChanges.ToVector();

        // Select features with high fold change
        var candidates = PreprocessingTensorOps.AtLeast(foldChanges, NumOps.FromDouble(_minFoldChange));
        if (PreprocessingTensorOps.CountNonZero(candidates) >= _nFeaturesToSelect)
        {
            var ranked = engine.TensorWhere(candidates, engine.TensorAbs(log2FoldChanges),
                PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(-1.0)));
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(ranked, _nFeaturesToSelect);
        }
        else
        {
            // Fall back to top by fold change
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(foldChanges, _nFeaturesToSelect);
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

        double[] sum0 = ArrayPool<double>.Shared.Rent(p);
        double[] sum1 = ArrayPool<double>.Shared.Rent(p);
        double[] fc = ArrayPool<double>.Shared.Rent(p);
        double[] log2Fc = ArrayPool<double>.Shared.Rent(p);
        double[] rankKey = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            Array.Clear(sum0, 0, p);
            Array.Clear(sum1, 0, p);
            int count0 = 0;
            int count1 = 0;

            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                bool isClass1 = !(tv < 0.5);
                int rowOff = i * p;
                if (isClass1)
                {
                    count1++;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                            sum1[j] += Unsafe.Add(ref dData, rowOff + j);
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                            sum1[j] += Unsafe.Add(ref fData, rowOff + j);
                    }
                }
                else
                {
                    count0++;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                            sum0[j] += Unsafe.Add(ref dData, rowOff + j);
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                            sum0[j] += Unsafe.Add(ref fData, rowOff + j);
                    }
                }
            }

            if (count0 == 0 || count1 == 0)
                throw new ArgumentException("Both classes must have at least one sample.");

            double inv0 = 1.0 / count0;
            double inv1 = 1.0 / count1;
            double invLn2 = 1.0 / Math.Log(2.0);
            int candidateCount = 0;

            for (int j = 0; j < p; j++)
            {
                double m0 = sum0[j] * inv0;
                double m1 = sum1[j] * inv1;
                if (m0 < 1e-10) m0 = 1e-10;
                if (m1 < 1e-10) m1 = 1e-10;

                if (!(m1 < m0))
                {
                    double ratio = m1 / m0;
                    fc[j] = ratio;
                    log2Fc[j] = Math.Log(ratio) * invLn2;
                }
                else
                {
                    double ratio = m0 / m1;
                    fc[j] = ratio;
                    log2Fc[j] = -(Math.Log(ratio) * invLn2);
                }

                if (fc[j] >= _minFoldChange)
                    candidateCount++;
            }

            var fcVec = new Vector<T>(p);
            var log2Vec = new Vector<T>(p);
            var fcSpan = fcVec.AsWritableSpan();
            var log2Span = log2Vec.AsWritableSpan();
            if (isDouble)
            {
                ref double dFc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fcSpan));
                ref double dLog = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(log2Span));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref dFc, j) = fc[j];
                    Unsafe.Add(ref dLog, j) = log2Fc[j];
                }
            }
            else
            {
                ref float fFc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fcSpan));
                ref float fLog = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(log2Span));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref fFc, j) = (float)fc[j];
                    Unsafe.Add(ref fLog, j) = (float)log2Fc[j];
                }
            }
            _foldChanges = fcVec;
            _log2FoldChanges = log2Vec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            if (candidateCount >= _nFeaturesToSelect)
            {
                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    rankKey[j] = fc[j] >= _minFoldChange ? Math.Abs(log2Fc[j]) : -1.0;
                }
            }
            else
            {
                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    rankKey[j] = fc[j];
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
            {
                int cmp = rankKey[bIdx].CompareTo(rankKey[aIdx]);
                return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
            }));

            var selected = new int[numToSelect];
            Array.Copy(order, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sum0);
            ArrayPool<double>.Shared.Return(sum1);
            ArrayPool<double>.Shared.Return(fc);
            ArrayPool<double>.Shared.Return(log2Fc);
            ArrayPool<double>.Shared.Return(rankKey);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    /// <summary>The column means ([p]) of the rows of <paramref name="x"/> ([n, p]) in a 0/1 class mask ([n]).</summary>
    private static Tensor<TC> ClassMean<TC>(Tensor<TC> x, Tensor<TC> classMask, int classCount)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        return engine.TensorDivideScalar(
            engine.Reshape(engine.TensorMatMul(engine.Reshape(classMask, new[] { 1, n }), x), new[] { p }),
            MathHelper.GetNumericOperations<TC>().FromDouble(classCount));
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
            throw new InvalidOperationException("FoldChangeSelector has not been fitted.");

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
        throw new NotSupportedException("FoldChangeSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FoldChangeSelector has not been fitted.");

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
