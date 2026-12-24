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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Kernel;

/// <summary>
/// Maximum Mean Discrepancy (MMD) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses MMD to measure the distribution difference between classes in kernel space,
/// selecting features that maximize this discrepancy.
/// </para>
/// <para><b>For Beginners:</b> MMD measures how different two probability distributions
/// are. By computing MMD between different classes, we can find features that make
/// the classes most distinguishable. Features with high MMD are good at separating
/// classes.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MMDBasedSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _gamma;

    private Vector<T>? _mmdScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Gamma => _gamma;
    public Vector<T>? MMDScores => _mmdScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MMDBasedSelector(
        int nFeaturesToSelect = 10,
        double gamma = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _gamma = gamma;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MMDBasedSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);

        // Class labels (rounded to the nearest integer) and the class-mean weights 1{y_i = c} / n_c
        var labels = engine.TensorRound(Tensor<T>.FromVector(target)).Cast<int>().AsSpan().ToArray();
        var classes = labels.Distinct().OrderBy(c => c).ToArray();
        var classIndex = new int[n];
        for (int i = 0; i < n; i++)
            classIndex[i] = Array.BinarySearch(classes, labels[i]);

        var scores = new Tensor<T>(new[] { p });
        if (classes.Length >= 2)
        {
            var membership = engine.TensorOneHot<T>(new Tensor<int>(classIndex, new[] { n }), classes.Length); // [n, c]
            var classMeans = engine.TensorDivide(membership, engine.ReduceSum(membership, new[] { 0 }, true));

            // MMD^2(a, b) = E[k(A, A')] + E[k(B, B')] - 2 E[k(A, B)] = sum K .* (d d') with d = w_a - w_b
            var pairWeights = new List<Tensor<T>>();
            for (int a = 0; a < classes.Length; a++)
            {
                for (int b = a + 1; b < classes.Length; b++)
                {
                    var difference = engine.TensorSubtract(
                        engine.TensorSlice(classMeans, new[] { 0, a }, new[] { n, 1 }),
                        engine.TensorSlice(classMeans, new[] { 0, b }, new[] { n, 1 }));
                    pairWeights.Add(engine.TensorMatMul(difference, engine.TensorTranspose(difference)));
                }
            }

            T negativeGamma = NumOps.FromDouble(-_gamma);
            var mmd = FeatureSelectionTensorOps.KernelWeightedSums(
                x,
                column => FeatureSelectionTensorOps.RbfColumnKernel(column, negativeGamma),
                pairWeights.ToArray(),
                Array.Empty<Tensor<T>>());

            // Average of the (non-negative) MMD^2 over the class pairs
            scores = engine.ReduceMean(engine.TensorMax(mmd, NumOps.Zero), new[] { 1 }, false);
        }

        _mmdScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        var classMap = new Dictionary<int, int>();
        int classCount = 0;

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref tRef, i));
                    if (!classMap.TryGetValue(lbl, out int c))
                    {
                        c = classCount++;
                        classMap.Add(lbl, c);
                    }

                    classIdx[i] = c;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round((double)Unsafe.Add(ref tRef, i));
                    if (!classMap.TryGetValue(lbl, out int c))
                    {
                        c = classCount++;
                        classMap.Add(lbl, c);
                    }

                    classIdx[i] = c;
                }
            }

            if (classCount < 2)
            {
                scoresArr.Clear();
                _mmdScores = scoresVec;
                _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
                return true;
            }

            int cSq = classCount * classCount;
            int[] classCounts = ArrayPool<int>.Shared.Rent(classCount);
            double[] invCounts = ArrayPool<double>.Shared.Rent(classCount);
            double[] pairSums = ArrayPool<double>.Shared.Rent(cSq);
            double[] colBuf = ArrayPool<double>.Shared.Rent(n);

            try
            {
                Array.Clear(classCounts, 0, classCount);
                for (int i = 0; i < n; i++)
                {
                    classCounts[classIdx[i]]++;
                }

                for (int c = 0; c < classCount; c++)
                {
                    invCounts[c] = 1.0 / classCounts[c];
                }

                double negGamma = -_gamma;
                int nPairs = classCount * (classCount - 1) / 2;
                double invNPairs = 1.0 / nPairs;

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);

                        Array.Clear(pairSums, 0, cSq);
                        for (int c = 0; c < classCount; c++)
                        {
                            pairSums[c * classCount + c] = classCounts[c];
                        }

                        for (int i = 0; i < n - 1; i++)
                        {
                            double xi = colBuf[i];
                            int ci = classIdx[i];
                            for (int k = i + 1; k < n; k++)
                            {
                                double diff = xi - colBuf[k];
                                double kv = Math.Exp(negGamma * diff * diff);
                                int ck = classIdx[k];
                                if (ci == ck)
                                {
                                    pairSums[ci * classCount + ci] += 2.0 * kv;
                                }
                                else if (ci < ck)
                                {
                                    pairSums[ci * classCount + ck] += kv;
                                }
                                else
                                {
                                    pairSums[ck * classCount + ci] += kv;
                                }
                            }
                        }

                        double sumMmd = 0.0;
                        for (int a = 0; a < classCount - 1; a++)
                        {
                            double meanAA = pairSums[a * classCount + a] * invCounts[a] * invCounts[a];
                            int rowA = a * classCount;
                            double invA = invCounts[a];
                            for (int b = a + 1; b < classCount; b++)
                            {
                                double meanBB = pairSums[b * classCount + b] * invCounts[b] * invCounts[b];
                                double meanAB = pairSums[rowA + b] * invA * invCounts[b];
                                double mmd2 = meanAA + meanBB - 2.0 * meanAB;
                                if (mmd2 > 0.0)
                                {
                                    sumMmd += mmd2;
                                }
                            }
                        }

                        Unsafe.Add(ref sRef, j) = sumMmd * invNPairs;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);

                        Array.Clear(pairSums, 0, cSq);
                        for (int c = 0; c < classCount; c++)
                        {
                            pairSums[c * classCount + c] = classCounts[c];
                        }

                        for (int i = 0; i < n - 1; i++)
                        {
                            double xi = colBuf[i];
                            int ci = classIdx[i];
                            for (int k = i + 1; k < n; k++)
                            {
                                double diff = xi - colBuf[k];
                                double kv = Math.Exp(negGamma * diff * diff);
                                int ck = classIdx[k];
                                if (ci == ck)
                                {
                                    pairSums[ci * classCount + ci] += 2.0 * kv;
                                }
                                else if (ci < ck)
                                {
                                    pairSums[ci * classCount + ck] += kv;
                                }
                                else
                                {
                                    pairSums[ck * classCount + ci] += kv;
                                }
                            }
                        }

                        double sumMmd = 0.0;
                        for (int a = 0; a < classCount - 1; a++)
                        {
                            double meanAA = pairSums[a * classCount + a] * invCounts[a] * invCounts[a];
                            int rowA = a * classCount;
                            double invA = invCounts[a];
                            for (int b = a + 1; b < classCount; b++)
                            {
                                double meanBB = pairSums[b * classCount + b] * invCounts[b] * invCounts[b];
                                double meanAB = pairSums[rowA + b] * invA * invCounts[b];
                                double mmd2 = meanAA + meanBB - 2.0 * meanAB;
                                if (mmd2 > 0.0)
                                {
                                    sumMmd += mmd2;
                                }
                            }
                        }

                        Unsafe.Add(ref sRef, j) = (float)(sumMmd * invNPairs);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(invCounts);
                ArrayPool<double>.Shared.Return(pairSums);
                ArrayPool<double>.Shared.Return(colBuf);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIdx);
        }

        _mmdScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("MMDBasedSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MMDBasedSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MMDBasedSelector has not been fitted.");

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
