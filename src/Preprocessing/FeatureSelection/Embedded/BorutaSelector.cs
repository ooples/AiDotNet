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

namespace AiDotNet.Preprocessing.FeatureSelection.Embedded;

/// <summary>
/// Boruta feature selection using shadow features and random forest importance.
/// </summary>
/// <remarks>
/// <para>
/// Boruta creates "shadow" features by shuffling original features. A random forest
/// is trained, and features that consistently outperform the best shadow feature
/// are confirmed as important. Features that never beat shadows are rejected.
/// </para>
/// <para><b>For Beginners:</b> Imagine testing each feature against a "random noise"
/// version of itself. If a real feature is important, it should beat its noisy twin
/// repeatedly. Boruta does this systematically, keeping only features that clearly
/// outperform random chance.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BorutaSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _nIterations;
    private readonly int _nTrees;
    private readonly double _percentile;
    private readonly int? _randomState;

    private Vector<T>? _featureImportances;
    private bool[]? _confirmedFeatures;
    private bool[]? _tentativeFeatures;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int NIterations => _nIterations;
    public Vector<T>? FeatureImportances => _featureImportances;
    public bool[]? ConfirmedFeatures => _confirmedFeatures;
    public bool[]? TentativeFeatures => _tentativeFeatures;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BorutaSelector(
        int nIterations = 100,
        int nTrees = 50,
        double percentile = 100.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _nIterations = nIterations;
        _nTrees = nTrees;
        _percentile = percentile;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BorutaSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 1 && p > 0 && _nIterations > 0 && _nTrees > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, target, n, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var columns = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
            columns[j] = PreprocessingTensorOps.ColumnVector(X, j);

        // Class labels (rounded target values) for the Gini stumps
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);

        // Track hits (times feature beats max shadow)
        var hits = new int[p];
        var importanceSums = new Tensor<T>(new[] { p });
        T zero = NumOps.Zero;

        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Create shadow features by shuffling, one permutation per feature in order
            var shadows = new Tensor<T>[p];
            for (int j = 0; j < p; j++)
            {
                var shuffled = Enumerable.Range(0, n).OrderBy(_ => random.Next()).ToArray();
                shadows[j] = engine.Reshape(
                    engine.TensorIndexSelect(columns[j], new Tensor<int>(shuffled, new[] { n }), 0), new[] { n, 1 });
            }

            var extendedData = engine.TensorConcatenate(new[] { X, engine.TensorConcatenate(shadows, 1) }, 1);

            // Train simplified random forest and get importance
            var importances = ComputeRandomForestImportance(extendedData, classIndex, classes.Length, n, p * 2, random);
            var original = engine.TensorSlice(importances, new[] { 0 }, new[] { p });

            // Find max shadow importance (at least 0)
            T maxShadow = PreprocessingTensorOps.ScalarMax(zero,
                engine.TensorMaxValue(engine.TensorSlice(importances, new[] { p }, new[] { p })));

            // Count hits
            importanceSums = engine.TensorAdd(importanceSums, original);
            foreach (int j in PreprocessingTensorOps.MaskPositions(engine.TensorGreaterThan(original, maxShadow)))
                hits[j]++;
        }

        // Normalize importance
        var featureImportances = engine.TensorDivideScalar(importanceSums, NumOps.FromDouble(_nIterations));
        _featureImportances = featureImportances.ToVector();

        // Statistical test for confirmation (simplified binomial test)
        _confirmedFeatures = new bool[p];
        _tentativeFeatures = new bool[p];

        double expectedHits = _nIterations * 0.5; // Under null hypothesis
        double stdDev = Math.Sqrt(_nIterations * 0.5 * 0.5);

        for (int j = 0; j < p; j++)
        {
            double zScore = (hits[j] - expectedHits) / stdDev;

            if (zScore > 2.0) // Confirmed
                _confirmedFeatures[j] = true;
            else if (zScore > 0) // Tentative
                _tentativeFeatures[j] = true;
        }

        // Select confirmed features (plus tentative if needed)
        var selected = new List<int>();
        for (int j = 0; j < p; j++)
        {
            if (_confirmedFeatures[j])
                selected.Add(j);
        }

        // If no confirmed, add tentative
        if (selected.Count == 0)
        {
            for (int j = 0; j < p; j++)
            {
                if (_tentativeFeatures[j])
                    selected.Add(j);
            }
        }

        // If still none, select top by importance
        if (selected.Count == 0)
        {
            selected = PreprocessingTensorOps.TopKIndicesSorted(featureImportances, Math.Min(10, p)).ToList();
        }

        _selectedIndices = selected.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        int p2 = p * 2;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] uniqueBuf = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] extCols = ArrayPool<double>.Shared.Rent(p2 * n);
        int[] shufKeys = ArrayPool<int>.Shared.Rent(n);
        int[] shufOrder = ArrayPool<int>.Shared.Rent(n);
        int[] sampleIdx = ArrayPool<int>.Shared.Rent(n);
        int[] sampleCls = ArrayPool<int>.Shared.Rent(n);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] perm = ArrayPool<int>.Shared.Rent(n);
        double[] iterImp = ArrayPool<double>.Shared.Rent(p2);
        double[] impSums = ArrayPool<double>.Shared.Rent(p);
        int[] hits = ArrayPool<int>.Shared.Rent(p);

        try
        {
            Array.Clear(impSums, 0, p);
            Array.Clear(hits, 0, p);

            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
            }
            Array.Sort(uniqueBuf, 0, n);
            int classCount = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || uniqueBuf[i] != uniqueBuf[i - 1])
                    uniqueBuf[classCount++] = uniqueBuf[i];
            }
            for (int i = 0; i < n; i++)
                classIndex[i] = Array.BinarySearch(uniqueBuf, 0, classCount, rawLabels[i]);

            // Copy original columns [0..p-1] into column-major buffer
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                        extCols[colOff + i] = Unsafe.Add(ref dData, i * p + j);
                }
                else
                {
                    for (int i = 0; i < n; i++)
                        extCols[colOff + i] = Unsafe.Add(ref fData, i * p + j);
                }
            }

            int[] totalCls = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
            int[] leftCls = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
            try
            {
                var shufComparer = Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = shufKeys[aIdx].CompareTo(shufKeys[bIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                });

                var colValComparer = Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = colVals[aIdx].CompareTo(colVals[bIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                });

                double invTrees = 1.0 / _nTrees;
                double invN = 1.0 / n;
                int splits = n - 1;

                for (int iter = 0; iter < _nIterations; iter++)
                {
                    // Build shadow columns [p..2p-1] with exact RNG order
                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            shufKeys[i] = random.Next();
                            shufOrder[i] = i;
                        }
                        Array.Sort(shufOrder, 0, n, shufComparer);
                        int srcOff = j * n;
                        int dstOff = (p + j) * n;
                        for (int i = 0; i < n; i++)
                            extCols[dstOff + i] = extCols[srcOff + shufOrder[i]];
                    }

                    Array.Clear(iterImp, 0, p2);
                    for (int t = 0; t < _nTrees; t++)
                    {
                        Array.Clear(totalCls, 0, classCount);
                        for (int i = 0; i < n; i++)
                        {
                            int s = random.Next(n);
                            sampleIdx[i] = s;
                            int c = classIndex[s];
                            sampleCls[i] = c;
                            totalCls[c]++;
                        }

                        double overallSq = 0.0;
                        for (int c = 0; c < classCount; c++)
                        {
                            double pr = totalCls[c] * invN;
                            overallSq += pr * pr;
                        }
                        double overallGini = 1.0 - overallSq;

                        for (int j = 0; j < p2; j++)
                        {
                            int colOff = j * n;
                            for (int i = 0; i < n; i++)
                            {
                                colVals[i] = extCols[colOff + sampleIdx[i]];
                                perm[i] = i;
                            }
                            Array.Sort(perm, 0, n, colValComparer);

                            Array.Clear(leftCls, 0, classCount);
                            double bestRed = 0.0;
                            for (int pos = 0; pos < splits; pos++)
                            {
                                leftCls[sampleCls[perm[pos]]]++;
                                double vLo = colVals[perm[pos]];
                                double vHi = colVals[perm[pos + 1]];
                                if (Math.Abs(vHi - vLo) < 1e-10) continue;

                                int leftN = pos + 1;
                                int rightN = n - leftN;
                                double invL = 1.0 / leftN;
                                double invR = 1.0 / rightN;
                                double lSq = 0.0;
                                double rSq = 0.0;
                                for (int c = 0; c < classCount; c++)
                                {
                                    double lp = leftCls[c] * invL;
                                    double rp = (totalCls[c] - leftCls[c]) * invR;
                                    lSq += lp * lp;
                                    rSq += rp * rp;
                                }
                                double weighted = ((1.0 - lSq) * leftN + (1.0 - rSq) * rightN) * invN;
                                double red = overallGini - weighted;
                                if (red > bestRed) bestRed = red;
                            }

                            iterImp[j] += bestRed;
                        }
                    }

                    double maxShadow = 0.0;
                    for (int j = p; j < p2; j++)
                    {
                        double v = iterImp[j] * invTrees;
                        if (v > maxShadow) maxShadow = v;
                    }

                    for (int j = 0; j < p; j++)
                    {
                        double orig = iterImp[j] * invTrees;
                        impSums[j] += orig;
                        if (orig > maxShadow)
                            hits[j]++;
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(totalCls);
                ArrayPool<int>.Shared.Return(leftCls);
            }

            double invIter = 1.0 / _nIterations;
            for (int j = 0; j < p; j++)
                impSums[j] *= invIter;

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = impSums[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)impSums[j];
            }
            _featureImportances = impVec;

            _confirmedFeatures = new bool[p];
            _tentativeFeatures = new bool[p];
            double expectedHits = _nIterations * 0.5;
            double stdDev = Math.Sqrt(_nIterations * 0.25);

            int confirmedCount = 0;
            int tentativeCount = 0;
            for (int j = 0; j < p; j++)
            {
                double zScore = (hits[j] - expectedHits) / stdDev;
                if (zScore > 2.0)
                {
                    _confirmedFeatures[j] = true;
                    confirmedCount++;
                }
                else if (zScore > 0.0)
                {
                    _tentativeFeatures[j] = true;
                    tentativeCount++;
                }
            }

            if (confirmedCount > 0)
            {
                var selected = new int[confirmedCount];
                int idx = 0;
                for (int j = 0; j < p; j++)
                    if (_confirmedFeatures[j]) selected[idx++] = j;
                _selectedIndices = selected;
            }
            else if (tentativeCount > 0)
            {
                var selected = new int[tentativeCount];
                int idx = 0;
                for (int j = 0; j < p; j++)
                    if (_tentativeFeatures[j]) selected[idx++] = j;
                _selectedIndices = selected;
            }
            else
            {
                int take = Math.Min(10, p);
                int[] order = ArrayPool<int>.Shared.Rent(p);
                try
                {
                    for (int j = 0; j < p; j++) order[j] = j;
                    Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                    {
                        int cmp = impSums[bIdx].CompareTo(impSums[aIdx]);
                        return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                    }));
                    var selected = new int[take];
                    Array.Copy(order, 0, selected, 0, take);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                }
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(uniqueBuf);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(extCols);
            ArrayPool<int>.Shared.Return(shufKeys);
            ArrayPool<int>.Shared.Return(shufOrder);
            ArrayPool<int>.Shared.Return(sampleIdx);
            ArrayPool<int>.Shared.Return(sampleCls);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(perm);
            ArrayPool<double>.Shared.Return(iterImp);
            ArrayPool<double>.Shared.Return(impSums);
            ArrayPool<int>.Shared.Return(hits);
        }
    }

    private Tensor<T> ComputeRandomForestImportance(
        Tensor<T> data, int[] classIndex, int classCount, int n, int p, Random random)
    {
        var importances = new Tensor<T>(new[] { p });

        for (int t = 0; t < _nTrees; t++)
        {
            // Bootstrap sample
            var sampleIndices = new int[n];
            var sampleClasses = new int[n];
            for (int i = 0; i < n; i++)
            {
                sampleIndices[i] = random.Next(n);
                sampleClasses[i] = classIndex[sampleIndices[i]];
            }

            // Best Gini-reduction decision stump on every feature
            var sample = Engine.TensorIndexSelect(data, new Tensor<int>(sampleIndices, new[] { n }), 0);
            importances = Engine.TensorAdd(importances,
                FeatureScoringTensorOps.BestGiniSplitReduction(sample, sampleClasses, classCount));
        }

        // Normalize
        return Engine.TensorDivideScalar(importances, NumOps.FromDouble(_nTrees));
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
            throw new InvalidOperationException("BorutaSelector has not been fitted.");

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
        throw new NotSupportedException("BorutaSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BorutaSelector has not been fitted.");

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
