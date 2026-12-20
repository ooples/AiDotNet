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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Imbalanced;

/// <summary>
/// SMOTE-aware Feature Selection for imbalanced datasets.
/// </summary>
/// <remarks>
/// <para>
/// This feature selector is designed for imbalanced datasets where one class is
/// significantly underrepresented. It evaluates features after synthetic minority
/// oversampling to ensure selected features work well on balanced data.
/// </para>
/// <para><b>For Beginners:</b> When you have few examples of one class (like rare diseases),
/// regular feature selection might ignore patterns specific to that class. This method
/// creates synthetic examples of the minority class first, then selects features that
/// distinguish both classes well.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SMOTEFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly double _samplingRatio;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public double SamplingRatio => _samplingRatio;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SMOTEFeatureSelector(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        double samplingRatio = 1.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));
        if (samplingRatio <= 0 || samplingRatio > 2)
            throw new ArgumentException("Sampling ratio must be between 0 and 2.", nameof(samplingRatio));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _samplingRatio = samplingRatio;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SMOTEFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var engine = Engine;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Split data by class
        var x = Tensor<T>.FromMatrix(data);
        var isClass0 = engine.TensorLessThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5));
        var class0Indices = PreprocessingTensorOps.MaskPositions(isClass0);
        var class1Indices = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.OneMinus(isClass0));

        // Determine minority class
        var (minorityIndices, majorityIndices) = class0Indices.Length < class1Indices.Length
            ? (class0Indices, class1Indices)
            : (class1Indices, class0Indices);

        var minority = Rows(x, minorityIndices);
        var majority = Rows(x, majorityIndices);

        // Generate synthetic samples using SMOTE (Chawla et al. 2002); each needs at least one minority neighbour
        int nSynthetic = (int)((majorityIndices.Length - minorityIndices.Length) * _samplingRatio);
        Tensor<T>? synthetic = null;
        if (nSynthetic > 0 && minorityIndices.Length >= _nNeighbors && minorityIndices.Length > 1)
        {
            var neighbors = MinorityNeighbors(minority, _nNeighbors);
            var baseRows = new int[nSynthetic];
            var neighborRows = new int[nSynthetic];
            var lambdas = new Tensor<T>[nSynthetic];
            for (int s = 0; s < nSynthetic; s++)
            {
                // Pick random minority sample, then a random one of its k nearest minority neighbours
                baseRows[s] = random.Next(minorityIndices.Length);
                var own = neighbors[baseRows[s]];
                neighborRows[s] = own[random.Next(own.Length)];
                lambdas[s] = PopulationSearchOps.Uniform<T>(random, 1);
            }

            synthetic = Interpolate(minority, baseRows, neighborRows, engine.TensorConcatenate(lambdas, 0));
        }

        // Compute feature scores on balanced data
        var minorityAll = synthetic is null ? minority : engine.TensorConcatenate(new[] { minority, synthetic }, 0);
        var scores = majorityIndices.Length == 0 || minorityAll.Shape[0] == 0
            ? new Tensor<T>(new[] { p })
            : FisherScores(majority, minorityAll);
        _featureScores = scores.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private static Tensor<T> Rows(Tensor<T> x, int[] rows) =>
        rows.Length == 0
            ? new Tensor<T>(new[] { 0, x.Shape[1] })
            : AiDotNetEngine.Current.TensorIndexSelect(x, new Tensor<int>((int[])rows.Clone(), new[] { rows.Length }), 0);

    /// <summary>
    /// For every minority row, the positions (within <paramref name="minority"/>) of its
    /// <paramref name="k"/> nearest other minority rows by Euclidean distance, ties to the lower position.
    /// Distances are formed for blocks of rows of at most <paramref name="blockElements"/> [rows, m, p] elements, so
    /// the working set stays bounded: the full [m, m] distance and identity tensors needed 2.5 billion elements
    /// (20 GB in double) for 50000 minority rows.
    /// </summary>
    internal static int[][] MinorityNeighbors(Tensor<T> minority, int k, int blockElements = NeighborBlockElements)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = minority.Shape[0];
        int p = minority.Shape[1];
        int count = Math.Min(k, m - 1);
        var neighbors = new int[m][];
        if (m == 0)
            return neighbors;

        // The row itself is pushed past every other row so it is never its own neighbour. The neighbour order does
        // not depend on the scale, so the rows are divided by their largest magnitude first: the squared distances
        // pass 65504 in Half past 256 and left every distance NaN.
        var largest = engine.ReduceMax(engine.TensorAbs(minority), new[] { 0, 1 }, true);
        var scale = engine.TensorWhere(
            engine.TensorGreaterThan(largest, ops.Zero), largest, PreprocessingTensorOps.Filled(largest.Shape.ToArray(), ops.One));
        var unit = engine.TensorDivide(minority, engine.TensorBroadcastTo(scale, minority.Shape.ToArray()));
        var all = engine.Reshape(unit, new[] { 1, m, p });

        long perRow = (long)m * Math.Max(p, 1);
        int block = (int)Math.Max(1, Math.Min(m, Math.Max(1, blockElements) / perRow));
        for (int start = 0; start < m; start += block)
        {
            int rows = Math.Min(block, m - start);
            var shape = new[] { rows, m, p };
            var current = engine.Reshape(engine.TensorSlice(unit, new[] { start, 0 }, new[] { rows, p }), new[] { rows, 1, p });
            var delta = engine.TensorSubtract(engine.TensorBroadcastTo(current, shape), engine.TensorBroadcastTo(all, shape));
            var distances = engine.ReduceSum(engine.TensorSquare(delta), new[] { 2 }, false); // [rows, m]

            var self = new int[rows];
            for (int i = 0; i < rows; i++)
                self[i] = i * m + start + i;
            var selfMask = engine.Reshape(engine.TensorScatter(
                new Tensor<T>(new[] { rows * m }),
                new Tensor<int>(self, new[] { rows }),
                PreprocessingTensorOps.Filled(new[] { rows }, ops.One),
                0), new[] { rows, m });
            distances = engine.TensorWhere(selfMask, PreprocessingTensorOps.Filled(new[] { rows, m }, ops.MaxValue), distances);

            for (int i = 0; i < rows; i++)
                neighbors[start + i] = PreprocessingTensorOps.StableOrder(PopulationSearchOps.Row(distances, i), descending: false)
                    .Take(count)
                    .ToArray();
        }

        return neighbors;
    }

    /// <summary>Element budget of one [rows, m, p] block of the neighbour search.</summary>
    internal const int NeighborBlockElements = 1 << 22;

    /// <summary>
    /// SMOTE samples base + lambda (neighbour - base) for row pairs (<paramref name="baseRows"/>[s],
    /// <paramref name="neighborRows"/>[s]) of <paramref name="minority"/>, with lambda [s] in [0, 1).
    /// </summary>
    internal static Tensor<T> Interpolate(Tensor<T> minority, int[] baseRows, int[] neighborRows, Tensor<T> lambdas)
    {
        // Half and BFloat16 interpolate in double: neighbour - base passes 65504 for representable endpoints such
        // as -60000 and 60000, whose midpoint is 0.
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return SMOTEFeatureSelector<double>.Interpolate(
                minority.Cast<double>(), baseRows, neighborRows, lambdas.Cast<double>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        int s = baseRows.Length;
        int p = minority.Shape[1];
        var bases = Rows(minority, baseRows);
        var others = Rows(minority, neighborRows);
        var step = engine.TensorBroadcastTo(engine.Reshape(lambdas, new[] { s, 1 }), new[] { s, p });
        return engine.TensorAdd(bases, engine.TensorMultiply(step, engine.TensorSubtract(others, bases)));
    }

    /// <summary>
    /// Fisher's discriminant ratio (mean0 - mean1)^2 / (var0 + var1) per feature of two classes [n0, p] and
    /// [n1, p], with population variances; 0 where the variances sum to at most 1e-10. Half and BFloat16 evaluate
    /// in double, since the squared mean gap and the squared deviations pass 65504 for representable data.
    /// </summary>
    internal static Tensor<T> FisherScores(Tensor<T> class0, Tensor<T> class1)
    {
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return SMOTEFeatureSelector<double>.FisherScores(class0.Cast<double>(), class1.Cast<double>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = class0.Shape[1];
        var mean0 = engine.ReduceMean(class0, new[] { 0 }, true);
        var mean1 = engine.ReduceMean(class1, new[] { 0 }, true);
        var var0 = engine.ReduceMean(engine.TensorSquare(engine.TensorSubtract(class0, engine.TensorBroadcastTo(mean0, class0.Shape.ToArray()))), new[] { 0 }, false);
        var var1 = engine.ReduceMean(engine.TensorSquare(engine.TensorSubtract(class1, engine.TensorBroadcastTo(mean1, class1.Shape.ToArray()))), new[] { 0 }, false);
        var denom = engine.TensorAdd(var0, var1);
        var valid = engine.TensorGreaterThan(denom, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safe = engine.TensorWhere(valid, denom, PreprocessingTensorOps.Filled(new[] { p }, ops.One));
        var gap = engine.TensorSquare(engine.Reshape(engine.TensorSubtract(mean0, mean1), new[] { p }));
        return engine.TensorWhere(valid, engine.TensorDivide(gap, safe), new Tensor<T>(new[] { p }));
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
            throw new InvalidOperationException("SMOTEFeatureSelector has not been fitted.");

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
        if (p == 0)
        {
            _featureScores = new Vector<T>(0);
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        bool isDouble = typeof(T) == typeof(double);
        int[] c0Idx = ArrayPool<int>.Shared.Rent(Math.Max(1, n));
        int[] c1Idx = ArrayPool<int>.Shared.Rent(Math.Max(1, n));
        double[] meanMaj = ArrayPool<double>.Shared.Rent(p);
        double[] meanMin = ArrayPool<double>.Shared.Rent(p);
        double[] varMaj = ArrayPool<double>.Shared.Rent(p);
        double[] varMin = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            int n0 = 0;
            int n1 = 0;
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++)
                {
                    if (ySpan[i] < 0.5) c0Idx[n0++] = i;
                    else c1Idx[n1++] = i;
                }
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++)
                {
                    if (ySpan[i] < 0.5f) c0Idx[n0++] = i;
                    else c1Idx[n1++] = i;
                }
            }

            int[] minIdx;
            int[] majIdx;
            int nMin;
            int nMaj;
            if (n0 < n1)
            {
                minIdx = c0Idx; nMin = n0;
                majIdx = c1Idx; nMaj = n1;
            }
            else
            {
                minIdx = c1Idx; nMin = n1;
                majIdx = c0Idx; nMaj = n0;
            }

            if (nMaj == 0 || nMin == 0)
            {
                _featureScores = new Vector<T>(p);
                int numSel = Math.Min(_nFeaturesToSelect, p);
                var sel = new int[numSel];
                for (int k = 0; k < numSel; k++) sel[k] = k;
                _selectedIndices = sel;
                IsFitted = true;
                return;
            }

            int nSynthetic = (int)((nMaj - nMin) * _samplingRatio);
            bool doSmote = nSynthetic > 0 && nMin >= _nNeighbors && nMin > 1;
            int totalMin = doSmote ? nMin + nSynthetic : nMin;

            double[] minRows = ArrayPool<double>.Shared.Rent(totalMin * p);
            try
            {
                ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
                ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
                ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
                ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

                double largest = 0.0;
                for (int i = 0; i < nMin; i++)
                {
                    int srcRow = minIdx[i] * p;
                    int dstRow = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = isDouble ? Unsafe.Add(ref xRefD, srcRow + j) : Unsafe.Add(ref xRefF, srcRow + j);
                        minRows[dstRow + j] = v;
                        double av = Math.Abs(v);
                        if (av > largest) largest = av;
                    }
                }

                if (doSmote)
                {
                    int kCount = Math.Min(_nNeighbors, nMin - 1);
                    double invScale = largest > 0.0 ? 1.0 / largest : 1.0;
                    double[] unitMin = ArrayPool<double>.Shared.Rent(nMin * p);
                    int[] neighbors = ArrayPool<int>.Shared.Rent(nMin * kCount);
                    double[] topD = ArrayPool<double>.Shared.Rent(kCount);
                    int[] topI = ArrayPool<int>.Shared.Rent(kCount);
                    try
                    {
                        for (int i = 0; i < nMin * p; i++)
                            unitMin[i] = minRows[i] * invScale;

                        for (int i = 0; i < nMin; i++)
                        {
                            int rowI = i * p;
                            int found = 0;
                            for (int m = 0; m < nMin; m++)
                            {
                                if (m == i) continue;
                                int rowM = m * p;
                                double distSq = 0.0;
                                for (int j = 0; j < p; j++)
                                {
                                    double d = unitMin[rowI + j] - unitMin[rowM + j];
                                    distSq += d * d;
                                }

                                if (found < kCount)
                                {
                                    int pos = found++;
                                    while (pos > 0 && (distSq < topD[pos - 1] || (distSq == topD[pos - 1] && m < topI[pos - 1])))
                                    {
                                        topD[pos] = topD[pos - 1];
                                        topI[pos] = topI[pos - 1];
                                        pos--;
                                    }
                                    topD[pos] = distSq;
                                    topI[pos] = m;
                                }
                                else if (distSq < topD[kCount - 1] || (distSq == topD[kCount - 1] && m < topI[kCount - 1]))
                                {
                                    int pos = kCount - 1;
                                    while (pos > 0 && (distSq < topD[pos - 1] || (distSq == topD[pos - 1] && m < topI[pos - 1])))
                                    {
                                        topD[pos] = topD[pos - 1];
                                        topI[pos] = topI[pos - 1];
                                        pos--;
                                    }
                                    topD[pos] = distSq;
                                    topI[pos] = m;
                                }
                            }

                            int nbOff = i * kCount;
                            for (int t = 0; t < kCount; t++)
                                neighbors[nbOff + t] = topI[t];
                        }

                        for (int s = 0; s < nSynthetic; s++)
                        {
                            int baseRow = random.Next(nMin);
                            int nbrRow = neighbors[baseRow * kCount + random.Next(kCount)];
                            double lambda = random.NextDouble();
                            int bOff = baseRow * p;
                            int nOff = nbrRow * p;
                            int dOff = (nMin + s) * p;
                            for (int j = 0; j < p; j++)
                            {
                                double bv = minRows[bOff + j];
                                minRows[dOff + j] = bv + lambda * (minRows[nOff + j] - bv);
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(unitMin);
                        ArrayPool<int>.Shared.Return(neighbors);
                        ArrayPool<double>.Shared.Return(topD);
                        ArrayPool<int>.Shared.Return(topI);
                    }
                }

                // Fisher scores between majority and minorityAll
                Array.Clear(meanMaj, 0, p);
                Array.Clear(meanMin, 0, p);
                Array.Clear(varMaj, 0, p);
                Array.Clear(varMin, 0, p);

                for (int i = 0; i < nMaj; i++)
                {
                    int row = majIdx[i] * p;
                    for (int j = 0; j < p; j++)
                        meanMaj[j] += isDouble ? Unsafe.Add(ref xRefD, row + j) : Unsafe.Add(ref xRefF, row + j);
                }
                for (int i = 0; i < totalMin; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        meanMin[j] += minRows[row + j];
                }

                double invMaj = 1.0 / nMaj;
                double invMin = 1.0 / totalMin;
                for (int j = 0; j < p; j++)
                {
                    meanMaj[j] *= invMaj;
                    meanMin[j] *= invMin;
                }

                for (int i = 0; i < nMaj; i++)
                {
                    int row = majIdx[i] * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = isDouble ? Unsafe.Add(ref xRefD, row + j) : Unsafe.Add(ref xRefF, row + j);
                        double d = v - meanMaj[j];
                        varMaj[j] += d * d;
                    }
                }
                for (int i = 0; i < totalMin; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = minRows[row + j] - meanMin[j];
                        varMin[j] += d * d;
                    }
                }

                double eps = isDouble ? 1e-10 : 1e-6;
                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    double denom = varMaj[j] * invMaj + varMin[j] * invMin;
                    if (denom > eps)
                    {
                        double gap = meanMaj[j] - meanMin[j];
                        scores[j] = (gap * gap) / denom;
                    }
                    else
                    {
                        scores[j] = 0.0;
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(minRows);
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int take = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[take];
            for (int k = 0; k < take; k++) selected[k] = order[k];
            Array.Sort(selected);

            _featureScores = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(c0Idx);
            ArrayPool<int>.Shared.Return(c1Idx);
            ArrayPool<double>.Shared.Return(meanMaj);
            ArrayPool<double>.Shared.Return(meanMin);
            ArrayPool<double>.Shared.Return(varMaj);
            ArrayPool<double>.Shared.Return(varMin);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SMOTEFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SMOTEFeatureSelector has not been fitted.");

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
