using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.ImbalancedLearning;

/// <summary>
/// Implements Edited Nearest Neighbors (ENN) undersampling for handling imbalanced datasets.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// ENN removes samples whose class label differs from the majority of their k nearest
/// neighbors. This removes noisy and borderline samples from the majority class.
/// </para>
/// <para>
/// <b>For Beginners:</b> ENN uses a simple rule to decide which samples to remove:
///
/// "If a sample's neighbors mostly disagree with its label, remove it."
///
/// For example, if a majority class sample has 3 nearest neighbors:
/// - 2 are minority class
/// - 1 is majority class
/// Then the sample is "misclassified" by its neighbors and is removed.
///
/// This is like asking: "Would a K-NN classifier with K=3 correctly classify this sample?"
/// If no, the sample is probably noisy or on the wrong side of the boundary.
///
/// Visual example:
/// ```
/// Before:  M M M m M m m m m
///                ^
///          This M surrounded by m's would be removed
///
/// After:   M M M   m m m m m
///          Cleaner boundary
/// ```
///
/// When to use:
/// - Data cleaning before training
/// - In combination with SMOTE (SMOTE + ENN = SMOTEENN)
/// - When you want to remove ambiguous/noisy samples
///
/// References:
/// - Wilson (1972). "Asymptotic Properties of Nearest Neighbor Rules Using Edited Data"
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class EditedNearestNeighbors<T> : IResamplingStrategy<T>
{
    /// <summary>
    /// Number of nearest neighbors to consider.
    /// </summary>
    private readonly int _kNeighbors;

    /// <summary>
    /// The editing kind to use.
    /// </summary>
    private readonly ENNKind _kind;

    /// <summary>
    /// Statistics about the last resampling operation.
    /// </summary>
    private ResamplingStatistics<T>? _lastStatistics;

    /// <summary>
    /// Gets the name of this undersampling strategy.
    /// </summary>
    public string Name => "EditedNearestNeighbors";

    /// <summary>
    /// Initializes a new instance of the EditedNearestNeighbors class.
    /// </summary>
    /// <param name="kNeighbors">Number of nearest neighbors to use. Default is 3.</param>
    /// <param name="kind">The editing kind. Default is All (remove if any neighbor disagrees).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The parameters control how aggressive the cleaning is:
    ///
    /// - kNeighbors: More neighbors = more context for decision
    ///   - k=3: Remove if 2+ neighbors disagree (sensitive)
    ///   - k=5: Remove if 3+ neighbors disagree (moderate)
    ///
    /// - kind:
    ///   - All: Remove if any neighbor disagrees (standard)
    ///   - Mode: Remove if most common neighbor class differs from sample class
    /// </para>
    /// </remarks>
    public EditedNearestNeighbors(int kNeighbors = 3, ENNKind kind = ENNKind.All)
    {
        if (kNeighbors < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(kNeighbors),
                "Number of neighbors must be at least 1.");
        }

        _kNeighbors = kNeighbors;
        _kind = kind;
    }

    /// <summary>
    /// When true, every class is cleaned, the minority class included (imbalanced-learn
    /// <c>sampling_strategy="all"</c>, which <see cref="SMOTEENN{T}"/> uses); otherwise every class except the
    /// minority class is cleaned (<c>sampling_strategy="auto"</c>).
    /// </summary>
    internal bool CleanAllClasses { get; set; }

    /// <summary>
    /// Resamples the dataset by removing samples misclassified by their neighbors.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The class labels.</param>
    /// <returns>The resampled features and labels.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method:
    /// 1. For each sample of every non-minority class, finds its k nearest neighbors
    /// 2. Checks whether any neighbor (All) or the most common neighbor class (Mode) differs
    /// 3. If so, removes the sample
    /// 4. Keeps all minority samples (we don't want to lose any); with three or more classes every
    ///    non-minority class is cleaned, and balanced input is cleaned rather than rejected
    /// </para>
    /// </remarks>
    public (Matrix<T> resampledX, Vector<T> resampledY) Resample(Matrix<T> x, Vector<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"The features have {x.Rows} rows but there are {y.Length} labels.", nameof(y));
        }

        var classCounts = GetClassCounts(y);

        // Initialize statistics
        _lastStatistics = new ResamplingStatistics<T>
        {
            TotalOriginalSamples = x.Rows
        };

        foreach (var kvp in classCounts)
        {
            _lastStatistics.OriginalClassCounts[kvp.Key] = kvp.Value;
        }

        if (classCounts.Count == 0)
        {
            return (x, y);
        }

        // imbalanced-learn EditedNearestNeighbours: sampling_strategy="auto" cleans every class except the
        // minority class (balanced input included); SMOTEENN uses sampling_strategy="all", which cleans every class.
        T minorityClass = ResamplingTensorOps.MinorityClass(classCounts);
        int effectiveK = Math.Min(_kNeighbors, x.Rows - 1);

        // The direct kernels rank neighbours by insertion like ResamplingTensorOps.Nearest's small-k search, so
        // larger k (where the shared search sorts) keeps the shared path, as does any unlabelled (NaN) row: a NaN
        // neighbour label goes through the shared path's mode and comparison rules, which the kernels do not model.
        int labelledRows = 0;
        foreach (var kvp in classCounts) labelledRows += kvp.Value;
        if (classCounts.Count == 2
            && labelledRows == y.Length
            && effectiveK <= 64
            && !CleanAllClasses
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            T majorityClass = minorityClass;
            foreach (var kvp in classCounts)
            {
                if (!EqualityComparer<T>.Default.Equals(kvp.Key, minorityClass))
                {
                    majorityClass = kvp.Key;
                    break;
                }
            }

            if (typeof(T) == typeof(double))
                return ResampleFastDouble(x, y, minorityClass, majorityClass, effectiveK);
            if (typeof(T) == typeof(float))
                return ResampleFastFloat(x, y, minorityClass, majorityClass, effectiveK);
        }

        // Find samples to remove (imbalanced-learn EditedNearestNeighbours, Wilson 1972)
        var samplesToRemove = new HashSet<int>();
        var allIndices = Enumerable.Range(0, x.Rows).ToArray();
        var data = Tensor<T>.FromMatrix(x);
        var labels = Tensor<T>.FromVector(y);
        var engine = AiDotNetEngine.Current;

        foreach (var classEntry in classCounts)
        {
            T label = classEntry.Key;
            bool isMinority = EqualityComparer<T>.Default.Equals(label, minorityClass);
            var classIndices = GetClassIndices(y, label);
            int removedFromClass = 0;

            if (!isMinority || CleanAllClasses)
            {
                foreach (int idx in classIndices)
                {
                    // Labels of the k nearest neighbors
                    var neighbors = ResamplingTensorOps.Nearest(data, idx, allIndices, effectiveK);
                    if (neighbors.Count == 0) continue;
                    var neighborLabels = engine.TensorIndexSelect(
                        labels, new Tensor<int>(neighbors.ToArray(), new[] { neighbors.Count }), 0);

                    // Decide whether to remove based on kind
                    bool shouldRemove;
                    if (_kind == ENNKind.All)
                    {
                        // All: keep the sample only if every neighbor shares its class
                        shouldRemove = PreprocessingTensorOps.CountNonZero(engine.TensorNotEquals(neighborLabels, label)) > 0;
                    }
                    else
                    {
                        // Mode: remove if the most common neighbor class (ties to the smallest label, as scipy's
                        // mode) is not the sample's class
                        shouldRemove = !EqualityComparer<T>.Default.Equals(engine.TensorMode(neighborLabels).Item1, label);
                    }

                    if (shouldRemove)
                    {
                        samplesToRemove.Add(idx);
                        removedFromClass++;
                    }
                }
            }

            _lastStatistics.SamplesAddedPerClass[label] = 0;
            _lastStatistics.SamplesRemovedPerClass[label] = removedFromClass;
            _lastStatistics.ResampledClassCounts[label] = classIndices.Count - removedFromClass;
        }

        // Build result matrices from the rows to keep
        var (resampledX, resampledY) = ResamplingTensorOps.KeepRows(
            x, y, ResamplingTensorOps.RowsExcept(x.Rows, samplesToRemove));
        _lastStatistics.TotalResampledSamples = resampledX.Rows;

        return (resampledX, resampledY);
    }

    private (Matrix<T> resampledX, Vector<T> resampledY) ResampleFastDouble(
        Matrix<T> x, Vector<T> y, T minorityClass, T majorityClass, int effectiveK)
    {
        int nRows = x.Rows;
        int nCols = x.Columns;
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double srcY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));

        T minT = minorityClass;
        T majT = majorityClass;
        double minVal = Unsafe.As<T, double>(ref minT);
        double majVal = Unsafe.As<T, double>(ref majT);

        bool[] isRemoved = ArrayPool<bool>.Shared.Rent(nRows);
        Array.Clear(isRemoved, 0, nRows);
        double[] topDists = ArrayPool<double>.Shared.Rent(Math.Max(1, effectiveK));
        double[] topLabels = ArrayPool<double>.Shared.Rent(Math.Max(1, effectiveK));
        try
        {
            int minCount = 0;
            int majCount = 0;
            int removedCount = 0;
            bool isAll = _kind == ENNKind.All;

            for (int i = 0; i < nRows; i++)
            {
                double yi = Unsafe.Add(ref srcY, i);
                if (yi == minVal) { minCount++; continue; }
                if (yi != majVal) continue;
                majCount++;
                if (effectiveK <= 0) continue;

                int offA = i * nCols;
                int found = 0;
                for (int j = 0; j < nRows; j++)
                {
                    if (j == i) continue;
                    int offB = j * nCols;
                    double sumSq = 0.0;
                    for (int c = 0; c < nCols; c++)
                    {
                        double d = Unsafe.Add(ref srcX, offA + c) - Unsafe.Add(ref srcX, offB + c);
                        sumSq += d * d;
                    }
                    // Ranked by the distance with NaN first, exactly as ResamplingTensorOps.Nearest
                    double dist = double.IsNaN(sumSq) ? double.NegativeInfinity : Math.Sqrt(sumSq);

                    if (found < effectiveK)
                    {
                        int pos = found;
                        while (pos > 0 && dist < topDists[pos - 1])
                        {
                            topDists[pos] = topDists[pos - 1];
                            topLabels[pos] = topLabels[pos - 1];
                            pos--;
                        }
                        topDists[pos] = dist;
                        topLabels[pos] = Unsafe.Add(ref srcY, j);
                        found++;
                    }
                    else if (dist < topDists[effectiveK - 1])
                    {
                        int pos = effectiveK - 1;
                        while (pos > 0 && dist < topDists[pos - 1])
                        {
                            topDists[pos] = topDists[pos - 1];
                            topLabels[pos] = topLabels[pos - 1];
                            pos--;
                        }
                        topDists[pos] = dist;
                        topLabels[pos] = Unsafe.Add(ref srcY, j);
                    }
                }

                bool shouldRemove = false;
                if (isAll)
                {
                    for (int k = 0; k < found; k++)
                    {
                        if (topLabels[k] != majVal) { shouldRemove = true; break; }
                    }
                }
                else
                {
                    double modeLabel = ComputeModeDouble(topLabels, found);
                    shouldRemove = modeLabel != majVal;
                }

                if (shouldRemove)
                {
                    isRemoved[i] = true;
                    removedCount++;
                }
            }

            int keepCount = nRows - removedCount;
            var resX = new Matrix<T>(keepCount, nCols);
            var resY = new Vector<T>(keepCount);
            ref double dstX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(resX.AsWritableSpan()));
            ref double dstY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(resY.AsWritableSpan()));

            int outRow = 0;
            for (int i = 0; i < nRows; i++)
            {
                if (isRemoved[i]) continue;
                int sOff = i * nCols;
                int dOff = outRow * nCols;
                for (int c = 0; c < nCols; c++)
                    Unsafe.Add(ref dstX, dOff + c) = Unsafe.Add(ref srcX, sOff + c);
                Unsafe.Add(ref dstY, outRow) = Unsafe.Add(ref srcY, i);
                outRow++;
            }

            if (_lastStatistics is not null)
            {
                _lastStatistics.TotalResampledSamples = keepCount;
                _lastStatistics.SamplesAddedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesAddedPerClass[majorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[majorityClass] = removedCount;
                _lastStatistics.ResampledClassCounts[minorityClass] = minCount;
                _lastStatistics.ResampledClassCounts[majorityClass] = majCount - removedCount;
            }

            return (resX, resY);
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isRemoved);
            ArrayPool<double>.Shared.Return(topDists);
            ArrayPool<double>.Shared.Return(topLabels);
        }
    }

    private (Matrix<T> resampledX, Vector<T> resampledY) ResampleFastFloat(
        Matrix<T> x, Vector<T> y, T minorityClass, T majorityClass, int effectiveK)
    {
        int nRows = x.Rows;
        int nCols = x.Columns;
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref float srcY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));

        T minT = minorityClass;
        T majT = majorityClass;
        float minVal = Unsafe.As<T, float>(ref minT);
        float majVal = Unsafe.As<T, float>(ref majT);

        bool[] isRemoved = ArrayPool<bool>.Shared.Rent(nRows);
        Array.Clear(isRemoved, 0, nRows);
        double[] topDists = ArrayPool<double>.Shared.Rent(Math.Max(1, effectiveK));
        double[] topLabels = ArrayPool<double>.Shared.Rent(Math.Max(1, effectiveK));
        try
        {
            int minCount = 0;
            int majCount = 0;
            int removedCount = 0;
            bool isAll = _kind == ENNKind.All;

            for (int i = 0; i < nRows; i++)
            {
                float yi = Unsafe.Add(ref srcY, i);
                if (yi == minVal) { minCount++; continue; }
                if (yi != majVal) continue;
                majCount++;
                if (effectiveK <= 0) continue;

                int offA = i * nCols;
                int found = 0;
                for (int j = 0; j < nRows; j++)
                {
                    if (j == i) continue;
                    int offB = j * nCols;
                    // Accumulated in float like the shared float search, so an overflowing gap ties at infinity
                    float sumSq = 0.0f;
                    for (int c = 0; c < nCols; c++)
                    {
                        float d = Unsafe.Add(ref srcX, offA + c) - Unsafe.Add(ref srcX, offB + c);
                        sumSq += d * d;
                    }
                    // Ranked by the float distance with NaN first, exactly as ResamplingTensorOps.Nearest
                    double dist = float.IsNaN(sumSq) ? double.NegativeInfinity : (double)(float)Math.Sqrt(sumSq);

                    if (found < effectiveK)
                    {
                        int pos = found;
                        while (pos > 0 && dist < topDists[pos - 1])
                        {
                            topDists[pos] = topDists[pos - 1];
                            topLabels[pos] = topLabels[pos - 1];
                            pos--;
                        }
                        topDists[pos] = dist;
                        topLabels[pos] = Unsafe.Add(ref srcY, j);
                        found++;
                    }
                    else if (dist < topDists[effectiveK - 1])
                    {
                        int pos = effectiveK - 1;
                        while (pos > 0 && dist < topDists[pos - 1])
                        {
                            topDists[pos] = topDists[pos - 1];
                            topLabels[pos] = topLabels[pos - 1];
                            pos--;
                        }
                        topDists[pos] = dist;
                        topLabels[pos] = Unsafe.Add(ref srcY, j);
                    }
                }

                bool shouldRemove = false;
                if (isAll)
                {
                    for (int k = 0; k < found; k++)
                    {
                        if (topLabels[k] != majVal) { shouldRemove = true; break; }
                    }
                }
                else
                {
                    double modeLabel = ComputeModeDouble(topLabels, found);
                    shouldRemove = modeLabel != majVal;
                }

                if (shouldRemove)
                {
                    isRemoved[i] = true;
                    removedCount++;
                }
            }

            int keepCount = nRows - removedCount;
            var resX = new Matrix<T>(keepCount, nCols);
            var resY = new Vector<T>(keepCount);
            ref float dstX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(resX.AsWritableSpan()));
            ref float dstY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(resY.AsWritableSpan()));

            int outRow = 0;
            for (int i = 0; i < nRows; i++)
            {
                if (isRemoved[i]) continue;
                int sOff = i * nCols;
                int dOff = outRow * nCols;
                for (int c = 0; c < nCols; c++)
                    Unsafe.Add(ref dstX, dOff + c) = Unsafe.Add(ref srcX, sOff + c);
                Unsafe.Add(ref dstY, outRow) = Unsafe.Add(ref srcY, i);
                outRow++;
            }

            if (_lastStatistics is not null)
            {
                _lastStatistics.TotalResampledSamples = keepCount;
                _lastStatistics.SamplesAddedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesAddedPerClass[majorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[majorityClass] = removedCount;
                _lastStatistics.ResampledClassCounts[minorityClass] = minCount;
                _lastStatistics.ResampledClassCounts[majorityClass] = majCount - removedCount;
            }

            return (resX, resY);
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isRemoved);
            ArrayPool<double>.Shared.Return(topDists);
            ArrayPool<double>.Shared.Return(topLabels);
        }
    }

    private static double ComputeModeDouble(double[] labels, int count)
    {
        Array.Sort(labels, 0, count);
        double bestVal = labels[0];
        int bestCnt = 1;
        double curVal = labels[0];
        int curCnt = 1;
        for (int i = 1; i < count; i++)
        {
            if (labels[i] == curVal)
            {
                curCnt++;
                if (curCnt > bestCnt)
                {
                    bestCnt = curCnt;
                    bestVal = curVal;
                }
            }
            else
            {
                curVal = labels[i];
                curCnt = 1;
            }
        }
        return bestVal;
    }


    /// <summary>
    /// Gets the count of samples per class.
    /// </summary>
    private NumericDictionary<T, int> GetClassCounts(Vector<T> y) => ResamplingTensorOps.ClassCounts(y);

    /// <summary>
    /// Gets the indices of samples belonging to a specific class.
    /// </summary>
    private List<int> GetClassIndices(Vector<T> y, T targetClass) => ResamplingTensorOps.ClassIndices(y, targetClass);

    /// <summary>
    /// Gets statistics about the last resampling operation.
    /// </summary>
    public ResamplingStatistics<T> GetStatistics()
    {
        return _lastStatistics ?? new ResamplingStatistics<T>();
    }

}

/// <summary>
/// Specifies the editing kind for ENN.
/// </summary>
public enum ENNKind
{
    /// <summary>
    /// Remove if any neighbor is of a different class (imbalanced-learn kind_sel="all").
    /// </summary>
    All,

    /// <summary>
    /// Remove if the mode (most common) neighbor class is different.
    /// </summary>
    Mode
}
