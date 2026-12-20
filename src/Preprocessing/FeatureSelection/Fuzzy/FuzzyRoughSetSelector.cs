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

namespace AiDotNet.Preprocessing.FeatureSelection.Fuzzy;

/// <summary>
/// Fuzzy Rough Set Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines fuzzy set theory with rough set theory to handle both uncertainty
/// and vagueness in data. Uses fuzzy equivalence relations to compute fuzzy
/// positive regions and find feature reducts.
/// </para>
/// <para><b>For Beginners:</b> Traditional rough sets use sharp boundaries
/// (same/different), but real data often has degrees of similarity. Fuzzy
/// rough sets allow saying "these objects are 80% similar" instead of just
/// "same" or "different". This gives more nuanced feature selection.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FuzzyRoughSetSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _maxFeatures;
    private readonly double _sigma;

    private Vector<T>? _fuzzyDependencies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int MaxFeatures => _maxFeatures;
    public double Sigma => _sigma;
    public Vector<T>? FuzzyDependencies => _fuzzyDependencies;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FuzzyRoughSetSelector(
        int maxFeatures = 20,
        double sigma = 0.2,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (maxFeatures < 1)
            throw new ArgumentException("Max features must be at least 1.", nameof(maxFeatures));
        if (sigma <= 0)
            throw new ArgumentException("Sigma must be positive.", nameof(sigma));

        _maxFeatures = maxFeatures;
        _sigma = sigma;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FuzzyRoughSetSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var x = FeatureScoringTensorOps.RangeScaled(FilterStatisticTensorOps.AsTensor(data));
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        var classOneHot = FilterStatisticTensorOps.ClassOneHot<T>(classIndex, classCount);
        var decision = Engine.TensorMatMul(classOneHot, Engine.TensorTranspose(classOneHot));
        int n = data.Rows;

        // The [n, n] similarity of a feature is built when it is needed and reduced at once, so at most a few
        // [n, n] grids are alive (keeping all p of them was 40 GB of double at n = 10000, p = 50)
        // Individual feature fuzzy dependency, and the similarity of all features together (their minimum)
        var single = new T[p];
        var all = FilterStatisticTensorOps.Filled(new[] { n, n }, NumOps.One);
        for (int j = 0; j < p; j++)
        {
            var similarity = FeatureSimilarity(x, j);
            single[j] = FuzzyDependency(similarity, decision);
            all = Engine.TensorMin(all, similarity);
        }

        var individual = new Tensor<T>(single, new[] { p });
        _fuzzyDependencies = individual.ToVector();

        // Greedy forward selection based on fuzzy dependency
        var fullDependency = Scalar(NumOps.Subtract(FuzzyDependency(all, decision), NumOps.FromDouble(1e-6)));
        var current = Scalar(NumOps.Zero);
        var selectedSimilarity = FilterStatisticTensorOps.Filled(new[] { n, n }, NumOps.One);
        T excluded = NumOps.FromDouble(double.NegativeInfinity);
        var selected = new HashSet<int>();
        while (selected.Count < _maxFeatures && Engine.TensorLessThan(current, fullDependency).Cast<int>().ToArray()[0] == 1)
        {
            var candidates = new T[p];
            for (int j = 0; j < p; j++)
                candidates[j] = selected.Contains(j)
                    ? excluded
                    : FuzzyDependency(Engine.TensorMin(selectedSimilarity, FeatureSimilarity(x, j)), decision);

            // the first candidate with the highest dependency, if it improves on the current one
            var scores = new Tensor<T>(candidates, new[] { p });
            int bestFeature = FilterStatisticTensorOps.FirstArgMax(scores);
            var best = FeatureScoringTensorOps.Entries(scores, new[] { bestFeature });
            if (Engine.TensorGreaterThan(best, current).Cast<int>().ToArray()[0] == 0)
                break;

            selected.Add(bestFeature);
            selectedSimilarity = Engine.TensorMin(selectedSimilarity, FeatureSimilarity(x, bestFeature));
            current = best;
        }

        _selectedIndices = selected.OrderBy(j => j).ToArray();

        // If not enough features selected, add by individual dependency
        if (_selectedIndices.Length < Math.Min(_maxFeatures, p))
        {
            var chosen = _selectedIndices;
            var remaining = PreprocessingTensorOps.StableOrder(individual, descending: true)
                .Except(chosen)
                .Take(_maxFeatures - chosen.Length);
            _selectedIndices = chosen.Concat(remaining).OrderBy(j => j).ToArray();
        }
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int nn = n * n;
        var scaledCols = ArrayPool<double>.Shared.Rent(p * n);
        var classId = ArrayPool<int>.Shared.Rent(n);
        var allSim = ArrayPool<double>.Shared.Rent(nn);
        var selSim = ArrayPool<double>.Shared.Rent(nn);
        var single = ArrayPool<double>.Shared.Rent(p);
        var rowMax = ArrayPool<double>.Shared.Rent(n);
        var isSelected = ArrayPool<bool>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            bool isDouble = typeof(T) == typeof(double);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            // Map target values to class IDs
            var classMap = new Dictionary<double, int>();
            int nextClass = 0;
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    if (!classMap.TryGetValue(v, out int cid))
                    {
                        cid = nextClass++;
                        classMap[v] = cid;
                    }
                    classId[i] = cid;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    if (!classMap.TryGetValue(v, out int cid))
                    {
                        cid = nextClass++;
                        classMap[v] = cid;
                    }
                    classId[i] = cid;
                }
            }

            // Range-scale each feature column into column-major scaledCols [p, n]
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double min = double.PositiveInfinity;
                double max = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        scaledCols[colOff + i] = v;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        scaledCols[colOff + i] = v;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                }
                double range = max - min;
                if (range > 1e-10)
                {
                    for (int i = 0; i < n; i++)
                        scaledCols[colOff + i] = (scaledCols[colOff + i] - min) / range;
                }
                else
                {
                    Array.Clear(scaledCols, colOff, n);
                }
            }

            double negInvTwoSigmaSq = -1.0 / (2.0 * _sigma * _sigma);
            double invN = 1.0 / n;

            for (int i = 0; i < nn; i++)
            {
                allSim[i] = 1.0;
                selSim[i] = 1.0;
            }

            // Individual feature fuzzy dependencies + all-feature minimum similarity
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                Array.Clear(rowMax, 0, n);
                for (int i = 0; i < n; i++)
                {
                    double xi = scaledCols[colOff + i];
                    int ci = classId[i];
                    int rowI = i * n;
                    for (int k = i + 1; k < n; k++)
                    {
                        if (classId[k] == ci) continue;
                        double d = xi - scaledCols[colOff + k];
                        double s = Math.Exp(d * d * negInvTwoSigmaSq);
                        if (s > rowMax[i]) rowMax[i] = s;
                        if (s > rowMax[k]) rowMax[k] = s;
                        int idx1 = rowI + k;
                        if (s < allSim[idx1])
                        {
                            allSim[idx1] = s;
                            allSim[k * n + i] = s;
                        }
                    }
                }
                double sumLower = 0.0;
                for (int i = 0; i < n; i++)
                    sumLower += 1.0 - rowMax[i];
                single[j] = sumLower * invN;
            }

            var depVec = new Vector<T>(p);
            var dvSpan = depVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dvSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dvD, j) = single[j];
            }
            else
            {
                ref float dvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dvSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dvF, j) = (float)single[j];
            }
            _fuzzyDependencies = depVec;

            // Full dependency from allSim
            Array.Clear(rowMax, 0, n);
            for (int i = 0; i < n; i++)
            {
                int ci = classId[i];
                int rowI = i * n;
                for (int k = i + 1; k < n; k++)
                {
                    if (classId[k] == ci) continue;
                    double s = allSim[rowI + k];
                    if (s > rowMax[i]) rowMax[i] = s;
                    if (s > rowMax[k]) rowMax[k] = s;
                }
            }
            double fullLowerSum = 0.0;
            for (int i = 0; i < n; i++)
                fullLowerSum += 1.0 - rowMax[i];
            double fullDep = fullLowerSum * invN - 1e-6;

            // Greedy forward selection
            Array.Clear(isSelected, 0, p);
            int selectedCount = 0;
            double current = 0.0;
            while (selectedCount < _maxFeatures && current < fullDep)
            {
                int bestFeature = -1;
                double bestScore = double.NegativeInfinity;

                for (int j = 0; j < p; j++)
                {
                    if (isSelected[j]) continue;
                    int colOff = j * n;
                    Array.Clear(rowMax, 0, n);
                    for (int i = 0; i < n; i++)
                    {
                        double xi = scaledCols[colOff + i];
                        int ci = classId[i];
                        int rowI = i * n;
                        for (int k = i + 1; k < n; k++)
                        {
                            if (classId[k] == ci) continue;
                            double d = xi - scaledCols[colOff + k];
                            double s = Math.Exp(d * d * negInvTwoSigmaSq);
                            double prev = selSim[rowI + k];
                            double m = s < prev ? s : prev;
                            if (m > rowMax[i]) rowMax[i] = m;
                            if (m > rowMax[k]) rowMax[k] = m;
                        }
                    }
                    double sumLower = 0.0;
                    for (int i = 0; i < n; i++)
                        sumLower += 1.0 - rowMax[i];
                    double dep = sumLower * invN;
                    if (dep > bestScore)
                    {
                        bestScore = dep;
                        bestFeature = j;
                    }
                }

                if (bestFeature < 0 || !(bestScore > current))
                    break;

                isSelected[bestFeature] = true;
                selectedCount++;
                current = bestScore;

                int bestOff = bestFeature * n;
                for (int i = 0; i < n; i++)
                {
                    double xi = scaledCols[bestOff + i];
                    int ci = classId[i];
                    int rowI = i * n;
                    for (int k = i + 1; k < n; k++)
                    {
                        if (classId[k] == ci) continue;
                        double d = xi - scaledCols[bestOff + k];
                        double s = Math.Exp(d * d * negInvTwoSigmaSq);
                        int idx1 = rowI + k;
                        if (s < selSim[idx1])
                        {
                            selSim[idx1] = s;
                            selSim[k * n + i] = s;
                        }
                    }
                }
            }

            int targetCount = Math.Min(_maxFeatures, p);
            if (selectedCount < targetCount)
            {
                for (int j = 0; j < p; j++)
                    idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = single[b].CompareTo(single[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                for (int r = 0; r < p && selectedCount < targetCount; r++)
                {
                    int cand = idxBuf[r];
                    if (!isSelected[cand])
                    {
                        isSelected[cand] = true;
                        selectedCount++;
                    }
                }
            }

            var selected = new int[selectedCount];
            int pos = 0;
            for (int j = 0; j < p; j++)
            {
                if (isSelected[j])
                    selected[pos++] = j;
            }
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scaledCols);
            ArrayPool<int>.Shared.Return(classId);
            ArrayPool<double>.Shared.Return(allSim);
            ArrayPool<double>.Shared.Return(selSim);
            ArrayPool<double>.Shared.Return(single);
            ArrayPool<double>.Shared.Return(rowMax);
            ArrayPool<bool>.Shared.Return(isSelected);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    // Gaussian similarity exp(-(x_i - x_k)^2 / (2 sigma^2)) of every pair of rows on feature j ([n, n])
    private Tensor<T> FeatureSimilarity(Tensor<T> x, int j)
    {
        var column = PreprocessingTensorOps.ColumnVector(x, j);
        int n = column.Length;
        var difference = Engine.TensorSubtract(
            FilterStatisticTensorOps.ColumnBroadcast(column, n), FilterStatisticTensorOps.RowBroadcast(column, n));
        return Engine.TensorExp(Engine.TensorMultiplyScalar(
            Engine.TensorSquare(difference), NumOps.FromDouble(-1.0 / (2 * _sigma * _sigma))));
    }

    // Fuzzy dependency: the mean over objects of the lower approximation min_{k != i} min(1, 1 - S_ik + D_ik)
    // (Lukasiewicz implication of the crisp decision relation D by the similarity S)
    private T FuzzyDependency(Tensor<T> similarity, Tensor<T> decision)
    {
        T one = NumOps.One;
        int n = similarity.Shape[0];
        var implication = Engine.TensorMin(Engine.TensorAddScalar(Engine.TensorSubtract(decision, similarity), one), one);
        implication = Engine.TensorWhere(Engine.TensorEye<T>(n), FilterStatisticTensorOps.FilledLike(implication, one), implication);
        var lower = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(implication), new[] { 1 }, false));
        return Engine.TensorMean(lower);
    }

    private static Tensor<T> Scalar(T value) => new Tensor<T>(new[] { value }, new[] { 1 });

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
            throw new InvalidOperationException("FuzzyRoughSetSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FuzzyRoughSetSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FuzzyRoughSetSelector has not been fitted.");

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
