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

namespace AiDotNet.Preprocessing.FeatureSelection.Imbalanced;

/// <summary>
/// Class-Weighted Feature Selection for imbalanced datasets.
/// </summary>
/// <remarks>
/// <para>
/// Class-Weighted Feature Selection applies class weights when computing feature
/// scores to give more importance to minority class samples. This helps select
/// features that are discriminative for underrepresented classes.
/// </para>
/// <para><b>For Beginners:</b> In datasets where one class has few examples,
/// normal feature selection might favor features that only work for the common class.
/// This method weights the rare class more heavily, ensuring selected features
/// can identify both common and rare cases.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ClassWeightedFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly ClassWeightingStrategy _weightingStrategy;

    private Vector<T>? _featureScores;
    private Vector<T>? _classWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public ClassWeightingStrategy WeightingStrategy => _weightingStrategy;
    public Vector<T>? FeatureScores => _featureScores;

    /// <summary>
    /// The weight of each class, in ascending order of the (rounded) class labels, like scikit-learn's
    /// <c>compute_class_weight</c> over <c>np.unique(y)</c>.
    /// </summary>
    public Vector<T>? ClassWeights => _classWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ClassWeightedFS(
        int nFeaturesToSelect = 10,
        ClassWeightingStrategy weightingStrategy = ClassWeightingStrategy.Balanced,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        if (!Enum.IsDefined(typeof(ClassWeightingStrategy), weightingStrategy))
            throw new ArgumentException("Weighting strategy must be Balanced, Sqrt or Log.", nameof(weightingStrategy));

        _nFeaturesToSelect = nFeaturesToSelect;
        _weightingStrategy = weightingStrategy;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ClassWeightedFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        if (n == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        var engine = Engine;

        // Classes are the rounded target values, in ascending order
        var classIds = FeatureSelectionInformationOps.ClassIndices(engine.TensorRound(Tensor<T>.FromVector(target)), out int nClasses);
        var membership = engine.TensorOneHot<T>(classIds, nClasses); // [n, C]
        var classCounts = engine.ReduceSum(membership, new[] { 0 }, false); // [C]

        // Compute class weights
        var classWeights = ComputeClassWeights(classCounts, n, nClasses);
        _classWeights = classWeights.ToVector();

        // Compute weighted feature scores
        var scores = ComputeWeightedScores(Tensor<T>.FromMatrix(data), membership, classCounts, classWeights, p);
        _featureScores = scores.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] roundedY = ArrayPool<double>.Shared.Rent(n);
        double[] uniqueVals = ArrayPool<double>.Shared.Rent(n);
        int[] classIds = ArrayPool<int>.Shared.Rent(n);
        int[] classCounts = ArrayPool<int>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        double[]? classWeightsArr = null;
        double[]? classMass = null;
        double[]? classMeans = null;
        double[]? classVars = null;

        try
        {
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double rv = Math.Round(Unsafe.Add(ref yRef, i));
                    roundedY[i] = rv;
                    uniqueVals[i] = rv;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double rv = Math.Round(Unsafe.Add(ref yRef, i));
                    roundedY[i] = rv;
                    uniqueVals[i] = rv;
                }
            }

            Array.Sort(uniqueVals, 0, n);
            int nClasses = 0;
            for (int i = 0; i < n; i++)
            {
                if (nClasses == 0 || uniqueVals[i] != uniqueVals[nClasses - 1])
                    uniqueVals[nClasses++] = uniqueVals[i];
            }

            Array.Clear(classCounts, 0, nClasses);
            for (int i = 0; i < n; i++)
            {
                int cid = Array.BinarySearch(uniqueVals, 0, nClasses, roundedY[i]);
                classIds[i] = cid;
                classCounts[cid]++;
            }

            classWeightsArr = ArrayPool<double>.Shared.Rent(nClasses);
            classMass = ArrayPool<double>.Shared.Rent(nClasses);
            int cp = nClasses * p;
            classMeans = ArrayPool<double>.Shared.Rent(cp);
            classVars = ArrayPool<double>.Shared.Rent(cp);
            Array.Clear(classMeans, 0, cp);
            Array.Clear(classVars, 0, cp);

            double totalWeight = 0.0;
            double nd = n;
            double cd = nClasses;
            var weightVec = new Vector<T>(nClasses);
            var weightSpan = weightVec.AsWritableSpan();

            for (int c = 0; c < nClasses; c++)
            {
                double ratio = nd / (cd * classCounts[c]);
                double w = _weightingStrategy switch
                {
                    ClassWeightingStrategy.Sqrt => Math.Sqrt(ratio),
                    ClassWeightingStrategy.Log => Math.Log(ratio + 1.0),
                    _ => ratio
                };
                classWeightsArr[c] = w;
                double m = w * classCounts[c];
                classMass[c] = m;
                totalWeight += m;
            }

            if (typeof(T) == typeof(double))
            {
                ref double wDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(weightSpan));
                for (int c = 0; c < nClasses; c++)
                    Unsafe.Add(ref wDst, c) = classWeightsArr[c];

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int cBase = classIds[i] * p;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        classMeans[cBase + j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                for (int c = 0; c < nClasses; c++)
                {
                    double invC = 1.0 / classCounts[c];
                    int cBase = c * p;
                    for (int j = 0; j < p; j++)
                        classMeans[cBase + j] *= invC;
                }

                for (int i = 0; i < n; i++)
                {
                    int cBase = classIds[i] * p;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref xRef, rowBase + j) - classMeans[cBase + j];
                        classVars[cBase + j] += d * d;
                    }
                }
            }
            else
            {
                ref float wDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(weightSpan));
                for (int c = 0; c < nClasses; c++)
                    Unsafe.Add(ref wDst, c) = (float)classWeightsArr[c];

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int cBase = classIds[i] * p;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        classMeans[cBase + j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                for (int c = 0; c < nClasses; c++)
                {
                    double invC = 1.0 / classCounts[c];
                    int cBase = c * p;
                    for (int j = 0; j < p; j++)
                        classMeans[cBase + j] *= invC;
                }

                for (int i = 0; i < n; i++)
                {
                    int cBase = classIds[i] * p;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref xRef, rowBase + j) - classMeans[cBase + j];
                        classVars[cBase + j] += d * d;
                    }
                }
            }

            for (int c = 0; c < nClasses; c++)
            {
                double invC = 1.0 / classCounts[c];
                int cBase = c * p;
                for (int j = 0; j < p; j++)
                    classVars[cBase + j] *= invC;
            }

            double invTotalWeight = 1.0 / totalWeight;
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double overallMean = 0.0;
                    double withinVar = 0.0;
                    for (int c = 0; c < nClasses; c++)
                    {
                        double m = classMass[c];
                        overallMean += m * classMeans[c * p + j];
                        withinVar += m * classVars[c * p + j];
                    }
                    overallMean *= invTotalWeight;

                    double betweenVar = 0.0;
                    for (int c = 0; c < nClasses; c++)
                    {
                        double diff = classMeans[c * p + j] - overallMean;
                        betweenVar += classMass[c] * diff * diff;
                    }

                    double sc = withinVar > 1e-10 ? (betweenVar / withinVar) : 0.0;
                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = sc;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double overallMean = 0.0;
                    double withinVar = 0.0;
                    for (int c = 0; c < nClasses; c++)
                    {
                        double m = classMass[c];
                        overallMean += m * classMeans[c * p + j];
                        withinVar += m * classVars[c * p + j];
                    }
                    overallMean *= invTotalWeight;

                    double betweenVar = 0.0;
                    for (int c = 0; c < nClasses; c++)
                    {
                        double diff = classMeans[c * p + j] - overallMean;
                        betweenVar += classMass[c] * diff * diff;
                    }

                    double sc = withinVar > 1e-10 ? (betweenVar / withinVar) : 0.0;
                    float storedScore = (float)sc;
                    scores[j] = storedScore;
                    Unsafe.Add(ref dstRef, j) = storedScore;
                }
            }

            _classWeights = weightVec;
            _featureScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(roundedY);
            ArrayPool<double>.Shared.Return(uniqueVals);
            ArrayPool<int>.Shared.Return(classIds);
            ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<double>.Shared.Return(scores);
            if (classWeightsArr is not null) ArrayPool<double>.Shared.Return(classWeightsArr);
            if (classMass is not null) ArrayPool<double>.Shared.Return(classMass);
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            if (classVars is not null) ArrayPool<double>.Shared.Return(classVars);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
    }

    /// <summary>Class weights from the balanced ratio n / (classes * count) of every class ([C]).</summary>
    private Tensor<T> ComputeClassWeights(Tensor<T> classCounts, int n, int nClasses)
    {
        var engine = Engine;
        var ratio = engine.TensorDivide(
            PreprocessingTensorOps.Filled(new[] { nClasses }, FeatureSelectionTensorOps.Count<T>(n)),
            engine.TensorMultiplyScalar(classCounts, FeatureSelectionTensorOps.Count<T>(nClasses)));

        return _weightingStrategy switch
        {
            ClassWeightingStrategy.Sqrt => engine.TensorSqrt(ratio),
            ClassWeightingStrategy.Log => engine.TensorLog(engine.TensorAddScalar(ratio, NumOps.One)),
            _ => ratio
        };
    }

    /// <summary>
    /// Class-weighted Fisher score per feature: the weighted between-class scatter over the weighted within-class
    /// scatter (population class variances), each class weighted by weight * count; 0 when the within-class
    /// scatter is not above 1e-10.
    /// </summary>
    private Tensor<T> ComputeWeightedScores(Tensor<T> X, Tensor<T> membership, Tensor<T> classCounts, Tensor<T> classWeights, int p)
    {
        var engine = Engine;
        int nClasses = classCounts.Length;
        var counts = engine.Reshape(classCounts, new[] { nClasses, 1 });
        var membershipT = engine.TensorTranspose(membership); // [C, n]

        // Compute class means and (population) class variances
        var classMeans = engine.TensorDivide(engine.TensorMatMul(membershipT, X), counts); // [C, p]
        var residual = engine.TensorSubtract(X, engine.TensorMatMul(membership, classMeans));
        var classVars = engine.TensorDivide(engine.TensorMatMul(membershipT, engine.TensorSquare(residual)), counts); // [C, p]

        // Compute weighted Fisher score for each feature
        var classMass = engine.Reshape(engine.TensorMultiply(classWeights, classCounts), new[] { 1, nClasses }); // weight * count
        T totalWeight = engine.TensorSum(classMass);
        var overallMean = engine.TensorDivideScalar(engine.TensorMatMul(classMass, classMeans), totalWeight); // [1, p]
        var betweenVar = engine.Reshape(engine.TensorMatMul(classMass, engine.TensorSquare(engine.TensorSubtract(classMeans, overallMean))), new[] { p });
        var withinVar = engine.Reshape(engine.TensorMatMul(classMass, classVars), new[] { p });

        var defined = engine.TensorGreaterThan(withinVar, NumOps.FromDouble(1e-10));
        var safeWithin = engine.TensorWhere(defined, withinVar, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        return engine.TensorWhere(defined, engine.TensorDivide(betweenVar, safeWithin), new Tensor<T>(new[] { p }));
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
            throw new InvalidOperationException("ClassWeightedFS has not been fitted.");

        foreach (int column in _selectedIndices)
        {
            if ((uint)column >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(nameof(data), $"Selected feature index {column} is outside the input columns [0, {data.Columns}).");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ClassWeightedFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ClassWeightedFS has not been fitted.");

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
