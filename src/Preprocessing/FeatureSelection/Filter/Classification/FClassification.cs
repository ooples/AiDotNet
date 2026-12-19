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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Classification;

/// <summary>
/// F-statistic based feature selection for classification (ANOVA F-test).
/// </summary>
/// <remarks>
/// <para>
/// F-Classification uses ANOVA F-test to score features based on their ability
/// to discriminate between class means. Features with high F-scores have
/// significantly different means across classes.
/// </para>
/// <para><b>For Beginners:</b> The F-test checks if the average values of a feature
/// are different across classes. If class A has very different values than class B
/// for a feature, that feature gets a high score because it helps tell the classes apart.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FClassification<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fScores;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FScores => _fScores;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FClassification(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FClassification requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;

        if (n > 0 && p > 0 && engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitFastDouble(data, target, n, p);
                IsFitted = true;
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitFastFloat(data, target, n, p);
                IsFitted = true;
                return;
            }
        }

        var X = Tensor<T>.FromMatrix(data);

        // Group samples by class (rounded target values)
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length; // Number of classes
        var membership = PreprocessingTensorOps.ClassOneHot<T>(classIndex, k);

        // Between-group and within-group sums of squares
        // Class sizes and means counted exactly (a Half sum of the 0/1 membership stops at 2048)
        var groupMeans = FeatureScoringTensorOps.GroupMeans(membership, X, out var counts);
        var countColumn = engine.TensorBroadcastTo(engine.Reshape(counts, new[] { k, 1 }), new[] { k, p });
        var overallMean = engine.TensorBroadcastTo(engine.ReduceMean(X, new[] { 0 }, true), new[] { k, p });
        var ssBetween = engine.ReduceSum(engine.TensorMultiply(
            engine.TensorSquare(engine.TensorSubtract(groupMeans, overallMean)), countColumn), new[] { 0 }, false);
        var ssWithin = engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(X,
            engine.TensorIndexSelect(groupMeans, new Tensor<int>(classIndex, new[] { n }), 0))), new[] { 0 }, false);

        // Compute F-statistic (0 when the within-group mean square is not above 1e-10)
        int dfBetween = k - 1;
        int dfWithin = n - k;
        var zeros = new Tensor<T>(new[] { p });
        var msBetween = dfBetween > 0 ? engine.TensorDivideScalar(ssBetween, NumOps.FromDouble(dfBetween)) : zeros;
        var msWithin = dfWithin > 0 ? engine.TensorDivideScalar(ssWithin, NumOps.FromDouble(dfWithin)) : zeros;
        var usable = engine.TensorGreaterThan(msWithin, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var fScores = engine.TensorWhere(usable, engine.TensorDivide(msBetween,
            engine.TensorWhere(usable, msWithin, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One))), zeros);

        _fScores = fScores.ToVector();
        // scipy.stats.f.sf; a degenerate split (one class, or no within-class degrees of freedom) keeps p = 1
        _pValues = (dfBetween > 0 && dfWithin > 0
            ? FilterStatisticTensorOps.FSurvival(fScores, dfBetween, dfWithin)
            : PreprocessingTensorOps.Filled(new[] { p }, NumOps.One)).ToVector();

        // Select top features by F-score
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(fScores, numToSelect);

        IsFitted = true;
    }

    private void FitFastDouble(Matrix<T> data, Vector<T> target, int n, int p)
    {
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));

        int[] counts = ArrayPool<int>.Shared.Rent(k);
        Array.Clear(counts, 0, k);
        for (int i = 0; i < n; i++) counts[classIndex[i]]++;

        double[] groupSums = ArrayPool<double>.Shared.Rent(k);
        double[] groupMeans = ArrayPool<double>.Shared.Rent(k);
        double[] scoreArr = ArrayPool<double>.Shared.Rent(p);
        var fVec = new Vector<T>(p);
        ref double dstF = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
        T tolT = PreprocessingTensorOps.Tolerance<T>(1e-10);
        double tol = Unsafe.As<T, double>(ref tolT);

        int dfBetween = k - 1;
        int dfWithin = n - k;
        try
        {
            for (int j = 0; j < p; j++)
            {
                Array.Clear(groupSums, 0, k);
                double totalSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref srcX, i * p + j);
                    totalSum += v;
                    groupSums[classIndex[i]] += v;
                }
                double overallMean = totalSum / n;
                double ssBetween = 0.0;
                for (int c = 0; c < k; c++)
                {
                    int cnt = counts[c];
                    double gm = cnt > 0 ? groupSums[c] / cnt : 0.0;
                    groupMeans[c] = gm;
                    double dm = gm - overallMean;
                    ssBetween += cnt * dm * dm;
                }
                double ssWithin = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double diff = Unsafe.Add(ref srcX, i * p + j) - groupMeans[classIndex[i]];
                    ssWithin += diff * diff;
                }
                double msBetween = dfBetween > 0 ? ssBetween / dfBetween : 0.0;
                double msWithin = dfWithin > 0 ? ssWithin / dfWithin : 0.0;
                double fScore = msWithin > tol ? msBetween / msWithin : 0.0;
                Unsafe.Add(ref dstF, j) = fScore;
                scoreArr[j] = fScore;
            }

            _fScores = fVec;
            _pValues = (dfBetween > 0 && dfWithin > 0
                ? FilterStatisticTensorOps.FSurvival(Tensor<T>.FromVector(fVec), dfBetween, dfWithin)
                : PreprocessingTensorOps.Filled(new[] { p }, NumOps.One)).ToVector();
            _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(counts);
            ArrayPool<double>.Shared.Return(groupSums);
            ArrayPool<double>.Shared.Return(groupMeans);
            ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private void FitFastFloat(Matrix<T> data, Vector<T> target, int n, int p)
    {
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));

        int[] counts = ArrayPool<int>.Shared.Rent(k);
        Array.Clear(counts, 0, k);
        for (int i = 0; i < n; i++) counts[classIndex[i]]++;

        double[] groupSums = ArrayPool<double>.Shared.Rent(k);
        double[] groupMeans = ArrayPool<double>.Shared.Rent(k);
        double[] scoreArr = ArrayPool<double>.Shared.Rent(p);
        var fVec = new Vector<T>(p);
        ref float dstF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
        T tolT = PreprocessingTensorOps.Tolerance<T>(1e-10);
        double tol = Unsafe.As<T, float>(ref tolT);

        int dfBetween = k - 1;
        int dfWithin = n - k;
        try
        {
            for (int j = 0; j < p; j++)
            {
                Array.Clear(groupSums, 0, k);
                double totalSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref srcX, i * p + j);
                    totalSum += v;
                    groupSums[classIndex[i]] += v;
                }
                double overallMean = totalSum / n;
                double ssBetween = 0.0;
                for (int c = 0; c < k; c++)
                {
                    int cnt = counts[c];
                    double gm = cnt > 0 ? groupSums[c] / cnt : 0.0;
                    groupMeans[c] = gm;
                    double dm = gm - overallMean;
                    ssBetween += cnt * dm * dm;
                }
                double ssWithin = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double diff = Unsafe.Add(ref srcX, i * p + j) - groupMeans[classIndex[i]];
                    ssWithin += diff * diff;
                }
                double msBetween = dfBetween > 0 ? ssBetween / dfBetween : 0.0;
                double msWithin = dfWithin > 0 ? ssWithin / dfWithin : 0.0;
                double fScore = msWithin > tol ? msBetween / msWithin : 0.0;
                Unsafe.Add(ref dstF, j) = (float)fScore;
                scoreArr[j] = fScore;
            }

            _fScores = fVec;
            _pValues = (dfBetween > 0 && dfWithin > 0
                ? FilterStatisticTensorOps.FSurvival(Tensor<T>.FromVector(fVec), dfBetween, dfWithin)
                : PreprocessingTensorOps.Filled(new[] { p }, NumOps.One)).ToVector();
            _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(counts);
            ArrayPool<double>.Shared.Return(groupSums);
            ArrayPool<double>.Shared.Return(groupMeans);
            ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private static int[] SelectTopKIndices(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, 0, p, new DescScoreComparer(scores));
            var sel = new int[k];
            Array.Copy(order, 0, sel, 0, k);
            Array.Sort(sel);
            return sel;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private sealed class DescScoreComparer : IComparer<int>
    {
        private readonly double[] _scores;
        public DescScoreComparer(double[] scores) => _scores = scores;
        public int Compare(int a, int b)
        {
            int cmp = _scores[b].CompareTo(_scores[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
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
            throw new InvalidOperationException("FClassification has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int numRows = data.Rows;
            int numCols = _selectedIndices.Length;
            var outMat = new Matrix<T>(numRows, numCols);
            if (numRows == 0 || numCols == 0) return outMat;
            int srcCols = data.Columns;
            var srcSpan = data.AsSpan();
            var dstSpan = outMat.AsWritableSpan();
            var sel = _selectedIndices;
            for (int i = 0; i < numRows; i++)
            {
                int sRow = i * srcCols;
                int dRow = i * numCols;
                for (int j = 0; j < numCols; j++)
                    dstSpan[dRow + j] = srcSpan[sRow + sel[j]];
            }
            return outMat;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FClassification does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FClassification has not been fitted.");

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
