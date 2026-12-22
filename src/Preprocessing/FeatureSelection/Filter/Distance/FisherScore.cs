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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Distance;

/// <summary>
/// Fisher Score feature selection for classification.
/// </summary>
/// <remarks>
/// <para>
/// Fisher Score measures the discriminative power of each feature by computing
/// the ratio of between-class variance to within-class variance.
/// </para>
/// <para>
/// For feature f, the Fisher Score is:
/// <code>
/// FisherScore(f) = Sum_c( n_c * (μ_c - μ)² ) / Sum_c( n_c * σ_c² )
/// </code>
/// where μ_c is the mean of feature f in class c, μ is the global mean,
/// σ_c² is the variance in class c, and n_c is the class size.
/// </para>
/// <para><b>For Beginners:</b> Fisher Score answers the question:
/// "How well does this feature separate different classes?"
///
/// A high Fisher Score means:
/// - Classes have very different average values for this feature (high between-class variance)
/// - Within each class, values are similar (low within-class variance)
///
/// Example: If predicting "is_spam", a feature like "number of exclamation marks"
/// might have a high Fisher Score because spam emails have many (!!!!) while
/// normal emails have few.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FisherScore<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    // Fitted parameters
    private Vector<T>? _scores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the number of features to select.
    /// </summary>
    public int NFeaturesToSelect => _nFeaturesToSelect;

    /// <summary>
    /// Gets the computed Fisher Scores for each feature.
    /// </summary>
    public Vector<T>? Scores => _scores;

    /// <summary>
    /// Gets the indices of selected features.
    /// </summary>
    public int[]? SelectedIndices => _selectedIndices;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="FisherScore{T}"/>.
    /// </summary>
    /// <param name="nFeaturesToSelect">Number of features to select. Defaults to 10.</param>
    /// <param name="columnIndices">The column indices to evaluate, or null for all columns.</param>
    public FisherScore(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
        {
            throw new ArgumentException("Number of features to select must be at least 1.", nameof(nFeaturesToSelect));
        }

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <summary>
    /// Fits the selector (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FisherScore requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits Fisher Score by computing discriminative power for each feature.
    /// </summary>
    /// <param name="data">The feature matrix.</param>
    /// <param name="target">The target values (class labels).</param>
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
        {
            throw new ArgumentException("Target length must match the number of rows in data.");
        }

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

        var y = Tensor<T>.FromVector(target);

        // Group by class (distinct target values)
        var classLabels = PreprocessingTensorOps.SortedUnique(y);
        var classIndex = PreprocessingTensorOps.LookupSorted(classLabels, y, out _);

        // Fisher Score = between-class / within-class sum of squares; when within is not above 1e-10 the score is
        // T.MaxValue if between exceeds 1e-10 (classes perfectly separated) and 0 otherwise
        var betweenClassSum = FeatureScoringTensorOps.ClassScatter(Tensor<T>.FromMatrix(data), classIndex,
            classLabels.Length, out var withinClassSum);
        var shape = new[] { p };
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var usable = engine.TensorGreaterThan(withinClassSum, epsilon);
        var degenerate = engine.TensorWhere(engine.TensorGreaterThan(betweenClassSum, epsilon),
            PreprocessingTensorOps.Filled(shape, NumOps.MaxValue), new Tensor<T>(shape));
        var scores = engine.TensorWhere(usable, engine.TensorDivide(betweenClassSum,
            engine.TensorWhere(usable, withinClassSum, PreprocessingTensorOps.Filled(shape, NumOps.One))), degenerate);
        _scores = scores.ToVector();

        // Select top features
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, nToSelect);

        IsFitted = true;
    }

    private void FitFastDouble(Matrix<T> data, Vector<T> target, int n, int p)
    {
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double srcY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));

        // Each rental happens inside the try whose finally returns it, so a failing later Rent cannot strand it
        double[]? uniq = null;
        int[]? classIndex = null;
        double[]? scoreArr = null;
        try
        {
            uniq = ArrayPool<double>.Shared.Rent(n);
            classIndex = ArrayPool<int>.Shared.Rent(n);
            scoreArr = ArrayPool<double>.Shared.Rent(p);
            for (int i = 0; i < n; i++) uniq[i] = Unsafe.Add(ref srcY, i);
            Array.Sort(uniq, 0, n);
            int k = 1;
            for (int i = 1; i < n; i++)
            {
                if (uniq[i] != uniq[k - 1]) uniq[k++] = uniq[i];
            }

            int[]? counts = null;
            double[]? groupSums = null;
            double[]? groupMeans = null;
            try
            {
                counts = ArrayPool<int>.Shared.Rent(k);
                Array.Clear(counts, 0, k);
                groupSums = ArrayPool<double>.Shared.Rent(k);
                groupMeans = ArrayPool<double>.Shared.Rent(k);
                for (int i = 0; i < n; i++)
                {
                    int ci = Array.BinarySearch(uniq, 0, k, Unsafe.Add(ref srcY, i));
                    classIndex[i] = ci;
                    counts[ci]++;
                }

                var scoresVec = new Vector<T>(p);
                ref double dstScores = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresVec.AsWritableSpan()));
                T epsT = PreprocessingTensorOps.Tolerance<T>(1e-10);
                double eps = Unsafe.As<T, double>(ref epsT);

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
                    double between = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        int cnt = counts[c];
                        double gm = cnt > 0 ? groupSums[c] / cnt : 0.0;
                        groupMeans[c] = gm;
                        double dm = gm - overallMean;
                        between += cnt * dm * dm;
                    }
                    double within = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double diff = Unsafe.Add(ref srcX, i * p + j) - groupMeans[classIndex[i]];
                        within += diff * diff;
                    }
                    double score = within > eps ? between / within : (between > eps ? double.MaxValue : 0.0);
                    Unsafe.Add(ref dstScores, j) = score;
                    scoreArr[j] = score;
                }

                _scores = scoresVec;
                _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
            }
            finally
            {
                if (counts is not null) ArrayPool<int>.Shared.Return(counts);
                if (groupSums is not null) ArrayPool<double>.Shared.Return(groupSums);
                if (groupMeans is not null) ArrayPool<double>.Shared.Return(groupMeans);
            }
        }
        finally
        {
            if (uniq is not null) ArrayPool<double>.Shared.Return(uniq);
            if (classIndex is not null) ArrayPool<int>.Shared.Return(classIndex);
            if (scoreArr is not null) ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private void FitFastFloat(Matrix<T> data, Vector<T> target, int n, int p)
    {
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float srcY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        // Each rental happens inside the try whose finally returns it, so a failing later Rent cannot strand it
        float[]? uniq = null;
        int[]? classIndex = null;
        double[]? scoreArr = null;
        try
        {
            uniq = ArrayPool<float>.Shared.Rent(n);
            classIndex = ArrayPool<int>.Shared.Rent(n);
            scoreArr = ArrayPool<double>.Shared.Rent(p);
            for (int i = 0; i < n; i++) uniq[i] = Unsafe.Add(ref srcY, i);
            Array.Sort(uniq, 0, n);
            int k = 1;
            for (int i = 1; i < n; i++)
            {
                if (uniq[i] != uniq[k - 1]) uniq[k++] = uniq[i];
            }

            int[]? counts = null;
            double[]? groupSums = null;
            double[]? groupMeans = null;
            try
            {
                counts = ArrayPool<int>.Shared.Rent(k);
                Array.Clear(counts, 0, k);
                groupSums = ArrayPool<double>.Shared.Rent(k);
                groupMeans = ArrayPool<double>.Shared.Rent(k);
                for (int i = 0; i < n; i++)
                {
                    int ci = Array.BinarySearch(uniq, 0, k, Unsafe.Add(ref srcY, i));
                    classIndex[i] = ci;
                    counts[ci]++;
                }

                var scoresVec = new Vector<T>(p);
                ref float dstScores = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresVec.AsWritableSpan()));
                T epsT = PreprocessingTensorOps.Tolerance<T>(1e-10);
                double eps = Unsafe.As<T, float>(ref epsT);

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
                    double between = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        int cnt = counts[c];
                        double gm = cnt > 0 ? groupSums[c] / cnt : 0.0;
                        groupMeans[c] = gm;
                        double dm = gm - overallMean;
                        between += cnt * dm * dm;
                    }
                    double within = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double diff = Unsafe.Add(ref srcX, i * p + j) - groupMeans[classIndex[i]];
                        within += diff * diff;
                    }
                    double score = within > eps ? between / within : (between > eps ? float.MaxValue : 0.0);
                    Unsafe.Add(ref dstScores, j) = (float)score;
                    scoreArr[j] = score;
                }

                _scores = scoresVec;
                _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
            }
            finally
            {
                if (counts is not null) ArrayPool<int>.Shared.Return(counts);
                if (groupSums is not null) ArrayPool<double>.Shared.Return(groupSums);
                if (groupMeans is not null) ArrayPool<double>.Shared.Return(groupMeans);
            }
        }
        finally
        {
            if (uniq is not null) ArrayPool<float>.Shared.Return(uniq);
            if (classIndex is not null) ArrayPool<int>.Shared.Return(classIndex);
            if (scoreArr is not null) ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private static int[] SelectTopKIndices(double[] scores, int p, int k) =>
        FilterFastPathOps.TopKIndicesSorted<T>(scores, p, k);

    /// <summary>
    /// Fits and transforms the data.
    /// </summary>
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <summary>
    /// Transforms the data by selecting Fisher-scored features.
    /// </summary>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
        {
            throw new InvalidOperationException("FisherScore has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int numRows = data.Rows;
            int numCols = _selectedIndices.Length;
            var outMat = new Matrix<T>(numRows, numCols);
            if (numRows == 0 || numCols == 0) return outMat;
            int srcCols = data.Columns;
            FilterFastPathOps.ValidateSelectedColumns(_selectedIndices, srcCols);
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

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FisherScore does not support inverse transformation.");
    }

    /// <summary>
    /// Gets a boolean mask indicating which features are selected.
    /// </summary>
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
        {
            throw new InvalidOperationException("FisherScore has not been fitted.");
        }

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
        {
            mask[idx] = true;
        }

        return mask;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
        {
            return Array.Empty<string>();
        }

        if (inputFeatureNames is null)
        {
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();
        }

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
