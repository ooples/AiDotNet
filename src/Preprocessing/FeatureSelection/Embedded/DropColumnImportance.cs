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

namespace AiDotNet.Preprocessing.FeatureSelection.Embedded;

/// <summary>
/// Drop Column Importance feature selection by measuring score decrease when dropping features.
/// </summary>
/// <remarks>
/// <para>
/// Drop Column Importance measures the decrease in model performance when each feature is
/// completely removed from the dataset and the model is retrained. Unlike permutation
/// importance, this captures the feature's contribution to model learning, not just prediction.
/// </para>
/// <para><b>For Beginners:</b> Instead of shuffling a feature (like permutation importance),
/// you completely remove it and retrain the model from scratch. If the model performs much
/// worse without a feature, that feature is important for learning. This is more thorough
/// but also more computationally expensive since you retrain for each feature.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DropColumnImportance<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly Func<Matrix<T>, Vector<T>, T>? _scorer;
    private readonly int _nFolds;

    private Vector<T>? _importances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private T _baselineScore = MathHelper.GetNumericOperations<T>().Zero;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? Importances => _importances;
    public T BaselineScore => _baselineScore;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DropColumnImportance(
        int nFeaturesToSelect = 10,
        Func<Matrix<T>, Vector<T>, T>? scorer = null,
        int nFolds = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _scorer = scorer;
        _nFolds = nFolds;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DropColumnImportance requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (_scorer is null
            && data.Rows > 0 && p > 0 && _nFolds > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, p);
            return;
        }

        var scorer = _scorer ?? DefaultCVScorer;

        // Compute baseline score with all features
        _baselineScore = scorer(data, target);

        // For each feature, drop it and measure score decrease
        var droppedScores = new T[p];
        var allColumns = Enumerable.Range(0, p).ToArray();
        for (int j = 0; j < p; j++)
        {
            int dropped = j;
            var droppedData = PreprocessingTensorOps.SelectColumns(data, allColumns.Where(c => c != dropped).ToArray());
            droppedScores[j] = scorer(droppedData, target);
        }

        var importances = Engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { p }, _baselineScore),
            new Tensor<T>(droppedScores, new[] { p }));
        _importances = importances.ToVector();

        // Select top features by importance
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(importances, numToSelect);

        IsFitted = true;
    }

    private T DefaultCVScorer(Matrix<T> data, Vector<T> target)
    {
        // Cross-validated R² score over contiguous folds (the last fold takes the remainder)
        var engine = Engine;
        int n = data.Rows;
        int p = data.Columns;
        int foldSize = n / _nFolds;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        var totalScore = new Tensor<T>(new[] { 1 });

        for (int fold = 0; fold < _nFolds; fold++)
        {
            int testStart = fold * foldSize;
            int testEnd = fold == _nFolds - 1 ? n : (fold + 1) * foldSize;
            int testCount = testEnd - testStart;
            int trainCount = n - testCount;

            if (trainCount > 0 && testCount > 0 && p > 0)
            {
                var trainRows = Enumerable.Range(0, n).Where(i => i < testStart || i >= testEnd).ToArray();
                var trainIndex = new Tensor<int>(trainRows, new[] { trainCount });
                var score = ComputeR2Score(
                    engine.TensorIndexSelect(X, trainIndex, 0), engine.TensorIndexSelect(y, trainIndex, 0),
                    engine.TensorSlice(X, new[] { testStart, 0 }, new[] { testCount, p }),
                    engine.TensorSlice(y, new[] { testStart }, new[] { testCount }));
                totalScore = engine.TensorAdd(totalScore, score);
            }
        }

        return NumOps.Divide(engine.TensorSum(totalScore), NumOps.FromDouble(_nFolds));
    }

    /// <summary>
    /// Test-set R² of the per-feature correlation predictor <c>yMean + sum_j r_j * z_j * yStd</c> fitted on the
    /// training rows (population statistics; features with std at most 1e-10 contribute nothing). Returns [1].
    /// </summary>
    private Tensor<T> ComputeR2Score(Tensor<T> trainX, Tensor<T> trainY, Tensor<T> testX, Tensor<T> testY)
    {
        var engine = Engine;
        int nTrain = trainX.Shape[0];
        int nTest = testX.Shape[0];
        int nFeatures = trainX.Shape[1];
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var featureShape = new[] { nFeatures };
        var trainShape = new[] { nTrain, nFeatures };
        var testShape = new[] { nTest, nFeatures };

        // Means, correlations and standard deviations
        var xMeans = engine.ReduceMean(trainX, new[] { 0 }, true);
        var xDiff = engine.TensorSubtract(trainX, engine.TensorBroadcastTo(xMeans, trainShape));
        var yMean = engine.ReduceMean(trainY, new[] { 0 }, true);
        var yDiff = engine.TensorSubtract(trainY, engine.TensorBroadcastTo(yMean, new[] { nTrain }));
        var yVar = engine.ReduceMean(engine.TensorSquare(yDiff), new[] { 0 }, true);
        var yStd = engine.TensorSqrt(yVar);

        var sxy = engine.ReduceSum(engine.TensorMultiply(xDiff,
            engine.TensorBroadcastTo(engine.Reshape(yDiff, new[] { nTrain, 1 }), trainShape)), new[] { 0 }, false);
        var sxx = engine.ReduceSum(engine.TensorSquare(xDiff), new[] { 0 }, false);
        var xStds = engine.TensorSqrt(engine.TensorDivideScalar(sxx, NumOps.FromDouble(nTrain)));
        var yVarFeatures = engine.TensorBroadcastTo(yVar, featureShape);
        var zeros = new Tensor<T>(featureShape);
        var correlations = engine.TensorWhere(
            engine.TensorMultiply(engine.TensorGreaterThan(sxx, floor), engine.TensorGreaterThan(yVarFeatures, floor)),
            engine.TensorDivide(sxy, engine.TensorMultiply(engine.TensorSqrt(sxx), engine.TensorMultiplyScalar(
                engine.TensorBroadcastTo(yStd, featureShape), NumOps.Sqrt(NumOps.FromDouble(nTrain))))),
            zeros);

        // Predict on test set
        var usable = engine.TensorGreaterThan(xStds, floor);
        var safeStds = engine.TensorWhere(usable, xStds, PreprocessingTensorOps.Filled(featureShape, NumOps.One));
        var zScores = engine.TensorDivide(
            engine.TensorSubtract(testX, engine.TensorBroadcastTo(xMeans, testShape)),
            engine.TensorBroadcastTo(engine.Reshape(safeStds, new[] { 1, nFeatures }), testShape));
        var weights = engine.TensorWhere(usable,
            engine.TensorMultiply(correlations, engine.TensorBroadcastTo(yStd, featureShape)), zeros);
        var predictions = engine.TensorAdd(engine.TensorBroadcastTo(yMean, new[] { nTest }), engine.ReduceSum(
            engine.TensorMultiply(zScores, engine.TensorBroadcastTo(engine.Reshape(weights, new[] { 1, nFeatures }), testShape)),
            new[] { 1 }, false));

        var ssRes = engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(testY, predictions)), new[] { 0 }, true);
        var testDiff = engine.TensorSubtract(testY, engine.TensorBroadcastTo(engine.ReduceMean(testY, new[] { 0 }, true), new[] { nTest }));
        var ssTot = engine.ReduceSum(engine.TensorSquare(testDiff), new[] { 0 }, true);
        var one = PreprocessingTensorOps.Filled(new[] { 1 }, NumOps.One);
        return engine.TensorWhere(engine.TensorGreaterThan(ssTot, floor),
            engine.TensorSubtract(one, engine.TensorDivide(ssRes, ssTot)), new Tensor<T>(new[] { 1 }));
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
            throw new InvalidOperationException("DropColumnImportance has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p)
    {
        int n = data.Rows;
        int foldSize = n / _nFolds;
        const double Floor = 1e-10;

        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] droppedTotals = ArrayPool<double>.Shared.Rent(p);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        double[] fullPred = ArrayPool<double>.Shared.Rent(n);
        double[] contrib = ArrayPool<double>.Shared.Rent(p * n);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yVals[r] = Unsafe.Add(ref tRef, r);
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int r = 0; r < n; r++) xCols[colOff + r] = Unsafe.Add(ref dRef, r * p + j);
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yVals[r] = Unsafe.Add(ref tRef, r);
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int r = 0; r < n; r++) xCols[colOff + r] = Unsafe.Add(ref dRef, r * p + j);
                }
            }

            Array.Clear(droppedTotals, 0, p);
            double baselineTotal = 0.0;

            for (int fold = 0; fold < _nFolds; fold++)
            {
                int testStart = fold * foldSize;
                int testEnd = fold == _nFolds - 1 ? n : (fold + 1) * foldSize;
                int testCount = testEnd - testStart;
                int trainCount = n - testCount;
                if (trainCount <= 0 || testCount <= 0)
                    continue;

                double yTrainSum = 0.0;
                for (int r = 0; r < testStart; r++) yTrainSum += yVals[r];
                for (int r = testEnd; r < n; r++) yTrainSum += yVals[r];
                double yMean = yTrainSum / trainCount;

                double yTrainSq = 0.0;
                for (int r = 0; r < testStart; r++) { double dy = yVals[r] - yMean; yTrainSq += dy * dy; }
                for (int r = testEnd; r < n; r++) { double dy = yVals[r] - yMean; yTrainSq += dy * dy; }
                double yVar = yTrainSq / trainCount;
                double yStd = Math.Sqrt(yVar);
                double sqrtNTrain = Math.Sqrt(trainCount);

                double yTestSum = 0.0;
                for (int r = testStart; r < testEnd; r++) yTestSum += yVals[r];
                double yTestMean = yTestSum / testCount;
                double ssTot = 0.0;
                for (int r = testStart; r < testEnd; r++) { double dy = yVals[r] - yTestMean; ssTot += dy * dy; }

                for (int ti = 0; ti < testCount; ti++)
                    fullPred[ti] = yMean;

                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double xSum = 0.0;
                    for (int r = 0; r < testStart; r++) xSum += xCols[colOff + r];
                    for (int r = testEnd; r < n; r++) xSum += xCols[colOff + r];
                    double xMean = xSum / trainCount;

                    double sxx = 0.0, sxy = 0.0;
                    for (int r = 0; r < testStart; r++)
                    {
                        double dx = xCols[colOff + r] - xMean;
                        sxx += dx * dx;
                        sxy += dx * (yVals[r] - yMean);
                    }
                    for (int r = testEnd; r < n; r++)
                    {
                        double dx = xCols[colOff + r] - xMean;
                        sxx += dx * dx;
                        sxy += dx * (yVals[r] - yMean);
                    }

                    double xStd = Math.Sqrt(sxx / trainCount);
                    double coeff = 0.0;
                    if (xStd > Floor && sxx > Floor && yVar > Floor)
                    {
                        double corr = sxy / (Math.Sqrt(sxx) * yStd * sqrtNTrain);
                        coeff = (corr * yStd) / xStd;
                    }

                    int cOff = j * testCount;
                    if (coeff != 0.0)
                    {
                        for (int ti = 0; ti < testCount; ti++)
                        {
                            double cj = (xCols[colOff + testStart + ti] - xMean) * coeff;
                            contrib[cOff + ti] = cj;
                            fullPred[ti] += cj;
                        }
                    }
                    else
                    {
                        Array.Clear(contrib, cOff, testCount);
                    }
                }

                if (ssTot > Floor)
                {
                    double invSsTot = 1.0 / ssTot;
                    double ssResFull = 0.0;
                    for (int ti = 0; ti < testCount; ti++)
                    {
                        double err = yVals[testStart + ti] - fullPred[ti];
                        ssResFull += err * err;
                    }
                    baselineTotal += 1.0 - ssResFull * invSsTot;

                    if (p > 1)
                    {
                        for (int j = 0; j < p; j++)
                        {
                            int cOff = j * testCount;
                            double ssResDrop = 0.0;
                            for (int ti = 0; ti < testCount; ti++)
                            {
                                double err = yVals[testStart + ti] - (fullPred[ti] - contrib[cOff + ti]);
                                ssResDrop += err * err;
                            }
                            droppedTotals[j] += 1.0 - ssResDrop * invSsTot;
                        }
                    }
                }
            }

            double invFolds = 1.0 / _nFolds;
            double baselineScore = baselineTotal * invFolds;
            _baselineScore = NumOps.FromDouble(baselineScore);

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                {
                    double imp = baselineScore - droppedTotals[j] * invFolds;
                    importances[j] = imp;
                    Unsafe.Add(ref iRef, j) = imp;
                }
            }
            else
            {
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                {
                    double imp = baselineScore - droppedTotals[j] * invFolds;
                    importances[j] = imp;
                    Unsafe.Add(ref iRef, j) = (float)imp;
                }
            }
            _importances = impVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = importances[b].CompareTo(importances[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selected = new int[numToSelect];
            Array.Copy(order, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(droppedTotals);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<double>.Shared.Return(fullPred);
            ArrayPool<double>.Shared.Return(contrib);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DropColumnImportance does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DropColumnImportance has not been fitted.");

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
