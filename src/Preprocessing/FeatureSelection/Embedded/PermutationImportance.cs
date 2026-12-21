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
/// Permutation Importance feature selection by measuring score decrease when shuffling features.
/// </summary>
/// <remarks>
/// <para>
/// Permutation Importance measures the decrease in model performance when a single feature's
/// values are randomly shuffled, breaking the relationship between the feature and the target.
/// Features whose shuffling causes large performance drops are considered important.
/// </para>
/// <para><b>For Beginners:</b> Imagine you have a trained model and want to know which features
/// it relies on. You shuffle one feature's values randomly (like shuffling a deck of cards)
/// and see how much worse the model performs. If performance drops a lot, that feature was
/// important. If shuffling makes no difference, the feature wasn't useful.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PermutationImportance<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nRepeats;
    private readonly Func<Matrix<T>, Vector<T>, T>? _scorer;
    private readonly int? _randomState;

    private Vector<T>? _importances;
    private Vector<T>? _importanceStds;
    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private T _baselineScore = MathHelper.GetNumericOperations<T>().Zero;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NRepeats => _nRepeats;
    public Vector<T>? Importances => _importances;
    public Vector<T>? ImportanceStds => _importanceStds;
    public T BaselineScore => _baselineScore;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PermutationImportance(
        int nFeaturesToSelect = 10,
        int nRepeats = 5,
        Func<Matrix<T>, Vector<T>, T>? scorer = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nRepeats < 1)
            throw new ArgumentException("Number of repeats must be at least 1.", nameof(nRepeats));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nRepeats = nRepeats;
        _scorer = scorer;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "PermutationImportance requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (_scorer is null
            && n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var scorer = _scorer ?? DefaultScorer;

        // Compute baseline score
        _baselineScore = scorer(data, target);

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var shape = new[] { n, p };
        var identity = engine.TensorEye<T>(p);

        // For each feature, permute it (one permutation per repeat, in order) and measure score decrease
        var permutedScores = new T[p * _nRepeats];
        for (int j = 0; j < p; j++)
        {
            var column = PreprocessingTensorOps.ColumnVector(X, j);
            var columnMask = engine.TensorBroadcastTo(PreprocessingTensorOps.Row(identity, j), shape);

            for (int r = 0; r < _nRepeats; r++)
            {
                // Create permuted data
                var indices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).ToArray();
                var shuffled = engine.TensorIndexSelect(column, new Tensor<int>(indices, new[] { n }), 0);
                var permutedData = engine.TensorWhere(columnMask,
                    engine.TensorBroadcastTo(engine.Reshape(shuffled, new[] { n, 1 }), shape), X).ToMatrix();
                permutedScores[j * _nRepeats + r] = scorer(permutedData, target);
            }
        }

        // Mean and sample standard deviation of the score decreases per feature
        var decreases = engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { p, _nRepeats }, _baselineScore),
            new Tensor<T>(permutedScores, new[] { p, _nRepeats }));
        var importances = engine.ReduceMean(decreases, new[] { 1 }, false);
        _importances = importances.ToVector();
        _importanceStds = _nRepeats > 1
            ? engine.TensorSqrt(engine.TensorDivideScalar(engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(
                decreases, engine.TensorBroadcastTo(engine.Reshape(importances, new[] { p, 1 }), new[] { p, _nRepeats }))),
                new[] { 1 }, false), NumOps.FromDouble(_nRepeats - 1))).ToVector()
            : new Vector<T>(p);

        // Select top features by importance
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(importances, numToSelect);

        IsFitted = true;
    }

    private T DefaultScorer(Matrix<T> data, Vector<T> target)
    {
        // Simple R² score of the averaged correlation predictor yMean + sum_j r_j * z_j * yStd / p
        var engine = Engine;
        int n = data.Rows;
        int p = data.Columns;
        var shape = new[] { n, p };
        var featureShape = new[] { p };
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);

        // Means, standard deviations and Pearson correlations (0 for a constant feature or target)
        var xMeans = engine.ReduceMean(X, new[] { 0 }, true);
        var xDiff = engine.TensorSubtract(X, engine.TensorBroadcastTo(xMeans, shape));
        var yMean = engine.ReduceMean(y, new[] { 0 }, true);
        var yDiff = engine.TensorSubtract(y, engine.TensorBroadcastTo(yMean, new[] { n }));
        var sxy = engine.ReduceSum(engine.TensorMultiply(xDiff,
            engine.TensorBroadcastTo(engine.Reshape(yDiff, new[] { n, 1 }), shape)), new[] { 0 }, false);
        var sxx = engine.ReduceSum(engine.TensorSquare(xDiff), new[] { 0 }, false);
        var syy = engine.ReduceSum(engine.TensorSquare(yDiff), new[] { 0 }, true);
        var xStds = engine.TensorSqrt(engine.TensorDivideScalar(sxx, NumOps.FromDouble(n)));
        var yStd = engine.TensorBroadcastTo(engine.TensorSqrt(engine.TensorDivideScalar(syy, NumOps.FromDouble(n))), featureShape);
        var ones = PreprocessingTensorOps.Filled(featureShape, NumOps.One);
        var zeros = new Tensor<T>(featureShape);
        var usable = engine.TensorMultiply(engine.TensorGreaterThan(xStds, floor), engine.TensorGreaterThan(yStd, floor));
        var denominators = engine.TensorWhere(usable,
            engine.TensorMultiply(engine.TensorSqrt(sxx), engine.TensorBroadcastTo(engine.TensorSqrt(syy), featureShape)), ones);
        var weights = engine.TensorWhere(usable, engine.TensorDivideScalar(
            engine.TensorMultiply(engine.TensorDivide(sxy, denominators), yStd), NumOps.FromDouble(p)), zeros);

        // Predict and compute R²
        var safeStds = engine.TensorWhere(usable, xStds, ones);
        var zScores = engine.TensorDivide(xDiff, engine.TensorBroadcastTo(engine.Reshape(safeStds, new[] { 1, p }), shape));
        var predictions = engine.TensorAdd(engine.TensorBroadcastTo(yMean, new[] { n }), engine.ReduceSum(
            engine.TensorMultiply(zScores, engine.TensorBroadcastTo(engine.Reshape(weights, new[] { 1, p }), shape)),
            new[] { 1 }, false));
        T ssRes = TensorReductionHelper.SumOfSquares(engine, engine.TensorSubtract(y, predictions));
        T ssTot = TensorReductionHelper.SumOfSquares(engine, yDiff);

        return PreprocessingTensorOps.IsAbove(ssTot, floor) ? NumOps.Subtract(NumOps.One, NumOps.Divide(ssRes, ssTot)) : NumOps.Zero;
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
            throw new InvalidOperationException("PermutationImportance has not been fitted.");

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
        const double Floor = 1e-10;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] xDiff = ArrayPool<double>.Shared.Rent(p * n);
        double[] yDiff = ArrayPool<double>.Shared.Rent(n);
        double[] basePred = ArrayPool<double>.Shared.Rent(n);
        double[] colBaseW = ArrayPool<double>.Shared.Rent(p);
        double[] colSxx = ArrayPool<double>.Shared.Rent(p);
        double[] colStd = ArrayPool<double>.Shared.Rent(p);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        double[] impStds = ArrayPool<double>.Shared.Rent(p);
        double[] decBuf = ArrayPool<double>.Shared.Rent(_nRepeats);
        int[] randKeys = ArrayPool<int>.Shared.Rent(n);
        int[] permIdx = ArrayPool<int>.Shared.Rent(n);
        try
        {
            double invN = 1.0 / n;
            double invP = 1.0 / p;
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double yMean = 0.0, syy = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean *= invN;
                for (int r = 0; r < n; r++) { double dy = Unsafe.Add(ref tRef, r) - yMean; yDiff[r] = dy; syy += dy * dy; }
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                    xMean *= invN;
                    int colOff = j * n;
                    double sxx = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                        xDiff[colOff + r] = dx;
                        sxx += dx * dx;
                    }
                    colSxx[j] = sxx;
                    colStd[j] = Math.Sqrt(sxx * invN);
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean *= invN;
                for (int r = 0; r < n; r++) { double dy = Unsafe.Add(ref tRef, r) - yMean; yDiff[r] = dy; syy += dy * dy; }
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                    xMean *= invN;
                    int colOff = j * n;
                    double sxx = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                        xDiff[colOff + r] = dx;
                        sxx += dx * dx;
                    }
                    colSxx[j] = sxx;
                    colStd[j] = Math.Sqrt(sxx * invN);
                }
            }

            double yStd = Math.Sqrt(syy * invN);
            double sqrtSyy = Math.Sqrt(syy);
            bool yUsable = yStd > Floor;

            Array.Clear(basePred, 0, n);
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                if (yUsable && colStd[j] > Floor)
                {
                    double sxy = 0.0;
                    for (int r = 0; r < n; r++) sxy += xDiff[colOff + r] * yDiff[r];
                    double w = (sxy / (Math.Sqrt(colSxx[j]) * sqrtSyy)) * yStd * invP / colStd[j];
                    colBaseW[j] = w;
                    for (int r = 0; r < n; r++)
                        basePred[r] += xDiff[colOff + r] * w;
                }
                else
                {
                    colBaseW[j] = 0.0;
                }
            }

            double baselineScore = 0.0;
            double invSyy = syy > Floor ? 1.0 / syy : 0.0;
            if (syy > Floor)
            {
                double ssRes = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double err = yDiff[r] - basePred[r];
                    ssRes += err * err;
                }
                baselineScore = 1.0 - ssRes * invSyy;
            }
            _baselineScore = NumOps.FromDouble(baselineScore);

            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                bool colUsable = yUsable && colStd[j] > Floor;
                double baseW = colBaseW[j];
                double denomScale = colUsable ? (yStd * invP / (Math.Sqrt(colSxx[j]) * sqrtSyy * colStd[j])) : 0.0;
                double sumDec = 0.0;

                for (int rep = 0; rep < _nRepeats; rep++)
                {
                    for (int r = 0; r < n; r++) { randKeys[r] = random.Next(); permIdx[r] = r; }
                    Array.Sort(permIdx, 0, n, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = randKeys[a].CompareTo(randKeys[b]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));

                    double permScore = 0.0;
                    if (syy > Floor)
                    {
                        double permW = 0.0;
                        if (colUsable)
                        {
                            double sxyPerm = 0.0;
                            for (int r = 0; r < n; r++)
                                sxyPerm += xDiff[colOff + permIdx[r]] * yDiff[r];
                            permW = sxyPerm * denomScale;
                        }

                        double ssRes = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double pred = basePred[r] - xDiff[colOff + r] * baseW + xDiff[colOff + permIdx[r]] * permW;
                            double err = yDiff[r] - pred;
                            ssRes += err * err;
                        }
                        permScore = 1.0 - ssRes * invSyy;
                    }

                    double dec = baselineScore - permScore;
                    decBuf[rep] = dec;
                    sumDec += dec;
                }

                double meanDec = sumDec / _nRepeats;
                importances[j] = meanDec;
                if (_nRepeats > 1)
                {
                    double sq = 0.0;
                    for (int rep = 0; rep < _nRepeats; rep++)
                    {
                        double d = decBuf[rep] - meanDec;
                        sq += d * d;
                    }
                    impStds[j] = Math.Sqrt(sq / (_nRepeats - 1));
                }
                else
                {
                    impStds[j] = 0.0;
                }
            }

            var impVec = new Vector<T>(p);
            var stdVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            var stdSpan = stdVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref iRef, j) = importances[j];
                    Unsafe.Add(ref sRef, j) = impStds[j];
                }
            }
            else
            {
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref iRef, j) = (float)importances[j];
                    Unsafe.Add(ref sRef, j) = (float)impStds[j];
                }
            }
            _importances = impVec;
            _importanceStds = stdVec;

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
            ArrayPool<double>.Shared.Return(xDiff);
            ArrayPool<double>.Shared.Return(yDiff);
            ArrayPool<double>.Shared.Return(basePred);
            ArrayPool<double>.Shared.Return(colBaseW);
            ArrayPool<double>.Shared.Return(colSxx);
            ArrayPool<double>.Shared.Return(colStd);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<double>.Shared.Return(impStds);
            ArrayPool<double>.Shared.Return(decBuf);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(permIdx);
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
        throw new NotSupportedException("PermutationImportance does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PermutationImportance has not been fitted.");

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
