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

namespace AiDotNet.Preprocessing.FeatureSelection.Ensemble;

/// <summary>
/// Boosting-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses a boosting-inspired approach where samples are reweighted based on
/// prediction errors, focusing feature selection on harder-to-predict samples.
/// </para>
/// <para><b>For Beginners:</b> Like gradient boosting, this method focuses more
/// attention on the samples that are hardest to predict. Features that help
/// predict these difficult samples get higher importance scores, leading to
/// more discriminative feature selection.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BoostingFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nRounds;
    private readonly double _learningRate;

    private Vector<T>? _boostingScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NRounds => _nRounds;
    public Vector<T>? BoostingScores => _boostingScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BoostingFeatureSelector(
        int nFeaturesToSelect = 10,
        int nRounds = 10,
        double learningRate = 0.1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nRounds = nRounds;
        _learningRate = learningRate;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BoostingFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        var shape = new[] { n, p };
        var yColumn = engine.TensorBroadcastTo(engine.Reshape(y, new[] { n, 1 }), shape);
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        T learningRate = NumOps.FromDouble(_learningRate);
        T offset = NumOps.FromDouble(0.01);
        T zero = NumOps.Zero;
        var ones = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);

        // Initialize sample weights uniformly
        var weights = PreprocessingTensorOps.Filled(new[] { n }, NumOps.FromDouble(1.0 / n));

        // Round r adds 1 / (nRounds - r) to its best feature
        var increments = engine.TensorDivide(PreprocessingTensorOps.Filled(new[] { _nRounds }, NumOps.One),
            engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { _nRounds }, NumOps.FromDouble(_nRounds)),
                PreprocessingTensorOps.Range<T>(_nRounds)));
        var bestFeatures = new List<int>();
        var bestIncrements = new List<Tensor<T>>();
        var predictions = new Tensor<T>(new[] { n });

        for (int round = 0; round < _nRounds && p > 0; round++)
        {
            // Weighted single-feature regression of y on every feature
            var w = engine.TensorBroadcastTo(engine.Reshape(weights, new[] { n, 1 }), shape);
            T wSum = engine.TensorSum(weights);
            var xMean = engine.TensorDivideScalar(engine.ReduceSum(engine.TensorMultiply(w, X), new[] { 0 }, true), wSum);
            var yMean = engine.TensorBroadcastTo(engine.Reshape(engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorMultiply(weights, y), new[] { 0 }, true), wSum), new[] { 1, 1 }), shape);
            var xd = engine.TensorSubtract(X, engine.TensorBroadcastTo(xMean, shape));
            var yd = engine.TensorSubtract(yColumn, yMean);
            var sxy = engine.ReduceSum(engine.TensorMultiply(engine.TensorMultiply(w, xd), yd), new[] { 0 }, false);
            var sxx = engine.ReduceSum(engine.TensorMultiply(engine.TensorMultiply(w, xd), xd), new[] { 0 }, false);
            var usable = engine.TensorGreaterThan(sxx, floor);
            var beta = engine.TensorWhere(usable,
                engine.TensorDivide(sxy, engine.TensorWhere(usable, sxx, ones)),
                new Tensor<T>(new[] { p }));

            // Predictions and weighted squared error per feature; the smallest error (first on ties) wins
            var pred = engine.TensorAdd(engine.TensorMultiply(engine.TensorBroadcastTo(
                engine.Reshape(beta, new[] { 1, p }), shape), xd), yMean);
            var weightedError = engine.ReduceSum(engine.TensorMultiply(w, engine.TensorSquare(engine.TensorSubtract(yColumn, pred))),
                new[] { 0 }, false);
            int bestFeature = PreprocessingTensorOps.FirstArgMax(engine.TensorNegate(weightedError));

            bestFeatures.Add(bestFeature);
            bestIncrements.Add(engine.TensorSlice(increments, new[] { round }, new[] { 1 }));

            // Update predictions
            var bestPred = PreprocessingTensorOps.ColumnVector(pred, bestFeature);
            predictions = engine.TensorAdd(predictions,
                engine.TensorMultiplyScalar(engine.TensorSubtract(bestPred, predictions), learningRate));

            // Update weights based on residuals
            var residuals = engine.TensorAbs(engine.TensorSubtract(y, predictions));
            T maxResidual = PreprocessingTensorOps.ScalarMax(zero, engine.TensorMaxValue(residuals));

            if (PreprocessingTensorOps.IsAbove(maxResidual, floor))
            {
                weights = engine.TensorAddScalar(engine.TensorDivideScalar(residuals, maxResidual), offset);
                weights = engine.TensorDivideScalar(weights, engine.TensorSum(weights));
            }
        }

        var boostingScores = FeatureScoringTensorOps.ScatterAdd(bestFeatures, bestIncrements, p);
        _boostingScores = boostingScores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(boostingScores, numToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        const double floor = 1e-10;

        var xCols = ArrayPool<double>.Shared.Rent(p * n);
        var yVals = ArrayPool<double>.Shared.Rent(n);
        var weights = ArrayPool<double>.Shared.Rent(n);
        var predictions = ArrayPool<double>.Shared.Rent(n);
        var residuals = ArrayPool<double>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(predictions, 0, n);
            Array.Clear(scores, 0, p);
            double initW = 1.0 / n;
            for (int i = 0; i < n; i++) weights[i] = initW;

            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref ySpan, i);
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref ySpan, i);
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
            }

            double lr = _learningRate;
            for (int round = 0; round < _nRounds; round++)
            {
                double wSum = 0.0;
                double wySum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double wi = weights[i];
                    wSum += wi;
                    wySum += wi * yVals[i];
                }
                double invWSum = 1.0 / wSum;
                double yMean = wySum * invWSum;

                int bestFeature = 0;
                double bestError = double.PositiveInfinity;
                double bestXMean = 0.0;
                double bestBeta = 0.0;

                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double wxSum = 0.0;
                    for (int i = 0; i < n; i++)
                        wxSum += weights[i] * xCols[colOff + i];
                    double xMean = wxSum * invWSum;

                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double wi = weights[i];
                        double xd = xCols[colOff + i] - xMean;
                        double yd = yVals[i] - yMean;
                        double wxd = wi * xd;
                        sxx += wxd * xd;
                        sxy += wxd * yd;
                    }

                    double beta = sxx > floor ? sxy / sxx : 0.0;
                    double err = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double prediction = beta * (xCols[colOff + i] - xMean) + yMean;
                        double error = yVals[i] - prediction;
                        err += weights[i] * error * error;
                    }
                    if (err < bestError)
                    {
                        bestError = err;
                        bestFeature = j;
                        bestXMean = xMean;
                        bestBeta = beta;
                    }
                }

                scores[bestFeature] += 1.0 / (_nRounds - round);

                int bestOff = bestFeature * n;
                double maxRes = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double bestPred = bestBeta * (xCols[bestOff + i] - bestXMean) + yMean;
                    double newPred = predictions[i] + (bestPred - predictions[i]) * lr;
                    predictions[i] = newPred;
                    double res = Math.Abs(yVals[i] - newPred);
                    residuals[i] = res;
                    if (res > maxRes) maxRes = res;
                }

                if (maxRes > floor)
                {
                    double invMaxRes = 1.0 / maxRes;
                    double newWSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double wNew = residuals[i] * invMaxRes + 0.01;
                        weights[i] = wNew;
                        newWSum += wNew;
                    }
                    double invNewWSum = 1.0 / newWSum;
                    for (int i = 0; i < n; i++)
                        weights[i] *= invNewWSum;
                }
            }

            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = scores[j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)scores[j];
            }
            _boostingScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[numToSelect];
            Array.Copy(idxBuf, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(predictions);
            ArrayPool<double>.Shared.Return(residuals);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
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
            throw new InvalidOperationException("BoostingFeatureSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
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

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("BoostingFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BoostingFeatureSelector has not been fitted.");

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
