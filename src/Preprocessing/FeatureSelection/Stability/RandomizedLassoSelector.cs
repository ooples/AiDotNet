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

namespace AiDotNet.Preprocessing.FeatureSelection.Stability;

/// <summary>
/// Randomized Lasso Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines Lasso with random reweighting and subsampling to provide
/// more stable feature selection that is less sensitive to the choice
/// of regularization parameter.
/// </para>
/// <para><b>For Beginners:</b> Regular Lasso can be unstable - small changes
/// in data can lead to different features being selected. Randomized Lasso
/// runs Lasso many times with random perturbations and selects features
/// that are consistently chosen, giving more reliable results.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RandomizedLassoSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly double _alpha;
    private readonly double _sampleFraction;
    private readonly double _weaknessRange;
    private readonly int? _randomState;

    private Vector<T>? _selectionProbabilities;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? SelectionProbabilities => _selectionProbabilities;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RandomizedLassoSelector(
        int nFeaturesToSelect = 10,
        int nIterations = 100,
        double alpha = 0.01,
        double sampleFraction = 0.75,
        double weaknessRange = 0.5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _alpha = alpha;
        _sampleFraction = sampleFraction;
        _weaknessRange = weaknessRange;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RandomizedLassoSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 1 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Seeded when a random state is given, so subsamples and weights are reproducible
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Normalize features: centre and divide by the sample standard deviation plus 1e-10; centre the target
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = Engine.TensorAddScalar(Engine.TensorSqrt(
            SelectorTensorOps.ColumnMeanOfSquares(centered, n - 1)), PreprocessingTensorOps.Tolerance<T>(1e-10));
        var x = Engine.TensorDivide(centered, Engine.Reshape(std, new[] { 1, p }));
        var y = SelectorTensorOps.CenteredColumn(target);

        var singletons = Enumerable.Range(0, p).ToArray();
        T nonZero = PreprocessingTensorOps.Tolerance<T>(1e-10);
        // (counted in int: a 0/1 sum in T stops counting at 2048 for Half)
        var selectionCounts = new Tensor<int>(new[] { p });
        int sampleSize = (int)(n * _sampleFraction);

        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Subsample
            var indices = Enumerable.Range(0, n).OrderBy(_ => rand.Next()).Take(sampleSize).ToArray();
            var rows = new Tensor<int>(indices, new[] { indices.Length });

            // Random weights W_k in [1 - weaknessRange, 1) for features (Meinshausen and Buhlmann, 2010)
            var weights = Engine.TensorUniform<T>(new[] { 1, p }, 1 - _weaknessRange, 1, rand.Next());

            // Randomized lasso: alpha sum_k |beta_k| / W_k, i.e. the lasso on the reweighted columns X_k W_k
            var beta = RunWeightedLasso(Engine.TensorMultiply(Engine.TensorIndexSelect(x, rows, 0),
                Engine.TensorBroadcastTo(weights, new[] { indices.Length, p })), Engine.TensorIndexSelect(y, rows, 0), singletons);

            // Count selected features
            selectionCounts = Engine.TensorAdd(
                selectionCounts, Engine.TensorGreaterThan(Engine.TensorAbs(beta), nonZero).Cast<int>());
        }

        // Compute selection probabilities
        var probabilities = Engine.TensorDivideScalar(selectionCounts.Cast<double>(), (double)_nIterations).Cast<T>();
        _selectionProbabilities = probabilities.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(probabilities, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        double invN = 1.0 / n;
        double invNm1 = 1.0 / (n - 1);
        int sampleSize = Math.Min(n, (int)(n * _sampleFraction));

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var xNorm = ArrayPool<double>.Shared.Rent(p * n);
        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var randKeys = ArrayPool<int>.Shared.Rent(n);
        var rowOrder = ArrayPool<int>.Shared.Rent(n);
        var selCounts = ArrayPool<int>.Shared.Rent(p);
        var probs = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        var singletons = new int[p];
        for (int j = 0; j < p; j++) singletons[j] = j;
        var xSubArr = sampleSize > 0 ? new T[sampleSize * p] : Array.Empty<T>();
        var ySubArr = sampleSize > 0 ? new T[sampleSize] : Array.Empty<T>();
        try
        {
            Array.Clear(selCounts, 0, p);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            // Standardize X (sample std + eps) into column-major xNorm [p, n] and center y
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = Unsafe.Add(ref ySpan, i) - yMean;

                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double mean = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        xNorm[colOff + i] = v;
                        mean += v;
                    }
                    mean *= invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double c = xNorm[colOff + i] - mean;
                        xNorm[colOff + i] = c;
                        sumSq += c * c;
                    }
                    double invStd = 1.0 / (Math.Sqrt(sumSq * invNm1) + eps);
                    for (int i = 0; i < n; i++) xNorm[colOff + i] *= invStd;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = Unsafe.Add(ref ySpan, i) - yMean;

                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double mean = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        xNorm[colOff + i] = v;
                        mean += v;
                    }
                    mean *= invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double c = xNorm[colOff + i] - mean;
                        xNorm[colOff + i] = c;
                        sumSq += c * c;
                    }
                    double invStd = 1.0 / (Math.Sqrt(sumSq * invNm1) + eps);
                    for (int i = 0; i < n; i++) xNorm[colOff + i] *= invStd;
                }
            }

            int[] weightShape = new[] { 1, p };
            int[] xSubShape = new[] { sampleSize, p };
            int[] ySubShape = new[] { sampleSize };

            for (int iter = 0; iter < _nIterations; iter++)
            {
                for (int i = 0; i < n; i++)
                {
                    randKeys[i] = rand.Next();
                    rowOrder[i] = i;
                }
                Array.Sort(rowOrder, 0, n, Comparer<int>.Create((a, b) =>
                {
                    int cmp = randKeys[a].CompareTo(randKeys[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));

                // Use Engine.TensorUniform on [1, p] to preserve exact RNG parity with fallback
                var weightsTensor = Engine.TensorUniform<T>(weightShape, 1.0 - _weaknessRange, 1.0, rand.Next());
                var wSpan = weightsTensor.Data.Span;
                if (sampleSize <= 0)
                    continue;

                if (isDouble)
                {
                    ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                    ref double xSubRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSubArr.AsSpan()));
                    ref double ySubRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySubArr.AsSpan()));
                    for (int i = 0; i < sampleSize; i++)
                    {
                        int ri = rowOrder[i];
                        Unsafe.Add(ref ySubRef, i) = yCentered[ri];
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            Unsafe.Add(ref xSubRef, rowOff + j) = xNorm[j * n + ri] * Unsafe.Add(ref wRef, j);
                        }
                    }
                }
                else
                {
                    ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                    ref float xSubRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSubArr.AsSpan()));
                    ref float ySubRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySubArr.AsSpan()));
                    for (int i = 0; i < sampleSize; i++)
                    {
                        int ri = rowOrder[i];
                        Unsafe.Add(ref ySubRef, i) = (float)yCentered[ri];
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            Unsafe.Add(ref xSubRef, rowOff + j) = (float)(xNorm[j * n + ri] * Unsafe.Add(ref wRef, j));
                        }
                    }
                }

                // Use FISTA via SparseGroupElasticNet to preserve exact support behavior on correlated/duplicate columns
                var betaTensor = SparseRegressionOps.SparseGroupElasticNet(
                    new Tensor<T>(xSubArr, xSubShape), new Tensor<T>(ySubArr, ySubShape),
                    singletons, _alpha, 0, 0, 1000, 1e-6);
                var betaSpan = betaTensor.Data.Span;
                if (isDouble)
                {
                    ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(betaSpan));
                    for (int j = 0; j < p; j++)
                    {
                        if (Math.Abs(Unsafe.Add(ref bRef, j)) > eps)
                            selCounts[j]++;
                    }
                }
                else
                {
                    ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(betaSpan));
                    float epsF = (float)eps;
                    for (int j = 0; j < p; j++)
                    {
                        if (Math.Abs(Unsafe.Add(ref bRef, j)) > epsF)
                            selCounts[j]++;
                    }
                }
            }

            double invIter = _nIterations > 0 ? 1.0 / _nIterations : 0.0;
            for (int j = 0; j < p; j++)
                probs[j] = selCounts[j] * invIter;

            var probVec = new Vector<T>(p);
            var pvSpan = probVec.AsWritableSpan();
            if (isDouble)
            {
                ref double pvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref pvD, j) = probs[j];
            }
            else
            {
                ref float pvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref pvF, j) = (float)probs[j];
            }
            _selectionProbabilities = probVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = probs[b].CompareTo(probs[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xNorm);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(rowOrder);
            ArrayPool<int>.Shared.Return(selCounts);
            ArrayPool<double>.Shared.Return(probs);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <summary>
    /// The lasso <c>(1/2m) ||y - X b||^2 + alpha ||b||_1</c> on the subsample; b has the support of the
    /// randomized-lasso coefficients <c>beta = W b</c>.
    /// </summary>
    private Tensor<T> RunWeightedLasso(Tensor<T> x, Tensor<T> y, int[] singletons) =>
        SparseRegressionOps.SparseGroupElasticNet(x, y, singletons, _alpha, 0, 0, 1000, 1e-6);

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
            throw new InvalidOperationException("RandomizedLassoSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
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
        throw new NotSupportedException("RandomizedLassoSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RandomizedLassoSelector has not been fitted.");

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
