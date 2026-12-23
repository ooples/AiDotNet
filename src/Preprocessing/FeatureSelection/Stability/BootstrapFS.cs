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

namespace AiDotNet.Preprocessing.FeatureSelection.Stability;

/// <summary>
/// Bootstrap Feature Selection for robust feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Bootstrap Feature Selection uses bootstrap sampling (sampling with replacement)
/// to estimate the stability of feature selection. Features that are consistently
/// selected across many bootstrap samples are more reliable.
/// </para>
/// <para><b>For Beginners:</b> Bootstrap is like asking the same question many
/// times with slightly different data each time. If a feature is selected most
/// of the time, it's probably genuinely important. If it only gets selected
/// sometimes, it might just be noise.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BootstrapFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBootstrapSamples;
    private readonly double _confidenceLevel;
    private readonly int? _randomState;

    private Vector<T>? _selectionProbabilities;
    private Vector<T>? _confidenceIntervals;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBootstrapSamples => _nBootstrapSamples;
    public double ConfidenceLevel => _confidenceLevel;
    public Vector<T>? SelectionProbabilities => _selectionProbabilities;
    public Vector<T>? ConfidenceIntervals => _confidenceIntervals;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BootstrapFS(
        int nFeaturesToSelect = 10,
        int nBootstrapSamples = 100,
        double confidenceLevel = 0.95,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBootstrapSamples < 1)
            throw new ArgumentException("Number of bootstrap samples must be at least 1.", nameof(nBootstrapSamples));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBootstrapSamples = nBootstrapSamples;
        _confidenceLevel = confidenceLevel;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BootstrapFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var x = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        var allScores = new List<Tensor<T>>();
        var selectionCounts = new int[p];

        for (int b = 0; b < _nBootstrapSamples; b++)
        {
            // Create bootstrap sample (with replacement)
            var sampleIndices = new int[n];
            for (int i = 0; i < n; i++)
                sampleIndices[i] = random.Next(n);

            // Compute feature scores on bootstrap sample
            var scores = ComputeScores(x, y, sampleIndices);
            allScores.Add(scores);

            // Track which features would be selected
            foreach (int j in PreprocessingTensorOps.TopKIndicesSorted(scores, _nFeaturesToSelect))
                selectionCounts[j]++;
        }

        // Compute selection probabilities
        var probabilities = Engine.TensorDivideScalar(
            new Tensor<int>(selectionCounts, new[] { p }).Cast<T>(), NumOps.FromDouble(_nBootstrapSamples));
        _selectionProbabilities = probabilities.ToVector();

        // Compute confidence intervals for feature importance (width of the bootstrap percentile interval)
        double alpha = 1 - _confidenceLevel;
        int lowerIdx = (int)(alpha / 2 * _nBootstrapSamples);
        int upperIdx = (int)((1 - alpha / 2) * _nBootstrapSamples);
        var sortedScores = Engine.TensorSort(Engine.TensorStack(allScores.ToArray(), 0), 0, false).Item1;
        var lower = Engine.TensorSliceAxis(sortedScores, 0, Math.Max(0, lowerIdx));
        var upper = Engine.TensorSliceAxis(sortedScores, 0, Math.Min(_nBootstrapSamples - 1, upperIdx));
        _confidenceIntervals = Engine.TensorSubtract(upper, lower).ToVector();

        // Select features by probability (most consistently selected)
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(probabilities, _nFeaturesToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int nBoot = _nBootstrapSamples;
        int kTop = Math.Min(_nFeaturesToSelect, p);
        double invN = 1.0 / n;

        var xCols = ArrayPool<double>.Shared.Rent(p * n);
        var yFull = ArrayPool<double>.Shared.Rent(n);
        var sampleIdx = ArrayPool<int>.Shared.Rent(n);
        var ySample = ArrayPool<double>.Shared.Rent(n);
        var curScores = ArrayPool<double>.Shared.Rent(p);
        var allScores = ArrayPool<double>.Shared.Rent(p * nBoot);
        var selCounts = ArrayPool<int>.Shared.Rent(p);
        var probs = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(selCounts, 0, p);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yFull[i] = Unsafe.Add(ref ySpan, i);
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
                for (int i = 0; i < n; i++) yFull[i] = Unsafe.Add(ref ySpan, i);
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
            }

            for (int b = 0; b < nBoot; b++)
            {
                double yMean = 0.0;
                for (int i = 0; i < n; i++)
                {
                    int ri = random.Next(n);
                    sampleIdx[i] = ri;
                    double yv = yFull[ri];
                    ySample[i] = yv;
                    yMean += yv;
                }
                yMean *= invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = ySample[i] - yMean;
                    ySample[i] = dy;
                    syy += dy * dy;
                }

                bool yOk = syy > eps;
                for (int j = 0; j < p; j++)
                {
                    double r = 0.0;
                    if (yOk)
                    {
                        int colOff = j * n;
                        double xMean = 0.0;
                        for (int i = 0; i < n; i++)
                            xMean += xCols[colOff + sampleIdx[i]];
                        xMean *= invN;

                        double sxx = 0.0, sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = xCols[colOff + sampleIdx[i]] - xMean;
                            sxx += dx * dx;
                            sxy += dx * ySample[i];
                        }
                        if (sxx > eps)
                            r = Math.Abs(sxy / Math.Sqrt(sxx * syy));
                    }
                    curScores[j] = r;
                    allScores[j * nBoot + b] = r;
                }

                for (int j = 0; j < p; j++) idxBuf[j] = j;
                for (int s = 0; s < kTop; s++)
                {
                    int bestP = s;
                    int bestI = idxBuf[s];
                    double bestV = curScores[bestI];
                    for (int j = s + 1; j < p; j++)
                    {
                        int ci = idxBuf[j];
                        double cv = curScores[ci];
                        if (cv > bestV || (cv == bestV && ci < bestI))
                        {
                            bestP = j;
                            bestI = ci;
                            bestV = cv;
                        }
                    }
                    if (bestP != s)
                    {
                        idxBuf[bestP] = idxBuf[s];
                        idxBuf[s] = bestI;
                    }
                    selCounts[bestI]++;
                }
            }

            double invBoot = 1.0 / nBoot;
            double alpha = 1.0 - _confidenceLevel;
            int lowerIdx = Math.Max(0, (int)(alpha * 0.5 * nBoot));
            int upperIdx = Math.Min(nBoot - 1, (int)((1.0 - alpha * 0.5) * nBoot));

            var probVec = new Vector<T>(p);
            var ciVec = new Vector<T>(p);
            var pvSpan = probVec.AsWritableSpan();
            var cvSpan = ciVec.AsWritableSpan();

            if (isDouble)
            {
                ref double pvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pvSpan));
                ref double cvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cvSpan));
                for (int j = 0; j < p; j++)
                {
                    double pr = selCounts[j] * invBoot;
                    probs[j] = pr;
                    Unsafe.Add(ref pvD, j) = pr;
                    Array.Sort(allScores, j * nBoot, nBoot);
                    Unsafe.Add(ref cvD, j) = allScores[j * nBoot + upperIdx] - allScores[j * nBoot + lowerIdx];
                }
            }
            else
            {
                ref float pvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pvSpan));
                ref float cvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cvSpan));
                for (int j = 0; j < p; j++)
                {
                    double pr = selCounts[j] * invBoot;
                    probs[j] = pr;
                    Unsafe.Add(ref pvF, j) = (float)pr;
                    Array.Sort(allScores, j * nBoot, nBoot);
                    Unsafe.Add(ref cvF, j) = (float)(allScores[j * nBoot + upperIdx] - allScores[j * nBoot + lowerIdx]);
                }
            }

            _selectionProbabilities = probVec;
            _confidenceIntervals = ciVec;

            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = probs[b].CompareTo(probs[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[kTop];
            Array.Copy(idxBuf, 0, selected, 0, kTop);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yFull);
            ArrayPool<int>.Shared.Return(sampleIdx);
            ArrayPool<double>.Shared.Return(ySample);
            ArrayPool<double>.Shared.Return(curScores);
            ArrayPool<double>.Shared.Return(allScores);
            ArrayPool<int>.Shared.Return(selCounts);
            ArrayPool<double>.Shared.Return(probs);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <summary>|Pearson r| of every column with the target over the bootstrap rows (0 for a constant column or target).</summary>
    private Tensor<T> ComputeScores(Tensor<T> x, Tensor<T> y, int[] sampleIndices)
    {
        var rows = new Tensor<int>(sampleIndices, new[] { sampleIndices.Length });
        return Engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
            Engine.TensorIndexSelect(x, rows, 0), Engine.TensorIndexSelect(y, rows, 0)));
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
            throw new InvalidOperationException("BootstrapFS has not been fitted.");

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
        throw new NotSupportedException("BootstrapFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BootstrapFS has not been fitted.");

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
