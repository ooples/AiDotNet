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
/// Chi-Square (χ²) test for feature selection in classification.
/// </summary>
/// <remarks>
/// <para>
/// Chi-Square feature selection measures the dependence between features and
/// class labels using contingency tables. Features with high chi-square scores
/// have a significant statistical relationship with the target.
/// </para>
/// <para><b>For Beginners:</b> The Chi-Square test checks if the distribution of
/// a feature is different for different classes. If the values of a feature look
/// very different between classes, it gets a high score because that difference
/// can help predict class membership.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ChiSquare<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _chiSquareScores;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? ChiSquareScores => _chiSquareScores;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ChiSquare(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ChiSquare requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Class labels (rounded target values) and range-scaled feature bins (0 for a constant feature)
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int nClasses = classes.Length;
        var classOneHot = PreprocessingTensorOps.ClassOneHot<T>(classIndex, nClasses);
        var featureBins = PreprocessingTensorOps.RangeScaledBinOneHot(Tensor<T>.FromMatrix(data), _nBins);

        // Chi-square statistic over the contingency table and its chi2((bins - 1)(classes - 1)) p-value
        var chiSquare = FeatureScoringTensorOps.ContingencyChiSquared(featureBins, classOneHot, _nBins, out _);
        var df = PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble((_nBins - 1) * (nClasses - 1)));
        _chiSquareScores = chiSquare.ToVector();
        _pValues = FeatureScoringTensorOps.ChiSquaredSurvival(chiSquare, df).ToVector();

        // Select top features by chi-square score
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(chiSquare, numToSelect);

        IsFitted = true;
    }

    private void FitFastDouble(Matrix<T> data, Vector<T> target, int n, int p)
    {
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int nClasses = classes.Length;
        int nBins = _nBins;
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));

        int[] classCounts = ArrayPool<int>.Shared.Rent(nClasses);
        Array.Clear(classCounts, 0, nClasses);
        for (int i = 0; i < n; i++) classCounts[classIndex[i]]++;

        int[] table = ArrayPool<int>.Shared.Rent(nBins * nClasses);
        int[] binCounts = ArrayPool<int>.Shared.Rent(nBins);
        double[] scoreArr = ArrayPool<double>.Shared.Rent(p);
        var chiVec = new Vector<T>(p);
        ref double dstChi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(chiVec.AsWritableSpan()));
        T tolT = PreprocessingTensorOps.Tolerance<T>(1e-10);
        double tol = Unsafe.As<T, double>(ref tolT);
        double invN = 1.0 / n;
        int maxBin = nBins - 1;

        try
        {
            for (int j = 0; j < p; j++)
            {
                double minVal = double.PositiveInfinity;
                double maxVal = double.NegativeInfinity;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref srcX, i * p + j);
                    if (v < minVal) minVal = v;
                    if (v > maxVal) maxVal = v;
                }
                double range = maxVal - minVal;
                bool varying = range > tol;
                double scale = varying ? maxBin / range : 0.0;

                Array.Clear(table, 0, nBins * nClasses);
                Array.Clear(binCounts, 0, nBins);
                for (int i = 0; i < n; i++)
                {
                    int bin = 0;
                    if (varying)
                    {
                        double v = Unsafe.Add(ref srcX, i * p + j);
                        bin = (int)Math.Floor((v - minVal) * scale);
                        if (bin < 0) bin = 0;
                        else if (bin > maxBin) bin = maxBin;
                    }
                    int c = classIndex[i];
                    table[bin * nClasses + c]++;
                    binCounts[bin]++;
                }

                double chi2 = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc == 0) continue;
                    int bOff = b * nClasses;
                    for (int c = 0; c < nClasses; c++)
                    {
                        double expected = bc * classCounts[c] * invN;
                        if (expected > 0.0)
                        {
                            double diff = table[bOff + c] - expected;
                            chi2 += (diff * diff) / expected;
                        }
                    }
                }
                Unsafe.Add(ref dstChi, j) = chi2;
                scoreArr[j] = chi2;
            }

            _chiSquareScores = chiVec;
            var df = PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble((nBins - 1) * (nClasses - 1)));
            _pValues = FeatureScoringTensorOps.ChiSquaredSurvival(Tensor<T>.FromVector(chiVec), df).ToVector();
            _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(table);
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private void FitFastFloat(Matrix<T> data, Vector<T> target, int n, int p)
    {
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int nClasses = classes.Length;
        int nBins = _nBins;
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));

        int[] classCounts = ArrayPool<int>.Shared.Rent(nClasses);
        Array.Clear(classCounts, 0, nClasses);
        for (int i = 0; i < n; i++) classCounts[classIndex[i]]++;

        int[] table = ArrayPool<int>.Shared.Rent(nBins * nClasses);
        int[] binCounts = ArrayPool<int>.Shared.Rent(nBins);
        double[] scoreArr = ArrayPool<double>.Shared.Rent(p);
        var chiVec = new Vector<T>(p);
        ref float dstChi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(chiVec.AsWritableSpan()));
        T tolT = PreprocessingTensorOps.Tolerance<T>(1e-10);
        double tol = Unsafe.As<T, float>(ref tolT);
        double invN = 1.0 / n;
        int maxBin = nBins - 1;

        try
        {
            for (int j = 0; j < p; j++)
            {
                double minVal = double.PositiveInfinity;
                double maxVal = double.NegativeInfinity;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref srcX, i * p + j);
                    if (v < minVal) minVal = v;
                    if (v > maxVal) maxVal = v;
                }
                double range = maxVal - minVal;
                bool varying = range > tol;
                double scale = varying ? maxBin / range : 0.0;

                Array.Clear(table, 0, nBins * nClasses);
                Array.Clear(binCounts, 0, nBins);
                for (int i = 0; i < n; i++)
                {
                    int bin = 0;
                    if (varying)
                    {
                        double v = Unsafe.Add(ref srcX, i * p + j);
                        bin = (int)Math.Floor((v - minVal) * scale);
                        if (bin < 0) bin = 0;
                        else if (bin > maxBin) bin = maxBin;
                    }
                    int c = classIndex[i];
                    table[bin * nClasses + c]++;
                    binCounts[bin]++;
                }

                double chi2 = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc == 0) continue;
                    int bOff = b * nClasses;
                    for (int c = 0; c < nClasses; c++)
                    {
                        double expected = bc * classCounts[c] * invN;
                        if (expected > 0.0)
                        {
                            double diff = table[bOff + c] - expected;
                            chi2 += (diff * diff) / expected;
                        }
                    }
                }
                Unsafe.Add(ref dstChi, j) = (float)chi2;
                scoreArr[j] = chi2;
            }

            _chiSquareScores = chiVec;
            var df = PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble((nBins - 1) * (nClasses - 1)));
            _pValues = FeatureScoringTensorOps.ChiSquaredSurvival(Tensor<T>.FromVector(chiVec), df).ToVector();
            _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(table);
            ArrayPool<int>.Shared.Return(binCounts);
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
            throw new InvalidOperationException("ChiSquare has not been fitted.");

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
        throw new NotSupportedException("ChiSquare does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ChiSquare has not been fitted.");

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
