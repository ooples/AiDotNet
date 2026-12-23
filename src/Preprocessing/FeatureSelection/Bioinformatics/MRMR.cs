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

namespace AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;

/// <summary>
/// Minimum Redundancy Maximum Relevance (mRMR) feature selection.
/// </summary>
/// <remarks>
/// <para>
/// mRMR selects features that have high relevance to the target (maximum relevance)
/// while minimizing redundancy among selected features. Originally developed for
/// gene expression analysis.
/// </para>
/// <para><b>For Beginners:</b> Imagine choosing team members: you want people with
/// the right skills (relevance to the task) but with different specialties so they
/// don't overlap (minimum redundancy). mRMR finds features that are predictive of
/// the target but provide diverse, non-overlapping information.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MRMR<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly MRMRMethod _method;

    private Vector<T>? _mrmrScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public enum MRMRMethod
    {
        /// <summary>MID: Mutual Information Difference (I - R)</summary>
        MID,
        /// <summary>MIQ: Mutual Information Quotient (I / R)</summary>
        MIQ
    }

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MRMRScores => _mrmrScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MRMR(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        MRMRMethod method = MRMRMethod.MID,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _method = method;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MRMR requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, target, n, p);
            return;
        }

        // Discretize data and target (one-hot bins)
        var engine = Engine;
        var xBins = PreprocessingTensorOps.RangeScaledBinOneHot(Tensor<T>.FromMatrix(data), _nBins);
        var yBins = PreprocessingTensorOps.RangeScaledBinOneHot(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins);

        // Mutual information with target
        var relevance = engine.Reshape(
            PreprocessingTensorOps.HistogramMutualInformation(xBins, yBins, _nBins, bits: false, clampAtZero: false),
            new[] { p });

        // Greedy forward selection with mRMR criterion; redundancySum[j] accumulates MI(j, s) over selected s
        var selected = new List<int>();
        var isSelected = new bool[p];
        var redundancySum = new Tensor<T>(new[] { p });
        var excluded = PreprocessingTensorOps.Filled(new[] { p }, NumOps.MinValue);
        T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var selectedScores = new Tensor<T>[p];

        while (selected.Count < Math.Min(_nFeaturesToSelect, p))
        {
            var redundancy = selected.Count > 0
                ? engine.TensorDivideScalar(redundancySum, PreprocessingTensorOps.CountAsScalar<T>(selected.Count))
                : redundancySum;

            var score = _method == MRMRMethod.MID
                ? engine.TensorSubtract(relevance, redundancy)
                : engine.TensorWhere(engine.TensorGreaterThan(redundancy, eps), engine.TensorDivide(relevance, redundancy), relevance);

            var open = engine.TensorWhere(isSelected, excluded, score);
            int bestFeature = PreprocessingTensorOps.FirstArgMax(open);
            // Keep only the selected feature's score: retaining every open [p] tensor costs O(p * k)
            selectedScores[bestFeature] = engine.TensorIndexSelect(
                open, new Tensor<int>(new[] { bestFeature }, new[] { 1 }), 0);
            selected.Add(bestFeature);
            isSelected[bestFeature] = true;

            var bestBins = engine.TensorSlice(xBins, new[] { 0, bestFeature * _nBins }, new[] { n, _nBins });
            redundancySum = engine.TensorAdd(redundancySum, engine.Reshape(
                PreprocessingTensorOps.HistogramMutualInformation(xBins, bestBins, _nBins, bits: false, clampAtZero: false),
                new[] { p }));
        }

        // Each selected feature keeps the mRMR score it was selected with; the rest stay 0
        var scores = new Tensor<T>(new[] { p });
        foreach (int j in selected)
        {
            var position = new Tensor<int>(new[] { j }, new[] { 1 });
            scores = engine.TensorIndexCopy(scores, 0, position, selectedScores[j]);
        }

        _mrmrScores = scores.ToVector();
        _selectedIndices = selected.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int bins = _nBins;
        int k = Math.Min(_nFeaturesToSelect, p);
        double invN = 1.0 / n;
        double invN2 = invN * invN;

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        // Column-major binned matrix: xBins[j * n + i] for fast contiguous MI scans
        int[] xBins = ArrayPool<int>.Shared.Rent(p * n);
        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] xMarg = ArrayPool<int>.Shared.Rent(p * bins);
        int[] yMarg = ArrayPool<int>.Shared.Rent(bins);
        int[] joint = ArrayPool<int>.Shared.Rent(bins * bins);
        double[] relevance = ArrayPool<double>.Shared.Rent(p);
        double[] redundancySum = ArrayPool<double>.Shared.Rent(p);
        double[] finalScores = ArrayPool<double>.Shared.Rent(p);
        bool[] isSelected = ArrayPool<bool>.Shared.Rent(p);

        try
        {
            Array.Clear(xMarg, 0, p * bins);
            Array.Clear(yMarg, 0, bins);
            Array.Clear(redundancySum, 0, p);
            Array.Clear(finalScores, 0, p);
            Array.Clear(isSelected, 0, p);

            // Bin target
            double tMin = isDouble ? dTarget : fTarget;
            double tMax = tMin;
            for (int i = 1; i < n; i++)
            {
                double v = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                if (v < tMin) tMin = v;
                if (v > tMax) tMax = v;
            }
            double tRange = tMax - tMin;
            double binsMinus1 = bins - 1;
            if (tRange > 1e-10)
            {
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dTarget, i);
                        int b = (int)Math.Floor(((v - tMin) / tRange) * binsMinus1);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        yBins[i] = b;
                        yMarg[b]++;
                    }
                }
                else
                {
                    float ftMin = (float)tMin;
                    float ftRange = (float)tRange;
                    float fBinsMinus1 = (float)binsMinus1;
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref fTarget, i);
                        int b = (int)Math.Floor(((v - ftMin) / ftRange) * fBinsMinus1);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        yBins[i] = b;
                        yMarg[b]++;
                    }
                }
            }
            else
            {
                Array.Clear(yBins, 0, n);
                yMarg[0] = n;
            }

            // Bin each feature column and compute relevance MI(j, target)
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                int margOff = j * bins;
                double cMin = isDouble ? Unsafe.Add(ref dData, j) : Unsafe.Add(ref fData, j);
                double cMax = cMin;
                for (int i = 1; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref dData, i * p + j) : Unsafe.Add(ref fData, i * p + j);
                    if (v < cMin) cMin = v;
                    if (v > cMax) cMax = v;
                }
                double cRange = cMax - cMin;
                if (cRange > 1e-10)
                {
                    if (isDouble)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dData, i * p + j);
                            int b = (int)Math.Floor(((v - cMin) / cRange) * binsMinus1);
                            if (b < 0) b = 0;
                            else if (b >= bins) b = bins - 1;
                            xBins[colOff + i] = b;
                            xMarg[margOff + b]++;
                        }
                    }
                    else
                    {
                        float fcMin = (float)cMin;
                        float fcRange = (float)cRange;
                        float fBinsMinus1 = (float)binsMinus1;
                        for (int i = 0; i < n; i++)
                        {
                            float v = Unsafe.Add(ref fData, i * p + j);
                            int b = (int)Math.Floor(((v - fcMin) / fcRange) * fBinsMinus1);
                            if (b < 0) b = 0;
                            else if (b >= bins) b = bins - 1;
                            xBins[colOff + i] = b;
                            xMarg[margOff + b]++;
                        }
                    }
                }
                else
                {
                    Array.Clear(xBins, colOff, n);
                    xMarg[margOff] = n;
                }

                Array.Clear(joint, 0, bins * bins);
                for (int i = 0; i < n; i++)
                    joint[xBins[colOff + i] * bins + yBins[i]]++;

                double mi = 0.0;
                for (int bx = 0; bx < bins; bx++)
                {
                    int mx = xMarg[margOff + bx];
                    if (mx == 0) continue;
                    int jRow = bx * bins;
                    for (int by = 0; by < bins; by++)
                    {
                        int jc = joint[jRow + by];
                        if (jc > 0)
                        {
                            double pxy = jc * invN;
                            double pxpy = (double)mx * yMarg[by] * invN2;
                            mi += pxy * Math.Log(pxy / pxpy + 1e-10);
                        }
                    }
                }
                relevance[j] = mi;
            }

            // Greedy forward selection
            var selectedArr = new int[k];
            for (int step = 0; step < k; step++)
            {
                int bestFeature = -1;
                double bestScore = double.NegativeInfinity;
                double invStep = step > 0 ? 1.0 / step : 0.0;

                for (int j = 0; j < p; j++)
                {
                    if (isSelected[j]) continue;
                    double red = step > 0 ? redundancySum[j] * invStep : 0.0;
                    double sc = _method == MRMRMethod.MID
                        ? relevance[j] - red
                        : (red > 1e-10 ? relevance[j] / red : relevance[j]);
                    if (sc > bestScore)
                    {
                        bestScore = sc;
                        bestFeature = j;
                    }
                }

                selectedArr[step] = bestFeature;
                isSelected[bestFeature] = true;
                finalScores[bestFeature] = bestScore;

                if (step + 1 < k)
                {
                    int bestColOff = bestFeature * n;
                    int bestMargOff = bestFeature * bins;
                    for (int j = 0; j < p; j++)
                    {
                        if (isSelected[j]) continue;
                        int colOff = j * n;
                        int margOff = j * bins;
                        Array.Clear(joint, 0, bins * bins);
                        for (int i = 0; i < n; i++)
                            joint[xBins[colOff + i] * bins + xBins[bestColOff + i]]++;

                        double mi = 0.0;
                        for (int bx = 0; bx < bins; bx++)
                        {
                            int mx = xMarg[margOff + bx];
                            if (mx == 0) continue;
                            int jRow = bx * bins;
                            for (int by = 0; by < bins; by++)
                            {
                                int jc = joint[jRow + by];
                                if (jc > 0)
                                {
                                    double pxy = jc * invN;
                                    double pxpy = (double)mx * xMarg[bestMargOff + by] * invN2;
                                    mi += pxy * Math.Log(pxy / pxpy + 1e-10);
                                }
                            }
                        }
                        redundancySum[j] += mi;
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = finalScores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)finalScores[j];
            }

            Array.Sort(selectedArr);
            _mrmrScores = scoreVec;
            _selectedIndices = selectedArr;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(xBins);
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(xMarg);
            ArrayPool<int>.Shared.Return(yMarg);
            ArrayPool<int>.Shared.Return(joint);
            ArrayPool<double>.Shared.Return(relevance);
            ArrayPool<double>.Shared.Return(redundancySum);
            ArrayPool<double>.Shared.Return(finalScores);
            ArrayPool<bool>.Shared.Return(isSelected);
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
            throw new InvalidOperationException("MRMR has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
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
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MRMR does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MRMR has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
