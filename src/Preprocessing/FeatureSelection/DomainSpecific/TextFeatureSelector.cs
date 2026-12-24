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

namespace AiDotNet.Preprocessing.FeatureSelection.DomainSpecific;

/// <summary>
/// Feature selection for text/NLP data.
/// </summary>
/// <remarks>
/// <para>
/// TextFeatureSelector is designed for selecting features from text data,
/// such as word frequencies, TF-IDF scores, or word embeddings. It considers
/// text-specific properties like term frequency and document frequency.
/// </para>
/// <para><b>For Beginners:</b> Text data has unique properties - some words are
/// common but uninformative (like "the"), while rare words might be very
/// distinctive. This selector picks words/features that best distinguish
/// between different text categories.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TextFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minDocumentFrequency;
    private readonly double _maxDocumentFrequency;
    private readonly bool _useChiSquare;

    private Vector<T>? _featureScores;
    private Vector<T>? _documentFrequencies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double MinDocumentFrequency => _minDocumentFrequency;
    public double MaxDocumentFrequency => _maxDocumentFrequency;
    public bool UseChiSquare => _useChiSquare;
    public Vector<T>? FeatureScores => _featureScores;
    public Vector<T>? DocumentFrequencies => _documentFrequencies;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TextFeatureSelector(
        int nFeaturesToSelect = 10,
        double minDocumentFrequency = 0.01,
        double maxDocumentFrequency = 0.95,
        bool useChiSquare = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minDocumentFrequency < 0 || minDocumentFrequency > 1)
            throw new ArgumentException("Min document frequency must be between 0 and 1.", nameof(minDocumentFrequency));
        if (maxDocumentFrequency < 0 || maxDocumentFrequency > 1)
            throw new ArgumentException("Max document frequency must be between 0 and 1.", nameof(maxDocumentFrequency));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minDocumentFrequency = minDocumentFrequency;
        _maxDocumentFrequency = maxDocumentFrequency;
        _useChiSquare = useChiSquare;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TextFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");
        if (data.Rows == 0 || data.Columns == 0)
            throw new ArgumentException("Data must contain at least one row and one column.", nameof(data));

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);

        // Compute document frequencies (counted in int: a Half sum of the 0/1 mask stops at 2048)
        var present = engine.TensorGreaterThan(X, NumOps.Zero);
        var documentCounts = engine.ReduceSum(present.Cast<int>(), new[] { 0 }, false).Cast<double>();
        var documentFrequencies = engine.TensorDivideScalar(documentCounts, (double)n).Cast<T>();
        _documentFrequencies = documentFrequencies.ToVector();

        // Filter by document frequency
        var candidateMask = engine.TensorMultiply(
            PreprocessingTensorOps.AtLeast(documentFrequencies, NumOps.FromDouble(_minDocumentFrequency)),
            PreprocessingTensorOps.Not(engine.TensorGreaterThan(documentFrequencies, NumOps.FromDouble(_maxDocumentFrequency))));
        var candidates = PreprocessingTensorOps.MaskPositions(candidateMask);
        var candidateSet = new HashSet<int>(candidates);

        // Compute feature scores (0 for features outside the document-frequency band)
        var scores = _useChiSquare
            ? ComputeChiSquareScores(present.Cast<double>(), target, n, p).Cast<T>()
            : engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(X, y));
        scores = engine.TensorWhere(candidateMask, scores, new Tensor<T>(new[] { p }));
        _featureScores = scores.ToVector();

        // Select top features from candidates
        var order = PreprocessingTensorOps.StableOrder(scores, descending: true);
        int numToSelect = Math.Min(_nFeaturesToSelect, candidates.Length);
        _selectedIndices = order
            .Where(j => candidateSet.Contains(j))
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        // If not enough candidates, add from remaining features
        if (_selectedIndices.Length < _nFeaturesToSelect)
        {
            var remaining = order
                .Where(j => !candidateSet.Contains(j))
                .Take(_nFeaturesToSelect - _selectedIndices.Length);

            _selectedIndices = _selectedIndices.Concat(remaining).OrderBy(x => x).ToArray();
        }

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        var dfVec = new Vector<T>(p);
        var scoreVec = new Vector<T>(p);
        var dfSpan = dfVec.AsWritableSpan();
        var scoreSpan = scoreVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        byte[] candMask = ArrayPool<byte>.Shared.Rent(p);
        double[] scoreVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        double invN = 1.0 / n;

        int[]? classIdx = null;
        int[]? classTotals = null;
        int[]? obsPresent = null;
        double[]? yc = null;
        int classCount = 0;
        double syy = 0.0;

        try
        {
            if (_useChiSquare)
            {
                classIdx = ArrayPool<int>.Shared.Rent(n);
                var classMap = new Dictionary<double, int>();
                if (isDouble)
                {
                    ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double tv = Unsafe.Add(ref tRef, i);
                        if (!classMap.TryGetValue(tv, out int c))
                        {
                            c = classCount++;
                            classMap.Add(tv, c);
                        }

                        classIdx[i] = c;
                    }
                }
                else
                {
                    ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double tv = Unsafe.Add(ref tRef, i);
                        if (!classMap.TryGetValue(tv, out int c))
                        {
                            c = classCount++;
                            classMap.Add(tv, c);
                        }

                        classIdx[i] = c;
                    }
                }

                classTotals = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
                obsPresent = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
                Array.Clear(classTotals, 0, classCount);
                for (int i = 0; i < n; i++)
                {
                    classTotals[classIdx[i]]++;
                }
            }
            else
            {
                yc = ArrayPool<double>.Shared.Rent(n);
                double ySum = 0.0;
                if (isDouble)
                {
                    ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                    double yMean = ySum * invN;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = Unsafe.Add(ref tRef, i) - yMean;
                        yc[i] = dy;
                        syy += dy * dy;
                    }
                }
                else
                {
                    ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                    double yMean = ySum * invN;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = Unsafe.Add(ref tRef, i) - yMean;
                        yc[i] = dy;
                        syy += dy * dy;
                    }
                }
            }

            double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;
            double minDf = isDouble ? _minDocumentFrequency : (float)_minDocumentFrequency;
            double maxDf = isDouble ? _maxDocumentFrequency : (float)_maxDocumentFrequency;

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dfRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dfSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    int docCount = 0;
                    if (_useChiSquare && classIdx is not null && classTotals is not null && obsPresent is not null)
                    {
                        Array.Clear(obsPresent, 0, classCount);
                        for (int i = 0; i < n; i++)
                        {
                            if (Unsafe.Add(ref dRef, i * p + j) > 0.0)
                            {
                                docCount++;
                                obsPresent[classIdx[i]]++;
                            }
                        }

                        double df = docCount / (double)n;
                        Unsafe.Add(ref dfRef, j) = df;
                        bool inBand = df >= minDf && df <= maxDf;
                        candMask[j] = inBand ? (byte)1 : (byte)0;

                        double chi2 = 0.0;
                        if (inBand)
                        {
                            int absentCount = n - docCount;
                            for (int c = 0; c < classCount; c++)
                            {
                                double ct = classTotals[c];
                                double expPres = docCount * ct * invN;
                                if (expPres > 0.0)
                                {
                                    double diff = obsPresent[c] - expPres;
                                    chi2 += (diff * diff) / expPres;
                                }

                                double expAbs = absentCount * ct * invN;
                                if (expAbs > 0.0)
                                {
                                    double diff = (classTotals[c] - obsPresent[c]) - expAbs;
                                    chi2 += (diff * diff) / expAbs;
                                }
                            }
                        }

                        Unsafe.Add(ref sRef, j) = chi2;
                        scoreVals[j] = chi2;
                    }
                    else
                    {
                        double xSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + j);
                            if (v > 0.0) docCount++;
                            xSum += v;
                        }

                        double df = docCount / (double)n;
                        Unsafe.Add(ref dfRef, j) = df;
                        bool inBand = df >= minDf && df <= maxDf;
                        candMask[j] = inBand ? (byte)1 : (byte)0;

                        double rel = 0.0;
                        if (inBand && syy > 1e-10 && yc is not null)
                        {
                            double xMean = xSum * invN;
                            double sxx = 0.0;
                            double sxy = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                                sxx += dx * dx;
                                sxy += dx * yc[i];
                            }

                            if (sxx > 1e-10)
                            {
                                rel = Math.Abs(sxy / (Math.Sqrt(sxx) * sqrtSyy));
                            }
                        }

                        Unsafe.Add(ref sRef, j) = rel;
                        scoreVals[j] = rel;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dfRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dfSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    int docCount = 0;
                    if (_useChiSquare && classIdx is not null && classTotals is not null && obsPresent is not null)
                    {
                        Array.Clear(obsPresent, 0, classCount);
                        for (int i = 0; i < n; i++)
                        {
                            if (Unsafe.Add(ref dRef, i * p + j) > 0f)
                            {
                                docCount++;
                                obsPresent[classIdx[i]]++;
                            }
                        }

                        float df = (float)(docCount * invN);
                        Unsafe.Add(ref dfRef, j) = df;
                        bool inBand = df >= (float)minDf && df <= (float)maxDf;
                        candMask[j] = inBand ? (byte)1 : (byte)0;

                        double chi2 = 0.0;
                        if (inBand)
                        {
                            int absentCount = n - docCount;
                            for (int c = 0; c < classCount; c++)
                            {
                                double ct = classTotals[c];
                                double expPres = docCount * ct * invN;
                                if (expPres > 0.0)
                                {
                                    double diff = obsPresent[c] - expPres;
                                    chi2 += (diff * diff) / expPres;
                                }

                                double expAbs = absentCount * ct * invN;
                                if (expAbs > 0.0)
                                {
                                    double diff = (classTotals[c] - obsPresent[c]) - expAbs;
                                    chi2 += (diff * diff) / expAbs;
                                }
                            }
                        }

                        float chi2F = (float)chi2;
                        Unsafe.Add(ref sRef, j) = chi2F;
                        scoreVals[j] = chi2F;
                    }
                    else
                    {
                        double xSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            float v = Unsafe.Add(ref dRef, i * p + j);
                            if (v > 0f) docCount++;
                            xSum += v;
                        }

                        float df = (float)(docCount * invN);
                        Unsafe.Add(ref dfRef, j) = df;
                        bool inBand = df >= (float)minDf && df <= (float)maxDf;
                        candMask[j] = inBand ? (byte)1 : (byte)0;

                        double rel = 0.0;
                        if (inBand && syy > 1e-10 && yc is not null)
                        {
                            double xMean = xSum * invN;
                            double sxx = 0.0;
                            double sxy = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                                sxx += dx * dx;
                                sxy += dx * yc[i];
                            }

                            if (sxx > 1e-10)
                            {
                                rel = Math.Abs(sxy / (Math.Sqrt(sxx) * sqrtSyy));
                            }
                        }

                        float relF = (float)rel;
                        Unsafe.Add(ref sRef, j) = relF;
                        scoreVals[j] = relF;
                    }
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scoreVals[b].CompareTo(scoreVals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int targetSel = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[targetSel];
            int pos = 0;
            for (int k = 0; k < p && pos < targetSel; k++)
            {
                int j = order[k];
                if (candMask[j] != 0)
                {
                    selected[pos++] = j;
                }
            }

            for (int k = 0; k < p && pos < targetSel; k++)
            {
                int j = order[k];
                if (candMask[j] == 0)
                {
                    selected[pos++] = j;
                }
            }

            Array.Sort(selected);
            _documentFrequencies = dfVec;
            _featureScores = scoreVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(candMask);
            ArrayPool<double>.Shared.Return(scoreVals);
            ArrayPool<int>.Shared.Return(order);
            if (classIdx is not null) ArrayPool<int>.Shared.Return(classIdx);
            if (classTotals is not null) ArrayPool<int>.Shared.Return(classTotals);
            if (obsPresent is not null) ArrayPool<int>.Shared.Return(obsPresent);
            if (yc is not null) ArrayPool<double>.Shared.Return(yc);
        }
    }

    /// <summary>
    /// Chi-square statistic of every feature's presence against the classes. The contingency counts and the
    /// expected-count products exceed Half's exact-integer (2048) and finite (65504) ranges, so the table is built
    /// and scored in double.
    /// </summary>
    private static Tensor<double> ComputeChiSquareScores(Tensor<double> present, Vector<T> target, int n, int p)
    {
        var engine = AiDotNetEngine.Current;

        // Get class counts
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        var membership = PreprocessingTensorOps.ClassOneHot<double>(classIndex, k);
        var classTotals = engine.ReduceSum(membership, new[] { 0 }, false);

        // Contingency table: rows with the feature present / absent in each class ([p, k] each)
        var observedPresent = engine.TensorMatMul(engine.TensorTranspose(present), membership);
        var observedAbsent = engine.TensorSubtract(
            engine.TensorBroadcastTo(engine.Reshape(classTotals, new[] { 1, k }), new[] { p, k }), observedPresent);

        // Expected counts: (feature total) * (class total) / n
        var featureCount = engine.ReduceSum(present, new[] { 0 }, false);
        double total = n;
        var expectedPresent = engine.TensorDivideScalar(engine.TensorOuter(featureCount, classTotals), total);
        var expectedAbsent = engine.TensorDivideScalar(engine.TensorOuter(
            engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { p }, total), featureCount), classTotals), total);

        // Compute chi-square statistic over the cells with a positive expected count
        return engine.TensorAdd(ChiSquareTerms(observedPresent, expectedPresent), ChiSquareTerms(observedAbsent, expectedAbsent));
    }

    private static Tensor<double> ChiSquareTerms(Tensor<double> observed, Tensor<double> expected)
    {
        var engine = AiDotNetEngine.Current;
        var terms = engine.TensorDivide(engine.TensorSquare(engine.TensorSubtract(observed, expected)), expected);
        var kept = engine.TensorWhere(engine.TensorGreaterThan(expected, 0.0), terms, new Tensor<double>(expected.Shape.ToArray()));
        return engine.ReduceSum(kept, new[] { 1 }, false);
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
            throw new InvalidOperationException("TextFeatureSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("TextFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TextFeatureSelector has not been fitted.");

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
            return _selectedIndices.Select(i => $"Term{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
