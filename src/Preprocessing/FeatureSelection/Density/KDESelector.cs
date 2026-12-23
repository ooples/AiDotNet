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

namespace AiDotNet.Preprocessing.FeatureSelection.Density;

/// <summary>
/// Kernel Density Estimation (KDE) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on how well their density distributions separate
/// between different classes.
/// </para>
/// <para><b>For Beginners:</b> KDE estimates how data points are spread out.
/// Features where different classes have clearly separate density patterns
/// are better for classification.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KDESelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _bandwidth;

    private Vector<T>? _separationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Bandwidth => _bandwidth;
    public Vector<T>? SeparationScores => _separationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KDESelector(
        int nFeaturesToSelect = 10,
        double bandwidth = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _bandwidth = bandwidth;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "KDESelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        // Standardize features (population std; a feature with std not above 1e-10 is left as is)
        var mean = engine.ReduceMean(X, new[] { 0 }, true);
        var centered = engine.TensorSubtract(X, engine.TensorBroadcastTo(mean, new[] { n, p }));
        var std = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered), new[] { 0 }, true));
        var standardized = engine.TensorWhere(
            engine.TensorBroadcastTo(engine.TensorGreaterThan(std, PreprocessingTensorOps.Tolerance<T>(1e-10)), new[] { n, p }),
            engine.TensorDivide(centered, engine.TensorBroadcastTo(std, new[] { n, p })), X);

        // Compute class-specific densities at evaluation points (50 points from each feature's min to max)
        int nEvalPoints = 50;
        var minVal = PreprocessingTensorOps.ColumnMin(standardized);
        var evalPoints = FeatureScoringTensorOps.EvenGrid(
            minVal, engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(standardized), minVal), nEvalPoints);

        // Compute KDE for each class
        var classDensities = new Tensor<T>[k];
        for (int c = 0; c < k; c++)
            classDensities[c] = ComputeKDE(
                FeatureScoringTensorOps.Rows(standardized, FeatureScoringTensorOps.GroupMembers(classIndex, c)), evalPoints);

        // Compute separation score: average symmetric KL divergence between class densities
        var totalSeparation = new Tensor<T>(new[] { p });
        int pairs = 0;
        for (int ci = 0; ci < k; ci++)
        {
            for (int cj = ci + 1; cj < k; cj++)
            {
                totalSeparation = engine.TensorAdd(totalSeparation, ComputeSymmetricKL(classDensities[ci], classDensities[cj]));
                pairs++;
            }
        }

        var scores = pairs > 0 ? engine.TensorDivideScalar(totalSeparation, NumOps.FromDouble(pairs)) : totalSeparation;
        _separationScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        const int nEval = 50;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] uniqueBuf = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(scores, 0, p);
            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
            }
            Array.Sort(uniqueBuf, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || uniqueBuf[i] != uniqueBuf[i - 1])
                    uniqueBuf[k++] = uniqueBuf[i];
            }

            if (k >= 2)
            {
                int[] counts = ArrayPool<int>.Shared.Rent(k);
                int[] classOffsets = ArrayPool<int>.Shared.Rent(k + 1);
                int[] classCursor = ArrayPool<int>.Shared.Rent(k);
                int[] groupedRows = ArrayPool<int>.Shared.Rent(n);
                double[] evalPts = ArrayPool<double>.Shared.Rent(nEval);
                double[] densities = ArrayPool<double>.Shared.Rent(k * nEval);
                double[] normFactors = ArrayPool<double>.Shared.Rent(k);
                try
                {
                    Array.Clear(counts, 0, k);
                    for (int i = 0; i < n; i++)
                    {
                        int c = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]);
                        classIndex[i] = c;
                        counts[c]++;
                    }

                    double sqrt2Pi = Math.Sqrt(2.0 * Math.PI);
                    classOffsets[0] = 0;
                    for (int c = 0; c < k; c++)
                    {
                        classCursor[c] = classOffsets[c];
                        classOffsets[c + 1] = classOffsets[c] + counts[c];
                        normFactors[c] = counts[c] > 0 ? 1.0 / (counts[c] * _bandwidth * sqrt2Pi) : 0.0;
                    }
                    for (int i = 0; i < n; i++)
                    {
                        int c = classIndex[i];
                        groupedRows[classCursor[c]++] = i;
                    }

                    double invN = 1.0 / n;
                    double invBw = 1.0 / _bandwidth;
                    double invEvalMinus1 = 1.0 / (nEval - 1);
                    double invPairs = 1.0 / (k * (k - 1) * 0.5);

                    for (int j = 0; j < p; j++)
                    {
                        double mean = 0.0;
                        if (isDouble)
                        {
                            for (int i = 0; i < n; i++)
                            {
                                double v = Unsafe.Add(ref dData, i * p + j);
                                colBuf[i] = v;
                                mean += v;
                            }
                        }
                        else
                        {
                            for (int i = 0; i < n; i++)
                            {
                                double v = Unsafe.Add(ref fData, i * p + j);
                                colBuf[i] = v;
                                mean += v;
                            }
                        }
                        mean *= invN;

                        double varSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double diff = colBuf[i] - mean;
                            varSum += diff * diff;
                        }
                        double std = Math.Sqrt(varSum * invN);
                        if (std > 1e-10)
                        {
                            double invStd = 1.0 / std;
                            for (int i = 0; i < n; i++)
                                colBuf[i] = (colBuf[i] - mean) * invStd;
                        }

                        double minV = colBuf[0];
                        double maxV = minV;
                        for (int i = 1; i < n; i++)
                        {
                            double v = colBuf[i];
                            if (v < minV) minV = v;
                            if (v > maxV) maxV = v;
                        }
                        double step = (maxV - minV) * invEvalMinus1;
                        for (int e = 0; e < nEval; e++)
                            evalPts[e] = minV + e * step;

                        for (int c = 0; c < k; c++)
                        {
                            int cStart = classOffsets[c];
                            int cEnd = classOffsets[c + 1];
                            double nf = normFactors[c];
                            int dOff = c * nEval;
                            for (int e = 0; e < nEval; e++)
                            {
                                double ep = evalPts[e];
                                double sum = 0.0;
                                for (int idx = cStart; idx < cEnd; idx++)
                                {
                                    double z = (ep - colBuf[groupedRows[idx]]) * invBw;
                                    sum += Math.Exp(-0.5 * z * z);
                                }
                                densities[dOff + e] = sum * nf + 1e-10;
                            }
                        }

                        double sepSum = 0.0;
                        for (int ci = 0; ci < k; ci++)
                        {
                            int off1 = ci * nEval;
                            for (int cj = ci + 1; cj < k; cj++)
                            {
                                int off2 = cj * nEval;
                                double kl = 0.0;
                                for (int e = 0; e < nEval; e++)
                                {
                                    double pVal = densities[off1 + e];
                                    double qVal = densities[off2 + e];
                                    if (pVal > 1e-10 && qVal > 1e-10)
                                        kl += pVal * Math.Log(pVal / qVal) + qVal * Math.Log(qVal / pVal);
                                }
                                sepSum += 0.5 * kl;
                            }
                        }

                        scores[j] = sepSum * invPairs;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(counts);
                    ArrayPool<int>.Shared.Return(classOffsets);
                    ArrayPool<int>.Shared.Return(classCursor);
                    ArrayPool<int>.Shared.Return(groupedRows);
                    ArrayPool<double>.Shared.Return(evalPts);
                    ArrayPool<double>.Shared.Return(densities);
                    ArrayPool<double>.Shared.Return(normFactors);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _separationScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = scores[bIdx].CompareTo(scores[aIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(uniqueBuf);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private Tensor<T> ComputeKDE(Tensor<T> data, Tensor<T> evalPoints)
    {
        var engine = Engine;
        T normFactor = NumOps.Divide(NumOps.One,
            NumOps.FromDouble(data.Shape[0] * _bandwidth * Math.Sqrt(2 * Math.PI)));
        var sums = FeatureScoringTensorOps.GaussianKernelSums(evalPoints, data, NumOps.FromDouble(_bandwidth));

        // Add small constant to avoid log(0)
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(sums, normFactor), PreprocessingTensorOps.Tolerance<T>(1e-10));
    }

    private Tensor<T> ComputeSymmetricKL(Tensor<T> p, Tensor<T> q)
    {
        // Sum over the evaluation points where both densities are above 1e-10
        var engine = Engine;
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var both = engine.TensorMultiply(engine.TensorGreaterThan(p, floor), engine.TensorGreaterThan(q, floor));
        var klPQ = engine.TensorMultiply(p, engine.TensorLog(engine.TensorDivide(p, q)));
        var klQP = engine.TensorMultiply(q, engine.TensorLog(engine.TensorDivide(q, p)));
        var terms = engine.TensorWhere(both, engine.TensorAdd(klPQ, klQP), new Tensor<T>(p.Shape.ToArray()));
        return engine.TensorDivideScalar(engine.ReduceSum(terms, new[] { 0 }, false), NumOps.FromDouble(2));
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
            throw new InvalidOperationException("KDESelector has not been fitted.");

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
        throw new NotSupportedException("KDESelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KDESelector has not been fitted.");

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
