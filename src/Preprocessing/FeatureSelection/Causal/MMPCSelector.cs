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

namespace AiDotNet.Preprocessing.FeatureSelection.Causal;

/// <summary>
/// MMPC (Max-Min Parents and Children) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features using the MMPC algorithm, which identifies the Markov
/// blanket of the target - the minimal set of features needed for prediction.
/// </para>
/// <para><b>For Beginners:</b> MMPC finds features that are direct causes or
/// effects of the target (parents/children in a causal graph). It uses conditional
/// independence tests to identify these relationships. The result is a minimal
/// set of truly relevant features, removing spurious correlations.
/// </para>
/// <para>
/// <b>Note:</b> The alpha parameter in this implementation is used as a minimum association
/// threshold (correlation magnitude), not as a p-value significance level as in traditional MMPC.
/// Features with association below this threshold are considered conditionally independent.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MMPCSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minAssociationThreshold;

    private Vector<T>? _associationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double MinAssociationThreshold => _minAssociationThreshold;
    public Vector<T>? AssociationScores => _associationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MMPCSelector(
        int nFeaturesToSelect = 10,
        double minAssociationThreshold = 0.05,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minAssociationThreshold <= 0 || minAssociationThreshold >= 1)
            throw new ArgumentException("Minimum association threshold must be between 0 and 1.", nameof(minAssociationThreshold));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minAssociationThreshold = minAssociationThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MMPCSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Half and BFloat16 run in float and the association scores are cast back once: the conditioning column's
        // sum of squares passes Half's 65504 once its values pass 256 / sqrt(n), which zeroed every slope and left
        // the residuals unconditioned
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        List<int> candidates;
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            candidates = SelectCandidates(X.Cast<float>(), y.Cast<float>(), out var wideScores);
            _associationScores = wideScores.Cast<T>().ToVector();
        }
        else
        {
            candidates = SelectCandidates(X, y, out var scores);
            _associationScores = scores.ToVector();
        }

        _selectedIndices = candidates.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    /// <summary>
    /// The min-max parents-and-children candidates of the target among the columns of <paramref name="X"/> ([n, p]),
    /// with the marginal association scores in <paramref name="scores"/>.
    /// </summary>
    private List<int> SelectCandidates<TC>(Tensor<TC> X, Tensor<TC> y, out Tensor<TC> scores)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int p = X.Shape[1];
        var xc = engine.TensorSubtract(X, engine.ReduceMean(X, new[] { 0 }, true));
        var yc = engine.TensorSubtractScalar(y, engine.TensorMean(y));
        TC threshold = ops.FromDouble(_minAssociationThreshold);

        // Marginal association with the target
        scores = engine.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(X, y));

        // Phase 1: Forward - greedy min-max selection. minAssoc[j] is the smallest association of j with
        // the target over the empty set and every single current candidate (partial association).
        var candidates = new List<int>();
        var isCandidate = new bool[p];
        var partialColumns = new Dictionary<int, Tensor<TC>>();
        var excluded = PreprocessingTensorOps.Filled(new[] { p }, ops.FromDouble(-1.0));
        var minAssoc = scores;

        while (candidates.Count < Math.Min(_nFeaturesToSelect, p))
        {
            var open = engine.TensorWhere(isCandidate, excluded, minAssoc);
            int bestFeature = PreprocessingTensorOps.FirstArgMax(open);
            if (PreprocessingTensorOps.IsBelow(engine.TensorMaxValue(open), threshold))
                break;

            candidates.Add(bestFeature);
            isCandidate[bestFeature] = true;
            var partial = PartialAssociations(xc, yc, bestFeature);
            partialColumns[bestFeature] = partial;
            minAssoc = engine.TensorMin(minAssoc, partial);
        }

        // Phase 2: Backward - remove candidates whose association falls below the threshold given
        // every other candidate.
        if (candidates.Count > 1)
        {
            int m = candidates.Count;
            var candidateIndex = new Tensor<int>(candidates.ToArray(), new[] { m });
            var columns = new Tensor<TC>[m];
            for (int b = 0; b < m; b++)
                columns[b] = engine.TensorIndexSelect(partialColumns[candidates[b]], candidateIndex, 0);
            var pairwise = engine.TensorStack(columns, 1); // [a, b] = partial association of a given b
            var offDiagonal = PreprocessingTensorOps.Not(engine.TensorEye<TC>(m));
            var dependent = engine.TensorMultiply(PreprocessingTensorOps.AtLeast(pairwise, threshold), offDiagonal);
            var anyDependent = engine.ReduceMax(dependent, new[] { 1 }, false);
            var independent = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(anyDependent));
            var remove = new HashSet<int>(independent.Select(a => candidates[a]));
            candidates.RemoveAll(remove.Contains);
            foreach (int j in remove)
                isCandidate[j] = false;
        }

        // If we have fewer than requested, add more by score
        if (candidates.Count < _nFeaturesToSelect)
        {
            int extra = Math.Min(_nFeaturesToSelect - candidates.Count, p - candidates.Count);
            var open = engine.TensorWhere(isCandidate, excluded, scores);
            candidates.AddRange(PreprocessingTensorOps.TopKIndicesSorted(open, extra));
        }

        return candidates;
    }

    private static Tensor<TC> PartialAssociations<TC>(Tensor<TC> xc, Tensor<TC> yc, int conditioning)
    {
        // |corr(resid(x_j | z), resid(y | z))| for every column j, with z the conditioning column
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int n = xc.Shape[0];
        var z = PreprocessingTensorOps.ColumnVector(xc, conditioning);
        TC varZ = TensorReductionHelper.SumOfSquares(engine, z);
        var residX = xc;
        var residY = yc;
        if (ops.GreaterThan(varZ, PreprocessingTensorOps.Tolerance<TC>(1e-10)))
        {
            var zColumn = engine.Reshape(z, new[] { n, 1 });
            var slopeX = engine.TensorDivideScalar(engine.TensorMatMul(engine.TensorTranspose(zColumn), xc), varZ);
            residX = engine.TensorSubtract(xc, engine.TensorMatMul(zColumn, slopeX));
            TC slopeY = ops.Divide(engine.TensorSum(engine.TensorMultiply(yc, z)), varZ);
            residY = engine.TensorSubtract(yc, engine.TensorMultiplyScalar(z, slopeY));
        }

        return engine.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(residX, residY));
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
            throw new InvalidOperationException("MMPCSelector has not been fitted.");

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
        int maxCand = Math.Min(_nFeaturesToSelect, p);
        double[] xc = ArrayPool<double>.Shared.Rent(p * n);
        double[] yc = ArrayPool<double>.Shared.Rent(n);
        double[] residY = ArrayPool<double>.Shared.Rent(n);
        double[] residX = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] minAssoc = ArrayPool<double>.Shared.Rent(p);
        double[] partialStore = ArrayPool<double>.Shared.Rent(maxCand * p);
        int[] candidates = ArrayPool<int>.Shared.Rent(maxCand);
        bool[] isCandidate = ArrayPool<bool>.Shared.Rent(p);
        bool[] removeFlag = ArrayPool<bool>.Shared.Rent(maxCand);
        try
        {
            double invN = 1.0 / n;
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double yMean = 0.0;
            double yMax = 0.0, syyScaled = 0.0, sqrtSyyScaled = 0.0, yNorm = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean *= invN;
                for (int r = 0; r < n; r++)
                {
                    double dy = Unsafe.Add(ref tRef, r) - yMean;
                    yc[r] = dy;
                    double a = Math.Abs(dy);
                    if (a > yMax) yMax = a;
                }
                double invYMax = yMax > 0.0 ? 1.0 / yMax : 0.0;
                if (yMax > 0.0)
                {
                    for (int r = 0; r < n; r++)
                    {
                        double ys = yc[r] * invYMax;
                        syyScaled += ys * ys;
                    }
                    sqrtSyyScaled = Math.Sqrt(syyScaled);
                    yNorm = yMax * sqrtSyyScaled;
                }
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                    xMean *= invN;
                    int colOff = j * n;
                    double xMax = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                        xc[colOff + r] = dx;
                        double a = Math.Abs(dx);
                        if (a > xMax) xMax = a;
                    }
                    double sc = 0.0;
                    if (xMax > 0.0 && yMax > 0.0)
                    {
                        double invXMax = 1.0 / xMax;
                        double sxxScaled = 0.0, sxyScaled = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double xs = xc[colOff + r] * invXMax;
                            sxxScaled += xs * xs;
                            sxyScaled += xs * (yc[r] * invYMax);
                        }
                        double sqrtSxxScaled = Math.Sqrt(sxxScaled);
                        double xNorm = xMax * sqrtSxxScaled;
                        if (xNorm * yNorm > 1e-10)
                            sc = Math.Abs(sxyScaled / (sqrtSxxScaled * sqrtSyyScaled));
                    }
                    scores[j] = sc;
                    minAssoc[j] = sc;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean *= invN;
                for (int r = 0; r < n; r++)
                {
                    double dy = Unsafe.Add(ref tRef, r) - yMean;
                    yc[r] = dy;
                    double a = Math.Abs(dy);
                    if (a > yMax) yMax = a;
                }
                double invYMax = yMax > 0.0 ? 1.0 / yMax : 0.0;
                if (yMax > 0.0)
                {
                    for (int r = 0; r < n; r++)
                    {
                        double ys = yc[r] * invYMax;
                        syyScaled += ys * ys;
                    }
                    sqrtSyyScaled = Math.Sqrt(syyScaled);
                    yNorm = yMax * sqrtSyyScaled;
                }
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                    xMean *= invN;
                    int colOff = j * n;
                    double xMax = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                        xc[colOff + r] = dx;
                        double a = Math.Abs(dx);
                        if (a > xMax) xMax = a;
                    }
                    double sc = 0.0;
                    if (xMax > 0.0 && yMax > 0.0)
                    {
                        double invXMax = 1.0 / xMax;
                        double sxxScaled = 0.0, sxyScaled = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double xs = xc[colOff + r] * invXMax;
                            sxxScaled += xs * xs;
                            sxyScaled += xs * (yc[r] * invYMax);
                        }
                        double sqrtSxxScaled = Math.Sqrt(sxxScaled);
                        double xNorm = xMax * sqrtSxxScaled;
                        if (xNorm * yNorm > 1e-10)
                            sc = Math.Abs(sxyScaled / (sqrtSxxScaled * sqrtSyyScaled));
                    }
                    scores[j] = sc;
                    minAssoc[j] = sc;
                }
            }

            Array.Clear(isCandidate, 0, p);
            int candCount = 0;

            // Phase 1: Forward
            while (candCount < maxCand)
            {
                int bestFeature = -1;
                double bestVal = -1.0;
                for (int j = 0; j < p; j++)
                {
                    if (!isCandidate[j] && minAssoc[j] > bestVal)
                    {
                        bestVal = minAssoc[j];
                        bestFeature = j;
                    }
                }

                if (bestFeature < 0 || bestVal < _minAssociationThreshold)
                    break;

                candidates[candCount] = bestFeature;
                isCandidate[bestFeature] = true;

                int zOff = bestFeature * n;
                double varZ = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double zr = xc[zOff + r];
                    varZ += zr * zr;
                }

                int pOff = candCount * p;
                if (varZ > 1e-10)
                {
                    double invVarZ = 1.0 / varZ;
                    double zy = 0.0;
                    for (int r = 0; r < n; r++) zy += yc[r] * xc[zOff + r];
                    double slopeY = zy * invVarZ;

                    double ryMean = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double ry = yc[r] - slopeY * xc[zOff + r];
                        residY[r] = ry;
                        ryMean += ry;
                    }
                    ryMean *= invN;
                    double ryMax = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double ry = residY[r] - ryMean;
                        residY[r] = ry;
                        double a = Math.Abs(ry);
                        if (a > ryMax) ryMax = a;
                    }
                    double invRyMax = ryMax > 0.0 ? 1.0 / ryMax : 0.0;
                    double sryScaled = 0.0, sqrtSryScaled = 0.0, ryNorm = 0.0;
                    if (ryMax > 0.0)
                    {
                        for (int r = 0; r < n; r++)
                        {
                            double rys = residY[r] * invRyMax;
                            sryScaled += rys * rys;
                        }
                        sqrtSryScaled = Math.Sqrt(sryScaled);
                        ryNorm = ryMax * sqrtSryScaled;
                    }

                    for (int j = 0; j < p; j++)
                    {
                        int colOff = j * n;
                        double zx = 0.0;
                        for (int r = 0; r < n; r++) zx += xc[zOff + r] * xc[colOff + r];
                        double slopeX = zx * invVarZ;

                        double rxMax = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double rx = xc[colOff + r] - slopeX * xc[zOff + r];
                            residX[r] = rx;
                            double a = Math.Abs(rx);
                            if (a > rxMax) rxMax = a;
                        }
                        double pa = 0.0;
                        if (rxMax > 0.0 && ryMax > 0.0)
                        {
                            double invRxMax = 1.0 / rxMax;
                            double srxScaled = 0.0, sxyScaled = 0.0;
                            for (int r = 0; r < n; r++)
                            {
                                double rxs = residX[r] * invRxMax;
                                srxScaled += rxs * rxs;
                                sxyScaled += rxs * (residY[r] * invRyMax);
                            }
                            double sqrtSrxScaled = Math.Sqrt(srxScaled);
                            double rxNorm = rxMax * sqrtSrxScaled;
                            if (rxNorm * ryNorm > 1e-10)
                                pa = Math.Abs(sxyScaled / (sqrtSrxScaled * sqrtSryScaled));
                        }
                        partialStore[pOff + j] = pa;
                        if (pa < minAssoc[j]) minAssoc[j] = pa;
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++)
                    {
                        double pa = scores[j];
                        partialStore[pOff + j] = pa;
                        if (pa < minAssoc[j]) minAssoc[j] = pa;
                    }
                }

                candCount++;
            }

            // Phase 2: Backward
            if (candCount > 1)
            {
                for (int a = 0; a < candCount; a++)
                {
                    int featA = candidates[a];
                    bool anyDep = false;
                    for (int b = 0; b < candCount; b++)
                    {
                        if (b == a) continue;
                        if (partialStore[b * p + featA] >= _minAssociationThreshold)
                        {
                            anyDep = true;
                            break;
                        }
                    }
                    removeFlag[a] = !anyDep;
                }

                int write = 0;
                for (int a = 0; a < candCount; a++)
                {
                    if (removeFlag[a])
                        isCandidate[candidates[a]] = false;
                    else
                        candidates[write++] = candidates[a];
                }
                candCount = write;
            }

            // Fill remaining by marginal score if needed
            if (candCount < maxCand)
            {
                int extra = Math.Min(maxCand - candCount, p - candCount);
                int[] openIdx = ArrayPool<int>.Shared.Rent(p);
                try
                {
                    int openCount = 0;
                    for (int j = 0; j < p; j++)
                        if (!isCandidate[j]) openIdx[openCount++] = j;
                    Array.Sort(openIdx, 0, openCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = scores[b].CompareTo(scores[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    for (int i = 0; i < extra && i < openCount; i++)
                        candidates[candCount++] = openIdx[i];
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(openIdx);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = scores[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)scores[j];
            }
            _associationScores = scoreVec;

            var selected = new int[candCount];
            Array.Copy(candidates, selected, candCount);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xc);
            ArrayPool<double>.Shared.Return(yc);
            ArrayPool<double>.Shared.Return(residY);
            ArrayPool<double>.Shared.Return(residX);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(minAssoc);
            ArrayPool<double>.Shared.Return(partialStore);
            ArrayPool<int>.Shared.Return(candidates);
            ArrayPool<bool>.Shared.Return(isCandidate);
            ArrayPool<bool>.Shared.Return(removeFlag);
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
        throw new NotSupportedException("MMPCSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MMPCSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MMPCSelector has not been fitted.");

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        if (inputFeatureNames.Length < _nInputFeatures)
            throw new ArgumentException(
                $"Expected at least {_nInputFeatures} feature names, got {inputFeatureNames.Length}.",
                nameof(inputFeatureNames));

        return _selectedIndices.Select(i => inputFeatureNames[i]).ToArray();
    }
}
