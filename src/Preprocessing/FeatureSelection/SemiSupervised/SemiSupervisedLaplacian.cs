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

namespace AiDotNet.Preprocessing.FeatureSelection.SemiSupervised;

/// <summary>
/// Semi-Supervised Feature Selection using Laplacian regularization.
/// </summary>
/// <remarks>
/// <para>
/// Combines supervised information from labeled samples with the manifold
/// structure captured from all samples (labeled and unlabeled) using the
/// graph Laplacian.
/// </para>
/// <para><b>For Beginners:</b> When you have few labeled samples but many
/// unlabeled ones, this method uses both. It builds a neighborhood graph
/// from all data to understand the data's structure, while using labels
/// where available.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SemiSupervisedLaplacian<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly double _alpha;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SemiSupervisedLaplacian(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        double alpha = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));
        if (alpha < 0 || alpha > 1)
            throw new ArgumentException("Alpha must be between 0 and 1.", nameof(alpha));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SemiSupervisedLaplacian requires partial labels. Use Fit with labeled mask.");
    }

    public void Fit(Matrix<T> data, Vector<T> target, bool[] isLabeled)
    {
        if (data.Rows != target.Length || data.Rows != isLabeled.Length)
            throw new ArgumentException("Data rows, target length, and label mask must match.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, isLabeled, n, p);
            return;
        }

        int nLabeled = isLabeled.Count(l => l);

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);

        // Build k-NN graph and its degrees
        var w = BuildKNNGraph(x, n);
        var degrees = engine.ReduceSum(w, new[] { 1 }, false);

        // Unsupervised: Laplacian score f'Lf / f'Df of the degree-centred feature (0 when f'Df < 1e-10)
        var degreeColumn = engine.Reshape(degrees, new[] { n, 1 });
        T totalDegree = engine.TensorSum(degrees);
        var fBar = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(x, degreeColumn), new[] { 0 }, true),
            NumOps.Add(totalDegree, NumOps.FromDouble(1e-10)));
        var centered = engine.TensorSubtract(x, fBar);
        var fDf = engine.ReduceSum(engine.TensorMultiply(engine.TensorMultiply(centered, centered), degreeColumn), new[] { 0 }, false);
        var fWf = engine.ReduceSum(engine.TensorMultiply(centered, engine.TensorMatMul(w, centered)), new[] { 0 }, false);
        var fLf = engine.TensorSubtract(fDf, fWf);
        var laplacianScores = SelectorTensorOps.ZeroUnless(
            PreprocessingTensorOps.AtLeast(fDf, NumOps.FromDouble(1e-10)), engine.TensorDivide(fLf, fDf));

        // Supervised: |correlation| with the labeled targets
        var supervisedScores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (nLabeled > 0)
        {
            var labeled = Enumerable.Range(0, n).Where(i => isLabeled[i]).ToArray();
            var rows = new Tensor<int>(labeled, new[] { labeled.Length });
            var labeledTargets = engine.Reshape(
                engine.TensorIndexSelect(Tensor<T>.FromVector(target), rows, 0), new[] { labeled.Length, 1 });
            supervisedScores = engine.TensorAbs(SelectorTensorOps.PearsonWithColumn(
                engine.TensorIndexSelect(x, rows, 0), labeledTargets));
        }

        // Combine scores
        var scores = engine.TensorAdd(
            engine.TensorMultiplyScalar(supervisedScores, NumOps.FromDouble(_alpha)),
            engine.TensorMultiplyScalar(PreprocessingTensorOps.OneMinus(laplacianScores), NumOps.FromDouble(1 - _alpha)));
        _featureScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    /// <summary>
    /// Heat-kernel k-NN graph: each sample links to its k nearest others (ties by index), weighted
    /// exp(-d^2 / (2 sigma^2)) with sigma its k-th neighbour distance + 1e-10. A pair linked from both ends keeps
    /// the weight from the higher-indexed sample, as the symmetric writes in row order leave it.
    /// </summary>
    private Tensor<T> BuildKNNGraph(Tensor<T> x, int n)
    {
        var engine = Engine;
        var shape = new[] { n, n };
        int k = Math.Min(_nNeighbors, n - 1);
        if (k <= 0)
            return new Tensor<T>(shape);

        // Pairwise Euclidean distances, self excluded
        var squaredNorms = engine.ReduceSum(engine.TensorMultiply(x, x), new[] { 1 }, false);
        var squared = engine.TensorSubtract(
            engine.TensorAdd(
                engine.TensorBroadcastTo(engine.Reshape(squaredNorms, new[] { n, 1 }), shape),
                engine.TensorBroadcastTo(engine.Reshape(squaredNorms, new[] { 1, n }), shape)),
            engine.TensorMultiplyScalar(engine.TensorMatMul(x, engine.TensorTranspose(x)), NumOps.FromDouble(2)));
        var distances = engine.TensorSqrt(engine.TensorMax(squared, NumOps.Zero));
        var eye = engine.TensorEye<T>(n);
        var others = engine.TensorWhere(eye, PreprocessingTensorOps.Filled(shape, NumOps.FromDouble(double.PositiveInfinity)), distances);

        // k nearest per row: everything below the k-th distance plus the lowest-indexed ties at it
        var kth = engine.TensorSliceAxis(engine.TensorSort(others, 1, false).Values, 1, k - 1);
        var kthColumn = engine.TensorBroadcastTo(engine.Reshape(kth, new[] { n, 1 }), shape);
        var below = engine.TensorLessThan(others, kthColumn);
        var ties = engine.TensorEquals(others, kthColumn);
        var room = engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { n, 1 }, NumOps.FromDouble(k)),
            engine.ReduceSum(below, new[] { 1 }, true));
        var tieRank = engine.TensorCumSum(ties, 1);
        var keptTies = engine.TensorMultiply(ties,
            engine.TensorLessEqual(tieRank, engine.TensorBroadcastTo(room, shape)));
        var adjacency = engine.TensorAdd(below, keptTies);

        // Row-wise heat kernel with sigma_i = k-th neighbour distance + 1e-10
        var sigma = engine.TensorAddScalar(kthColumn, NumOps.FromDouble(1e-10));
        var rowWeights = engine.TensorMultiply(adjacency, engine.TensorExp(engine.TensorNegate(engine.TensorDivide(
            engine.TensorMultiply(distances, distances),
            engine.TensorMultiplyScalar(engine.TensorMultiply(sigma, sigma), NumOps.FromDouble(2))))));

        // Symmetrize: entry (i, j) takes row max(i, j)'s weight when that row links the pair, else row min(i, j)'s
        var rowWeightsT = engine.TensorTranspose(rowWeights);
        var adjacencyT = engine.TensorTranspose(adjacency);
        var upper = SelectorTensorOps.StrictUpperMask<T>(n);
        return engine.TensorWhere(upper,
            engine.TensorWhere(adjacencyT, rowWeightsT, rowWeights),
            engine.TensorWhere(adjacency, rowWeights, rowWeightsT));
    }

    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target, bool[] isLabeled)
    {
        Fit(data, target, isLabeled);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SemiSupervisedLaplacian has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, bool[] isLabeled, int n, int p)
    {
        double[] xMat = ArrayPool<double>.Shared.Rent(n * p);
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] dist = ArrayPool<double>.Shared.Rent(n * n);
        double[] wMat = ArrayPool<double>.Shared.Rent(n * n);
        double[] degrees = ArrayPool<double>.Shared.Rent(n);
        double[] colCentered = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] rowOrder = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n * p; i++) xMat[i] = Unsafe.Add(ref dRef, i);
                for (int r = 0; r < n; r++) yVals[r] = Unsafe.Add(ref tRef, r);
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n * p; i++) xMat[i] = Unsafe.Add(ref dRef, i);
                for (int r = 0; r < n; r++) yVals[r] = Unsafe.Add(ref tRef, r);
            }

            Array.Clear(wMat, 0, n * n);
            int k = Math.Min(_nNeighbors, n - 1);
            if (k > 0)
            {
                for (int i = 0; i < n; i++)
                {
                    dist[i * n + i] = double.PositiveInfinity;
                    int offI = i * p;
                    for (int j = i + 1; j < n; j++)
                    {
                        int offJ = j * p;
                        double sq = 0.0;
                        for (int c = 0; c < p; c++)
                        {
                            double d = xMat[offI + c] - xMat[offJ + c];
                            sq += d * d;
                        }
                        double eucl = Math.Sqrt(sq);
                        dist[i * n + j] = eucl;
                        dist[j * n + i] = eucl;
                    }
                }

                // Process rows in ascending order i = 0..n-1 so higher-indexed row overwrites symmetrically
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * n;
                    for (int j = 0; j < n; j++) rowOrder[j] = j;
                    Array.Sort(rowOrder, 0, n, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = dist[rowOff + a].CompareTo(dist[rowOff + b]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));

                    double sigma = dist[rowOff + rowOrder[k - 1]] + 1e-10;
                    double denom = 2.0 * sigma * sigma;
                    for (int m = 0; m < k; m++)
                    {
                        int nb = rowOrder[m];
                        double d = dist[rowOff + nb];
                        double wt = Math.Exp(-(d * d) / denom);
                        wMat[rowOff + nb] = wt;
                        wMat[nb * n + i] = wt;
                    }
                }
            }

            double totalDegree = 0.0;
            for (int i = 0; i < n; i++)
            {
                double deg = 0.0;
                int rowOff = i * n;
                for (int j = 0; j < n; j++) deg += wMat[rowOff + j];
                degrees[i] = deg;
                totalDegree += deg;
            }

            // Labeled target stats
            int nLabeled = 0;
            double yLabMean = 0.0;
            for (int r = 0; r < n; r++)
            {
                if (isLabeled[r]) { nLabeled++; yLabMean += yVals[r]; }
            }
            if (nLabeled > 0) yLabMean /= nLabeled;
            double yLabVar = 0.0;
            double yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                if (isLabeled[r])
                {
                    double dy = yVals[r] - yLabMean;
                    yLabVar += dy * dy;
                    double ady = Math.Abs(dy);
                    if (ady > yMaxAbs) yMaxAbs = ady;
                }
            }
            double yNormScaled = 0.0;
            if (yMaxAbs > 0.0)
            {
                double syyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    if (isLabeled[r])
                    {
                        double ys = (yVals[r] - yLabMean) / yMaxAbs;
                        syyScaled += ys * ys;
                    }
                }
                yNormScaled = Math.Sqrt(syyScaled);
            }

            double invTotalDeg = 1.0 / (totalDegree + 1e-10);
            for (int j = 0; j < p; j++)
            {
                // Unsupervised Laplacian score
                double fBarNum = 0.0;
                for (int r = 0; r < n; r++) fBarNum += xMat[r * p + j] * degrees[r];
                double fBar = fBarNum * invTotalDeg;

                double fDf = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double c = xMat[r * p + j] - fBar;
                    colCentered[r] = c;
                    fDf += c * c * degrees[r];
                }

                double lapScore = 0.0;
                if (fDf >= 1e-10)
                {
                    double fWf = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double cr = colCentered[r];
                        int wOff = r * n;
                        double sumW = 0.0;
                        for (int c = 0; c < n; c++)
                        {
                            double wrc = wMat[wOff + c];
                            if (wrc != 0.0) sumW += wrc * colCentered[c];
                        }
                        fWf += cr * sumW;
                    }
                    lapScore = (fDf - fWf) / fDf;
                }

                // Supervised score on labeled rows
                double supScore = 0.0;
                if (nLabeled > 0 && yLabVar > 1e-10 && yMaxAbs > 0.0 && yNormScaled > 0.0)
                {
                    double xLabMean = 0.0;
                    for (int r = 0; r < n; r++) if (isLabeled[r]) xLabMean += xMat[r * p + j];
                    xLabMean /= nLabeled;
                    double xLabVar = 0.0;
                    double xMaxAbs = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        if (isLabeled[r])
                        {
                            double dx = xMat[r * p + j] - xLabMean;
                            xLabVar += dx * dx;
                            double adx = Math.Abs(dx);
                            if (adx > xMaxAbs) xMaxAbs = adx;
                        }
                    }
                    if (xLabVar > 1e-10 && xMaxAbs > 0.0)
                    {
                        double sxxScaled = 0.0, sxyScaled = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            if (isLabeled[r])
                            {
                                double xs = (xMat[r * p + j] - xLabMean) / xMaxAbs;
                                double ys = (yVals[r] - yLabMean) / yMaxAbs;
                                sxxScaled += xs * xs;
                                sxyScaled += xs * ys;
                            }
                        }
                        double denom = Math.Sqrt(sxxScaled) * yNormScaled;
                        if (denom > 0.0) supScore = Math.Abs(sxyScaled / denom);
                    }
                }

                scores[j] = supScore * _alpha + (1.0 - lapScore) * (1.0 - _alpha);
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
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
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
            ArrayPool<double>.Shared.Return(xMat);
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(dist);
            ArrayPool<double>.Shared.Return(wMat);
            ArrayPool<double>.Shared.Return(degrees);
            ArrayPool<double>.Shared.Return(colCentered);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(rowOrder);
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
        throw new NotSupportedException("SemiSupervisedLaplacian does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SemiSupervisedLaplacian has not been fitted.");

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
