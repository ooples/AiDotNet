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
/// Local Density based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their contribution to local density patterns,
/// identifying features that create meaningful local neighborhoods.
/// </para>
/// <para><b>For Beginners:</b> Local density measures how crowded the area around
/// each data point is. Features that create clear differences in local density
/// between classes help separate the data better.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LocalDensitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;

    private Vector<T>? _densityScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public Vector<T>? DensityScores => _densityScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LocalDensitySelector(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "LocalDensitySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 1 && p > 0 && Math.Min(_nNeighbors, n - 1) > 0 &&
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
        var classValues = engine.TensorRound(Tensor<T>.FromVector(target));
        int k = Math.Min(_nNeighbors, n - 1);

        // Standardize features (population std; a feature with std not above 1e-10 is left as is)
        var mean = engine.ReduceMean(X, new[] { 0 }, true);
        var centered = engine.TensorSubtract(X, engine.TensorBroadcastTo(mean, new[] { n, p }));
        var std = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered), new[] { 0 }, true));
        var standardized = engine.TensorWhere(
            engine.TensorBroadcastTo(engine.TensorGreaterThan(std, PreprocessingTensorOps.Tolerance<T>(1e-10)), new[] { n, p }),
            engine.TensorDivide(centered, engine.TensorBroadcastTo(std, new[] { n, p })), X);

        // Compute local density for each point (1/average distance to k nearest neighbors)
        var pairShape = new[] { n, n };
        var self = engine.TensorEye<T>(n);
        var excluded = PreprocessingTensorOps.Filled(pairShape, NumOps.MaxValue);
        T neighbors = NumOps.FromDouble(k);
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var ones = PreprocessingTensorOps.Filled(new[] { n }, NumOps.One);
        var densities = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            var col = PreprocessingTensorOps.ColumnVector(standardized, j);
            var distances = engine.TensorAbs(engine.TensorSubtract(
                engine.TensorBroadcastTo(engine.Reshape(col, new[] { n, 1 }), pairShape),
                engine.TensorBroadcastTo(engine.Reshape(col, new[] { 1, n }), pairShape)));
            var sorted = engine.TensorSort(engine.TensorWhere(self, excluded, distances), 1, false).Item1;
            var nearest = engine.TensorSlice(sorted, new[] { 0, 0 }, new[] { n, k });
            var avgDist = engine.TensorDivideScalar(engine.ReduceSum(nearest, new[] { 1 }, false), neighbors);
            densities[j] = engine.TensorDivide(ones, engine.TensorAddScalar(avgDist, epsilon));
        }

        // Compute |correlation| between local density and class label
        var scores = p == 0
            ? new Tensor<T>(new[] { 0 })
            : engine.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(engine.TensorStack(densities, 1), classValues));
        _densityScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int k = Math.Min(_nNeighbors, n - 1);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] origIdx = ArrayPool<int>.Shared.Rent(n);
        double[] density = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double invK = 1.0 / k;

            double yMean = 0.0;
            for (int i = 0; i < n; i++)
            {
                double rv = Math.Round(isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i));
                yCentered[i] = rv;
                yMean += rv;
            }
            yMean *= invN;
            double yMaxAbs = 0.0;
            for (int i = 0; i < n; i++)
            {
                double yc = yCentered[i] - yMean;
                yCentered[i] = yc;
                double ay = Math.Abs(yc);
                if (ay > yMaxAbs) yMaxAbs = ay;
            }
            double yScaledNorm = 0.0;
            double yRawNorm = 0.0;
            if (yMaxAbs > 0.0)
            {
                double invYMax = 1.0 / yMaxAbs;
                double yScaledSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double ys = yCentered[i] * invYMax;
                    yCentered[i] = ys;
                    yScaledSq += ys * ys;
                }
                yScaledNorm = Math.Sqrt(yScaledSq);
                yRawNorm = yMaxAbs * yScaledNorm;
            }

            // Exact O(n log n + n * k) 1-D k-NN density via sorted two-pointer scan
            for (int j = 0; j < p; j++)
            {
                double mean = 0.0;
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        colVals[i] = v;
                        origIdx[i] = i;
                        mean += v;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref fData, i * p + j);
                        colVals[i] = v;
                        origIdx[i] = i;
                        mean += v;
                    }
                }
                mean *= invN;

                double varSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double diff = colVals[i] - mean;
                    varSum += diff * diff;
                }
                double std = Math.Sqrt(varSum * invN);
                if (std > 1e-10)
                {
                    double invStd = 1.0 / std;
                    for (int i = 0; i < n; i++)
                        colVals[i] = (colVals[i] - mean) * invStd;
                }

                Array.Sort(colVals, origIdx, 0, n);

                double dMean = 0.0;
                for (int pos = 0; pos < n; pos++)
                {
                    double x = colVals[pos];
                    int lo = pos - 1;
                    int hi = pos + 1;
                    double distSum = 0.0;
                    for (int step = 0; step < k; step++)
                    {
                        if (lo < 0)
                        {
                            distSum += colVals[hi++] - x;
                        }
                        else if (hi >= n)
                        {
                            distSum += x - colVals[lo--];
                        }
                        else
                        {
                            double dl = x - colVals[lo];
                            double dh = colVals[hi] - x;
                            if (dl <= dh)
                            {
                                distSum += dl;
                                lo--;
                            }
                            else
                            {
                                distSum += dh;
                                hi++;
                            }
                        }
                    }

                    double dens = 1.0 / (distSum * invK + 1e-10);
                    density[origIdx[pos]] = dens;
                    dMean += dens;
                }
                dMean *= invN;

                double dMaxAbs = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dc = density[i] - dMean;
                    density[i] = dc;
                    double ad = Math.Abs(dc);
                    if (ad > dMaxAbs) dMaxAbs = ad;
                }
                if (dMaxAbs > 0.0 && yMaxAbs > 0.0)
                {
                    double invDMax = 1.0 / dMaxAbs;
                    double cov = 0.0;
                    double dScaledSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double ds = density[i] * invDMax;
                        cov += ds * yCentered[i];
                        dScaledSq += ds * ds;
                    }
                    double dScaledNorm = Math.Sqrt(dScaledSq);
                    double rawDenom = (dMaxAbs * dScaledNorm) * yRawNorm;
                    scores[j] = rawDenom > 1e-10 ? Math.Abs(cov / (dScaledNorm * yScaledNorm)) : 0.0;
                }
                else
                {
                    scores[j] = 0.0;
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
            _densityScores = scoreVec;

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
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(origIdx);
            ArrayPool<double>.Shared.Return(density);
            ArrayPool<double>.Shared.Return(scores);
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
            throw new InvalidOperationException("LocalDensitySelector has not been fitted.");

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
        throw new NotSupportedException("LocalDensitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LocalDensitySelector has not been fitted.");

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
