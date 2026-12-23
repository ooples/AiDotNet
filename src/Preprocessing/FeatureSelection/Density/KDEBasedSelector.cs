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
/// Uses kernel density estimation to select features that maximize the
/// separation of class-conditional density estimates.
/// </para>
/// <para><b>For Beginners:</b> KDE estimates the probability distribution of
/// your data smoothly. This selector finds features where different classes
/// have clearly different distributions, making it easier to tell classes apart.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KDEBasedSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _bandwidth;

    private Vector<T>? _kdeSeparationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Bandwidth => _bandwidth;
    public Vector<T>? KDESeparationScores => _kdeSeparationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KDEBasedSelector(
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
            "KDEBasedSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        // Feature values per class
        var classValues = new Tensor<T>[k];
        for (int c = 0; c < k; c++)
            classValues[c] = FeatureScoringTensorOps.Rows(X, FeatureScoringTensorOps.GroupMembers(classIndex, c));

        // For each feature, compute the Hellinger distance between class densities, averaged over class pairs
        var totalSeparation = new Tensor<T>(new[] { p });
        int pairCount = 0;
        for (int c1 = 0; c1 < k; c1++)
        {
            for (int c2 = c1 + 1; c2 < k; c2++)
            {
                totalSeparation = engine.TensorAdd(totalSeparation,
                    ComputeHellingerDistance(classValues[c1], classValues[c2], p));
                pairCount++;
            }
        }

        var scores = pairCount > 0
            ? engine.TensorDivideScalar(totalSeparation, NumOps.FromDouble(pairCount))
            : totalSeparation;
        _kdeSeparationScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        const double eps = 1e-10;
        var targetSpan = target.AsSpan();
        var dataSpan = data.AsSpan();

        var classIndex = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var uniqueList = new List<int>();
            var classMap = new Dictionary<int, int>();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int v = (int)Math.Round(Unsafe.Add(ref ySpan, i), MidpointRounding.ToEven);
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int v = (int)Math.Round(Unsafe.Add(ref ySpan, i), MidpointRounding.ToEven);
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }

            uniqueList.Sort();
            int k = uniqueList.Count;
            classMap.Clear();
            for (int c = 0; c < k; c++)
                classMap[uniqueList[c]] = c;

            var classCounts = ArrayPool<int>.Shared.Rent(k);
            var classStarts = ArrayPool<int>.Shared.Rent(k + 1);
            var classRows = ArrayPool<int>.Shared.Rent(n);
            var colVals = ArrayPool<double>.Shared.Rent(n);
            var classMin = ArrayPool<double>.Shared.Rent(k);
            var classMax = ArrayPool<double>.Shared.Rent(k);
            var scores = ArrayPool<double>.Shared.Rent(p);
            var idxBuf = ArrayPool<int>.Shared.Rent(p);
            try
            {
                Array.Clear(classCounts, 0, k);
                Array.Clear(scores, 0, p);

                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round(Unsafe.Add(ref ySpan, i), MidpointRounding.ToEven)];
                        classIndex[i] = c;
                        classCounts[c]++;
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round(Unsafe.Add(ref ySpan, i), MidpointRounding.ToEven)];
                        classIndex[i] = c;
                        classCounts[c]++;
                    }
                }

                classStarts[0] = 0;
                for (int c = 0; c < k; c++)
                    classStarts[c + 1] = classStarts[c] + classCounts[c];

                // Bucket row indices by class
                var writePos = ArrayPool<int>.Shared.Rent(k);
                try
                {
                    Array.Copy(classStarts, 0, writePos, 0, k);
                    for (int i = 0; i < n; i++)
                    {
                        int c = classIndex[i];
                        classRows[writePos[c]++] = i;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(writePos);
                }

                int pairCount = k * (k - 1) / 2;
                if (pairCount > 0)
                {
                    const int nPoints = 100;
                    double h = _bandwidth;
                    double margin = 3.0 * h;
                    double inv2h2 = -0.5 / (h * h);
                    double invSqrt2Pi = 1.0 / Math.Sqrt(2.0 * Math.PI);
                    double invPairs = 1.0 / pairCount;

                    for (int j = 0; j < p; j++)
                    {
                        if (isDouble)
                        {
                            ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                            for (int idx = 0; idx < n; idx++)
                                colVals[idx] = Unsafe.Add(ref dSpan, classRows[idx] * p + j);
                        }
                        else
                        {
                            ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                            for (int idx = 0; idx < n; idx++)
                                colVals[idx] = Unsafe.Add(ref dSpan, classRows[idx] * p + j);
                        }

                        for (int c = 0; c < k; c++)
                        {
                            int s = classStarts[c];
                            int e = classStarts[c + 1];
                            double mn = double.PositiveInfinity;
                            double mx = double.NegativeInfinity;
                            for (int idx = s; idx < e; idx++)
                            {
                                double v = colVals[idx];
                                if (v < mn) mn = v;
                                if (v > mx) mx = v;
                            }
                            classMin[c] = mn;
                            classMax[c] = mx;
                        }

                        double totalSep = 0.0;
                        for (int c1 = 0; c1 < k; c1++)
                        {
                            int s1 = classStarts[c1];
                            int e1 = classStarts[c1 + 1];
                            double scale1 = invSqrt2Pi / ((e1 - s1) * h + eps);

                            for (int c2 = c1 + 1; c2 < k; c2++)
                            {
                                int s2 = classStarts[c2];
                                int e2 = classStarts[c2 + 1];
                                double scale2 = invSqrt2Pi / ((e2 - s2) * h + eps);

                                double minVal = (classMin[c1] < classMin[c2] ? classMin[c1] : classMin[c2]) - margin;
                                double maxVal = (classMax[c1] > classMax[c2] ? classMax[c1] : classMax[c2]) + margin;
                                double step = (maxVal - minVal) / (nPoints - 1);

                                double hellingerSum = 0.0;
                                for (int g = 0; g < nPoints; g++)
                                {
                                    double gx = minVal + g * step;
                                    double sum1 = 0.0;
                                    for (int idx = s1; idx < e1; idx++)
                                    {
                                        double d = gx - colVals[idx];
                                        sum1 += Math.Exp(d * d * inv2h2);
                                    }
                                    double sum2 = 0.0;
                                    for (int idx = s2; idx < e2; idx++)
                                    {
                                        double d = gx - colVals[idx];
                                        sum2 += Math.Exp(d * d * inv2h2);
                                    }
                                    double gap = Math.Sqrt(sum1 * scale1) - Math.Sqrt(sum2 * scale2);
                                    hellingerSum += gap * gap;
                                }
                                totalSep += Math.Sqrt(hellingerSum * step * 0.5);
                            }
                        }

                        scores[j] = totalSep * invPairs;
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
                _kdeSeparationScores = scoreVec;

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
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<int>.Shared.Return(classStarts);
                ArrayPool<int>.Shared.Return(classRows);
                ArrayPool<double>.Shared.Return(colVals);
                ArrayPool<double>.Shared.Return(classMin);
                ArrayPool<double>.Shared.Return(classMax);
                ArrayPool<double>.Shared.Return(scores);
                ArrayPool<int>.Shared.Return(idxBuf);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
        }
    }

    private Tensor<T> ComputeHellingerDistance(Tensor<T> values1, Tensor<T> values2, int p)
    {
        // Determine evaluation points per feature: 100 points from min - 3h to max + 3h over both classes
        var engine = Engine;
        T h = NumOps.FromDouble(_bandwidth);
        T margin = NumOps.FromDouble(3 * _bandwidth);
        var minVal = engine.TensorSubtractScalar(engine.TensorMin(
            PreprocessingTensorOps.ColumnMin(values1), PreprocessingTensorOps.ColumnMin(values2)), margin);
        var maxVal = engine.TensorAddScalar(engine.TensorMax(
            PreprocessingTensorOps.ColumnMax(values1), PreprocessingTensorOps.ColumnMax(values2)), margin);

        int nPoints = 100;
        var span = engine.TensorSubtract(maxVal, minVal);
        var step = engine.TensorDivideScalar(span, NumOps.FromDouble(nPoints - 1));
        var grid = FeatureScoringTensorOps.EvenGrid(minVal, span, nPoints);

        var density1 = ComputeKDE(grid, values1, h);
        var density2 = ComputeKDE(grid, values2, h);
        var gap = engine.TensorSubtract(engine.TensorSqrt(density1), engine.TensorSqrt(density2));
        var hellingerSum = engine.ReduceSum(engine.TensorSquare(gap), new[] { 0 }, false);

        return engine.TensorSqrt(engine.TensorDivideScalar(engine.TensorMultiply(hellingerSum, step), NumOps.FromDouble(2)));
    }

    private Tensor<T> ComputeKDE(Tensor<T> grid, Tensor<T> values, T h)
    {
        var engine = Engine;
        var sums = engine.TensorDivideScalar(
            FeatureScoringTensorOps.GaussianKernelSums(grid, values, h), NumOps.FromDouble(Math.Sqrt(2 * Math.PI)));
        T denominator = NumOps.Add(NumOps.Multiply(NumOps.FromDouble(values.Shape[0]), h), PreprocessingTensorOps.Tolerance<T>(1e-10));
        return engine.TensorDivideScalar(sums, denominator);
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
            throw new InvalidOperationException("KDEBasedSelector has not been fitted.");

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
        throw new NotSupportedException("KDEBasedSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KDEBasedSelector has not been fitted.");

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
