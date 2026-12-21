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

namespace AiDotNet.Preprocessing.FeatureSelection.Supervised;

/// <summary>
/// Bhattacharyya Distance Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the Bhattacharyya distance between class
/// distributions, which measures the separability between classes.
/// </para>
/// <para><b>For Beginners:</b> The Bhattacharyya distance measures how much
/// two probability distributions overlap. Features with high Bhattacharyya
/// distance have class distributions that don't overlap much, making them
/// good for distinguishing between classes.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BhattacharyyaDistanceSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _distanceScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DistanceScores => _distanceScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BhattacharyyaDistanceSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BhattacharyyaDistanceSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int nClasses = classes.Length;
        var sizes = new int[nClasses];
        foreach (int c in classIndex)
            sizes[c]++;

        // Class means and sample variances (n_c - 1 + 1e-10 divisor, floored at 1e-10), [k, p]
        var x = Tensor<T>.FromMatrix(data);
        var index = new Tensor<int>(classIndex, new[] { n });
        var membership = Engine.TensorOneHot<T>(index, nClasses);
        var means = SelectorTensorOps.GroupMeans(membership, x, out var counts);
        var squares = Engine.TensorMatMul(Engine.TensorTranspose(membership),
            Engine.TensorSquare(Engine.TensorSubtract(x, Engine.TensorIndexSelect(means, index, 0))));
        var divisor = Engine.TensorAddScalar(Engine.TensorSubtractScalar(counts, NumOps.One), PreprocessingTensorOps.Tolerance<T>(1e-10));
        var variances = Engine.TensorMax(Engine.TensorDivide(squares,
            Engine.TensorBroadcastTo(Engine.Reshape(divisor, new[] { nClasses, 1 }), new[] { nClasses, p })), PreprocessingTensorOps.Tolerance<T>(1e-10));

        // Average pairwise Bhattacharyya distance between the class Gaussians:
        // D_B = 1/4 ln(1/4 (v1 / v2 + v2 / v1 + 2)) + 1/4 (m1 - m2)^2 / (v1 + v2)
        T quarter = NumOps.FromDouble(0.25);
        T two = NumOps.FromDouble(2);
        var totalDist = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        int pairCount = 0;
        for (int c1 = 0; c1 < nClasses; c1++)
        {
            for (int c2 = c1 + 1; c2 < nClasses; c2++)
            {
                if (sizes[c1] == 0 || sizes[c2] == 0) continue;

                var var1 = PreprocessingTensorOps.RowVector(variances, c1);
                var var2 = PreprocessingTensorOps.RowVector(variances, c2);
                var meanDifference = Engine.TensorSubtract(
                    PreprocessingTensorOps.RowVector(means, c1), PreprocessingTensorOps.RowVector(means, c2));
                var ratioSum = Engine.TensorAdd(Engine.TensorDivide(var1, var2), Engine.TensorDivide(var2, var1));
                var term1 = Engine.TensorMultiplyScalar(
                    Engine.TensorLog(Engine.TensorMultiplyScalar(Engine.TensorAddScalar(ratioSum, two), quarter)), quarter);
                var term2 = Engine.TensorMultiplyScalar(Engine.TensorDivide(
                    Engine.TensorMultiply(meanDifference, meanDifference), Engine.TensorAdd(var1, var2)), quarter);
                totalDist = Engine.TensorAdd(totalDist, Engine.TensorAdd(term1, term2));
                pairCount++;
            }
        }

        var scores = pairCount > 0
            ? Engine.TensorDivideScalar(totalDist, NumOps.FromDouble(pairCount))
            : totalDist;
        _distanceScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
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
                    int v = (int)Math.Round(Unsafe.Add(ref ySpan, i));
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
                    int v = (int)Math.Round((double)Unsafe.Add(ref ySpan, i));
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }

            uniqueList.Sort();
            int nClasses = uniqueList.Count;
            classMap.Clear();
            for (int c = 0; c < nClasses; c++)
                classMap[uniqueList[c]] = c;

            var sizes = ArrayPool<int>.Shared.Rent(nClasses);
            var means = ArrayPool<double>.Shared.Rent(nClasses * p);
            var vars = ArrayPool<double>.Shared.Rent(nClasses * p);
            var totalDist = ArrayPool<double>.Shared.Rent(p);
            var idxBuf = ArrayPool<int>.Shared.Rent(p);
            try
            {
                Array.Clear(sizes, 0, nClasses);
                Array.Clear(means, 0, nClasses * p);
                Array.Clear(vars, 0, nClasses * p);
                Array.Clear(totalDist, 0, p);

                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round(Unsafe.Add(ref ySpan, i))];
                        classIndex[i] = c;
                        sizes[c]++;
                    }
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int dOff = i * p;
                        for (int j = 0; j < p; j++)
                            means[cOff + j] += Unsafe.Add(ref dSpan, dOff + j);
                    }
                    for (int c = 0; c < nClasses; c++)
                    {
                        if (sizes[c] > 0)
                        {
                            double inv = 1.0 / sizes[c];
                            int cOff = c * p;
                            for (int j = 0; j < p; j++)
                                means[cOff + j] *= inv;
                        }
                    }
                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int dOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, dOff + j) - means[cOff + j];
                            vars[cOff + j] += diff * diff;
                        }
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round((double)Unsafe.Add(ref ySpan, i))];
                        classIndex[i] = c;
                        sizes[c]++;
                    }
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int dOff = i * p;
                        for (int j = 0; j < p; j++)
                            means[cOff + j] += Unsafe.Add(ref dSpan, dOff + j);
                    }
                    for (int c = 0; c < nClasses; c++)
                    {
                        if (sizes[c] > 0)
                        {
                            double inv = 1.0 / sizes[c];
                            int cOff = c * p;
                            for (int j = 0; j < p; j++)
                                means[cOff + j] *= inv;
                        }
                    }
                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int dOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, dOff + j) - means[cOff + j];
                            vars[cOff + j] += diff * diff;
                        }
                    }
                }

                for (int c = 0; c < nClasses; c++)
                {
                    double divisor = (sizes[c] - 1.0) + eps;
                    double invDiv = 1.0 / divisor;
                    int cOff = c * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = vars[cOff + j] * invDiv;
                        vars[cOff + j] = v > eps ? v : eps;
                    }
                }

                int pairCount = 0;
                for (int c1 = 0; c1 < nClasses; c1++)
                {
                    if (sizes[c1] == 0) continue;
                    int r1 = c1 * p;
                    for (int c2 = c1 + 1; c2 < nClasses; c2++)
                    {
                        if (sizes[c2] == 0) continue;
                        int r2 = c2 * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v1 = vars[r1 + j];
                            double v2 = vars[r2 + j];
                            double dm = means[r1 + j] - means[r2 + j];
                            double term1 = 0.25 * Math.Log(0.25 * (v1 / v2 + v2 / v1 + 2.0));
                            double term2 = 0.25 * (dm * dm) / (v1 + v2);
                            totalDist[j] += term1 + term2;
                        }
                        pairCount++;
                    }
                }

                if (pairCount > 0)
                {
                    double invPairs = 1.0 / pairCount;
                    for (int j = 0; j < p; j++)
                        totalDist[j] *= invPairs;
                }

                var scoreVec = new Vector<T>(p);
                var svSpan = scoreVec.AsWritableSpan();
                if (isDouble)
                {
                    ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = totalDist[j];
                }
                else
                {
                    ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)totalDist[j];
                }
                _distanceScores = scoreVec;

                int k = Math.Min(_nFeaturesToSelect, p);
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = totalDist[b].CompareTo(totalDist[a]);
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
                ArrayPool<int>.Shared.Return(sizes);
                ArrayPool<double>.Shared.Return(means);
                ArrayPool<double>.Shared.Return(vars);
                ArrayPool<double>.Shared.Return(totalDist);
                ArrayPool<int>.Shared.Return(idxBuf);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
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
            throw new InvalidOperationException("BhattacharyyaDistanceSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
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
        throw new NotSupportedException("BhattacharyyaDistanceSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BhattacharyyaDistanceSelector has not been fitted.");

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
