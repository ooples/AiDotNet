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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Kernel;

/// <summary>
/// Kernel Fisher Discriminant-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Applies the Fisher criterion in kernel space to find features that maximize
/// class separation using non-linear transformations.
/// </para>
/// <para><b>For Beginners:</b> Fisher's criterion tries to maximize the distance
/// between class means while minimizing the spread within each class. Doing this
/// in kernel space allows us to find non-linear boundaries between classes,
/// selecting features that help separate classes in complex ways.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KernelFisherSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _gamma;

    private Vector<T>? _fisherScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Gamma => _gamma;
    public Vector<T>? FisherScores => _fisherScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KernelFisherSelector(
        int nFeaturesToSelect = 10,
        double gamma = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _gamma = gamma;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "KernelFisherSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);

        // Class labels (rounded to the nearest integer)
        var labels = engine.TensorRound(Tensor<T>.FromVector(target)).Cast<int>().AsSpan().ToArray();
        var classes = labels.Distinct().OrderBy(c => c).ToArray();
        var classIndex = new int[n];
        for (int i = 0; i < n; i++)
            classIndex[i] = Array.BinarySearch(classes, labels[i]);
        var membership = engine.TensorOneHot<T>(new Tensor<int>(classIndex, new[] { n }), classes.Length); // [n, c]
        var classCounts = engine.ReduceSum(membership, new[] { 0 }, false); // [c]

        // Each sample's kernel row sum sum_j k(x_i, x_j) under the single-feature RBF kernel
        T negativeGamma = NumOps.FromDouble(-_gamma);
        var rowSums = FeatureSelectionTensorOps.KernelRowSums(
            x, column => FeatureSelectionTensorOps.RbfColumnKernel(column, negativeGamma)); // [n, p]

        // Fisher score of the row sums: between-class over within-class scatter
        var overallMean = engine.ReduceMean(rowSums, new[] { 0 }, true); // [1, p]
        var classMeans = engine.TensorDivide(
            engine.TensorMatMul(engine.TensorTranspose(membership), rowSums),
            engine.Reshape(classCounts, new[] { classes.Length, 1 })); // [c, p]
        var between = engine.Reshape(engine.TensorMatMul(
            engine.Reshape(classCounts, new[] { 1, classes.Length }),
            engine.TensorSquare(engine.TensorSubtract(classMeans, overallMean))), new[] { p });
        var within = engine.ReduceSum(
            engine.TensorSquare(engine.TensorSubtract(rowSums, engine.TensorMatMul(membership, classMeans))), new[] { 0 }, false);
        var defined = engine.TensorGreaterThan(within, NumOps.FromDouble(1e-10));
        var safeWithin = engine.TensorWhere(defined, within, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        var scores = engine.TensorWhere(defined, engine.TensorDivide(between, safeWithin), new Tensor<T>(new[] { p }));
        _fisherScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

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

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        var classMap = new Dictionary<int, int>();
        int classCount = 0;

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref tRef, i));
                    if (!classMap.TryGetValue(lbl, out int c))
                    {
                        c = classCount++;
                        classMap.Add(lbl, c);
                    }

                    classIdx[i] = c;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round((double)Unsafe.Add(ref tRef, i));
                    if (!classMap.TryGetValue(lbl, out int c))
                    {
                        c = classCount++;
                        classMap.Add(lbl, c);
                    }

                    classIdx[i] = c;
                }
            }

            int[] classCounts = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
            double[] classSums = ArrayPool<double>.Shared.Rent(Math.Max(1, classCount));
            double[] colBuf = ArrayPool<double>.Shared.Rent(n);
            double[] rowSums = ArrayPool<double>.Shared.Rent(n);

            try
            {
                Array.Clear(classCounts, 0, classCount);
                for (int i = 0; i < n; i++)
                {
                    classCounts[classIdx[i]]++;
                }

                double negGamma = -_gamma;
                double invN = 1.0 / n;

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                            rowSums[i] = 1.0;
                        }

                        for (int i = 0; i < n - 1; i++)
                        {
                            double xi = colBuf[i];
                            double sumI = rowSums[i];
                            for (int k = i + 1; k < n; k++)
                            {
                                double diff = xi - colBuf[k];
                                double kv = Math.Exp(negGamma * diff * diff);
                                sumI += kv;
                                rowSums[k] += kv;
                            }

                            rowSums[i] = sumI;
                        }

                        Array.Clear(classSums, 0, classCount);
                        double totalSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double rs = rowSums[i];
                            totalSum += rs;
                            classSums[classIdx[i]] += rs;
                        }

                        double overallMean = totalSum * invN;
                        double between = 0.0;
                        for (int c = 0; c < classCount; c++)
                        {
                            int cnt = classCounts[c];
                            if (cnt > 0)
                            {
                                double mc = classSums[c] / cnt;
                                double diff = mc - overallMean;
                                between += cnt * diff * diff;
                                classSums[c] = mc;
                            }
                        }

                        double within = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double diff = rowSums[i] - classSums[classIdx[i]];
                            within += diff * diff;
                        }

                        Unsafe.Add(ref sRef, j) = within > 1e-10 ? between / within : 0.0;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                            rowSums[i] = 1.0;
                        }

                        for (int i = 0; i < n - 1; i++)
                        {
                            double xi = colBuf[i];
                            double sumI = rowSums[i];
                            for (int k = i + 1; k < n; k++)
                            {
                                double diff = xi - colBuf[k];
                                double kv = Math.Exp(negGamma * diff * diff);
                                sumI += kv;
                                rowSums[k] += kv;
                            }

                            rowSums[i] = sumI;
                        }

                        Array.Clear(classSums, 0, classCount);
                        double totalSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double rs = rowSums[i];
                            totalSum += rs;
                            classSums[classIdx[i]] += rs;
                        }

                        double overallMean = totalSum * invN;
                        double between = 0.0;
                        for (int c = 0; c < classCount; c++)
                        {
                            int cnt = classCounts[c];
                            if (cnt > 0)
                            {
                                double mc = classSums[c] / cnt;
                                double diff = mc - overallMean;
                                between += cnt * diff * diff;
                                classSums[c] = mc;
                            }
                        }

                        double within = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double diff = rowSums[i] - classSums[classIdx[i]];
                            within += diff * diff;
                        }

                        Unsafe.Add(ref sRef, j) = within > 1e-10 ? (float)(between / within) : 0f;
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(classSums);
                ArrayPool<double>.Shared.Return(colBuf);
                ArrayPool<double>.Shared.Return(rowSums);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIdx);
        }

        _fisherScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("KernelFisherSelector has not been fitted.");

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
        throw new NotSupportedException("KernelFisherSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KernelFisherSelector has not been fitted.");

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
