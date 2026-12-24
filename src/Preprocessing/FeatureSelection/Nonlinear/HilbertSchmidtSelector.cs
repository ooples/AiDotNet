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

namespace AiDotNet.Preprocessing.FeatureSelection.Nonlinear;

/// <summary>
/// Hilbert-Schmidt Independence Criterion (HSIC) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on HSIC, a kernel-based measure of independence
/// that can detect complex nonlinear relationships.
/// </para>
/// <para><b>For Beginners:</b> HSIC uses kernel methods to measure dependence
/// between variables in a high-dimensional space. It can detect subtle nonlinear
/// relationships that other methods might miss. Higher HSIC means stronger
/// dependence between the feature and target.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HilbertSchmidtSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _kernelWidth;

    private Vector<T>? _hsicValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double KernelWidth => _kernelWidth;
    public Vector<T>? HSICValues => _hsicValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HilbertSchmidtSelector(
        int nFeaturesToSelect = 10,
        double kernelWidth = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (kernelWidth <= 0)
            throw new ArgumentException("Kernel width must be positive.", nameof(kernelWidth));

        _nFeaturesToSelect = nFeaturesToSelect;
        _kernelWidth = kernelWidth;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "HilbertSchmidtSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Pairs i < j, for the median heuristic
        var upperPairs = new Tensor<int>(PreprocessingTensorOps.MaskPositions(FeatureSelectionTensorOps.StrictUpperMask<T>(n)),
            new[] { n * (n - 1) / 2 });

        // Kernel matrix for Y, centered: K_c = HKH with H = I - 1/n * 11^T
        var Ky = GaussianKernel(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), upperPairs);
        var KyC = engine.TensorAddScalar(
            engine.TensorSubtract(
                engine.TensorSubtract(Ky, engine.ReduceMean(Ky, new[] { 1 }, true)),
                engine.ReduceMean(Ky, new[] { 0 }, true)),
            engine.TensorMean(Ky));

        // HSIC = (1/n²) * trace(Kx_c * Ky_c) = (1/n²) * sum(Kx ∘ HKyH), since H is idempotent
        var traces = engine.Reshape(FeatureSelectionTensorOps.KernelWeightedSums(
            Tensor<T>.FromMatrix(data), column => GaussianKernel(column, upperPairs), new[] { KyC }, Array.Empty<Tensor<T>>()), new[] { p });
        var nSquared = NumOps.Multiply(FeatureSelectionTensorOps.Count<T>(n), FeatureSelectionTensorOps.Count<T>(n));
        var hsic = engine.TensorMax(engine.TensorDivideScalar(traces, nSquared), NumOps.Zero);
        _hsicValues = hsic.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(hsic, numToSelect);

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
        if (n == 1)
        {
            scoresArr.Clear();
            _hsicValues = scoresVec;
            _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
            return true;
        }

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        int nPairs = n * (n - 1) / 2;
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] distBuf = ArrayPool<double>.Shared.Rent(nPairs);
        double[] rowMeans = ArrayPool<double>.Shared.Rent(n);
        double[] kyC = ArrayPool<double>.Shared.Rent(n * n);

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref tRef, i);
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref tRef, i);
            }

            double yMedian = ComputeMedianPairwiseDistance(yVals, n, distBuf);
            double yWidth = yMedian * _kernelWidth;
            double negGammaY = -0.5 / (yWidth * yWidth);

            Array.Clear(rowMeans, 0, n);
            for (int i = 0; i < n; i++)
            {
                double yi = yVals[i];
                kyC[i * n + i] = 1.0;
                rowMeans[i] += 1.0;
                for (int k = i + 1; k < n; k++)
                {
                    double diff = yi - yVals[k];
                    double kv = Math.Exp(negGammaY * diff * diff);
                    kyC[i * n + k] = kv;
                    kyC[k * n + i] = kv;
                    rowMeans[i] += kv;
                    rowMeans[k] += kv;
                }
            }

            double invN = 1.0 / n;
            double invNSq = 1.0 / ((double)n * n);
            double grandSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                grandSum += rowMeans[i];
                rowMeans[i] *= invN;
            }

            double grandMean = grandSum * invNSq;
            double diagSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                int rowBase = i * n;
                double rmi = rowMeans[i];
                for (int k = 0; k < n; k++)
                {
                    kyC[rowBase + k] = kyC[rowBase + k] - rmi - rowMeans[k] + grandMean;
                }

                diagSum += kyC[rowBase + i];
            }

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                    double xMedian = ComputeMedianPairwiseDistance(colBuf, n, distBuf);
                    double xWidth = xMedian * _kernelWidth;
                    double negGammaX = -0.5 / (xWidth * xWidth);

                    double offDiag = 0.0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double xi = colBuf[i];
                        int rowBase = i * n;
                        for (int k = i + 1; k < n; k++)
                        {
                            double diff = xi - colBuf[k];
                            offDiag += Math.Exp(negGammaX * diff * diff) * kyC[rowBase + k];
                        }
                    }

                    double hsic = (diagSum + 2.0 * offDiag) * invNSq;
                    Unsafe.Add(ref sRef, j) = hsic > 0.0 ? hsic : 0.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                    double xMedian = ComputeMedianPairwiseDistance(colBuf, n, distBuf);
                    double xWidth = xMedian * _kernelWidth;
                    double negGammaX = -0.5 / (xWidth * xWidth);

                    double offDiag = 0.0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double xi = colBuf[i];
                        int rowBase = i * n;
                        for (int k = i + 1; k < n; k++)
                        {
                            double diff = xi - colBuf[k];
                            offDiag += Math.Exp(negGammaX * diff * diff) * kyC[rowBase + k];
                        }
                    }

                    double hsic = (diagSum + 2.0 * offDiag) * invNSq;
                    Unsafe.Add(ref sRef, j) = hsic > 0.0 ? (float)hsic : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(distBuf);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(kyC);
        }

        _hsicValues = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static double ComputeMedianPairwiseDistance(double[] vals, int n, double[] distBuf)
    {
        int idx = 0;
        for (int i = 0; i < n - 1; i++)
        {
            double vi = vals[i];
            for (int k = i + 1; k < n; k++)
            {
                distBuf[idx++] = Math.Abs(vi - vals[k]);
            }
        }

        if (idx == 0) return 1.0;
        Array.Sort(distBuf, 0, idx);
        double pos = 0.5 * (idx - 1);
        int lo = (int)pos;
        int hi = lo + 1 < idx ? lo + 1 : lo;
        double med = distBuf[lo] + (pos - lo) * (distBuf[hi] - distBuf[lo]);
        return med > 1e-10 ? med : 1e-10;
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

    /// <summary>
    /// Gaussian kernel matrix ([n, n]) of an [n, 1] column, <c>exp(-(a_i - a_j)^2 / (2 width^2))</c>, with
    /// width = kernelWidth * the median pairwise distance (at least 1e-10; 1 when there is no pair).
    /// </summary>
    private Tensor<T> GaussianKernel(Tensor<T> column, Tensor<int> upperPairs)
    {
        var engine = Engine;
        int n = column.Shape[0];
        var difference = engine.TensorSubtract(
            engine.TensorBroadcastTo(column, new[] { n, n }), engine.TensorBroadcastTo(engine.TensorTranspose(column), new[] { n, n }));

        Tensor<T> median;
        if (upperPairs.Length == 0)
        {
            median = PreprocessingTensorOps.Filled(new[] { 1 }, NumOps.One);
        }
        else
        {
            var distances = engine.TensorIndexSelect(engine.Reshape(engine.TensorAbs(difference), new[] { n * n }), upperPairs, 0);
            median = engine.TensorMax(
                FilterStatisticTensorOps.ColumnQuantile(engine.Reshape(distances, new[] { upperPairs.Length, 1 }), 0.5),
                NumOps.FromDouble(1e-10));
        }

        // gamma = 1 / (2 width^2)
        var width = engine.TensorMultiplyScalar(median, NumOps.FromDouble(_kernelWidth));
        var negativeGamma = engine.TensorDivide(
            PreprocessingTensorOps.Filled(new[] { 1 }, NumOps.FromDouble(-0.5)), engine.TensorSquare(width));
        var scale = engine.TensorBroadcastTo(engine.Reshape(negativeGamma, new[] { 1, 1 }), new[] { n, n });
        return engine.TensorExp(engine.TensorMultiply(engine.TensorSquare(difference), scale));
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
            throw new InvalidOperationException("HilbertSchmidtSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            if (rows > 0)
            {
                for (int k = 0; k < dstCols; k++)
                {
                    if ((uint)_selectedIndices[k] >= (uint)srcCols)
                        throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[k]} is out of range [0, {srcCols}).");
                }
            }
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
        throw new NotSupportedException("HilbertSchmidtSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HilbertSchmidtSelector has not been fitted.");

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
