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

namespace AiDotNet.Preprocessing.FeatureSelection.Robustness;

/// <summary>
/// Huber Robust Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their coefficients in a Huber regression, which
/// downweights the influence of outliers using the Huber loss function.
/// </para>
/// <para><b>For Beginners:</b> The Huber loss combines squared error for small
/// residuals with absolute error for large ones. This makes the regression less
/// sensitive to outliers while still being efficient for normal data.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HuberRobustSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _delta;
    private readonly int _maxIterations;
    private readonly double _learningRate;

    private Vector<T>? _huberCoefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Delta => _delta;
    public Vector<T>? HuberCoefficients => _huberCoefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HuberRobustSelector(
        int nFeaturesToSelect = 10,
        double delta = 1.35,
        int maxIterations = 100,
        double learningRate = 0.01,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _delta = delta;
        _maxIterations = maxIterations;
        _learningRate = learningRate;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "HuberRobustSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        var engine = Engine;

        // Standardize features and target (population std; near-constant ones keep scale 1)
        var x = SelectorTensorOps.StandardizeColumns(Tensor<T>.FromMatrix(data));
        var y = SelectorTensorOps.StandardizeColumns(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }));
        var xt = engine.TensorTranspose(x);

        // Fit Huber regression via gradient descent
        var weights = PreprocessingTensorOps.Filled(new[] { p, 1 }, NumOps.Zero);
        var bias = PreprocessingTensorOps.Filled(new[] { 1, 1 }, NumOps.Zero);
        T delta = NumOps.FromDouble(_delta);
        T negativeDelta = NumOps.Negate(delta);
        T step = NumOps.FromDouble(_learningRate / n);
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            var residual = engine.TensorSubtract(engine.TensorAdd(engine.TensorMatMul(x, weights), bias), y);

            // Huber loss gradient: the residual, clipped to [-delta, delta]
            var factor = engine.TensorClamp(residual, negativeDelta, delta);
            weights = engine.TensorSubtract(weights, engine.TensorMultiplyScalar(engine.TensorMatMul(xt, factor), step));
            bias = engine.TensorSubtract(bias, engine.TensorMultiplyScalar(engine.ReduceSum(factor, new[] { 0 }, true), step));
        }

        var coefficients = engine.TensorAbs(engine.Reshape(weights, new[] { p }));
        _huberCoefficients = coefficients.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(coefficients, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] xStd = ArrayPool<double>.Shared.Rent(n * p);
        double[] yStd = ArrayPool<double>.Shared.Rent(n);
        double[] xMeans = ArrayPool<double>.Shared.Rent(p);
        double[] xInvStds = ArrayPool<double>.Shared.Rent(p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        double[] gradW = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(xMeans, 0, p);
            Array.Clear(xInvStds, 0, p);
            Array.Clear(weights, 0, p);

            double invN = 1.0 / n;
            double yMean = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                double ySumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    yStd[i] = dy;
                    ySumSq += dy * dy;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
                    }
                }

                double ySigma = Math.Sqrt(ySumSq * invN);
                double invYSigma = ySigma < 1e-10 ? 1.0 : (1.0 / ySigma);
                for (int i = 0; i < n; i++)
                    yStd[i] *= invYSigma;

                for (int j = 0; j < p; j++)
                {
                    double xSigma = Math.Sqrt(xInvStds[j] * invN);
                    xInvStds[j] = xSigma < 1e-10 ? 1.0 : (1.0 / xSigma);
                }

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xStd[rowBase + j] *= xInvStds[j];
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                double ySumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    yStd[i] = dy;
                    ySumSq += dy * dy;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
                    }
                }

                double ySigma = Math.Sqrt(ySumSq * invN);
                double invYSigma = ySigma < 1e-10 ? 1.0 : (1.0 / ySigma);
                for (int i = 0; i < n; i++)
                    yStd[i] *= invYSigma;

                for (int j = 0; j < p; j++)
                {
                    double xSigma = Math.Sqrt(xInvStds[j] * invN);
                    xInvStds[j] = xSigma < 1e-10 ? 1.0 : (1.0 / xSigma);
                }

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xStd[rowBase + j] *= xInvStds[j];
                }
            }

            double bias = 0.0;
            double delta = _delta;
            double negDelta = -delta;
            double step = _learningRate / n;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                Array.Clear(gradW, 0, p);
                double gradB = 0.0;

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    double pred = bias;
                    for (int j = 0; j < p; j++)
                        pred += xStd[rowBase + j] * weights[j];

                    double res = pred - yStd[i];
                    double factor = res > delta ? delta : (res < negDelta ? negDelta : res);
                    gradB += factor;
                    for (int j = 0; j < p; j++)
                        gradW[j] += xStd[rowBase + j] * factor;
                }

                for (int j = 0; j < p; j++)
                    weights[j] -= step * gradW[j];
                bias -= step * gradB;
            }

            var coeffVec = new Vector<T>(p);
            var coeffSpan = coeffVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coeffSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = Math.Abs(weights[j]);
                    scores[j] = c;
                    Unsafe.Add(ref dstRef, j) = c;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coeffSpan));
                for (int j = 0; j < p; j++)
                {
                    float cf = (float)Math.Abs(weights[j]);
                    scores[j] = cf;
                    Unsafe.Add(ref dstRef, j) = cf;
                }
            }

            _huberCoefficients = coeffVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(yStd);
            ArrayPool<double>.Shared.Return(xMeans);
            ArrayPool<double>.Shared.Return(xInvStds);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(gradW);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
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
            throw new InvalidOperationException("HuberRobustSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("HuberRobustSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HuberRobustSelector has not been fitted.");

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
