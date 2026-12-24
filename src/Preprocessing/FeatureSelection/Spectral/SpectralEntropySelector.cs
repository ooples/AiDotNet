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

namespace AiDotNet.Preprocessing.FeatureSelection.Spectral;

/// <summary>
/// Spectral Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their spectral entropy computed from the eigenvalue
/// distribution of their covariance structure.
/// </para>
/// <para><b>For Beginners:</b> This analyzes the "frequency content" of each feature's
/// information. Features with more complex spectral patterns (higher entropy) often
/// contain more useful information for prediction.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SpectralEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _windowSize;

    private Vector<T>? _spectralEntropyScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int WindowSize => _windowSize;
    public Vector<T>? SpectralEntropyScores => _spectralEntropyScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SpectralEntropySelector(
        int nFeaturesToSelect = 10,
        int windowSize = 32,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _windowSize = windowSize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCoreCpuDirect(data, n, p);
            return;
        }

        var engine = Engine;
        int window = Math.Min(_windowSize, n);
        int numWindows = window == 0 ? 0 : n / window;
        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (numWindows > 0 && p > 0)
        {
            // Every window as a column block: [window, numWindows * p].
            var rows = engine.TensorSlice(Tensor<T>.FromMatrix(data), new[] { 0, 0 }, new[] { numWindows * window, p });
            var windows = engine.Reshape(
                engine.TensorPermute(engine.Reshape(rows, new[] { numWindows, window, p }), new[] { 1, 0, 2 }),
                new[] { window, numWindows * p });

            // Spectral entropy (bits) of each window's power spectrum, averaged over the windows.
            var entropy = SelectorTensorOps.ColumnEntropyBits(
                SelectorTensorOps.DftPower(windows), 1e-10, 1e-10);
            scores = engine.ReduceMean(engine.Reshape(entropy, new[] { numWindows, p }), new[] { 0 }, false);
        }

        _spectralEntropyScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        int window = Math.Min(_windowSize, n);
        int numWindows = window == 0 ? 0 : n / window;
        int bins = window / 2 + 1;

        var scoreVec = new Vector<T>(p);
        var scoreSpan = scoreVec.AsWritableSpan();
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        if (numWindows == 0)
        {
            try
            {
                Array.Clear(scores, 0, p);
                scoreSpan.Clear();
                _spectralEntropyScores = scoreVec;
                _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
                IsFitted = true;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(scores);
            }
            return;
        }

        double[] cosTable = ArrayPool<double>.Shared.Rent(bins * window);
        double[] sinTable = ArrayPool<double>.Shared.Rent(bins * window);
        double[] winBuf = ArrayPool<double>.Shared.Rent(window);
        double[] powerBuf = ArrayPool<double>.Shared.Rent(bins);

        try
        {
            double twoPiOverW = 2.0 * Math.PI / window;
            for (int k = 0; k < bins; k++)
            {
                int kBase = k * window;
                double kStep = twoPiOverW * k;
                for (int t = 0; t < window; t++)
                {
                    double angle = kStep * t;
                    cosTable[kBase + t] = Math.Cos(angle);
                    sinTable[kBase + t] = Math.Sin(angle);
                }
            }

            var dataSpan = data.AsSpan();
            double invNumWindows = 1.0 / numWindows;
            double invLog2 = 1.0 / Math.Log(2.0);

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double totalEntropy = 0.0;
                    for (int w = 0; w < numWindows; w++)
                    {
                        int idx = w * window * p + j;
                        for (int t = 0; t < window; t++)
                        {
                            winBuf[t] = Unsafe.Add(ref xRef, idx);
                            idx += p;
                        }
                        totalEntropy += ComputeWindowSpectralEntropy(winBuf, cosTable, sinTable, powerBuf, window, bins, invLog2);
                    }
                    double avgEnt = totalEntropy * invNumWindows;
                    scores[j] = avgEnt;
                    Unsafe.Add(ref dstRef, j) = avgEnt;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double totalEntropy = 0.0;
                    for (int w = 0; w < numWindows; w++)
                    {
                        int idx = w * window * p + j;
                        for (int t = 0; t < window; t++)
                        {
                            winBuf[t] = Unsafe.Add(ref xRef, idx);
                            idx += p;
                        }
                        totalEntropy += ComputeWindowSpectralEntropy(winBuf, cosTable, sinTable, powerBuf, window, bins, invLog2);
                    }
                    double avgEnt = totalEntropy * invNumWindows;
                    scores[j] = avgEnt;
                    Unsafe.Add(ref dstRef, j) = (float)avgEnt;
                }
            }

            _spectralEntropyScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(cosTable);
            ArrayPool<double>.Shared.Return(sinTable);
            ArrayPool<double>.Shared.Return(winBuf);
            ArrayPool<double>.Shared.Return(powerBuf);
        }
    }

    private static double ComputeWindowSpectralEntropy(
        double[] winBuf, double[] cosTable, double[] sinTable, double[] powerBuf, int window, int bins, double invLog2)
    {
        double totalPower = 0.0;
        for (int k = 0; k < bins; k++)
        {
            int kBase = k * window;
            double re = 0.0;
            double im = 0.0;
            for (int t = 0; t < window; t++)
            {
                double v = winBuf[t];
                re += v * cosTable[kBase + t];
                im += v * sinTable[kBase + t];
            }
            double pow = re * re + im * im;
            powerBuf[k] = pow;
            totalPower += pow;
        }

        if (totalPower <= 1e-10)
            return 0.0;

        double invTotal = 1.0 / totalPower;
        double entropy = 0.0;
        for (int k = 0; k < bins; k++)
        {
            double prob = powerBuf[k] * invTotal;
            if (prob > 1e-10)
                entropy -= prob * Math.Log(prob) * invLog2;
        }
        return entropy;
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

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SpectralEntropySelector has not been fitted.");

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
        throw new NotSupportedException("SpectralEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SpectralEntropySelector has not been fitted.");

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
