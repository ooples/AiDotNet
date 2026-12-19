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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;

/// <summary>
/// Kendall Tau Correlation-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Kendall Tau measures the ordinal association between features and target
/// by counting concordant and discordant pairs. It's more robust than Spearman
/// for small samples and handles ties well.
/// </para>
/// <para><b>For Beginners:</b> Kendall's Tau looks at pairs of data points and asks:
/// "when one goes up, does the other also go up?" It counts how many pairs agree
/// versus disagree. It's particularly good when you have a small dataset or many
/// tied values, and gives a more intuitive probability interpretation.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KendallCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _tauScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TauScores => _tauScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KendallCorrelation(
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
            "KendallCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitFastDouble(data, target, n, p);
                IsFitted = true;
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitFastFloat(data, target, n, p);
                IsFitted = true;
                return;
            }
        }

        // Kendall's tau-b of every feature with the target
        var tauScores = FeatureScoringTensorOps.KendallTau(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target), tauB: true);
        _tauScores = tauScores.ToVector();

        // Select top features by absolute Tau
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(Engine.TensorAbs(tauScores), numToSelect);

        IsFitted = true;
    }

    private void FitFastDouble(Matrix<T> data, Vector<T> target, int n, int p)
    {
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double srcY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));

        var scoresVec = new Vector<T>(p);
        ref double dstScores = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresVec.AsWritableSpan()));
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);
        try
        {
            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref srcX, i * p + j);

                long concordant = 0;
                long discordant = 0;
                long tiedX = 0;
                long tiedY = 0;
                for (int a = 0; a < n - 1; a++)
                {
                    double xa = colBuf[a];
                    double ya = Unsafe.Add(ref srcY, a);
                    for (int b = a + 1; b < n; b++)
                    {
                        double dx = xa - colBuf[b];
                        double dy = ya - Unsafe.Add(ref srcY, b);
                        if (dx == 0.0)
                        {
                            if (dy != 0.0) tiedX++;
                        }
                        else if (dy == 0.0)
                        {
                            tiedY++;
                        }
                        else if ((dx > 0.0) == (dy > 0.0))
                        {
                            concordant++;
                        }
                        else
                        {
                            discordant++;
                        }
                    }
                }
                double n1 = concordant + discordant + tiedY;
                double n2 = concordant + discordant + tiedX;
                double denom = Math.Sqrt(n1 * n2);
                double tau = denom > 0.0 ? (concordant - discordant) / denom : 0.0;
                Unsafe.Add(ref dstScores, j) = tau;
                absScores[j] = Math.Abs(tau);
            }

            _tauScores = scoresVec;
            _selectedIndices = SelectTopKIndices(absScores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(absScores);
        }
    }

    private void FitFastFloat(Matrix<T> data, Vector<T> target, int n, int p)
    {
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float srcY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        var scoresVec = new Vector<T>(p);
        ref float dstScores = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresVec.AsWritableSpan()));
        float[] colBuf = ArrayPool<float>.Shared.Rent(n);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);
        try
        {
            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref srcX, i * p + j);

                long concordant = 0;
                long discordant = 0;
                long tiedX = 0;
                long tiedY = 0;
                for (int a = 0; a < n - 1; a++)
                {
                    float xa = colBuf[a];
                    float ya = Unsafe.Add(ref srcY, a);
                    for (int b = a + 1; b < n; b++)
                    {
                        float dx = xa - colBuf[b];
                        float dy = ya - Unsafe.Add(ref srcY, b);
                        if (dx == 0.0f)
                        {
                            if (dy != 0.0f) tiedX++;
                        }
                        else if (dy == 0.0f)
                        {
                            tiedY++;
                        }
                        else if ((dx > 0.0f) == (dy > 0.0f))
                        {
                            concordant++;
                        }
                        else
                        {
                            discordant++;
                        }
                    }
                }
                double n1 = concordant + discordant + tiedY;
                double n2 = concordant + discordant + tiedX;
                double denom = Math.Sqrt(n1 * n2);
                double tau = denom > 0.0 ? (concordant - discordant) / denom : 0.0;
                Unsafe.Add(ref dstScores, j) = (float)tau;
                absScores[j] = Math.Abs(tau);
            }

            _tauScores = scoresVec;
            _selectedIndices = SelectTopKIndices(absScores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(absScores);
        }
    }

    private static int[] SelectTopKIndices(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, 0, p, new DescScoreComparer(scores));
            var sel = new int[k];
            Array.Copy(order, 0, sel, 0, k);
            Array.Sort(sel);
            return sel;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private sealed class DescScoreComparer : IComparer<int>
    {
        private readonly double[] _scores;
        public DescScoreComparer(double[] scores) => _scores = scores;
        public int Compare(int a, int b)
        {
            int cmp = _scores[b].CompareTo(_scores[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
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
            throw new InvalidOperationException("KendallCorrelation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int numRows = data.Rows;
            int numCols = _selectedIndices.Length;
            var outMat = new Matrix<T>(numRows, numCols);
            if (numRows == 0 || numCols == 0) return outMat;
            int srcCols = data.Columns;
            var srcSpan = data.AsSpan();
            var dstSpan = outMat.AsWritableSpan();
            var sel = _selectedIndices;
            for (int i = 0; i < numRows; i++)
            {
                int sRow = i * srcCols;
                int dRow = i * numCols;
                for (int j = 0; j < numCols; j++)
                    dstSpan[dRow + j] = srcSpan[sRow + sel[j]];
            }
            return outMat;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("KendallCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KendallCorrelation has not been fitted.");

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
