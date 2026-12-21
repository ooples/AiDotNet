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

namespace AiDotNet.Preprocessing.FeatureSelection.Text;

/// <summary>
/// TF-IDF based feature selection for text/document data.
/// </summary>
/// <remarks>
/// <para>
/// Uses Term Frequency-Inverse Document Frequency to select terms that are
/// important in some documents but not ubiquitous across all documents.
/// </para>
/// <para><b>For Beginners:</b> TF-IDF finds words that are frequent in specific
/// documents but rare overall. These terms help distinguish documents and
/// are better features than common words appearing everywhere.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TFIDFSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minDF;
    private readonly double _maxDF;

    private Vector<T>? _idfScores;
    private Vector<T>? _maxTFIDF;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? IDFScores => _idfScores;
    public Vector<T>? MaxTFIDF => _maxTFIDF;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TFIDFSelector(
        int nFeaturesToSelect = 100,
        double minDF = 0.01,
        double maxDF = 0.95,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minDF < 0 || minDF > 1)
            throw new ArgumentException("minDF must be between 0 and 1.", nameof(minDF));
        if (maxDF < minDF || maxDF > 1)
            throw new ArgumentException("maxDF must be between minDF and 1.", nameof(maxDF));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minDF = minDF;
        _maxDF = maxDF;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;  // Documents
        int p = data.Columns;  // Terms

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        // Compute document frequency for each term
        var x = Tensor<T>.FromMatrix(data);
        // (counted as int: a 0/1 sum in T stops counting at 2048 for Half)
        var documentFrequency = Engine.ReduceSum(
            Engine.TensorGreaterThan(x, NumOps.Zero).Cast<int>(), new[] { 0 }, false).Cast<T>();

        // Filter by document frequency
        var df = Engine.TensorDivideScalar(documentFrequency, NumOps.FromDouble(n));
        var kept = Engine.TensorMultiply(
            PreprocessingTensorOps.AtLeast(df, NumOps.FromDouble(_minDF)),
            PreprocessingTensorOps.Not(Engine.TensorGreaterThan(df, NumOps.FromDouble(_maxDF))));

        // IDF with smoothing: ln((n + 1) / (df + 1)) + 1
        T one = NumOps.One;
        var idf = Engine.TensorAddScalar(Engine.TensorLog(Engine.TensorDivide(
            PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(n + 1.0)),
            Engine.TensorAddScalar(documentFrequency, one))), one);
        idf = SelectorTensorOps.ZeroUnless(kept, idf);

        // Max TF-IDF across all documents (at least 0)
        var maxTfidf = n == 0
            ? PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero)
            : Engine.TensorMax(PreprocessingTensorOps.ColumnMax(
                Engine.TensorMultiply(x, Engine.TensorBroadcastTo(Engine.Reshape(idf, new[] { 1, p }), new[] { n, p }))), NumOps.Zero);
        maxTfidf = SelectorTensorOps.ZeroUnless(kept, maxTfidf);
        _idfScores = idf.ToVector();
        _maxTFIDF = maxTfidf.ToVector();

        // Select features by max TF-IDF score (positive scores only)
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        int positive = PreprocessingTensorOps.CountNonZero(Engine.TensorGreaterThan(maxTfidf, NumOps.Zero));
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(maxTfidf, Math.Min(nToSelect, positive));

        if (_selectedIndices.Length == 0)
        {
            // Fallback: select highest IDF terms
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(idf, nToSelect);
        }
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();

        var docFreq = ArrayPool<int>.Shared.Rent(p);
        var colMax = ArrayPool<double>.Shared.Rent(p);
        var idf = ArrayPool<double>.Shared.Rent(p);
        var maxTfidf = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(docFreq, 0, p);
            for (int j = 0; j < p; j++)
                colMax[j] = double.NegativeInfinity;

            if (isDouble)
            {
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref dSpan, rowOff + j);
                        if (v > 0.0) docFreq[j]++;
                        if (v > colMax[j]) colMax[j] = v;
                    }
                }
            }
            else
            {
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref dSpan, rowOff + j);
                        if (v > 0.0) docFreq[j]++;
                        if (v > colMax[j]) colMax[j] = v;
                    }
                }
            }

            double invN = 1.0 / n;
            double np1 = n + 1.0;
            int positiveCount = 0;
            for (int j = 0; j < p; j++)
            {
                double df = docFreq[j] * invN;
                if (df >= _minDF && df <= _maxDF)
                {
                    double idfVal = Math.Log(np1 / (docFreq[j] + 1.0)) + 1.0;
                    idf[j] = idfVal;
                    double mt = colMax[j] * idfVal;
                    if (mt < 0.0) mt = 0.0;
                    maxTfidf[j] = mt;
                    if (mt > 0.0) positiveCount++;
                }
                else
                {
                    idf[j] = 0.0;
                    maxTfidf[j] = 0.0;
                }
            }

            var idfVec = new Vector<T>(p);
            var mtVec = new Vector<T>(p);
            var ivSpan = idfVec.AsWritableSpan();
            var mvSpan = mtVec.AsWritableSpan();
            if (isDouble)
            {
                ref double ivD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ivSpan));
                ref double mvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref ivD, j) = idf[j];
                    Unsafe.Add(ref mvD, j) = maxTfidf[j];
                }
            }
            else
            {
                ref float ivF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ivSpan));
                ref float mvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref ivF, j) = (float)idf[j];
                    Unsafe.Add(ref mvF, j) = (float)maxTfidf[j];
                }
            }
            _idfScores = idfVec;
            _maxTFIDF = mtVec;

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            int k = positiveCount > 0 ? Math.Min(nToSelect, positiveCount) : nToSelect;
            double[] rankBy = positiveCount > 0 ? maxTfidf : idf;
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = rankBy[b].CompareTo(rankBy[a]);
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
            ArrayPool<int>.Shared.Return(docFreq);
            ArrayPool<double>.Shared.Return(colMax);
            ArrayPool<double>.Shared.Return(idf);
            ArrayPool<double>.Shared.Return(maxTfidf);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        FitCore(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TFIDFSelector has not been fitted.");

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
        throw new NotSupportedException("TFIDFSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TFIDFSelector has not been fitted.");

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
