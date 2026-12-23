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

namespace AiDotNet.Preprocessing.FeatureSelection.Moment;

/// <summary>
/// Bimodality Coefficient based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their bimodality coefficient, which indicates
/// whether a distribution has two distinct modes (peaks).
/// </para>
/// <para><b>For Beginners:</b> Bimodality measures if data has two separate groups.
/// A high bimodality coefficient (>0.555 for uniform threshold) suggests the feature
/// naturally separates data into two clusters, which can be useful for classification.
/// The formula is: BC = (skewness² + 1) / (kurtosis + 3 × (n-1)²/((n-2)(n-3))), with the bias-adjusted/n/// sample skewness and excess kurtosis (as in SAS and Pfister et al. 2013).
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BimodalitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _preferHighBimodality;

    private Vector<T>? _bimodalityValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool PreferHighBimodality => _preferHighBimodality;
    public Vector<T>? BimodalityValues => _bimodalityValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BimodalitySelector(
        int nFeaturesToSelect = 10,
        bool preferHighBimodality = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _preferHighBimodality = preferHighBimodality;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n < 4)
            throw new ArgumentException("At least 4 samples are required for bimodality calculation.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        var engine = Engine;
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = FeatureSelectionTensorOps.CenteredColumnStd(centered);

        // Constant columns (std < 1e-10) get 0
        var constant = engine.TensorLessThan(std, NumOps.FromDouble(1e-10));
        var safeStd = engine.TensorWhere(constant, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), std);
        var z = engine.TensorDivide(centered, engine.Reshape(safeStd, new[] { 1, p }));
        var z2 = engine.TensorSquare(z);

        // Population (biased) skewness g1 and excess kurtosis g2
        var g1 = engine.ReduceMean(engine.TensorMultiply(z2, z), new[] { 0 }, false);
        var g2 = engine.TensorSubtractScalar(engine.ReduceMean(engine.TensorSquare(z2), new[] { 0 }, false), NumOps.FromDouble(3));

        // Sarle's bimodality coefficient uses the bias-adjusted sample skewness and excess kurtosis
        // (SAS; Pfister et al. 2013; scipy.stats.skew/kurtosis with bias=False):
        //   G1 = g1 * sqrt(n(n-1)) / (n-2),  G2 = (n-1) / ((n-2)(n-3)) * ((n+1) g2 + 6)
        //   BC = (G1² + 1) / (G2 + 3(n-1)² / ((n-2)(n-3)))
        double nd = n;
        var skewness = engine.TensorMultiplyScalar(g1, NumOps.FromDouble(Math.Sqrt(nd * (nd - 1)) / (nd - 2)));
        var kurtosis = engine.TensorMultiplyScalar(
            engine.TensorAddScalar(engine.TensorMultiplyScalar(g2, NumOps.FromDouble(nd + 1)), NumOps.FromDouble(6)),
            NumOps.FromDouble((nd - 1) / ((nd - 2) * (nd - 3))));
        double sampleCorrection = 3.0 * (nd - 1) * (nd - 1) / ((nd - 2) * (nd - 3));
        var denominator = engine.TensorAddScalar(kurtosis, NumOps.FromDouble(sampleCorrection));

        // Avoid division by zero or negative
        var nonPositive = PreprocessingTensorOps.OneMinus(engine.TensorGreaterThan(denominator, NumOps.Zero));
        denominator = engine.TensorWhere(nonPositive, PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(1e-10)), denominator);
        var coefficient = engine.TensorDivide(engine.TensorAddScalar(engine.TensorSquare(skewness), NumOps.One), denominator);
        var bimodality = engine.TensorWhere(constant, new Tensor<T>(new[] { p }), coefficient);
        _bimodalityValues = bimodality.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        // High bimodality suggests two-group structure; low bimodality means more unimodal
        _selectedIndices = _preferHighBimodality
            ? PreprocessingTensorOps.TopKIndicesSorted(bimodality, numToSelect)
            : PreprocessingTensorOps.BottomKIndicesSorted(bimodality, numToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        double nd = n;
        double skewFactor = Math.Sqrt(nd * (nd - 1.0)) / (nd - 2.0);
        double kurtFactor = (nd - 1.0) / ((nd - 2.0) * (nd - 3.0));
        double sampleCorrection = 3.0 * (nd - 1.0) * (nd - 1.0) / ((nd - 2.0) * (nd - 3.0));

        var colBuf = ArrayPool<double>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            for (int j = 0; j < p; j++)
            {
                double mean = 0.0;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        colBuf[i] = v;
                        mean += v;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        colBuf[i] = v;
                        mean += v;
                    }
                }

                mean *= invN;
                double maxAbs = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = colBuf[i] - mean;
                    colBuf[i] = c;
                    double a = Math.Abs(c);
                    if (a > maxAbs) maxAbs = a;
                }
                if (maxAbs == 0.0)
                {
                    scores[j] = 0.0;
                    continue;
                }

                double sumSqScaled = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double s = colBuf[i] / maxAbs;
                    colBuf[i] = s;
                    sumSqScaled += s * s;
                }
                double scaledStd = Math.Sqrt(sumSqScaled * invN);
                double std = maxAbs * scaledStd;
                if (std < 1e-10)
                {
                    scores[j] = 0.0;
                    continue;
                }

                double invScaledStd = 1.0 / scaledStd;
                double sumZ3 = 0.0, sumZ4 = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double z = colBuf[i] * invScaledStd;
                    double z2 = z * z;
                    sumZ3 += z2 * z;
                    sumZ4 += z2 * z2;
                }

                double g1 = sumZ3 * invN;
                double g2 = sumZ4 * invN - 3.0;
                double skewness = g1 * skewFactor;
                double kurtosis = ((nd + 1.0) * g2 + 6.0) * kurtFactor;
                double denom = kurtosis + sampleCorrection;
                if (denom <= 0.0) denom = 1e-10;
                scores[j] = (skewness * skewness + 1.0) / denom;
            }

            var bimVec = new Vector<T>(p);
            var bvSpan = bimVec.AsWritableSpan();
            if (isDouble)
            {
                ref double bvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref bvD, j) = scores[j];
            }
            else
            {
                ref float bvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref bvF, j) = (float)scores[j];
            }
            _bimodalityValues = bimVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            if (_preferHighBimodality)
            {
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = scores[b].CompareTo(scores[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
            }
            else
            {
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = scores[a].CompareTo(scores[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
            }
            var selected = new int[numToSelect];
            Array.Copy(idxBuf, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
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
            throw new InvalidOperationException("BimodalitySelector has not been fitted.");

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
        throw new NotSupportedException("BimodalitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BimodalitySelector has not been fitted.");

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
