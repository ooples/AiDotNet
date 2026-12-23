using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Privacy;

/// <summary>
/// Differential Privacy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features with the exponential mechanism (McSherry and Talwar 2007) so that the selected set is
/// epsilon-differentially private with respect to replacing one row of the data. The utility of feature j is the
/// absolute covariance |cov(x_j, y)| of the feature and target after clipping them to
/// [-featureBound, featureBound] and [-targetBound, targetBound]. With values in those ranges, replacing one of the
/// n rows changes the mean of x_j y by at most 2 B_x B_y / n and the product of the means by at most 4 B_x B_y / n,
/// so the utility has sensitivity Delta = 6 B_x B_y / n.
/// </para>
/// <para>
/// The k features are chosen by k rounds of the exponential mechanism, each with budget epsilon / k over the
/// features not chosen yet, selecting feature j with probability proportional to
/// exp((epsilon / k) u_j / (2 Delta)); by sequential composition the whole selection is epsilon-DP. The rounds
/// are sampled in one shot with the Gumbel-max trick: adding Gumbel noise of scale 2 k Delta / epsilon to every
/// utility and taking the k largest has the same distribution (Durfee and Rogers 2019). Only the selected indices
/// are released; the noisy utilities are not.
/// </para>
/// <para>
/// The guarantee covers the choice of features only. The transformed data still holds the selected columns of the original
/// records, without any noise. Fitting again spends epsilon again, see <see cref="PrivacySpent"/>. A NaN counts as 0, so
/// that a single missing value can't decide the choice.
/// </para>
/// <para><b>For Beginners:</b> Differential privacy adds calibrated randomness to the feature choice so that
/// whether any single individual is in the dataset barely changes which features get selected. Scale the
/// features and target to known bounds (for example from their documented domains, not from the data itself)
/// and pass those bounds; values outside them are clipped so the privacy guarantee always holds.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DifferentialPrivacySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _epsilon;
    private readonly int? _randomState;
    private readonly double _featureBound;
    private readonly double _targetBound;

    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private double _noiseScale;
    private double _privacySpent;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;

    /// <summary>The privacy budget of one fit.</summary>
    public double Epsilon => _epsilon;

    /// <summary>The epsilon spent by all fits of this instance on the same records, by basic composition.</summary>
    public double PrivacySpent => _privacySpent;

    /// <summary>Features are clipped to [-FeatureBound, FeatureBound] before the utilities are computed.</summary>
    public double FeatureBound => _featureBound;

    /// <summary>The target is clipped to [-TargetBound, TargetBound] before the utilities are computed.</summary>
    public double TargetBound => _targetBound;

    /// <summary>The Gumbel noise scale 2 k Delta / epsilon used by the last fit (0 before fitting).</summary>
    public double NoiseScale => _noiseScale;

    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;

    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DifferentialPrivacySelector(
        int nFeaturesToSelect = 10,
        double epsilon = 1.0,
        int? randomState = null,
        int[]? columnIndices = null,
        double featureBound = 1.0,
        double targetBound = 1.0)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        // NaN passes a "<= 0" guard and then makes the noise scale NaN, so non-finite values are rejected as well
        if (!IsPositiveFinite(epsilon))
            throw new ArgumentException("Epsilon must be positive and finite.", nameof(epsilon));
        if (!IsPositiveFinite(featureBound))
            throw new ArgumentException("Feature bound must be positive and finite.", nameof(featureBound));
        if (!IsPositiveFinite(targetBound))
            throw new ArgumentException("Target bound must be positive and finite.", nameof(targetBound));

        _nFeaturesToSelect = nFeaturesToSelect;
        _epsilon = epsilon;
        _randomState = randomState;
        _featureBound = featureBound;
        _targetBound = targetBound;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DifferentialPrivacySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _privacySpent += _epsilon;
        _noiseScale = NoiseScaleFor(_epsilon, numToSelect, n, _featureBound, _targetBound);

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            _selectedIndices = FitCpuFast(data, target, n, p, numToSelect, _noiseScale, rand);
            IsFitted = true;
            return;
        }

        _selectedIndices = PrivateTopK(data, target, numToSelect, _noiseScale, _featureBound, _targetBound, rand);

        IsFitted = true;
    }

    private static bool IsPositiveFinite(double value) =>
        !double.IsNaN(value) && !double.IsInfinity(value) && value > 0;

    /// <summary>
    /// The exponential-mechanism selection of <paramref name="k"/> features, with the utilities and the Gumbel
    /// perturbation formed and ranked in double whatever T is: a calibrated scale such as 5.6e-9 rounds to 0 in
    /// Half, which removed the noise and turned the private mechanism into a plain data-dependent top-k.
    /// </summary>
    internal static int[] PrivateTopK(
        Matrix<T> data, Vector<T> target, int k, double scale, double featureBound, double targetBound, Random rand)
    {
        var utility = DifferentialPrivacySelector<double>.Utilities(
            WithoutNaN(Tensor<T>.FromMatrix(data).Cast<double>()).ToMatrix(),
            WithoutNaN(Tensor<T>.FromVector(target).Cast<double>()).ToVector(),
            featureBound, targetBound);
        return DifferentialPrivacySelector<double>.ExponentialMechanismTopK(utility, k, scale, rand);
    }

    /// <summary><paramref name="values"/> with 0 for NaN. Each record is changed on its own, which keeps the guarantee.</summary>
    private static Tensor<double> WithoutNaN(Tensor<double> values) =>
        new Tensor<double>(Array.ConvertAll(values.ToArray(), v => double.IsNaN(v) ? 0.0 : v), values.Shape.ToArray());

    /// <summary>
    /// The utilities |cov(clip(x_j), clip(y))| of every feature, with features clipped to
    /// [-<paramref name="featureBound"/>, <paramref name="featureBound"/>] and the target to
    /// [-<paramref name="targetBound"/>, <paramref name="targetBound"/>]. Returns [p].
    /// </summary>
    internal static Tensor<T> Utilities(Matrix<T> data, Vector<T> target, double featureBound, double targetBound)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = data.Rows;
        int p = data.Columns;
        var x = engine.TensorClamp(Tensor<T>.FromMatrix(data), ops.FromDouble(-featureBound), ops.FromDouble(featureBound));
        var y = engine.TensorClamp(Tensor<T>.FromVector(target), ops.FromDouble(-targetBound), ops.FromDouble(targetBound));
        var yColumn = engine.TensorBroadcastTo(engine.Reshape(y, new[] { n, 1 }), new[] { n, p });
        var meanProduct = engine.ReduceMean(engine.TensorMultiply(x, yColumn), new[] { 0 }, false);
        var meanX = engine.ReduceMean(x, new[] { 0 }, false);
        var meanY = engine.TensorBroadcastTo(engine.ReduceMean(y, new[] { 0 }, true), new[] { p });
        return engine.TensorAbs(engine.TensorSubtract(meanProduct, engine.TensorMultiply(meanX, meanY)));
    }

    /// <summary>
    /// The Gumbel noise scale 2 k Delta / epsilon of k exponential-mechanism rounds with budget epsilon / k each,
    /// for the utility sensitivity Delta = 6 B_x B_y / n.
    /// </summary>
    internal static double NoiseScaleFor(double epsilon, int k, int n, double featureBound, double targetBound)
    {
        double sensitivity = 6.0 * featureBound * targetBound / n;
        return 2.0 * k * sensitivity / epsilon;
    }

    /// <summary>
    /// The k features of the peeling exponential mechanism, sampled in one shot: the indices (ascending) of the
    /// k largest u_j + scale * G_j with G_j = -log(-log U_j) standard Gumbel, U_j uniform.
    /// </summary>
    internal static int[] ExponentialMechanismTopK(Tensor<T> utility, int k, double scale, Random rand)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var gumbel = GumbelNoise(rand, utility.Length);
        var noisy = engine.TensorAdd(utility, engine.TensorMultiplyScalar(gumbel, ops.FromDouble(scale)));
        return PreprocessingTensorOps.TopKIndicesSorted(noisy, k);
    }

    /// <summary>
    /// <paramref name="length"/> standard Gumbel draws -log(-log U), U uniform in [0, 1), one draw per element.
    /// U is drawn and transformed in double: in T a draw can round up to 1 (any U &gt;= 1 - 2^-12 for Half),
    /// giving -log(-log 1) = +inf noise that would force its feature into the selection.
    /// </summary>
    internal static Tensor<T> GumbelNoise(Random rand, int length)
    {
        var engine = AiDotNetEngine.Current;
        var uniform = PopulationSearchOps.Uniform<double>(rand, length);
        return engine.TensorNegate(engine.TensorLog(engine.TensorNegate(engine.TensorLog(uniform)))).Cast<T>();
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
            throw new InvalidOperationException("DifferentialPrivacySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private int[] FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p, int k, double scale, Random rand)
    {
        if (p == 0 || k == 0)
            return Array.Empty<int>();

        bool isDouble = typeof(T) == typeof(double);
        double[] yClip = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        double[] sumX = ArrayPool<double>.Shared.Rent(p);
        double[] sumXY = ArrayPool<double>.Shared.Rent(p);
        double[] noisy = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            double yBound = _targetBound;
            double negYBound = -yBound;
            double xBound = _featureBound;
            double negXBound = -xBound;

            double sumY = 0.0;
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++)
                {
                    double yv = ySpan[i];
                    if (yv < negYBound) yv = negYBound;
                    else if (yv > yBound) yv = yBound;
                    else if (double.IsNaN(yv)) yv = 0.0;
                    yClip[i] = yv;
                    sumY += yv;
                }
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++)
                {
                    double yv = ySpan[i];
                    if (yv < negYBound) yv = negYBound;
                    else if (yv > yBound) yv = yBound;
                    else if (double.IsNaN(yv)) yv = 0.0;
                    yClip[i] = yv;
                    sumY += yv;
                }
            }

            Array.Clear(sumX, 0, p);
            Array.Clear(sumXY, 0, p);

            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                ref double srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    double yi = yClip[i];
                    for (int j = 0; j < p; j++)
                    {
                        double xv = Unsafe.Add(ref srcRef, row + j);
                        if (xv < negXBound) xv = negXBound;
                        else if (xv > xBound) xv = xBound;
                        else if (double.IsNaN(xv)) xv = 0.0;
                        sumX[j] += xv;
                        sumXY[j] += xv * yi;
                    }
                }
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                ref float srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    double yi = yClip[i];
                    for (int j = 0; j < p; j++)
                    {
                        double xv = Unsafe.Add(ref srcRef, row + j);
                        if (xv < negXBound) xv = negXBound;
                        else if (xv > xBound) xv = xBound;
                        else if (double.IsNaN(xv)) xv = 0.0;
                        sumX[j] += xv;
                        sumXY[j] += xv * yi;
                    }
                }
            }

            double invN = n > 0 ? 1.0 / n : 0.0;
            double meanY = sumY * invN;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                double utility = Math.Abs(sumXY[j] * invN - (sumX[j] * invN) * meanY);
                double gumbel = -Math.Log(-Math.Log(rand.NextDouble()));
                noisy[j] = utility + scale * gumbel;
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = noisy[i2].CompareTo(noisy[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            var selected = new int[k];
            for (int idx = 0; idx < k; idx++) selected[idx] = order[idx];
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yClip);
            ArrayPool<double>.Shared.Return(sumX);
            ArrayPool<double>.Shared.Return(sumXY);
            ArrayPool<double>.Shared.Return(noisy);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DifferentialPrivacySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DifferentialPrivacySelector has not been fitted.");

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
