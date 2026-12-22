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

namespace AiDotNet.Preprocessing.FeatureSelection.HighDimensional;

/// <summary>
/// Knockoff Filter for high-dimensional feature selection with FDR control.
/// </summary>
/// <remarks>
/// <para>
/// The Knockoff Filter creates "knockoff" versions of each feature that mimic the
/// correlation structure but are conditionally independent of the target. By comparing
/// real features against their knockoffs, it controls the False Discovery Rate (FDR).
/// </para>
/// <para><b>For Beginners:</b> When testing many features, some will look important
/// just by chance. The Knockoff Filter creates fake versions of each feature and
/// asks: "Is the real feature more predictive than its fake twin?" This helps avoid
/// selecting features that only appear important by luck.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KnockoffFilter<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _fdrThreshold;
    private readonly int? _randomState;

    private Vector<T>? _featureStatistics;
    private Vector<T>? _knockoffStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double FDRThreshold => _fdrThreshold;
    public Vector<T>? FeatureStatistics => _featureStatistics;
    public Vector<T>? KnockoffStatistics => _knockoffStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KnockoffFilter(
        int nFeaturesToSelect = 10,
        double fdrThreshold = 0.1,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (fdrThreshold <= 0 || fdrThreshold > 1)
            throw new ArgumentException("FDR threshold must be between 0 and 1.", nameof(fdrThreshold));

        _nFeaturesToSelect = nFeaturesToSelect;
        _fdrThreshold = fdrThreshold;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "KnockoffFilter requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Step 1: second-order Gaussian knockoffs with the equicorrelated construction (Barber and Candes 2015;
        // Candes, Fan, Janson and Lv 2018)
        var x = FilterStatisticTensorOps.AsTensor(data);
        var knockoffs = GaussianKnockoffs(x, random.Next());

        // Step 2: absolute correlation with the target for original and knockoff features
        var y = FilterStatisticTensorOps.AsTensor(target);
        var featureStatistics = FeatureScoringTensorOps.AbsoluteCorrelation(x, y);
        var knockoffStatistics = FeatureScoringTensorOps.AbsoluteCorrelation(knockoffs, y);
        _featureStatistics = featureStatistics.ToVector();
        _knockoffStatistics = knockoffStatistics.ToVector();

        // Step 3: W = |Z_j| - |Z_knockoff_j|
        var w = Engine.TensorSubtract(featureStatistics, knockoffStatistics);

        // Step 4: the knockoff+ selection {j : W_j >= T}, at most the requested number
        var selected = KnockoffPlusSelection(w, _fdrThreshold);

        // If FDR control selects nothing, fall back to the top W scores
        if (selected.Length == 0)
        {
            var order = PreprocessingTensorOps.StableOrder(w, descending: true);
            var positive = Engine.TensorGreaterThan(w, NumOps.Zero).Cast<int>().ToArray();
            _selectedIndices = order.Where(j => positive[j] == 1).Take(_nFeaturesToSelect).OrderBy(j => j).ToArray();
            if (_selectedIndices.Length == 0)
                _selectedIndices = order.Take(_nFeaturesToSelect).OrderBy(j => j).ToArray();
        }
        else
        {
            _selectedIndices = selected.Take(_nFeaturesToSelect).OrderBy(j => j).ToArray();
        }
        IsFitted = true;
    }

    /// <summary>
    /// The knockoff+ selection of Barber and Candes (2015): the threshold
    /// <c>T = min { t &gt; 0 : (1 + #{j : W_j &lt;= -t}) / max(1, #{j : W_j &gt;= t}) &lt;= q }</c> over the candidate
    /// values <c>t</c> in <c>{|W_j|} \ {0}</c>, and the features with <c>W_j &gt;= T</c> in descending W order (ties to
    /// the lower index); none when no candidate passes. The estimated FDP is not monotone in t, so the smallest passing
    /// t is searched among all of them.
    /// </summary>
    internal static int[] KnockoffPlusSelection(Tensor<T> w, double q)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = w.Length;
        if (p == 0)
            return Array.Empty<int>();

        // for every candidate t_k = |W_k| (rows) and every feature j (columns): W_j >= t_k and W_j <= -t_k, counted in int
        var magnitude = engine.TensorAbs(w);
        var tau = FilterStatisticTensorOps.ColumnBroadcast(magnitude, p);
        var wj = FilterStatisticTensorOps.RowBroadcast(w, p);
        var positives = engine.ReduceSum(
            PreprocessingTensorOps.OneMinus(engine.TensorLessThan(wj, tau)).Cast<int>(), new[] { 1 }, false).Cast<double>();
        var negatives = engine.ReduceSum(PreprocessingTensorOps.OneMinus(
            engine.TensorGreaterThan(wj, engine.TensorNegate(tau))).Cast<int>(), new[] { 1 }, false).Cast<double>();

        // estimated FDP = (1 + negatives) / max(1, positives); t = 0 is no candidate
        var fdp = engine.TensorDivide(engine.TensorAddScalar(negatives, 1.0), engine.TensorMax(positives, 1.0));
        var passing = engine.TensorMultiply(
            PreprocessingTensorOps.OneMinus(engine.TensorGreaterThan(fdp, q)),
            engine.TensorGreaterThan(magnitude, ops.Zero).Cast<double>());
        var candidates = FilterStatisticTensorOps.MaskPositions(passing);
        if (candidates.Length == 0)
            return Array.Empty<int>();

        // T = the smallest passing |W_k|; select W_j >= T
        var passingMagnitudes = FeatureScoringTensorOps.Entries(magnitude, candidates);
        var threshold = FeatureScoringTensorOps.Entries(
            passingMagnitudes, new[] { PreprocessingTensorOps.StableOrder(passingMagnitudes, descending: false)[0] });
        var atLeast = PreprocessingTensorOps.OneMinus(
            engine.TensorLessThan(w, engine.TensorBroadcastTo(threshold, new[] { p }))).Cast<int>().ToArray();
        return PreprocessingTensorOps.StableOrder(w, descending: true).Where(j => atLeast[j] == 1).ToArray();
    }

    /// <summary>
    /// Second-order Gaussian model-X knockoffs with the equicorrelated construction (Candes, Fan, Janson and Lv 2018,
    /// section 3.4; Barber and Candes 2015). On the standardised features Z with correlation matrix
    /// <c>S = V diag(lambda) V'</c> and <c>s = min(2 lambda_min, 1)</c>, the knockoffs are
    /// <c>Z (I - s S^-1) + G C</c> with G standard normal and <c>C'C = 2 s I - s^2 S^-1</c>, i.e.
    /// <c>Z V diag(1 - s / lambda) V' + G diag(sqrt(2 s - s^2 / lambda)) V'</c>, mapped back to the feature scale.
    /// They have the correlation matrix S, and correlation <c>S_jk</c> with every original feature k other than their
    /// own (<c>1 - s</c> with that), which is what makes W symmetric under the null and the knockoff+ threshold control
    /// the FDR. A constant feature is its own knockoff. The normal draws use the engine's seeded generator.
    /// </summary>
    internal static Tensor<T> GaussianKnockoffs(Tensor<T> x, int seed)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        if (n == 0 || p == 0)
            return x;

        // standardised features; a constant one stays 0 and takes a unit diagonal so S stays a correlation matrix
        var mean = FilterStatisticTensorOps.ColumnMeans(x);
        var std = engine.TensorSqrt(FilterStatisticTensorOps.ColumnPopulationVariance(x));
        var varying = engine.TensorGreaterThan(std, ops.Zero);
        var safeStd = engine.TensorWhere(varying, std, FilterStatisticTensorOps.FilledLike(std, ops.One));
        var z = engine.TensorMultiply(
            engine.TensorDivide(engine.TensorSubtract(x, FilterStatisticTensorOps.RowBroadcast(mean, n)),
                FilterStatisticTensorOps.RowBroadcast(safeStd, n)),
            FilterStatisticTensorOps.RowBroadcast(varying, n));
        var correlation = engine.TensorAdd(
            engine.TensorDivideScalar(engine.TensorMatMul(engine.TensorTranspose(z), z), ops.FromDouble(n)),
            engine.TensorDiag(PreprocessingTensorOps.OneMinus(varying)));

        // S = V diag(lambda) V'; s = min(2 lambda_min, 1), at least 0
        var (lambda, vectors) = PreprocessingTensorOps.SymmetricEigh(correlation);
        T twiceSmallest = ops.Multiply(ops.FromDouble(2), engine.TensorMinValue(lambda));
        T s = ops.LessThan(twiceSmallest, ops.One) ? twiceSmallest : ops.One;
        if (ops.LessThan(s, ops.Zero))
            s = ops.Zero;

        // s / lambda (0 where lambda is not positive; s is 0 there too)
        var ratio = FilterStatisticTensorOps.GuardedDivide(
            FilterStatisticTensorOps.FilledLike(lambda, s), lambda, 0.0, ops.Zero);
        var keep = PreprocessingTensorOps.OneMinus(ratio);
        var spread = engine.TensorSqrt(engine.TensorMax(
            engine.TensorSubtract(FilterStatisticTensorOps.FilledLike(lambda, ops.Multiply(ops.FromDouble(2), s)),
                engine.TensorMultiplyScalar(ratio, s)), ops.Zero));
        var vectorsT = engine.TensorTranspose(vectors);
        var shrink = engine.TensorMatMul(engine.TensorMultiply(vectors, FilterStatisticTensorOps.RowBroadcast(keep, p)), vectorsT);
        var noiseMap = engine.TensorMultiply(vectorsT, FilterStatisticTensorOps.ColumnBroadcast(spread, p));
        var noise = engine.TensorRandnLike(z, seed);
        var knockoffZ = engine.TensorAdd(engine.TensorMatMul(z, shrink), engine.TensorMatMul(noise, noiseMap));

        // back to the feature scale (a constant feature has std 0 and returns to its constant)
        return engine.TensorAdd(
            engine.TensorMultiply(knockoffZ, FilterStatisticTensorOps.RowBroadcast(std, n)),
            FilterStatisticTensorOps.RowBroadcast(mean, n));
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
            throw new InvalidOperationException("KnockoffFilter has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (p == 0)
        {
            _featureStatistics = new Vector<T>(0);
            _knockoffStatistics = new Vector<T>(0);
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();
        int seed = random.Next();

        bool isDouble = typeof(T) == typeof(double);
        double[] mean = ArrayPool<double>.Shared.Rent(p);
        double[] std = ArrayPool<double>.Shared.Rent(p);
        bool[] varying = ArrayPool<bool>.Shared.Rent(p);
        double[] zBuf = ArrayPool<double>.Shared.Rent(Math.Max(1, n * p));
        double[] yCentered = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        double[] featStats = ArrayPool<double>.Shared.Rent(p);
        double[] knockStats = ArrayPool<double>.Shared.Rent(p);
        double[] wArr = ArrayPool<double>.Shared.Rent(p);
        double[] shrink = ArrayPool<double>.Shared.Rent(p * p);
        double[] noiseMap = ArrayPool<double>.Shared.Rent(p * p);
        double[] kCol = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            if (n == 0)
            {
                _featureStatistics = new Vector<T>(p);
                _knockoffStatistics = new Vector<T>(p);
                int take = Math.Min(_nFeaturesToSelect, p);
                var sel = new int[take];
                for (int k = 0; k < take; k++) sel[k] = k;
                _selectedIndices = sel;
                IsFitted = true;
                return;
            }

            double ySum = 0.0;
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++) { yCentered[i] = ySpan[i]; ySum += ySpan[i]; }
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++) { yCentered[i] = ySpan[i]; ySum += ySpan[i]; }
            }
            double invN = 1.0 / n;
            double yMean = ySum * invN;
            double yMaxAbs = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = yCentered[i] - yMean;
                yCentered[i] = d;
                double ad = Math.Abs(d);
                if (ad > yMaxAbs) yMaxAbs = ad;
            }
            double ySq = 0.0;
            if (yMaxAbs > 0.0)
            {
                for (int i = 0; i < n; i++)
                {
                    double ds = yCentered[i] / yMaxAbs;
                    yCentered[i] = ds;
                    ySq += ds * ds;
                }
            }
            double yNorm = Math.Sqrt(ySq);
            bool yValid = yNorm > 0.0;

            Array.Clear(mean, 0, p);
            Array.Clear(std, 0, p);

            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                ref double srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        mean[j] += Unsafe.Add(ref srcRef, row + j);
                }
                for (int j = 0; j < p; j++) mean[j] *= invN;
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - mean[j];
                        std[j] += d * d;
                    }
                }
                for (int j = 0; j < p; j++)
                {
                    double s = Math.Sqrt(std[j] * invN);
                    std[j] = s;
                    varying[j] = s > 0.0;
                }
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        zBuf[row + j] = varying[j] ? (Unsafe.Add(ref srcRef, row + j) - mean[j]) / std[j] : 0.0;
                }
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                ref float srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        mean[j] += Unsafe.Add(ref srcRef, row + j);
                }
                for (int j = 0; j < p; j++) mean[j] *= invN;
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - mean[j];
                        std[j] += d * d;
                    }
                }
                for (int j = 0; j < p; j++)
                {
                    double s = Math.Sqrt(std[j] * invN);
                    std[j] = s;
                    varying[j] = s > 0.0;
                }
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        zBuf[row + j] = varying[j] ? (Unsafe.Add(ref srcRef, row + j) - mean[j]) / std[j] : 0.0;
                }
            }

            // Build correlation matrix S = (Z^T Z) / n + diag(!varying)
            var corrTensor = new Tensor<double>(new[] { p, p });
            Span<double> corrSpan = corrTensor.AsWritableSpan();
            for (int j1 = 0; j1 < p; j1++)
            {
                for (int j2 = j1; j2 < p; j2++)
                {
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += zBuf[i * p + j1] * zBuf[i * p + j2];
                    double val = dot * invN;
                    if (j1 == j2 && !varying[j1]) val += 1.0;
                    corrSpan[j1 * p + j2] = val;
                    corrSpan[j2 * p + j1] = val;
                }
            }

            var (lambdaTensor, vectorsTensor) = PreprocessingTensorOps.SymmetricEigh(corrTensor);
            ReadOnlySpan<double> lambdaSpan = lambdaTensor.AsSpan();
            ReadOnlySpan<double> vecSpan = vectorsTensor.AsSpan();

            double minLambda = lambdaSpan[0];
            for (int k = 1; k < p; k++)
                if (lambdaSpan[k] < minLambda) minLambda = lambdaSpan[k];
            double sParam = 2.0 * minLambda;
            if (sParam > 1.0) sParam = 1.0;
            if (sParam < 0.0) sParam = 0.0;

            double[] keep = ArrayPool<double>.Shared.Rent(p);
            double[] spread = ArrayPool<double>.Shared.Rent(p);
            try
            {
                for (int k = 0; k < p; k++)
                {
                    double lk = lambdaSpan[k];
                    double ratio = lk > 0.0 ? sParam / lk : 0.0;
                    keep[k] = 1.0 - ratio;
                    double sp = 2.0 * sParam - ratio * sParam;
                    spread[k] = sp > 0.0 ? Math.Sqrt(sp) : 0.0;
                }

                // shrink = V * diag(keep) * V^T; noiseMap = diag(spread) * V^T
                for (int a = 0; a < p; a++)
                {
                    int aRow = a * p;
                    for (int b = 0; b < p; b++)
                    {
                        int bRow = b * p;
                        double sum = 0.0;
                        for (int k = 0; k < p; k++)
                            sum += vecSpan[aRow + k] * keep[k] * vecSpan[bRow + k];
                        shrink[aRow + b] = sum;
                    }
                }
                for (int k = 0; k < p; k++)
                {
                    int kRow = k * p;
                    double sk = spread[k];
                    for (int b = 0; b < p; b++)
                        noiseMap[kRow + b] = sk * vecSpan[b * p + k];
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(keep);
                ArrayPool<double>.Shared.Return(spread);
            }

            // Draw noise with the engine's exact seeded generator
            var noiseTemplate = new Tensor<T>(new[] { n, p });
            var noiseTensor = Engine.TensorRandnLike(noiseTemplate, seed);
            ReadOnlySpan<double> noiseSpanD = isDouble ? Unsafe.As<Tensor<double>>(noiseTensor).AsSpan() : default;
            ReadOnlySpan<float> noiseSpanF = !isDouble ? Unsafe.As<Tensor<float>>(noiseTensor).AsSpan() : default;

            // Compute original and knockoff absolute correlations with y
            double invSqrtN = 1.0 / Math.Sqrt(n);
            for (int j = 0; j < p; j++)
            {
                if (yValid && varying[j])
                {
                    double dotOrig = 0.0;
                    for (int i = 0; i < n; i++)
                        dotOrig += zBuf[i * p + j] * yCentered[i];
                    // Since zBuf[:, j] has L2 norm sqrt(n), corr = dotOrig / (sqrt(n) * yNorm)
                    featStats[j] = Math.Abs(dotOrig * invSqrtN / yNorm);
                }
                else
                {
                    featStats[j] = 0.0;
                }

                if (!varying[j] || !yValid)
                {
                    knockStats[j] = 0.0;
                    wArr[j] = featStats[j];
                    continue;
                }

                double sj = std[j];
                double mj = mean[j];
                double kSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    double zVal = 0.0;
                    double nVal = 0.0;
                    for (int a = 0; a < p; a++)
                    {
                        zVal += zBuf[row + a] * shrink[a * p + j];
                        double nia = isDouble ? noiseSpanD[row + a] : noiseSpanF[row + a];
                        nVal += nia * noiseMap[a * p + j];
                    }
                    double kv = (zVal + nVal) * sj + mj;
                    kCol[i] = kv;
                    kSum += kv;
                }

                double kMean = kSum * invN;
                double kSq = 0.0;
                double kDot = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dk = kCol[i] - kMean;
                    kSq += dk * dk;
                    kDot += dk * yCentered[i];
                }
                double kNorm = Math.Sqrt(kSq);
                knockStats[j] = kNorm > 0.0 ? Math.Abs(kDot / (kNorm * yNorm)) : 0.0;
                wArr[j] = featStats[j] - knockStats[j];
            }

            // Knockoff+ selection
            double bestT = double.MaxValue;
            bool hasPass = false;
            for (int k = 0; k < p; k++)
            {
                double t = Math.Abs(wArr[k]);
                if (!(t > 0.0)) continue;
                int pos = 0;
                int neg = 0;
                for (int j = 0; j < p; j++)
                {
                    double wj = wArr[j];
                    if (!(wj < t)) pos++;
                    if (!(wj > -t)) neg++;
                }
                double fdp = (1.0 + neg) / Math.Max(1.0, pos);
                if (!(fdp > _fdrThreshold))
                {
                    if (!hasPass || t < bestT)
                    {
                        bestT = t;
                        hasPass = true;
                    }
                }
            }

            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = wArr[i2].CompareTo(wArr[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int limit = Math.Min(_nFeaturesToSelect, p);
            int[] selected;
            if (hasPass)
            {
                int count = 0;
                for (int idx = 0; idx < p && count < limit; idx++)
                {
                    if (!(wArr[order[idx]] < bestT)) count++;
                }
                selected = new int[count];
                int pos = 0;
                for (int idx = 0; idx < p && pos < count; idx++)
                {
                    if (!(wArr[order[idx]] < bestT)) selected[pos++] = order[idx];
                }
                Array.Sort(selected);
            }
            else
            {
                int posCount = 0;
                for (int idx = 0; idx < p && posCount < limit; idx++)
                {
                    if (wArr[order[idx]] > 0.0) posCount++;
                }
                if (posCount > 0)
                {
                    selected = new int[posCount];
                    int pos = 0;
                    for (int idx = 0; idx < p && pos < posCount; idx++)
                    {
                        if (wArr[order[idx]] > 0.0) selected[pos++] = order[idx];
                    }
                    Array.Sort(selected);
                }
                else
                {
                    selected = new int[limit];
                    for (int idx = 0; idx < limit; idx++) selected[idx] = order[idx];
                    Array.Sort(selected);
                }
            }

            var fVec = new Vector<T>(p);
            var kVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> fDst = Unsafe.As<Vector<double>>(fVec).AsWritableSpan();
                Span<double> kDst = Unsafe.As<Vector<double>>(kVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    fDst[j] = featStats[j];
                    kDst[j] = knockStats[j];
                }
            }
            else
            {
                Span<float> fDst = Unsafe.As<Vector<float>>(fVec).AsWritableSpan();
                Span<float> kDst = Unsafe.As<Vector<float>>(kVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    fDst[j] = (float)featStats[j];
                    kDst[j] = (float)knockStats[j];
                }
            }

            _featureStatistics = fVec;
            _knockoffStatistics = kVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(mean);
            ArrayPool<double>.Shared.Return(std);
            ArrayPool<bool>.Shared.Return(varying);
            ArrayPool<double>.Shared.Return(zBuf);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(featStats);
            ArrayPool<double>.Shared.Return(knockStats);
            ArrayPool<double>.Shared.Return(wArr);
            ArrayPool<double>.Shared.Return(shrink);
            ArrayPool<double>.Shared.Return(noiseMap);
            ArrayPool<double>.Shared.Return(kCol);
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
        throw new NotSupportedException("KnockoffFilter does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KnockoffFilter has not been fitted.");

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
