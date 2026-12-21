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

namespace AiDotNet.Preprocessing.FeatureSelection.Bayesian;

/// <summary>
/// Bayesian Feature Selection using posterior probability.
/// </summary>
/// <remarks>
/// <para>
/// Uses Bayesian inference to compute the posterior probability that each
/// feature is relevant to the target. Features with high posterior probability
/// are selected.
/// </para>
/// <para><b>For Beginners:</b> Bayesian methods treat feature relevance as a
/// probability question. Instead of saying "feature X is important" or "not important",
/// we say "there's a 90% chance feature X is important." This gives us uncertainty
/// estimates and allows us to incorporate prior knowledge about which features
/// might be relevant.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BayesianFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _priorProbability;
    private readonly double _threshold;

    private Vector<T>? _posteriorProbabilities;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double PriorProbability => _priorProbability;
    public Vector<T>? PosteriorProbabilities => _posteriorProbabilities;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BayesianFeatureSelector(
        int nFeaturesToSelect = 10,
        double priorProbability = 0.5,
        double threshold = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (priorProbability <= 0 || priorProbability >= 1)
            throw new ArgumentException("Prior probability must be between 0 and 1 exclusive.", nameof(priorProbability));
        if (threshold < 0 || threshold > 1)
            throw new ArgumentOutOfRangeException(nameof(threshold), "Threshold must be in range [0, 1].");

        _nFeaturesToSelect = nFeaturesToSelect;
        _priorProbability = priorProbability;
        _threshold = threshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BayesianFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);

        var positive = engine.TensorGreaterThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5));
        int countPos = PreprocessingTensorOps.CountNonZero(positive);
        int countNeg = n - countPos;

        if (countPos < 2 || countNeg < 2)
        {
            _posteriorProbabilities = PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(_priorProbability)).ToVector();
        }
        else
        {
            // Half and BFloat16 are evaluated in float and the posteriors cast back once: the 1e-10 guards, raised to
            // 2^-14 in Half and then divided by s^2, would swamp small-scale variances, and the class moments lose
            // the 11-bit mantissa
            _posteriorProbabilities = PreprocessingTensorOps.IsNarrowFloat<T>()
                ? Posteriors(X.Cast<float>(), positive.Cast<float>(), countPos, countNeg, _priorProbability).Cast<T>().ToVector()
                : Posteriors(X, positive, countPos, countNeg, _priorProbability).ToVector();
        }

        // Select features that exceed threshold, up to nFeaturesToSelect
        _selectedIndices = PreprocessingTensorOps.TopKAtLeastSorted(
            Tensor<T>.FromVector(_posteriorProbabilities), NumOps.FromDouble(_threshold), _nFeaturesToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// Posterior inclusion probability of every column of <paramref name="X"/> ([n, p]) from a two-sample t statistic
    /// between the rows of the 0/1 <paramref name="positive"/> mask ([n]) and the others, both classes holding at
    /// least two rows.
    /// </summary>
    private static Tensor<TC> Posteriors<TC>(Tensor<TC> X, Tensor<TC> positive, int countPos, int countNeg, double priorProbability)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int n = X.Shape[0];
        int p = X.Shape[1];

        // Class masks as [1, n] rows so the per-class sums are one matmul each.
        var positiveRow = engine.Reshape(positive, new[] { 1, n });
        var negativeRow = engine.Reshape(PreprocessingTensorOps.Not(positive), new[] { 1, n });

        // The t statistic does not change when a column is scaled, so every column is divided by its largest
        // magnitude s first and the 1e-10 guards are carried into those units (eps / s^2 on the variances,
        // eps / s on the standard error): t is then exactly master's, while x^2 cannot overflow.
        var scale = PreprocessingTensorOps.ColumnMax(engine.TensorAbs(X));
        scale = engine.TensorWhere(engine.TensorGreaterThan(scale, ops.Zero), scale,
            PreprocessingTensorOps.Filled(new[] { p }, ops.One));
        var unit = engine.TensorDivide(X, engine.TensorBroadcastTo(engine.Reshape(scale, new[] { 1, p }), new[] { n, p }));

        TC eps = PreprocessingTensorOps.Tolerance<TC>(1e-10);
        var epsOverScale = engine.TensorDivide(PreprocessingTensorOps.Filled(new[] { p }, eps), scale);
        var epsOverScaleSquared = engine.TensorDivide(epsOverScale, scale);
        var meanPos = engine.TensorDivideScalar(
            engine.Reshape(engine.TensorMatMul(positiveRow, unit), new[] { p }), ops.FromDouble(countPos));
        var meanNeg = engine.TensorDivideScalar(
            engine.Reshape(engine.TensorMatMul(negativeRow, unit), new[] { p }), ops.FromDouble(countNeg));

        // Population variances from the centred deviations: E[x^2] - E[x]^2 cancels catastrophically (in Half the
        // mean of [1, 0.99951171875] rounds to 1 and the difference goes negative)
        Tensor<TC> Variance(Tensor<TC> classRow, Tensor<TC> mean, int count)
        {
            var deviation = engine.TensorSubtract(
                unit, engine.TensorBroadcastTo(engine.Reshape(mean, new[] { 1, p }), new[] { n, p }));
            var sumSq = engine.Reshape(engine.TensorMatMul(classRow, engine.TensorSquare(deviation)), new[] { p });
            return engine.TensorAdd(engine.TensorDivideScalar(sumSq, ops.FromDouble(count)), epsOverScaleSquared);
        }

        var varPos = Variance(positiveRow, meanPos, countPos);
        var varNeg = Variance(negativeRow, meanNeg, countNeg);

        // Bayes factor using a t-test approximation
        var pooledVar = engine.TensorDivideScalar(
            engine.TensorAdd(
                engine.TensorMultiplyScalar(varPos, ops.FromDouble(countPos - 1)),
                engine.TensorMultiplyScalar(varNeg, ops.FromDouble(countNeg - 1))),
            ops.FromDouble(n - 2));
        var standardError = engine.TensorAdd(
            engine.TensorSqrt(engine.TensorMultiplyScalar(pooledVar, ops.FromDouble(1.0 / countPos + 1.0 / countNeg))),
            epsOverScale);
        // A zero mean difference is t = 0 even where eps / s underflows to 0 (0 / 0 would be NaN).
        var meanGap = engine.TensorAbs(engine.TensorSubtract(meanPos, meanNeg));
        var zeros = new Tensor<TC>(new[] { p });
        var tStatistic = engine.TensorWhere(engine.TensorEquals(meanGap, zeros), zeros, engine.TensorDivide(meanGap, standardError));

        // t-statistic to likelihood ratio approximation
        var logLikelihoodRatio = engine.TensorMin(
            engine.TensorDivideScalar(engine.TensorSquare(tStatistic), ops.FromDouble(2.0)), ops.FromDouble(50.0));
        // Posterior using Bayes' rule: odds / (1 + odds) with odds = prior odds * exp(log LR), evaluated as
        // sigmoid(log LR + log prior odds). The ratio form overflows to inf / inf = NaN once exp(log LR) passes the
        // largest finite value, while the sigmoid saturates at 1.
        TC logPriorOdds = ops.FromDouble(Math.Log(priorProbability / (1 - priorProbability)));
        return engine.TensorSigmoid(engine.TensorAddScalar(logLikelihoodRatio, logPriorOdds));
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
            throw new InvalidOperationException("BayesianFeatureSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool[] isPos = ArrayPool<bool>.Shared.Rent(n);
        double[] posteriors = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            int countPos = 0;

            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++)
                {
                    bool pos = Unsafe.Add(ref tRef, r) > 0.5;
                    isPos[r] = pos;
                    if (pos) countPos++;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++)
                {
                    bool pos = Unsafe.Add(ref tRef, r) > 0.5f;
                    isPos[r] = pos;
                    if (pos) countPos++;
                }
            }

            int countNeg = n - countPos;
            if (countPos < 2 || countNeg < 2)
            {
                for (int j = 0; j < p; j++) posteriors[j] = _priorProbability;
            }
            else
            {
                const double Eps = 1e-10;
                double invCountPos = 1.0 / countPos;
                double invCountNeg = 1.0 / countNeg;
                double seFactor = invCountPos + invCountNeg;
                double invDof = 1.0 / (n - 2);
                double logPriorOdds = Math.Log(_priorProbability / (1.0 - _priorProbability));

                if (typeof(T) == typeof(double))
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double scale = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double a = Math.Abs(Unsafe.Add(ref dRef, r * p + j));
                            if (a > scale) scale = a;
                        }
                        if (!(scale > 0.0)) scale = 1.0;
                        double epsOverS = Eps / scale;
                        double epsOverS2 = epsOverS / scale;

                        double sumPos = 0.0, sumNeg = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double u = Unsafe.Add(ref dRef, r * p + j) / scale;
                            if (isPos[r]) sumPos += u; else sumNeg += u;
                        }
                        double meanPos = sumPos * invCountPos;
                        double meanNeg = sumNeg * invCountNeg;

                        double sqPos = 0.0, sqNeg = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double u = Unsafe.Add(ref dRef, r * p + j) / scale;
                            if (isPos[r]) { double d = u - meanPos; sqPos += d * d; }
                            else { double d = u - meanNeg; sqNeg += d * d; }
                        }
                        double varPos = sqPos * invCountPos + epsOverS2;
                        double varNeg = sqNeg * invCountNeg + epsOverS2;
                        double pooledVar = (varPos * (countPos - 1) + varNeg * (countNeg - 1)) * invDof;
                        double se = Math.Sqrt(pooledVar * seFactor) + epsOverS;
                        double gap = Math.Abs(meanPos - meanNeg);
                        double tStat = gap == 0.0 ? 0.0 : gap / se;
                        double logLR = 0.5 * tStat * tStat;
                        if (logLR > 50.0) logLR = 50.0;
                        posteriors[j] = 1.0 / (1.0 + Math.Exp(-(logLR + logPriorOdds)));
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double scale = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double a = Math.Abs(Unsafe.Add(ref dRef, r * p + j));
                            if (a > scale) scale = a;
                        }
                        if (!(scale > 0.0)) scale = 1.0;
                        double epsOverS = Eps / scale;
                        double epsOverS2 = epsOverS / scale;

                        double sumPos = 0.0, sumNeg = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double u = Unsafe.Add(ref dRef, r * p + j) / scale;
                            if (isPos[r]) sumPos += u; else sumNeg += u;
                        }
                        double meanPos = sumPos * invCountPos;
                        double meanNeg = sumNeg * invCountNeg;

                        double sqPos = 0.0, sqNeg = 0.0;
                        for (int r = 0; r < n; r++)
                        {
                            double u = Unsafe.Add(ref dRef, r * p + j) / scale;
                            if (isPos[r]) { double d = u - meanPos; sqPos += d * d; }
                            else { double d = u - meanNeg; sqNeg += d * d; }
                        }
                        double varPos = sqPos * invCountPos + epsOverS2;
                        double varNeg = sqNeg * invCountNeg + epsOverS2;
                        double pooledVar = (varPos * (countPos - 1) + varNeg * (countNeg - 1)) * invDof;
                        double se = Math.Sqrt(pooledVar * seFactor) + epsOverS;
                        double gap = Math.Abs(meanPos - meanNeg);
                        double tStat = gap == 0.0 ? 0.0 : gap / se;
                        double logLR = 0.5 * tStat * tStat;
                        if (logLR > 50.0) logLR = 50.0;
                        posteriors[j] = 1.0 / (1.0 + Math.Exp(-(logLR + logPriorOdds)));
                    }
                }
            }

            var postVec = new Vector<T>(p);
            var postSpan = postVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(postSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref pRef, j) = posteriors[j];
            }
            else
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(postSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref pRef, j) = (float)posteriors[j];
            }
            _posteriorProbabilities = postVec;

            int qualifying = 0;
            int[] qualBuf = ArrayPool<int>.Shared.Rent(p);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    double thresh = _threshold;
                    for (int j = 0; j < p; j++)
                        if (posteriors[j] >= thresh) qualBuf[qualifying++] = j;

                    Array.Sort(qualBuf, 0, qualifying, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = posteriors[b].CompareTo(posteriors[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                }
                else
                {
                    float thresh = (float)_threshold;
                    for (int j = 0; j < p; j++)
                        if ((float)posteriors[j] >= thresh) qualBuf[qualifying++] = j;

                    Array.Sort(qualBuf, 0, qualifying, Comparer<int>.Create((a, b) =>
                    {
                        float pb = (float)posteriors[b];
                        float pa = (float)posteriors[a];
                        int cmp = pb.CompareTo(pa);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                }

                int take = Math.Min(_nFeaturesToSelect, qualifying);
                var selected = new int[take];
                Array.Copy(qualBuf, selected, take);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(qualBuf);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isPos);
            ArrayPool<double>.Shared.Return(posteriors);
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
        throw new NotSupportedException("BayesianFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BayesianFeatureSelector has not been fitted.");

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
