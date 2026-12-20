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

namespace AiDotNet.Preprocessing.FeatureSelection.ModelAgnostic;

/// <summary>
/// SHAP (SHapley Additive exPlanations) based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SHAP uses Shapley values from game theory to explain feature importance.
/// Each feature's importance is its average contribution to predictions across
/// all possible feature combinations.
/// </para>
/// <para>
/// The algorithm (Kernel SHAP approximation):
/// 1. Sample feature coalitions (subsets of features)
/// 2. Weight coalitions by SHAP kernel
/// 3. Predict with masked features (baseline substitution)
/// 4. Solve weighted least squares for Shapley values
/// </para>
/// <para><b>For Beginners:</b> SHAP answers: "How much did each feature contribute
/// to this prediction?"
///
/// Imagine a team of features making a prediction. SHAP figures out each
/// player's contribution fairly - not just by removing them, but by considering
/// every possible team combination they could have been in.
///
/// Features with high absolute SHAP values (positive or negative) are important.
/// SHAP provides both global importance and local explanations per sample.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SHAPSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nSamples;
    private readonly int _nCoalitions;
    private readonly int? _randomState;
    private readonly Func<Matrix<T>, Vector<T>>? _predictFunc;

    // Fitted parameters
    private Vector<T>? _shapValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the number of features to select.
    /// </summary>
    public int NFeaturesToSelect => _nFeaturesToSelect;

    /// <summary>
    /// Gets the computed SHAP values (mean absolute).
    /// </summary>
    public Vector<T>? ShapValues => _shapValues;

    /// <summary>
    /// Gets the indices of selected features.
    /// </summary>
    public int[]? SelectedIndices => _selectedIndices;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="SHAPSelector{T}"/>.
    /// </summary>
    /// <param name="predictFunc">Function that makes predictions from data.</param>
    /// <param name="nFeaturesToSelect">Number of features to select. Defaults to 10.</param>
    /// <param name="nSamples">Number of background samples for baseline. Defaults to 100.</param>
    /// <param name="nCoalitions">Number of feature coalitions to sample. Defaults to 200.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <param name="columnIndices">The column indices to evaluate, or null for all columns.</param>
    public SHAPSelector(
        Func<Matrix<T>, Vector<T>>? predictFunc = null,
        int nFeaturesToSelect = 10,
        int nSamples = 100,
        int nCoalitions = 200,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
        {
            throw new ArgumentException("Number of features to select must be at least 1.", nameof(nFeaturesToSelect));
        }

        if (nSamples < 1)
        {
            throw new ArgumentException("Number of samples must be at least 1.", nameof(nSamples));
        }

        if (nCoalitions < 1)
        {
            throw new ArgumentException("Number of coalitions must be at least 1.", nameof(nCoalitions));
        }

        _predictFunc = predictFunc;
        _nFeaturesToSelect = nFeaturesToSelect;
        _nSamples = nSamples;
        _nCoalitions = nCoalitions;
        _randomState = randomState;
    }

    /// <summary>
    /// Fits the selector (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SHAPSelector requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits SHAP selector by computing Shapley values for each feature.
    /// </summary>
    /// <param name="data">The feature matrix.</param>
    /// <param name="target">The target values.</param>
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
        {
            throw new ArgumentException("Target length must match the number of rows in data.");
        }

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (_predictFunc is null
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, n, p);
            return;
        }

        var engine = Engine;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var x = Tensor<T>.FromMatrix(data);

        // Compute baseline values (mean of background samples)
        int nBackground = Math.Min(_nSamples, n);
        var backgroundIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(nBackground).ToArray();
        var baseline = engine.ReduceMean(
            engine.TensorIndexSelect(x, new Tensor<int>(backgroundIndices, new[] { nBackground }), 0), new[] { 0 }, false);

        // Sample instances to explain
        int nExplain = Math.Min(_nSamples, n);
        var explainIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(nExplain).ToArray();

        // Accumulate |SHAP values| (in double: a Half sum of attributions near 1024 overflows after 64 instances)
        var shapAccum = new Tensor<double>(new[] { p });
        foreach (int explainIdx in explainIndices)
        {
            // Coalitions: one uniform draw per feature, a feature joins when its draw exceeds 1/2
            var draws = PopulationSearchOps.Uniform<T>(random, _nCoalitions, p);
            var instanceShap = KernelShap(PopulationSearchOps.Row(x, explainIdx), baseline, draws, Predict);
            shapAccum = engine.TensorAdd(shapAccum, engine.TensorAbs(instanceShap.Cast<double>()));
        }

        // Average SHAP values
        var shapValues = engine.TensorDivideScalar(shapAccum, (double)nExplain).Cast<T>();
        _shapValues = shapValues.ToVector();

        // Select top features by SHAP importance
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(shapValues, nToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// Kernel SHAP (Lundberg and Lee 2017) for one instance [p] against a baseline [p]. Coalition z (row of the
    /// draws [c, p] above 1/2; empty and full ones are skipped) is evaluated on the instance where z_j = 1 and the
    /// baseline elsewhere, and weighted by the Shapley kernel (p - 1) / (C(p, |z|) |z| (p - |z|)). The SHAP
    /// values minimize sum_z w(z) (f(z) - phi_0 - z . phi)^2 subject to phi_0 = f(empty) and
    /// sum phi = f(x) - f(empty), solved by eliminating the last value as in the reference implementation.
    /// </summary>
    internal static Tensor<T> KernelShap(
        Tensor<T> instance, Tensor<T> baseline, Tensor<T> draws, Func<Tensor<T>, Tensor<T>> predict)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = instance.Length;

        var ends = engine.TensorConcatenate(
            new[] { engine.Reshape(baseline, new[] { 1, p }), engine.Reshape(instance, new[] { 1, p }) }, 0);
        var endPredictions = predict(ends);
        var emptyPrediction = engine.TensorSlice(endPredictions, new[] { 0 }, new[] { 1 });
        var gap = engine.TensorSubtract(engine.TensorSlice(endPredictions, new[] { 1 }, new[] { 1 }), emptyPrediction);
        if (p == 1)
            return gap;

        // Keep the coalitions that are neither empty nor full
        var joined = engine.TensorGreaterThan(draws, ops.FromDouble(0.5));
        // coalition sizes counted in int (a 0/1 sum in T stops counting at 2048 for Half)
        var sizes = engine.ReduceSum(joined.Cast<int>(), new[] { 1 }, false).Cast<T>();
        var proper = PreprocessingTensorOps.MaskPositions(engine.TensorMultiply(
            engine.TensorGreaterThan(sizes, ops.Zero), engine.TensorLessThan(sizes, ops.FromDouble(p))));
        // Every draw was empty or full, which says nothing about the individual features: fall back to the p
        // singleton coalitions (all proper for p >= 2) instead of splitting the gap equally, which credited a
        // feature the model ignores.
        if (proper.Length == 0)
            return KernelShap(instance, baseline, engine.TensorEye<T>(p), predict);

        int m = proper.Length;
        var properIndex = new Tensor<int>(proper, new[] { m });
        var z = engine.TensorIndexSelect(joined, properIndex, 0);
        var size = engine.TensorIndexSelect(sizes, properIndex, 0);
        var shape = new[] { m, p };

        var masked = engine.TensorWhere(
            z,
            engine.TensorBroadcastTo(engine.Reshape(instance, new[] { 1, p }), shape),
            engine.TensorBroadcastTo(engine.Reshape(baseline, new[] { 1, p }), shape));
        var f = engine.TensorSubtract(predict(masked), engine.TensorBroadcastTo(emptyPrediction, new[] { m }));

        // Kernel SHAP weights (p - 1) / (C(p, s) s (p - s)), taken in logs and rescaled so the largest is 1: C(p, s)
        // overflows float once p passes ~130, which zeroed every weight; the weighted least squares solution does
        // not depend on the common scale
        var rest = engine.TensorAddScalar(engine.TensorNegate(size), ops.FromDouble(p));
        var logWeights = engine.TensorNegate(engine.TensorAdd(
            LogBinomialCoefficients(p, size), engine.TensorAdd(engine.TensorLog(size), engine.TensorLog(rest))));
        var weights = engine.TensorExp(engine.TensorSubtract(
            logWeights, engine.TensorBroadcastTo(engine.ReduceMax(logWeights, new[] { 0 }, true), new[] { m })));

        // Eliminate phi_p = gap - sum_{j < p} phi_j: regress f - z_p gap on z_j - z_p (j < p)
        var last = engine.Reshape(engine.TensorSlice(z, new[] { 0, p - 1 }, new[] { m, 1 }), new[] { m });
        var response = engine.TensorSubtract(f, engine.TensorMultiply(last, engine.TensorBroadcastTo(gap, new[] { m })));
        var design = engine.TensorSubtract(
            engine.TensorSlice(z, new[] { 0, 0 }, new[] { m, p - 1 }),
            engine.TensorBroadcastTo(engine.Reshape(last, new[] { m, 1 }), new[] { m, p - 1 }));
        // The ridged normal equations are formed and solved in double: a 1e-10 ridge vanishes on a Gram diagonal
        // of about 1 in float and Half, which left a single coalition such as [1, 1, 0] (Gram all ones) singular.
        // Solve widens only after the Gram is formed, so it cannot restore the ridge.
        var designWide = design.Cast<double>();
        var transposed = engine.TensorTranspose(PopulationSearchOps.ScaleRows(designWide, weights.Cast<double>()));
        var gram = engine.TensorAdd(
            engine.TensorMatMul(transposed, designWide), engine.TensorMultiplyScalar(engine.TensorEye<double>(p - 1), 1e-10));
        var rhs = engine.TensorMatMul(transposed, engine.Reshape(response.Cast<double>(), new[] { m, 1 }));
        var head = engine.Reshape(PreprocessingTensorOps.Solve(gram, rhs), new[] { p - 1 }).Cast<T>();
        var tail = engine.TensorSubtract(gap, engine.ReduceSum(head, new[] { 0 }, true));
        return engine.TensorConcatenate(new[] { head, tail }, 0);
    }

    /// <summary>
    /// ln C(p, s) = lgamma(p + 1) - lgamma(s + 1) - lgamma(p - s + 1) for every coalition size s [m] (no size is
    /// compared as T, which is not exact past 2048 in Half).
    /// </summary>
    private static Tensor<T> LogBinomialCoefficients(int p, Tensor<T> sizes)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One;
        var rest = engine.TensorAddScalar(engine.TensorNegate(sizes), ops.FromDouble(p + 1));
        return engine.TensorSubtract(
            FilterStatisticTensorOps.LogGamma(PreprocessingTensorOps.Filled(new[] { sizes.Length }, ops.FromDouble(p + 1))),
            engine.TensorAdd(FilterStatisticTensorOps.LogGamma(engine.TensorAddScalar(sizes, one)), FilterStatisticTensorOps.LogGamma(rest)));
    }


    /// <summary>
    /// Predictions [m] for the rows of <paramref name="rows"/> [m, p]: the user's model, or by default the mean
    /// of the features as a simple proxy.
    /// </summary>
    private Tensor<T> Predict(Tensor<T> rows)
    {
        if (_predictFunc is not null)
            return Tensor<T>.FromVector(_predictFunc(rows.ToMatrix()));

        return Engine.ReduceMean(rows, new[] { 1 }, false);
    }

    /// <summary>
    /// Fits and transforms the data.
    /// </summary>
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <summary>
    /// Transforms the data by selecting SHAP-important features.
    /// </summary>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
        {
            throw new InvalidOperationException("SHAPSelector has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        if (p == 0 || n == 0)
        {
            _shapValues = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        bool isDouble = typeof(T) == typeof(double);
        int nBg = Math.Min(_nSamples, n);
        int nExp = Math.Min(_nSamples, n);
        int nCoal = _nCoalitions;
        int pm1 = Math.Max(1, p - 1);

        int[] permKeys = ArrayPool<int>.Shared.Rent(n);
        int[] bgIdx = ArrayPool<int>.Shared.Rent(n);
        int[] expIdx = ArrayPool<int>.Shared.Rent(n);
        double[] baseline = ArrayPool<double>.Shared.Rent(p);
        double[] inst = ArrayPool<double>.Shared.Rent(p);
        double[] shapAccum = ArrayPool<double>.Shared.Rent(p);
        double[] logFact = ArrayPool<double>.Shared.Rent(p + 1);
        bool[] zAll = ArrayPool<bool>.Shared.Rent(Math.Max(nCoal, p) * p);
        int[] properSizes = ArrayPool<int>.Shared.Rent(Math.Max(nCoal, p));
        double[] logWeights = ArrayPool<double>.Shared.Rent(Math.Max(nCoal, p));
        double[] fVals = ArrayPool<double>.Shared.Rent(Math.Max(nCoal, p));
        double[] gram = ArrayPool<double>.Shared.Rent(pm1 * pm1);
        double[] rhs = ArrayPool<double>.Shared.Rent(pm1);
        double[] aug = ArrayPool<double>.Shared.Rent(pm1 * (pm1 + 1));
        double[] head = ArrayPool<double>.Shared.Rent(pm1);
        double[] dRow = ArrayPool<double>.Shared.Rent(pm1);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var keyComparer = Comparer<int>.Create((a, b) =>
            {
                int cmp = permKeys[a].CompareTo(permKeys[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });

            // 1. Background indices
            for (int i = 0; i < n; i++) { permKeys[i] = random.Next(); bgIdx[i] = i; }
            Array.Sort(bgIdx, 0, n, keyComparer);

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            Array.Clear(baseline, 0, p);
            for (int b = 0; b < nBg; b++)
            {
                int row = bgIdx[b] * p;
                for (int j = 0; j < p; j++)
                    baseline[j] += isDouble ? Unsafe.Add(ref xRefD, row + j) : Unsafe.Add(ref xRefF, row + j);
            }
            double invBg = 1.0 / nBg;
            double emptyPred = 0.0;
            for (int j = 0; j < p; j++)
            {
                baseline[j] *= invBg;
                emptyPred += baseline[j];
            }
            double invP = 1.0 / p;
            emptyPred *= invP;

            // 2. Explain indices
            for (int i = 0; i < n; i++) { permKeys[i] = random.Next(); expIdx[i] = i; }
            Array.Sort(expIdx, 0, n, keyComparer);

            logFact[0] = 0.0;
            for (int k = 1; k <= p; k++) logFact[k] = logFact[k - 1] + Math.Log(k);

            Array.Clear(shapAccum, 0, p);
            for (int ei = 0; ei < nExp; ei++)
            {
                int row = expIdx[ei] * p;
                double fullPred = 0.0;
                for (int j = 0; j < p; j++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, row + j) : Unsafe.Add(ref xRefF, row + j);
                    inst[j] = v;
                    fullPred += v;
                }
                fullPred *= invP;
                double gap = fullPred - emptyPred;

                // Draw coalitions in exact row-major order
                int m = 0;
                for (int c = 0; c < nCoal; c++)
                {
                    int zOff = m * p;
                    int sz = 0;
                    double rowSum = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        bool join = random.NextDouble() > 0.5;
                        zAll[zOff + j] = join;
                        if (join)
                        {
                            sz++;
                            rowSum += inst[j];
                        }
                        else
                        {
                            rowSum += baseline[j];
                        }
                    }
                    if (sz > 0 && sz < p)
                    {
                        properSizes[m] = sz;
                        fVals[m] = rowSum * invP - emptyPred;
                        m++;
                    }
                }

                if (p == 1)
                {
                    shapAccum[0] += Math.Abs(gap);
                    continue;
                }

                if (m == 0)
                {
                    // Fallback to p singleton coalitions
                    for (int c = 0; c < p; c++)
                    {
                        int zOff = c * p;
                        double rowSum = 0.0;
                        for (int j = 0; j < p; j++)
                        {
                            bool join = (j == c);
                            zAll[zOff + j] = join;
                            rowSum += join ? inst[j] : baseline[j];
                        }
                        properSizes[c] = 1;
                        fVals[c] = rowSum * invP - emptyPred;
                    }
                    m = p;
                }

                double maxLogW = double.NegativeInfinity;
                for (int c = 0; c < m; c++)
                {
                    int s = properSizes[c];
                    double logBinom = logFact[p] - logFact[s] - logFact[p - s];
                    double lw = -(logBinom + Math.Log(s) + Math.Log(p - s));
                    logWeights[c] = lw;
                    if (lw > maxLogW) maxLogW = lw;
                }

                int dim = p - 1;
                Array.Clear(gram, 0, dim * dim);
                Array.Clear(rhs, 0, dim);

                for (int c = 0; c < m; c++)
                {
                    double w = Math.Exp(logWeights[c] - maxLogW);
                    int zOff = c * p;
                    double zLast = zAll[zOff + dim] ? 1.0 : 0.0;
                    double resp = fVals[c] - zLast * gap;

                    for (int j = 0; j < dim; j++)
                        dRow[j] = (zAll[zOff + j] ? 1.0 : 0.0) - zLast;

                    for (int j1 = 0; j1 < dim; j1++)
                    {
                        double wd1 = w * dRow[j1];
                        if (wd1 == 0.0) continue;
                        rhs[j1] += wd1 * resp;
                        int gRow = j1 * dim;
                        for (int j2 = j1; j2 < dim; j2++)
                            gram[gRow + j2] += wd1 * dRow[j2];
                    }
                }

                for (int j1 = 0; j1 < dim; j1++)
                {
                    gram[j1 * dim + j1] += 1e-10;
                    for (int j2 = j1 + 1; j2 < dim; j2++)
                        gram[j2 * dim + j1] = gram[j1 * dim + j2];
                }

                SolveLinearSystem(gram, rhs, dim, aug, head);

                double headSum = 0.0;
                for (int j = 0; j < dim; j++)
                {
                    headSum += head[j];
                    shapAccum[j] += Math.Abs(head[j]);
                }
                shapAccum[dim] += Math.Abs(gap - headSum);
            }

            double invExp = 1.0 / nExp;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                shapAccum[j] *= invExp;
            }

            var shapVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(shapVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = shapAccum[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(shapVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)shapAccum[j];
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = shapAccum[i2].CompareTo(shapAccum[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[nToSelect];
            for (int k = 0; k < nToSelect; k++) selected[k] = order[k];
            Array.Sort(selected);

            _shapValues = shapVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(permKeys);
            ArrayPool<int>.Shared.Return(bgIdx);
            ArrayPool<int>.Shared.Return(expIdx);
            ArrayPool<double>.Shared.Return(baseline);
            ArrayPool<double>.Shared.Return(inst);
            ArrayPool<double>.Shared.Return(shapAccum);
            ArrayPool<double>.Shared.Return(logFact);
            ArrayPool<bool>.Shared.Return(zAll);
            ArrayPool<int>.Shared.Return(properSizes);
            ArrayPool<double>.Shared.Return(logWeights);
            ArrayPool<double>.Shared.Return(fVals);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(rhs);
            ArrayPool<double>.Shared.Return(aug);
            ArrayPool<double>.Shared.Return(head);
            ArrayPool<double>.Shared.Return(dRow);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static void SolveLinearSystem(double[] a, double[] b, int dim, double[] aug, double[] x)
    {
        int stride = dim + 1;
        for (int r = 0; r < dim; r++)
        {
            int aOff = r * dim;
            int augOff = r * stride;
            for (int c = 0; c < dim; c++) aug[augOff + c] = a[aOff + c];
            aug[augOff + dim] = b[r];
        }

        for (int k = 0; k < dim; k++)
        {
            int maxRow = k;
            double maxAbs = Math.Abs(aug[k * stride + k]);
            for (int r = k + 1; r < dim; r++)
            {
                double val = Math.Abs(aug[r * stride + k]);
                if (val > maxAbs) { maxAbs = val; maxRow = r; }
            }
            if (maxRow != k)
            {
                int kOff = k * stride;
                int mOff = maxRow * stride;
                for (int j = k; j < stride; j++)
                {
                    double tmp = aug[kOff + j];
                    aug[kOff + j] = aug[mOff + j];
                    aug[mOff + j] = tmp;
                }
            }
            double pivot = aug[k * stride + k];
            if (Math.Abs(pivot) < 1e-30) continue;
            int kRow = k * stride;
            for (int r = k + 1; r < dim; r++)
            {
                int rRow = r * stride;
                double fac = aug[rRow + k] / pivot;
                for (int j = k + 1; j < stride; j++)
                    aug[rRow + j] -= fac * aug[kRow + j];
            }
        }

        for (int r = dim - 1; r >= 0; r--)
        {
            int rRow = r * stride;
            double val = aug[rRow + dim];
            for (int c = r + 1; c < dim; c++)
                val -= aug[rRow + c] * x[c];
            double diag = aug[rRow + r];
            x[r] = Math.Abs(diag) > 1e-30 ? val / diag : 0.0;
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SHAPSelector does not support inverse transformation.");
    }

    /// <summary>
    /// Gets a boolean mask indicating which features are selected.
    /// </summary>
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
        {
            throw new InvalidOperationException("SHAPSelector has not been fitted.");
        }

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
        {
            mask[idx] = true;
        }

        return mask;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
        {
            return Array.Empty<string>();
        }

        if (inputFeatureNames is null)
        {
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();
        }

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
