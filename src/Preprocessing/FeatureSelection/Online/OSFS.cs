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

namespace AiDotNet.Preprocessing.FeatureSelection.Online;

/// <summary>
/// Online Streaming Feature Selection (OSFS) of Wu et al. 2013 ("Online Feature Selection with Streaming Features",
/// IEEE TPAMI 35(5)).
/// </summary>
/// <remarks>
/// <para>
/// The features arrive one at a time, in column order. Each new feature X goes through the paper's two steps:
/// <list type="number">
/// <item><b>Online relevance analysis:</b> X is discarded when it is independent of the target C,
/// <c>Ind(C, X | {})</c>.</item>
/// <item><b>Online redundancy analysis:</b> otherwise X joins the best candidate features BCF, and every Y in BCF
/// is removed when some subset S of the other BCF features (|S| up to <see cref="MaxConditioningSetSize"/>) makes
/// it conditionally independent of the target, <c>Ind(C, Y | S)</c>.</item>
/// </list>
/// The independence tests are Fisher's z test on the partial correlation at level <see cref="Alpha"/>, as in the
/// authors' LOFS toolbox (<c>osfs_z</c>): <c>W = sqrt(n - |S| - 3) atanh(r)</c>, independent when the two-sided
/// p-value <c>2 Phi(-|W|)</c> exceeds alpha.
/// </para>
/// <para>
/// OSFS decides the subset size itself. <see cref="NFeaturesToSelect"/> caps it: when BCF ends larger, the features
/// with the strongest correlation with the target are kept.
/// </para>
/// <para><b>For Beginners:</b> Imagine features arriving one by one like a stream.
/// For each new feature, OSFS asks: "Is this related to the target at all?" If yes, it keeps the feature and then
/// re-checks every kept feature: one that tells nothing more about the target once some of the others are known is
/// dropped.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class OSFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly int _maxConditioningSetSize;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;

    /// <summary>The significance level of the conditional-independence tests.</summary>
    public double Alpha => _alpha;

    /// <summary>The largest conditioning set the redundancy analysis tries.</summary>
    public int MaxConditioningSetSize => _maxConditioningSetSize;

    /// <summary>The absolute Pearson correlation of every feature with the target.</summary>
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates an OSFS selector.
    /// </summary>
    /// <param name="nFeaturesToSelect">The most features to keep.</param>
    /// <param name="alpha">The significance level of the Fisher z tests (LOFS default 0.05).</param>
    /// <param name="maxConditioningSetSize">The largest conditioning set of the redundancy analysis (LOFS default 3).</param>
    /// <param name="columnIndices">The columns to operate on, or null for all columns.</param>
    public OSFS(
        int nFeaturesToSelect = 10,
        double alpha = 0.05,
        int maxConditioningSetSize = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (!(alpha > 0 && alpha < 1))
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be in (0, 1).");
        if (maxConditioningSetSize < 1)
            throw new ArgumentOutOfRangeException(nameof(maxConditioningSetSize), "The conditioning set size must be at least 1.");

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _maxConditioningSetSize = maxConditioningSetSize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "OSFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    /// <remarks>
    /// The correlations and the independence tests are computed in double from the data as stored in T: in a
    /// narrow T the residual variances of the redundancy analysis round away the very signal the test decides on
    /// (a residual near 1e-4 is below float's sqrt(roundoff) cutoff), and sqrt(n) overflows Half past 65504 rows.
    /// Only the feature-target correlations of every feature are formed up front; the feature-pair correlations
    /// are those of the current best candidates, so the memory follows the candidates, not the feature count.
    /// </remarks>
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

        // Unit-length centred columns of the features and the target (the target is variable p)
        var variables = engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(data), engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }) }, 1);
        var unit = UnitColumns(variables.Cast<double>());
        var targetColumn = engine.TensorSlice(unit, new[] { 0, p }, new[] { n, 1 });
        var withTarget = engine.Reshape(
            engine.TensorMatMul(engine.TensorTranspose(engine.TensorSlice(unit, new[] { 0, 0 }, new[] { n, p })), targetColumn),
            new[] { p });
        var scores = engine.TensorAbs(withTarget);
        _featureScores = scores.Cast<T>().ToVector();

        // Fisher z factors sqrt(n - k - 3) for conditioning sets of size k = 0 .. max
        int maxSize = _maxConditioningSetSize;
        var factors = Enumerable.Range(0, maxSize + 1).Select(k => Math.Sqrt(Math.Max(n - 3.0 - k, 0.0))).ToArray();

        // Online relevance analysis needs no conditioning set, so it is one test per feature
        var marginal = FisherPValues(withTarget, factors[0]);
        var relevant = FeatureSelectionTensorOps.MaskPositions(
            FeatureSelectionTensorOps.OneMinus(engine.TensorGreaterThan(marginal, _alpha)));

        var bestCandidates = new List<int>();
        foreach (int feature in relevant)
        {
            bestCandidates.Add(feature);

            // Online redundancy analysis over the current BCF, in the order the features arrived. The correlations
            // among the target (local index 0) and the BCF (local index 1 + position) are formed once per arrival.
            var members = bestCandidates.ToArray();
            var correlations = Correlations(unit, new[] { p }.Concat(members).ToArray());
            for (int position = 0; position < members.Length; position++)
            {
                int candidate = members[position];
                var others = Enumerable.Range(0, members.Length)
                    .Where(m => m != position && bestCandidates.Contains(members[m])).Select(m => 1 + m).ToArray();
                if (others.Length > 0 && IsRedundant(correlations, 1 + position, 0, others, factors))
                    bestCandidates.Remove(candidate);
            }
        }

        var kept = bestCandidates.ToArray();
        if (kept.Length > _nFeaturesToSelect)
        {
            var keptScores = engine.TensorIndexSelect(scores, new Tensor<int>((int[])kept.Clone(), new[] { kept.Length }), 0);
            var strongest = FeatureSelectionTensorOps.TopKIndicesSorted(keptScores, _nFeaturesToSelect);
            kept = strongest.Select(i => kept[i]).ToArray();
        }

        Array.Sort(kept);
        _selectedIndices = kept;
        IsFitted = true;
    }

    /// <summary>
    /// The most gathered correlation entries one batch of conditioning subsets may hold (8 MB of doubles): with
    /// hundreds of candidates the size-three subsets alone number in the tens of millions.
    /// </summary>
    private const int SubsetBlockEntries = 1 << 20;

    /// <summary>
    /// Whether some conditioning set S of the <paramref name="others"/> (1 &lt;= |S| &lt;= the maximum size) makes
    /// <paramref name="candidate"/> independent of the target, <c>Ind(C, Y | S)</c> (LOFS <c>compter_dep_2</c>).
    /// The subsets of one size are tested in bounded batches, in lexicographic order, and the search stops at the
    /// first batch that finds one.
    /// </summary>
    private bool IsRedundant(Tensor<double> correlations, int candidate, int targetIndex, int[] others, double[] factors)
    {
        var engine = Engine;
        int width = correlations.Shape[0];
        var flat = engine.Reshape(correlations, new[] { width * width });
        int largest = Math.Min(_maxConditioningSetSize, others.Length);
        for (int size = 1; size <= largest; size++)
        {
            int order = size + 2;
            int batchSize = Math.Max(1, SubsetBlockEntries / (order * order));
            foreach (var subsets in CombinationBatches(others.Length, size, batchSize))
            {
                int count = subsets.Count;

                // Correlation submatrices of (Y, C, S) for every subset S, gathered as [count, order, order]
                var linear = new int[count * order * order];
                var members = new int[order];
                members[0] = candidate;
                members[1] = targetIndex;
                for (int s = 0; s < count; s++)
                {
                    for (int k = 0; k < size; k++)
                        members[k + 2] = others[subsets[s][k]];
                    for (int a = 0; a < order; a++)
                        for (int b = 0; b < order; b++)
                            linear[(s * order + a) * order + b] = members[a] * width + members[b];
                }

                var blocks = engine.Reshape(
                    engine.TensorIndexSelect(flat, new Tensor<int>(linear, new[] { linear.Length }), 0), new[] { count, order, order });
                var partial = PartialCorrelations(blocks, out var invertible, out var determined);

                // Ind(C, Y | S): the Fisher z test accepts independence, or S determines Y or C (LOFS osfs_z: isnan(dep))
                var accepted = engine.TensorMultiply(
                    engine.TensorGreaterThan(FisherPValues(partial, factors[size]), _alpha), FeatureSelectionTensorOps.OneMinus(determined));
                var independent = engine.TensorMultiply(engine.TensorAdd(accepted, determined), invertible);
                if (FeatureSelectionTensorOps.CountNonZero(independent) > 0)
                    return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The partial correlation of the first two variables (Y, C) given the rest (S), for every [order, order]
    /// correlation block, from the Schur complement <c>R2 = R_XX - R_XS R_SS^-1 R_SX</c> of the conditioning block
    /// as in LOFS <c>partial_corr_coef</c>: <c>r = R2[0, 1] / sqrt(R2[0, 0] R2[1, 1])</c>.
    /// </summary>
    /// <remarks>
    /// <paramref name="invertible"/> is 1 where <c>R_SS</c> could be inverted; a singular conditioning block only
    /// repeats a smaller conditioning set, which is tested on its own. <paramref name="determined"/> is 1 where S
    /// (almost) determines Y or C, i.e. a residual variance <c>R2[0, 0]</c> or <c>R2[1, 1]</c> is within the square
    /// root of double's unit roundoff (about 1.5e-8) of 0: there Y adds nothing about C once S is known, so Y and C
    /// are independent given S (LOFS gets r = 0/0 = NaN and treats it as independence). The partial correlation is
    /// 0 at such blocks. The blocks are in double whatever T is, so a residual signal such as 1e-4 stays testable.
    /// </remarks>
    private Tensor<double> PartialCorrelations(Tensor<double> blocks, out Tensor<double> invertible, out Tensor<double> determined)
    {
        var engine = Engine;
        int count = blocks.Shape[0];
        int order = blocks.Shape[1];
        int size = order - 2;
        var pair = engine.TensorSlice(blocks, new[] { 0, 0, 0 }, new[] { count, 2, 2 });
        var cross = engine.TensorSlice(blocks, new[] { 0, 0, 2 }, new[] { count, 2, size });
        var crossTransposed = engine.TensorSlice(blocks, new[] { 0, 2, 0 }, new[] { count, size, 2 });
        var conditioning = engine.TensorSlice(blocks, new[] { 0, 2, 2 }, new[] { count, size, size });

        var (solved, info) = LinalgDispatch<double>.SolveEx(conditioning, crossTransposed);
        invertible = engine.TensorEquals(info, 0).Cast<double>();
        var residual = engine.TensorSubtract(pair, engine.TensorBatchMatMul(cross, solved)); // [count, 2, 2]

        var r00 = engine.Reshape(engine.TensorSlice(residual, new[] { 0, 0, 0 }, new[] { count, 1, 1 }), new[] { count });
        var r01 = engine.Reshape(engine.TensorSlice(residual, new[] { 0, 0, 1 }, new[] { count, 1, 1 }), new[] { count });
        var r11 = engine.Reshape(engine.TensorSlice(residual, new[] { 0, 1, 1 }, new[] { count, 1, 1 }), new[] { count });

        // A failed solve leaves no usable residual; those blocks are masked out by invertible
        double tolerance = Math.Sqrt(Math.Pow(2, -52));
        var zeros = new Tensor<double>(new[] { count });
        var ones = FeatureSelectionTensorOps.Filled(new[] { count }, 1.0);
        var varies = engine.TensorMultiply(
            engine.TensorMultiply(engine.TensorGreaterThan(r00, tolerance), engine.TensorGreaterThan(r11, tolerance)), invertible);
        determined = engine.TensorMultiply(FeatureSelectionTensorOps.OneMinus(varies), invertible);

        var scale = engine.TensorMultiply(
            engine.TensorSqrt(engine.TensorWhere(varies, r00, ones)), engine.TensorSqrt(engine.TensorWhere(varies, r11, ones)));
        return engine.TensorDivide(engine.TensorWhere(varies, r01, zeros), scale);
    }

    /// <summary>
    /// Two-sided p-values of Fisher's z test, <c>2 Phi(-|sqrt(n - |S| - 3) atanh(r)|)</c>, for the correlations
    /// <paramref name="r"/> and the factor <c>sqrt(n - |S| - 3)</c>.
    /// </summary>
    private Tensor<double> FisherPValues(Tensor<double> r, double factor)
    {
        var engine = Engine;
        var clipped = engine.TensorMax(engine.TensorMin(r, 1.0), -1.0);
        var w = engine.TensorMultiplyScalar(engine.TensorAtanh(clipped), factor);
        return engine.TensorMultiplyScalar(engine.TensorNdtr(engine.TensorNegate(engine.TensorAbs(w))), 2.0);
    }

    /// <summary>
    /// The columns of an [n, v] tensor centred and scaled to unit length, so <c>U'U</c> is their Pearson correlation
    /// matrix; a constant column is all zeros, uncorrelated with every other.
    /// </summary>
    /// <remarks>
    /// Every column is first divided by its largest magnitude and, once centred, by sqrt(n), so no intermediate
    /// square or sum leaves [0, 4].
    /// </remarks>
    private Tensor<double> UnitColumns(Tensor<double> x)
    {
        var engine = Engine;
        int n = x.Shape[0];
        int v = x.Shape[1];
        var columnMax = FeatureSelectionTensorOps.ColumnMax(x);
        var columnMin = FeatureSelectionTensorOps.ColumnMin(x);
        var varying = engine.TensorGreaterThan(columnMax, columnMin);
        var ones = FeatureSelectionTensorOps.Filled(new[] { v }, 1.0);
        var magnitude = engine.TensorMax(engine.TensorAbs(columnMax), engine.TensorAbs(columnMin));
        var scale = engine.TensorWhere(varying, magnitude, ones);
        var scaled = engine.TensorDivide(x, engine.Reshape(scale, new[] { 1, v }));

        var centered = engine.TensorDivideScalar(
            engine.TensorSubtract(scaled, engine.ReduceMean(scaled, new[] { 0 }, true)), Math.Sqrt(Math.Max(n, 1)));
        var norms = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, false));
        var usable = engine.TensorMultiply(varying, engine.TensorGreaterThan(norms, 0.0));
        var safeNorms = engine.Reshape(engine.TensorWhere(usable, norms, ones), new[] { 1, v });
        return engine.TensorMultiply(
            engine.TensorDivide(centered, safeNorms), engine.TensorBroadcastTo(engine.Reshape(usable, new[] { 1, v }), new[] { n, v }));
    }

    /// <summary>
    /// The Pearson correlation matrix of the unit columns <paramref name="variables"/> of <paramref name="unit"/>,
    /// with an exact unit diagonal.
    /// </summary>
    private Tensor<double> Correlations(Tensor<double> unit, int[] variables)
    {
        var engine = Engine;
        var columns = engine.TensorIndexSelect(unit, new Tensor<int>((int[])variables.Clone(), new[] { variables.Length }), 1);
        var correlations = engine.TensorMatMul(engine.TensorTranspose(columns), columns);
        var eye = engine.TensorEye<double>(variables.Length);
        return engine.TensorAdd(engine.TensorMultiply(correlations, FeatureSelectionTensorOps.OneMinus(eye)), eye);
    }

    /// <summary>
    /// All k-subsets of 0 .. count-1 in lexicographic order (MATLAB <c>nchoosek</c> order), enumerated lazily in
    /// batches of at most <paramref name="batchSize"/>.
    /// </summary>
    private static IEnumerable<List<int[]>> CombinationBatches(int count, int k, int batchSize)
    {
        var batch = new List<int[]>();
        var current = new int[k];
        for (int i = 0; i < k; i++)
            current[i] = i;

        while (true)
        {
            batch.Add((int[])current.Clone());
            if (batch.Count == batchSize)
            {
                yield return batch;
                batch = new List<int[]>();
            }

            int position = k - 1;
            while (position >= 0 && current[position] == count - k + position)
                position--;
            if (position < 0)
                break;

            current[position]++;
            for (int i = position + 1; i < k; i++)
                current[i] = current[i - 1] + 1;
        }

        if (batch.Count > 0)
            yield return batch;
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
            throw new InvalidOperationException("OSFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FeatureSelectionTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int totalVars = p + 1;
        double[] unitCols = ArrayPool<double>.Shared.Rent(totalVars * n);
        double[] withTarget = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] factors = ArrayPool<double>.Shared.Rent(_maxConditioningSetSize + 1);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        try
        {
            double invSqrtN = 1.0 / Math.Sqrt(Math.Max(n, 1));
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            // Build unit-length centred columns (column-major: unitCols[v * n + r])
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int j = 0; j < p; j++)
                {
                    double colMin = double.PositiveInfinity;
                    double colMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        colBuf[r] = v;
                        if (v < colMin) colMin = v;
                        if (v > colMax) colMax = v;
                    }
                    NormalizeUnitColumn(colBuf, unitCols, j * n, n, colMin, colMax, invSqrtN);
                }

                double tMin = double.PositiveInfinity;
                double tMax = double.NegativeInfinity;
                for (int r = 0; r < n; r++)
                {
                    double v = Unsafe.Add(ref tRef, r);
                    colBuf[r] = v;
                    if (v < tMin) tMin = v;
                    if (v > tMax) tMax = v;
                }
                NormalizeUnitColumn(colBuf, unitCols, p * n, n, tMin, tMax, invSqrtN);
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int j = 0; j < p; j++)
                {
                    double colMin = double.PositiveInfinity;
                    double colMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        colBuf[r] = v;
                        if (v < colMin) colMin = v;
                        if (v > colMax) colMax = v;
                    }
                    NormalizeUnitColumn(colBuf, unitCols, j * n, n, colMin, colMax, invSqrtN);
                }

                double tMin = double.PositiveInfinity;
                double tMax = double.NegativeInfinity;
                for (int r = 0; r < n; r++)
                {
                    double v = Unsafe.Add(ref tRef, r);
                    colBuf[r] = v;
                    if (v < tMin) tMin = v;
                    if (v > tMax) tMax = v;
                }
                NormalizeUnitColumn(colBuf, unitCols, p * n, n, tMin, tMax, invSqrtN);
            }

            int targetOff = p * n;
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double dot = DotColumns(unitCols, j * n, targetOff, n);
                    withTarget[j] = dot;
                    double absDot = Math.Abs(dot);
                    scores[j] = absDot;
                    Unsafe.Add(ref sRef, j) = absDot;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double dot = DotColumns(unitCols, j * n, targetOff, n);
                    withTarget[j] = dot;
                    double absDot = Math.Abs(dot);
                    scores[j] = absDot;
                    Unsafe.Add(ref sRef, j) = (float)absDot;
                }
            }
            _featureScores = scoreVec;

            int maxSize = _maxConditioningSetSize;
            for (int k = 0; k <= maxSize; k++)
                factors[k] = Math.Sqrt(Math.Max(n - 3.0 - k, 0.0));

            double factor0 = factors[0];
            var bestCandidates = new List<int>();
            int maxWidth = p + 1;
            double[]? corrMat = null;
            int[] vars = ArrayPool<int>.Shared.Rent(maxWidth);
            int[] membersBuf = ArrayPool<int>.Shared.Rent(maxWidth);
            int[] othersBuf = ArrayPool<int>.Shared.Rent(maxWidth);
            int[] combBuf = ArrayPool<int>.Shared.Rent(maxSize);
            double[] aMat = ArrayPool<double>.Shared.Rent(maxSize * maxSize);
            double[] bMat = ArrayPool<double>.Shared.Rent(maxSize * 2);
            double[] xMat = ArrayPool<double>.Shared.Rent(maxSize * 2);
            try
            {
                for (int feature = 0; feature < p; feature++)
                {
                    if (FisherPValueScalar(withTarget[feature], factor0) > _alpha)
                        continue;

                    bestCandidates.Add(feature);

                    int mCount = bestCandidates.Count;
                    for (int m = 0; m < mCount; m++)
                        membersBuf[m] = bestCandidates[m];

                    int width = mCount + 1;
                    int needed = checked(width * width);
                    if (corrMat is null || corrMat.Length < needed)
                    {
                        if (corrMat is not null)
                        {
                            ArrayPool<double>.Shared.Return(corrMat);
                            corrMat = null;
                        }
                        corrMat = ArrayPool<double>.Shared.Rent(needed);
                    }
                    vars[0] = p;
                    for (int m = 0; m < mCount; m++)
                        vars[m + 1] = membersBuf[m];

                    for (int a = 0; a < width; a++)
                    {
                        corrMat[a * width + a] = 1.0;
                        int offA = vars[a] * n;
                        for (int b = a + 1; b < width; b++)
                        {
                            double c = DotColumns(unitCols, offA, vars[b] * n, n);
                            corrMat[a * width + b] = c;
                            corrMat[b * width + a] = c;
                        }
                    }

                    for (int position = 0; position < mCount; position++)
                    {
                        int candidate = membersBuf[position];
                        int otherCount = 0;
                        for (int m = 0; m < mCount; m++)
                        {
                            if (m != position && bestCandidates.Contains(membersBuf[m]))
                                othersBuf[otherCount++] = 1 + m;
                        }

                        if (otherCount > 0 && IsRedundantCpuFast(
                            corrMat, width, 1 + position, 0, othersBuf, otherCount, factors, maxSize, _alpha,
                            combBuf, aMat, bMat, xMat))
                        {
                            bestCandidates.Remove(candidate);
                        }
                    }
                }
            }
            finally
            {
                if (corrMat is not null)
                    ArrayPool<double>.Shared.Return(corrMat);
                ArrayPool<int>.Shared.Return(vars);
                ArrayPool<int>.Shared.Return(membersBuf);
                ArrayPool<int>.Shared.Return(othersBuf);
                ArrayPool<int>.Shared.Return(combBuf);
                ArrayPool<double>.Shared.Return(aMat);
                ArrayPool<double>.Shared.Return(bMat);
                ArrayPool<double>.Shared.Return(xMat);
            }

            int keptCount = bestCandidates.Count;
            int[] kept;
            if (keptCount > _nFeaturesToSelect)
            {
                int[] order = new int[keptCount];
                for (int i = 0; i < keptCount; i++)
                    order[i] = i;
                Array.Sort(order, (a, b) =>
                {
                    int cmp = scores[bestCandidates[b]].CompareTo(scores[bestCandidates[a]]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                });
                kept = new int[_nFeaturesToSelect];
                for (int i = 0; i < _nFeaturesToSelect; i++)
                    kept[i] = bestCandidates[order[i]];
            }
            else
            {
                kept = bestCandidates.ToArray();
            }

            Array.Sort(kept);
            _selectedIndices = kept;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(unitCols);
            ArrayPool<double>.Shared.Return(withTarget);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(factors);
            ArrayPool<double>.Shared.Return(colBuf);
        }
    }

    private static void NormalizeUnitColumn(
        double[] colBuf, double[] unitCols, int dstOff, int n, double colMin, double colMax, double invSqrtN)
    {
        if (!(colMax > colMin))
        {
            Array.Clear(unitCols, dstOff, n);
            return;
        }

        double scale = Math.Max(Math.Abs(colMax), Math.Abs(colMin));
        double sum = 0.0;
        for (int r = 0; r < n; r++)
        {
            double s = colBuf[r] / scale;
            colBuf[r] = s;
            sum += s;
        }

        double mean = sum / n;
        double normSq = 0.0;
        for (int r = 0; r < n; r++)
        {
            double c = (colBuf[r] - mean) * invSqrtN;
            colBuf[r] = c;
            normSq += c * c;
        }

        double norm = Math.Sqrt(normSq);
        if (norm > 0.0)
        {
            double invNorm = 1.0 / norm;
            for (int r = 0; r < n; r++)
                unitCols[dstOff + r] = colBuf[r] * invNorm;
        }
        else
        {
            Array.Clear(unitCols, dstOff, n);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotColumns(double[] unitCols, int offA, int offB, int n)
    {
        double sum = 0.0;
        for (int r = 0; r < n; r++)
            sum += unitCols[offA + r] * unitCols[offB + r];
        return sum;
    }

    private static bool IsRedundantCpuFast(
        double[] corrMat, int width, int candidate, int targetIndex, int[] others, int otherCount,
        double[] factors, int maxConditioningSetSize, double alpha,
        int[] comb, double[] aMat, double[] bMat, double[] xMat)
    {
        const double Tolerance = 1.4901161193847656e-8; // sqrt(2^-52)
        int largest = Math.Min(maxConditioningSetSize, otherCount);
        double rCandTarg = corrMat[candidate * width + targetIndex];

        for (int size = 1; size <= largest; size++)
        {
            for (int i = 0; i < size; i++)
                comb[i] = i;

            double factor = factors[size];
            while (true)
            {
                if (size == 1)
                {
                    int s0 = others[comb[0]];
                    double rCS = corrMat[candidate * width + s0];
                    double rTS = corrMat[targetIndex * width + s0];
                    double r00 = 1.0 - rCS * rCS;
                    double r11 = 1.0 - rTS * rTS;
                    if (!(r00 > Tolerance && r11 > Tolerance))
                        return true;
                    double r01 = rCandTarg - rCS * rTS;
                    double partial = r01 / (Math.Sqrt(r00) * Math.Sqrt(r11));
                    if (FisherPValueScalar(partial, factor) > alpha)
                        return true;
                }
                else
                {
                    for (int a = 0; a < size; a++)
                    {
                        int sa = others[comb[a]];
                        int rowA = sa * width;
                        bMat[a * 2] = corrMat[rowA + candidate];
                        bMat[a * 2 + 1] = corrMat[rowA + targetIndex];
                        for (int b = 0; b < size; b++)
                            aMat[a * size + b] = corrMat[rowA + others[comb[b]]];
                    }

                    if (SolveSmallSystem2Rhs(aMat, bMat, xMat, size))
                    {
                        double dot00 = 0.0;
                        double dot01 = 0.0;
                        double dot11 = 0.0;
                        for (int a = 0; a < size; a++)
                        {
                            int sa = others[comb[a]];
                            double c0 = corrMat[candidate * width + sa];
                            double c1 = corrMat[targetIndex * width + sa];
                            double s0 = xMat[a * 2];
                            double s1 = xMat[a * 2 + 1];
                            dot00 += c0 * s0;
                            dot01 += c0 * s1;
                            dot11 += c1 * s1;
                        }

                        double r00 = 1.0 - dot00;
                        double r11 = 1.0 - dot11;
                        if (!(r00 > Tolerance && r11 > Tolerance))
                            return true;
                        double r01 = rCandTarg - dot01;
                        double partial = r01 / (Math.Sqrt(r00) * Math.Sqrt(r11));
                        if (FisherPValueScalar(partial, factor) > alpha)
                            return true;
                    }
                }

                int position = size - 1;
                while (position >= 0 && comb[position] == otherCount - size + position)
                    position--;
                if (position < 0)
                    break;

                comb[position]++;
                for (int i = position + 1; i < size; i++)
                    comb[i] = comb[i - 1] + 1;
            }
        }

        return false;
    }

    private static bool SolveSmallSystem2Rhs(double[] a, double[] b, double[] x, int n)
    {
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            double maxVal = Math.Abs(a[col * n + col]);
            for (int row = col + 1; row < n; row++)
            {
                double val = Math.Abs(a[row * n + col]);
                if (val > maxVal)
                {
                    maxVal = val;
                    pivot = row;
                }
            }

            if (maxVal == 0.0)
                return false;

            if (pivot != col)
            {
                for (int j = col; j < n; j++)
                {
                    double tmp = a[col * n + j];
                    a[col * n + j] = a[pivot * n + j];
                    a[pivot * n + j] = tmp;
                }
                double tb0 = b[col * 2];
                double tb1 = b[col * 2 + 1];
                b[col * 2] = b[pivot * 2];
                b[col * 2 + 1] = b[pivot * 2 + 1];
                b[pivot * 2] = tb0;
                b[pivot * 2 + 1] = tb1;
            }

            double diag = a[col * n + col];
            for (int row = col + 1; row < n; row++)
            {
                double mult = a[row * n + col] / diag;
                if (mult == 0.0) continue;
                for (int j = col + 1; j < n; j++)
                    a[row * n + j] -= mult * a[col * n + j];
                b[row * 2] -= mult * b[col * 2];
                b[row * 2 + 1] -= mult * b[col * 2 + 1];
            }
        }

        for (int row = n - 1; row >= 0; row--)
        {
            double s0 = b[row * 2];
            double s1 = b[row * 2 + 1];
            for (int j = row + 1; j < n; j++)
            {
                double aij = a[row * n + j];
                s0 -= aij * x[j * 2];
                s1 -= aij * x[j * 2 + 1];
            }
            double diag = a[row * n + row];
            if (diag == 0.0)
                return false;
            x[row * 2] = s0 / diag;
            x[row * 2 + 1] = s1 / diag;
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double FisherPValueScalar(double r, double factor)
    {
        if (double.IsNaN(r)) return double.NaN;
        double clipped = r > 1.0 ? 1.0 : (r < -1.0 ? -1.0 : r);
        double atanh;
        if (clipped >= 1.0)
            atanh = double.PositiveInfinity;
        else if (clipped <= -1.0)
            atanh = double.NegativeInfinity;
        else
            atanh = 0.5 * Math.Log((1.0 + clipped) / (1.0 - clipped));

        double w = Math.Abs(atanh * factor);
        if (double.IsPositiveInfinity(w)) return 0.0;
        if (double.IsNaN(w)) return double.NaN;
        return ErfcScalar(w * 0.70710678118654752440084436210485);
    }

    private static double ErfcScalar(double x)
    {
        if (x == 0.0) return 1.0;
        if (x < 0.0) return 2.0 - ErfcScalar(-x);
        if (x > 27.0) return 0.0;

        if (x < 1.5)
        {
            double x2 = x * x;
            double term = x;
            double sum = x;
            for (int n = 1; n <= 60; n++)
            {
                term *= -x2 / n;
                double delta = term / (2 * n + 1);
                sum += delta;
                if (Math.Abs(delta) <= Math.Abs(sum) * 1e-16)
                    break;
            }
            return 1.0 - sum * 1.12837916709551257389615890312155;
        }

        const double Tiny = 1e-30;
        double b = x * x + 0.5;
        double c = 1.0 / Tiny;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 100; i++)
        {
            double an = -i * (i - 0.5);
            b += 2.0;
            d = an * d + b;
            if (Math.Abs(d) < Tiny) d = Tiny;
            c = b + an / c;
            if (Math.Abs(c) < Tiny) c = Tiny;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1.0) <= 1e-15)
                break;
        }
        return x * Math.Exp(-x * x) * h * 0.56418958354775628694807945156077;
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
        throw new NotSupportedException("OSFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("OSFS has not been fitted.");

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
