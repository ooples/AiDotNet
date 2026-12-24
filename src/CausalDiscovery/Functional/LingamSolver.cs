using AiDotNet.Enums;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// The numerical steps of the LiNGAM family as the Python package <c>lingam</c> computes them: the causal order of
/// DirectLiNGAM, the FastICA order of ICA-LiNGAM, the vector autoregression of VAR-LiNGAM, and the adaptive-lasso
/// estimate of the direct effects that all of them share.
/// </summary>
/// <remarks>Data and matrices are row-major arrays of doubles; matrices of effects are [target, source].</remarks>
internal static class LingamSolver
{
    /// <summary>A column whose standard deviation is below this share of its original size carries no information.</summary>
    private const double NegligibleSpread = 1e-12;

    private const double DoubleEpsilon = 2.220446049250313e-16;

    /// <summary>scikit-learn stops the lasso path at this penalty (the single-precision epsilon).</summary>
    private const double SmallestPenalty = 1.1920928955078125e-07;

    // ---------------------------------------------------------------- DirectLiNGAM

    /// <summary>
    /// The causal order of DirectLiNGAM: repeatedly the variable with the least evidence of being an effect of another
    /// remaining variable, which is then regressed out.
    /// </summary>
    public static int[] DirectOrder(double[] data, int n, int d, LingamMeasure measure = LingamMeasure.PairwiseLikelihood,
        PathKnowledge? paths = null)
    {
        var columns = ScaledCentredColumns(data, n, d);
        var original = columns.Select(c => Spread(c)).ToArray();
        if (measure == LingamMeasure.Kernel)
        {
            for (int j = 0; j < d; j++)
            {
                if (!(original[j] > NegligibleSpread)) continue;
                for (int i = 0; i < n; i++) columns[j][i] /= original[j];
                original[j] = 1;
            }
        }

        var remaining = Enumerable.Range(0, d).ToList();
        var order = new int[d];
        for (int position = 0; position < d; position++)
        {
            var (candidates, affected) = Candidates(remaining, paths);
            int root = candidates.Length == 1 ? candidates[0]
                : measure == LingamMeasure.Kernel ? LeastDependent(columns, original, remaining, candidates)
                : LeastAffected(columns, original, remaining, candidates, affected);
            order[position] = root;
            remaining.Remove(root);
            double variance = Dot(columns[root], columns[root]);
            if (!Varies(columns[root], original[root])) continue;
            foreach (int other in remaining)
            {
                double slope = Dot(columns[other], columns[root]) / variance;
                AddScaled(columns[other], -slope, columns[root]);
            }
        }

        return order;
    }

    /// <summary>
    /// The variables that can come next according to the known paths, and those that <c>lingam</c> then takes as they are
    /// instead of regressing them on a candidate, because no candidate affects them.
    /// </summary>
    private static (int[] Candidates, HashSet<int> Unaffected) Candidates(List<int> remaining, PathKnowledge? paths)
    {
        var none = new HashSet<int>();
        if (paths is null) return (remaining.ToArray(), none);
        if (!paths.Softly) return (remaining.Where(j => !paths.HasEarlier(j, remaining)).ToArray(), none);

        IEnumerable<int> Others(int j) => remaining.Where(k => k != j);
        var candidates = remaining.Where(j => Others(j).All(k => paths.Forbids(k, j))).ToArray();
        if (candidates.Length == 0)
        {
            candidates = remaining.Where(j => !Others(j).Any(k => paths.Requires(k, j))
                && !Others(j).All(k => paths.Forbids(j, k))).ToArray();
        }

        if (candidates.Length == 0) return (remaining.ToArray(), none);
        return (candidates, new HashSet<int>(remaining.Where(j => !candidates.Contains(j)
            && candidates.All(k => paths.Forbids(k, j)))));
    }

    /// <summary>The candidate with the least evidence in the pairwise likelihood ratios of being an effect.</summary>
    private static int LeastAffected(double[][] columns, double[] original, List<int> remaining, int[] candidates,
        HashSet<int> unaffected)
    {
        int count = remaining.Count;
        var standardized = new double[count][];
        var entropy = new double[count];
        for (int a = 0; a < count; a++)
        {
            var column = columns[remaining[a]];
            if (!Varies(column, original[remaining[a]])) continue;
            double spread = Spread(column), mean = column.Average();
            var values = new double[column.Length];
            for (int i = 0; i < values.Length; i++) values[i] = (column[i] - mean) / spread;
            standardized[a] = values;
            entropy[a] = Entropy(values, 1);
        }

        // evidence[a]: the sum over b of min(0, R(a, b))^2, where R(a, b) > 0 speaks for a -> b and R(b, a) = -R(a, b).
        var evidence = new double[count];
        var isCandidate = remaining.Select(j => candidates.Contains(j)).ToArray();
        for (int a = 0; a < count; a++)
        {
            for (int b = a + 1; b < count; b++)
            {
                if (standardized[a] is not { } x || standardized[b] is not { } y || !(isCandidate[a] || isCandidate[b])) continue;
                double ratio = LikelihoodRatio(x, y, entropy[a], entropy[b],
                    unaffected.Contains(remaining[a]), unaffected.Contains(remaining[b]));
                evidence[ratio < 0 ? a : b] += ratio * ratio;
            }
        }

        int best = -1;
        for (int a = 0; a < count; a++)
            if (isCandidate[a] && (best < 0 || evidence[a] < evidence[best])) best = a;
        return remaining[best];
    }

    /// <summary>
    /// [H(y) + H(x given y)] - [H(x) + H(y given x)] for standardized x and y; 0 for collinear ones. A variable that is
    /// known to be unaffected by the other one stands for its own residual.
    /// </summary>
    private static double LikelihoodRatio(double[] x, double[] y, double entropyX, double entropyY, bool xUnaffected,
        bool yUnaffected)
    {
        int n = x.Length;
        double rho = Dot(x, y) / n;
        var xGivenY = new double[n];
        var yGivenX = new double[n];
        for (int i = 0; i < n; i++)
        {
            xGivenY[i] = x[i] - (rho * y[i]);
            yGivenX[i] = y[i] - (rho * x[i]);
        }

        double spreadX = Spread(xGivenY), spreadY = Spread(yGivenX);
        if (!(spreadX > NegligibleSpread) || !(spreadY > NegligibleSpread)) return 0;
        return entropyY + (xUnaffected ? entropyX : Entropy(xGivenY, spreadX))
            - entropyX - (yUnaffected ? entropyY : Entropy(yGivenX, spreadY));
    }

    /// <summary>
    /// The candidate that shares the least information with what is left of the other variables after regressing them on
    /// it (the kernel generalized variance of Bach and Jordan 2002).
    /// </summary>
    private static int LeastDependent(double[][] columns, double[] original, List<int> remaining, int[] candidates)
    {
        int best = -1;
        double least = 0;
        foreach (int candidate in candidates)
        {
            double total = 0;
            var x = columns[candidate];
            if (Varies(x, original[candidate]))
            {
                double variance = Dot(x, x);
                var kernel = new LowRankKernel(x);
                foreach (int other in remaining)
                {
                    if (other == candidate) continue;
                    var residual = (double[])columns[other].Clone();
                    AddScaled(residual, -Dot(residual, x) / variance, x);
                    total += LowRankKernel.MutualInformation(kernel, new LowRankKernel(residual));
                }
            }

            if (best >= 0 && !(total < least)) continue;
            best = candidate;
            least = total;
        }

        return best;
    }

    /// <summary>
    /// The Gaussian kernel matrix K of one variable as U S U' (its other eigenvalues are zero up to rounding), and the
    /// eigenvalues S / (S + n kappa / 2) of the regularized K.
    /// </summary>
    private sealed class LowRankKernel
    {
        private readonly double[][] _vectors;
        private readonly double[] _shrunk;

        public LowRankKernel(double[] x)
        {
            int n = x.Length;
            var (kappa, sigma) = n > 1000 ? (2e-3, 0.5) : (2e-2, 1.0);

            // Cholesky with the largest remaining diagonal element first, until nothing is left of the diagonal.
            var remainder = Enumerable.Repeat(1.0, n).ToArray();
            var factor = new List<double[]>();
            while (factor.Count < n)
            {
                int pivot = 0;
                for (int i = 1; i < n; i++) if (remainder[i] > remainder[pivot]) pivot = i;
                if (remainder[pivot] < 1e-14) break;
                double root = Math.Sqrt(remainder[pivot]);
                var column = new double[n];
                for (int i = 0; i < n; i++)
                {
                    double difference = x[i] - x[pivot];
                    column[i] = Math.Exp(-(difference * difference) / (2 * sigma * sigma));
                }

                foreach (var earlier in factor) AddScaled(column, -earlier[pivot], earlier);
                for (int i = 0; i < n; i++)
                {
                    column[i] /= root;
                    remainder[i] -= column[i] * column[i];
                }

                remainder[pivot] = 0;
                factor.Add(column);
            }

            var gram = new double[factor.Count, factor.Count];
            for (int a = 0; a < factor.Count; a++)
                for (int b = a; b < factor.Count; b++) gram[a, b] = gram[b, a] = Dot(factor[a], factor[b]);
            var (values, rotation) = Eigen(gram);
            var kept = Enumerable.Range(0, values.Length).Where(k => values[k] > 1e-13 * n).ToArray();
            _shrunk = kept.Select(k => values[k] / (values[k] + (n * kappa / 2))).ToArray();
            _vectors = kept.Select(k =>
            {
                var vector = new double[n];
                for (int a = 0; a < factor.Count; a++) AddScaled(vector, rotation[a, k] / Math.Sqrt(values[k]), factor[a]);
                return vector;
            }).ToArray();
        }

        /// <summary>
        /// -log det(I - P P') / 2 with P the product of the regularized kernels, which is what <c>lingam</c> computes from
        /// the singular values of a matrix of twice the number of samples.
        /// </summary>
        public static double MutualInformation(LowRankKernel first, LowRankKernel second)
        {
            int p = first._vectors.Length, q = second._vectors.Length;
            var product = new double[p][];
            for (int a = 0; a < p; a++)
            {
                product[a] = new double[q];
                for (int b = 0; b < q; b++)
                    product[a][b] = first._shrunk[a] * Dot(first._vectors[a], second._vectors[b]) * second._shrunk[b];
            }

            var matrix = new double[p, p];
            for (int a = 0; a < p; a++)
                for (int b = a; b < p; b++)
                    matrix[a, b] = matrix[b, a] = (a == b ? 1 : 0) - Dot(product[a], product[b]);
            return Eigen(matrix).Values.Sum(v => -Math.Log(Math.Max(v, 1e-300)) / 2);
        }
    }

    /// <summary>Hyvarinen's (1998) approximation of the differential entropy of values / scale.</summary>
    private static double Entropy(double[] values, double scale)
    {
        const double k1 = 79.047, k2 = 7.4129, gamma = 0.37457;
        double logCosh = 0, odd = 0;
        for (int i = 0; i < values.Length; i++)
        {
            double u = values[i] / scale;
            double size = Math.Abs(u);
            logCosh += size > 300 ? size - Math.Log(2) : Math.Log(Math.Cosh(u));
            odd += u * Math.Exp(-(u * u) / 2);
        }

        logCosh = (logCosh / values.Length) - gamma;
        odd /= values.Length;
        return ((1 + Math.Log(2 * Math.PI)) / 2) - (k1 * logCosh * logCosh) - (k2 * odd * odd);
    }

    // ---------------------------------------------------------------- Direct effects

    /// <summary>
    /// The direct effects of each column's candidates on it (<c>lingam.utils.predict_adaptive_lasso</c>): a regression on
    /// all candidates gives the weights |coefficient| of an adaptive lasso, BIC picks a point of its path, and the
    /// candidates kept there are fitted again by least squares.
    /// </summary>
    /// <param name="data">Row-major [n x d] data.</param>
    /// <param name="n">Number of rows.</param>
    /// <param name="d">Number of columns.</param>
    /// <param name="candidates">For every column the columns that may affect it.</param>
    /// <returns>Row-major [target, source] effects, in the units of the data and between standardized columns.</returns>
    public static (double[] Raw, double[] Standardized) DirectEffects(double[] data, int n, int d,
        IReadOnlyList<int>[] candidates)
    {
        var columns = ScaledCentredColumns(data, n, d, out var scale);
        var spread = columns.Select(Spread).ToArray();
        for (int j = 0; j < d; j++)
        {
            if (!(spread[j] > NegligibleSpread)) { spread[j] = 0; continue; }
            for (int i = 0; i < n; i++) columns[j][i] /= spread[j];
        }

        var correlation = new double[d, d];
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++)
                if (spread[a] > 0 && spread[b] > 0) correlation[a, b] = correlation[b, a] = Dot(columns[a], columns[b]) / n;

        var raw = new double[d * d];
        var standardized = new double[d * d];
        for (int target = 0; target < d; target++)
        {
            if (spread[target] == 0) continue;
            var sources = candidates[target].Where(s => s != target && spread[s] > 0).ToArray();
            if (sources.Length == 0) continue;
            if (n <= sources.Length + 1)
            {
                throw new ArgumentException(
                    $"Estimating the effects of {sources.Length} variables needs at least {sources.Length + 2} samples, got {n}.",
                    nameof(data));
            }

            var effects = AdaptiveLasso(correlation, n, target, sources);
            for (int k = 0; k < sources.Length; k++)
            {
                int source = sources[k];
                // A zero effect stays zero even when the ratio of units overflows.
                if (effects[k] == 0) continue;
                standardized[(target * d) + source] = effects[k];
                double coefficient = effects[k] * (spread[target] / spread[source]);
                double effect = CausalColumns.RescaleCoefficient(coefficient, scale[target], scale[source]);
                if (double.IsNaN(effect) || double.IsInfinity(effect))
                    throw new InvalidOperationException("The fitted effect is not finite in the supplied units. Rescale the variables.");
                raw[(target * d) + source] = effect;
            }
        }

        return (raw, standardized);
    }

    private static double[] AdaptiveLasso(double[,] correlation, int n, int target, int[] sources)
    {
        int p = sources.Length;
        var gram = new double[p, p];
        var cross = new double[p];
        for (int a = 0; a < p; a++)
        {
            cross[a] = correlation[sources[a], target];
            for (int b = 0; b < p; b++) gram[a, b] = correlation[sources[a], sources[b]];
        }

        var weights = SolveSymmetric(gram, cross);
        double noise = Math.Max(n * Unexplained(gram, cross, weights) / (n - p - 1), 1e-12);
        for (int a = 0; a < p; a++) weights[a] = Math.Abs(weights[a]);

        var weightedGram = new double[p, p];
        var weightedCross = new double[p];
        for (int a = 0; a < p; a++)
        {
            weightedCross[a] = n * weights[a] * cross[a];
            for (int b = 0; b < p; b++) weightedGram[a, b] = n * weights[a] * weights[b] * gram[a, b];
        }

        var best = new double[p];
        double bestCriterion = double.PositiveInfinity;
        foreach (var point in LassoPath(weightedGram, weightedCross, n))
        {
            int kept = point.Count(c => Math.Abs(c) > DoubleEpsilon);
            for (int a = 0; a < p; a++) point[a] *= weights[a];
            double criterion = (n * Unexplained(gram, cross, point) / noise) + (Math.Log(n) * kept);
            if (!(criterion < bestCriterion)) continue;
            bestCriterion = criterion;
            best = point;
        }

        var support = Enumerable.Range(0, p).Where(a => best[a] != 0).ToArray();
        var effects = new double[p];
        if (support.Length == 0) return effects;
        var smallGram = new double[support.Length, support.Length];
        for (int a = 0; a < support.Length; a++)
            for (int b = 0; b < support.Length; b++) smallGram[a, b] = gram[support[a], support[b]];
        var refit = SolveSymmetric(smallGram, support.Select(a => cross[a]).ToArray());
        for (int a = 0; a < support.Length; a++) effects[support[a]] = refit[a];
        return effects;
    }

    /// <summary>The share of a standardized target's variance that the coefficients leave unexplained.</summary>
    private static double Unexplained(double[,] gram, double[] cross, double[] coefficients)
    {
        double value = 1;
        for (int a = 0; a < cross.Length; a++)
        {
            double fitted = 0;
            for (int b = 0; b < cross.Length; b++) fitted += gram[a, b] * coefficients[b];
            value += coefficients[a] * (fitted - (2 * cross[a]));
        }

        return Math.Max(0, value);
    }

    /// <summary>
    /// The coefficients at every knot of the lasso path, by least-angle regression with the stopping rules of
    /// scikit-learn's <c>lars_path(method="lasso")</c>.
    /// </summary>
    private static List<double[]> LassoPath(double[,] gram, double[] cross, int samples)
    {
        const int maxSteps = 500;
        int p = cross.Length;
        var path = new List<double[]> { new double[p] };
        var correlations = (double[])cross.Clone();
        var isActive = new bool[p];
        var active = new List<int>();
        var signs = new List<double>();
        var factor = new double[p, p];
        double previousPenalty = 0;
        bool dropped = false;

        while (true)
        {
            int next = -1;
            double largest = 0;
            for (int j = 0; j < p; j++)
            {
                if (isActive[j] || (next >= 0 && !(Math.Abs(correlations[j]) > largest))) continue;
                next = j;
                largest = Math.Abs(correlations[j]);
            }

            double penalty = largest / samples;
            if (penalty <= SmallestPenalty || path.Count > maxSteps || active.Count >= p) break;

            if (!dropped)
            {
                if (!AppendToFactor(factor, gram, active, next))
                {
                    // Collinear with the active variables: leave it out.
                    correlations[next] = 0;
                    continue;
                }

                active.Add(next);
                signs.Add(Math.Sign(correlations[next]));
                isActive[next] = true;
            }

            if (path.Count > 1 && previousPenalty < penalty) break;
            previousPenalty = penalty;

            var direction = SolveFactored(factor, active.Count, signs.ToArray());
            double norm = 0;
            for (int a = 0; a < active.Count; a++) norm += direction[a] * signs[a];
            norm = 1 / Math.Sqrt(norm);
            if (double.IsNaN(norm) || double.IsInfinity(norm)) break;
            for (int a = 0; a < active.Count; a++) direction[a] *= norm;

            var change = new double[p];
            double step = largest / norm;
            for (int j = 0; j < p; j++)
            {
                if (isActive[j]) continue;
                for (int a = 0; a < active.Count; a++) change[j] += gram[active[a], j] * direction[a];
                change[j] = Math.Round(change[j], 15);
                step = SmallerPositive(step, (largest - correlations[j]) / (norm - change[j] + float.Epsilon));
                step = SmallerPositive(step, (largest + correlations[j]) / (norm + change[j] + float.Epsilon));
            }

            var current = path[path.Count - 1];
            double crossing = double.MaxValue;
            for (int a = 0; a < active.Count; a++) crossing = SmallerPositive(crossing, Crossing(a));
            dropped = crossing < step;
            var leaving = dropped
                ? Enumerable.Range(0, active.Count).Where(a => Crossing(a) == crossing).Reverse().ToArray()
                : Array.Empty<int>();
            if (dropped) step = crossing;

            var coefficients = new double[p];
            for (int a = 0; a < active.Count; a++)
                coefficients[active[a]] = current[active[a]] + (step * direction[a]);
            for (int j = 0; j < p; j++)
                if (!isActive[j]) correlations[j] -= step * change[j];

            foreach (int a in leaving)
            {
                int variable = active[a];
                active.RemoveAt(a);
                signs.RemoveAt(a);
                isActive[variable] = false;
                coefficients[variable] = 0;
            }

            foreach (int variable in Enumerable.Range(0, dropped ? p : 0).Where(j => !isActive[j]))
            {
                correlations[variable] = cross[variable];
                for (int k = 0; k < p; k++) correlations[variable] -= gram[variable, k] * coefficients[k];
            }

            if (dropped)
            {
                var kept = active.ToArray();
                active.Clear();
                foreach (int variable in kept)
                {
                    AppendToFactor(factor, gram, active, variable);
                    active.Add(variable);
                }
            }

            path.Add(coefficients);

            double Crossing(int a) => -current[active[a]] / (direction[a] + float.Epsilon);
        }

        return path;
    }

    private static double SmallerPositive(double current, double candidate)
        => candidate > 0 && candidate < current ? candidate : current;

    /// <summary>Extends the Cholesky factor of the active variables by one; false when it is collinear with them.</summary>
    private static bool AppendToFactor(double[,] factor, double[,] gram, List<int> active, int variable)
    {
        int m = active.Count;
        double remainder = gram[variable, variable];
        for (int a = 0; a < m; a++)
        {
            double value = gram[variable, active[a]];
            for (int k = 0; k < a; k++) value -= factor[a, k] * factor[m, k];
            factor[m, a] = value / factor[a, a];
            remainder -= factor[m, a] * factor[m, a];
        }

        factor[m, m] = Math.Sqrt(Math.Abs(remainder));
        return factor[m, m] >= 1e-7;
    }

    // ---------------------------------------------------------------- ICA-LiNGAM

    /// <summary>
    /// The causal order of ICA-LiNGAM: the FastICA unmixing matrix, its rows assigned to variables and scaled to a unit
    /// diagonal, and the smallest entries of B = I - W set to zero until B has a causal order.
    /// </summary>
    /// <param name="data">Row-major [n x d] data without constant or linearly dependent columns.</param>
    /// <param name="n">Number of rows.</param>
    /// <param name="d">Number of columns.</param>
    /// <param name="initialUnmixing">Row-major [d x d] start of the FastICA iteration.</param>
    /// <param name="maxIterations">Largest number of FastICA iterations.</param>
    /// <param name="tolerance">FastICA stops when no component turns by more than this.</param>
    public static int[] IcaOrder(double[] data, int n, int d, double[] initialUnmixing, int maxIterations,
        double tolerance)
    {
        var unmixing = FastIca(data, n, d, initialUnmixing, maxIterations, tolerance);
        if (unmixing.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
            throw new InvalidOperationException("FastICA produced non-finite coefficients. Rescale the variables.");
        var cost = new double[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++) cost[i, j] = Math.Min(1 / Math.Abs(unmixing[(i * d) + j]), 1e150);

        var assigned = Assign(cost, d);
        var effects = new double[d * d];
        for (int row = 0; row < d; row++)
        {
            int variable = assigned[row];
            double diagonal = unmixing[(row * d) + variable];
            if (diagonal == 0)
                throw new InvalidOperationException("The ICA assignment has a zero diagonal and cannot be normalized.");
            for (int j = 0; j < d; j++)
                effects[(variable * d) + j] = j == variable ? 0 : -unmixing[(row * d) + j] / diagonal;
        }

        return OrderOfSmallestCut(effects, d);
    }

    private static int[] OrderOfSmallestCut(double[] effects, int d)
    {
        var positions = Enumerable.Range(0, d * d).OrderBy(p => Math.Abs(effects[p])).ToArray();
        int cut = d * (d + 1) / 2;
        for (int k = 0; k < cut; k++) effects[positions[k]] = 0;
        while (true)
        {
            if (CausalOrder(effects, d) is { } order) return order;
            effects[positions[cut++]] = 0;
        }
    }

    /// <summary>The variables, causes first, or null when the effects have a cycle.</summary>
    private static int[]? CausalOrder(double[] effects, int d)
    {
        var remaining = Enumerable.Range(0, d).ToList();
        var order = new List<int>(d);
        while (remaining.Count > 0)
        {
            int next = remaining.FindIndex(t => remaining.All(s => effects[(t * d) + s] == 0));
            if (next < 0) return null;
            order.Add(remaining[next]);
            remaining.RemoveAt(next);
        }

        return order.ToArray();
    }

    /// <summary>
    /// scikit-learn's <c>FastICA</c> with its defaults (all components at once, logcosh contrast, whitened data).
    /// </summary>
    private static double[] FastIca(double[] data, int n, int d, double[] initialUnmixing, int maxIterations,
        double tolerance)
    {
        // One common scale keeps the squares finite and leaves the directions of the whitening unchanged.
        var columns = ScaledCentredColumns(data, n, d, out var scale);
        double largest = scale.Max();
        for (int j = 0; j < d; j++)
        {
            double relative = scale[j] / largest;
            for (int i = 0; i < n; i++) columns[j][i] *= relative;
        }

        var covariance = new double[d, d];
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++) covariance[a, b] = covariance[b, a] = Dot(columns[a], columns[b]) / n;
        var (values, vectors) = Eigen(covariance);
        var descending = Enumerable.Range(0, d).OrderByDescending(k => values[k]).ToArray();
        var whitening = new double[d * d];
        var white = new double[d][];
        for (int c = 0; c < d; c++)
        {
            int k = descending[c];
            if (!(values[k] > 0) || double.IsInfinity(values[k]))
                throw new ArgumentException("ICA whitening requires positive, finite covariance eigenvalues. Rescale the variables.", nameof(data));
            double divisor = Math.Sqrt(values[k]) * (vectors[0, k] < 0 ? -1 : 1);
            white[c] = new double[n];
            for (int j = 0; j < d; j++)
            {
                whitening[(c * d) + j] = vectors[j, k] / divisor;
                AddScaled(white[c], whitening[(c * d) + j], columns[j]);
            }
        }

        var w = Decorrelate(initialUnmixing, d);
        var projected = new double[n];
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            var updated = new double[d * d];
            for (int c = 0; c < d; c++)
            {
                Array.Clear(projected, 0, n);
                for (int k = 0; k < d; k++) AddScaled(projected, w[(c * d) + k], white[k]);
                double slope = 0;
                for (int i = 0; i < n; i++)
                {
                    projected[i] = Math.Tanh(projected[i]);
                    slope += 1 - (projected[i] * projected[i]);
                }

                slope /= n;
                for (int k = 0; k < d; k++)
                    updated[(c * d) + k] = (Dot(projected, white[k]) / n) - (slope * w[(c * d) + k]);
            }

            updated = Decorrelate(updated, d);
            double turn = 0;
            for (int c = 0; c < d; c++)
            {
                double overlap = 0;
                for (int k = 0; k < d; k++) overlap += updated[(c * d) + k] * w[(c * d) + k];
                turn = Math.Max(turn, Math.Abs(Math.Abs(overlap) - 1));
            }

            w = updated;
            if (turn < tolerance) break;
        }

        return Multiply(w, whitening, d);
    }

    /// <summary>(W W')^(-1/2) W.</summary>
    private static double[] Decorrelate(double[] w, int d)
    {
        var product = new double[d, d];
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
                for (int k = 0; k < d; k++) product[a, b] += w[(a * d) + k] * w[(b * d) + k];
        var (values, vectors) = Eigen(product);
        var root = new double[d * d];
        for (int k = 0; k < d; k++)
        {
            double inverse = 1 / Math.Sqrt(Math.Max(values[k], 2.2250738585072014e-308));
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) root[(a * d) + b] += vectors[a, k] * inverse * vectors[b, k];
        }

        return Multiply(root, w, d);
    }

    /// <summary>The column of each row in the assignment of least total cost (the Hungarian method).</summary>
    private static int[] Assign(double[,] cost, int d)
    {
        var rowPrice = new double[d + 1];
        var columnPrice = new double[d + 1];
        var rowOfColumn = new int[d + 1];
        var previous = new int[d + 1];
        for (int row = 1; row <= d; row++)
        {
            rowOfColumn[0] = row;
            int column = 0;
            var slack = Enumerable.Repeat(double.PositiveInfinity, d + 1).ToArray();
            var visited = new bool[d + 1];
            do
            {
                visited[column] = true;
                int currentRow = rowOfColumn[column], nextColumn = 0;
                double delta = double.PositiveInfinity;
                for (int j = 1; j <= d; j++)
                {
                    if (visited[j]) continue;
                    double reduced = cost[currentRow - 1, j - 1] - rowPrice[currentRow] - columnPrice[j];
                    if (reduced < slack[j]) { slack[j] = reduced; previous[j] = column; }
                    if (slack[j] < delta) { delta = slack[j]; nextColumn = j; }
                }

                if (nextColumn == 0 || double.IsInfinity(delta))
                    throw new InvalidOperationException("ICA assignment cannot advance to a finite unvisited cost.");
                for (int j = 0; j <= d; j++)
                {
                    if (visited[j]) { rowPrice[rowOfColumn[j]] += delta; columnPrice[j] -= delta; }
                    else slack[j] -= delta;
                }

                column = nextColumn;
            }
            while (rowOfColumn[column] != 0);

            while (column != 0)
            {
                rowOfColumn[column] = rowOfColumn[previous[column]];
                column = previous[column];
            }
        }

        var result = new int[d];
        for (int j = 1; j <= d; j++) result[rowOfColumn[j] - 1] = j - 1;
        return result;
    }

    // ---------------------------------------------------------------- VAR-LiNGAM

    /// <summary>
    /// VAR-LiNGAM: a vector autoregression gives the residuals for the causal order; the direct effects of the variables
    /// earlier in that order and of all lagged variables are then estimated together by <see cref="DirectEffects"/>.
    /// </summary>
    /// <param name="data">Row-major [n x d] series.</param>
    /// <param name="n">Number of time steps.</param>
    /// <param name="d">Number of series.</param>
    /// <param name="maxLag">Largest number of lags.</param>
    /// <param name="criterion">How the number of lags is chosen.</param>
    /// <param name="prune">
    /// False leaves the effects as they follow from the autoregression and from DirectLiNGAM on its residuals.
    /// </param>
    /// <param name="centre">
    /// Whether to centre the series. <c>lingam</c> does not, although its autoregression has no intercept, which changes
    /// the causal order when a mean is far from zero.
    /// </param>
    /// <returns>
    /// The number of lags L, and row-major [d x d (L + 1)] effects on every variable of the variables at lag 0, 1, ..., L,
    /// in the units of the data and between standardized variables.
    /// </returns>
    public static (int Lag, double[] Raw, double[] Standardized) VarEffects(double[] data, int n, int d, int maxLag,
        LagSelectionCriterion criterion = LagSelectionCriterion.Bic, bool prune = true, bool centre = true)
    {
        if (n - maxLag <= d * (maxLag + 1))
        {
            throw new ArgumentException(
                $"VAR-LiNGAM with {d} variables and MaxLag {maxLag} needs more than {(d * (maxLag + 1)) + maxLag} samples, got {n}.",
                nameof(data));
        }

        var series = centre ? Centred(data, n, d) : data;
        int lag = criterion == LagSelectionCriterion.None ? maxLag : 1;
        var fit = Autoregression(series, n, d, lag, criterion);
        for (int candidate = lag + 1; candidate <= maxLag; candidate++)
        {
            var other = Autoregression(series, n, d, candidate, criterion);
            if (other.Score < fit.Score) (lag, fit) = (candidate, other);
        }

        int rows = n - lag, width = d * (lag + 1);
        var order = DirectOrder(fit.Residuals, rows, d);
        if (!prune) return Unpruned(series, d, lag, rows, order, fit.Coefficients, fit.Residuals);

        var design = new double[rows * width];
        for (int t = 0; t < rows; t++)
            for (int back = 0; back <= lag; back++)
                Array.Copy(series, (t + lag - back) * d, design, (t * width) + (back * d), d);

        var candidates = Predecessors(order, width);
        foreach (int target in order)
            candidates[target] = candidates[target].Concat(Enumerable.Range(d, d * lag)).ToArray();
        var (raw, standardized) = DirectEffects(design, rows, width, candidates);
        return (lag, raw.Take(d * width).ToArray(), standardized.Take(d * width).ToArray());
    }

    /// <summary>For every variable the ones before it in the order; none for variables that are not in the order.</summary>
    public static IReadOnlyList<int>[] Predecessors(IReadOnlyList<int> order, int count, PathKnowledge? paths = null)
    {
        var result = new IReadOnlyList<int>[count];
        for (int j = 0; j < count; j++) result[j] = Array.Empty<int>();
        for (int position = 0; position < order.Count; position++)
        {
            int target = order[position];
            result[target] = order.Take(position).Where(s => paths is null || !paths.Forbids(s, target)).ToArray();
        }

        return result;
    }

    /// <summary>B0 from the residuals, and (I - B0) M for the autoregression coefficients M of every lag.</summary>
    private static (int Lag, double[] Raw, double[] Standardized) Unpruned(double[] series, int d, int lag, int rows,
        int[] order, double[] coefficients, double[] residuals)
    {
        int width = d * (lag + 1);
        var (sameTime, _) = DirectEffects(residuals, rows, d, Predecessors(order, d));
        var raw = new double[d * width];
        var standardized = new double[d * width];
        var spread = ScaledCentredColumns(series, series.Length / d, d, out var scale).Select(Spread).ToArray();
        for (int target = 0; target < d; target++)
        {
            for (int source = 0; source < d; source++) raw[(target * width) + source] = sameTime[(target * d) + source];
            for (int k = 0; k < d * lag; k++)
            {
                double effect = coefficients[(target * d * lag) + k];
                for (int via = 0; via < d; via++)
                    effect -= sameTime[(target * d) + via] * coefficients[(via * d * lag) + k];
                if (double.IsNaN(effect) || double.IsInfinity(effect))
                    throw new InvalidOperationException("The fitted VAR effect is not finite in the supplied units. Rescale the variables.");
                raw[(target * width) + d + k] = effect;
            }

            for (int column = 0; column < width && spread[target] > 0; column++)
            {
                int source = column % d;
                double coefficient = raw[(target * width) + column] * (spread[source] / spread[target]);
                standardized[(target * width) + column] = CausalColumns.RescaleCoefficient(coefficient, scale[source], scale[target]);
            }
        }

        return (lag, raw, standardized);
    }

    private static double[] Centred(double[] data, int n, int d)
    {
        var centred = new double[data.Length];
        foreach (int j in VaryingColumns(data, n, d))
        {
            double mean = 0;
            for (int t = 0; t < n; t++) mean += data[(t * d) + j] / n;
            for (int t = 0; t < n; t++) centred[(t * d) + j] = data[(t * d) + j] - mean;
        }

        return centred;
    }

    /// <summary>Least squares without intercept, [target, (lag - 1) d + source] coefficients, as <c>statsmodels</c> fits it.</summary>
    private static (double[] Residuals, double[] Coefficients, double Score) Autoregression(double[] data, int n, int d,
        int lag, LagSelectionCriterion criterion)
    {
        int rows = n - lag, p = d * lag;
        var scale = new double[d];
        for (int i = 0; i < data.Length; i++) scale[i % d] = Math.Max(scale[i % d], Math.Abs(data[i]));
        for (int j = 0; j < d; j++) if (scale[j] == 0) scale[j] = 1;

        var predictors = new double[p][];
        for (int k = 0; k < p; k++)
        {
            int variable = k % d, back = (k / d) + 1;
            predictors[k] = new double[rows];
            for (int t = 0; t < rows; t++) predictors[k][t] = data[((t + lag - back) * d) + variable] / scale[variable];
        }

        var gram = new double[p, p];
        for (int a = 0; a < p; a++)
            for (int b = a; b < p; b++) gram[a, b] = gram[b, a] = Dot(predictors[a], predictors[b]);

        var errors = new double[d][];
        var coefficients = new double[d * p];
        for (int target = 0; target < d; target++)
        {
            var error = new double[rows];
            for (int t = 0; t < rows; t++) error[t] = data[((t + lag) * d) + target] / scale[target];

            // The second pass removes the rounding error of the first, which the normal equations amplify.
            for (int pass = 0; pass < 2; pass++)
            {
                var step = SolveSymmetric(gram, predictors.Select(x => Dot(x, error)).ToArray());
                for (int k = 0; k < p; k++)
                {
                    AddScaled(error, -step[k], predictors[k]);
                    // Preserve the original rounding when the product fits. A large target
                    // scale can overflow the product even if the final update is finite.
                    double product = step[k] * scale[target];
                    double change = double.IsInfinity(product)
                        ? CausalColumns.RescaleCoefficient(step[k], scale[target], scale[k % d])
                        : product / scale[k % d];
                    int position = (target * p) + k;
                    double updated = coefficients[position] + change;
                    if (double.IsNaN(updated) || double.IsInfinity(updated))
                        throw new InvalidOperationException("The VAR coefficient is not finite in the supplied units. Rescale the variables.");
                    coefficients[position] = updated;
                }
            }

            errors[target] = error;
        }

        // The scales add the same constant to the score of every lag, so they can stay out of it.
        var covariance = new double[d, d];
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++) covariance[a, b] = covariance[b, a] = Dot(errors[a], errors[b]) / rows;
        double score = Eigen(covariance).Values.Sum(v => Math.Log(Math.Max(v, 1e-300)));
        double parameters = (double)p * d / rows;
        score += criterion switch
        {
            LagSelectionCriterion.Aic => 2 * parameters,
            LagSelectionCriterion.HannanQuinn => 2 * Math.Log(Math.Log(rows)) * parameters,
            LagSelectionCriterion.FinalPredictionError => d * Math.Log((rows + p) / (double)(rows - p)),
            _ => Math.Log(rows) * parameters,
        };

        var residuals = new double[rows * d];
        for (int t = 0; t < rows; t++)
            for (int j = 0; j < d; j++) residuals[(t * d) + j] = errors[j][t] * scale[j];
        return (residuals, coefficients, score);
    }

    // ---------------------------------------------------------------- Linear algebra

    /// <summary>Whether some of the columns that vary are a linear combination of the others.</summary>
    public static bool AreLinearlyDependent(double[] data, int n, int d)
    {
        var columns = ScaledCentredColumns(data, n, d);
        var gram = new double[d, d];
        var spread = columns.Select(Spread).ToArray();
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++)
                gram[a, b] = gram[b, a] = Dot(columns[a], columns[b]) / (n * spread[a] * spread[b]);
        return !TryFactor(gram, out _);
    }

    /// <summary>The columns that are not constant.</summary>
    public static int[] VaryingColumns(double[] data, int n, int d)
    {
        var columns = ScaledCentredColumns(data, n, d);
        return Enumerable.Range(0, d).Where(j => Spread(columns[j]) > NegligibleSpread).ToArray();
    }

    private static double[][] ScaledCentredColumns(double[] data, int n, int d)
        => ScaledCentredColumns(data, n, d, out _);

    /// <summary>Centre and scale each column before computing its spread or fitting the ordered graph.</summary>
    private static double[][] ScaledCentredColumns(double[] data, int n, int d, out double[] scale)
    {
        var columns = new double[d][];
        scale = new double[d];
        for (int j = 0; j < d; j++)
        {
            columns[j] = new double[n];
            scale[j] = CausalColumns.Center(data, d, j, columns[j]);
        }

        return columns;
    }

    /// <summary>The population standard deviation.</summary>
    private static double Spread(double[] values)
    {
        double mean = 0, sum = 0;
        for (int i = 0; i < values.Length; i++) mean += values[i];
        mean /= values.Length;
        for (int i = 0; i < values.Length; i++) sum += (values[i] - mean) * (values[i] - mean);
        return Math.Sqrt(sum / values.Length);
    }

    /// <summary>Whether something is left of a column that has been regressed on others.</summary>
    private static bool Varies(double[] column, double original)
        => original > NegligibleSpread && Spread(column) > NegligibleSpread * original;

    private static double Dot(double[] x, double[] y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++) sum += x[i] * y[i];
        return sum;
    }

    private static void AddScaled(double[] target, double factor, double[] values)
    {
        for (int i = 0; i < target.Length; i++) target[i] += factor * values[i];
    }

    private static double[] Multiply(double[] a, double[] b, int d)
    {
        var product = new double[d * d];
        for (int i = 0; i < d; i++)
            for (int k = 0; k < d; k++)
                for (int j = 0; j < d; j++) product[(i * d) + j] += a[(i * d) + k] * b[(k * d) + j];
        return product;
    }

    /// <summary>What least squares with an intercept leaves over of the target.</summary>
    public static double[] LeastSquaresResidual(double[] target, IReadOnlyList<double[]> predictors)
    {
        int n = target.Length, p = predictors.Count;
        if (p == 0) return target;
        var centred = predictors.Select(Standardized).ToArray();
        var gram = new double[p, p];
        for (int a = 0; a < p; a++)
            for (int b = a; b < p; b++) gram[a, b] = gram[b, a] = Dot(centred[a], centred[b]);

        double mean = target.Average();
        var residual = target.Select(v => v - mean).ToArray();
        for (int pass = 0; pass < 2; pass++)
        {
            var step = SolveSymmetric(gram, centred.Select(x => Dot(x, residual)).ToArray());
            for (int k = 0; k < p; k++) AddScaled(residual, -step[k], centred[k]);
        }

        return residual;

        double[] Standardized(double[] values)
        {
            double centre = values.Average(), spread = Spread(values);
            return values.Select(v => spread > 0 ? (v - centre) / spread : 0).ToArray();
        }
    }

    /// <summary>Solves A x = b for a positive semi-definite A; the shortest solution when A is singular.</summary>
    private static double[] SolveSymmetric(double[,] matrix, double[] rhs)
    {
        int p = rhs.Length;
        if (TryFactor(matrix, out var factor)) return SolveFactored(factor, p, rhs);

        var (values, vectors) = Eigen(matrix);
        double floor = values.Max() * 1e-12;
        var solution = new double[p];
        for (int k = 0; k < p; k++)
        {
            if (!(values[k] > floor)) continue;
            double projection = 0;
            for (int a = 0; a < p; a++) projection += vectors[a, k] * rhs[a];
            for (int a = 0; a < p; a++) solution[a] += vectors[a, k] * projection / values[k];
        }

        return solution;
    }

    /// <summary>The Cholesky factor; false when a column is a combination of the earlier ones up to rounding.</summary>
    private static bool TryFactor(double[,] matrix, out double[,] factor)
    {
        int p = matrix.GetLength(0);
        factor = new double[p, p];
        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double value = matrix[i, j];
                for (int k = 0; k < j; k++) value -= factor[i, k] * factor[j, k];
                if (j < i) factor[i, j] = value / factor[j, j];
                else if (value > 1e-13 * matrix[i, i]) factor[i, i] = Math.Sqrt(value);
                else return false;
            }
        }

        return true;
    }

    private static double[] SolveFactored(double[,] factor, int p, double[] rhs)
    {
        var x = new double[p];
        for (int i = 0; i < p; i++)
        {
            x[i] = rhs[i];
            for (int k = 0; k < i; k++) x[i] -= factor[i, k] * x[k];
            x[i] /= factor[i, i];
        }

        for (int i = p - 1; i >= 0; i--)
        {
            for (int k = i + 1; k < p; k++) x[i] -= factor[k, i] * x[k];
            x[i] /= factor[i, i];
        }

        return x;
    }

    /// <summary>Eigenvalues and eigenvectors (in columns) of a symmetric matrix, by cyclic Jacobi rotations.</summary>
    public static (double[] Values, double[,] Vectors) Eigen(double[,] symmetric)
    {
        int p = symmetric.GetLength(0);
        var a = (double[,])symmetric.Clone();
        var vectors = new double[p, p];
        for (int i = 0; i < p; i++) vectors[i, i] = 1;

        for (int sweep = 0; sweep < 100; sweep++)
        {
            bool rotated = false;
            for (int i = 0; i < p; i++)
            {
                for (int j = i + 1; j < p; j++)
                {
                    if (Math.Abs(a[i, j]) <= 1e-17 * Math.Sqrt(Math.Abs(a[i, i] * a[j, j])) || a[i, j] == 0) continue;
                    rotated = true;
                    double theta = (a[j, j] - a[i, i]) / (2 * a[i, j]);
                    double t = (theta < 0 ? -1 : 1) / (Math.Abs(theta) + Math.Sqrt((theta * theta) + 1));
                    double cos = 1 / Math.Sqrt((t * t) + 1), sin = t * cos;
                    for (int k = 0; k < p; k++) (a[k, i], a[k, j]) = Rotate(a[k, i], a[k, j]);
                    for (int k = 0; k < p; k++) (a[i, k], a[j, k]) = Rotate(a[i, k], a[j, k]);
                    for (int k = 0; k < p; k++) (vectors[k, i], vectors[k, j]) = Rotate(vectors[k, i], vectors[k, j]);
                    a[i, j] = a[j, i] = 0;

                    (double, double) Rotate(double x, double y) => ((cos * x) - (sin * y), (sin * x) + (cos * y));
                }
            }

            if (!rotated) break;
        }

        return (Enumerable.Range(0, p).Select(i => a[i, i]).ToArray(), vectors);
    }
}
