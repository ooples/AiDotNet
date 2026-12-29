using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// The FastMCD robust location and covariance estimate of scikit-learn's <c>MinCovDet</c> (raw FastMCD
/// estimate, consistency correction and reweighting), used by
/// <see cref="EllipticEnvelopeDetector{T}"/>.
/// </summary>
/// <remarks>
/// Reference: Rousseeuw, P.J., Van Driessen, K. (1999). "A Fast Algorithm for the Minimum Covariance
/// Determinant Estimator." Technometrics 41(3); Croux and Haesbroeck (1999) and Pison et al. (2002) for the
/// consistency factors.
/// </remarks>
internal static class MinimumCovarianceDeterminant
{
    // scikit-learn's fast_mcd for n <= 500: 30 random starts, of which the best 10 are refined
    internal const int CandidateCount = 30;

    private const int RefinedCount = 10;

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Support size h: scikit-learn's int(support_fraction * n), at least d + 1 for a full-rank covariance.
    /// </summary>
    internal static int SupportSize(int n, int d, double? supportFraction)
        => supportFraction is double fraction
            ? Math.Max(d + 1, (int)(n * fraction))
            : Math.Min((int)Math.Ceiling(0.5 * (n + d + 1)), n);

    /// <summary>
    /// The directions in which the rows vary, as a [d, r] matrix, or null when that is all d of them. The columns of
    /// rows times this matrix are uncorrelated with variance 1.
    /// </summary>
    /// <remarks>
    /// With a constant column, or one that is a combination of others, every subset has covariance determinant 0, so the
    /// determinant cannot tell a clean subset from a contaminated one. scikit-learn then keeps a random subset and loses
    /// the robustness. Searching among the varying directions gives the estimate of the same data without the
    /// redundant columns, because the estimator is affine equivariant.
    /// </remarks>
    /// <param name="rows">The data ([n, d]).</param>
    /// <param name="assumeCentered">Whether the final covariance is taken about zero.</param>
    /// <param name="means">The mean of every column; exactly the value of a constant one.</param>
    /// <param name="rank">The number of varying directions r.</param>
    /// <param name="intercept">An additional direction with projection one on all rows when the
    /// affine span misses the requested origin. This direction is constant during support selection.</param>
    internal static Tensor<T>? VaryingDirections<T>(Matrix<T> rows, bool assumeCentered, out Vector<T> means,
        out int rank, out Tensor<T>? intercept)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int d = rows.Columns;
        Vector<T> deviations;
        (means, deviations) = AnomalyTensorOps.ColumnMeanStd(rows);
        var std = deviations.AsTensor();
        var varies = engine.TensorGreaterThan(std, numOps.Zero);
        var ones = Tensor<T>.CreateOnes(new[] { d });
        var inverse = engine.TensorMultiply(varies, engine.TensorReciprocal(engine.TensorWhere(varies, std, ones)));

        // Eigenvectors of the correlation matrix, so the units of the columns do not decide what counts as zero.
        // The tolerance is that of scikit-learn's pinvh.
        var standardized = AnomalyTensorOps.MultiplyRow(
            AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(rows), means.AsTensor()), inverse);
        var correlation = AnomalyTensorOps.Covariance(standardized, numOps.FromDouble(rows.Rows));
        var (values, vectors) = AnomalyTensorOps.SymmetricEigenDescending(correlation);
        var eigenvalues = AnomalyTensorOps.ToDoubles(values);
        double epsilon = typeof(T) == typeof(float) ? 1.1920928955078125e-7 : 2.220446049250313e-16;
        double tolerance = d * epsilon * Math.Max(0.0, eigenvalues[0]);
        rank = 0;
        while (rank < d && eigenvalues[rank] > tolerance)
        {
            rank++;
        }

        intercept = null;
        if (rank == d || rank == 0)
        {
            return null;
        }

        if (assumeCentered)
        {
            // The rows of N span the null space of the centered data. In unscaled coordinates
            // N*x = N*mean = c on every row. A nonzero c adds exactly one direction to the
            // second moment about zero, even when there are several redundant columns.
            var nullRows = engine.TensorSlice(vectors, new[] { rank, 0 }, new[] { d - rank, d });
            // Express constants in their own units, just as varying features were standardized.
            var magnitude = engine.TensorAbs(means.AsTensor());
            var constantScale = engine.TensorWhere(engine.TensorGreaterThan(magnitude, numOps.Zero), magnitude, ones);
            var units = engine.TensorWhere(varies, inverse, engine.TensorReciprocal(constantScale));
            var basis = AnomalyTensorOps.MultiplyRow(nullRows, units);
            var mean = engine.Reshape(means.AsTensor(), new[] { d, 1 });
            var c = engine.TensorMatMul(basis, mean);
            var squared = engine.TensorSum(engine.TensorSquare(c));
            // Compare second moments with the same rank tolerance as above. A projection
            // due only to eigensolver roundoff must not create a spurious intercept.
            double meanSquared = numOps.ToDouble(engine.TensorSum(engine.TensorSquare(
                engine.TensorMultiply(means.AsTensor(), units))));
            if (numOps.ToDouble(squared) > tolerance * Math.Max(1.0, meanSquared))
            {
                // a = N'c/(c'c) gives x'a = 1, so the extra coordinate can be restored
                // after FastMCD has selected its support among the varying coordinates.
                intercept = engine.TensorDivideScalar(engine.TensorMatMul(engine.TensorTranspose(basis), c), squared);
            }
        }

        var kept = engine.TensorSlice(vectors, new[] { 0, 0 }, new[] { rank, d });
        var scales = engine.TensorReciprocal(engine.TensorSqrt(engine.TensorSlice(values, new[] { 0 }, new[] { rank })));
        return AnomalyTensorOps.MultiplyRow(engine.TensorTranspose(AnomalyTensorOps.MultiplyRow(kept, inverse)), scales);
    }

    /// <summary>
    /// FastMCD's random starts: <see cref="CandidateCount"/> random h-subsets of the n rows drawn from
    /// <paramref name="random"/>.
    /// </summary>
    internal static int[][] RandomStarts(int n, int h, Random random)
    {
        var starts = new int[CandidateCount][];
        for (int trial = 0; trial < CandidateCount; trial++)
        {
            starts[trial] = Enumerable.Range(0, n).OrderBy(_ => random.NextDouble()).Take(h).ToArray();
        }

        return starts;
    }

    /// <summary>
    /// The reweighted, consistency-corrected MCD location ([d]) and covariance ([d, d]) of
    /// <paramref name="data"/> ([n, d]) from the given starting h-subsets, as scikit-learn's
    /// <c>MinCovDet(support_fraction).fit</c> computes <c>location_</c> and <c>covariance_</c>.
    /// </summary>
    internal static (Tensor<T> Location, Tensor<T> Covariance) Estimate<T>(Tensor<T> data, double? supportFraction,
        int[][] starts, string owner, bool assumeCentered = false, bool includeIntercept = false)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = data.Shape[0];
        int d = data.Shape[1];
        int h = SupportSize(n, includeIntercept ? d + 1 : d, supportFraction);

        // Raw MCD estimate (scikit-learn's fast_mcd): location and maximum-likelihood covariance of the support
        Tensor<T> rawLocation;
        Tensor<T> rawCovariance;
        Tensor<T> supportMean;
        if (d == 1)
        {
            (rawLocation, rawCovariance, supportMean) = UnivariateMcd(data, h);
        }
        else
        {
            (rawLocation, rawCovariance) = FastMcd(data, h, starts);
            supportMean = rawLocation;
        }

        if (includeIntercept)
        {
            // Restore the constant coordinate before taking the second moment about zero.
            // Its centered covariance is zero, but its mean and cross moments are not.
            data = engine.TensorConcatenate(new[] { data, Tensor<T>.CreateOnes(new[] { n, 1 }) }, 1);
            supportMean = engine.TensorConcatenate(new[] { supportMean, Tensor<T>.CreateOnes(new[] { 1 }) }, 0);
            rawCovariance = engine.TensorConcatenate(new[] { rawCovariance, Tensor<T>.CreateZeros(new[] { d, 1 }) }, 1);
            rawCovariance = engine.TensorConcatenate(new[] { rawCovariance, Tensor<T>.CreateZeros(new[] { 1, d + 1 }) }, 0);
            d++;
        }

        var origin = Tensor<T>.CreateZeros(new[] { d });
        if (assumeCentered)
        {
            // MinCovDet(assume_centered=True): the location is zero and the covariance of the same support is taken
            // about zero
            rawCovariance = AboutZero(rawCovariance, supportMean);
            rawLocation = origin;
        }

        // Consistency correction (MinCovDet.correct_covariance): the raw covariance times c(h / n), so the raw
        // squared distances are divided by it
        var rawDistances = AnomalyTensorOps.MahalanobisSquared(AnomalyTensorOps.SubtractRow(data, rawLocation),
            AnomalyTensorOps.PseudoInvertCovariance(rawCovariance));
        var corrected = engine.TensorDivideScalar(rawDistances, numOps.FromDouble(ConsistencyFactor(d, (double)h / n)));

        // Reweighting (MinCovDet.reweight_covariance): the rows whose corrected squared distance is below the
        // chi-square(d) 97.5% quantile give the final location and maximum-likelihood covariance, times c(0.975)
        T cutoff = numOps.FromDouble(FiniteQuantile(d, 0.975, owner));
        int kept = (int)Math.Round(numOps.ToDouble(engine.TensorSum(engine.TensorLessThan(corrected, cutoff))));
        var keptRows = engine.TensorSlice(AnomalyTensorOps.StableOrder(corrected, descending: false), new[] { 0 }, new[] { kept });
        var (location, reweighted) = MeanCovariance(data, keptRows);
        if (!numOps.GreaterThan(engine.TensorMaxValue(LinalgDispatch<T>.Diagonal(reweighted)), numOps.Zero))
        {
            throw new InvalidOperationException(
                $"{owner}: all rows are equal, so there is no variance to measure rows against.");
        }

        if (assumeCentered)
        {
            reweighted = AboutZero(reweighted, location);
            location = origin;
        }

        return (location, engine.TensorMultiplyScalar(reweighted, numOps.FromDouble(ConsistencyFactor(d, 0.975))));
    }

    // Consistency factor of an MCD covariance that keeps the fraction alpha of a normal sample (Croux and
    // Haesbroeck 1999, eq. 4.2; Pison et al. 2002, section 3; scikit-learn's _consistency_factor):
    // c(alpha) = alpha / F_{chi2(d + 2)}(F^-1_{chi2(d)}(alpha)); 1 when every point is kept.
    private static double ConsistencyFactor(int d, double alpha)
    {
        if (alpha >= 1)
        {
            return 1.0;
        }

        double quantile = FiniteQuantile(d, alpha, nameof(ConsistencyFactor));
        double factor = alpha / StatisticsHelper<double>.CalculateChiSquareCDF(d + 2, quantile);
        if (double.IsNaN(factor) || double.IsInfinity(factor) || factor <= 0)
        {
            throw new InvalidOperationException(
                $"The MCD consistency factor for {d} features at fraction {alpha} is not finite ({factor}).");
        }

        return factor;
    }

    // The chi-square(d) quantile at probability p, or an error naming the cause when it is not finite (rather than a
    // NaN cutoff that silently rejects every row and later surfaces as a misleading singular covariance).
    private static double FiniteQuantile(int d, double p, string owner)
    {
        double quantile = StatisticsHelper<double>.CalculateInverseChiSquareCDF(d, p);
        if (double.IsNaN(quantile) || double.IsInfinity(quantile) || quantile <= 0)
        {
            throw new InvalidOperationException(
                $"{owner}: the chi-square({d}) quantile at {p} is not finite ({quantile}), so the MCD reweighting " +
                "cutoff cannot be computed.");
        }

        return quantile;
    }

    // scikit-learn's fast_mcd for n <= 500: the random h-subsets refined by two C-steps, the 10 with the smallest
    // covariance determinant refined until the determinant stops decreasing (at most 30 C-steps), and the one
    // with the smallest determinant kept (the first on ties).
    private static (Tensor<T> location, Tensor<T> covariance) FastMcd<T>(Tensor<T> data, int h, int[][] starts)
    {
        int trials = starts.Length;
        if (trials == 0)
        {
            throw new ArgumentException("FastMCD needs at least one starting subset.", nameof(starts));
        }

        var locations = new Tensor<T>[trials];
        var covariances = new Tensor<T>[trials];
        var logDets = new double[trials];

        for (int trial = 0; trial < trials; trial++)
        {
            BuildCancellation.ThrowIfRequested();
            var (location, covariance) = MeanCovariance(data, Tensor<int>.FromVector(Vector<int>.Wrap(starts[trial]), new[] { h }));
            (locations[trial], covariances[trial], logDets[trial]) =
                CSteps(data, h, location, covariance, LogDeterminant(covariance), 2);
        }

        var ranked = Enumerable.Range(0, trials).OrderBy(i => logDets[i]).Take(RefinedCount).ToArray();
        (Tensor<T> location, Tensor<T> covariance)? best = null;
        double bestLogDet = double.PositiveInfinity;
        foreach (int candidate in ranked)
        {
            BuildCancellation.ThrowIfRequested();
            // From initial estimates the first C-step is always taken (scikit-learn's _c_step)
            var (location, covariance) = MeanCovariance(data, NearestSupport(data, h, locations[candidate], covariances[candidate]));
            var (refinedLocation, refinedCovariance, logDet) = CSteps(data, h, location, covariance, LogDeterminant(covariance), 30);
            if (best is null || logDet < bestLogDet)
            {
                best = (refinedLocation, refinedCovariance);
                bestLogDet = logDet;
            }
        }

        return best ?? throw new InvalidOperationException("FastMCD produced no candidate estimate.");
    }

    // C-steps (Rousseeuw and Van Driessen 1999): move to the h rows nearest the current estimate while that
    // lowers the covariance determinant, at most maxSteps times. A singular covariance (log-determinant
    // -infinity) cannot be lowered and stops the search.
    private static (Tensor<T> location, Tensor<T> covariance, double logDet) CSteps<T>(
        Tensor<T> data, int h, Tensor<T> location, Tensor<T> covariance, double logDet, int maxSteps)
    {
        for (int step = 0; step < maxSteps && !double.IsNegativeInfinity(logDet); step++)
        {
            BuildCancellation.ThrowIfRequested();
            var (nextLocation, nextCovariance) = MeanCovariance(data, NearestSupport(data, h, location, covariance));
            double nextLogDet = LogDeterminant(nextCovariance);
            if (!(nextLogDet < logDet))
            {
                break;
            }

            (location, covariance, logDet) = (nextLocation, nextCovariance, nextLogDet);
        }

        return (location, covariance, logDet);
    }

    // The h rows with the smallest squared Mahalanobis distance to (location, covariance), by index on ties.
    private static Tensor<int> NearestSupport<T>(Tensor<T> data, int h, Tensor<T> location, Tensor<T> covariance)
    {
        var distances = AnomalyTensorOps.MahalanobisSquared(AnomalyTensorOps.SubtractRow(data, location),
            AnomalyTensorOps.PseudoInvertCovariance(covariance));
        return Engine.TensorSlice(AnomalyTensorOps.StableOrder(distances, descending: false), new[] { 0 }, new[] { h });
    }

    // scikit-learn's exact univariate MCD: the location is the mean of the midpoints of the shortest windows
    // of h sorted values, the support the h values nearest it, the covariance their (maximum-likelihood) variance.
    private static (Tensor<T> location, Tensor<T> covariance, Tensor<T> supportMean) UnivariateMcd<T>(Tensor<T> data, int h)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = data.Shape[0];
        if (h >= n)
        {
            var (mean, variance) = MeanCovariance(data, AnomalyTensorOps.Range(n));
            return (mean, variance, mean);
        }

        var (sorted, _) = engine.TensorSort(engine.Reshape(data, new[] { n }), 0, false);
        var upper = engine.TensorSlice(sorted, new[] { h }, new[] { n - h });
        var lower = engine.TensorSlice(sorted, new[] { 0 }, new[] { n - h });
        var widths = engine.TensorSubtract(upper, lower);
        var shortest = engine.TensorEquals(widths, engine.Fill(n - h, engine.TensorMinValue(widths)).AsTensor());
        var midpoints = engine.TensorMultiplyScalar(engine.TensorAdd(upper, lower), numOps.FromDouble(0.5));
        T location = numOps.Divide(engine.TensorSum(engine.TensorMultiply(midpoints, shortest)), engine.TensorSum(shortest));

        var locationTensor = engine.Fill(1, location).AsTensor();
        var deviations = engine.TensorAbs(engine.TensorSubtractScalar(engine.Reshape(data, new[] { n }), location));
        var support = engine.TensorSlice(AnomalyTensorOps.StableOrder(deviations, descending: false), new[] { 0 }, new[] { h });
        var (supportMean, covariance) = MeanCovariance(data, support);
        return (locationTensor, covariance, supportMean);
    }

    // The second moment about zero of rows with this mean and maximum-likelihood covariance: cov + mean mean'.
    private static Tensor<T> AboutZero<T>(Tensor<T> covariance, Tensor<T> mean)
    {
        int d = mean.Length;
        return Engine.TensorAdd(covariance, Engine.TensorMatMul(
            Engine.Reshape(mean, new[] { d, 1 }), Engine.Reshape(mean, new[] { 1, d })));
    }

    // Mean and maximum-likelihood covariance (divisor = number of rows, scikit-learn's empirical_covariance)
    // of the selected rows. No ridge: a singular covariance is inverted by its pseudo-inverse.
    private static (Tensor<T> mean, Tensor<T> covariance) MeanCovariance<T>(Tensor<T> data, Tensor<int> indices)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int count = indices.Length;
        var subset = engine.TensorGather(data, indices, 0);
        var mean = engine.ReduceMean(subset, new[] { 0 }, false);
        return (mean, AnomalyTensorOps.Covariance(AnomalyTensorOps.SubtractRow(subset, mean), numOps.FromDouble(count)));
    }

    // log det of a covariance from its Cholesky factor, 2 sum(log L_ii); -infinity when it is not positive definite.
    private static double LogDeterminant<T>(Tensor<T> covariance)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var (factor, info) = LinalgDispatch<T>.CholeskyEx(covariance);
        if (info.ToArray()[0] != 0)
        {
            return double.NegativeInfinity;
        }

        return 2.0 * numOps.ToDouble(engine.TensorSum(engine.TensorLog(LinalgDispatch<T>.Diagonal(factor))));
    }
}
