using AiDotNet.DecompositionMethods.MatrixDecomposition;

namespace AiDotNet.Regression;

/// <summary>
/// Total least squares with a squared L2 penalty: minimizes
/// <c>1/2 ||y - Xb||^2 / (1 + ||b||^2) + l2/2 ||b||^2</c> on centred data, or on data without an intercept (Beck and Ben-Tal 2006, "On the solution of the
/// Tikhonov regularization of the total least squares problem", SIAM Journal on Optimization 17(1), 98-118).
/// </summary>
/// <remarks>
/// <para>
/// Every stationary point solves <c>(X'X + mu I) b = X'y</c> with <c>mu = l2 (1 + s) - r / (1 + s)</c>, where
/// <c>s = ||b||^2</c> and <c>r = ||y - Xb||^2</c>. So the search over b is a search over the one number mu. At the minimum
/// mu lies at or above minus the smallest eigenvalue on the row space, and it can be negative: total least squares subtracts from the
/// diagonal where ridge regression adds to it.
/// </para>
/// <para>
/// The objective need not have one minimum only, so it is scanned over an interval that must contain the best one, and
/// the root of the stationarity condition next to the best scanned point is then bisected.
/// </para>
/// </remarks>
internal static class PenalizedTotalLeastSquares
{
    private const double MachineEpsilon = 2.220446049250313e-16;
    private const int ScanPoints = 512;

    /// <param name="design">The centred features, one row per sample.</param>
    /// <param name="target">The centred targets.</param>
    /// <param name="l2">The weight of the squared L2 penalty; positive.</param>
    /// <param name="tolerance">Relative width of the interval around mu + smallest eigenvalue at which the bisection stops.</param>
    /// <param name="maxIterations">Most bisections.</param>
    /// <param name="eigen">True finds the axes from the eigenvectors of X'X instead of the singular vectors of X.</param>
    public static double[] Fit(
        Matrix<double> design, Vector<double> target, double l2, double tolerance = 1e-15, int maxIterations = 200, bool eigen = false)
    {
        int columns = design.Columns;
        double total = target.DotProduct(target);
        var coefficients = new double[columns];
        if (columns == 0 || total == 0.0)
        {
            return coefficients;
        }

        var (axes, singularValues) = eigen ? EigenAxes(design) : SingularAxes(design);
        var projections = design.Transpose().Multiply(target);
        double cutoff = Math.Max(design.Rows, columns) * MachineEpsilon;
        // Rounding in X'X hides singular values below the root of the relative cutoff.
        if (eigen) cutoff = Math.Sqrt(cutoff);
        double largest = singularValues.Max();

        // Restrict b to the row space. Even a direction orthogonal to the target can be part of the minimum
        // because its coefficient increases the denominator of the residual term.
        var directions = new List<(Vector<double> Axis, double Eigenvalue, double Projection)>();
        for (int k = 0; k < Math.Min(singularValues.Length, axes.Rows); k++)
        {
            double singular = singularValues[k];
            if (singular <= cutoff * largest)
            {
                continue;
            }

            var axis = axes.GetRow(k);
            double projection = axis.DotProduct(projections);
            if (Math.Abs(projection) <= cutoff * singular * Math.Sqrt(total)) projection = 0.0;
            directions.Add((axis, singular * singular, projection));
        }

        if (directions.Count == 0)
        {
            return coefficients;
        }

        // The part of the target outside the span of the features.
        double unexplained = Math.Max(0.0, total - directions.Sum(d => d.Projection * d.Projection / d.Eigenvalue));
        var weakest = directions.OrderBy(d => d.Eigenvalue).ThenByDescending(d => Math.Abs(d.Projection)).First();

        // offset = mu + smallest eigenvalue. The best b is no worse than b = 0, so l2 ||b||^2 <= ||y||^2, which bounds the
        // offset from both sides.
        // Without a projection in the weakest eigenspace the boundary is finite. Start the interior
        // search where changing the offset can first affect the other denominators.
        double low = weakest.Projection == 0.0
            ? Math.Log(directions.Where(d => d.Eigenvalue > weakest.Eigenvalue)
                .Select(d => d.Eigenvalue - weakest.Eigenvalue).DefaultIfEmpty(weakest.Eigenvalue).Min()) + Math.Log(MachineEpsilon)
            : Math.Log(Math.Abs(weakest.Projection)) + 0.5 * (Math.Log(l2) - Math.Log(total));
        double high = Math.Log(l2 + total + weakest.Eigenvalue);
        low = Math.Min(low, high) - 1.0;
        high += 1.0;

        (double Objective, double Slope, double Norm, double Residual) Evaluate(double offset)
        {
            double mu = offset - weakest.Eigenvalue;
            double squares = 0.0;
            double residual = unexplained;
            foreach (var (_, eigenvalue, projection) in directions)
            {
                if (projection == 0.0) continue;
                double denominator = eigenvalue - weakest.Eigenvalue + offset;
                double value = projection / denominator;
                squares += value * value;
                residual += value * value * mu * mu / eigenvalue;
            }

            double norm = 1.0 + squares;
            return (0.5 * residual / norm + 0.5 * l2 * squares, l2 - mu / norm - residual / (norm * norm), norm, residual);
        }

        double step = (high - low) / (ScanPoints - 1);
        int best = 0;
        double bestObjective = double.PositiveInfinity;
        for (int i = 0; i < ScanPoints; i++)
        {
            double objective = Evaluate(Math.Exp(low + i * step)).Objective;
            if (objective < bestObjective)
            {
                bestObjective = objective;
                best = i;
            }
        }

        // ||b|| falls as mu grows, so the objective falls while Slope is positive and rises while it is negative.
        double left = low + Math.Max(0, best - 1) * step;
        double right = low + Math.Min(ScanPoints - 1, best + 1) * step;
        for (int i = 0; i < maxIterations && right - left > Math.Max(tolerance, MachineEpsilon * Math.Max(1.0, Math.Abs(left))); i++)
        {
            double middle = 0.5 * (left + right);
            if (Evaluate(Math.Exp(middle)).Slope > 0.0)
            {
                left = middle;
            }
            else
            {
                right = middle;
            }
        }

        double solution = Math.Exp(0.5 * (left + right));
        double boundaryValue = 0.0;
        if (weakest.Projection == 0.0)
        {
            // At mu = -lambda_min the remaining coordinates are fixed. Adding squared length t in
            // the weakest eigenspace changes the residual to R + lambda_min * t and the denominator
            // to N + t. Minimize their ratio plus the penalty, then compare with the interior.
            var edge = Evaluate(0.0);
            double extra = Math.Max(0.0, Math.Sqrt(Math.Max(0.0,
                edge.Residual - weakest.Eigenvalue * edge.Norm) / l2) - edge.Norm);
            double objective = 0.5 * ((edge.Residual + weakest.Eigenvalue * extra) / (edge.Norm + extra)
                + l2 * (edge.Norm - 1.0 + extra));
            if (objective <= Evaluate(solution).Objective)
            {
                solution = 0.0;
                boundaryValue = Math.Sqrt(extra);
            }
        }

        foreach (var (axis, eigenvalue, projection) in directions)
        {
            double value = projection != 0.0 ? projection / (eigenvalue - weakest.Eigenvalue + solution)
                : ReferenceEquals(axis, weakest.Axis) ? boundaryValue : 0.0;
            var entries = axis.AsSpan();
            for (int j = 0; j < columns; j++)
            {
                coefficients[j] += value * entries[j];
            }
        }

        return coefficients;
    }

    /// <summary>The right singular vectors, one in each row, and the singular values.</summary>
    private static (Matrix<double> Axes, double[] SingularValues) SingularAxes(Matrix<double> design)
    {
        // The reduced SVD also handles a leading all-zero column after centering a constant feature.
        var (_, values, vectors) = Linalg.Svd(Tensor<double>.FromMatrix(design), fullMatrices: false);
        return (vectors.ToMatrix(), values.ToArray());
    }

    private static (Matrix<double> Axes, double[] SingularValues) EigenAxes(Matrix<double> design)
    {
        var decomposition = new EigenDecomposition<double>(design.Transpose().Multiply(design));
        return (decomposition.EigenVectors.Transpose(),
            decomposition.EigenValues.Select(value => Math.Sqrt(Math.Max(value, 0.0))).ToArray());
    }
}
