using AiDotNet.DecompositionMethods.MatrixDecomposition;

namespace AiDotNet.Regression;

/// <summary>
/// Total least squares with a squared L2 penalty: minimizes
/// <c>1/2 ||y - Xb||^2 / (1 + ||b||^2) + l2/2 ||b||^2</c> on centred data (Beck and Ben-Tal 2006, "On the solution of the
/// Tikhonov regularization of the total least squares problem", SIAM Journal on Optimization 17(1), 98-118).
/// </summary>
/// <remarks>
/// <para>
/// Every stationary point solves <c>(X'X + mu I) b = X'y</c> with <c>mu = l2 (1 + s) - r / (1 + s)</c>, where
/// <c>s = ||b||^2</c> and <c>r = ||y - Xb||^2</c>. So the search over b is a search over the one number mu. At the minimum
/// mu lies above minus the smallest eigenvalue of X'X, and it can be negative: total least squares subtracts from the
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
    private const int Bisections = 200;

    /// <param name="design">The centred features, one row per sample.</param>
    /// <param name="target">The centred targets.</param>
    /// <param name="l2">The weight of the squared L2 penalty; positive.</param>
    public static double[] Fit(Matrix<double> design, Vector<double> target, double l2)
    {
        int columns = design.Columns;
        double total = target.DotProduct(target);
        var coefficients = new double[columns];
        if (columns == 0 || total == 0.0)
        {
            return coefficients;
        }

        var svd = new SvdDecomposition<double>(design);
        var projections = design.Transpose().Multiply(target);
        double cutoff = Math.Max(design.Rows, columns) * MachineEpsilon;
        double largest = svd.S.Max();

        // At the spectral boundary a component orthogonal to X'y can improve the denominator.
        // Of those components only the one with the least residual cost per unit norm is needed.
        Vector<double>? boundaryAxis = null;
        double boundary = double.PositiveInfinity;
        var directions = new List<(Vector<double> Axis, double Eigenvalue, double Projection)>();
        for (int k = 0; k < Math.Min(svd.S.Length, svd.Vt.Rows); k++)
        {
            double singular = svd.S[k];
            if (singular <= cutoff * largest)
            {
                boundaryAxis = svd.Vt.GetRow(k);
                boundary = 0.0;
                continue;
            }

            var axis = svd.Vt.GetRow(k);
            double projection = axis.DotProduct(projections);
            if (Math.Abs(projection) > cutoff * singular * Math.Sqrt(total))
            {
                directions.Add((axis, singular * singular, projection));
            }
            else if (singular * singular < boundary)
            {
                boundaryAxis = axis;
                boundary = singular * singular;
            }
        }

        // A thin SVD of a wide matrix omits its null space. Project the best-conditioned
        // coordinate vector off the row space to get one unit direction in that space.
        if (boundary > 0.0 && svd.S.Length < columns)
        {
            int index = Enumerable.Range(0, columns)
                .OrderBy(j => Enumerable.Range(0, svd.S.Length).Sum(k => svd.Vt[k, j] * svd.Vt[k, j])).First();
            var axis = new double[columns];
            axis[index] = 1.0;
            for (int k = 0; k < svd.S.Length; k++)
                for (int j = 0; j < columns; j++) axis[j] -= svd.Vt[k, index] * svd.Vt[k, j];
            double norm = Math.Sqrt(axis.Sum(v => v * v));
            boundaryAxis = new Vector<double>(axis.Select(v => v / norm));
            boundary = 0.0;
        }

        if (boundaryAxis is not null && directions.All(d => d.Eigenvalue > boundary))
        {
            // At mu = -boundary, the other coefficients are determined. Adding squared norm t
            // along this axis adds boundary*t to the residual. Minimize that scalar ratio exactly.
            double remaining = total - boundary;
            double norm = 1.0;
            foreach (var (_, eigenvalue, projection) in directions)
            {
                double value = projection / (eigenvalue - boundary);
                remaining -= projection * value;
                norm += value * value;
            }
            double extra = Math.Sqrt(Math.Max(0.0, remaining) / l2) - norm;
            if (extra > 0.0)
            {
                for (int j = 0; j < columns; j++) coefficients[j] = Math.Sqrt(extra) * boundaryAxis[j];
                foreach (var (axis, eigenvalue, projection) in directions)
                {
                    double value = projection / (eigenvalue - boundary);
                    for (int j = 0; j < columns; j++) coefficients[j] += value * axis[j];
                }
                return coefficients;
            }
        }

        if (directions.Count == 0)
        {
            return coefficients;
        }

        // The part of the target outside the span of the features.
        double unexplained = Math.Max(0.0, total - directions.Sum(d => d.Projection * d.Projection / d.Eigenvalue));
        var weakest = directions.OrderBy(d => d.Eigenvalue).First();

        // offset = mu + smallest eigenvalue. The best b is no worse than b = 0, so l2 ||b||^2 <= ||y||^2, which bounds the
        // offset from both sides.
        double low = Math.Log(Math.Abs(weakest.Projection)) + 0.5 * (Math.Log(l2) - Math.Log(total));
        double high = Math.Log(l2 + total + weakest.Eigenvalue);
        low = Math.Min(low, high) - 1.0;
        high += 1.0;

        (double Objective, double Slope) Evaluate(double logOffset)
        {
            double offset = Math.Exp(logOffset);
            double mu = offset - weakest.Eigenvalue;
            double squares = 0.0;
            double residual = unexplained;
            foreach (var (_, eigenvalue, projection) in directions)
            {
                double denominator = eigenvalue - weakest.Eigenvalue + offset;
                double value = projection / denominator;
                squares += value * value;
                residual += value * value * mu * mu / eigenvalue;
            }

            double norm = 1.0 + squares;
            return (0.5 * residual / norm + 0.5 * l2 * squares, l2 - mu / norm - residual / (norm * norm));
        }

        double step = (high - low) / (ScanPoints - 1);
        int best = 0;
        double bestObjective = double.PositiveInfinity;
        for (int i = 0; i < ScanPoints; i++)
        {
            double objective = Evaluate(low + i * step).Objective;
            if (objective < bestObjective)
            {
                bestObjective = objective;
                best = i;
            }
        }

        // ||b|| falls as mu grows, so the objective falls while Slope is positive and rises while it is negative.
        double left = low + Math.Max(0, best - 1) * step;
        double right = low + Math.Min(ScanPoints - 1, best + 1) * step;
        for (int i = 0; i < Bisections && right - left > MachineEpsilon * Math.Max(1.0, Math.Abs(left)); i++)
        {
            double middle = 0.5 * (left + right);
            if (Evaluate(middle).Slope > 0.0)
            {
                left = middle;
            }
            else
            {
                right = middle;
            }
        }

        double solution = Math.Exp(0.5 * (left + right));
        foreach (var (axis, eigenvalue, projection) in directions)
        {
            double value = projection / (eigenvalue - weakest.Eigenvalue + solution);
            for (int j = 0; j < columns; j++)
            {
                coefficients[j] += value * axis[j];
            }
        }

        return coefficients;
    }
}
