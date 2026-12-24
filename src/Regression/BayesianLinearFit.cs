using AiDotNet.Factories;

namespace AiDotNet.Regression;

/// <summary>
/// The posterior of a linear model with a Gaussian prior, <c>b ~ N(0, 1/prior)</c> and <c>y ~ N(b0 + X b, 1/noise)</c>, with
/// the two precisions estimated from the data where they are not given.
/// </summary>
/// <remarks>
/// <para>
/// This is the algorithm of scikit-learn's <c>BayesianRidge</c> (Tipping 2001, appendix A, with MacKay's 1992 updates),
/// including its starting values, its order of updates and its Gamma(1e-6, 1e-6) priors on both precisions. The
/// intercept has a flat prior, so it is not shrunk.
/// </para>
/// </remarks>
internal sealed class BayesianLinearFit
{
    // scikit-learn's alpha_1, alpha_2, lambda_1 and lambda_2.
    private const double GammaPrior = 1e-6;
    private const double MachineEpsilon = 2.220446049250313e-16;

    private BayesianLinearFit(double[] coefficients, double intercept, double[] means, Matrix<double> covariance,
        double priorPrecision, double noisePrecision, int iterations, bool converged)
    {
        Coefficients = coefficients;
        Intercept = intercept;
        Means = means;
        Covariance = covariance;
        PriorPrecision = priorPrecision;
        NoisePrecision = noisePrecision;
        Iterations = iterations;
        Converged = converged;
    }

    public double[] Coefficients { get; }

    public double Intercept { get; }

    /// <summary>The (weighted) feature means the covariance is relative to; zeros without an intercept.</summary>
    public double[] Means { get; }

    public Matrix<double> Covariance { get; }

    public double PriorPrecision { get; }

    public double NoisePrecision { get; }

    public int Iterations { get; }

    public bool Converged { get; }

    /// <param name="priorPrecision">The precision of the coefficients' prior, or null to estimate it.</param>
    /// <param name="noisePrecision">The precision of the noise, or null to estimate it.</param>
    /// <param name="decomposition">How to invert ordinary full-rank systems. A poorly scaled or rank-deficient
    /// design uses the singular basis directly to preserve the prior.</param>
    public static BayesianLinearFit Fit<T>(Matrix<T> x, Vector<T> y, bool fitIntercept, Vector<T>? weights,
        double? priorPrecision, double? noisePrecision, int maxIterations, double tolerance, MatrixDecompositionType decomposition)
    {
        var (design, target, means, targetMean, rowWeights) = PenalizedLeastSquares.Prepare(x, y, fitIntercept, weights);
        int rows = x.Rows, columns = x.Columns;
        double total = rowWeights?.Sum() ?? rows;
        double noise = noisePrecision ?? 1.0 / (Variance(y, rowWeights, total) + MachineEpsilon);
        double prior = priorPrecision ?? 1.0;

        var matrix = RegressionEngineOps2.FromRowMajor(new Vector<double>(design), rows, columns);
        var transposed = matrix.Transpose();
        var targets = new Vector<double>(target);
        var projected = transposed.Multiply(targets);

        // The right singular vectors and squared singular values of the design. A tall one goes through its triangular QR
        // factor, which has the same ones. X'X would lose the small singular values of badly scaled features.
        var factor = Tensor<double>.FromMatrix(matrix);
        if (rows > columns) factor = AiDotNet.Helpers.LinalgDispatch<double>.QR(factor).R;
        var (_, singular, right) = AiDotNet.Helpers.LinalgDispatch<double>.Svd(factor, fullMatrices: false);
        double[] singularValues = singular.ToArray();
        double cutoff = Math.Max(rows, columns) * MachineEpsilon * singularValues.DefaultIfEmpty().Max();
        double[] squares = singularValues.Select(value => value > cutoff ? value * value : 0.0).ToArray();
        var basis = right.ToMatrix();
        var basisTransposed = basis.Transpose();
        double[] rotated = basis.Multiply(projected).ToArray();

        // (X'X + ratio I)^-1 X'y. X'y vanishes in the nullspace. Suppress roundoff there before
        // division by a possibly tiny ratio can make equal columns acquire different coefficients.
        Vector<double> Mean()
        {
            double ratio = prior / noise;
            return basisTransposed.Multiply(
                new Vector<double>(rotated.Select((value, i) => squares[i] == 0.0 ? 0.0 : value / (squares[i] + ratio)).ToArray()));
        }

        double[]? previous = null;
        int iteration = 0;
        bool converged = false;
        while (iteration < maxIterations && !converged)
        {
            iteration++;
            var mean = Mean();
            double[] coefficients = mean.ToArray();
            double errors = matrix.Multiply(mean).ToArray().Zip(target, (fitted, wanted) => (wanted - fitted) * (wanted - fitted)).Sum();
            double effective = squares.Sum(square => noise * square / (prior + (noise * square)));
            if (priorPrecision is null)
                prior = (effective + (2 * GammaPrior)) / (coefficients.Sum(value => value * value) + (2 * GammaPrior));
            if (noisePrecision is null)
            {
                // With fractional weights the effective degrees of freedom can exceed the total weight.
                // In that case take an EM step, including posterior uncertainty in the expected residual.
                double candidate = (total - effective + (2 * GammaPrior)) / (errors + (2 * GammaPrior));
                noise = candidate > 0.0 && !double.IsInfinity(candidate)
                    ? candidate
                    : (total + (2 * GammaPrior)) / (errors + effective / noise + (2 * GammaPrior));
                if (!(noise > 0.0) || double.IsInfinity(noise))
                    throw new InvalidOperationException("The estimated noise precision must be positive and finite.");
            }
            converged = previous is not null
                && previous.Zip(coefficients, (before, now) => Math.Abs(before - now)).Sum() < tolerance;
            previous = coefficients;
        }

        double[] result = Mean().ToArray();
        Matrix<double> covariance;
        double largest = squares.Length == 0 ? 0.0 : squares.Max();
        if (squares.Length == columns && columns > 0 && squares.Min() > MachineEpsilon * largest
            && prior > Math.Sqrt(MachineEpsilon) * noise * largest)
        {
            var precision = RegressionEngineOps2.AddDiagonal(transposed.Multiply(matrix).Multiply(noise), prior);
            covariance = MatrixHelper<double>.InvertUsingDecomposition(
                MatrixDecompositionFactory.CreateDecomposition(precision, decomposition));
        }
        else
        {
            // In the singular basis a large eigenvalue cannot erase the prior on another axis.
            var variances = new Vector<double>(squares.Select(square => 1.0 / (prior + noise * square)).ToArray());
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            var scaled = engine.TensorMultiply(right, engine.TensorBroadcastTo(
                new Tensor<double>(new[] { basis.Rows, 1 }, variances), new[] { basis.Rows, columns }));
            covariance = basisTransposed.Multiply(scaled.ToMatrix());
            if (basis.Rows < columns)
            {
                // Reduced V' omits part of the nullspace on wide designs. Its projector is I - V V'.
                var omitted = RegressionEngineOps2.AddDiagonal(basisTransposed.Multiply(basis).Multiply(-1.0), 1.0);
                covariance = engine.MatrixAdd(covariance, omitted.Multiply(1.0 / prior));
            }
        }
        double intercept = fitIntercept ? targetMean - means.Zip(result, (mean, value) => mean * value).Sum() : 0.0;
        return new BayesianLinearFit(result, intercept, means, covariance, prior, noise, iteration, converged);
    }

    // The targets' variance about their mean, whether or not the model has an intercept, as in scikit-learn.
    private static double Variance<T>(Vector<T> y, double[]? weights, double total)
    {
        double[] values = y.AsTensor().Cast<double>().ToArray();
        double Weight(int i) => weights is null ? 1.0 : weights[i];
        double mean = values.Select((value, i) => Weight(i) * value).Sum() / total;
        return values.Select((value, i) => Weight(i) * (value - mean) * (value - mean)).Sum() / total;
    }
}
