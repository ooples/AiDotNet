namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// The search of GOLEM (Ng et al. 2020): Adam on the Gaussian likelihood of a linear model with an L1 penalty and a penalty
/// on cycles. The likelihood depends on the data only through their second moments.
/// </summary>
internal sealed class GolemSolver
{
    private const double Beta1 = 0.9;
    private const double Beta2 = 0.999;

    private readonly double[] _moments;
    private readonly int _size;
    private readonly AcyclicityMeasure _acyclicity;
    private readonly double[] _squares;
    private readonly double[] _products;
    private readonly double[] _errors;
    private readonly double[] _gradient;
    private readonly double[] _work;
    private readonly double[] _inverse;

    /// <param name="moments">X'X of the centred data.</param>
    /// <param name="size">The number of variables.</param>
    public GolemSolver(double[] moments, int size)
    {
        _moments = moments;
        _size = size;
        _acyclicity = new AcyclicityMeasure(size);
        _squares = new double[moments.Length];
        _products = new double[moments.Length];
        _errors = new double[size];
        _gradient = new double[moments.Length];
        _work = new double[moments.Length];
        _inverse = new double[moments.Length];
    }

    /// <summary>The weight of the penalty on cycles.</summary>
    public double CyclePenalty { get; set; } = 5;

    /// <summary>The step size of Adam.</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>The penalty on cycles at the last weights that were evaluated.</summary>
    public double Acyclicity { get; private set; }

    /// <summary>
    /// Improves the weights, [source, target], for <paramref name="iterations"/> steps and returns the score there. Ends early
    /// when the score is not finite.
    /// </summary>
    public double Minimize(double[] weights, bool equalVariance, double sparsity, int iterations)
    {
        var first = new double[weights.Length];
        var second = new double[weights.Length];
        double power1 = 1, power2 = 1;
        for (int iteration = 0; iteration < iterations; iteration++)
        {
            double score = Score(weights, equalVariance, sparsity);
            if (double.IsNaN(score) || double.IsInfinity(score)) return score;
            power1 *= Beta1;
            power2 *= Beta2;
            double rate = LearningRate * Math.Sqrt(1 - power2) / (1 - power1);
            for (int k = 0; k < weights.Length; k++)
            {
                if (k % (_size + 1) == 0) continue;
                double gradient = _gradient[k];
                first[k] += (1 - Beta1) * (gradient - first[k]);
                second[k] += (1 - Beta2) * ((gradient * gradient) - second[k]);
                weights[k] -= rate * first[k] / (Math.Sqrt(second[k]) + 1e-8);
            }
        }

        return Score(weights, equalVariance, sparsity);
    }

    /// <summary>The score; leaves its gradient in the field.</summary>
    private double Score(double[] weights, bool equalVariance, double sparsity)
    {
        int d = _size;

        // X'(X - XB), and from it the residual sum of squares of each variable.
        Array.Copy(_moments, _products, _products.Length);
        for (int i = 0; i < d; i++)
        {
            for (int k = 0; k < d; k++)
            {
                double value = _moments[(i * d) + k];
                for (int j = 0; j < d; j++) _products[(i * d) + j] -= value * weights[(k * d) + j];
            }
        }

        Array.Clear(_errors, 0, d);
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                _errors[j] += ((i == j ? 1 : 0) - weights[(i * d) + j]) * _products[(i * d) + j];

        double total = 0, score = -InvertDifference(weights);
        for (int j = 0; j < d; j++) total += _errors[j];
        if (equalVariance) score += 0.5 * d * Math.Log(total);
        for (int j = 0; j < d; j++)
        {
            if (!equalVariance) score += 0.5 * Math.Log(_errors[j]);
            _errors[j] = equalVariance ? total / d : _errors[j];
        }

        for (int k = 0; k < weights.Length; k++) _squares[k] = weights[k] * weights[k];
        Acyclicity = _acyclicity.Compute(_squares);
        score += CyclePenalty * Acyclicity;
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                double weight = weights[(i * d) + j];
                score += sparsity * Math.Abs(weight);
                _gradient[(i * d) + j] = (-_products[(i * d) + j] / _errors[j]) + _inverse[(j * d) + i]
                    + (sparsity * Math.Sign(weight)) + (CyclePenalty * 2 * weight * _acyclicity.Slope(i, j));
            }
        }

        return score;
    }

    /// <summary>Writes the inverse of I - B and returns the logarithm of the absolute value of its determinant.</summary>
    private double InvertDifference(double[] weights)
    {
        int d = _size;
        Array.Clear(_inverse, 0, _inverse.Length);
        for (int k = 0; k < weights.Length; k++)
        {
            bool diagonal = k % (d + 1) == 0;
            _work[k] = (diagonal ? 1 : 0) - weights[k];
            if (diagonal) _inverse[k] = 1;
        }

        double logarithm = 0;
        for (int c = 0; c < d; c++)
        {
            int pivotRow = c;
            for (int r = c + 1; r < d; r++)
                if (Math.Abs(_work[(r * d) + c]) > Math.Abs(_work[(pivotRow * d) + c])) pivotRow = r;
            double pivot = _work[(pivotRow * d) + c];
            logarithm += Math.Log(Math.Abs(pivot));
            for (int k = 0; k < d; k++)
            {
                double work = _work[(pivotRow * d) + k], inverse = _inverse[(pivotRow * d) + k];
                _work[(pivotRow * d) + k] = _work[(c * d) + k];
                _inverse[(pivotRow * d) + k] = _inverse[(c * d) + k];
                _work[(c * d) + k] = work / pivot;
                _inverse[(c * d) + k] = inverse / pivot;
            }

            for (int r = 0; r < d; r++)
            {
                double factor = _work[(r * d) + c];
                if (r == c || factor == 0) continue;
                for (int k = 0; k < d; k++)
                {
                    _work[(r * d) + k] -= factor * _work[(c * d) + k];
                    _inverse[(r * d) + k] -= factor * _inverse[(c * d) + k];
                }
            }
        }

        return logarithm;
    }
}
