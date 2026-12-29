namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// The optimization of <c>dagma.linear.DagmaLinear.fit</c>, step for step: Adam on mu (score + lambda1 ||W||_1) + h with
/// h = -log det(sI - W o W) + d log s, for a mu that shrinks from stage to stage.
/// </summary>
internal sealed class DagmaLinearSolver
{
    private const int Stages = 5;
    private const int WarmIterations = 30000;
    private const int FinalIterations = 60000;
    private const int Checkpoint = 1000;
    private const double MuFactor = 0.1;
    private const double Beta1 = 0.99;
    private const double Beta2 = 0.999;
    private const double Tolerance = 1e-6;
    private const double SmallestLearningRate = 1e-16;

    private readonly double[] _x;
    private readonly int _samples;
    private readonly int _count;
    private readonly bool _logistic;
    private readonly double[] _covariance;
    private readonly double[] _residual;
    private readonly double[] _score;
    private readonly double[] _inverse;
    private readonly double[] _work;

    /// <param name="x">Row-major [samples x variables], centred for the least-squares loss.</param>
    /// <param name="samples">Number of samples.</param>
    /// <param name="variables">Number of variables.</param>
    /// <param name="logistic">The logistic loss for 0/1 data instead of least squares.</param>
    public DagmaLinearSolver(double[] x, int samples, int variables, bool logistic)
    {
        _x = x;
        _samples = samples;
        _count = variables;
        _logistic = logistic;
        _score = new double[variables * variables];
        _inverse = new double[variables * variables];
        _work = new double[variables * variables];
        _residual = logistic ? new double[samples * variables] : Array.Empty<double>();
        _covariance = new double[variables * variables];
        for (int s = 0; s < samples; s++)
            for (int i = 0; i < variables; i++)
                for (int j = 0; j < variables; j++)
                    _covariance[(i * variables) + j] += x[(s * variables) + i] * x[(s * variables) + j] / samples;
    }

    public double Lambda1 { get; set; } = 0.03;

    public double LearningRate { get; set; } = 0.0003;

    /// <summary>Caps the steps of every stage.</summary>
    public int? MaxIterations { get; set; }

    /// <summary>Edges whose weight is rewarded with lambda1 instead of penalized.</summary>
    public IEnumerable<(int From, int To)> Included { get; set; } = Array.Empty<(int, int)>();

    /// <summary>Edges whose weight stays 0.</summary>
    public IEnumerable<(int From, int To)> Excluded { get; set; } = Array.Empty<(int, int)>();

    public int Iterations { get; private set; }

    /// <summary>h of the solution for s = 1.</summary>
    public double Acyclicity { get; private set; }

    /// <summary>The score plus lambda1 ||W||_1 of the solution.</summary>
    public double Loss { get; private set; }

    /// <summary>Returns the weights [from * variables + to] before thresholding.</summary>
    public double[] Solve()
    {
        if (!Finite(Lambda1) || Lambda1 < 0)
            throw new ArgumentOutOfRangeException(nameof(Lambda1), "The penalty must be finite and nonnegative.");
        if (!Finite(LearningRate) || LearningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(LearningRate), "The learning rate must be finite and positive.");
        if (_covariance.Any(value => !Finite(value)))
            throw new InvalidOperationException("DAGMA Linear covariance overflowed. Rescale the input features.");

        int size = _count * _count;
        var penalty = Enumerable.Repeat(Lambda1, size).ToArray();
        foreach (var (from, to) in Included) penalty[(from * _count) + to] = -Lambda1;
        var fixedToZero = new bool[size];
        foreach (var (from, to) in Excluded) fixedToZero[(from * _count) + to] = true;

        var weights = new double[size];
        double mu = 1;
        for (int stage = 0; stage < Stages; stage++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            int iterations = stage < Stages - 1 ? WarmIterations : FinalIterations;
            if (MaxIterations is { } cap) iterations = Math.Min(iterations, cap);
            double s = 1 - (0.1 * stage), rate = LearningRate;
            while (true)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                var candidate = (double[])weights.Clone();
                if (Minimize(candidate, penalty, fixedToZero, mu, s, rate, iterations))
                {
                    weights = candidate;
                    break;
                }

                rate *= 0.5;
                if (rate <= SmallestLearningRate)
                    throw new InvalidOperationException(
                        $"DAGMA Linear could not stay in the domain at stage {stage + 1}. Use a smaller LearningRate, or rescale the input features.");
                s += 0.1;
            }

            mu *= MuFactor;
        }

        for (int k = 0; k < size; k++)
            if (fixedToZero[k]) weights[k] = 0;
        Acyclicity = InvertDomainMatrix(weights, 1) is { } logDeterminant ? -logDeterminant : double.PositiveInfinity;
        Loss = Score(weights) + (Lambda1 * weights.Sum(w => Math.Abs(w)));
        if (!Finite(Loss) || !Finite(Acyclicity))
            throw new InvalidOperationException("DAGMA Linear produced a non-finite loss or acyclicity measure.");
        return weights;
    }

    private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>One stage, changing <paramref name="w"/>. False when it must start again with a larger s and a smaller
    /// learning rate.</summary>
    private bool Minimize(double[] w, double[] penalty, bool[] fixedToZero, double mu, double s, double rate, int iterations)
    {
        var first = new double[w.Length];
        var second = new double[w.Length];
        var step = new double[w.Length];
        double previous = 1e16;
        double power1 = 1, power2 = 1;
        for (int iteration = 1; iteration <= iterations; iteration++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            while (!InsideDomain(w, s))
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                if (iteration == 1 || s <= 0.9) return false;
                for (int k = 0; k < w.Length; k++) w[k] += rate * step[k];
                rate *= 0.5;
                if (rate <= SmallestLearningRate) return InsideDomain(w, s);
                for (int k = 0; k < w.Length; k++) w[k] -= rate * step[k];
            }

            Iterations++;
            ScoreGradient(w);
            power1 *= Beta1;
            power2 *= Beta2;
            for (int i = 0; i < _count; i++)
            {
                for (int j = 0; j < _count; j++)
                {
                    int k = (i * _count) + j;
                    double gradient = (mu * _score[k]) + (mu * penalty[k] * Math.Sign(w[k]))
                        + (2 * w[k] * _inverse[(j * _count) + i]);
                    first[k] = (first[k] * Beta1) + ((1 - Beta1) * gradient);
                    second[k] = (second[k] * Beta2) + ((1 - Beta2) * gradient * gradient);
                    step[k] = first[k] / (1 - power1) / (Math.Sqrt(second[k] / (1 - power2)) + 1e-8);
                    w[k] = fixedToZero[k] ? 0 : w[k] - (rate * step[k]);
                    if (!Finite(w[k]) || !Finite(second[k]))
                        throw new InvalidOperationException("DAGMA Linear produced a non-finite Adam update. Rescale the input features.");
                }
            }

            if (iteration % Checkpoint != 0 && iteration != iterations) continue;
            double objective = mu * (Score(w) + (Lambda1 * w.Sum(v => Math.Abs(v)))) + (_count * Math.Log(s))
                - (InvertDomainMatrix(w, s) ?? double.NegativeInfinity);
            if (Math.Abs((previous - objective) / previous) <= Tolerance) break;
            previous = objective;
        }

        // The last update has no next iteration to check it.
        return InsideDomain(w, s);
    }

    /// <summary>Whether sI - W o W has an inverse without negative entries, which it leaves in the inverse field.</summary>
    private bool InsideDomain(double[] w, double s)
    {
        if (InvertDomainMatrix(w, s) is null) return false;
        foreach (double value in _inverse)
            if (!Finite(value) || value + 1e-16 < 0) return false;
        return true;
    }

    /// <summary>The logarithm of |det(sI - W o W)|, or null when it is singular. Leaves the inverse in its field.</summary>
    private double? InvertDomainMatrix(double[] w, double s)
    {
        int d = _count;
        Array.Clear(_inverse, 0, _inverse.Length);
        for (int k = 0; k < w.Length; k++) _work[k] = -w[k] * w[k];
        for (int i = 0; i < d; i++)
        {
            _work[(i * d) + i] += s;
            _inverse[(i * d) + i] = 1;
        }

        // Gauss-Jordan elimination with partial pivoting.
        double logDeterminant = 0;
        for (int c = 0; c < d; c++)
        {
            int pivotRow = c;
            for (int r = c + 1; r < d; r++)
                if (Math.Abs(_work[(r * d) + c]) > Math.Abs(_work[(pivotRow * d) + c])) pivotRow = r;
            double pivot = _work[(pivotRow * d) + c];
            if (pivot == 0 || !Finite(pivot)) return null;
            logDeterminant += Math.Log(Math.Abs(pivot));
            for (int k = 0; k < d; k++)
            {
                (_work[(c * d) + k], _work[(pivotRow * d) + k]) = (_work[(pivotRow * d) + k], _work[(c * d) + k]);
                (_inverse[(c * d) + k], _inverse[(pivotRow * d) + k]) = (_inverse[(pivotRow * d) + k], _inverse[(c * d) + k]);
            }

            for (int k = 0; k < d; k++)
            {
                _work[(c * d) + k] /= pivot;
                _inverse[(c * d) + k] /= pivot;
            }

            for (int r = 0; r < d; r++)
            {
                double factor = _work[(r * d) + c];
                if (r == c || factor == 0) continue;
                for (int k = c; k < d; k++) _work[(r * d) + k] -= factor * _work[(c * d) + k];
                for (int k = 0; k < d; k++) _inverse[(r * d) + k] -= factor * _inverse[(c * d) + k];
            }
        }

        return logDeterminant;
    }

    private double Score(double[] w)
    {
        int d = _count;
        double total = 0;
        if (_logistic)
        {
            Predict(w);
            for (int k = 0; k < _x.Length; k++)
            {
                double r = _residual[k];
                total += Math.Max(r, 0) + Math.Log(1 + Math.Exp(-Math.Abs(r))) - (_x[k] * r);
            }

            return total / _samples;
        }

        // 1/2 trace((I - W)' C (I - W)), with -C (I - W) from the gradient.
        ScoreGradient(w);
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                total -= ((i == j ? 1 : 0) - w[(i * d) + j]) * _score[(i * d) + j];
        return 0.5 * total;
    }

    private void ScoreGradient(double[] w)
    {
        int d = _count;
        for (int k = 0; k < _score.Length; k++) _score[k] = -_covariance[k];
        if (!_logistic)
        {
            for (int i = 0; i < d; i++)
            {
                for (int m = 0; m < d; m++)
                {
                    double value = _covariance[(i * d) + m];
                    for (int j = 0; j < d; j++) _score[(i * d) + j] += value * w[(m * d) + j];
                }
            }

            return;
        }

        Predict(w);
        for (int k = 0; k < _residual.Length; k++) _residual[k] = 1 / (1 + Math.Exp(-_residual[k])) / _samples;
        for (int s = 0; s < _samples; s++)
        {
            for (int i = 0; i < d; i++)
            {
                double value = _x[(s * d) + i];
                for (int j = 0; j < d; j++) _score[(i * d) + j] += value * _residual[(s * d) + j];
            }
        }
    }

    private void Predict(double[] w)
    {
        int d = _count;
        Array.Clear(_residual, 0, _residual.Length);
        for (int s = 0; s < _samples; s++)
        {
            for (int i = 0; i < d; i++)
            {
                double value = _x[(s * d) + i];
                for (int j = 0; j < d; j++) _residual[(s * d) + j] += value * w[(i * d) + j];
            }
        }
    }
}
