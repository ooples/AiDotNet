namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// The search of the NOTEARS family (Zheng et al. 2018, 2020): it minimizes a loss over the parameters of one function per
/// variable while an augmented Lagrangian drives h(A) = tr(exp(A)) - d to zero, where A[i, j] is the sum of the squares of
/// the weights through which variable i enters the function of variable j. Every such weight is the difference of two
/// parameters that are bounded below by zero, which makes the L1 penalty smooth.
/// </summary>
internal abstract class NotearsModel
{
    private const double PenaltyGrowth = 10;
    private const double SufficientDecrease = 0.25;

    private readonly double[] _strengths;
    private readonly double[] _factors;
    private readonly AcyclicityMeasure _acyclicity;

    protected NotearsModel(int variables, int parameters)
    {
        Variables = variables;
        Parameters = new double[parameters];
        Lower = Enumerable.Repeat(double.NegativeInfinity, parameters).ToArray();
        Upper = Enumerable.Repeat(double.PositiveInfinity, parameters).ToArray();
        _strengths = new double[variables * variables];
        _factors = new double[_strengths.Length];
        _acyclicity = new AcyclicityMeasure(variables);
    }

    /// <summary>The weight of the L1 penalty.</summary>
    public double Lambda1 { get; set; } = 0.01;

    /// <summary>The weight of the L2 penalty.</summary>
    public double Lambda2 { get; set; } = 0.01;

    /// <summary>The largest number of updates of the Lagrange multiplier.</summary>
    public int MaxIterations { get; set; } = 100;

    /// <summary>The search ends when h is at most this.</summary>
    public double Tolerance { get; set; } = 1e-8;

    /// <summary>The search ends when the penalty on h reaches this.</summary>
    public double MaxPenalty { get; set; } = 1e16;

    /// <summary>The parameters: the start values before <see cref="Solve"/>, the result after it.</summary>
    public double[] Parameters { get; }

    /// <summary>The number of updates of the Lagrange multiplier made.</summary>
    public int Iterations { get; private set; }

    /// <summary>h at the result.</summary>
    public double Acyclicity { get; private set; }

    /// <summary>The loss with the L1 and L2 penalties at the result.</summary>
    public double Loss { get; private set; }

    protected int Variables { get; }

    /// <summary>The lower bounds of the parameters.</summary>
    protected double[] Lower { get; }

    /// <summary>The upper bounds of the parameters.</summary>
    protected double[] Upper { get; }

    /// <summary>Whether the search begins again from the same parameters when it raises the penalty.</summary>
    protected virtual bool RestartsForNewPenalty => false;

    /// <summary>The <see cref="Models.Options.CausalDiscoveryOptions.MaxPenalty"/> of a method of this family.</summary>
    public static double MaxPenaltyOf(Models.Options.CausalDiscoveryOptions? options)
    {
        double penalty = options?.MaxPenalty ?? 1e16;
        if (!(penalty > 1) || double.IsInfinity(penalty))
            throw new ArgumentException($"MaxPenalty must be finite and above 1, the first penalty; got {penalty}.", nameof(options));
        return penalty;
    }

    /// <summary>The weight of the L2 penalty of a method of this family, 0.01 unless the option is set.</summary>
    public static double RidgeOf(double? option, string name)
    {
        double weight = option ?? 0.01;
        if (!(weight >= 0) || double.IsInfinity(weight))
            throw new ArgumentException($"{name} must be finite and not negative; got {weight}.", name);
        return weight;
    }

    /// <summary>Runs the search from <see cref="Parameters"/>.</summary>
    public void Solve()
    {
        double penalty = 1, multiplier = 0, h = double.PositiveInfinity;
        var minimizer = new LbfgsbMinimizer((x, gradient) => Lagrangian(x, gradient, penalty, multiplier), Lower, Upper);
        for (Iterations = 0; Iterations < MaxIterations && penalty < MaxPenalty && h > Tolerance; Iterations++)
        {
            var start = (double[])Parameters.Clone();
            double reached = h;
            while (penalty < MaxPenalty)
            {
                if (RestartsForNewPenalty) Array.Copy(start, Parameters, start.Length);
                minimizer.Minimize(Parameters);
                WriteStrengths(Parameters, _strengths);
                reached = _acyclicity.Compute(_strengths);
                if (reached <= SufficientDecrease * h) break;
                penalty *= PenaltyGrowth;
            }

            multiplier += penalty * reached;
            h = reached;
        }

        Acyclicity = h;
        Loss = LossAndGradient(Parameters, new double[Parameters.Length]);
    }

    /// <summary>The value that <see cref="Solve"/> minimizes; writes the gradient.</summary>
    internal double Lagrangian(double[] x, double[] gradient, double penalty, double multiplier)
    {
        Array.Clear(gradient, 0, gradient.Length);
        double loss = LossAndGradient(x, gradient);
        WriteStrengths(x, _strengths);
        double h = _acyclicity.Compute(_strengths);
        double factor = 2 * ((penalty * h) + multiplier);
        for (int i = 0; i < Variables; i++)
        {
            for (int j = 0; j < Variables; j++)
                _factors[(i * Variables) + j] = factor * _acyclicity.Slope(i, j);
        }

        AddStrengthGradient(x, _factors, gradient);
        return loss + (0.5 * penalty * h * h) + (multiplier * h);
    }

    /// <summary>The loss with its penalties; adds its gradient.</summary>
    protected abstract double LossAndGradient(double[] x, double[] gradient);

    /// <summary>Writes A.</summary>
    protected abstract void WriteStrengths(double[] x, double[] strengths);

    /// <summary>
    /// Adds <paramref name="factors"/>[i, j] times every weight from variable i to variable j to the gradient of that weight.
    /// </summary>
    protected abstract void AddStrengthGradient(double[] x, double[] factors, double[] gradient);
}
