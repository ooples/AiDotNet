namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// NOTEARS with functions that are sums of fixed functions of one variable each: the variable itself (Zheng et al. 2018)
/// or its first basis functions of a Sobolev space (Zheng et al. 2020). The least-squares loss then depends on the data
/// only through their second moments.
/// </summary>
internal sealed class NotearsAdditiveModel : NotearsModel
{
    private readonly int _perVariable;
    private readonly int _inputs;
    private readonly int _half;
    private readonly bool _linear;

    /// <summary>Mean products of the inputs with each other and with the variables.</summary>
    private readonly double[] _gram;
    private readonly double[] _cross;
    private readonly double _constant;

    private readonly string _loss;
    private readonly double[] _x;
    private readonly int _samples;

    /// <param name="x">The data, one sample after the other.</param>
    /// <param name="samples">The number of samples.</param>
    /// <param name="variables">The number of variables.</param>
    /// <param name="basisFunctions">The number of basis functions per variable, or null for the variable itself.</param>
    /// <param name="loss">"l2", "logistic" or "poisson"; the last two only without basis functions.</param>
    public NotearsAdditiveModel(double[] x, int samples, int variables, int? basisFunctions, string loss = "l2")
        : base(variables, 2 * variables * variables * (basisFunctions ?? 1))
    {
        _x = x;
        _samples = samples;
        _loss = loss;
        _linear = basisFunctions is null;
        _perVariable = basisFunctions ?? 1;
        _inputs = variables * _perVariable;
        _half = variables * _inputs;
        _gram = new double[_inputs * _inputs];
        _cross = new double[_inputs * variables];
        for (int p = 0; p < Parameters.Length; p++)
        {
            int position = p % _half;
            Lower[p] = 0;
            if (position % _inputs / _perVariable == position / _inputs) Upper[p] = 0;
        }

        if (loss != "l2") return;
        var row = new double[_inputs];
        for (int s = 0; s < samples; s++)
        {
            for (int i = 0; i < variables; i++)
            {
                double value = x[(s * variables) + i];
                for (int k = 0; k < _perVariable; k++)
                {
                    double width = 2.0 / ((2 * k) + 1) / Math.PI;
                    row[(i * _perVariable) + k] = _linear ? value : width * Math.Sin(value / width);
                }

                _constant += 0.5 * value * value / samples;
            }

            for (int a = 0; a < _inputs; a++)
            {
                double share = row[a] / samples;
                for (int b = 0; b < _inputs; b++) _gram[(a * _inputs) + b] += share * row[b];
                for (int j = 0; j < variables; j++) _cross[(a * variables) + j] += share * x[(s * variables) + j];
            }
        }
    }

    protected override bool RestartsForNewPenalty => _linear;

    /// <summary>The weight of input <paramref name="input"/> in the function of variable <paramref name="target"/>.</summary>
    private double Weight(double[] x, int target, int input)
        => x[(target * _inputs) + input] - x[_half + (target * _inputs) + input];

    /// <summary>The weights of a model without basis functions, [source, target].</summary>
    public double[] LinearWeights()
    {
        var weights = new double[Variables * Variables];
        for (int i = 0; i < Variables; i++)
            for (int j = 0; j < Variables; j++) weights[(i * Variables) + j] = Weight(Parameters, j, i);
        return weights;
    }

    /// <summary>The norms of the weights from each variable to each other, [source, target].</summary>
    public double[] WeightNorms()
    {
        var norms = new double[Variables * Variables];
        WriteStrengths(Parameters, norms);
        for (int k = 0; k < norms.Length; k++) norms[k] = Math.Sqrt(norms[k]);
        return norms;
    }

    protected override double LossAndGradient(double[] x, double[] gradient)
    {
        double total = 0;
        var weights = new double[_inputs];
        var slope = new double[_inputs];
        for (int j = 0; j < Variables; j++)
        {
            for (int a = 0; a < _inputs; a++) weights[a] = Weight(x, j, a);
            total += _loss == "l2" ? LeastSquares(j, weights, slope) : Likelihood(j, weights, slope);
            for (int a = 0; a < _inputs; a++)
            {
                int p = (j * _inputs) + a;
                total += Lambda1 * (x[p] + x[_half + p]);
                gradient[p] += slope[a] + Lambda1;
                gradient[_half + p] += Lambda1 - slope[a];
            }
        }

        return total + _constant;
    }

    protected override void WriteStrengths(double[] x, double[] strengths)
    {
        Array.Clear(strengths, 0, strengths.Length);
        for (int j = 0; j < Variables; j++)
        {
            for (int a = 0; a < _inputs; a++)
            {
                double weight = Weight(x, j, a);
                strengths[(a / _perVariable * Variables) + j] += weight * weight;
            }
        }
    }

    protected override void AddStrengthGradient(double[] x, double[] factors, double[] gradient)
    {
        for (int j = 0; j < Variables; j++)
        {
            for (int a = 0; a < _inputs; a++)
            {
                double slope = factors[(a / _perVariable * Variables) + j] * Weight(x, j, a);
                gradient[(j * _inputs) + a] += slope;
                gradient[_half + (j * _inputs) + a] -= slope;
            }
        }
    }

    /// <summary>
    /// The least-squares loss of one function without its constant, and its gradient. The L2 penalty is on the values of the
    /// function, not on its weights; the linear model has none.
    /// </summary>
    private double LeastSquares(int target, double[] weights, double[] slope)
    {
        double ridge = _linear ? 1 : 1 + Lambda2;
        for (int a = 0; a < _inputs; a++) slope[a] = 0;
        for (int b = 0; b < _inputs; b++)
        {
            double weight = weights[b];
            if (weight == 0) continue;
            for (int a = 0; a < _inputs; a++) slope[a] += weight * _gram[(b * _inputs) + a];
        }

        double total = 0;
        for (int a = 0; a < _inputs; a++)
        {
            double cross = _cross[(a * Variables) + target];
            total += weights[a] * ((0.5 * ridge * slope[a]) - cross);
            slope[a] = (ridge * slope[a]) - cross;
        }

        return total;
    }

    /// <summary>The logistic or Poisson loss of one linear function, and its gradient.</summary>
    private double Likelihood(int target, double[] weights, double[] slope)
    {
        Array.Clear(slope, 0, slope.Length);
        double total = 0;
        for (int s = 0; s < _samples; s++)
        {
            double value = 0, actual = _x[(s * Variables) + target];
            for (int i = 0; i < Variables; i++) value += weights[i] * _x[(s * Variables) + i];
            double mean, normalizer;
            if (_loss == "poisson")
            {
                mean = normalizer = Math.Exp(value);
            }
            else
            {
                mean = 1 / (1 + Math.Exp(-value));
                normalizer = Math.Max(value, 0) + Math.Log(1 + Math.Exp(-Math.Abs(value)));
            }

            total += (normalizer - (actual * value)) / _samples;
            double share = (mean - actual) / _samples;
            for (int i = 0; i < Variables; i++) slope[i] += share * _x[(s * Variables) + i];
        }

        return total;
    }
}
