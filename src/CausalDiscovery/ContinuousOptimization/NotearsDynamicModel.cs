using AiDotNet.CausalDiscovery.TimeSeries;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// The least-squares model of DYNOTEARS (Pamfil et al. 2020): every variable is a weighted sum of the other variables at the
/// same time and of all variables at the last times. The loss needs only the second moments of these inputs.
/// </summary>
internal sealed class NotearsDynamicModel : NotearsModel
{
    private readonly int _inputs;
    private readonly int _half;
    private readonly double[] _moments;
    private readonly double[] _residual;

    /// <param name="x">The series, [time, variable] row by row.</param>
    /// <param name="samples">The number of times.</param>
    /// <param name="variables">The number of variables.</param>
    /// <param name="lags">The number of past times that enter the sums.</param>
    /// <param name="seriesLengths">The rows of each recording in the series; null for one.</param>
    public NotearsDynamicModel(double[] x, int samples, int variables, int lags, int[]? seriesLengths = null)
        : base(variables, 2 * variables * variables * (lags + 1))
    {
        _inputs = variables * (lags + 1);
        _half = _inputs * variables;
        _moments = new double[_inputs * _inputs];
        _residual = new double[_half];
        for (int k = 0; k < Lower.Length; k++) Lower[k] = 0;
        for (int j = 0; j < variables; j++) Upper[(j * variables) + j] = Upper[_half + (j * variables) + j] = 0;

        // Input lag * variables + i is variable i that many steps earlier.
        var row = new double[_inputs];
        var times = new LaggedSamples(x, samples, variables, lags, seriesLengths).Times.ToArray();
        foreach (int t in times)
        {
            for (int lag = 0; lag <= lags; lag++) Array.Copy(x, (t - lag) * variables, row, lag * variables, variables);
            for (int a = 0; a < _inputs; a++)
            {
                double share = row[a] / times.Length;
                for (int b = 0; b < _inputs; b++) _moments[(a * _inputs) + b] += share * row[b];
            }
        }
    }

    /// <summary>The weight of the L1 penalty on the links from the past; <see cref="NotearsModel.Lambda1"/> is for the others.</summary>
    public double LaggedLambda1 { get; set; } = 0.1;

    protected override bool RestartsForNewPenalty => true;

    /// <summary>The weights of the links with <paramref name="lag"/>, [source, target].</summary>
    public double[] Weights(int lag)
    {
        var weights = new double[Variables * Variables];
        int first = lag * weights.Length;
        for (int k = 0; k < weights.Length; k++) weights[k] = Parameters[first + k] - Parameters[_half + first + k];
        return weights;
    }

    protected override double LossAndGradient(double[] x, double[] gradient)
    {
        // With R = [I - W; -A] the loss is tr(R' M R) / 2, and its derivative by the weights is -M R.
        for (int k = 0; k < _half; k++) _residual[k] = x[_half + k] - x[k];
        for (int j = 0; j < Variables; j++) _residual[(j * Variables) + j] += 1;
        double total = 0;
        var product = new double[Variables];
        for (int a = 0; a < _inputs; a++)
        {
            Array.Clear(product, 0, product.Length);
            for (int b = 0; b < _inputs; b++)
            {
                double moment = _moments[(a * _inputs) + b];
                for (int j = 0; j < Variables; j++) product[j] += moment * _residual[(b * Variables) + j];
            }

            double penalty = a < Variables ? Lambda1 : LaggedLambda1;
            for (int j = 0; j < Variables; j++)
            {
                int k = (a * Variables) + j;
                total += (0.5 * _residual[k] * product[j]) + (penalty * (x[k] + x[_half + k]));
                gradient[k] += penalty - product[j];
                gradient[_half + k] += penalty + product[j];
            }
        }

        return total;
    }

    protected override void WriteStrengths(double[] x, double[] strengths)
    {
        for (int k = 0; k < strengths.Length; k++)
        {
            double weight = x[k] - x[_half + k];
            strengths[k] = weight * weight;
        }
    }

    protected override void AddStrengthGradient(double[] x, double[] factors, double[] gradient)
    {
        for (int k = 0; k < factors.Length; k++)
        {
            double slope = factors[k] * (x[k] - x[_half + k]);
            gradient[k] += slope;
            gradient[_half + k] -= slope;
        }
    }
}
