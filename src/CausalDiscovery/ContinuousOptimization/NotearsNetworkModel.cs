using AiDotNet.CausalDiscovery.TimeSeries;

namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// NOTEARS with one network of a single hidden layer per variable (Zheng et al. 2020). With lags it is NTS-NOTEARS (Sun et
/// al. 2021): each network also reads the earlier values of every variable, and only the weights of the values at the same
/// time must be free of cycles.
/// </summary>
internal sealed class NotearsNetworkModel : NotearsModel
{
    private readonly int _lags;
    private readonly int _hidden;
    private readonly int _inputs;
    private readonly int _rows;

    /// <summary>The number of weights into the hidden layers of all networks.</summary>
    private readonly int _weights;

    /// <summary>The offsets of the other parameters: w+, b+, w-, b-, output weights, output biases.</summary>
    private readonly int _positiveBias;
    private readonly int _negative;
    private readonly int _negativeBias;
    private readonly int _output;
    private readonly int _outputBias;

    /// <summary>The input series, [variable * (lags + 1) + step][row], with step = lags at the same time.</summary>
    private readonly double[][] _series;
    private readonly double[][] _activations;
    private readonly double[] _residual;
    private readonly double[] _backward;

    /// <param name="x">The data, one sample after the other.</param>
    /// <param name="samples">The number of samples.</param>
    /// <param name="variables">The number of variables.</param>
    /// <param name="lags">The number of earlier samples the networks read.</param>
    /// <param name="hidden">The number of hidden units of each network.</param>
    /// <param name="random">Draws the start values.</param>
    /// <param name="seriesLengths">The rows of each recording in the data; null for one.</param>
    public NotearsNetworkModel(double[] x, int samples, int variables, int lags, int hidden, Random random,
        int[]? seriesLengths = null)
        : base(variables, variables * ((2 * hidden * ((variables * (lags + 1)) + 1)) + hidden + 1))
    {
        _lags = lags;
        _hidden = hidden;
        _inputs = variables * (lags + 1);
        var times = new LaggedSamples(x, samples, variables, lags, seriesLengths).Times.ToArray();
        _rows = times.Length;
        _weights = variables * hidden * _inputs;
        _positiveBias = _weights;
        _negative = _positiveBias + (variables * hidden);
        _negativeBias = _negative + _weights;
        _output = _negativeBias + (variables * hidden);
        _outputBias = _output + (variables * hidden);
        _residual = new double[_rows];
        _backward = new double[_rows];
        _activations = Enumerable.Range(0, hidden).Select(_ => new double[_rows]).ToArray();
        _series = new double[_inputs][];
        for (int input = 0; input < _inputs; input++)
        {
            var series = _series[input] = new double[_rows];
            for (int s = 0; s < _rows; s++) series[s] = x[((times[s] - lags + (input % (lags + 1))) * variables) + (input / (lags + 1))];
        }

        // The start values of PyTorch's layers.
        double inner = 1 / Math.Sqrt(_inputs), outer = 1 / Math.Sqrt(hidden);
        for (int p = 0; p < Parameters.Length; p++)
            Parameters[p] = ((2 * random.NextDouble()) - 1) * (p < _output ? inner : outer);
        for (int w = 0; w < _weights; w++)
        {
            Lower[w] = Lower[_negative + w] = 0;
            if (IsSelfLoop(w)) Upper[w] = Upper[_negative + w] = 0;
        }
    }

    /// <summary>The norms of the weights from each variable at the given lag to each other, [source, target].</summary>
    public double[] WeightNorms(int lag)
    {
        var norms = new double[Variables * Variables];
        WriteStrengths(Parameters, norms, _lags - lag);
        for (int k = 0; k < norms.Length; k++) norms[k] = Math.Sqrt(norms[k]);
        return norms;
    }

    protected override double LossAndGradient(double[] x, double[] gradient)
    {
        double total = 0;
        for (int j = 0; j < Variables; j++)
        {
            var actual = _series[(j * (_lags + 1)) + _lags];
            for (int s = 0; s < _rows; s++) _residual[s] = x[_outputBias + j] - actual[s];
            for (int m = 0; m < _hidden; m++)
            {
                int unit = (j * _hidden) + m;
                var active = _activations[m];
                double bias = x[_positiveBias + unit] - x[_negativeBias + unit], output = x[_output + unit];
                for (int s = 0; s < _rows; s++) active[s] = bias;
                for (int input = 0; input < _inputs; input++)
                {
                    int w = (unit * _inputs) + input;
                    double weight = x[w] - x[_negative + w];
                    if (weight != 0) AddScaled(active, weight, _series[input]);
                }

                for (int s = 0; s < _rows; s++) active[s] = 1 / (1 + Math.Exp(-active[s]));
                AddScaled(_residual, output, active);
                total += 0.5 * Lambda2 * output * output;
                gradient[_output + unit] += Lambda2 * output;
            }

            total += 0.5 * Dot(_residual, _residual) / _rows;
            double outputBiasSlope = 0;
            for (int s = 0; s < _rows; s++)
            {
                _residual[s] /= _rows;
                outputBiasSlope += _residual[s];
            }

            gradient[_outputBias + j] += outputBiasSlope;
            for (int m = 0; m < _hidden; m++)
            {
                int unit = (j * _hidden) + m;
                var active = _activations[m];
                double output = x[_output + unit], biasSlope = 0;
                gradient[_output + unit] += Dot(_residual, active);
                for (int s = 0; s < _rows; s++)
                {
                    _backward[s] = _residual[s] * output * active[s] * (1 - active[s]);
                    biasSlope += _backward[s];
                }

                gradient[_positiveBias + unit] += biasSlope;
                gradient[_negativeBias + unit] -= biasSlope;
                for (int input = 0; input < _inputs; input++)
                {
                    int w = (unit * _inputs) + input;
                    double weight = x[w] - x[_negative + w];
                    double slope = Dot(_backward, _series[input]) + (Lambda2 * weight);
                    total += (0.5 * Lambda2 * weight * weight) + (Lambda1 * (x[w] + x[_negative + w]));
                    gradient[w] += slope + Lambda1;
                    gradient[_negative + w] += Lambda1 - slope;
                }
            }
        }

        return total;
    }

    protected override void WriteStrengths(double[] x, double[] strengths) => WriteStrengths(x, strengths, _lags);

    protected override void AddStrengthGradient(double[] x, double[] factors, double[] gradient)
    {
        for (int w = _lags; w < _weights; w += _lags + 1)
        {
            double slope = factors[Position(w)] * (x[w] - x[_negative + w]);
            gradient[w] += slope;
            gradient[_negative + w] -= slope;
        }
    }

    private void WriteStrengths(double[] x, double[] strengths, int step)
    {
        Array.Clear(strengths, 0, strengths.Length);
        for (int w = step; w < _weights; w += _lags + 1)
        {
            double weight = x[w] - x[_negative + w];
            strengths[Position(w)] += weight * weight;
        }
    }

    /// <summary>The position [source, target] of a weight.</summary>
    private int Position(int weight)
        => (weight % _inputs / (_lags + 1) * Variables) + (weight / _inputs / _hidden);

    private bool IsSelfLoop(int weight)
        => weight % (_lags + 1) == _lags && Position(weight) % (Variables + 1) == 0;

    private static void AddScaled(double[] sum, double factor, double[] values)
    {
        for (int s = 0; s < sum.Length; s++) sum[s] += factor * values[s];
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int s = 0; s < a.Length; s++) sum += a[s] * b[s];
        return sum;
    }
}
