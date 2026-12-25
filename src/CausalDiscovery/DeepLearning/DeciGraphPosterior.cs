namespace AiDotNet.CausalDiscovery.DeepLearning;

/// <summary>
/// DECI's variational posterior q(G) over directed graphs (Geffner et al. 2022, Section 3.1), with the terms of the
/// evidence lower bound that depend on the graph alone.
/// </summary>
/// <remarks>
/// As in the ENCO parametrization the paper uses, the existence of an edge i -> j and the orientation of the pair i, j are
/// separate Bernoulli variables, with logits e_ij and o_ij = -o_ji. A graph has the edge i -> j if it exists and the pair
/// points from i to j, so i -> j and j -> i never occur together.
/// </remarks>
internal sealed class DeciGraphPosterior
{
    private const double Temperature = 0.25;

    private readonly int _d;
    private readonly Random _random;
    private readonly double[] _logits;
    private readonly double[] _mean;
    private readonly double[] _square;
    private readonly double[] _gradient;
    private int _steps;

    public DeciGraphPosterior(int variables, Random random)
    {
        _d = variables;
        _random = random;

        // The existence logits, then the orientation logits, of which only those with i < j are used.
        _logits = new double[2 * variables * variables];
        _mean = new double[_logits.Length];
        _square = new double[_logits.Length];
        _gradient = new double[_logits.Length];
    }

    public void ResetOptimizer()
    {
        _steps = 0;
        Array.Clear(_mean, 0, _mean.Length);
        Array.Clear(_square, 0, _square.Length);
    }

    /// <summary>
    /// Draws a graph with the Gumbel-softmax trick: its entries are 0 or 1, and gradients use the slopes of the relaxed
    /// sample.
    /// </summary>
    public GraphSample Sample()
    {
        var gates = new double[_logits.Length];
        var slopes = new double[_logits.Length];
        for (int k = 0; k < _logits.Length; k++)
        {
            double uniform = Math.Max(_random.NextDouble(), 1e-300);
            double relaxed = 1 / (1 + Math.Exp(-(_logits[k] + Math.Log(uniform / (1 - uniform))) / Temperature));
            gates[k] = relaxed > 0.5 ? 1 : 0;
            slopes[k] = relaxed * (1 - relaxed) / Temperature;
        }

        return new GraphSample(Graph(gates), gates, slopes);
    }

    /// <summary>The most probable graph under q.</summary>
    public double[] Mode() => Graph(_logits.Select(logit => logit > 0 ? 1.0 : 0.0).ToArray());

    /// <summary>The entropy of q.</summary>
    public double Entropy()
    {
        double sum = 0;
        for (int k = 0; k < _logits.Length; k++)
        {
            if (!IsUsed(k)) continue;
            double p = 1 / (1 + Math.Exp(-Math.Abs(_logits[k])));
            sum += (Math.Log(1 + Math.Exp(-Math.Abs(_logits[k]))) * p)
                + ((1 - p) * (Math.Abs(_logits[k]) + Math.Log(1 + Math.Exp(-Math.Abs(_logits[k])))));
        }

        return sum;
    }

    /// <summary>Adds the gradient of the loss with respect to one drawn graph to that of the logits.</summary>
    public void Accumulate(GraphSample sample, double[] graphGradient)
    {
        int size = _d * _d;
        for (int i = 0; i < _d; i++)
        {
            for (int j = 0; j < _d; j++)
            {
                if (i == j) continue;
                int edge = (i * _d) + j, pair = size + (Math.Min(i, j) * _d) + Math.Max(i, j);
                double points = i < j ? sample.Gates[pair] : 1 - sample.Gates[pair];
                _gradient[edge] += graphGradient[edge] * points * sample.Slopes[edge];
                _gradient[pair] += graphGradient[edge] * sample.Gates[edge] * (i < j ? sample.Slopes[pair] : -sample.Slopes[pair]);
            }
        }
    }

    /// <summary>One Adam step on the logits with the accumulated gradient, which it clears.</summary>
    /// <param name="entropyWeight">The weight of -H(q) in the loss.</param>
    /// <param name="learningRate">The step size.</param>
    public void Step(double entropyWeight, double learningRate)
    {
        _steps++;
        double rate = learningRate * Math.Sqrt(1 - Math.Pow(0.999, _steps)) / (1 - Math.Pow(0.9, _steps));
        for (int k = 0; k < _logits.Length; k++)
        {
            if (!IsUsed(k)) continue;

            // dH/dlogit = -logit p (1 - p).
            double p = 1 / (1 + Math.Exp(-_logits[k]));
            double gradient = _gradient[k] + (entropyWeight * _logits[k] * p * (1 - p));
            _mean[k] = (0.9 * _mean[k]) + (0.1 * gradient);
            _square[k] = (0.999 * _square[k]) + (0.001 * gradient * gradient);
            _logits[k] -= rate * _mean[k] / (Math.Sqrt(_square[k]) + 1e-8);
        }

        Array.Clear(_gradient, 0, _gradient.Length);
    }

    /// <summary>
    /// h(G) = tr(exp(G∘G)) - d (Eq. 5), which is zero only for acyclic graphs, and its gradient 2 G∘exp(G∘G)^T.
    /// </summary>
    public static double Cyclicity(double[] graph, int d, double[]? gradient = null)
    {
        // The series of exp(G∘G). Its terms are bounded by m^k / k! for the largest column sum m.
        var squared = graph.Select(v => v * v).ToArray();
        var term = new double[d * d];
        var sum = new double[d * d];
        for (int i = 0; i < d; i++) term[(i * d) + i] = sum[(i * d) + i] = 1;
        for (int k = 1; k <= 200; k++)
        {
            var next = new double[d * d];
            double largest = 0;
            for (int i = 0; i < d; i++)
            {
                for (int m = 0; m < d; m++)
                {
                    double value = term[(i * d) + m] / k;
                    if (value == 0) continue;
                    for (int j = 0; j < d; j++) next[(i * d) + j] += value * squared[(m * d) + j];
                }
            }

            for (int e = 0; e < next.Length; e++)
            {
                sum[e] += next[e];
                largest = Math.Max(largest, next[e]);
            }

            term = next;
            if (largest < 1e-16) break;
        }

        double trace = 0;
        for (int i = 0; i < d; i++) trace += sum[(i * d) + i] - 1;
        for (int i = 0; i < d && gradient is not null; i++)
            for (int j = 0; j < d; j++)
                gradient[(i * d) + j] = 2 * graph[(i * d) + j] * sum[(j * d) + i];
        return trace;
    }

    private bool IsUsed(int k)
    {
        int row = k / _d % _d, column = k % _d;
        return k < _d * _d ? row != column : row < column;
    }

    private double[] Graph(double[] gates)
    {
        int size = _d * _d;
        var graph = new double[size];
        for (int i = 0; i < _d; i++)
        {
            for (int j = i + 1; j < _d; j++)
            {
                double forward = gates[size + (i * _d) + j];
                graph[(i * _d) + j] = gates[(i * _d) + j] * forward;
                graph[(j * _d) + i] = gates[(j * _d) + i] * (1 - forward);
            }
        }

        return graph;
    }

    /// <summary>A graph drawn from q, with the Bernoulli variables it consists of and the slopes of their relaxations.</summary>
    internal sealed class GraphSample
    {
        public GraphSample(double[] edges, double[] gates, double[] slopes)
        {
            Edges = edges;
            Gates = gates;
            Slopes = slopes;
        }

        /// <summary>Row-major; entry [i, j] is the edge i -> j.</summary>
        public double[] Edges { get; }

        public double[] Gates { get; }

        public double[] Slopes { get; }
    }
}
