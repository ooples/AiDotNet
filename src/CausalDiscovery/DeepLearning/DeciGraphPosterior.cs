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

    /// <summary>The existence logits, then the orientation logits, of which only those with i &lt; j are used.</summary>
    internal double[] Logits => _logits;

    /// <summary>
    /// The most probable graph under q: for every pair the most probable of i -> j, j -> i and no edge. That can be no edge
    /// although both variables of an edge are more likely 1 than 0.
    /// </summary>
    public double[] Mode()
    {
        var graph = new double[_d * _d];
        for (int i = 0; i < _d; i++)
        {
            for (int j = i + 1; j < _d; j++)
            {
                var (forward, reverse, absent) = LogProbabilities(i, j);
                if (forward > absent && forward >= reverse) graph[(i * _d) + j] = 1;
                else if (reverse > absent) graph[(j * _d) + i] = 1;
            }
        }

        return graph;
    }

    /// <summary>
    /// The entropy term of the evidence lower bound: the sum of the entropies of the directed edges, each a Bernoulli variable
    /// with its marginal probability p(i -> j) = sigmoid(e_ij) sigmoid(o_ij).
    /// </summary>
    /// <remarks>
    /// This is the paper's q, a product over the directed edges (Section 3.1), and the default of the authors' implementation.
    /// <see cref="Sample"/> never draws both directions of a pair, so for the drawn graphs it is an upper bound: their exact
    /// entropy, that of three outcomes per pair, is smaller because the two directions exclude each other.
    /// </remarks>
    public double Entropy()
    {
        double sum = 0;
        for (int e = 0; e < _d * _d; e++)
        {
            if (e / _d == e % _d) continue;

            // p log(1/p) + (1 - p) log(1/(1 - p)), which is the same for both signs of the logit.
            double logit = Math.Abs(EdgeLogit(e));
            sum += Math.Log(1 + Math.Exp(-logit)) + (logit * Sigmoid(-logit));
        }

        return sum;
    }

    /// <summary>The gradient of <see cref="Entropy"/> with respect to the logits.</summary>
    internal double[] EntropyGradient()
    {
        // dH/dlogit = -logit p (1 - p) for every edge.
        var toEdges = new double[_d * _d];
        for (int e = 0; e < toEdges.Length; e++)
        {
            if (e / _d == e % _d) continue;
            double logit = EdgeLogit(e), p = Sigmoid(logit);
            toEdges[e] = -logit * p * (1 - p);
        }

        var gradient = new double[_logits.Length];
        AddToLogits(toEdges, gradient);
        return gradient;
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
        var entropyGradient = EntropyGradient();
        for (int k = 0; k < _logits.Length; k++)
        {
            if (!IsUsed(k)) continue;

            double gradient = _gradient[k] - (entropyWeight * entropyGradient[k]);
            _mean[k] = (0.9 * _mean[k]) + (0.1 * gradient);
            _square[k] = (0.999 * _square[k]) + (0.001 * gradient * gradient);
            _logits[k] -= rate * _mean[k] / (Math.Sqrt(_square[k]) + 1e-8);
        }

        Array.Clear(_gradient, 0, _gradient.Length);
    }

    /// <summary>
    /// h(G) = tr(exp(G∘G)) - d (Eq. 5), which is zero only for acyclic graphs, and its gradient 2 G∘exp(G∘G)^T. A cycle of
    /// k edges adds 1/(k-1)!, which rounds to nothing for a long one: a penalty for training, not a test for cycles.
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

    /// <summary>The logarithms of the probabilities of i -> j, of j -> i and of no edge between the two.</summary>
    private (double Forward, double Reverse, double Absent) LogProbabilities(int i, int j)
    {
        double there = _logits[(i * _d) + j], back = _logits[(j * _d) + i], orientation = _logits[(_d * _d) + (i * _d) + j];
        double points = LogSigmoid(orientation), pointsBack = LogSigmoid(-orientation);
        double notThere = points + LogSigmoid(-there), notBack = pointsBack + LogSigmoid(-back);
        double absent = Math.Max(notThere, notBack) + Math.Log(1 + Math.Exp(-Math.Abs(notThere - notBack)));
        return (points + LogSigmoid(there), pointsBack + LogSigmoid(back), absent);
    }

    /// <summary>
    /// The logit of p(i -> j) = sigmoid(a) sigmoid(b): -log((1 + exp(-a)) (1 + exp(-b)) - 1), computed without overflow.
    /// </summary>
    private double EdgeLogit(int edge)
    {
        double a = -_logits[edge], b = -Orientation(edge), largest = Math.Max(Math.Max(a, b), a + b);
        return -(largest + Math.Log(Math.Exp(a - largest) + Math.Exp(b - largest) + Math.Exp(a + b - largest)));
    }

    /// <summary>The logit of the orientation from i to j.</summary>
    private double Orientation(int edge)
    {
        int i = edge / _d, j = edge % _d;
        return i < j ? _logits[(_d * _d) + edge] : -_logits[(_d * _d) + (j * _d) + i];
    }

    /// <summary>
    /// The chain rule from the logits of the edges to those of existence a and orientation b: with p = sigmoid(a) sigmoid(b),
    /// dlogit(p)/da = (1 - sigmoid(a)) / (1 - p), and the same for b.
    /// </summary>
    private void AddToLogits(double[] toEdges, double[] gradient)
    {
        for (int e = 0; e < toEdges.Length; e++)
        {
            int i = e / _d, j = e % _d;
            if (i == j) continue;
            double existence = _logits[e], orientation = Orientation(e), share = toEdges[e] / Sigmoid(-EdgeLogit(e));
            gradient[e] += share * Sigmoid(-existence);
            double toOrientation = share * Sigmoid(-orientation);
            if (i < j) gradient[(_d * _d) + e] += toOrientation;
            else gradient[(_d * _d) + (j * _d) + i] -= toOrientation;
        }
    }

    private static double Sigmoid(double logit) => 1 / (1 + Math.Exp(-logit));

    private static double LogSigmoid(double logit) => Math.Min(logit, 0) - Math.Log(1 + Math.Exp(-Math.Abs(logit)));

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
