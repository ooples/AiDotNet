using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Bayesian;

/// <summary>
/// DiBS — Differentiable Bayesian Structure Learning.
/// </summary>
/// <remarks>
/// <para>
/// DiBS infers the posterior over directed acyclic graphs through a continuous latent variable: every variable has two
/// embeddings u and v, and an edge i → j has the probability sigmoid(alpha u_i·v_j). Stein Variational Gradient Descent
/// (SVGD) moves a set of particles, each one such latent graph, toward the posterior.
/// </para>
/// <para>
/// <b>Algorithm</b> (Algorithm 1 of the paper, for linear Gaussian networks):
/// <list type="number">
/// <item>Draw the particles Z = [U, V] from the Gaussian part of the prior, with variance 1/k.</item>
/// <item>Estimate the gradient of log p(D | Z) from graphs sampled from every particle, each weighted by its BGe marginal
/// likelihood p(D | G) (the score function estimator, Eq. 14).</item>
/// <item>Add the gradient of the log prior (Eq. 8): the Gaussian, the sparsity of the graph, and
/// -beta E[h(G)], where h is zero only for acyclic graphs (Eq. 4), with Gumbel-softmax samples (Eq. 12).</item>
/// <item>Move the particles by the SVGD update with a squared exponential kernel (Eq. 15) and RMSProp, while alpha and
/// beta grow linearly: each particle approaches a single graph, and that graph an acyclic one.</item>
/// <item>Read off the graph of each particle: i → j when u_i·v_j &gt; 0 (Eq. 17). As in the paper's experiments, a
/// particle whose graph still has a cycle is discarded.</item>
/// </list>
/// </para>
/// <para>
/// The result is the graph with the largest posterior probability p(G, D) among the particles, the one with the largest
/// weight in the paper's particle mixture (DiBS+). Averaging the edge probabilities over the particles instead can join
/// edges of different graphs to a cycle: of A→B→C, B→C→A and C→A→B, every edge is in two. The BGe likelihood is the
/// same for graphs with the same conditional independences, so edges whose direction the independences leave open can
/// point either way.
/// </para>
/// <para>
/// <b>For Beginners:</b> DiBS uses gradient-based optimization (like training a neural network)
/// to find not just one graph but a whole set of plausible graphs, and then reports the most probable of them.
/// </para>
/// <para>
/// Reference: Lorch et al. (2021), "DiBS: Differentiable Bayesian Structure Learning", NeurIPS.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("DiBS: Differentiable Bayesian Structure Learning", "https://proceedings.neurips.cc/paper/2021/hash/5e7dff7b20d04e7b47b22b44e6b8a82f-Abstract.html", Year = 2021, Authors = "Lars Lorch, Jonas Rothfuss, Bernhard Scholkopf, Andreas Krause")]
public class DiBSAlgorithm<T> : BayesianCausalBase<T>
{
    /// <summary>Iterations of the paper's experiments (Appendix E.3).</summary>
    private const int DefaultIterations = 3000;

    /// <summary>Graphs sampled per particle for each gradient estimate (Appendix E.3).</summary>
    private const int GraphSamples = 128;

    /// <summary>Decay of the squared gradient average of RMSProp.</summary>
    private const double SquareDecay = 0.9;

    private readonly double _learningRate;
    private readonly int _numParticles;

    /// <inheritdoc/>
    public override string Name => "DiBS";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes DiBS with optional configuration.
    /// </summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.MaxIterations"/> (default 3000), <see cref="CausalDiscoveryOptions.LearningRate"/>
    /// (default 0.005) and <see cref="CausalDiscoveryOptions.Seed"/> (default 42) are used.
    /// </param>
    public DiBSAlgorithm(CausalDiscoveryOptions? options = null)
    {
        NumSamples = DefaultIterations;
        ApplyBayesianOptions(options);
        _learningRate = options?.LearningRate ?? 0.005;
        _numParticles = 10;
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">
    /// The graph of every particle has a cycle, which means that the iterations were too few.
    /// </exception>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var statistics = StatisticsOf(data);
        var seeds = Tensors.Helpers.RandomHelper.CreateSeededRandom(Seed);
        var particles = Enumerable.Range(0, _numParticles)
            .Select(_ => new Particle(statistics, Tensors.Helpers.RandomHelper.CreateSeededRandom(seeds.Next()))).ToArray();
        int length = 2 * d * d;
        double kernelScale = KernelScale(d), alphaSlope = AlphaSlope(d);
        var squares = new double[_numParticles * length];
        var gradients = new double[_numParticles * length];
        var latent = new double[_numParticles * length];
        for (int m = 0; m < _numParticles; m++) Array.Copy(particles[m].Latent, 0, latent, m * length, length);

        for (int t = 1; t <= NumSamples; t++)
        {
            // Linear schedules, with slope 1 for beta (Appendix E.3).
            double alpha = alphaSlope * t, beta = t;
            Parallel.For(0, _numParticles, m =>
                Array.Copy(particles[m].LogPosteriorGradient(alpha, beta), 0, gradients, m * length, length));

            var ascent = SvgdDirection(latent, gradients, length, kernelScale);
            for (int i = 0; i < latent.Length; i++)
            {
                squares[i] = (SquareDecay * squares[i]) + ((1 - SquareDecay) * ascent[i] * ascent[i]);
                latent[i] += _learningRate * ascent[i] / (Math.Sqrt(squares[i]) + 1e-8);
            }

            for (int m = 0; m < _numParticles; m++) Array.Copy(latent, m * length, particles[m].Latent, 0, length);
        }

        var graphs = particles.Select(particle => particle.LimitGraph()).ToArray();
        var acyclic = Enumerable.Range(0, _numParticles).Where(m => !HasCycle(graphs[m], d)).ToArray();
        if (acyclic.Length == 0)
        {
            throw new InvalidOperationException(
                $"DiBS found no acyclic graph: after {NumSamples} iterations the graph of each of the {_numParticles} " +
                "particles has a cycle. Increase MaxIterations.");
        }

        var best = MostProbable(acyclic.Select(m => graphs[m]).ToArray(),
            acyclic.Select(m => particles[m].LogPosterior(graphs[m])).ToArray());
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (!best[(i * d) + j]) continue;
                marks[i, j] = EdgeEndpoint.Arrow;
                marks[j, i] = EdgeEndpoint.Tail;
            }
        }

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(statistics, marks);
    }

    /// <summary>
    /// The most probable graph. Graphs that differ only in directions the data cannot tell apart have the same score, which
    /// leaves the choice between them to rounding. Of those, this is the one with the smallest expected number of
    /// differing edges from a graph of the posterior, the particles weighted by their probability (DiBS+, Section 5).
    /// </summary>
    private static bool[] MostProbable(bool[][] graphs, double[] logPosteriors)
    {
        double highest = logPosteriors.Max();
        var weights = logPosteriors.Select(value => Math.Exp(value - highest)).ToArray();
        double total = weights.Sum();
        var excess = new double[graphs[0].Length];
        for (int e = 0; e < excess.Length; e++)
        {
            double present = 0;
            for (int m = 0; m < graphs.Length; m++)
                if (graphs[m][e]) present += weights[m];
            excess[e] = (2 * present / total) - 1;
        }

        double tolerance = 1e-9 * Math.Max(1, Math.Abs(highest));
        return Enumerable.Range(0, graphs.Length).Where(m => logPosteriors[m] >= highest - tolerance)
            .Select(m => graphs[m]).OrderByDescending(graph => Enumerable.Range(0, graph.Length).Sum(e => graph[e] ? excess[e] : 0))
            .First();
    }

    /// <summary>
    /// The bandwidth of the kernel: the paper's 2 for 20 variables and 50 for 50 (Table 2, BGe), linear in between, and the
    /// nearer of the two outside that range.
    /// </summary>
    private static double KernelScale(int d) => 2 + (48 * Math.Max(0, Math.Min(1, (d - 20) / 30.0)));

    /// <summary>
    /// The slope of the schedule of alpha. The paper selects it for each size of problem and uses 2 for the BGe model from
    /// 20 variables on (Table 2). With few variables that freezes the particles before they reach a mode of the posterior;
    /// 0.2 reaches the most probable graph far more often with up to 10. Geometric in between.
    /// </summary>
    private static double AlphaSlope(int d) => 0.2 * Math.Pow(10, Math.Max(0, Math.Min(1, (d - 10) / 10.0)));

    private static bool HasCycle(bool[] graph, int d)
    {
        var edges = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                edges[i, j] = graph[(i * d) + j];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (edges[i, j] && HasDirectedPath(edges, j, i)) return true;
        return false;
    }

    /// <summary>
    /// The SVGD direction of all particles (Liu &amp; Wang 2016, eq. 8):
    /// (1/M) sum_l [k(Z_l, Z_k) grad_l + grad_{Z_l} k(Z_l, Z_k)] with k = exp(-||Z_l - Z_k||^2 / c).
    /// </summary>
    private double[] SvgdDirection(double[] latent, double[] gradients, int length, double kernelScale)
    {
        int count = _numParticles;
        var particles = new Tensor<double>((double[])latent.Clone(), new[] { count, length });
        var kernel = new double[count * count];
        for (int k = 0; k < count; k++)
        {
            for (int l = 0; l < count; l++)
            {
                double distance = 0;
                for (int i = 0; i < length; i++)
                {
                    double difference = latent[(k * length) + i] - latent[(l * length) + i];
                    distance += difference * difference;
                }

                kernel[(k * count) + l] = Math.Exp(-distance / kernelScale);
            }
        }

        var weights = new Tensor<double>(kernel, new[] { count, count });
        var driving = Engine.TensorMatMul(weights, new Tensor<double>((double[])gradients.Clone(), new[] { count, length }));
        var repulsive = DiBSAlgorithm<double>.SvgdKernelGradient(weights, particles, kernelScale);
        return Engine.TensorDivideScalar(Engine.TensorAdd(driving, repulsive), (double)count).ToArray();
    }

    /// <summary>
    /// The SVGD repulsive term sum_l grad_{Z_l} k(Z_l, Z_k) for every particle k, for the RBF kernel
    /// k(Z_l, Z_k) = exp(-||Z_l - Z_k||^2 / c): sum_l k[k, l] * 2 (Z_k - Z_l) / c
    /// = 2 (rowsum(k)[k] * Z_k - (k Z)[k]) / c. It points from the kernel-weighted neighbours to Z_k,
    /// so it pushes particles apart (Liu &amp; Wang 2016, "Stein Variational Gradient Descent", eq. 8).
    /// </summary>
    /// <param name="kernel">The [K, K] kernel matrix k[k, l] = k(Z_l, Z_k).</param>
    /// <param name="particles">The [K, D] particles, one per row.</param>
    /// <param name="kernelScale">The kernel denominator c.</param>
    internal static Tensor<T> SvgdKernelGradient(Tensor<T> kernel, Tensor<T> particles, T kernelScale)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var rowSums = engine.TensorBroadcastTo(engine.ReduceSum(kernel, new[] { 1 }, true),
            new[] { particles.Shape[0], particles.Shape[1] });
        var towardSelf = engine.TensorSubtract(engine.TensorMultiply(rowSums, particles), engine.TensorMatMul(kernel, particles));
        return engine.TensorMultiplyScalar(towardSelf, ops.Divide(ops.FromDouble(2), kernelScale));
    }

    /// <summary>One latent graph Z = [U, V] with k = d dimensions, and the gradient of its log posterior.</summary>
    private sealed class Particle
    {
        private readonly int _d;
        private readonly Random _random;
        private readonly BgeScore _likelihood;

        /// <summary>
        /// The log odds of an edge under the prior p(G) ~ q^edges (1-q)^(pairs - edges), with one edge per variable
        /// expected and q at most 1/2.
        /// </summary>
        private readonly double _edgeLogOdds;

        private readonly double[] _inner;
        private readonly double[] _probability;
        private readonly bool[] _samples;
        private readonly double[] _likelihoods = new double[GraphSamples];

        public Particle(GaussianStatistics statistics, Random random)
        {
            int d = _d = statistics.Variables;
            _random = random;
            _likelihood = new BgeScore(statistics);
            double prior = Math.Min(0.5, 2.0 / (d - 1));
            _edgeLogOdds = Math.Log(prior / (1 - prior));
            _inner = new double[d * d];
            _probability = new double[d * d];
            _samples = new bool[GraphSamples * d * d];
            Latent = new double[2 * d * d];
            for (int i = 0; i < Latent.Length; i++)
                Latent[i] = StatisticalSpecialFunctions.InverseNormal(Uniform()) / Math.Sqrt(d);
        }

        /// <summary>U [d x k], then V [d x k].</summary>
        public double[] Latent { get; }

        /// <summary>The graph that remains as alpha goes to infinity (Eq. 17).</summary>
        public bool[] LimitGraph()
        {
            InnerProducts();
            var graph = new bool[_d * _d];
            for (int i = 0; i < _d; i++)
                for (int j = 0; j < _d; j++)
                    graph[(i * _d) + j] = i != j && _inner[(i * _d) + j] > 0;
            return graph;
        }

        /// <summary>log p(G) + log p(D | G) of an acyclic graph, up to a constant.</summary>
        public double LogPosterior(bool[] graph)
            => _likelihood.LogLikelihood(graph) + (_edgeLogOdds * graph.Count(edge => edge));

        public double[] LogPosteriorGradient(double alpha, double beta)
        {
            int d = _d;
            InnerProducts();
            var toInner = new double[d * d];
            for (int e = 0; e < toInner.Length; e++)
            {
                _probability[e] = e % (d + 1) == 0 ? 0 : Sigmoid(alpha * _inner[e]);
                toInner[e] = _edgeLogOdds * alpha * _probability[e] * (1 - _probability[e]);
            }

            AddLikelihoodGradient(toInner, alpha);
            AddCyclicityGradient(toInner, alpha, beta);

            // Chain rule through u_i·v_j, and the Gaussian prior with variance 1/k.
            var gradient = new double[Latent.Length];
            int v = d * d;
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    double g = toInner[(i * d) + j];
                    if (g == 0) continue;
                    for (int k = 0; k < d; k++)
                    {
                        gradient[(i * d) + k] += g * Latent[v + (j * d) + k];
                        gradient[v + (j * d) + k] += g * Latent[(i * d) + k];
                    }
                }
            }

            for (int i = 0; i < gradient.Length; i++) gradient[i] -= d * Latent[i];
            return gradient;
        }

        /// <summary>
        /// The score function estimator of the gradient of log E[p(D | G)] (Eq. 9 and 14, with b = 0): the samples'
        /// gradients of log p(G | Z), weighted by their normalized likelihoods.
        /// </summary>
        private void AddLikelihoodGradient(double[] toInner, double alpha)
        {
            int size = _d * _d;
            var graph = new bool[size];
            double largest = double.NegativeInfinity;
            for (int s = 0; s < GraphSamples; s++)
            {
                for (int e = 0; e < size; e++) graph[e] = _random.NextDouble() < _probability[e];
                Array.Copy(graph, 0, _samples, s * size, size);
                _likelihoods[s] = _likelihood.LogLikelihood(graph);
                largest = Math.Max(largest, _likelihoods[s]);
            }

            double total = 0;
            for (int s = 0; s < GraphSamples; s++) total += _likelihoods[s] = Math.Exp(_likelihoods[s] - largest);
            for (int s = 0; s < GraphSamples; s++)
            {
                double weight = alpha * _likelihoods[s] / total;
                if (weight < 1e-300) continue;
                for (int e = 0; e < size; e++)
                    toInner[e] += weight * ((_samples[(s * size) + e] ? 1 : 0) - _probability[e]);
            }
        }

        /// <summary>
        /// Subtracts beta times the gradient of E[h(G)], h(G) = tr((I + G/d)^d) - d, over Gumbel-softmax samples with
        /// temperature 1.
        /// </summary>
        private void AddCyclicityGradient(double[] toInner, double alpha, double beta)
        {
            int d = _d;
            var soft = new double[d * d];
            var matrix = new double[d * d];
            for (int s = 0; s < GraphSamples; s++)
            {
                for (int e = 0; e < soft.Length; e++)
                {
                    bool diagonal = e % (d + 1) == 0;
                    double uniform = diagonal ? 0.5 : Uniform();
                    soft[e] = diagonal ? 0 : Sigmoid(Math.Log(uniform / (1 - uniform)) + (alpha * _inner[e]));
                    matrix[e] = (soft[e] / d) + (diagonal ? 1 : 0);
                }

                var power = Power(matrix, d, d - 1);
                for (int i = 0; i < d; i++)
                {
                    for (int j = 0; j < d; j++)
                    {
                        double g = soft[(i * d) + j];
                        toInner[(i * d) + j] -= beta / GraphSamples * power[(j * d) + i] * alpha * g * (1 - g);
                    }
                }
            }
        }

        private void InnerProducts()
        {
            int v = _d * _d;
            for (int i = 0; i < _d; i++)
            {
                for (int j = 0; j < _d; j++)
                {
                    double sum = 0;
                    for (int k = 0; k < _d; k++) sum += Latent[(i * _d) + k] * Latent[v + (j * _d) + k];
                    _inner[(i * _d) + j] = sum;
                }
            }
        }

        /// <summary>A uniform number that is never 0.</summary>
        private double Uniform() => 1 - _random.NextDouble() is var u && u < 1 ? u : 1 - 1e-16;

        private static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));

        private static double[] Power(double[] matrix, int d, int exponent)
        {
            double[]? result = null;
            var square = matrix;
            for (int rest = exponent; ; square = Product(square, square, d))
            {
                if ((rest & 1) == 1) result = result is null ? square : Product(result, square, d);
                rest >>= 1;
                if (rest == 0) return result ?? matrix;
            }
        }

        private static double[] Product(double[] a, double[] b, int d)
        {
            var product = new double[d * d];
            for (int i = 0; i < d; i++)
            {
                for (int k = 0; k < d; k++)
                {
                    double value = a[(i * d) + k];
                    for (int j = 0; j < d; j++) product[(i * d) + j] += value * b[(k * d) + j];
                }
            }

            return product;
        }
    }
}
