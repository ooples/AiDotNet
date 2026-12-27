using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.DeepLearning;

/// <summary>
/// DECI — Deep End-to-end Causal Inference.
/// </summary>
/// <remarks>
/// <para>
/// DECI fits the additive noise model x_i = f_i(parents of i) + z_i with neural networks f and learns, at the same time, a
/// distribution q(G) over the causal graph by variational inference. This is the variant with Gaussian noise z
/// (DECI-G), whose variances are learned.
/// </para>
/// <para>
/// <b>Algorithm:</b>
/// <list type="number">
/// <item>Fit the networks to graphs drawn uniformly, then repeat the following steps.</item>
/// <item>Draw a graph G from q with the Gumbel-softmax trick (hard sample, relaxed gradient).</item>
/// <item>Predict every variable from its parents in G (Eq. 8) and compute the likelihood of the data.</item>
/// <item>Maximize the evidence lower bound (Eq. 10): the log-likelihood of all samples, plus the entropy of q, plus the log
/// prior -5 edges(G) - rho h(G)^2 - alpha h(G) (Eq. 6), where h is zero only for acyclic graphs (Eq. 5), with Adam
/// until the loss stops improving.</item>
/// <item>Raise alpha or rho (Appendix B.1) and repeat, until the graph is acyclic.</item>
/// </list>
/// </para>
/// <para>
/// The result is the most probable graph under q, always a DAG. The weights are the linear effects of each variable's
/// parents. Where the relations are close to linear with Gaussian noise, the direction of an edge is not identifiable
/// and can come out either way.
/// </para>
/// <para>
/// <b>For Beginners:</b> DECI simultaneously learns "which variables cause which" and
/// "how they cause each other." It's particularly good at handling complex, non-standard
/// relationships.
/// </para>
/// <para>
/// Reference: Geffner et al. (2022), "Deep End-to-end Causal Inference", arXiv.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Deep End-to-end Causal Inference", "https://arxiv.org/abs/2202.02195", Year = 2022, Authors = "Tomas Geffner, Javier Antoran, Adam Foster, Wenbo Gong, Chao Ma, Emre Kiciman, Amit Sharma, Angus Lamb, Martin Kukla, Nick Pawlowski, Miltiadis Allamanis, Cheng Zhang")]
public class DECIAlgorithm<T> : DeepCausalBase<T>
{
    /// <summary>The weight of an edge in the graph prior (lambda_s, Appendix B.2).</summary>
    private const double EdgePenalty = 5;

    /// <summary>Steps of an inner optimization without a better loss after which the step size drops (Appendix B.1).</summary>
    private const int Patience = 500;

    /// <summary>The number of times the step size drops by a factor of 10 before an inner optimization has converged.</summary>
    private const int LearningRateDrops = 2;

    /// <summary>
    /// Steps that fit only the networks, to graphs drawn from the initial, uniform posterior. Until the functions fit, the
    /// likelihood says nothing about the graph, but Adam moves the posterior as fast as later, and an edge's orientation
    /// that is confident by then hardly gets a gradient any more. The paper leaves the initialization open.
    /// </summary>
    private const int WarmUpSteps = 1000;

    /// <summary>
    /// Steps whose mean loss is compared: the loss of one step depends on the graph drawn for it.
    /// </summary>
    private const int LossWindow = 50;

    /// <summary>Graphs drawn to measure the expected cyclicity.</summary>
    private const int CyclicitySamples = 100;

    /// <summary>
    /// The expected cyclicity at which the schedule ends if the most probable graph, the result, is acyclic. A cycle of
    /// three edges has h = 0.5, so that fewer than 1 in 25 graphs still have one. The paper names no tolerance; going on
    /// for these last graphs only fits the networks to the noise.
    /// </summary>
    private const double CyclicityTolerance = 0.02;

    /// <summary>
    /// Graphs drawn for one step, each for an equal share of the samples: the average over them makes the gradient of the
    /// posterior less noisy at almost no cost.
    /// </summary>
    private const int GraphsPerStep = 10;

    /// <summary>The most samples of one step; more are divided into random batches.</summary>
    private const int BatchSize = 512;

    /// <summary>
    /// The standardized samples are rounded to multiples of this. Data in other units have to give the same graph, but differ
    /// in the last digits after standardization, which training amplifies into another optimum. The grid is far coarser than
    /// that rounding (about 1e-14 in double and 5e-7 in float, where the data themselves are rounded in the new units) and far
    /// finer than the sampling error of the data. A value next to the middle between two multiples can still round
    /// differently, which only float makes likely enough to happen, in large data sets.
    /// </summary>
    private static readonly double SampleGrid = Precision < 1e-12 ? 1e-9 : 1e-3;

    private readonly int _innerSteps = 1000;
    private readonly double _maxPenalty = 1e13;
    private readonly int _seed;

    /// <inheritdoc/>
    public override string Name => "DECI";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    /// <summary>
    /// Initializes DECI with optional configuration. The defaults are the paper's (Appendix B), except for the steps.
    /// </summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.MaxEpochs"/> or <see cref="CausalDiscoveryOptions.MaxIterations"/>, the most rounds
    /// of the penalty schedule (default 100), after which a graph that still has a cycle is an error,
    /// <see cref="CausalDiscoveryOptions.InnerIterations"/>, the most steps of a round (default 1000; the paper allows 6000 for
    /// its thousands of samples, with which the networks fit the noise of a few hundred),
    /// <see cref="CausalDiscoveryOptions.LearningRate"/> (default 0.01), <see cref="CausalDiscoveryOptions.HiddenUnits"/>
    /// (default 128, at least 2), <see cref="CausalDiscoveryOptions.MaxPenalty"/> (default 1e13) and
    /// <see cref="CausalDiscoveryOptions.Seed"/> (default 42) are used.
    /// </param>
    public DECIAlgorithm(CausalDiscoveryOptions? options = null)
    {
        HiddenUnits = 128;
        LearningRate = 0.01;
        if (options?.HiddenUnits is < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(options), options.HiddenUnits,
                "HiddenUnits must be at least 2 for DECI: layer normalization turns a single unit into a constant.");
        }

        ApplyDeepOptions(options);
        if (MaxEpochs <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), MaxEpochs, "MaxEpochs (or MaxIterations) must be greater than 0.");
        _seed = options?.Seed ?? 42;
        if (options?.MaxPenalty.HasValue == true) _maxPenalty = MaxPenaltyValue;
        if (options?.InnerIterations is not { } steps) return;
        if (steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), steps, "InnerIterations must be greater than 0.");
        _innerSteps = steps;
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">
    /// The graph still has a cycle after the last round or at the largest penalty.
    /// </exception>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        if (data.Rows < 3) return new Matrix<T>(d, d);

        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_seed);
        var samples = StandardizedSamples(data);
        var network = new DeciNetwork(d, HiddenUnits, random);
        var posterior = new DeciGraphPosterior(d, random);
        double alpha = 0, rho = 1;
        Optimize(samples, d, network, posterior, alpha, rho, random, WarmUpSteps, movePosterior: false);
        double before = ExpectedCyclicity(posterior, d);
        double[] mode;
        for (int round = 1; ; round++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            Optimize(samples, d, network, posterior, alpha, rho, random, _innerSteps, movePosterior: true);
            double after = ExpectedCyclicity(posterior, d);
            bool isLast = round >= MaxEpochs || alpha >= _maxPenalty || rho >= _maxPenalty;
            if (isLast || after < CyclicityTolerance)
            {
                mode = posterior.Mode();
                if (!HasCycle(mode.Select(edge => edge != 0).ToArray(), d)) break;
                if (isLast)
                {
                    throw new InvalidOperationException(
                        $"DECI did not converge: after {round} rounds, with a limit of {MaxEpochs} rounds and a largest penalty " +
                        $"of {_maxPenalty:G3}, its graph still has a cycle. Increase MaxEpochs (or MaxIterations), " +
                        "InnerIterations or MaxPenalty.");
                }
            }

            if (after < 0.65 * before) alpha += rho * after;
            else rho *= 10;
            before = after;
        }

        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (mode[(i * d) + j] == 0) continue;
                marks[i, j] = EdgeEndpoint.Arrow;
                marks[j, i] = EdgeEndpoint.Tail;
            }
        }

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(StatisticsOf(data), marks);
    }

    /// <summary>
    /// The columns of <paramref name="data"/> with zero mean and unit variance, column by column; zeros for a constant one.
    /// </summary>
    private static double[] StandardizedSamples(Matrix<T> data)
    {
        int n = data.Rows, d = data.Columns;
        var values = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var samples = new double[n * d];
        var column = new double[n];
        for (int j = 0; j < d; j++)
        {
            if (CausalColumns.Center(values, d, j, column) == 0) continue;
            double deviation = Math.Sqrt(column.Sum(value => value * value) / n);
            for (int i = 0; i < n; i++)
            {
                samples[(j * n) + i] = Math.Round(column[i] / deviation / SampleGrid) * SampleGrid;
            }
        }

        return samples;
    }

    /// <summary>
    /// Step (i) of Appendix B.1: maximizes the evidence lower bound for fixed penalties. The loss is the negative bound
    /// divided by the number of samples.
    /// </summary>
    private void Optimize(double[] samples, int d, DeciNetwork network, DeciGraphPosterior posterior, double alpha,
        double rho, Random random, int steps, bool movePosterior)
    {
        int n = samples.Length / d;
        int groups = Math.Min(GraphsPerStep, n), groupSize = Math.Min(n, BatchSize) / groups;
        network.ResetOptimizer();
        posterior.ResetOptimizer();
        double rate = LearningRate, best = double.PositiveInfinity, window = 0;
        int lastBetter = 0, drops = 0;
        var order = Enumerable.Range(0, n).ToArray();
        var cyclicityGradient = new double[d * d];
        for (int step = 1; step <= steps; step++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var graphs = Enumerable.Range(0, groups).Select(_ => posterior.Sample()).ToArray();
            double loss = network.Step(RandomBatch(samples, d, order, groups, groupSize, random),
                graphs.SelectMany(graph => graph.Edges).ToArray(), groups, rate, out double[] toGraphs);

            for (int g = 0; g < groups; g++)
            {
                var edges = graphs[g].Edges;
                double cyclicity = DeciGraphPosterior.Cyclicity(edges, d, cyclicityGradient);
                loss += ((EdgePenalty * edges.Sum()) + (cyclicity * ((rho * cyclicity) + alpha))) / n / groups;
                double cyclicityWeight = (2 * rho * cyclicity) + alpha;
                var gradient = new double[d * d];
                for (int e = 0; e < gradient.Length; e++)
                {
                    gradient[e] = toGraphs[(g * d * d) + e]
                        + (((2 * EdgePenalty * edges[e]) + (cyclicityWeight * cyclicityGradient[e])) / n / groups);
                }

                if (movePosterior) posterior.Accumulate(graphs[g], gradient);
            }

            loss -= posterior.Entropy() / n;
            if (movePosterior) posterior.Step(1.0 / n, rate);

            window += loss / LossWindow;
            if (step % LossWindow != 0) continue;
            if (window < best)
            {
                best = window;
                lastBetter = step;
            }
            else if (step - lastBetter >= Patience)
            {
                if (drops++ == LearningRateDrops) return;
                rate /= 10;
                lastBetter = step;
            }

            window = 0;
        }
    }

    /// <summary>
    /// Different random samples for every group, [groups x variables x samples of a group].
    /// </summary>
    private static double[] RandomBatch(double[] samples, int d, int[] order, int groups, int groupSize, Random random)
    {
        for (int i = 0; i < groups * groupSize; i++)
        {
            int other = i + random.Next(order.Length - i);
            (order[i], order[other]) = (order[other], order[i]);
        }

        var batch = new double[groups * d * groupSize];
        for (int p = 0; p < batch.Length; p++)
        {
            int variable = p / groupSize % d;
            int sample = (p / (d * groupSize) * groupSize) + (p % groupSize);
            batch[p] = samples[(variable * order.Length) + order[sample]];
        }

        return batch;
    }

    private static double ExpectedCyclicity(DeciGraphPosterior posterior, int d)
        => Enumerable.Range(0, CyclicitySamples).Average(_ => DeciGraphPosterior.Cyclicity(posterior.Sample().Edges, d));
}
