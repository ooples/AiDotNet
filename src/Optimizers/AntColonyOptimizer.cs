using AiDotNet.Helpers;
using Newtonsoft.Json;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Ant Colony Optimization algorithm for solving optimization problems.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data structure.</typeparam>
/// <typeparam name="TOutput">The type of output data structure.</typeparam>
/// <remarks>
/// <para>
/// Ant Colony Optimization is inspired by the behavior of ants in finding paths between their colony and food sources.
/// It uses virtual "ants" to explore the solution space and find optimal solutions.
/// </para>
/// <para><b>For Beginners:</b> Think of this algorithm as a group of ants searching for the best path to food.
/// Each ant leaves a trail (pheromone) that other ants can follow. Over time, the best paths get stronger trails,
/// leading to better solutions.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AntColonyOptimizer<T, TInput, TOutput> : OptimizerBase<T, TInput, TOutput>, IDerivativeFreeFunctionOptimizer<T>
{
    /// <summary>
    /// Options specific to the Ant Colony Optimization algorithm.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AntColonyOptimizationOptions<T, TInput, TOutput> _antColonyOptions => (AntColonyOptimizationOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// The current rate at which pheromone evaporates from the trails.
    /// </summary>
    private T _currentPheromoneEvaporationRate;

    /// <summary>
    /// The current intensity of pheromone deposited by ants.
    /// </summary>
    private T _currentPheromoneIntensity;

    /// <summary>
    /// Initializes a new instance of the AntColonyOptimizer class.
    /// </summary>
    /// <param name="model">The model to be optimized.</param>
    /// <param name="options">The options for configuring the Ant Colony Optimization algorithm.</param>
    /// <param name="engine">The computation engine (CPU or GPU) for vectorized operations.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the Ant Colony Optimizer with its initial configuration.
    /// You can customize various aspects of how it works, or use default settings.
    /// </para>
    /// </remarks>
    public AntColonyOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AntColonyOptimizationOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {
        _currentPheromoneEvaporationRate = NumOps.Zero;
        _currentPheromoneIntensity = NumOps.Zero;

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters used in the Ant Colony Optimization algorithm.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method sets up the initial values for how quickly pheromones evaporate
    /// and how strongly new pheromones are deposited. These values will change as the algorithm runs to help
    /// find better solutions.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        _currentPheromoneEvaporationRate = NumOps.FromDouble(_antColonyOptions.InitialPheromoneEvaporationRate);
        _currentPheromoneIntensity = NumOps.FromDouble(_antColonyOptions.InitialPheromoneIntensity);
    }

    /// <summary>
    /// Updates the adaptive parameters based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adjusts how the algorithm behaves based on whether it's improving
    /// or not. It changes how quickly pheromones evaporate and how strongly new ones are deposited.
    /// </para>
    /// </remarks>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        UpdatePheromoneEvaporationRate(currentStepData, previousStepData);
        UpdatePheromoneIntensity(currentStepData, previousStepData);
    }

    /// <summary>
    /// Updates the pheromone evaporation rate based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method changes how quickly pheromones evaporate. If the algorithm is
    /// improving, it might increase the evaporation rate to focus more on new solutions. If it's not improving,
    /// it might decrease the rate to explore more widely.
    /// </para>
    /// </remarks>
    private void UpdatePheromoneEvaporationRate(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        double currentRate = NumOps.ToDouble(_currentPheromoneEvaporationRate);

        if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
        {
            currentRate *= _antColonyOptions.PheromoneEvaporationRateIncrease;
        }
        else
        {
            currentRate *= _antColonyOptions.PheromoneEvaporationRateDecay;
        }

        currentRate = Math.Max(_antColonyOptions.MinPheromoneEvaporationRate, Math.Min(_antColonyOptions.MaxPheromoneEvaporationRate, currentRate));
        _currentPheromoneEvaporationRate = NumOps.FromDouble(currentRate);
    }

    /// <summary>
    /// Updates the pheromone intensity based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adjusts how strongly new pheromones are deposited. If the algorithm
    /// is improving, it might increase the intensity to reinforce good paths. If it's not improving, it might
    /// decrease the intensity to allow for more exploration.
    /// </para>
    /// </remarks>
    private void UpdatePheromoneIntensity(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        double currentIntensity = NumOps.ToDouble(_currentPheromoneIntensity);

        if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
        {
            currentIntensity *= _antColonyOptions.PheromoneIntensityIncrease;
        }
        else
        {
            currentIntensity *= _antColonyOptions.PheromoneIntensityDecay;
        }

        currentIntensity = Math.Max(_antColonyOptions.MinPheromoneIntensity, Math.Min(_antColonyOptions.MaxPheromoneIntensity, currentIntensity));
        _currentPheromoneIntensity = NumOps.FromDouble(currentIntensity);
    }

    /// <summary>
    /// Performs the main optimization process using the Ant Colony Optimization algorithm.
    /// </summary>
    /// <param name="inputData">The input data for the optimization process.</param>
    /// <returns>The result of the optimization process.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the heart of the Ant Colony Optimization algorithm. It simulates ants
    /// exploring different paths (solutions) over multiple iterations. Each ant builds a solution, then the best
    /// solutions are used to update the pheromone trails. This process repeats until a good solution is found or
    /// the maximum number of iterations is reached.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        Random = StartRun();
        int dimensions = InputHelper<T, TInput>.GetInputSize(inputData.XTrain);
        var pheromones = InitializePheromones(dimensions);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var prevStepData = new OptimizationStepData<T, TInput, TOutput>();
        var currentStepData = new OptimizationStepData<T, TInput, TOutput>();

        for (int iteration = 0; iteration < Options.MaxIterations; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            var solutions = new List<IFullModel<T, TInput, TOutput>>();
            var scores = new List<T>();

            for (int ant = 0; ant < _antColonyOptions.AntCount; ant++)
            {
                var solution = ConstructSolution(pheromones, inputData.XTrain);
                solutions.Add(solution);

                currentStepData = EvaluateSolution(solution, inputData);
                scores.Add(currentStepData.FitnessScore);
                UpdateBestSolution(currentStepData, ref bestStepData);
            }

            // Update pheromones
            UpdatePheromones(pheromones, solutions, scores);

            // Update adaptive parameters
            UpdateAdaptiveParameters(currentStepData, prevStepData);

            if (UpdateIterationHistoryAndCheckEarlyStopping(iteration, bestStepData))
            {
                break; // Early stopping criteria met, exit the loop
            }

            prevStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Initializes the pheromone matrix for the Ant Colony Optimization algorithm.
    /// </summary>
    /// <param name="dimensions">The number of dimensions (features) in the problem space.</param>
    /// <returns>A matrix representing the initial pheromone levels between features.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a starting point for the ants' trails. It sets up a grid
    /// where each cell represents how attractive it is to go from one feature to another. Initially, all paths
    /// are equally attractive.</para>
    /// </remarks>
    private Matrix<T> InitializePheromones(int dimensions)
    {
        var pheromones = new Matrix<T>(dimensions, dimensions);
        pheromones.AsWritableSpan().Fill(NumOps.One);
        return pheromones;
    }

    /// <summary>
    /// Constructs a solution (model) based on the current pheromone levels and input data.
    /// </summary>
    /// <param name="pheromones">The current pheromone matrix.</param>
    /// <param name="xTrain">The input training data.</param>
    /// <returns>A model representing a potential solution.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method simulates an ant's journey to build a solution. It chooses features
    /// to include in the model based on the pheromone levels and the input data.</para>
    /// </remarks>
    private IFullModel<T, TInput, TOutput> ConstructSolution(Matrix<T> pheromones, TInput xTrain)
    {
        var dimensions = InputHelper<T, TInput>.GetInputSize(xTrain);

        // Create a base model with InitializeRandomSolution
        var model = SpawnIndividual(xTrain);
        // Parameters should match the model's expected parameter count (features + intercept)
        int paramCount = (int)InterfaceGuard.Parameterizable(model).ParameterCount;
        var parameters = new Vector<T>(paramCount);

        var visited = new bool[dimensions];
        int current = Random.Next(dimensions);
        visited[current] = true;

        for (int i = 0; i < dimensions; i++)
        {
            int next = SelectNextFeature(current, pheromones, xTrain, visited);
            if (next == -1) break; // No more unvisited features

            AssignPathCoefficient(parameters, xTrain, current, next);

            visited[next] = true;
            current = next;
        }

        // Create a new model with updated parameters
        return InterfaceGuard.Parameterizable(model).WithParameters(parameters);
    }

    /// <summary>
    /// Selects the next feature to be included in the solution based on pheromone levels and heuristics.
    /// </summary>
    /// <param name="current">The current feature index.</param>
    /// <param name="pheromones">The pheromone matrix.</param>
    /// <param name="xTrain">The input training data.</param>
    /// <param name="visited">An array indicating which features have already been visited.</param>
    /// <returns>The index of the next selected feature, or -1 if no unvisited features remain.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method decides which feature the "ant" should choose next when building
    /// its solution. It uses a combination of pheromone levels (how good this path was in previous iterations)
    /// and a heuristic (a guess at how good this feature might be) to make a weighted random choice.</para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Fused roulette-wheel selection over per-feature pheromones and heuristics")]
    private int SelectNextFeature(int current, Matrix<T> pheromones, TInput xTrain, bool[] visited)
    {
        int dimensions = InputHelper<T, TInput>.GetInputSize(xTrain);
        double alpha = 1.0 - NumOps.ToDouble(_currentPheromoneEvaporationRate);
        double beta = _antColonyOptions.Beta;
        var pheromoneRow = pheromones.GetRowSpan(current);

        // Attractiveness of every edge out of `current`: pheromone^(1 - evaporation) * heuristic^beta, with the
        // heuristic 1 / (1 + |x_current,i|), and zero for features already visited.
        var probabilities = new double[dimensions];
        double total = 0.0;
        for (int i = 0; i < dimensions; i++)
        {
            if (visited[i]) continue;
            double xVal = NumOps.ToDouble(InputHelper<T, TInput>.GetElement(xTrain, current, i));
            double heuristic = 1.0 / (1.0 + Math.Abs(xVal));
            double pher = NumOps.ToDouble(pheromoneRow[i]);
            double prob = Math.Pow(pher, alpha) * Math.Pow(heuristic, beta);
            probabilities[i] = prob;
            total += prob;
        }

        // If all features are visited or total probability is zero, return -1
        if (total == 0.0)
        {
            return -1;
        }

        // Roulette wheel: the first unvisited feature whose running total reaches the draw.
        double target = Random.NextDouble() * total;
        double running = 0.0;
        int lastUnvisited = -1;
        for (int i = 0; i < dimensions; i++)
        {
            if (visited[i]) continue;
            lastUnvisited = i;
            running += probabilities[i];
            if (running >= target)
            {
                return i;
            }
        }

        return lastUnvisited;
    }

    /// <summary>
    /// Sets the coefficient of the feature the ant just moved to: pheromone intensity times x_current,next.
    /// </summary>
    private void AssignPathCoefficient(Vector<T> parameters, TInput xTrain, int current, int next)
    {
        parameters[next] = NumOps.Multiply(
            _currentPheromoneIntensity,
            InputHelper<T, TInput>.GetElement(xTrain, current, next));
    }

    /// <summary>
    /// Updates the pheromone levels based on the quality of solutions found in the current iteration.
    /// </summary>
    /// <param name="pheromones">The pheromone matrix to be updated.</param>
    /// <param name="solutions">The list of solutions (models) found in the current iteration.</param>
    /// <param name="scores">The matching scores from this iteration only.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adjusts the pheromone levels after all ants have built their
    /// solutions. It first reduces all pheromone levels (evaporation), then increases pheromone levels on
    /// paths used by good solutions. This helps guide future ants towards promising areas of the solution space.</para>
    /// </remarks>
    private void UpdatePheromones(Matrix<T> pheromones, List<IFullModel<T, TInput, TOutput>> solutions, IReadOnlyList<T> scores)
    {
        // === Partially Vectorized Pheromone Update using IEngine (Phase B: US-GPU-015) ===

        // Evaporation: Apply (1 - evaporationRate) to each element in-place
        var evaporationFactor = NumOps.Subtract(NumOps.One, _currentPheromoneEvaporationRate);
        var engine = Engine;
        var evaporated = engine.MatrixMultiplyScalar(pheromones, evaporationFactor);

        // Deposit: solution k adds deposit_k * |w_k,i| to every edge i -> j (i != j) among its first
        // min(features, parameters) coordinates. The pheromone matrix covers features only, not the intercept.
        int pheromoneSize = pheromones.Rows;
        var increment = new Tensor<T>(new[] { pheromoneSize, pheromones.Columns });
        var amounts = DepositAmounts(scores);
        for (int k = 0; k < solutions.Count; k++)
        {
            var parameters = InterfaceGuard.Parameterizable(solutions[k]).GetParameters();
            int paramLimit = Math.Min(pheromoneSize, parameters.Length);
            var scaled = (Vector<T>)engine.Multiply(engine.Abs(parameters), amounts[k]);

            var source = new Vector<T>(pheromoneSize);
            scaled.AsSpan().Slice(0, paramLimit).CopyTo(source.AsWritableSpan());
            var target = new Vector<T>(pheromones.Columns);
            target.AsWritableSpan().Slice(0, Math.Min(paramLimit, pheromones.Columns)).Fill(NumOps.One);

            increment = engine.TensorAdd(increment, engine.TensorOuter(source.AsTensor(), target.AsTensor()));
        }

        // No self-edges: take the diagonal back off.
        var deposits = new Matrix<T>(pheromoneSize, pheromones.Columns);
        increment.AsSpan().CopyTo(deposits.AsWritableSpan());
        deposits = engine.MatrixSubtract(deposits, Matrix<T>.CreateDiagonal(deposits.Diagonal()));

        engine.MatrixAdd(evaporated, deposits).AsSpan().CopyTo(pheromones.AsWritableSpan());
    }

    // Ties receive equal deposits. Rank only the current ants, since signed losses
    // can make a reciprocal of the raw score negative or unbounded.
    internal T[] DepositAmounts(IReadOnlyList<T> scores)
    {
        if (scores.Count == 0) return Array.Empty<T>();
        var factors = new double[scores.Count];
        using var mask = Engine.TensorIsFinite(new Vector<T>(scores).AsTensor());
        var finite = mask.AsSpan();
        for (int i = 0; i < scores.Count; i++)
        {
            if (finite[i] == AiDotNet.Tensors.Bit.False) continue;
            int rank = 1;
            for (int j = 0; j < scores.Count; j++)
            {
                if (finite[j] == AiDotNet.Tensors.Bit.True && FitnessCalculator.IsBetterFitness(scores[j], scores[i]))
                    rank++;
            }
            factors[i] = 1.0 / rank;
        }
        var weights = new Vector<double>(factors).AsTensor().Cast<T>().ToVector();
        return Engine.Multiply(weights, _currentPheromoneIntensity).ToArray();
    }


    /// <summary>
    /// Gets the current options for the Ant Colony Optimization algorithm.
    /// </summary>
    /// <returns>The current optimization options.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you see what settings the ant colony algorithm is currently using.</para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _antColonyOptions;
    }

    /// <summary>
    /// Creates an ant colony optimizer for minimizing a plain function, with no model attached.
    /// </summary>
    /// <param name="options">The optimizer-specific options. If null, defaults are used.</param>
    public static AntColonyOptimizer<T, TInput, TOutput> CreateForFunction(
        AntColonyOptimizationOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>Backs <see cref="CreateForFunction"/>: the same setup with no model.</summary>
    private AntColonyOptimizer(AntColonyOptimizationOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {
        _currentPheromoneEvaporationRate = NumOps.Zero;
        _currentPheromoneIntensity = NumOps.Zero;

        InitializeAdaptiveParameters();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// ACO-R, the extension of ant colony optimization to continuous domains (Socha and Dorigo,
    /// <i>European Journal of Operational Research</i> 185, 2008). The discrete algorithm's
    /// pheromone table becomes an ARCHIVE of the best solutions found, and an ant builds a new
    /// solution by choosing one archived solution as a guide and sampling around it.
    /// </para>
    /// <para>
    /// The width it samples with is the average distance from that guide to the rest of the
    /// archive, so the colony contracts automatically as the archive converges - the same
    /// self-scaling property differential evolution gets from its population, arrived at by a
    /// different route.
    /// </para>
    /// <para>
    /// Evaporation appears as the archive's fixed size: a new solution enters only by displacing
    /// the worst, so old information leaves exactly as fast as new information arrives.
    /// </para>
    /// <para>
    /// <paramref name="tolerance"/> stops the run once the archive's spread falls below it.
    /// </para>
    /// </remarks>
    public Vector<T> Minimize(
        Vector<T> initialParameters, Func<Vector<T>, T> objective, int maxIterations, T tolerance)
    {
        ValidateMinimizeArguments(initialParameters, objective, maxIterations, tolerance);

        var search = new DerivativeFreeSearch(objective, NumOps, initialParameters);
        var random = CreateSearchRandom();

        int n = initialParameters.Length;
        int ants = Math.Max(2, _antColonyOptions.AntCount);
        int archiveSize = Math.Max(4, ants);

        double stop = Convert.ToDouble(tolerance);

        // The locality parameter q of Socha and Dorigo: small values concentrate the guide choice
        // on the very best archived solutions, larger ones spread it out.
        const double locality = 0.2;

        // Socha and Dorigo's xi, which scales the sampling width against the archive's spread.
        // Deliberately NOT the pheromone evaporation rate: that option governs the discrete
        // algorithm's pheromone decay, a different quantity on a different scale, and using it
        // here collapses the archive before it has explored anything.
        const double widthScale = 0.85;

        var archive = new List<(Vector<T> Point, double Value)>();

        for (int k = 0; k < archiveSize; k++)
        {
            Vector<T> point;
            if (k == 0)
            {
                point = initialParameters.Clone();
            }
            else
            {
                var offsets = new double[n];
                for (int i = 0; i < n; i++)
                {
                    offsets[i] = NextGaussian(random);
                }
                point = Engine.Add(initialParameters, new Vector<T>(ConversionsHelper.FromDoubles<T>(offsets)));
            }

            archive.Add((point, Convert.ToDouble(search.Evaluate(point))));
        }

        archive.Sort((left, right) => left.Value.CompareTo(right.Value));

        // Rank weights: a Gaussian over the rank, so the best archived solution guides most often.
        var weights = new double[archiveSize];
        double weightTotal = 0.0;

        for (int rank = 0; rank < archiveSize; rank++)
        {
            double scale = locality * archiveSize;
            weights[rank] = Math.Exp(-(rank * rank) / (2.0 * scale * scale))
                / (scale * Math.Sqrt(2.0 * Math.PI));
            weightTotal += weights[rank];
        }

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            for (int ant = 0; ant < ants; ant++)
            {
                int guide = ChooseGuide(random, weights, weightTotal);
                var guidePoint = archive[guide].Point;
                double[] guideDoubles = ConversionsHelper.ToDoubles<T>(guidePoint.AsSpan());
                var spreadDoubles = new double[n];
                for (int other = 0; other < archiveSize; other++)
                {
                    double[] otherDoubles = ConversionsHelper.ToDoubles<T>(archive[other].Point.AsSpan());
                    for (int i = 0; i < n; i++)
                    {
                        spreadDoubles[i] += Math.Abs(otherDoubles[i] - guideDoubles[i]);
                    }
                }

                double scaleFactor = widthScale / Math.Max(1, archiveSize - 1);
                var offsets = new double[n];
                for (int i = 0; i < n; i++)
                {
                    offsets[i] = spreadDoubles[i] * scaleFactor * NextGaussian(random);
                }

                var candidate = Engine.Add(guidePoint, new Vector<T>(ConversionsHelper.FromDoubles<T>(offsets)));

                double value = Convert.ToDouble(search.Evaluate(candidate));

                if (value < archive[archiveSize - 1].Value)
                {
                    archive[archiveSize - 1] = (candidate, value);
                    archive.Sort((left, right) => left.Value.CompareTo(right.Value));
                }
            }

            if (PopulationMeanAbsoluteDeviation(archive.ConvertAll(entry => entry.Point), n) < stop) break;
        }

        return search.BestPoint;
    }

    /// <summary>Picks an archived solution to guide an ant, by its rank weight.</summary>
    private static int ChooseGuide(Random random, double[] weights, double total)
    {
        double target = random.NextDouble() * total;
        double running = 0.0;

        for (int rank = 0; rank < weights.Length; rank++)
        {
            running += weights[rank];
            if (running >= target) return rank;
        }

        return weights.Length - 1;
    }

    /// <summary>The mean absolute deviation of the archive, coordinate by coordinate.</summary>

}
