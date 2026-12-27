using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing;

namespace AiDotNet.Regression;

/// <summary>
/// Implements symbolic regression, which discovers mathematical expressions that best describe the relationship
/// between input features and target values. Unlike traditional regression methods, symbolic regression
/// can discover both the form of the equation and its parameters.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Symbolic regression works by:
/// - Creating a population of mathematical expressions (typically as expression trees)
/// - Evolving these expressions using genetic programming techniques
/// - Evaluating expressions based on how well they fit the data
/// - Selecting the best expressions to create new generations
/// - Eventually converging on an optimal or near-optimal mathematical model
/// 
/// This approach can discover complex, nonlinear relationships without requiring the user
/// to specify the form of the equation in advance.
/// </para>
/// <para><b>For Beginners:</b> Symbolic regression is like having an AI mathematician that invents formulas.
/// 
/// Think of it like this:
/// - Instead of you telling the computer what equation to use (like y = mx + b)
/// - The computer tries thousands of different formulas (like y = x², y = sin(x), etc.)
/// - It tests each formula to see how well it predicts your data
/// - It combines good formulas to make even better ones
/// - Eventually, it finds a formula that best explains your data
/// 
/// For example, when modeling how a plant grows, instead of assuming it follows a linear or
/// exponential pattern, symbolic regression might discover it follows a pattern like
/// "growth = sunlight² × water / (1 + temperature)".
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a symbolic regression to discover mathematical equations
/// var options = new SymbolicRegressionOptions();
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train with genetic programming to evolve expression trees
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SymbolicRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict using the discovered mathematical expression
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Optimization)]
[ModelCategory(ModelCategory.Interpretable)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Genetic Programming: On the Programming of Computers by Means of Natural Selection", "https://doi.org/10.7551/mitpress/3108.001.0001")]
public partial class SymbolicRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Configuration options for the symbolic regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control key aspects of the symbolic regression algorithm, including:
    /// - Population size: The number of mathematical expressions in each generation
    /// - Max generations: How many iterations of evolution to perform
    /// - Mutation rate: The probability of random changes to expressions
    /// - Crossover rate: The probability of combining parts of different expressions
    /// </para>
    /// <para><b>For Beginners:</b> These settings control how your AI mathematician works:
    /// 
    /// - Population size: How many different formulas to test at once
    /// - Max generations: How many rounds of improvement to perform
    /// - Mutation rate: How often to try random changes to formulas
    /// - Crossover rate: How often to combine parts of promising formulas
    /// 
    /// Higher values can lead to better results but take longer to run. Think of it
    /// like giving the AI more time and resources to experiment with different formulas.
    /// </para>
    /// </remarks>
    private readonly SymbolicRegressionOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The calculator used to evaluate the fitness or quality of symbolic models.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This component calculates a score for each mathematical expression based on how well
    /// it fits the training data. Common fitness metrics include R-squared, mean squared error,
    /// or adjusted R-squared.
    /// </para>
    /// <para><b>For Beginners:</b> This is like a judge in a contest of formulas.
    /// 
    /// The fitness calculator:
    /// - Tests each formula against your actual data
    /// - Gives it a score based on how accurately it predicts the results
    /// - Helps decide which formulas to keep and which to discard
    /// 
    /// Higher scores mean the formula better explains your data pattern.
    /// </para>
    /// </remarks>
    private readonly IFitnessCalculator<T, Matrix<T>, Vector<T>> _fitnessCalculator;

    /// <summary>
    /// The preprocessing pipeline that handles data transformation before training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The preprocessing pipeline combines multiple data transformation steps (normalization,
    /// feature selection, encoding, etc.) into a single, sklearn-style pipeline that can
    /// fit and transform data consistently.
    /// </para>
    /// <para><b>For Beginners:</b> This is like a data preparation assembly line.
    ///
    /// Think of it like this:
    /// - Your raw data goes in one end
    /// - It passes through various transformation steps (scaling, encoding, etc.)
    /// - Clean, ready-to-use data comes out the other end
    ///
    /// The pipeline remembers how it transformed your training data so it can
    /// apply the exact same transformations to new data during predictions.
    /// </para>
    /// </remarks>
    private PreprocessingPipeline<T, Matrix<T>, Matrix<T>>? _preprocessingPipeline;

    // The fitted pipeline as JSON: generated model state persists it, and a restored instance rebuilds its pipeline
    // from it on first use, so a model persisted directly keeps the preprocessing its expression was fitted on.
    private string? _fittedPipelineJson;

    // The fit that _preprocessingPipeline holds, null while it is only configured. After a load it differs from the
    // restored one above, which belongs to the expression.
    [Scratch]
    private string? _heldPipelineJson;

    /// <summary>
    /// The component that detects when a satisfactory model has been found.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The fit detector monitors the evolution process and can terminate it early
    /// if a model with sufficient accuracy has been found, saving computational resources.
    /// </para>
    /// <para><b>For Beginners:</b> This is like knowing when to stop looking for a better solution.
    /// 
    /// Think of it as:
    /// - A quality inspector who checks each formula
    /// - When a formula is good enough (meets your accuracy needs)
    /// - It signals that we can stop searching and use this formula
    /// 
    /// This saves time by avoiding unnecessary additional calculations when
    /// you've already found a formula that works well enough.
    /// </para>
    /// </remarks>
    private readonly IFitDetector<T, Matrix<T>, Vector<T>> _fitDetector;

    /// <summary>
    /// The component responsible for identifying and removing outliers from the data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Outlier removal identifies and handles data points that deviate significantly from
    /// the norm. These outliers could otherwise disproportionately influence the model.
    /// </para>
    /// <para><b>For Beginners:</b> This removes unusual data points that might throw off the results.
    /// 
    /// It's like:
    /// - Picking out the wildly incorrect measurements in your data
    /// - Setting them aside so they don't confuse the formula-finding process
    /// - Ensuring your formula fits the typical pattern, not the exceptions
    /// 
    /// For example, if measuring typical household income and your data includes a billionaire,
    /// the outlier removal might identify this as an extreme value that shouldn't influence
    /// the general pattern.
    /// </para>
    /// </remarks>
    private readonly IOutlierRemoval<T, Matrix<T>, Vector<T>> _outlierRemoval;


    /// <summary>
    /// The best symbolic model found during the optimization process.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This model represents the mathematical expression that best fits the training data
    /// according to the fitness calculator. It is used to make predictions on new data.
    /// </para>
    /// <para><b>For Beginners:</b> This is your winning formula.
    /// 
    /// After trying thousands of formulas:
    /// - This is the champion that performed best on your data
    /// - It captures the mathematical relationship between your inputs and outputs
    /// - It's used to make predictions for new data points
    /// 
    /// This formula is the actual "product" of symbolic regression - a mathematical
    /// expression that describes your data pattern.
    /// </para>
    /// </remarks>
    private IFullModel<T, Matrix<T>, Vector<T>>? _bestModel;

    /// <summary>
    /// The fitness score of the best model found.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This value represents how well the best model fits the training data according to
    /// the fitness calculator. It is useful for comparing different models or tracking
    /// improvement over time.
    /// </para>
    /// <para><b>For Beginners:</b> This is the score of your winning formula.
    /// 
    /// Think of it as:
    /// - A rating from 0 to 1 (for many fitness measures)
    /// - Higher numbers usually mean better performance
    /// - It tells you how confident you can be in the model's predictions
    /// 
    /// For example, an R-squared value of 0.95 means your formula explains about 95%
    /// of the variation in your data, which is typically very good.
    /// </para>
    /// </remarks>
    private T _bestFitness;

    /// <summary>
    /// Gets the best symbolic model discovered during optimization.
    /// </summary>
    /// <remarks>
    /// This is the bare expression, fitted on the training data AFTER the constructor's preprocessing pipeline: when a
    /// pipeline is configured it reads transformed features (and their column order), so pass it pipeline output, or
    /// call <see cref="Predict"/> on this model, which applies the fitted pipeline to raw inputs first. Without a
    /// pipeline it reads raw inputs, as before.
    /// </remarks>
    public IFullModel<T, Matrix<T>, Vector<T>>? BestModel => _bestModel;

    /// <summary>
    /// Gets the fitness score of the best model discovered during optimization.
    /// </summary>
    public T BestFitness => _bestFitness;

    /// <summary>
    /// Creates a new symbolic regression model.
    /// </summary>
    /// <param name="options">
    /// Optional configuration settings for the symbolic regression model. These settings control aspects like:
    /// - The population size and number of generations for the genetic algorithm
    /// - The mutation and crossover rates for evolving expressions
    /// - The complexity penalty to prefer simpler expressions
    /// If not provided, default options will be used.
    /// </param>
    /// <param name="regularization">
    /// Optional regularization method to prevent overfitting.
    /// If not provided, no additional regularization will be applied.
    /// </param>
    /// <param name="fitnessCalculator">
    /// Optional calculator for evaluating model fitness.
    /// If not provided, R-squared will be used as the fitness metric.
    /// </param>
    /// <param name="fitDetector">
    /// Optional component for detecting when a satisfactory model has been found.
    /// If not provided, the default fit detector will be used.
    /// </param>
    /// <param name="outlierRemoval">
    /// Optional component for identifying and removing outliers.
    /// If not provided, no outlier removal will be performed.
    /// </param>
    /// <param name="preprocessingPipeline">
    /// Optional preprocessing pipeline for data transformation before training.
    /// If not provided, no preprocessing will be applied.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new symbolic regression model with the specified components.
    /// If components are not provided, default implementations are used. It initializes the
    /// genetic algorithm optimizer with the configured population size, generations, and rates.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up your AI formula discoverer.
    ///
    /// Think of it like assembling a team of specialists:
    /// - The options define the overall strategy
    /// - The fitness calculator evaluates each formula
    /// - The preprocessing pipeline prepares your data (normalization, feature selection, etc.)
    /// - The fit detector knows when to stop searching
    /// - The optimizer manages the evolution of formulas
    ///
    /// You can use the default team members (by not specifying them) or bring in your own
    /// specialists with different approaches to each task.
    /// </para>
    /// </remarks>
    public SymbolicRegression(
        SymbolicRegressionOptions? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null,
        IFitnessCalculator<T, Matrix<T>, Vector<T>>? fitnessCalculator = null,
        IFitDetector<T, Matrix<T>, Vector<T>>? fitDetector = null,
        IOutlierRemoval<T, Matrix<T>, Vector<T>>? outlierRemoval = null,
        PreprocessingPipeline<T, Matrix<T>, Matrix<T>>? preprocessingPipeline = null)
        : base(options, regularization)
    {
        _options = options ?? new SymbolicRegressionOptions();
        _fitnessCalculator = fitnessCalculator ?? new RSquaredFitnessCalculator<T, Matrix<T>, Vector<T>>();
        _fitDetector = fitDetector ?? new DefaultFitDetector<T, Matrix<T>, Vector<T>>();
        _outlierRemoval = outlierRemoval ?? new NoOutlierRemoval<T, Matrix<T>, Vector<T>>();
        _preprocessingPipeline = preprocessingPipeline;
        _bestFitness = _fitnessCalculator.IsHigherScoreBetter ? NumOps.MinValue : NumOps.MaxValue;
    }

    public override bool SupportsParameterInitialization => false;

    /// <summary>Koza's (1992) tournament size for selecting parents.</summary>
    private const int TournamentSize = 7;

    /// <summary>Depth range of the ramped half-and-half initial population (Koza 1992: 2 to 6).</summary>
    private const int MinInitialDepth = 2, MaxInitialDepth = 6;

    /// <summary>Koza's (1992) depth limit on offspring; a deeper child is replaced by a copy of its parent.</summary>
    private const int MaxTreeDepth = 17;

    /// <summary>Node-count cap that prevents exponential depth-17 bloat while keeping deep skewed expressions allowed.</summary>
    private const int MaxTreeNodes = 63;

    /// <summary>Light parsimony pressure (Poli et al. 2008) that prefers compact generalizing trees over bloated ones.</summary>
    private const double ParsimonyCoefficient = 1e-4;

    /// <summary>Stop evolution early when the best penalized fitness has not improved for this many generations.</summary>
    private const int StagnationGenerations = 100;

    /// <summary>Safety margin added around training feature ranges for interval-arithmetic pole rejection.</summary>
    private const double IntervalMarginFraction = 0.2;

    /// <summary>Largest depth of the random subtree a mutation grafts in.</summary>
    private const int MutationSubtreeDepth = 4;

    /// <summary>
    /// The best expression in prefix order, two entries per node: <c>(int)ExpressionNodeType</c> and the node value
    /// (the constant, or the feature index of a variable). It is what persists; <see cref="BestModel"/> is rebuilt from it.
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private Vector<T>? _expressionCode;

    /// <summary>One node of an evolving expression, in the vocabulary of <see cref="ExpressionTree{T, TInput, TOutput}"/>.</summary>
    private sealed class GpNode
    {
        public ExpressionNodeType Type;
        public double Value;
        public GpNode? Left, Right;

        public GpNode Clone() => new GpNode { Type = Type, Value = Value, Left = Left?.Clone(), Right = Right?.Clone() };

        public int Depth => 1 + Math.Max(Left?.Depth ?? 0, Right?.Depth ?? 0);

        public int NodeCount => 1 + (Left?.NodeCount ?? 0) + (Right?.NodeCount ?? 0);

        public void Collect(List<GpNode> nodes)
        {
            nodes.Add(this);
            Left?.Collect(nodes);
            Right?.Collect(nodes);
        }
    }

    private static readonly ExpressionNodeType[] Functions =
    {
        ExpressionNodeType.Add, ExpressionNodeType.Subtract, ExpressionNodeType.Multiply, ExpressionNodeType.Divide
    };

    /// <summary>
    /// Evolves an expression by genetic programming (Koza 1992) with linear scaling (Keijzer 2003).
    /// </summary>
    /// <param name="x">The training features.</param>
    /// <param name="y">The training targets.</param>
    /// <remarks>
    /// <para>
    /// Expressions are trees over the function set {+, -, *, /} (protected division; an expression that is not finite, or
    /// whose divisor can be 0 within the ranges of the training features by interval arithmetic (Keijzer 2003), has
    /// the worst fitness) and the terminals x_0 .. x_(d-1) and ephemeral random constants uniform on [-1, 1]. The
    /// initial population of <see cref="SymbolicRegressionOptions.PopulationSize"/> is ramped half-and-half over
    /// depths 2 to 6. An expression's fitness is the mean squared error of <c>a + b f(x)</c> with a and b the least-
    /// squares intercept and slope of y on f(x) (linear scaling, which makes the search invariant to the target's
    /// offset and scale).
    /// </para>
    /// <para>
    /// Each generation keeps its best expression and fills the rest by tournament selection (size 7): with
    /// probability <see cref="SymbolicRegressionOptions.CrossoverRate"/> a child swaps a random subtree of one parent
    /// for one of another; otherwise, with probability <see cref="SymbolicRegressionOptions.MutationRate"/>, a random
    /// subtree is replaced by a new random tree of depth at most 4; otherwise the parent is copied. A child deeper
    /// than 17 is replaced by its parent. Evolution stops after <see cref="SymbolicRegressionOptions.MaxGenerations"/>
    /// generations, or once the best expression's mean squared error divided by the variance of y falls to
    /// <see cref="SymbolicRegressionOptions.FitnessThreshold"/>. The model is the best expression, scaled:
    /// <c>a + b * f(x)</c>.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        // The constructor's components act on the training data and on the evolved model, as in the other regressions:
        // outlier removal first, then the preprocessing pipeline (fitted here, applied again in Predict).
        var (cleanX, cleanY) = _outlierRemoval.RemoveOutliers(x, y);
        // A copy is fitted and kept only with its expression: training that is refused must leave the fitted model as it was.
        var pipeline = CurrentPipeline()?.CopyToFit();
        var trainX = pipeline is null ? cleanX : pipeline.FitTransform(cleanX);
        if (pipeline is not null) AiDotNet.Helpers.RegressionTrainingRows.Validate(trainX, cleanY);
        string? pipelineJson = pipeline?.ToJson();
        Evolve(trainX, cleanY);
        _preprocessingPipeline = pipeline;
        _fittedPipelineJson = _heldPipelineJson = pipelineJson;

        // The expression needs no support vectors; the empty table keeps the number of columns, as in the base class.
        SupportVectors = new Matrix<T>(0, x.Columns);

        // The fitness calculator scores the final expression and the fit detector diagnoses it, both on the data the
        // expression was fitted to.
        var evaluation = RegressionEvaluation<T>.Evaluate(Expression().Predict(trainX), trainX, cleanY);
        _bestFitness = _fitnessCalculator.CalculateFitnessScore(evaluation);
        FitDetection = _fitDetector.DetectFit(evaluation);
    }

    private bool HasPipeline => CurrentPipeline() is not null;

    // The pipeline the expression was fitted with, or the configured one before any fit. A load restores it as JSON only,
    // which replaces what this instance was fitted with before.
    private PreprocessingPipeline<T, Matrix<T>, Matrix<T>>? CurrentPipeline()
    {
        if (string.Equals(_fittedPipelineJson, _heldPipelineJson, StringComparison.Ordinal)) return _preprocessingPipeline;
        if (_fittedPipelineJson is not { Length: > 0 } json) return null;

        _preprocessingPipeline = PreprocessingPipeline<T, Matrix<T>, Matrix<T>>.FromJson(json);
        _heldPipelineJson = json;
        return _preprocessingPipeline;
    }

    /// <summary>
    /// Checks the raw rows. A configured pipeline may fill in missing features, so then only its output must be complete.
    /// </summary>
    /// <param name="x">The rows to learn from.</param>
    /// <param name="y">One target per row.</param>
    protected override void ValidateInputs(Matrix<T> x, Vector<T> y)
        => AiDotNet.Helpers.RegressionTrainingRows.Validate(x, y, missingFeaturesAllowed: HasPipeline);

    /// <summary>The fit detector's diagnosis of the last trained expression on its training data.</summary>
    internal FitDetectorResult<T>? FitDetection { get; private set; }

    private Matrix<T> Preprocess(Matrix<T> x)
    {
        if (CurrentPipeline() is not { } pipeline) return x;

        var rows = pipeline.Transform(x);
        AiDotNet.Helpers.RegressionTrainingRows.ValidateQuery(rows, fitted: true, featureCount: 0);
        return rows;
    }

    private void Evolve(Matrix<T> x, Vector<T> y)
    {
        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);
        int features = x.Columns;
        var random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        double meanY = target.Average();
        double varianceY = target.Sum(v => (v - meanY) * (v - meanY)) / target.Length;

        int size = Math.Max(2, _options.PopulationSize);
        var population = new GpNode[size];
        for (int i = 0; i < size; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            int depth = MinInitialDepth + i % (MaxInitialDepth - MinInitialDepth + 1);
            population[i] = RandomTree(random, features, depth, full: i % 2 == 0);
        }

        // Expand training feature intervals by a safety margin so Keijzer's (2003) interval check rejects
        // rational expressions with a division-by-zero pole just outside the training bounding box.
        var ranges = Array.ConvertAll(columns, column =>
        {
            double low = column.Min();
            double high = column.Max();
            double span = high > low ? high - low : Math.Max(1.0, Math.Abs(low));
            double pad = IntervalMarginFraction * span;
            return (Low: low - pad, High: high + pad);
        });
        double parsimonyScale = ParsimonyCoefficient * varianceY;
        var rawMse = new double[size];
        var selectionFitness = new double[size];
        void ScorePopulation()
        {
            for (int i = 0; i < size; i++)
            {
                double mse = Fitness(population[i], columns, ranges, target).Mse;
                rawMse[i] = mse;
                selectionFitness[i] = double.IsPositiveInfinity(mse)
                    ? double.PositiveInfinity
                    : mse + parsimonyScale * population[i].NodeCount;
            }
        }

        ScorePopulation();
        double bestSeen = selectionFitness[ArgMin(selectionFitness)];
        double improvementFloor = 1e-9 * Math.Max(1.0, varianceY);
        int stagnantGenerations = 0;
        for (int generation = 0; generation < _options.MaxGenerations; generation++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            int elite = ArgMin(selectionFitness);
            if (rawMse[elite] <= _options.FitnessThreshold * varianceY)
            {
                break;
            }

            if (selectionFitness[elite] + improvementFloor < bestSeen)
            {
                bestSeen = selectionFitness[elite];
                stagnantGenerations = 0;
            }
            else if (++stagnantGenerations >= StagnationGenerations)
            {
                break;
            }

            var next = new GpNode[size];
            next[0] = population[elite].Clone();
            for (int i = 1; i < size; i++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                var parent = population[Tournament(random, selectionFitness)];
                double draw = random.NextDouble();
                GpNode child;
                if (draw < _options.CrossoverRate)
                {
                    var donor = population[Tournament(random, selectionFitness)];
                    child = Replace(parent, RandomNode(random, parent), RandomNode(random, donor).Clone());
                }
                else if (draw < _options.CrossoverRate + _options.MutationRate)
                {
                    child = Replace(parent, RandomNode(random, parent),
                        RandomTree(random, features, 1 + random.Next(MutationSubtreeDepth), full: false));
                }
                else
                {
                    child = parent.Clone();
                }

                next[i] = child.Depth > MaxTreeDepth || child.NodeCount > MaxTreeNodes ? parent.Clone() : child;
            }

            population = next;
            ScorePopulation();
        }

        int best = ArgMin(selectionFitness);
        var (_, intercept, slope) = Fitness(population[best], columns, ranges, target);

        // The configured regularization shrinks the scaling slope b of a + b f(x) (the intercept is not penalized,
        // as in ridge/lasso), and a is refitted to the shrunk slope.
        var bestValues = Evaluate(population[best], columns, target.Length);
        double meanF = bestValues.Average();
        double shrunk = NumOps.ToDouble(Regularization.Regularize(new Vector<T>(new[] { NumOps.FromDouble(slope) }))[0]);
        if (!double.IsNaN(shrunk) && !double.IsInfinity(shrunk) && shrunk != slope)
        {
            slope = shrunk;
            intercept = meanY - slope * meanF;
        }

        var scaled = new GpNode
        {
            Type = ExpressionNodeType.Add,
            Left = new GpNode { Type = ExpressionNodeType.Constant, Value = intercept },
            Right = new GpNode
            {
                Type = ExpressionNodeType.Multiply,
                Left = new GpNode { Type = ExpressionNodeType.Constant, Value = slope },
                Right = population[best]
            }
        };

        // Kept together: a fit that is stopped leaves the earlier expression with the seed it came from
        UsedSeed = usedSeed;
        _expressionCode = Encode(scaled);
        _bestModel = Decode(_expressionCode);
    }

    private static int ArgMin(double[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] < values[best]) best = i;
        }

        return best;
    }

    /// <summary>The index of the fittest of <see cref="TournamentSize"/> uniformly drawn individuals (the first drawn on ties).</summary>
    private static int Tournament(Random random, double[] fitness)
    {
        int best = random.Next(fitness.Length);
        for (int k = 1; k < TournamentSize; k++)
        {
            int candidate = random.Next(fitness.Length);
            if (fitness[candidate] < fitness[best]) best = candidate;
        }

        return best;
    }

    /// <summary>A random tree of the given depth: "full" fills every branch to it, "grow" may stop early.</summary>
    private static GpNode RandomTree(Random random, int features, int depth, bool full)
    {
        bool terminal = depth <= 1 || (!full && random.NextDouble() < features / (double)(features + Functions.Length));
        if (terminal)
        {
            return random.NextDouble() < 0.5
                ? new GpNode { Type = ExpressionNodeType.Variable, Value = random.Next(features) }
                : new GpNode { Type = ExpressionNodeType.Constant, Value = random.NextDouble() * 2.0 - 1.0 };
        }

        return new GpNode
        {
            Type = Functions[random.Next(Functions.Length)],
            Left = RandomTree(random, features, depth - 1, full),
            Right = RandomTree(random, features, depth - 1, full)
        };
    }

    private static GpNode RandomNode(Random random, GpNode tree)
    {
        var nodes = new List<GpNode>();
        tree.Collect(nodes);
        return nodes[random.Next(nodes.Count)];
    }

    /// <summary>A copy of <paramref name="tree"/> with the subtree <paramref name="target"/> replaced.</summary>
    private static GpNode Replace(GpNode tree, GpNode target, GpNode replacement)
    {
        if (ReferenceEquals(tree, target)) return replacement;
        return new GpNode
        {
            Type = tree.Type,
            Value = tree.Value,
            Left = tree.Left is null ? null : Replace(tree.Left, target, replacement),
            Right = tree.Right is null ? null : Replace(tree.Right, target, replacement)
        };
    }

    /// <summary>The expression's value on every row.</summary>
    private static double[] Evaluate(GpNode node, double[][] columns, int rows)
    {
        switch (node.Type)
        {
            case ExpressionNodeType.Constant:
            {
                var constant = new double[rows];
                for (int i = 0; i < rows; i++) constant[i] = node.Value;
                return constant;
            }
            case ExpressionNodeType.Variable:
                return columns[(int)node.Value];
        }

        var left = Evaluate(node.Left!, columns, rows);
        var right = Evaluate(node.Right!, columns, rows);
        var result = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            result[i] = node.Type switch
            {
                ExpressionNodeType.Add => left[i] + right[i],
                ExpressionNodeType.Subtract => left[i] - right[i],
                ExpressionNodeType.Multiply => left[i] * right[i],
                // gplearn's protected division (Koza 1992): 1 when |denominator| <= 0.001.
                _ => Math.Abs(right[i]) > ExpressionTree<T, Matrix<T>, Vector<T>>.ProtectedDivisionThreshold ? left[i] / right[i] : 1.0
            };
        }

        return result;
    }

    /// <summary>
    /// The interval arithmetic of Keijzer (2003): bounds of the expression over the training range of every feature. False
    /// when a divisor can be 0 somewhere in those ranges, or a bound is not finite. Such an expression can fit every training
    /// row and still have a pole right between two of them, which the protected division hides.
    /// </summary>
    private static bool TryBound(GpNode node, (double Low, double High)[] ranges, out double low, out double high)
    {
        if (node.Type == ExpressionNodeType.Constant)
        {
            low = high = node.Value;
            return true;
        }

        if (node.Type == ExpressionNodeType.Variable)
        {
            (low, high) = ranges[(int)node.Value];
            return true;
        }

        low = high = 0.0;
        if (node.Left is not { } left || node.Right is not { } right
            || !TryBound(left, ranges, out double leftLow, out double leftHigh)
            || !TryBound(right, ranges, out double rightLow, out double rightHigh))
        {
            return false;
        }

        switch (node.Type)
        {
            case ExpressionNodeType.Add:
                (low, high) = (leftLow + rightLow, leftHigh + rightHigh);
                break;
            case ExpressionNodeType.Subtract:
                (low, high) = (leftLow - rightHigh, leftHigh - rightLow);
                break;
            default:
                if (node.Type == ExpressionNodeType.Divide)
                {
                    const double Threshold = ExpressionTree<T, Matrix<T>, Vector<T>>.ProtectedDivisionThreshold;
                    if (rightLow <= Threshold && rightHigh >= -Threshold) return false;
                    (rightLow, rightHigh) = (1.0 / rightHigh, 1.0 / rightLow);
                }

                double a = leftLow * rightLow, b = leftLow * rightHigh, c = leftHigh * rightLow, d = leftHigh * rightHigh;
                low = Math.Min(Math.Min(a, b), Math.Min(c, d));
                high = Math.Max(Math.Max(a, b), Math.Max(c, d));
                break;
        }

        return !double.IsNaN(low) && !double.IsInfinity(low) && !double.IsNaN(high) && !double.IsInfinity(high);
    }

    /// <summary>
    /// Linear-scaling fitness (Keijzer 2003): the mean squared error of <c>a + b f(x)</c> for the least-squares a and b,
    /// or +infinity when the expression is not finite on every row, or may be undefined between them.
    /// </summary>
    private static (double Mse, double Intercept, double Slope) Fitness(
        GpNode tree, double[][] columns, (double Low, double High)[] ranges, double[] y)
    {
        // Every generation spends its time here, on one expression after another
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        int n = y.Length;
        if (!TryBound(tree, ranges, out _, out _)) return (double.PositiveInfinity, y.Average(), 0.0);
        var f = Evaluate(tree, columns, n);
        double meanF = 0.0, meanY = 0.0;
        for (int i = 0; i < n; i++)
        {
            if (double.IsNaN(f[i]) || double.IsInfinity(f[i])) return (double.PositiveInfinity, meanY, 0.0);
            meanF += f[i];
            meanY += y[i];
        }

        meanF /= n;
        meanY /= n;
        double covariance = 0.0, variance = 0.0;
        for (int i = 0; i < n; i++)
        {
            covariance += (f[i] - meanF) * (y[i] - meanY);
            variance += (f[i] - meanF) * (f[i] - meanF);
        }

        double slope = variance > 0.0 && !double.IsInfinity(variance) ? covariance / variance : 0.0;
        double intercept = meanY - slope * meanF;
        double mse = 0.0;
        for (int i = 0; i < n; i++)
        {
            double r = y[i] - intercept - slope * f[i];
            mse += r * r;
        }

        mse /= n;
        return (double.IsNaN(mse) || double.IsInfinity(mse) ? double.PositiveInfinity : mse, intercept, slope);
    }

    [AiDotNet.Attributes.ScalarKernel("Serializes one expression node per entry in prefix order; a tree walk has no array form.")]
    private Vector<T> Encode(GpNode root)
    {
        var nodes = new List<GpNode>();
        root.Collect(nodes);
        var code = new List<T>(2 * nodes.Count);
        foreach (var node in nodes)
        {
            code.Add(NumOps.FromDouble((int)node.Type));
            code.Add(NumOps.FromDouble(node.Value));
        }

        return new Vector<T>(code);
    }

    /// <summary>Rebuilds the <see cref="ExpressionTree{T, TInput, TOutput}"/> from its prefix code.</summary>
    private static ExpressionTree<T, Matrix<T>, Vector<T>> Decode(Vector<T> code)
    {
        int position = 0;
        var values = DecisionTreeRegression<T>.ToDoubles(code);
        ExpressionTree<T, Matrix<T>, Vector<T>> Read()
        {
            var type = (ExpressionNodeType)(int)values[position];
            double value = values[position + 1];
            position += 2;
            if (type is ExpressionNodeType.Constant or ExpressionNodeType.Variable)
            {
                return new ExpressionTree<T, Matrix<T>, Vector<T>>(type, MathHelper.GetNumericOperations<T>().FromDouble(value));
            }

            var node = new ExpressionTree<T, Matrix<T>, Vector<T>>(type);
            node.SetLeft(Read());
            node.SetRight(Read());
            return node;
        }

        return Read();
    }

    private ExpressionTree<T, Matrix<T>, Vector<T>> Expression()
    {
        if (_bestModel is ExpressionTree<T, Matrix<T>, Vector<T>> tree) return tree;
        if (_expressionCode is null || _expressionCode.Length == 0)
        {
            throw new InvalidOperationException("The model has not been trained.");
        }

        var decoded = Decode(_expressionCode);
        _bestModel = decoded;
        return decoded;
    }

    /// <inheritdoc/>
    protected override void ExtractModelParameters()
    {
        // The model is the evolved expression; there are no support vectors or dual coefficients to extract.
    }

    /// <summary>
    /// The features the expression depends on. A variable under a multiplication by a constant whose magnitude is at most
    /// <see cref="SymbolicRegressionOptions.ActiveCoefficientTolerance"/> (including the scaling slope) is not counted.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (_expressionCode is null) return Enumerable.Empty<int>();
        var active = new SortedSet<int>();
        CollectActive(Expression(), active);
        return active;
    }

    private void CollectActive(ExpressionTree<T, Matrix<T>, Vector<T>>? node, SortedSet<int> active)
    {
        if (node is null) return;
        if (node.Type == ExpressionNodeType.Variable)
        {
            active.Add(NumOps.ToInt32(node.Value));
            return;
        }

        if (node.Type == ExpressionNodeType.Multiply && (Negligible(node.Left) || Negligible(node.Right)))
        {
            return;
        }

        CollectActive(node.Left, active);
        CollectActive(node.Right, active);
    }

    private bool Negligible(ExpressionTree<T, Matrix<T>, Vector<T>>? node)
        => node is not null && node.Type == ExpressionNodeType.Constant
            && Math.Abs(NumOps.ToDouble(node.Value)) <= _options.ActiveCoefficientTolerance;

    /// <summary>
    /// Predicts by evaluating the evolved expression on every row.
    /// </summary>
    /// <param name="X">The rows to predict.</param>
    /// <returns>The predictions.</returns>
    public override Vector<T> Predict(Matrix<T> X)
    {
        EnsureCanPredict(X, missingFeaturesAllowed: HasPipeline);
        return Expression().Predict(Preprocess(X));
    }

    /// <inheritdoc/>
    protected override T PredictSingle(Vector<T> input)
    {
        if (!HasPipeline) return Expression().Evaluate(input);
        return Expression().Predict(Preprocess(Matrix<T>.FromRowVectors(new List<Vector<T>> { input })))[0];
    }


    /// <summary>
    /// Returns the type identifier for this regression model.
    /// </summary>
    /// <returns>
    /// The model type identifier for symbolic regression.
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method returns the enum value that identifies this model as a symbolic regression model.
    /// This is used for model identification in serialization/deserialization and for logging purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method simply tells the system what kind of model this is.
    /// 
    /// It's like a name tag for the model that says "I am a symbolic regression model."
    /// This is useful when:
    /// - Saving the model to a file
    /// - Loading a model from a file
    /// - Logging information about the model
    /// 
    /// You generally won't need to call this method directly in your code.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Creates a new instance of the Symbolic Regression model with the same configuration.
    /// </summary>
    /// <returns>A new instance of the Symbolic Regression model.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the creation fails or required components are null.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a deep copy of the current Symbolic Regression model, including its discovered 
    /// formula, configuration options, fitness calculator, data preprocessors, and optimization components.
    /// The new instance is completely independent of the original, allowing modifications without 
    /// affecting the original model.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact copy of the current symbolic regression model.
    /// 
    /// Think of it like making a perfect duplicate of your AI mathematician:
    /// - It copies the winning formula that was discovered
    /// - It maintains the same configuration settings (population size, mutation rates, etc.)
    /// - It preserves all the specialty components (fitness calculator, normalizer, etc.)
    /// - It remembers how good the best formula was (the fitness score)
    /// 
    /// This is useful when you want to:
    /// - Create a backup before making changes
    /// - Create variations of the same model for different purposes
    /// - Share the model while keeping your original intact
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        var newModel = new SymbolicRegression<T>(
            options: _options,
            regularization: Regularization,
            fitnessCalculator: _fitnessCalculator,
            fitDetector: _fitDetector,
            outlierRemoval: _outlierRemoval,
            // Each instance owns its fitted pipeline: training the copy must not refit the source's transformers.
            preprocessingPipeline: _preprocessingPipeline?.DeepCopy())
        {
            _heldPipelineJson = _heldPipelineJson
        };

        // Copy the best model found (if any)
        if (_bestModel != null)
        {
            newModel._bestModel = _bestModel.Clone();
        }

        // Copy the best fitness score
        newModel._bestFitness = _bestFitness;

        return newModel;
    }
}
