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
        Require(_options.PopulationSize >= 2, nameof(SymbolicRegressionOptions.PopulationSize), "at least 2");
        Require(_options.MaxGenerations >= 0, nameof(SymbolicRegressionOptions.MaxGenerations), "0 or more");
        Require(_options.CrossoverRate is >= 0 and <= 1, nameof(SymbolicRegressionOptions.CrossoverRate), "from 0 to 1");
        Require(_options.MutationRate is >= 0 and <= 1, nameof(SymbolicRegressionOptions.MutationRate), "from 0 to 1");
        Require(_options.FitnessThreshold >= 0, nameof(SymbolicRegressionOptions.FitnessThreshold), "0 or more");
        _fitnessCalculator = fitnessCalculator ?? new RSquaredFitnessCalculator<T, Matrix<T>, Vector<T>>();
        _fitDetector = fitDetector ?? new DefaultFitDetector<T, Matrix<T>, Vector<T>>();
        _outlierRemoval = outlierRemoval ?? new NoOutlierRemoval<T, Matrix<T>, Vector<T>>();
        _preprocessingPipeline = preprocessingPipeline;
        _bestFitness = _fitnessCalculator.IsHigherScoreBetter ? NumOps.MinValue : NumOps.MaxValue;
    }

    private static void Require(bool holds, string option, string allowed)
    {
        if (!holds) throw new ArgumentOutOfRangeException("options", $"{option} must be {allowed}.");
    }

    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// The best expression in prefix order, two entries per node: <c>(int)ExpressionNodeType</c> and the node value
    /// (the constant, or the feature index of a variable). It is what persists; <see cref="BestModel"/> is rebuilt from it.
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private Vector<T>? _expressionCode;

    /// <summary>
    /// Evolves an expression by genetic programming (Koza 1992) with linear scaling and interval arithmetic (Keijzer 2003).
    /// </summary>
    /// <param name="x">The training features.</param>
    /// <param name="y">The training targets.</param>
    /// <remarks>
    /// <para>
    /// Expressions are trees over the function set {+, -, *, /} (division gives 1 for a divisor within 0.001 of zero,
    /// and an expression that can divide by zero for inputs within the ranges of the training columns has the worst
    /// fitness: Keijzer's (2003) interval arithmetic) and the terminals x_0 .. x_(d-1) and ephemeral random constants uniform on [-1, 1]. The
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
        var trainX = _preprocessingPipeline is null ? cleanX : _preprocessingPipeline.FitTransform(cleanX);
        _fittedPipelineJson = _preprocessingPipeline?.ToJson();
        Evolve(trainX, cleanY);

        // The fitness calculator scores the final expression and the fit detector diagnoses it, both on the data the
        // expression was fitted to.
        var evaluation = RegressionEvaluation<T>.Evaluate(Expression().Predict(trainX), trainX, cleanY);
        _bestFitness = _fitnessCalculator.CalculateFitnessScore(evaluation);
        FitDetection = _fitDetector.DetectFit(evaluation);
    }

    /// <summary>The fit detector's diagnosis of the last trained expression on its training data.</summary>
    internal FitDetectorResult<T>? FitDetection { get; private set; }

    private Matrix<T> Preprocess(Matrix<T> x)
    {
        // A restored model carries its fitted pipeline as JSON only; rebuild it once before the first transform.
        if (_fittedPipelineJson is { Length: > 0 } json && _preprocessingPipeline is not { IsFitted: true })
            _preprocessingPipeline = PreprocessingPipeline<T, Matrix<T>, Matrix<T>>.FromJson(json);
        return _preprocessingPipeline is null ? x : _preprocessingPipeline.Transform(x);
    }

    private void Evolve(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("Training needs at least one row and one column.");
        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);
        // Checked here, not on the raw inputs: an outlier removal or an imputer in the pipeline may deal with such values.
        foreach (var column in columns)
        {
            AiDotNet.Helpers.HostDoubles.RequireFinite(column, "The inputs contain a value that is NaN or infinite.");
        }

        AiDotNet.Helpers.HostDoubles.RequireFinite(target, "The targets contain a value that is NaN or infinite.");
        var random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        double meanY = target.Average();
        double varianceY = target.Sum(v => (v - meanY) * (v - meanY)) / target.Length;

        var (program, fit) = SymbolicExpressionSearch.Run(
            columns, target, random, _options.PopulationSize, _options.MaxGenerations,
            _options.CrossoverRate, _options.MutationRate, _options.FitnessThreshold * varianceY,
            ExpressionTree<T, Matrix<T>, Vector<T>>.ProtectedDivisionThreshold);

        // The configured regularization shrinks the scaling slope b of a + b f(x) (the intercept is not penalized,
        // as in ridge/lasso), and a is refitted to the shrunk slope.
        double slope = fit.Slope, intercept = fit.Intercept;
        double shrunk = NumOps.ToDouble(Regularization.Regularize(new Vector<T>(new[] { NumOps.FromDouble(slope) }))[0]);
        if (!double.IsNaN(shrunk) && !double.IsInfinity(shrunk) && shrunk != slope)
        {
            slope = shrunk;
            intercept = meanY - slope * fit.Mean;
        }

        _expressionCode = Encode(program, intercept, slope);
        _bestModel = Decode(_expressionCode);
    }

    [AiDotNet.Attributes.ScalarKernel("Serializes one expression node per entry in prefix order; a tree walk has no array form.")]
    private Vector<T> Encode(SymbolicExpressionSearch.Node[] program, double intercept, double slope)
    {
        var code = new List<T>(2 * (program.Length + 4));
        void Add(ExpressionNodeType type, double value)
        {
            code.Add(NumOps.FromDouble((int)type));
            code.Add(NumOps.FromDouble(value));
        }

        // intercept + slope * program
        Add(ExpressionNodeType.Add, 0.0);
        Add(ExpressionNodeType.Constant, intercept);
        Add(ExpressionNodeType.Multiply, 0.0);
        Add(ExpressionNodeType.Constant, slope);
        foreach (var node in program)
        {
            Add(node.Operation switch
            {
                SymbolicExpressionSearch.Operation.Add => ExpressionNodeType.Add,
                SymbolicExpressionSearch.Operation.Subtract => ExpressionNodeType.Subtract,
                SymbolicExpressionSearch.Operation.Multiply => ExpressionNodeType.Multiply,
                SymbolicExpressionSearch.Operation.Divide => ExpressionNodeType.Divide,
                SymbolicExpressionSearch.Operation.Constant => ExpressionNodeType.Constant,
                _ => ExpressionNodeType.Variable
            }, node.Value);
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
        return Expression().Predict(Preprocess(X));
    }

    /// <inheritdoc/>
    protected override T PredictSingle(Vector<T> input)
    {
        if (_preprocessingPipeline is null && _fittedPipelineJson is not { Length: > 0 }) return Expression().Evaluate(input);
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
            preprocessingPipeline: _preprocessingPipeline?.DeepCopy());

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
