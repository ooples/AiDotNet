using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Preprocessing;

namespace AiDotNet.Regression;

/// <summary>
/// Implements a regression model that uses genetic algorithms to optimize model parameters,
/// mimicking the process of natural selection to find the best solution.
/// </summary>
/// <remarks>
/// <para>
/// Genetic Algorithm Regression uses evolutionary principles to find optimal model coefficients.
/// It maintains a population of potential solutions (models) that evolve over generations through
/// selection, crossover, and mutation operations. This approach is particularly useful for complex
/// problems where traditional optimization methods might struggle, as it can effectively explore
/// large solution spaces and avoid local optima.
/// </para>
/// <para><b>For Beginners:</b> This model uses a technique inspired by natural evolution to find the best solution.
/// 
/// Think of it like breeding the best solution:
/// - Start with a random "population" of potential solutions (different sets of coefficients)
/// - Test how well each solution performs on your data (fitness evaluation)
/// - Keep the best solutions and let them "reproduce" to create new solutions
/// - Occasionally introduce random changes (mutations) to explore new possibilities
/// - Repeat this process over multiple "generations" until you find an excellent solution
/// 
/// The benefit of this approach is that it can find good solutions to complex problems
/// without getting stuck in suboptimal answers. It's similar to how nature evolves
/// successful organisms over time, but applied to finding the best mathematical model.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a regression model optimized with genetic algorithms
/// var options = new RegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train with evolutionary optimization (selection, crossover, mutation)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GeneticAlgorithmRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Adaptation in Natural and Artificial Systems", "https://doi.org/10.7551/mitpress/1090.001.0001")]
public partial class GeneticAlgorithmRegression<T> : RegressionBase<T>, ITrainingEpochReporter<T>
{
    /// <summary>
    /// Configuration options for the genetic algorithm optimizer.
    /// </summary>
    private readonly GeneticAlgorithmOptimizerOptions<T, Matrix<T>, Vector<T>> _gaOptions;

    /// <summary>
    /// The genetic algorithm optimizer that finds optimal model parameters.
    /// Created during training when input dimensions are known.
    /// </summary>
    private GeneticAlgorithmOptimizer<T, Matrix<T>, Vector<T>>? _optimizer;

    /// <summary>
    /// Component that identifies and removes outliers from the training data.
    /// </summary>
    private readonly IOutlierRemoval<T, Matrix<T>, Vector<T>> _outlierRemoval;

    /// <summary>
    /// Component that handles all data preprocessing steps before training.
    /// </summary>
    private readonly PreprocessingPipeline<T, Matrix<T>, Matrix<T>>? _preprocessingPipeline;

    // The pipeline as the last fit left it. The coefficients belong to its output, so it is saved with them, and Predict
    // sends every row through it. The configured pipeline itself stays unfitted, because copies of the model may share it.
    private string? _fittedPipelineJson;

    /// <summary>
    /// The best model found by the genetic algorithm.
    /// </summary>
    [FittedParameter]
    private IFullModel<T, Matrix<T>, Vector<T>>? _bestModel;

    [Newtonsoft.Json.JsonIgnore]
    private Func<TrainingProgress<T>, bool>? _generationCallback;

    /// <summary>
    /// Gets or sets a function that is called after every generation with the best squared error so far on standardized
    /// data. When it returns false, the evolution stops there and the model keeps the best solution found.
    /// </summary>
    /// <remarks>
    /// The builder sets this for its training callbacks, monitor, stopping criterion and cancellation. It is not saved.
    /// </remarks>
    Func<TrainingProgress<T>, bool>? ITrainingEpochReporter<T>.TrainingEpochCallback
    {
        get => _generationCallback;
        set => _generationCallback = value;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="GeneticAlgorithmRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Optional regression options for the model.</param>
    /// <param name="gaOptions">Optional configuration options for the genetic algorithm optimizer.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <param name="outlierRemoval">Optional component for removing outliers.</param>
    /// <param name="preprocessingPipeline">Optional preprocessing pipeline for data transformation.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Genetic Algorithm Regression model with the specified components and configuration
    /// options. If components are not provided, default implementations are used. The constructor sets up all the
    /// necessary infrastructure for the genetic algorithm to optimize model parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Genetic Algorithm Regression model.
    ///
    /// The constructor allows you to customize many aspects of the model:
    /// - General regression settings (like whether to include an intercept term)
    /// - Genetic algorithm settings (like population size and mutation rate)
    /// - How to measure how well solutions perform (fitness calculation)
    /// - How to prepare your data before training (preprocessing pipeline)
    ///
    /// If you don't specify these parameters, the model will use reasonable default settings.
    ///
    /// Example:
    /// ```csharp
    /// // Create a basic model with default settings
    /// var gaRegression = new GeneticAlgorithmRegression&lt;double&gt;();
    ///
    /// // Create a model with custom genetic algorithm settings
    /// var gaOptions = new GeneticAlgorithmOptimizerOptions {
    ///     PopulationSize = 200,
    ///     MaxGenerations = 100,
    ///     MutationRate = 0.05
    /// };
    /// var customGaRegression = new GeneticAlgorithmRegression&lt;double&gt;(gaOptions: gaOptions);
    /// ```
    /// </para>
    /// </remarks>
    public GeneticAlgorithmRegression(
        RegressionOptions<T>? options = null,
        GeneticAlgorithmOptimizerOptions<T, Matrix<T>, Vector<T>>? gaOptions = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null,
        IOutlierRemoval<T, Matrix<T>, Vector<T>>? outlierRemoval = null,
        PreprocessingPipeline<T, Matrix<T>, Matrix<T>>? preprocessingPipeline = null)
        : base(options, regularization)
    {
        _gaOptions = gaOptions ?? new GeneticAlgorithmOptimizerOptions<T, Matrix<T>, Vector<T>>();
        var dummyModel = new VectorModel<T>(Vector<T>.Empty());
        _optimizer = new GeneticAlgorithmOptimizer<T, Matrix<T>, Vector<T>>(dummyModel, _gaOptions);
        _outlierRemoval = outlierRemoval ?? new NoOutlierRemoval<T, Matrix<T>, Vector<T>>();
        _preprocessingPipeline = preprocessingPipeline;
    }

    /// <summary>
    /// Trains the Genetic Algorithm Regression model using the provided input features and target values.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <remarks>
    /// <para>
    /// This method trains the Genetic Algorithm Regression model by first preprocessing and standardizing the data
    /// and then using a genetic algorithm to find the optimal model
    /// parameters. The genetic algorithm evolves a population of potential solutions over multiple generations,
    /// gradually improving the model's fit to the training data.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model how to make predictions using your data.
    /// 
    /// The training process involves several steps:
    /// 1. Preprocessing the data (normalizing features, removing outliers, etc.)
    /// 2. Splitting the data into separate sets for training and testing
    /// 3. Running the genetic algorithm, which:
    ///    - Creates a starting population of random solutions
    ///    - Evaluates how well each solution performs
    ///    - Selects the best solutions to "reproduce"
    ///    - Creates new solutions through crossover and mutation
    ///    - Repeats this process over multiple generations
    /// 4. Selects the best performing solution as the final model
    /// 
    /// After training, the model will be ready to make predictions on new data.
    /// 
    /// Example:
    /// ```csharp
    /// // Train the model
    /// gaRegression.Train(features, targets);
    /// ```
    /// </para>
    /// </remarks>
    /// <summary>GA regression doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        // A loaded model may know its pipeline only as JSON; training on refits those steps, as in the saved model.
        var configured = _preprocessingPipeline ?? (_fittedPipelineJson is { Length: > 0 } saved
            ? PreprocessingPipeline<T, Matrix<T>, Matrix<T>>.FromJson(saved) : null);

        // A configured pipeline may fill in missing features, so only the rows the search itself sees must be complete.
        AiDotNet.Helpers.RegressionTrainingRows.Validate(x, y, missingFeaturesAllowed: configured is not null);
        BuildCancellation.ThrowIfRequested();

        // Preprocess the data if pipeline is configured
        var pipeline = configured?.CopyToFit();
        var preprocessedX = pipeline is null ? x : pipeline.FitTransform(x);
        string? pipelineJson = pipeline?.ToJson();
        if (pipeline is not null) AiDotNet.Helpers.RegressionTrainingRows.Validate(preprocessedX, y);
        var preprocessedY = y;

        int totalSamples = preprocessedX.Rows;
        if (totalSamples < 3)
        {
            throw new ArgumentException(
                $"Genetic algorithm regression needs at least 3 samples, but received {totalSamples}.", nameof(x));
        }

        // The genes start in [-1, 1] and mutate by about 0.1, so the evolution runs on standardized data: every feature
        // column and the target are centered (with an intercept) and divided by their standard deviation, and the
        // evolved coefficients are mapped back to the caller's units afterwards. On raw data the search could not reach
        // coefficients on the target's scale (diabetes: intercept 1.55 for a target mean of 154, R^2 -3.85), and the fit
        // depended on the units of y. The result is equivariant to rescaling the target or any feature.
        int columns = preprocessedX.Columns;
        double[] xData = Tensor<T>.FromMatrix(preprocessedX).Contiguous().Cast<double>().ToArray();
        double[] yData = preprocessedY.AsTensor().Contiguous().Cast<double>().ToArray();
        var (xCenter, xScale) = ColumnLocationAndScale(xData, totalSamples, columns, HasIntercept);
        var (yCenterArray, yScaleArray) = ColumnLocationAndScale(yData, totalSamples, 1, HasIntercept);
        double yCenter = yCenterArray[0], yScale = yScaleArray[0];
        var standardizedX = new double[xData.Length];
        for (int i = 0; i < totalSamples; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                standardizedX[i * columns + j] = (xData[i * columns + j] - xCenter[j]) / xScale[j];
            }
        }

        var standardizedY = new double[totalSamples];
        for (int i = 0; i < totalSamples; i++)
        {
            standardizedY[i] = (yData[i] - yCenter) / yScale;
        }

        // The evolution is the fit, so it is scored on every row. Holding rows back for a validation score would take them
        // from the fit without anything to choose by it: the model is linear, and held-out scores come from the caller.
        int usedSeed = AiDotNet.Helpers.FitSeed.Choose(Options.Seed);
        UsedSeed = usedSeed;

        // Without an intercept the rows are mirrored, (x, y) and (-x, -y): the evolved VectorModel always carries a
        // bias of its own, and on mirrored data the squared error is 2 sum (y - x b)^2 + 2 m c^2 for bias c, so the
        // bias's optimum is exactly 0 and every coefficient's optimum is the no-intercept least-squares one.
        var (xFit, yFit) = StandardizedRows(standardizedX, standardizedY, columns, totalSamples, !HasIntercept);

        // The candidate is a VectorModel over the standardized features. Its parameter vector is
        // [b_1 .. b_p, bias]: the bias is its own Intercept, added to every prediction, so no column of ones is needed.
        var standardizedModel = new VectorModel<T>(new Vector<T>(columns));
        var runOptions = new GeneticAlgorithmOptimizerOptions<T, Matrix<T>, Vector<T>>(_gaOptions)
        {
            Seed = _gaOptions.Seed ?? AiDotNet.Helpers.FitSeed.Derive(usedSeed, "evolution")
        };
        _optimizer = new GeneticAlgorithmOptimizer<T, Matrix<T>, Vector<T>>(standardizedModel, runOptions);

        if (_generationCallback is { } callback)
        {
            var watch = System.Diagnostics.Stopwatch.StartNew();
            _optimizer.SetEpochProgressCallback((generation, error) => callback(new TrainingProgress<T>(
                generation, runOptions.MaxGenerations, error, metrics: null, elapsed: watch.Elapsed)));
        }

        AiDotNet.Models.Results.OptimizationResult<T, Matrix<T>, Vector<T>> result;
        try
        {
            result = _optimizer.Optimize(
                OptimizerHelper<T, Matrix<T>, Vector<T>>.CreateOptimizationInputData(xFit, yFit, xFit, yFit, xFit, yFit));
        }
        finally
        {
            _optimizer.SetEpochProgressCallback(null);
        }

        var evolved = (result.BestSolution as IParameterizable<T, Matrix<T>, Vector<T>>)?.GetParameters() ?? new Vector<T>(columns + 1);
        double[] genes = evolved.AsTensor().Contiguous().Cast<double>().ToArray();
        if (genes.Length != columns + 1)
        {
            throw new InvalidOperationException(
                $"The evolved linear model has {genes.Length} parameters; [coefficients..., intercept] needs {columns + 1}.");
        }

        // Back to the caller's units: y = yCenter + yScale * (bias + sum_j b_j (x_j - c_j) / s_j), so
        // beta_j = yScale * b_j / s_j and the intercept is yCenter + yScale * bias - sum_j beta_j c_j. Without an
        // intercept the centers are 0 and the bias, whose optimum on the mirrored data is 0, is not part of the model.
        var mapped = new double[columns + 1];
        double intercept = HasIntercept ? yCenter + yScale * genes[columns] : 0.0;
        for (int j = 0; j < columns; j++)
        {
            double beta = yScale * genes[j] / xScale[j];
            mapped[j] = beta;
            intercept -= beta * xCenter[j];
        }

        mapped[columns] = intercept;

        // Kept only together: training that is refused above must leave the fitted model as it was.
        TrainingFeatureCount = x.Columns;
        _fittedPipelineJson = pipelineJson;
        _bestModel = new VectorModel<T>(new Vector<T>(columns))
            .WithParameters(new Vector<double>(mapped).AsTensor().Cast<T>().ToVector());
        UpdateCoefficientsAndIntercept();
    }

    /// <summary>
    /// Per-column location and scale for standardizing a row-major [rows, columns] array: the mean and standard
    /// deviation when an intercept absorbs the location, otherwise 0 and the root mean square. A constant (or zero)
    /// column gets scale 1.
    /// </summary>
    private static (double[] Center, double[] Scale) ColumnLocationAndScale(double[] data, int rows, int columns, bool center)
    {
        var mean = new double[columns];
        var scale = new double[columns];
        if (rows == 0)
        {
            for (int j = 0; j < columns; j++) scale[j] = 1.0;
            return (mean, scale);
        }

        if (center)
        {
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < columns; j++) mean[j] += data[i * columns + j];
            }

            for (int j = 0; j < columns; j++) mean[j] /= rows;
        }

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                double d = data[i * columns + j] - mean[j];
                scale[j] += d * d;
            }
        }

        for (int j = 0; j < columns; j++)
        {
            double sd = Math.Sqrt(scale[j] / rows);
            scale[j] = sd > 1e-300 && !double.IsNaN(sd) && !double.IsInfinity(sd) ? sd : 1.0;
        }

        return (mean, scale);
    }

    /// <summary>
    /// The rows of the standardized data as a feature matrix and a target vector; with <paramref name="mirror"/> the
    /// block of rows is followed by its negation (-x, -y).
    /// </summary>
    private static (Matrix<T> X, Vector<T> Y) StandardizedRows(double[] x, double[] y, int columns, int rows, bool mirror)
    {
        int count = mirror ? 2 * rows : rows;
        var xs = new double[count * columns];
        var ys = new double[count];
        for (int row = 0; row < rows; row++)
        {
            Array.Copy(x, row * columns, xs, row * columns, columns);
            ys[row] = y[row];
            if (mirror)
            {
                int m = rows + row;
                for (int j = 0; j < columns; j++) xs[m * columns + j] = -x[row * columns + j];
                ys[m] = -y[row];
            }
        }

        var matrix = count == 0 || columns == 0
            ? new Matrix<T>(count, columns)
            : new Vector<double>(xs).AsTensor().Cast<T>().Reshape(count, columns).ToMatrix();
        return (matrix, new Vector<double>(ys).AsTensor().Cast<T>().ToVector());
    }

    /// <summary>
    /// Predicts target values for the provided input features using the trained Genetic Algorithm Regression model.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts target values for new input data using the best model found during the genetic algorithm
    /// optimization process. It applies the learned coefficients to the input features to compute the predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions on new data.
    /// 
    /// Once your model has been trained, you can use it to predict values for new data points.
    /// The model applies the best set of coefficients discovered by the genetic algorithm
    /// to calculate predicted values for each input sample.
    /// 
    /// Example:
    /// ```csharp
    /// // Make predictions
    /// var predictions = gaRegression.Predict(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> x)
    {
        AiDotNet.Helpers.RegressionTrainingRows.ValidateQuery(x, _bestModel is not null, TrainingFeatureCount, missingFeaturesAllowed: true);
        if (_bestModel is null) throw new InvalidOperationException("Model must be trained before making predictions.");

        // The coefficients are in the units of the rows the fit saw, which are the pipeline's output if there is one
        var rows = _fittedPipelineJson is { Length: > 0 } json
            ? PreprocessingPipeline<T, Matrix<T>, Matrix<T>>.FromJson(json).Transform(x)
            : x;
        return _bestModel.Predict(rows);
    }

    /// <summary>
    /// Gets the model type of the Genetic Algorithm Regression model.
    /// </summary>
    /// <returns>The model type enumeration value.</returns>

    /// <summary>
    /// Updates the model coefficients and intercept based on the best solution found by the genetic algorithm.
    /// </summary>
    private void UpdateCoefficientsAndIntercept()
    {
        if (_bestModel is VectorModel<T> linear)
        {
            Coefficients = linear.Coefficients;
            Intercept = HasIntercept ? linear.Intercept : NumOps.Zero;
            return;
        }

        Coefficients = Vector<T>.Empty();
        Intercept = NumOps.Zero;
    }
}
