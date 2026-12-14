using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements stepwise regression, which automatically selects the most relevant features for the model.
/// This approach builds a model by adding or removing features based on their statistical significance.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Stepwise regression helps solve the feature selection problem by iteratively building a model, either by:
/// - Forward selection: Starting with no features and adding the most significant ones
/// - Backward elimination: Starting with all features and removing the least significant ones
/// 
/// At each step, the algorithm evaluates the impact of adding or removing features based on a fitness metric
/// such as adjusted R-squared, AIC, BIC, or other statistical criteria.
/// </para>
/// <para><b>For Beginners:</b> Stepwise regression is like a smart shopping assistant that helps you 
/// pick only the most useful ingredients for a recipe.
/// 
/// Think of it like this:
/// - You have many potential ingredients (features) that might affect the outcome
/// - Instead of using all ingredients, which could make the recipe complicated or less tasty
/// - Stepwise regression tests each ingredient to see how much it improves the recipe
/// - It keeps only the ingredients that make a significant difference to the final result
/// 
/// For example, when predicting house prices, you might have data on square footage, 
/// number of bedrooms, location, age, etc. Stepwise regression would determine which of these 
/// features are most important for accurate predictions and discard the rest.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a stepwise regression with automatic feature selection
/// var options = new StepwiseRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 3 features (some may be irrelevant)
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 0, 2 }, { 3, 0, 4 }, { 5, 0, 6 }, { 7, 0, 8 }, { 9, 0, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0 });
///
/// // Train with forward selection or backward elimination
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new StepwiseRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict using only the selected features
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 0, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Applied Linear Statistical Models", "https://doi.org/10.1080/00401706.1997.10485117")]
public partial class StepwiseRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the stepwise regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the behavior of the stepwise regression algorithm, including the method used
    /// (forward selection or backward elimination), the maximum and minimum number of features to include,
    /// and the minimum improvement required to add or remove a feature.
    /// </para>
    /// <para><b>For Beginners:</b> These settings control how the feature selection process works:
    /// 
    /// - Method: Whether to start with no features and add them (forward) or start with all features and remove them (backward)
    /// - MaxFeatures: The maximum number of ingredients (features) to include in your recipe (model)
    /// - MinFeatures: The minimum number of ingredients you want to keep
    /// - MinImprovement: How much better the recipe needs to get to justify adding/removing an ingredient
    /// 
    /// These options help you balance between a model that's too simple (underfitting) and one that's 
    /// too complex (overfitting).
    /// </para>
    /// </remarks>
    private readonly StepwiseRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The calculator used to evaluate the fitness or quality of models during feature selection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This component calculates a score for each potential model during the stepwise process.
    /// Common fitness metrics include adjusted R-squared, AIC (Akaike Information Criterion),
    /// BIC (Bayesian Information Criterion), or cross-validation error.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the judge in a cooking competition.
    /// 
    /// The fitness calculator:
    /// - Tastes each version of the recipe (evaluates each model)
    /// - Gives it a score based on how good it is
    /// - Helps decide which ingredients to keep or remove
    /// 
    /// Different judges might look for different qualities (like taste vs. nutrition vs. presentation),
    /// just as different fitness calculators might prioritize accuracy, simplicity, or generalization.
    /// </para>
    /// </remarks>
    private readonly IFitnessCalculator<T, Matrix<T>, Vector<T>> _fitnessCalculator;

    /// <summary>
    /// The list of feature indices that have been selected for the final model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This list contains the indices of the features from the original dataset that were selected
    /// during the stepwise process. These are the features that will be used in the final regression model.
    /// </para>
    /// <para><b>For Beginners:</b> This is your final shopping list of ingredients.
    /// 
    /// After trying different combinations:
    /// - This list contains only the ingredients that actually improved your recipe
    /// - The numbers in the list refer to the positions of these ingredients in your original list
    /// - These selected ingredients will be used to cook your final dish (make predictions)
    /// 
    /// For example, if you started with 10 possible features and the selected list contains [0, 3, 7],
    /// it means only the 1st, 4th, and 8th features were important enough to keep.
    /// </para>
    /// </remarks>
    private List<int> _selectedFeatures;


    /// <summary>
    /// Creates a new stepwise regression model.
    /// </summary>
    /// <param name="options">
    /// Optional configuration settings for the stepwise regression model. These settings control aspects like:
    /// - The stepwise method (forward selection or backward elimination)
    /// - The maximum and minimum number of features to include
    /// - The minimum improvement required to add or remove a feature
    /// If not provided, default options will be used.
    /// </param>
    /// <param name="predictionOptions">
    /// Optional settings for prediction statistics calculation.
    /// </param>
    /// <param name="fitnessCalculator">
    /// Optional calculator for evaluating model fitness during feature selection.
    /// If not provided, adjusted R-squared will be used as the fitness metric.
    /// </param>
    /// <param name="regularization">
    /// Optional regularization method to prevent overfitting.
    /// If not provided, no regularization will be applied.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new stepwise regression model with the specified configuration options,
    /// fitness calculator, regularization method, and model evaluator. If these components are not provided,
    /// default implementations are used.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up your feature selection process.
    /// 
    /// Think of it like preparing for a cooking competition:
    /// - You decide your strategy (forward or backward selection)
    /// - You set limits on how many ingredients to use
    /// - You choose how you'll judge which ingredients to keep
    /// - You set up safety measures to prevent over-complicating the recipe
    /// 
    /// After setting up with these options, the model will be ready to train
    /// and discover which features are most important for your predictions.
    /// </para>
    /// </remarks>
    public StepwiseRegression(StepwiseRegressionOptions<T>? options = null,
        PredictionStatsOptions? predictionOptions = null,
        IFitnessCalculator<T, Matrix<T>, Vector<T>>? fitnessCalculator = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new StepwiseRegressionOptions<T>();
        _fitnessCalculator = fitnessCalculator ?? new AdjustedRSquaredFitnessCalculator<T, Matrix<T>, Vector<T>>();
        _selectedFeatures = new List<int>();
    }

    /// <summary>
    /// Trains the stepwise regression model using the provided input features and target values.
    /// </summary>
    /// <param name="x">
    /// The input feature matrix, where rows represent observations and columns represent features.
    /// </param>
    /// <param name="y">
    /// The target values vector, containing the actual output values that the model should learn to predict.
    /// </param>
    /// <exception cref="NotSupportedException">
    /// Thrown when an unsupported stepwise method is specified in the options.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This method implements the stepwise regression algorithm for feature selection. It:
    /// 1. Validates the input data
    /// 2. Performs either forward selection or backward elimination based on the specified method
    /// 3. Trains a final multiple regression model using only the selected features
    /// 
    /// The result is a model that uses a subset of the original features, potentially improving
    /// both interpretability and predictive performance.
    /// </para>
    /// <para><b>For Beginners:</b> This method discovers which features are most important and builds your model.
    /// 
    /// The training process works like this:
    /// 
    /// 1. If using forward selection:
    ///    - Start with an empty recipe (no features)
    ///    - Try adding each available ingredient, one at a time
    ///    - Keep the ingredient that improves your recipe the most
    ///    - Repeat until adding more ingredients doesn't help much
    /// 
    /// 2. If using backward elimination:
    ///    - Start with all ingredients in your recipe (all features)
    ///    - Try removing each ingredient, one at a time
    ///    - Remove the ingredient that hurts your recipe the least
    ///    - Repeat until removing more ingredients would harm the recipe too much
    /// 
    /// 3. Finally, create a model using only the best ingredients (selected features)
    /// 
    /// This process helps you create a simpler, more efficient model that focuses only on
    /// the most important factors affecting your predictions.
    /// </para>
    /// </remarks>
    /// <summary>Stepwise doesn't benefit from optimizer parameter injection.</summary>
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
        ValidationHelper<T>.ValidateInputData(x, y);
        TrainingFeatureCount = x.Columns;

        // This method previously fitted ORDINARY LEAST SQUARES and returned immediately. The
        // guard that followed it was written as a condition but is always true for any real
        // problem, so it acted as an unconditional return and left the real estimation below
        // unreachable: callers received a plain linear least-squares fit from a model named for a
        // different algorithm. The real estimation now runs.

        if (_options.Method == StepwiseMethod.Forward)
        {
            ForwardSelection(x, y);
        }
        else if (_options.Method == StepwiseMethod.Backward)
        {
            BackwardElimination(x, y);
        }
        else
        {
            throw new NotSupportedException("Unsupported stepwise method.");
        }

        // Train the final model using selected features
        Matrix<T> selectedX = x.GetColumns(_selectedFeatures);
        var finalRegression = new MultipleRegression<T>(Options, Regularization);
        finalRegression.Train(selectedX, y);

        // Scatter the fitted coefficients back into the ORIGINAL feature space, leaving zero for
        // features selection rejected. The fitted vector is ordered by SELECTION order, not feature
        // index — forward selection appends the strongest feature first, so it might be ordered
        // [2, 0, 1]. Exposing it that way made Coefficients[j] mean "the j-th feature chosen"
        // rather than "feature j", which is both a misleading public contract and an outright
        // prediction bug: when selection kept every feature the lengths matched, so Predict's fast
        // path applied those coefficients to the columns in their original order and paired every
        // one with the wrong feature.
        Coefficients = RegressionEngineOps2.ScatterToLength(
            x.Columns, _selectedFeatures, finalRegression.Coefficients.GetSubVector(0, _selectedFeatures.Count));
        Intercept = finalRegression.Intercept;
    }

    /// <summary>
    /// Makes predictions using only the selected features from the input matrix.
    /// </summary>
    /// <param name="input">The input feature matrix to make predictions on.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method filters the input matrix to only include the selected features
    /// before making predictions. This is necessary because stepwise regression
    /// selects a subset of features during training.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (Coefficients.Length == 0)
        {
            return new Vector<T>(input.Rows);
        }

        // Coefficients are expressed in the ORIGINAL feature space, carrying zero for every feature
        // selection rejected, so the full input is used directly and rejected features contribute
        // nothing. This replaces a length-comparison heuristic that decided between the full input
        // and a filtered one: when selection happened to keep every feature the lengths matched and
        // the filtered branch was skipped, applying selection-ordered coefficients to
        // original-ordered columns.
        return base.Predict(input);
    }

    /// <summary>
    /// Performs forward selection of features.
    /// </summary>
    /// <param name="x">The input feature matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// This method implements the forward selection algorithm, which:
    /// 1. Starts with no features selected
    /// 2. Iteratively adds the feature that most improves the model's fitness
    /// 3. Stops when adding more features doesn't provide sufficient improvement
    ///    or when the maximum number of features is reached
    /// </para>
    /// <para><b>For Beginners:</b> This method builds your model by starting simple and adding complexity.
    /// 
    /// Think of it like building a team:
    /// - You start with an empty team
    /// - You try out each available player and pick the one who helps the team most
    /// - You keep adding players one by one, always choosing the best available
    /// - You stop when adding more players doesn't improve the team, or when you reach your team size limit
    /// 
    /// This approach ensures you only add features that genuinely improve your model's performance.
    /// </para>
    /// </remarks>
    private void ForwardSelection(Matrix<T> x, Vector<T> y)
    {
        List<int> remainingFeatures = [.. Enumerable.Range(0, x.Columns)];
        _selectedFeatures.Clear();

        // Add the best remaining feature while it improves the CURRENT model's fit statistic by at least
        // MinImprovement (MinFeatures are added regardless). This compared the candidate's score itself with
        // MinImprovement -- an adjusted R^2 of 0.3 is not an improvement of 0.3 -- and added the candidate before
        // checking, so selection kept every feature that left adjusted R^2 above 0.001.
        T currentScore = NumOps.Zero;
        bool haveScore = false;
        while (_selectedFeatures.Count < Math.Min(_options.MaxFeatures, x.Columns))
        {
            var (bestFeaturePosition, bestScore) = EvaluateFeatures(x, y, remainingFeatures, true);
            if (bestFeaturePosition == -1)
            {
                break;
            }

            if (_selectedFeatures.Count >= _options.MinFeatures && !ImprovesEnough(bestScore, currentScore, haveScore))
            {
                break;
            }

            _selectedFeatures.Add(remainingFeatures[bestFeaturePosition]);
            remainingFeatures.RemoveAt(bestFeaturePosition);
            currentScore = bestScore;
            haveScore = true;
        }
    }

    /// <summary>
    /// Performs backward elimination of features.
    /// </summary>
    /// <param name="x">The input feature matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// This method implements the backward elimination algorithm, which:
    /// 1. Starts with all features selected
    /// 2. Iteratively removes the feature that least impacts the model's fitness
    /// 3. Stops when removing more features would harm the model's performance
    ///    or when the minimum number of features is reached
    /// </para>
    /// <para><b>For Beginners:</b> This method simplifies your model by removing unnecessary complexity.
    /// 
    /// Think of it like decluttering your home:
    /// - You start with all your possessions (all features)
    /// - You consider removing each item and evaluate the impact
    /// - You remove the item that you'll miss the least
    /// - You continue removing items until further removal would affect your lifestyle too much
    /// 
    /// This approach helps create a more efficient model by eliminating features that
    /// don't contribute significantly to the predictions.
    /// </para>
    /// </remarks>
    private void BackwardElimination(Matrix<T> x, Vector<T> y)
    {
        _selectedFeatures = [.. Enumerable.Range(0, x.Columns)];

        // Remove the feature whose removal gives the best fit statistic while that improves the CURRENT model's
        // statistic by at least MinImprovement (or while more than MaxFeatures remain). As in forward selection this
        // compared the candidate's score itself with MinImprovement and removed before checking.
        T currentScore = ScoreSubset(x, y, _selectedFeatures);
        while (_selectedFeatures.Count > Math.Max(_options.MinFeatures, 1))
        {
            var (worstFeature, bestScore) = EvaluateFeatures(x, y, _selectedFeatures, false);
            if (worstFeature == -1)
            {
                break;
            }

            if (_selectedFeatures.Count <= _options.MaxFeatures && !ImprovesEnough(bestScore, currentScore, true))
            {
                break;
            }

            _selectedFeatures.RemoveAt(worstFeature);
            currentScore = bestScore;
        }
    }

    /// <summary>
    /// Evaluates the impact of adding or removing features on the model's performance.
    /// </summary>
    /// <param name="x">The input feature matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <param name="featuresToEvaluate">The list of features to evaluate for addition or removal.</param>
    /// <param name="isForwardSelection">Whether the evaluation is for forward selection (true) or backward elimination (false).</param>
    /// <returns>A tuple containing the index of the best feature to add or remove and the improvement score.</returns>
    /// <remarks>
    /// <para>
    /// This method evaluates each candidate feature to determine its impact on model performance:
    /// - For forward selection, it tests adding each remaining feature to the current set
    /// - For backward elimination, it tests removing each feature from the current set
    /// 
    /// For each potential model, it:
    /// 1. Trains a regression model using the candidate feature set
    /// 2. Evaluates the model's performance using the model evaluator
    /// 3. Calculates a fitness score using the fitness calculator
    /// 4. Identifies the best feature to add or remove based on this score
    /// </para>
    /// <para><b>For Beginners:</b> This method is like a chef testing each ingredient to see how it affects the dish.
    /// 
    /// For each potential ingredient (feature):
    /// - The chef prepares a test version of the recipe with or without that ingredient
    /// - They measure how good the resulting dish is
    /// - They select the ingredient that makes the biggest positive difference
    /// 
    /// This systematic testing ensures that each feature added to or removed from the model
    /// is the one that provides the most benefit at that step of the process.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Whether <paramref name="candidate"/> beats <paramref name="current"/> by at least MinImprovement in the fitness
    /// calculator's direction. With no current score (nothing selected yet) any candidate qualifies.
    /// </summary>
    private bool ImprovesEnough(T candidate, T current, bool haveCurrent)
    {
        if (!haveCurrent)
        {
            return true;
        }

        T improvement = _fitnessCalculator.IsHigherScoreBetter
            ? NumOps.Subtract(candidate, current)
            : NumOps.Subtract(current, candidate);
        return !NumOps.LessThan(improvement, NumOps.FromDouble(_options.MinImprovement));
    }

    /// <summary>The fitness score of a least-squares fit on the given feature subset.</summary>
    private T ScoreSubset(Matrix<T> x, Vector<T> y, List<int> features)
    {
        Matrix<T> subset = x.GetColumns(features);
        var regression = new MultipleRegression<T>(Options, Regularization);
        regression.Train(subset, y);
        return _fitnessCalculator.CalculateFitnessScore(EvaluateModelDirectly(regression, subset, y));
    }

    private (int bestFeatureIndex, T bestScore) EvaluateFeatures(Matrix<T> x, Vector<T> y, List<int> featuresToEvaluate, bool isForwardSelection)
    {
        int bestFeatureIndex = -1;
        T bestScore = _fitnessCalculator.IsHigherScoreBetter ? NumOps.MinValue : NumOps.MaxValue;

        for (int i = 0; i < featuresToEvaluate.Count; i++)
        {
            List<int> currentFeatures = [.. _selectedFeatures];
            if (isForwardSelection)
            {
                currentFeatures.Add(featuresToEvaluate[i]);
            }
            else
            {
                currentFeatures.RemoveAt(i);
            }

            Matrix<T> currentX = x.GetColumns(currentFeatures);
            var regression = new MultipleRegression<T>(Options, Regularization);
            regression.Train(currentX, y);

            // Inline evaluation - create ModelEvaluationData directly
            var evaluationData = EvaluateModelDirectly(regression, currentX, y);
            var score = _fitnessCalculator.CalculateFitnessScore(evaluationData);

            if (_fitnessCalculator.IsBetterFitness(score, bestScore))
            {
                bestScore = score;
                bestFeatureIndex = i;
            }
        }

        return (bestFeatureIndex, bestScore);
    }

    /// <summary>
    /// Evaluates a model directly without using an external evaluator.
    /// </summary>
    private ModelEvaluationData<T, Matrix<T>, Vector<T>> EvaluateModelDirectly(
        IFullModel<T, Matrix<T>, Vector<T>> model,
        Matrix<T> inputs,
        Vector<T> targets)
    {
        var predictions = model.Predict(inputs);

        // Calculate error stats using proper input class
        var errorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
        {
            Actual = targets,
            Predicted = predictions,
            FeatureCount = inputs.Columns,
            PredictionType = PredictionType.Regression
        });

        // Calculate basic stats using proper input class
        var actualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = targets });
        var predictedBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = predictions });

        // Calculate prediction stats using proper input class
        var predictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
        {
            Actual = targets,
            Predicted = predictions,
            NumberOfParameters = inputs.Columns,
            PredictionType = PredictionType.Regression
        });

        // Create dataset stats
        var dataSetStats = new DataSetStats<T, Matrix<T>, Vector<T>>
        {
            ErrorStats = errorStats,
            ActualBasicStats = actualBasicStats,
            PredictedBasicStats = predictedBasicStats,
            PredictionStats = predictionStats,
            Features = inputs,
            Actual = targets,
            Predicted = predictions,
            IsDataProvided = true
        };

        // Create model stats using proper input class
        var modelStats = new ModelStats<T, Matrix<T>, Vector<T>>(new ModelStatsInputs<T, Matrix<T>, Vector<T>>
        {
            XMatrix = inputs,
            FeatureCount = inputs.Columns,
            Actual = targets,
            Predicted = predictions
        });

        // Return evaluation data with same data for training/validation/test
        return new ModelEvaluationData<T, Matrix<T>, Vector<T>>
        {
            TrainingSet = dataSetStats,
            ValidationSet = dataSetStats,
            TestSet = dataSetStats,
            ModelStats = modelStats
        };
    }
}
