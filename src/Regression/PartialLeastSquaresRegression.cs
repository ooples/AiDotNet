using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Partial Least Squares Regression (PLS), a technique that combines features from principal 
/// component analysis and multiple linear regression to handle situations with many correlated predictors.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Partial Least Squares Regression is particularly useful when dealing with many predictor variables 
/// that may be highly correlated. It works by finding a linear combination of the predictors (components) 
/// that maximizes the covariance between the predictors and the response variable.
/// </para>
/// <para>
/// Unlike Principal Component Regression which only considers the variance in the predictor variables, 
/// PLS regression considers both the variance in the predictors and their relationship with the response variable.
/// This often leads to models with better predictive power, especially when the predictors are highly correlated.
/// </para>
/// <para>
/// For Beginners:
/// Think of PLS regression as a way to find the most important patterns in your input data that are also 
/// strongly related to what you're trying to predict. It's like finding the key ingredients in a recipe 
/// that most influence the taste, rather than just the most abundant ingredients.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PLS regression for correlated predictors
/// var options = new PartialLeastSquaresRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 3 correlated features
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 }, { 10, 11, 12 }, { 13, 14, 15 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 6.0, 15.1, 24.0, 33.2, 42.0 });
///
/// // Train by finding latent components maximizing covariance
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PartialLeastSquaresRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 16, 17, 18 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("PLS-Regression: A Basic Tool of Chemometrics", "https://doi.org/10.1016/S0169-7439(01)00155-1")]
public partial class PartialLeastSquaresRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the partial least squares regression model.
    /// </summary>
    /// <value>
    /// Contains settings like the number of components to extract.
    /// </value>
    private readonly PartialLeastSquaresRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The loadings matrix (P) that represents how the original variables load onto the components.
    /// </summary>
    /// <value>
    /// A matrix where each column represents the loadings for a component.
    /// </value>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _loadings;

    /// <summary>
    /// The scores matrix (T) that represents the projection of the original data onto the components.
    /// </summary>
    /// <value>
    /// A matrix where each column represents the scores for a component.
    /// </value>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _scores;

    /// <summary>
    /// The weights matrix (W) used to transform the original variables into components.
    /// </summary>
    /// <value>
    /// A matrix where each column represents the weights for a component.
    /// </value>
    [AiDotNet.Attributes.FittedParameter]
    private Tensor<T> _weights;

    /// <summary>
    /// Y-loadings (c) from the NIPALS algorithm: c_k = t_k'*y / (t_k'*t_k).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _yLoadings = new Vector<T>(0);

    /// <summary>
    /// The mean of the target variable used for centering.
    /// </summary>
    /// <value>
    /// The mean value of the target variable.
    /// </value>
    private T _yMean;

    /// <summary>
    /// The means of the predictor variables used for centering.
    /// </summary>
    /// <value>
    /// A vector containing the mean value of each predictor variable.
    /// </value>
    [Buffer]
    private Vector<T> _xMean;

    /// <summary>
    /// The standard deviation of the target variable used for scaling.
    /// </summary>
    /// <value>
    /// Always 1: the target is not scaled. Kept so that saved models keep their layout.
    /// </value>
    private T _yStd;

    /// <summary>
    /// The standard deviations of the predictor variables used for scaling.
    /// </summary>
    /// <value>
    /// A vector containing the standard deviation of each predictor variable.
    /// </value>
    [Buffer]
    private Vector<T> _xStd;

    /// <summary>
    /// Initializes a new instance of the PartialLeastSquaresRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the PLS regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the PLS regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public PartialLeastSquaresRegression(PartialLeastSquaresRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new PartialLeastSquaresRegressionOptions<T>();
        _loadings = new Matrix<T>(0, 0);
        _scores = new Matrix<T>(0, 0);
        _weights = new Tensor<T>([0, 0]);
        _yMean = NumOps.Zero;
        _xMean = new Vector<T>(0);
        _yStd = NumOps.Zero;
        _xStd = new Vector<T>(0);
    }

    /// <summary>PLS doesn't benefit from optimizer parameter injection.</summary>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>
    /// Trains the model with NIPALS, the algorithm that defines PLS.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// The features are centred and scaled. Each component is then the direction with the largest covariance with what is
    /// left of the target, and the target is regressed on the components' scores. Without a penalty that is scikit-learn's
    /// PLSRegression; with one it is PLSRegression followed by Ridge, Lasso or ElasticNet on its scores.
    /// </para>
    /// <para><b>For Beginners:</b> The model combines your features into a few new ones that go together with the target as
    /// closely as possible, and fits a straight line to those. This works even when features say nearly the same thing or
    /// when there are more features than rows.</para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    /// <remarks>
    /// The weights count in the means, the scaling, the covariances and the final regression, so a weight of 2 gives every
    /// component the same direction as having the row twice.
    /// </remarks>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        if (_options.NumComponents < 1)
        {
            throw new InvalidOperationException($"{nameof(_options.NumComponents)} must be at least 1, not {_options.NumComponents}.");
        }

        var (l1, l2) = GetPenalty();
        var data = ComponentRegression.Prepare(
            x, y, _options, _options.ScaleFeatures, sampleWeights, sampleDeviation: true, GetType().Name);
        int n = x.Rows;
        int p = x.Columns;
        TrainingFeatureCount = p;
        int components = Math.Min(_options.NumComponents, Math.Min(_options.UseIntercept ? Math.Max(1, n - 1) : n, p));

        var engine = Engine;
        var residual = data.Features;
        var target = data.Target;
        double featureNorm = Math.Sqrt(engine.TensorSum(engine.TensorSquare(Tensor<double>.FromMatrix(residual))));
        double targetNorm = Math.Sqrt(engine.DotProduct(target, target));
        var weights = new List<Vector<double>>(components);
        var directions = new List<Vector<double>>(components);
        var loadings = new List<Vector<double>>(components);
        var scores = new List<Vector<double>>(components);
        for (int k = 0; k < components; k++)
        {
            var transposed = engine.MatrixTranspose(residual);
            var weight = engine.MatrixVectorMultiply(transposed, target);
            double norm = Math.Sqrt(engine.DotProduct(weight, weight));

            // Nothing is left that goes together with the target: another component would be rounding noise.
            if (norm <= NoiseLevel * featureNorm * targetNorm) break;
            weight = engine.Divide(weight, norm);
            var score = engine.MatrixVectorMultiply(residual, weight);
            double size = engine.DotProduct(score, score);
            var loading = engine.Divide(engine.MatrixVectorMultiply(transposed, score), size);

            // The direction that gives this score from the features before anything was taken out of them.
            var direction = weight;
            for (int j = 0; j < k; j++)
            {
                direction = engine.Subtract(direction, engine.Multiply(directions[j], engine.DotProduct(loadings[j], weight)));
            }

            target = engine.Subtract(target, engine.Multiply(score, engine.DotProduct(target, score) / size));
            residual = engine.MatrixSubtract(residual, engine.MatrixMultiply(
                ComponentRegression.Stack(new[] { score }, n), engine.MatrixTranspose(ComponentRegression.Stack(new[] { loading }, p))));
            weights.Add(weight);
            directions.Add(direction);
            loadings.Add(loading);
            scores.Add(score);
        }

        var allScores = ComponentRegression.Stack(scores, n);
        var (scoreCoefficients, fit) = ComponentRegression.Regress(
            data, ComponentRegression.Stack(directions, p), allScores, l1, l2, _options.UseIntercept);
        _weights = Tensor<double>.FromMatrix(ComponentRegression.Stack(weights, p)).Cast<T>();
        _loadings = Tensor<double>.FromMatrix(ComponentRegression.Stack(loadings, p)).Cast<T>().ToMatrix();
        _scores = Tensor<double>.FromMatrix(allScores).Cast<T>().ToMatrix();
        _yLoadings = new Vector<T>(scoreCoefficients.Select(NumOps.FromDouble).ToArray());
        _xMean = data.Means.AsTensor().Cast<T>().ToVector();
        _xStd = data.Scale.AsTensor().Cast<T>().ToVector();
        _yMean = NumOps.FromDouble(data.TargetMean);
        _yStd = NumOps.One;
        SetLeastSquaresFit(fit);
    }

    /// <summary>A covariance this small next to the sizes of the features and the target is rounding noise.</summary>
    private const double NoiseLevel = 1e-13;

    /// <summary>
    /// Makes predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A vector of predicted values for each input example.</returns>
    /// <remarks>
    /// <para>
    /// This method scales the input data using the means and standard deviations from the training data,
    /// applies the regression coefficients, and adds the intercept to produce predictions.
    /// </para>
    /// <para>
    /// For Beginners:
    /// After training, this method is used to make predictions on new data. It first scales your input data
    /// the same way the training data was scaled, then applies the learned model to calculate the predicted values.
    /// This is the main purpose of building a regression model - to predict values for new examples.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // Use base linear prediction: input * Coefficients + Intercept
        var predictions = input.Multiply(Coefficients);
        return Engine.Add(predictions, Engine.Fill(predictions.Length, Intercept));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Coefficients"] = Coefficients;
        metadata.AdditionalInfo["Loadings"] = _loadings;
        metadata.AdditionalInfo["Scores"] = _scores;
        metadata.AdditionalInfo["Weights"] = _weights;
        metadata.AdditionalInfo["NumComponents"] = _yLoadings.Length;
        metadata.AdditionalInfo["FeatureImportance"] = CalculateFeatureImportances();
        return metadata;
    }

    /// <summary>
    /// Calculates each feature's variable importance in projection (VIP).
    /// </summary>
    /// <returns>One value per feature, never negative; their mean square is 1.</returns>
    /// <remarks>
    /// <para>
    /// VIP_j = sqrt(p * sum_a s_a * w_ja^2 / sum_a s_a), with w_a the weights of component a and s_a the part of the target's
    /// sum of squares that it explains (Wold, Sjostrom and Eriksson 2001).
    /// </para>
    /// <para><b>For Beginners:</b> A value above 1 marks a feature that matters more than the average one for the prediction.
    /// </para>
    /// </remarks>
    protected override Vector<T> CalculateFeatureImportances()
    {
        int components = _yLoadings.Length;
        int features = Coefficients.Length;
        if (components == 0 || features == 0) return new Vector<T>(features);

        var squaredScores = Engine.ReduceSum(
            Engine.TensorSquare(Tensor<T>.FromMatrix(_scores).Cast<double>()), new[] { 0 }, keepDims: false).ToVector();
        var slopes = _yLoadings.AsTensor().Cast<double>().ToVector();
        var explained = Engine.Multiply(squaredScores, Engine.Multiply(slopes, slopes));
        double total = Engine.Sum(explained);
        if (total == 0.0) return new Vector<T>(features);
        var shares = Engine.MatrixVectorMultiply(Engine.TensorSquare(_weights.Cast<double>()).ToMatrix(), explained);
        return Engine.Sqrt(Engine.Multiply(shares, features / total)).AsTensor().Cast<T>().ToVector();
    }
}
