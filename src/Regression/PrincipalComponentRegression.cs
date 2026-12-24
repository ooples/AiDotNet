using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Principal Component Regression (PCR), a technique that combines principal component analysis (PCA) 
/// with linear regression to handle multicollinearity in the predictor variables.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Principal Component Regression works by first performing principal component analysis (PCA) on the predictor 
/// variables to reduce their dimensionality, then using these principal components as predictors in a linear 
/// regression model. This approach is particularly useful when dealing with multicollinearity (high correlation 
/// among predictor variables) or when the number of predictors is large relative to the number of observations.
/// </para>
/// <para>
/// The algorithm first centers and scales the data, performs PCA to extract principal components, selects a 
/// subset of these components based on either a fixed number or explained variance ratio, and then performs 
/// linear regression using the selected components.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of PCR as a two-step process: first, it finds the most important patterns in your input data 
/// (principal components), then it uses these patterns instead of the original variables to build a regression model. 
/// This can help when your original variables are highly related to each other (multicollinear), which can cause 
/// problems in standard regression.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Principal Component Regression to handle multicollinearity
/// var options = new PrincipalComponentRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 3 features
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 }, { 10, 11, 12 }, { 13, 14, 15 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 6.0, 15.1, 24.0, 33.2, 42.0 });
///
/// // Train with PCA dimensionality reduction then regression
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PrincipalComponentRegression&lt;double&gt;(options))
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
    [ResearchPaper("Principal Component Analysis", "https://doi.org/10.1007/978-1-4757-1904-8")]
public partial class PrincipalComponentRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the principal component regression model.
    /// </summary>
    /// <value>
    /// Contains settings like the number of components to use or the explained variance ratio threshold.
    /// </value>
    private readonly PrincipalComponentRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The principal components extracted from the training data.
    /// </summary>
    /// <value>
    /// A matrix where each column represents a principal component.
    /// </value>
    [Buffer]
    private Matrix<T> _components;

    /// <summary>
    /// The mean of each predictor variable used for centering.
    /// </summary>
    /// <value>
    /// A vector containing the mean value of each predictor variable.
    /// </value>
    [Buffer]
    private Vector<T> _xMean;

    /// <summary>
    /// The mean of the target variable used for centering.
    /// </summary>
    /// <value>
    /// The mean value of the target variable.
    /// </value>
    private T _yMean;

    /// <summary>
    /// The standard deviation of each predictor variable used for scaling.
    /// </summary>
    /// <value>
    /// A vector containing the standard deviation of each predictor variable.
    /// </value>
    [Buffer]
    private Vector<T> _xStd;

    /// <summary>
    /// The standard deviation of the target variable used for scaling.
    /// </summary>
    /// <value>
    /// The standard deviation value of the target variable.
    /// </value>
    private T _yStd;

    /// <summary>
    /// Initializes a new instance of the PrincipalComponentRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the PCR model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the PCR model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public PrincipalComponentRegression(PrincipalComponentRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new PrincipalComponentRegressionOptions<T>();
        _components = new Matrix<T>(0, 0);
        _xMean = Vector<T>.Empty();
        _yMean = NumOps.Zero;
        _xStd = Vector<T>.Empty();
        _yStd = NumOps.Zero;
    }

    /// <summary>PCR doesn't benefit from optimizer parameter injection.</summary>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>
    /// Trains the model: finds the principal components of the features and regresses the target on their scores.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This is scikit-learn's StandardScaler, PCA and LinearRegression in a row. With a penalty the last step is Ridge, Lasso or
    /// ElasticNet: the penalty is on the coefficients of the component scores.
    /// </para>
    /// <para><b>For Beginners:</b> The model first looks for the few directions in which your features vary most, and then fits a
    /// straight line to those directions instead of to the features themselves.</para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    /// <remarks>
    /// The weights count in the means, the scaling, the components and the regression, so a weight of 2 is the same as having the
    /// row twice.
    /// </remarks>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        if (_options.NumComponents < 0)
        {
            throw new InvalidOperationException($"{nameof(_options.NumComponents)} must not be negative, but is {_options.NumComponents}.");
        }

        if (_options.NumComponents == 0 && !(_options.ExplainedVarianceRatio > 0.0 && _options.ExplainedVarianceRatio <= 1.0))
        {
            throw new InvalidOperationException(
                $"{nameof(_options.ExplainedVarianceRatio)} must be above 0 and at most 1, not {_options.ExplainedVarianceRatio}.");
        }

        if (x.Rows < 2 || x.Columns == 0)
        {
            throw new ArgumentException(
                "Principal component regression requires at least two rows and one feature.", nameof(x));
        }

        var (l1, l2) = GetPenalty();
        var data = ComponentRegression.Prepare(
            x, y, _options, _options.ScaleFeatures, sampleWeights, sampleDeviation: false, GetType().Name);
        TrainingFeatureCount = x.Columns;
        var components = FindComponents(data.Features);
        var (_, fit) = ComponentRegression.Regress(
            data, components, data.Features.Multiply(components), l1, l2, _options.UseIntercept);
        _components = Tensor<double>.FromMatrix(components).Cast<T>().ToMatrix();
        _xMean = data.Means.AsTensor().Cast<T>().ToVector();
        _xStd = data.Scale.AsTensor().Cast<T>().ToVector();
        _yMean = NumOps.FromDouble(data.TargetMean);
        _yStd = NumOps.One;
        SetLeastSquaresFit(fit);
    }

    /// <summary>The chosen principal components, one per column, those with the largest variance first.</summary>
    private Matrix<double> FindComponents(Matrix<double> features)
    {
        var svd = new SvdDecomposition<double>(features);
        double[] singular = svd.S.ToArray();

        // Components without variance hold only rounding noise.
        double noise = Math.Max(features.Rows, features.Columns) * 2.220446049250313e-16 * singular[0];
        int count = singular.Count(value => value > noise);
        if (_options.NumComponents > 0)
        {
            count = Math.Min(count, _options.NumComponents);
        }
        else if (_options.ExplainedVarianceRatio < 1.0)
        {
            // As scikit-learn's PCA: the fewest components that together explain more than the given share.
            double total = singular.Sum(value => value * value);
            double explained = 0.0;
            count = Math.Min(count, 1 + singular.TakeWhile(
                value => (explained += value * value / total) <= _options.ExplainedVarianceRatio).Count());
        }

        // The sign of a component is arbitrary; its entry of largest size is made positive.
        return ComponentRegression.Stack(
            Enumerable.Range(0, count).Select(k =>
            {
                var component = svd.Vt.GetRow(k);
                double low = component.Min();
                return -low > component.Max() ? Engine.Multiply(component, -1.0) : component;
            }).ToList(),
            features.Columns);
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        // OLS coefficients are in original space. Use base class prediction.
        return base.Predict(input);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Coefficients"] = Coefficients;
        metadata.AdditionalInfo["Components"] = _components;
        metadata.AdditionalInfo["NumComponents"] = _components.Columns;
        metadata.AdditionalInfo["FeatureImportance"] = CalculateFeatureImportances();
        return metadata;
    }

    /// <summary>
    /// Calculates each feature's importance: the absolute value of its coefficient.
    /// </summary>
    protected override Vector<T> CalculateFeatureImportances()
    {
        // Feature importances are based on the magnitude of the coefficients
        return Coefficients.Transform(NumOps.Abs);
    }
}
