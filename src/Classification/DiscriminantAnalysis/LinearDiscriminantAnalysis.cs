using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.DiscriminantAnalysis;

/// <summary>
/// Linear Discriminant Analysis classifier.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// LDA finds a linear combination of features that best separates classes.
/// It projects data onto a lower-dimensional space while maximizing class separation.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Linear Discriminant Analysis (LDA) is a classification technique that:
///
/// 1. Finds the directions that best separate the classes
/// 2. Projects the data onto these directions
/// 3. Classifies based on which class region the projection falls into
///
/// Key assumptions:
/// - Each class follows a Gaussian distribution
/// - All classes share the same covariance matrix
/// - Features are continuous
///
/// When to use LDA:
/// - When classes are well-separated
/// - When you have more samples than features
/// - When you want a simple, interpretable classifier
/// - As a dimensionality reduction technique
///
/// Trade-offs:
/// - Assumes shared covariance (use QDA if classes differ)
/// - Linear boundaries (may not work for complex patterns)
/// - Sensitive to outliers
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create LDA classifier for linear class separation
/// var options = new DiscriminantAnalysisOptions&lt;double&gt;();
///
/// // Prepare training data with two classes: 6 samples, 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train to find optimal linear projection for class separation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LinearDiscriminantAnalysis&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Classify new sample using discriminant function
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("The Use of Multiple Measurements in Taxonomic Problems", "https://doi.org/10.1111/j.1469-1809.1936.tb02137.x")]
public partial class LinearDiscriminantAnalysis<T> : ProbabilisticClassifierBase<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The flattened class means. Its own comment says LDA has no simple parameter vector, but it DOES serialize the means and a test asserts they are non-empty after training -- deleting the surface on the strength of the comment was wrong. PackParameters and UnpackParameters ARE the previous
    /// GetParameters and SetParameters, renamed rather than rewritten, so the layout is
    /// byte-for-byte unchanged. What changes is that the COUNT now folds this same
    /// component instead of ClassifierBase's NumFeatures * NumClasses formula, which
    /// described the classifier's shape rather than what it serializes.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }
    /// <summary>
    /// LDA computes parameters from class covariance matrices during training.
    /// It does not support flat parameter initialization.
    /// </summary>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Gets the LDA-specific options.
    /// </summary>
    protected new DiscriminantAnalysisOptions<T> Options => (DiscriminantAnalysisOptions<T>)base.Options;

    /// <summary>
    /// Class means for each class.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _classMeans = new Matrix<T>(0, 0);

    /// <summary>
    /// Pooled within-class covariance matrix (shared by all classes).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _pooledCovariance = new Matrix<T>(0, 0);

    /// <summary>
    /// Inverse of the pooled covariance matrix.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _covarianceInverse = new Matrix<T>(0, 0);

    /// <summary>
    /// Class priors (prior probabilities).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _classPriors = new Vector<T>(0);

    /// <summary>
    /// Initializes a new instance of the LinearDiscriminantAnalysis class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public LinearDiscriminantAnalysis(DiscriminantAnalysisOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new DiscriminantAnalysisOptions<T>(), regularization, new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// True for a model from a file saved when the covariance was divided by n minus the number of classes and always inverted directly. It keeps
    /// that rule when it is trained again.
    /// </summary>
    private bool _keepsEarlierCovariance;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("LinearDiscriminantAnalysis._keepsEarlierCovariance", () => _keepsEarlierCovariance = true);
    }

    /// <summary>
    /// Trains the LDA classifier on the provided data.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        // Compute class means
        _classMeans = ComputeClassMeans(x, y);

        // Compute class priors
        _classPriors = ComputeClassPriors(y);

        // Compute pooled within-class covariance
        _pooledCovariance = ComputePooledCovariance(x, y);

        // Add regularization if specified
        if (Options.RegularizationParam > 0)
        {
            _pooledCovariance = AddRegularization(_pooledCovariance);
        }

        // Without regularization: scikit-learn's default solver, which answers with constant and collinear columns too.
        // With no more rows than classes the rows have no spread, and the tiny ridge of the pooled covariance decides.
        var within = _keepsEarlierCovariance || Options.RegularizationParam > 0 || x.Rows <= NumClasses ? null : WithinClasses(x, y);
        _covarianceInverse = within is { Rank: > 0 }
            ? new Tensor<double>(within.Inverse(), new[] { NumFeatures, NumFeatures }).Cast<T>().ToMatrix()
            : ComputeInverse(_pooledCovariance);
    }

    /// <summary>
    /// Computes the mean vector for each class.
    /// </summary>
    private Matrix<T> ComputeClassMeans(Matrix<T> x, Vector<T> y)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been fitted.");
        }

        if (x.Rows == 0)
        {
            return new Matrix<T>(NumClasses, NumFeatures);
        }

        // Weighted sums of the features per class with weights 1 / class count (empty classes stay zero)
        var engine = Engine;
        return engine.TensorMatMul(engine.TensorTranspose(ClassMeanWeights(y)), Tensor<T>.FromMatrix(x)).ToMatrix();
    }

    /// <summary>
    /// Computes class prior probabilities.
    /// </summary>
    private Vector<T> ComputeClassPriors(Vector<T> y)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been fitted.");
        }

        // Class counts in int (a sum of one-hot rows in T stops at 2048 for Half), divided in double
        int n = y.Length;
        return n == 0 ? new Vector<T>(NumClasses) : CountFractions(CountClasses(y), n).ToVector();
    }

    /// <summary>The spread of the rows around their class means.</summary>
    private WithinClassCovariance WithinClasses(Matrix<T> x, Vector<T> y)
    {
        int[] classes = GetClassIndexTensor(y).ToArray();
        int rows = x.Rows;
        int columns = NumFeatures;
        var means = new double[NumClasses * columns];
        var counts = new int[NumClasses];
        double[] values = DoubleArrays.From(x);
        for (int r = 0; r < rows; r++)
        {
            int cls = classes[r];
            int count = ++counts[cls];
            double invCount = 1.0 / count;
            int rowOffset = r * columns;
            int meanOffset = cls * columns;
            for (int c = 0; c < columns; c++)
            {
                double value = values[rowOffset + c];
                means[meanOffset + c] += (value - means[meanOffset + c]) * invCount;
            }
        }

        for (int r = 0; r < rows; r++)
        {
            int rowOffset = r * columns;
            int meanOffset = classes[r] * columns;
            for (int c = 0; c < columns; c++)
            {
                values[rowOffset + c] -= means[meanOffset + c];
            }
        }

        return new WithinClassCovariance(values, columns);
    }

    /// <summary>
    /// Computes the pooled within-class covariance matrix.
    /// </summary>
    private Matrix<T> ComputePooledCovariance(Matrix<T> x, Vector<T> y)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been fitted.");
        }

        var engine = Engine;
        var membership = ClassMembership(y);

        // Samples of a known class, centered on their class mean (rows of unknown labels become zero)
        var known = engine.ReduceSum(membership, new[] { 1 }, true);
        int totalCount = engine.TensorCountNonzero(known);
        var classMeanPerSample = engine.TensorMatMul(membership, Tensor<T>.FromMatrix(_classMeans));
        var centered = engine.TensorMultiply(
            engine.TensorSubtract(Tensor<T>.FromMatrix(x), classMeanPerSample), known);

        // Sum of (x - mean)(x - mean)^T divided by n, as every solver of scikit-learn's LinearDiscriminantAnalysis does
        // When totalCount <= NumClasses, covariance may be rank-deficient
        bool insufficientSamples = totalCount <= NumClasses;
        // (the deviations are scaled by 1 / sqrt(denominator) before the products, so the sums only
        // overflow Half when the covariance itself does)
        int divisor = _keepsEarlierCovariance ? totalCount - NumClasses : totalCount;
        var scaled = engine.TensorMultiplyScalar(centered, NumOps.FromDouble(1.0 / Math.Sqrt(Math.Max(1, divisor))));
        var covariance = engine.TensorMatMul(engine.TensorTranspose(scaled), scaled);

        // Add automatic regularization when samples are insufficient to ensure positive definiteness
        if (insufficientSamples)
        {
            covariance = engine.TensorAdd(covariance,
                engine.TensorMultiplyScalar(engine.TensorEye<T>(NumFeatures), NumOps.FromDouble(1e-6)));
        }

        return covariance.ToMatrix();
    }

    /// <summary>
    /// Adds regularization to the covariance matrix.
    /// </summary>
    private Matrix<T> AddRegularization(Matrix<T> covariance)
    {
        T regParam = NumOps.FromDouble(Options.RegularizationParam);

        // Add regularization to diagonal: Sigma + reg * I
        var engine = Engine;
        return engine.TensorAdd(Tensor<T>.FromMatrix(covariance),
            engine.TensorMultiplyScalar(engine.TensorEye<T>(NumFeatures), regParam)).ToMatrix();
    }

    /// <summary>
    /// Computes the inverse of a matrix using Gaussian elimination.
    /// </summary>
    private Matrix<T> ComputeInverse(Matrix<T> matrix) => InvertMatrix(matrix);

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_classMeans is null || _covarianceInverse is null || _classPriors is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        var logits = ComputeLinearDiscriminants(input);
        return ClassIndicesToLabels(ArgMaxRows(logits.ToMatrix()));
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_classMeans is null || _covarianceInverse is null || _classPriors is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        var logits = ComputeLinearDiscriminants(input);
        return Engine.Softmax(logits, 1).ToMatrix();
    }

    /// <summary>
    /// Computes the linear discriminant scores: x * (Sigma^-1 * mu_c) - 0.5 * mu_c^T * Sigma^-1 * mu_c + log(prior_c).
    /// Because the quadratic term -0.5 * x^T * Sigma^-1 * x is shared across all classes, it cancels out in both
    /// softmax and argmax, reducing complexity from O(C * N * F^2) to O(C * F^2 + N * F * C).
    /// </summary>
    private Tensor<T> ComputeLinearDiscriminants(Matrix<T> input)
    {
        var engine = Engine;
        var samples = Tensor<T>.FromMatrix(input.Columns == NumFeatures
            ? input
            : input.GetSubMatrix(0, 0, input.Rows, NumFeatures));
        var means = Tensor<T>.FromMatrix(_classMeans);
        var inverse = Tensor<T>.FromMatrix(_covarianceInverse);
        var logPriors = engine.TensorLog(_classPriors.AsTensor());
        T minusHalf = NumOps.FromDouble(-0.5);

        // Center samples and class means on the grand mean of the class centroids before multiplying by Sigma^-1.
        // Shifting both x and mu_c by the same constant leaves (x - mu_c) exact and prevents catastrophic
        // cancellation in x * w^T - 0.5 * mu_c * w^T when features carry a large constant offset (e.g. 1e15).
        // Accumulate centroid mean in double precision so Half centroids with large magnitudes do not overflow 65504.
        var center = engine.ReduceMean(means.Cast<double>(), new[] { 0 }, keepDims: true).Cast<T>();
        var centeredMeans = engine.TensorSubtract(means, engine.TensorBroadcastTo(center, means.Shape.ToArray()));
        var centeredSamples = engine.TensorSubtract(samples, engine.TensorBroadcastTo(center, samples.Shape.ToArray()));

        // weights = centeredMeans * inverse  [NumClasses, NumFeatures]
        var weights = engine.TensorMatMul(centeredMeans, inverse);
        // quadTerm = -0.5 * sum_f(centeredMeans * weights) + log(priors)  [1, NumClasses]
        var quadTerm = engine.ReduceSum(engine.TensorMultiply(centeredMeans, weights), new[] { 1 }, false);
        var intercepts = engine.TensorAdd(engine.TensorMultiplyScalar(quadTerm, minusHalf), logPriors)
            .Reshape(1, NumClasses);

        // logits = centeredSamples * weights^T + intercepts  [N, NumClasses]
        var linear = engine.TensorMatMul(centeredSamples, engine.TensorTranspose(weights));
        return engine.TensorAdd(linear, engine.TensorBroadcastTo(intercepts, linear.Shape.ToArray()));
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input)
    {
        var probs = PredictProbabilities(input);
        if (probs.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        var engine = Engine;
        return engine.TensorLog(engine.TensorClampMin(Tensor<T>.FromMatrix(probs), Tolerance(1e-15))).ToMatrix();
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["RegularizationParam"] = Options.RegularizationParam;
        return metadata;
    }

    /// <inheritdoc/>
    private Vector<T> PackParameters()
    {
        // LDA doesn't have a simple parameter vector like linear classifiers
        // Return flattened class means for serialization
        if (_classMeans is null)
        {
            return new Vector<T>(0);
        }

        return _classMeans.ToRowVector();
    }

    /// <inheritdoc/>
    private void UnpackParameters(Vector<T> parameters)
    {
        // LDA computes parameters from class statistics, not direct parameter setting.
        // Accept silently so the optimizer can initialize the model without crashing.
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        // Return a fresh instance — LDA parameters come from training, not direct setting
        return CreateNewInstance();
    }

    private void SerializeMatrix(Dictionary<string, object> data, string name, Matrix<T>? matrix)
    {
        if (matrix is null) return;
        data[name] = matrix.ToRowVector().ToArray();
        data[$"{name}Rows"] = matrix.Rows;
        data[$"{name}Cols"] = matrix.Columns;
    }

    private Matrix<T>? DeserializeMatrix(JObject obj, string name)
    {
        var token = obj[name];
        if (token is null) return null;
        var arr = token.ToObject<T[]>() ?? Array.Empty<T>();
        int rows = obj[$"{name}Rows"]?.ToObject<int>() ?? 0;
        int cols = obj[$"{name}Cols"]?.ToObject<int>() ?? 0;
        if (rows <= 0 || cols <= 0) return null;
        if (arr.Length < rows * cols)
        {
            throw new InvalidOperationException(
                $"Deserialization failed: {name} array length {arr.Length} is less than expected {rows}x{cols}={rows * cols}.");
        }
        var values = new T[rows * cols];
        Array.Copy(arr, values, values.Length);
        return new Tensor<T>(values, new[] { rows, cols }).ToMatrix();
    }

    private void SerializeVector(Dictionary<string, object> data, string name, Vector<T>? vector)
    {
        if (vector is null) return;
        data[name] = vector.ToArray();
    }

    private Vector<T>? DeserializeVector(JObject obj, string name)
    {
        var token = obj[name];
        if (token is null) return null;
        var arr = token.ToObject<T[]>() ?? Array.Empty<T>();
        if (arr.Length == 0) return null;
        return Vector<T>.Wrap(arr);
    }
}

/// <summary>
/// Configuration options for discriminant analysis classifiers.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public class DiscriminantAnalysisOptions<T> : ClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the regularization parameter.
    /// </summary>
    /// <value>
    /// Value added to the diagonal of the covariance matrix. Default is 0, as in scikit-learn, whose
    /// LinearDiscriminantAnalysis has no shrinkage and whose QuadraticDiscriminantAnalysis has reg_param = 0.
    /// </value>
    /// <remarks>
    /// <para>
    /// Linear discriminant analysis answers with constant and collinear columns without it. Quadratic discriminant analysis
    /// refuses a class whose own rows leave its covariance singular; a small value such as 0.0001 then helps.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this at 0 unless training reports that a class has too few rows or columns that
    /// repeat each other.</para>
    /// </remarks>
    public double RegularizationParam { get; set; }
}
