using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Kernel Ridge Regression, a powerful nonlinear regression technique that combines
/// ridge regression with the kernel trick to capture complex nonlinear relationships.
/// </summary>
/// <remarks>
/// <para>
/// Kernel Ridge Regression extends linear ridge regression by applying the "kernel trick" to implicitly
/// map the input features to a higher-dimensional space without explicitly computing the transformation.
/// This allows the model to capture complex nonlinear relationships while still maintaining the computational
/// efficiency of ridge regression. The regularization parameter (lambda) helps prevent overfitting by
/// penalizing large coefficients.
/// </para>
/// <para><b>For Beginners:</b> Kernel Ridge Regression is like using a special lens that helps see complex patterns in your data.
/// 
/// Regular linear models can only fit straight lines to data, but many real-world relationships aren't straight.
/// Kernel Ridge Regression solves this by:
/// - Using "kernels" to transform your data into a format where complex relationships become simpler
/// - Finding patterns in this transformed space
/// - Adding "ridge" regularization to prevent the model from becoming too complex or overfitting
/// 
/// Think of it like this: If you tried to separate red and blue dots on a sheet of paper with a single line,
/// sometimes it's impossible. But if you could lift some dots off the page (into 3D space), you might be able
/// to separate them with a flat plane. Kernels do something similar - they transform your data so that complex
/// patterns become easier to find.
/// 
/// This technique is particularly good for:
/// - Medium-sized datasets with complex relationships
/// - Problems where the relationship between inputs and outputs is highly nonlinear
/// - When you need both good prediction accuracy and the ability to adjust how much the model fits to noise
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Kernel Ridge Regression for nonlinear relationships
/// var options = new KernelRidgeRegressionOptions();
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train with kernel trick and L2 regularization
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new KernelRidgeRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Kernel)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Kernel Methods for Pattern Analysis", "https://doi.org/10.1017/CBO9780511809682")]
public partial class KernelRidgeRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public KernelRidgeRegression()
        : this(new KernelRidgeRegressionOptions())
    {
    }

    /// <summary>
    /// Empty: the Gram matrix has an entry per pair of training rows and is needed only for the solve, so a trained model
    /// does not hold it. The field stays because the files of earlier versions carry the matrix.
    /// </summary>
    [Buffer]
    private Matrix<T> _gramMatrix;

    /// <summary>
    /// The dual coefficients used for making predictions.
    /// </summary>
    [Buffer]
    private Vector<T> _dualCoefficients;
    [Buffer]
    private T _yMean;

    /// <summary>KRR doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    // The gamma the last fit took from its table in place of the default of 1. It is kept in the options, which Predict
    // reads, so the next fit puts the default back first. A gamma the caller set in between stays.
    private double _scaledGamma;

    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Gets the configuration options specific to Kernel Ridge Regression.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to the configuration options that control the Kernel Ridge Regression
    /// algorithm, such as the regularization parameter (lambda) and the matrix decomposition type used for
    /// solving the linear system.
    /// </para>
    /// </remarks>
    private new KernelRidgeRegressionOptions Options => (KernelRidgeRegressionOptions)base.Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="KernelRidgeRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Configuration options for the Kernel Ridge Regression algorithm.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Kernel Ridge Regression model with the specified options and regularization
    /// strategy. The options control parameters such as the regularization strength (lambda) and the matrix
    /// decomposition type. If no regularization is specified, no regularization is applied beyond the ridge penalty.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Kernel Ridge Regression model.
    /// 
    /// When creating a model, you need to specify:
    /// - Options: Controls settings like the regularization strength (lambda), which determines how much the model
    ///   balances between fitting the training data perfectly and keeping the model simple
    /// - Regularization: Optional additional method to prevent overfitting
    /// 
    /// Example:
    /// ```csharp
    /// // Create options for Kernel Ridge Regression
    /// var options = new KernelRidgeRegressionOptions { 
    ///     LambdaKRR = 0.1,
    ///     KernelType = KernelType.RBF
    /// };
    /// 
    /// // Create the model
    /// var krr = new KernelRidgeRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public KernelRidgeRegression(KernelRidgeRegressionOptions options, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _gramMatrix = Matrix<T>.Empty();
        _dualCoefficients = Vector<T>.Empty();
        _yMean = NumOps.Zero;
    }

    /// <summary>
    /// Optimizes the Kernel Ridge Regression model based on the provided training data.
    /// </summary>
    /// <param name="X">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in X.</param>
    /// <remarks>
    /// <para>
    /// This method builds the Kernel Ridge Regression model by computing the Gram (kernel) matrix, which represents
    /// the similarity between all pairs of training samples, adding a ridge penalty to the diagonal for regularization,
    /// and solving for the dual coefficients. These coefficients, along with the support vectors (training samples),
    /// are used for making predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method does the actual "learning" for the model.
    /// 
    /// Here's what happens during this process:
    /// 1. The model calculates how similar each training example is to every other training example
    ///    (this creates what's called the "Gram matrix" or "kernel matrix")
    /// 2. It adds the ridge penalty to the diagonal of this matrix (this is the regularization that helps
    ///    prevent overfitting)
    /// 3. It solves a mathematical equation to find the best "dual coefficients" - these determine
    ///    how much each training example influences predictions
    /// 4. It stores these coefficients and the training data (support vectors) for making predictions later
    /// 
    /// This process allows the model to capture complex patterns in your data while still maintaining
    /// good generalization to new, unseen data.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> X, Vector<T> y)
    {
        int n = X.Rows;

        // Center y for translation equivariance (predictions get _yMean added back)
        var engine = Engine;
        _yMean = NumOps.Divide(engine.Sum(y), NumOps.FromDouble(n));
        var yCentered = engine.Subtract(y, engine.Fill(n, _yMean));

        // Every fit takes gamma from its own table, not from the table before.
        if (_scaledGamma > 0 && Options.Gamma == _scaledGamma) Options.Gamma = 1.0;
        _scaledGamma = 0;

        // Auto-tune Gamma if using the default value and RBF/Laplacian kernel.
        // The default Gamma=1.0 is too large for features with range >> 1, causing
        // the kernel matrix to collapse to near-identity. Use 1/(n_features * Var(X))
        // following the scikit-learn "scale" convention.
        if (Options.KernelType is KernelType.RBF or KernelType.Laplacian && Math.Abs(Options.Gamma - 1.0) < 1e-12)
        {
            // Sum over features of the population variance of each column (two-pass: mean, then deviations)
            var xTensor = Tensor<T>.FromMatrix(X);
            var columnMeans = engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
            var deviations = engine.TensorSubtract(xTensor, engine.TensorBroadcastTo(columnMeans, new[] { n, X.Columns }));
            var columnVariances = engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorSquare(deviations), new[] { 0 }, keepDims: false), NumOps.FromDouble(n));
            T totalVariance = engine.TensorSum(columnVariances);

            if (NumOps.GreaterThan(totalVariance, NumOps.FromDouble(1e-10)))
            {
                // Gamma is a double-valued option, so the scalar result is converted once here.
                _scaledGamma = 1.0 / NumOps.ToDouble(totalVariance);
                Options.Gamma = _scaledGamma;
            }
        }

        // Compute the Gram matrix
        var gram = KernelMatrix(X, X);

        // Add ridge penalty to the diagonal (LambdaKRR is the primary regularization for KRR)
        GaussianProcesses.GaussianProcessEngineOps.AddToDiagonalInPlace(gram, NumOps.FromDouble(Options.LambdaKRR));

        // Add additional regularization strength if specified
        var regularizationStrength = Regularization?.GetOptions().Strength ?? 0.0;
        if (regularizationStrength > 0)
        {
            GaussianProcesses.GaussianProcessEngineOps.AddToDiagonalInPlace(gram, NumOps.FromDouble(regularizationStrength));
        }

        // Solve (K + λI)a = y_centered
        BuildCancellation.ThrowIfRequested();
        _dualCoefficients = MatrixSolutionHelper.SolveLinearSystem(gram, yCentered, Options.DecompositionType);
        _gramMatrix = Matrix<T>.Empty();

        // Store X as support vectors for prediction
        SupportVectors = X;
        Alphas = _dualCoefficients;
    }

    /// <summary>
    /// KRR uses all training points — skip SVR-style sparsification.
    /// </summary>
    protected override void ExtractModelParameters() { }

    /// <summary>
    /// Predicts the target value for a single input feature vector.
    /// </summary>
    /// <param name="input">The feature vector of the sample to predict.</param>
    /// <returns>The predicted value for the input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts the target value for a single input feature vector by computing the kernel function
    /// between the input and all support vectors (training samples), weighting the results by the dual coefficients,
    /// and summing them. This is the dual form of the prediction equation for kernel-based methods.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes a prediction for a new data point.
    /// 
    /// To make a prediction:
    /// 1. The model compares the new input to every training example (support vector)
    ///    using the kernel function to measure similarity
    /// 2. It multiplies each similarity value by the corresponding dual coefficient
    ///    (which was learned during training)
    /// 3. It adds up all these weighted similarity values to get the final prediction
    /// 
    /// This approach allows the model to make predictions based on how similar the new input
    /// is to the training examples, with more influential examples (those with larger dual
    /// coefficients) having a greater impact on the prediction.
    /// </para>
    /// </remarks>
    private protected override Vector<T>? PredictBatch(Matrix<T> input)
    {
        // Preserve subclass PredictSingle overrides
        if (GetType() != typeof(KernelRidgeRegression<T>))
        {
            return null;
        }

        int supportCount = SupportVectors.Rows;
        if (supportCount == 0 || input.Rows == 0)
        {
            return Engine.Fill(input.Rows, _yMean);
        }

        var alphas = Alphas.Length == supportCount ? Alphas : Alphas.GetSubVector(0, supportCount);
        const int maxKernelEntries = 1_000_000;
        int blockRows = Math.Max(1, maxKernelEntries / supportCount);
        if (input.Rows <= blockRows)
        {
            var kernel = KernelMatrix(input, SupportVectors);
            return RegressionEngineOps2.AddScalar(Engine.MatrixVectorMultiply(kernel, alphas), _yMean);
        }

        var result = new Vector<T>(input.Rows);
        int cols = input.Columns;
        var inputSpan = input.AsSpan();
        var resultSpan = result.AsWritableSpan();
        for (int start = 0; start < input.Rows; start += blockRows)
        {
            int count = Math.Min(blockRows, input.Rows - start);
            var subInput = new Matrix<T>(count, cols);
            inputSpan.Slice(start * cols, count * cols).CopyTo(subInput.AsWritableSpan());
            var subKernel = KernelMatrix(subInput, SupportVectors);
            var subPred = RegressionEngineOps2.AddScalar(Engine.MatrixVectorMultiply(subKernel, alphas), _yMean);
            subPred.AsSpan().CopyTo(resultSpan.Slice(start, count));
        }

        return result;
    }

    protected override T PredictSingle(Vector<T> input)
    {
        // f(x) = mean(y) + sum_i a_i k(x, x_i), with every kernel value computed at once. (This used to blend
        // in an ordinary-least-squares line, weighted by one minus the largest kernel value, so the model was
        // kernel ridge only near the training points and a linear regression elsewhere.)
        T kernelPred = NumOps.Zero;
        if (SupportVectors.Rows > 0)
        {
            var queryRow = new Tensor<T>(new[] { 1, input.Length }, input).ToMatrix();
            var kernelValues = KernelMatrix(queryRow, SupportVectors).GetRow(0);
            var alphas = Alphas.Length == kernelValues.Length ? Alphas : Alphas.GetSubVector(0, kernelValues.Length);
            kernelPred = Engine.DotProduct(alphas, kernelValues);
        }

        return NumOps.Add(_yMean, kernelPred);
    }

    /// <summary>
    /// Gets metadata about the Kernel Ridge Regression model and its configuration.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, the regularization parameter (lambda),
    /// and the regularization type. This information can be useful for model management, comparison, and documentation
    /// purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about your model configuration.
    /// 
    /// The metadata includes:
    /// - The type of model (Kernel Ridge Regression)
    /// - The lambda value (regularization strength)
    /// - The type of regularization applied
    /// 
    /// This information is helpful when:
    /// - Comparing different models
    /// - Documenting your model's configuration
    /// - Troubleshooting model performance
    /// 
    /// Example:
    /// ```csharp
    /// var metadata = krr.GetModelMetadata();
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// ```
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["LambdaKRR"] = Options.LambdaKRR;
        metadata.AdditionalInfo["RegularizationType"] = Regularization.GetType().Name;

        return metadata;
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new KernelRidgeRegression<T>((KernelRidgeRegressionOptions)Options, Regularization) { _scaledGamma = _scaledGamma };
    }
}
