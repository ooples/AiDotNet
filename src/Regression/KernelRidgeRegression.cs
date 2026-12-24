using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Exceptions;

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
public partial class KernelRidgeRegression<T> : NonLinearRegressionBase<T>, ITrainingNoticeSource
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public KernelRidgeRegression()
        : this(new KernelRidgeRegressionOptions())
    {
    }

    /// <summary>
    /// The Gram matrix (kernel matrix) that represents pairwise similarities between all training points.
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
    /// <summary>
    /// Gets the kernel coefficient of the last fit: the gamma of the options, or the one chosen from the training data when that is null.
    /// </summary>
    /// <exception cref="InvalidOperationException">The model has not been trained.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> When you leave gamma to the model, this tells you which value it chose.</para>
    /// </remarks>
    public double Gamma => Alphas.Length > 0
        ? FittedGamma
        : throw new InvalidOperationException("The model must be trained before its gamma is known.");

    [Scratch]
    private string? _trainingNotice;

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices
        => _trainingNotice is null ? Array.Empty<string>() : new[] { _trainingNotice };

    private Vector<T> Solve(Matrix<T> system, Vector<T> target)
    {
        _trainingNotice = null;
        if (Options.ChosenDecomposition is { } chosen)
        {
            var solution = TrySolve(system, target, chosen, out string problem);
            return solution ?? throw new InvalidOperationException(
                $"DecompositionType is {chosen}, which cannot solve this kernel system: {problem} Leave DecompositionType unset to let the "
                + "model choose, set it to Lu or Svd, or raise LambdaKRR.");
        }

        // With these the matrix is positive definite for every table.
        bool definite = Options.KernelType is KernelType.Linear or KernelType.RBF or KernelType.Laplacian
            || (Options.KernelType == KernelType.Polynomial && Options.Coef0 >= 0.0);
        var failures = new List<string>();
        var choices = definite
            ? new[] { MatrixDecompositionType.Cholesky, MatrixDecompositionType.Lu, MatrixDecompositionType.Svd }
            : new[] { MatrixDecompositionType.Lu, MatrixDecompositionType.Svd };
        foreach (var choice in choices)
        {
            var solution = TrySolve(system, target, choice, out string problem);
            // LU also gives numbers for a singular matrix; they do not solve the equations then.
            if (solution is not null && choice == MatrixDecompositionType.Lu && !Solves(system, solution, target))
            {
                (solution, problem) = (null, "The matrix is singular to working precision.");
            }

            if (solution is null)
            {
                failures.Add($"{choice}: {problem}");
                continue;
            }

            if (failures.Count > 0)
            {
                _trainingNotice = $"{TrainingWeights.NameOf(this)}: the kernel system was solved with {choice}, because another "
                    + $"decomposition failed ({string.Join(" ", failures)}). A larger LambdaKRR makes it better conditioned.";
                System.Diagnostics.Trace.TraceWarning($"[AiDotNet] Warning: {_trainingNotice}");
            }

            return solution;
        }

        throw new InvalidOperationException($"The kernel system could not be solved. {string.Join(" ", failures)} Raise LambdaKRR.");
    }

    private static Vector<T>? TrySolve(Matrix<T> system, Vector<T> target, MatrixDecompositionType type, out string problem)
    {
        problem = string.Empty;
        try
        {
            var solution = MatrixSolutionHelper.SolveLinearSystem(system, target, type);
            if (Array.TrueForAll(DoubleArrays.From(solution), value => !double.IsNaN(value) && !double.IsInfinity(value))) return solution;
            problem = "The solution is not finite.";
        }
        catch (Exception error) when (error is ArgumentException or InvalidOperationException or NotSupportedException
            or ArithmeticException or MatrixFactorizationException)
        {
            problem = error.Message;
        }

        return null;
    }

    private bool Solves(Matrix<T> system, Vector<T> solution, Vector<T> target)
    {
        double[] given = DoubleArrays.From(target), reached = DoubleArrays.From(Engine.MatrixVectorMultiply(system, solution));
        double largest = 0.0, error = 0.0;
        for (int i = 0; i < given.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(given[i]));
            error = Math.Max(error, Math.Abs(given[i] - reached[i]));
        }

        return error <= (typeof(T) == typeof(double) ? 1e-7 : 1e-2) * largest;
    }

    // Older files always held a decomposition, Cholesky by default.
    private protected override void AdaptOlderOptions()
    {
        if (Options.ChosenDecomposition == MatrixDecompositionType.Cholesky) Options.ChosenDecomposition = null;
    }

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

        // Compute the Gram matrix
        _gramMatrix = KernelMatrix(X, X);

        // Add ridge penalty to the diagonal (LambdaKRR is the primary regularization for KRR)
        _gramMatrix = engine.MatrixAdd(_gramMatrix, Matrix<T>.CreateDiagonal(engine.Fill(n, NumOps.FromDouble(Options.LambdaKRR))));

        // Add additional regularization strength if specified
        var regularizationStrength = Regularization?.GetOptions().Strength ?? 0.0;
        if (regularizationStrength > 0)
        {
            T regTerm = NumOps.FromDouble(regularizationStrength);
            _gramMatrix = engine.MatrixAdd(_gramMatrix, Matrix<T>.CreateDiagonal(engine.Fill(n, regTerm)));
        }

        // Solve (K + λI)a = y_centered
        _dualCoefficients = Solve(_gramMatrix, yCentered);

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
        return new KernelRidgeRegression<T>((KernelRidgeRegressionOptions)Options, Regularization);
    }
}
