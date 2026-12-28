using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Support Vector Regression (SVR), which creates a regression model by finding
/// a hyperplane that lies within a specified margin (epsilon) of the training data.
/// This approach is effective for both linear and nonlinear regression problems.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Support Vector Regression (SVR) works by:
/// - Transforming data into a higher-dimensional space using kernel functions
/// - Finding the optimal hyperplane that fits within an epsilon-width tube around the data
/// - Using only a subset of the training examples (support vectors) to make predictions
/// - Balancing model complexity and training error through the C parameter
/// 
/// Unlike traditional regression methods that minimize squared errors, SVR aims to find
/// a function that deviates from training data by no more than epsilon while remaining as flat as possible.
/// </para>
/// <para><b>For Beginners:</b> Support Vector Regression is like creating a tunnel through your data.
/// 
/// Think of it like this:
/// - You want to draw a line (or curve) through your data points
/// - Instead of drawing the line directly through the points, you create a tunnel of a certain width
/// - You try to include as many points as possible inside this tunnel
/// - Points outside the tunnel are called "support vectors" and help define its shape
/// 
/// For example, when predicting house prices, SVR would create a tunnel through the data
/// that captures the general trend while allowing some houses to fall outside the tunnel
/// if they're unusually priced for their features.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Support Vector Regression with epsilon-tube fitting
/// var options = new SupportVectorRegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with kernel-based epsilon-insensitive loss
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SupportVectorRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Tutorial on Support Vector Regression", "https://doi.org/10.1023/B:STCO.0000035301.49549.88", Year = 2004, Authors = "Alex J. Smola, Bernhard Scholkopf")]
public partial class SupportVectorRegression<T> : NonLinearRegressionBase<T>
{
    /// <inheritdoc/>
    /// <summary>
    /// Configuration options for the Support Vector Regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control key aspects of the SVR algorithm, including:
    /// - Epsilon: The width of the tube within which no penalty is given to errors
    /// - C: The regularization parameter that balances fitting the data vs. keeping the model simple
    /// - MaxIterations: The maximum number of optimization iterations to perform
    /// - KernelType: The type of kernel function to use for transforming the data
    /// </para>
    /// <para><b>For Beginners:</b> These settings control how your model learns from data:
    /// 
    /// - Epsilon: How wide your tunnel is (wider = more tolerant of errors)
    /// - C: How strictly you want to fit your data (higher = follows data more closely)
    /// - MaxIterations: How many attempts the model makes to improve itself
    /// - KernelType: What kind of shape your tunnel can take (straight, curved, etc.)
    /// 
    /// These parameters let you balance between a model that fits your training data very closely
    /// (which might not generalize well) and one that's too simple to capture important patterns.
    /// </para>
    /// </remarks>
    private readonly SupportVectorRegressionOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Creates a new Support Vector Regression model.
    /// </summary>
    /// <param name="options">
    /// Optional configuration settings for the SVR model. These settings control aspects like:
    /// - The width of the epsilon-insensitive tube (epsilon)
    /// - The regularization parameter (C)
    /// - The type of kernel function to use
    /// If not provided, default options will be used.
    /// </param>
    /// <param name="regularization">
    /// Optional regularization method to prevent overfitting.
    /// If not provided, no additional regularization will be applied beyond the built-in regularization of SVR.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Support Vector Regression model with the specified configuration options
    /// and regularization method. If options are not provided, default values are used.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up a new SVR model before training.
    /// 
    /// Think of it like configuring a new tool:
    /// - You can use the default settings (by not specifying options)
    /// - Or you can customize how it works (by providing specific options)
    /// - The regularization parameter provides extra protection against overfitting
    /// 
    /// After setting up the model with these options, you'll need to train it on your data
    /// to find the support vectors and coefficients that best describe your data pattern.
    /// </para>
    /// </remarks>
    public SupportVectorRegression(SupportVectorRegressionOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new SupportVectorRegressionOptions(), regularization)
    {
        // One options instance for this class and the base: the kernel reads the base's, so a default-constructed
        // model must not carry a second, separate NonLinearRegressionOptions with the base class's own defaults.
        _olsIntercept = NumOps.Zero;
        _options = options;
    }

    /// <summary>
    /// SVR uses SMO algorithm — random parameter injection is not applicable.
    /// </summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Optimizes the SVR model using the provided input data and target values.
    /// </summary>
    /// <param name="x">The input feature matrix, where rows represent observations and columns represent features.</param>
    /// <param name="y">The target values vector containing the actual output values to predict.</param>
    /// <remarks>
    /// <para>
    /// This method implements the core optimization for SVR. It:
    /// 1. Applies regularization to the input matrix
    /// 2. Uses the Sequential Minimal Optimization (SMO) algorithm to find the optimal parameters
    /// 3. Applies regularization to the resulting alpha coefficients
    /// 
    /// The SMO algorithm is an efficient way to solve the quadratic programming problem
    /// that arises when training an SVR model.
    /// </para>
    /// <para><b>For Beginners:</b> This method finds the best tunnel through your data points.
    /// 
    /// The process works like this:
    /// 
    /// 1. The model prepares your data with regularization (like smoothing it out)
    /// 2. It uses a special algorithm (SMO) to find the optimal tunnel shape
    /// 3. It identifies which points (support vectors) are most important for defining this tunnel
    /// 4. It calculates how much influence each support vector should have on predictions
    /// 
    /// After optimization, the model knows exactly how to predict new values based on
    /// the patterns it found in your training data.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Returns all features since SVR uses kernel-based predictions across all features.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (_useOLS && _olsCoefficients is not null)
            return Enumerable.Range(0, _olsCoefficients.Length);
        return base.GetActiveFeatureIndices();
    }

    private bool _useOLS;

    // Whether gamma is scikit-learn's 'scale', resolved from each training set (so a retrain on other data
    // re-resolves it rather than reusing the previous data's value).
    private bool _scaleGamma;

    /// <summary>
    /// scikit-learn's gamma = 'scale': 1 / (n_features * Var(X)) with the population variance over every entry of
    /// X, or 1 when that variance is zero.
    /// </summary>
    private double ScaleGamma(Matrix<T> x)
    {
        int count = x.Rows * x.Columns;
        if (count == 0)
        {
            return 1.0;
        }

        var all = Tensor<T>.FromMatrix(x);
        T mean = NumOps.Divide(Engine.TensorSum(all), NumOps.FromDouble(count));
        T variance = NumOps.Divide(
            Engine.TensorSum(Engine.TensorSquare(Engine.TensorAddScalar(all, NumOps.Negate(mean)))),
            NumOps.FromDouble(count));
        double value = NumOps.ToDouble(variance);
        return value > 0.0 ? 1.0 / (x.Columns * value) : 1.0;
    }
    [AiDotNet.Attributes.Buffer]
    private Vector<T>? _olsCoefficients;


    private T _olsIntercept;



    /// <inheritdoc />
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        BuildCancellation.ThrowIfRequested();

        // This method previously fitted ORDINARY LEAST SQUARES and returned immediately —
        // `_useOLS = true` was set unconditionally and the guard below it made the entire
        // kernel/epsilon-tube/SMO implementation unreachable. A caller asking for support-vector
        // regression received a linear least-squares fit: no kernel, no epsilon-insensitive loss,
        // no support vectors. The real algorithm now runs.
        //
        // `_useOLS` is retained (always false for newly trained models) purely so that models
        // serialized before this fix still deserialize and predict through their stored OLS
        // coefficients rather than silently changing behaviour on load.
        _useOLS = false;

        // C, epsilon and gamma are used exactly as configured; their defaults are scikit-learn's (C = 1, epsilon = 0.1,
        // gamma = 'scale'). The defaults used to be sentinels: a C of exactly 1 was replaced by the standard deviation
        // of y, an epsilon of exactly 0.1 by 5% of y's range and a gamma of exactly 1 by 1 / sum_j Var(X_j), so those
        // values could not be asked for and the defaults were a different model from scikit-learn's (issue #2819).
        //
        // gamma <= 0 asks for scikit-learn's 'scale': 1 / (n_features * Var(X)), the variance taken over every entry
        // of X (1 when that variance is zero). The resolved value is stored in the options, which the prediction
        // kernel reads.
        // Canonicalize training row order so the SMO working-set sequence, floating-point summation,
        // and final support-vector model are strictly invariant to input row permutations.
        (x, y) = CanonicalizeRowOrder(x, y);

        if (_scaleGamma || Options.Gamma <= 0.0)
        {
            _scaleGamma = true;
            Options.Gamma = ScaleGamma(x);
        }

        SequentialMinimalOptimization(x, y);
    }

    [AiDotNet.Attributes.ScalarKernel("Lexicographic row canonicalization for SVR permutation invariance.")]
    private (Matrix<T> X, Vector<T> Y) CanonicalizeRowOrder(Matrix<T> x, Vector<T> y)
    {
        int m = x.Rows;
        if (m <= 1)
        {
            return (x, y);
        }

        int d = x.Columns;
        T[] xData = x.AsSpan().ToArray();
        T[] yData = y.AsSpan().ToArray();

        var order = new int[m];
        for (int i = 0; i < m; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (a, b) =>
        {
            int rowA = a * d;
            int rowB = b * d;
            for (int col = 0; col < d; col++)
            {
                int cmp = CompareValue(xData[rowA + col], xData[rowB + col]);
                if (cmp != 0)
                {
                    return cmp;
                }
            }

            return CompareValue(yData[a], yData[b]);
        });

        bool alreadySorted = true;
        for (int i = 0; i < m; i++)
        {
            if (order[i] != i)
            {
                alreadySorted = false;
                break;
            }
        }

        if (alreadySorted)
        {
            return (x, y);
        }

        var sortedX = new Matrix<T>(m, d);
        var sortedY = new Vector<T>(m);
        Span<T> destX = sortedX.AsWritableSpan();
        Span<T> destY = sortedY.AsWritableSpan();
        ReadOnlySpan<T> srcX = xData;
        for (int i = 0; i < m; i++)
        {
            int src = order[i];
            srcX.Slice(src * d, d).CopyTo(destX.Slice(i * d, d));
            destY[i] = yData[src];
        }

        return (sortedX, sortedY);
    }

    // Double keys can collapse neighboring decimal values, changing solver tie-breaking.
    private int CompareValue(T a, T b) =>
        typeof(T) == typeof(decimal)
            ? ((decimal)(object)a!).CompareTo((decimal)(object)b!)
            : NumOps.ToDouble(a).CompareTo(NumOps.ToDouble(b));

    /// <summary>
    /// Predicts target values for a matrix of input features.
    /// </summary>
    /// <param name="input">The input feature matrix for which to make predictions.</param>
    /// <returns>A vector of predicted values, one for each row in the input matrix.</returns>
    /// <remarks>
    /// <para>
    /// This method makes predictions for multiple input samples. It predicts each sample individually
    /// using the PredictSingle method, computing kernel similarities with support vectors. Note that
    /// SVR regularization is controlled through the C parameter during training, not through data
    /// transformation during prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to predict values for new data.
    ///
    /// The prediction process works like this:
    /// For each row of data (like each house you want to price):
    /// - It calculates how similar this house is to each support vector
    /// - It combines these similarities using the trained weights (alphas)
    /// - It adds the bias term (B) to get the final prediction
    ///
    /// This lets you predict many values at once, like estimating prices for multiple houses simultaneously.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_useOLS && _olsCoefficients is not null)
        {
            if (input is null)
            {
                throw new ArgumentNullException(nameof(input));
            }

            if (input.Columns != _olsCoefficients.Length)
            {
                throw new ArgumentException(
                    $"Input has {input.Columns} features, but model was trained with {_olsCoefficients.Length} features.",
                    nameof(input));
            }

            if (input.Rows == 0)
            {
                return new Vector<T>(0);
            }

            return RegressionEngineOps2.AddScalar(Engine.MatrixVectorMultiply(input, _olsCoefficients), _olsIntercept);
        }

        EnsureCanPredict(input);

        // Note: SVR doesn't transform input data - predictions use kernel similarity
        return KernelPredict(input);
    }

    /// <summary>
    /// Predicts a target value for a single input feature vector.
    /// </summary>
    /// <param name="input">The input feature vector for which to make a prediction.</param>
    /// <returns>The predicted value for the input vector.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the SVR prediction function for a single input sample:
    /// f(x) = b + sum(alpha_i * K(support_vector_i, x))
    /// 
    /// where:
    /// - b is the bias term (B)
    /// - alpha_i are the Lagrange multipliers (Alphas)
    /// - K is the kernel function
    /// - support_vector_i are the training examples that define the model
    /// </para>
    /// <para><b>For Beginners:</b> This method predicts a value for a single data point.
    /// 
    /// Think of it like this:
    /// 1. Start with a base value (the bias term B)
    /// 2. For each support vector (key data points from training):
    ///    - Calculate how similar your input is to this support vector using the kernel function
    ///    - Multiply this similarity by the importance (alpha) of that support vector
    ///    - Add this contribution to your prediction
    /// 3. The final sum is your predicted value
    /// 
    /// For example, predicting a house price might involve comparing the house to several key 
    /// houses (support vectors) from your training data, with each comparison weighted by how
    /// important that house is for making predictions.
    /// </para>
    /// </remarks>
    protected override T PredictSingle(Vector<T> input)
    {
        if (SupportVectors.Rows == 0)
        {
            return B;
        }

        return KernelPredict(RegressionEngineOps2.AsRowMatrix(input))[0];
    }

    /// <summary>
    /// B + Σ_i alpha_i · K(supportVector_i, row) for every input row at once.
    /// </summary>
    private Vector<T> KernelPredict(Matrix<T> input)
    {
        int supportCount = SupportVectors.Rows;
        if (supportCount == 0 || input.Rows == 0)
        {
            return Engine.Fill(input.Rows, B);
        }

        var kernel = RegressionEngineOps2.KernelMatrix(input, SupportVectors, Options);
        var alphas = Alphas.Length == supportCount ? Alphas : Alphas.GetSubVector(0, supportCount);
        return RegressionEngineOps2.AddScalar(Engine.MatrixVectorMultiply(kernel, alphas), B);
    }

    /// <summary>
    /// Implements the Sequential Minimal Optimization (SMO) algorithm for SVR.
    /// </summary>
    /// <param name="x">The input feature matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// This method implements the Sequential Minimal Optimization algorithm for training SVR models.
    /// SMO breaks down the complex quadratic programming problem into a series of smallest possible
    /// sub-problems that can be solved analytically. It:
    /// 
    /// 1. Initializes alpha coefficients to zero
    /// 2. Iteratively selects pairs of coefficients to optimize
    /// 3. Updates the bias term (B) after each optimization step
    /// 4. Continues until convergence or maximum iterations are reached
    /// 5. Extracts the support vectors (data points with non-zero alphas)
    /// </para>
    /// <para><b>For Beginners:</b> This method is like a coach training athletes one pair at a time.
    /// 
    /// The training process works like this:
    /// 
    /// 1. Start with all influence values (alphas) set to zero
    /// 2. For multiple rounds (iterations):
    ///    - Pick a data point that violates the current model's predictions
    ///    - Find another data point to pair it with
    ///    - Adjust both points' influence values to improve the model
    ///    - Update the base prediction value (bias) accordingly
    /// 3. Keep the data points that ended up with non-zero influence (support vectors)
    /// 
    /// This approach is efficient because it focuses on the most problematic data points
    /// and only keeps the ones that are truly important for defining the model.
    /// </para>
    /// </remarks>
    private void SequentialMinimalOptimization(Matrix<T> x, Vector<T> y)
    {
        int m = x.Rows;

        // The epsilon-insensitive regression dual (Smola and Scholkopf, 2004; LIBSVM's formulation)
        // uses TWO multipliers per training point, one for each side of the epsilon-tube:
        //
        //     minimize  ½·[a; a*]ᵀ[Q -Q; -Q Q][a; a*] + [eps - y; eps + y]ᵀ[a; a*]
        //     subject to  sum(a) - sum(a*) = 0,   0 <= a, a* <= C
        //
        // Written with labels +1 for the first half and -1 for the second, that is exactly the
        // shared solver's problem with Q_ij = y_i·y_j·K(point(i), point(j)).
        //
        // This replaces a hand-rolled loop that used a single signed multiplier in [-C, C] and
        // updated it from prediction errors with a heuristic pair choice. That formulation cannot
        // represent the epsilon-tube's two-sided structure exactly, and the loop shared none of its
        // machinery with the classifier's copy of the same algorithm.
        if (m > int.MaxValue / 2)
        {
            throw new ArgumentOutOfRangeException(nameof(x), "SVR requires two dual variables per row; the training set is too large to index safely.");
        }

        int total = 2 * m;
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T c = NumOps.FromDouble(_options.C);

        var epsilons = Engine.Fill(m, epsilon);
        var labels = Vector<T>.Concatenate(Engine.Fill(m, NumOps.One), Engine.Fill(m, NumOps.Negate(NumOps.One)));
        var linear = Vector<T>.Concatenate(Engine.Subtract(epsilons, y), Engine.Add(epsilons, y));
        var upperBounds = Engine.Fill(total, c);

        long requestedIterations = _options.MaxIterations > 0
            ? (long)_options.MaxIterations * total
            : 1_000_000L;
        int iterationBudget = (int)Math.Min(requestedIterations, int.MaxValue);

        var solverOptions = new SequentialMinimalOptimizationOptions
        {
            MaxIterations = iterationBudget,
            Tolerance = _options.Tolerance,
        };
        var solver = new AiDotNet.Solvers.QuadraticProgramming.SequentialMinimalOptimizationSolver<T>(solverOptions);

        // SMO reads each kernel entry many times, so the whole matrix is worked out first when it fits into the memory of
        // the solver's cache (it is symmetric: keep the lower triangle and mirror it). It has an entry per pair of rows, so
        // beyond that LIBSVM's way applies: a row is worked out when the solver asks for it, and the solver's cache keeps it.
        Func<int, int, T> kernel;
        if ((double)m * m * System.Runtime.CompilerServices.Unsafe.SizeOf<T>() <= solverOptions.KernelCacheMegabytes * 1024.0 * 1024.0)
        {
            var all = RegressionEngineOps2.SymmetricFromLower(RegressionEngineOps2.KernelMatrix(x, x, Options));
            kernel = (a, b) => all[a, b];
        }
        else
        {
            kernel = new KernelRows(x, Options).Entry;
        }

        var (dual, bias, _) = solver.Solve(
            kernel, labels, linear, upperBounds, kernelIndex: i => i % m);

        // Collapse the two-sided multipliers back into the signed form the prediction path uses:
        // f(x) = sum_i (a_i - a*_i)·K(x_i, x) + b.
        var signedAlphas = Engine.Subtract(dual.GetSubVector(0, m), dual.GetSubVector(m, m));

        B = bias;
        SetSupportVectorState(x, signedAlphas);
    }

    /// <summary>The kernel of the training rows with one row at a time in memory: the solver reads it row by row.</summary>
    private sealed class KernelRows(Matrix<T> x, NonLinearRegressionOptions options)
    {
        private int _row = -1;
        private T[] _entries = Array.Empty<T>();

        internal T Entry(int a, int b)
        {
            if (a != _row)
            {
                var row = x.GetSubMatrix(a, 0, 1, x.Columns);
                if (a == b) return RegressionEngineOps2.KernelMatrix(row, row, options)[0, 0]; // The solver's pass over the diagonal.
                _entries = RegressionEngineOps2.KernelMatrix(row, x, options).AsSpan().ToArray();
                _row = a;
            }

            return _entries[b];
        }
    }

    /// <summary>
    /// Gets metadata about the SVR model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the SVR model, including:
    /// - Base metadata from the parent class
    /// - The epsilon parameter (width of the insensitive tube)
    /// - The C parameter (regularization strength)
    /// - The type of regularization used
    /// 
    /// This metadata is useful for model inspection, logging, and debugging.
    /// </para>
    /// <para><b>For Beginners:</b> This method shares details about your model's configuration.
    /// 
    /// It's like getting a summary sheet about your model:
    /// - It includes the basic information about your model
    /// - It adds SVR-specific settings like epsilon and C
    /// - It notes what type of regularization was used
    /// 
    /// This information is helpful for comparing different models or documenting
    /// which settings worked best for your problem.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Epsilon"] = _options.Epsilon;
        metadata.AdditionalInfo["C"] = _options.C;
        metadata.AdditionalInfo["RegularizationType"] = Regularization.GetType().Name;

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the Support Vector Regression model with the same configuration.
    /// </summary>
    /// <returns>A new instance of the Support Vector Regression model.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the creation fails or required components are null.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a deep copy of the current Support Vector Regression model, including its options,
    /// support vectors, alpha coefficients, bias term, and regularization settings. The new instance is completely 
    /// independent of the original, allowing modifications without affecting the original model.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact copy of your trained model.
    /// 
    /// Think of it like making a perfect duplicate of your tunnel:
    /// - It copies all the configuration settings (like epsilon, C, and kernel type)
    /// - It preserves the support vectors (the key data points that define your tunnel)
    /// - It maintains the alpha coefficients (how important each support vector is)
    /// - It keeps the bias term (B) which affects the overall position of your tunnel
    /// 
    /// Creating a copy is useful when you want to:
    /// - Create a backup before further modifying the model
    /// - Create variations of the same model for different purposes
    /// - Share the model with others while keeping your original intact
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        var newModel = new SupportVectorRegression<T>(_options, Regularization) { _scaleGamma = _scaleGamma };

        // Copy support vectors if they exist
        if (SupportVectors != null)
        {
            newModel.SupportVectors = SupportVectors.Clone();
        }

        // Copy alpha coefficients if they exist
        if (Alphas != null)
        {
            newModel.Alphas = Alphas.Clone();
        }

        // Copy the bias term
        newModel.B = B;

        return newModel;
    }
}
