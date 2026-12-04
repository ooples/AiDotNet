using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Ridge Classifier - converts regression to classification using regularized least squares.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Ridge Classifier uses ridge regression (L2 regularized least squares) and then
/// converts the continuous predictions to class labels.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Ridge Classifier treats classification as a regression problem:
///
/// How it works:
/// 1. Convert class labels to numbers (-1 and +1 for two classes; with more, one -1/+1 column per class)
/// 2. Fit a ridge regression to these numbers
/// 3. For prediction, output whichever class the regression scores highest
///
/// Any number of classes works: with more than two, each class gets its own set of weights ("one versus
/// all"), all solved together, which is what scikit-learn's RidgeClassifier does.
///
/// Why use Ridge Classifier:
/// - Very fast training (closed-form solution)
/// - Works well when number of features is large
/// - Stable due to regularization
/// - Good baseline classifier
///
/// Trade-offs:
/// - Doesn't optimize classification accuracy directly
/// - May not work as well as logistic regression for probability estimates
/// - Assumes linear relationship between features and class labels
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create ridge classifier with L2 regularized least squares
/// var options = new LinearClassifierOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train using closed-form ridge regression solution
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RidgeClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class based on closest regression target
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Ridge Regression: Biased Estimation for Nonorthogonal Problems", "https://doi.org/10.1080/00401706.1970.10488634")]
public partial class RidgeClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Initializes a new instance of the RidgeClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public RidgeClassifier(LinearClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
    }

    /// <summary>
    /// Trains the Ridge Classifier using closed-form solution.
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

        if (NumClasses < 2)
        {
            throw new ArgumentException(
                $"RidgeClassifier needs at least two classes to separate; the labels hold {NumClasses}.", nameof(y));
        }

        _classWeights = null;
        _classIntercepts = null;
        if (NumClasses > 2)
        {
            TrainOneVsAll(x, y);
            return;
        }

        // Convert labels to +1/-1 for binary classification
        var yRegression = SignedBinaryTargets(y);

        // Center the data if fitting intercept
        var xCentered = x;
        T yMean = NumOps.Zero;
        Vector<T>? xMean = null;

        if (Options.FitIntercept)
        {
            xMean = ComputeMean(x);
            yMean = ComputeMean(yRegression);

            // Center X and y
            xCentered = CenterMatrix(x, xMean);
            yRegression = CenterVector(yRegression, yMean);
        }

        // Compute ridge regression solution: w = (X'X + alpha*I)^(-1) X'y
        T alpha = NumOps.FromDouble(Options.Alpha);

        // Vectorized: X'X = X^T @ X using Engine.TensorMatMul
        var xTensor = Tensor<T>.FromMatrix(xCentered);
        var xTranspose = xTensor.Transpose([1, 0]);
        var xtxTensor = Engine.TensorMatMul(xTranspose, xTensor);

        // Convert to Matrix and add regularization to diagonal
        var xtx = Engine.TensorAdd(xtxTensor,
            Engine.TensorMultiplyScalar(Engine.TensorEye<T>(NumFeatures), alpha)).ToMatrix();

        // Vectorized: X'y = X^T @ y
        var yTensor = Tensor<T>.FromVector(yRegression).Reshape(x.Rows, 1);
        var xtyTensor = Engine.TensorMatMul(xTranspose, yTensor);
        var xty = xtyTensor.Reshape(NumFeatures).ToVector();

        // Solve the linear system using Cholesky or simple Gaussian elimination
        Weights = SolveLinearSystem(xtx, xty);

        // Compute intercept
        if (Options.FitIntercept && xMean is not null)
        {
            // intercept = y_mean - w'x_mean
            Intercept = NumOps.Subtract(yMean, Engine.DotProduct(Weights, xMean));
        }
        else
        {
            Intercept = NumOps.Zero;
        }
    }

    /// <summary>
    /// Computes the mean of each column in a matrix.
    /// </summary>
    // One row of weights and one intercept per class, for more than two classes. Null for a binary fit, which
    // keeps the single weight vector of the base class.
    private Matrix<T>? _classWeights;
    private Vector<T>? _classIntercepts;

    /// <inheritdoc />
    /// <remarks>The binary weights and intercept as before, followed, for a multi-class fit, by the per-class weight
    /// rows and the per-class intercepts.</remarks>
    protected override void RegisterComponents()
    {
        // One component, not a second one beside the base's: a manifest holds at most one resizable
        // variable-length component, and with two every SetParameters call was refused.
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            // Through the methods, not the fields: a field named in this registration is taken to be persisted by the
            // parameter registry and is left out of the model's saved state, and a copy then loses the class weights.
            () => PackAllParameters().Length,
            PackAllParameters,
            UnpackAllParameters));
    }

    // A binary fit is the base's weight vector and intercept; a fit on more than two classes is the per-class
    // weight rows followed by the per-class intercepts. Never both.
    private Vector<T> PackAllParameters() =>
        _classWeights is null || _classIntercepts is null ? PackParameters() : PackClassParameters();

    private void UnpackAllParameters(Vector<T> parameters)
    {
        if (NumClasses > 2)
        {
            int expected = NumClasses * (NumFeatures + 1);
            if (parameters.Length != expected)
            {
                throw new ArgumentException(
                    $"Expected {expected} parameters for {NumClasses} classes and {NumFeatures} features " +
                    $"(a weight row and an intercept per class), got {parameters.Length}.");
            }

            UnpackClassParameters(parameters);
            Weights = null;
            Intercept = NumOps.Zero;
            return;
        }

        _classWeights = null;
        _classIntercepts = null;
        UnpackParameters(parameters);
    }

    // For a fit on more than two classes the gradient is that of the mean squared error against the +1/-1 class
    // targets, laid out as the per-class parameters are: the weight rows, then the intercepts.
    private protected override Vector<T> ComputeGradientsCore(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction)
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            return base.ComputeGradientsCore(input, target, lossFunction);
        }

        int classes = _classWeights.Rows;
        int features = _classWeights.Columns;
        if (input.Rows == 0)
        {
            return new Vector<T>(classes * (features + 1));
        }

        var engine = Engine;
        var targets = engine.TensorSubtractScalar(engine.TensorMultiplyScalar(ClassMembership(target), NumOps.FromDouble(2)), NumOps.One);
        var errors = engine.TensorSubtract(Tensor<T>.FromMatrix(ClassDecisionFunction(input)), targets);
        T scale = NumOps.FromDouble(1.0 / input.Rows);

        // [classes, features] = errors' X / n, and the mean error per class for the intercepts.
        var weightGradient = engine.TensorMultiplyScalar(
            engine.TensorMatMul(errors.Transpose([1, 0]), Tensor<T>.FromMatrix(input)), scale);
        var interceptGradient = engine.ReduceMean(errors, new[] { 0 }, false);
        return Vector<T>.Concatenate(weightGradient.Reshape(classes * features).ToVector(), interceptGradient.Reshape(classes).ToVector());
    }

    // For a fit on more than two classes the step is applied to the per-class weights and intercepts.
    private protected override void ApplyGradientsCore(Vector<T> gradients, T learningRate)
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            base.ApplyGradientsCore(gradients, learningRate);
            return;
        }

        var current = PackClassParameters();
        if (gradients is null || gradients.Length != current.Length)
        {
            throw new ArgumentException(
                $"Expected {current.Length} gradients (a weight row and an intercept per class), got {gradients?.Length ?? 0}.",
                nameof(gradients));
        }

        UnpackClassParameters(Engine.Subtract(current, Engine.Multiply(gradients, learningRate)));
    }

    private Vector<T> PackClassParameters()
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            return new Vector<T>(0);
        }

        var weights = Tensor<T>.FromMatrix(_classWeights).Reshape(_classWeights.Rows * _classWeights.Columns).ToVector();
        return Vector<T>.Concatenate(weights, _classIntercepts);
    }

    private void UnpackClassParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            _classWeights = null;
            _classIntercepts = null;
            return;
        }

        int classes = NumClasses;
        if (classes < 1 || parameters.Length % classes != 0)
        {
            throw new ArgumentException(
                $"Expected a multiple of {classes} class parameters (weights and an intercept per class), got {parameters.Length}.");
        }

        int features = parameters.Length / classes - 1;
        _classWeights = new Tensor<T>(new[] { classes, features }, parameters.GetSubVector(0, classes * features)).ToMatrix();
        _classIntercepts = parameters.GetSubVector(classes * features, classes).Clone();
    }

    /// <summary>
    /// Fits more than two classes as scikit-learn's RidgeClassifier does: each class becomes a +1/-1 target and all
    /// of them are solved against the same regularized system, W = (X'X + alpha I)^-1 X'Y, factored once.
    /// </summary>
    private void TrainOneVsAll(Matrix<T> x, Vector<T> y)
    {
        var engine = Engine;
        int classes = NumClasses;

        // +1 where a row belongs to the class, -1 elsewhere: [rows, classes].
        var targets = engine.TensorSubtractScalar(engine.TensorMultiplyScalar(ClassMembership(y), NumOps.FromDouble(2)), NumOps.One);

        var xTensor = Tensor<T>.FromMatrix(x);
        Tensor<T>? xMean = null;
        Tensor<T>? yMean = null;
        if (Options.FitIntercept)
        {
            xMean = engine.ReduceMean(xTensor, new[] { 0 }, true);
            yMean = engine.ReduceMean(targets, new[] { 0 }, true);
            xTensor = engine.TensorSubtract(xTensor, xMean);
            targets = engine.TensorSubtract(targets, yMean);
        }

        var xTranspose = xTensor.Transpose([1, 0]);
        var gram = engine.TensorAdd(engine.TensorMatMul(xTranspose, xTensor),
            engine.TensorMultiplyScalar(engine.TensorEye<T>(NumFeatures), NumOps.FromDouble(Options.Alpha))).ToMatrix();

        // [features, classes] = (X'X + alpha I)^-1 X'Y
        var solution = engine.TensorMatMul(Tensor<T>.FromMatrix(InvertMatrix(gram)), engine.TensorMatMul(xTranspose, targets));
        var weights = solution.Transpose([1, 0]);
        _classWeights = weights.ToMatrix();

        // intercept_c = mean(y_c) - w_c . mean(x)
        _classIntercepts = xMean is not null && yMean is not null
            ? engine.TensorSubtract(yMean.Reshape(classes), engine.TensorMatMul(weights, xMean.Reshape(NumFeatures, 1)).Reshape(classes)).ToVector()
            : new Vector<T>(classes);

        // The single weight vector belongs to the binary fit.
        Weights = null;
        Intercept = NumOps.Zero;
    }

    /// <summary>
    /// The decision value of every class for every row: <c>X · W' + b</c>, shaped <c>[rows, classes]</c>. For a
    /// binary fit there is one decision value per row; use <see cref="LinearClassifierBase{T}.DecisionFunctionBatch"/>.
    /// </summary>
    /// <param name="input">The feature matrix.</param>
    /// <exception cref="InvalidOperationException">The model was not fitted on more than two classes.</exception>
    public Matrix<T> ClassDecisionFunction(Matrix<T> input)
    {
        if (_classWeights is null || _classIntercepts is null)
        {
            throw new InvalidOperationException(
                "Per-class decision values exist for a model fitted on more than two classes. A binary fit has one decision value per row (DecisionFunctionBatch).");
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, _classWeights.Rows);
        }

        var engine = Engine;
        var scores = engine.TensorMatMul(Tensor<T>.FromMatrix(input), Tensor<T>.FromMatrix(_classWeights).Transpose([1, 0]));
        return engine.TensorAdd(scores, _classIntercepts.AsTensor().Reshape(1, _classIntercepts.Length)).ToMatrix();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_classWeights is null || ClassLabels is null)
        {
            return base.Predict(input);
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // The class with the largest decision value; the first one on a tie.
        var winners = ArgMaxRows(ClassDecisionFunction(input));
        return Engine.TensorGather(ClassLabels.AsTensor(), winners.Reshape(winners.Length), 0).AsVector();
    }

    /// <inheritdoc />
    /// <remarks>
    /// Ridge classification fits decision values, not probabilities. For two classes these are the sigmoid of the
    /// decision value, as before; for more, the softmax of the per-class decision values. Both order the classes as
    /// <see cref="Predict"/> does, and neither is calibrated.
    /// </remarks>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_classWeights is null)
        {
            return base.PredictProbabilities(input);
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        return Engine.Softmax(Tensor<T>.FromMatrix(ClassDecisionFunction(input)), 1).ToMatrix();
    }

    private Vector<T> ComputeMean(Matrix<T> x)
    {
        if (x.Rows == 0)
        {
            return new Vector<T>(x.Columns);
        }

        return Engine.ReduceMean(Tensor<T>.FromMatrix(x), new[] { 0 }, false).ToVector();
    }

    /// <summary>
    /// Computes the mean of a vector.
    /// </summary>
    private T ComputeMean(Vector<T> v)
    {
        return v.Length == 0 ? NumOps.Divide(NumOps.Zero, NumOps.Zero) : Engine.Mean(v);
    }

    /// <summary>
    /// Centers a matrix by subtracting column means.
    /// </summary>
    private Matrix<T> CenterMatrix(Matrix<T> x, Vector<T> mean)
    {
        if (x.Rows == 0)
        {
            return new Matrix<T>(0, x.Columns);
        }

        return Engine.TensorSubtract(Tensor<T>.FromMatrix(x), mean.AsTensor().Reshape(1, mean.Length)).ToMatrix();
    }

    /// <summary>
    /// Centers a vector by subtracting the mean.
    /// </summary>
    private Vector<T> CenterVector(Vector<T> v, T mean)
    {
        return v.Length == 0 ? new Vector<T>(0) : Engine.TensorSubtractScalar(v.AsTensor(), mean).ToVector();
    }

    /// <summary>
    /// Solves Ax = b using Gaussian elimination with partial pivoting.
    /// </summary>
    private Vector<T> SolveLinearSystem(Matrix<T> a, Vector<T> b)
    {
        int n = a.Rows;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Tiny pivots are clamped to +/-1e-12 so a singular system still returns a finite solution
        return SolveByElimination(Tensor<T>.FromMatrix(a), b, SmallPivotHandling.ClampToMinimum);
    }
}
