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
/// var options = new RidgeClassifierOptions&lt;double&gt;(); // Alpha = 1.0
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
    /// <param name="options">
    /// Configuration options for the classifier. Defaults to <see cref="RidgeClassifierOptions{T}"/>, whose Alpha is
    /// 1.0 as in RidgeRegression and scikit-learn's RidgeClassifier; a plain <see cref="LinearClassifierOptions{T}"/>
    /// carries the SGD classifiers' Alpha of 0.0001, which leaves the ridge solve almost unregularized.
    /// </param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public RidgeClassifier(LinearClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new RidgeClassifierOptions<T>(), regularization)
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
    /// Computes the mean of each column in a matrix.
    /// </summary>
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

/// <summary>
/// Configuration options for <see cref="RidgeClassifier{T}"/>.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// The same options as every linear classifier, with the ridge default regularization strength: Alpha = 1.0, as in
/// <c>RidgeRegressionOptions</c> and scikit-learn's <c>RidgeClassifier</c> (issue #2821). The shared
/// <see cref="LinearClassifierOptions{T}"/> default of 0.0001 suits the SGD-trained classifiers.
/// </remarks>
public class RidgeClassifierOptions<T> : LinearClassifierOptions<T>
{
    /// <summary>
    /// Initializes the options with Alpha = 1.0.
    /// </summary>
    public RidgeClassifierOptions()
    {
        Alpha = 1.0;
        UseDefaults(0.01, LinearPenalty.L2, 1e-4);
    }
}
