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
/// 1. Convert class labels to numbers (-1 and +1 for binary)
/// 2. Fit a ridge regression to these numbers
/// 3. For prediction, output whichever class the regression is closest to
///
/// With more than two classes it fits one ridge regression per class (that class is +1,
/// every other class is -1) and predicts the class whose regression scores highest, the
/// same one-vs-all scheme scikit-learn's RidgeClassifier uses.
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
    /// One row of weights per class when there are more than two classes; null for binary models,
    /// which keep their single weight vector in <see cref="LinearClassifierBase{T}.Weights"/>.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T>? _classWeights;

    /// <summary>
    /// One intercept per class when there are more than two classes; null for binary models.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T>? _classIntercepts;

    private bool IsMultiClass => NumClasses > 2;

    /// <inheritdoc />
    /// <remarks>Binary models pack the weight vector followed by the intercept, exactly as
    /// <see cref="LinearClassifierBase{T}"/> does. Multi-class models pack the per-class weight rows
    /// (class-major) followed by the per-class intercepts.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }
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
            throw new ArgumentException("RidgeClassifier needs at least two classes in y.", nameof(y));
        }

        if (NumClasses > 2)
        {
            TrainMultiClass(x, y);
            return;
        }

        _classWeights = null;
        _classIntercepts = null;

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
    /// Fits one ridge regression per class on +1/-1 one-vs-all targets, sharing the regularized Gram
    /// matrix across classes (scikit-learn's multi-target ridge).
    /// </summary>
    private void TrainMultiClass(Matrix<T> x, Vector<T> y)
    {
        var classLabels = ClassLabels ?? throw new InvalidOperationException("Class labels were not extracted.");
        var engine = Engine;
        int n = x.Rows, k = NumClasses;
        var shape = new[] { n, k };

        var targets = OneVsAllTargets(y, classLabels);

        var xCentered = x;
        Vector<T>? xMean = null;
        Tensor<T>? yMean = null;
        if (Options.FitIntercept)
        {
            xMean = ComputeMean(x);
            xCentered = CenterMatrix(x, xMean);
            yMean = engine.ReduceMean(targets, new[] { 0 }, true);
            targets = engine.TensorSubtract(targets, engine.TensorBroadcastTo(yMean, shape));
        }

        // W = (X'X + alpha*I)^(-1) X'Y, one column of X'Y per class.
        T alpha = NumOps.FromDouble(Options.Alpha);
        var xTensor = Tensor<T>.FromMatrix(xCentered);
        var xTranspose = xTensor.Transpose([1, 0]);
        var xtx = engine.TensorAdd(engine.TensorMatMul(xTranspose, xTensor),
            engine.TensorMultiplyScalar(engine.TensorEye<T>(NumFeatures), alpha)).ToMatrix();
        var xty = engine.TensorMatMul(xTranspose, targets).ToMatrix();

        var weights = new Matrix<T>(k, NumFeatures);
        for (int c = 0; c < k; c++)
        {
            weights.SetRow(c, SolveLinearSystem(xtx, xty.GetColumn(c)));
        }

        // intercept_c = mean(Y[:, c]) - w_c . mean(X)
        _classIntercepts = xMean is not null && yMean is not null
            ? engine.Subtract(engine.Reshape(yMean, new[] { k }).ToVector(), engine.MatrixVectorMultiply(weights, xMean))
            : new Vector<T>(k);
        _classWeights = weights;
        Weights = null;
        Intercept = NumOps.Zero;
    }

    /// <inheritdoc/>
    /// <remarks>With more than two classes, predicts the class whose one-vs-all regression scores
    /// highest; ties go to the first such class, as in scikit-learn.</remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsMultiClass)
        {
            return base.Predict(input);
        }

        if (ClassLabels is null || _classWeights is null || _classIntercepts is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        var scores = MultiClassScores(input);
        return Engine.TensorTake(ClassLabels.AsTensor(),
            AiDotNet.Classification.TimeSeries.RidgeClassifierCv<T>.FirstArgMaxPerRow(scores)).ToVector();
    }

    /// <summary>Y[i, c] = +1 when sample i belongs to class c, -1 otherwise (rows: samples, columns: classes).</summary>
    private Tensor<T> OneVsAllTargets(Vector<T> y, Vector<T> classLabels)
    {
        var engine = Engine;
        var shape = new[] { y.Length, classLabels.Length };
        var matches = engine.TensorEquals(
            engine.TensorBroadcastTo(engine.Reshape(y.AsTensor(), new[] { y.Length, 1 }), shape),
            engine.TensorBroadcastTo(engine.Reshape(classLabels.AsTensor(), new[] { 1, classLabels.Length }), shape));
        return engine.TensorSubtractScalar(engine.TensorMultiplyScalar(matches, NumOps.FromDouble(2)), NumOps.One);
    }

    /// <inheritdoc/>
    /// <remarks>With more than two classes: the gradient of the mean squared error of every class's one-vs-all
    /// score against its +1/-1 target (the binary path's loss, per class), in <see cref="GetParameters"/> order -
    /// the class weights row by row, then the intercepts when <c>FitIntercept</c> is set.</remarks>
    public override Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (!IsMultiClass)
        {
            return base.ComputeGradients(input, target, lossFunction);
        }

        int parameterCount = NumClasses * (NumFeatures + (Options.FitIntercept ? 1 : 0));
        if (ClassLabels is null || _classWeights is null || _classIntercepts is null || input.Rows == 0)
        {
            return new Vector<T>(parameterCount);
        }

        if (target.Length != input.Rows)
        {
            throw new ArgumentException($"Expected {input.Rows} targets, got {target.Length}.", nameof(target));
        }

        var engine = Engine;
        // errors[i, c] = score(i, c) - target(i, c); gradient = errors' X / n per class, mean(errors) per intercept.
        var errors = engine.TensorSubtract(MultiClassScores(input), OneVsAllTargets(target, ClassLabels));
        T invN = NumOps.FromDouble(1.0 / input.Rows);
        var weightGradients = engine.TensorMultiplyScalar(
            engine.TensorMatMul(engine.TensorTranspose(errors), Tensor<T>.FromMatrix(input)), invN);
        var flat = engine.Reshape(weightGradients, new[] { NumClasses * NumFeatures }).ToVector();
        return Options.FitIntercept
            ? Vector<T>.Concatenate(flat, engine.ReduceMean(errors, new[] { 0 }, false).ToVector())
            : flat;
    }

    /// <inheritdoc/>
    /// <remarks>With more than two classes, <paramref name="gradients"/> is in <see cref="GetParameters"/> order (as
    /// <see cref="ComputeGradients"/> returns it) and updates every class's weights and intercept.</remarks>
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (!IsMultiClass)
        {
            base.ApplyGradients(gradients, learningRate);
            return;
        }

        if (_classWeights is null || _classIntercepts is null)
        {
            return;
        }

        var parameters = PackParameters();
        if (gradients.Length != parameters.Length)
        {
            throw new ArgumentException($"Expected {parameters.Length} gradients, got {gradients.Length}.", nameof(gradients));
        }

        UnpackParameters(Engine.Subtract(parameters, Engine.Multiply(gradients, learningRate)));
    }

    /// <summary>
    /// The decision score of every class for every sample (rows: samples, columns: classes).
    /// </summary>
    private Tensor<T> MultiClassScores(Matrix<T> input)
    {
        var weights = _classWeights ?? throw new InvalidOperationException("Model has not been trained.");
        var intercepts = _classIntercepts ?? throw new InvalidOperationException("Model has not been trained.");
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException($"Expected {NumFeatures} features per row, got {input.Columns}.", nameof(input));
        }

        var engine = Engine;
        int n = input.Rows, k = weights.Rows;
        var products = engine.TensorMatMul(Tensor<T>.FromMatrix(input), engine.TensorTranspose(Tensor<T>.FromMatrix(weights)));
        return engine.TensorAdd(products,
            engine.TensorBroadcastTo(engine.Reshape(intercepts.AsTensor(), new[] { 1, k }), new[] { n, k }));
    }

    private Vector<T> PackParameters()
    {
        if (IsMultiClass)
        {
            if (_classWeights is null || _classIntercepts is null)
            {
                return new Vector<T>(0);
            }

            var flat = Tensor<T>.FromMatrix(_classWeights).Reshape(_classWeights.Rows * _classWeights.Columns).ToVector();
            return Options.FitIntercept ? Vector<T>.Concatenate(flat, _classIntercepts.Clone()) : flat;
        }

        if (Weights is null)
        {
            return new Vector<T>(0);
        }

        var weights = FitToLength(Weights, NumFeatures);
        return Options.FitIntercept
            ? Vector<T>.Concatenate(weights, Vector<T>.FromArray(new[] { Intercept }))
            : weights.Clone();
    }

    private void UnpackParameters(Vector<T> parameters)
    {
        int extra = Options.FitIntercept ? 1 : 0;
        if (IsMultiClass)
        {
            int k = NumClasses;
            if (NumFeatures == 0 && parameters.Length > 0 && parameters.Length % k == 0)
            {
                NumFeatures = parameters.Length / k - extra;
            }

            int expected = k * (NumFeatures + extra);
            if (parameters.Length != expected)
            {
                throw new ArgumentException($"Expected {expected} parameters, got {parameters.Length}");
            }

            int weightCount = k * NumFeatures;
            _classWeights = weightCount == 0
                ? new Matrix<T>(k, NumFeatures)
                : parameters.GetSubVector(0, weightCount).AsTensor().Reshape(k, NumFeatures).ToMatrix();
            _classIntercepts = Options.FitIntercept ? parameters.GetSubVector(weightCount, k).Clone() : new Vector<T>(k);
            Weights = null;
            Intercept = NumOps.Zero;
            return;
        }

        // Binary: the same layout and checks as LinearClassifierBase.
        if (NumFeatures == 0 && parameters.Length > 0)
        {
            NumFeatures = parameters.Length - extra;
        }

        int expectedLength = NumFeatures + extra;
        if (parameters.Length != expectedLength)
        {
            throw new ArgumentException($"Expected {expectedLength} parameters, got {parameters.Length}");
        }

        Weights = NumFeatures == 0 ? new Vector<T>(0) : parameters.GetSubVector(0, NumFeatures).Clone();
        if (Options.FitIntercept)
        {
            Intercept = parameters[NumFeatures];
        }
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
