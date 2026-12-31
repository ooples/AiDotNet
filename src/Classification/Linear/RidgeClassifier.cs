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
            if (x is Matrix<double> xdMulti && y is Vector<double> ydMulti)
            {
                TrainOneVsAllDouble(xdMulti, ydMulti);
                return;
            }

            TrainOneVsAll(x, y);
            return;
        }

        if (x is Matrix<double> xdBin && y is Vector<double> ydBin)
        {
            TrainBinaryDouble(xdBin, ydBin);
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

    private void TrainBinaryDouble(Matrix<double> x, Vector<double> y)
    {
        int n = x.Rows;
        int p = NumFeatures;
        int xCols = x.Columns;
        double posLabel = ClassLabels is not null ? NumOps.ToDouble(ClassLabels[ClassLabels.Length - 1]) : 1.0;
        ReadOnlySpan<double> xSpan = x.AsSpan();
        ReadOnlySpan<double> ySpan = y.AsSpan();

        double[]? xMean = null;
        double yMean = 0.0;
        bool fitIntercept = Options.FitIntercept;

        if (fitIntercept && n > 0)
        {
            xMean = new double[p];
            for (int i = 0; i < n; i++)
            {
                int rowOffset = i * xCols;
                for (int j = 0; j < p; j++) xMean[j] += xSpan[rowOffset + j];
                yMean += ySpan[i] == posLabel ? 1.0 : -1.0;
            }

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++) xMean[j] *= invN;
            yMean *= invN;
        }

        var gram = new double[p * p];
        var xty = new double[p];
        var rowBuf = fitIntercept ? new double[p] : null;

        for (int i = 0; i < n; i++)
        {
            int rowOffset = i * xCols;
            double yi = (ySpan[i] == posLabel ? 1.0 : -1.0) - yMean;
            if (rowBuf is not null && xMean is not null)
            {
                for (int j = 0; j < p; j++) rowBuf[j] = xSpan[rowOffset + j] - xMean[j];
                for (int j = 0; j < p; j++)
                {
                    double xij = rowBuf[j];
                    xty[j] += xij * yi;
                    int gramRow = j * p;
                    for (int k = j; k < p; k++) gram[gramRow + k] += xij * rowBuf[k];
                }
            }
            else
            {
                for (int j = 0; j < p; j++)
                {
                    double xij = xSpan[rowOffset + j];
                    xty[j] += xij * yi;
                    int gramRow = j * p;
                    for (int k = j; k < p; k++) gram[gramRow + k] += xij * xSpan[rowOffset + k];
                }
            }
        }

        double alpha = Options.Alpha;
        for (int j = 0; j < p; j++)
        {
            gram[j * p + j] += alpha;
            for (int k = j + 1; k < p; k++) gram[k * p + j] = gram[j * p + k];
        }

        double[] w = SolveGaussianFlat(gram, xty, p);
        Weights = (Vector<T>)(object)new Vector<double>(w);

        if (fitIntercept && xMean is not null)
        {
            double dot = DotDouble(w, xMean);
            Intercept = NumOps.FromDouble(yMean - dot);
        }
        else
        {
            Intercept = NumOps.Zero;
        }
    }

    private void TrainOneVsAllDouble(Matrix<double> x, Vector<double> y)
    {
        int n = x.Rows;
        int p = NumFeatures;
        int xCols = x.Columns;
        int classes = NumClasses;
        ReadOnlySpan<double> xSpan = x.AsSpan();
        ReadOnlySpan<double> ySpan = y.AsSpan();

        var classLabelDoubles = new double[classes];
        if (ClassLabels is Vector<double> cld)
        {
            cld.AsSpan().Slice(0, classes).CopyTo(classLabelDoubles);
        }

        // Map each row to its class index (-1 if none)
        var rowClass = new int[n];
        var yMean = new double[classes];
        for (int i = 0; i < n; i++)
        {
            double yi = ySpan[i];
            int matched = -1;
            for (int c = 0; c < classes; c++)
            {
                if (yi == classLabelDoubles[c])
                {
                    matched = c;
                    break;
                }
            }
            rowClass[i] = matched;
            if (matched >= 0) yMean[matched] += 2.0;
        }

        bool fitIntercept = Options.FitIntercept;
        double[]? xMean = null;
        if (fitIntercept && n > 0)
        {
            double invN = 1.0 / n;
            for (int c = 0; c < classes; c++) yMean[c] = yMean[c] * invN - 1.0;

            xMean = new double[p];
            for (int i = 0; i < n; i++)
            {
                int rowOffset = i * xCols;
                for (int j = 0; j < p; j++) xMean[j] += xSpan[rowOffset + j];
            }
            for (int j = 0; j < p; j++) xMean[j] *= invN;
        }
        else
        {
            Array.Clear(yMean, 0, classes);
        }

        var gram = new double[p * p];
        // rhs is [p, classes] row-major
        var rhs = new double[p * classes];
        var rowBuf = fitIntercept ? new double[p] : null;

        for (int i = 0; i < n; i++)
        {
            int rowOffset = i * xCols;
            int rc = rowClass[i];
            if (rowBuf is not null && xMean is not null)
            {
                for (int j = 0; j < p; j++) rowBuf[j] = xSpan[rowOffset + j] - xMean[j];
                for (int j = 0; j < p; j++)
                {
                    double xij = rowBuf[j];
                    int gramRow = j * p;
                    for (int k = j; k < p; k++) gram[gramRow + k] += xij * rowBuf[k];

                    int rhsRow = j * classes;
                    for (int c = 0; c < classes; c++)
                    {
                        double yic = (c == rc ? 1.0 : -1.0) - yMean[c];
                        rhs[rhsRow + c] += xij * yic;
                    }
                }
            }
            else
            {
                for (int j = 0; j < p; j++)
                {
                    double xij = xSpan[rowOffset + j];
                    int gramRow = j * p;
                    for (int k = j; k < p; k++) gram[gramRow + k] += xij * xSpan[rowOffset + k];

                    int rhsRow = j * classes;
                    for (int c = 0; c < classes; c++)
                    {
                        double yic = c == rc ? 1.0 : -1.0;
                        rhs[rhsRow + c] += xij * yic;
                    }
                }
            }
        }

        double alpha = Options.Alpha;
        for (int j = 0; j < p; j++)
        {
            gram[j * p + j] += alpha;
            for (int k = j + 1; k < p; k++) gram[k * p + j] = gram[j * p + k];
        }

        // Solve gram * W = rhs for all classes simultaneously (W is [p, classes])
        SolveGaussianMultiRhs(gram, rhs, p, classes);

        // Transpose W [p, classes] -> _classWeights [classes, p]
        var classWeights = new Matrix<double>(classes, p);
        Span<double> cwSpan = classWeights.AsWritableSpan();
        for (int c = 0; c < classes; c++)
        {
            int dstRow = c * p;
            for (int j = 0; j < p; j++) cwSpan[dstRow + j] = rhs[j * classes + c];
        }
        _classWeights = (Matrix<T>)(object)classWeights;

        var intercepts = new double[classes];
        if (fitIntercept && xMean is not null)
        {
            for (int c = 0; c < classes; c++)
            {
                double dot = DotDouble(cwSpan.Slice(c * p, p), xMean);
                intercepts[c] = yMean[c] - dot;
            }
        }
        _classIntercepts = (Vector<T>)(object)new Vector<double>(intercepts);

        Weights = null;
        Intercept = NumOps.Zero;
    }

    private static double[] SolveGaussianFlat(double[] a, double[] b, int n)
    {
        if (n == 0) return Array.Empty<double>();
        var x = new double[n];
        Array.Copy(b, x, n);

        for (int k = 0; k < n; k++)
        {
            int pivotRow = k;
            double maxVal = Math.Abs(a[k * n + k]);
            for (int i = k + 1; i < n; i++)
            {
                double v = Math.Abs(a[i * n + k]);
                if (v > maxVal) { maxVal = v; pivotRow = i; }
            }

            if (pivotRow != k)
            {
                int rowK = k * n;
                int rowP = pivotRow * n;
                for (int j = k; j < n; j++)
                {
                    (a[rowK + j], a[rowP + j]) = (a[rowP + j], a[rowK + j]);
                }
                (x[k], x[pivotRow]) = (x[pivotRow], x[k]);
            }

            double pivot = a[k * n + k];
            if (Math.Abs(pivot) < 1e-12) pivot = pivot < 0.0 ? -1e-12 : 1e-12;
            double invPivot = 1.0 / pivot;

            int rowK2 = k * n;
            for (int i = k + 1; i < n; i++)
            {
                int rowI = i * n;
                double factor = a[rowI + k] * invPivot;
                if (factor == 0.0) continue;
                for (int j = k + 1; j < n; j++) a[rowI + j] -= factor * a[rowK2 + j];
                x[i] -= factor * x[k];
            }
        }

        for (int i = n - 1; i >= 0; i--)
        {
            int rowI = i * n;
            double sum = x[i];
            for (int j = i + 1; j < n; j++) sum -= a[rowI + j] * x[j];
            double diag = a[rowI + i];
            if (Math.Abs(diag) < 1e-12) diag = diag < 0.0 ? -1e-12 : 1e-12;
            x[i] = sum / diag;
        }

        return x;
    }

    private static void SolveGaussianMultiRhs(double[] a, double[] b, int n, int rhsCols)
    {
        if (n == 0) return;

        for (int k = 0; k < n; k++)
        {
            int pivotRow = k;
            double maxVal = Math.Abs(a[k * n + k]);
            for (int i = k + 1; i < n; i++)
            {
                double v = Math.Abs(a[i * n + k]);
                if (v > maxVal) { maxVal = v; pivotRow = i; }
            }

            if (pivotRow != k)
            {
                int rowK = k * n;
                int rowP = pivotRow * n;
                for (int j = k; j < n; j++)
                {
                    (a[rowK + j], a[rowP + j]) = (a[rowP + j], a[rowK + j]);
                }
                int bRowK = k * rhsCols;
                int bRowP = pivotRow * rhsCols;
                for (int c = 0; c < rhsCols; c++)
                {
                    (b[bRowK + c], b[bRowP + c]) = (b[bRowP + c], b[bRowK + c]);
                }
            }

            double pivot = a[k * n + k];
            if (Math.Abs(pivot) < 1e-12) pivot = pivot < 0.0 ? -1e-12 : 1e-12;
            double invPivot = 1.0 / pivot;

            int rowK2 = k * n;
            int bRowK2 = k * rhsCols;
            for (int i = k + 1; i < n; i++)
            {
                int rowI = i * n;
                double factor = a[rowI + k] * invPivot;
                if (factor == 0.0) continue;
                for (int j = k + 1; j < n; j++) a[rowI + j] -= factor * a[rowK2 + j];
                int bRowI = i * rhsCols;
                for (int c = 0; c < rhsCols; c++) b[bRowI + c] -= factor * b[bRowK2 + c];
            }
        }

        for (int i = n - 1; i >= 0; i--)
        {
            int rowI = i * n;
            int bRowI = i * rhsCols;
            double diag = a[rowI + i];
            if (Math.Abs(diag) < 1e-12) diag = diag < 0.0 ? -1e-12 : 1e-12;
            double invDiag = 1.0 / diag;
            for (int c = 0; c < rhsCols; c++)
            {
                double sum = b[bRowI + c];
                for (int j = i + 1; j < n; j++) sum -= a[rowI + j] * b[j * rhsCols + c];
                b[bRowI + c] = sum * invDiag;
            }
        }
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
