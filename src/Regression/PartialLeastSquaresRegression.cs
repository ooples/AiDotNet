using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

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
    /// The standard deviation value of the target variable.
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

    /// <summary>
    /// Trains the partial least squares regression model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This method performs the following steps:
    /// 1. Validates the input data
    /// 2. Centers and scales the data
    /// 3. Extracts the specified number of components using the NIPALS algorithm
    /// 4. Calculates the regression coefficients
    /// 5. Adjusts the coefficients for the scaling
    /// 6. Calculates the intercept
    /// 7. Applies regularization to the model matrices
    /// </para>
    /// <para>
    /// For Beginners:
    /// Training is the process where the model learns from your data. The PLS algorithm first centers and scales
    /// your data (makes all variables have similar ranges), then finds the most important patterns (components)
    /// that explain both the variation in your input features and their relationship with the target variable.
    /// These components are then used to build a regression model that can predict the target variable from
    /// new input features.
    /// </para>
    /// </remarks>
    /// <summary>PLS doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Fits the model with NIPALS, the algorithm PLS is defined by.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This used to run ordinary least squares -- its own comment said "Use OLS for reliable
    /// predictions" -- and left every PLS-specific field at the 0x0 value the constructor gave it,
    /// while still serializing, cloning and reporting them. CalculateFeatureImportances bailed on
    /// <c>_scores.Rows == 0</c> and returned its fallback on every call.
    /// </para>
    /// <para>
    /// PLS exists for the cases OLS cannot handle: collinear predictors, and more features than
    /// samples. It regresses on a small number of latent components chosen for covariance with the
    /// target rather than on the predictors directly. Producing OLS answers under this name gave
    /// neither the algorithm nor its failure modes.
    /// </para>
    /// </remarks>
    private static bool CanUseDirectHostPath()
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    public override void Train(Matrix<T> x, Vector<T> y)
    {
        RegressionTrainingRows.Validate(x, y);
        TrainingFeatureCount = x.Columns;

        int n = x.Rows;
        int p = x.Columns;
        int components = Math.Max(1, Math.Min(_options.NumComponents, Math.Min(n - 1, p)));

        if (CanUseDirectHostPath())
        {
            TrainDirect(x, y, n, p, components);
            return;
        }

        // Centre X and y. PLS is defined on centred data: the components are directions of
        // covariance, and an uncentred mean would dominate the first one.
        var xTensor = Tensor<T>.FromMatrix(x);
        var meanRow = Engine.TensorDivideScalar(
            Engine.ReduceSum(xTensor, new[] { 0 }, keepDims: true), NumOps.FromDouble(n));
        _xMean = meanRow.Reshape(new[] { p }).ToVector();

        T ySum = Engine.Sum(y);
        _yMean = NumOps.Divide(ySum, NumOps.FromDouble(n));

        // Scale every column to unit variance before extracting components, as the class documents and as
        // scikit-learn's PLSRegression(scale=True) does: PLS directions maximise covariance, so without this a
        // feature measured in large units dominates the first component. (The deflation used to run on the
        // unscaled residuals, which is PLSRegression(scale=False).) The response needs no scaling: with a
        // single target the weight directions are proportional to X'y, so its scale cancels.
        var centred = Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(meanRow, new[] { n, p }));
        var variance = Engine.TensorDivideScalar(
            Engine.ReduceSum(Engine.TensorSquare(centred), new[] { 0 }, keepDims: false),
            NumOps.FromDouble(Math.Max(1, n - 1)));
        var sd = Engine.TensorSqrt(variance).ToVector();
        _xStd = Engine.TensorWhere(
            RegressionEngineOps.LessOrEqualMask(sd, NumOps.FromDouble(1e-12)),
            Tensor<T>.FromVector(Engine.Fill(p, NumOps.One)),
            Tensor<T>.FromVector(sd)).ToVector();
        _yStd = NumOps.One;

        var e = Engine.TensorDivide(
            centred, Engine.TensorBroadcastTo(Tensor<T>.FromVector(_xStd).Reshape(new[] { 1, p }), new[] { n, p })).ToMatrix();
        var f = Engine.Subtract(y, Engine.Fill(n, _yMean));

        var weightColumns = new List<Vector<T>>(components);   // weights
        var scoreColumns = new List<Vector<T>>(components);    // scores
        var loadingColumns = new List<Vector<T>>(components);  // X-loadings
        var yLoadings = new List<T>(components);               // y-loadings

        for (int k = 0; k < components; k++)
        {
            var component = ExtractComponent(e, f);
            if (component is null)
            {
                // No covariance (or no score variance) left with the target: further components
                // would be noise.
                components = k;
                break;
            }

            var (wk, tk, pk, ck) = component.Value;

            // Deflate: E -= t_k p_k',  f -= t_k c_k
            e = Engine.TensorSubtract(Tensor<T>.FromMatrix(e), OuterProduct(tk, pk)).ToMatrix();
            f = Engine.Subtract(f, Engine.Multiply(tk, ck));

            weightColumns.Add(wk);
            scoreColumns.Add(tk);
            loadingColumns.Add(pk);
            yLoadings.Add(ck);
        }

        // Trim to the components actually extracted -- an early break above means the rest would be
        // zero columns, and keeping them would report parameters that carry no information.
        var w = StackColumns(weightColumns, p);
        var pl = StackColumns(loadingColumns, p);
        _weights = Tensor<T>.FromMatrix(w);
        _loadings = pl;
        _scores = StackColumns(scoreColumns, n);
        _yLoadings = new Vector<T>(yLoadings);

        // B = W (P'W)^-1 c, mapping back to the original variables.
        Vector<T> beta;
        if (components == 0)
        {
            SolveSystem(new Matrix<T>(0, 0), _yLoadings);
            beta = new Vector<T>(p);
        }
        else
        {
            var ptw = Engine.MatrixMultiply(Engine.MatrixTranspose(pl), w);
            ptw = Engine.MatrixAdd(ptw, Matrix<T>.CreateDiagonal(Engine.Fill(components, NumOps.FromDouble(1e-12))));

            var alpha = SolveSystem(ptw, _yLoadings);
            beta = Engine.MatrixVectorMultiply(w, alpha);
        }

        // Back to the original feature units.
        Coefficients = Engine.Divide(beta, _xStd);

        Intercept = NumOps.Subtract(_yMean, Engine.DotProduct(Coefficients, _xMean));
    }

    private void TrainDirect(Matrix<T> x, Vector<T> y, int n, int p, int maxComponents)
    {
        var e = new double[n * p];
        var f = new double[n];
        var xMean = new double[p];
        var xStd = new double[p];

        ReadOnlySpan<T> xSpan = x.AsSpan();
        ReadOnlySpan<T> ySpan = y.AsSpan();
        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref e[0]),
                ref Unsafe.As<double, byte>(ref xRef),
                (uint)(e.Length * sizeof(double)));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref f[0]),
                ref Unsafe.As<double, byte>(ref yRef),
                (uint)(f.Length * sizeof(double)));
        }
        else
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < e.Length; i++) e[i] = Unsafe.Add(ref xRef, i);
            for (int i = 0; i < n; i++) f[i] = Unsafe.Add(ref yRef, i);
        }

        double ySum = 0.0;
        for (int i = 0; i < n; i++)
        {
            ySum += f[i];
            int rowOff = i * p;
            for (int j = 0; j < p; j++)
            {
                xMean[j] += e[rowOff + j];
            }
        }

        double invN = 1.0 / n;
        double yMeanVal = ySum * invN;
        for (int j = 0; j < p; j++) xMean[j] *= invN;

        for (int i = 0; i < n; i++)
        {
            f[i] -= yMeanVal;
            int rowOff = i * p;
            for (int j = 0; j < p; j++)
            {
                double centered = e[rowOff + j] - xMean[j];
                e[rowOff + j] = centered;
                xStd[j] += centered * centered;
            }
        }

        double invNm1 = 1.0 / Math.Max(1, n - 1);
        for (int j = 0; j < p; j++)
        {
            double sd = Math.Sqrt(xStd[j] * invNm1);
            xStd[j] = sd <= 1e-12 ? 1.0 : sd;
        }

        for (int i = 0; i < n; i++)
        {
            int rowOff = i * p;
            for (int j = 0; j < p; j++)
            {
                e[rowOff + j] /= xStd[j];
            }
        }

        var wCols = new double[maxComponents * p];
        var tCols = new double[maxComponents * n];
        var pCols = new double[maxComponents * p];
        var cVals = new double[maxComponents];

        var wk = new double[p];
        var tk = new double[n];
        var pk = new double[p];
        int actualComponents = 0;

        for (int k = 0; k < maxComponents; k++)
        {
            Array.Clear(wk, 0, p);
            for (int i = 0; i < n; i++)
            {
                double fi = f[i];
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    wk[j] += e[rowOff + j] * fi;
                }
            }

            double normSq = 0.0;
            for (int j = 0; j < p; j++) normSq += wk[j] * wk[j];
            double norm = Math.Sqrt(normSq);
            if (norm <= 1e-12)
            {
                break;
            }

            double invNorm = 1.0 / norm;
            for (int j = 0; j < p; j++) wk[j] *= invNorm;

            double tt = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dot = 0.0;
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    dot += e[rowOff + j] * wk[j];
                }
                tk[i] = dot;
                tt += dot * dot;
            }

            if (tt <= 1e-12)
            {
                break;
            }

            Array.Clear(pk, 0, p);
            double ft = 0.0;
            for (int i = 0; i < n; i++)
            {
                double ti = tk[i];
                ft += f[i] * ti;
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    pk[j] += e[rowOff + j] * ti;
                }
            }

            double invTt = 1.0 / tt;
            for (int j = 0; j < p; j++) pk[j] *= invTt;
            double ck = ft * invTt;

            // Deflate in-place
            for (int i = 0; i < n; i++)
            {
                double ti = tk[i];
                f[i] -= ti * ck;
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    e[rowOff + j] -= ti * pk[j];
                }
            }

            Array.Copy(wk, 0, wCols, k * p, p);
            Array.Copy(tk, 0, tCols, k * n, n);
            Array.Copy(pk, 0, pCols, k * p, p);
            cVals[k] = ck;
            actualComponents++;
        }

        _xMean = VectorFromDouble(xMean, p);
        _xStd = VectorFromDouble(xStd, p);
        _yMean = NumOps.FromDouble(yMeanVal);
        _yStd = NumOps.One;

        var wMat = MatrixFromColumnsDouble(wCols, p, actualComponents);
        var pMat = MatrixFromColumnsDouble(pCols, p, actualComponents);
        var tMat = MatrixFromColumnsDouble(tCols, n, actualComponents);
        _weights = Tensor<T>.FromMatrix(wMat);
        _loadings = pMat;
        _scores = tMat;
        _yLoadings = VectorFromDouble(cVals, actualComponents);

        var beta = new double[p];
        if (actualComponents == 0)
        {
            SolveSystem(new Matrix<T>(0, 0), _yLoadings);
        }
        else
        {
            var ptwDouble = new double[actualComponents * actualComponents];
            for (int r = 0; r < actualComponents; r++)
            {
                int pOff = r * p;
                for (int c = 0; c < actualComponents; c++)
                {
                    int wOff = c * p;
                    double dot = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        dot += pCols[pOff + j] * wCols[wOff + j];
                    }
                    if (r == c) dot += 1e-12;
                    ptwDouble[r * actualComponents + c] = dot;
                }
            }

            var ptw = new Matrix<T>(actualComponents, actualComponents);
            Span<T> ptwSpan = ptw.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ptwSpan));
                Unsafe.CopyBlockUnaligned(
                    ref Unsafe.As<double, byte>(ref dst),
                    ref Unsafe.As<double, byte>(ref ptwDouble[0]),
                    (uint)(ptwDouble.Length * sizeof(double)));
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ptwSpan));
                for (int i = 0; i < ptwDouble.Length; i++) Unsafe.Add(ref dst, i) = (float)ptwDouble[i];
            }

            var alphaVec = SolveSystem(ptw, _yLoadings);
            var alpha = new double[actualComponents];
            ReadOnlySpan<T> alphaSpan = alphaVec.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(alphaSpan));
                Unsafe.CopyBlockUnaligned(
                    ref Unsafe.As<double, byte>(ref alpha[0]),
                    ref Unsafe.As<double, byte>(ref aRef),
                    (uint)(actualComponents * sizeof(double)));
            }
            else
            {
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(alphaSpan));
                for (int k = 0; k < actualComponents; k++) alpha[k] = Unsafe.Add(ref aRef, k);
            }

            for (int k = 0; k < actualComponents; k++)
            {
                double ak = alpha[k];
                int wOff = k * p;
                for (int j = 0; j < p; j++)
                {
                    beta[j] += wCols[wOff + j] * ak;
                }
            }
        }

        double dotCoeffMean = 0.0;
        bool isFloat = typeof(T) == typeof(float);
        for (int j = 0; j < p; j++)
        {
            beta[j] /= xStd[j];
            double stored = isFloat ? (double)(float)beta[j] : beta[j];
            dotCoeffMean += stored * xMean[j];
        }

        Coefficients = VectorFromDouble(beta, p);
        Intercept = NumOps.FromDouble(yMeanVal - dotCoeffMean);
    }

    private static Vector<T> VectorFromDouble(double[] src, int len)
    {
        var v = new Vector<T>(len);
        if (len == 0) return v;
        Span<T> span = v.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref dst),
                ref Unsafe.As<double, byte>(ref src[0]),
                (uint)(len * sizeof(double)));
        }
        else
        {
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dst, i) = (float)src[i];
        }
        return v;
    }

    private static Matrix<T> MatrixFromColumnsDouble(double[] colMajor, int rows, int cols)
    {
        var m = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return m;
        Span<T> span = m.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = colMajor[c * rows + r];
                }
            }
        }
        else
        {
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = (float)colMajor[c * rows + r];
                }
            }
        }
        return m;
    }

    /// <summary>
    /// One NIPALS step on the residuals: w = E'f / |E'f|, t = E w, p = E't / t't, c = f't / t't.
    /// Returns null when |E'f| or t't is at or below 1e-12 (nothing left to extract).
    /// </summary>
    private (Vector<T> Weight, Vector<T> Score, Vector<T> Loading, T YLoading)? ExtractComponent(Matrix<T> e, Vector<T> f)
    {
        T tolerance = NumOps.FromDouble(1e-12);
        var eTranspose = Engine.MatrixTranspose(e);

        var wk = Engine.MatrixVectorMultiply(eTranspose, f);
        T norm = NumOps.Sqrt(Engine.DotProduct(wk, wk));
        if (NumOps.LessThanOrEquals(norm, tolerance))
        {
            return null;
        }

        wk = Engine.Divide(wk, norm);

        var tk = Engine.MatrixVectorMultiply(e, wk);
        T tt = Engine.DotProduct(tk, tk);
        if (NumOps.LessThanOrEquals(tt, tolerance))
        {
            return null;
        }

        var pk = Engine.Divide(Engine.MatrixVectorMultiply(eTranspose, tk), tt);
        T ck = NumOps.Divide(Engine.DotProduct(f, tk), tt);
        return (wk, tk, pk, ck);
    }

    /// <summary>
    /// Outer product left * right' as a [left.Length, right.Length] tensor.
    /// </summary>
    private Tensor<T> OuterProduct(Vector<T> left, Vector<T> right)
    {
        return Tensor<T>.FromMatrix(Engine.MatrixMultiply(
            new Tensor<T>(new[] { left.Length, 1 }, left).ToMatrix(),
            new Tensor<T>(new[] { 1, right.Length }, right).ToMatrix()));
    }

    /// <summary>
    /// Stacks the vectors as the columns of a [rows, columns.Count] matrix.
    /// </summary>
    private Matrix<T> StackColumns(List<Vector<T>> columns, int rows)
    {
        if (columns.Count == 0)
        {
            return new Matrix<T>(rows, 0);
        }

        var columnTensors = columns.Select(column => new Tensor<T>(new[] { rows, 1 }, column)).ToArray();
        return Engine.TensorConcatenate(columnTensors, 1).ToMatrix();
    }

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
        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (Coefficients.Length > 0 && input.Columns != Coefficients.Length)
        {
            throw new ArgumentException(
                $"Input has {input.Columns} features, but model was trained with {Coefficients.Length} features.",
                nameof(input));
        }

        // Use base linear prediction: input * Coefficients + Intercept
        var predictions = input.Multiply(Coefficients);
        return Engine.Add(predictions, Engine.Fill(predictions.Length, Intercept));
    }

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, coefficients, loadings, scores, weights,
    /// number of components, and feature importance.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Model metadata provides information about the model itself, rather than the predictions it makes.
    /// This includes details about how the model is configured (like how many components it uses) and
    /// information about the importance of different features. This can help you understand which input
    /// variables are most influential in making predictions.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
        {
            { "Coefficients", Coefficients },
            { "Loadings", _loadings },
            { "Scores", _scores },
            { "Weights", _weights },
            { "NumComponents", _options.NumComponents },
            { "FeatureImportance", CalculateFeatureImportances() }
        }
        };
    }

    /// <summary>
    /// Gets the type of the model.
    /// </summary>
    /// <returns>The model type identifier for partial least squares regression.</returns>
    /// <remarks>
    /// <para>
    /// This method is used for model identification and serialization purposes.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method simply returns an identifier that indicates this is a partial least squares regression model.
    /// It's used internally by the library to keep track of different types of models.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Calculates the importance of each feature in the model.
    /// </summary>
    /// <returns>A vector containing the importance score for each feature.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the Variable Importance in Projection (VIP) scores, which measure the contribution
    /// of each variable to the model based on the variance explained by each PLS component and the weights
    /// of each variable in those components.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Feature importance tells you which input variables have the most influence on the predictions.
    /// In PLS regression, this is calculated using a measure called VIP (Variable Importance in Projection),
    /// which considers both how much each component explains the variation in the data and how much each
    /// variable contributes to those components. Higher values indicate more important variables.
    /// </para>
    /// </remarks>
    protected override Vector<T> CalculateFeatureImportances()
    {
        // When using OLS (no PLS decomposition), use absolute coefficient values
        if (_scores.Rows == 0 || _weights.Shape[0] == 0)
        {
            return Engine.Abs(Coefficients);
        }

        // VIP (Variable Importance in Projection) scores:
        // vip_j = sqrt(P * sum_a w[j,a]^2 t_a / ssY) * beta_j, with t_a = |scores[:, a]|^2 and
        // ssY = trace(S'S) = sum_a t_a. Components beyond the extracted ones are zero columns and
        // contribute nothing, so the sum runs over the stored weight columns.
        int componentCount = Math.Min(_options.NumComponents, Math.Min(_weights.Shape[1], _scores.Columns));
        if (componentCount == 0 || Coefficients.Length == 0)
        {
            return new Vector<T>(Coefficients.Length);
        }

        var scores = Tensor<T>.FromMatrix(_scores.GetSubMatrix(0, 0, _scores.Rows, componentCount));
        var componentVariance = Engine.ReduceSum(Engine.TensorSquare(scores), new[] { 0 }, keepDims: false).ToVector();
        T ssY = Engine.Sum(componentVariance);

        var weights = Tensor<T>.FromMatrix(_weights.ToMatrix().GetSubMatrix(0, 0, Coefficients.Length, componentCount));
        var score = Engine.MatrixVectorMultiply(Engine.TensorSquare(weights).ToMatrix(), componentVariance);
        var ratio = Engine.Multiply(Engine.Divide(score, ssY), NumOps.FromDouble(Coefficients.Length));
        return Engine.Multiply(Engine.Sqrt(ratio), Coefficients);
    }
}
