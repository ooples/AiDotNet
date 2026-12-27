using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// A sparse implementation of Gaussian Process regression that uses inducing points to reduce computational complexity.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A Gaussian Process is a flexible machine learning method that can model complex relationships in data.
/// 
/// The "sparse" version solves a common problem with Gaussian Processes - they can be very slow with large datasets.
/// Instead of using all data points for predictions (which can be computationally expensive), 
/// this implementation selects a smaller set of representative points called "inducing points" 
/// that capture the essential patterns in your data.
/// 
/// Think of it like summarizing a book: instead of reading every word (standard GP),
/// you read just the chapter summaries (sparse GP) to get the main ideas more efficiently.
/// 
/// This approach makes Gaussian Processes practical for larger datasets while maintaining most of their predictive power.
/// </para>
/// <para><b>Privacy:</b> a saved file contains the inducing points, which are up to 100 of the training rows, because
/// predictions compare new rows with them. It leaves out the other rows and the targets, unless a result is saved with
/// <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>. Without them, a loaded model predicts the
/// same, but <see cref="UpdateKernel"/> needs a new fit.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.GaussianProcess)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Unifying View of Sparse Approximate Gaussian Process Regression", "https://doi.org/10.1162/jmlr.2005.6.65.1939", Year = 2005, Authors = "Joaquin Quiñonero-Candela, Carl Edward Rasmussen")]
public partial class SparseGaussianProcess<T> : GaussianProcessBase<T>
{
    /// <summary>
    /// The kernel function that defines the similarity between data points.
    /// </summary>
    private IKernelFunction<T> _kernel;

    /// <summary>
    /// The training input data matrix.
    /// </summary>
    [Buffer]
    [TrainingRows]
    private Matrix<T> _X;

    /// <summary>
    /// The training output data vector.
    /// </summary>
    [Buffer]
    [TrainingRows]
    private Vector<T> _y;

    /// <summary>
    /// A subset of training points used to approximate the full Gaussian Process.
    /// </summary>
    [Buffer]
    private Matrix<T> _inducingPoints;

    /// <summary>
    /// Helper for performing numeric operations on type T.
    /// </summary>
    private INumericOperations<T> _numOps;

    /// <summary>
    /// The kernel matrix of inducing points (with jitter), used for prediction.
    /// </summary>
    [Buffer]
    private Matrix<T> _Kuu;

    /// <summary>
    /// The lower triangular matrix from Cholesky decomposition of the kernel matrix.
    /// </summary>
    [Buffer]
    private Matrix<T> _L;

    /// <summary>
    /// Intermediate matrix used for efficient predictions.
    /// </summary>
    [Buffer]
    private Matrix<T> _V;

    /// <summary>
    /// Diagonal elements used in the sparse approximation.
    /// </summary>
    [Buffer]
    private Vector<T> _D;

    /// <summary>
    /// Weights vector used for mean prediction.
    /// </summary>
    [Buffer]
    private Vector<T> _alpha;

    /// <summary>The Cholesky factor of Ky, see <see cref="PosteriorFactor"/>; null until a prediction needs it.</summary>
    [Scratch]
    private Matrix<T>? _posteriorFactor;

    /// <summary>
    /// The type of matrix decomposition to use for solving linear systems.
    /// </summary>
    private readonly MatrixDecompositionType _decompositionType;

    /// <summary>
    /// Initializes a new instance of the SparseGaussianProcess class.
    /// </summary>
    /// <param name="kernel">The kernel function to use for measuring similarity between data points.</param>
    /// <param name="decompositionType">The matrix decomposition method to use for numerical stability.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the sparse Gaussian Process model with your chosen kernel function.
    /// 
    /// The kernel function is like a "similarity measure" - it determines how the model understands 
    /// the relationships between different data points. Different kernels are suited for different types of data:
    /// - RBF/Gaussian kernel: Good for smooth data
    /// - Periodic kernel: Good for repeating patterns
    /// - Linear kernel: Good for linear relationships
    /// 
    /// The decompositionType parameter is a technical detail about how the math is handled internally
    /// for numerical stability. For most users, the default (Cholesky) works well.
    /// </para>
    /// </remarks>
    private readonly double _noiseVariance;

    public SparseGaussianProcess(IKernelFunction<T> kernel, MatrixDecompositionType decompositionType = MatrixDecompositionType.Cholesky, double noiseVariance = 0.01)
    {
        _kernel = kernel;
        _noiseVariance = noiseVariance;
        _X = Matrix<T>.Empty();
        _y = Vector<T>.Empty();
        _Kuu = Matrix<T>.Empty();
        _L = Matrix<T>.Empty();
        _V = Matrix<T>.Empty();
        _D = Vector<T>.Empty();
        _alpha = Vector<T>.Empty();
        _inducingPoints = Matrix<T>.Empty();
        _decompositionType = decompositionType;
        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <inheritdoc/>
    private protected override void ValidateKernelSelection(int[] active, int width)
    {
        Kernels.KernelColumnSelection.SelectColumns(_kernel, active, width);
    }

    /// <summary>
    /// Trains the Gaussian Process model on the provided data.
    /// </summary>
    /// <param name="X">The input features matrix where each row is a data point and each column is a feature.</param>
    /// <param name="y">The target values corresponding to each input data point.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method "teaches" the model using your training data.
    /// 
    /// The training process involves:
    /// 1. Selecting a smaller set of representative points (inducing points) from your data
    /// 2. Computing how these points relate to each other and to all your data
    /// 3. Storing this information in an efficient way for making predictions later
    /// 
    /// The algorithm used (FITC - Fully Independent Training Conditional) is a mathematical approach
    /// that balances accuracy with computational efficiency.
    /// 
    /// After calling this method, your model is ready to make predictions on new data points.
    /// </para>
    /// </remarks>
    protected override void FitCore(Matrix<T> X, Vector<T> y)
    {
        _X = X;
        _y = y;
        _inducingPoints = SelectInducingPoints(X);

        // Sparse GP training algorithm (Fully Independent Training Conditional - FITC)
        var Kuu = CalculateKernelMatrix(_inducingPoints, _inducingPoints);
        var Kuf = CalculateKernelMatrix(_inducingPoints, X);
        var Kff_diag = CalculateKernelDiagonal(X);

        // Add jitter to Kuu for numerical stability
        var jitter = _numOps.FromDouble(1e-4);
        GaussianProcessEngineOps.AddToDiagonalInPlace(Kuu, jitter);

        var choleskyKuu = new CholeskyDecomposition<T>(Kuu);
        var L = choleskyKuu.L;

        // Solve for each column of Kuf separately
        var V = new Matrix<T>(Kuu.Rows, Kuf.Columns);
        for (int i = 0; i < Kuf.Columns; i++)
        {
            var column = Kuf.GetColumn(i);
            var solvedColumn = choleskyKuu.Solve(column);
            V.SetColumn(i, solvedColumn);
        }

        // Calculate Qff_diag = diag(Kfu * Kuu^{-1} * Kuf).
        // V = Kuu^{-1} * Kuf, so element i is kuf_i^T * (Kuu^{-1} kuf_i) = sum over rows of (Kuf ⊙ V)
        // in column i.
        var engine = Engine;
        var Qff_diag = engine.ReduceSum(
            engine.TensorMultiply(Tensor<T>.FromMatrix(Kuf), Tensor<T>.FromMatrix(V)),
            new[] { 0 },
            keepDims: false).ToVector();

        // Λ = diag(Kff − Qff) + σ²I with the model's own σ² (FITC, Quiñonero-Candela & Rasmussen 2005, eq. 24). A fixed
        // 1e-4 stood here, so the noise a caller declared widened the variance but never reached the fit. The floor only
        // keeps a noise-free model invertible. Lambda is clamped because rounding can make it slightly negative.
        var noise = _numOps.FromDouble(Math.Max(_noiseVariance, 1e-6));
        var Lambda = engine.TensorMax(Tensor<T>.FromVector(Kff_diag.Subtract(Qff_diag)), _numOps.Zero);
        var D = engine.TensorReciprocal(engine.TensorAddScalar(Lambda, noise)).ToVector();

        var DKuf = Kuf.Multiply(D.CreateDiagonal());
        var Ky = Kuu.Add(DKuf.Multiply(Kuf.Transpose()));

        // Force symmetry - floating point matrix multiplication can produce
        // slight asymmetry that causes Cholesky to reject the matrix
        var KyTensor = Tensor<T>.FromMatrix(Ky);
        Ky = engine.TensorDivideScalar(
            engine.TensorAdd(KyTensor, engine.TensorTranspose(KyTensor)),
            _numOps.FromDouble(2.0)).ToMatrix();

        // Solve Ky·α = DKuf·y. Ky = Kuu + D·Kuf·Kuf^T is only
        // positive-semidefinite in exact arithmetic (rank(D·Kuf·Kuf^T) < m
        // when inducing points equal data dimensionality), so floating-point
        // roundoff can push the smallest eigenvalue just below zero and make
        // Cholesky throw "not positive definite".
        //
        // Two-tier solve: try Cholesky with an escalating jitter schedule
        // first (cheap and accurate on the happy path), fall back to an SVD
        // pseudoinverse only when jitter can't rescue the matrix. Cholesky
        // alone with jitter <= 10% of trace was not enough on the CI shard,
        // but the SVD path as a fallback (instead of a replacement) avoids
        // the O(n³) SVD cost in the common case.
        T traceScale = _numOps.Divide(engine.TensorTrace(Tensor<T>.FromMatrix(Ky)), _numOps.FromDouble(Ky.Rows));

        var rhs = DKuf.Multiply(y);

        // Snapshot the (symmetrized) Ky before the iterative jitter schedule
        // mutates its diagonal. The SVD pseudoinverse below is robust to rank
        // deficiency on its own (it truncates small singular values), so it
        // should run on this least-jittered baseline rather than the
        // cumulatively-jittered Ky — feeding it the heavily-jittered diagonal
        // would bias the fallback solution toward the regularizer.
        var KyBaseline = Ky.Clone();

        Vector<T>? alpha = null;
        double[] jitterSchedule = { 1e-6, 1e-4, 1e-2, 1e-1 };
        foreach (var scale in jitterSchedule)
        {
            T jitterAmt = _numOps.Multiply(traceScale, _numOps.FromDouble(scale));
            GaussianProcessEngineOps.AddToDiagonalInPlace(Ky, jitterAmt);
            try
            {
                var choleskyKy = new CholeskyDecomposition<T>(Ky);
                var candidate = choleskyKy.Solve(rhs);

                // Cholesky only throws when a pivot is <= 0. A *tiny positive*
                // pivot (a near-singular Ky) passes the check, then the divide
                // by that almost-zero L diagonal blows the solution up to
                // Inf/NaN without any exception — and NaN <= 0 is false, so an
                // upstream NaN never trips the guard either. Accept the solve
                // only when it is finite; otherwise keep escalating jitter and
                // ultimately fall through to the SVD pseudoinverse, whose
                // result is always finite here because Ky has finite entries.
                if (IsAllFinite(candidate))
                {
                    alpha = candidate;
                    break;
                }
            }
            catch (ArgumentException)
            {
                continue;
            }
        }
        // alpha is only ever assigned from an IsAllFinite(candidate) result, so
        // a non-null alpha is already finite — the null check alone covers the
        // "no Cholesky attempt produced a finite solution" case.
        if (alpha is null)
            alpha = SolveViaPseudoInverse(KyBaseline, rhs);

        // Store necessary components for prediction
        _Kuu = Kuu;
        _L = L;
        _V = V;
        _D = D;
        _alpha = alpha;
        _posteriorFactor = null;
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        _posteriorFactor = null;
    }

    /// <summary>
    /// The Cholesky factor of Ky = Kuu + Kuf Λ⁻¹ Kfu, built once from what the fit stored; saved files hold the same
    /// parts, so a model saved without this factor gets it too.
    /// </summary>
    private Matrix<T> PosteriorFactor()
    {
        if (_posteriorFactor is { } known) return known;

        var engine = Engine;
        var Kuf = engine.TensorMatMul(Tensor<T>.FromMatrix(_Kuu), Tensor<T>.FromMatrix(_V)); // V = Kuu⁻¹ Kuf
        var weights = engine.Reshape(Tensor<T>.FromVector(_D), new[] { 1, _D.Length });
        var product = engine.TensorMatMul(engine.TensorMultiply(Kuf, weights), engine.TensorTranspose(Kuf));
        var symmetric = engine.TensorMultiplyScalar(
            engine.TensorAdd(product, engine.TensorTranspose(product)), _numOps.FromDouble(0.5));
        var Ky = engine.TensorAdd(symmetric, Tensor<T>.FromMatrix(_Kuu)).ToMatrix();

        // The jitter of the mean's solve, relative to the mean diagonal; more only when that is not enough.
        T meanDiagonal = _numOps.Divide(engine.TensorTrace(Tensor<T>.FromMatrix(Ky)), _numOps.FromDouble(Ky.Rows));
        GaussianProcessEngineOps.AddToDiagonalInPlace(Ky, _numOps.Multiply(meanDiagonal, _numOps.FromDouble(1e-6)));
        if (!GaussianProcessEngineOps.TryCholeskyLower(Ky, out var factor))
        {
            GaussianProcessEngineOps.AddToDiagonalInPlace(Ky, _numOps.Multiply(meanDiagonal, _numOps.FromDouble(1e-2)));
            factor = new CholeskyDecomposition<T>(Ky).L;
        }

        _posteriorFactor = factor;
        return factor;
    }

    /// <summary>
    /// Returns true only if every element of <paramref name="v"/> is a finite
    /// number (no NaN, no infinity). Used to reject a Cholesky solve that
    /// silently produced a non-finite solution from a near-singular system so
    /// the caller can fall back to the robust pseudoinverse path.
    /// </summary>
    private static bool IsAllFinite(Vector<T> v) => GaussianProcessEngineOps.AllFinite(v);

    /// <summary>
    /// Solves A·x = b via the Moore–Penrose pseudoinverse computed from a
    /// truncated SVD, dropping singular values below <c>ε · σ_max</c>. Robust
    /// to rank deficiency and small negative eigenvalues from floating-point
    /// drift — both of which are endemic to the sparse GP's Ky matrix.
    /// </summary>
    private Vector<T> SolveViaPseudoInverse(Matrix<T> A, Vector<T> b)
    {
        var svd = new SvdDecomposition<T>(A);

        var engine = Engine;
        int rank = svd.S.Length;
        var singularValues = Tensor<T>.FromVector(svd.S);
        T sigmaMax = rank == 0
            ? _numOps.Zero
            : MathHelper.Max(_numOps.Zero, engine.TensorMaxValue(singularValues));

        // Relative tolerance: max(rows, cols) * ε_machine * σ_max. Same choice
        // as numpy.linalg.pinv / MATLAB pinv default. Scales with matrix size
        // so bigger matrices tolerate more roundoff.
        T tolerance = _numOps.Multiply(
            _numOps.FromDouble(Math.Max(A.Rows, A.Columns) * 1e-12),
            sigmaMax);

        // x = V · Σ^+ · U^T · b. Σ^+ has 1/σ_i on the diagonal where σ_i >
        // tolerance, and 0 elsewhere — this is the standard truncated
        // pseudoinverse.
        if (rank == 0)
            return new Vector<T>(svd.Vt.Columns);

        var uRank = engine.TensorSlice(Tensor<T>.FromMatrix(svd.U), new[] { 0, 0 }, new[] { svd.U.Rows, rank });
        var vtRank = engine.TensorSlice(Tensor<T>.FromMatrix(svd.Vt), new[] { 0, 0 }, new[] { rank, svd.Vt.Columns });
        var projections = engine.TensorMatMul(engine.TensorTranspose(uRank), Tensor<T>.FromVector(b).Reshape(new[] { b.Length, 1 }));
        var keep = engine.TensorGreaterThan(singularValues, tolerance);
        var safeSingular = engine.TensorWhere(keep, singularValues, engine.TensorOnesLike(singularValues));
        var coefficients = engine.TensorWhere(
            keep,
            engine.TensorDivide(projections.Reshape(new[] { rank }), safeSingular),
            engine.TensorZerosLike(singularValues));
        var x = engine.TensorMatMul(engine.TensorTranspose(vtRank), coefficients.Reshape(new[] { rank, 1 }));
        return x.Reshape(new[] { svd.Vt.Columns }).ToVector();
    }

    /// <summary>
    /// Makes a prediction for a new input point, returning both the mean prediction and its variance.
    /// </summary>
    /// <param name="x">The input feature vector to predict for.</param>
    /// <returns>A tuple containing the predicted mean value and the variance (uncertainty) of the prediction.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method uses your trained model to make predictions on new data points.
    /// 
    /// What makes Gaussian Processes special is that they don't just give you a prediction - 
    /// they also tell you how confident they are about that prediction through the variance value.
    /// 
    /// The mean is the model's best guess at the correct answer.
    /// The variance tells you how certain the model is:
    /// - Low variance = high confidence (the model is pretty sure about its prediction)
    /// - High variance = low confidence (the model is uncertain about its prediction)
    /// 
    /// This is especially useful in scenarios where knowing the uncertainty is important,
    /// like in scientific experiments, medical diagnoses, or financial forecasting.
    /// </para>
    /// </remarks>
    protected override (T mean, T variance) PredictCore(Vector<T> x)
    {
        var Kus = CalculateKernelVector(_inducingPoints, x);
        var Kss = OnSelection(_kernel).Calculate(x, x);

        var f_mean = Kus.DotProduct(_alpha);

        // Solve Kuu * v = Kus to get v = Kuu^{-1} * Kus
        // Then variance = Kss - Kus^T * Kuu^{-1} * Kus + Kus^T * Ky^{-1} * Kus (eq. 24b). The last term is what the
        // inducing values themselves remain uncertain about; without it the model was too sure of itself.
        var v = MatrixSolutionHelper.SolveLinearSystem(_Kuu, Kus, _decompositionType);
        var f_var = _numOps.Subtract(Kss, Kus.DotProduct(v));
        f_var = _numOps.Add(f_var, Kus.DotProduct(GaussianProcessEngineOps.SolveCholesky(PosteriorFactor(), Kus)));

        // Add observation noise variance
        if (_noiseVariance > 0)
            f_var = _numOps.Add(f_var, _numOps.FromDouble(_noiseVariance));

        return (f_mean, f_var);
    }

    /// <summary>
    /// Updates the kernel function used by the model and retrains if data is available.
    /// </summary>
    /// <param name="kernel">The new kernel function to use.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method lets you change how the model measures similarity between data points.
    /// 
    /// Different kernel functions capture different types of patterns in your data. If you find that
    /// your model isn't performing well, you might want to try a different kernel that better matches
    /// the underlying patterns in your data.
    /// 
    /// For example:
    /// - If your data has seasonal patterns, you might switch to a periodic kernel
    /// - If your data has long-term trends, you might use an RBF kernel with a larger length scale
    /// 
    /// When you update the kernel, the model will automatically retrain itself if you've already
    /// provided training data.
    /// </para>
    /// </remarks>
    public override void UpdateKernel(IKernelFunction<T> kernel)
    {
        if (_X.IsEmpty && !_inducingPoints.IsEmpty) throw WithoutTrainingRows(nameof(UpdateKernel));
        ResetSelectedKernels();
        _kernel = kernel;
        if (TrainingDataIsCurrent && !_X.IsEmpty && !_y.IsEmpty)
        {
            FitCore(_X, _y);
        }
    }

    /// <summary>Loaded from a file that leaves the training rows out.</summary>
    private static InvalidOperationException WithoutTrainingRows(string member) => new(
        $"{member} needs the training rows, which saved files leave out. Fit the model again, or save a result with " +
        "ModelSaveOptions.IncludeTrainingData. Predictions work without them.");

    /// <summary>
    /// Selects a subset of data points to use as inducing points for the sparse Gaussian Process.
    /// </summary>
    /// <param name="X">The input features matrix where each row is a data point and each column is a feature.</param>
    /// <returns>A matrix containing the selected inducing points.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Inducing points are like "representative samples" of your data.
    /// 
    /// Imagine you have thousands of data points - processing all of them would be very slow.
    /// Instead, we select a smaller set (in this case, up to 100 points) that can represent
    /// the overall patterns in your data.
    /// 
    /// This method uses random sampling to select these points. While there are more sophisticated
    /// ways to select inducing points (like k-means clustering), random selection is simple and
    /// often works well enough in practice.
    /// 
    /// By using these inducing points instead of all data points, the Gaussian Process can make
    /// predictions much faster while still maintaining good accuracy.
    /// </para>
    /// </remarks>
    private Matrix<T> SelectInducingPoints(Matrix<T> X)
    {
        int m = Math.Min(X.Rows, 100); // Number of inducing points, capped at 100 or the number of data points
        var indices = new List<int>();
        var random = StartFitRandom();

        while (indices.Count < m)
        {
            int index = random.Next(0, X.Rows);
            if (!indices.Contains(index))
            {
                indices.Add(index);
            }
        }

        return X.GetRows(indices);
    }

    /// <summary>
    /// Calculates the kernel matrix between two sets of data points.
    /// </summary>
    /// <param name="X1">The first set of data points.</param>
    /// <param name="X2">The second set of data points.</param>
    /// <returns>A matrix where each element [i,j] represents the kernel value between the i-th point in X1 and the j-th point in X2.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The kernel matrix is a way of measuring how similar each pair of data points is to each other.
    /// 
    /// Think of it as a "similarity table" where each row and column represents a data point,
    /// and each cell shows how similar those two points are according to the kernel function.
    /// 
    /// For example, with an RBF (Gaussian) kernel:
    /// - Points that are close together will have values close to 1
    /// - Points that are far apart will have values close to 0
    /// 
    /// This similarity information is crucial for the Gaussian Process to understand patterns in your data
    /// and make predictions based on those patterns.
    /// 
    /// This method computes this similarity for every possible pair of points between the two sets X1 and X2.
    /// </para>
    /// </remarks>
    private Matrix<T> CalculateKernelMatrix(Matrix<T> X1, Matrix<T> X2)
    {
        var K = new Matrix<T>(X1.Rows, X2.Rows);
        var selectedKernel = OnSelection(_kernel);
        for (int i = 0; i < X1.Rows; i++)
        {
            for (int j = 0; j < X2.Rows; j++)
            {
                K[i, j] = selectedKernel.Calculate(X1.GetRow(i), X2.GetRow(j));
            }
        }

        return K;
    }

    /// <summary>
    /// Calculates the kernel values between a set of data points and a single point.
    /// </summary>
    /// <param name="X">A matrix where each row is a data point.</param>
    /// <param name="x">A single data point as a vector.</param>
    /// <returns>A vector where each element is the kernel value between the corresponding row in X and the point x.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method calculates how similar a new data point is to each of our existing data points.
    /// 
    /// When making a prediction for a new point, we need to know how it relates to our training data.
    /// This method creates a vector of similarity scores between the new point and each of our inducing points.
    /// 
    /// These similarity scores are then used to weight the influence of each inducing point on the final prediction.
    /// Points that are more similar to our new point will have a stronger influence on the prediction.
    /// 
    /// This is a key part of how Gaussian Processes make predictions - by understanding the relationships
    /// between data points through these similarity measures.
    /// </para>
    /// </remarks>
    private Vector<T> CalculateKernelVector(Matrix<T> X, Vector<T> x)
    {
        var k = new Vector<T>(X.Rows);
        var selectedKernel = OnSelection(_kernel);
        for (int i = 0; i < X.Rows; i++)
        {
            k[i] = selectedKernel.Calculate(X.GetRow(i), x);
        }

        return k;
    }

    /// <summary>
    /// Calculates the kernel values of each data point with itself.
    /// </summary>
    /// <param name="X">A matrix where each row is a data point.</param>
    /// <returns>A vector where each element is the kernel value of the corresponding data point with itself.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method calculates the "self-similarity" of each data point.
    /// 
    /// In most kernel functions, when you compare a point to itself, you get the maximum similarity value.
    /// For example, with an RBF kernel, the self-similarity is always 1.
    /// 
    /// These diagonal values are important for several calculations in Gaussian Processes:
    /// 
    /// 1. They're used to calculate the variance (uncertainty) in predictions
    /// 2. They help in constructing the full covariance matrix efficiently
    /// 3. They're needed for the sparse approximation algorithm (FITC) used in this implementation
    /// 
    /// By calculating just the diagonal elements (rather than the full matrix), we save computational
    /// resources when that's all we need.
    /// </para>
    /// </remarks>
    private Vector<T> CalculateKernelDiagonal(Matrix<T> X)
    {
        var diag = new Vector<T>(X.Rows);
        var selectedKernel = OnSelection(_kernel);
        for (int i = 0; i < X.Rows; i++)
        {
            diag[i] = selectedKernel.Calculate(X.GetRow(i), X.GetRow(i));
        }

        return diag;
    }
}
