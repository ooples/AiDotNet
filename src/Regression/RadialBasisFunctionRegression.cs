using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Radial Basis Function (RBF) Regression, a technique that uses radial basis functions
/// as the basis for approximating complex nonlinear relationships between inputs and outputs.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Radial Basis Function Regression works by transforming the input space using a set of radial basis functions,
/// each centered at a different point. These functions produce a response that depends on the distance from the
/// input to the center point. The model then combines these responses linearly to make predictions.
/// </para>
/// <para>
/// The algorithm first selects a set of centers (typically using k-means clustering), computes the RBF features
/// for each input point, and then solves a linear regression problem to find the optimal weights.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Think of RBF regression as placing a set of "bell curves" at strategic locations in your input space.
/// Each curve gives a strong response when an input is close to its center and a weak response when it's far away.
/// The model predicts by combining these responses with learned weights. This approach is particularly good at
/// modeling complex, non-linear relationships in data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an RBF regression with radial basis function features
/// var options = new RadialBasisFunctionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with RBF centers and weighted linear combination
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RadialBasisFunctionRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 6, 7 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Kernel)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Radial Basis Functions", "https://doi.org/10.1017/CBO9780511543241")]
public partial class RadialBasisFunctionRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Configuration options for the radial basis function regression model.
    /// </summary>
    /// <value>
    /// Contains settings like the number of centers, gamma parameter, and random seed.
    /// </value>
    private readonly RadialBasisFunctionOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The centers of the radial basis functions.
    /// </summary>
    /// <value>
    /// A matrix where each row represents a center point in the input space.
    /// </value>
    [Buffer]
    private Matrix<T> _centers;

    /// <summary>
    /// The weights used to combine the radial basis function outputs.
    /// </summary>
    /// <value>
    /// A vector of weights, including a bias term.
    /// </value>
    [Buffer]
    private Vector<T> _weights;

    /// <summary>
    /// Initializes a new instance of the RadialBasisFunctionRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the RBF regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This constructor sets up the RBF regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public RadialBasisFunctionRegression(RadialBasisFunctionOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new RadialBasisFunctionOptions();
        _centers = Matrix<T>.Empty();
        _weights = Vector<T>.Empty();
    }

    /// <summary>
    /// Optimizes the model parameters based on the training data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This method implements the core of the RBF regression algorithm. The steps are:
    /// 1. Select centers using k-means clustering
    /// 2. Compute RBF features for each input point
    /// 3. Apply regularization to the RBF features
    /// 4. Solve a linear regression problem to find the optimal weights
    /// 5. Apply regularization to the weights
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the main training method where the model learns from your data. It first finds good locations
    /// for the "bell curves" (centers) using a clustering algorithm, then calculates how each input point
    /// responds to these centers. Finally, it solves a linear equation to find the best weights for combining
    /// these responses to predict the target values.
    /// </para>
    /// </remarks>
    /// <summary>
    /// RBF solves analytically — no optimizer parameter injection.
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
    /// Returns all features since RBF uses distance-based kernels across all features.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        int numFeatures = _centers.Columns > 0 ? _centers.Columns : 0;
        return Enumerable.Range(0, numFeatures);
    }

    /// <inheritdoc />
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        // Gamma is used as configured. A Gamma of exactly 1.0 (the default) used to be replaced by 1 / total feature
        // variance and written back into the options, so the documented default and an explicit 1.0 meant something
        // else, and a reused options object carried the first data set's scale into the next fit.
        // Select centers
        _centers = SelectCenters(x);

        // Compute RBF features
        Matrix<T> rbfFeatures = ComputeRBFFeatures(x);

        // Solve for weights using linear regression
        // Note: Regularization is applied within SolveLinearRegression via ridge penalty
        _weights = SolveLinearRegression(rbfFeatures, y);
    }

    /// <summary>
    /// Makes predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A vector of predicted values for each input example.</returns>
    /// <remarks>
    /// <para>
    /// This method transforms the input data using the RBF features and then applies the learned weights
    /// to make predictions.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// After training, this method is used to make predictions on new data. It first transforms each input
    /// example using the radial basis functions (calculating how close it is to each center), then combines
    /// these transformed values using the learned weights to produce the final prediction.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        RegressionTrainingRows.ValidateQuery(input, _weights.Length > 0, _centers.Columns);
        Matrix<T> rbfFeatures = ComputeRBFFeatures(input);
        // RBF features are computed directly - no transformation needed
        return rbfFeatures.Multiply(_weights);
    }

    /// <summary>
    /// Predicts the value for a single input vector.
    /// </summary>
    /// <param name="input">The input feature vector.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// This method transforms a single input vector using the RBF features and then applies the learned weights
    /// to make a prediction.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the core prediction function for a single example. It calculates how the input responds to each
    /// radial basis function (center), then combines these responses using the learned weights to produce
    /// the final prediction.
    /// </para>
    /// </remarks>
    protected override T PredictSingle(Vector<T> input)
    {
        Vector<T> rbfFeatures = ComputeRBFFeaturesSingle(input);
        // RBF features are computed directly - no transformation needed
        return rbfFeatures.DotProduct(_weights);
    }

    /// <summary>
    /// Selects centers for the radial basis functions using k-means clustering.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <returns>A matrix where each row represents a center point.</returns>
    /// <remarks>
    /// <para>
    /// This method implements k-means clustering to select centers for the radial basis functions.
    /// The steps are:
    /// 1. Initialize centers randomly
    /// 2. Iterate until convergence or maximum iterations:
    ///    a. Assign each point to the nearest center
    ///    b. Recompute centers as the mean of assigned points
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method finds good locations for the "bell curves" (centers) by grouping similar data points together
    /// and placing a center at the middle of each group. It uses an algorithm called k-means clustering,
    /// which iteratively assigns points to the nearest center and then updates the centers based on these assignments.
    /// </para>
    /// </remarks>
    private static bool CanUseDirectHostPath()
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static void CopyMatrixToDouble(Matrix<T> src, double[] dst)
    {
        ReadOnlySpan<T> span = src.AsSpan();
        if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref dst[0]),
                ref Unsafe.As<double, byte>(ref s),
                (uint)(dst.Length * sizeof(double)));
        }
        else
        {
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < dst.Length; i++)
            {
                dst[i] = Unsafe.Add(ref s, i);
            }
        }
    }

    private Matrix<T> SelectCenters(Matrix<T> x)
    {
        int numCenters = Math.Min(_options.NumberOfCenters, x.Rows);
        if (CanUseDirectHostPath() && numCenters > 0 && x.Columns > 0)
        {
            return SelectCentersDirect(x, numCenters);
        }

        // Deterministic k-means++ farthest-point seeding: centers are a pure
        // function of X (no RNG). This is essential for invariants like
        // scaling/translation-equivariance, where two model instances trained
        // on the same X with differently-scaled y must produce predictions
        // that scale linearly with y. Random init breaks that property
        // because two separate models pick different starting centers and
        // converge to different local minima, even though the math says
        // weights = (XᵀX + λI)⁻¹ Xᵀy is linear in y for any *fixed* X-derived
        // feature matrix.
        //
        // Algorithm: first center is x[0]; each subsequent center is the
        // point with the largest min-distance to the centers selected so far
        // (argmax of d²-min over current centers). This is the deterministic
        // farthest-point variant of k-means++ initialization.
        var centers = new Matrix<T>(numCenters, x.Columns);
        centers.SetRow(0, x.GetRow(0));

        if (numCenters > 1)
        {
            // minDistSq[i] = squared distance from x[i] to its closest current center.
            var firstDistance = RegressionEngineOps2.PairwiseDistances(x, centers.GetSubMatrix(0, 0, 1, x.Columns)).GetColumn(0);
            var minDistSq = Engine.Multiply(firstDistance, firstDistance);

            for (int c = 1; c < numCenters; c++)
            {
                // First point with the largest min-distance (a strict > scan keeps the earliest).
                int farthest = Engine.TensorArgMax(minDistSq.AsTensor(), 0).ToArray()[0];
                centers.SetRow(c, x.GetRow(farthest));

                // Update minDistSq with the new center's contribution.
                var distance = RegressionEngineOps2.PairwiseDistances(x, centers.GetSubMatrix(c, 0, 1, x.Columns)).GetColumn(0);
                minDistSq = Engine.Min(minDistSq, Engine.Multiply(distance, distance));
            }
        }

        // Perform K-means clustering. With deterministic init above and
        // deterministic empty-cluster fallback below, the entire SelectCenters
        // path is now a pure function of X.
        const int maxIterations = 100;
        var assignments = new int[x.Rows];

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            // Assign points to nearest center (first nearest on ties, like a strict < scan)
            var distances = RegressionEngineOps2.PairwiseDistances(x, centers);
            var nearest = Engine.TensorArgMin(Tensor<T>.FromMatrix(distances), 1).ToArray();
            bool changed = !nearest.SequenceEqual(assignments);
            assignments = nearest;

            if (!changed)
            {
                break; // Convergence reached
            }

            // Compute new centers: per-cluster means, reseeding any empty cluster
            centers = UpdateCenters(x, assignments, numCenters);
        }

        return centers;
    }

    /// <summary>
    /// One k-means center update: every non-empty cluster becomes the mean of its assigned rows, and
    /// every empty cluster is reseeded with the first row farthest from the means of the other
    /// non-empty clusters (row 0 when there are none).
    /// </summary>
    /// <remarks>
    /// The previous scalar update reseeded empty cluster i while the clusters after i still held
    /// their running sums rather than their means, so the farthest-point distances were measured
    /// against the wrong centers whenever a non-empty cluster followed an empty one.
    /// </remarks>
    internal Matrix<T> UpdateCenters(Matrix<T> x, int[] assignments, int numCenters)
    {
        var xTensor = Tensor<T>.FromMatrix(x);
        var assignmentIndex = new Tensor<int>(assignments, new[] { assignments.Length });
        var sums = Engine.TensorIndexAdd(new Tensor<T>(new[] { numCenters, x.Columns }), 0, assignmentIndex, xTensor);
        var countTensor = Engine.TensorIndexAdd(
            Engine.FillZero<T>(numCenters).AsTensor(), 0, assignmentIndex, Engine.Fill(x.Rows, NumOps.One).AsTensor());
        var nonEmpty = new bool[numCenters];
        foreach (int cluster in Engine.TensorNonzero(countTensor).ToArray())
        {
            nonEmpty[cluster] = true;
        }

        // Means of the non-empty clusters (empty clusters are divided by one and replaced below).
        var safeCounts = Engine.TensorWhere(nonEmpty, countTensor, Engine.TensorOnesLike(countTensor));
        var means = Engine.TensorDivide(
            sums,
            Engine.TensorBroadcastTo(Engine.Reshape(safeCounts, new[] { numCenters, 1 }), new[] { numCenters, x.Columns }))
            .ToMatrix();
        var newCenters = means.Clone();

        for (int i = 0; i < numCenters; i++)
        {
            if (nonEmpty[i])
            {
                continue;
            }

            // Deterministic empty-cluster fallback: reseed with the point farthest from any
            // non-empty center, which mirrors the k-means++ seeding and keeps training a pure
            // function of X.
            var reference = Enumerable.Range(0, numCenters).Where(c => c != i && nonEmpty[c]).ToList();
            int farthest = 0;
            if (reference.Count > 0)
            {
                var toReference = Tensor<T>.FromMatrix(
                    RegressionEngineOps2.PairwiseDistances(x, RegressionEngineOps2.GatherRows(means, reference)));
                var minDistToCenter = Engine.TensorAmin(toReference, new[] { 1 }, keepDims: false);
                farthest = Engine.TensorArgMax(minDistToCenter, 0).ToArray()[0];
            }

            newCenters.SetRow(i, x.GetRow(farthest));
        }

        return newCenters;
    }

    /// <summary>
    /// Computes the RBF features for a matrix of input points.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <returns>A matrix of RBF features, including a bias term.</returns>
    /// <remarks>
    /// <para>
    /// This method computes the RBF features for each input point by calculating the response of each
    /// radial basis function to the input.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method transforms your input data by calculating how close each point is to each center,
    /// then applying the radial basis function (a bell curve) to these distances. The result is a new
    /// representation of your data that captures non-linear relationships.
    /// </para>
    /// </remarks>
    private Matrix<T> SelectCentersDirect(Matrix<T> x, int numCenters)
    {
        int n = x.Rows;
        int d = x.Columns;
        var xData = new double[n * d];
        CopyMatrixToDouble(x, xData);

        var centers = new double[numCenters * d];
        Array.Copy(xData, 0, centers, 0, d);

        if (numCenters > 1)
        {
            var minDistSq = new double[n];
            for (int i = 0; i < n; i++)
            {
                double sum = 0.0;
                int rowOff = i * d;
                for (int j = 0; j < d; j++)
                {
                    double diff = xData[rowOff + j] - centers[j];
                    sum += diff * diff;
                }
                minDistSq[i] = sum;
            }

            for (int c = 1; c < numCenters; c++)
            {
                int farthest = 0;
                double maxDist = minDistSq[0];
                for (int i = 1; i < n; i++)
                {
                    if (minDistSq[i] > maxDist)
                    {
                        maxDist = minDistSq[i];
                        farthest = i;
                    }
                }

                int cOff = c * d;
                Array.Copy(xData, farthest * d, centers, cOff, d);

                for (int i = 0; i < n; i++)
                {
                    double sum = 0.0;
                    int rowOff = i * d;
                    for (int j = 0; j < d; j++)
                    {
                        double diff = xData[rowOff + j] - centers[cOff + j];
                        sum += diff * diff;
                    }
                    if (sum < minDistSq[i])
                    {
                        minDistSq[i] = sum;
                    }
                }
            }
        }

        const int maxIterations = 100;
        var assignments = new int[n];
        var sums = new double[numCenters * d];
        var counts = new int[numCenters];
        var means = new double[numCenters * d];

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            bool changed = false;

            for (int i = 0; i < n; i++)
            {
                int rowOff = i * d;
                int bestC = 0;
                double bestDistSq = double.PositiveInfinity;
                for (int c = 0; c < numCenters; c++)
                {
                    int cOff = c * d;
                    double sum = 0.0;
                    for (int j = 0; j < d; j++)
                    {
                        double diff = xData[rowOff + j] - centers[cOff + j];
                        sum += diff * diff;
                    }
                    if (sum < bestDistSq)
                    {
                        bestDistSq = sum;
                        bestC = c;
                    }
                }

                if (assignments[i] != bestC)
                {
                    assignments[i] = bestC;
                    changed = true;
                }
            }

            if (!changed)
            {
                break;
            }

            Array.Clear(sums, 0, sums.Length);
            Array.Clear(counts, 0, counts.Length);
            for (int i = 0; i < n; i++)
            {
                int c = assignments[i];
                counts[c]++;
                int rowOff = i * d;
                int cOff = c * d;
                for (int j = 0; j < d; j++)
                {
                    sums[cOff + j] += xData[rowOff + j];
                }
            }

            for (int c = 0; c < numCenters; c++)
            {
                int cnt = counts[c];
                int cOff = c * d;
                if (cnt > 0)
                {
                    double inv = 1.0 / cnt;
                    for (int j = 0; j < d; j++)
                    {
                        means[cOff + j] = sums[cOff + j] * inv;
                    }
                }
                else
                {
                    Array.Clear(means, cOff, d);
                }
            }

            Array.Copy(means, centers, means.Length);

            for (int c = 0; c < numCenters; c++)
            {
                if (counts[c] > 0)
                {
                    continue;
                }

                int farthest = 0;
                bool hasRef = false;
                for (int r = 0; r < numCenters; r++)
                {
                    if (r != c && counts[r] > 0)
                    {
                        hasRef = true;
                        break;
                    }
                }

                if (hasRef)
                {
                    double bestMinDistSq = -1.0;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * d;
                        double minToRef = double.PositiveInfinity;
                        for (int r = 0; r < numCenters; r++)
                        {
                            if (r == c || counts[r] == 0)
                            {
                                continue;
                            }

                            int rOff = r * d;
                            double sum = 0.0;
                            for (int j = 0; j < d; j++)
                            {
                                double diff = xData[rowOff + j] - means[rOff + j];
                                sum += diff * diff;
                            }
                            if (sum < minToRef)
                            {
                                minToRef = sum;
                            }
                        }

                        if (minToRef > bestMinDistSq)
                        {
                            bestMinDistSq = minToRef;
                            farthest = i;
                        }
                    }
                }

                Array.Copy(xData, farthest * d, centers, c * d, d);
            }
        }

        var result = new Matrix<T>(numCenters, d);
        Span<T> dstSpan = result.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref dst),
                ref Unsafe.As<double, byte>(ref centers[0]),
                (uint)(centers.Length * sizeof(double)));
        }
        else
        {
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int i = 0; i < centers.Length; i++)
            {
                Unsafe.Add(ref dst, i) = (float)centers[i];
            }
        }

        return result;
    }

    private Matrix<T> ComputeRBFFeatures(Matrix<T> x)
    {
        // Features per row: [1 (bias), x1, ..., xp (linear), rbf1, ..., rbfK]
        int p = x.Columns;
        if (x.Rows == 0)
        {
            return new Matrix<T>(0, _centers.Rows + 1 + p);
        }

        if (CanUseDirectHostPath())
        {
            return ComputeRBFFeaturesDirect(x);
        }

        var bias = Engine.TensorOnesLike(new Tensor<T>(new[] { x.Rows, 1 }));
        var distances = Tensor<T>.FromMatrix(RegressionEngineOps2.PairwiseDistances(x, _centers));
        T gamma = NumOps.FromDouble(_options.Gamma);
        var kernel = Engine.TensorExp(Engine.TensorNegate(
            Engine.TensorMultiplyScalar(Engine.TensorSquare(distances), gamma)));
        return Engine.TensorConcatenate(new[] { bias, Tensor<T>.FromMatrix(x), kernel }, 1).ToMatrix();
    }

    /// <summary>
    /// Computes the RBF features for a single input vector.
    /// </summary>
    /// <param name="x">The input feature vector.</param>
    /// <returns>A vector of RBF features, including a bias term.</returns>
    /// <remarks>
    /// <para>
    /// This method computes the RBF features for a single input point by calculating the response of each
    /// radial basis function to the input.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method transforms a single input example by calculating how close it is to each center,
    /// then applying the radial basis function (a bell curve) to these distances. The first element
    /// is always 1, which serves as a bias term (intercept) in the model.
    /// </para>
    /// </remarks>
    private Matrix<T> ComputeRBFFeaturesDirect(Matrix<T> x)
    {
        int n = x.Rows;
        int p = x.Columns;
        int k = _centers.Rows;
        int outCols = 1 + p + k;
        double negGamma = -_options.Gamma;

        var result = new Matrix<T>(n, outCols);
        ReadOnlySpan<T> xSpan = x.AsSpan();
        ReadOnlySpan<T> cSpan = _centers.AsSpan();
        Span<T> rSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
            ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cSpan));
            ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rSpan));

            for (int i = 0; i < n; i++)
            {
                int xOff = i * p;
                int rOff = i * outCols;
                Unsafe.Add(ref rRef, rOff) = 1.0;
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref rRef, rOff + 1 + j) = Unsafe.Add(ref xRef, xOff + j);
                }

                for (int c = 0; c < k; c++)
                {
                    int cOff = c * p;
                    double distSq = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref xRef, xOff + j) - Unsafe.Add(ref cRef, cOff + j);
                        distSq += diff * diff;
                    }
                    Unsafe.Add(ref rRef, rOff + 1 + p + c) = Math.Exp(negGamma * distSq);
                }
            }
        }
        else
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
            ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cSpan));
            ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rSpan));

            for (int i = 0; i < n; i++)
            {
                int xOff = i * p;
                int rOff = i * outCols;
                Unsafe.Add(ref rRef, rOff) = 1f;
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref rRef, rOff + 1 + j) = Unsafe.Add(ref xRef, xOff + j);
                }

                for (int c = 0; c < k; c++)
                {
                    int cOff = c * p;
                    double distSq = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref xRef, xOff + j) - Unsafe.Add(ref cRef, cOff + j);
                        distSq += diff * diff;
                    }
                    Unsafe.Add(ref rRef, rOff + 1 + p + c) = (float)Math.Exp(negGamma * distSq);
                }
            }
        }

        return result;
    }

    private Vector<T> ComputeRBFFeaturesSingle(Vector<T> x)
    {
        // Features: [1 (bias), x1, x2, ..., xp (linear), rbf1, rbf2, ..., rbfK]
        if (CanUseDirectHostPath())
        {
            int p = x.Length;
            int k = _centers.Rows;
            double negGamma = -_options.Gamma;
            var result = new Vector<T>(1 + p + k);
            ReadOnlySpan<T> xSpan = x.AsSpan();
            ReadOnlySpan<T> cSpan = _centers.AsSpan();
            Span<T> rSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cSpan));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rSpan));
                rRef = 1.0;
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref rRef, 1 + j) = Unsafe.Add(ref xRef, j);
                }
                for (int c = 0; c < k; c++)
                {
                    int cOff = c * p;
                    double distSq = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref xRef, j) - Unsafe.Add(ref cRef, cOff + j);
                        distSq += diff * diff;
                    }
                    Unsafe.Add(ref rRef, 1 + p + c) = Math.Exp(negGamma * distSq);
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cSpan));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rSpan));
                rRef = 1f;
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref rRef, 1 + j) = Unsafe.Add(ref xRef, j);
                }
                for (int c = 0; c < k; c++)
                {
                    int cOff = c * p;
                    double distSq = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref xRef, j) - Unsafe.Add(ref cRef, cOff + j);
                        distSq += diff * diff;
                    }
                    Unsafe.Add(ref rRef, 1 + p + c) = (float)Math.Exp(negGamma * distSq);
                }
            }

            return result;
        }

        return ComputeRBFFeatures(RegressionEngineOps2.AsRowMatrix(x)).GetRow(0);
    }

    /// <summary>
    /// Calculates the Euclidean distance between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The Euclidean distance between the two vectors.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the Euclidean distance (straight-line distance) between two points in the input space.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Euclidean distance is the straight-line distance between two points in space, calculated using the
    /// Pythagorean theorem. This is used to determine how close an input point is to each center.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Solves the least-squares problem for the output weights.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>The least-squares weights vector.</returns>
    /// <remarks>
    /// <para>
    /// The weights are the minimum-norm least-squares solution w = X^+ y, computed from the singular value
    /// decomposition of the design matrix [1, x, rbf features].
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// After transforming the input data using radial basis functions, this method finds the weights that
    /// combine these transformed features with the smallest squared prediction error on the training data.
    /// </para>
    /// </remarks>
    private Vector<T> SolveLinearRegression(Matrix<T> x, Vector<T> y)
    {
        // Least squares on [1, x, rbf features]: the SVD pseudoinverse gives the minimum-norm least-squares solution.
        // This used to damp every singular value with a Tikhonov term of 1e-6 * sigma_max, and replaced the result by
        // a trace-scaled ridge solve whenever the training fit looked "bad" (predictions under 1% of max |y|, or a
        // negative training R^2) -- heuristics that changed which estimator ran depending on the data.
        Vector<T> weights = new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(x).Solve(y);

        // Apply external regularization (if any) on the learned weight vector.
        if (Regularization != null)
        {
            weights = Regularization.Regularize(weights);
        }

        return weights;
    }

    /// <summary>
    /// Creates a new instance of the radial basis function regression model with the same options.
    /// </summary>
    /// <returns>A new instance of the RBF regression model with the same configuration but no trained parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the radial basis function regression model with the same 
    /// configuration options as the current instance, but without copying the trained parameters (centers and weights).
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a fresh copy of the model configuration without 
    /// any learned parameters. It's like getting a blank template with the same settings.
    /// 
    /// Think of it like getting a fresh copy of a form with all the same fields and settings,
    /// but without any of the data filled in. The new model has the same:
    /// - Number of centers
    /// - Gamma parameter (controls how quickly the influence of each center drops off)
    /// - Regularization settings
    /// - Other configuration options
    /// 
    /// But it doesn't have the learned centers or weights from training.
    /// 
    /// This is mainly used internally by the framework when performing operations like
    /// cross-validation or creating ensembles of similar models.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options and regularization
        return new RadialBasisFunctionRegression<T>(_options, Regularization);
    }
}
