namespace AiDotNet.Classification.TimeSeries;

/// <summary>
/// The linear head ROCKET and MiniRocket put on their features: scikit-learn's
/// <c>StandardScaler(with_mean=False)</c> followed by <c>RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))</c>,
/// the pipeline sktime's <c>RocketClassifier</c> and <c>MiniRocketClassifier</c> build.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The targets are +1/-1 indicators (one column for two classes, one per class otherwise), the intercept is
/// fitted without penalty, and the ridge strength is the candidate with the smallest leave-one-out squared error,
/// computed in closed form from one eigendecomposition (scikit-learn's efficient GCV): the hat matrix of the
/// centered problem is <c>H = B diag(f(e, alpha)) B'</c> for an eigenbasis <c>B</c>, plus <c>1/n</c> for the
/// intercept, and the leave-one-out residual is <c>(y_i - yhat_i) / (1 - H_ii)</c>.</para>
/// <para>The fitted parameters are laid out as the per-output coefficients over the raw (unscaled) features,
/// output by output, followed by one intercept per output.</para>
/// </remarks>
internal static class RidgeClassifierCv<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>scikit-learn's zero-scale threshold: a feature whose scale is below 10 machine epsilons keeps scale 1.</summary>
    private const double MachineEpsilon = 2.220446049250313e-16;

    private const double ZeroScale = 10 * MachineEpsilon;

    /// <summary>The candidate ridge strengths: <c>np.logspace(-3, 3, 10)</c>.</summary>
    internal static double[] DefaultAlphas { get; } =
        Enumerable.Range(0, 10).Select(i => Math.Pow(10.0, -3.0 + (6.0 * i / 9.0))).ToArray();

    /// <summary>The number of outputs (target columns) for a class count.</summary>
    internal static int OutputCount(int classCount) => classCount == 2 ? 1 : classCount;

    /// <summary>Fits the scaled, cross-validated ridge classifier and returns its parameter vector.</summary>
    /// <param name="features">The training features, one row per sample.</param>
    /// <param name="labels">The class label of each sample.</param>
    /// <param name="classLabels">The distinct class labels in order; with two classes the last is the positive one.</param>
    /// <param name="alphas">The candidate ridge strengths, in the order ties are broken (first wins).</param>
    internal static Vector<T> Fit(Matrix<T> features, Vector<T> labels, Vector<T> classLabels, IReadOnlyList<double> alphas)
    {
        var engine = AiDotNetEngine.Current;
        int n = features.Rows, p = features.Columns, classes = classLabels.Length;
        int outputs = OutputCount(classes);
        int candidates = alphas.Count;
        var x = new Tensor<T>(new[] { n, p }, features);

        // +1 / -1 targets: the positive (last) class for two classes, one indicator column per class otherwise.
        var targetClasses = outputs == 1
            ? engine.TensorSlice(classLabels.AsTensor(), new[] { classes - 1 }, new[] { 1 })
            : classLabels.AsTensor();
        var matches = engine.TensorEquals(
            engine.TensorBroadcastTo(engine.Reshape(labels.AsTensor(), new[] { n, 1 }), new[] { n, outputs }),
            engine.TensorBroadcastTo(engine.Reshape(targetClasses, new[] { 1, outputs }), new[] { n, outputs }));
        var y = engine.TensorAddScalar(engine.TensorMultiplyScalar(matches, NumOps.FromDouble(2.0)), NumOps.Negate(NumOps.One));

        // StandardScaler(with_mean=False): divide each feature by its population standard deviation. Centering for
        // the unpenalized intercept commutes with the scaling, so the centered scaled features come out directly.
        var featureShape = new[] { n, p };
        var mean = engine.ReduceMean(x, new[] { 0 }, true);
        var centeredRaw = engine.TensorSubtract(x, engine.TensorBroadcastTo(mean, featureShape));
        var variance = engine.ReduceMean(engine.TensorMultiply(centeredRaw, centeredRaw), new[] { 0 }, true);
        var rawScale = engine.TensorSqrt(variance);
        // A feature is constant, and keeps scale one, as scikit-learn's StandardScaler decides it
        // (_is_constant_feature): its variance is within the rounding error of computing it, var <= n eps var +
        // (n mean eps)^2. A constant column of PPVs or maxima comes out of the reductions with a variance of rounding
        // noise, not exactly zero; an absolute cut-off alone let that noise through as a scale near 1e-15, which blew
        // the column up to dominate the ridge fit. At or below ZeroScale is kept as well, not strictly below: in a
        // type that cannot represent ZeroScale (Half rounds it to zero) an exactly constant feature must still get
        // scale one instead of dividing by zero.
        var ones = engine.TensorOnesLike(rawScale);
        var meanError = engine.TensorMultiplyScalar(mean, NumOps.FromDouble(n * MachineEpsilon));
        var varianceBound = engine.TensorAdd(
            engine.TensorMultiplyScalar(variance, NumOps.FromDouble(n * MachineEpsilon)),
            engine.TensorMultiply(meanError, meanError));
        var constant = engine.TensorAdd(
            engine.TensorLessEqual(variance, varianceBound),
            engine.TensorLessEqual(rawScale, engine.TensorMultiplyScalar(ones, NumOps.FromDouble(ZeroScale))));
        var scale = engine.TensorWhere(engine.TensorGreaterThan(constant, NumOps.Zero), ones, rawScale);
        var centered = engine.TensorDivide(centeredRaw, engine.TensorBroadcastTo(scale, featureShape));
        var scaledMean = engine.TensorDivide(mean, scale);
        var yMean = engine.ReduceMean(y, new[] { 0 }, true);
        var yCentered = engine.TensorSubtract(y, engine.TensorBroadcastTo(yMean, new[] { n, outputs }));

        // Eigen route: the Gram matrix (n <= p) or the covariance matrix (n > p), whichever is smaller.
        Tensor<T> basis;        // B: hat matrix H = B diag(fitShrink) B'
        Tensor<T> coefficientBasis;  // C: coefficients W = C diag(coefficientShrink) B' y
        Tensor<T> eigenvalues;
        bool gram = n <= p;
        if (gram)
        {
            // scikit-learn's _RidgeGCV gram mode: K = Xc Xc' + 1 1', whose all-ones direction (the intercept) is an
            // eigenvector of its own, eigenvalue n, that the leave-one-out formula below leaves unpenalized.
            var kernel = engine.TensorAddScalar(engine.TensorMatMul(centered, engine.TensorTranspose(centered)), NumOps.One);
            var (values, vectors) = LinalgDispatch<T>.Eigh(kernel);
            eigenvalues = values;
            basis = vectors;
            coefficientBasis = engine.TensorMatMul(engine.TensorTranspose(centered), vectors);
        }
        else
        {
            var (values, vectors) = LinalgDispatch<T>.Eigh(engine.TensorMatMul(engine.TensorTranspose(centered), centered));
            eigenvalues = values;
            basis = engine.TensorMatMul(centered, vectors);
            coefficientBasis = vectors;
        }

        int m = eigenvalues.Length;
        // The candidates are a fixed table of constants, converted to T once in bulk.
        var alphaValues = new Tensor<double>(alphas.ToArray(), new[] { candidates }).Cast<T>();
        var grid = new[] { m, candidates };
        var lambdaGrid = engine.TensorBroadcastTo(engine.Reshape(eigenvalues, new[] { m, 1 }), grid);
        var inverse = engine.TensorDivide(
            engine.TensorOnesLike(lambdaGrid),
            engine.TensorAdd(lambdaGrid, engine.TensorBroadcastTo(engine.Reshape(alphaValues, new[] { 1, candidates }), grid)));
        var projected = engine.TensorMatMul(engine.TensorTranspose(basis), yCentered);
        var cube = new[] { m, outputs, candidates };
        var sampleCube = new[] { n, outputs, candidates };
        Tensor<T> residual;
        Tensor<T>? interceptMask = null;
        if (gram)
        {
            // Leave-one-out residuals in scikit-learn's dual form (_solve_eigen_gram): with G = K + alpha I and the
            // intercept direction's weight cancelled, c = G^-1 y and the residual is c / diag(G^-1). The primal form
            // (y - H y) / (1 - diag H) divides two near-zero differences once every hat diagonal is close to one, as
            // it is with many more features than rows: for ROCKET on ArrowHead it scored the smallest alpha best
            // (error 37.8 instead of 42.1) and the fit came out nearly unregularized.
            // The intercept direction is the eigenvector at the smallest angle to the all-ones vector.
            var onesRow = engine.TensorTranspose(engine.TensorOnesLike(engine.TensorSlice(yCentered, new[] { 0, 0 }, new[] { n, 1 })));
            var interceptDim = engine.Reshape(FirstArgMaxPerRow(engine.TensorAbs(engine.TensorMatMul(onesRow, basis))), new[] { 1 });
            var positions = engine.TensorArange<T>(0, m, 1);
            interceptMask = engine.Reshape(engine.TensorSubtract(
                engine.TensorOnesLike(eigenvalues),
                engine.TensorEquals(positions, engine.TensorBroadcastTo(engine.TensorTake(positions, interceptDim), new[] { m }))),
                new[] { m, 1 });
            var dual = engine.TensorMultiply(inverse, engine.TensorBroadcastTo(interceptMask, grid));
            var inverseDiagonal = engine.TensorMatMul(engine.TensorMultiply(basis, basis), dual);
            var dualCube = engine.TensorMultiply(
                engine.TensorBroadcastTo(engine.Reshape(dual, new[] { m, 1, candidates }), cube),
                engine.TensorBroadcastTo(engine.Reshape(projected, new[] { m, outputs, 1 }), cube));
            var dualCoefficients = engine.Reshape(
                engine.TensorMatMul(basis, engine.Reshape(dualCube, new[] { m, outputs * candidates })), sampleCube);
            residual = engine.TensorDivide(
                dualCoefficients,
                engine.TensorBroadcastTo(engine.Reshape(inverseDiagonal, new[] { n, 1, candidates }), sampleCube));
        }
        else
        {
            // Leave-one-out residuals for every candidate at once: [n, outputs, candidates].
            var hatDiagonal = engine.TensorAddScalar(
                engine.TensorMatMul(engine.TensorMultiply(basis, basis), inverse), NumOps.FromDouble(1.0 / n));
            var shrunk = engine.TensorMultiply(
                engine.TensorBroadcastTo(engine.Reshape(inverse, new[] { m, 1, candidates }), cube),
                engine.TensorBroadcastTo(engine.Reshape(projected, new[] { m, outputs, 1 }), cube));
            var fitted = engine.Reshape(
                engine.TensorMatMul(basis, engine.Reshape(shrunk, new[] { m, outputs * candidates })), sampleCube);
            residual = engine.TensorDivide(
                engine.TensorSubtract(engine.TensorBroadcastTo(engine.Reshape(yCentered, new[] { n, outputs, 1 }), sampleCube), fitted),
                engine.TensorBroadcastTo(
                    engine.Reshape(engine.TensorSubtract(engine.TensorOnesLike(hatDiagonal), hatDiagonal), new[] { n, 1, candidates }),
                    sampleCube));
        }

        var errors = engine.ReduceSum(engine.TensorMultiply(residual, residual), new[] { 0, 1 }, false);

        // The first candidate with the smallest error (scikit-learn keeps the first best score), found as the first
        // arg-max of the negated errors: robust where a reduced minimum equals none of the errors.
        var best = engine.Reshape(
            FirstArgMaxPerRow(engine.Reshape(engine.TensorNegate(errors), new[] { 1, candidates })), new[] { 1 });
        var bestAlpha = engine.TensorTake(alphaValues, best);

        var coefficientShrink = engine.TensorDivide(
            engine.TensorOnesLike(eigenvalues),
            engine.TensorAdd(eigenvalues, engine.TensorBroadcastTo(bestAlpha, new[] { m })));
        if (interceptMask is not null)
        {
            // The intercept direction carries no coefficient: Xc' 1 = 0 and the centered targets have no 1 component.
            coefficientShrink = engine.TensorMultiply(coefficientShrink, engine.Reshape(interceptMask, new[] { m }));
        }

        var weights = engine.TensorMatMul(
            coefficientBasis,
            engine.TensorMultiply(engine.TensorBroadcastTo(engine.Reshape(coefficientShrink, new[] { m, 1 }), new[] { m, outputs }), projected));

        // Fold the scaling into the coefficients so prediction reads raw features: w_raw = w / scale and
        // b = mean(y) - mean(x / scale) . w.
        var intercepts = engine.TensorSubtract(yMean, engine.TensorMatMul(scaledMean, weights));
        var rawWeights = engine.TensorDivide(
            weights, engine.TensorBroadcastTo(engine.Reshape(scale, new[] { p, 1 }), new[] { p, outputs }));
        var parameters = engine.TensorConcatenate(new[]
        {
            engine.Reshape(engine.TensorTranspose(rawWeights), new[] { outputs * p }),
            engine.Reshape(intercepts, new[] { outputs })
        }, 0);
        return parameters.ToVector();
    }

    /// <summary>
    /// Predicts with a head that was fitted on the time steps themselves. Up to 0.237.1, <c>Train(Matrix, Vector)</c> of
    /// the ROCKET classifiers fitted the head that way, without the convolutional transform, and a model saved by those
    /// versions has nothing else to predict with.
    /// </summary>
    internal static Vector<T> PredictTimeSteps(Tensor<T> sequences, Vector<T> parameters, Vector<T> classLabels, int length)
    {
        int channels = sequences.Shape.Length > 2 ? sequences.Shape[2] : 1;
        if (channels != 1 || sequences.Shape[1] != length)
        {
            throw new ArgumentException(
                $"This model was trained by an earlier version on rows of {length} time steps, without the convolutional transform, " +
                $"and can only predict such rows; the input has {sequences.Shape[1]} time steps and {channels} channel(s). " +
                "Train the model again to use the transform.", nameof(sequences));
        }

        var rows = AiDotNetEngine.Current.Reshape(sequences, new[] { sequences.Shape[0], length }).ToMatrix();
        return Predict(rows, parameters, classLabels, length);
    }

    /// <summary>Predicts class labels with a parameter vector produced by <see cref="Fit"/>.</summary>
    internal static Vector<T> Predict(Matrix<T> features, Vector<T> parameters, Vector<T> classLabels, int featureCount)
    {
        var engine = AiDotNetEngine.Current;
        int n = features.Rows, classes = classLabels.Length;
        int outputs = OutputCount(classes);
        if (features.Columns != featureCount)
        {
            throw new ArgumentException(
                $"Expected {featureCount} features per row, got {features.Columns}.", nameof(features));
        }

        if (parameters.Length != outputs * (featureCount + 1))
        {
            throw new ArgumentException(
                $"Expected {outputs * (featureCount + 1)} parameters, got {parameters.Length}.", nameof(parameters));
        }

        var all = parameters.AsTensor();
        var weights = engine.Reshape(engine.TensorSlice(all, new[] { 0 }, new[] { outputs * featureCount }), new[] { outputs, featureCount });
        var intercepts = engine.Reshape(engine.TensorSlice(all, new[] { outputs * featureCount }, new[] { outputs }), new[] { 1, outputs });
        var scores = engine.TensorAdd(
            engine.TensorMatMul(new Tensor<T>(new[] { n, featureCount }, features), engine.TensorTranspose(weights)),
            engine.TensorBroadcastTo(intercepts, new[] { n, outputs }));

        var labels = classLabels.AsTensor();
        if (outputs == 1)
        {
            // A positive decision value is the last class; zero is the first (scikit-learn's LinearClassifierMixin:
            // scores > 0).
            var positive = engine.TensorGreaterThan(engine.Reshape(scores, new[] { n }), new Tensor<T>(new[] { n }));
            var last = engine.TensorBroadcastTo(engine.TensorSlice(labels, new[] { classes - 1 }, new[] { 1 }), new[] { n });
            var first = engine.TensorBroadcastTo(engine.TensorSlice(labels, new[] { 0 }, new[] { 1 }), new[] { n });
            return engine.TensorWhere(positive, last, first).ToVector();
        }

        return engine.TensorTake(labels, FirstArgMaxPerRow(scores)).ToVector();
    }

    /// <summary>The index of each row's first maximum: the earliest maximal entry carries the largest weight.</summary>
    internal static Tensor<int> FirstArgMaxPerRow(Tensor<T> rows)
    {
        var engine = AiDotNetEngine.Current;
        int count = rows.Shape[0], width = rows.Shape[1];
        var shape = new[] { count, width };

        // The largest value of each row is read back out of the row at an arg-max position, not taken from a
        // reduction: an engine that reduces in a narrower type than T (a device computing in float32 on doubles)
        // returns a maximum equal to none of the row's values, the equality below then matches nothing, and every
        // row came out as the first class.
        var anyLargest = engine.TensorArgMax(rows, 1);
        var flatPositions = engine.TensorAdd(
            engine.TensorMultiplyScalar(engine.TensorArange<int>(0, count), width), engine.Reshape(anyLargest, new[] { count }));
        var largest = engine.TensorGather(engine.Reshape(rows, new[] { count * width }), flatPositions, 0);
        var rowMax = engine.TensorBroadcastTo(engine.Reshape(largest, new[] { count, 1 }), shape);
        return engine.TensorArgMax(engine.TensorMultiply(engine.TensorEquals(rows, rowMax), DescendingWeights(width, count)), 1);
    }

    /// <summary>Rows of (width, width - 1, ..., 1).</summary>
    private static Tensor<T> DescendingWeights(int width, int rows)
    {
        var engine = AiDotNetEngine.Current;
        var descending = engine.TensorAddScalar(
            engine.TensorNegate(engine.TensorArange<T>(0, width, 1)), NumOps.FromDouble(width));
        return engine.TensorBroadcastTo(engine.Reshape(descending, new[] { 1, width }), new[] { rows, width });
    }
}
