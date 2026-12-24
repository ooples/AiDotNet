namespace AiDotNet.Regression;

/// <summary>
/// The parts that principal component and partial least squares regression share: preparing the data, and the regression
/// of the target on the component scores.
/// </summary>
internal static class ComponentRegression
{
    /// <summary>The prepared training data, in double precision whatever the model's number type is.</summary>
    internal sealed class Data
    {
        public Data(Matrix<double> features, Vector<double> target, Vector<double> means, double targetMean, Vector<double> scale)
        {
            Features = features;
            Target = target;
            Means = means;
            TargetMean = targetMean;
            Scale = scale;
        }

        /// <summary>The features, centred, scaled and multiplied by the square root of each row's weight.</summary>
        public Matrix<double> Features { get; }

        /// <summary>The target, centred and multiplied by the square root of each row's weight.</summary>
        public Vector<double> Target { get; }

        /// <summary>What was subtracted from each feature; zeros without an intercept.</summary>
        public Vector<double> Means { get; }

        public double TargetMean { get; }

        /// <summary>What each feature was divided by.</summary>
        public Vector<double> Scale { get; }
    }

    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets.</param>
    /// <param name="options">The model's options.</param>
    /// <param name="scaleFeatures">Whether to divide each feature by its standard deviation.</param>
    /// <param name="weights">Row weights, or null.</param>
    /// <param name="sampleDeviation">Whether the deviation divides by rows - 1 instead of rows.</param>
    /// <param name="model">The model's name for messages.</param>
    public static Data Prepare<T>(
        Matrix<T> x, Vector<T> y, RegressionOptions<T> options, bool scaleFeatures, Vector<T>? weights, bool sampleDeviation, string model)
    {
        if (options.DecompositionMethod is not null)
        {
            throw new NotSupportedException(
                $"{model} cannot use {nameof(options.DecompositionMethod)}: the matrix to factorize only exists once the " +
                "components are known.");
        }

        var (design, target, means, targetMean, rowWeights) = PenalizedLeastSquares.Prepare(x, y, options.UseIntercept, weights);
        var engine = AiDotNetEngine.Current;
        int rows = x.Rows;
        int columns = x.Columns;
        var features = RegressionEngineOps2.FromRowMajor(new Vector<double>(design), rows, columns);
        var scale = engine.Fill(columns, 1.0);
        if (scaleFeatures && columns > 0)
        {
            double total = rowWeights is null ? rows : rowWeights.Sum();
            int used = rowWeights is null ? rows : rowWeights.Count(w => w > 0.0);
            double correction = sampleDeviation && used > 1 ? used / (used - 1.0) : 1.0;
            var squares = engine.ReduceSum(engine.TensorSquare(Tensor<double>.FromMatrix(features)), new[] { 0 }, keepDims: false);
            var deviation = engine.TensorSqrt(engine.TensorMultiplyScalar(squares, correction / total));

            // A constant feature is exactly zero after centring and stays so.
            scale = engine.TensorWhere(engine.TensorEquals(deviation, 0.0), scale.AsTensor(), deviation).ToVector();
            var divisors = engine.TensorBroadcastTo(scale.AsTensor().Reshape(new[] { 1, columns }), new[] { rows, columns });
            features = engine.TensorDivide(Tensor<double>.FromMatrix(features), divisors).ToMatrix();
        }

        return new Data(features, new Vector<double>(target), new Vector<double>(means), targetMean, scale);
    }

    /// <summary>
    /// Regresses the target on the scores of the components, with the penalty on the scores' coefficients.
    /// </summary>
    /// <param name="data">The prepared data.</param>
    /// <param name="directions">One column per component: the prepared features times it are the component's scores.</param>
    /// <param name="scores">The scores, one column per component.</param>
    /// <param name="l1">The weight of the L1 penalty.</param>
    /// <param name="l2">The weight of the squared L2 penalty.</param>
    /// <param name="useIntercept">Whether the model has an intercept.</param>
    /// <returns>The coefficients of the scores, and the fit in the units of the original features.</returns>
    public static (double[] ScoreCoefficients, PenalizedLeastSquaresResult Fit) Regress(
        Data data, Matrix<double> directions, Matrix<double> scores, double l1, double l2, bool useIntercept)
    {
        var engine = AiDotNetEngine.Current;
        if (scores.Columns == 0)
        {
            return (Array.Empty<double>(), new PenalizedLeastSquaresResult(
                new double[data.Scale.Length], useIntercept ? data.TargetMean : 0.0, iterations: 0, converged: true));
        }

        // The scores of different components are orthogonal, so coordinate descent reaches the optimum in one pass.
        var fit = PenalizedLeastSquares.Fit(scores, data.Target, fitIntercept: false, l1, l2, tolerance: 1e-14);
        var coefficients = engine.Divide(
            engine.MatrixVectorMultiply(directions, new Vector<double>(fit.Coefficients)), data.Scale);
        double intercept = useIntercept ? data.TargetMean - engine.DotProduct(coefficients, data.Means) : 0.0;
        return (fit.Coefficients, new PenalizedLeastSquaresResult(
            coefficients.ToArray(), intercept, fit.Iterations, fit.Converged));
    }

    /// <summary>The columns side by side.</summary>
    public static Matrix<double> Stack(IReadOnlyList<Vector<double>> columns, int rows)
        => columns.Count == 0
            ? new Matrix<double>(rows, 0)
            : AiDotNetEngine.Current.TensorConcatenate(
                columns.Select(column => new Tensor<double>(new[] { rows, 1 }, column)).ToArray(), 1).ToMatrix();
}
