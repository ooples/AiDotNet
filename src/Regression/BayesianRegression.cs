using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Bayesian Linear Regression with support for various kernels and uncertainty estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Bayesian Linear Regression extends traditional linear regression by using Bayesian inference to provide
/// a probabilistic model of the regression problem. Instead of point estimates of the model parameters,
/// it computes a full posterior distribution over the parameters, allowing for uncertainty quantification
/// in predictions. The model assumes Gaussian prior distributions on the parameters and Gaussian noise
/// in the observations.
/// </para>
/// <para>
/// This implementation supports various kernel functions for non-linear regression, including:
/// - Linear kernel (standard linear regression)
/// - Radial Basis Function (RBF) kernel
/// - Polynomial kernel
/// - Sigmoid kernel
/// - Laplacian kernel
/// The choice of kernel enables the model to capture different types of relationships between features and targets.
/// </para>
/// <para><b>For Beginners:</b> Bayesian regression is a special type of regression model that not only predicts values
/// but also tells you how confident it is about those predictions.
/// 
/// Think of it this way: If you were to guess someone's weight just by looking at their height, you wouldn't
/// be 100% sure about your guess. You'd have some uncertainty. Bayesian regression captures this uncertainty
/// mathematically.
/// 
/// Key features of Bayesian regression:
/// - It calculates probabilities instead of just point estimates
/// - It can tell you which predictions are more reliable than others
/// - It combines prior knowledge with observed data to make inferences
/// - It can incorporate various "kernels" to model different types of relationships
/// 
/// A "kernel" is like a special lens that transforms how the model sees relationships in your data.
/// For example, some kernels are good at capturing curved relationships, while others might be better
/// for periodic patterns.
/// 
/// Bayesian regression is especially useful when:
/// - You have limited data
/// - You want to know how confident the model is in its predictions
/// - You need to incorporate prior knowledge about the problem
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Bayesian regression model with uncertainty estimation
/// var options = new BayesianRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train the model with Bayesian inference
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BayesianRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (provides posterior distribution)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Pattern Recognition and Machine Learning", "https://www.springer.com/gp/book/9780387310732")]
[CustomSerializationFormat]
public partial class BayesianRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Options specific to Bayesian regression.
    /// </summary>
    private readonly BayesianRegressionOptions<T> _bayesOptions;

    /// <summary>
    /// The covariance matrix of the posterior distribution over model parameters.
    /// </summary>
    [Buffer]
    private Matrix<T> _posteriorCovariance;

    /// <summary>Training features retained as kernel centres for non-linear prediction.</summary>
    [Buffer(Availability = Models.Parameters.ParameterAvailability.Fit)]
    private Matrix<T> _kernelTrainingFeatures = new(0, 0);

    /// <summary>The means of the design's columns, which the posterior covariance is relative to.</summary>
    [Buffer(Availability = Models.Parameters.ParameterAvailability.Fit)]
    private Vector<T> _designMeans = new(0);

    /// <summary>The fitted precisions of the prior and of the noise.</summary>
    [Buffer(Availability = Models.Parameters.ParameterAvailability.Fit)]
    private Vector<T> _precisions = new(0);

    /// <summary>
    /// Initializes a new instance of the <see cref="BayesianRegression{T}"/> class with the specified options.
    /// </summary>
    /// <param name="bayesianOptions">The options for configuring the Bayesian regression algorithm. If null, default options are used.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the Bayesian regression model with the specified options. The prior is the regularization.
    /// The options control parameters such as the prior precision (alpha), noise precision (beta),
    /// kernel type, and kernel-specific parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new Bayesian regression model with specific settings.
    /// 
    /// The options parameter controls important settings like:
    /// - Alpha: The strength of the prior belief that coefficients are small (higher = stronger); estimated by default
    /// - Beta: How little noise the data has (higher = less noise); estimated by default
    /// - KernelType: Specifies what kind of relationship pattern to look for (linear, curved, etc.)
    /// - DecompositionType: Technical setting for how certain matrix operations are performed
    /// 
    /// If you're not sure what values to use, the default options typically provide a good starting point
    /// for many regression problems.
    /// </para>
    /// </remarks>
    public BayesianRegression(BayesianRegressionOptions<T>? bayesianOptions = null)
        : base(bayesianOptions ??= new BayesianRegressionOptions<T>())
    {
        _bayesOptions = bayesianOptions;
        _posteriorCovariance = new Matrix<T>(0, 0);
    }

    /// <summary>
    /// Bayesian regression computes its posterior analytically, so the optimizer must not inject
    /// random starting parameters.
    /// </summary>
    /// <remarks>
    /// This used to be expressed as <c>ParameterCount =&gt; 0</c>, because a zero count makes the
    /// inherited <c>SupportsParameterInitialization</c> return false. That works, but it overloads a
    /// COUNT to carry a CAPABILITY: the model does have parameters — the base getter returns its
    /// coefficients and intercept — so the count contradicted the vector, and anything pairing the
    /// two by length saw a model with parameters it claimed not to have. Saying "no injection"
    /// directly leaves the count free to tell the truth. <c>LinearDiscriminantAnalysis</c> already
    /// used this form.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Trains the Bayesian regression model on the provided input data and target values.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to the input samples.</param>
    /// <remarks>
    /// <para>
    /// This method computes the posterior distribution of the coefficients. The precision of the prior and that of the noise
    /// are estimated from the data by maximizing the evidence, exactly as scikit-learn's <c>BayesianRidge</c> does, unless
    /// <see cref="BayesianRegressionOptions{T}.Alpha"/> or <see cref="BayesianRegressionOptions{T}.Beta"/> fixes them. The
    /// intercept has a flat prior, so shifting all targets shifts all predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions based on your training data.
    ///
    /// It repeats two steps until nothing changes any more:
    /// 1. Find the most likely coefficients, given how noisy the data and how large the coefficients are thought to be
    /// 2. Look at the result and update both of those beliefs
    ///
    /// Unlike regular regression that gives single "best" values for each coefficient,
    /// Bayesian regression captures a distribution of likely values, which allows it to
    /// estimate uncertainty in its predictions.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <summary>
    /// Gets the precision (one over the variance) of the coefficients' prior that the model was fitted with: the estimate, or
    /// <see cref="BayesianRegressionOptions{T}.Alpha"/> when that is set. Null before training.
    /// </summary>
    /// <remarks>
    /// <para>It is <c>lambda_</c> of scikit-learn's <c>BayesianRidge</c>.</para>
    /// <para><b>For Beginners:</b> A large value means the data gave little reason to move the coefficients away from zero.</para>
    /// </remarks>
    public double? PriorPrecision => _precisions.Length == 2 ? NumOps.ToDouble(_precisions[0]) : null;

    /// <summary>
    /// Gets the precision (one over the variance) of the noise in the targets that the model was fitted with: the estimate, or
    /// <see cref="BayesianRegressionOptions{T}.Beta"/> when that is set. Null before training.
    /// </summary>
    /// <remarks>
    /// <para>It is <c>alpha_</c> of scikit-learn's <c>BayesianRidge</c>.</para>
    /// <para><b>For Beginners:</b> One over the square root of this value is the typical distance between a target and the
    /// line.</para>
    /// </remarks>
    public double? NoisePrecision => _precisions.Length == 2 ? NumOps.ToDouble(_precisions[1]) : null;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    /// <remarks>A row of weight 2 counts as two rows with the same values, except in the kernel's centres.</remarks>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        static void Positive(double? value, string name)
        {
            if (value is { } given && !(given > 0 && !double.IsInfinity(given)))
                throw new ArgumentOutOfRangeException(name, given, "A precision must be positive and finite, or null to estimate it.");
        }
        Positive(_bayesOptions.Alpha, nameof(_bayesOptions.Alpha));
        Positive(_bayesOptions.Beta, nameof(_bayesOptions.Beta));
        if (_bayesOptions.MaxIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(_bayesOptions.MaxIterations), _bayesOptions.MaxIterations, "At least one iteration is needed.");
        if (!(_bayesOptions.Tolerance >= 0))
            throw new ArgumentOutOfRangeException(nameof(_bayesOptions.Tolerance), _bayesOptions.Tolerance, "The tolerance cannot be negative.");

        TrainingFeatureCount = x.Columns;
        // Kernel Bayesian regression works in the space of the training rows. Its copy of them is what prediction compares
        // new rows with.
        _kernelTrainingFeatures = _bayesOptions.KernelType == KernelType.Linear ? new Matrix<T>(0, 0) : x.Clone();
        var fit = BayesianLinearFit.Fit(ApplyKernel(x), y, Options.UseIntercept, sampleWeights, _bayesOptions.Alpha, _bayesOptions.Beta,
            _bayesOptions.MaxIterations, _bayesOptions.Tolerance, _bayesOptions.DecompositionType);
        if (!fit.Converged && (_bayesOptions.Alpha is null || _bayesOptions.Beta is null))
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] Warning: BayesianRegression's precisions did not settle in {fit.Iterations} iterations. Raise MaxIterations.");
        }

        Coefficients = new Vector<T>(ConversionsHelper.FromDoubles<T>(fit.Coefficients));
        Intercept = NumOps.FromDouble(fit.Intercept);
        _posteriorCovariance = Tensor<double>.FromMatrix(fit.Covariance).Cast<T>().ToMatrix();
        _designMeans = new Vector<T>(ConversionsHelper.FromDoubles<T>(fit.Means));
        _precisions = new Vector<T>(ConversionsHelper.FromDoubles<T>(new[] { fit.PriorPrecision, fit.NoisePrecision }));
    }

    /// <summary>
    /// Makes predictions on new data using the trained Bayesian regression model.
    /// </summary>
    /// <param name="input">The input features matrix where each row is a sample to predict.</param>
    /// <returns>The predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method performs predictions using the mean of the posterior distribution over the model parameters.
    /// The prediction process consists of the following steps:
    /// 1. Apply the kernel, if there is one
    /// 2. Compute the predicted values using the trained model parameters
    /// </para>
    /// <para><b>For Beginners:</b> This method uses the trained model to make predictions on new data.
    /// 
    /// It applies the same kernel as during training (if any), multiplies by the learned coefficients and adds the
    /// intercept.
    /// 
    /// This method gives you the "expected" or "mean" prediction, without information about uncertainty.
    /// If you want uncertainty estimates as well, use the PredictWithUncertainty method instead.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        Matrix<T> design = CreatePredictionDesign(input);
        return PredictFromDesign(design);
    }

    private Vector<T> PredictFromDesign(Matrix<T> design)
    {
        if (design is Matrix<double> designD && Coefficients is Vector<double> coeffD)
        {
            int n = designD.Rows;
            int d = designD.Columns;
            double intercept = NumOps.ToDouble(Intercept);
            var result = new Vector<double>(n);
            var dSpan = designD.AsSpan();
            var cSpan = coeffD.AsSpan();
            var rSpan = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * d;
                double sum = intercept;
                for (int j = 0; j < d; j++)
                    sum += dSpan[rowOff + j] * cSpan[j];
                rSpan[i] = sum;
            }
            return (Vector<T>)(object)result;
        }

        var predictions = design.Multiply(Coefficients);
        return Engine.Add(predictions, Engine.Fill(predictions.Length, Intercept));
    }

    /// <summary>
    /// Makes predictions with uncertainty estimates on new data using the trained Bayesian regression model.
    /// </summary>
    /// <param name="input">The input features matrix where each row is a sample to predict.</param>
    /// <returns>A tuple containing the mean predictions and their variances.</returns>
    /// <remarks>
    /// <para>
    /// This method performs predictions using the full posterior distribution over the model parameters,
    /// providing both the mean prediction and the variance for each prediction. The variance represents
    /// the uncertainty in the prediction and is composed of two terms:
    /// 1. The uncertainty due to the model parameters (epistemic uncertainty)
    /// 2. The irreducible noise in the data (aleatoric uncertainty)
    /// </para>
    /// <para><b>For Beginners:</b> This method makes predictions AND tells you how confident the model
    /// is about each prediction.
    /// 
    /// For example, if predicting house prices:
    /// - A prediction of "$300,000 ± $10,000" is more confident than
    /// - A prediction of "$300,000 ± $50,000"
    /// 
    /// The method returns two values for each input:
    /// - Mean: The best guess prediction (same as the regular Predict method)
    /// - Variance: A measure of uncertainty or confidence in that prediction
    /// 
    /// This uncertainty comes from two sources:
    /// - Parameter uncertainty: How confident the model is about its learned coefficients
    /// - Noise uncertainty: The inherent randomness in the data that can't be explained
    /// 
    /// Having uncertainty estimates is extremely valuable for decision-making,
    /// risk assessment, and understanding when to trust or question the model's predictions.
    /// </para>
    /// </remarks>
    public (Vector<T> Mean, Vector<T> Variance) PredictWithUncertainty(Matrix<T> input)
    {
        if (_precisions.Length != 2)
        {
            return _posteriorCovariance.Rows > 0
                ? PredictReleasedWithUncertainty(input)
                : throw new InvalidOperationException("The model has no fitted uncertainty. Train it first.");
        }

        Matrix<T> designMatrix = CreatePredictionDesign(input);

        // Fast path for double: computes mean and variance in a single pass over the design matrix,
        // avoiding double kernel evaluation and intermediate [N, D] tensor allocations.
        if (designMatrix is Matrix<double> designD
            && Coefficients is Vector<double> coeffD
            && _designMeans is Vector<double> meansD
            && _posteriorCovariance is Matrix<double> covD)
        {
            int n = designD.Rows;
            int d = designD.Columns;
            double intercept = NumOps.ToDouble(Intercept);
            double invNoise = 1.0 / NumOps.ToDouble(_precisions[1]);

            var meanVec = new Vector<double>(n);
            var varVec = new Vector<double>(n);
            if (n > 0)
            {
                var dSpan = designD.AsSpan();
                var cSpan = coeffD.AsSpan();
                var mSpan = meansD.AsSpan();
                var covSpan = covD.AsSpan();
                var meanOut = meanVec.AsWritableSpan();
                var varOut = varVec.AsWritableSpan();

                double[]? rented = d > 256 ? System.Buffers.ArrayPool<double>.Shared.Rent(d) : null;
                Span<double> centered = rented is not null ? rented.AsSpan(0, d) : stackalloc double[d];
                try
                {
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * d;
                        double pred = intercept;
                        for (int j = 0; j < d; j++)
                        {
                            double xij = dSpan[rowOff + j];
                            pred += xij * cSpan[j];
                            centered[j] = xij - mSpan[j];
                        }
                        meanOut[i] = pred;

                        double quad = 0.0;
                        for (int r = 0; r < d; r++)
                        {
                            double cr = centered[r];
                            int covRow = r * d;
                            double rowDot = 0.0;
                            for (int c = 0; c < d; c++)
                                rowDot += covSpan[covRow + c] * centered[c];
                            quad += cr * rowDot;
                        }
                        varOut[i] = quad + invNoise;
                    }
                }
                finally
                {
                    if (rented is not null)
                        System.Buffers.ArrayPool<double>.Shared.Return(rented);
                }
            }

            return ((Vector<T>)(object)meanVec, (Vector<T>)(object)varVec);
        }

        var mean = PredictFromDesign(designMatrix);

        // variance_i = (x_i - m)' Sigma (x_i - m) + 1/noise, for every row at once: rowSum((X * Sigma) .* X)
        var engine = Engine;
        var design = Tensor<T>.FromMatrix(designMatrix);
        var centred = engine.TensorSubtract(design, engine.TensorBroadcastTo(
            engine.Reshape(Tensor<T>.FromVector(_designMeans), new[] { 1, _designMeans.Length }), new[] { design.Shape[0], design.Shape[1] }));
        var spread = engine.MatrixMultiply(centred.ToMatrix(), _posteriorCovariance);
        var quadratic = engine.ReduceSum(
            engine.TensorMultiply(Tensor<T>.FromMatrix(spread), centred), new[] { 1 }, keepDims: false).ToVector();
        var variance = engine.Add(quadratic, engine.Fill(quadratic.Length, NumOps.Divide(NumOps.One, _precisions[1])));

        return (mean, variance);
    }

    // The releases up to 0.237.1 put the intercept under the prior: its column comes first in their covariance, which is not
    // centred, and the noise precision is the option's, 1 by default.
    private (Vector<T> Mean, Vector<T> Variance) PredictReleasedWithUncertainty(Matrix<T> input)
    {
        var design = CreatePredictionDesign(input);
        if (_posteriorCovariance.Rows == design.Columns + 1) design = design.AddConstantColumn(NumOps.One);
        var quadratic = Engine.ReduceSum(
            Engine.TensorMultiply(
                Tensor<T>.FromMatrix(Engine.MatrixMultiply(design, _posteriorCovariance)), Tensor<T>.FromMatrix(design)),
            new[] { 1 }, keepDims: false).ToVector();
        double noise = _bayesOptions.Beta ?? 1.0;
        return (Predict(input), Engine.Add(quadratic, Engine.Fill(quadratic.Length, NumOps.FromDouble(1.0 / noise))));
    }

    private Matrix<T> CreatePredictionDesign(Matrix<T> input)
    {
        if (input.Columns != TrainingFeatureCount)
        {
            throw new ArgumentException(
                $"Prediction input has {input.Columns} features; expected {TrainingFeatureCount}.",
                nameof(input));
        }

        if (_bayesOptions.KernelType == KernelType.Linear)
        {
            return input;
        }
        if (_kernelTrainingFeatures.Rows == 0)
        {
            throw new InvalidOperationException(
                "The non-linear Bayesian model has no fitted kernel centres. Train or deserialize it first.");
        }

        return ApplyCrossKernel(input, _kernelTrainingFeatures);
    }

    /// <summary>
    /// Applies the selected kernel transformation to the input matrix.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>The transformed features matrix.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the kernel transformation specified in the options to the input features matrix.
    /// Kernel transformations enable non-linear regression by implicitly mapping the features to a higher-dimensional space.
    /// The method dispatches to the appropriate specific kernel implementation based on the selected kernel type.
    /// </para>
    /// <para><b>For Beginners:</b> This method transforms your input data according to the selected kernel.
    /// 
    /// A kernel is like a special lens that transforms how the model sees relationships in your data.
    /// Different kernels are good for different types of patterns:
    /// - Linear: Good for simple straight-line relationships
    /// - RBF (Radial Basis Function): Good for smooth, curved relationships
    /// - Polynomial: Good for relationships with curves and interactions
    /// - Sigmoid: Creates S-shaped patterns
    /// - Laplacian: Similar to RBF but handles outliers better
    /// 
    /// This transformation allows the model to capture complex relationships that couldn't be
    /// represented with a simple linear equation.
    /// </para>
    /// </remarks>
    private Matrix<T> ApplyKernel(Matrix<T> input)
    {
        return _bayesOptions.KernelType == KernelType.Linear
            ? input
            : ApplyCrossKernel(input, input);
    }

    /// <summary>Computes K(left, right) for prediction against the fitted kernel centres.</summary>
    private Matrix<T> ApplyCrossKernel(Matrix<T> left, Matrix<T> right)
    {
        if (left.Columns != right.Columns)
        {
            throw new ArgumentException("Kernel operands must have the same feature count.");
        }

        if (left.Rows == 0 || right.Rows == 0)
        {
            return new Matrix<T>(left.Rows, right.Rows);
        }

        var engine = Engine;
        Tensor<T> gram = _bayesOptions.KernelType switch
        {
            // exp(-gamma * ||a - b||^2)
            KernelType.RBF => engine.TensorExp(engine.TensorMultiplyScalar(
                Tensor<T>.FromMatrix(RegressionEngineOps.PairwiseDistanceSums(left, right, absolute: false)),
                NumOps.Negate(NumOps.FromDouble(_bayesOptions.Gamma)))),
            // (gamma * a.b + coef0)^degree
            KernelType.Polynomial => engine.TensorPower(
                engine.TensorAddScalar(
                    engine.TensorMultiplyScalar(RegressionEngineOps.CrossDotProducts(left, right), NumOps.FromDouble(_bayesOptions.Gamma)),
                    NumOps.FromDouble(_bayesOptions.Coef0)),
                NumOps.FromDouble(_bayesOptions.PolynomialDegree)),
            // tanh(gamma * a.b + coef0)
            KernelType.Sigmoid => engine.TensorTanh(
                engine.TensorAddScalar(
                    engine.TensorMultiplyScalar(RegressionEngineOps.CrossDotProducts(left, right), NumOps.FromDouble(_bayesOptions.Gamma)),
                    NumOps.FromDouble(_bayesOptions.Coef0))),
            // exp(-gamma * ||a - b||_1)
            KernelType.Laplacian => engine.TensorExp(engine.TensorMultiplyScalar(
                Tensor<T>.FromMatrix(RegressionEngineOps.PairwiseDistanceSums(left, right, absolute: true)),
                NumOps.Negate(NumOps.FromDouble(_bayesOptions.LaplacianGamma)))),
            _ => throw new ArgumentException(
                $"Unsupported cross-kernel type: {_bayesOptions.KernelType}"),
        };

        return gram.ToMatrix();
    }


    /// <inheritdoc />
    public override byte[] Serialize()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        byte[] baseData = base.Serialize();
        writer.Write(baseData.Length);
        writer.Write(baseData);
        WriteMatrix(writer, _posteriorCovariance);
        WriteMatrix(writer, _kernelTrainingFeatures);
        writer.Write(TrainingFeatureCount);
        return stream.ToArray();
    }

    /// <inheritdoc />
    public override void Deserialize(byte[] modelData)
    {
        using var stream = new MemoryStream(modelData);
        using var reader = new BinaryReader(stream);
        int baseLength = reader.ReadInt32();
        if (baseLength < 0 || baseLength > stream.Length - stream.Position)
            throw new InvalidDataException("Invalid Bayesian regression base-state length.");
        // Files of earlier versions lack these two, and an earlier fit of this object must not stand in for them.
        _designMeans = new Vector<T>(0);
        _precisions = new Vector<T>(0);
        base.Deserialize(reader.ReadBytes(baseLength));
        _posteriorCovariance = ReadMatrix(reader);
        _kernelTrainingFeatures = ReadMatrix(reader);
        TrainingFeatureCount = reader.ReadInt32();
    }

    private void WriteMatrix(BinaryWriter writer, Matrix<T> matrix)
    {
        writer.Write(matrix.Rows);
        writer.Write(matrix.Columns);
        foreach (double value in ConversionsHelper.ToDoubles<T>(matrix.AsSpan())) writer.Write(value);
    }

    private Matrix<T> ReadMatrix(BinaryReader reader)
    {
        int rows = reader.ReadInt32();
        int columns = reader.ReadInt32();
        if (rows < 0 || columns < 0) throw new InvalidDataException("Invalid Bayesian matrix shape.");

        long elementCount;
        long requiredBytes;
        try
        {
            elementCount = checked((long)rows * columns);
            requiredBytes = checked(elementCount * sizeof(double));
        }
        catch (OverflowException exception)
        {
            throw new InvalidDataException("The Bayesian matrix shape is too large.", exception);
        }

        Stream stream = reader.BaseStream;
        if (!stream.CanSeek || requiredBytes > stream.Length - stream.Position)
        {
            throw new InvalidDataException(
                $"The Bayesian matrix payload is truncated: shape {rows}x{columns} requires {requiredBytes} bytes.");
        }

        var values = new double[elementCount];
        for (long i = 0; i < elementCount; i++) values[i] = reader.ReadDouble();
        return RegressionEngineOps2.FromRowMajor(new Vector<T>(ConversionsHelper.FromDoubles<T>(values)), rows, columns);
    }

}
