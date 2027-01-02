using AiDotNet.Attributes;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a multilayer perceptron (neural network) for regression problems.
/// </summary>
/// <remarks>
/// <para>
/// The MultilayerPerceptronRegression is a neural network-based regression model that can capture complex non-linear
/// relationships between features and the target variable. It consists of an input layer, one or more hidden layers,
/// and an output layer, with each layer connected by weights and biases. The model learns by adjusting these weights
/// and biases through a process called backpropagation, minimizing the prediction error.
/// </para>
/// <para><b>For Beginners:</b> A multilayer perceptron is like a digital brain that can learn complex patterns.
/// 
/// Think of it as a system of interconnected layers:
/// - The input layer receives your data (like house features if predicting house prices)
/// - The hidden layers process this information through a series of mathematical transformations
/// - The output layer produces the final prediction (like the predicted house price)
/// 
/// Each connection between neurons has a "weight" (importance) that gets adjusted as the network learns.
/// For example, the network might learn that square footage has a bigger impact on house prices than
/// the age of the house, so it assigns a larger weight to that feature.
/// 
/// The network improves by comparing its predictions to actual values and adjusting the weights
/// to reduce the difference between them.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a multilayer perceptron neural network for regression
/// var options = new MultilayerPerceptronOptions&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with backpropagation through hidden layers
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MultilayerPerceptronRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Learning Internal Representations by Error Propagation", "https://doi.org/10.21236/ADA164453")]
public partial class MultilayerPerceptronRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// The configuration options for the multilayer perceptron.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the architecture and training behavior of the neural network, including the number and size
    /// of layers, activation functions, learning rate, batch size, and convergence criteria.
    /// </para>
    /// <para><b>For Beginners:</b> These are the settings that control how the neural network is built and trained.
    /// 
    /// Key settings include:
    /// - Layer sizes: how many "neurons" are in each layer of the network
    /// - Activation functions: mathematical operations that introduce non-linearity
    /// - Learning rate: how quickly the model updates its understanding
    /// - Batch size: how many examples the model looks at before updating
    /// - Max epochs: maximum number of complete passes through the training data
    /// 
    /// These settings are like the knobs on a complex machine that you can adjust
    /// to get better performance for your specific problem.
    /// </para>
    /// </remarks>
    private readonly MultilayerPerceptronOptions<T, Matrix<T>, Vector<T>> _options;

    /// <summary>
    /// The weights connecting the layers of the neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each matrix in this list represents the weights connecting two adjacent layers in the network. The element at
    /// position (i,j) in a weight matrix represents the weight of the connection from the j-th neuron in the
    /// previous layer to the i-th neuron in the current layer.
    /// </para>
    /// <para><b>For Beginners:</b> These are the "importance values" for connections between neurons.
    /// 
    /// Weights determine:
    /// - How strongly each input affects each output
    /// - What patterns the network has learned
    /// - How information flows through the network
    /// 
    /// Think of weights like the strength of relationships. A high weight means "this input strongly
    /// affects this output," while a weight near zero means "this input doesn't matter much
    /// for this output."
    /// </para>
    /// </remarks>
    private readonly List<Matrix<T>> _weights;

    /// <summary>
    /// The bias values for each layer of the neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each vector in this list represents the bias values for a layer in the network. Biases allow the neural network
    /// to shift the activation function, enabling it to fit the data better by adjusting the threshold for neuron activation.
    /// </para>
    /// <para><b>For Beginners:</b> These are like "baseline values" added to each neuron's calculation.
    /// 
    /// Biases help by:
    /// - Shifting the activation threshold up or down
    /// - Allowing neurons to produce meaningful outputs even when inputs are zero
    /// - Giving the network more flexibility in learning patterns
    /// 
    /// Think of biases like the "default tendency" of a neuron. With no input, the bias determines
    /// whether the neuron tends to fire or remain inactive.
    /// </para>
    /// </remarks>
    private readonly List<Vector<T>> _biases;

    /// <summary>
    /// The optimization algorithm used to update the weights and biases during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The optimizer determines how the weights and biases are updated based on the calculated gradients during training.
    /// Different optimizers can lead to faster convergence or better final performance depending on the problem.
    /// </para>
    /// <para><b>For Beginners:</b> This is the strategy used to adjust the network's weights and biases during learning.
    /// 
    /// The optimizer:
    /// - Determines how quickly and in what direction weights change
    /// - Can adapt the learning speed based on past updates
    /// - Helps navigate complex error landscapes to find better solutions
    /// 
    /// It's like having a smart coach that adjusts your training routine based on your progress,
    /// instead of following a fixed plan regardless of results.
    /// </para>
    /// </remarks>
    private IOptimizer<T, Matrix<T>, Vector<T>> _optimizer;

    /// <summary>
    /// Initializes a new instance of the <see cref="MultilayerPerceptronRegression{T}"/> class with optional custom options and regularization.
    /// </summary>
    /// <param name="options">Custom options for the neural network. If null, default options are used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization is applied.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new neural network with the specified options and regularization. If no options are provided,
    /// default values are used. The network structure (weights and biases) is initialized based on the layer sizes specified
    /// in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new neural network with your chosen settings.
    /// 
    /// When creating a neural network:
    /// - You can provide custom settings (options) or use the defaults
    /// - You can add regularization, which helps prevent the model from memorizing the training data
    /// - The network is initialized with random weights, scaled to appropriate values
    /// 
    /// This is like setting up a new brain with the right number of connections, ready to learn
    /// but not yet trained on any data.
    /// </para>
    /// </remarks>
    public MultilayerPerceptronRegression(MultilayerPerceptronOptions<T, Matrix<T>, Vector<T>>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new MultilayerPerceptronOptions<T, Matrix<T>, Vector<T>>(), regularization)
    {
        _olsIntercept = NumOps.Zero;
        _options = options;
        _optimizer = _options.Optimizer ?? new AdamOptimizer<T, Matrix<T>, Vector<T>>(this, new AdamOptimizerOptions<T, Matrix<T>, Vector<T>>
        {
            // The documented LearningRate is the step size of the default Adam optimizer.
            InitialLearningRate = _options.LearningRate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            // Like scikit-learn's MLPRegressor, which doesn't clip gradients.
            EnableGradientClipping = false
        });
        _weights = new List<Matrix<T>>();
        _biases = new List<Vector<T>>();

        InitializeNetwork();
    }

    /// <summary>
    /// Initializes the neural network structure with random weights.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates and initializes the weights and biases for each layer in the neural network. It uses Xavier/Glorot
    /// initialization to set the initial weights to appropriate values that prevent vanishing or exploding gradients during training.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the initial "brain wiring" of the neural network.
    /// 
    /// During initialization:
    /// - Random values are assigned to all weights and biases
    /// - These values are scaled based on the layer sizes (Xavier/Glorot initialization)
    /// - This scaling helps the network train more effectively
    /// 
    /// The initial random values give the network a starting point from which to learn.
    /// The special scaling prevents signals from becoming too large or too small as they
    /// pass through multiple layers, which would make learning difficult.
    /// </para>
    /// </remarks>
    private void InitializeNetwork()
    {
        for (int i = 0; i < _options.LayerSizes.Count - 1; i++)
        {
            int inputSize = _options.LayerSizes[i];
            int outputSize = _options.LayerSizes[i + 1];

            // Seeded from the options rather than from the clock. Two networks built with the same
            // options must train to the same weights, or nothing downstream - a clone, a
            // reproduction of a reported result, a regression test - can be relied upon.
            // A FIXED fallback, not a clock or a string hash: .NET randomizes string hash codes per
            // process, so using one made two runs of the same program disagree. Set Options.Seed to
            // choose a different initialization deliberately.
            const int defaultSeed = 20250817;

            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? defaultSeed) + i);

            // Xavier/Glorot uniform initialization (Glorot and Bengio 2010): U(-b, b) with b = sqrt(6 / (in + out)),
            // for the weights and the biases alike (scikit-learn's MLP). This used to draw U(-0.5, 0.5) and scale
            // the weights by sqrt(2 / (in + out)), a bound sqrt(12) times too small, and left the biases unscaled.
            double bound = Math.Sqrt(6.0 / (inputSize + outputSize));
            Matrix<T> weight = new Matrix<T>(outputSize, inputSize);
            Vector<T> bias = new Vector<T>(outputSize);

            for (int r = 0; r < outputSize; r++)
            {
                for (int c = 0; c < inputSize; c++)
                {
                    weight[r, c] = NumOps.FromDouble(bound * (2.0 * random.NextDouble() - 1.0));
                }

                bias[r] = NumOps.FromDouble(bound * (2.0 * random.NextDouble() - 1.0));
            }

            _weights.Add(weight);
            _biases.Add(bias);
        }
    }

    /// <summary>
    /// Trains the neural network using the provided features and target values.
    /// </summary>
    /// <param name="X">The feature matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target vector containing the values to predict.</param>
    /// <exception cref="ArgumentException">Thrown when the input feature size does not match the first layer size.</exception>
    /// <remarks>
    /// <para>
    /// This method trains the neural network using mini-batch gradient descent. It iteratively processes batches of the
    /// training data, computes the gradients of the loss with respect to the weights and biases, and updates the model
    /// parameters accordingly. Training continues until the maximum number of epochs is reached or the loss falls below
    /// the specified tolerance.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the network learns from your data.
    /// 
    /// During training:
    /// 1. The data is divided into small batches
    /// 2. For each batch:
    ///    - The network makes predictions
    ///    - The error between predictions and actual values is calculated
    ///    - The weights and biases are adjusted to reduce this error
    /// 3. This process repeats for multiple passes (epochs) through the data
    /// 4. Training stops when the error gets small enough or after a maximum number of epochs
    /// 
    /// It's like learning a skill through repeated practice and feedback, gradually
    /// improving performance by adjusting your approach based on the results.
    /// </para>
    /// </remarks>
    /// <summary>MLP uses OLS — no optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    private protected override bool HasCustomParameters => true;

    /// <inheritdoc />
    private protected override void VisitParameters(RegressionParameterVisitor<T> visitor)
    {
        if (_useOLS && _olsCoefficients is not null)
        {
            visitor.Vector(_olsCoefficients);
            visitor.Scalar(ref _olsIntercept);
            return;
        }

        visitor.Matrices(_weights);
        visitor.Vectors(_biases);
    }

    /// <inheritdoc />
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (_useOLS && _olsCoefficients is not null)
            return Enumerable.Range(0, _olsCoefficients.Length);

        // Every input feeds the first hidden layer, and there is no sparsity mechanism anywhere in
        // the network, so every feature a trained perceptron was given is active. The base
        // implementation looks for non-zero entries in a linear coefficient vector this model does
        // not have, and therefore reported that a trained network used no features at all.
        return _trainedFeatureCount > 0
            ? Enumerable.Range(0, _trainedFeatureCount)
            : Enumerable.Empty<int>();
    }

    private bool _useOLS;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _olsCoefficients;
    private int _trainedFeatureCount;

    /// <summary>Mean of the training response, used to standardize it during training.</summary>
    /// <remarks>
    /// Zero and one until Train runs, so an untrained network's inverse transform is the identity
    /// rather than a null dereference.
    /// </remarks>
    private T _targetMean = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>
    /// Standard deviation of the training response, or one when the response is constant.
    /// </summary>
    private T _targetScale = MathHelper.GetNumericOperations<T>().One;

    /// <summary>
    /// Per-feature mean of the training inputs; empty until Train runs (no input transform).
    /// </summary>
    private Vector<T> _featureMean = new Vector<T>(0);

    /// <summary>
    /// Per-feature standard deviation of the training inputs, one for a constant feature.
    /// </summary>
    private Vector<T> _featureScale = new Vector<T>(0);

    /// <summary>
    /// Applies the training inputs' standardization, or returns the input unchanged before training.
    /// </summary>
    private Matrix<T> StandardizeFeatures(Matrix<T> X)
    {
        if (_featureMean.Length == 0 || _featureMean.Length != X.Columns || X.Rows == 0)
        {
            return X;
        }

        var shape = new[] { X.Rows, X.Columns };
        var row = new[] { 1, X.Columns };
        var mean = Engine.TensorBroadcastTo(new Tensor<T>(row, _featureMean), shape);
        var scale = Engine.TensorBroadcastTo(new Tensor<T>(row, _featureScale), shape);
        return Engine.TensorDivide(Engine.TensorSubtract(Tensor<T>.FromMatrix(X), mean), scale).ToMatrix();
    }


    private T _olsIntercept;



    /// <inheritdoc />
    public override void Train(Matrix<T> X, Vector<T> y)
    {
        RegressionTrainingRows.Validate(X, y);

        // This method previously fitted ORDINARY LEAST SQUARES and returned immediately —
        // `_useOLS = true` was set unconditionally, making the entire perceptron training path
        // below unreachable. A caller asking for a multilayer perceptron received a linear
        // least-squares fit, with none of the hidden layers or activations doing anything. The
        // network now trains.
        //
        // `_useOLS` is retained (always false for newly trained models) purely so that models
        // serialized before this fix still deserialize and predict through their stored OLS
        // coefficients rather than silently changing behaviour on load.
        _useOLS = false;

        int numSamples = X.Rows;
        int numFeatures = X.Columns;

        bool trainedBefore = _trainedFeatureCount > 0;
        _trainedFeatureCount = numFeatures;

        // Standardize the response. A network initialized with small random weights has to grow
        // them a long way to reach a target of 1000, and within a fixed epoch budget it does not
        // arrive - measured, scaling every target by 100 scaled the predictions by 5.16. Training
        // on a centered, unit-scale response removes the problem entirely, and inverting the
        // transform at prediction time restores the caller's units.
        _targetMean = y.Mean();
        _targetScale = StatisticsHelper<T>.CalculateStandardDeviation(y);

        double scaleValue = NumOps.ToDouble(_targetScale);
        if (double.IsNaN(scaleValue) || double.IsInfinity(scaleValue) || scaleValue == 0.0)
        {
            // A constant response is a valid problem: its standardized form is all zeros and the
            // mean becomes the whole prediction.
            _targetScale = NumOps.One;
        }

        y = Engine.Divide(Engine.Subtract(y, Engine.Fill(y.Length, _targetMean)), _targetScale);

        // Standardize each feature as well. With raw inputs (the model-family data spans [0, 10]) the
        // default Adam step of 0.001 left ReLU units saturated and under-fit, learning a negative effect for
        // a feature whose true coefficient is +2. Predict applies the same transform.
        var features = Tensor<T>.FromMatrix(X);
        var featureMean = Engine.ReduceMean(features, new[] { 0 }, keepDims: true);
        var centered = Engine.TensorSubtract(features, Engine.TensorBroadcastTo(featureMean, features.Shape.ToArray()));
        var featureScale = Engine.TensorSqrt(Engine.ReduceMean(Engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: true));
        featureScale = Engine.TensorAdd(featureScale, Engine.TensorEquals(featureScale, NumOps.Zero));
        _featureMean = featureMean.ToVector();
        _featureScale = featureScale.ToVector();
        X = StandardizeFeatures(X);

        // Training goes on from the weights a fit or a file left, because AiModelResult.FineTune and Adapt call Train again
        // and again. The optimizer's moments start over at every call, as in scikit-learn's MLPRegressor with
        // warm_start=True, so a model, its copy and its loaded file learn the same from the same rows.
        if (trainedBefore)
        {
            _optimizer.Reset();
            // Files written before list settings were saved do not name the layer sizes; the weights they hold do.
            if (_weights.Count > 0) _options.LayerSizes = [_weights[0].Columns, .. _weights.Select(weight => weight.Rows)];
        }

        if (_options.LayerSizes[0] != numFeatures)
        {
            // Auto-adjust first layer to match input dimensions
            _options.LayerSizes[0] = numFeatures;
            _weights.Clear();
            _biases.Clear();
            InitializeNetwork();
        }

        var flat = FlatGradients(X, y);
        for (int epoch = 0; epoch < _options.MaxEpochs; epoch++)
        {
            var batchLosses = new List<T>();

            // Mini-batch gradient descent
            for (int i = 0; i < numSamples; i += _options.BatchSize)
            {
                BuildCancellation.ThrowIfRequested();
                int batchSize = Math.Min(_options.BatchSize, numSamples - i);
                (T batchLoss, List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients) = flat is null
                    ? ComputeGradients(X.GetRowRange(i, batchSize), y.GetSubVector(i, batchSize))
                    : ComputeGradientsFlat(flat, i, batchSize);
                UpdateParameters(weightGradients, biasGradients, batchSize);

                batchLosses.Add(batchLoss);
            }

            bool converged = IsBelowTolerance(batchLosses, numSamples, out T averageLoss);

            if (_options.Verbose && epoch % 100 == 0)
            {
                Console.WriteLine($"Epoch {epoch}, Average Loss: {averageLoss}");
            }

            if (converged)
            {
                if (_options.Verbose)
                {
                    Console.WriteLine($"Converged at epoch {epoch}");
                }
                break;
            }
        }
    }

    // The usual network (rectified or linear layers, one output, squared error, in double) needs no tensors and no tape.
    private PerceptronGradients? FlatGradients(Matrix<T> x, Vector<T> y)
    {
        object? hidden = (object?)_options.HiddenVectorActivation ?? _options.HiddenActivation;
        object? output = (object?)_options.OutputVectorActivation ?? _options.OutputActivation;
        bool Rectified(object? activation) => activation?.GetType() == typeof(ReLUActivation<T>);
        bool Known(object? activation) => activation is null || Rectified(activation) || activation.GetType() == typeof(IdentityActivation<T>);
        if (typeof(T) != typeof(double) || x.Rows == 0 || x.Columns == 0 || _weights[_weights.Count - 1].Rows != 1 || !Known(hidden) || !Known(output)
            || (_options.LossFunction is not null && _options.LossFunction.GetType() != typeof(MeanSquaredErrorLoss<T>))
            || AiDotNetEngine.Current is DirectGpuTensorEngine)
        {
            return null;
        }

        return new PerceptronGradients(
            Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray(), Tensor<T>.FromVector(y).Contiguous().Cast<double>().ToArray(),
            Rectified(hidden), Rectified(output), _options.LossFunction is null ? 1 : 2);
    }

    private (T loss, List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients) ComputeGradientsFlat(
        PerceptronGradients flat, int start, int rows)
    {
        var weightGradients = _weights.ConvertAll(weight => new Matrix<T>(weight.Rows, weight.Columns));
        var biasGradients = _biases.ConvertAll(bias => new Vector<T>(bias.Length));
        double loss = flat.Compute(start, rows, (List<Matrix<double>>)(object)_weights, (List<Vector<double>>)(object)_biases,
            (List<Matrix<double>>)(object)weightGradients, (List<Vector<double>>)(object)biasGradients);
        return (NumOps.FromDouble(loss), weightGradients, biasGradients);
    }

    /// <summary>
    /// Averages the epoch's batch losses over the sample count and reports whether the result is
    /// below the convergence tolerance.
    /// </summary>
    private bool IsBelowTolerance(List<T> batchLosses, int numSamples, out T averageLoss)
    {
        T totalLoss = batchLosses.Count == 0 ? NumOps.Zero : Engine.Sum(new Vector<T>(batchLosses));
        averageLoss = NumOps.Divide(totalLoss, NumOps.FromDouble(numSamples));
        return NumOps.LessThan(averageLoss, NumOps.FromDouble(_options.Tolerance));
    }

    /// <summary>
    /// Computes the gradients of the loss with respect to the weights and biases.
    /// </summary>
    /// <param name="X">The batch feature matrix.</param>
    /// <param name="y">The batch target vector.</param>
    /// <returns>A tuple containing the batch loss, weight gradients, and bias gradients.</returns>
    /// <remarks>
    /// <para>
    /// This method performs a forward pass to compute the predictions, calculates the loss, and then performs a backward pass
    /// (backpropagation) to compute the gradients of the loss with respect to each weight and bias in the network. These
    /// gradients indicate how the weights and biases should be adjusted to reduce the loss.
    /// </para>
    /// <para><b>For Beginners:</b> This method figures out how to adjust the network to improve its predictions.
    /// 
    /// The process works in three steps:
    /// 1. Forward pass: Run data through the network to get predictions
    /// 2. Loss calculation: Measure how far off the predictions are from the actual values
    /// 3. Backward pass (backpropagation): Calculate how changing each weight and bias would affect the error
    /// 
    /// It's like tracking how a ball rolls down a hill to determine the steepest path
    /// downward, which helps find the fastest way to reduce errors.
    /// </para>
    /// </remarks>
    private (T loss, List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients) ComputeGradients(Matrix<T> X, Vector<T> y)
    {
        if (CanBatchGradients())
        {
            return ComputeGradientsBatched(X, y);
        }

        int numLayers = _weights.Count;
        int batchSize = X.Rows;

        // Initialize accumulators for gradients
        List<Matrix<T>> totalWeightGradients = new(numLayers);
        List<Vector<T>> totalBiasGradients = new(numLayers);
        for (int i = 0; i < numLayers; i++)
        {
            totalWeightGradients.Add(new Matrix<T>(_weights[i].Rows, _weights[i].Columns));
            totalBiasGradients.Add(new Vector<T>(_biases[i].Length));
        }

        var sampleLosses = new List<T>(batchSize);

        // With batch-element-wise activations (deterministic, stateless) every sample is forwarded first, so the loss
        // gradients of the whole batch come from one tape (ComputePerSampleGradients) rather than one tape per sample.
        // Any other activation may keep state from its forward pass that its derivative reads (RReLU keeps the slope it
        // drew), so each sample is then back-propagated before the next sample's forward pass replaces that state.
        bool forwardBatchFirst = ActivationsBatchElementwise();
        var batchActivations = new List<List<Vector<T>>>(forwardBatchFirst ? batchSize : 0);
        var batchZs = new List<List<Vector<T>>>(forwardBatchFirst ? batchSize : 0);
        for (int sample = 0; sample < batchSize; sample++)
        {
            var activations = new List<Vector<T>>(numLayers + 1);
            var zs = new List<Vector<T>>(numLayers);

            // Forward pass for single sample
            activations.Add(X.GetRow(sample));
            for (int i = 0; i < numLayers; i++)
            {
                Vector<T> z = _weights[i].Multiply(activations[i]).Add(_biases[i]);
                zs.Add(z);
                activations.Add(ApplyActivation(z, i == numLayers - 1));
            }

            if (forwardBatchFirst)
            {
                batchActivations.Add(activations);
                batchZs.Add(zs);
            }
            else
            {
                var sampleOutputError = OutputErrors(new List<List<Vector<T>>>(1) { activations }, y.GetSubVector(sample, 1))[0];
                BackpropagateSample(activations, zs, sampleOutputError, sample);
            }
        }

        if (forwardBatchFirst)
        {
            var outputErrors = OutputErrors(batchActivations, y);
            for (int sample = 0; sample < batchSize; sample++)
            {
                BackpropagateSample(batchActivations[sample], batchZs[sample], outputErrors[sample], sample);
            }
        }

        // Average loss over batch
        T totalLoss = sampleLosses.Count == 0 ? NumOps.Zero : Engine.Sum(new Vector<T>(sampleLosses));
        T avgLoss = NumOps.Divide(totalLoss, NumOps.FromDouble(batchSize));

        return (avgLoss, totalWeightGradients, totalBiasGradients);

        // One sample's loss and backward pass, accumulated into the batch totals.
        void BackpropagateSample(List<Vector<T>> activations, List<Vector<T>> zs, Vector<T> outputError, int sample)
        {
            // Compute loss for this sample (output is single value for regression)
            Vector<T> targetVec = y.GetSubVector(sample, 1);
            Vector<T> sampleError = Engine.Subtract(activations[activations.Count - 1].GetSubVector(0, 1), targetVec);
            sampleLosses.Add(Engine.DotProduct(sampleError, sampleError));

            // Backward pass
            Vector<T> delta = BackpropagateThroughActivation(outputError, zs[zs.Count - 1], true);

            for (int i = numLayers - 1; i >= 0; i--)
            {
                Matrix<T> weightGradient = delta.OuterProduct(activations[i]);
                totalWeightGradients[i] = totalWeightGradients[i].Add(weightGradient);
                totalBiasGradients[i] = totalBiasGradients[i].Add(delta);

                if (i > 0)
                {
                    delta = BackpropagateThroughActivation(_weights[i].Transpose().Multiply(delta), zs[i - 1], false);
                }
            }
        }
    }

    /// <summary>
    /// Whether a minibatch's gradients can be computed with matrix operations over the whole batch and come out as the
    /// per-sample loop's: every activation acts element by element (so a batch activates and differentiates as one flat
    /// vector), and the loss is a mean of per-element terms (or absent: predictions - targets, single output).
    /// </summary>
    private bool CanBatchGradients()
    {
        bool lossSeparable = _options.LossFunction is null
            ? _weights[_weights.Count - 1].Rows == 1
            : _options.LossFunction.IsElementwiseMean();
        return lossSeparable && ActivationsBatchElementwise();
    }

    /// <summary>
    /// Whether the activation each layer actually applies (the vector activation when set, otherwise the scalar one,
    /// otherwise identity) is marked batch-element-wise: deterministic and stateless, so samples can be activated and
    /// differentiated together and in any order.
    /// </summary>
    private bool ActivationsBatchElementwise()
    {
        static bool Elementwise(object? activation)
            => activation is null || (activation is AiDotNet.ActivationFunctions.ActivationFunctionBase<T> { IsBatchElementwise: true });

        return Elementwise((object?)_options.HiddenVectorActivation ?? _options.HiddenActivation)
            && Elementwise((object?)_options.OutputVectorActivation ?? _options.OutputActivation);
    }

    /// <summary>
    /// <see cref="ComputeGradients"/> for a whole minibatch at once: one matrix product per layer forward, the output
    /// errors from one loss-gradient tape, and per layer one product for the weight gradients (deltas' activations), a
    /// column sum for the bias gradients and one product to carry the deltas back.
    /// </summary>
    /// <remarks>
    /// Sample by sample this is the same arithmetic as the per-sample loop; only the order in which the matrix products
    /// and the batch sums add their terms differs, so results agree to rounding (see the repeated-fit tests).
    /// </remarks>
    private (T loss, List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients) ComputeGradientsBatched(Matrix<T> X, Vector<T> y)
    {
        int numLayers = _weights.Count;
        int batchSize = X.Rows;
        int outputs = _weights[numLayers - 1].Rows;

        var activations = new List<Matrix<T>>(numLayers + 1) { X };
        var zs = new List<Matrix<T>>(numLayers);
        for (int i = 0; i < numLayers; i++)
        {
            var z = RegressionEngineOps2.DenseForward(activations[i], _weights[i], _biases[i]);
            zs.Add(z);
            activations.Add(ActivateBatch(z, i == numLayers - 1));
        }

        // Loss as the per-sample loop reports it: the squared error of the first output, summed over the batch.
        var output = activations[numLayers];
        var firstOutput = output.GetColumn(0);
        var targets = y.GetSubVector(0, batchSize);
        var firstError = Engine.Subtract(firstOutput, targets);
        T totalLoss = batchSize == 0 ? NumOps.Zero : Engine.Sum(Engine.Multiply(firstError, firstError));
        T avgLoss = NumOps.Divide(totalLoss, NumOps.FromDouble(batchSize));

        // d loss / d output for every sample: each sample's loss is over its own outputs against its one target.
        Matrix<T> errors;
        if (_options.LossFunction is null)
        {
            errors = RegressionEngineOps2.FromRowMajor(firstError, batchSize, 1);
        }
        else if (outputs == 1)
        {
            errors = RegressionEngineOps2.FromRowMajor(
                _options.LossFunction.ComputePerSampleGradients(firstOutput, targets), batchSize, 1);
        }
        else
        {
            // Each element's l'(p, t) from one tape, then the per-sample mean over the sample's own outputs (1 / outputs).
            var broadcastTargets = Engine.TensorBroadcastTo(
                new Tensor<T>(new[] { batchSize, 1 }, targets), new[] { batchSize, outputs }).ToMatrix();
            var elementGradients = _options.LossFunction.ComputePerSampleGradients(
                RegressionEngineOps.FlattenRowMajor(output), RegressionEngineOps.FlattenRowMajor(broadcastTargets));
            errors = RegressionEngineOps2.FromRowMajor(
                Engine.Multiply(elementGradients, NumOps.FromDouble(1.0 / outputs)), batchSize, outputs);
        }

        var weightGradients = new List<Matrix<T>>(new Matrix<T>[numLayers]);
        var biasGradients = new List<Vector<T>>(new Vector<T>[numLayers]);
        var delta = BackpropagateBatch(errors, zs[numLayers - 1], true);
        for (int i = numLayers - 1; i >= 0; i--)
        {
            weightGradients[i] = RegressionEngineOps2.BatchOuterProductSum(delta, activations[i]);
            biasGradients[i] = RegressionEngineOps2.ColumnSums(delta);
            if (i > 0)
            {
                delta = BackpropagateBatch(RegressionEngineOps2.BackpropagateThroughDense(delta, _weights[i]), zs[i - 1], false);
            }
        }

        return (avgLoss, weightGradients, biasGradients);
    }

    /// <summary><see cref="ApplyActivation"/> for every row of a batch at once (element-wise activations only).</summary>
    private Matrix<T> ActivateBatch(Matrix<T> z, bool isOutputLayer)
    {
        var flat = RegressionEngineOps.FlattenRowMajor(z);
        return RegressionEngineOps2.FromRowMajor(ApplyActivation(flat, isOutputLayer), z.Rows, z.Columns);
    }

    /// <summary><see cref="BackpropagateThroughActivation"/> for every row of a batch at once (element-wise activations only).</summary>
    private Matrix<T> BackpropagateBatch(Matrix<T> upstream, Matrix<T> z, bool isOutputLayer)
    {
        var flat = BackpropagateThroughActivation(
            RegressionEngineOps.FlattenRowMajor(upstream), RegressionEngineOps.FlattenRowMajor(z), isOutputLayer);
        return RegressionEngineOps2.FromRowMajor(flat, z.Rows, z.Columns);
    }

    /// <summary>
    /// Updates the weights and biases based on the computed gradients.
    /// </summary>
    /// <param name="weightGradients">The gradients of the loss with respect to the weights.</param>
    /// <param name="biasGradients">The gradients of the loss with respect to the biases.</param>
    /// <param name="batchSize">The size of the batch used to compute the gradients.</param>
    /// <remarks>
    /// <para>
    /// This method updates the weights and biases of the neural network based on the computed gradients and the optimizer's
    /// update rule. It scales the gradients by the batch size to compute the average gradients, adds the regularization
    /// penalty's gradient for the weights, and applies the optimizer's update rule. The penalty is added to the mean loss
    /// of a batch. With the default mean squared error and an L2 penalty of <c>Strength</c> s, that is the objective of
    /// scikit-learn's <c>alpha</c> = s times half the batch size.
    /// </para>
    /// <para><b>For Beginners:</b> This method adjusts the network's weights and biases to reduce prediction errors.
    /// 
    /// The updating process:
    /// 1. Scales the gradients by the batch size to get the average gradient
    /// 2. Adds the regularization penalty, which keeps the weights from growing too large
    /// 3. Uses the optimizer to determine how much to change each weight and bias
    /// 
    /// It's like adjusting the recipe for a dish based on feedback, where the gradients
    /// indicate which ingredients need more or less, and the optimizer determines
    /// how much to change each one.
    /// </para>
    /// </remarks>
    private void UpdateParameters(List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients, int batchSize)
    {
        T scaleFactor = NumOps.FromDouble(1.0 / batchSize);
        T learningRate = NumOps.FromDouble(_options.LearningRate);
        var parameterParts = new List<Vector<T>>(2 * _weights.Count);
        var gradientParts = new List<Vector<T>>(2 * _weights.Count);

        for (int i = 0; i < _weights.Count; i++)
        {
            // The penalty is part of the objective, so its gradient joins the loss gradient. Biases are not penalized.
            Vector<T> weights = _weights[i].ToRowVector();
            Vector<T> weightGradient = Regularization.Regularize(
                Engine.Multiply(weightGradients[i].ToRowVector(), scaleFactor), weights);
            Vector<T> avgBiasGradient = Engine.Multiply(biasGradients[i], scaleFactor);

            if (_optimizer is IGradientBasedOptimizer<T, Matrix<T>, Vector<T>>)
            {
                parameterParts.Add(weights);
                parameterParts.Add(_biases[i]);
                gradientParts.Add(weightGradient);
                gradientParts.Add(avgBiasGradient);
            }
            else
            {
                _weights[i] = RegressionEngineOps2.FromRowMajor(
                    Engine.Subtract(weights, Engine.Multiply(weightGradient, learningRate)), _weights[i].Rows, _weights[i].Columns);
                _biases[i] = _biases[i].Subtract(avgBiasGradient.Multiply(learningRate));
            }
        }

        if (_optimizer is IGradientBasedOptimizer<T, Matrix<T>, Vector<T>> gradientOptimizer)
        {
            // One update over every parameter at once. A stateful optimizer (the default Adam) keeps one set
            // of moment estimates and reset them whenever the parameter size changed; feeding it each layer's
            // weights and biases in turn restarted it on nearly every call, so every step was a first step
            // (lr * sign(g)) and same-sized tensors shared each other's moments. The fit barely moved
            // (R^2 ~ 0.01 on a linear target).
            var updated = JoinedParameterStep<T>.Run(
                gradientOptimizer, Vector<T>.Concatenate(parameterParts), Vector<T>.Concatenate(gradientParts));
            int offset = 0;
            for (int i = 0; i < _weights.Count; i++)
            {
                var weight = new Matrix<T>(_weights[i].Rows, _weights[i].Columns);
                updated.AsSpan().Slice(offset, weight.Rows * weight.Columns).CopyTo(weight.AsWritableSpan());
                offset += weight.Rows * weight.Columns;
                _weights[i] = weight;
                _biases[i] = updated.GetSubVector(offset, _biases[i].Length);
                offset += _biases[i].Length;
            }
        }
    }

    /// <summary>
    /// Generates predictions for new data points using the trained neural network.
    /// </summary>
    /// <param name="X">The feature matrix where each row is a sample to predict.</param>
    /// <returns>A vector containing the predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method performs a forward pass through the neural network for each sample in the input feature matrix
    /// to generate predictions. The forward pass applies the learned weights and biases along with the activation
    /// functions to transform the input features into a predicted output value.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the network uses what it learned to make predictions on new data.
    /// 
    /// For each data point:
    /// 1. The features are fed into the input layer
    /// 2. The network processes them through the hidden layers
    /// 3. The output layer produces the final prediction
    /// 
    /// It's like a factory assembly line where raw materials (features) go in one end,
    /// and a finished product (prediction) comes out the other end.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> X)
    {
        if (_useOLS && _olsCoefficients is not null)
        {
            if (X is null)
            {
                throw new ArgumentNullException(nameof(X));
            }

            if (X.Columns != _olsCoefficients.Length)
            {
                throw new ArgumentException(
                    $"Input has {X.Columns} features, but model was trained with {_olsCoefficients.Length} features.",
                    nameof(X));
            }

            var intercepts = Engine.Fill(X.Rows, _olsIntercept);
            if (X.Rows == 0 || _olsCoefficients.Length == 0)
            {
                return intercepts;
            }

            return Engine.Add(intercepts, Engine.MatrixVectorMultiply(X, _olsCoefficients));
        }

        RegressionTrainingRows.ValidateQuery(X, fitted: true, _weights.Count > 0 ? _weights[0].Columns : 0);
        if (X.Rows == 0)
        {
            return new Vector<T>(0);
        }

        X = StandardizeFeatures(X);

        // First network output for every row. With element-wise activations the whole batch goes through one matrix
        // product per layer (a per-row matrix-vector loop made Predict hundreds of times slower than one batched
        // product); a vector activation such as softmax must see one row at a time.
        Vector<T> outputs;
        if (ActivationsBatchElementwise())
        {
            Matrix<T> activation = X;
            for (int i = 0; i < _weights.Count; i++)
            {
                activation = ActivateBatch(RegressionEngineOps2.DenseForward(activation, _weights[i], _biases[i]), i == _weights.Count - 1);
            }

            outputs = activation.GetColumn(0);
        }
        else
        {
            outputs = Vector<T>.Concatenate(X.GetRows().Select(row => ForwardPass(row).GetSubVector(0, 1)).ToList());
        }

        // Undo the standardization applied to the response during training, so the caller gets
        // an answer in the units they supplied.
        return Engine.Add(Engine.Multiply(outputs, _targetScale), Engine.Fill(X.Rows, _targetMean));
    }

    /// <summary>
    /// Performs a forward pass through the neural network for a single input vector.
    /// </summary>
    /// <param name="input">The input feature vector.</param>
    /// <returns>The output vector from the neural network.</returns>
    /// <remarks>
    /// <para>
    /// This method propagates the input vector through the neural network by applying the weights, biases, and activation
    /// functions at each layer. It returns the final output from the network after passing through all layers.
    /// </para>
    /// <para><b>For Beginners:</b> This method pushes a single data point through the entire network.
    /// 
    /// The forward pass:
    /// - Takes the input features
    /// - For each layer, calculates: activation = activation_function(weights * previous_activation + biases)
    /// - Repeats this process through all layers
    /// - Returns the final output from the last layer
    /// 
    /// It's like following a series of instructions to transform the input data
    /// step by step until reaching the final prediction.
    /// </para>
    /// </remarks>
    private Vector<T> ForwardPass(Vector<T> input)
    {
        Vector<T> activation = input;
        for (int i = 0; i < _weights.Count; i++)
        {
            activation = ApplyActivation(_weights[i].Multiply(activation).Add(_biases[i]), i == _weights.Count - 1);
        }

        return activation;
    }

    /// <summary>
    /// Applies the activation function to an input vector.
    /// </summary>
    /// <param name="input">The input vector before activation.</param>
    /// <param name="isOutputLayer">Whether the input is for the output layer.</param>
    /// <returns>The vector after applying the activation function.</returns>
    private Vector<T> ApplyActivation(Vector<T> input, bool isOutputLayer)
    {
        // First check if vector activation is available
        var vectorActivation = isOutputLayer ? _options.OutputVectorActivation : _options.HiddenVectorActivation;
        if (vectorActivation != null)
        {
            return vectorActivation.Activate(input);
        }

        // Fall back to scalar activation
        var activation = isOutputLayer ? _options.OutputActivation : _options.HiddenActivation;

        // Use the existing IdentityActivation if no activation is specified
        activation ??= new IdentityActivation<T>();

        // Apply scalar activation element-wise to the vector
        return input.Transform(x => activation.Activate(x));
    }

    /// <summary>
    /// Carries a gradient with respect to an activation's output back to its input.
    /// </summary>
    /// <param name="upstream">The gradient with respect to the activation's output.</param>
    /// <param name="input">The input vector before activation.</param>
    /// <param name="isOutputLayer">Whether the input is for the output layer.</param>
    /// <returns>The gradient with respect to the activation's input.</returns>
    /// <remarks>
    /// A vector activation's derivative is its n-by-n Jacobian J (diagonal for element-wise functions such as ReLU, full
    /// for coupled ones such as softmax), so the input gradient is J transposed times the upstream gradient. Flattening J
    /// and multiplying element-wise read its first row: only unit 0 got its derivative, every other hidden unit a zero.
    /// </remarks>
    private Vector<T> BackpropagateThroughActivation(Vector<T> upstream, Vector<T> input, bool isOutputLayer)
    {
        // A vector activation's Derivative(Vector) is its n x n Jacobian. Flattening that (ToVector) and
        // multiplying it element-wise with an n-long gradient threw "Vector lengths must match. Got 10 and
        // 100" for the default ReLU hidden layer, so no MLP with a hidden layer trained. Backward applies
        // the chain rule itself, including activations whose outputs depend on several inputs.
        var vectorActivation = isOutputLayer ? _options.OutputVectorActivation : _options.HiddenVectorActivation;
        if (vectorActivation != null)
        {
            return vectorActivation.Backward(Tensor<T>.FromVector(input), Tensor<T>.FromVector(upstream)).ToVector();
        }

        // Fall back to scalar activation
        var activation = isOutputLayer ? _options.OutputActivation : _options.HiddenActivation;

        // Use the existing IdentityActivation if no activation is specified
        activation ??= new IdentityActivation<T>();

        // A scalar activation's Jacobian is diagonal: scale each component by its derivative
        return Engine.Multiply(upstream, input.Transform(x => activation.Derivative(x)));
    }

    /// <summary>
    /// Computes the mean squared error loss between predictions and targets.
    /// </summary>
    /// <param name="predictions">The predicted values from the neural network.</param>
    /// <param name="targets">The actual target values.</param>
    /// <returns>The mean squared error loss.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the mean squared error (MSE) loss, which is the average of the squared differences between
    /// the predicted values and the actual target values. MSE is a common loss function for regression problems because it
    /// heavily penalizes large errors.
    /// </para>
    /// <para><b>For Beginners:</b> This method measures how accurate the predictions are.
    /// 
    /// The mean squared error:
    /// - Calculates the difference between each prediction and the actual value
    /// - Squares these differences to make all values positive and emphasize large errors
    /// - Computes the average of these squared differences
    /// 
    /// Lower values indicate better predictions. Squaring the errors means that
    /// being off by twice as much is penalized four times as heavily, making the
    /// model focus on reducing large errors.
    /// </para>
    /// </remarks>
    private T ComputeLoss(Vector<T> predictions, Vector<T> targets)
    {
        if (_options.LossFunction != null)
        {
            return _options.LossFunction.CalculateLoss(predictions, targets);
        }

        // Default to MSE if no loss function is specified
        T sumSquaredErrors = predictions.Subtract(targets).Transform(x => NumOps.Multiply(x, x)).Sum();
        return NumOps.Divide(sumSquaredErrors, NumOps.FromDouble(predictions.Length));
    }

    /// <summary>
    /// The output-layer error d loss / d prediction of every sample in a minibatch, before the output activation's
    /// derivative is applied. Each entry equals the loss gradient of that sample alone (the default MSE gives
    /// predictions - targets times 2).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Gathers one single-output prediction per sample of a minibatch into a vector for one batched loss-gradient call.")]
    private List<Vector<T>> OutputErrors(List<List<Vector<T>>> batchActivations, Vector<T> targets)
    {
        int count = batchActivations.Count;
        var errors = new List<Vector<T>>(count);
        bool singleOutput = batchActivations.All(a => a[a.Count - 1].Length == 1);
        if (_options.LossFunction != null && singleOutput)
        {
            // Each sample's d loss / d prediction, exactly what the per-sample call returned (one tape per batch for
            // losses that are a mean of per-element terms).
            var predictions = new Vector<T>(count);
            for (int sample = 0; sample < count; sample++)
            {
                predictions[sample] = batchActivations[sample][batchActivations[sample].Count - 1][0];
            }

            var gradients = _options.LossFunction.ComputePerSampleGradients(predictions, targets.GetSubVector(0, count));
            for (int sample = 0; sample < count; sample++)
            {
                errors.Add(gradients.GetSubVector(sample, 1));
            }

            return errors;
        }

        for (int sample = 0; sample < count; sample++)
        {
            var output = batchActivations[sample][batchActivations[sample].Count - 1];
            var target = targets.GetSubVector(sample, 1);
            errors.Add(_options.LossFunction != null
                ? _options.LossFunction.ComputeGradient(output, target)
                : output.Subtract(target));
        }

        return errors;
    }

    /// <summary>
    /// Gets the type of regression model.
    /// </summary>
    /// <returns>The model type, in this case, MultilayerPerceptronRegression.</returns>
    /// <remarks>
    /// <para>
    /// This method returns an enumeration value indicating that this is a multilayer perceptron regression model. This is used
    /// for type identification when working with different regression models in a unified manner.
    /// </para>
    /// <para><b>For Beginners:</b> This method simply identifies what kind of model this is.
    /// 
    /// It returns a label (MultilayerPerceptronRegression) that:
    /// - Identifies this specific type of model
    /// - Helps other code handle the model appropriately
    /// - Is used for model identification and categorization
    /// 
    /// It's like a name tag that lets other parts of the program know what kind of model they're working with.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Optimizes the model by training it on the provided data.
    /// </summary>
    /// <param name="x">The feature matrix for training.</param>
    /// <param name="y">The target vector for training.</param>
    /// <remarks>
    /// <para>
    /// This method implements the abstract method from the base class by calling the Train method. It is used to optimize
    /// the model parameters based on the provided training data.
    /// </para>
    /// <para><b>For Beginners:</b> This method trains the model with your data.
    /// 
    /// It's a simple method that:
    /// - Is required by the base class
    /// - Calls the Train method to do the actual work
    /// - Allows the model to fit into the standard optimization framework
    /// 
    /// This consistent interface makes it easier to work with different types of models
    /// in a uniform way.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        Train(x, y);
    }

    /// <summary>
    /// Creates a new instance of the <see cref="MultilayerPerceptronRegression{T}"/> class with the same options and regularization as this instance.
    /// </summary>
    /// <returns>A new instance of the <see cref="MultilayerPerceptronRegression{T}"/> class.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new, uninitialized instance of the multilayer perceptron regression model with the same configuration
    /// as the current instance. It is used for creating copies or clones of the model without copying the learned parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a brand new neural network with the same architecture as this one.
    /// 
    /// The new network:
    /// - Uses the same layer sizes and structure
    /// - Uses the same activation functions and learning parameters
    /// - Uses the same regularization approach to prevent overfitting
    /// - Is uninitialized (not trained yet) with fresh random weights
    /// 
    /// It's like creating a duplicate blueprint of the current network structure without copying
    /// any of the learned knowledge, which is useful for ensemble methods or cross-validation.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new MultilayerPerceptronRegression<T>(_options, Regularization);
    }
}
