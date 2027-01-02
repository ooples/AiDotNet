using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Regression;

/// <summary>
/// A neural network regression model that can learn complex non-linear relationships in data.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This class implements a fully connected feedforward neural network for regression tasks.
/// It supports multiple hidden layers with customizable activation functions and uses
/// gradient-based optimization to learn from data.
/// </para>
/// <para>
/// The neural network architecture is defined by specifying the number of neurons in each layer,
/// with the first layer corresponding to the input features and the last layer to the output.
/// </para>
/// <para>
/// For Beginners:
/// A neural network is a machine learning model inspired by the human brain. It consists of layers
/// of interconnected "neurons" that process input data to make predictions. Each connection has a
/// "weight" that determines its importance, and these weights are adjusted during training to improve
/// the model's accuracy. This process is similar to how we learn from experience.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a feedforward neural network regression model
/// var options = new NeuralNetworkRegressionOptions&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with gradient-based weight optimization
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NeuralNetworkRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Learning Internal Representations by Error Propagation", "https://doi.org/10.21236/ADA164453")]
[CustomSerializationFormat]
public partial class NeuralNetworkRegression<T> : NonLinearRegressionBase<T>
{
    private const int TargetScalingTrailerMagic = 0x4E4E5254; // "NNRT"
    private const int TargetScalingTrailerVersion = 1;

    /// <summary>
    /// Configuration options for the neural network regression model.
    /// </summary>
    /// <value>
    /// Contains settings like layer sizes, learning rate, batch size, and activation functions.
    /// </value>
    private readonly NeuralNetworkRegressionOptions<T, Matrix<T>, Vector<T>> _options;
    private bool _useOLS;

    /// <summary>Mean of the training targets, used to standardize them before training.</summary>
    /// <remarks>
    /// A network initialized with small random weights outputs values near zero, so it can only
    /// reach a target of, say, 1000 by driving its weights far from their initialization — which
    /// takes far more epochs than any sane default. Standardizing the targets to zero mean and unit
    /// variance puts them in the range the network can actually represent from the outset, and the
    /// prediction is mapped back afterwards. This is standard practice for neural regression, and
    /// it is what makes the model behave consistently when the targets are shifted or rescaled.
    /// </remarks>
    private T _targetMean;

    /// <summary>Standard deviation of the training targets; one when they are constant.</summary>
    private T _targetScale;

    /// <summary>Seed for the mini-batch shuffler when Options.Seed is not set (Seed + 1 otherwise), so training is reproducible by default.</summary>
    private const int ShuffleSeed = 42;

    /// <summary>Reused shuffler; created lazily so the sequence continues across epochs.</summary>
    private Random? _shuffleRandom;

    /// <summary>Seed for weight initialization when Options.Seed is not set, so two runs build the same starting network.</summary>
    private const int InitializationSeed = 1337;

    /// <summary>Reused initializer, so re-initializing layers continues the same sequence.</summary>
    private Random? _initializationRandom;

    /// <summary>
    /// Whether the weights come from a fit or a file.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private bool _hasFittedWeights;
    private Vector<T>? _olsCoefficients;


    private T _olsIntercept;



    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The weight matrices for each layer of the neural network.
    /// </summary>
    /// <value>
    /// A list of matrices where each matrix represents the connections between two consecutive layers.
    /// </value>
    private readonly List<Matrix<T>> _weights;

    /// <summary>
    /// The bias vectors for each layer of the neural network.
    /// </summary>
    /// <value>
    /// A list of vectors where each vector represents the biases for a layer.
    /// </value>
    private readonly List<Vector<T>> _biases;

    /// <summary>
    /// The optimization algorithm used to update the model parameters during training.
    /// </summary>
    /// <value>
    /// An implementation of the IOptimizer interface that determines how weights and biases are updated.
    /// </value>
    private readonly IOptimizer<T, Matrix<T>, Vector<T>> _optimizer;

    /// <summary>
    /// Initializes a new instance of the NeuralNetworkRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the neural network. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the neural network with random weights and biases according to the Xavier/Glorot initialization method,
    /// which helps with training stability.
    /// </para>
    /// <para>
    /// If no options are provided, a default configuration will be used. If no optimizer is specified in the options,
    /// the Adam optimizer will be used by default.
    /// </para>
    /// <para>
    /// For Beginners:
    /// When you create a neural network, it starts with random values for its internal parameters (weights and biases).
    /// The Xavier/Glorot initialization is a smart way to set these initial random values to help the network learn more effectively.
    /// Think of it like setting up a balanced starting point for the learning process.
    /// </para>
    /// </remarks>
    public NeuralNetworkRegression(NeuralNetworkRegressionOptions<T, Matrix<T>, Vector<T>>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _olsIntercept = NumOps.Zero;
        _targetMean = NumOps.Zero;
        _targetScale = NumOps.One;   // identity mapping until Train computes the real values
        _options = options ?? new NeuralNetworkRegressionOptions<T, Matrix<T>, Vector<T>>();
        _optimizer = _options.OptimizerFactory?.Invoke(this) ?? new AdamOptimizer<T, Matrix<T>, Vector<T>>(this, new AdamOptimizerOptions<T, Matrix<T>, Vector<T>>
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
    /// Initializes the neural network by creating weight matrices and bias vectors for each layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates the weight matrices and bias vectors based on the layer sizes specified in the options.
    /// </para>
    /// <para>
    /// The weights are initialized using the Xavier/Glorot initialization method, which scales the random values
    /// based on the number of input and output connections to help with training convergence.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method sets up the structure of the neural network by creating the connections (weights) between neurons
    /// and the bias values for each neuron. The Xavier/Glorot initialization is a technique that helps determine
    /// good starting values for these weights, making it easier for the network to learn effectively.
    /// </para>
    /// </remarks>
    private void InitializeNetwork()
    {
        for (int i = 0; i < _options.LayerSizes.Count - 1; i++)
        {
            int inputSize = _options.LayerSizes[i];
            int outputSize = _options.LayerSizes[i + 1];

            // Xavier/Glorot initialization, drawn from a SEEDED source so two runs on identical
            // data produce identical networks. Matrix.CreateRandom and Vector.CreateRandom draw
            // from an unseeded generator, which made training irreproducible and showed up as an
            // intermittently failing training-versus-test error comparison.
            _initializationRandom ??= RandomHelper.CreateSeededRandom(_options.Seed ?? InitializationSeed);

            // Glorot and Bengio (2010) uniform: U(-a, a) with a = sqrt(6 / (fan_in + fan_out)), variance 2 / (fan_in + fan_out).
            double scaleValue = Math.Sqrt(6.0 / (inputSize + outputSize));

            var weightDoubles = new double[outputSize * inputSize];
            for (int row = 0; row < outputSize; row++)
            {
                int rowOffset = row * inputSize;
                for (int col = 0; col < inputSize; col++)
                {
                    // Centre the uniform draw on zero before scaling, as Glorot prescribes.
                    weightDoubles[rowOffset + col] = (_initializationRandom.NextDouble() - 0.5) * 2.0 * scaleValue;
                }
            }
            var weight = RegressionEngineOps2.FromRowMajor(
                Vector<T>.Wrap(Array.ConvertAll(weightDoubles, NumOps.FromDouble)),
                outputSize, inputSize);

            var biasDoubles = new double[outputSize];
            for (int row = 0; row < outputSize; row++)
            {
                biasDoubles[row] = (_initializationRandom.NextDouble() - 0.5) * 2.0 * scaleValue;
            }
            var bias = Vector<T>.Wrap(Array.ConvertAll(biasDoubles, NumOps.FromDouble));

            _weights.Add(weight);
            _biases.Add(bias);
        }
    }

    /// <summary>
    /// Trains the neural network on the provided data.
    /// </summary>
    /// <param name="X">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This method trains the neural network using mini-batch gradient descent. The data is divided into batches,
    /// and for each batch, the model parameters are updated based on the computed gradients.
    /// </para>
    /// <para>
    /// The training process runs for the number of epochs specified in the options, and the data is shuffled
    /// before each epoch to improve training stability.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Training a neural network is like teaching it to make accurate predictions by showing it many examples.
    /// An "epoch" is one complete pass through all the training data. The data is divided into smaller "batches"
    /// to make the training more efficient. Before each epoch, the data is shuffled (like shuffling flashcards)
    /// to help the network learn better patterns rather than memorizing the order of examples.
    /// </para>
    /// <para>
    /// Calling Train again continues from the trained weights. Create a new model to start over.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> X, Vector<T> y)
    {
        RegressionTrainingRows.Validate(X, y);

        // This method previously fitted ORDINARY LEAST SQUARES and returned immediately —
        // `_useOLS = true` was set unconditionally, making the entire neural-network training path
        // below unreachable. A caller asking for a neural network received a linear least-squares
        // fit, so the model could not represent any nonlinearity at all. The network now trains.
        //
        // `_useOLS` is retained (always false for newly trained models) purely so that models
        // serialized before this fix still deserialize and predict through their stored OLS
        // coefficients rather than silently changing behaviour on load.
        _useOLS = false;

        // Training goes on from the weights a fit or a file left, because AiModelResult.FineTune and Adapt call Train again
        // and again. The batch order and the optimizer's moments start over at every call, as in scikit-learn's MLPRegressor
        // with warm_start=True, so a model, its copy and its loaded file learn the same from the same rows.
        if (_hasFittedWeights)
        {
            _optimizer.Reset();
            _shuffleRandom = null;
        }

        // Auto-adjust first layer to match input dimensions if needed
        if (_options.LayerSizes.Count > 0 && _options.LayerSizes[0] != X.Columns)
        {
            _options.LayerSizes[0] = X.Columns;
            _weights.Clear();
            _biases.Clear();
            if (_hasFittedWeights) _initializationRandom = null;
            InitializeNetwork();
        }

        _hasFittedWeights = true;

        // Standardize the targets so they sit in the range a freshly initialized network can reach.
        T sum = y.Length > 0 ? Engine.Sum(y) : NumOps.Zero;
        _targetMean = y.Length > 0 ? NumOps.Divide(sum, NumOps.FromDouble(y.Length)) : NumOps.Zero;

        var centeredY = Engine.Subtract(y, Engine.Fill(y.Length, _targetMean));
        T variance = y.Length > 0 ? Engine.DotProduct(centeredY, centeredY) : NumOps.Zero;

        _targetScale = y.Length > 0
            ? NumOps.Sqrt(NumOps.Divide(variance, NumOps.FromDouble(y.Length)))
            : NumOps.One;

        if (!NumOps.GreaterThan(_targetScale, NumOps.FromDouble(1e-10)))
        {
            _targetScale = NumOps.One;   // constant targets: shift only, no rescaling
        }

        y = Engine.Divide(centeredY, _targetScale);

        int batchSize = _options.BatchSize;
        int numBatches = (X.Rows + batchSize - 1) / batchSize;

        for (int epoch = 0; epoch < _options.Epochs; epoch++)
        {
            // Shuffle the data
            int[] indices = Enumerable.Range(0, X.Rows).ToArray();
            ShuffleArray(indices);

            var batchLosses = new List<T>(numBatches);

            for (int batch = 0; batch < numBatches; batch++)
            {
                BuildCancellation.ThrowIfRequested();
                int startIdx = batch * batchSize;
                int endIdx = Math.Min(startIdx + batchSize, X.Rows);

                Matrix<T> batchX = GetBatchRows(X, indices, startIdx, endIdx);
                Vector<T> batchY = GetBatchElements(y, indices, startIdx, endIdx);

                // This inner loop previously read, in full:
                //     T batchLoss = NumOps.Zero; // Tape-based training handles loss computation
                // No forward pass, no gradient, no weight update — the network sat at its random
                // initialization through every one of the configured epochs, and nothing else in
                // the class invoked a tape. The four pieces needed were already present and simply
                // never called, so this wires them together.
                if (CanBatchGradients())
                {
                    var (batchWeightGradients, batchBiasGradients) = ComputeGradientsBatched(batchX, batchY);
                    UpdateParameters(batchWeightGradients, batchBiasGradients, batchX.Rows);
                    continue;
                }

                var weightGradients = new List<Matrix<T>>();
                var biasGradients = new List<Vector<T>>();
                var sampleLosses = new List<T>(batchX.Rows);

                // With batch-element-wise activations (deterministic, stateless) every sample is forwarded first, so the
                // batch's loss gradients come from one tape (ComputePerSampleGradients) rather than one tape per sample.
                // Any other activation may keep state from its forward pass that its derivative reads (RReLU keeps the
                // slope it drew), so each sample is then back-propagated before the next sample's forward pass.
                bool forwardBatchFirst = ActivationsBatchElementwise();
                var batchActivations = new List<List<Vector<T>>>(forwardBatchFirst ? batchX.Rows : 0);
                var batchPreActivations = new List<List<Vector<T>>>(forwardBatchFirst ? batchX.Rows : 0);
                for (int sample = 0; sample < batchX.Rows; sample++)
                {
                    var preActivations = new List<Vector<T>>(_weights.Count);
                    var activations = ForwardPass(batchX.GetRow(sample), preActivations);
                    if (forwardBatchFirst)
                    {
                        batchActivations.Add(activations);
                        batchPreActivations.Add(preActivations);
                        continue;
                    }

                    var target = batchY.GetSubVector(sample, 1);
                    var error = OutputErrors(new List<List<Vector<T>>>(1) { activations }, target)[0];
                    BackpropagateSample(activations, preActivations, target, error);
                }

                if (forwardBatchFirst)
                {
                    var outputErrors = OutputErrors(batchActivations, batchY);
                    for (int sample = 0; sample < batchX.Rows; sample++)
                    {
                        BackpropagateSample(batchActivations[sample], batchPreActivations[sample], batchY.GetSubVector(sample, 1), outputErrors[sample]);
                    }
                }

                // One sample's loss and backward pass, accumulated into the minibatch's gradients.
                void BackpropagateSample(List<Vector<T>> activations, List<Vector<T>> preActivations, Vector<T> target, Vector<T> error)
                {
                    var prediction = activations[activations.Count - 1];
                    sampleLosses.Add(_options.LossFunction.CalculateLoss(prediction, target));

                    var deltas = BackwardPass(activations, preActivations, error);
                    AccumulateGradients(activations, deltas, weightGradients, biasGradients);
                }

                if (weightGradients.Count > 0)
                {
                    UpdateParameters(weightGradients, biasGradients, batchX.Rows);
                }

                batchLosses.Add(sampleLosses.Count == 0 ? NumOps.Zero : Engine.Sum(new Vector<T>(sampleLosses)));
            }
        }
    }

    /// <summary>
    /// Randomly shuffles an array using the Fisher-Yates algorithm.
    /// </summary>
    /// <param name="array">The array to shuffle.</param>
    /// <remarks>
    /// <para>
    /// This method is used to randomize the order of training examples before each epoch.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method randomly rearranges the order of items in an array, similar to shuffling a deck of cards.
    /// In machine learning, shuffling the training data helps prevent the model from learning patterns
    /// based on the order of examples, which could lead to poor generalization.
    /// </para>
    /// </remarks>
    private void ShuffleArray(int[] array)
    {
        // Seeded so training is reproducible: an unseeded source made two runs on identical data
        // produce different networks, which showed up as an intermittently failing
        // training-versus-test error comparison. A fresh instance per call would also discard the
        // sequence between epochs, so the shuffler is created once and reused.
        _shuffleRandom ??= RandomHelper.CreateSeededRandom(_options.Seed is int seed ? unchecked(seed + 1) : ShuffleSeed);
        var random = _shuffleRandom;
        int n = array.Length;
        for (int i = n - 1; i > 0; i--)
        {
            int j = random.Next(0, i + 1);
            int temp = array[i];
            array[i] = array[j];
            array[j] = temp;
        }
    }

    /// <summary>
    /// Extracts a batch of rows from a matrix based on the provided indices.
    /// </summary>
    /// <param name="matrix">The source matrix.</param>
    /// <param name="indices">Array of indices indicating which rows to extract.</param>
    /// <param name="startIdx">The starting index in the indices array.</param>
    /// <param name="endIdx">The ending index (exclusive) in the indices array.</param>
    /// <returns>A new matrix containing the selected rows.</returns>
    /// <remarks>
    /// <para>
    /// For Beginners:
    /// This method creates a smaller subset of the training data by selecting specific rows from the original data.
    /// It's like picking certain flashcards from a stack to study in one session, based on a list of card numbers.
    /// </para>
    /// </remarks>
    private Matrix<T> GetBatchRows(Matrix<T> matrix, int[] indices, int startIdx, int endIdx)
    {
        int batchSize = endIdx - startIdx;
        Matrix<T> result = new Matrix<T>(batchSize, matrix.Columns);
        for (int i = 0; i < batchSize; i++)
        {
            result.SetRow(i, matrix.GetRow(indices[startIdx + i]));
        }

        return result;
    }

    /// <summary>
    /// Extracts a batch of elements from a vector based on the provided indices.
    /// </summary>
    /// <param name="vector">The source vector.</param>
    /// <param name="indices">Array of indices indicating which elements to extract.</param>
    /// <param name="startIdx">The starting index in the indices array.</param>
    /// <param name="endIdx">The ending index (exclusive) in the indices array.</param>
    /// <returns>A new vector containing the selected elements.</returns>
    /// <remarks>
    /// <para>
    /// For Beginners:
    /// Similar to GetBatchRows, this method creates a smaller subset of the target values that correspond
    /// to the selected training examples. It ensures that each input example is paired with its correct target value.
    /// </para>
    /// </remarks>
    private Vector<T> GetBatchElements(Vector<T> vector, int[] indices, int startIdx, int endIdx)
    {
        int batchSize = endIdx - startIdx;
        var batchIndices = new int[batchSize];
        Array.Copy(indices, startIdx, batchIndices, 0, batchSize);
        return RegressionEngineOps.Gather(vector, batchIndices);
    }


    /// <summary>
    /// Performs a forward pass through the neural network.
    /// </summary>
    /// <param name="input">The input feature vector.</param>
    /// <returns>A list of activation vectors for each layer, including the input layer.</returns>
    /// <remarks>
    /// <para>
    /// The forward pass computes the output of each layer in the network by applying the following steps:
    /// 1. Multiply the input by the weight matrix
    /// 2. Add the bias vector
    /// 3. Apply the activation function
    /// </para>
    /// <para>
    /// The result is a list of activation vectors, where the first element is the input and the last element
    /// is the network's output.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The forward pass is how the neural network makes predictions. Information flows from the input layer
    /// through the hidden layers to the output layer. At each layer, the network performs a weighted sum of inputs
    /// (like a weighted average), adds a bias value (like a baseline), and then applies an activation function
    /// (which introduces non-linearity, allowing the network to learn complex patterns).
    /// </para>
    /// </remarks>
    private List<Vector<T>> ForwardPass(Vector<T> input, List<Vector<T>>? preActivations = null)
    {
        List<Vector<T>> activations = new List<Vector<T>> { input };

        for (int i = 0; i < _weights.Count; i++)
        {
            Vector<T> z = _weights[i].Multiply(activations[i]).Add(_biases[i]);
            // The backward pass differentiates each activation at its input z (IActivationFunction.Derivative takes the
            // pre-activation), so the caller that trains keeps every layer's z.
            preActivations?.Add(z);
            Vector<T> a = ApplyActivation(z, i == _weights.Count - 1);
            activations.Add(a);
        }

        return activations;
    }

    /// <summary>
    /// Performs a backward pass through the neural network to compute the gradients.
    /// </summary>
    /// <param name="activations">The list of activation vectors from the forward pass.</param>
    /// <param name="preActivations">Each layer's pre-activation z (weights times input plus bias) from the forward pass.
    /// The activation derivatives are evaluated at z, not at the activation's output: tanh'(z) = 1 - tanh(z)^2, which
    /// evaluated at the output a = tanh(z) would give 1 - tanh(a)^2 instead of 1 - a^2.</param>
    /// <param name="error">d loss / d output for this sample (see OutputErrors).</param>
    /// <returns>A list of delta vectors for each layer (excluding the input layer).</returns>
    /// <remarks>
    /// <para>
    /// The backward pass computes the error gradients (deltas) for each layer in the network, starting from
    /// the output layer and moving backward to the first hidden layer.
    /// </para>
    /// <para>
    /// For the output layer, the delta is computed using the derivative of the loss function with respect to
    /// the output, multiplied by the derivative of the activation function.
    /// </para>
    /// <para>
    /// For hidden layers, the delta is computed by propagating the error from the next layer, multiplied by
    /// the derivative of the activation function.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The backward pass is how the neural network learns from its mistakes. After making a prediction,
    /// the network calculates how much error it made and then works backward through the layers to determine
    /// how each connection contributed to that error. This is like tracing back through a series of decisions
    /// to figure out which ones led to a mistake. The network uses this information to adjust its internal values
    /// (weights and biases) to make better predictions in the future.
    /// </para>
    /// </remarks>
    private List<Vector<T>> BackwardPass(List<Vector<T>> activations, List<Vector<T>> preActivations, Vector<T> error)
    {
        var deltas = new List<Vector<T>>();

        // Output layer error: error is d loss / d output for this sample (OutputErrors). activations[i + 1] is the
        // activation of preActivations[i].
        int lastIndex = _weights.Count - 1;
        Vector<T> delta = error.PointwiseMultiply(ApplyActivationDerivative(preActivations[lastIndex], true));
        deltas.Add(delta);

        // Hidden layers
        for (int i = _weights.Count - 1; i > 0; i--)
        {
            delta = _weights[i].Transpose().Multiply(delta).PointwiseMultiply(ApplyActivationDerivative(preActivations[i - 1], false));
            deltas.Insert(0, delta);
        }

        return deltas;
    }

    /// <summary>
    /// Whether a minibatch's gradients can be computed with matrix operations over the whole batch and come out as the
    /// per-sample loop's: every activation acts element by element and the loss is a mean of per-element terms.
    /// </summary>
    private bool CanBatchGradients()
        => _options.LossFunction.IsElementwiseMean() && ActivationsBatchElementwise();

    /// <summary>
    /// Whether every activation a layer can apply is marked batch-element-wise: deterministic and stateless, so samples
    /// can be activated and differentiated together and in any order. Both the vector and the scalar activation are
    /// checked because the forward pass prefers the vector one and the derivative the scalar one.
    /// </summary>
    private bool ActivationsBatchElementwise()
    {
        static bool Elementwise(object? activation)
            => activation is null || (activation is AiDotNet.ActivationFunctions.ActivationFunctionBase<T> { IsBatchElementwise: true });

        return Elementwise(_options.HiddenVectorActivation) && Elementwise(_options.HiddenActivationFunction)
            && Elementwise(_options.OutputVectorActivation) && Elementwise(_options.OutputActivationFunction);
    }

    /// <summary>
    /// The summed weight and bias gradients of a minibatch, computed for the whole batch at once: one matrix product per
    /// layer forward, the output errors from one loss-gradient tape, and per layer one product for the weight gradients,
    /// a column sum for the bias gradients and one product to carry the deltas back. Sample by sample this is the
    /// per-sample loop's arithmetic (<see cref="ForwardPass"/>, <see cref="BackwardPass"/>,
    /// <see cref="AccumulateGradients"/>); only the order in which the products and sums add their terms differs.
    /// </summary>
    private (List<Matrix<T>> WeightGradients, List<Vector<T>> BiasGradients) ComputeGradientsBatched(Matrix<T> x, Vector<T> y)
    {
        int layers = _weights.Count;
        int batchSize = x.Rows;
        int outputs = _weights[layers - 1].Rows;

        var preActivations = new List<Matrix<T>>(layers);
        var activations = ForwardBatch(x, preActivations);

        // d loss / d output for every sample: each sample's loss is over its own outputs against its one target, so
        // each element's l'(p, t) comes from one tape and the per-sample mean over the outputs scales it by 1 / outputs.
        var output = activations[layers];
        var targets = y.GetSubVector(0, batchSize);
        Vector<T> flatErrors;
        if (outputs == 1)
        {
            flatErrors = _options.LossFunction.ComputePerSampleGradients(output.GetColumn(0), targets);
        }
        else
        {
            var broadcastTargets = Engine.TensorBroadcastTo(
                new Tensor<T>(new[] { batchSize, 1 }, targets), new[] { batchSize, outputs }).ToMatrix();
            flatErrors = Engine.Multiply(
                _options.LossFunction.ComputePerSampleGradients(
                    RegressionEngineOps.FlattenRowMajor(output), RegressionEngineOps.FlattenRowMajor(broadcastTargets)),
                NumOps.FromDouble(1.0 / outputs));
        }

        var weightGradients = new List<Matrix<T>>(new Matrix<T>[layers]);
        var biasGradients = new List<Vector<T>>(new Vector<T>[layers]);
        var delta = RegressionEngineOps2.FromRowMajor(
            Engine.Multiply(flatErrors, ActivationDerivativeBatch(preActivations[layers - 1], true)), batchSize, outputs);
        for (int i = layers - 1; i >= 0; i--)
        {
            weightGradients[i] = RegressionEngineOps2.BatchOuterProductSum(delta, activations[i]);
            biasGradients[i] = RegressionEngineOps2.ColumnSums(delta);
            if (i > 0)
            {
                var carried = RegressionEngineOps2.BackpropagateThroughDense(delta, _weights[i]);
                delta = RegressionEngineOps2.FromRowMajor(
                    Engine.Multiply(RegressionEngineOps.FlattenRowMajor(carried), ActivationDerivativeBatch(preActivations[i - 1], false)),
                    carried.Rows, carried.Columns);
            }
        }

        return (weightGradients, biasGradients);
    }

    /// <summary>
    /// The forward pass for every row of a batch at once: one matrix product per layer, then the activation applied
    /// element-wise to the whole layer. Only valid when <see cref="ActivationsBatchElementwise"/> holds (a vector
    /// activation such as softmax must see one row at a time). Returns the activations, input first; each layer's
    /// pre-activation is added to <paramref name="preActivations"/> when it is given.
    /// </summary>
    private List<Matrix<T>> ForwardBatch(Matrix<T> x, List<Matrix<T>>? preActivations)
    {
        int layers = _weights.Count;
        var activations = new List<Matrix<T>>(layers + 1) { x };
        for (int i = 0; i < layers; i++)
        {
            var z = RegressionEngineOps2.DenseForward(activations[i], _weights[i], _biases[i]);
            preActivations?.Add(z);
            activations.Add(RegressionEngineOps2.FromRowMajor(
                ApplyActivation(RegressionEngineOps.FlattenRowMajor(z), i == layers - 1), z.Rows, z.Columns));
        }

        return activations;
    }

    /// <summary>
    /// <see cref="ApplyActivationDerivative"/> for every row of a batch at once, as one flat vector. For an element-wise
    /// vector activation the per-sample path took the diagonal of its Jacobian, which for these activations is the
    /// element-wise derivative; taking that directly avoids building a (batch x width)-square Jacobian.
    /// </summary>
    private Vector<T> ActivationDerivativeBatch(Matrix<T> preActivation, bool isOutputLayer)
    {
        var flat = RegressionEngineOps.FlattenRowMajor(preActivation);
        var scalarActivation = isOutputLayer ? _options.OutputActivationFunction : _options.HiddenActivationFunction;
        var vectorActivation = isOutputLayer ? _options.OutputVectorActivation : _options.HiddenVectorActivation;
        if (scalarActivation is null && vectorActivation is IActivationFunction<T> elementwise)
        {
            return flat.Transform(v => elementwise.Derivative(v));
        }

        return ApplyActivationDerivative(flat, isOutputLayer);
    }

    /// <summary>
    /// Each sample's d loss / d output for a minibatch: one tape for the whole batch when the network has a single
    /// output (ComputePerSampleGradients returns exactly the per-sample gradients), otherwise one call per sample.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Gathers one single-output prediction per sample of a minibatch into a vector for one batched loss-gradient call.")]
    private List<Vector<T>> OutputErrors(List<List<Vector<T>>> batchActivations, Vector<T> targets)
    {
        int count = batchActivations.Count;
        var errors = new List<Vector<T>>(count);
        if (batchActivations.All(a => a[a.Count - 1].Length == 1))
        {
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
            errors.Add(_options.LossFunction.ComputeGradient(
                batchActivations[sample][batchActivations[sample].Count - 1], targets.GetSubVector(sample, 1)));
        }

        return errors;
    }

    /// <summary>
    /// Accumulates gradients for the weights and biases based on the activations and deltas.
    /// </summary>
    /// <param name="activations">The list of activation vectors from the forward pass.</param>
    /// <param name="deltas">The list of delta vectors from the backward pass.</param>
    /// <param name="weightGradients">The list to store accumulated weight gradients.</param>
    /// <param name="biasGradients">The list to store accumulated bias gradients.</param>
    /// <remarks>
    /// <para>
    /// This method computes the gradients for each weight matrix and bias vector in the network and
    /// accumulates them in the provided lists.
    /// </para>
    /// <para>
    /// For each layer, the weight gradient is computed as the outer product of the delta vector and
    /// the activation vector from the previous layer. The bias gradient is simply the delta vector.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method calculates how much each weight and bias in the network should be adjusted to reduce
    /// the prediction error. It collects these adjustments (gradients) for all connections in the network.
    /// Think of it as figuring out which knobs to turn and by how much to improve the network's performance.
    /// </para>
    /// </remarks>
    private void AccumulateGradients(List<Vector<T>> activations, List<Vector<T>> deltas,
                                     List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients)
    {
        for (int i = 0; i < _weights.Count; i++)
        {
            Matrix<T> weightGradient = deltas[i].OuterProduct(activations[i]);
            Vector<T> biasGradient = deltas[i];

            if (weightGradients.Count <= i)
            {
                weightGradients.Add(weightGradient);
                biasGradients.Add(biasGradient);
            }
            else
            {
                weightGradients[i] = weightGradients[i].Add(weightGradient);
                biasGradients[i] = biasGradients[i].Add(biasGradient);
            }
        }
    }

    /// <summary>
    /// Updates the network parameters (weights and biases) using the accumulated gradients.
    /// </summary>
    /// <param name="weightGradients">The list of accumulated weight gradients.</param>
    /// <param name="biasGradients">The list of accumulated bias gradients.</param>
    /// <param name="batchSize">The number of examples in the batch.</param>
    /// <remarks>
    /// <para>
    /// This method updates the weights and biases of the network using the average gradients computed
    /// from the batch. The update is performed using the optimizer specified in the options.
    /// </para>
    /// <para>
    /// If a gradient-based optimizer is used, it will handle the update according to its specific algorithm.
    /// Otherwise, a simple gradient descent update is applied using the learning rate from the options.
    /// </para>
    /// <para>
    /// The regularization penalty's gradient is added to the weights' gradients to help prevent overfitting.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method applies the adjustments calculated during the backward pass to update the network's
    /// internal values (weights and biases). It first averages the adjustments across all examples in the batch,
    /// then uses an optimization algorithm to apply these adjustments in a way that helps the network learn
    /// efficiently. The adjustments include regularization, which is like adding a penalty for complexity to prevent
    /// the network from becoming too specialized to the training data (overfitting).
    /// </para>
    /// </remarks>
    private void UpdateParameters(List<Matrix<T>> weightGradients, List<Vector<T>> biasGradients, int batchSize)
    {
        T scaleFactor = NumOps.FromDouble(1.0 / batchSize);

        if (_optimizer is IGradientBasedOptimizer<T, Matrix<T>, Vector<T>> gradientOptimizer)
        {
            // Every parameter tensor is packed into ONE flat vector and handed to the optimizer in a
            // single call, then scattered back.
            //
            // Calling the optimizer once per tensor — weights[0], biases[0], weights[1], biases[1] —
            // is unsound for any stateful update rule: a joined step starts over whenever the length
            // changes, and these tensors have different lengths by construction. The moments would
            // be discarded on every call, and each update would collapse to a fixed
            // step of the learning rate in the gradient's direction, independent of curvature or
            // gradient magnitude — which is not Adam at all, and left the network underfitting.
            //
            // A single flat parameter vector is also how optimizers are driven everywhere else in
            // this library and in every mainstream framework: the moments then correspond
            // element-for-element with the parameters across the whole network, and t advances once
            // per batch as the algorithm intends.
            int totalLength = 0;
            for (int i = 0; i < _weights.Count; i++)
            {
                totalLength += _weights[i].Rows * _weights[i].Columns + _biases[i].Length;
            }

            // Row-major [W0, b0, W1, b1, ...] layout, matching the optimizer's single parameter vector
            var parameterParts = new List<Vector<T>>(2 * _weights.Count);
            var gradientParts = new List<Vector<T>>(2 * _weights.Count);
            for (int i = 0; i < _weights.Count; i++)
            {
                var weights = RegressionEngineOps.FlattenRowMajor(_weights[i]);
                parameterParts.Add(weights);
                parameterParts.Add(_biases[i]);
                gradientParts.Add(PenalizedGradient(weightGradients[i], weights, scaleFactor));
                gradientParts.Add(Engine.Multiply(biasGradients[i], scaleFactor));
            }

            var flatParameters = totalLength == 0 ? new Vector<T>(0) : Vector<T>.Concatenate(parameterParts);
            var flatGradients = totalLength == 0
                ? new Vector<T>(0)
                : Vector<T>.Concatenate(gradientParts);

            var updated = JoinedParameterStep<T>.Run(gradientOptimizer, flatParameters, flatGradients);

            int offset = 0;
            for (int i = 0; i < _weights.Count; i++)
            {
                int weightCount = _weights[i].Rows * _weights[i].Columns;
                updated.AsSpan().Slice(offset, weightCount).CopyTo(_weights[i].AsWritableSpan());
                offset += weightCount;

                updated.AsSpan().Slice(offset, _biases[i].Length).CopyTo(_biases[i].AsWritableSpan());
                offset += _biases[i].Length;
            }

            return;
        }

        T learningRate = NumOps.FromDouble(_options.LearningRate);
        for (int i = 0; i < _weights.Count; i++)
        {
            var weights = RegressionEngineOps.FlattenRowMajor(_weights[i]);
            Vector<T> weightGradient = PenalizedGradient(weightGradients[i], weights, scaleFactor);
            Vector<T> avgBiasGradient = Engine.Multiply(biasGradients[i], scaleFactor);

            // For non-gradient-based optimizers, we'll use a simple update rule
            _weights[i] = RegressionEngineOps2.FromRowMajor(
                Engine.Subtract(weights, Engine.Multiply(weightGradient, learningRate)),
                _weights[i].Rows, _weights[i].Columns);
            _biases[i] = Engine.Subtract(_biases[i], Engine.Multiply(avgBiasGradient, learningRate));
        }
    }

    /// <summary>
    /// The gradient of the mean batch loss plus the penalty, for one layer's weights. Biases are not penalized. With the
    /// default mean squared error and an L2 penalty of <c>Strength</c> s, that is the objective of scikit-learn's
    /// <c>alpha</c> = s times half the batch size.
    /// </summary>
    private Vector<T> PenalizedGradient(Matrix<T> summedGradient, Vector<T> weights, T scaleFactor)
        => Regularization.Regularize(
            Engine.Multiply(RegressionEngineOps.FlattenRowMajor(summedGradient), scaleFactor), weights);

    /// <summary>
    /// Makes predictions for the given input data.
    /// </summary>
    /// <param name="X">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A vector of predicted values for each input example.</returns>
    /// <remarks>
    /// <para>
    /// This method performs a forward pass through the network for each input example and returns
    /// the predicted values.
    /// </para>
    /// <para>
    /// For Beginners:
    /// After training, this method is used to make predictions on new data. It runs each example through
    /// the trained network and returns the predicted values. This is like using what the network has learned
    /// to make educated guesses about new situations it hasn't seen before.
    /// </para>
    /// </remarks>
    /// <summary>
    /// NN uses OLS for standard regression — no optimizer parameter injection.
    /// </summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (_useOLS && _olsCoefficients is not null)
            return Enumerable.Range(0, _olsCoefficients.Length);

        // A trained network feeds every input into its first weight matrix, so all features are
        // active. The base implementation derives activity from the linear Coefficients vector,
        // which this model never populates — so once the network actually trains (rather than
        // returning an OLS fit), it reported no active features at all.
        if (_weights.Count > 0)
        {
            return Enumerable.Range(0, _weights[0].Columns);
        }

        return base.GetActiveFeatureIndices();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> X)
    {
        // OLS path for reliable regression predictions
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

        // The network is trained on standardized targets, so map its first output back to the
        // original response scale. With element-wise activations the whole batch goes through one matrix product per
        // layer; a vector activation (softmax and the like) must see one row at a time.
        if (ActivationsBatchElementwise())
        {
            var output = ForwardBatch(X, null);
            return Engine.Add(Engine.Multiply(output[output.Count - 1].GetColumn(0), _targetScale), Engine.Fill(X.Rows, _targetMean));
        }

        Vector<T> standardized = Vector<T>.Concatenate(X.GetRows().Select(row =>
        {
            List<Vector<T>> activations = ForwardPass(row);
            return activations[activations.Count - 1].GetSubVector(0, 1);
        }).ToList());

        return Engine.Add(Engine.Multiply(standardized, _targetScale), Engine.Fill(X.Rows, _targetMean));
    }

    /// <summary>
    /// Applies the appropriate activation function to the input vector.
    /// </summary>
    /// <param name="input">The input vector to apply the activation function to.</param>
    /// <param name="isOutputLayer">Whether the activation is for the output layer.</param>
    /// <returns>A new vector with the activation function applied to each element.</returns>
    /// <remarks>
    /// <para>
    /// This method applies either the output activation function or the hidden activation function
    /// to each element of the input vector, depending on the isOutputLayer parameter.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Activation functions introduce non-linearity into the network, allowing it to learn complex patterns.
    /// Different activation functions are often used for hidden layers versus the output layer, depending on
    /// the task. For example, in regression problems, the output layer might use a linear activation function,
    /// while hidden layers might use functions like ReLU (Rectified Linear Unit) or sigmoid.
    /// </para>
    /// </remarks>
    private Vector<T> ApplyActivation(Vector<T> input, bool isOutputLayer)
    {
        // First check if vector activation is available
        var vectorActivation = isOutputLayer
            ? _options.OutputVectorActivation
            : _options.HiddenVectorActivation;

        if (vectorActivation != null)
        {
            return vectorActivation.Activate(input);
        }

        // Fall back to scalar activation
        var scalarActivation = isOutputLayer
            ? _options.OutputActivationFunction
            : _options.HiddenActivationFunction;

        if (scalarActivation != null)
        {
            return input.Transform(x => scalarActivation.Activate(x));
        }

        // If no activation function is specified, return the input unchanged (identity function)
        return input;
    }

    /// <summary>
    /// Applies the derivative of the appropriate activation function to the input vector.
    /// </summary>
    /// <param name="input">The input vector to apply the activation function derivative to.</param>
    /// <param name="isOutputLayer">Whether the activation is for the output layer.</param>
    /// <returns>A new vector with the activation function derivative applied to each element.</returns>
    /// <remarks>
    /// <para>
    /// This method applies either the derivative of the output activation function or the derivative of the
    /// hidden activation function to each element of the input vector, depending on the isOutputLayer parameter.
    /// </para>
    /// <para>
    /// For Beginners:
    /// During the backward pass (learning process), the network needs to know how sensitive the output is to
    /// small changes in each neuron's value. This is calculated using the derivative of the activation function.
    /// The derivative tells us the rate of change at a specific point, which helps determine how much to adjust
    /// each weight and bias.
    /// </para>
    /// </remarks>
    private Vector<T> ApplyActivationDerivative(Vector<T> input, bool isOutputLayer)
    {
        // First check if scalar activation is available (most common case for element-wise operations)
        var scalarActivation = isOutputLayer
            ? _options.OutputActivationFunction
            : _options.HiddenActivationFunction;

        if (scalarActivation != null)
        {
            return input.Transform(x => scalarActivation.Derivative(x));
        }

        // Fall back to vector activation - Derivative returns a Jacobian matrix,
        // so we extract the diagonal for element-wise activation functions
        var vectorActivation = isOutputLayer
            ? _options.OutputVectorActivation
            : _options.HiddenVectorActivation;

        if (vectorActivation != null)
        {
            var jacobian = vectorActivation.Derivative(input);
            // Extract diagonal from Jacobian matrix for element-wise activation functions
            int size = Math.Min(jacobian.Rows, jacobian.Columns);
            return size == 0 ? new Vector<T>(0) : jacobian.GetSubMatrix(0, 0, size, size).Diagonal();
        }

        // If no activation function is specified, return ones (derivative of identity function)
        return input.Transform(_ => NumOps.One);
    }

    /// <summary>
    /// Gets the type of the model.
    /// </summary>
    /// <returns>The model type identifier for neural network regression.</returns>
    /// <remarks>
    /// <para>
    /// This method is used for model identification and serialization purposes.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method simply returns an identifier that indicates this is a neural network regression model.
    /// It's used internally by the library to keep track of different types of models.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Optimizes the model parameters using the provided training data.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// This method is called by the base class during the fitting process to optimize the model parameters.
    /// It simply calls the Train method to perform the optimization.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This is an internal method that's part of the model fitting process. It delegates the actual training
    /// to the Train method, which handles the details of updating the model parameters to fit the data.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        Train(x, y);
    }

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    /// <returns>A byte array containing the serialized model data.</returns>
    /// <remarks>
    /// <para>
    /// This method serializes both the base class data and the neural network specific data,
    /// including the layer sizes, weights, and biases.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Serialization converts the model's internal state into a format that can be saved to disk or
    /// transmitted over a network. This allows you to save a trained model and load it later without
    /// having to retrain it. Think of it like saving your progress in a video game.
    /// </para>
    /// </remarks>
    public override byte[] Serialize()
    {
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);

        // Serialize base class data
        byte[] baseData = base.Serialize();
        writer.Write(baseData.Length);
        writer.Write(baseData);

        // Serialize NeuralNetworkRegression specific data
        writer.Write(_options.LayerSizes.Count);
        foreach (var size in _options.LayerSizes)
        {
            writer.Write(size);
        }

        writer.Write(_weights.Count);
        foreach (var weight in _weights)
        {
            writer.Write(weight.Rows);
            writer.Write(weight.Columns);
            foreach (var value in weight.Flatten())
            {
                writer.Write(Convert.ToDouble(value));
            }
        }

        writer.Write(_biases.Count);
        foreach (var bias in _biases)
        {
            writer.Write(bias.Length);
            foreach (var value in bias)
            {
                writer.Write(Convert.ToDouble(value));
            }
        }

        // OLS state
        writer.Write(_useOLS);
        if (_useOLS && _olsCoefficients is not null)
        {
            writer.Write(_olsCoefficients.Length);
            double[] olsDoubles = Array.ConvertAll(_olsCoefficients.ToArray(), NumOps.ToDouble);
            for (int j = 0; j < olsDoubles.Length; j++)
                writer.Write(olsDoubles[j]);
            writer.Write(NumOps.ToDouble(_olsIntercept));
        }
        else { writer.Write(0); }

        // Append new state after the legacy payload. The magic/version pair makes the extension
        // self-identifying while allowing pre-scaling payloads to deserialize unchanged.
        writer.Write(TargetScalingTrailerMagic);
        writer.Write(TargetScalingTrailerVersion);
        writer.Write(NumOps.ToDouble(_targetMean));
        writer.Write(NumOps.ToDouble(_targetScale));

        return ms.ToArray();
    }


    /// <summary>
    /// Deserializes the model from a byte array.
    /// </summary>
    /// <param name="data">The byte array containing the serialized model data.</param>
    /// <remarks>
    /// <para>
    /// This method deserializes both the base class data and the neural network specific data,
    /// reconstructing the layer sizes, weights, and biases.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Deserialization is the opposite of serialization - it takes the saved model data and reconstructs
    /// the model's internal state. This allows you to load a previously trained model and use it to make
    /// predictions without having to retrain it. It's like loading a saved game to continue where you left off.
    /// </para>
    /// </remarks>
    public override void Deserialize(byte[] data)
    {
        using var ms = new MemoryStream(data);
        using var reader = new BinaryReader(ms);

        // Deserialize base class data
        int baseDataLength = reader.ReadInt32();
        byte[] baseData = reader.ReadBytes(baseDataLength);
        base.Deserialize(baseData);

        _hasFittedWeights = true;

        // Deserialize NeuralNetworkRegression specific data
        int layerCount = reader.ReadInt32();
        _options.LayerSizes = new List<int>();
        for (int i = 0; i < layerCount; i++)
        {
            _options.LayerSizes.Add(reader.ReadInt32());
        }

        int weightCount = reader.ReadInt32();
        _weights.Clear();
        for (int i = 0; i < weightCount; i++)
        {
            int rows = reader.ReadInt32();
            int cols = reader.ReadInt32();
            var weightDoubles = new double[rows * cols];
            for (int k = 0; k < weightDoubles.Length; k++)
            {
                weightDoubles[k] = reader.ReadDouble();
            }
            _weights.Add(RegressionEngineOps2.FromRowMajor(
                Vector<T>.Wrap(Array.ConvertAll(weightDoubles, NumOps.FromDouble)),
                rows, cols));
        }

        int biasCount = reader.ReadInt32();
        _biases.Clear();
        for (int i = 0; i < biasCount; i++)
        {
            int length = reader.ReadInt32();
            var biasDoubles = new double[length];
            for (int j = 0; j < length; j++)
            {
                biasDoubles[j] = reader.ReadDouble();
            }
            _biases.Add(Vector<T>.Wrap(Array.ConvertAll(biasDoubles, NumOps.FromDouble)));
        }

        // OLS state
        _useOLS = reader.ReadBoolean();
        int olsCount = reader.ReadInt32();
        if (olsCount > 0)
        {
            var olsDoubles = new double[olsCount];
            for (int j = 0; j < olsCount; j++)
                olsDoubles[j] = reader.ReadDouble();
            _olsCoefficients = Vector<T>.Wrap(Array.ConvertAll(olsDoubles, NumOps.FromDouble));
            _olsIntercept = NumOps.FromDouble(reader.ReadDouble());
        }

        _targetMean = NumOps.Zero;
        _targetScale = NumOps.One;
        if (ms.Position != ms.Length)
        {
            const int trailerHeaderBytes = sizeof(int) + sizeof(int);
            const int trailerValueBytes = sizeof(double) + sizeof(double);
            if (ms.Length - ms.Position < trailerHeaderBytes)
            {
                throw new InvalidDataException("The neural-regression target-scaling trailer is truncated.");
            }

            int magic = reader.ReadInt32();
            int version = reader.ReadInt32();
            if (magic != TargetScalingTrailerMagic)
            {
                throw new InvalidDataException("The neural-regression payload has an unknown trailing section.");
            }
            if (version != TargetScalingTrailerVersion)
            {
                throw new InvalidDataException($"Unsupported neural-regression target-scaling version {version}.");
            }
            if (ms.Length - ms.Position != trailerValueBytes)
            {
                throw new InvalidDataException("The neural-regression target-scaling trailer has an invalid length.");
            }

            _targetMean = NumOps.FromDouble(reader.ReadDouble());
            _targetScale = NumOps.FromDouble(reader.ReadDouble());
        }
    }

    /// <summary>
    /// Creates a new instance of the Neural Network Regression model with the same configuration.
    /// </summary>
    /// <returns>A new instance of the Neural Network Regression model.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the creation fails or required components are null.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a deep copy of the current Neural Network Regression model, including its 
    /// layer structure, weights, biases, optimizer configuration, and regularization settings.
    /// The new instance is completely independent of the original, allowing modifications without
    /// affecting the original model.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method creates an exact copy of your trained neural network.
    /// 
    /// Think of it like cloning your neural network with all its learned knowledge:
    /// - It copies the structure (how many neurons in each layer)
    /// - It duplicates all the connection strengths (weights) between neurons
    /// - It preserves all the bias values for each neuron
    /// - It maintains the same learning algorithm (optimizer) and settings
    /// 
    /// Creating a copy is useful when you want to:
    /// - Create a backup before further training or experimentation
    /// - Create variations of the same model for different purposes
    /// - Share the model with others while keeping your original intact
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        var newModel = new NeuralNetworkRegression<T>(CopyOptions(_options), Regularization);

        // Clear the auto-initialized weights and biases
        newModel._weights.Clear();
        newModel._biases.Clear();

        // Deep copy all weight matrices
        foreach (var weight in _weights)
        {
            newModel._weights.Add(weight.Clone());
        }

        // Deep copy all bias vectors
        foreach (var bias in _biases)
        {
            newModel._biases.Add(bias.Clone());
        }

        return newModel;
    }

    private static NeuralNetworkRegressionOptions<T, Matrix<T>, Vector<T>> CopyOptions(
        NeuralNetworkRegressionOptions<T, Matrix<T>, Vector<T>> source)
    {
        return new NeuralNetworkRegressionOptions<T, Matrix<T>, Vector<T>>(source);
    }
}
