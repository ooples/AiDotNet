using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Preprocessing;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Quantum Neural Network, which combines quantum computing principles with neural network architecture.
/// </summary>
/// <remarks>
/// <para>
/// A Quantum Neural Network (QNN) is a neural network architecture that leverages quantum computing principles
/// to potentially solve certain problems more efficiently than classical neural networks. It uses quantum bits (qubits)
/// instead of classical bits, allowing it to process information in ways not possible with traditional neural networks.
/// </para>
/// <para><b>For Beginners:</b> A Quantum Neural Network combines ideas from quantum computing with neural networks.
/// 
/// Think of it like upgrading from a regular calculator to a special calculator with new abilities:
/// - Regular neural networks use normal bits (0 or 1)
/// - Quantum neural networks use quantum bits or "qubits" that can be 0, 1, or both at the same time
/// - This "both at the same time" property (called superposition) gives quantum networks special abilities
/// - These networks might solve certain problems much faster than regular neural networks
/// 
/// For example, a quantum neural network might find patterns in complex data or optimize solutions
/// in ways that would be extremely difficult for traditional neural networks.
/// 
/// While the math behind quantum computing is complex, you can think of a quantum neural network
/// as having the potential to explore many possible solutions simultaneously rather than one at a time.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new QuantumNeuralNetwork&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelDomain(ModelDomain.Science)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Parameterized Quantum Circuits as Machine Learning Models", "https://arxiv.org/abs/1906.07682")]
public partial class QuantumNeuralNetwork<T> : VectorModelLayoutBase<T>
{
    private readonly QuantumNeuralNetworkOptions _options;

    /// <summary>
    /// Gets or sets the number of qubits used in the quantum neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The number of qubits determines the dimensionality of the quantum state space that the network
    /// can operate in. Each additional qubit doubles the size of this state space, allowing the network
    /// to represent more complex quantum states but also increasing computational requirements.
    /// </para>
    /// <para><b>For Beginners:</b> This represents how many quantum bits (qubits) the network uses.
    /// 
    /// The number of qubits is important because:
    /// - Each qubit exponentially increases the computing power
    /// - With n qubits, the network can represent 2^n states simultaneously
    /// - More qubits allow the network to solve more complex problems
    /// - But more qubits also make the network harder to simulate on classical computers
    /// 
    /// For example, with just 10 qubits, a quantum neural network can represent 1,024 states at once.
    /// With 20 qubits, it can represent over 1 million states simultaneously!
    /// </para>
    /// </remarks>
    private int _numQubits;

    /// <summary>
    /// The preprocessing pipeline that handles data transformation for quantum state preparation.
    /// </summary>
    private readonly PreprocessingPipeline<T, Tensor<T>, Tensor<T>>? _preprocessingPipeline;

    /// <summary>
    /// Initializes a new instance of the <see cref="QuantumNeuralNetwork{T}"/> class with the specified architecture and number of qubits.
    /// </summary>
    /// <param name="architecture">The neural network architecture to use for the QNN.</param>
    /// <param name="numQubits">The number of qubits to use in the quantum neural network.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Quantum Neural Network with the specified architecture and number of qubits.
    /// It initializes the network layers based on the architecture, or creates default quantum network layers if
    /// no specific layers are provided.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up the Quantum Neural Network with its basic components.
    /// 
    /// When creating a new QNN:
    /// - architecture: Defines the overall structure of the neural network
    /// - numQubits: Sets how many quantum bits the network will use
    /// 
    /// The constructor prepares the network by either:
    /// - Using the specific layers provided in the architecture, or
    /// - Creating default layers designed for quantum processing if none are specified
    /// 
    /// This is like setting up a specialized calculator before you start using it for calculations.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public QuantumNeuralNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1),
            numQubits: 4)
    {
    }

    public QuantumNeuralNetwork(NeuralNetworkArchitecture<T> architecture, int numQubits,
        PreprocessingPipeline<T, Tensor<T>, Tensor<T>>? preprocessingPipeline = null, ILossFunction<T>? lossFunction = null,
        QuantumNeuralNetworkOptions? options = null) :
        // The quantum layers measure their own circuits (QuantumLayer returns |U psi|^2), and the classical
        // readout head's output is what Predict returns, unsquared. So the default loss is the task's ordinary
        // loss on that readout, as for any other network. (The former default, BornRuleMseLoss, squared the
        // readout to match a Predict that ran the Born rule on it a second time.)
        base(architecture, lossFunction ?? DefaultLoss(architecture))
    {
        _options = options ?? new QuantumNeuralNetworkOptions();
        Options = _options;
        _numQubits = numQubits;
        _preprocessingPipeline = preprocessingPipeline;

        InitializeLayers();
    }

    /// <summary>
    /// The default loss for the head the network will have. The generated quantum stack ends in softmax for multi-class
    /// and sigmoid for binary classification (probability losses), and in identity for every other task, whose raw
    /// readout takes the with-logits form of the task's loss (a probability cross-entropy on raw scores clamps them
    /// and takes their logs). Supplied layers define their own head, so they keep the task's probability loss.
    /// </summary>
    private static ILossFunction<T> DefaultLoss(NeuralNetworkArchitecture<T> architecture)
    {
        if (architecture.Layers is { Count: > 0 }
            || architecture.TaskType is Enums.NeuralNetworkTaskType.MultiClassClassification
                or Enums.NeuralNetworkTaskType.BinaryClassification)
            return NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        return NeuralNetworkHelper<T>.GetDefaultLogitsLossFunction(architecture.TaskType);
    }

    /// <summary>
    /// Initializes the neural network layers based on the provided architecture or default configuration.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the neural network layers for the Quantum Neural Network. If the architecture
    /// provides specific layers, those are used. Otherwise, a default configuration optimized for quantum
    /// processing is created based on the number of qubits specified during initialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the building blocks of the neural network.
    /// 
    /// When initializing layers:
    /// - If the user provided specific layers, those are used
    /// - Otherwise, default layers suitable for quantum neural networks are created automatically
    /// - The system checks that any custom layers will work properly with quantum computations
    /// 
    /// Layers are like the different processing stages in the neural network.
    /// For a quantum neural network, these layers are designed to work with quantum principles,
    /// allowing the network to take advantage of quantum effects like superposition and entanglement.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Use default layer configuration if no layers are provided
            Layers.AddRange(LayerHelper<T>.CreateDefaultQuantumNetworkLayers(Architecture, _numQubits, _options.NumLayers));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Makes a prediction using the quantum neural network for the given input.
    /// </summary>
    /// <param name="input">The input tensor to make a prediction for.</param>
    /// <returns>The predicted output tensor.</returns>
    /// <remarks>
    /// <para>
    /// This method performs a forward pass through the quantum neural network, applying quantum operations
    /// simulated on classical hardware.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is where the quantum neural network processes input data and makes a prediction.
    /// It simulates quantum operations on a classical computer, giving an approximation of how a true
    /// quantum computer might behave.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Handle single-sample (any rank with matching total elements) and batched [batchSize, ...] inputs.
        var expectedShape = Architecture.GetInputShape();
        var workingInput = input;

        int expectedElements = expectedShape.Aggregate(1, (a, b) => a * b);
        int inputElements = input.Length;
        bool isBatched = input.Rank >= 2
            && input.Shape[0] > 0
            && inputElements == input.Shape[0] * expectedElements
            && (input.Shape[0] > 1 || input.Rank == expectedShape.Length + 1);

        if (isBatched)
        {
            int batchSize = input.Shape[0];
            if (input.Rank != 2 || input.Shape[1] != expectedElements)
            {
                workingInput = input.Reshape([batchSize, expectedElements]);
            }
        }
        else if (inputElements == expectedElements && !input._shape.SequenceEqual(expectedShape))
        {
            workingInput = input.Reshape(expectedShape);
        }
        else if (inputElements != expectedElements)
        {
            throw new ArgumentException($"Input has {inputElements} elements but expected {expectedElements} elements.");
        }

        return Accelerate(input, () =>
        {
            // Amplitude-encode the input, then run the layers on its (real) amplitudes, exactly as training does
            // (PrepareTrainingPair). The quantum layers measure their own circuits; what the last layer returns is
            // the classical readout (regression values or logits), not a quantum state. Running the Born rule on it
            // (as this used to) returned y_i^2, so a regression network could never predict a negative value.
            var output = ExtractRealPart(PrepareQuantumState(workingInput));
            foreach (var layer in Layers)
            {
                output = layer.Forward(output);
            }

            if (isBatched)
            {
                int batchSize = workingInput.Shape[0];
                int perSample = Math.Max(1, output.Length / batchSize);
                return Engine.Reshape(output, new[] { batchSize, perSample });
            }

            return Engine.Reshape(output, new[] { output.Length });
        });
    }

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer =>
        _trainOptimizer ??= new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

    /// <inheritdoc/>
    /// <remarks>The input is encoded as a quantum state; the network trains on its real part.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (ExtractRealPart(PrepareQuantumState(input)), target);

    /// <summary>
    /// Retrieves metadata about the quantum neural network model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the network.</returns>
    /// <remarks>
    /// <para>
    /// This method collects and returns various pieces of information about the quantum neural network's
    /// structure and configuration.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This provides a summary of the quantum neural network's setup, including
    /// its structure, the number of qubits it uses, and other important details. It's like getting
    /// a blueprint of the network's current state.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "InputShape", Architecture.GetInputShape() },
                { "OutputShape", Layers[Layers.Count - 1].GetOutputShape() },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() },
                { "NumberOfQubits", _numQubits }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }





    /// <summary>
    /// Prepares a quantum state from a classical input tensor.
    /// </summary>
    /// <param name="input">The classical input tensor.</param>
    /// <returns>A complex tensor representing the quantum state.</returns>
    /// <remarks>
    /// <para>
    /// This method normalizes the input and converts it into a quantum state representation.
    /// Each classical value is transformed into a complex amplitude, where the magnitude is
    /// the square root of the normalized input value, and the phase is set to zero.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is like translating regular numbers into a special "quantum language".
    /// It takes your input and turns it into a form that a quantum system can understand and process.
    /// </para>
    /// </remarks>
    private Tensor<Complex<T>> PrepareQuantumState(Tensor<T> input)
    {
        // Ensure input is 2D for preprocessing pipeline (reshape 1D [n] to [1, n])
        var workingInput = input.Shape.Length == 1
            ? input.Reshape([1, input.Shape[0]])
            : input;

        // Apply preprocessing pipeline if configured
        var processedInput = _preprocessingPipeline is not null
            ? _preprocessingPipeline.Transform(workingInput)
            : workingInput;

        if (processedInput.Length == 0)
            throw new ArgumentException("Quantum state input must contain at least one value.", nameof(input));

        // Batched [batchSize, features] path: amplitude-encode each sample independently so batch rows
        // do not leak into each other's L2 normalization and preserve [batchSize, features] shape.
        // Do not treat an input whose shape matches the single-sample Architecture input shape as a batch.
        var archInputShape = Architecture.GetInputShape();
        bool matchesSingleSampleShape = archInputShape is { Length: >= 2 }
            && archInputShape.Length == input.Rank
            && archInputShape.SequenceEqual(input.Shape.ToArray());
        if (input.Rank >= 2 && processedInput.Rank >= 2 && processedInput.Shape[0] > 1 && !matchesSingleSampleShape)
        {
            int batchSize = processedInput.Shape[0];
            int features = processedInput.Length / batchSize;
            using var batchNoGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var flatAll = Engine.Reshape(processedInput, new[] { processedInput.Length });
            var batchNonFinite = Engine.TensorAddScalar(
                Engine.TensorNegate(Engine.TensorEquals(Engine.TensorSubtract(flatAll, flatAll), NumOps.Zero)), NumOps.One);
            if (NumOps.GreaterThan(Engine.TensorMaxValue(batchNonFinite), NumOps.Zero))
            {
                int firstBad = Engine.TensorArgMax(batchNonFinite, 0).ToArray()[0];
                throw new ArgumentException(
                    $"Quantum state input contains a non-finite value at index {firstBad}.",
                    nameof(input));
            }

            var rows2D = Engine.Reshape(processedInput, new[] { batchSize, features });
            var encodedRows = new Tensor<T>[batchSize];
            var uniformVal = NumOps.Divide(NumOps.One, NumOps.Sqrt(NumOps.FromDouble(features)));
            for (int b = 0; b < batchSize; b++)
            {
                var row = Engine.TensorSlice(rows2D, new[] { b, 0 }, new[] { 1, features });
                encodedRows[b] = NormalizeAmplitudeRow(row, features, uniformVal);
            }

            var batchAmplitudes = Engine.TensorConcatenate(encodedRows, axis: 0);
            return Engine.TensorComplex(batchAmplitudes, new Tensor<T>(new[] { batchSize, features }));
        }

        // Flatten back to 1D for single-sample quantum state preparation
        var flatInput = processedInput.Shape.Length > 1
            ? processedInput.Reshape([processedInput.Length])
            : processedInput;

        // AMPLITUDE ENCODING, NORMALIZED. This previously took Sqrt of the raw feature value, which
        // is only defined when every feature is non-negative AND already sums to one. Neither holds
        // for a general input: a single negative feature makes Sqrt return NaN, and that NaN then
        // flows through every layer into the Born-rule measurement below, so the network emitted NaN
        // for ordinary inputs (issue N1 — non-finite training). It also produced states whose
        // probabilities did not sum to one, which is not a valid quantum state at all.
        //
        // The standard construction is to normalise the feature vector to unit L2 norm and use it
        // directly as the amplitudes — this is what Qiskit's `initialize` and PennyLane's
        // `AmplitudeEmbedding` do. It is total on real inputs (no NaN for any finite vector), keeps
        // the sign information that Sqrt discarded, and guarantees sum |psi_i|^2 == 1, so
        // the encoded amplitudes form a genuine probability distribution.
        // Scale by the largest magnitude before squaring. Squaring a finite float/double near its
        // maximum can overflow even though the input itself is valid; normalizing by that overflowed
        // norm collapses every amplitude to zero. The scaled values are bounded by one, so both the
        // accumulation and the final two-step division remain finite.
        int length = flatInput.Length;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();  // detached, as before
        var values = Engine.Reshape(flatInput, new[] { length });

        // x - x is 0 exactly for finite values and NaN for NaN/infinity; report the first offender.
        var nonFinite = Engine.TensorAddScalar(
            Engine.TensorNegate(Engine.TensorEquals(Engine.TensorSubtract(values, values), NumOps.Zero)), NumOps.One);
        if (NumOps.GreaterThan(Engine.TensorMaxValue(nonFinite), NumOps.Zero))
        {
            int firstBad = Engine.TensorArgMax(nonFinite, 0).ToArray()[0];
            throw new ArgumentException(
                $"Quantum state input contains a non-finite value at index {firstBad}.",
                nameof(input));
        }

        var maxMagnitude = Engine.TensorMaxValue(Engine.TensorAbs(values));

        if (!NumOps.GreaterThan(maxMagnitude, NumOps.Zero))
            return CreateUniformQuantumState(length);

        // Amplitude encoding: scale by the max magnitude first (overflow-safe), then L2-normalise.
        var scaled = Engine.TensorDivide(values, Engine.TensorFullLike(values, maxMagnitude));
        var scaledNorm = NumOps.Sqrt(Engine.TensorSum(Engine.TensorMultiply(scaled, scaled)));
        var amplitudes = Engine.TensorDivideScalar(scaled, scaledNorm);
        return Engine.TensorComplex(amplitudes, new Tensor<T>(new[] { length }));
    }

    private Tensor<T> NormalizeAmplitudeRow(Tensor<T> row, int features, T uniformVal)
    {
        var rowMax = Engine.TensorMaxValue(Engine.TensorAbs(row));
        if (!NumOps.GreaterThan(rowMax, NumOps.Zero))
        {
            var uniformRow = new Tensor<T>(new[] { 1, features });
            uniformRow.Fill(uniformVal);
            return uniformRow;
        }

        var rowScaled = Engine.TensorDivide(row, Engine.TensorFullLike(row, rowMax));
        var rowNorm = NumOps.Sqrt(Engine.TensorSum(Engine.TensorMultiply(rowScaled, rowScaled)));
        return Engine.TensorDivideScalar(rowScaled, rowNorm);
    }

    private Tensor<Complex<T>> CreateUniformQuantumState(int length)
    {
        var uniform = NumOps.Divide(NumOps.One, NumOps.Sqrt(NumOps.FromDouble(length)));
        var amplitudes = new Tensor<T>(new[] { length });
        amplitudes.Fill(uniform);
        return Engine.TensorComplex(amplitudes, new Tensor<T>(new[] { length }));
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainOptimizer;

    /// <summary>
    /// Calculates the loss between the predicted output and the expected output.
    /// </summary>
    /// <param name="prediction">The predicted output tensor.</param>
    /// <param name="expectedOutput">The expected output tensor.</param>
    /// <returns>The calculated loss value.</returns>
    /// <remarks>
    /// <para>
    /// This method uses the specified loss function to calculate how far off the network's
    /// prediction is from the expected output.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This measures how "wrong" the network's guess is. A lower number
    /// means the network is doing better at predicting the correct output.
    /// </para>
    /// </remarks>
    private T CalculateLoss(Tensor<T> prediction, Tensor<T> expectedOutput)
    {
        return LossFunction.CalculateLoss(prediction.ToVector(), expectedOutput.ToVector());
    }

    /// <summary>
    /// Extracts the real part from a complex-valued tensor.
    /// </summary>
    /// <param name="complexTensor">The complex-valued tensor.</param>
    /// <returns>A real-valued tensor containing the real parts of the complex tensor.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new real-valued tensor by extracting the real part of each complex number
    /// in the input tensor.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is like focusing on just one part of our special quantum numbers.
    /// We're taking the "regular" part and ignoring the "imaginary" part for certain calculations.
    /// </para>
    /// </remarks>
    private Tensor<T> ExtractRealPart(Tensor<Complex<T>> complexTensor)
    {
        // Fresh, detached tensor as before.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            return Engine.Reshape(Engine.TensorReal(complexTensor), complexTensor._shape);
    }

    /// <summary>
    /// Converts a real-valued vector to a complex-valued tensor.
    /// </summary>
    /// <param name="realVector">The real-valued vector to convert.</param>
    /// <returns>A complex-valued tensor with zero imaginary parts.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new complex tensor where each element's real part is set to the
    /// corresponding value from the input vector, and the imaginary part is set to zero.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is similar to the other conversion method, but it works with
    /// a different type of input (a vector instead of a tensor). It's another way of preparing
    /// our numbers for quantum-style calculations.
    /// </para>
    /// </remarks>
    private Tensor<Complex<T>> ConvertToComplexTensor(Vector<T> realVector)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            return Engine.TensorComplex(Tensor<T>.FromVector(realVector), new Tensor<T>(new[] { realVector.Length }));
    }
}
