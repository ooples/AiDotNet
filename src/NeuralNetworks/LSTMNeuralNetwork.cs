using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Long Short-Term Memory (LSTM) Neural Network, which is specialized for processing
/// sequential data like text, time series, or audio.
/// </summary>
/// <remarks>
/// <para>
/// Long Short-Term Memory networks are a special kind of recurrent neural network designed to overcome
/// the vanishing gradient problem that traditional RNNs face. LSTMs have a complex internal structure 
/// with specialized "gates" that regulate the flow of information, allowing them to remember patterns
/// over long sequences and selectively forget irrelevant information.
/// </para>
/// <para><b>For Beginners:</b> An LSTM Neural Network is a special type of neural network designed for understanding sequences and patterns that unfold over time.
/// 
/// Think of an LSTM like a smart notepad that can:
/// - Remember important information for long periods
/// - Forget irrelevant details
/// - Update its notes with new information
/// - Decide what parts of its memory to use for making predictions
/// 
/// For example, when processing a sentence like "The clouds are in the sky", an LSTM can:
/// - Remember "The clouds" as the subject even after seeing several more words
/// - Understand that "are" should agree with the plural "clouds" 
/// - Predict that "sky" might come after "in the" because clouds are typically in the sky
/// 
/// LSTMs are particularly good at:
/// - Text generation and language modeling
/// - Speech recognition
/// - Time series prediction (like stock prices or weather)
/// - Translation between languages
/// - Any task where the order of data matters and patterns may span across long sequences
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 20, 10 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new LSTMNeuralNetwork&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Long Short-Term Memory", "https://www.bioinf.jku.at/publications/older/2604.pdf", Year = 1997, Authors = "Sepp Hochreiter, Jurgen Schmidhuber")]
public partial class LSTMNeuralNetwork<T> : SequenceModelLayoutBase<T>
{
    private readonly LSTMOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    // Builds one LSTM layer of a given width with the activations the constructor was given.
    private readonly Func<int, LSTMLayer<T>> _createLstm;

    /// <summary>
    /// Creates a new LSTM Neural Network with customizable loss and activation functions,
    /// using scalar activation functions.
    /// </summary>
    /// <param name="architecture">
    /// The architecture configuration that defines how the network is structured.
    /// </param>
    /// <param name="lossFunction">
    /// The loss function to use for training the network. If null, Mean Squared Error will be used.
    /// </param>
    /// <param name="outputActivation">
    /// The scalar activation function to apply to LSTM cell state outputs. If null, a hyperbolic tangent (tanh)
    /// activation will be used.
    /// </param>
    /// <param name="forgetGateActivation">
    /// The activation function to apply to the forget gate. If null, sigmoid will be used.
    /// </param>
    /// <param name="inputGateActivation">
    /// The activation function to apply to the input gate. If null, sigmoid will be used.
    /// </param>
    /// <param name="cellGateActivation">
    /// The activation function to apply to the cell gate. If null, tanh will be used.
    /// </param>
    /// <param name="outputGateActivation">
    /// The activation function to apply to the output gate. If null, sigmoid will be used.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor allows full customization of the LSTM network's activation functions and loss function.
    /// Each gate in the LSTM cell can have a different activation function, allowing for experimentation
    /// with novel LSTM architectures.
    /// </para>
    /// <para><b>For Beginners:</b> This constructor gives you complete control over your LSTM network.
    /// 
    /// You can customize:
    /// - The loss function (how the network measures errors)
    /// - The output activation (how cell states are transformed to outputs)
    /// - Each gate's activation function:
    ///   * Forget gate: Controls what information to discard from the cell state
    ///   * Input gate: Controls what new information to store in the cell state
    ///   * Cell gate: Creates candidate values that could be added to the state
    ///   * Output gate: Controls what parts of the cell state to output
    /// 
    /// This level of customization is useful for advanced users experimenting with
    /// different LSTM variants or optimizing for specific tasks.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public LSTMNeuralNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1), outputActivation: (IActivationFunction<T>?)null)
    {
    }

    public LSTMNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        IActivationFunction<T>? outputActivation = null,
        IActivationFunction<T>? forgetGateActivation = null,
        IActivationFunction<T>? inputGateActivation = null,
        IActivationFunction<T>? cellGateActivation = null,
        IActivationFunction<T>? outputGateActivation = null,
        LSTMOptions? options = null) :
        base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType),
            (options ??= new LSTMOptions()).MaxGradNorm)
    {
        _options = options ?? new LSTMOptions();
        _options.Validate();
        Options = _options;

        var cell = SameActivation<IActivationFunction<T>>(new TanhActivation<T>(), "cell and output",
            cellGateActivation, outputActivation);
        var gate = SameActivation<IActivationFunction<T>>(new SigmoidActivation<T>(), "forget, input and output gate",
            forgetGateActivation, inputGateActivation, outputGateActivation);
        _createLstm = hiddenSize => new LSTMLayer<T>(hiddenSize, cell, gate);

        InitializeLayers();
    }

    /// <summary>
    /// Creates an LSTM with a supplied optimizer. The scalar cell activation also applies to the output,
    /// and the forget, input and output gates share the gate activation.
    /// </summary>
    public LSTMNeuralNetwork(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction,
        IActivationFunction<T>? cellActivation,
        IActivationFunction<T>? gateActivation,
        LSTMOptions? options)
        : this(architecture, lossFunction, cellActivation, gateActivation, gateActivation,
            cellActivation, gateActivation, options)
    {
        _optimizer = optimizer;
        if (_optimizer is not null)
        {
            SetBaseTrainOptimizer(_optimizer);
        }
    }

    /// <summary>
    /// Creates a new LSTM Neural Network with customizable loss and activation functions,
    /// using vector activation functions.
    /// </summary>
    /// <param name="architecture">
    /// The architecture configuration that defines how the network is structured.
    /// </param>
    /// <param name="lossFunction">
    /// The loss function to use for training the network. If null, Mean Squared Error will be used.
    /// </param>
    /// <param name="outputVectorActivation">
    /// The vector activation function to apply to LSTM cell state outputs. If null, a hyperbolic tangent (tanh)
    /// activation will be used.
    /// </param>
    /// <param name="forgetGateVectorActivation">
    /// The activation function to apply to the forget gate. If null, sigmoid will be used.
    /// </param>
    /// <param name="inputGateVectorActivation">
    /// The activation function to apply to the input gate. If null, sigmoid will be used.
    /// </param>
    /// <param name="cellGateVectorActivation">
    /// The activation function to apply to the cell gate. If null, tanh will be used.
    /// </param>
    /// <param name="outputGateVectorActivation">
    /// The activation function to apply to the output gate. If null, sigmoid will be used.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor allows full customization of the LSTM network's activation functions and loss function.
    /// Each gate in the LSTM cell can have a different activation function, allowing for experimentation
    /// with novel LSTM architectures.
    /// </para>
    /// <para><b>For Beginners:</b> This constructor gives you complete control over your LSTM network.
    /// 
    /// You can customize:
    /// - The loss function (how the network measures errors)
    /// - The output activation (how cell states are transformed to outputs)
    /// - Each gate's activation function:
    ///   * Forget gate: Controls what information to discard from the cell state
    ///   * Input gate: Controls what new information to store in the cell state
    ///   * Cell gate: Creates candidate values that could be added to the state
    ///   * Output gate: Controls what parts of the cell state to output
    /// 
    /// This level of customization is useful for advanced users experimenting with
    /// different LSTM variants or optimizing for specific tasks.
    /// </para>
    /// </remarks>
    public LSTMNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        IVectorActivationFunction<T>? outputVectorActivation = null,
        IVectorActivationFunction<T>? forgetGateVectorActivation = null,
        IVectorActivationFunction<T>? inputGateVectorActivation = null,
        IVectorActivationFunction<T>? cellGateVectorActivation = null,
        IVectorActivationFunction<T>? outputGateVectorActivation = null,
        LSTMOptions? options = null) :
        base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType),
            (options ??= new LSTMOptions()).MaxGradNorm)
    {
        _options = options ?? new LSTMOptions();
        _options.Validate();
        Options = _options;

        var cell = SameActivation<IVectorActivationFunction<T>>(new TanhActivation<T>(), "cell and output",
            cellGateVectorActivation, outputVectorActivation);
        var gate = SameActivation<IVectorActivationFunction<T>>(new SigmoidActivation<T>(), "forget, input and output gate",
            forgetGateVectorActivation, inputGateVectorActivation, outputGateVectorActivation);
        bool standard = cellGateVectorActivation is null && outputVectorActivation is null && forgetGateVectorActivation is null
            && inputGateVectorActivation is null && outputGateVectorActivation is null;
        _createLstm = hiddenSize => standard
            ? new LSTMLayer<T>(hiddenSize, new TanhActivation<T>(), new SigmoidActivation<T>() as IActivationFunction<T>)
            : new LSTMLayer<T>(hiddenSize, cell, gate);

        InitializeLayers();
    }

    /// <summary>
    /// Creates an LSTM with a supplied optimizer. The vector cell activation also applies to the output,
    /// and the forget, input and output gates share the gate activation.
    /// </summary>
    public LSTMNeuralNetwork(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction,
        IVectorActivationFunction<T>? cellVectorActivation,
        IVectorActivationFunction<T>? gateVectorActivation,
        LSTMOptions? options)
        : this(architecture, lossFunction, cellVectorActivation, gateVectorActivation, gateVectorActivation,
            cellVectorActivation, gateVectorActivation, options)
    {
        _optimizer = optimizer;
        if (_optimizer is not null)
        {
            SetBaseTrainOptimizer(_optimizer);
        }
    }

    private protected override double? DefaultBaseOptimizerLearningRate => _options.LearningRate;

    // An LSTM layer has one activation for its cell values and one for its three gates.
    private static TActivation SameActivation<TActivation>(TActivation standard, string places, params TActivation?[] given)
        where TActivation : class
    {
        var used = given.Select(activation => activation ?? standard).ToArray();
        if (used.Any(activation => activation.GetType() != used[0].GetType()))
        {
            throw new NotSupportedException(
                $"The {places} activations of an LSTM layer must be the same function, but got " +
                $"{string.Join(", ", used.Select(activation => activation.GetType().Name))}. Supported: one activation for the cell and " +
                "the output (default tanh) and one for the forget, input and output gates (default sigmoid). Pass it for each of them.");
        }

        return used[0];
    }

    /// <summary>
    /// Sets up the layers of the LSTM network based on the provided architecture.
    /// If no layers are specified in the architecture, default LSTM layers will be created.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method initializes the network layers according to the provided architecture. If the architecture
    /// includes a specific set of layers, those are used directly. Otherwise, the method creates a default
    /// LSTM layer configuration, which typically includes embeddings (for text data), one or more LSTM layers,
    /// and appropriate output layers based on the task type.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the building blocks of your LSTM network.
    /// 
    /// When initializing the network:
    /// - If you provided specific layers in the architecture, those are used
    /// - If not, the network creates standard LSTM layers automatically
    /// 
    /// The standard LSTM setup typically includes:
    /// 1. Input processing layers (like embedding layers for text)
    /// 2. One or more LSTM layers that process the sequence
    /// 3. Output layers that produce the final prediction
    /// 
    /// This is like assembling all the components of your network before training begins.
    /// Each layer has a specific role in processing your sequential data.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultLSTMNetworkLayers(Architecture, _options, _createLstm));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Processes input through the LSTM network to generate predictions.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor after processing through the LSTM network.</returns>
    /// <remarks>
    /// <para>
    /// This method implements a forward pass through the LSTM network. It handles both single inputs
    /// and batched sequences, processing the data through each layer while managing the LSTM's
    /// internal state. For sequential data, it processes the input step by step while carrying the
    /// hidden state across time steps.
    /// </para>
    /// <para><b>For Beginners:</b> This method processes your data through the LSTM network to make predictions.
    /// 
    /// The prediction process works like this:
    /// 1. Data enters the network (like a sequence of words or time series data)
    /// 2. Each LSTM layer processes the sequence step by step, maintaining internal state
    /// 3. The network remembers important information while processing the sequence
    /// 4. Finally, the output layers convert the LSTM's final state into the desired output format
    /// 
    /// Unlike standard neural networks, LSTMs can "remember" information from earlier in the sequence
    /// when making predictions later in the sequence, which is crucial for tasks like text understanding
    /// or time series forecasting.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Set to inference mode
        SetTrainingMode(false);

        // Simple layer-by-layer forward pass (wrapped in the #1622 verify-then-trust compiled gate;
        // no-op unless acceleration is engaged). Each layer (including LSTM layers) handles its own
        // time-stepping internally — matching the industry-standard approach used by GRU networks.
        return Accelerate(input, () =>
        {
            var current = input;

            for (int i = 0; i < Layers.Count; i++)
            {
                var layer = Layers[i];
                if (layer is LSTMLayer<T> recurrent && i + 1 < Layers.Count &&
                    Layers[i + 1] is SequenceTokenSliceLayer<T> { CanConsumeLastHiddenState: true } &&
                    recurrent.TryForwardLastHiddenState(current, out var last))
                {
                    current = last;
                    i++;
                }
                else
                {
                    current = layer.Forward(current);
                }
            }

            return current;
        });
    }

    /// <summary>
    /// Determines if a layer is an LSTM layer or any other type of recurrent layer.
    /// </summary>
    /// <param name="layer">The layer to check.</param>
    /// <returns>True if the layer is a recurrent layer; otherwise, false.</returns>
    private bool IsLSTMLayer(ILayer<T> layer)
    {
        // Check for specific layer type implementations
        if (layer is LSTMLayer<T> || layer is RecurrentLayer<T> || layer is GRULayer<T>)
        {
            return true;
        }

        // Check for custom layer types that might include LSTM in their name
        string layerType = layer.GetType().Name;
        return layerType.Contains("LSTM") ||
               layerType.Contains("Recurrent") ||
               layerType.Contains("GRU");
    }

    /// <summary>
    /// Gets metadata about the LSTM model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the LSTM model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns comprehensive metadata about the LSTM model, including its architecture,
    /// layer configuration, and other relevant parameters. This information is useful for model
    /// management, tracking experiments, and reporting.
    /// </para>
    /// <para><b>For Beginners:</b> This provides detailed information about your LSTM network.
    /// 
    /// The metadata includes:
    /// - What this model is designed to do
    /// - Details about the network architecture
    /// - Information about the layers and their sizes
    /// - The total number of parameters (learnable values)
    /// 
    /// This information is useful for:
    /// - Documentation
    /// - Comparing different LSTM configurations
    /// - Debugging and analysis
    /// - Sharing your model with others
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        // Count LSTM layers and get their sizes
        int lstmLayerCount = 0;
        var lstmSizes = new List<int>();

        foreach (var layer in Layers)
        {
            if (IsLSTMLayer(layer))
            {
                lstmLayerCount++;
                var outputShape = layer.GetOutputShape();
                if (outputShape.Length == 0)
                {
                    throw new InvalidOperationException("LSTM layer output shape is empty.");
                }

                // Hidden size is the last dimension of output shape
                int hiddenSize = outputShape[^1];
                lstmSizes.Add(hiddenSize);
            }
        }

        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LSTMLayerCount", lstmLayerCount },
                { "LSTMLayerSizes", lstmSizes },
                { "TotalLayers", Layers.Count },
                { "TotalParameters", ParameterCount },
                { "InputSize", Architecture.InputSize },
                { "OutputSize", Architecture.OutputSize }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Serializes LSTM-specific data to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This method saves the state of the LSTM model to a binary stream. It serializes network-specific
    /// parameters, including layer configurations and internal state trackers. This allows the complete
    /// state to be restored later for continued training or inference.
    /// </para>
    /// <para><b>For Beginners:</b> This saves your LSTM network to a file.
    /// 
    /// When saving the LSTM model:
    /// - All the network's learned parameters are saved
    /// - Layer structure and configuration are saved
    /// - Any internal state information is saved
    /// 
    /// This allows you to:
    /// - Save your progress after training
    /// - Share trained models with others
    /// - Load the model later for additional training or making predictions
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes LSTM-specific data from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This method loads the state of a previously saved LSTM model from a binary stream. It restores
    /// the network-specific parameters, including layer configurations and internal state trackers,
    /// allowing the model to continue from exactly where it left off.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a saved LSTM network from a file.
    /// 
    /// When loading the LSTM model:
    /// - All the network's learned parameters are restored
    /// - Layer structure and configuration are restored
    /// - Any internal state information is restored
    /// 
    /// This lets you:
    /// - Continue working with a model you trained earlier
    /// - Use models that someone else has trained
    /// - Apply a trained model to new data for predictions
    /// </para>
    /// </remarks>

}
