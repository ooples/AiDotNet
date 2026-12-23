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
/// // 64 sequences of 20 steps with 8 values each, and two values to predict per sequence.
/// var x = Tensor&lt;float&gt;.CreateRandom(new[] { 64, 20, 8 });
/// var y = Tensor&lt;float&gt;.CreateRandom(new[] { 64, 2 });
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
///     inputHeight: 20, inputWidth: 8, outputSize: 2);
/// var options = new LSTMOptions { HiddenSizes = new[] { 64, 32 }, DropoutRate = 0.1 };
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new LSTMNeuralNetwork&lt;float&gt;(architecture, options: options))
///     .Build(x, y);
/// var output = result.Predict(x);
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
public partial class LSTMNeuralNetwork<T> : GatedRecurrentNetworkBase<T>
{
    private readonly LSTMOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly IActivationFunction<T>? _outputActivation;
    private readonly IActivationFunction<T>? _forgetGateActivation;
    private readonly IActivationFunction<T>? _inputGateActivation;
    private readonly IActivationFunction<T>? _cellGateActivation;
    private readonly IActivationFunction<T>? _outputGateActivation;

    /// <summary>
    /// Creates a network with default settings: samples of 128 values and one predicted value.
    /// </summary>
    public LSTMNeuralNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Creates an LSTM network.
    /// </summary>
    /// <param name="architecture">The sizes, the task and, if you want your own, the layers.</param>
    /// <param name="optimizer">The optimizer for training. Default: Adam.</param>
    /// <param name="lossFunction">The loss for training. Default: the usual loss for the architecture's task.</param>
    /// <param name="options">The number and sizes of the layers and other settings.</param>
    /// <param name="outputActivation">Applied to the cell state on its way out of the cell. Default: tanh.</param>
    /// <param name="forgetGateActivation">The forget gate's activation. Default: sigmoid.</param>
    /// <param name="inputGateActivation">The input gate's activation. Default: sigmoid.</param>
    /// <param name="cellGateActivation">Applied to the new values the cell may store. Default: tanh.</param>
    /// <param name="outputGateActivation">The output gate's activation. Default: sigmoid.</param>
    /// <remarks>
    /// <para>
    /// With the default activations each layer computes what <c>torch.nn.LSTM</c> computes. PyTorch gives every gate two
    /// biases that are only ever added together; this network has their sum as one bias.
    /// </para>
    /// <para><b>For Beginners:</b> Only the architecture is required. The gates decide what the cell forgets, stores and
    /// shows; their activations rarely need changing.</para>
    /// </remarks>
#pragma warning disable RS0022 // Only the two gated networks extend the shared base; this class itself stays open for extension.
    public LSTMNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        LSTMOptions? options = null,
        IActivationFunction<T>? outputActivation = null,
        IActivationFunction<T>? forgetGateActivation = null,
        IActivationFunction<T>? inputGateActivation = null,
        IActivationFunction<T>? cellGateActivation = null,
        IActivationFunction<T>? outputGateActivation = null)
#pragma warning restore RS0022
        : base(architecture, lossFunction, (options ??= new LSTMOptions()).MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        _outputActivation = outputActivation;
        _forgetGateActivation = forgetGateActivation;
        _inputGateActivation = inputGateActivation;
        _cellGateActivation = cellGateActivation;
        _outputGateActivation = outputGateActivation;
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate ?? 0.001,
                // The network clips at the options' norm.
                EnableGradientClipping = false,
            });
        InitializeLayers();
    }

    private protected override RecurrentNetworkOptions Settings => _options;

    private protected override IEnumerable<ILayer<T>> CreateDefaultLayers()
        => LayerHelper<T>.CreateRecurrentLayers(Architecture, _options, LayerHelper<T>.DefaultLstmSizes(Architecture),
            units => new LSTMLayer<T>(units, _outputActivation,
                inputGateActivation: _inputGateActivation,
                forgetGateActivation: _forgetGateActivation,
                outputGateActivation: _outputGateActivation,
                // Without its own activation the layer would use the output's here.
                candidateActivation: _cellGateActivation ?? new TanhActivation<T>()),
            writesLogits: TakesLogits(LossFunction));
}
