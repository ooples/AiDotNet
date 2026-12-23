using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Gated Recurrent Unit (GRU) Neural Network for processing sequential data.
/// </summary>
/// <remarks>
/// <para>
/// A GRU Neural Network is a type of recurrent neural network designed to effectively model sequential data.
/// GRU networks use gating mechanisms to control information flow through the network, allowing them to
/// capture long-term dependencies in sequence data while avoiding the vanishing gradient problem
/// that affects simple recurrent networks.
/// </para>
/// <para><b>For Beginners:</b> A GRU Neural Network is a special type of neural network that's good at processing data that comes in sequences.
/// 
/// Think of it like reading a book:
/// - A regular neural network would look at each word in isolation
/// - A GRU network remembers what it read earlier and uses that context to understand each new word
/// 
/// GRU networks have special "gates" that control what information to remember and what to forget:
/// - This helps them understand patterns that stretch over long sequences
/// - For example, in a sentence like "John went to the store because he needed milk," a GRU can connect "he" with "John"
/// 
/// GRU networks are useful for:
/// - Text processing and generation
/// - Time series prediction (like stock prices or weather)
/// - Speech recognition
/// - Any task where the order and context of data matters
/// </para>
/// <para><b>Reference:</b> Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder
/// for Statistical Machine Translation" (EMNLP 2014). <see href="https://arxiv.org/abs/1406.1078"/></para>
/// </remarks>
/// <example>
/// <code>
/// // 64 sequences of 20 steps with 8 values each, and two values to predict per sequence.
/// var x = Tensor&lt;float&gt;.CreateRandom(new[] { 64, 20, 8 });
/// var y = Tensor&lt;float&gt;.CreateRandom(new[] { 64, 2 });
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
///     inputHeight: 20, inputWidth: 8, outputSize: 2);
/// var options = new GRUOptions { HiddenSizes = new[] { 64 }, Bidirectional = true };
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new GRUNeuralNetwork&lt;float&gt;(architecture, options: options))
///     .Build(x, y);
/// var output = result.Predict(x);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation", "https://arxiv.org/abs/1406.1078", Year = 2014, Authors = "Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, Yoshua Bengio")]
[PaperOptimizer(OptimizerKind.Adadelta, Epsilon = 1e-6, Rho = 0.95,
                Source = "Cho et al. 2014, Sec. 4: Adadelta and stochastic gradient descent train the "
                        + "RNN Encoder-Decoder, with epsilon 1e-6 and rho 0.95 following Zeiler 2012.")]
public partial class GRUNeuralNetwork<T> : GatedRecurrentNetworkBase<T>
{
    private readonly GRUOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly IActivationFunction<T>? _activation;
    private readonly IActivationFunction<T>? _recurrentActivation;

    /// <summary>
    /// Creates a network with default settings: samples of 128 values and one predicted value.
    /// </summary>
    public GRUNeuralNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Creates a GRU network.
    /// </summary>
    /// <param name="architecture">The sizes, the task and, if you want your own, the layers.</param>
    /// <param name="optimizer">The optimizer for training. Default: Adadelta with the values of Cho et al. 2014.</param>
    /// <param name="lossFunction">The loss for training. Default: the usual loss for the architecture's task.</param>
    /// <param name="options">The number and sizes of the layers and other settings.</param>
    /// <param name="activation">Applied to the new state each step proposes. Default: tanh.</param>
    /// <param name="recurrentActivation">Activation of the reset and update gates. Default: sigmoid.</param>
    /// <remarks>
    /// <para>
    /// With the default activations each layer computes what <c>torch.nn.GRU</c> computes: the reset gate scales the
    /// recurrent product and its bias. PyTorch gives the two gates two biases each that are only ever added together; this
    /// network has their sum as one bias.
    /// </para>
    /// <para><b>For Beginners:</b> Only the architecture is required.</para>
    /// </remarks>
#pragma warning disable RS0022 // Only the two gated networks extend the shared base; this class itself stays open for extension.
    public GRUNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        GRUOptions? options = null,
        IActivationFunction<T>? activation = null,
        IActivationFunction<T>? recurrentActivation = null)
#pragma warning restore RS0022
        : base(architecture, lossFunction, (options ??= new GRUOptions()).MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        _activation = activation;
        _recurrentActivation = recurrentActivation;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdaDeltaOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdaDeltaOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate ?? 1.0,
                    Rho = _options.Rho,
                    Epsilon = _options.Epsilon,
                    // Zeiler's rule has a fixed decay rate.
                    UseAdaptiveRho = false,
                    // The network clips at the options' norm.
                    EnableGradientClipping = false,
                }));
        InitializeLayers();
    }

    private protected override RecurrentNetworkOptions Settings => _options;

    private protected override IEnumerable<ILayer<T>> CreateDefaultLayers()
        => LayerHelper<T>.CreateRecurrentLayers(Architecture, _options, LayerHelper<T>.DefaultGruSizes(Architecture),
            units => new GRULayer<T>(units, returnSequences: true, _activation, _recurrentActivation, recurrentBias: true),
            writesLogits: TakesLogits(LossFunction));
}
