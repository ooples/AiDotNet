using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Mixture-of-Experts (MoE) neural network that routes inputs through multiple specialist networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// A Mixture-of-Experts neural network employs multiple expert networks and a gating mechanism to
/// route inputs to the most appropriate experts. This architecture enables:
/// - Increased model capacity without proportional compute cost (sparse activation)
/// - Specialization of different experts on different aspects of the problem
/// - Improved scalability for large-scale problems
/// </para>
/// <para>
/// The architecture consists of:
/// - Multiple expert networks (can be feed-forward, convolutional, etc.)
/// - A gating/routing network that learns to select appropriate experts
/// - Optional load balancing loss to ensure all experts are utilized
/// </para>
/// <para>
/// <b>For Beginners:</b> Mixture-of-Experts is like having a team of specialists rather than one generalist.
///
/// Imagine you're running a hospital:
/// - Instead of one doctor handling everything, you have specialists (cardiologist, neurologist, etc.)
/// - A triage system (gating network) decides which specialist(s) should see each patient
/// - Each specialist only handles cases they're best suited for
///
/// In a MoE neural network:
/// - Multiple "expert" networks specialize in different patterns in your data
/// - A "gating network" learns to route each input to the best expert(s)
/// - Only a few experts process each input (sparse activation), making it efficient
/// - The final prediction combines the outputs from the selected experts
///
/// This model automatically implements IFullModel, allowing it to work with AiModelBuilder
/// just like any other neural network in AiDotNet.
/// </para>
/// <para>
/// <b>Key Features:</b>
/// <list type="bullet">
/// <item><description>Configurable number of expert networks</description></item>
/// <item><description>Top-K sparse routing for computational efficiency</description></item>
/// <item><description>Automatic load balancing to prevent expert collapse</description></item>
/// <item><description>Integration with AiModelBuilder for easy training</description></item>
/// <item><description>Full support for serialization and deserialization</description></item>
/// </list>
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new MixtureOfExpertsOptions&lt;double&gt; { InputDim = 64, NumExperts = 8, TopK = 2};
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MixtureOfExpertsNeuralNetwork&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.General)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", "https://arxiv.org/abs/1701.06538", Year = 2017, Authors = "Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, Jeff Dean")]
[PaperOptimizer(OptimizerKind.Adam, WarmupSteps = 1000,
                Schedule = LearningRateSchedulerType.Noam,
                Source = "Shazeer et al. 2017, Sec. 5: the Adam optimizer with the base learning rate "
                        + "increased linearly over the first 1000 training steps and then decreased "
                        + "proportionally to the inverse square root of the step number, which is the "
                        + "Noam schedule. The paper states no peak rate, so none is declared.")]
public partial class MixtureOfExpertsNeuralNetwork<T> : VectorModelLayoutBase<T>
{
    /// <summary>
    /// Configuration options for the MoE network.
    /// </summary>
    private readonly MixtureOfExpertsOptions<T> _options;

    /// <summary>
    /// The loss function used to calculate the error between predicted and expected outputs.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The optimization algorithm used to update the network's parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The core Mixture-of-Experts layer.
    /// </summary>
    private MixtureOfExpertsLayer<T>? _moeLayer;

    /// <summary>
    /// Initializes a new instance of the MixtureOfExpertsNeuralNetwork class.
    /// </summary>
    /// <param name="options">Configuration options for the Mixture-of-Experts model.</param>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="optimizer">The optimization algorithm to use for training. If null, Adam optimizer is used.</param>
    /// <param name="lossFunction">The loss function to use for training. If null, an appropriate loss function is selected based on the task type.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a Mixture-of-Experts neural network based on the provided options and architecture.
    /// The options control MoE-specific parameters like number of experts, Top-K routing, and load balancing.
    /// The architecture defines the overall network structure including input/output dimensions and task type.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> When creating a Mixture-of-Experts model, you provide two types of configuration:
    ///
    /// 1. Options (MixtureOfExpertsOptions): MoE-specific settings
    ///    - How many expert networks to create
    ///    - How many experts to activate per input (Top-K)
    ///    - Expert dimensions and architecture
    ///    - Load balancing settings
    ///
    /// 2. Architecture (NeuralNetworkArchitecture): General network settings
    ///    - What type of task (classification, regression, etc.)
    ///    - Input and output dimensions
    ///    - Any additional layers beyond the MoE layer
    ///
    /// If you don't specify an optimizer or loss function, the model will choose sensible defaults
    /// based on your task type (e.g., CrossEntropy for classification, MSE for regression).
    ///
    /// The model automatically integrates with AiModelBuilder, so you can train it
    /// using the standard AiDotNet pattern without any special handling.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// // Create options for 8 experts with Top-2 routing
    /// var options = new MixtureOfExpertsOptions&lt;float&gt;
    /// {
    ///     NumExperts = 8,
    ///     TopK = 2,
    ///     InputDim = 128,
    ///     OutputDim = 128,
    ///     UseLoadBalancing = true,
    ///     LoadBalancingWeight = 0.01
    /// };
    ///
    /// // Create architecture for classification
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
    ///     inputType: InputType.OneDimensional,
    ///     taskType: NeuralNetworkTaskType.MultiClassClassification,
    ///     inputSize: 128,
    ///     outputSize: 10
    /// );
    ///
    /// // Create the model
    /// var model = new MixtureOfExpertsNeuralNetwork&lt;float&gt;(options, architecture);
    ///
    /// // Use with AiModelBuilder (standard pattern)
    /// var trainingData = Tensor&lt;float&gt;.CreateRandom(4, 128);
    /// var trainingLabels = Tensor&lt;float&gt;.CreateRandom(4, 10);
    /// 
    /// var builder = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;();
    /// var result = builder.ConfigureModel(model).Build(trainingData, trainingLabels);
    /// </code>
    /// </example>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public MixtureOfExpertsNeuralNetwork()
        : this(options: new MixtureOfExpertsOptions<T>(), architecture: new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1))
    {
    }

    public MixtureOfExpertsNeuralNetwork(
        MixtureOfExpertsOptions<T> options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options.MaxGradNorm)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _options.Validate();

        // Issue #1405 (mirrors #1393 DenseNet fix): switched default optimizer
        // from vanilla Adam(lr=1e-3) to AMSGrad-mode Adam(lr=1e-4) to stop the
        // optimizer from drifting past the converged point on small /
        // memorization fixtures (MoreData_ShouldNotDegrade was failing because
        // lossLong > lossShort by enough to trip the 1e-4 MoreDataTolerance).
        //
        // Two compounding causes in the prior default:
        //   1. lr=1e-3 is too aggressive for the MoE gating + expert
        //      summed-gradient paths — every parameter sees gradient from
        //      multiple expert chains weighted by the gate, amplifying the
        //      effective per-step update vs a plain sequential MLP. 1e-4
        //      shrinks per-step magnitude (Kingma & Ba 2014 §2.1 convention).
        //   2. Vanilla Adam's per-parameter v̂ denominator can decay alongside
        //      gradients near convergence so the effective step size doesn't
        //      shrink in lockstep, leading to post-convergence drift. AMSGrad
        //      (Reddi, Kale, Kumar 2018) maintains a running v̂_max — the
        //      denominator can only grow, eliminating the drift.
        //
        // Same configuration NeuralNetworkBase.GetOrCreateBaseOptimizer hands
        // out as the framework-wide tape default; made explicit on MoE so the
        // public Train() path benefits without going through the tape-only
        // path. Callers passing an explicit optimizer are unaffected.
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = 1e-4,
                    UseAMSGrad = true
                }));
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);

        InitializeLayers();
    }

    /// <summary>
    /// Initializes the layers of the neural network based on the provided architecture and options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates the Mixture-of-Experts layer based on the configuration options,
    /// and adds any additional layers specified in the architecture.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the expert networks and gating mechanism.
    ///
    /// The initialization process:
    /// 1. Creates expert networks based on your options (number, dimensions, etc.)
    /// 2. Creates the gating/routing network that learns to select experts
    /// 3. Adds any additional layers you specified in the architecture
    ///
    /// You don't need to call this manually - it's automatically called during construction.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        // If custom layers are provided in the architecture, use them
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            ApplyAuxiliaryLossFreeLoadBalancing();
            return;
        }

        // Otherwise, create MoE layer based on options
        _moeLayer = new MixtureOfExpertsBuilder<T>()
            .WithExperts(_options.NumExperts)
            .WithDimensions(_options.InputDim, _options.OutputDim)
            .WithTopK(_options.TopK)
            // The auxiliary loss is replaced, not supplemented, by the routing bias when that strategy is on.
            .WithLoadBalancing(
                _options.UseLoadBalancing && !_options.UseAuxiliaryLossFreeLoadBalancing,
                _options.LoadBalancingWeight)
            .WithHiddenExpansion(_options.HiddenExpansion)
            .Build();

        Layers.Add(_moeLayer);
        ApplyAuxiliaryLossFreeLoadBalancing();

        // Add output layer if needed
        if (_options.OutputDim != Architecture.OutputSize)
        {
            var outputLayer = new DenseLayer<T>(
                Architecture.OutputSize,
                NeuralNetworkHelper<T>.GetDefaultActivationFunction(Architecture.TaskType)
            );
            Layers.Add(outputLayer);
        }
    }

    /// <inheritdoc />
    internal override int AuxiliaryObjectiveKey
    {
        get
        {
            int key = 0;
            foreach (var layer in Layers)
            {
                if (layer is MixtureOfExpertsLayer<T> moe) key = unchecked((key * 3) + (moe.UseAuxiliaryLoss ? 2 : 1));
            }

            return key;
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// Under <see cref="MixtureOfExpertsOptions{T}.UseAuxiliaryLossFreeLoadBalancing"/> each mixture-of-experts layer
    /// produces DeepSeek-V3's complementary sequence-wise balance loss during the training forward; their sum is
    /// added to the training objective here, on every tape-loss path (in-memory and streaming).
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
    {
        Tensor<T>? total = null;
        foreach (var layer in Layers)
        {
            if (layer is not MixtureOfExpertsLayer<T> moe || moe.TakeSequenceBalanceLoss() is not { } term) continue;
            total = total is null ? term : Engine.TensorAdd(total, term);
        }

        return total;
    }

    /// <summary>
    /// Accepts one sample shaped like the architecture's input, or a batch of them with a leading batch axis
    /// (the MoE layer routes each row of a [batch, features] input independently).
    /// </summary>
    private void ValidateSampleOrBatchShape(Tensor<T> input, string operation)
    {
        var sampleShape = Architecture.GetInputShape();
        if (input.Rank == sampleShape.Length + 1 && input.Shape[0] > 0)
        {
            var trailing = new int[sampleShape.Length];
            for (int d = 0; d < trailing.Length; d++) trailing[d] = input.Shape[d + 1];
            if (trailing.SequenceEqual(sampleShape)) return;
        }

        TensorValidator.ValidateShape(input, sampleShape, nameof(MixtureOfExpertsNeuralNetwork<T>), operation);
    }

    /// <summary>
    /// Puts every mixture-of-experts layer of this network on auxiliary-loss-free load balancing when
    /// <see cref="MixtureOfExpertsOptions{T}.UseAuxiliaryLossFreeLoadBalancing"/> is set (DeepSeek-V3,
    /// arXiv:2412.19437, Section 2.1.2), with the configured <see cref="MixtureOfExpertsOptions{T}.RouterBiasUpdateRate"/>.
    /// </summary>
    private void ApplyAuxiliaryLossFreeLoadBalancing()
    {
        if (!_options.UseAuxiliaryLossFreeLoadBalancing) return;
        foreach (var layer in Layers)
        {
            if (layer is MixtureOfExpertsLayer<T> moe)
                moe.ConfigureAuxiliaryLossFreeLoadBalancing(_options.RouterBiasUpdateRate);
        }
    }

    /// <summary>
    /// Makes a prediction using the Mixture-of-Experts network for the given input tensor.
    /// </summary>
    /// <param name="input">The input tensor to make a prediction for.</param>
    /// <returns>The predicted output tensor.</returns>
    /// <remarks>
    /// <para>
    /// This method performs a forward pass through the network to generate a prediction.
    /// The gating network determines which experts to activate, and only those experts
    /// process the input for efficiency.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method makes predictions using the trained Mixture-of-Experts model.
    ///
    /// What happens during prediction:
    /// 1. The input goes to the gating network
    /// 2. The gating network selects the best experts for this input (Top-K)
    /// 3. Only the selected experts process the input
    /// 4. Expert outputs are combined using learned weights
    /// 5. The final prediction is returned
    ///
    /// This sparse activation (only using some experts) makes MoE much faster than
    /// running all experts for every input, while maintaining high quality predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Ensure the network is in inference mode
        IsTrainingMode = false;

        // Validate input shape
        ValidateSampleOrBatchShape(input, "prediction");

        // Perform forward pass
        var predictions = Accelerate(input, () => Forward(input));

        IsTrainingMode = true;

        return predictions;
    }

    /// <summary>
    /// Performs a forward pass through the network with the given input tensor.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor after processing through all layers.</returns>
    /// <remarks>
    /// <para>
    /// The forward pass sequentially processes the input through each layer of the network,
    /// with the MoE layer using sparse expert activation based on the gating network's decisions.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method processes input through all the network's layers.
    ///
    /// For MoE networks:
    /// 1. Input goes through the MoE layer (which internally routes to experts)
    /// 2. Then through any additional layers you added
    /// 3. Final output is returned
    ///
    /// Think of it like an assembly line where each station (layer) processes
    /// the data and passes it to the next station.
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {
        ValidateSampleOrBatchShape(input, "forward pass");

        // CPU path: each layer processes input and may download results
        Tensor<T> output = input;
        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }

        return output;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Retrieves metadata about the Mixture-of-Experts neural network model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the network.</returns>
    /// <remarks>
    /// <para>
    /// This method collects and returns various pieces of information about the network's structure,
    /// including MoE-specific details like number of experts and routing strategy.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This provides a summary of your MoE network's configuration.
    ///
    /// The metadata includes:
    /// - How many expert networks you have
    /// - How many experts are activated per input (Top-K)
    /// - Expert dimensions and architecture details
    /// - Load balancing settings
    /// - Overall network structure
    ///
    /// This is useful for documentation, debugging, or understanding model differences.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "InputShape", Architecture.GetInputShape() },
                { "OutputShape", Architecture.GetOutputShape() },
                { "NumExperts", _options.NumExperts },
                { "TopK", _options.TopK },
                { "ExpertInputDim", _options.InputDim },
                { "ExpertOutputDim", _options.OutputDim },
                { "HiddenExpansion", _options.HiddenExpansion },
                { "UseLoadBalancing", _options.UseLoadBalancing },
                { "LoadBalancingWeight", _options.LoadBalancingWeight },
                { "UseAuxiliaryLossFreeLoadBalancing", _options.UseAuxiliaryLossFreeLoadBalancing },
                { "RouterBiasUpdateRate", _options.RouterBiasUpdateRate },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() },
                { "TaskType", Architecture.TaskType.ToString() },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Indicates whether this network supports training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Mixture-of-Experts networks fully support training through backpropagation,
    /// including gradient flow to both the expert networks and the gating network.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This indicates that the MoE network can learn from data.
    ///
    /// The network learns:
    /// - How to route inputs to appropriate experts (gating network)
    /// - How each expert should process its specialized inputs (expert networks)
    /// - How to balance usage across all experts (load balancing)
    ///
    /// This property returns true, meaning the network is designed to be trained.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => true;
}
