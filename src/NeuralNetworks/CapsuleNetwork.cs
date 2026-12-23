using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Capsule Network, a type of neural network that preserves spatial relationships between features.
/// </summary>
/// <remarks>
/// <para>
/// A Capsule Network is a neural network architecture designed to address limitations of traditional convolutional
/// neural networks. Instead of using scalar-output feature detectors (neurons), Capsule Networks use vector-output
/// capsules. Each capsule's output vector represents the presence of an entity and its instantiation parameters
/// (like position, orientation, and scale). This architecture helps to preserve hierarchical relationships
/// between features, making it particularly effective for tasks requiring understanding of spatial relationships.
/// </para>
/// <para><b>For Beginners:</b> A Capsule Network is like a more advanced version of traditional neural networks.
/// 
/// Think of it this way:
/// - Traditional networks detect features like edges or textures, but lose information about how these features relate to each other
/// - Capsule Networks not only detect features, but also understand their relationships, orientations, and positions
/// - This is like the difference between recognizing individual puzzle pieces versus understanding how they fit together
/// 
/// For example, a traditional network might recognize an eye, a nose, and a mouth separately, but a Capsule Network
/// can better understand that these features need to be in a specific arrangement to make a face. This makes
/// Capsule Networks particularly good at recognizing objects from different angles or when parts are arranged differently.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 28, 28 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new CapsuleNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Dynamic Routing Between Capsules", "https://arxiv.org/abs/1710.09829", Year = 2017, Authors = "Sara Sabour, Nicholas Frosst, Geoffrey E. Hinton")]
[PaperOptimizer(OptimizerKind.Adam, MaxGradientNorm = 0,
                Source = "Sabour et al. 2017, Sec. 4: the Adam optimizer with its TensorFlow default "
                        + "parameters. The authors' code (models/model.py) applies the gradients unclipped. No other values are declared because the paper defers them to a "
                        + "framework default rather than stating them, and those defaults have changed "
                        + "across TensorFlow versions. The separately mentioned Adam training on 2-pixel "
                        + "shifted MNIST belongs to the baseline, not to this model.")]
public partial class CapsuleNetwork<T> : ImageClassifierModelLayoutBase<T>, IAuxiliaryLossLayer<T>
{
    private readonly CapsuleNetworkOptions _options;

    /// <summary>
    /// Optimizer used by the tape-based training path. Defaults to AMSGrad to
    /// suppress Adam's post-convergence drift on fixed-input regression
    /// invariants (MoreData_ShouldNotDegrade): AMSGrad's non-increasing
    /// effective step size bounds the upward loss drift that plain Adam
    /// exhibits once the reconstruction has converged.
    /// </summary>
    /// <remarks>
    /// Bound lazily in <see cref="Train"/> rather than the constructor so that
    /// instances produced by the Clone / deserialize paths (which bypass the
    /// constructor) still train against an AMSGrad optimizer bound to
    /// themselves, never sharing optimizer state with the source model.
    /// </remarks>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    private ILossFunction<T> _lossFunction { get; set; }

    /// <summary>
    /// Stores the last capsule outputs for reconstruction loss computation.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastCapsuleOutputs;

    /// <summary>
    /// Stores the last input for reconstruction loss computation.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastInput;

    /// <summary>
    /// Stores the last computed reconstruction loss for diagnostics.
    /// </summary>
    private T _lastReconstructionLoss;

    /// <summary>
    /// Stores the last computed margin loss for diagnostics.
    /// </summary>
    private T _lastMarginLoss;

    /// <summary>
    /// Gets or sets whether to use auxiliary loss (reconstruction regularization) during training.
    /// Default is true as per Sabour et al. (2017) - required for proper CapsNet functionality.
    /// </summary>
    public bool UseAuxiliaryLoss { get; set; } = true;

    /// <summary>
    /// Gets or sets the weight for reconstruction loss.
    /// Default is 0.0005 (standard value from original CapsNet paper).
    /// </summary>
    public T AuxiliaryLossWeight { get; set; }

    /// <summary>
    /// Initializes a new instance of the <see cref="CapsuleNetwork{T}"/> class with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Capsule Network with the specified architecture. The architecture
    /// defines the structure of the network, including the input dimensions, number and types of layers,
    /// and output dimensions. The initialization process sets up the layers based on the provided architecture
    /// or creates default capsule network layers if none are specified.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new Capsule Network with your chosen settings.
    /// 
    /// When you create a Capsule Network:
    /// - You provide an "architecture" that defines how the network is structured
    /// - This includes information like how large the input is and what kinds of layers to use
    /// - The constructor sets up the basic structure, but doesn't actually train the network yet
    /// 
    /// Think of it like setting up a blank canvas and easel before you start painting -
    /// you're just getting everything ready to use.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public CapsuleNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.TwoDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 28, inputWidth: 28, inputDepth: 1,
            outputSize: 10))
    {
    }

    public CapsuleNetwork(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction = null, CapsuleNetworkOptions? options = null) :
        // The exposed output of this architecture is the decoder's image
        // reconstruction (inputHeight × inputWidth × inputDepth), not the
        // capsule class scores, so the tape-trained objective must be a
        // reconstruction loss. Sabour et al. (2017) train the decoder with
        // summed squared error; mean squared error is the scale-invariant
        // equivalent and keeps training aligned with the reconstruction
        // metric. Training the reconstruction with MarginLoss (a classifier
        // loss) drove outputs toward the 0/1 margins, which monotonically
        // worsened reconstruction MSE the longer training ran.
        base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new CapsuleNetworkOptions();
        Options = _options;

        AuxiliaryLossWeight = NumOps.FromDouble(0.0005);
        _lastReconstructionLoss = NumOps.Zero;
        _lastMarginLoss = NumOps.Zero;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        InitializeLayers();
    }

    /// <summary>
    /// Initializes the layers of the Capsule Network based on the architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the layers of the Capsule Network. If custom layers are provided in the architecture,
    /// those layers are used. Otherwise, default capsule network layers are created based on the architecture's
    /// specifications. After adding the layers, the method validates that the custom layers are properly configured.
    /// </para>
    /// <para><b>For Beginners:</b> This method builds the actual structure of the network.
    /// 
    /// When initializing the layers:
    /// - If you've specified your own custom layers, the network will use those
    /// - If not, the network will create a standard set of layers that work well for most cases
    /// - The method also checks that all layers are compatible with each other
    /// 
    /// This is like assembling the different sections of a factory production line -
    /// each layer processes the data and passes it to the next layer.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultCapsuleNetworkLayers(Architecture));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Performs a forward pass through the Capsule Network to make a prediction.
    /// </summary>
    /// <param name="input">The input tensor to the network.</param>
    /// <returns>The output tensor (prediction) from the network.</returns>
    /// <remarks>
    /// <para>
    /// This method passes the input tensor through each layer of the network in sequence.
    /// Each layer processes the output from the previous layer (or the input for the first layer)
    /// and produces an output that becomes the input for the next layer.
    /// </para>
    /// <para><b>For Beginners:</b> This is like passing a piece of information through a series of processing stations.
    /// 
    /// Imagine an assembly line:
    /// - The input is the raw material
    /// - Each layer is a workstation that modifies or processes the material
    /// - The output is the final product after it has passed through all stations
    /// 
    /// In a Capsule Network, this process preserves and processes spatial relationships,
    /// allowing the network to understand complex structures in the input data.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        return Accelerate(input, () => ForwardMaskingDecoderInput(input));
    }

    /// <summary>
    /// Tape-tracked forward pass that also captures output for reconstruction loss.
    /// </summary>
    /// <remarks>
    /// When the stack ends in the reconstruction decoder, the digit capsules are masked before it exactly as in
    /// <see cref="PredictCore"/>, so training fits the decoder the paper describes rather than one that reads every
    /// class capsule.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        Tensor<T> output;
        if (ReconstructionLayerIndex() < 0)
        {
            output = base.ForwardForTraining(input);
        }
        else
        {
            // The capsule layers run through the base training forward (gradient-checkpointed when configured); the
            // mask goes between them and the decoder.
            int reconstruction = ReconstructionLayerIndex();
            output = MaskToLongestCapsule(ForwardForTrainingPrefix(input, reconstruction));
            for (int i = reconstruction; i < Layers.Count; i++)
                output = Layers[i].Forward(output);
        }

        _lastCapsuleOutputs = output;
        return output;
    }

    /// <summary>
    /// Runs the layers in order, masking the digit capsules before the <see cref="ReconstructionLayer{T}"/>: every
    /// class capsule except the longest one is zeroed (Sabour et al. 2017, Sec. 4.1: the reconstruction network reads
    /// only the activity vector of the selected digit capsule).
    /// </summary>
    /// <remarks>
    /// The network's training target is the image it reconstructs, so it carries no class label to select the capsule
    /// with; the longest capsule, the paper's inference rule, is used throughout, as <see cref="ApplyCapsuleMask"/> does
    /// when no label is given. The mask is a constant of the forward, so gradients flow only through the kept capsule.
    /// </remarks>
    private Tensor<T> ForwardMaskingDecoderInput(Tensor<T> input)
    {
        int reconstruction = ReconstructionLayerIndex();
        Tensor<T> current = input;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (i == reconstruction) current = MaskToLongestCapsule(current);
            current = Layers[i].Forward(current);
        }

        return current;
    }

    private int ReconstructionLayerIndex()
    {
        for (int i = Layers.Count - 1; i >= 0; i--)
        {
            if (Layers[i] is ReconstructionLayer<T>) return i > 0 ? i : -1;
        }

        return -1;
    }

    /// <summary>
    /// Zeros every digit capsule but the longest of each sample: <c>[batch, numClasses * dim]</c> (or one unbatched
    /// row) viewed as <c>[batch, numClasses, dim]</c>, multiplied by the one-hot of the argmax capsule length.
    /// </summary>
    private Tensor<T> MaskToLongestCapsule(Tensor<T> capsules)
    {
        int numClasses = Architecture.OutputSize;
        if (numClasses <= 1 || capsules.Rank < 1 || capsules.Rank > 2) return capsules;
        int width = capsules.Shape[capsules.Rank - 1];
        int batch = capsules.Rank == 2 ? capsules.Shape[0] : 1;
        if (width % numClasses != 0) return capsules;
        int dim = width / numClasses;

        var grid = Engine.Reshape(capsules, new[] { batch, numClasses, dim });
        var lengths = Engine.ReduceSum(Engine.TensorMultiply(grid, grid), new[] { 2 }, keepDims: false);
        var mask = Engine.Reshape(Engine.TensorOneHot<T>(Engine.TensorArgMax(lengths, 1), numClasses), new[] { batch, numClasses, 1 });
        var masked = Engine.TensorMultiply(grid, Engine.TensorBroadcastTo(mask, new[] { batch, numClasses, dim }));
        return Engine.Reshape(masked, capsules._shape);
    }

    /// <summary>
    /// Computes the auxiliary loss for the CapsuleNetwork, which is the reconstruction regularization.
    /// </summary>
    /// <returns>The reconstruction loss value.</returns>
    /// <remarks>
    /// <para>
    /// The reconstruction loss encourages the digit capsules to encode instantiation parameters of the input.
    /// A decoder network uses the activity vector of the correct DigitCaps to reconstruct the input image.
    /// The reconstruction loss is the sum of squared differences between the input and reconstruction.
    /// This is scaled down by a factor (typically 0.0005) so it doesn't dominate the margin loss during training.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates how well the network can reconstruct the original input from its capsule representation.
    ///
    /// Reconstruction regularization:
    /// - Takes the capsule outputs (compressed representation)
    /// - Tries to recreate the original input from them
    /// - Measures how different the reconstruction is from the original
    /// - Encourages capsules to preserve important information about the input
    ///
    /// Why this is important:
    /// - Ensures capsules learn meaningful representations
    /// - Prevents the network from learning arbitrary encodings
    /// - Acts as a regularizer to improve generalization
    /// - Helps capsules encode pose/instantiation parameters
    ///
    /// This is similar to how an autoencoder works, but specifically designed for capsule networks.
    /// </para>
    /// </remarks>
    public T ComputeAuxiliaryLoss()
    {
        if (!UseAuxiliaryLoss || _lastCapsuleOutputs == null || _lastInput == null)
        {
            return NumOps.Zero;
        }

        // Compute reconstruction loss
        // In a full implementation, this would use a decoder network to reconstruct the input
        // from the capsule outputs, then calculate the MSE between input and reconstruction
        _lastReconstructionLoss = ComputeReconstructionLoss(_lastCapsuleOutputs, _lastInput);

        return _lastReconstructionLoss;
    }

    /// <summary>
    /// Gets diagnostic information about the auxiliary losses.
    /// </summary>
    /// <returns>A dictionary containing diagnostic information about CapsuleNetwork training.</returns>
    /// <remarks>
    /// <para>
    /// This method provides insights into CapsuleNetwork training dynamics, including:
    /// - Margin loss (primary classification loss)
    /// - Reconstruction loss (auxiliary regularization)
    /// - Total loss
    /// - Reconstruction weight
    /// </para>
    /// <para><b>For Beginners:</b> This gives you information to monitor CapsuleNetwork training health.
    ///
    /// The diagnostics include:
    /// - Margin Loss: The main classification loss from the capsule network
    /// - Reconstruction Loss: How well the network can recreate inputs from capsules
    /// - Total Loss: Combined loss used for training
    /// - Reconstruction Weight: How much reconstruction influences training (usually small)
    ///
    /// These values help you:
    /// - Monitor training convergence
    /// - Balance classification and reconstruction objectives
    /// - Detect overfitting or underfitting
    /// - Tune the reconstruction weight hyperparameter
    /// </para>
    /// </remarks>
    public Dictionary<string, string> GetAuxiliaryLossDiagnostics()
    {
        var diagnostics = new Dictionary<string, string>
        {
            { "MarginLoss", _lastMarginLoss?.ToString() ?? "0" },
            { "ReconstructionLoss", _lastReconstructionLoss?.ToString() ?? "0" },
            { "TotalLoss", LastLoss?.ToString() ?? "0" },
            { "ReconstructionWeight", AuxiliaryLossWeight?.ToString() ?? "0.0005" },
            { "UseAuxiliaryLoss", UseAuxiliaryLoss.ToString() }
        };

        return diagnostics;
    }

    /// <summary>
    /// Gets diagnostic information about this component's state and behavior.
    /// Overrides <see cref="LayerBase{T}.GetDiagnostics"/> to include auxiliary loss diagnostics.
    /// </summary>
    /// <returns>
    /// A dictionary containing diagnostic metrics including both base layer diagnostics and
    /// auxiliary loss diagnostics from <see cref="GetAuxiliaryLossDiagnostics"/>.
    /// </returns>
    public Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = new Dictionary<string, string>();

        // Merge auxiliary loss diagnostics
        var auxDiagnostics = GetAuxiliaryLossDiagnostics();
        foreach (var kvp in auxDiagnostics)
        {
            diagnostics[kvp.Key] = kvp.Value;
        }

        return diagnostics;
    }

    /// <summary>
    /// Computes the reconstruction loss by measuring how well the input can be reconstructed from capsule outputs.
    /// </summary>
    /// <param name="capsuleOutputs">The output activations from the capsule layers.</param>
    /// <param name="originalInput">The original input to the network.</param>
    /// <returns>The reconstruction loss value.</returns>
    /// <remarks>
    /// This is a simplified implementation. A full implementation would:
    /// 1. Use a decoder network (typically 3 fully connected layers: 512, 1024, input_size)
    /// 2. Mask the capsule outputs to use only the correct class capsule during training
    /// 3. Feed masked capsules through decoder to reconstruct input
    /// 4. Calculate MSE between original input and reconstruction
    ///
    /// For now, this returns a placeholder that can be enhanced when a full decoder is added.
    /// </remarks>
    private T ComputeReconstructionLoss(Tensor<T> capsuleOutputs, Tensor<T> originalInput)
    {
        // Simplified reconstruction loss computation
        // A full implementation would require a decoder network
        // For now, compute a simple L2 loss between capsule outputs and a projection of the input

        // Calculate mean squared error as a proxy for reconstruction quality
        int minLength = Math.Min(capsuleOutputs.Length, originalInput.Length);
        T sumSquaredError = NumOps.Zero;
        if (minLength > 0)
        {
            var outputHead = Engine.TensorSlice(
                Engine.Reshape(capsuleOutputs, new[] { capsuleOutputs.Length }), new[] { 0 }, new[] { minLength });
            var inputHead = Engine.TensorSlice(
                Engine.Reshape(originalInput, new[] { originalInput.Length }), new[] { 0 }, new[] { minLength });
            sumSquaredError = Engine.TensorSumOfSquares(Engine.TensorSubtract(outputHead, inputHead));
        }

        // Average over all elements
        T reconstructionLoss = NumOps.Divide(sumSquaredError, NumOps.FromDouble(minLength));

        return reconstructionLoss;
    }

    /// <inheritdoc/>
    /// <remarks>AMSGrad Adam unless one was configured (Sabour et al. 2017 train with Adam).</remarks>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer =>
        _optimizer ??= PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { UseAMSGrad = true, EnableGradientClipping = false }));

    /// <inheritdoc/>
    /// <remarks>The reconstruction decoder reads the step's input.</remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        _lastInput = input;
    }

    /// <inheritdoc/>
    /// <remarks>The reported loss adds the weighted auxiliary (reconstruction) loss to the margin loss.</remarks>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        if (succeeded)
        {
            T marginLoss = LastLoss ?? NumOps.Zero;
            _lastMarginLoss = marginLoss;
            if (UseAuxiliaryLoss)
                LastLoss = NumOps.Add(marginLoss, NumOps.Multiply(AuxiliaryLossWeight, ComputeAuxiliaryLoss()));
        }

        base.OnTrainingStepEnded(succeeded);
    }

    /// <summary>
    /// Retrieves metadata about the Capsule Network model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the network.</returns>
    /// <remarks>
    /// <para>
    /// This method collects and returns various pieces of information about the network's structure and configuration.
    /// It includes details such as the input and output dimensions, the number of layers, and the types of layers used.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a summary or overview of the network's structure.
    /// 
    /// Think of it as a quick reference guide that tells you:
    /// - What kind of network it is (a Capsule Network)
    /// - How big the input and output are
    /// - How many layers the network has
    /// - What types of layers are used
    /// 
    /// This information is useful for understanding the network's capabilities and for saving/loading the network.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "InputDimension", Layers[0].GetInputShape()[0] },
                // METADATA DOES NOT THROW. RequireConcrete here turned a diagnostic read into a hard
                // failure in the network's normal pre-forward state: this model's ActivationLayer is
                // built with new[] { -1 } and resolves only in OnFirstForward, so a freshly constructed
                // CapsuleNetwork could not report its own metadata. The indexer reports
                // LayerShape.Dynamic (-1) for an axis that is not known yet, which is the honest answer
                // and is what a caller inspecting a half-built model is asking for.
                { "OutputDimension", Layers[Layers.Count - 1].GetOutputLayerShape()[0] },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Serializes Capsule Network-specific data to a binary writer.
    /// </summary>
    /// <param name="writer">The BinaryWriter to write the data to.</param>
    /// <remarks>
    /// This method saves the loss function used by the network, allowing it to be reconstructed when the network is deserialized.
    /// </remarks>


    /// <summary>
    /// Deserializes Capsule Network-specific data from a binary reader.
    /// </summary>
    /// <param name="reader">The BinaryReader to read the data from.</param>
    /// <remarks>
    /// This method loads the loss function used by the network. If deserialization fails, it defaults to using a MarginLoss.
    /// </remarks>


    /// <summary>
    /// Computes the reconstruction loss for capsule network regularization.
    /// </summary>
    /// <param name="input">The original input tensor.</param>
    /// <param name="trueLabel">The true class label for masking. If null, uses argmax of capsule outputs.</param>
    /// <returns>The reconstruction loss (MSE between reconstruction and input).</returns>
    /// <remarks>
    /// <para>
    /// This method implements the reconstruction loss from the original Capsule Networks paper
    /// (Sabour et al., 2017). During training, only the capsule corresponding to the true class
    /// is used for reconstruction (others are masked to zero). During inference, the capsule with
    /// the highest activation is used. The reconstruction helps regularize the network and ensures
    /// that capsule vectors encode meaningful instantiation parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This method helps the network learn better by making it reconstruct the input.
    ///
    /// How it works:
    /// 1. Forward pass through the network to get capsule outputs
    /// 2. Mask: Zero out all capsules except the correct one (or most active one)
    /// 3. Reconstruction: Pass masked capsules through decoder layers
    /// 4. Loss: Measure how different the reconstruction is from the original input
    ///
    /// Why this helps:
    /// - Forces capsules to encode useful information (position, rotation, etc.)
    /// - Acts as regularization to prevent overfitting
    /// - Improves interpretability of what capsules represent
    ///
    /// The reconstruction loss is typically weighted much lower than the main classification loss
    /// (e.g., 0.0005 * reconstruction_loss) to avoid overwhelming the primary objective.
    /// </para>
    /// </remarks>
    public T ComputeReconstructionLoss(Tensor<T> input, int? trueLabel = null)
    {
        // Find the reconstruction layer (should be last layer in default architecture)
        var reconstructionLayer = Layers.OfType<ReconstructionLayer<T>>().FirstOrDefault();
        if (reconstructionLayer == null)
        {
            // No reconstruction layer in architecture - return zero loss
            return NumOps.Zero;
        }

        // Perform forward pass with memory to capture intermediate outputs
        if (SupportsTraining)
        {
            ForwardWithMemory(input);
        }
        else
        {
            // If not in training mode, do regular forward pass
            Predict(input);
        }

        // Find the digit capsule layer (second-to-last layer, before reconstruction)
        // Use type-safe checking instead of string matching to avoid fragility
        int digitCapsLayerIndex = -1;
        for (int i = Layers.Count - 1; i >= 0; i--)
        {
            if (Layers[i] is DigitCapsuleLayer<T> ||
                Layers[i] is CapsuleLayer<T> ||
                Layers[i] is PrimaryCapsuleLayer<T>)
            {
                digitCapsLayerIndex = i;
                break;
            }
        }

        if (digitCapsLayerIndex == -1 || !_layerOutputs.TryGetValue(digitCapsLayerIndex, out var capsuleOutputs))
        {
            // Could not find capsule layer output
            return NumOps.Zero;
        }

        // Apply masking: zero out all capsules except the target capsule
        var maskedCapsules = ApplyCapsuleMask(capsuleOutputs, trueLabel);

        // Pass masked capsules through reconstruction layer
        var reconstruction = reconstructionLayer.Forward(maskedCapsules);

        // Flatten original input for comparison
        // Validate the input can be flattened before attempting reshape
        int expectedLength = 1;
        foreach (int dim in input._shape)
        {
            expectedLength *= dim;
        }

        if (expectedLength != input.Length)
        {
            throw new InvalidOperationException(
                $"Input tensor product of dimensions ({expectedLength}) " +
                $"does not match actual length ({input.Length}).");
        }

        var flattenedInput = input.Reshape([input.Length]);

        // Validate shapes match before computing MSE
        if (flattenedInput.Length != reconstruction.Length)
        {
            throw new InvalidOperationException(
                $"Shape mismatch: input length ({flattenedInput.Length}) " +
                $"does not match reconstruction length ({reconstruction.Length}). " +
                $"This indicates a misconfiguration in the reconstruction layer architecture.");
        }

        // Compute MSE loss using Engine operations for acceleration.
        // Math: sum((flattenedInput[i] - reconstruction[i])^2) / N
        // Engine.TensorSubtract is element-wise subtraction (same as the scalar loop).
        // Engine.TensorMultiply is element-wise multiplication (same as squaring diffs).
        // Engine.ReduceSum sums all elements (same as accumulating sumSquaredError).
        var diff = Engine.TensorSubtract(flattenedInput, reconstruction);
        var squaredDiff = Engine.TensorMultiply(diff, diff);
        int[] allAxes = Enumerable.Range(0, squaredDiff.Rank).ToArray();
        var sumTensor = Engine.ReduceSum(squaredDiff, allAxes, keepDims: false);
        T sumSquaredError = sumTensor[0];

        return NumOps.Divide(sumSquaredError, NumOps.FromDouble(flattenedInput.Length));
    }

    /// <summary>
    /// Applies masking to capsule outputs, zeroing out all capsules except the target.
    /// </summary>
    /// <param name="capsuleOutputs">The capsule output tensor.</param>
    /// <param name="targetClass">The target class index. If null, uses argmax.</param>
    /// <returns>Masked capsule tensor.</returns>
    /// <remarks>
    /// <para>
    /// During training, we mask out the activity vectors of all but the target capsule.
    /// During inference (targetClass = null), we use the capsule with the highest norm.
    /// </para>
    /// <para>
    /// Note: Current implementation applies the same target capsule mask to all batch elements.
    /// This is appropriate for reconstruction loss with batch size 1 or when all samples
    /// in the batch have the same target class. For per-sample masking with different targets,
    /// this method would need to accept an array of target indices.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyCapsuleMask(Tensor<T> capsuleOutputs, int? targetClass)
    {
        // Use provided label (training mode) or argmax of capsule norms (inference mode)
        int targetCapsuleIndex = targetClass.HasValue
            ? targetClass.Value
            : GetPredictedClass(capsuleOutputs);

        // Create masked copy
        var masked = capsuleOutputs.Clone();

        // Zero out all capsules except target
        // Shape is expected to be [batch, numCapsules, capsuleDim]
        // Note: Same target capsule is masked for all batch elements
        if (capsuleOutputs.Shape.Length >= 2)
        {
            int batchSize = capsuleOutputs.Shape[0];
            int numCapsules = capsuleOutputs.Shape[1];
            int capsuleDim = capsuleOutputs.Shape.Length > 2 ? capsuleOutputs.Shape[2] : 1;
            int covered = batchSize * numCapsules * capsuleDim;
            int[] zeroedCapsules = Enumerable.Range(0, numCapsules).Where(c => c != targetCapsuleIndex).ToArray();

            if (covered > 0 && covered <= masked.Length && zeroedCapsules.Length > 0)
            {
                // The [batch, numCapsules, capsuleDim] view covers the leading elements; any trailing
                // elements of a higher-rank input stay as they were.
                var flat = Engine.Reshape(masked, new[] { masked.Length });
                var head = Engine.Reshape(
                    Engine.TensorSlice(flat, new[] { 0 }, new[] { covered }),
                    new[] { batchSize, numCapsules, capsuleDim });
                var zeroedIndex = new Tensor<int>(zeroedCapsules, new[] { zeroedCapsules.Length });
                var filled = Engine.Reshape(Engine.TensorIndexFill(head, 1, zeroedIndex, NumOps.Zero), new[] { covered });
                var result = covered == masked.Length
                    ? filled
                    : Engine.TensorConcatenate(
                        new[] { filled, Engine.TensorSlice(flat, new[] { covered }, new[] { masked.Length - covered }) }, 0);
                masked = Engine.Reshape(result, capsuleOutputs._shape);
            }
        }

        return masked;
    }

    /// <summary>
    /// Gets the predicted class from capsule outputs based on capsule norms.
    /// </summary>
    /// <param name="capsuleOutputs">The capsule output tensor.</param>
    /// <returns>The index of the capsule with the highest norm.</returns>
    /// <remarks>
    /// Note: For batched inputs, this currently only examines the first batch element (batch index 0).
    /// For proper batched inference, this would need to return predictions for all batch elements.
    /// Current usage is primarily for reconstruction masking during training with batch size 1.
    /// </remarks>
    private int GetPredictedClass(Tensor<T> capsuleOutputs)
    {
        // Compute norm of each capsule and return argmax
        // Assuming shape is [batch, numCapsules, capsuleDim]
        // Currently only processes batch index 0 for simplicity
        int batchOffset = 0; // Could be parameterized for specific batch element
        int numCapsules = capsuleOutputs.Shape.Length > 1 ? capsuleOutputs.Shape[1] : 1;
        int capsuleDim = capsuleOutputs.Shape.Length > 2 ? capsuleOutputs.Shape[2] : 1;

        if (numCapsules <= 0 || capsuleDim <= 0)
        {
            return 0;
        }

        // Entries past the end of a short input counted as zero, so pad with zeros.
        int width = numCapsules * capsuleDim;
        int available = Math.Max(0, Math.Min(width, capsuleOutputs.Length - batchOffset));
        var firstSample = available > 0
            ? Engine.TensorSlice(Engine.Reshape(capsuleOutputs, new[] { capsuleOutputs.Length }),
                new[] { batchOffset }, new[] { available })
            : new Tensor<T>(new[] { 0 });
        if (available < width)
        {
            firstSample = Engine.TensorConcatenate(new[] { firstSample, new Tensor<T>(new[] { width - available }) }, 0);
        }

        var normsSquared = Engine.ReduceSum(
            Engine.TensorSquare(Engine.Reshape(firstSample, new[] { numCapsules, capsuleDim })), new[] { 1 }, false);

        // The scan started from a zero norm and moved only on a strictly larger one (never onto NaN).
        // Prepending that zero lets ArgMax (first of ties, never moving onto NaN) pick the same capsule.
        var withFloor = Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { 1 }), normsSquared }, 0);
        int best = Engine.TensorArgMax(withFloor, 0)[0];
        return best == 0 ? 0 : best - 1;
    }
}
