using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Transformer neural network architecture, which is particularly effective for
/// sequence-based tasks like natural language processing.
/// </summary>
/// <remarks>
/// <para>
/// The Transformer architecture is a type of neural network design that uses self-attention mechanisms
/// instead of recurrence or convolution. This approach allows the model to weigh the importance of 
/// different parts of the input sequence when producing each part of the output sequence.
/// </para>
/// <para>
/// The key components of a Transformer include:
/// - Multi-head attention layers: Allow the model to focus on different parts of the input
/// - Feed-forward networks: Process the attended information
/// - Layer normalization: Stabilize the network during training
/// - Residual connections: Help information flow through the network
/// </para>
/// <para><b>For Beginners:</b> A Transformer is a modern type of neural network that excels at 
/// understanding sequences of data, like sentences or time series.
/// 
/// Think of it like reading a book:
/// - When you read a sentence, some words are more important than others for understanding the meaning
/// - A Transformer can "pay attention" to different words based on their importance
/// - It can look at the entire context at once, rather than reading one word at a time
/// 
/// For example, in the sentence "The animal didn't cross the street because it was too wide",
/// the Transformer can figure out that "it" refers to "the street" by paying attention to the
/// relationship between these words.
/// 
/// Transformers are behind many recent AI advances, including large language models like GPT and BERT.
/// </para>
/// </remarks>
/// <example>
/// An encoder-decoder that learns to answer each source of three tokens with a target of four:
/// <code>
/// // sources: [samples, 3] token ids. targets: [samples, 4] token ids, each ending in the end token 2.
/// var architecture = new TransformerArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.Translation,
///     numEncoderLayers: 1, numDecoderLayers: 1, numHeads: 2, modelDimension: 16, feedForwardDimension: 32,
///     inputSize: 3, outputSize: 7, maxSequenceLength: 4, vocabularySize: 7);
/// var model = new Transformer&lt;float&gt;(architecture,
///     options: new TransformerOptions { DecoderStartTokenId = 1, EndTokenId = 2, PadTokenId = 0 });
///
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(model)
///     .ConfigureDataLoader(DataLoaders.FromTensors(sources, targets))
///     .BuildAsync();
///
/// // The probabilities of every token at each step the model writes.
/// var probabilities = result.Predict(sources);
/// </code>
/// A classifier has encoder layers only (<c>numDecoderLayers: 0</c>) and gives one row of class probabilities per sequence.
/// </example>
/// <typeparam name="T">The data type used for calculations (typically float or double).</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Attention Is All You Need", "https://arxiv.org/abs/1706.03762", Year = 2017, Authors = "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin")]
public partial class Transformer<T> : TokenLanguageModelLayoutBase<T>, IAuxiliaryLossLayer<T>, AiDotNet.Interfaces.ILanguageModel<T>
{
    private readonly TransformerOptions _options;

    /// <summary>
    /// Gets or sets whether auxiliary loss (attention regularization) should be used during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Attention regularization aggregates auxiliary losses from all MultiHeadAttentionLayers in the network.
    /// This includes both entropy regularization and head diversity penalties.
    /// </para>
    /// <para><b>For Beginners:</b> This controls attention quality across the entire Transformer.
    ///
    /// When enabled, the Transformer:
    /// - Collects regularization from all attention layers
    /// - Prevents attention collapse across the network
    /// - Encourages diverse attention patterns at all levels
    ///
    /// This is especially important for:
    /// - Deep transformers (many layers)
    /// - Models with many attention heads
    /// - Tasks requiring robust attention patterns
    ///
    /// The auxiliary loss helps maintain attention quality throughout training.
    /// </para>
    /// </remarks>
    public bool UseAuxiliaryLoss { get; set; } = false;

    /// <inheritdoc/>
    /// <remarks>
    /// Adapter satisfying <see cref="AiDotNet.Interfaces.ILanguageModel{T}"/> — the extension
    /// methods in <c>AiDotNet.Transformers.Extensions</c> use this over shape-heuristic gating
    /// so custom transformer subclasses can plug in. Delegates to <see cref="NeuralNetworkBase{T}.Predict"/>.
    /// </remarks>
    public Tensor<T> ForwardLogits(Tensor<T> tokenIds) => Predict(tokenIds);

    /// <summary>
    /// Gets or sets the weight for the attention regularization auxiliary loss.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This weight controls how much network-level attention regularization contributes to the total loss.
    /// Typical values range from 0.001 to 0.01.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how much to encourage good attention throughout the network.
    ///
    /// Common values:
    /// - 0.005 (default): Balanced network-level regularization
    /// - 0.001-0.003: Light regularization
    /// - 0.008-0.01: Strong regularization
    ///
    /// Higher values enforce stronger attention quality constraints.
    /// </para>
    /// </remarks>
    public T AuxiliaryLossWeight { get; set; }

    private T _lastAttentionRegularizationLoss;

    /// <summary>
    /// The configuration settings for this Transformer network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the architecture configuration which defines the structure and properties
    /// of this Transformer network, including settings like embedding size, number of attention 
    /// heads, and feed-forward dimensions.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the blueprint for our Transformer.
    /// 
    /// It contains all the important settings that determine how the Transformer works:
    /// - How many attention mechanisms to use
    /// - How large each part of the network should be
    /// - How information flows through the network
    /// 
    /// Just like a house blueprint defines the structure of a house, this architecture
    /// defines the structure of our Transformer neural network.
    /// </para>
    /// </remarks>
    private readonly TransformerArchitecture<T> _transformerArchitecture;

    /// <summary>
    /// Gets or sets the attention mask used in the Transformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// 1 lets a position be read and 0 hides it, from every attention layer, in training and in prediction. A mask of
    /// <c>[steps]</c> or <c>[batch, steps]</c> hides padding. A mask of
    /// <c>[batch or 1, reader, read]</c> says for each pair which position may read which; an encoder-decoder does not take it.
    /// For an encoder-decoder the mask is that of the source. Text generation hides future tokens without a mask.
    /// </para>
    /// </remarks>
    public Tensor<T>? AttentionMask
    {
        get => _attentionMask;
        set
        {
            _attentionMask = value;
            // A masked step trains an objective that carries the mask with the batch.
            ReconsiderTrainingObjectives();
        }
    }

    private Tensor<T>? _attentionMask;

    /// <summary>
    /// Each Predict frees its GPU intermediates as it ends, provided no layer keeps a tensor between calls
    /// (<see cref="NeuralNetworkBase{T}.LayersKeepNoResultsBetweenCalls"/>); otherwise the model keeps the default. A
    /// derived model may override Predict and keep a result itself, so only this exact type opts in.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(Transformer<T>) && LayersKeepNoResultsBetweenCalls();

    /// <summary>
    /// The optimizer used to update the Transformer's parameters during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The optimizer determines how the Transformer's parameters should be adjusted based on the calculated gradients.
    /// It's responsible for the learning process, controlling how quickly and in what manner the model improves.
    /// </para>
    /// <para><b>For Beginners:</b> The optimizer is like a coach for the Transformer.
    /// 
    /// Think of training the Transformer as teaching it to play a sport:
    /// - The optimizer decides how to adjust the Transformer's technique (its parameters)
    /// - It looks at how the Transformer performed (the loss) and suggests improvements
    /// - Different optimizers have different strategies, like focusing on quick improvements or steady, consistent progress
    /// 
    /// The choice of optimizer can significantly affect how well and how quickly the Transformer learns.
    /// </para>
    /// </remarks>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Overrides the base hook so any caller of <see cref="NeuralNetworkBase{T}.SetBaseTrainOptimizer"/>
    /// — typically <c>AiModelBuilder.ConfigureOptimizer</c> — also updates
    /// the subclass-private <see cref="_optimizer"/> field. Without this
    /// override, the field stayed pinned to whatever was constructed in
    /// the ctor, while training routed through the base optimizer slot —
    /// so <see cref="GetModelMetadata"/> and <see cref="SerializeNetworkSpecificData"/>
    /// (which read <see cref="_optimizer"/>) would report and persist the
    /// stale ctor optimizer instead of the live training one. The current
    /// effective optimizer is now the single source of truth for both
    /// reads and writes.
    /// </summary>
    internal override void SetBaseTrainOptimizer(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        // Resolve to the effective optimizer (null = reset to Vaswani
        // default), then route the SAME reference through both the base
        // slot AND _optimizer. Closes review-comments #1270.vhmE
        // (null-path leaving _optimizer stale) and .xEmL (null-path
        // leaving base slot null while _optimizer held the new instance,
        // so a subsequent Train() call's GetOrCreateBaseOptimizer would
        // lazy-create a THIRD optimizer instance — three-way divergence).
        // Single-source-of-truth: the same instance is _optimizer AND
        // _baseTrainOptimizer (via base.SetBaseTrainOptimizer), so all
        // read paths (GetModelMetadata / SerializeNetworkSpecificData /
        // GetOrCreateBaseOptimizer) see the same current optimizer.
        var effective = optimizer ?? CreateDefaultVaswaniOptimizer();
        base.SetBaseTrainOptimizer(effective);
        _optimizer = effective;
    }

    /// <summary>
    /// Constructs the Vaswani 2017 §5.3 default optimizer recipe used
    /// throughout this class — Adam (β₁=0.9, β₂=0.98, ε=1e-9, lr=1e-3
    /// sentinel) wrapped around a NoamSchedule bound to this instance's
    /// ModelDimension / WarmupSteps and stepped per batch. Single
    /// implementation called from the constructor's null-optimizer
    /// branch, the SetBaseTrainOptimizer null-reset path, and the
    /// deserialization fallback. Closes review-comment #1270.xEmP
    /// (the recipe was previously duplicated across all three call
    /// sites — drift between them was a real risk every time the
    /// recipe needed to evolve).
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultVaswaniOptimizer()
    {
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 1e-3,
                Beta2 = 0.98,
                Epsilon = 1e-9,
                LearningRateScheduler = new NoamSchedule(
                    modelDimension: _transformerArchitecture.ModelDimension,
                    warmupSteps: _transformerArchitecture.WarmupSteps),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
                // The official setup trains without clipping; TransformerOptions.MaxGradNorm turns it on, in the network.
                EnableGradientClipping = false,
            });
    }

    /// <summary>
    /// Resolves the default loss for a Transformer when the caller passes none. Starts from the task's
    /// generic default (<see cref="NeuralNetworkHelper{T}.GetDefaultLossFunction"/>) and, when that is
    /// categorical cross-entropy, upgrades it to the label-smoothed variant (ε = 0.1). "Attention Is All
    /// You Need" (Vaswani et al. 2017) trains with label smoothing 0.1, and it is the default in
    /// transformer recipes (fairseq label_smoothed_cross_entropy, the annotated transformer); it was
    /// missing here, which let batched (averaged-gradient) training overshoot the Noam warmup into a
    /// saturated, frozen softmax and stall short of convergence (ooples/AiDotNet#1559). Non-classification
    /// defaults (regression MSE, etc.) are returned unchanged; an explicitly-supplied loss always wins.
    /// </summary>
    private static ILossFunction<T> ResolveDefaultLoss(TransformerArchitecture<T> architecture)
    {
        var defaultLoss = NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        // A sequence-to-sequence model over a vocabulary chooses tokens, for which the task's squared error does not fit.
        return defaultLoss is CategoricalCrossEntropyLoss<T> || architecture.IsEncoderDecoder && architecture.WritesTokens
            ? new CategoricalCrossEntropyLoss<T>(labelSmoothing: 0.1)
            : defaultLoss;
    }

    /// <summary>
    /// Creates a new Transformer neural network with the specified architecture.
    /// </summary>
    /// <param name="architecture">
    /// The architecture configuration that defines how this Transformer will be structured.
    /// This includes settings like embedding size, number of attention heads, and feed-forward dimensions.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor initializes a new Transformer neural network with the provided architecture
    /// configuration. It passes the architecture to the base class constructor and also stores it
    /// for use in initializing the Transformer-specific layers.
    /// </para>
    /// <para><b>For Beginners:</b> This is where we create our Transformer network.
    /// 
    /// When you create a new Transformer, you provide a blueprint (the architecture) that specifies:
    /// - How many layers it should have
    /// - How attention works in the network
    /// - How large the various components should be
    /// 
    /// This is similar to how you might specify the size, number of rooms, and layout when building a house.
    /// </para>
    /// </remarks>
    public Transformer(TransformerArchitecture<T> architecture, ILossFunction<T>? lossFunction = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, TransformerOptions? options = null) :
        base(architecture, lossFunction ?? ResolveDefaultLoss(architecture), options?.MaxGradNorm ?? 0)
    {
        _options = options ?? new TransformerOptions();
        _options.Validate(architecture);
        Options = _options;
        _transformerArchitecture = architecture;
        // Default optimizer for Transformer is Adam, not vanilla GradientDescent.
        // Vaswani 2017 ("Attention Is All You Need") trains Transformers with Adam
        // (β₁=0.9, β₂=0.98, ε=1e-9) — vanilla SGD does not produce competitive
        // models on attention architectures because attention's softmax + LayerNorm
        // gradient surface has very different scales across parameters and SGD's
        // single-rate update can't accommodate that without per-parameter adaptation.
        // Every other neural-net family in this library defaults to Adam via
        // GetOrCreateBaseOptimizer(); Transformer was the lone outlier defaulting
        // to GradientDescent, which made byte-LM training silently fail to converge
        // (see ooples/AiDotNet#1264 for the V=256 reproducer that demonstrates this).
        // LR=1e-3 follows PyTorch's torch.optim.Adam default and lines up with the
        // Adam paper's recommendation; consumers needing the Vaswani-2017 schedule
        // (warmup + inverse-sqrt decay) can pass an explicit optimizer + scheduler.
        if (optimizer is null)
        {
            // Vaswani 2017 §5.3 hyperparameters, applied AS A RECIPE
            // (β₁=0.9, β₂=0.98, ε=1e-9). When the NoamSchedule is attached
            // below, GradientBasedOptimizerBase uses the scheduler's
            // CurrentLearningRate AS THE ABSOLUTE LR for each step
            // (InitialLearningRate=1e-3 acts only as the base ctor's
            // positive-lr-guard sentinel — it is bypassed entirely once a
            // scheduler is present). Effective LR per batch equals
            // NoamSchedule(t) directly, NOT InitialLearningRate × NoamSchedule(t).
            // Closes review-comment #1270.vhm-.
            //
            // β₂=0.98 (not the library default 0.999) is paired with the
            // inverse-sqrt warmup schedule: the small β₂ tracks
            // attention/embedding gradients that change rapidly during
            // training, while warmup keeps the early-step LR small enough
            // that the (still-stabilizing) second-moment estimates don't
            // produce mis-scaled updates. Applying β₂=0.98 WITHOUT the
            // schedule is broken — the previous default (β₂=0.999, no
            // schedule) was a workaround for that mismatch. We now apply
            // them together so the recipe matches the paper exactly.
            //
            // Recipe construction lives in CreateDefaultVaswaniOptimizer
            // (see below). All three callers — ctor / SetBaseTrainOptimizer
            // null-reset / Deserialize fallback — go through the same helper
            // so the recipe can't drift between sites. Closes #1270.xEmP.
            _optimizer = CreateDefaultVaswaniOptimizer();
        }
        else
        {
            _optimizer = optimizer;
        }

        // Mirror our optimizer into the base class's training-optimizer
        // slot so AiModelBuilder.ConfigureOptimizer (which calls
        // NeuralNetworkBase.SetBaseTrainOptimizer before nn.Train) and our
        // Train override resolve to the SAME optimizer instance. Without
        // this, the base's GetOrCreateBaseOptimizer would lazy-construct a
        // separate default Adam the first time anything outside our Train
        // override touched it (e.g. via TrainBatched on the base path),
        // and the streaming-loader optimizer override couldn't reach us.
        SetBaseTrainOptimizer(_optimizer);

        // Initialize NumOps-based fields
        AuxiliaryLossWeight = NumOps.FromDouble(0.005);
        _lastAttentionRegularizationLoss = NumOps.Zero;

        InitializeLayers();
    }

    /// <summary>
    /// Sets up the layers of the Transformer network based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method either uses custom layers provided by the user or creates default Transformer layers.
    /// A typical Transformer consists of attention mechanisms, normalization layers, and feed-forward networks.
    /// </para>
    /// <para><b>For Beginners:</b> This method builds the actual structure of the Transformer.
    /// 
    /// It works in one of two ways:
    /// - If you've provided your own custom layers, it uses those
    /// - Otherwise, it creates a standard set of Transformer layers
    /// 
    /// These layers typically include:
    /// - Attention layers (which let the model focus on relevant parts of the input)
    /// - Normalization layers (which keep the numbers from getting too large or small)
    /// - Feed-forward layers (which process the information)
    /// 
    /// It's like assembling the rooms and sections of a house according to the blueprint.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else
        {
            // Use default transformer layer configuration if no layers are provided
            Layers.AddRange(LayerHelper<T>.CreateDefaultTransformerLayers(_transformerArchitecture, _options));

            // OPT-IN log-softmax-cross-entropy head (numerically-stable training on LOGITS).
            // When the caller supplies CrossEntropyWithLogitsLoss — which fuses a stable
            // log-softmax + NLL over the class axis — the head must emit LOGITS, not a softmax
            // probability distribution, or the loss would log-softmax an already-softmaxed input.
            // The default classification head appends a final Softmax ActivationLayer; drop it so
            // the forward (training AND the tape/compiled loss) sees logits. Inference re-applies
            // softmax in PredictCore, so Predict() still returns a probability distribution —
            // callers, LAMBADA/held-out eval, and Probabilities()/LogProbabilities() are UNCHANGED.
            // Purely opt-in: any other loss (the default CategoricalCrossEntropy included) leaves
            // the softmax head in place, so the default output path is byte-for-byte identical.
            // Independent labels have the same pair: a sigmoid head, and a loss that applies the sigmoid itself.
            if ((LossFunction is LossFunctions.CrossEntropyWithLogitsLoss<T>
                    || LossFunction is LossFunctions.BinaryCrossEntropyWithLogitsLoss<T> && _transformerArchitecture.WritesIndependentLabels)
                && Layers.Count > 0
                && Layers[Layers.Count - 1] is Layers.ActivationLayer<T>)
            {
                Layers.RemoveAt(Layers.Count - 1);
                _headEmitsLogits = true;
            }
        }
    }

    /// <summary>
    /// Returns the runtime input shape seen by the default token-embedding stack.
    /// </summary>
    /// <remarks>
    /// A token Transformer consumes <c>[batch, sequence]</c>. The generic two-dimensional
    /// architecture reports the per-sample shape as <c>[1, sequence]</c>; letting the base
    /// hook prepend its batch axis turns that into <c>[1, 1, sequence]</c>. If a later lazy
    /// layer rejects the shape walk, that rank-3 value becomes the resolver's fallback and
    /// <see cref="SequenceTokenSliceLayer{T}"/> incorrectly binds its hidden width to the
    /// sequence length. Publish the actual rank-2 token tensor here so the slice remains lazy
    /// until it sees <c>[batch, sequence, d_model]</c> and resolves to <c>[d_model]</c>, as the
    /// Transformer representation contract requires. Custom layer stacks retain the base hook
    /// because they may intentionally preprocess a different architecture shape.
    /// </remarks>
    protected override int[]? TryGetArchitectureInputShape()
    {
        bool usesDefaultTokenStack = _transformerArchitecture.VocabularySize > 0
            && (Architecture.Layers is null || Architecture.Layers.Count == 0);
        if (!usesDefaultTokenStack)
            return base.TryGetArchitectureInputShape();

        int sequenceLength = _transformerArchitecture.InputSize;
        return sequenceLength > 0 ? [1, sequenceLength] : null;
    }

    /// <summary>
    /// True when the output head emits raw LOGITS (the final Softmax activation layer was dropped
    /// for the opt-in <see cref="LossFunctions.CrossEntropyWithLogitsLoss{T}"/> training path).
    /// Inference (<see cref="PredictCore"/>) re-applies softmax so Predict() output is unchanged.
    /// Round-trips via serialization; defaults false (the standard softmax-probability head).
    /// </summary>
    private bool _headEmitsLogits;

    /// <summary>
    /// Ensures that custom layers provided for the Transformer are shape-compatible.
    /// </summary>
    /// <param name="layers">The list of layers to validate.</param>
    /// <remarks>
    /// <para>
    /// Custom Transformer layer lists are validated by input/output shape compatibility.
    /// This allows research architectures to replace the standard attention, normalization,
    /// and readout substrate with domain-specific layers while still catching broken
    /// layer-to-layer shape contracts.
    /// </para>
    /// <para><b>For Beginners:</b> This method checks whether your custom layers fit together.
    /// It verifies that each layer can receive the previous layer's output and that the final
    /// layer produces the expected output size.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Thrown when derived Transformer implementations add additional validation failures.
    /// </exception>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        // Custom Transformer layer lists may replace the classical
        // attention/norm/readout substrate with domain-specific layers.
        // The framework contract is shape compatibility; concrete layer-type
        // identity is not a valid extensibility boundary.
        base.ValidateCustomLayers(layers);
    }

    /// <summary>
    /// Computes the auxiliary loss for attention regularization across all attention layers.
    /// </summary>
    /// <returns>The computed attention regularization auxiliary loss.</returns>
    /// <remarks>
    /// <para>
    /// This method aggregates auxiliary losses from all MultiHeadAttentionLayers in the Transformer.
    /// It collects both entropy regularization and head diversity penalties from each attention layer.
    /// Formula: L = (1/N) * Σ_layers auxloss_i where N = number of attention layers
    /// </para>
    /// <para><b>For Beginners:</b> This calculates network-wide attention quality.
    ///
    /// Transformer attention regularization works by:
    /// 1. Finding all attention layers in the network
    /// 2. Computing auxiliary loss for each layer (if enabled)
    /// 3. Averaging these losses across all layers
    /// 4. Returning the network-level regularization penalty
    ///
    /// This helps because:
    /// - Maintains attention quality throughout the entire network
    /// - Prevents attention collapse at any level
    /// - Encourages diverse attention patterns across all layers
    /// - Improves interpretability and robustness
    ///
    /// The auxiliary loss is added to the main task loss during training.
    /// </para>
    /// </remarks>
    public T ComputeAuxiliaryLoss()
    {
        if (!UseAuxiliaryLoss)
        {
            _lastAttentionRegularizationLoss = NumOps.Zero;
            return NumOps.Zero;
        }

        var layerAuxLosses = new List<T>();

        // Aggregate auxiliary losses from all attention layers — including the
        // attention sublayers hosted inside composite encoder/decoder blocks (the
        // default factory layout); a top-level-only walk silently disables attention
        // regularization for every default-built transformer.
        foreach (var layer in EnumerateLayersAndSubLayers())
        {
            if (layer is IAuxiliaryLossLayer<T> auxLayer && auxLayer.UseAuxiliaryLoss)
            {
                layerAuxLosses.Add(auxLayer.ComputeAuxiliaryLoss());
            }
        }

        int attentionLayerCount = layerAuxLosses.Count;
        T totalAuxLoss = attentionLayerCount > 0 ? Engine.Sum(new Vector<T>(layerAuxLosses)) : NumOps.Zero;

        // Average over all attention layers
        if (attentionLayerCount > 0)
        {
            totalAuxLoss = NumOps.Divide(totalAuxLoss, NumOps.FromDouble(attentionLayerCount));
        }

        _lastAttentionRegularizationLoss = totalAuxLoss;
        return totalAuxLoss;
    }

    /// <summary>
    /// Gets diagnostic information about the attention regularization auxiliary loss.
    /// </summary>
    /// <returns>A dictionary containing diagnostic information about network-level attention regularization.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed diagnostics about attention regularization across the Transformer,
    /// including aggregated losses, layer counts, and configuration parameters.
    /// This information is useful for monitoring training progress and debugging attention issues.
    /// </para>
    /// <para><b>For Beginners:</b> This provides information about how attention works across the network.
    ///
    /// The diagnostics include:
    /// - Total attention regularization loss (averaged across layers)
    /// - Weight applied to the regularization
    /// - Number of attention layers with regularization enabled
    /// - Whether network-level regularization is enabled
    ///
    /// This helps you:
    /// - Monitor attention quality throughout the network
    /// - Debug issues with attention collapse
    /// - Understand the impact of regularization at the network level
    /// - Track which layers are contributing to regularization
    ///
    /// You can use this information to adjust regularization settings for better training results.
    /// </para>
    /// </remarks>
    public Dictionary<string, string> GetAuxiliaryLossDiagnostics()
    {
        var diagnostics = new Dictionary<string, string>
        {
            { "TotalAttentionRegularizationLoss", _lastAttentionRegularizationLoss?.ToString() ?? "0" },
            { "AttentionRegularizationWeight", AuxiliaryLossWeight?.ToString() ?? "0.005" },
            { "UseAttentionRegularization", UseAuxiliaryLoss.ToString() }
        };

        // Count attention layers with regularization enabled — block-aware: the default
        // factory hosts attention inside composite encoder/decoder blocks, so a
        // top-level-only count reports 0 for every default-built transformer.
        int attentionLayerCount = EnumerateLayersAndSubLayers()
            .OfType<IAuxiliaryLossLayer<T>>()
            .Count(l => l.UseAuxiliaryLoss);
        diagnostics["AttentionLayersWithRegularization"] = attentionLayerCount.ToString();

        // Total attention layers (top-level or hosted inside composite blocks)
        int totalAttentionLayers = EnumerateLayersAndSubLayers()
            .OfType<MultiHeadAttentionLayer<T>>().Count();
        diagnostics["TotalAttentionLayers"] = totalAttentionLayers.ToString();

        return diagnostics;
    }

    /// <summary>
    /// Enumerates every layer plus the registered sublayers of composite layers (one
    /// level deep — the encoder/decoder blocks the default factory emits). Used by the
    /// auxiliary-loss aggregation and diagnostics so block-hosted attention layers are
    /// seen exactly like top-level ones.
    /// </summary>
    private IEnumerable<ILayer<T>> EnumerateLayersAndSubLayers()
    {
        foreach (var layer in Layers)
        {
            yield return layer;
            if (layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> baseLayer)
            {
                foreach (var sub in baseLayer.GetSubLayers())
                    yield return sub;
            }
        }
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

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Performs a forward pass through the Transformer network to generate predictions.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor containing the predictions.</returns>
    /// <remarks>
    /// <para>
    /// This method passes the input through each layer of the Transformer sequentially.
    /// It handles both the encoder and decoder parts of the Transformer if present.
    /// </para>
    /// <para><b>For Beginners:</b> This method takes your input data and runs it through the entire Transformer.
    /// 
    /// It's like sending a message through a complex machine:
    /// - The input goes through each part of the Transformer in order
    /// - Each layer processes the data in its own way (attention, normalization, etc.)
    /// - The final output is the Transformer's prediction or transformation of your input
    /// 
    /// This is used when you want to use a trained Transformer to process new data.
    /// </para>
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>
    /// Transformer's eager forward routes the encoder/decoder
    /// cross-attention pattern: <see cref="DecoderLayer{T}"/> takes the
    /// encoder's output as a second input, <see cref="AttentionLayer{T}"/>
    /// takes the attention mask as a second input, and other layers are
    /// invoked through the standard single-input
    /// <see cref="ILayer{T}.Forward(Tensor{T})"/>. The encoder output is
    /// captured at the last <see cref="MultiHeadAttentionLayer{T}"/>
    /// before any decoder layer in the chain. The public
    /// <see cref="NeuralNetworkBase{T}.Predict"/> wrapper handles
    /// training-mode toggle, no-grad scope, batch-dim promotion, and
    /// output squeeze — see that method's remarks for the inference-
    /// scaffolding contract (issue #1221).
    /// </remarks>
    protected override Tensor<T> PredictEager(Tensor<T> input)
    {

        return RunLayerWalk(input);
    }

    /// <summary>
    /// Inference funnel. When the opt-in logits head is active
    /// (<see cref="_headEmitsLogits"/> — set only when the caller supplied
    /// <see cref="LossFunctions.CrossEntropyWithLogitsLoss{T}"/>), the layer stack ends at the
    /// logits (the final Softmax layer was removed so training/loss operate on logits). Re-apply
    /// softmax over the class axis HERE so <c>Predict</c> still returns a probability distribution.
    /// Overriding <see cref="PredictCore"/> (rather than only <see cref="PredictEager"/>) applies
    /// the softmax on EVERY inference path — eager, GPU-optimized, and the auto-compiled inference
    /// plan — since they all funnel through PredictCore. For the default (softmax-head) path
    /// <c>_headEmitsLogits</c> is false and this is a passthrough — inference output is unchanged.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (IsEncoderDecoder) return PredictTarget(input);
        RejectDecoderInput();
        Tensor<T> output;
        if (AttentionMask is null)
        {
            output = base.PredictCore(input);
        }
        else
        {
            // Past the compiled plans, which were traced without the mask.
            output = RunLayerWalk(BatchedSource(input, out bool single));
            if (single && output.Rank > 1 && output.Shape[0] == 1) output = Engine.Reshape(output, output.Shape.ToArray().Skip(1).ToArray());
        }

        int classes = output.Rank - 1;
        double sharpness = 1.0 / _transformerArchitecture.Temperature;
        if (_headEmitsLogits)
        {
            if (_transformerArchitecture.WritesIndependentLabels) return Engine.Sigmoid(output);
            return Engine.Softmax(sharpness == 1.0 ? output : Engine.TensorMultiplyScalar(output, NumOps.FromDouble(sharpness)), classes);
        }
        // softmax(scores / T) from the probabilities: they are softmax(scores), so their logarithm is the scores up to a constant.
        return sharpness == 1.0 ? output
            : Engine.Softmax(Engine.TensorMultiplyScalar(Engine.TensorLog(Engine.TensorAddScalar(output, NumOps.FromDouble(1e-30))), NumOps.FromDouble(sharpness)), classes);
    }

    /// <summary>
    /// The transformer's sequential layer walk with encoder→decoder context routing.
    /// Shared by <see cref="PredictEager"/> and <see cref="ForwardForTraining"/> so
    /// inference and the tape-recorded training forward feed decoders identically.
    /// </summary>
    /// <remarks>
    /// Handles BOTH encoder layouts: the composite <see cref="TransformerEncoderBlock{T}"/> /
    /// <see cref="TransformerDecoderBlock{T}"/> pairs the default factory emits
    /// (<c>LayerHelper.CreateDefaultTransformerLayers</c>), and the discrete
    /// MultiHeadAttention/LayerNorm/Dense sequence used by custom layer lists. Decoder
    /// blocks receive the captured encoder output as their cross-attention context —
    /// the single-input <c>Forward</c> the generic walk would call degenerates their
    /// cross-attention to a second self-attention, silently discarding the encoder.
    /// </remarks>
    private Tensor<T> RunLayerWalk(Tensor<T> input, Tensor<T>? attentionMask = null)
    {
        Tensor<T> output = input;
        Tensor<T>? encoderOutput = null;
        bool seenDecoder = false;
        attentionMask ??= AttentionMask;
        Tensor<T> mask = attentionMask ?? Tensor<T>.CreateDefault(input._shape, NumOps.One); // Default to all ones if no mask is provided
        var (keyMask, scoreBias) = BlockMasks(attentionMask, input);

        // #1824: under the inference recycle arena this walk Resets the arena between layers to
        // bound the forward's peak to ~one block (see NeuralNetworkBase.Predict). `mask` is read
        // by EVERY attention layer, so it must survive those Resets — detach it to GC once up
        // front. (No-op on the training / non-arena paths — RunLayerWalk is shared with
        // ForwardForTraining, where _inferenceRecycleArena is null and recycling never fires.)
        bool recycle = InferenceRecycleActive;
        if (recycle)
        {
            mask = DetachFromArena(mask);
            if (keyMask is not null) keyMask = DetachFromArena(keyMask);
            if (scoreBias is not null) scoreBias = DetachFromArena(scoreBias);
        }
        int lastLayer = Layers.Count - 1;

        // Process all layers sequentially
        // The layer list structure: input projection, positional encoding, dropout, then encoder/decoder blocks
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is DecoderLayer<T> decoderLayer)
            {
                seenDecoder = true;
                // Decoder layer with cross-attention needs encoder output
                output = decoderLayer.Forward(output, encoderOutput ?? output, mask);
            }
            else if (Layers[i] is TransformerDecoderBlock<T> decoderBlock)
            {
                seenDecoder = true;
                // Composite decoder block: feed the frozen encoder output as the
                // cross-attention context (Q from the decoder stream, K/V from the
                // encoder — Vaswani §3.2.3). Falls back to the running stream for
                // decoder-only stacks with no upstream encoder.
                output = keyMask is null && scoreBias is null ? decoderBlock.Forward(output, encoderOutput ?? output)
                    : decoderBlock.ForwardMasked(output, encoderOutput, keyMask, keyMask, scoreBias);
            }
            else if (Layers[i] is TransformerEncoderBlock<T> encoderBlock && (keyMask is not null || scoreBias is not null))
            {
                output = encoderBlock.ForwardMasked(output, keyMask, scoreBias);
            }
            else if (Layers[i] is AttentionLayer<T> attentionLayer)
            {
                output = attentionLayer.Forward(output, mask);
            }
            else
            {
                output = Layers[i].Forward(output);
            }

            // #1824: recycle this layer's forward scratch before the next layer allocates —
            // detach the running stream to GC, then Reset the arena. Done BEFORE the encoder-
            // output capture below so `encoderOutput` (assigned from `output`) is the detached
            // GC copy and survives every subsequent per-layer Reset until a decoder consumes it.
            // Skip the last layer — Predict detaches the final output. No-op when not recycling.
            if (recycle && i < lastLayer)
                output = DetachAndRecycleBetweenLayers(output);

            // Track encoder output for cross-attention in decoders.
            // The encoder output we want is the LAST encoder block's
            // output before any decoder in the chain — for an
            // encoder stack with multiple blocks, decoder cross-attention
            // should consume the fully-encoded representation, not the
            // first encoder block's output. Keep updating `encoderOutput`
            // on every encoder block until we hit the first
            // decoder; after that, freeze it (subsequent decoder blocks
            // share the same encoder context). Matches both the composite
            // TransformerEncoderBlock layout (the default factory) and the
            // discrete MultiHeadAttention layout (custom layer lists).
            if (!seenDecoder
                && EndsEncoder(i))
            {
                // Only capture if there's a decoder downstream — otherwise
                // there's no consumer for this state and we'd be retaining
                // a tensor reference unnecessarily.
                for (int j = i + 1; j < Layers.Count; j++)
                {
                    if (Layers[j] is DecoderLayer<T> || Layers[j] is TransformerDecoderBlock<T>)
                    {
                        encoderOutput = output;
                        break;
                    }
                }
            }
        }

        return output;
    }

    /// <summary>
    /// Training forward. Encoder-decoder transformers must route the encoder output into
    /// each decoder block's cross-attention — the base class's generic sequential walk
    /// calls every layer's single-input <c>Forward</c>, which degenerates decoder
    /// cross-attention to self-attention over the decoder's own stream, silently
    /// discarding the encoder during TRAINING as well as inference. Encoder-only
    /// transformers defer to the base implementation (keeping gradient checkpointing
    /// and weight streaming).
    /// </summary>
    /// <remarks>
    /// Gradient checkpointing IS honored on the decoder-aware path, but with a
    /// decoder-specific segmentation (see <see cref="RunCheckpointedLayerWalk"/>): the
    /// encoder→decoder fan-in (cross-attention consuming the frozen encoder output) must
    /// never cross a checkpoint-segment boundary, or the recompute-time vector-Jacobian
    /// product — which flows only through each segment's single chain input — silently
    /// drops the cross-attention gradient contribution. All ops in the walk route through
    /// registered sublayers/Engine, so the gradient tape records them as usual.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (IsEncoderDecoder)
        {
            if (AuxiliaryInput is null)
                throw new InvalidOperationException(
                    "The training forward of an encoder-decoder needs the decoder's input besides the source. Train(source, target) derives it from the target.");
            return TrainingOutput(TeacherForced(BatchedSource(input, out _), AuxiliaryInput));
        }
        RejectDecoderInput();
        return ForwardForTraining(input, null);
    }

    private Tensor<T> ForwardForTraining(Tensor<T> input, Tensor<T>? attentionMask)
    {
        attentionMask ??= AttentionMask;
        bool hasDecoder = false;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is TransformerDecoderBlock<T> || Layers[i] is DecoderLayer<T>)
            {
                hasDecoder = true;
                break;
            }
        }

        if (!hasDecoder && attentionMask is null)
            return base.ForwardForTraining(input);

        // Mirror the base method's reproducibility contract (dropout masks derive from
        // the wired per-layer seeds) before running the decoder-aware walk.
        EnsureLayerRandomSeedsWired();

        int segmentSize = TrainingSegmentSize(input);
        if (segmentSize > 0 && Layers.Count > segmentSize && CanUseGradientCheckpointingForCurrentLayerGraph())
        {
            return RunCheckpointedLayerWalk(input, segmentSize, attentionMask);
        }

        return RunLayerWalk(input, attentionMask);
    }

    // The layers in one checkpoint segment, or 0 for no checkpointing.
    private int TrainingSegmentSize(Tensor<T> input)
    {
        // Mirror the base method's checkpointing opt-in resolution: the builder-set
        // segment size wins; the memory-manager fallback preserves behavior for users
        // who configured via EnableMemoryManagement directly (same sqrt(N) heuristic).
        int segmentSize = GradientCheckpointingSegmentSize;
        if (segmentSize <= 0 && _memoryManager is not null && _memoryManager.IsCheckpointingEnabled)
        {
            segmentSize = Math.Max(1, (int)Math.Sqrt(Math.Max(1, Layers.Count)));
        }
        if (segmentSize <= 0)
        {
            // Neither set: the step decides, as the base forward does.
            segmentSize = AutomaticCheckpointSegmentSizeFor(input);
        }
        return segmentSize;
    }

    /// <summary>Whether the encoder's output is final behind layer <paramref name="index"/>, unless another encoder layer follows.</summary>
    private bool EndsEncoder(int index) => Layers[index] is MultiHeadAttentionLayer<T> or TransformerEncoderBlock<T>
        || Layers[index] is LayerNormalizationLayer<T> && index > 0 && Layers[index - 1] is TransformerEncoderBlock<T>;

    // The mask as the transformer blocks take it: per position [batch, steps], or per pair as a term [batch, heads, reader, read]
    // of the attention scores.
    private (Tensor<T>? Keys, Tensor<T>? Scores) BlockMasks(Tensor<T>? mask, Tensor<T> input)
    {
        if (mask is null || !Layers.Any(layer => layer is TransformerEncoderBlock<T> or TransformerDecoderBlock<T>)) return (null, null);
        int batch = input.Shape[0], steps = input.Rank > 1 ? input.Shape[1] : 1;
        if (mask.Rank <= 2) return (PositionMask(mask, batch, steps), null);
        if (mask.Rank != 3 || mask.Shape[1] != steps || mask.Shape[2] != steps || mask.Shape[0] != 1 && mask.Shape[0] != batch)
            throw MaskDoesNotFit(mask, batch, steps);
        var bias = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(mask, NumOps.FromDouble(-1.0)), NumOps.FromDouble(1e9));
        return (null, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { mask.Shape[0], 1, steps, steps }),
            new[] { batch, _transformerArchitecture.NumHeads, steps, steps }));
    }

    private Tensor<T> PositionMask(Tensor<T> mask, int batch, int steps)
    {
        if (mask.Rank == 2 && mask.Shape[0] == batch && mask.Shape[1] == steps) return mask;
        if (mask.Length == steps && (mask.Rank == 1 || mask.Rank == 2 && mask.Shape[0] == 1))
            return Engine.TensorBroadcastTo(Engine.Reshape(mask, new[] { 1, steps }), new[] { batch, steps });
        throw MaskDoesNotFit(mask, batch, steps);
    }

    private static InvalidOperationException MaskDoesNotFit(Tensor<T> mask, int batch, int steps) => new(
        $"The attention mask [{Describe(mask)}] does not fit an input of {batch} sequences of {steps} steps: use [{steps}], [{batch}, {steps}] or [{batch}, {steps}, {steps}].");

    /// <summary>
    /// Mutable cell that carries the frozen encoder output into decoder layer-forward
    /// delegates. A plain captured local can't work here: the checkpoint recompute
    /// re-executes the decoder segment during backward, and the context the decoders
    /// read must be REBOUND to the recomputed segment input (reference-equal to the
    /// inner tape's source tensor) for the cross-attention VJP to be captured.
    /// </summary>
    private sealed class EncoderContextHolder
    {
        public Tensor<T>? Context;
    }

    /// <summary>
    /// Gradient-checkpointed variant of <see cref="RunLayerWalk"/> for encoder-decoder
    /// (and decoder-only) stacks. Produces the same outputs and the same gradients as the
    /// un-checkpointed walk while only storing segment-boundary activations.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Why the walk is split into regions.</b>
    /// <see cref="AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing{T}"/> records each
    /// segment as a single-input op: during backward it recomputes the segment from its
    /// stored boundary input and computes the VJP <i>w.r.t. that input only</i>. Decoder
    /// cross-attention additionally consumes the frozen encoder output — if that tensor
    /// crossed a segment boundary as a side-channel (a captured closure variable), its
    /// gradient contribution would be silently dropped. The fix is structural:
    /// </para>
    /// <list type="number">
    /// <item><b>Region A</b> — layers up to and including the encoder-context capture point
    /// (the LAST MultiHeadAttention/TransformerEncoderBlock before the first decoder, the
    /// same rule <see cref="RunLayerWalk"/> uses). Checkpointed normally: no fan-in exists
    /// here. Region A's output IS the encoder context.</item>
    /// <item><b>Region B</b> — everything from the capture point (exclusive) through the
    /// LAST decoder, as ONE segment whose input is the encoder context. The first delegate
    /// rebinds the context holder to its own input, so during backward recompute the
    /// decoders read a context reference-equal to the inner tape's source tensor and the
    /// cross-attention VJP flows into the chain gradient correctly. The coarser segment
    /// trades one extra forward of the decoder stack for gradient correctness.</item>
    /// <item><b>Region C</b> — layers after the last decoder (e.g. the output projection).
    /// No fan-in; checkpointed normally.</item>
    /// </list>
    /// <para>
    /// Decoder-only stacks (no capture point) need no special segmentation: each decoder's
    /// cross context falls back to its own running stream input (<c>holder.Context ?? x</c>
    /// with a never-set holder), which is always recorded on the recompute tape.
    /// </para>
    /// </remarks>
    private Tensor<T> RunCheckpointedLayerWalk(Tensor<T> input, int segmentSize, Tensor<T>? attentionMask)
    {
        var (keyMask, scoreBias) = BlockMasks(attentionMask, input);
        bool masked = keyMask is not null || scoreBias is not null;
        Tensor<T> mask = attentionMask ?? Tensor<T>.CreateDefault(input._shape, NumOps.One);
        var holder = new EncoderContextHolder();

        int firstDecoderIdx = -1, lastDecoderIdx = -1;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is DecoderLayer<T> || Layers[i] is TransformerDecoderBlock<T>)
            {
                if (firstDecoderIdx < 0) firstDecoderIdx = i;
                lastDecoderIdx = i;
            }
        }

        // Same capture rule as RunLayerWalk: the last encoder representation before the
        // first decoder. -1 means decoder-only (no encoder context to freeze).
        int captureIdx = -1;
        for (int i = 0; i < firstDecoderIdx; i++)
        {
            if (EndsEncoder(i))
                captureIdx = i;
        }

        Func<Tensor<T>, Tensor<T>> BuildLayerFunc(int idx)
        {
            var layer = Layers[idx];
            if (layer is DecoderLayer<T> decoderLayer)
                return x => decoderLayer.Forward(x, holder.Context ?? x, mask);
            if (layer is TransformerDecoderBlock<T> decoderBlock)
                return x => masked ? decoderBlock.ForwardMasked(x, holder.Context, keyMask, keyMask, scoreBias)
                    : decoderBlock.Forward(x, holder.Context ?? x);
            if (masked && layer is TransformerEncoderBlock<T> encoderBlock)
                return x => encoderBlock.ForwardMasked(x, keyMask, scoreBias);
            if (layer is AttentionLayer<T> attentionLayer)
                return x => attentionLayer.Forward(x, mask);
            return layer.Forward;
        }

        Func<Tensor<T>, Tensor<T>>[] BuildFuncs(int startIdx, int endIdxExclusive)
        {
            var fns = new Func<Tensor<T>, Tensor<T>>[endIdxExclusive - startIdx];
            for (int i = startIdx; i < endIdxExclusive; i++)
                fns[i - startIdx] = BuildLayerFunc(i);
            return fns;
        }

        if (captureIdx < 0)
        {
            // Decoder-only: every cross context is the decoder's own intra-segment stream
            // input, so the standard uniform segmentation is already gradient-correct.
            return AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing<T>.Checkpoint(
                BuildFuncs(0, Layers.Count), input, segmentSize);
        }

        // Region A: input → encoder context (checkpointed normally).
        var encoderContext = AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing<T>.Checkpoint(
            BuildFuncs(0, captureIdx + 1), input, segmentSize);

        // Region B: (capture, lastDecoder] as ONE segment. Rebind the holder inside the
        // segment's first delegate so the initial forward AND every backward recompute
        // bind the context to the segment's (re)input — reference equality with the
        // recompute tape's source is what makes the cross-attention VJP land in the
        // chain gradient instead of being dropped.
        var regionB = BuildFuncs(captureIdx + 1, lastDecoderIdx + 1);
        var firstB = regionB[0];
        regionB[0] = x =>
        {
            holder.Context = x;
            return firstB(x);
        };
        var decoded = AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing<T>.Checkpoint(
            regionB, encoderContext, segmentSize: regionB.Length);

        // Region C: layers after the last decoder (checkpointed normally).
        if (lastDecoderIdx + 1 >= Layers.Count)
            return decoded;
        return AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing<T>.Checkpoint(
            BuildFuncs(lastDecoderIdx + 1, Layers.Count), decoded, segmentSize);
    }

    /// <summary>
    /// Sets the attention mask for the Transformer.
    /// </summary>
    /// <param name="mask">The attention mask to be used in self-attention layers.</param>
    /// <remarks>
    /// Call this method before training or prediction to set a mask for controlling attention.
    /// </remarks>
    public void SetAttentionMask(Tensor<T> mask)
    {
        AttentionMask = mask;
    }

    /// <summary>
    /// Retrieves metadata about the Transformer model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the Transformer.</returns>
    /// <remarks>
    /// <para>
    /// This method collects and returns various pieces of information about the Transformer,
    /// including its type, architecture details, and current state.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a summary of the Transformer's current state and structure.
    /// 
    /// It's like creating a report card for the Transformer, including:
    /// - What type of model it is (Transformer)
    /// - How it's structured (number of layers, size of each layer, etc.)
    /// - Its current training progress
    /// - Other important details about its configuration
    /// 
    /// This information is useful for keeping track of different models, especially when you're
    /// experimenting with multiple configurations.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumHeads", _transformerArchitecture.NumHeads },
                { "NumEncoderLayers", _transformerArchitecture.NumEncoderLayers },
                { "NumDecoderLayers", _transformerArchitecture.NumDecoderLayers },
                { "MaxSequenceLength", _transformerArchitecture.MaxSequenceLength },
                { "VocabularySize", _transformerArchitecture.VocabularySize },
                { "DropoutRate", _transformerArchitecture.DropoutRate },
                { "LayerCount", Layers.Count },
                { "ParameterCount", GetParameterCount() },
                { "LossFunction", LossFunction.GetType().Name },
                { "Optimizer", _optimizer.GetType().Name }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Serializes Transformer-specific data to a binary stream.
    /// </summary>
    /// <param name="writer">The BinaryWriter to write the data to.</param>
    /// <remarks>
    /// <para>
    /// This method writes Transformer-specific configuration and state data to a binary stream.
    /// It allows the Transformer's current state to be saved and later reconstructed.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves all the important details about the Transformer to a file.
    /// 
    /// It's like taking a snapshot of the Transformer's current state, including:
    /// - Its configuration (how it's set up)
    /// - Its current parameter values (what it has learned so far)
    /// 
    /// This allows you to save your trained Transformer and use it again later without having to retrain it.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes Transformer-specific data from a binary stream.
    /// </summary>
    /// <param name="reader">The BinaryReader to read the data from.</param>
    /// <remarks>
    /// <para>
    /// This method reads Transformer-specific configuration and state data from a binary stream.
    /// It reconstructs the Transformer's state from previously serialized data.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads all the important details about a Transformer from a file.
    /// 
    /// It's like reconstructing the Transformer from a saved snapshot, including:
    /// - Rebuilding its configuration (how it was set up)
    /// - Restoring its parameter values (what it had learned)
    /// 
    /// This allows you to load a previously trained Transformer and use it immediately without having to retrain it.
    /// </para>
    /// </remarks>

}
