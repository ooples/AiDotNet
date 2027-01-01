using System;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA.Adapters;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.LoRA;

/// <summary>
/// Default LoRA configuration that applies LoRA to all layers with trainable weight matrices.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// This configuration implements an intelligent strategy: wrap all layers that have trainable
/// weight matrices with StandardLoRAAdapter, and leave utility layers (activation, pooling, etc.)
/// unchanged. This maximizes the benefits of LoRA across all applicable layer types.
/// </para>
/// <para>
/// <b>Supported Layer Types (30+ layer types):</b>
/// - Dense/Linear layers (Dense, FullyConnected, FeedForward)
/// - Convolutional layers (all Conv variants including depthwise, separable, dilated, etc.)
/// - Recurrent layers (LSTM, GRU, ConvLSTM, Bidirectional)
/// - Attention layers (Attention, MultiHeadAttention, SelfAttention)
/// - Transformer layers (Encoder, Decoder)
/// - Decoder blocks (PreLNTransformerBlock, GroupedQueryAttention): one adapter per projection, see <see cref="TargetModules"/>
/// - Patch embeddings. Token embeddings are never adapted: they look ids up rather than multiply by a matrix.
/// - Specialized layers (Highway, GatedLinearUnit, SqueezeAndExcitation, Capsule, CRF, etc.)
/// </para>
/// <para>
/// <b>Available LoRA Variants:</b> AiDotNet includes 32 cutting-edge LoRA variants for different use cases:
/// - StandardLoRAAdapter: Generic LoRA for all layer types
/// - QLoRAAdapter: 4-bit quantization for 75% memory reduction
/// - DoRAAdapter: Weight decomposition (+3.7% on LLaMA-7B)
/// - AdaLoRAAdapter: Adaptive rank allocation
/// - VeRAAdapter: Shared matrices (10x fewer parameters)
/// - LoRAPlusAdapter: Dual learning rates (2x faster convergence)
/// - LoHaAdapter: Hadamard products for CNNs
/// - LoKrAdapter: Kronecker products (57x compression)
/// - DyLoRAAdapter: Dynamic rank training
/// - RoSAAdapter: Robust to distribution shifts
/// - DVoRAAdapter: DoRA+VeRA hybrid
/// - LoRAFAAdapter: Frozen A matrix (50% reduction)
/// - DeltaLoRAAdapter: Delta-based updates with momentum
/// - LoRADropAdapter: Dropout regularization
/// - PiSSAAdapter: SVD initialization (NeurIPS 2024)
/// - GLoRAAdapter: Weight + activation adaptation
/// - LongLoRAAdapter: Context length extension
/// - MultiLoRAAdapter: Multi-task learning with routing
/// - XLoRAAdapter: Mixture of experts
/// - TiedLoRAAdapter: Weight tying (90% reduction)
/// - ReLoRAAdapter: Restart mechanism prevents forgetting
/// - LoftQAdapter: Alternating quantization+LoRA
/// - QALoRAAdapter: Quantization-aware training
/// - VBLoRAAdapter: Vector banks (2024)
/// - SLoRAAdapter: Scalable serving (1000+ adapters)
/// - MoRAAdapter: High-rank updates for knowledge tasks
/// - LoRAXSAdapter: Extreme efficiency (100x compression)
/// - FloraAdapter: Gradient compression view
/// - ChainLoRAAdapter: Sequential task chaining
/// - HRAAdapter: Hybrid low-rank + sparse
/// - LoRETTAAdapter: Tensor-train decomposition
/// - NOLAAdapter: Random basis (20x compression)
///
/// To use one of the common variants, set <see cref="AdapterKind"/>.
/// Example: new DefaultLoRAConfiguration&lt;double&gt;(rank: 8) { AdapterKind = LoRAAdapterKind.QLoRA }
/// For any other, pass an adapter of that type to the constructor; each target layer gets a new one like it.
/// </para>
/// <para><b>For Beginners:</b> This is a ready-to-use LoRA configuration for most common scenarios.
///
/// When you apply this configuration to a model:
/// - All Dense layers get wrapped with LoRA adapters
/// - All FullyConnected layers get wrapped with LoRA adapters
/// - All other layers (convolutional, pooling, etc.) pass through unchanged
///
/// This is perfect for:
/// - Fine-tuning pre-trained models on new tasks
/// - Adapting large language models with limited resources
/// - Training multiple task-specific adapters for the same base model
///
/// Example usage:
/// ```csharp
/// // Create a configuration with rank=8, alpha=8, and frozen base layers
/// var loraConfig = new DefaultLoRAConfiguration&lt;double&gt;(rank: 8, alpha: 8, freezeBaseLayer: true);
///
/// // Apply to all layers in your model
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 1);
/// var model = new NeuralNetwork&lt;double&gt;(architecture);
/// var adaptedLayers = model.Layers.Select(layer => loraConfig.ApplyLoRA(layer)).ToList();
/// ```
///
/// The configuration respects these parameters:
/// - Rank: Controls compression (fewer parameters = lower rank)
/// - Alpha: Controls adaptation strength (typically same as rank)
/// - FreezeBaseLayer: Whether to freeze original weights (true for efficiency)
/// </para>
/// </remarks>
public class DefaultLoRAConfiguration<T> : ILoRAConfiguration<T>
{
    private readonly Type _adapterType;
    private readonly ILoRAAdapter<T>? _template;
    private string[]? _targetModules;
    private double _learningRateRatio = 16.0;
    private double _dropout;

    /// <summary>
    /// Which projections of a decoder block get an adapter, by their PEFT names: <c>q_proj</c>, <c>k_proj</c>,
    /// <c>v_proj</c>, <c>o_proj</c>, <c>gate_proj</c>, <c>up_proj</c>, <c>down_proj</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Null (the default) adapts all of them, along with every other layer type this configuration supports. When set,
    /// only the named projections are adapted, and with <see cref="FreezeBaseLayer"/> every other layer is frozen, as
    /// PEFT's <c>target_modules</c> does.
    /// </para>
    /// <para><b>For Beginners:</b> adapting fewer parts trains faster and makes a smaller add-on.
    /// <c>q_proj</c> and <c>v_proj</c> are a common starting point for language models.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The list is empty or names an unknown projection.</exception>
    public IReadOnlyList<string>? TargetModules
    {
        get => _targetModules;
        set
        {
            if (value is null)
            {
                _targetModules = null;
                return;
            }

            if (value.Count == 0)
                throw new ArgumentException("Name at least one projection, or set null to adapt all of them.", nameof(value));
            foreach (string module in value)
            {
                if (!LoRAAdapterSlots.AttentionModules.Contains(module) && !LoRAAdapterSlots.FeedForwardModules.Contains(module))
                    throw new ArgumentException(
                        $"Unknown target module '{module}'. Use {string.Join(", ", LoRAAdapterSlots.AttentionModules.Concat(LoRAAdapterSlots.FeedForwardModules))}.",
                        nameof(value));
            }

            _targetModules = value.Distinct().ToArray();
        }
    }

    /// <summary>
    /// The kind of adapter to create, with that kind's default settings. Null (the default) creates the type of the adapter
    /// passed to the constructor, or standard LoRA.
    /// </summary>
    public LoRAAdapterKind? AdapterKind { get; set; }

    /// <summary>
    /// The share of every adapter's input values that training sets to zero at random (PEFT's <c>lora_dropout</c>), which
    /// helps against learning a small dataset by heart. 0 (the default) means none; predictions never use it.
    /// </summary>
    /// <remarks>
    /// It works for every <see cref="LoRAAdapterKind"/>. Adapting a layer with another adapter type then throws a
    /// <see cref="NotSupportedException"/>.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is below 0, or 1 or more.</exception>
    public double Dropout
    {
        get => _dropout;
        set
        {
            if (!(value >= 0.0 && value < 1.0))
                throw new ArgumentOutOfRangeException(nameof(value), value, "Dropout must be at least 0 and below 1.");
            _dropout = value;
        }
    }

    /// <summary>
    /// How many times faster LoRA+ trains its B factor than its A factor (the paper's and PEFT's default is 16). Other
    /// kinds ignore it.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is below 1 or not finite.</exception>
    public double LearningRateRatio
    {
        get => _learningRateRatio;
        set
        {
            if (!(value >= 1.0) || double.IsInfinity(value))
                throw new ArgumentOutOfRangeException(nameof(value), value, "The ratio must be a finite value of at least 1.");
            _learningRateRatio = value;
        }
    }

    /// <summary>
    /// Gets the rank of the low-rank decomposition to use for adapted layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The rank determines the number of parameters in the LoRA adaptation.
    /// Lower rank = fewer parameters = more efficient but less flexible.
    /// </para>
    /// <para>
    /// Common values:
    /// - 1-4: Minimal parameters, very efficient
    /// - 8: Good default balance
    /// - 16-32: More flexibility
    /// - 64+: Approaching full fine-tuning
    /// </para>
    /// </remarks>
    public int Rank { get; }

    /// <summary>
    /// Gets the scaling factor (alpha) for LoRA adaptations.
    /// </summary>
    /// <remarks>
    /// Alpha controls how strongly LoRA adaptations affect outputs.
    /// Common practice: alpha = rank (for scaling factor of 1.0)
    /// Set to -1 to use rank as alpha (automatic scaling).
    /// </remarks>
    public double Alpha { get; }

    /// <summary>
    /// Gets whether base layers should be frozen during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When true (typical), only LoRA parameters are trained while base layer
    /// weights remain frozen. This dramatically reduces memory and compute requirements.
    /// </para>
    /// <para>
    /// When false, both base layer and LoRA parameters are trained. This uses more
    /// resources but may achieve better results in some scenarios.
    /// </para>
    /// </remarks>
    public bool FreezeBaseLayer { get; }

    /// <summary>
    /// Initializes a new DefaultLoRAConfiguration with the specified parameters.
    /// </summary>
    /// <param name="rank">The rank of the low-rank decomposition (must be positive).</param>
    /// <param name="alpha">The scaling factor for LoRA contributions (defaults to rank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze base layers during training (default: true).</param>
    /// <param name="loraAdapter">Optional LoRA adapter to use. Defaults to StandardLoRAAdapter if null.</param>
    /// <exception cref="ArgumentException">Thrown when rank is not positive.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a configuration that will be applied to your model's layers.
    ///
    /// Parameters explained:
    /// - rank: How many "compression channels" to use (8 is a good starting point)
    /// - alpha: How strong the LoRA effect is (use -1 to auto-set to rank value)
    /// - freezeBaseLayer: Whether to lock original weights (true = more efficient, recommended)
    ///
    /// Example configurations:
    /// ```csharp
    /// // Standard LoRA (default)
    /// var standard = new DefaultLoRAConfiguration&lt;double&gt;(rank: 8, alpha: 8);
    ///
    /// // QLoRA for 4-bit quantization (75% memory reduction)
    /// var qlora = new DefaultLoRAConfiguration&lt;double&gt;(rank: 8, alpha: 8) { AdapterKind = LoRAAdapterKind.QLoRA };
    ///
    /// // LoRA on two projections of each block of a language model
    /// var decoder = new DefaultLoRAConfiguration&lt;float&gt;(rank: 8) { TargetModules = new[] { "q_proj", "v_proj" } };
    /// ```
    /// </para>
    /// </remarks>
    public DefaultLoRAConfiguration(
        int rank,
        double alpha = -1,
        bool freezeBaseLayer = true,
        ILoRAAdapter<T>? loraAdapter = null)
    {
        if (rank <= 0)
        {
            throw new ArgumentException("Rank must be positive", nameof(rank));
        }

        Rank = rank;
        Alpha = alpha;
        FreezeBaseLayer = freezeBaseLayer;
        _adapterType = loraAdapter?.GetType() ?? typeof(StandardLoRAAdapter<T>);
        _template = loraAdapter;
        if (loraAdapter is LoRAPlusAdapter<T> plus) _learningRateRatio = plus.LearningRateRatio;
    }

    /// <summary>
    /// Applies LoRA adaptation to layers with trainable weight matrices.
    /// </summary>
    /// <param name="layer">The layer to potentially adapt with LoRA.</param>
    /// <returns>
    /// A StandardLoRAAdapter wrapping the layer if it has trainable weights,
    /// otherwise returns the original layer unchanged.
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method examines the layer type and wraps it with StandardLoRAAdapter if it's
    /// a layer type that benefits from LoRA adaptation (has trainable weight matrices).
    /// </para>
    /// <para><b>Supported Layer Types:</b>
    /// - <b>Dense/Linear:</b> DenseLayer, FullyConnectedLayer, FeedForwardLayer
    /// - <b>Convolutional:</b> ConvolutionalLayer, DeconvolutionalLayer, DepthwiseSeparableConvolutionalLayer,
    ///   DilatedConvolutionalLayer, SeparableConvolutionalLayer, SubpixelConvolutionalLayer
    /// - <b>Recurrent:</b> LSTMLayer, GRULayer, RecurrentLayer, ConvLSTMLayer, BidirectionalLayer
    /// - <b>Attention:</b> AttentionLayer, MultiHeadAttentionLayer, SelfAttentionLayer
    /// - <b>Transformer:</b> TransformerEncoderLayer, TransformerDecoderLayer
    /// - <b>Decoder blocks:</b> PreLNTransformerBlock, GroupedQueryAttentionLayer (each projection)
    /// - <b>Embedding:</b> PatchEmbeddingLayer
    /// - <b>Specialized:</b> LocallyConnectedLayer, HighwayLayer, GatedLinearUnitLayer, SqueezeAndExcitationLayer
    /// - <b>Advanced:</b> CapsuleLayer, PrimaryCapsuleLayer, DigitCapsuleLayer, ConditionalRandomFieldLayer
    ///
    /// <b>Excluded Layer Types:</b>
    /// - EmbeddingLayer (looks ids up instead of multiplying by a matrix; frozen with <see cref="FreezeBaseLayer"/>)
    /// - Activation, Pooling, Dropout, Flatten, Reshape, Normalization (no trainable weights)
    /// - GraphConvolutionalLayer (requires specialized adapter that implements IGraphConvolutionLayer)
    /// </para>
    /// <para><b>For Beginners:</b> This method decides whether to add LoRA to each layer.
    ///
    /// Decision logic:
    /// - If the layer has trainable weight matrices → Wrap it with StandardLoRAAdapter
    /// - If the layer is just doing math operations (activation, pooling, etc.) → Return unchanged
    ///
    /// This intelligent approach means:
    /// - LoRA is applied to all layers that can benefit from it
    /// - Works with Dense, Convolutional, Recurrent, Attention, and Transformer layers
    /// - Utility layers (pooling, dropout, etc.) pass through unchanged
    ///
    /// Example:
    /// ```csharp
    /// var config = new DefaultLoRAConfiguration&lt;double&gt;(rank: 8);
    ///
    /// // Dense layer gets adapted
    /// var denseLayer = new DenseLayer&lt;double&gt;(100, 50);
    /// var adapted1 = config.ApplyLoRA(denseLayer); // Returns StandardLoRAAdapter
    ///
    /// // Convolutional layer gets adapted
    /// var convLayer = new ConvolutionalLayer&lt;double&gt;(...);
    /// var adapted2 = config.ApplyLoRA(convLayer); // Returns StandardLoRAAdapter
    ///
    /// // Attention layer gets adapted
    /// var attnLayer = new MultiHeadAttentionLayer&lt;double&gt;(...);
    /// var adapted3 = config.ApplyLoRA(attnLayer); // Returns StandardLoRAAdapter
    ///
    /// // Pooling layer passes through (no weights to adapt)
    /// var poolLayer = new MaxPoolingLayer&lt;double&gt;(...);
    /// var unchanged = config.ApplyLoRA(poolLayer); // Returns original poolLayer
    /// ```
    /// </para>
    /// </remarks>
    public ILayer<T> ApplyLoRA(ILayer<T> layer)
    {
        if (layer == null)
        {
            throw new ArgumentNullException(nameof(layer));
        }

        if (layer is PreLNTransformerBlock<T> or GroupedQueryAttentionLayer<T>)
        {
            AdaptProjections((LayerBase<T>)layer);
            return layer;
        }

        if (_targetModules is not null)
        {
            if (FreezeBaseLayer && layer is LayerBase<T> untargeted) LoRAAdapterSlots.FreezeAllButAdapters(untargeted);
            return layer;
        }

        // A token embedding looks rows up by id; an adapter would multiply the ids themselves by its A factor.
        if (layer is EmbeddingLayer<T> embedding)
        {
            if (FreezeBaseLayer) embedding.SetAllParametersFrozen(true);
            return layer;
        }

        // Composite transformer blocks (the default encoder/decoder layout since
        // LayerHelper emits TransformerEncoderBlock / TransformerDecoderBlock,
        // AiDotNet#1487): the block hosts its attention and FFN sublayers behind
        // private fields, so the per-layer ApplyLoRA loop in AiModelBuilder never
        // sees them — without this recursion a default transformer gets ZERO LoRA
        // adapters. Recurse into each adaptable sublayer and install the adapter
        // via the block's replace hook (which re-registers the sublayer so tape
        // parameter discovery and the cached parameter count stay consistent),
        // then return the block itself (it was adapted in place). This case runs
        // BEFORE the IsShapeResolved guard below: the block's own input shape may
        // still carry a lazy seq-length placeholder while its sublayers were
        // constructed with ctor-known dims — each recursive call re-applies the
        // guard per-sublayer, which is the granularity that actually matters.
        if (layer is TransformerEncoderBlock<T> encoderBlock)
        {
            AdaptBlockSublayer(encoderBlock.AttentionLayer, encoderBlock.ReplaceAttention);
            AdaptBlockSublayer(encoderBlock.FfnUpLayer, encoderBlock.ReplaceFfnUp);
            AdaptBlockSublayer(encoderBlock.FfnDownLayer, encoderBlock.ReplaceFfnDown);
            return encoderBlock;
        }

        if (layer is TransformerDecoderBlock<T> decoderBlock)
        {
            AdaptBlockSublayer(decoderBlock.SelfAttentionLayer, decoderBlock.ReplaceSelfAttention);
            // Cross-attention is intentionally NOT adapted: its two-input
            // (decoder stream, encoder output) forward contract is satisfied only
            // by MultiHeadAttentionLayer's params-Forward dispatch; LoRA adapters
            // are single-input wrappers and would silently degrade true
            // cross-attention to self-attention. The block keeps that slot
            // concretely typed (no replace hook) for the same reason.
            AdaptBlockSublayer(decoderBlock.FfnUpLayer, decoderBlock.ReplaceFfnUp);
            AdaptBlockSublayer(decoderBlock.FfnDownLayer, decoderBlock.ReplaceFfnDown);
            return decoderBlock;
        }

        // Skip lazy-init layers whose shape hasn't been resolved yet —
        // LoRAAdapterBase.CreateLoRALayer needs the layer's input/output
        // dimensions at adapter-construction time, and layers like
        // LayerNormalization (lazy gamma/beta) or PyTorch-style
        // LazyConv2d / LazyLinear analogs report (0, …) until first
        // Forward materialises the shape. Wrapping them at zero-shape
        // produces ArgumentOutOfRangeException("Output size must be
        // positive") inside LoRALayer's ctor. Callers (typically
        // AiModelBuilder) should run a warmup Predict BEFORE invoking
        // ApplyLoRA, so this guard only catches the unresolvable-
        // without-input edge case; here we return the layer unchanged so
        // the rest of the LoRA application loop succeeds on layers whose
        // shape is known. Discovered by AiDotNet#1345 Bucket10
        // ConfigureLoRA test.
        //
        // Gate on the TryDeclareShape() shape oracle, NOT IsShapeResolved
        // (AiDotNet#1370): layers like MultiHeadAttentionLayer keep a -1
        // sequence placeholder in InputShape FOREVER (only the seq dim is
        // genuinely dynamic), so IsShapeResolved never flips true for them
        // — but their weight matrices are fully determined from ctor args,
        // which is all LoRAAdapterBase needs (it sizes the adapter from
        // the weight-matrix probe first). TryDeclareShape defaults to
        // IsShapeResolved for ordinary layers, so this is a strict
        // widening: it only additionally admits layers that explicitly
        // declare "my parameters are materialised".
        if (layer is LayerBase<T> shapeAwareLayer && !TryDeclareShapeSafely(shapeAwareLayer))
        {
            return layer;
        }

        // Graph convolutional layers - use specialized GraphConvolutionalLoRAAdapter
        // which implements IGraphConvolutionLayer<T> and properly delegates graph methods.
        // Kept separate from the IsLoRATargetType type-whitelist (which uses
        // CreateAdapter for everything else) because the GraphConvolutionalLoRAAdapter
        // ctor takes (layer, Rank, Alpha, FreezeBaseLayer) directly rather than going
        // through the standard CreateAdapter dispatch.
        if (layer is IGraphConvolutionLayer<T>)
        {
            var graphAdapter = new GraphConvolutionalLoRAAdapter<T>(layer, Rank, Alpha, FreezeBaseLayer);
            return _dropout > 0 ? throw NoDropout(graphAdapter) : graphAdapter;
        }

        if (IsLoRATargetType(layer))
        {
            return CreateAdapter(layer);
        }

        // Return layers without trainable weights unchanged
        // (Activation, Pooling, Dropout, Flatten, Reshape, Normalization, etc.)
        return layer;
    }

    /// <summary>
    /// Refuses <paramref name="layer"/> when a projection this configuration adapts already has an adapter with another
    /// <see cref="Dropout"/>, or one whose rate cannot be read: that adapter stays, so it would train with a rate nobody
    /// asked for.
    /// </summary>
    internal void RequireSameDropout(ILayer<T> layer)
    {
        foreach (var slot in LoRAAdapterSlots.In(layer))
        {
            if (_targetModules is not null && !_targetModules.Contains(slot.Module)) continue;
            var projection = slot.Get();
            if (projection is LoRAAdapterBase<T> existing)
            {
                if (existing.Dropout != _dropout)
                    throw new InvalidOperationException(FormattableString.Invariant(
                        $"'{slot.Module}' already has an adapter with dropout {existing.Dropout}, and this configuration asks for {_dropout}. Merge it first or use the same rate."));
            }
            else if (projection is ILoRAAdapter<T>)
            {
                throw new NotSupportedException(
                    $"'{slot.Module}' already has an adapter of type {projection.GetType().Name}, whose dropout cannot be checked. Merge it first.");
            }
        }
    }

    /// <summary>
    /// Puts an adapter on each targeted projection of a decoder block or a grouped-query attention, and freezes the rest
    /// of it. A projection that already has an adapter keeps it. Attention of another kind inside a block has no such
    /// projections and gets no adapter. A failure leaves the layer as it was.
    /// </summary>
    private void AdaptProjections(LayerBase<T> layer)
    {
        RequireSameDropout(layer);

        // Every adapter is built before the layer changes, so a projection no adapter fits leaves the layer as it was.
        var adapters = new List<KeyValuePair<LoRAAdapterSlots.Slot<T>, LayerBase<T>>>();
        foreach (var slot in LoRAAdapterSlots.In(layer))
        {
            if (_targetModules is not null && !_targetModules.Contains(slot.Module)) continue;
            var projection = slot.Get();
            if (projection is not ILoRAAdapter<T>)
                adapters.Add(new KeyValuePair<LoRAAdapterSlots.Slot<T>, LayerBase<T>>(slot, (LayerBase<T>)CreateAdapter(projection)));
        }

        var before = new LoRAAdapterSlots.Snapshot<T>(new ILayer<T>[] { layer });
        try
        {
            if (FreezeBaseLayer) LoRAAdapterSlots.FreezeAllButAdapters(layer);
            foreach (var adapter in adapters) adapter.Key.Replace(adapter.Value);
        }
        catch
        {
            before.Restore();
            throw;
        }
    }

    /// <summary>
    /// Exception-safe wrapper over the <see cref="LayerBase{T}.TryDeclareShape"/> shape
    /// oracle (same policy as AiModelBuilder's pre-scan): a throwing oracle means
    /// "needs warmup" — treat the layer as not wrappable rather than failing the
    /// whole LoRA pass. Critical exceptions (cancellation, OOM) still propagate.
    /// </summary>
    private static bool TryDeclareShapeSafely(LayerBase<T> layer)
    {
        try
        {
            return layer.TryDeclareShape();
        }
        catch (Exception ex) when (
            ex is not OperationCanceledException
            && ex is not OutOfMemoryException
            && ex is not StackOverflowException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"TryDeclareShape failed for {layer.GetType().FullName} — " +
                $"skipping LoRA wrap for this layer: {ex}");
            return false;
        }
    }

    /// <summary>
    /// Recursively applies LoRA to one sublayer hosted inside a composite
    /// transformer block and, when the sublayer was actually wrapped, installs
    /// the adapter through the block's replace hook so the block's sublayer
    /// registration (tape parameter discovery, cached parameter count) stays
    /// consistent with the swap.
    /// </summary>
    private void AdaptBlockSublayer(LayerBase<T> sublayer, Action<LayerBase<T>> replace)
    {
        var adapted = ApplyLoRA(sublayer);
        if (!ReferenceEquals(adapted, sublayer) && adapted is LayerBase<T> typedAdapted)
        {
            replace(typedAdapted);
        }
    }

    /// <summary>
    /// Non-mutating predicate: returns <c>true</c> when this configuration would
    /// wrap <paramref name="layer"/> with a LoRA adapter (modulo the
    /// shape-resolved guard, which is independent of the layer type).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Shares the same layer-type whitelist as <see cref="ApplyLoRA"/> so a
    /// caller (typically <see cref="AiModelBuilder{T,TInput,TOutput}"/>'s
    /// pre-wrap warmup-skip decision) can probe which layers will actually
    /// participate in the LoRA pass without paying for adapter construction.
    /// Returns <c>true</c> for graph-convolutional layers too — they route
    /// through <see cref="GraphConvolutionalLoRAAdapter{T}"/> in
    /// <see cref="ApplyLoRA"/>, but the warmup-skip pre-scan only needs to
    /// know "would I wrap this", not which adapter type.
    /// </para>
    /// <para>
    /// AiDotNet#1370 PR #1388 review C7iL5 — the pre-scan that decides
    /// <c>skipWarmup</c> was treating every <see cref="LayerBase{T}"/> as a
    /// LoRA candidate, which forced the warmup forward whenever ANY lazy
    /// layer (even a non-target like a lazy Activation) hadn't declared.
    /// This predicate lets the pre-scan restrict its count to actual LoRA
    /// targets so non-target lazy layers don't block the zero-warmup path.
    /// </para>
    /// </remarks>
    public bool IsLoRATarget(ILayer<T> layer)
    {
        if (layer is null) return false;
        if (layer is PreLNTransformerBlock<T> or GroupedQueryAttentionLayer<T>) return true;
        if (_targetModules is not null) return false;
        // Composite transformer blocks count as targets: ApplyLoRA recurses into
        // their attention/FFN sublayers, so the warmup-skip pre-scan must treat
        // the block as "participates in the LoRA pass" — otherwise a lazy block
        // would never gate the warmup forward and its sublayers would silently
        // miss adaptation via the per-sublayer IsShapeResolved guard.
        if (layer is TransformerEncoderBlock<T> || layer is TransformerDecoderBlock<T>)
            return true;
        return layer is IGraphConvolutionLayer<T> || IsLoRATargetType(layer);
    }

    /// <summary>
    /// Whitelist of concrete layer types that <see cref="ApplyLoRA"/> wraps via
    /// <see cref="CreateAdapter"/>. Kept as a single private method so the
    /// public <see cref="IsLoRATarget"/> probe and <see cref="ApplyLoRA"/>'s
    /// dispatch can't drift.
    /// </summary>
    private static bool IsLoRATargetType(ILayer<T> layer)
    {
        // Dense/Linear layers
        if (layer is DenseLayer<T> || layer is FullyConnectedLayer<T> || layer is FeedForwardLayer<T>)
            return true;

        // Convolutional layers
        if (layer is ConvolutionalLayer<T> || layer is DeconvolutionalLayer<T> ||
            layer is DepthwiseSeparableConvolutionalLayer<T> || layer is DilatedConvolutionalLayer<T> ||
            layer is SeparableConvolutionalLayer<T> || layer is SubpixelConvolutionalLayer<T>)
            return true;

        // Recurrent layers (LSTM, GRU, etc.)
        if (layer is LSTMLayer<T> || layer is GRULayer<T> || layer is RecurrentLayer<T> ||
            layer is ConvLSTMLayer<T> || layer is BidirectionalLayer<T>)
            return true;

        // Attention layers
        if (layer is AttentionLayer<T> || layer is MultiHeadAttentionLayer<T> || layer is SelfAttentionLayer<T>)
            return true;

        // Transformer layers
        if (layer is TransformerEncoderLayer<T> || layer is TransformerDecoderLayer<T>)
            return true;

        // Patch embeddings project patches with a matrix; token embeddings are lookups and take no adapter.
        if (layer is PatchEmbeddingLayer<T>)
            return true;

        // Specialized layers with trainable weights
        if (layer is LocallyConnectedLayer<T> || layer is HighwayLayer<T> ||
            layer is GatedLinearUnitLayer<T> || layer is SqueezeAndExcitationLayer<T>)
            return true;

        // Capsule layers
        if (layer is CapsuleLayer<T> || layer is PrimaryCapsuleLayer<T> || layer is DigitCapsuleLayer<T>)
            return true;

        // CRF and other advanced layers
        if (layer is ConditionalRandomFieldLayer<T>)
            return true;

        return false;
    }

    /// <summary>
    /// Determines whether a layer should have LoRA applied based on its <see cref="LayerCategory"/>.
    /// </summary>
    /// <remarks>
    /// <para>This method provides a category-based alternative to the type-checking approach in
    /// <see cref="ApplyLoRA"/>. It uses the <see cref="LayerCategory"/> enum from
    /// <see cref="ILayeredModel{T}"/> metadata to make decisions, enabling LoRA injection
    /// without knowing the concrete layer type.</para>
    ///
    /// <para><b>Categories that receive LoRA adapters:</b></para>
    /// <list type="bullet">
    /// <item><description><see cref="LayerCategory.Dense"/>: Dense/linear layers (most common target)</description></item>
    /// <item><description><see cref="LayerCategory.Convolution"/>: All convolutional variants</description></item>
    /// <item><description><see cref="LayerCategory.Attention"/>: Attention and transformer layers</description></item>
    /// <item><description><see cref="LayerCategory.Recurrent"/>: LSTM, GRU, and other RNN layers</description></item>
    /// <item><description><see cref="LayerCategory.Embedding"/>: Patch embedding layers (a token embedding in this category is returned without an adapter)</description></item>
    /// <item><description><see cref="LayerCategory.FeedForward"/>: MLP blocks and mixture-of-experts</description></item>
    /// <item><description><see cref="LayerCategory.Graph"/>: Graph neural network layers</description></item>
    /// <item><description><see cref="LayerCategory.Residual"/>: Residual blocks with trainable weights</description></item>
    /// </list>
    ///
    /// <para><b>Categories that do NOT receive LoRA adapters:</b></para>
    /// <list type="bullet">
    /// <item><description><see cref="LayerCategory.Activation"/>: No trainable parameters</description></item>
    /// <item><description><see cref="LayerCategory.Pooling"/>: No trainable parameters</description></item>
    /// <item><description><see cref="LayerCategory.Normalization"/>: Few parameters, sensitive to modification</description></item>
    /// <item><description><see cref="LayerCategory.Regularization"/>: Dropout/noise layers</description></item>
    /// <item><description><see cref="LayerCategory.Structural"/>: Reshape/flatten/concat layers</description></item>
    /// <item><description><see cref="LayerCategory.Input"/>: Input layers</description></item>
    /// </list>
    /// </remarks>
    /// <param name="category">The layer category to check.</param>
    /// <returns>True if layers of this category should receive LoRA adapters.</returns>
    public static bool ShouldApplyLoRA(LayerCategory category)
    {
        return category switch
        {
            LayerCategory.Dense => true,
            LayerCategory.Convolution => true,
            LayerCategory.Attention => true,
            LayerCategory.Recurrent => true,
            LayerCategory.Embedding => true,
            LayerCategory.FeedForward => true,
            LayerCategory.Graph => true,
            LayerCategory.Residual => true,
            _ => false
        };
    }

    /// <summary>
    /// Applies LoRA adapters to all eligible layers in a layered model, returning
    /// the list of adapted layers.
    /// </summary>
    /// <remarks>
    /// <para>This method iterates through all layers in the model using <see cref="ILayeredModel{T}"/>
    /// metadata and applies LoRA adapters based on <see cref="LayerCategory"/>. Layers that don't
    /// benefit from LoRA (activation, pooling, normalization, etc.) are returned unchanged.</para>
    ///
    /// <para><b>For Beginners:</b> This method automatically identifies which layers in your
    /// neural network should be adapted with LoRA and wraps them. You don't need to manually
    /// specify which layers to adapt - the method uses the layer category metadata to decide.</para>
    /// </remarks>
    /// <param name="layeredModel">The model with layer-level access.</param>
    /// <returns>A list of layers where eligible layers have been wrapped with LoRA adapters.</returns>
    public IReadOnlyList<ILayer<T>> ApplyLoRAToModel(ILayeredModel<T> layeredModel)
    {
        if (layeredModel is null)
        {
            throw new ArgumentNullException(nameof(layeredModel));
        }

        var allLayerInfo = layeredModel.GetAllLayerInfo();
        var adaptedLayers = new List<ILayer<T>>(allLayerInfo.Count);

        foreach (var info in allLayerInfo)
        {
            if (ShouldApplyLoRA(info.Category) && info.IsTrainable)
            {
                adaptedLayers.Add(ApplyLoRA(info.Layer));
            }
            else
            {
                adaptedLayers.Add(info.Layer);
            }
        }

        return adaptedLayers;
    }

    /// <summary>
    /// Creates an instance of the configured LoRA adapter for the given layer.
    /// </summary>
    /// <param name="layer">The layer to wrap with a LoRA adapter.</param>
    /// <returns>A new LoRA adapter wrapping the given layer.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no compatible constructor is found.</exception>
    /// <remarks>
    /// <para>
    /// LoRA+ and QLoRA take settings of their own, which come from <see cref="LearningRateRatio"/> and from the adapter
    /// passed to the constructor. Every other type is created through a constructor with the signature
    /// (ILayer&lt;T&gt;, int, double, bool) for (layer, rank, alpha, freezeBaseLayer).
    /// </para>
    /// </remarks>
    internal ILayer<T> CreateAdapter(ILayer<T> layer)
    {
        var adapter = CreateAdapterWithoutDropout(layer);
        if (_dropout > 0) (adapter as LoRAAdapterBase<T> ?? throw NoDropout(adapter)).UseDropout(_dropout);
        return adapter;
    }

    private static NotSupportedException NoDropout(ILayer<T> adapter) => new($"{adapter.GetType().Name} has no input dropout.");

    private ILayer<T> CreateAdapterWithoutDropout(ILayer<T> layer)
    {
        Type adapterType = AdapterKind switch
        {
            null => _adapterType,
            LoRAAdapterKind.LoRA => typeof(StandardLoRAAdapter<T>),
            LoRAAdapterKind.LoRAPlus => typeof(LoRAPlusAdapter<T>),
            LoRAAdapterKind.DoRA => typeof(DoRAAdapter<T>),
            LoRAAdapterKind.AdaLoRA => typeof(AdaLoRAAdapter<T>),
            LoRAAdapterKind.VeRA => typeof(VeRAAdapter<T>),
            LoRAAdapterKind.LoHa => typeof(LoHaAdapter<T>),
            LoRAAdapterKind.LoKr => typeof(LoKrAdapter<T>),
            LoRAAdapterKind.QLoRA => typeof(QLoRAAdapter<T>),
            _ => throw new InvalidOperationException($"Unknown adapter kind '{AdapterKind}'.")
        };

        if (adapterType == typeof(LoRAPlusAdapter<T>))
            return new LoRAPlusAdapter<T>(layer, Rank, Alpha, LearningRateRatio, FreezeBaseLayer);
        if (adapterType == typeof(QLoRAAdapter<T>))
        {
            return _template is QLoRAAdapter<T> quantized
                ? new QLoRAAdapter<T>(layer, Rank, Alpha, quantized.Quantization, quantized.UsesDoubleQuantization, quantized.BlockSize, FreezeBaseLayer)
                : new QLoRAAdapter<T>(layer, Rank, Alpha, freezeBaseLayer: FreezeBaseLayer);
        }

        // Try to find a constructor matching (ILayer<T>, int, double, bool)
        var constructors = adapterType.GetConstructors();

        foreach (var ctor in constructors)
        {
            var parameters = ctor.GetParameters();
            if (parameters.Length >= 4)
            {
                // Check first 4 parameters match expected types
                bool firstFourMatch =
                    typeof(ILayer<T>).IsAssignableFrom(parameters[0].ParameterType) &&
                    parameters[1].ParameterType == typeof(int) &&
                    parameters[2].ParameterType == typeof(double) &&
                    parameters[3].ParameterType == typeof(bool);

                if (firstFourMatch)
                {
                    // Check remaining parameters have defaults
                    bool allRemainingHaveDefaults = true;
                    for (int i = 4; i < parameters.Length; i++)
                    {
                        if (!parameters[i].HasDefaultValue)
                        {
                            allRemainingHaveDefaults = false;
                            break;
                        }
                    }

                    if (allRemainingHaveDefaults)
                    {
                        // Build parameter array with defaults for remaining parameters
                        object?[] args = new object?[parameters.Length];
                        args[0] = layer;
                        args[1] = Rank;
                        args[2] = Alpha;
                        args[3] = FreezeBaseLayer;

                        for (int i = 4; i < parameters.Length; i++)
                        {
                            args[i] = parameters[i].DefaultValue;
                        }

                        return (ILayer<T>)ctor.Invoke(args);
                    }
                }
            }
        }

        // If no compatible constructor found, provide helpful error message
        throw new InvalidOperationException(
            $"Adapter type '{adapterType.Name}' does not have a compatible constructor signature. " +
            $"Expected signature: (ILayer<T> layer, int rank, double alpha, bool freezeBaseLayer, ...) " +
            $"where the 4th parameter is bool (freezeBaseLayer). " +
            $"Use DefaultLoRAConfiguration with StandardLoRAAdapter (default) or pass a pre-created adapter instance.");
    }
}
