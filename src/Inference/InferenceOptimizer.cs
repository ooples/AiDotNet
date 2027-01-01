using System.Threading;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference.PagedAttention;
using AiDotNet.Inference.Quantization;
using AiDotNet.Inference.SpeculativeDecoding;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Inference;

/// <summary>
/// The model resolves its native branches in ResolveLazyLayerShapes. Its parameter order
/// is not a sequence of compatible input and output shapes.
/// </summary>
internal interface IResolvesInferenceBranches { }

/// <summary>
/// Applies inference optimizations to neural network models based on configuration.
/// </summary>
/// <remarks>
/// <para>
/// InferenceOptimizer bridges the InferenceOptimizationConfig with actual inference
/// components (KV Cache, Speculative Decoding, etc.). It automatically detects which
/// optimizations are applicable to a given model and applies them.
/// </para>
/// <para><b>For Beginners:</b> This class makes your model faster during prediction.
///
/// When you call OptimizeForInference(), it:
/// 1. Detects what kind of model you have (transformer, neural network, etc.)
/// 2. Applies appropriate optimizations based on your config
/// 3. Returns an optimized inference context you can use for fast predictions
///
/// Example:
/// <code>
/// var optimizer = new InferenceOptimizer&lt;double&gt;(config);
/// var context = optimizer.CreateInferenceContext(model);
/// var result = context.Predict(input);  // Faster prediction!
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for computations.</typeparam>
internal class InferenceOptimizer<T>
{
    private readonly InferenceOptimizationConfig _config;
    private KVCache<T>? _kvCache;
    private PagedKVCache<T>? _pagedKVCache;
    private PagedAttentionKernel<T>? _pagedKernel;
    private long? _pagedSequenceId;
    private List<PagedCachedMultiHeadAttention<T>>? _pagedAttentionLayers;
    private static long s_nextPagedSequenceId = DateTime.UtcNow.Ticks;
    private IDraftModel<T>? _draftModel;
    private SpeculativeDecoder<T>? _speculativeDecoder;
    private bool _isInitialized;
    private (int Layers, long QuantizedBytes, long OriginalBytes) _int8Storage;

    /// <summary>
    /// Gets the configuration being used.
    /// </summary>
    public InferenceOptimizationConfig Config => _config;

    /// <summary>
    /// Gets the contiguous KV cache if enabled and initialized (non-paged path).
    /// </summary>
    public KVCache<T>? KVCache => _kvCache;

    /// <summary>
    /// Gets the paged KV cache if enabled and initialized (the default <see cref="InferenceOptimizationConfig.EnablePagedKVCache"/> path).
    /// </summary>
    public PagedKVCache<T>? PagedKVCache => _pagedKVCache;

    /// <summary>
    /// Gets whether the optimizer has been initialized with a model.
    /// </summary>
    public bool IsInitialized => _isInitialized;

    /// <summary>
    /// Creates a new InferenceOptimizer with the specified configuration.
    /// </summary>
    /// <param name="config">The inference optimization configuration.</param>
    public InferenceOptimizer(InferenceOptimizationConfig config)
    {
        Guard.NotNull(config);
        _config = config;
    }

    /// <summary>
    /// Creates a new InferenceOptimizer with default configuration.
    /// </summary>
    public InferenceOptimizer()
        : this(InferenceOptimizationConfig.Default)
    {
    }

    /// <summary>
    /// Creates an inference-optimized model instance based on the current configuration.
    /// </summary>
    /// <param name="model">The neural network to optimize.</param>
    /// <param name="cloneModel">Whether to clone the model before applying layer-level rewrites.</param>
    /// <returns>The optimized model and whether any optimizations were applied.</returns>
    /// <remarks>
    /// This method can apply stateless layer rewrites (e.g., MultiHeadAttention -> FlashAttentionLayer)
    /// and then initialize stateful inference features (e.g., KV-cache) on the resulting model.
    /// </remarks>
    public (NeuralNetworkBase<T> OptimizedModel, bool AnyOptimizationsApplied) OptimizeForInference(
        NeuralNetworkBase<T> model,
        bool cloneModel = true)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        _config.Validate();

        // Cleared first: the clone below can fail and return early, and the statistics must not keep describing
        // the model a previous call optimized.
        _int8Storage = default;

        // Clone only when we might mutate layers; otherwise keep original reference.
        // Layer fusion (BatchNorm folding) rewrites conv weights in place and drops
        // the BN layer, so it also requires a clone to avoid mutating the user's model.
        bool mayRewriteAttention = _config.EnableFlashAttention || _config.EnableKVCache || _config.EnableWeightOnlyQuantization;
        bool mayFoldLayers = _config.EnableLayerFusion && HasFoldableBatchNorm(model);
        var workingModel = model;
        if (cloneModel && ((mayRewriteAttention && HasOptimizableAttentionLayers(model)) || mayFoldLayers))
        {
            try
            {
                // NeuralNetworkBase.Clone performs a deep copy via serialization.
                workingModel = (NeuralNetworkBase<T>)model.Clone();
            }
            catch (InvalidOperationException ex)
            {
                // Some layer types may not yet support serialization-based cloning.
                // Do not mutate the user's original model; just skip optimizations.
                System.Diagnostics.Trace.TraceWarning($"Warning: model cloning failed for inference optimizations: {ex}. Skipping inference optimizations for this model instance.");
                InferenceDiagnostics.RecordException(
                    area: "InferenceOptimizer",
                    feature: "CloneForRewrite",
                    ex: ex,
                    reason: "Clone failed; skipping all inference optimizations to avoid mutating user model.");
                return (model, false);
            }
        }

        ResolveLazyLayers(workingModel);

        bool anyApplied = ApplyLayerFusion(workingModel);
        anyApplied |= ApplyAttentionOptimizations(workingModel);
        InferenceDiagnostics.RecordDecision("InferenceOptimizer", "AttentionRewrites", enabled: anyApplied, reason: anyApplied ? "Applied" : "NoApplicableLayersOrDisabled");
        anyApplied |= ApplyWeightOnlyQuantization(workingModel);
        _int8Storage = MeasureInt8Storage(workingModel);
        anyApplied |= Initialize(workingModel);

        // A new layer starts in training mode, and predicting only switches the layers of a network that is itself in
        // training mode. A loaded network is not, so its new layers would keep predicting through their training path.
        if (anyApplied)
        {
            foreach (var layer in workingModel.Layers) layer.SetTrainingMode(workingModel.IsTrainingMode);
        }

        return (workingModel, anyApplied);
    }

    /// <summary>
    /// Freeze-time layer fusion: folds BatchNorm into a preceding identity-activation
    /// linear op (Conv→BN). Lossless at inference; eliminates the BN layer. Runs
    /// before attention rewrites / quantization so the folded weights flow into them.
    /// </summary>
    private bool ApplyLayerFusion(NeuralNetworkBase<T> model)
    {
        if (!_config.EnableLayerFusion)
        {
            InferenceDiagnostics.RecordDecision("InferenceOptimizer", "LayerFusion", enabled: false, reason: "DisabledByConfig");
            return false;
        }

        int folded = model.FoldBatchNormForInference();
        InferenceDiagnostics.RecordDecision("InferenceOptimizer", "LayerFusion",
            enabled: folded > 0, reason: folded > 0 ? $"FoldedBatchNorm({folded})" : "NoFoldableBatchNorm");
        return folded > 0;
    }

    /// <summary>True if the model has a BatchNorm layer directly after an
    /// identity-activation convolution — the pattern <see cref="ApplyLayerFusion"/>
    /// can fold. Used to decide whether a clone is needed before mutating.</summary>
    private static bool HasFoldableBatchNorm(NeuralNetworkBase<T> model)
    {
        var layers = model.Layers;
        for (int i = 1; i < layers.Count; i++)
        {
            if (layers[i] is BatchNormalizationLayer<T>
                && (layers[i - 1] is ConvolutionalLayer<T> || layers[i - 1] is DenseLayer<T>))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Initializes inference optimizations for a neural network model.
    /// </summary>
    /// <param name="model">The neural network to optimize.</param>
    /// <returns>True if any optimizations were applied.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Call this once before making predictions.
    ///
    /// This method:
    /// - Analyzes your model to find attention layers
    /// - Sets up KV cache if applicable and enabled
    /// - Prepares speculative decoding if enabled
    /// - Puts attention layers in inference mode
    /// </para>
    /// </remarks>
    public bool Initialize(NeuralNetworkBase<T> model)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        _config.Validate();

        bool anyOptimizationsApplied = false;

        // Find and configure attention layers for KV caching
        if (_config.EnableKVCache)
        {
            anyOptimizationsApplied |= _config.EnablePagedKVCache
                ? (InitializePagedKVCache(model) || InitializeKVCache(model))
                : InitializeKVCache(model);
        }
        else
        {
            InferenceDiagnostics.RecordDecision("InferenceOptimizer", "KVCache", enabled: false, reason: "DisabledByConfig");
        }

        // Initialize speculative decoding if enabled
        if (_config.SpeculativeDecoding.Enabled)
        {
            anyOptimizationsApplied |= InitializeSpeculativeDecoding(model);
        }
        else
        {
            InferenceDiagnostics.RecordDecision("InferenceOptimizer", "SpeculativeDecoding", enabled: false, reason: "DisabledByConfig");
        }

        _isInitialized = true;
        return anyOptimizationsApplied;
    }

    /// <summary>
    /// Sets up KV caching for transformer attention layers.
    /// </summary>
    private bool InitializeKVCache(NeuralNetworkBase<T> model)
    {
        // Find all cached attention layers or layers that support caching
        var attentionLayers = new List<CachedMultiHeadAttention<T>>();
        var gqaLayers = new List<CachedGroupedQueryAttention<T>>();
        int layerIndex = 0;

        // Block-aware: rewritten attention may live inside TransformerEncoderBlock.
        foreach (var layer in EnumerateAttentionHosts(model))
        {
            if (layer is CachedGroupedQueryAttention<T> cachedGqa)
            {
                cachedGqa.LayerIndex = layerIndex;
                gqaLayers.Add(cachedGqa);
                layerIndex++;
            }
            else if (layer is CachedMultiHeadAttention<T> cachedAttention)
            {
                cachedAttention.LayerIndex = layerIndex;
                attentionLayers.Add(cachedAttention);
                layerIndex++;
            }
        }

        if (attentionLayers.Count == 0 && gqaLayers.Count == 0)
        {
            // No attention layers found - KV cache not applicable
            return false;
        }

        bool anyInitialized = false;

        // Handle GQA layers
        if (gqaLayers.Count > 0)
        {
            anyInitialized = InitializeGQAKVCache(gqaLayers);
        }

        // Handle MHA layers (even if GQA layers also exist)
        if (attentionLayers.Count > 0 && _kvCache != null)
        {
            // Cache already created by GQA init; attach to MHA layers
            foreach (var layer in attentionLayers)
            {
                layer.Cache = _kvCache;
                layer.InferenceMode = true;
            }

            return true;
        }

        if (attentionLayers.Count == 0)
        {
            return anyInitialized;
        }

        // Determine cache parameters from the first attention layer
        var firstLayer = attentionLayers[0];
        int numHeads = firstLayer.HeadCount;
        int headDim = firstLayer.HeadDimension;
        int numLayers = attentionLayers.Count;
        int maxSeqLen = EstimateMaxSequenceLength(numLayers, numHeads, headDim);

        // Create KV cache configuration
        var cacheConfig = new KVCacheConfig
        {
            NumLayers = attentionLayers.Count,
            NumHeads = numHeads,
            HeadDimension = headDim,
            MaxSequenceLength = maxSeqLen,
            MaxBatchSize = _config.MaxBatchSize,
            PreAllocate = true,
            UseSlidingWindow = _config.UseSlidingWindowKVCache,
            WindowSize = _config.UseSlidingWindowKVCache
                ? Math.Min(_config.KVCacheWindowSize, maxSeqLen)
                : 1024,
            DataType = ResolveKVCacheDataType()
        };

        // Create and attach KV cache
        _kvCache = new KVCache<T>(cacheConfig);

        // Attach cache to all attention layers and enable inference mode
        foreach (var layer in attentionLayers)
        {
            layer.Cache = _kvCache;
            layer.InferenceMode = true;
        }

        return true;
    }

    /// <summary>
    /// Initializes KV cache for GQA layers using numKVHeads instead of numHeads.
    /// </summary>
    private bool InitializeGQAKVCache(List<CachedGroupedQueryAttention<T>> gqaLayers)
    {
        var firstLayer = gqaLayers[0];
        // Use KV head count for cache (the key memory saving of GQA)
        int numKVHeads = firstLayer.KVHeadCount;
        int headDim = firstLayer.HeadDimension;
        int numLayers = gqaLayers.Count;
        int maxSeqLen = EstimateMaxSequenceLength(numLayers, numKVHeads, headDim);

        var cacheConfig = new KVCacheConfig
        {
            NumLayers = numLayers,
            NumHeads = numKVHeads, // Key: cache uses KV heads, not full heads
            HeadDimension = headDim,
            MaxSequenceLength = maxSeqLen,
            MaxBatchSize = _config.MaxBatchSize,
            PreAllocate = true,
            UseSlidingWindow = _config.UseSlidingWindowKVCache,
            WindowSize = _config.UseSlidingWindowKVCache
                ? Math.Min(_config.KVCacheWindowSize, maxSeqLen)
                : 1024,
            DataType = ResolveKVCacheDataType()
        };

        _kvCache = new KVCache<T>(cacheConfig);

        foreach (var layer in gqaLayers)
        {
            layer.Cache = _kvCache;
            layer.InferenceMode = true;
        }

        return true;
    }

    private CacheDataType ResolveKVCacheDataType()
    {
        bool fp16Capable = typeof(T) == typeof(float) || typeof(T) == typeof(double) || typeof(T) == typeof(Half);
        bool int8Capable = fp16Capable;

        CacheDataType resolved;
        if (_config.KVCacheQuantization == KVCacheQuantizationMode.Int8 && int8Capable)
        {
            resolved = CacheDataType.Int8;
        }
        else
        {
            resolved = _config.KVCachePrecision switch
            {
                KVCachePrecisionMode.Float32 => CacheDataType.Float32,
                KVCachePrecisionMode.Float16 => fp16Capable ? CacheDataType.Float16 : CacheDataType.Float32,
                _ => fp16Capable ? CacheDataType.Float16 : CacheDataType.Float32
            };
        }

        InferenceDiagnostics.RecordDecision(
            area: "InferenceOptimizer",
            feature: "KVCachePrecision",
            enabled: resolved == CacheDataType.Float16 || resolved == CacheDataType.Int8,
            reason: $"Precision={_config.KVCachePrecision};Quant={_config.KVCacheQuantization};Resolved={resolved};Type={typeof(T).Name}");

        return resolved;
    }

    private bool InitializePagedKVCache(NeuralNetworkBase<T> model)
    {
        var attentionLayers = new List<PagedCachedMultiHeadAttention<T>>();
        int layerIndex = 0;

        // Block-aware: rewritten attention may live inside TransformerEncoderBlock.
        foreach (var layer in EnumerateAttentionHosts(model))
        {
            if (layer is PagedCachedMultiHeadAttention<T> pagedAttention)
            {
                pagedAttention.LayerIndex = layerIndex;
                attentionLayers.Add(pagedAttention);
                layerIndex++;
            }
        }

        if (attentionLayers.Count == 0)
        {
            // No paged attention layers present; fall back to contiguous cache if applicable.
            return InitializeKVCache(model);
        }

        var firstLayer = attentionLayers[0];
        int numHeads = firstLayer.HeadCount;      // query heads
        int numKVHeads = firstLayer.KVHeadCount;  // KV heads the cache physically stores (== numHeads for MHA)
        int headDim = firstLayer.HeadDimension;
        int numLayers = attentionLayers.Count;

        long availableBytes = (long)_config.KVCacheMaxSizeMB * 1024 * 1024;
        int blockSize = _config.PagedKVCacheBlockSize;

        // The paged cache stores K/V, so it is sized by the KV head count. The kernel also needs the query-head
        // count (NumQueryHeads) so it repeats each KV head across its query-head group under grouped-query attention.
        _pagedKVCache = PagedKVCache<T>.FromMemorySize(availableBytes, numLayers, numKVHeads, headDim, blockSize);
        _pagedKernel = new PagedAttentionKernel<T>(_pagedKVCache, new PagedAttentionConfig
        {
            NumHeads = numKVHeads,
            NumQueryHeads = numHeads,
            HeadDimension = headDim,
            BlockSize = blockSize,
            MaxBatchSize = _config.MaxBatchSize,
            // Sliding-window attention (Mistral-style) on the paged path: each query attends only to the most
            // recent KVCacheWindowSize keys. This is now backed by real KV retention — the kernel evicts KV
            // blocks that fall entirely below the window (PagedKVCache.EvictBlocksBelow), so long sequences
            // keep a bounded KV footprint instead of leaving old blocks allocated. 0 (window disabled) keeps
            // full causal attention with no eviction.
            WindowSize = _config.UseSlidingWindowKVCache ? Math.Max(0, _config.KVCacheWindowSize) : 0
        });

        // Allocate a fresh sequence ID for this optimized model instance (one model == one sequence).
        if (!TryAllocatePagedSequenceId(_pagedKVCache, initialTokens: 0, out long sequenceId))
        {
            InferenceDiagnostics.RecordDecision(
                area: "InferenceOptimizer",
                feature: "PagedKVCache",
                enabled: false,
                reason: "AllocateSequenceFailed(OutOfMemoryOrExhausted)");
            _pagedKVCache = null;
            _pagedKernel = null;
            _pagedAttentionLayers = null;
            _pagedSequenceId = null;
            return false;
        }

        _pagedSequenceId = sequenceId;
        _pagedAttentionLayers = attentionLayers;

        foreach (var layer in attentionLayers)
        {
            layer.Kernel = _pagedKernel;
            layer.SequenceId = sequenceId;
            layer.InferenceMode = true;
        }

        // A model can mix paged and contiguous replacements (a GQA layer the paged layer cannot represent -- explicit
        // head_dim, Q/K/V bias, soft-cap -- falls back to CachedGroupedQueryAttention). Those need the contiguous cache
        // too, or they would run without a cache and attend to the new token alone. No-op when there are none.
        InitializeKVCache(model);

        return true;
    }

    private static bool TryAllocatePagedSequenceId(PagedKVCache<T> cache, int initialTokens, out long sequenceId)
    {
        const int maxAttempts = 1024;
        var spin = new SpinWait();

        for (int attempt = 0; attempt < maxAttempts; attempt++)
        {
            sequenceId = Interlocked.Increment(ref s_nextPagedSequenceId);
            if (cache.AllocateSequence(sequenceId, initialTokens))
            {
                return true;
            }

            spin.SpinOnce();
        }

        sequenceId = 0;
        return false;
    }

    private static bool TryAllocatePagedSequenceId(PagedKVCache<T> cache, long preferredId, int initialTokens, out long sequenceId)
    {
        if (cache.AllocateSequence(preferredId, initialTokens))
        {
            sequenceId = preferredId;
            return true;
        }

        return TryAllocatePagedSequenceId(cache, initialTokens, out sequenceId);
    }

    /// <summary>
    /// Walks layers in order and resolves <em>shapes only</em> for any lazy ones using
    /// the running output shape, so subsequent rewrites/quantization see concrete
    /// shapes on every layer. Uses <see cref="LayerBase{T}.ResolveShapesOnly"/>
    /// instead of <c>ResolveFromShape</c> so we do NOT eagerly allocate weights or
    /// consume RNG state — that would (a) materialize the entire model up-front
    /// (defeating streaming/offload for large lazy models) and (b) shift
    /// initialization RNG before any real forward pass, perturbing determinism.
    /// Targeted weight materialization happens later, only on layers actually
    /// rewritten/quantized.
    /// </summary>
    private static void ResolveLazyLayers(NeuralNetworkBase<T> model)
    {
        if (model is IResolvesInferenceBranches)
        {
            // A sequential walk can permanently bind a lazy kernel to the wrong channel
            // count before Predict or graph capture gets a chance to run the actual model.
            model.ResolveLazyLayerShapesFromOwnArchitecture();
            return;
        }

        int[]? running = null;
        var modelInput = model.Architecture?.GetInputShape();
        if (modelInput is { Length: > 0 } && modelInput.All(d => d > 0))
            running = modelInput;
        else
            System.Diagnostics.Debug.WriteLine(
                "InferenceOptimizer.ResolveLazyLayers: model.Architecture has no concrete input shape; lazy layers will only be resolved when an upstream layer's output shape becomes available.");

        for (int i = 0; i < model.Layers.Count; i++)
        {
            var layer = model.Layers[i];
            if (layer is LayerBase<T> lb && !lb.IsShapeResolved
                && running is { Length: > 0 } && running.All(d => d > 0))
            {
                try
                {
                    // Shape-only resolution: fills InputShape/OutputShape from the
                    // running shape but leaves weight allocation deferred. The
                    // downstream rewrite/quantize passes call ResolveFromShape on
                    // the specific layers they touch.
                    lb.ResolveShapesOnly(running);
                }
                catch (ArgumentException ex)
                {
                    // Shape mismatch between running shape and what this lazy layer expects:
                    // legitimate (e.g., 1-D running shape feeding a Conv2D). Leave unresolved
                    // and surface for diagnostics.
                    System.Diagnostics.Debug.WriteLine(
                        $"InferenceOptimizer.ResolveLazyLayers: layer index {i} ({layer.GetType().Name}) refused running shape [{string.Join(",", running)}]: {ex.Message}");
                }
            }

            var outShape = layer.GetOutputShape();
            if (outShape is { Length: > 0 } && outShape.All(d => d > 0))
                running = outShape;
        }
    }

    private bool HasOptimizableAttentionLayers(NeuralNetworkBase<T> model)
    {
        // Block-aware: the default encoder layout hosts its MHA inside TransformerEncoderBlock.
        foreach (var layer in EnumerateAttentionHosts(model))
        {
            if (layer is MultiHeadAttentionLayer<T> || layer is FlashAttentionLayer<T> ||
                layer is SelfAttentionLayer<T> || layer is GroupedQueryAttentionLayer<T>)
                return true;

            if (_config.EnableWeightOnlyQuantization &&
                typeof(T) == typeof(float) &&
                layer is DenseLayer<float>)
            {
                return true;
            }
        }

        return false;
    }

    private bool ApplyAttentionOptimizations(NeuralNetworkBase<T> model)
    {
        bool useCausalMask = ResolveCausalMask(model);
        InferenceDiagnostics.RecordDecision(
            area: "InferenceOptimizer",
            feature: "CausalMask",
            enabled: useCausalMask,
            reason: _config.AttentionMasking == AttentionMaskingMode.Auto ? "Auto" : _config.AttentionMasking.ToString());

        // KV-cache is only beneficial for incremental decoding patterns; default to enabling it only when causal masking applies.
        bool enableKVCache = _config.EnableKVCache && useCausalMask;
        // Decoding with a cache feeds one token at a time, so an attention without a cache would see only that token.
        if (enableKVCache && EnumerateAttentionHosts(model).FirstOrDefault(layer => !CanHaveCache(layer)) is { } uncached)
        {
            enableKVCache = false;
            InferenceDiagnostics.RecordDecision(area: "InferenceOptimizer", feature: "KVCache", enabled: false,
                reason: uncached is GroupedQueryAttentionLayer<T> { HasReplacedProjections: true }
                    ? "AdaptersOnAttentionProjections(merge them first)"
                    : $"NoCacheFor({uncached.GetType().Name})");
        }
        bool enablePagedKVCache = enableKVCache && _config.EnablePagedKVCache;
        bool enableFlashAttention = _config.EnableFlashAttention;

        bool anyRewritten = false;

        for (int i = 0; i < model.Layers.Count; i++)
        {
            var layer = model.Layers[i];

            if (layer is SelfAttentionLayer<T> selfAttention && (enableKVCache || enableFlashAttention))
            {
                var converted = TryConvertSelfAttentionToMultiHead(selfAttention);
                if (converted != null)
                {
                    model.Layers[i] = converted;
                    anyRewritten = true;

                    // Re-process this index under MultiHeadAttention rules.
                    i--;
                    continue;
                }

                InferenceDiagnostics.RecordDecision(
                    area: "InferenceOptimizer",
                    feature: "SelfAttentionRewrite",
                    enabled: false,
                    reason: "UnsupportedSelfAttentionLayer(HeadCountOrShape)");
                continue;
            }

            // Composite encoder blocks (the DEFAULT encoder layout since LayerHelper.
            // CreateDefaultTransformerLayers emits TransformerEncoderBlock) host their
            // attention internally — without this case the rewrite pass sees no
            // MultiHeadAttentionLayer at the top level and silently skips the model
            // (the shard-05 "NoApplicableLayersOrDisabled" regression). Rewrite the
            // inner attention in place via ReplaceAttention, the composite counterpart
            // of the model.Layers[i] assignment below. The synthetic [1, HiddenSize]
            // shape candidate mirrors the lazy-MHA fallback (weight allocation depends
            // only on embDim, not seqLen).
            if (layer is TransformerEncoderBlock<T> encoderBlock)
            {
                if (encoderBlock.AttentionLayer is MultiHeadAttentionLayer<T> innerMha)
                {
                    var blockReplacement = BuildAttentionReplacement(
                        innerMha, new[] { 1, encoderBlock.HiddenSize },
                        enableKVCache, enablePagedKVCache, enableFlashAttention, useCausalMask);
                    if (blockReplacement is not null)
                    {
                        encoderBlock.ReplaceAttention(blockReplacement);
                        anyRewritten = true;
                    }
                }
                continue;
            }

            if (layer is MultiHeadAttentionLayer<T> mha)
            {
                // Prefer the previous layer's concrete output shape as the lazy-MHA
                // resolution candidate; BuildAttentionReplacement falls back to the
                // synthetic [1, embDim] shape when it is unavailable.
                int[]? prevOutCandidate = null;
                if (i > 0)
                {
                    var prevOut = model.Layers[i - 1].GetOutputShape();
                    if (prevOut.Length >= 2 && prevOut.All(d => d > 0))
                        prevOutCandidate = prevOut;
                }

                var replacement = BuildAttentionReplacement(
                    mha, prevOutCandidate,
                    enableKVCache, enablePagedKVCache, enableFlashAttention, useCausalMask);
                if (replacement is not null)
                {
                    model.Layers[i] = replacement;
                    anyRewritten = true;
                }

                continue;
            }

            if (layer is FlashAttentionLayer<T> flash && enableKVCache)
            {
                var inputShape = flash.GetInputShape();
                if (inputShape.Length < 2)
                {
                    continue;
                }

                // Last two axes: a layer resolved from a batched forward reports [batch, seq, emb].
                int seqLen = inputShape[inputShape.Length - 2];
                int embDim = inputShape[inputShape.Length - 1];
                int headCount = flash.HeadCount;
                var activation = flash.ScalarActivation;

                if (enablePagedKVCache)
                {
                    var paged = new PagedCachedMultiHeadAttention<T>(
                        sequenceLength: seqLen,
                        embeddingDimension: embDim,
                        headCount: headCount,
                        useCausalMask: useCausalMask,
                        activationFunction: activation);
                    paged.EnableWeightOnlyQuantization = _config.EnableWeightOnlyQuantization;
                    CopyLayerParameters(flash, paged);

                    // Preserve positional encoding configuration from source FlashAttention layer
                    if (flash.PositionalEncoding != PositionalEncodingType.None)
                    {
                        paged.ConfigurePositionalEncoding(
                            flash.PositionalEncoding,
                            ropeTheta: flash.RoPETheta,
                            maxSequenceLength: seqLen);
                    }
                    else if (_config.PositionalEncoding == PositionalEncodingType.Rotary ||
                             _config.PositionalEncoding == PositionalEncodingType.ALiBi)
                    {
                        paged.ConfigurePositionalEncoding(
                            _config.PositionalEncoding,
                            ropeTheta: _config.RoPETheta,
                            maxSequenceLength: seqLen);
                    }

                    model.Layers[i] = paged;
                }
                else
                {
                    var cached = new CachedMultiHeadAttention<T>(
                        sequenceLength: seqLen,
                        embeddingDimension: embDim,
                        headCount: headCount,
                        useFlashAttention: enableFlashAttention,
                        layerIndex: 0,
                        useCausalMask: useCausalMask,
                        activationFunction: activation);
                    CopyLayerParameters(flash, cached);
                    model.Layers[i] = cached;
                }
                anyRewritten = true;
            }

            // Handle Grouped-Query Attention. Prefer the PAGED GQA replacement when paged KV is enabled (it feeds
            // the incremental-generation path); fall back to the contiguous CachedGroupedQueryAttention when the
            // paged layer cannot represent the source (e.g. Qwen2-style Q/K/V projection bias).
            if (layer is GroupedQueryAttentionLayer<T> gqa && enableKVCache)
            {
                LayerBase<T>? replacement = enablePagedKVCache
                    ? BuildPagedGqaReplacement(gqa, useCausalMask)
                    : null;
                replacement ??= BuildCachedGqaReplacement(gqa, enableFlashAttention, useCausalMask);
                if (replacement is not null)
                {
                    model.Layers[i] = replacement;
                    anyRewritten = true;
                }
                continue;
            }

            // Decoder blocks (LLaMA / GGUF) host their GQA INSIDE a PreLNTransformerBlock, so the top-level scan
            // above never reaches it (the shard-05-class "no applicable layers" gap, GQA edition). Recurse into
            // the block and swap its attention in place via ReplaceAttention, preferring the paged variant.
            if (layer is PreLNTransformerBlock<T> preLnBlock && enableKVCache
                && preLnBlock.AttentionLayer is GroupedQueryAttentionLayer<T> blockGqa)
            {
                LayerBase<T>? replacement = enablePagedKVCache
                    ? BuildPagedGqaReplacement(blockGqa, useCausalMask)
                    : null;
                replacement ??= BuildCachedGqaReplacement(blockGqa, enableFlashAttention, useCausalMask);
                if (replacement is not null)
                {
                    preLnBlock.ReplaceAttention(replacement);
                    anyRewritten = true;
                }
                continue;
            }
        }

        return anyRewritten;
    }

    /// <summary>False for a layer whose attention the rewrite below leaves without a cache. True for any layer without attention.</summary>
    private bool CanHaveCache(ILayer<T> layer) => layer switch
    {
        GroupedQueryAttentionLayer<T> attention => CanHaveCache(attention),
        PreLNTransformerBlock<T> block => block.AttentionLayer is not (MultiHeadAttentionLayer<T> or SelfAttentionLayer<T> or FlashAttentionLayer<T>),
        TransformerDecoderBlock<T> => false,
        SelfAttentionLayer<T> self => TryConvertSelfAttentionToMultiHead(self) is not null,
        FlashAttentionLayer<T> flash => flash.GetInputShape().Length >= 2,
        _ => true
    };

    private static bool CanHaveCache(GroupedQueryAttentionLayer<T> gqa)
        // The cached layer has no query/key projection norm (OLMoE) and no attention-sink-free output gate;
        // rebuilding would drop either.
        => !gqa.UsesProjectionNorm && !gqa.UseAttentionSinkFreeSigmoidGate
            // It copies raw weights, and an adapted projection keeps its weights in the adapter.
            && !gqa.HasReplacedProjections
            // It has no per-layer local-attention mask; replacing a sliding-window layer would let
            // queries attend keys outside the window.
            && gqa.SlidingWindowSize <= 0
            // A rope scaling whose frequencies depend on the sequence length (LongRoPE, dynamic NTK) cannot be cached: keys
            // stored under one regime's rotation would be attended together with keys of another once the sequence crosses
            // the switch. Transformers itself does not reuse the cache there (Phi-3's prepare_inputs_for_generation drops
            // past_key_values when the input first exceeds original_max_position_embeddings and recomputes), so the
            // uncached layer -- which re-rotates every position for the current length -- is the reference behavior.
            && gqa.RotaryScaling is not { IsLengthDependent: true }
            && gqa.GetInputShape().Length >= 2;

    /// <summary>
    /// Builds the KV-cached replacement for a <see cref="GroupedQueryAttentionLayer{T}"/> — copying its
    /// parameters and RoPE/ALiBi positional configuration — or <see langword="null"/> when the layer's input
    /// shape is not yet resolvable. Shared by the top-level GQA rewrite and the PreLNTransformerBlock recursion.
    /// </summary>
    private CachedGroupedQueryAttention<T>? BuildCachedGqaReplacement(
        GroupedQueryAttentionLayer<T> gqa, bool enableFlashAttention, bool useCausalMask)
    {
        if (!CanHaveCache(gqa))
            return null;

        var inputShape = gqa.GetInputShape();

        // Last two axes: a layer resolved from a batched forward reports [batch, seq, emb].
        int seqLen = inputShape[inputShape.Length - 2];
        int embDim = inputShape[inputShape.Length - 1];

        // The source's full geometry: its head dimension (numHeads * headDim may differ from the embedding width, e.g.
        // Mistral-Nemo / Gemma-7B), Q/K/V projection biases (Qwen2), score scale and soft-cap (Gemma-2). Built from the
        // embedding width alone the replacement had another parameter layout and the copy below threw.
        var cachedGqa = new CachedGroupedQueryAttention<T>(
            sequenceLength: seqLen,
            embeddingDimension: embDim,
            numHeads: gqa.NumHeads,
            numKVHeads: gqa.NumKVHeads,
            useFlashAttention: enableFlashAttention,
            layerIndex: 0,
            useCausalMask: useCausalMask,
            activationFunction: gqa.ScalarActivation,
            headDimension: gqa.HeadDimension,
            useProjectionBias: gqa.UsesProjectionBias,
            attentionScale: gqa.AttentionScale,
            attnLogitSoftcap: gqa.AttnLogitSoftcap);
        if (!TryCopyLayerParameters(gqa, cachedGqa))
            return null;

        if (gqa.PositionalEncoding != PositionalEncodingType.None)
        {
            cachedGqa.ConfigurePositionalEncoding(
                gqa.PositionalEncoding, ropeTheta: gqa.RoPETheta, maxSequenceLength: seqLen);
            if (gqa.PositionalEncoding == PositionalEncodingType.Rotary && gqa.RotaryScaling is { } scaling)
                cachedGqa.ConfigureRotaryScaling(scaling);
        }
        else if (_config.PositionalEncoding == PositionalEncodingType.Rotary ||
                 _config.PositionalEncoding == PositionalEncodingType.ALiBi)
        {
            cachedGqa.ConfigurePositionalEncoding(
                _config.PositionalEncoding, ropeTheta: _config.RoPETheta, maxSequenceLength: seqLen);
        }

        return cachedGqa;
    }

    /// <summary>
    /// Builds the PAGED KV-cache replacement for a <see cref="GroupedQueryAttentionLayer{T}"/> — a
    /// <see cref="PagedCachedMultiHeadAttention{T}"/> with the source's KV-head count — so grouped-query
    /// decoders reach the incremental paged-generation path. Copies parameters and RoPE/ALiBi positional
    /// configuration. Returns <see langword="null"/> when the source cannot be represented on the paged layer
    /// (its input shape is unresolved, or it uses Q/K/V projection bias which the paged layer has no slot for),
    /// so the caller falls back to the contiguous <see cref="CachedGroupedQueryAttention{T}"/>.
    /// </summary>
    private PagedCachedMultiHeadAttention<T>? BuildPagedGqaReplacement(
        GroupedQueryAttentionLayer<T> gqa, bool useCausalMask)
    {
        // The paged layer stores only an output bias; it cannot carry Q/K/V projection biases, and the source's
        // flattened parameter vector would not line up. Let the caller use the contiguous cache in that case.
        if (gqa.UsesProjectionBias || gqa.UsesProjectionNorm || gqa.UseAttentionSinkFreeSigmoidGate || gqa.HasReplacedProjections)
        {
            return null;
        }

        // The paged cache's window is a cache-wide setting, not this layer's local-attention mask.
        if (gqa.SlidingWindowSize > 0)
        {
            return null;
        }

        // The paged layer rotates each decoded position with fixed frequencies, so a rope scaling whose frequencies depend
        // on the sequence length (LongRoPE, dynamic NTK) is not cached at all (see BuildCachedGqaReplacement).
        if (gqa.RotaryScaling is { IsLengthDependent: true })
        {
            return null;
        }

        // It also scores with 1/sqrt(headDim) and no soft-cap (Gemma-2's query_pre_attn_scalar / attn_logit_softcapping
        // need the contiguous cache).
        if (gqa.AttnLogitSoftcap > 0.0
            || Math.Abs(gqa.AttentionScale - 1.0 / Math.Sqrt(gqa.HeadDimension)) > 1e-12 * gqa.AttentionScale)
        {
            return null;
        }

        var inputShape = gqa.GetInputShape();
        if (inputShape.Length < 2)
        {
            return null;
        }

        // Last two axes: a layer resolved from a batched forward reports [batch, seq, emb].
        int seqLen = inputShape[inputShape.Length - 2];
        int embDim = inputShape[inputShape.Length - 1];

        // The paged layer's head dimension is embDim / heads; an explicit head dimension (numHeads * headDim != embDim,
        // e.g. Mistral-Nemo, Gemma-7B) has another projection width, so let the caller use the contiguous cache.
        if (gqa.HeadDimension * gqa.NumHeads != embDim)
        {
            return null;
        }

        var paged = new PagedCachedMultiHeadAttention<T>(
            sequenceLength: seqLen,
            embeddingDimension: embDim,
            headCount: gqa.NumHeads,
            useCausalMask: useCausalMask,
            activationFunction: gqa.ScalarActivation,
            kvHeadCount: gqa.NumKVHeads);
        paged.EnableWeightOnlyQuantization = _config.EnableWeightOnlyQuantization;
        // Same [Q][K][V][O][outBias] layout (no projection bias => the source's q/k/v bias blocks are empty).
        if (!TryCopyLayerParameters(gqa, paged))
        {
            return null;
        }

        if (gqa.PositionalEncoding != PositionalEncodingType.None)
        {
            paged.ConfigurePositionalEncoding(
                gqa.PositionalEncoding, ropeTheta: gqa.RoPETheta, maxSequenceLength: seqLen);
            if (gqa.PositionalEncoding == PositionalEncodingType.Rotary && gqa.RotaryScaling is { } scaling)
            {
                paged.ConfigureRotaryScaling(scaling);
            }
        }
        else if (_config.PositionalEncoding == PositionalEncodingType.Rotary ||
                 _config.PositionalEncoding == PositionalEncodingType.ALiBi)
        {
            paged.ConfigurePositionalEncoding(
                _config.PositionalEncoding, ropeTheta: _config.RoPETheta, maxSequenceLength: seqLen);
        }

        return paged;
    }

    private bool ApplyWeightOnlyQuantization(NeuralNetworkBase<T> model)
    {
        if (!_config.EnableWeightOnlyQuantization)
        {
            InferenceDiagnostics.RecordDecision("InferenceOptimizer", "WeightOnlyQuantization", enabled: false, reason: "DisabledByConfig");
            return false;
        }

        if (typeof(T) != typeof(float))
        {
            InferenceDiagnostics.RecordDecision("InferenceOptimizer", "WeightOnlyQuantization", enabled: false, reason: $"UnsupportedType({typeof(T).Name})");
            return false;
        }

        var mode = _config.InferenceQuantization;
        bool any = false;
        for (int i = 0; i < model.Layers.Count; i++)
        {
            // Quantize DenseLayer (existing)
            if (model.Layers[i] is DenseLayer<float> dense)
            {
                try
                {
                    if (!dense.IsShapeResolved && i > 0)
                    {
                        var prevOut = model.Layers[i - 1].GetOutputShape();
                        if (prevOut.Length > 0 && prevOut.All(d => d > 0))
                            dense.ResolveFromShape(prevOut);
                    }

                    var replacement = dense.VectorActivation != null
                        ? new QuantizedDenseLayer(dense, dense.VectorActivation, mode)
                        : new QuantizedDenseLayer(dense, mode);

                    if (replacement is ILayer<T> typedReplacement)
                    {
                        model.Layers[i] = typedReplacement;
                        any = true;
                    }
                }
                catch (InvalidOperationException ex)
                {
                    InferenceDiagnostics.RecordException("InferenceOptimizer", "WeightOnlyQuantization", ex, "DenseLayerQuantizationFailed;FallbackToFP");
                }
            }
            // Quantize MultiHeadAttentionLayer (supports INT8, FP8, NF4)
            else if (model.Layers[i] is MultiHeadAttentionLayer<float> mha)
            {
                try
                {
                    if (!mha.IsShapeResolved && i > 0)
                    {
                        var prevOut = model.Layers[i - 1].GetOutputShape();
                        if (prevOut.Length > 0 && prevOut.All(d => d > 0))
                            mha.ResolveFromShape(prevOut);
                    }

                    var replacement = new QuantizedAttentionLayer(mha, mode);
                    if (replacement is ILayer<T> typedReplacement)
                    {
                        model.Layers[i] = typedReplacement;
                        any = true;
                    }
                }
                catch (InvalidOperationException ex)
                {
                    InferenceDiagnostics.RecordException("InferenceOptimizer", "WeightOnlyQuantization", ex, "MHAQuantizationFailed;FallbackToFP");
                }
            }
            // Quantize the sublayers hosted inside a composite encoder block (the
            // default layout since LayerHelper emits TransformerEncoderBlock) — the
            // top-level MHA/Dense cases above never see them. HEAD's version covers
            // the attention slot AND the FFN sublayers (the block exposes
            // ReplaceFfnUp / ReplaceFfnDown so the quantized wrapper takes their
            // place without breaking the registered-sublayer/parameter contract).
            else if (model.Layers[i] is TransformerEncoderBlock<float> quantEncBlock)
            {
                if (quantEncBlock.AttentionLayer is MultiHeadAttentionLayer<float> blockMha)
                {
                    try
                    {
                        if (!blockMha.IsShapeResolved)
                            blockMha.ResolveFromShape(new[] { 1, quantEncBlock.HiddenSize });

                        var replacement = new QuantizedAttentionLayer(blockMha, mode);
                        if (replacement is LayerBase<float> typedReplacement)
                        {
                            quantEncBlock.ReplaceAttention(typedReplacement);
                            any = true;
                        }
                    }
                    catch (InvalidOperationException ex)
                    {
                        InferenceDiagnostics.RecordException("InferenceOptimizer", "WeightOnlyQuantization", ex, "BlockMHAQuantizationFailed;FallbackToFP");
                    }
                }

                any |= TryQuantizeBlockFfn(
                    quantEncBlock.FfnUpLayer, quantEncBlock.HiddenSize, quantEncBlock.ReplaceFfnUp, mode);
                any |= TryQuantizeBlockFfn(
                    quantEncBlock.FfnDownLayer, quantEncBlock.FfnDim, quantEncBlock.ReplaceFfnDown, mode);
            }
            // Quantize the sublayers hosted inside a composite decoder block. The
            // CROSS-attention slot is intentionally left untouched: its two-input
            // (decoder stream, encoder output) forward contract is satisfied only by
            // MultiHeadAttentionLayer's params-Forward; QuantizedAttentionLayer is
            // single-input by design and would silently break true cross-attention.
            else if (model.Layers[i] is TransformerDecoderBlock<float> quantDecBlock)
            {
                if (quantDecBlock.SelfAttentionLayer is MultiHeadAttentionLayer<float> selfMha)
                {
                    try
                    {
                        if (!selfMha.IsShapeResolved)
                            selfMha.ResolveFromShape(new[] { 1, quantDecBlock.HiddenSize });

                        var replacement = new QuantizedAttentionLayer(selfMha, mode);
                        if (replacement is LayerBase<float> typedReplacement)
                        {
                            quantDecBlock.ReplaceSelfAttention(typedReplacement);
                            any = true;
                        }
                    }
                    catch (InvalidOperationException ex)
                    {
                        InferenceDiagnostics.RecordException("InferenceOptimizer", "WeightOnlyQuantization", ex, "BlockSelfMHAQuantizationFailed;FallbackToFP");
                    }
                }

                any |= TryQuantizeBlockFfn(
                    quantDecBlock.FfnUpLayer, quantDecBlock.HiddenSize, quantDecBlock.ReplaceFfnUp, mode);
                any |= TryQuantizeBlockFfn(
                    quantDecBlock.FfnDownLayer, quantDecBlock.FfnDim, quantDecBlock.ReplaceFfnDown, mode);
            }
            // Quantize GroupedQueryAttentionLayer (supports INT8, FP8, NF4)
            else if (model.Layers[i] is GroupedQueryAttentionLayer<float> { HasReplacedProjections: false } gqa)
            {
                try
                {
                    var replacement = new QuantizedAttentionLayer(gqa, mode);
                    if (replacement is ILayer<T> typedReplacement)
                    {
                        model.Layers[i] = typedReplacement;
                        any = true;
                    }
                }
                catch (InvalidOperationException ex)
                {
                    InferenceDiagnostics.RecordException("InferenceOptimizer", "WeightOnlyQuantization", ex, "GQAQuantizationFailed;FallbackToFP");
                }
            }
        }

        string appliedTypes = any ? $"Applied({mode})" : "NoApplicableLayers";
        InferenceDiagnostics.RecordDecision("InferenceOptimizer", "WeightOnlyQuantization", enabled: any, reason: appliedTypes);
        return any;
    }

    /// <summary>
    /// Quantizes one FFN sublayer hosted inside a composite transformer block
    /// (<see cref="TransformerEncoderBlock{T}"/> / <see cref="TransformerDecoderBlock{T}"/>).
    /// The top-level <c>DenseLayer</c> quantization case never sees these because they live
    /// behind the block, not in <c>model.Layers</c>. Lazy (shape-unresolved) sublayers are
    /// resolved from the block's own dimensions: the up-projection consumes the hidden size,
    /// the down-projection consumes the FFN dimension. On success the quantized wrapper is
    /// installed via the block's replace hook so tape parameter discovery and the cached
    /// parameter count stay consistent.
    /// </summary>
    private static bool TryQuantizeBlockFfn(
        LayerBase<float> ffn,
        int inputDim,
        Action<LayerBase<float>> replace,
        InferenceQuantizationMode mode)
    {
        if (ffn is not DenseLayer<float> denseFfn)
            return false; // already quantized (idempotent re-run) or custom sublayer

        try
        {
            if (!denseFfn.IsShapeResolved)
                denseFfn.ResolveFromShape(new[] { 1, inputDim });

            var replacement = denseFfn.VectorActivation != null
                ? new QuantizedDenseLayer(denseFfn, denseFfn.VectorActivation, mode)
                : new QuantizedDenseLayer(denseFfn, mode);

            if (replacement is LayerBase<float> typedReplacement)
            {
                replace(typedReplacement);
                return true;
            }
        }
        catch (InvalidOperationException ex)
        {
            InferenceDiagnostics.RecordException("InferenceOptimizer", "WeightOnlyQuantization", ex, "BlockFfnQuantizationFailed;FallbackToFP");
        }

        return false;
    }

    /// <summary>
    /// Enumerates every layer that can carry attention work: each top-level layer, plus
    /// the attention sublayer hosted inside composite <see cref="TransformerEncoderBlock{T}"/>
    /// layers (the default encoder layout emitted by <c>LayerHelper.CreateDefaultTransformerLayers</c>).
    /// Read-side counterpart of the block-aware attention rewrite: KV-cache initialization,
    /// inference-mode toggles, and capability checks must see the SAME attention layers the
    /// rewrite produces, whether they sit in <c>Layers</c> directly or inside a block.
    /// </summary>
    private static IEnumerable<ILayer<T>> EnumerateAttentionHosts(NeuralNetworkBase<T> model)
    {
        foreach (var layer in model.Layers)
        {
            yield return layer;
            if (layer is TransformerEncoderBlock<T> block)
                yield return block.AttentionLayer;
            else if (layer is TransformerDecoderBlock<T> decoderBlock)
            {
                yield return decoderBlock.SelfAttentionLayer;
                yield return decoderBlock.CrossAttentionLayer;
            }
            // LLaMA / GGUF decoders host their (grouped-query) attention inside PreLNTransformerBlock, so every
            // KV-cache / detection / quantization scan must reach it too — not just the top-level layer.
            else if (layer is PreLNTransformerBlock<T> preLnBlock)
                yield return preLnBlock.AttentionLayer;
        }
    }

    /// <summary>
    /// Builds the inference-optimized replacement for <paramref name="mha"/> under the
    /// active rewrite configuration: <c>PagedCachedMultiHeadAttention</c> /
    /// <c>CachedMultiHeadAttention</c> when the KV cache is enabled, else
    /// <c>FlashAttentionLayer</c> when flash attention is enabled, else <see langword="null"/>
    /// (no rewrite). Shared by the top-level <c>model.Layers[i]</c> rewrite and the
    /// <see cref="TransformerEncoderBlock{T}"/> inner-attention rewrite so the two layouts
    /// cannot drift. Returns <see langword="null"/> when the layer's shape cannot be
    /// resolved (the caller then leaves the original layer in place).
    /// </summary>
    private LayerBase<T>? BuildAttentionReplacement(
        MultiHeadAttentionLayer<T> mha,
        int[]? shapeCandidate,
        bool enableKVCache,
        bool enablePagedKVCache,
        bool enableFlashAttention,
        bool useCausalMask)
    {
        var inputShape = mha.GetInputShape();
        if (inputShape.Length < 2)
        {
            return null;
        }

        // Resolve lazy MHA before reading seqLen/embDim. Prefer the caller-supplied
        // candidate (previous layer's output shape, or the hosting block's hidden size);
        // fall back to a synthetic [1, embDim] shape derived from the layer's known head
        // config (weight allocation depends only on embDim, not seqLen).
        if (!mha.IsShapeResolved)
        {
            int[]? candidate = shapeCandidate;
            if (candidate is null && inputShape.Length >= 2 && inputShape[^1] > 0)
            {
                candidate = new[] { 1, inputShape[^1] };
            }

            if (candidate is not null)
            {
                try
                {
                    mha.ResolveFromShape(candidate);
                    inputShape = mha.GetInputShape();
                }
                catch (ArgumentException) { /* fall through */ }
            }
        }
        if (inputShape.Length < 2 || inputShape.Any(d => d <= 0))
        {
            return null;
        }

        // The last two axes, whatever the rank: a layer resolved from a batched forward reports [batch, seq, emb],
        // and reading [0]/[1] there sized the replacement with the sequence length as its embedding width (a
        // 16-wide, 4-head layer fed six tokens became a 6-wide FlashAttention and threw on the head count).
        int seqLen = inputShape[inputShape.Length - 2];
        int embDim = inputShape[inputShape.Length - 1];
        int headCount = mha.HeadCount;
        var activation = mha.ScalarActivation;

        // Auto keeps a mask the source layer was built with: inferring "not causal" from the task type would turn a
        // causal layer in, say, a regression transformer into a replacement that attends to future positions.
        // Causal and Disabled still override the layer either way.
        if (_config.AttentionMasking is not (AttentionMaskingMode.Causal or AttentionMaskingMode.Disabled))
            useCausalMask |= mha.UseCausalMask;

        if (enableKVCache)
        {
            if (enablePagedKVCache)
            {
                var paged = new PagedCachedMultiHeadAttention<T>(
                    sequenceLength: seqLen,
                    embeddingDimension: embDim,
                    headCount: headCount,
                    useCausalMask: useCausalMask,
                    activationFunction: activation);
                paged.EnableWeightOnlyQuantization = _config.EnableWeightOnlyQuantization;
                CopyLayerParameters(mha, paged);

                // Preserve positional encoding configuration from source MHA layer
                if (mha.PositionalEncoding != PositionalEncodingType.None)
                {
                    paged.ConfigurePositionalEncoding(
                        mha.PositionalEncoding,
                        ropeTheta: mha.RoPETheta,
                        maxSequenceLength: seqLen);
                }
                else if (_config.PositionalEncoding == PositionalEncodingType.Rotary ||
                         _config.PositionalEncoding == PositionalEncodingType.ALiBi)
                {
                    paged.ConfigurePositionalEncoding(
                        _config.PositionalEncoding,
                        ropeTheta: _config.RoPETheta,
                        maxSequenceLength: seqLen);
                }

                return paged;
            }

            var cached = new CachedMultiHeadAttention<T>(
                sequenceLength: seqLen,
                embeddingDimension: embDim,
                headCount: headCount,
                useFlashAttention: enableFlashAttention,
                layerIndex: 0,
                useCausalMask: useCausalMask,
                activationFunction: activation);
            CopyLayerParameters(mha, cached);

            // Preserve positional encoding configuration from source MHA layer
            if (mha.PositionalEncoding != PositionalEncodingType.None)
            {
                cached.ConfigurePositionalEncoding(
                    mha.PositionalEncoding,
                    ropeTheta: mha.RoPETheta,
                    maxSequenceLength: seqLen);
            }
            else if (_config.PositionalEncoding == PositionalEncodingType.Rotary ||
                     _config.PositionalEncoding == PositionalEncodingType.ALiBi)
            {
                cached.ConfigurePositionalEncoding(
                    _config.PositionalEncoding,
                    ropeTheta: _config.RoPETheta,
                    maxSequenceLength: seqLen);
            }

            return cached;
        }

        if (enableFlashAttention)
        {
            var flashConfig = FlashAttentionConfig.Default;
            flashConfig.UseCausalMask = useCausalMask;

            var flashLayer = new FlashAttentionLayer<T>(
                sequenceLength: seqLen,
                embeddingDimension: embDim,
                headCount: headCount,
                config: flashConfig,
                activationFunction: activation);
            CopyLayerParameters(mha, flashLayer);
            return flashLayer;
        }

        return null;
    }

    private MultiHeadAttentionLayer<T>? TryConvertSelfAttentionToMultiHead(SelfAttentionLayer<T> layer)
    {
        var inputShape = layer.GetInputShape();
        if (inputShape.Length < 2)
            return null;

        // Last two axes: a layer resolved from a batched forward reports [batch, seq, emb].
        int seqLen = inputShape[inputShape.Length - 2];
        int embDim = inputShape[inputShape.Length - 1];
        if (seqLen <= 0 || embDim <= 0)
            return null;

        int headCount = TryGetHeadCountFromMetadata(layer) ?? 0;
        if (headCount <= 0)
            return null;

        if (embDim % headCount != 0)
            return null;

        // SelfAttentionLayer has Q/K/V projections plus bias, but no output projection.
        // We convert it into a MultiHeadAttentionLayer with an identity output projection so that
        // downstream inference rewrites (FlashAttention / KV-cache) can be applied consistently.
        var activation = layer.ScalarActivation;
        var mha = new MultiHeadAttentionLayer<T>(headCount, (embDim) / (headCount), activationFunction: activation);

        var selfParams = layer.GetParameters();
        int projSize = embDim * embDim;
        int expectedSelf = (3 * projSize) + embDim;
        if (selfParams.Length != expectedSelf)
            return null;

        var numOps = MathHelper.GetNumericOperations<T>();

        // MultiHead params: Q, K, V, O, bias
        var combined = new T[(4 * projSize) + embDim];
        var source = selfParams.AsSpan();

        // Copy Q/K/V (3 * projSize)
        source.Slice(0, 3 * projSize).CopyTo(combined.AsSpan(0, 3 * projSize));

        // Output weights: identity matrix (embDim x embDim) flattened row-major
        var outputWeights = combined.AsSpan(3 * projSize, projSize);
        outputWeights.Fill(numOps.Zero);
        T one = numOps.One;
        for (int r = 0; r < embDim; r++)
            outputWeights[r * embDim + r] = one;

        // Output bias (embDim)
        source.Slice(3 * projSize, embDim).CopyTo(combined.AsSpan(4 * projSize, embDim));

        mha.SetParameters(new Vector<T>(combined));
        return mha;
    }

    private static int? TryGetHeadCountFromMetadata(ILayer<T> layer)
    {
        if (layer is not LayerBase<T> layerBase)
            return null;

        if (!layerBase.GetMetadata().TryGetValue("HeadCount", out var raw) || string.IsNullOrWhiteSpace(raw))
            return null;

        return int.TryParse(raw, out var parsed) ? parsed : null;
    }

    private bool ResolveCausalMask(NeuralNetworkBase<T> model)
    {
        return _config.AttentionMasking switch
        {
            AttentionMaskingMode.Causal => true,
            AttentionMaskingMode.Disabled => false,
            _ => InferCausalFromModel(model)
        };
    }

    private bool InferCausalFromModel(NeuralNetworkBase<T> model)
    {
        // Speculative decoding is opt-in and only exists for autoregressive generation, so asking for it says the
        // model decodes causally.
        if (_config.SpeculativeDecoding.Enabled)
            return true;

        // EnableKVCache is NOT evidence: it is on in InferenceOptimizationConfig.Default, which the builder applies
        // to every model (#1632). Counting it made every attention model "causal", so encoders and regression or
        // classification transformers were rewritten onto KV-cached attention that a full-sequence Predict gains
        // nothing from: a 16x64 one-layer transformer went from 1.6 ms to 65 ms per Predict. Infer from the task.
        return model.Architecture.TaskType is NeuralNetworkTaskType.TextGeneration
            or NeuralNetworkTaskType.SequenceToSequence
            or NeuralNetworkTaskType.Translation;
    }

    /// <summary>
    /// Estimates the maximum sequence length based on config and memory constraints.
    /// </summary>
    /// <param name="numLayers">Number of attention layers in the model.</param>
    /// <param name="numHeads">Number of attention heads per layer.</param>
    /// <param name="headDim">Dimension of each attention head.</param>
    /// <returns>Maximum sequence length that fits within the configured memory budget.</returns>
    private int EstimateMaxSequenceLength(int numLayers, int numHeads, int headDim)
    {
        // KV cache memory per token = numLayers * numHeads * headDim * 2 (K and V) * bytesPerElement
        // For batch size, multiply by maxBatchSize
        // Total: maxSeqLen * numLayers * numHeads * headDim * 2 * bytesPerElement * batchSize <= maxMemoryBytes

        long maxMemoryBytes = (long)_config.KVCacheMaxSizeMB * 1024 * 1024;

        // Estimate bytes per element based on type T
        int bytesPerElement = EstimateBytesPerElement();

        // Memory per token per batch item = numLayers * numHeads * headDim * 2 * bytesPerElement
        long memoryPerToken = (long)numLayers * numHeads * headDim * 2 * bytesPerElement;

        // Account for batch size
        long memoryPerTokenWithBatch = memoryPerToken * _config.MaxBatchSize;

        // Prevent division by zero
        if (memoryPerTokenWithBatch <= 0)
        {
            return 2048; // Reasonable default
        }

        // Calculate maximum sequence length
        long calculatedMaxSeqLen = maxMemoryBytes / memoryPerTokenWithBatch;

        // Apply reasonable bounds using MathHelper.Clamp for net471 compatibility
        const long minSeqLen = 128;
        const long maxSeqLen = 32768; // Reasonable upper bound

        return (int)MathHelper.Clamp(calculatedMaxSeqLen, minSeqLen, maxSeqLen);
    }

    /// <summary>
    /// Estimates bytes per element based on the generic type T.
    /// </summary>
    private static int EstimateBytesPerElement()
    {
        // Common numeric types used in neural networks
        var type = typeof(T);
        if (type == typeof(float)) return 4;
        if (type == typeof(double)) return 8;
        if (type == typeof(Half)) return 2;
        if (type == typeof(decimal)) return 16;

        // Default to float size if unknown
        return 4;
    }

    /// <summary>
    /// Sets up speculative decoding for autoregressive models.
    /// </summary>
    private bool InitializeSpeculativeDecoding(NeuralNetworkBase<T> model)
    {
        // Facade-friendly behavior: speculative decoding configuration must never crash inference.
        // If no draft model is available, fall back to an N-gram draft model and record diagnostics.
        try
        {
            // A user-supplied draft (builder ConfigureSpeculativeDecoding, flowed in via SetCustomDraftModel)
            // takes precedence; otherwise the zero-cost N-gram/prompt-lookup draft is used by default.
            if (_draftModel != null)
            {
                InferenceDiagnostics.RecordDecision("InferenceOptimizer", "SpeculativeDraftModel", enabled: true, reason: "CustomProvided");
                return true;
            }

            _draftModel = CreateNGramDraftModel();
            InferenceDiagnostics.RecordDecision(
                "InferenceOptimizer",
                "SpeculativeDraftModel",
                enabled: _draftModel != null,
                reason: "DefaultNGram");

            return _draftModel != null;
        }
        catch (InvalidOperationException ex)
        {
            InferenceDiagnostics.RecordException("InferenceOptimizer", "SpeculativeDecoding", ex, "Draft model init failed; falling back to NGram.");
            try
            {
                _draftModel = CreateNGramDraftModel();
                InferenceDiagnostics.RecordDecision("InferenceOptimizer", "SpeculativeDraftModel", enabled: _draftModel != null, reason: "ExceptionFallbackToNGram");
                return _draftModel != null;
            }
            catch (InvalidOperationException)
            {
                InferenceDiagnostics.RecordDecision("InferenceOptimizer", "SpeculativeDraftModel", enabled: false, reason: "FallbackFailed");
                _draftModel = null;
                return false;
            }
        }
    }

    /// <summary>
    /// Creates an N-gram based draft model.
    /// </summary>
    private IDraftModel<T>? CreateNGramDraftModel()
    {
        // NGram draft model with default settings
        return new NGramDraftModel<T>(ngramSize: 3);
    }

    /// <summary>
    /// Enables inference mode on the model for optimized prediction.
    /// </summary>
    /// <param name="model">The model to put in inference mode.</param>
    public void EnableInferenceMode(NeuralNetworkBase<T> model)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        // Enable inference mode on all applicable layers (block-aware: rewritten
        // attention may live inside TransformerEncoderBlock).
        foreach (var layer in EnumerateAttentionHosts(model))
        {
            if (layer is CachedMultiHeadAttention<T> cachedAttention)
            {
                cachedAttention.InferenceMode = true;
            }
            else if (layer is CachedGroupedQueryAttention<T> cachedGqa)
            {
                cachedGqa.InferenceMode = true;
            }
        }
    }

    /// <summary>
    /// Disables inference mode for training.
    /// </summary>
    /// <param name="model">The model to put in training mode.</param>
    public void DisableInferenceMode(NeuralNetworkBase<T> model)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        foreach (var layer in model.Layers)
        {
            if (layer is CachedMultiHeadAttention<T> cachedAttention)
            {
                cachedAttention.InferenceMode = false;
            }
            else if (layer is PagedCachedMultiHeadAttention<T> pagedAttention)
            {
                pagedAttention.InferenceMode = false;
            }
            else if (layer is CachedGroupedQueryAttention<T> cachedGqa)
            {
                cachedGqa.InferenceMode = false;
            }
        }
    }

    /// <summary>
    /// Clears the KV cache. Call this when starting a new sequence.
    /// </summary>
    public void ClearCache()
    {
        _kvCache?.Clear();
        if (_pagedKVCache != null && _pagedSequenceId.HasValue)
        {
            try
            {
                _pagedKVCache.FreeSequence(_pagedSequenceId.Value);
            }
            catch (InvalidOperationException)
            {
                // Best-effort cleanup - sequence may already be freed.
            }

            // Re-allocate with the same ID if possible; otherwise allocate a new one.
            if (!TryAllocatePagedSequenceId(_pagedKVCache, _pagedSequenceId.Value, initialTokens: 0, out long allocated))
            {
                InferenceDiagnostics.RecordDecision(
                    area: "InferenceOptimizer",
                    feature: "PagedKVCache",
                    enabled: false,
                    reason: "ClearCacheAllocateSequenceFailed(OutOfMemoryOrExhausted)");

                // Safe fallback: disable paged inference mode on layers and keep session alive.
                if (_pagedAttentionLayers != null)
                {
                    foreach (var layer in _pagedAttentionLayers)
                    {
                        layer.InferenceMode = false;
                        layer.Kernel = null;
                        layer.ResetState();
                    }
                }

                _pagedSequenceId = null;
                return;
            }

            _pagedSequenceId = allocated;

            if (_pagedAttentionLayers != null && _pagedSequenceId.HasValue)
            {
                foreach (var layer in _pagedAttentionLayers)
                {
                    layer.SequenceId = _pagedSequenceId.Value;
                    layer.ResetState();
                    layer.InferenceMode = true;
                    layer.Kernel ??= _pagedKernel;
                }
            }
        }
    }

    /// <summary>
    /// The INT8 weight storage the last <see cref="OptimizeForInference"/> produced: how many layers hold INT8
    /// weights, the bytes those weights occupy (sbyte weights plus FP32 per-row scales and biases), and the bytes the
    /// same weights take in FP32. Walks registered sublayers too, since the quantization pass rewrites the attention
    /// and feed-forward layers inside composite blocks as well as top-level ones.
    /// </summary>
    /// <remarks>
    /// These totals cover the quantized weight storage only. Each quantized layer still holds the FP32 layer it was
    /// built from, and neither total counts that, so they are not the optimized model's memory footprint: the ratio
    /// of the two compares INT8 weight storage with FP32 weight storage, not process memory before and after.
    /// </remarks>
    private static (int Layers, long QuantizedBytes, long OriginalBytes) MeasureInt8Storage(NeuralNetworkBase<T> model)
    {
        int layers = 0;
        long quantized = 0, original = 0;
        var visited = new HashSet<ILayer<T>>();
        var pending = new Stack<ILayer<T>>(model.Layers);
        while (pending.Count > 0)
        {
            var layer = pending.Pop();
            if (!visited.Add(layer)) continue;

            (long Quantized, long Original)? bytes = layer switch
            {
                QuantizedDenseLayer d when d.QuantizationFormat == InferenceQuantizationMode.WeightOnlyInt8
                    => QuantizedLayerStats.GetBytes(d),
                QuantizedAttentionLayer a when a.QuantizationFormat == InferenceQuantizationMode.WeightOnlyInt8
                    => QuantizedLayerStats.GetBytes(a),
                _ => null
            };
            if (bytes is { } b)
            {
                layers++;
                quantized += b.Quantized;
                original += b.Original;
            }

            if (layer is LayerBase<T> composite)
                foreach (var sub in composite.GetSubLayers())
                    pending.Push(sub);
        }

        return (layers, quantized, original);
    }

    /// <summary>
    /// Gets statistics about the inference optimizer's state.
    /// </summary>
    /// <returns>Dictionary of statistics.</returns>
    public Dictionary<string, object> GetStatistics()
    {
        var stats = new Dictionary<string, object>
        {
            ["IsInitialized"] = _isInitialized,
            ["KVCacheEnabled"] = _config.EnableKVCache,
            ["SpeculativeDecodingEnabled"] = _config.SpeculativeDecoding.Enabled,
            ["BatchingEnabled"] = _config.EnableBatching,
            ["PagedKVCacheInitialized"] = _pagedKVCache != null,
            ["PagedAttentionLayerCount"] = _pagedAttentionLayers?.Count ?? 0,
            ["PagedAttentionWeightOnlyQuantizationEnabled"] = _pagedAttentionLayers?.Any(l => l.EnableWeightOnlyQuantization) ?? false,
            ["InferenceQuantizationMode"] = _config.InferenceQuantization.ToString(),
            ["PositionalEncoding"] = _config.PositionalEncoding.ToString(),
            ["Int8QuantizedLayerCount"] = _int8Storage.Layers,
            ["Int8QuantizedWeightBytes"] = _int8Storage.QuantizedBytes,
            ["Int8OriginalWeightBytes"] = _int8Storage.OriginalBytes
        };

        if (_kvCache != null)
        {
            foreach (var kvp in _kvCache.GetStatistics())
            {
                stats[$"KVCache_{kvp.Key}"] = kvp.Value;
            }
        }

        if (_speculativeDecoder != null)
        {
            stats["SpeculationDepth"] = _config.SpeculativeDecoding.SpeculationDepth;
            stats["DraftModel"] = _draftModel?.GetType().Name ?? "None";
        }

        return stats;
    }

    /// <summary>
    /// Gets the speculative decoder if enabled and created.
    /// </summary>
    public SpeculativeDecoder<T>? SpeculativeDecoder => _speculativeDecoder;

    /// <summary>
    /// Gets the draft model if speculative decoding is enabled.
    /// </summary>
    public IDraftModel<T>? DraftModel => _draftModel;

    /// <summary>
    /// Sets a custom draft model for speculative decoding.
    /// </summary>
    /// <param name="draftModel">The custom draft model implementation.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this method when you have your own draft model implementation.
    ///
    /// Use this when you want to replace the default NGram draft model with a more
    /// sophisticated model (this is what the builder's ConfigureSpeculativeDecoding flows in).
    ///
    /// Your custom draft model must implement IDraftModel&lt;T&gt; and provide:
    /// - Draft token generation
    /// - Probability estimation for speculative decoding verification
    ///
    /// Example:
    /// <code>
    /// var optimizer = new InferenceOptimizer&lt;float&gt;(config);
    /// optimizer.SetCustomDraftModel(myCustomDraftModel);
    /// optimizer.Initialize(mainModel);
    /// </code>
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when draftModel is null.</exception>
    public void SetCustomDraftModel(IDraftModel<T> draftModel)
    {
        Guard.NotNull(draftModel);
        _draftModel = draftModel;
    }

    /// <summary>
    /// Creates a speculative decoder with the given target forward function.
    /// </summary>
    /// <param name="targetForward">Function that runs the target model and returns probabilities.</param>
    /// <returns>The created SpeculativeDecoder, or null if speculative decoding is not enabled.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Call this to create the speculative decoder for text generation.
    ///
    /// The targetForward function should:
    /// - Take a Vector of token IDs (the full sequence so far)
    /// - Return a Matrix where targetForward[position, tokenId] = probability
    ///
    /// Example:
    /// <code>
    /// var decoder = optimizer.CreateSpeculativeDecoder(tokens => myModel.GetProbabilities(tokens));
    /// var result = decoder.Generate(inputTokens, maxNewTokens: 100, temperature);
    /// </code>
    /// </para>
    /// </remarks>
    public SpeculativeDecoder<T>? CreateSpeculativeDecoder(Func<Vector<int>, Matrix<T>> targetForward)
    {
        var spec = _config.SpeculativeDecoding;
        if (_draftModel == null || !spec.Enabled)
        {
            return null;
        }

        var speculativeConfig = new SpeculativeDecodingConfig<T>
        {
            NumDraftTokens = spec.SpeculationDepth,
            UseTreeSpeculation = spec.UseTreeSpeculation ||
                                spec.SpeculativeMethod == SpeculativeMethod.Medusa ||
                                spec.SpeculativeMethod == SpeculativeMethod.Eagle,
            AdaptiveDraftLength = spec.SpeculationPolicy == SpeculationPolicy.Auto,
            TreeBranchFactor = spec.SpeculativeMethod == SpeculativeMethod.Medusa ? 4 : 2,
            MaxTreeDepth = Math.Max(1, spec.SpeculationDepth),
            MinAcceptanceRate = MathHelper.GetNumericOperations<T>().FromDouble(0.5)
        };

        _speculativeDecoder = new SpeculativeDecoder<T>(_draftModel, targetForward, speculativeConfig);
        return _speculativeDecoder;
    }
    /// <summary>
    /// Copies a source layer's weights into the optimized layer replacing it, materializing the
    /// source first so the copy cannot silently be empty.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A lazily-initialized attention layer reports no parameters until its weights are allocated,
    /// and GetParameters() on one returns an EMPTY vector. Copying that into a freshly constructed
    /// replacement used to succeed quietly -- both sides were zero-length -- leaving the optimized
    /// model on the replacement's own random initialization rather than the weights it was meant to
    /// inherit. An inference optimization that silently discards the trained weights is worse than
    /// one that fails.
    /// </para>
    /// <para>
    /// TryDeclareShape is the oracle for this: layers whose weight shapes follow from their
    /// constructor arguments -- MultiHeadAttentionLayer's Q/K/V/O among them -- allocate on demand
    /// and then have real parameters to hand over.
    /// </para>
    /// </remarks>
    /// <summary>
    /// <see cref="CopyLayerParameters"/> for a KV-cache rewrite that may not represent its source: false (with a trace
    /// warning) when the parameter layouts disagree, so the caller keeps the uncached layer instead of failing.
    /// </summary>
    private static bool TryCopyLayerParameters(ILayer<T> source, ILayer<T> target)
    {
        try
        {
            CopyLayerParameters(source, target);
            return true;
        }
        catch (ArgumentException ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"InferenceOptimizer: {target.GetType().Name} cannot represent {source.GetType().Name} " +
                $"({ex.Message}); keeping the uncached layer.");
            return false;
        }
    }

    private static void CopyLayerParameters(ILayer<T> source, ILayer<T> target)
    {
        if (source is NeuralNetworks.Layers.LayerBase<T> sourceLayer)
        {
            try { sourceLayer.TryDeclareShape(); }
            catch { /* best-effort; the emptiness check below is the real guard */ }
        }

        Vector<T> parameters = source.GetParameters();
        if (parameters.Length == 0 && target.ParameterCount > 0)
        {
            // The source still has nothing to give: its weight shapes are not derivable without a
            // forward pass, which is the lazy-shape gap the auto-shapes work closes. Do not call
            // SetParameters with an empty vector -- the replacement's count no longer agrees with
            // it, so that now throws where it used to pass silently. Leaving the replacement on its
            // own initialization is what this code has always done in this case; it is recorded
            // here rather than hidden so the day shapes ARE known, this branch simply stops running.
            System.Diagnostics.Trace.TraceWarning(
                $"InferenceOptimizer: {source.GetType().Name} had no materialized parameters to " +
                $"transfer to {target.GetType().Name} (which expects {target.ParameterCount}). " +
                "The optimized layer keeps its own initialization.");
            return;
        }

        target.SetParameters(parameters);
    }
}
