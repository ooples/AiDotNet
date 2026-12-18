using AiDotNet.ActivationFunctions;
// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Attention;

/// <summary>
/// Memory-efficient attention layer for diffusion models using Flash Attention.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This attention layer runs Flash Attention at every sequence length, providing significant
/// memory and performance benefits for high-resolution image generation.
/// </para>
/// <para>
/// <b>For Beginners:</b> Attention in diffusion models is computationally expensive.
///
/// For a 512x512 image at 8x downsampling:
/// - Sequence length = (512/8)^2 = 4096 tokens
/// - Standard attention: 4096 x 4096 = 16 million attention weights!
///
/// This layer uses Flash Attention, which computes exact attention without materializing that matrix.
///
/// With <c>residualGroupNorm</c> the layer is a whole U-Net attention block (Ho et al. 2020):
/// GroupNorm, attention, then the input added back. Without it the layer is attention alone, for a caller
/// that adds its own normalization and residual.
///
/// Usage:
/// ```csharp
/// var attention = new DiffusionAttention&lt;float&gt;(
///     channels: 320,
///     numHeads: 8,
///     spatialSize: 64);
///
/// var input = Tensor&lt;float&gt;.CreateRandom(1, 320, 64, 64);   // [batch, channels, h, w]
/// var output = attention.Forward(input);
/// ```
/// </para>
/// </remarks>
// Shape-preserving at rank 3. The forward branches on rank - `isImageFormat = Shape.Length == 4`
// selects [B,C,H,W], otherwise [B,S,D] - and ONLY the rank-3 sequence form was probed, so only that
// is declared. The rank-4 image form is deliberately left undeclared rather than assumed.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class DiffusionAttention<T> : LayerBase<T>, IShapeContract
{
    /// <summary>
    /// Number of channels.
    /// </summary>
    private readonly int _channels;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private readonly int _numHeads;

    /// <summary>
    /// Dimension per head.
    /// </summary>
    private readonly int _headDim;

    /// <summary>
    /// Spatial size (height/width).
    /// </summary>
    private readonly int _spatialSize;

    /// <summary>
    /// The GroupNorm in front of the attention when the layer is a residual block; null when it is attention alone.
    /// </summary>
    /// <remarks>
    /// Declared before the attention so the parameters keep the reference order: norm, then q, k, v, proj_out.
    /// </remarks>
    private readonly GroupNormalizationLayer<T>? _norm;

    /// <summary>
    /// The attention every input runs through, at any sequence length.
    /// </summary>
    /// <remarks>
    /// There used to be a second, standard attention for sequences shorter than a threshold. It had its own
    /// weights, so the layer computed a different function with untrained weights on one side of the threshold,
    /// and the unused set still counted as parameters and took optimizer steps: 262,400 per 256-channel block,
    /// 1,312,000 in DDPM's CIFAR-10 U-Net. Flash attention is exact attention and reads the sequence length from
    /// its input, so one set serves every length.
    /// </remarks>
    private readonly FlashAttentionLayer<T> _flashAttention;

    /// <summary>
    /// Flash Attention configuration.
    /// </summary>
    private readonly FlashAttentionConfig _flashConfig;

    /// <summary>
    /// Whether this layer supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the number of channels.
    /// </summary>
    public int Channels => _channels;

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Gets whether Flash Attention is enabled.
    /// </summary>
    public bool FlashAttentionEnabled => _flashConfig != null;

    /// <summary>Construction state: the 'useCausalMask' the layer was built with.</summary>
    private readonly bool _useCausalMask;

    /// <summary>Construction state: the 'residualGroupNorm' the layer was built with.</summary>
    private readonly bool _residualGroupNorm;

    /// <summary>
    /// Initializes a new diffusion attention layer.
    /// </summary>
    /// <param name="channels">Number of input/output channels.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="spatialSize">Spatial size (height = width) of input feature maps.</param>
    /// <param name="useCausalMask">Whether to use causal masking (default: false for images).</param>
    /// <param name="residualGroupNorm">
    /// Whether the layer is a whole residual attention block: GroupNorm(32) before the attention and the input
    /// added to its output, with the output projection starting at zero so the block starts as the identity.
    /// This is the U-Net attention block of Ho et al. (2020) and Stable Diffusion. Takes [B, C, H, W] input.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Configuration tips:
    ///
    /// - channels: Should match your UNet block channels (e.g., 320, 640, 1280)
    /// - numHeads: 8 is typical; channels must be divisible by numHeads
    /// - spatialSize: 64 for 512px images at 8x downsampling
    /// </para>
    /// </remarks>
    public DiffusionAttention(
        int channels,
        int numHeads = 8,
        int spatialSize = 64,
        bool useCausalMask = false,
        bool residualGroupNorm = false)
        : base(
            CalculateInputShape(channels, spatialSize),
            CalculateOutputShape(channels, spatialSize))
    {
        _useCausalMask = useCausalMask;
        _residualGroupNorm = residualGroupNorm;
        if (channels <= 0)
            throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be positive.");
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads), "Number of heads must be positive.");
        if (channels % numHeads != 0)
            throw new ArgumentException($"Channels ({channels}) must be divisible by numHeads ({numHeads}).");

        _channels = channels;
        _numHeads = numHeads;
        _headDim = channels / numHeads;
        _spatialSize = spatialSize;

        int sequenceLength = spatialSize * spatialSize;

        // Configure Flash Attention for memory efficiency
        _flashConfig = new FlashAttentionConfig
        {
            UseCausalMask = useCausalMask,
            BlockSizeQ = 64,  // Optimal for most GPUs
            BlockSizeKV = 64,
            RecomputeInBackward = true,  // Memory-efficient backward pass
            ReturnAttentionWeights = false,  // Don't materialize full attention matrix
            Precision = FlashAttentionPrecision.Float32
        };

        // Create Flash Attention layer
        _flashAttention = new FlashAttentionLayer<T>(
            sequenceLength: sequenceLength,
            embeddingDimension: channels,
            headCount: numHeads,
            config: _flashConfig);

        if (residualGroupNorm)
        {
            _norm = new GroupNormalizationLayer<T>(NoisePredictors.DiffusionResBlock<T>.ComputeNumGroups(channels, 32), channels, 1e-5);
            _flashAttention.ZeroInitializeOutputProjection = true;
        }
    }

    private static int[] CalculateInputShape(int channels, int spatialSize)
    {
        return new[] { 1, spatialSize * spatialSize, channels };
    }

    private static int[] CalculateOutputShape(int channels, int spatialSize)
    {
        return new[] { 1, spatialSize * spatialSize, channels };
    }

    /// <summary>
    /// Performs the forward pass through the attention layer.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, channels, height, width].</param>
    /// <returns>Output tensor of the same shape.</returns>
    /// <remarks>
    /// <para>
    /// The input is reshaped from image format [B, C, H, W] to sequence format [B, H*W, C]
    /// for attention computation, then reshaped back to image format.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Determine if input is image format [B, C, H, W] or sequence format [B, S, D]
        bool isImageFormat = input.Shape.Length == 4;
        int batchSize, sequenceLength, channels;
        Tensor<T> x;

        if (_norm is not null && !isImageFormat)
        {
            throw new ArgumentException(
                $"A residual GroupNorm attention block takes [batch, channels, height, width]; got rank {input.Shape.Length}.",
                nameof(input));
        }

        if (isImageFormat)
        {
            batchSize = input.Shape[0];
            channels = input.Shape[1];
            int height = input.Shape[2];
            int width = input.Shape[3];
            sequenceLength = height * width;

            // Reshape [B, C, H, W] -> [B, H*W, C]. Every shape op must go
            // through Engine so the gradient tape records the transformation —
            // direct Tensor<T>.Transpose / .Reshape bypass the tape and break
            // gradient flow through the attention block.
            var normalized = _norm is not null ? _norm.Forward(input) : input;
            var permuted = Engine.TensorPermute(normalized, new[] { 0, 2, 3, 1 });
            x = Engine.Reshape(permuted, new[] { batchSize, sequenceLength, channels });
        }
        else
        {
            batchSize = input.Shape[0];
            sequenceLength = input.Shape[1];
            channels = input.Shape[2];
            x = input;
        }

        var output = _flashAttention.Forward(x);

        // Reshape back to image format if needed — via Engine for tape recording.
        if (isImageFormat)
        {
            int height = input.Shape[2];
            int width = input.Shape[3];
            var reshaped = Engine.Reshape(output, new[] { batchSize, height, width, channels });
            output = Engine.TensorPermute(reshaped, new[] { 0, 3, 1, 2 });
        }

        return _norm is not null ? Engine.TensorAdd(input, output) : output;
    }

    /// <summary>
    /// Propagates eval/training mode to the nested Flash / standard attention sublayers.
    /// Without this override the private sublayers never see model.SetTrainingMode(false),
    /// keeping their internal Dense projections on the allocating tape/training Forward
    /// branch during inference instead of the GPU-resident inference fast path.
    /// </summary>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _norm?.SetTrainingMode(isTraining);
        _flashAttention.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Updates parameters using computed gradients.
    /// </summary>
    public override void UpdateParameters(T learningRate)
    {
        _norm?.UpdateParameters(learningRate);
        _flashAttention.UpdateParameters(learningRate);
    }

    /// <summary>
    /// Resets the layer's internal state.
    /// </summary>
    public override void ResetState()
    {
        _norm?.ResetState();
        _flashAttention.ResetState();
    }


    /// <summary>
    /// Gets diagnostic information about the layer.
    /// </summary>
    public override Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = base.GetDiagnostics();
        diagnostics["Channels"] = _channels.ToString();
        diagnostics["NumHeads"] = _numHeads.ToString();
        diagnostics["HeadDim"] = _headDim.ToString();
        diagnostics["SpatialSize"] = _spatialSize.ToString();
        return diagnostics;
    }
}

/// <summary>
/// Cross-attention layer for diffusion models with Flash Attention optimization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Cross-attention allows the model to attend to conditioning information (like text embeddings)
/// when generating images. This is how text-to-image models like Stable Diffusion work.
/// </para>
/// <para>
/// <b>For Beginners:</b> Cross-attention is how the model "looks at" text while generating images.
///
/// - Query (Q): Comes from the image features
/// - Key (K) and Value (V): Come from text embeddings
/// - Output: Image features enriched with text information
///
/// This enables the model to generate images that match the text description.
/// </para>
/// </remarks>
// SHAPE-PRESERVING on BOTH forms its own forward branches on, read off ForwardWithContext:
//
//   rank 4 - `isImageFormat` branch: permute [B,C,H,W] -> [B,H,W,C], flatten to [B, H*W, C], attend,
//            then reshape back to [B,H,W,C] and permute to [B,C,H,W]. The trailing reshape only has
//            enough elements if attention kept the feature width, which it does.
//   rank 3 - the else branch passes the tensor to _crossAttention untouched.
//
// The identity on the feature axis is the nested CrossAttentionLayer's, not an assumption: it is
// declared `[-1, queryDim] -> [-1, queryDim]` with `[LayerProperty(ChangesShape = false)]`, so both
// the sequence length and the width survive. Axis roles are therefore identical on both sides at
// both ranks and OutputAxesFor is generated as Same throughout.
//
// The context tensor is deliberately absent from this contract. It is a second input, and the output
// borrows nothing from its shape - contextDim is consumed inside the attention's key/value
// projections and never reaches the result.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Already-flattened token form: [batch, sequence, queryDim].")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input,
    Note = "Image form: flattened to H*W tokens internally and restored before returning.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class DiffusionCrossAttention<T> : LayerBase<T>, IShapeContract
{
    /// <summary>
    /// Query dimension (spatial channels).
    /// </summary>
    private readonly int _queryDim;

    /// <summary>
    /// Context dimension (text embedding dimension).
    /// </summary>
    private readonly int _contextDim;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private readonly int _numHeads;

    /// <summary>
    /// Spatial size (height/width).
    /// </summary>
    private readonly int _spatialSize;

    // The Transformer2DModel parts (null when the layer is attention alone), declared in diffusers' parameter
    // order: norm, proj_in, transformer_blocks.0.{norm1, attn1, norm2, attn2, norm3, ff}, proj_out.

    /// <summary>The GroupNorm (32 groups, eps 1e-6) in front of the block.</summary>
    private readonly GroupNormalizationLayer<T>? _groupNorm;

    /// <summary>proj_in: the linear map into the tokens.</summary>
    private readonly DenseLayer<T>? _projIn;

    /// <summary>norm1: the LayerNorm before the self-attention.</summary>
    private readonly LayerNormalizationLayer<T>? _norm1;

    /// <summary>attn1: the self-attention.</summary>
    private readonly CrossAttentionLayer<T>? _selfAttention;

    /// <summary>norm2: the LayerNorm before the cross-attention.</summary>
    private readonly LayerNormalizationLayer<T>? _norm2;

    /// <summary>
    /// Cross-attention layer (attn2 of the transformer block).
    /// </summary>
    private readonly CrossAttentionLayer<T> _crossAttention;

    /// <summary>norm3: the LayerNorm before the feed-forward.</summary>
    private readonly LayerNormalizationLayer<T>? _norm3;

    /// <summary>ff.net.0.proj: the GEGLU projection to twice the 4x hidden width.</summary>
    private readonly DenseLayer<T>? _feedForwardIn;

    /// <summary>ff.net.2: the projection back from the 4x hidden width.</summary>
    private readonly DenseLayer<T>? _feedForwardOut;

    /// <summary>proj_out: the linear map out of the tokens.</summary>
    private readonly DenseLayer<T>? _projOut;

    /// <summary>Construction state: the 'transformerBlock' the layer was built with.</summary>
    private readonly bool _transformerBlock;

    /// <summary>Whether the layer is a whole Transformer2DModel block (which also runs without a context).</summary>
    internal bool IsTransformerBlock => _transformerBlock;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the query dimension.
    /// </summary>
    public int QueryDim => _queryDim;

    /// <summary>
    /// Gets the context dimension.
    /// </summary>
    public int ContextDim => _contextDim;

    /// <summary>
    /// Initializes a new diffusion cross-attention layer (the cross-attention alone, without the transformer block).
    /// </summary>
    /// <param name="queryDim">Dimension of query (spatial channels).</param>
    /// <param name="contextDim">Dimension of context (text embedding).</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="spatialSize">Spatial size of input feature maps.</param>
    public DiffusionCrossAttention(
        int queryDim,
        int contextDim,
        int numHeads,
        int spatialSize)
        : this(queryDim, contextDim, numHeads, spatialSize, transformerBlock: false)
    {
    }

    /// <summary>
    /// Initializes a new diffusion cross-attention layer.
    /// </summary>
    /// <param name="queryDim">Dimension of query (spatial channels).</param>
    /// <param name="contextDim">Dimension of context (text embedding).</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="spatialSize">Spatial size of input feature maps.</param>
    /// <param name="transformerBlock">
    /// Whether the layer is a whole diffusers <c>Transformer2DModel</c> (one layer, linear projections), the
    /// Stable Diffusion U-Net attention block: GroupNorm(32, eps 1e-6), proj_in, a <c>BasicTransformerBlock</c>
    /// (x + attn1(norm1(x)); x + attn2(norm2(x), context); x + GEGLU feed-forward(norm3(x)), LayerNorms eps
    /// 1e-5, feed-forward width 4x), proj_out, and the input added back. Takes [B, C, H, W]. Without a context the
    /// cross-attention step is skipped. Without this flag the layer is the cross-attention alone, for a caller that
    /// adds its own normalization and residual.
    /// </param>
    public DiffusionCrossAttention(
        int queryDim,
        int contextDim,
        int numHeads = 8,
        int spatialSize = 64,
        bool transformerBlock = false)
        : base(
            new[] { 1, spatialSize * spatialSize, queryDim },
            new[] { 1, spatialSize * spatialSize, queryDim })
    {
        if (queryDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(queryDim), "Query dimension must be positive.");
        if (contextDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(contextDim), "Context dimension must be positive.");

        _queryDim = queryDim;
        _contextDim = contextDim;
        _numHeads = numHeads;
        _spatialSize = spatialSize;

        int sequenceLength = spatialSize * spatialSize;

        _transformerBlock = transformerBlock;
        if (transformerBlock)
        {
            var identity = (IActivationFunction<T>)new IdentityActivation<T>();
            _groupNorm = new GroupNormalizationLayer<T>(
                NoisePredictors.DiffusionResBlock<T>.ComputeNumGroups(queryDim, 32), queryDim, 1e-6);
            _projIn = new DenseLayer<T>(queryDim, identity);
            _norm1 = new LayerNormalizationLayer<T>(queryDim, 1e-5);
            _selfAttention = new CrossAttentionLayer<T>(
                queryDim: queryDim, contextDim: queryDim, headCount: numHeads, sequenceLength: sequenceLength);
            _norm2 = new LayerNormalizationLayer<T>(queryDim, 1e-5);
            _norm3 = new LayerNormalizationLayer<T>(queryDim, 1e-5);
            _feedForwardIn = new DenseLayer<T>(queryDim * 8, identity);
            _feedForwardOut = new DenseLayer<T>(queryDim, identity);
            _projOut = new DenseLayer<T>(queryDim, identity);

            // The block is not sequential (GEGLU halves the feed-forward width before _feedForwardOut), so the
            // sequential shape walk cannot infer these widths. Declare them now, without allocating weights, so
            // the parameter layout is fixed before the first forward pass and checkpoints round-trip.
            _projIn.ResolveShapesOnly(new[] { queryDim });
            _feedForwardIn.ResolveShapesOnly(new[] { queryDim });
            _feedForwardOut.ResolveShapesOnly(new[] { queryDim * 4 });
            _projOut.ResolveShapesOnly(new[] { queryDim });
        }

        _crossAttention = new CrossAttentionLayer<T>(
            queryDim: queryDim,
            contextDim: contextDim,
            headCount: numHeads,
            sequenceLength: sequenceLength);
    }

    /// <summary>
    /// Performs the forward pass through cross-attention.
    /// </summary>
    /// <param name="input">Input tensor (query) of shape [batch, channels, height, width].</param>
    /// <returns>Output tensor of the same shape.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // This version uses null context - use ForwardWithContext for actual cross-attention
        return ForwardWithContext(input, null);
    }

    /// <summary>
    /// Performs the forward pass with context (conditioning).
    /// </summary>
    /// <param name="input">Input tensor (query) of shape [batch, channels, height, width].</param>
    /// <param name="context">Context tensor (key/value) of shape [batch, contextLen, contextDim].</param>
    /// <returns>Output tensor of the same shape as input.</returns>
    public Tensor<T> ForwardWithContext(Tensor<T> input, Tensor<T>? context)
    {
        if (_transformerBlock)
            return ForwardTransformerBlock(input, context);

        bool isImageFormat = input.Shape.Length == 4;
        int batchSize, sequenceLength, channels;
        Tensor<T> x;

        if (isImageFormat)
        {
            batchSize = input.Shape[0];
            channels = input.Shape[1];
            int height = input.Shape[2];
            int width = input.Shape[3];
            sequenceLength = height * width;

            // Shape ops via Engine so the gradient tape records them.
            var permuted = Engine.TensorPermute(input, new[] { 0, 2, 3, 1 });
            x = Engine.Reshape(permuted, new[] { batchSize, sequenceLength, channels });
        }
        else
        {
            batchSize = input.Shape[0];
            sequenceLength = input.Shape[1];
            channels = input.Shape[2];
            x = input;
        }

        // Perform cross-attention
        Tensor<T> output;
        if (context != null)
        {
            output = _crossAttention.Forward(x, context);
        }
        else
        {
            // Self-attention fallback when no context
            output = _crossAttention.Forward(x, x);
        }

        if (isImageFormat)
        {
            int height = input.Shape[2];
            int width = input.Shape[3];
            var reshaped = Engine.Reshape(output, new[] { batchSize, height, width, channels });
            output = Engine.TensorPermute(reshaped, new[] { 0, 3, 1, 2 });
        }

        return output;
    }

    /// <summary>
    /// diffusers' <c>Transformer2DModel</c> forward (one <c>BasicTransformerBlock</c>, linear projections).
    /// </summary>
    private Tensor<T> ForwardTransformerBlock(Tensor<T> input, Tensor<T>? context)
    {
        if (_groupNorm is null || _projIn is null || _norm1 is null || _selfAttention is null || _norm2 is null
            || _norm3 is null || _feedForwardIn is null || _feedForwardOut is null || _projOut is null)
            throw new InvalidOperationException("The transformer block's layers are not initialized.");
        if (input.Shape.Length != 4)
            throw new ArgumentException(
                $"A transformer attention block takes [batch, channels, height, width]; got rank {input.Shape.Length}.",
                nameof(input));

        int batch = input.Shape[0], channels = input.Shape[1], height = input.Shape[2], width = input.Shape[3];
        var normalized = _groupNorm.Forward(input);
        var tokens = Engine.Reshape(Engine.TensorPermute(normalized, new[] { 0, 2, 3, 1 }),
            new[] { batch, height * width, channels });
        var x = _projIn.Forward(tokens);

        var selfQuery = _norm1.Forward(x);
        x = Engine.TensorAdd(x, _selfAttention.Forward(selfQuery, selfQuery));
        if (context is not null)
            x = Engine.TensorAdd(x, _crossAttention.Forward(_norm2.Forward(x), context));

        // GEGLU (diffusers GEGLU): the first half times the exact GELU of the second.
        var projected = _feedForwardIn.Forward(_norm3.Forward(x));
        int hidden = projected.Shape[2] / 2;
        var gated = Engine.TensorMultiply(Engine.TensorNarrow(projected, 2, 0, hidden),
            AiDotNet.Helpers.ActivationHelper.ExactGelu(Engine.TensorNarrow(projected, 2, hidden, hidden), Engine));
        x = Engine.TensorAdd(x, _feedForwardOut.Forward(gated));

        var image = Engine.TensorPermute(Engine.Reshape(_projOut.Forward(x), new[] { batch, height, width, channels }),
            new[] { 0, 3, 1, 2 });
        return Engine.TensorAdd(image, input);
    }

    /// <summary>
    /// Propagates eval/training mode to the nested cross-attention sublayer so inference
    /// uses the GPU-resident fast path rather than the allocating tape/training branch.
    /// </summary>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _groupNorm?.SetTrainingMode(isTraining);
        _projIn?.SetTrainingMode(isTraining);
        _norm1?.SetTrainingMode(isTraining);
        _selfAttention?.SetTrainingMode(isTraining);
        _norm2?.SetTrainingMode(isTraining);
        _crossAttention.SetTrainingMode(isTraining);
        _norm3?.SetTrainingMode(isTraining);
        _feedForwardIn?.SetTrainingMode(isTraining);
        _feedForwardOut?.SetTrainingMode(isTraining);
        _projOut?.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Updates parameters.
    /// </summary>
    public override void UpdateParameters(T learningRate)
    {
        _groupNorm?.UpdateParameters(learningRate);
        _projIn?.UpdateParameters(learningRate);
        _norm1?.UpdateParameters(learningRate);
        _selfAttention?.UpdateParameters(learningRate);
        _norm2?.UpdateParameters(learningRate);
        _crossAttention.UpdateParameters(learningRate);
        _norm3?.UpdateParameters(learningRate);
        _feedForwardIn?.UpdateParameters(learningRate);
        _feedForwardOut?.UpdateParameters(learningRate);
        _projOut?.UpdateParameters(learningRate);
    }

    /// <summary>
    /// Resets the layer's internal state.
    /// </summary>
    public override void ResetState()
    {
        _groupNorm?.ResetState();
        _projIn?.ResetState();
        _norm1?.ResetState();
        _selfAttention?.ResetState();
        _norm2?.ResetState();
        _crossAttention.ResetState();
        _norm3?.ResetState();
        _feedForwardIn?.ResetState();
        _feedForwardOut?.ResetState();
        _projOut?.ResetState();
    }


}
