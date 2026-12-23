using System.Collections.Generic;
// AiDotNet.Attributes is REQUIRED for [TensorLayout] to bind to the right type: two other Tensors
// namespaces declare a TensorLayout, and without this using the attribute silently resolves to one
// of those and the contract is never seen.
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// Base class for vision-language neural networks that can operate in both ONNX inference and native training modes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This class extends <see cref="NeuralNetworkBase{T}"/> to provide vision-language-specific functionality
/// while maintaining full integration with the AiDotNet neural network infrastructure.
/// </para>
/// <para>
/// <b>For Beginners:</b> Vision-language models process both images and text together. This base class provides:
///
/// - Support for pre-trained ONNX models (fast inference with existing models)
/// - Full training capability from scratch (like other neural networks)
/// - Image preprocessing utilities (normalization, resizing)
/// - Dual-encoder architecture support (separate image and text encoders)
///
/// You can use this class in two ways:
/// 1. Load a pre-trained ONNX model for quick inference
/// 2. Build and train a new model from scratch
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input,
    Note = "An image batch. ImageChannels x ImageSize x ImageSize is the declared per-sample shape, "
         + "though probing showed the spatial axes are free rather than pinned to ImageSize.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output,
    Note = "The pooled joint-embedding law: one EmbeddingDim-wide vector per sample. Two other "
         + "measured laws exist in this family - see PatchTokenContract and TrailingFeatureContract.")]
public abstract partial class VisionLanguageModelBase<T> : NeuralNetworkBase<T>, IShapeContract
{
    /// <summary>
    /// The family's default output law: one pooled <see cref="EmbeddingDim"/>-wide embedding per sample.
    /// </summary>
    /// <remarks>
    /// <para>
    /// MEASURED, not assumed. Probing this family found THREE distinct output laws, so a single
    /// declaration for all of it would have been wrong - which is exactly why this is virtual:
    /// </para>
    /// <list type="bullet">
    /// <item><description><b>Pooled</b> (this default) - ALIGN: <c>[1,3,8,8] -&gt; [1,640]</c>, and 640
    /// is its EmbeddingDim. The classic dual-encoder law.</description></item>
    /// <item><description><b>Patch tokens</b> - BiomedCLIP and CLIPA: <c>[1,3,8,8] -&gt; [1,64,512]</c>
    /// but <c>[1,3,12,8] -&gt; [1,96,512]</c>. That middle axis is the PRODUCT of the two spatial axes,
    /// not a constant - see <see cref="PatchTokenContract"/>.</description></item>
    /// <item><description><b>Trailing feature</b> - BASIC: <c>[1,3,8,8] -&gt; [1,3,8,1024]</c>. Every
    /// input axis is carried and only the LAST is replaced - see
    /// <see cref="TrailingFeatureContract"/>.</description></item>
    /// </list>
    /// <para>
    /// NONE of the three is the default, and that is the measurement talking. Two of the first FOUR
    /// models probed did not follow the pooled law, so defaulting to it would attach a wrong contract
    /// to an unknown fraction of 170 models. The conformance sweep that would settle the rest cannot
    /// finish: these are LLaVA-scale networks, and a full-family pass exceeded thirty minutes without
    /// reporting a single model. Declaring an unverified family law here to look complete is exactly
    /// the mistake that put a /32 stride on ten segmentation models that did not have it.
    /// </para>
    /// <para>
    /// So this declines, each MEASURED model states its own law in one line, and the remaining backlog
    /// stays visible in the sweep instead of being hidden behind a confident default.
    /// </para>
    /// </remarks>
    [ShapeContractUnavailable(
        "Vision-language models have several measured output laws, so an unmeasured derived model must decline rather than inherit a guessed family default.")]
    public virtual IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <summary>The pooled law: <c>[Batch, EmbeddingDim]</c>, whatever the input rank above 1.</summary>
    protected IReadOnlyList<OutputAxisContract>? PooledEmbeddingContract(int inputRank)
    {
        if (inputRank < 2 || EmbeddingDim <= 0) return null;
        return
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(EmbeddingDim)),
        ];
    }

    // The other two laws probing found are deliberately NOT offered as helpers, because the sweep
    // refuted the versions of them that seemed to fit:
    //
    //   PATCH TOKENS - BiomedCLIP and CLIPA looked like [Batch, Product(Height,Width), EmbeddingDim]
    //   from [1,3,8,8] -> [1,64,512] and [1,3,12,8] -> [1,96,512]. At extent 64 the real answer was
    //   [1,256,512], not [1,4096,768]: the token axis is a patch grid that does not track H*W, and the
    //   width is not EmbeddingDim.
    //
    //   TRAILING FEATURE - BASIC looked like [..., EmbeddingDim] from [1,3,8,8] -> [1,3,8,1024]. At
    //   extent 64 EmbeddingDim had moved to 1536 while the output width stayed 1024, so the two were
    //   never the same quantity.
    //
    // Leaving those as protected helpers would hand the next author a ready-made wrong answer with a
    // reassuring name. They come back when the real quantities are traced, not before.

    /// <summary>
    /// Gets the expected input image size (height = width in pixels).
    /// </summary>
    public int ImageSize { get; protected set; } = 224;

    /// <summary>
    /// Gets the number of image channels expected (typically 3 for RGB).
    /// </summary>
    public int ImageChannels { get; protected set; } = 3;

    /// <summary>
    /// Gets the embedding dimensionality for this model.
    /// </summary>
    public int EmbeddingDim { get; protected set; } = 512;

    /// <summary>
    /// The vocabulary size of the learned prompt-token embedding, or 0 for a model that does not fuse a text prompt
    /// with its visual tokens. A model that calls <see cref="FusePromptTokens"/> sets it in its constructor.
    /// </summary>
    /// <remarks>
    /// The embedding table is <c>[PromptVocabularySize, EmbeddingDim]</c>. It is part of the native model's
    /// parameters (training, <c>GetParameters</c>, checkpoints and clones), not a fixed function of the token ids.
    /// </remarks>
    private protected int PromptVocabularySize { get; set; }

    private EmbeddingLayer<T>? _promptEmbedding;

    /// <summary>
    /// The learned prompt-token embedding, created on first use (after the constructor has set
    /// <see cref="PromptVocabularySize"/> and <see cref="EmbeddingDim"/>); null for a model without prompt fusion or
    /// in ONNX mode, where the weights belong to the loaded graph.
    /// </summary>
    private EmbeddingLayer<T>? PromptEmbedding
    {
        get
        {
            if (PromptVocabularySize <= 0 || EmbeddingDim <= 0 || IsOnnxMode)
                return null;
            // Built after the constructor, so it takes its seed from the model's own sequence; otherwise it would differ
            // between two models with the same seed.
            if (_promptEmbedding is null)
            {
                BuildFromConstructionSequence(
                    "prompt-embedding",
                    () => _promptEmbedding = new EmbeddingLayer<T>(PromptVocabularySize, EmbeddingDim));
            }

            return _promptEmbedding;
        }
    }

    /// <summary>
    /// Joins a prompt to the visual token sequence as the decoder's input: each prompt token id goes through the
    /// learned prompt embedding to an <see cref="EmbeddingDim"/>-wide vector, and the text tokens follow the visual
    /// tokens along the sequence axis (the visual stream's second-to-last axis; leading axes are batch axes the
    /// prompt is shared across).
    /// </summary>
    /// <param name="visualTokens">The encoder's output, <c>[..., tokens, EmbeddingDim]</c>; a rank-1
    /// <c>[EmbeddingDim]</c> vector is one token.</param>
    /// <param name="promptTokenIds">The prompt's token ids, read flattened.</param>
    /// <returns><c>[..., tokens + promptLength, EmbeddingDim]</c>; the visual tokens unchanged for an empty
    /// prompt.</returns>
    /// <exception cref="InvalidOperationException">The model declared no prompt vocabulary, or the visual width is not
    /// <see cref="EmbeddingDim"/>.</exception>
    private protected Tensor<T> FusePromptTokens(Tensor<T> visualTokens, Tensor<T> promptTokenIds)
    {
        if (visualTokens is null) throw new ArgumentNullException(nameof(visualTokens));
        if (promptTokenIds is null) throw new ArgumentNullException(nameof(promptTokenIds));
        if (promptTokenIds.Length == 0)
            return visualTokens;
        var embedding = PromptEmbedding ?? throw new InvalidOperationException(
            $"{GetType().Name} has no prompt embedding: set PromptVocabularySize in its constructor (native mode).");

        var visual = visualTokens.Rank == 1 ? visualTokens.Reshape([1, visualTokens.Length]) : visualTokens;
        int width = visual.Shape[visual.Rank - 1];
        if (width != EmbeddingDim)
            throw new InvalidOperationException(
                $"{GetType().Name}'s visual tokens are {width} wide, but its prompt embedding is {EmbeddingDim} wide "
                + "(EmbeddingDim); the two streams cannot share the decoder's sequence.");

        int promptLength = promptTokenIds.Length;
        var text = embedding.Forward(promptTokenIds.Reshape([promptLength]));   // [promptLength, EmbeddingDim]
        return AppendSequenceTokens(visual, text);
    }

    /// <summary>
    /// The decoder's input from a visual stream and an optional prompt: the visual values as
    /// <see cref="EmbeddingDim"/>-wide tokens (<see cref="AsDecoderTokens"/>) followed by the embedded prompt
    /// (<see cref="FusePromptTokens"/>). In ONNX mode the graph owns the whole model, so the visual stream is
    /// returned as it is.
    /// </summary>
    /// <param name="visual">The visual features: a token sequence, or values pooled to a flat vector.</param>
    /// <param name="promptTokenIds">The prompt's token ids, or null for none.</param>
    /// <returns>The <c>[..., tokens, EmbeddingDim]</c> decoder input.</returns>
    private protected Tensor<T> VisualDecoderSequence(Tensor<T> visual, Tensor<T>? promptTokenIds)
    {
        if (visual is null) throw new ArgumentNullException(nameof(visual));
        if (IsOnnxMode)
            return visual;
        var tokens = AsDecoderTokens(visual);
        return promptTokenIds is null ? tokens : FusePromptTokens(tokens, promptTokenIds);
    }

    /// <summary>
    /// Visual values as a token sequence of the decoder's width: a <c>[..., tokens, EmbeddingDim]</c> sequence as it
    /// is; anything else (a pooled or flattened feature vector) read flattened as consecutive
    /// <see cref="EmbeddingDim"/>-wide tokens, the last zero-padded. The decoder's attention needs a token axis; a
    /// flattened <c>[tokens * EmbeddingDim]</c> vector regroups into exactly its tokens.
    /// </summary>
    /// <param name="visual">The visual values.</param>
    /// <returns>A <c>[..., tokens, EmbeddingDim]</c> sequence.</returns>
    private protected Tensor<T> AsDecoderTokens(Tensor<T> visual)
    {
        if (visual is null) throw new ArgumentNullException(nameof(visual));
        int width = EmbeddingDim;
        if (width <= 0)
            throw new InvalidOperationException($"{GetType().Name} has no decoder width (EmbeddingDim {width}).");
        if (visual.Rank >= 2 && visual.Shape[visual.Rank - 1] == width)
            return visual;
        int count = Math.Max(1, (visual.Length + width - 1) / width);
        return FitLength(visual, count * width).Reshape([count, width]);
    }

    /// <summary>
    /// Appends <paramref name="tokens"/> after a token sequence along its sequence axis (the second-to-last), sharing
    /// them across any leading batch axes.
    /// </summary>
    /// <param name="sequence">The sequence, <c>[..., length, width]</c>; a rank-1 <c>[width]</c> vector is one
    /// token.</param>
    /// <param name="tokens">The tokens to append, <c>[count, width]</c>; a rank-1 <c>[width]</c> vector is one
    /// token.</param>
    /// <returns><c>[..., length + count, width]</c>.</returns>
    /// <exception cref="ArgumentException">The widths differ.</exception>
    private protected Tensor<T> AppendSequenceTokens(Tensor<T> sequence, Tensor<T> tokens)
    {
        if (sequence is null) throw new ArgumentNullException(nameof(sequence));
        if (tokens is null) throw new ArgumentNullException(nameof(tokens));
        var seq = sequence.Rank == 1 ? sequence.Reshape([1, sequence.Length]) : sequence;
        var add = tokens.Rank == 1 ? tokens.Reshape([1, tokens.Length]) : tokens;
        if (add.Rank != 2)
            throw new ArgumentException($"Tokens to append must be [count, width], not rank {add.Rank}.", nameof(tokens));
        int width = seq.Shape[seq.Rank - 1];
        if (add.Shape[1] != width)
            throw new ArgumentException(
                $"The tokens are {add.Shape[1]} wide, but the sequence is {width} wide.", nameof(tokens));
        int count = add.Shape[0];
        if (seq.Rank > 2)
        {
            var fullShape = new int[seq.Rank];
            var viewShape = new int[seq.Rank];
            for (int axis = 0; axis < seq.Rank - 2; axis++)
            {
                fullShape[axis] = seq.Shape[axis];
                viewShape[axis] = 1;
            }
            fullShape[seq.Rank - 2] = viewShape[seq.Rank - 2] = count;
            fullShape[seq.Rank - 1] = viewShape[seq.Rank - 1] = width;
            add = Engine.TensorBroadcastTo(add.Reshape(viewShape), fullShape);
        }
        return Engine.TensorConcatenate([seq, add], seq.Rank - 2);
    }

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        IsOnnxMode ? OnnxTrainingUnavailableReason : base.TrainingUnavailableReason;

    /// <summary>
    /// Gets whether this model is running in ONNX inference mode.
    /// </summary>
    public bool IsOnnxMode =>
        OnnxImageEncoder is not null || OnnxTextEncoder is not null || OnnxModel is not null;

    /// <summary>
    /// Gets or sets the ONNX image encoder model (for dual-encoder architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxImageEncoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX text encoder model (for dual-encoder architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxTextEncoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX model (for single-model architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxModel { get; set; }

    /// <summary>
    /// Initializes a new instance of the VisionLanguageModelBase class.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="lossFunction">The loss function to use. If null, a default MSE loss is used.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for gradient clipping.</param>
    protected VisionLanguageModelBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0
    )
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm) { }

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    public override bool SupportsTraining => !IsOnnxMode;

    /// <summary>
    /// Preprocesses a raw image tensor for model input.
    /// </summary>
    /// <param name="image">Raw image tensor in [channels, height, width] or [height, width, channels] format.</param>
    /// <returns>Preprocessed image tensor suitable for model input.</returns>
    protected abstract Tensor<T> PreprocessImage(Tensor<T> image);

    /// <summary>
    /// Postprocesses model output into the final result format.
    /// </summary>
    /// <param name="modelOutput">Raw output from the model.</param>
    /// <returns>Postprocessed output in the expected format.</returns>
    protected abstract Tensor<T> PostprocessOutput(Tensor<T> modelOutput);

    /// <summary>
    /// Normalizes each channel of each image using CLIP/OpenAI statistics by default.
    /// </summary>
    /// <param name="image">Image tensor in [C,H,W] or [N,C,H,W] layout with values in [0,1].</param>
    /// <param name="mean">Finite per-channel mean values.</param>
    /// <param name="std">Positive finite per-channel standard deviations.</param>
    /// <returns>Normalized image tensor.</returns>
    protected Tensor<T> NormalizeImage(Tensor<T> image, double[]? mean = null, double[]? std = null)
    {
        mean ??= [0.48145466, 0.4578275, 0.40821073]; // CLIP/OpenAI default
        std ??= [0.26862954, 0.26130258, 0.27577711];

        if (image is null) throw new ArgumentNullException(nameof(image));
        int channels = ImageChannels;
        if ((image.Rank != 3 && image.Rank != 4) || channels <= 0
            || image.Shape[image.Rank == 4 ? 1 : 0] != channels || image.Length == 0)
            throw new ArgumentException("Expected a nonempty [C,H,W] or [N,C,H,W] image with the model's channel count.", nameof(image));
        if (mean.Length != channels || std.Length != channels)
            throw new ArgumentException("Image normalization requires one mean and standard deviation per channel.");
        for (int c = 0; c < channels; c++)
        {
            if (double.IsNaN(mean[c]) || double.IsInfinity(mean[c]))
                throw new ArgumentOutOfRangeException(nameof(mean), "Channel means must be finite.");
            if (double.IsNaN(std[c]) || double.IsInfinity(std[c]) || std[c] <= 0)
                throw new ArgumentOutOfRangeException(nameof(std), "Channel standard deviations must be positive and finite.");
        }

        int batches = image.Rank == 4 ? image.Shape[0] : 1;
        int spatialSize = image.Length / batches / channels;
        var values = ConversionsHelper.ToDoubles<T>(image.ToArray());
        for (int batch = 0; batch < batches; batch++)
        {
            for (int c = 0; c < channels; c++)
            {
                int offset = (batch * channels + c) * spatialSize;
                for (int i = 0; i < spatialSize; i++)
                    values[offset + i] = (values[offset + i] - mean[c]) / std[c];
            }
        }

        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), image._shape);
    }

    /// <summary>
    /// Computes cosine similarity between two embedding tensors.
    /// </summary>
    /// <param name="a">First embedding.</param>
    /// <param name="b">Second embedding.</param>
    /// <returns>Cosine similarity score in [-1, 1].</returns>
    protected T CosineSimilarity(Tensor<T> a, Tensor<T> b)
    {
        return NumOps.FromDouble(VectorHelper.CosineSimilarity(a.ToVector(), b.ToVector()));
    }

    /// <summary>
    /// Applies softmax to convert logits to probabilities.
    /// </summary>
    /// <param name="logits">Raw scores.</param>
    /// <returns>Probabilities that sum to 1.</returns>
    protected Tensor<T> Softmax(Tensor<T> logits)
    {
        if (logits.Length == 0)
            return new Tensor<T>(logits._shape);

        // Softmax over every element (not one axis). NaN logits are ignored when finding the max,
        // and when no finite or +inf logit exists the shift is zero, so exp(-inf) stays 0.
        var negInf = new Tensor<T>(logits._shape);
        negInf.Fill(NumOps.FromDouble(double.NegativeInfinity));
        T maxVal = Engine.TensorMaxValue(Engine.TensorWhere(Engine.TensorIsNan(logits), negInf, logits));
        if (!NumOps.GreaterThan(maxVal, NumOps.FromDouble(double.NegativeInfinity)))
            maxVal = NumOps.Zero;

        var result = Engine.TensorExp(Engine.TensorSubtractScalar(logits, maxVal));
        T sum = Engine.TensorSum(result);
        if (NumOps.GreaterThan(sum, NumOps.FromDouble(1e-8)))
            result = Engine.TensorDivideScalar(result, sum);

        return result;
    }

    /// <summary>
    /// L2-normalizes an embedding tensor.
    /// </summary>
    /// <param name="embedding">Embedding to normalize.</param>
    /// <returns>Unit-normalized embedding.</returns>
    protected Tensor<T> L2Normalize(Tensor<T> embedding)
    {
        T norm = NumOps.Sqrt(Engine.TensorSum(Engine.TensorMultiply(embedding, embedding)));
        if (NumOps.LessThan(norm, NumOps.FromDouble(1e-8)))
            return embedding;

        return Engine.TensorDivideScalar(embedding, norm);
    }

    /// <summary>
    /// Converts the first <paramref name="length"/> tokenizer ids into a rank-1 tensor of ids.
    /// </summary>
    /// <param name="tokenIds">Token ids produced by the tokenizer.</param>
    /// <param name="length">Number of leading ids to keep.</param>
    /// <returns>A [length] tensor holding the ids converted to <typeparamref name="T"/>.</returns>
    private protected static Tensor<T> TokenIdsToTensor(List<int> tokenIds, int length)
    {
        if (tokenIds is null) throw new ArgumentNullException(nameof(tokenIds));
        if (length <= 0)
            return new Tensor<T>([length]);

        return new Tensor<int>(new[] { length }, Vector<int>.FromList(tokenIds.GetRange(0, length))).Cast<T>();
    }

    /// <summary>
    /// Returns the position of the first maximum of <paramref name="values"/> (flattened), matching a
    /// scalar scan that starts at negative infinity and replaces the best only on a strictly greater value:
    /// NaN never wins, ties keep the lowest position, and -1 is returned when no value exceeds -infinity.
    /// </summary>
    /// <param name="values">Scores to search.</param>
    /// <returns>The first position holding the maximum, or -1 when there is none.</returns>
    private protected int FirstArgMax(Tensor<T> values)
    {
        int first = ArgExtremumSearch<T>.FirstIndex(Engine, values, largest: true, out T best);
        // Only a value strictly above -infinity wins.
        if (first < 0 || (NumOps.IsInfinity(best) && NumOps.LessThan(best, NumOps.Zero)))
            return -1;
        return first;
    }

    /// <summary>
    /// Paints a grid of per-cell colours into a square HWC image, one <c>patch x patch</c> block per cell:
    /// pixel (gy * patch + py, gx * patch + px) = colors[gy, gx, :] * patchWeights[py, px]. Blocks that run
    /// past the image edge are cropped and pixels no block reaches stay zero.
    /// </summary>
    /// <param name="colors">Cell colours, shape [gridHeight, gridWidth, channels].</param>
    /// <param name="patchWeights">Per-position weights inside a block, shape [patch, patch].</param>
    /// <param name="outSize">Output image side length.</param>
    /// <returns>The image flattened as [outSize * outSize * channels] in row-major HWC order.</returns>
    private protected Tensor<T> PaintPatchGrid(Tensor<T> colors, Tensor<T> patchWeights, int outSize)
    {
        int gridH = colors.Shape[0], gridW = colors.Shape[1], channels = colors.Shape[2];
        int patch = patchWeights.Shape[0];
        var blocks = Engine.TensorMultiply(
            Engine.TensorBroadcastTo(colors.Reshape([gridH, 1, gridW, 1, channels]), [gridH, patch, gridW, patch, channels]),
            Engine.TensorBroadcastTo(patchWeights.Reshape([1, patch, 1, patch, 1]), [gridH, patch, gridW, patch, channels]));
        int coveredH = gridH * patch, coveredW = gridW * patch;
        var image = blocks.Reshape([coveredH, coveredW, channels]);

        int keptH = Math.Min(coveredH, outSize), keptW = Math.Min(coveredW, outSize);
        if (keptH < coveredH || keptW < coveredW)
            image = Engine.TensorSlice(image, [0, 0, 0], [keptH, keptW, channels]);
        if (keptW < outSize)
            image = Engine.TensorConcatenate([image, new Tensor<T>([keptH, outSize - keptW, channels])], 1);
        if (keptH < outSize)
            image = Engine.TensorConcatenate([image, new Tensor<T>([outSize - keptH, outSize, channels])], 0);

        return image.Reshape([outSize * outSize * channels]);
    }

    /// <summary>
    /// Placeholder VQ palette: maps each token id to RGB ((id * 7 + 13) % 256, (id * 11 + 37) % 256,
    /// (id * 17 + 61) % 256) / 255.
    /// </summary>
    /// <param name="tokenIds">Token ids (non-negative).</param>
    /// <returns>Colours of shape [tokenIds.Length, 3].</returns>
    private protected Tensor<T> HashTokenColors(int[] tokenIds) =>
        HashTokenColors(new Tensor<int>(new[] { tokenIds.Length }, Vector<int>.FromArray(tokenIds)).Cast<T>());

    /// <summary>
    /// Placeholder VQ palette for integer-valued token ids held as <typeparamref name="T"/>.
    /// </summary>
    /// <param name="tokenIds">Integer-valued, non-negative token ids.</param>
    /// <returns>Colours of shape [tokenIds.Length, 3].</returns>
    private protected Tensor<T> HashTokenColors(Tensor<T> tokenIds)
    {
        int count = tokenIds.Length;
        var ids = tokenIds.Reshape([count]);
        var modulus = Tensor<T>.CreateDefault([count], NumOps.FromDouble(256));
        T inv255 = NumOps.FromDouble(1.0 / 255.0);
        Tensor<T> Channel(double multiplier, double offset) => Engine.TensorMultiplyScalar(
            Engine.TensorRemainder(
                Engine.TensorAddScalar(Engine.TensorMultiplyScalar(ids, NumOps.FromDouble(multiplier)), NumOps.FromDouble(offset)),
                modulus),
            inv255).Reshape([count, 1]);
        return Engine.TensorConcatenate([Channel(7, 13), Channel(11, 37), Channel(17, 61)], 1);
    }

    /// <summary>
    /// Patch weights 0.9 + 0.1 * sin(pi * px / patch) * sin(pi * py / patch) for a <c>patch x patch</c> block.
    /// </summary>
    /// <param name="patchSize">Block side length.</param>
    /// <returns>Weights of shape [patchSize, patchSize] indexed [py, px].</returns>
    private protected Tensor<T> SinePatchWeights(int patchSize)
    {
        var wave = Engine.TensorSin(Engine.TensorMultiplyScalar(
            Engine.TensorArange<T>(0, patchSize, 1), NumOps.FromDouble(Math.PI / patchSize)));
        return Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(Engine.TensorOuter(wave, wave), NumOps.FromDouble(0.1)), NumOps.FromDouble(0.9));
    }

    /// <summary>
    /// Reads a source cyclically: result[d] = source[d % source.Length] for d &lt; <paramref name="count"/>.
    /// </summary>
    /// <param name="source">Values to read (flattened).</param>
    /// <param name="count">Number of values to produce.</param>
    /// <returns>A [count] tensor.</returns>
    /// <exception cref="DivideByZeroException">The source is empty and <paramref name="count"/> is positive.</exception>
    private protected Tensor<T> CyclicTake(Tensor<T> source, int count)
    {
        if (count <= 0)
            return new Tensor<T>([count]);
        int n = source.Length;
        if (n == 0)
            throw new DivideByZeroException();
        var flat = source.Reshape([n]);
        if (count == n)
            return flat;
        int repeats = (count + n - 1) / n;
        var tiled = repeats == 1 ? flat : Engine.TensorTile(flat, [repeats]);
        return Engine.TensorSlice(tiled, [0], [count]);
    }

    /// <summary>
    /// Number of points a point-cloud scan reads: points p &lt; numPoints whose first three values
    /// p * channels .. p * channels + 2 lie inside the cloud (the scan stops at the first that does not).
    /// </summary>
    /// <param name="numPoints">Points the scan visits at most.</param>
    /// <param name="channels">Values per point.</param>
    /// <param name="totalValues">Values in the cloud.</param>
    /// <returns>The number of points read.</returns>
    /// <exception cref="IndexOutOfRangeException">A negative channel count would address values before the start.</exception>
    private protected static int ReadablePointCount(int numPoints, int channels, int totalValues)
    {
        int readPoints;
        if (totalValues <= 2)
            readPoints = 0;
        else if (channels > 0)
            readPoints = Math.Min(numPoints, (totalValues - 2 + channels - 1) / channels);
        else
            readPoints = Math.Max(0, numPoints);
        if (channels < 0 && readPoints > 1)
            throw new IndexOutOfRangeException("A negative point channel count addresses values before the start of the point cloud.");
        return readPoints;
    }

    /// <summary>
    /// The XYZ values (the first three values) of the first <paramref name="readPoints"/> points.
    /// </summary>
    /// <param name="pointCloud">The point cloud (read flattened).</param>
    /// <param name="readPoints">Number of points (see <see cref="ReadablePointCount"/>).</param>
    /// <param name="channels">Values per point.</param>
    /// <returns>A [readPoints, 3] tensor.</returns>
    private protected Tensor<T> PointCoordinates(Tensor<T> pointCloud, int readPoints, int channels)
    {
        var engine = Engine;
        var pointBase = engine.TensorMultiplyScalar(engine.TensorArange<int>(0, readPoints, 1), channels).Reshape([readPoints, 1]);
        var coordIndex = engine.TensorAdd(
            engine.TensorBroadcastTo(pointBase, [readPoints, 3]),
            engine.TensorBroadcastTo(engine.TensorArange<int>(0, 3, 1).Reshape([1, 3]), [readPoints, 3]));
        return engine.TensorTake(pointCloud.Reshape([pointCloud.Length]), coordIndex);
    }

    /// <summary>
    /// Spatial-hash bucket of each point, in int arithmetic:
    /// |(int)(x * cellScale) * primeX ^ (int)(y * cellScale) * primeY ^ (int)(z * cellScale) * primeZ| % buckets.
    /// </summary>
    /// <param name="coords">[points, 3] XYZ coordinates.</param>
    /// <param name="cellScale">Scale applied before truncating a coordinate to its cell.</param>
    /// <param name="primeX">Hash multiplier of the X cell.</param>
    /// <param name="primeY">Hash multiplier of the Y cell.</param>
    /// <param name="primeZ">Hash multiplier of the Z cell.</param>
    /// <param name="buckets">Number of buckets.</param>
    /// <returns>A [points] tensor of bucket ids.</returns>
    /// <exception cref="OverflowException">A hash is int.MinValue, which has no absolute value.</exception>
    /// <exception cref="DivideByZeroException">buckets is 0 while there are points.</exception>
    private protected Tensor<int> HashPointCells(Tensor<T> coords, double cellScale, int primeX, int primeY, int primeZ, int buckets)
    {
        var engine = Engine;
        int points = coords.Shape[0];
        if (points == 0)
            return new Tensor<int>([0]);
        if (buckets == 0)
            throw new DivideByZeroException("Points cannot be hashed into zero buckets.");

        var cells = engine.TensorTrunc(engine.TensorMultiplyScalar(coords, NumOps.FromDouble(cellScale))).Cast<int>();
        var hashX = engine.TensorMultiplyScalar(engine.TensorSlice(cells, [0, 0], [points, 1]), primeX);
        var hashY = engine.TensorMultiplyScalar(engine.TensorSlice(cells, [0, 1], [points, 1]), primeY);
        var hashZ = engine.TensorMultiplyScalar(engine.TensorSlice(cells, [0, 2], [points, 1]), primeZ);
        var mixed = engine.TensorBitwiseXor(engine.TensorBitwiseXor(hashX, hashY), hashZ).Reshape([points]);
        if (engine.TensorSum(engine.TensorEquals(mixed, int.MinValue)) > 0)
            throw new OverflowException("Negating the minimum value of a twos complement number is invalid.");
        return engine.TensorRemainder(engine.TensorAbs(mixed), Tensor<int>.CreateDefault([points], buckets));
    }

    /// <summary>
    /// Per-point features: value c &lt; channels of point p (when inside the cloud) is added to feature
    /// c % featureDim.
    /// </summary>
    /// <param name="pointCloud">The point cloud (read flattened).</param>
    /// <param name="readPoints">Number of points.</param>
    /// <param name="channels">Values per point.</param>
    /// <param name="featureDim">Feature width.</param>
    /// <returns>A [readPoints, featureDim] tensor.</returns>
    /// <exception cref="DivideByZeroException">featureDim is 0 while some value is read.</exception>
    private protected Tensor<T> FoldedPointChannels(Tensor<T> pointCloud, int readPoints, int channels, int featureDim)
    {
        var engine = Engine;
        int pointChannels = Math.Max(0, channels);
        if (pointChannels == 0 || readPoints == 0)
            return new Tensor<T>([readPoints, featureDim]);
        if (featureDim == 0)
            throw new DivideByZeroException("Point values cannot be folded into a zero-width feature vector.");

        int totalValues = pointCloud.Length;
        int folds = (pointChannels + featureDim - 1) / featureDim;
        int width = folds * featureDim;
        var local = engine.TensorBroadcastTo(engine.TensorArange<int>(0, width, 1).Reshape([1, width]), [readPoints, width]);
        var channelIndex = engine.TensorAdd(
            engine.TensorBroadcastTo(
                engine.TensorMultiplyScalar(engine.TensorArange<int>(0, readPoints, 1), channels).Reshape([readPoints, 1]),
                [readPoints, width]),
            local);
        var validChannel = engine.TensorMultiply(
            engine.TensorLessThan(local, pointChannels), engine.TensorLessThan(channelIndex, totalValues)).Cast<T>();
        var channelValues = engine.TensorWhere(
            validChannel,
            engine.TensorTake(pointCloud.Reshape([totalValues]), engine.TensorMin(channelIndex, totalValues - 1)),
            new Tensor<T>([readPoints, width]));
        return engine.ReduceSum(channelValues.Reshape([readPoints, folds, featureDim]), [1], false);
    }

    /// <summary>
    /// Gates values with the prompt: values[d] * (0.5 + sigmoid(prompt[d % promptLength] / 100)); the
    /// values themselves when the prompt is empty.
    /// </summary>
    /// <param name="values">Values to gate.</param>
    /// <param name="promptTokens">Prompt token ids.</param>
    /// <returns>The gated values, shaped like <paramref name="values"/>.</returns>
    private protected Tensor<T> PromptGated(Tensor<T> values, Tensor<T> promptTokens)
    {
        if (promptTokens.Length == 0)
            return values;
        var engine = Engine;
        var gate = engine.TensorAddScalar(
            engine.TensorSigmoid(engine.TensorDivideScalar(CyclicTake(promptTokens, values.Length), NumOps.FromDouble(100.0))),
            NumOps.FromDouble(0.5));
        return engine.TensorMultiply(values, gate.Reshape(values.Shape.ToArray()));
    }

    /// <summary>
    /// PointNet-style max pooling of point-cloud values into per-patch features: patch p reads the
    /// values at p * patchStride + i for i &lt; patchValues (only those below validLimit) and keeps, per
    /// feature f, the largest value with i % featureDim == f, floored at 0 (NaN values never win).
    /// </summary>
    /// <param name="values">The point-cloud values (read flattened).</param>
    /// <param name="patches">Number of patches.</param>
    /// <param name="patchStride">Flat offset between consecutive patch starts.</param>
    /// <param name="patchValues">Number of values each patch reads.</param>
    /// <param name="validLimit">Flat indices at or above this limit are skipped (at most the value count).</param>
    /// <param name="featureDim">Feature width.</param>
    /// <returns>A [patches, featureDim] tensor.</returns>
    /// <exception cref="DivideByZeroException">featureDim is 0 while some value is read.</exception>
    private protected Tensor<T> PatchMaxPool(Tensor<T> values, int patches, int patchStride, int patchValues, int validLimit, int featureDim)
    {
        var engine = Engine;
        if (patches == 0 || patchValues <= 0 || validLimit <= 0)
            return new Tensor<T>([patches, featureDim]);
        if (featureDim == 0)
            throw new DivideByZeroException("Point features cannot be pooled into a zero-width feature vector.");

        int n = values.Length;
        int folds = (patchValues + featureDim - 1) / featureDim;
        int width = folds * featureDim;
        var local = engine.TensorBroadcastTo(engine.TensorArange<int>(0, width, 1).Reshape([1, width]), [patches, width]);
        var flat = engine.TensorAdd(
            engine.TensorBroadcastTo(
                engine.TensorMultiplyScalar(engine.TensorArange<int>(0, patches, 1), patchStride).Reshape([patches, 1]),
                [patches, width]),
            local);
        var valid = engine.TensorMultiply(
            engine.TensorLessThan(local, patchValues), engine.TensorLessThan(flat, validLimit)).Cast<T>();
        var gathered = engine.TensorTake(values.Reshape([n]), engine.TensorMin(flat, n - 1));
        // max(0, v) per value; values that are invalid, not positive or NaN contribute the initial 0.
        var keep = engine.TensorMultiply(valid, engine.TensorGreaterThan(gathered, NumOps.Zero));
        var floored = engine.TensorWhere(keep, gathered, new Tensor<T>([patches, width]));
        return engine.ReduceMax(floored.Reshape([patches, folds, featureDim]), [1], false);
    }

    /// <summary>
    /// Stacks the leading <paramref name="width"/> values of the first <paramref name="count"/> feature
    /// tensors (each read flattened) into a [count, width] matrix.
    /// </summary>
    /// <param name="features">Per-item features.</param>
    /// <param name="count">Number of leading items to stack.</param>
    /// <param name="width">Number of leading values taken from each item.</param>
    /// <returns>A [count, width] tensor.</returns>
    private protected Tensor<T> StackLeading(IReadOnlyList<Tensor<T>> features, int count, int width)
    {
        var rows = new Tensor<T>[count];
        for (int f = 0; f < count; f++)
        {
            var item = features[f];
            rows[f] = Engine.TensorSlice(item.Reshape([item.Length]), [0], [width]).Reshape([1, width]);
        }
        return Engine.TensorConcatenate(rows, 0);
    }

    /// <summary>
    /// Returns the flattened values truncated or zero-padded to exactly <paramref name="length"/> values.
    /// </summary>
    /// <param name="values">Values to fit.</param>
    /// <param name="length">Required length.</param>
    /// <returns>A [length] tensor.</returns>
    private protected Tensor<T> FitLength(Tensor<T> values, int length)
    {
        int n = values.Length;
        var flat = values.Reshape([n]);
        if (n == length)
            return flat;
        if (n > length)
            return Engine.TensorSlice(flat, [0], [length]);
        return Engine.TensorConcatenate([flat, new Tensor<T>([length - n])], 0);
    }

    /// <summary>
    /// Gathers <c>source[(offset + sum_k coefficients[k] * i_k) % source.Length]</c> over an index grid of
    /// <paramref name="shape"/> (source read flattened; coefficients and offset are non-negative).
    /// </summary>
    /// <param name="source">Values to read.</param>
    /// <param name="shape">Grid shape.</param>
    /// <param name="coefficients">Per-axis index multipliers.</param>
    /// <param name="offset">Constant index offset.</param>
    /// <returns>A tensor of <paramref name="shape"/>.</returns>
    /// <exception cref="DivideByZeroException">The source is empty.</exception>
    private protected Tensor<T> AffineModGather(Tensor<T> source, int[] shape, int[] coefficients, int offset)
    {
        int n = source.Length;
        if (n == 0)
            throw new DivideByZeroException();
        var index = Tensor<int>.CreateDefault(shape, offset);
        for (int axis = 0; axis < shape.Length; axis++)
        {
            if (coefficients[axis] == 0)
                continue;
            var axisShape = new int[shape.Length];
            for (int k = 0; k < shape.Length; k++)
                axisShape[k] = k == axis ? shape[axis] : 1;
            var step = Engine.TensorMultiplyScalar(Engine.TensorArange<int>(0, shape[axis], 1), coefficients[axis]);
            index = Engine.TensorAdd(index, Engine.TensorBroadcastTo(step.Reshape(axisShape), shape));
        }
        index = Engine.TensorRemainder(index, Tensor<int>.CreateDefault(shape, n));
        return Engine.TensorTake(source.Reshape([n]), index);
    }

    /// <summary>
    /// For each row of a [rows, cols] score matrix, marks the first column holding the row maximum among the
    /// values strictly greater than <paramref name="floor"/> (a scan that keeps the best only on a strictly
    /// greater score). NaN never qualifies; a row with no qualifying value is all zero.
    /// </summary>
    /// <param name="scores">Scores, shape [rows, cols].</param>
    /// <param name="floor">Initial best value of the scan.</param>
    /// <returns>A [rows, cols] 1/0 mask with at most one 1 per row.</returns>
    private protected Tensor<T> RowFirstArgMaxMask(Tensor<T> scores, T floor)
    {
        int rows = scores.Shape[0], cols = scores.Shape[1];
        var qualifies = Engine.TensorGreaterThan(scores, floor);
        var negInf = Tensor<T>.CreateDefault([rows, cols], NumOps.FromDouble(double.NegativeInfinity));
        var comparable = Engine.TensorWhere(qualifies, scores, negInf);
        var rowMax = Engine.TensorBroadcastTo(Engine.ReduceMax(comparable, [1], true), [rows, cols]);
        var isBest = Engine.TensorMultiply(Engine.TensorEquals(comparable, rowMax), qualifies);
        var positions = Engine.TensorBroadcastTo(Engine.TensorArange<T>(0, cols, 1).Reshape([1, cols]), [rows, cols]);
        var candidate = Engine.TensorWhere(isBest, positions, Tensor<T>.CreateDefault([rows, cols], NumOps.FromDouble(cols)));
        // Row minimum of the candidate positions, as -max(-x).
        T minusOne = NumOps.FromDouble(-1.0);
        var first = Engine.TensorMultiplyScalar(
            Engine.ReduceMax(Engine.TensorMultiplyScalar(candidate, minusOne), [1], true), minusOne);
        return Engine.TensorEquals(positions, Engine.TensorBroadcastTo(first, [rows, cols]));
    }

    /// <summary>
    /// Sums <paramref name="values"/> along the last axis of a [rows, cols] matrix where <paramref name="mask"/>
    /// is non-zero (masked-out entries contribute nothing, even when they are NaN or infinite).
    /// </summary>
    /// <param name="values">Values, shape [rows, cols].</param>
    /// <param name="mask">Selection mask, shape [rows, cols].</param>
    /// <returns>A [rows] tensor.</returns>
    private protected Tensor<T> MaskedRowSum(Tensor<T> values, Tensor<T> mask)
    {
        var zeros = new Tensor<T>(values._shape);
        return Engine.ReduceSum(Engine.TensorWhere(mask, values, zeros), [1], false);
    }

    /// <summary>
    /// Attention-weighted average per row: result[r] = sum_t weights[r, t] * values[t] / max(sum_t weights[r, t], 1e-8).
    /// </summary>
    /// <param name="weights">Non-negative weights, shape [rows, n].</param>
    /// <param name="values">Values, shape [n] (read flattened).</param>
    /// <returns>A [rows] tensor (zeros when n is 0).</returns>
    private protected Tensor<T> WeightedAverage(Tensor<T> weights, Tensor<T> values)
    {
        int rows = weights.Shape[0], n = weights.Shape[1];
        if (n == 0)
            return new Tensor<T>([rows]);
        var numerator = Engine.TensorMatMul(weights, values.Reshape([n, 1])).Reshape([rows]);
        var denominator = Engine.TensorMax(Engine.ReduceSum(weights, [1], false), NumOps.FromDouble(1e-8));
        return Engine.TensorDivide(numerator, denominator);
    }

    /// <summary>
    /// Returns element <paramref name="index"/> of a sequence as a [1] tensor, so a per-step coefficient
    /// computed for all steps up front can scale a tensor through a broadcast multiply.
    /// </summary>
    /// <param name="values">Per-step values (read flattened).</param>
    /// <param name="index">Step index.</param>
    /// <returns>A [1] tensor.</returns>
    private protected Tensor<T> Pick(Tensor<T> values, int index) =>
        Engine.TensorSlice(values.Reshape([values.Length]), [index], [1]);

    /// <summary>
    /// Selects the <paramref name="k"/> highest-scoring eligible positions as a 1/0 mask: the same set a
    /// repeated "first strictly greater than -infinity" scan picks one at a time (higher scores first, ties
    /// broken by the lower position). NaN and -infinity scores are never selected.
    /// </summary>
    /// <param name="scores">Scores, shape [n].</param>
    /// <param name="eligible">Non-zero where a position may be selected, shape [n].</param>
    /// <param name="k">Maximum number of positions to select.</param>
    /// <returns>A [n] mask with 1 at selected positions.</returns>
    private protected Tensor<T> SelectTopKFirstIndex(Tensor<T> scores, Tensor<T> eligible, int k)
    {
        int n = scores.Length;
        var flat = scores.Reshape([n]);
        T negInfValue = NumOps.FromDouble(double.NegativeInfinity);
        var negInf = Tensor<T>.CreateDefault([n], negInfValue);
        var comparable = Engine.TensorWhere(Engine.TensorIsNan(flat), negInf, flat);
        comparable = Engine.TensorWhere(eligible.Reshape([n]), comparable, negInf);
        int available = Engine.TensorSum(Engine.TensorGreaterThan(comparable, negInfValue).Cast<int>());
        int take = Math.Min(k, available);
        if (take <= 0)
            return new Tensor<T>([n]);

        // tau = take-th largest score; everything above it is selected, then the lowest positions
        // holding exactly tau fill the remaining slots.
        T tau = Engine.TensorKthvalue(comparable, n - take + 1).Item1;
        var above = Engine.TensorGreaterThan(comparable, tau);
        int remaining = take - Engine.TensorSum(above.Cast<int>());
        var atTau = Engine.TensorEquals(comparable, tau);
        var tieRank = Engine.TensorCumSum(atTau, 0);
        var tiesTaken = Engine.TensorMultiply(atTau, Engine.TensorLessThan(tieRank, NumOps.FromDouble(remaining + 0.5)));
        return Engine.TensorAdd(above, tiesTaken);
    }

    /// <summary>
    /// Maps logits to token ids as <c>max(0, min(V - 1, (int)((tanh(x) + 1) / 2 * (V - 1))))</c>, with NaN
    /// mapping to 0 (the C# cast of NaN saturates below zero and is clamped up).
    /// </summary>
    /// <param name="logits">Logits.</param>
    /// <param name="vocabularySize">Number of visual tokens V.</param>
    /// <returns>Integer-valued token ids held as <typeparamref name="T"/>.</returns>
    private protected Tensor<T> QuantizeTanhTokens(Tensor<T> logits, int vocabularySize)
    {
        T half = NumOps.FromDouble(0.5);
        var unit = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(Engine.TensorTanh(logits), half), half);
        var scaled = Engine.TensorMultiplyScalar(unit, NumOps.FromDouble(vocabularySize - 1));
        var sanitized = Engine.TensorWhere(
            Engine.TensorGreaterThan(AiDotNet.Helpers.TensorFiniteness.FiniteMask(Engine, scaled), NumOps.Zero),
            scaled,
            Engine.TensorZerosLike(scaled));
        var truncated = Engine.TensorTrunc(sanitized);
        return Engine.TensorClamp<T>(truncated, NumOps.Zero, NumOps.FromDouble(vocabularySize - 1));
    }

    /// <summary>
    /// Projects the leading <paramref name="taps"/> hidden values onto a bank of sinusoids:
    /// result[g] = sum_h hidden[h] * wave((g + 1) * (h + 1) * frequency) / divisor, h &lt; taps.
    /// </summary>
    /// <param name="hidden">Hidden state (read flattened); must hold at least <paramref name="taps"/> values.</param>
    /// <param name="outputs">Number of outputs.</param>
    /// <param name="taps">Number of leading hidden values used.</param>
    /// <param name="frequency">Angular step of the sinusoid bank.</param>
    /// <param name="useCosine">True for cosine waves, false for sine waves.</param>
    /// <param name="divisor">Normaliser applied to every output.</param>
    /// <returns>Projection of shape [outputs] (zeros when <paramref name="taps"/> is 0).</returns>
    private protected Tensor<T> WaveProjection(Tensor<T> hidden, int outputs, int taps, double frequency, bool useCosine, double divisor)
    {
        if (taps <= 0 || outputs <= 0)
            return new Tensor<T>([Math.Max(0, outputs)]);
        var phase = Engine.TensorMultiplyScalar(
            Engine.TensorOuter(Engine.TensorArange<T>(1, outputs + 1, 1), Engine.TensorArange<T>(1, taps + 1, 1)),
            NumOps.FromDouble(frequency));
        var basis = useCosine ? Engine.TensorCos(phase) : Engine.TensorSin(phase);
        var leading = Engine.TensorSlice(hidden.Reshape([hidden.Length]), [0], [taps]).Reshape([taps, 1]);
        return Engine.TensorDivideScalar(Engine.TensorMatMul(basis, leading).Reshape([outputs]), NumOps.FromDouble(divisor));
    }

    /// <summary>
    /// Validates image/token settings used to derive patch sizes for native VLM layer factories.
    /// </summary>
    private protected static void ValidateVisualPatchOptions(int imageSize, int maxVisualTokens)
    {
        if (imageSize <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(imageSize),
                imageSize,
                "ImageSize must be greater than 0."
            );
        if (maxVisualTokens <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(maxVisualTokens),
                maxVisualTokens,
                "MaxVisualTokens must be greater than 0."
            );
    }

    /// <summary>
    /// Computes a patch size from an image size and target visual-token budget.
    /// </summary>
    private protected static int ComputeVisualPatchSize(
        int imageSize,
        int maxVisualTokens,
        bool roundUp = false
    )
    {
        ValidateVisualPatchOptions(imageSize, maxVisualTokens);
        double targetTokensPerSide = Math.Sqrt(maxVisualTokens);
        double patchSize = imageSize / targetTokensPerSide;
        return Math.Max(1, roundUp ? (int)Math.Ceiling(patchSize) : (int)patchSize);
    }

    /// <summary>
    /// Returns the layer count contributed by a standard transformer block.
    /// </summary>
    private protected static int TransformerBlockLayerCount(double dropoutRate) =>
        dropoutRate > 0 ? 6 : 5;

    /// <summary>
    /// Returns the layer count contributed by a cross-attention resampler block.
    /// </summary>
    private protected static int ResamplerBlockLayerCount(double dropoutRate) =>
        dropoutRate > 0 ? 8 : 7;

    /// <summary>
    /// Computes an encoder/decoder split boundary from repeated block counts.
    /// </summary>
    private protected static int ComputeVisionLanguageBoundary(
        int leadingLayerCount,
        int visionLayerCount,
        int visionBlockLayerCount,
        int auxiliaryBlockCount = 0,
        int auxiliaryBlockLayerCount = 0,
        int trailingLayerCount = 0
    )
    {
        if (leadingLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(leadingLayerCount));
        if (visionLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(visionLayerCount));
        if (visionBlockLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(visionBlockLayerCount));
        if (auxiliaryBlockCount < 0)
            throw new ArgumentOutOfRangeException(nameof(auxiliaryBlockCount));
        if (auxiliaryBlockLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(auxiliaryBlockLayerCount));
        if (trailingLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(trailingLayerCount));

        return checked(
            leadingLayerCount
            + visionLayerCount * visionBlockLayerCount
            + auxiliaryBlockCount * auxiliaryBlockLayerCount
            + trailingLayerCount
        );
    }

    /// <summary>
    /// Verifies the computed encoder/decoder split is inside the current layer list.
    /// </summary>
    private protected void ValidateEncoderDecoderBoundary(int encoderLayerEnd)
    {
        if (encoderLayerEnd <= 0 || encoderLayerEnd > Layers.Count)
            throw new InvalidOperationException(
                $"Invalid encoder boundary {encoderLayerEnd} for {Layers.Count} layers."
            );
    }

    /// <summary>
    /// Gets the default loss function for this model.
    /// </summary>
    public override ILossFunction<T> DefaultLossFunction => LossFunction;

    // --- Dual-stream layer split (CLIP / SigLIP / BLIP / etc.) ---
    //
    // CLIP-style models concatenate vision-encoder + text-encoder layers into
    // a single LayerHelper.CreateDefaultOpenCLIPLayers() output. Walking that
    // sequentially is incorrect: visionEmbeddingDim ≠ textEmbeddingDim in the
    // OpenCLIP defaults, so vision-projection output mismatches text-encoder
    // input on the first text-encoder MultiHeadAttention. This base provides
    // the storage + accessors so subclasses' Predict / Train walk the vision
    // stack only, and EncodeText walks the text stack independently — mirrors
    // PyTorch / HuggingFace CLIPModel where vision_model and text_model are
    // separate nn.Modules instead of one concatenated list.

    /// <summary>
    /// Text-encoder layers, walked by <c>EncodeText</c> in subclasses.
    /// Lives outside <see cref="NeuralNetworkBase{T}.Layers"/> so the inherited
    /// forward / TrainWithTape paths operate on the vision-only stack.
    /// Surface to streaming-pool / weight-registry by overriding
    /// <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/> in the
    /// concrete subclass (e.g. via <see cref="EnumerateTextEncoderTrainableLayers"/>).
    /// </summary>
    protected readonly List<ILayer<T>> TextEncoderLayers = new List<ILayer<T>>();

    /// <summary>
    /// Splits an OpenCLIP-shaped layer factory output (vision pre-norm +
    /// N×vision-block + vision-projection + text pre-norm + N×text-block +
    /// text-projection) into the model's <see cref="NeuralNetworkBase{T}.Layers"/>
    /// list (vision portion) and <see cref="TextEncoderLayers"/> (text portion).
    /// </summary>
    /// <param name="allLayers">The combined factory output to split.</param>
    /// <param name="visionLayerCount">Count of vision-portion layers; for the
    /// standard OpenCLIP / SigLIP factory this is
    /// <c>2 + numVisionLayers × blockSize</c> where <c>blockSize = 5</c> at
    /// dropoutRate = 0 and <c>6</c> with dropout (the +2 is the pre-norm and
    /// the projection head).</param>
    protected void SplitDualStreamLayers(IEnumerable<ILayer<T>> allLayers, int visionLayerCount)
    {
        if (allLayers is null)
            throw new System.ArgumentNullException(nameof(allLayers));
        if (visionLayerCount < 0)
            throw new System.ArgumentOutOfRangeException(
                nameof(visionLayerCount),
                "visionLayerCount must be ≥ 0."
            );

        // Materialize once so we can validate before mutating Layers /
        // TextEncoderLayers. An oversized visionLayerCount that the
        // previous loop silently accepted (everything piles into Layers,
        // TextEncoderLayers stays empty) would surface as the same
        // class of "EncodeText silently degrades" bug the per-encoder
        // overrides try to prevent — fail fast here so a layer-factory
        // drift becomes an obvious construction error instead of a
        // runtime no-op.
        var layerList = allLayers as IList<ILayer<T>> ?? new List<ILayer<T>>(allLayers);
        if (visionLayerCount > layerList.Count)
            throw new System.ArgumentOutOfRangeException(
                nameof(visionLayerCount),
                $"visionLayerCount ({visionLayerCount}) exceeds the supplied layer sequence "
                    + $"({layerList.Count}). The supplied factory's layer count and the dual-stream "
                    + "split point have drifted apart — check the OpenCLIP-style block-size / layer-count "
                    + "math against the architecture's NumVisionLayers / DropoutRate."
            );

        for (int idx = 0; idx < layerList.Count; idx++)
        {
            if (idx < visionLayerCount)
                Layers.Add(layerList[idx]);
            else
                TextEncoderLayers.Add(layerList[idx]);
        }
    }

    /// <summary>
    /// Helper for subclasses overriding <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/>
    /// to surface their <see cref="TextEncoderLayers"/> to the base weight-registry walker.
    /// </summary>
    protected IEnumerable<LayerBase<T>?> EnumerateTextEncoderTrainableLayers()
    {
        foreach (var layer in TextEncoderLayers)
            if (layer is LayerBase<T> lb)
                yield return lb;
    }

    // --- Auxiliary-stream support (BLIP-2 / Q-Former / fusion VL models) ---
    //
    // Triple-stream architectures (vision encoder → Q-Former → decoder, or
    // vision + text + cross-modal fusion bridge) need MORE than the dual-stream
    // split. Subclasses register additional streams via
    // <see cref="RegisterAuxiliaryEncoderStream"/>; the base's auxiliary
    // enumerator walks them all so the inherited GetExtraTrainableLayers /
    // streaming-pool / weight-registry hooks stay correct without per-subclass
    // boilerplate.

    private readonly List<List<ILayer<T>>> _auxiliaryEncoderStreams = new List<List<ILayer<T>>>();

    /// <summary>
    /// Registers an auxiliary encoder stream that lives outside
    /// <see cref="NeuralNetworkBase{T}.Layers"/>. The base does NOT walk these
    /// in <c>Predict</c> / <c>TrainWithTape</c>; subclasses use them in their
    /// own forward methods (e.g. <c>GenerateFromImage</c> for Q-Former models,
    /// <c>FuseVisionAndText</c> for BridgeTower-style fusion). Registered
    /// streams are surfaced through
    /// <see cref="EnumerateAuxiliaryStreamTrainableLayers"/> so subclasses can
    /// override <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/>
    /// to yield from auxiliary + text streams in one call.
    /// </summary>
    /// <param name="stream">A non-null stream to register. Adds a reference,
    /// not a copy — subsequent mutations to <paramref name="stream"/> are
    /// visible.</param>
    protected void RegisterAuxiliaryEncoderStream(List<ILayer<T>> stream)
    {
        if (stream is null)
            throw new System.ArgumentNullException(nameof(stream));
        _auxiliaryEncoderStreams.Add(stream);
    }

    /// <summary>
    /// Iterates the registered auxiliary streams (Q-Former, decoder, fusion
    /// bridge, etc.) yielding each layer's <see cref="LayerBase{T}"/> view.
    /// Use alongside <see cref="EnumerateTextEncoderTrainableLayers"/> when
    /// the subclass owns BOTH a text encoder and additional streams.
    /// </summary>
    protected IEnumerable<LayerBase<T>?> EnumerateAuxiliaryStreamTrainableLayers()
    {
        foreach (var stream in _auxiliaryEncoderStreams)
        foreach (var layer in stream)
            if (layer is LayerBase<T> lb)
                yield return lb;
    }

    /// <summary>
    /// Combined helper that yields trainable-layer references for both the
    /// dual-stream <see cref="TextEncoderLayers"/> and any registered
    /// auxiliary streams. Most subclasses override
    /// <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/> to return
    /// this directly.
    /// </summary>
    protected IEnumerable<LayerBase<T>?> EnumerateAllAuxiliaryTrainableLayers()
    {
        foreach (var l in EnumerateTextEncoderTrainableLayers())
            yield return l;
        foreach (var l in EnumerateAuxiliaryStreamTrainableLayers())
            yield return l;
    }

    /// <summary>
    /// Surfaces the text-encoder and auxiliary streams to the parameter walk for EVERY subclass.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This used to be advice rather than behaviour: the helpers above existed and each subclass was
    /// expected to override <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/> itself to call
    /// one of them. Opt-in is the wrong default for this. A subclass that forgot kept working --
    /// nothing threw, nothing failed -- while its Q-Former, decoder, fusion bridge and text encoder
    /// were absent from ParameterCount, from GetParameters and from every checkpoint. That is the
    /// invisible failure this whole surface exists to make impossible.
    /// </para>
    /// <para>
    /// A subclass that already overrides this shadows it and is unaffected. One that needs a
    /// different set still overrides; it just no longer has to in order to be correct.
    /// </para>
    /// </remarks>
    protected override IEnumerable<LayerBase<T>?> GetExtraTrainableLayers()
        => EnumerateAllAuxiliaryTrainableLayers();

    /// <summary>
    /// Registers the learned prompt embedding of a model that fuses prompts (<see cref="PromptVocabularySize"/>), so
    /// it trains and is saved with the model. A subclass that overrides this calls the base first.
    /// </summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        if (PromptEmbedding is { } promptEmbedding)
            RegisterParameterComponent("prompt-embedding", promptEmbedding);
    }

    /// <summary>
    /// Disposes of resources used by this model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxImageEncoder?.Dispose();
            OnnxTextEncoder?.Dispose();
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
