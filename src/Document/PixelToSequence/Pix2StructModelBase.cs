using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// The network, training step and text generation of Pix2Struct (Lee et al. 2023), shared by the models that are published as
/// Pix2Struct checkpoints.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A page is standardized, scaled to the largest grid of patches the model may read, and encoded; the decoder writes text one word
/// piece at a time. <c>Predict</c> gives the scores of the first word piece, <c>[pages, 1, vocabulary]</c>;
/// <see cref="GenerateTokens"/> and the text methods write whole answers. A question is drawn above the page, because the network
/// has no other text input.
/// </para>
/// <para>
/// Train on pages <c>[N, C, H, W]</c> and word piece ids <c>[N, L]</c> from <see cref="EncodeTargets"/>; ids of 0 and below do not
/// count. The loss is the cross-entropy of each word piece given the page and the ones before it, plus
/// <see cref="Pix2StructFamilyOptions.ZLoss"/> times the squared log normalizer. A target with one value per score, such as a
/// distribution from a teacher model, trains the first word piece only.
/// </para>
/// <para><b>For Beginners:</b> The model looks at a page and writes about it. With a downloaded checkpoint, call
/// <c>AnswerQuestion</c>; to teach it your own task, train it on pages and the texts it should write.</para>
/// </remarks>
public abstract partial class Pix2StructModelBase<T> : PageToTextModelBase<T>
{
    /// <summary>Passes the architecture and loss on.</summary>
    protected Pix2StructModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    private protected abstract Pix2StructFamilyOptions Settings { get; }

    private protected override string? CheckpointPath => Settings.PretrainedModelPath;

    private protected override int WordPieces => Settings.VocabSize;

    private protected override int StartToken => 0;   // It also pads texts.

    private protected override int EndToken => 1;

    private protected override double NormalizerWeight => Settings.ZLoss;

    private protected override IEnumerable<(string Name, int Count, string Option)> CheckpointDepths => new[]
    {
        ("encoder.encoder.layer", Settings.NumEncoderLayers, nameof(Settings.NumEncoderLayers)),
        ("decoder.layer", Settings.NumDecoderLayers, nameof(Settings.NumDecoderLayers)),
    };

    /// <inheritdoc/>
    /// <remarks>Pages of any size and shape work; this is the side of the square page that needs no scaling.</remarks>
    public override int ExpectedImageSize => (int)Math.Sqrt(Settings.MaxPatches) * Settings.PatchSize;

    /// <summary>Patches a page is scaled to.</summary>
    public int MaxPatches => Settings.MaxPatches;

    #region Network

    private protected override void Configure()
    {
        ImageSize = ExpectedImageSize;
        MaxSequenceLength = Settings.MaxSequenceLength;
    }

    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var o = Settings;
        return new AdafactorOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdafactorOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            UseRelativeStepSize = false,
            MultiplyByParameterScale = true,
            InitialLearningRate = o.LearningRate,
            LearningRateScheduler = new LinearWarmupScheduler(o.LearningRate, o.WarmupSteps, o.TrainingSteps, 0.0, LinearWarmupScheduler.DecayMode.Cosine, 0.0),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            WeightDecay = o.WeightDecay,
            ScaleWeightDecayByStepSize = false,
            MinimumDimensionToFactor = 128,
            EnableGradientClipping = o.MaxGradNorm > 0,
            MaxGradientNorm = o.MaxGradNorm > 0 ? o.MaxGradNorm : 1.0,
        });
    }

    private protected override LayerBase<T> CreateNetwork()
    {
        var o = Settings;
        return new Pix2StructTransformerLayer<T>(o.Channels, o.PatchSize, o.MaxPositions, o.HiddenDim, o.FeedForwardDim, o.KeyValueDim, o.NumHeads,
            o.NumEncoderLayers, o.NumDecoderLayers, o.VocabSize, o.RelativeAttentionBuckets, o.RelativeAttentionMaxDistance, o.LayerNormEpsilon, o.DropoutRate);
    }

    #endregion

    #region Training

    // The decoder reads the start token, then every word piece but the last. Id 0 is padding.
    private protected override (Tensor<T> Read, Tensor<T> Next, Tensor<T> Counted) SplitTexts(Tensor<T> texts)
    {
        int batch = texts.Shape[0], length = texts.Shape[1];
        var known = Engine.TensorGreaterThan(texts, NumOps.FromDouble(0.5));
        var ids = Engine.TensorMultiply(Engine.TensorMax(texts, NumOps.Zero), known);
        var read = new Tensor<T>(new[] { batch, 1 });
        if (length > 1) read = Engine.TensorConcatenate(new[] { read, Engine.TensorSlice(ids, new[] { 0, 0 }, new[] { batch, length - 1 }) }, 1);
        return (read, ids, known);
    }

    /// <summary>Texts as word piece ids <c>[texts, L]</c> to train on: each ends with the end token and is padded with 0.</summary>
    /// <param name="texts">The texts the model should write.</param>
    /// <remarks>Texts longer than <see cref="Pix2StructFamilyOptions.MaxSequenceLength"/> word pieces are cut.</remarks>
    public Tensor<T> EncodeTargets(IReadOnlyList<string> texts)
    {
        if (texts is null) throw new ArgumentNullException(nameof(texts));
        if (texts.Count == 0) throw new ArgumentException("Pass at least one text.", nameof(texts));
        var ids = texts.Select(text => Pieces(text).Take(MaxSequenceLength - 1).Append(EndToken).ToArray()).ToArray();
        int length = ids.Max(row => row.Length);
        return new Tensor<int>(ids.SelectMany(row => row.Concat(Enumerable.Repeat(0, length - row.Length))).ToArray(),
            new[] { texts.Count, length }).Cast<T>();
    }

    #endregion

    #region Text

    /// <inheritdoc/>
    /// <remarks>The question is drawn above the page, as the published question answering checkpoints expect. The confidence is the mean
    /// probability of the answer's word pieces.</remarks>
    public override DocumentQAResult<T> AnswerQuestion(Tensor<T> documentImage, string question, int maxAnswerLength, double temperature = 0.0) =>
        Answer(question, () => Write(AddQuestionHeader(documentImage, question), Array.Empty<int>(), maxAnswerLength, temperature));

    /// <summary>Writes the text of a screenshot, or what the model was trained to write about one.</summary>
    /// <param name="screenshotImage">The page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>.</param>
    /// <param name="prompt">How the text starts; the model continues it.</param>
    public string ParseScreenshot(Tensor<T> screenshotImage, string? prompt = null) =>
        Write(screenshotImage, prompt is { Length: > 0 } ? Pieces(prompt).ToArray() : Array.Empty<int>(), MaxSequenceLength, 0.0).Text;

    #endregion

    #region Pages

    /// <summary>Draws a question above a page, as the published question answering checkpoints were trained: use it on training pages
    /// too.</summary>
    /// <param name="documentImage">A page <c>[C, H, W]</c> or <c>[1, C, H, W]</c>, with white at
    /// <see cref="Pix2StructFamilyOptions.WhiteLevel"/>.</param>
    /// <param name="question">The question.</param>
    /// <returns>The page <c>[1, C, H', W']</c>, as wide as the wider of the two.</returns>
    public Tensor<T> AddQuestionHeader(Tensor<T> documentImage, string question)
    {
        if (documentImage is null) throw new ArgumentNullException(nameof(documentImage));
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("The question is empty.", nameof(question));
        ValidateImageShape(documentImage);
        var page = InPageColor(EnsureBatchDimension(documentImage));
        if (page.Shape[0] != 1 || page.Shape[1] != 3)
            throw new ArgumentException($"A question can be drawn above one page with 1 or 3 channels; got [{string.Join(", ", documentImage.Shape.ToArray())}].", nameof(documentImage));
        var drawn = Settings.QuestionRenderer is { } render ? render(question) : DrawText(question);
        if (drawn is null || drawn.Rank != 3 || drawn.Shape[0] != 3)
            throw new InvalidOperationException("QuestionRenderer must return an image [3, height, width].");
        var header = Engine.TensorMultiplyScalar(drawn.Cast<T>(), NumOps.FromDouble(Settings.WhiteLevel));
        int width = Math.Max(drawn.Shape[2], page.Shape[3]);
        return Engine.TensorConcatenate(new[] { Widen(Engine.Reshape(header, new[] { 1, 3, drawn.Shape[1], drawn.Shape[2] })), Widen(page) }, 2);

        Tensor<T> Widen(Tensor<T> image)
        {
            var wide = ResizeBicubic(image, Math.Max(1, (int)(image.Shape[2] * ((double)width / image.Shape[3]))), width);
            return Engine.TensorClamp(wide, NumOps.Zero, NumOps.FromDouble(Settings.WhiteLevel));   // The filter overshoots at edges.
        }
    }

    // Black letters of 35 pixels on white, lines of at most 80 characters, 5 pixels of margin.
    private static Tensor<double> DrawText(string text)
    {
        const int scale = 5, margin = 5, characters = 80;
        var lines = new List<string>();
        string line = "";
        foreach (string word in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            string rest = word;
            if (line.Length > 0 && line.Length + 1 + rest.Length > characters)
            {
                lines.Add(line);
                line = "";
            }
            for (; rest.Length > characters; rest = rest.Substring(characters)) lines.Add(rest.Substring(0, characters));
            line = line.Length > 0 ? $"{line} {rest}" : rest;
        }
        lines.Add(line);
        int pitch = (BitmapFont5x7.GlyphHeight + 1) * scale;
        var image = Tensor<double>.CreateDefault(
            new[] { 3, (lines.Count * pitch) + (2 * margin), lines.Max(l => BitmapFont5x7.MeasureWidth(l, scale)) + (2 * margin) }, 1.0);
        var operations = MathHelper.GetNumericOperations<double>();
        for (int i = 0; i < lines.Count; i++) BitmapFont5x7.DrawText(image, operations, lines[i], margin, margin + (i * pitch), 0.0, 0.0, 0.0, scale);
        return image;
    }

    private Tensor<T> InPageColor(Tensor<T> pages) => Settings.Channels == 3 ? InColor(pages) : pages;

    /// <inheritdoc/>
    /// <remarks>Each page is standardized by its own mean and deviation, <c>(x - mean) / max(deviation, 1 / sqrt(values))</c>, then scaled
    /// to the patch budget.</remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage) => ResizeToPatchBudget(
        DocumentTensorOps.StandardizePerImage(Engine, InPageColor(EnsureBatchDimension(rawImage))), Settings.MaxPatches, Settings.PatchSize);

    /// <summary>
    /// Rescales the page, up or down and keeping its aspect ratio, to the largest patch grid that fits in
    /// <c>MaxPatches</c> (Lee et al. 2023, section 2.1: "we scale the input image up or down so as to extract the
    /// maximal number of fixed-size patches that fit within the given sequence length").
    /// </summary>
    /// <remarks>
    /// The grid is the reference processor's: with s = sqrt(maxPatches * (p / H) * (p / W)), rows = floor(s * H / p) and
    /// columns = floor(s * W / p), each clamped to [1, maxPatches]. An image already on that grid is returned unchanged.
    /// </remarks>
    internal static Tensor<T> ResizeToPatchBudget(Tensor<T> image, int maxPatches, int patchSize)
    {
        if (maxPatches <= 0 || patchSize <= 0 || image.Rank != 4) return image;
        int height = image.Shape[2];
        int width = image.Shape[3];
        if (height <= 0 || width <= 0) return image;

        double scale = Math.Sqrt(maxPatches * ((double)patchSize / height) * ((double)patchSize / width));
        int rows = Math.Max(Math.Min((int)Math.Floor(scale * height / patchSize), maxPatches), 1);
        int columns = Math.Max(Math.Min((int)Math.Floor(scale * width / patchSize), maxPatches), 1);
        int targetHeight = rows * patchSize;
        int targetWidth = columns * patchSize;
        return targetHeight == height && targetWidth == width
            ? image
            : ResizeBilinearAntialiased(image, targetHeight, targetWidth);
    }

    #endregion

    #region ONNX

    private sealed record GraphPage(Tensor<T> Patches, Tensor<T> Mask);

    // The published graphs read each patch as its row, its column and its pixels in the order row, column, channel, padded with
    // zeros to the patch budget; the mask is 1 for real patches.
    private GraphPage PatchesForGraph(Tensor<T> pages)
    {
        int size = Settings.PatchSize, batch = pages.Shape[0], channels = pages.Shape[1], rows = pages.Shape[2] / size, columns = pages.Shape[3] / size;
        int count = rows * columns, pixels = size * size * channels, budget = Math.Max(count, Settings.MaxPatches);
        if (pages.Shape[2] % size != 0 || pages.Shape[3] % size != 0)
            throw new ArgumentException($"The sides of a preprocessed page must be multiples of {size}; got {pages.Shape[2]} x {pages.Shape[3]}.", nameof(pages));
        var places = new Tensor<int>(Enumerable.Range(0, batch * count)
            .SelectMany(i => new[] { (i % count / columns) + 1, (i % count % columns) + 1 }).ToArray(), new[] { batch, count, 2 }).Cast<T>();
        var patches = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(pages, new[] { batch, channels, rows, size, columns, size }),
            new[] { 0, 2, 4, 3, 5, 1 }), new[] { batch, count, pixels });
        patches = Engine.TensorConcatenate(new[] { places, patches }, 2);
        var mask = Tensor<T>.CreateDefault(new[] { batch, count }, NumOps.One);
        if (budget > count)
        {
            patches = Engine.TensorConcatenate(new[] { patches, new Tensor<T>(new[] { batch, budget - count, pixels + 2 }) }, 1);
            mask = Engine.TensorConcatenate(new[] { mask, new Tensor<T>(new[] { batch, budget - count }) }, 1);
        }
        return new GraphPage(patches, mask);
    }

    private protected override Tensor<T> EncodeWithGraph(OnnxModel<T> encoder, Tensor<T> pages)
    {
        var page = PatchesForGraph(pages);
        return Run(encoder, "last_hidden_state", name => Feed(page, null, null, name));
    }

    private protected override Func<Tensor<T>, Tensor<T>> OpenGraph(Tensor<T> pages)
    {
        var page = PatchesForGraph(pages);
        var memory = OnnxEncoder is null ? null : Run(OnnxEncoder, "last_hidden_state", name => Feed(page, null, null, name));
        return tokens => Run(TextGraph, "logits", name => Feed(page, memory, tokens, name));
    }

    private static Tensor<T>? Feed(GraphPage page, Tensor<T>? memory, Tensor<T>? tokens, string name) => name switch
    {
        "flattened_patches" => page.Patches,
        "attention_mask" or "encoder_attention_mask" => page.Mask,
        "encoder_hidden_states" => memory,
        "decoder_input_ids" or "input_ids" => tokens,
        "decoder_attention_mask" when tokens is not null => OnesLike(tokens),
        _ => null,
    };

    #endregion

    #region Description

    /// <inheritdoc/>
    public override string GetModelSummary()
    {
        var o = Settings;
        return string.Join(Environment.NewLine,
            $"{ModelName} ({(RunsLayers ? "native" : "ONNX")})",
            $"Encoder: {o.NumEncoderLayers} layers over up to {o.MaxPatches} patches of {o.PatchSize} x {o.PatchSize} pixels",
            $"Decoder: {o.NumDecoderLayers} layers, up to {MaxSequenceLength} of {o.VocabSize} word pieces",
            $"Hidden width {o.HiddenDim}, feed-forward width {o.FeedForwardDim}, {o.NumHeads} heads of {o.KeyValueDim}");
    }

    private protected ModelMetadata<T> Describe(string name, string description) => new()
    {
        Name = name,
        Description = description,
        FeatureCount = Settings.HiddenDim,
        Complexity = Settings.NumEncoderLayers + Settings.NumDecoderLayers,
        AdditionalInfo = new Dictionary<string, object>
        {
            { "hidden_dim", Settings.HiddenDim },
            { "feed_forward_dim", Settings.FeedForwardDim },
            { "num_encoder_layers", Settings.NumEncoderLayers },
            { "num_decoder_layers", Settings.NumDecoderLayers },
            { "num_heads", Settings.NumHeads },
            { "patch_size", Settings.PatchSize },
            { "max_patches", Settings.MaxPatches },
            { "vocab_size", Settings.VocabSize },
            { "use_native_mode", RunsLayers },
        },
        ModelDataProvider = SaveBuiltModel,
    };

    #endregion
}
