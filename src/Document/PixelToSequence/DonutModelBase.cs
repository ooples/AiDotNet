using AiDotNet.Document.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// The network, page preparation and training step of Donut (Kim et al. 2022), which Nougat shares.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A page is scaled to fit the model's page, keeping its shape, and set on black; a Swin Transformer encodes it and an mBART decoder
/// writes text. The text starts with a prompt that names the task.
/// </para>
/// <para>
/// Train on pages <c>[N, C, H, W]</c> and whole texts <c>[N, L]</c> from <see cref="EncodeTargets"/>. Each text holds its prompt, whose
/// word pieces the decoder reads but need not write: such an id <c>i</c> is stored as <c>-1 - i</c>. The first word piece and padding
/// do not count either. The loss is the cross-entropy of every other word piece given the page and the ones before it.
/// </para>
/// </remarks>
public abstract partial class DonutModelBase<T> : PageToTextModelBase<T>
{
    // Special tokens that stand for a task, a field or a category: <s_name>, </s_name>, <sep/> and <name/>.
    private const string MarkupPattern = @"(</?s_[^<>]+>|<[^<>\s/]+/>)";

    private bool _placeAtRandom;

    /// <summary>Passes the architecture and loss on.</summary>
    protected DonutModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    private protected abstract DonutFamilyOptions Settings { get; }

    /// <summary>Whether empty margins are cut off a page.</summary>
    private protected virtual bool CutsMargins => false;

    private protected override string? CheckpointPath => Settings.PretrainedModelPath;

    private protected override int WordPieces => Settings.VocabSize + Settings.AdditionalTokens.Count;

    private protected override int StartToken => Settings.StartTokenId;

    private protected override int EndToken => Settings.EndTokenId;

    private protected override int? LongestText => MaxSequenceLength;

    private protected override IReadOnlyList<int> NeverWritten => Settings.UnknownTokenId is { } unknown ? new[] { unknown } : Array.Empty<int>();

    private protected override IEnumerable<(string Name, int Count, string Option)> CheckpointDepths => Settings.EncoderDepths
        .Select((depth, stage) => ($"encoder.encoder.layers.{stage}.blocks", depth, nameof(Settings.EncoderDepths)))
        .Prepend(("encoder.encoder.layers", Settings.EncoderDepths.Length, nameof(Settings.EncoderDepths)))
        .Append(("decoder.model.decoder.layers", Settings.NumDecoderLayers, nameof(Settings.NumDecoderLayers)));

    /// <inheritdoc/>
    /// <remarks>Pages of any size and shape work; this is the longer side of the model's page.</remarks>
    public override int ExpectedImageSize => Math.Max(Settings.ImageHeight, Settings.ImageWidth);

    private protected override void Configure()
    {
        ImageSize = ExpectedImageSize;
        MaxSequenceLength = Settings.MaxSequenceLength;
    }

    private protected override LayerBase<T> CreateNetwork()
    {
        var o = Settings;
        return new DonutTransformerLayer<T>(3, o.PatchSize, o.EmbedDim, o.EncoderDepths, o.EncoderHeads, o.WindowSize, o.MlpRatio, o.DropPathRate,
            o.HiddenDim, o.FeedForwardDim, o.NumHeads, o.NumDecoderLayers, WordPieces, o.MaxSequenceLength, o.StartTokenId, o.PadTokenId,
            o.TieWordEmbeddings, o.LayerNormEpsilon, o.DropoutRate);
    }

    #region Texts

    /// <summary>The tokenizer, which has learned the options' additional tokens.</summary>
    private protected ITokenizer? PrepareTokenizer(ITokenizer? tokenizer)
    {
        var resolved = ResolveTokenizer(tokenizer);
        if (resolved is null) return null;
        for (int i = 0; i < Settings.AdditionalTokens.Count; i++)
        {
            string token = Settings.AdditionalTokens[i];
            int id = resolved.Vocabulary.AddToken(token);
            if (id != Settings.VocabSize + i)
                throw new ArgumentException($"The tokenizer gives the additional token '{token}' the id {id}, but its row in the word tables is {Settings.VocabSize + i}. " +
                    "Set VocabSize to the number of word pieces the tokenizer had, and do not list tokens it already knew.", nameof(tokenizer));
            if (!resolved.SpecialTokens.AdditionalSpecialTokens.Contains(token)) resolved.SpecialTokens.AdditionalSpecialTokens.Add(token);
        }
        return resolved;
    }

    private protected override IEnumerable<int> Opening(IReadOnlyList<int> prompt) => prompt.Count > 0 ? prompt : new[] { StartToken };

    /// <inheritdoc/>
    private protected override IEnumerable<int> Pieces(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        var vocabulary = RequireTokenizer().Vocabulary;
        foreach (string piece in RegexHelper.Split(text, MarkupPattern))
        {
            if (piece.Length == 0) continue;
            if (vocabulary.ContainsToken(piece) && RegexHelper.IsMatch(piece, $"^{MarkupPattern}$")) yield return vocabulary.GetTokenId(piece);
            else if (RegexHelper.IsMatch(piece, "^(</?s_[^<>]+>|<sep/>)$")) throw new InvalidOperationException(
                $"The tokenizer does not know the token {piece}. Use a checkpoint that was trained with it, or list it in AdditionalTokens and train.");
            else foreach (int id in base.Pieces(piece)) yield return id;
        }
    }

    /// <summary>The text of word pieces, with the markup that names fields kept.</summary>
    private protected string WithMarkup(IReadOnlyList<int> ids)
    {
        var tokenizer = RequireTokenizer();
        var text = new System.Text.StringBuilder();
        var run = new List<int>();
        foreach (int id in ids)
        {
            if (tokenizer.Vocabulary.GetToken(id) is not { } token || !RegexHelper.IsMatch(token, $"^{MarkupPattern}$"))
            {
                run.Add(id);
                continue;
            }
            Flush();
            text.Append(token);
        }
        Flush();
        return text.ToString();

        void Flush()
        {
            if (run.Count > 0) text.Append(tokenizer.Decode(run, skipSpecialTokens: true));
            run.Clear();
        }
    }

    /// <summary>Texts as word piece ids <c>[texts, L]</c> to train on: the prompt, the text and the end token, padded.</summary>
    /// <param name="texts">The texts the model should write.</param>
    /// <param name="prompts">For each text, the prompt it follows, such as <c>&lt;s_cord-v2&gt;</c>; null uses the start token.</param>
    /// <remarks>Texts are cut to the options' <c>MaxSequenceLength</c> word pieces, prompt and end token included.</remarks>
    public Tensor<T> EncodeTargets(IReadOnlyList<string> texts, IReadOnlyList<string>? prompts = null)
    {
        if (texts is null) throw new ArgumentNullException(nameof(texts));
        if (texts.Count == 0) throw new ArgumentException("Pass at least one text.", nameof(texts));
        if (prompts is not null && prompts.Count != texts.Count) throw new ArgumentException($"There are {prompts.Count} prompts for {texts.Count} texts.", nameof(prompts));
        var rows = texts.Select((text, i) =>
        {
            int[] prompt = prompts is null ? new[] { StartToken } : Pieces(prompts[i]).ToArray();
            if (prompt.Length == 0) throw new ArgumentException($"Prompt {i} is empty.", nameof(prompts));
            return prompt.Select(id => -1 - id).Concat(Pieces(text)).Append(EndToken).Take(MaxSequenceLength).ToArray();
        }).ToArray();
        int length = rows.Max(row => row.Length);
        return new Tensor<int>(rows.SelectMany(row => row.Concat(Enumerable.Repeat(Settings.PadTokenId, length - row.Length))).ToArray(),
            new[] { texts.Count, length }).Cast<T>();
    }

    private protected override void CheckTexts(Tensor<T> texts)
    {
        if (texts.Shape[1] < 2) throw new ArgumentException("A training text holds what the decoder reads first and at least one word piece to write.", nameof(texts));
        if (TokenIds(texts, id => id).Min() < -WordPieces) throw new ArgumentException($"A prompt id is outside the vocabulary of {WordPieces}.", nameof(texts));
    }

    private protected override (Tensor<T> Read, Tensor<T> Next, Tensor<T> Counted) SplitTexts(Tensor<T> texts)
    {
        int batch = texts.Shape[0], length = texts.Shape[1] - 1;
        // A stored -1 - i is the prompt's id i.
        var written = Engine.TensorGreaterThan(texts, NumOps.FromDouble(-0.5));
        var prompt = Engine.ScalarMinusTensor(NumOps.One, written);
        var ids = Engine.TensorAdd(Engine.TensorMultiply(texts, written),
            Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.FromDouble(-1), texts), prompt));
        var padding = Engine.TensorSubtract(Engine.TensorGreaterThan(ids, NumOps.FromDouble(Settings.PadTokenId - 0.5)),
            Engine.TensorGreaterThan(ids, NumOps.FromDouble(Settings.PadTokenId + 0.5)));
        var counted = After(Engine.TensorMultiply(written, Engine.ScalarMinusTensor(NumOps.One, padding)));
        return (Engine.TensorSlice(ids, new[] { 0, 0 }, new[] { batch, length }), Engine.TensorMultiply(After(ids), counted), counted);

        Tensor<T> After(Tensor<T> x) => Engine.TensorSlice(x, new[] { 0, 1 }, new[] { batch, length });
    }

    #endregion

    #region Pages

    private protected override Tensor<T> PrepareTrainingPages(Tensor<T> input)
    {
        _placeAtRandom = Settings.RandomPadding;
        try
        {
            return PreprocessDocument(input);
        }
        finally
        {
            _placeAtRandom = false;
        }
    }

    /// <inheritdoc/>
    /// <remarks>The steps of the authors' code, without its rounding to bytes in between: turn (if asked for), scale the shorter side to
    /// the shorter side of the model's page, shrink until the page fits, set it on black and normalize the channels.</remarks>
    protected override Tensor<T> ApplyDefaultPreprocessing(Tensor<T> rawImage)
    {
        var pages = InColor(EnsureBatchDimension(rawImage));
        if (pages.Shape[1] != 3) throw new ArgumentException($"Expected pages with 1 or 3 channels; got {pages.Shape[1]}.", nameof(rawImage));
        int count = pages.Shape[0];
        if (count == 1 || !(CutsMargins || _placeAtRandom)) return Fit(pages);
        // Every page has its own margins and place.
        return Engine.TensorConcatenate(Enumerable.Range(0, count).Select(i => Fit(Engine.TensorSlice(pages, new[] { i, 0, 0, 0 },
            new[] { 1, 3, pages.Shape[2], pages.Shape[3] }))).ToArray(), 0);
    }

    private Tensor<T> Fit(Tensor<T> page)
    {
        int height = Settings.ImageHeight, width = Settings.ImageWidth;
        if (CutsMargins) page = CutMargins(page, Settings.WhiteLevel);
        if (Settings.AlignLongAxis && (page.Shape[3] - page.Shape[2]) * (width - height) < 0)
            page = Engine.TensorPermute(Engine.TensorFlip(page, new[] { 2 }), new[] { 0, 1, 3, 2 });   // A quarter clockwise.
        page = ScaleInto(page, height, width);
        page = Engine.TensorClamp(page, NumOps.Zero, NumOps.FromDouble(Settings.WhiteLevel));   // The bicubic filter overshoots at edges.
        if (Settings.WhiteLevel != 1.0) page = Engine.TensorMultiplyScalar(page, NumOps.FromDouble(1.0 / Settings.WhiteLevel));

        int below = height - page.Shape[2], beside = width - page.Shape[3];
        var random = RandomHelper.Shared;
        int top = _placeAtRandom ? random.Next(below + 1) : below / 2, left = _placeAtRandom ? random.Next(beside + 1) : beside / 2;
        page = Pad(Pad(page, 2, top, below - top), 3, left, beside - left);
        return DocumentTensorOps.NormalizeChannels(Engine, page, Settings.ImageMean, Settings.ImageStd);
    }

    private Tensor<T> Pad(Tensor<T> x, int axis, int before, int after)
    {
        if (before == 0 && after == 0) return x;
        var parts = new List<Tensor<T>>();
        if (before > 0) parts.Add(Black(before));
        parts.Add(x);
        if (after > 0) parts.Add(Black(after));
        return Engine.TensorConcatenate(parts.ToArray(), axis);

        Tensor<T> Black(int size)
        {
            int[] shape = x.Shape.ToArray();
            shape[axis] = size;
            return new Tensor<T>(shape);
        }
    }

    // torchvision's resize of the shorter side (bilinear), then Pillow's thumbnail (bicubic).
    internal static Tensor<T> ScaleInto(Tensor<T> page, int height, int width)
    {
        int h = page.Shape[2], w = page.Shape[3], shorter = Math.Min(height, width);
        if (Math.Min(h, w) != shorter)
        {
            (h, w) = h <= w ? (shorter, (int)((long)shorter * w / h)) : ((int)((long)shorter * h / w), shorter);
            page = ResizeBilinearAntialiased(page, h, w);
        }
        if (h <= height && w <= width) return page;
        double aspect = w / (double)h;
        (h, w) = width / (double)height >= aspect
            ? (height, Closest(height * aspect, n => Math.Abs(aspect - (n / (double)height))))
            : (Closest(width / aspect, n => n == 0 ? 0 : Math.Abs(aspect - (width / (double)n))), width);
        return ResizeBicubic(page, h, w);

        // The whole number next to a size that keeps the shape best.
        static int Closest(double size, Func<int, double> error)
        {
            int low = (int)Math.Floor(size), high = (int)Math.Ceiling(size);
            return Math.Max(error(high) < error(low) ? high : low, 1);
        }
    }

    // Everything outside the smallest box around the dark pixels goes: those below 200 of 255 once the page's gray values span
    // the whole range.
    internal static Tensor<T> CutMargins(Tensor<T> page, double whiteLevel)
    {
        int height = page.Shape[2], width = page.Shape[3], size = height * width;
        double[] values = page.Contiguous().Cast<double>().ToArray();
        var gray = new int[size];
        double toByte = 255.0 / whiteLevel;
        for (int i = 0; i < size; i++)   // Pillow's conversion to gray.
            gray[i] = ((Byte(values[i]) * 19595) + (Byte(values[size + i]) * 38470) + (Byte(values[(2 * size) + i]) * 7471) + 0x8000) >> 16;
        int darkest = gray.Min(), lightest = gray.Max();
        if (darkest == lightest) return page;
        int top = height, bottom = -1, left = width, right = -1;
        for (int i = 0; i < size; i++)
        {
            if ((gray[i] - darkest) / (double)(lightest - darkest) * 255 >= 200) continue;
            int y = i / width, x = i % width;
            top = Math.Min(top, y);
            bottom = y;
            left = Math.Min(left, x);
            right = Math.Max(right, x);
        }
        return AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorSlice(page, new[] { 0, 0, top, left },
            new[] { 1, page.Shape[1], bottom - top + 1, right - left + 1 });

        int Byte(double value) => (int)Math.Round(Math.Min(Math.Max(value * toByte, 0.0), 255.0));
    }

    #endregion

    #region ONNX

    private protected override Tensor<T> EncodeWithGraph(OnnxModel<T> encoder, Tensor<T> pages) =>
        Run(encoder, "last_hidden_state", name => name == "pixel_values" ? pages : null);

    private protected override Func<Tensor<T>, Tensor<T>> OpenGraph(Tensor<T> pages)
    {
        var memory = OnnxEncoder is null ? null : EncodeWithGraph(OnnxEncoder, pages);
        return tokens => Run(TextGraph, "logits", name => name switch
        {
            "pixel_values" => pages,
            "encoder_hidden_states" => memory,
            "decoder_input_ids" or "input_ids" => tokens,
            "decoder_attention_mask" or "attention_mask" => OnesLike(tokens),
            _ => null,
        });
    }

    #endregion

    /// <inheritdoc/>
    public override string GetModelSummary()
    {
        var o = Settings;
        return string.Join(Environment.NewLine,
            $"{ModelName} ({(RunsLayers ? "native" : "ONNX")})",
            $"Page: {o.ImageHeight} x {o.ImageWidth} pixels in patches of {o.PatchSize} x {o.PatchSize}",
            $"Encoder: Swin Transformer, stages of {string.Join(", ", o.EncoderDepths)} blocks, windows of {o.WindowSize} x {o.WindowSize}, {o.EmbedDim} to {o.EmbedDim << (o.EncoderDepths.Length - 1)} wide",
            $"Decoder: mBART, {o.NumDecoderLayers} layers of width {o.HiddenDim} with {o.NumHeads} heads, up to {MaxSequenceLength} of {WordPieces} word pieces");
    }

    private protected ModelMetadata<T> Describe(string name, string description) => new()
    {
        Name = name,
        Description = description,
        FeatureCount = Settings.HiddenDim,
        Complexity = Settings.EncoderDepths.Sum() + Settings.NumDecoderLayers,
        AdditionalInfo = new Dictionary<string, object>
        {
            { "image_height", Settings.ImageHeight },
            { "image_width", Settings.ImageWidth },
            { "patch_size", Settings.PatchSize },
            { "embed_dim", Settings.EmbedDim },
            { "window_size", Settings.WindowSize },
            { "hidden_dim", Settings.HiddenDim },
            { "feed_forward_dim", Settings.FeedForwardDim },
            { "num_decoder_layers", Settings.NumDecoderLayers },
            { "num_heads", Settings.NumHeads },
            { "vocab_size", WordPieces },
            { "use_native_mode", RunsLayers },
        },
        ModelDataProvider = SaveBuiltModel,
    };
}
