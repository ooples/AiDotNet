using System.Runtime.CompilerServices;
using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// The base of models that talk about images in text: a decoder reads the conversation with the images' features in place,
/// and writes the answer. A model supplies its decoder, its tokenizer and how it lays out a conversation; answering
/// questions, chatting, streaming and training on captions work the same for all of them.
/// </summary>
/// <remarks><b>For Beginners:</b> Ask one question with <see cref="Answer"/>, or hold a conversation with
/// <see cref="GetResponseAsync"/>, where messages can contain images.</remarks>
/// <typeparam name="T">The numeric type.</typeparam>
public abstract partial class VisualChatModelBase<T> : VisionLanguageModelBase<T>, IVisualQuestionAnswerer<T>, IChatClient<T>
{
    // The scored-out label of Hugging Face's losses.
    private const int Ignored = -100;

    private ITokenizer? _textCodec;

    // The tokenizer a loaded file holds. The model's options come first: their Tokenizer can be one a file cannot hold.
    private TokenizerState? _savedTokenizer;
    private bool _disposed;

    /// <summary>Set to true before training to supply first-token probabilities shaped [batch, vocabulary].
    /// By default targets are caption token IDs, even when their length equals the vocabulary size.</summary>
    public bool TrainOnFirstTokenScores { get; set; }

    /// <summary>Creates the base.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="lossFunction">Defaults to next-token cross-entropy. A configured loss receives one row
    /// per scored token, with logits and a distribution over the vocabulary. Caption labels are one-hot and
    /// padding is excluded. Probability-based cross-entropy losses receive softmax probabilities.</param>
    /// <param name="maxGradNorm">The gradient-norm limit.</param>
    protected VisualChatModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction = null, double maxGradNorm = 1.0)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(classAxis: 1), maxGradNorm)
    {
        if (lossFunction is not null) ValidateTokenLoss(lossFunction);
    }

    /// <inheritdoc/>
    protected override void ValidateLossFunctionOverride(ILossFunction<T> lossFunction)
        => ValidateTokenLoss(lossFunction);

    private static void ValidateTokenLoss(ILossFunction<T> lossFunction)
    {
        if (lossFunction is not LossFunctionBase<T> || lossFunction is CTCLoss<T>
            || lossFunction is CrossEntropyWithLogitsLoss<T> { ClassAxis: not (null or 1 or -1) })
            throw new ArgumentException(
                $"{lossFunction.GetType().Name} must support a scalar tape loss over [tokens, vocabulary] " +
                "with the vocabulary on axis 1 and padding already excluded.", nameof(lossFunction));
    }

    // ---- What a model supplies ----

    /// <summary>The decoder that reads the prompt and writes the text; an error where the model has none.</summary>
    private protected abstract LlamaNetwork<T> Decoder { get; }

    /// <summary>The tokenizer from the model's options, or null.</summary>
    private protected abstract ITokenizer? ConfiguredTokenizer { get; }

    /// <summary>The published checkpoint from the model's options, or null.</summary>
    private protected abstract PretrainedSource? PretrainedSource { get; }

    /// <summary>
    /// Writes a conversation as the official code does, up to where the model's answer begins. The model encodes the turns'
    /// images itself and adds the features with <c>prompt.Features</c>.
    /// </summary>
    private protected abstract void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns);

    /// <summary>The published generation settings.</summary>
    private protected abstract TextGenerationOptions PublishedGeneration { get; }

    /// <summary>The published settings for a prompt with this many images, where they depend on it.</summary>
    private protected virtual TextGenerationOptions PublishedGenerationFor(int images) => PublishedGeneration;

    /// <summary>The most positions the decoder reads, prompt and answer together.</summary>
    private protected abstract int ContextLength { get; }

    /// <summary>The token that ends an answer in training; the tokenizer's end token unless overridden.</summary>
    private protected virtual string EndToken => RequireTokenizer().SpecialTokens.EosToken;

    /// <summary>The tokens that end an answer; <see cref="EndToken"/> unless overridden.</summary>
    private protected virtual IReadOnlyCollection<int> EndTokenIds => new[] { TokenId(EndToken) };

    /// <summary>The layers training changes; null for all of them.</summary>
    private protected virtual IReadOnlyList<LayerBase<T>>? TrainableLayers => null;

    /// <summary>Whether the repetition rules count the prompt as already written, as the model's official code has it.</summary>
    private protected virtual bool RepetitionCountsPrompt => true;

    /// <summary>Why the model cannot write text yet, or null when its text matches the official code.</summary>
    private protected virtual string? TextUnavailableReason => null;

    /// <summary>The question that goes with an image when the model is trained or run on images alone.</summary>
    private protected virtual string ImageQuestion => string.Empty;

    /// <summary>The rank of one input without a batch axis: 3 for an image <c>[3, height, width]</c>.</summary>
    private protected virtual int InputRank => 3;

    /// <summary>What <see cref="RequireInput"/> accepts, for its error.</summary>
    private protected virtual string InputDescription => "An image must be RGB, [3, height, width]";

    /// <summary>Whether a tensor of rank <see cref="InputRank"/> is an input the model reads. A model that reads something
    /// other than images, such as point clouds, overrides this with the two members above.</summary>
    private protected virtual bool AcceptsInput(Tensor<T> input) => input.Shape[0] == 3;

    // ---- Answering ----

    /// <summary>The model's name in chat responses.</summary>
    public virtual string ModelId => PretrainedSource?.ToString() ?? GetType().Name.Split('`')[0];

    /// <inheritdoc/>
    public string Answer(IReadOnlyList<Tensor<T>> images, string question, TextGenerationOptions? options = null) =>
        AnswerImages(images, question, options, tiledImage: false);

    /// <summary>Preserves the distinction between separate images and tiles of one source image.</summary>
    private protected string AnswerImages(IReadOnlyList<Tensor<T>> images, string question, TextGenerationOptions? options, bool tiledImage)
    {
        var turn = Question(images, question, tiledImage);
        var (sequence, decoding) = Run(new[] { turn }, options, 1, reportsTokens: false)[0];
        return GeneratedTextBuilder.Text(sequence, RequireTokenizer(), decoding.StopSequences, trim: true);
    }

    /// <inheritdoc/>
    public IReadOnlyList<GeneratedText> AnswerAlternatives(
        IReadOnlyList<Tensor<T>> images, string question, int count, TextGenerationOptions? options = null) =>
        Run(new[] { Question(images, question) }, options, count, reportsTokens: true)
            .Select(run => GeneratedTextBuilder.Build(run.Sequence, RequireTokenizer(), run.Decoding.StopSequences, trim: true)).ToList();

    /// <summary>Answers a conversation. Messages can hold images given as bytes.</summary>
    /// <param name="messages">The conversation so far.</param>
    /// <param name="options">Length, sampling and stop settings. Tools and structured output are not supported.</param>
    /// <param name="cancellationToken">Stops before the next token.</param>
    public Task<ChatResponse> GetResponseAsync(IReadOnlyList<ChatMessage> messages, ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var prompt = Prompt(Turns(messages));
        var decoding = Resolve(Convert(options), prompt, 1, reportsTokens: false);
        var generator = Generator(prompt, decoding, cancellationToken, out _);
        var sequence = generator.Generate(1, _ => string.Empty)[0];
        string text = GeneratedTextBuilder.Text(sequence, RequireTokenizer(), decoding.StopSequences, trim: true);
        return Task.FromResult(new ChatResponse(ChatMessage.Assistant(text), Finish(sequence.StopReason),
            new ChatUsage(prompt.Length, sequence.Tokens.Length), ModelId));
    }

    /// <summary>Answers a conversation piece by piece, as the text is written.</summary>
    /// <param name="messages">The conversation so far.</param>
    /// <param name="options">Length, sampling and stop settings. Tools and structured output are not supported.</param>
    /// <param name="cancellationToken">Stops before the next token.</param>
    /// <remarks>With beam search the whole text comes at once, because only the end decides which one it is.</remarks>
    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IReadOnlyList<ChatMessage> messages,
        ChatOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await Task.CompletedTask.ConfigureAwait(false);
        var prompt = Prompt(Turns(messages));
        var decoding = Resolve(Convert(options), prompt, 1, reportsTokens: false);
        var generator = Generator(prompt, decoding, cancellationToken, out _);
        yield return new ChatResponseUpdate(role: ChatRole.Assistant);
        if (decoding.BeamCount > 1)
        {
            var sequence = generator.Generate(1, _ => string.Empty)[0];
            string whole = GeneratedTextBuilder.Text(sequence, RequireTokenizer(), decoding.StopSequences, trim: true);
            if (whole.Length > 0) yield return ChatResponseUpdate.ForText(whole);
            yield return ChatResponseUpdate.ForFinish(Finish(sequence.StopReason), new ChatUsage(prompt.Length, sequence.Tokens.Length));
            yield break;
        }

        var written = new List<int>();
        int tokens = 0, sent = 0;
        foreach (var (token, ended) in generator.Stream())
        {
            tokens++;
            if (!decoding.StopTokenIds.Contains(token)) written.Add(token);
            string text = RequireTokenizer().Decode(written, skipSpecialTokens: true);
            int cut = TextGenerator.FirstStop(text, decoding.StopSequences);
            if (cut >= 0) text = text.Substring(0, cut);
            // Held back until the text goes on or ends: white space, half a character, and what may begin a stop sequence.
            int ready = ended is null ? Ready(text, decoding.StopSequences) : text.TrimEnd().Length;
            // The white space at the start is left out only now: a stop sequence may begin with it.
            int start = Math.Max(sent, text.Length - text.TrimStart().Length);
            if (ready > start)
            {
                yield return ChatResponseUpdate.ForText(text.Substring(start, ready - start));
                sent = ready;
            }
            if (ended is { } reason)
                yield return ChatResponseUpdate.ForFinish(Finish(reason), new ChatUsage(prompt.Length, tokens));
        }
    }

    // How much of an unfinished text is certain.
    private static int Ready(string text, IReadOnlyList<string> stops)
    {
        int ready = text.TrimEnd('\uFFFD').TrimEnd().Length;
        foreach (var stop in stops)
            for (int length = Math.Min(stop.Length - 1, text.Length); length > 0; length--)
                if (string.CompareOrdinal(text, text.Length - length, stop, 0, length) == 0)
                {
                    ready = Math.Min(ready, text.Substring(0, text.Length - length).TrimEnd().Length);
                    break;
                }
        return ready;
    }

    /// <summary>
    /// Answers a conversation and hands out the decoder's hidden state <c>[tokens, hidden]</c> behind each written token, for
    /// models that read boxes, masks or actions from them. Row i is the state token i was chosen from; the state after
    /// reading token i is row i + 1.
    /// </summary>
    private protected (GeneratedText Text, Tensor<T> HiddenStates) AnswerWithHiddenStates(
        IReadOnlyList<VisualChatTurn<T>> turns, TextGenerationOptions? options = null)
    {
        var prompt = Prompt(turns);
        var decoding = Resolve(options, prompt, 1, reportsTokens: true);
        var generator = Generator(prompt, decoding, default, out var state, keepHidden: true);
        var sequence = generator.Generate(1, _ => string.Empty)[0];
        return (GeneratedTextBuilder.Build(sequence, RequireTokenizer(), decoding.StopSequences, trim: true), state.HiddenStates(sequence));
    }

    private List<(GeneratedSequence Sequence, TextDecoding Decoding)> Run(
        IReadOnlyList<VisualChatTurn<T>> turns, TextGenerationOptions? options, int count, bool reportsTokens)
    {
        var prompt = Prompt(turns);
        var decoding = Resolve(options, prompt, count, reportsTokens);
        return Generator(prompt, decoding, default, out _)
            .Generate(count, sequence => GeneratedTextBuilder.Text(sequence, RequireTokenizer(), decoding.StopSequences, trim: true))
            .Select(sequence => (sequence, decoding)).ToList();
    }

    private TextDecoding Resolve(TextGenerationOptions? options, VisualPrompt<T> prompt, int count, bool reportsTokens) =>
        TextDecoding.Resolve(options, PublishedGenerationFor(prompt.Images), EndTokenIds, count, ContextLength - prompt.Length, reportsTokens);

    private VisualPrompt<T> Prompt(IReadOnlyList<VisualChatTurn<T>> turns)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) throw new NotSupportedException($"{ModelId} answers in text only in native mode.");
        if (TextUnavailableReason is { } reason) throw new NotSupportedException(reason);
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        var prompt = new VisualPrompt<T>(RequireTokenizer(), Decoder.Configuration.Hidden);
        WritePrompt(prompt, turns);
        return prompt;
    }

    private TextGenerator Generator(VisualPrompt<T> prompt, TextDecoding decoding, CancellationToken cancellation,
        out LlamaDecodingState<T> state, bool keepHidden = false)
    {
        using var _ = new NoGradScope<T>();
        cancellation.ThrowIfCancellationRequested();
        var (axes, next) = prompt.Positions();
        state = new LlamaDecodingState<T>(Decoder, Engine, prompt.Embed(Decoder, Engine), nextPosition: next, keepHidden: keepHidden,
            axisPositions: axes);
        return new TextGenerator(state, decoding, RepetitionCountsPrompt ? prompt.AllIds : Array.Empty<int>(), EndTokenIds,
            ids => RequireTokenizer().Decode(ids.ToList(), skipSpecialTokens: true), TextGenerator.RandomFor(decoding.Seed), cancellation);
    }

    // ---- Conversations ----

    private VisualChatTurn<T> Question(IReadOnlyList<Tensor<T>> images, string question, bool tiledImage = false)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("A question is required.", nameof(question));
        foreach (var image in images) RequireInput(image, nameof(images));
        return new VisualChatTurn<T>(ChatRole.User,
            images.Select(image => new VisualChatPart<T>(null, image)).Append(new VisualChatPart<T>(question, null)).ToList()) { IsTiledImage = tiledImage };
    }

    /// <summary>Refuses a tensor that is not one of the model's inputs.</summary>
    private protected void RequireInput(Tensor<T> input, string parameter)
    {
        if (input is null) throw new ArgumentNullException(parameter);
        if (input.Rank != InputRank || input.Length == 0 || !AcceptsInput(input))
            throw new ArgumentException($"{InputDescription}; got [{string.Join(", ", input.Shape.ToArray())}].", parameter);
    }

    private static List<VisualChatTurn<T>> Turns(IReadOnlyList<ChatMessage> messages)
    {
        if (messages is null) throw new ArgumentNullException(nameof(messages));
        if (messages.Count == 0) throw new ArgumentException("At least one message is required.", nameof(messages));
        if (messages.Any(message => message is null))
            throw new ArgumentException("A conversation cannot contain a null message.", nameof(messages));
        return messages.Select(message => new VisualChatTurn<T>(message.Role, message.Contents.Select(content => content switch
        {
            null => throw new ArgumentException("A message cannot contain a null part.", nameof(messages)),
            TextContent text => new VisualChatPart<T>(text.Text, null),
            ImageContent { Data: { } data } => new VisualChatPart<T>(null, ImageHelper<T>.DecodeRgb(data)),
            ImageContent => throw new NotSupportedException(
                "The image is given as a web address, which this model does not fetch. Pass its bytes with ImageContent.FromBytes."),
            _ => throw new NotSupportedException($"The model reads text and images, not {content.GetType().Name}."),
        }).ToList())).ToList();
    }

    private static TextGenerationOptions Convert(ChatOptions? options)
    {
        if (options is null) return new TextGenerationOptions();
        if (options.Tools is { Count: > 0 } && options.ToolChoice != ToolChoiceMode.None)
            throw new NotSupportedException("The model does not call tools. Leave out ChatOptions.Tools, or set ToolChoice to None.");
        if (options.ResponseFormat is { } format && format != ChatResponseFormatKind.Text)
            throw new NotSupportedException($"The model cannot guarantee the response format '{format}'; only plain text is supported.");
        // Chat callers send one set of options to every provider, so with a temperature of 0 the other sampling values are
        // dropped here instead of being an error.
        bool greedy = options.Temperature == 0;
        return new TextGenerationOptions
        {
            Temperature = options.Temperature,
            TopK = greedy ? null : options.TopK,
            TopP = greedy ? null : options.TopP,
            Seed = greedy ? null : options.Seed,
            MaxNewTokens = options.MaxOutputTokens,
            StopSequences = options.StopSequences,
        };
    }

    private static ChatFinishReason Finish(StopReason reason) =>
        reason == StopReason.MaxLength ? ChatFinishReason.Length : ChatFinishReason.Stop;

    // A property named Tokenizer would bind to GOTOCR2's optional constructor argument when
    // cloning. Resolving text assets is only valid for text operations, including on a clone.
    private ITokenizer RequireTokenizer() => _textCodec ??= OpenTokenizer();

    private bool HasTokenizer => ConfiguredTokenizer is not null || _savedTokenizer is not null || PretrainedSource is not null;

    /// <summary>Stores the tokenizer with the weights, so that the loaded model reads and writes text.</summary>
    protected override void SerializeNetworkSpecificData(BinaryWriter writer)
    {
        base.SerializeNetworkSpecificData(writer);
        var bytes = TokenizerToSave()?.ToBytes() ?? Array.Empty<byte>();
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    private TokenizerState? TokenizerToSave()
    {
        if ((_textCodec ?? ConfiguredTokenizer) is { } tokenizer) return TokenizerState.Record(tokenizer);
        if (_savedTokenizer is not null || PretrainedSource is null) return _savedTokenizer;
        try
        {
            return TokenizerState.Record(RequireTokenizer());
        }
        catch (FileNotFoundException)
        {
            return null;   // weights published without a tokenizer
        }
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">The saved model used a tokenizer of the user's own, which a file cannot
    /// hold, and this model's options name none.</exception>
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        int length = reader.ReadInt32();
        var bytes = length >= 0 ? reader.ReadBytes(length) : Array.Empty<byte>();
        if (bytes.Length != length) throw new InvalidDataException("The saved model ends within its tokenizer.");
        var saved = length > 0 ? TokenizerState.FromBytes(bytes) : null;
        if (saved is { IsCustom: true })
        {
            if (ConfiguredTokenizer is null)
                throw new InvalidOperationException($"The saved {ModelId} used a tokenizer of type {saved.CustomType}, which a file cannot hold: "
                    + "create the model with that tokenizer as Tokenizer in its options, and load the file into it.");
            saved = null;
        }
        _savedTokenizer = saved;
        _textCodec = null;
    }

    private ITokenizer OpenTokenizer()
    {
        var tokenizer = ConfiguredTokenizer
            ?? _savedTokenizer?.ToTokenizer()
            ?? (PretrainedSource is { } source ? PretrainedFiles.OpenTokenizer(source) : null)
            ?? throw new InvalidOperationException($"{ModelId} needs a tokenizer for text: set Pretrained or Tokenizer in its options.");
        if (tokenizer.VocabularySize > Decoder.Configuration.VocabSize)
            throw new InvalidOperationException(
                $"The tokenizer has {tokenizer.VocabularySize} tokens, but the model reads {Decoder.Configuration.VocabSize}.");
        return tokenizer;
    }

    /// <summary>The id of a token by its text; an error when the tokenizer does not have it.</summary>
    private protected int TokenId(string token) =>
        !string.IsNullOrEmpty(token) && RequireTokenizer().Vocabulary.ContainsToken(token)
            ? RequireTokenizer().Vocabulary.GetTokenId(token)
            : throw new InvalidOperationException($"The tokenizer has no token '{token}', which {ModelId} needs.");

    // ---- Running and training on images ----

    // One input, or a batch of them, as one conversation each.
    private List<VisualPrompt<T>> ImagePrompts(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        bool batched = input.Rank == InputRank + 1 && input.Length > 0;
        int batch = batched ? input.Shape[0] : 1;
        var prompts = new List<VisualPrompt<T>>();
        for (int i = 0; i < batch; i++)
        {
            var image = batched ? Engine.Reshape(Engine.TensorNarrow(input, 0, i, 1), input.Shape.ToArray().Skip(1).ToArray()) : input;
            RequireInput(image, nameof(input));
            var parts = new List<VisualChatPart<T>> { new(null, image) };
            if (ImageQuestion.Length > 0) parts.Add(new VisualChatPart<T>(ImageQuestion, null));
            // Training on token ids needs no tokenizer: the answer then follows the image alone.
            var prompt = new VisualPrompt<T>(
                HasTokenizer ? RequireTokenizer() : null, Decoder.Configuration.Hidden);
            WritePrompt(prompt, new[] { new VisualChatTurn<T>(ChatRole.User, parts) });
            prompts.Add(prompt);
        }
        return prompts;
    }

    // The scores [batch, vocabulary] of the first token of each image's answer.
    private Tensor<T> FirstTokenLogits(Tensor<T> input)
    {
        var rows = ImagePrompts(input).Select(prompt =>
        {
            var logits = Decoder.Forward(prompt.Embed(Decoder, Engine), attentionMask: null, positionIds: null, cache: null, lastLogitsOnly: true,
                    axisPositions: prompt.Positions().Axes).Logits
                ?? throw new InvalidOperationException("The decoder has no language-model head.");
            return Engine.Reshape(logits, new[] { 1, logits.Shape[2] });
        }).ToArray();
        return rows.Length == 1 ? rows[0] : Engine.TensorConcatenate(rows, 0);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(input);
        SetTrainingMode(false);
        return FirstTokenLogits(input);
    }

    /// <summary>Image resizing reads host pixels, so each training step must evaluate it with its current input.</summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode ? base.ForwardForTraining(input) : FirstTokenLogits(input);
    }

    /// <summary>
    /// Training on images with their answers: the target holds each image's answer as token ids <c>[batch, length]</c>,
    /// negative ids being padding, or how likely each token is to come first, <c>[batch, vocabulary]</c>. Only the answer is
    /// scored, averaged over all its tokens.
    /// </summary>
    /// <remarks>Set <see cref="TrainOnFirstTokenScores"/> to train on probabilities. A caption can have
    /// the same shape and values as a one-hot distribution, so neither determines the target format.</remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expected)
    {
        if (IsOnnxMode) return null;
        return new[] { new Training.TrainingObjective<T>(new[] { input, expected }, data => AnswerLoss(data[0], data[1])) };
    }

    private Tensor<T> AnswerLoss(Tensor<T> images, Tensor<T> expected)
    {
        int batch = images.Rank == 4 ? images.Shape[0] : 1, vocabulary = Decoder.Configuration.VocabSize;
        // Preserve the sparse label path for standard CE. A derived loss may implement different
        // semantics, so it must receive its own ComputeTapeLoss call along with other custom losses.
        bool standard = LossFunction.GetType() == typeof(CrossEntropyWithLogitsLoss<T>);
        if (TrainOnFirstTokenScores)
        {
            if (expected.Rank != 2 || expected.Shape[0] != batch || expected.Shape[1] != vocabulary)
                throw new ArgumentException($"First-token scores must have shape [{batch}, {vocabulary}].", nameof(expected));
            var logits = FirstTokenLogits(images);
            return standard ? SoftTargetCrossEntropy(logits, expected, 1.0 / batch) : ConfiguredTokenLoss(logits, expected);
        }
        if (expected.Rank > 2 || expected.Length == 0 || expected.Length % batch != 0 || (expected.Rank == 2 && expected.Shape[0] != batch))
            throw new ArgumentException($"The target must hold token ids for {batch} images; got [{string.Join(", ", expected.Shape.ToArray())}].", nameof(expected));

        int length = expected.Length / batch;
        var ids = TokenIds(expected, id => id < 0 ? Ignored
            : id < vocabulary ? id : throw new ArgumentOutOfRangeException(nameof(expected), $"Token id {id} is outside [0, {vocabulary})."));
        int scored = ids.Count(id => id != Ignored);
        if (scored == 0) throw new ArgumentException("The target holds only padding.", nameof(expected));
        var prompts = ImagePrompts(images);
        var customRows = standard ? null : new List<Tensor<T>>(batch);
        Tensor<T>? total = null;
        for (int i = 0; i < batch; i++)
        {
            var answer = ids.Skip(i * length).Take(length).ToArray();
            int count = Array.FindLastIndex(answer, id => id != Ignored) + 1;
            if (count == 0) continue;
            if (answer.Take(count).Contains(Ignored))
                throw new ArgumentException("Padding (a negative id) may only follow an answer.", nameof(expected));
            var prompt = prompts[i].Embed(Decoder, Engine);
            int start = prompt.Shape[1];
            if (start + count - 1 > ContextLength)
                throw new ArgumentException($"The prompt and answer ({start + count - 1} tokens) exceed the context of {ContextLength}.", nameof(expected));
            // The answer's last token is only predicted, never read.
            var sequence = count == 1 ? prompt
                : Engine.TensorConcatenate(new[] { prompt, Decoder.Embed(VisualPrompt<T>.Row(answer.Take(count - 1).ToArray())) }, 1);
            var logits = Decoder.Forward(sequence, attentionMask: null, positionIds: null, cache: null, lastLogitsOnly: false,
                axisPositions: prompts[i].Positions(count - 1).Axes).Logits ?? throw new InvalidOperationException("The decoder has no language-model head.");
            var rows = Engine.Reshape(Engine.TensorNarrow(logits, 1, start - 1, count), new[] { count, vocabulary });
            if (customRows is not null)
            {
                customRows.Add(rows);
                continue;
            }
            // Each mean weighted by its share of the tokens gives the mean over all of them.
            var loss = Engine.TensorMultiplyScalar(TokenCrossEntropy(rows, answer.Take(count).ToArray()), NumOps.FromDouble((double)count / scored));
            total = total is null ? loss : Engine.TensorAdd(total, loss);
        }
        if (customRows is not null)
        {
            // Evaluate once across the batch. Per-caption averaging would change a custom reduction.
            var tokens = ids.Where(id => id != Ignored).ToArray();
            var labels = Engine.TensorOneHot<T>(new Tensor<int>(tokens, new[] { scored }), vocabulary);
            return ConfiguredTokenLoss(customRows.Count == 1 ? customRows[0] : Engine.TensorConcatenate(customRows.ToArray(), 0), labels);
        }
        return total ?? throw new ArgumentException("The target holds only padding.", nameof(expected));
    }

    private Tensor<T> ConfiguredTokenLoss(Tensor<T> logits, Tensor<T> labels)
    {
        var loss = (LossFunctionBase<T>)LossFunction;
        var scores = loss is CategoricalCrossEntropyLoss<T> or BinaryCrossEntropyLoss<T>
            ? Engine.TensorSoftmax(logits, 1) : logits;
        var value = loss.ComputeTapeLoss(scores, labels);
        if (value.Length != 1)
            throw new InvalidOperationException(
                $"{loss.GetType().Name} returned {value.Length} values. Visual chat training requires " +
                "one scalar loss over [tokens, vocabulary].");
        return value;
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (!IsOnnxMode && Layers.Count > 0) Decoder.Training = isTraining;
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        if (TrainableLayers is not { } layers) return candidates;
        var trained = new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(layers.ToList()),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return candidates.Where(trained.Contains).ToList();
    }

    /// <inheritdoc/>
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(
        int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared) =>
        declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || TrainableLayers is not { } layers
            || layers.Any(layer => ReferenceEquals(layer, Layers[layerIndex]))
            ? declared
            : AiDotNet.Models.Parameters.ParameterSlotRole.Frozen;

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">The file holds another network, such as one saved by release 0.236.1 or
    /// earlier, before these models had their published layers. The model stays as it was.</exception>
    public override void Deserialize(Stream source)
    {
        if (!IsOnnxMode && !SerializedArchitectureAdoption.IsActive && Layers.Count > 0 && SavedNetworkHeader.Read(Architecture, source) is { } saved)
        {
            var first = Layers[0].GetType();
            if (saved.Layers != Layers.Count || saved.FirstType != DeserializationHelper.GetLayerTypeIdentity(
                    first.IsGenericType ? first.GetGenericTypeDefinition() : first))
                throw new NotSupportedException(
                    $"The file holds a network of {saved.Layers} layers, but {GetType().Name.Split('`')[0]} with these options has {Layers.Count}. "
                    + "Either the options differ from the saved model's, or the file comes from release 0.236.1 or earlier, whose network was "
                    + "a different one: its weights cannot be used. Load the published weights with Pretrained, or train the model again.");
        }
        base.Deserialize(source);
    }

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes()
    {
        // The layers do not run one after the other; the network gives each its shape when it is built.
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <summary>
    /// Refuses a checkpoint whose configuration differs from the options in a way the weights' shapes do not show. A path
    /// separates nested names with dots; an absent entry is not checked.
    /// </summary>
    private protected static void RequireConfig(Newtonsoft.Json.Linq.JObject config, PretrainedSource source,
        params (string Path, double Expected, string Option)[] entries)
    {
        foreach (var (path, expected, option) in entries)
            if (config.SelectToken(path) is Newtonsoft.Json.Linq.JValue { Value: not null } value && (double)value != expected)
                throw new ArgumentException($"{source} has {path} {(double)value}, but {option} is {expected}.");
    }

    private protected void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        _disposed = true;
        base.Dispose(disposing);
    }
}
