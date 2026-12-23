using AiDotNet.ActivationFunctions;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Document.LayoutAware;

/// <summary>What a layout-aware encoder is asked for: which head it has and what its output means.</summary>
public enum LayoutDocumentTask
{
    /// <summary>One score per class for every token: named fields, questions and answers of a form (FUNSD, CORD).</summary>
    TokenClassification,

    /// <summary>For every token, the score that the answer starts and that it ends there (DocVQA).</summary>
    QuestionAnswering,

    /// <summary>One score per class for the whole page (RVL-CDIP).</summary>
    PageClassification,
}

/// <summary>The encoder at the front of a <see cref="LayoutDocumentModelBase{T}"/>'s layers.</summary>
internal interface ILayoutEncoder
{
    /// <summary>How many tokens an input of this shape holds; the rest of the output belongs to the page image.</summary>
    int TokenCount(int[] shape);

    /// <summary>Loads the encoder's tensors under their Hugging Face names, without a prefix.</summary>
    void LoadTorchWeights(TorchTensorSource source);
}

/// <summary>The label a layout-aware model gave to a word.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public sealed class DocumentWordLabel<T>
{
    /// <summary>The word as it was given.</summary>
    public string Word { get; init; } = string.Empty;

    /// <summary>Index of the word on the page.</summary>
    public int Index { get; init; }

    /// <summary>The class with the highest score.</summary>
    public int Label { get; init; }

    /// <summary>The softmax probability of <see cref="Label"/>.</summary>
    public required T Confidence { get; init; }
}

/// <summary>
/// Base of the document models that read words together with their places on the page: it turns words and boxes into token
/// rows, and scores back into labelled words and answers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// These networks do not read the pixels of letters. An OCR engine finds the words and their boxes first; the network then
/// decides what each word means.
/// </para>
/// <para>
/// <b>For Beginners:</b> Give the model the words, where they are, and (if it uses one) the page image. Boxes are (left,
/// top, right, bottom) on a grid from 0 to 1000: divide a pixel position by the page's width or height and multiply by 1000.
/// </para>
/// </remarks>
public abstract partial class LayoutDocumentModelBase<T> : DocumentNeuralNetworkBase<T>
{
    /// <summary>Creates the base with the network's architecture and loss.</summary>
    protected LayoutDocumentModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction, double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    /// <summary>What the model's output means.</summary>
    public LayoutDocumentTask Task => LayoutSettings.Task;

    /// <summary>The shared part of the model's options.</summary>
    private protected abstract LayoutDocumentOptions LayoutSettings { get; }

    /// <summary>Whether the model runs this library's layers (not an ONNX graph).</summary>
    private protected abstract bool RunsLayers { get; }

    /// <summary>Whether the task's head has a hidden tanh layer.</summary>
    private protected abstract bool TwoLayerHead { get; }

    /// <summary>Prefix of the encoder's tensors in a fine-tuned Hugging Face checkpoint, such as <c>lilt.</c>.</summary>
    private protected abstract string CheckpointPrefix { get; }

    /// <inheritdoc/>
    public override DocumentType SupportedDocumentTypes => DocumentType.All;

    /// <inheritdoc/>
    public override bool RequiresOCR => true;

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => RunsLayers;

    /// <inheritdoc/>
    private protected override bool AcceptsPackedLayoutRows => LayoutSettings.PackedLayoutRows;

    /// <summary>The tokenizer of the text, or null when none was given.</summary>
    private protected abstract ITokenizer? TextTokenizer { get; }

    /// <summary>How many separators stand between a question and the page's words: 2 for RoBERTa's vocabularies, 1 for
    /// BERT's.</summary>
    private protected virtual int QuestionSeparators => 1;

    /// <summary>The box of the token that ends a sequence.</summary>
    private protected virtual double[] SeparatorBox => new double[] { 1000, 1000, 1000, 1000 };

    #region Network

    /// <summary>The encoder, or null when custom layers replace the network.</summary>
    private protected ILayoutEncoder? Encoder => Layers.Count > 0 ? Layers[0] as ILayoutEncoder : null;

    private int Outputs => Task == LayoutDocumentTask.QuestionAnswering ? 2 : LayoutSettings.NumClasses;

    /// <summary>The layers after the encoder.</summary>
    /// <param name="dropoutFirst">Whether dropout comes before the head's first projection.</param>
    private protected IEnumerable<ILayer<T>> CreateHead(bool dropoutFirst)
    {
        double rate = LayoutSettings.ClassifierDropoutRate;
        if (dropoutFirst && rate > 0) yield return new DropoutLayer<T>(rate);
        if (TwoLayerHead)
        {
            yield return Dense(LayoutSettings.HiddenDim, new TanhActivation<T>());
            if (rate > 0) yield return new DropoutLayer<T>(rate);
        }
        yield return Dense(Outputs, new IdentityActivation<T>());

        DenseLayer<T> Dense(int outputs, IActivationFunction<T> activation)
        {
            // The official code draws every projection from N(0, 0.02²) with zero biases.
            var layer = new DenseLayer<T>(outputs, activation, new NormalInitializationStrategy<T>(0.0, 0.02));
            layer.ResolveShapesOnly(new[] { LayoutSettings.HiddenDim });
            return layer;
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PrepareInputForTraining(Tensor<T> input) => RunsLayers ? Prepare(input) : base.PrepareInputForTraining(input);

    /// <summary>The input as the encoder reads it: checked token rows, with empty boxes added to plain token ids.</summary>
    private protected virtual Tensor<T> Prepare(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (RunsLayers && Encoder is null) return PreprocessDocument(input);   // Custom layers define their own input.
        if (!IsTokenSequenceInput(input)) return PreprocessDocument(input);
        Tensor<T> rows;
        if (input.Rank >= 2 && input.Shape[input.Rank - 1] == 5 && AcceptsPackedLayoutRows) rows = input;
        else
        {
            // Without boxes every token sits at (0, 0, 0, 0), as in the official code.
            int[] shape = input.Shape.ToArray(), one = shape.Append(1).ToArray(), four = shape.Append(4).ToArray();
            rows = Engine.TensorConcatenate(new[] { Engine.Reshape(input, one), new Tensor<T>(four) }, input.Rank);
        }
        CheckRows(rows);
        return rows;
    }

    /// <summary>Throws unless every id and coordinate of <c>[L, 5]</c> or <c>[B, L, 5]</c> has a row in its table.</summary>
    private protected void CheckRows(Tensor<T> rows)
    {
        double[] values = rows.Cast<double>().ToArray();
        int tokens = rows.Shape[rows.Rank - 2];
        if (tokens == 0 || tokens > MaxSequenceLength)
            throw new ArgumentException($"The page has {tokens} tokens; this model takes 1 to {MaxSequenceLength} (MaxSequenceLength).", nameof(rows));
        for (int i = 0; i < values.Length; i++)
        {
            int limit = i % 5 == 0 ? LayoutSettings.VocabSize : LayoutSettings.MaxBoxPositionEmbeddings;
            if (!(values[i] >= 0 && values[i] < limit))
                throw new ArgumentException($"Token {i / 5} has {(i % 5 == 0 ? "id" : "box coordinate")} {values[i]}; it must be from 0 to {limit - 1}.", nameof(rows));
        }
    }

    /// <summary>Runs a prepared input through the ONNX graph.</summary>
    private protected abstract Tensor<T> RunGraph(Tensor<T> prepared);

    /// <summary>The graph inputs <c>input_ids</c>, <c>bbox</c> and <c>attention_mask</c> for token rows <c>[B, L, 5]</c>.</summary>
    private protected Dictionary<string, Tensor<T>> GraphInputs(Tensor<T> rows)
    {
        int batch = rows.Shape[0], tokens = rows.Shape[1];
        var ids = Engine.Reshape(Engine.TensorSlice(rows, new[] { 0, 0, 0 }, new[] { batch, tokens, 1 }), new[] { batch, tokens });
        return new Dictionary<string, Tensor<T>>
        {
            ["input_ids"] = ids,
            ["bbox"] = Engine.TensorSlice(rows, new[] { 0, 0, 1 }, new[] { batch, tokens, 4 }),
            ["attention_mask"] = Engine.TensorSubtract(Tensor<T>.CreateDefault(new[] { batch, tokens }, NumOps.One),
                Engine.TensorEquals(ids, NumOps.FromDouble(LayoutSettings.PaddingTokenId))),
        };
    }

    /// <summary>The graph's scores in this class's form: starts and ends of an answer as <c>[B, 2, S]</c>.</summary>
    private protected Tensor<T> GraphScores(Dictionary<string, Tensor<T>> inputs)
    {
        var outputs = (OnnxModel ?? throw new InvalidOperationException("The ONNX graph is not loaded.")).Run(inputs);
        if (Task != LayoutDocumentTask.QuestionAnswering) return outputs["logits"];
        var starts = outputs["start_logits"];
        int batch = starts.Shape[0], length = starts.Shape[1];
        return Engine.TensorConcatenate(new[]
        {
            Engine.Reshape(starts, new[] { batch, 1, length }), Engine.Reshape(outputs["end_logits"], new[] { batch, 1, length }),
        }, 1);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var prepared = Prepare(input);
        return RunsLayers ? Forward(prepared) : RunGraph(prepared);
    }

    /// <inheritdoc/>
    protected override Tensor<T> Forward(Tensor<T> input) => Encoder is null ? base.Forward(input) : Run(input, null);

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!RunsLayers || Encoder is null) return base.ForwardForTraining(input);
        MarkTrainingForwardOutsideOwnStep();
        EnsureLayerRandomSeedsWired();
        return Run(input, null);
    }

    private Tensor<T> Run(Tensor<T> input, Action<ILayer<T>, Tensor<T>>? onLayerOutput)
    {
        var encoder = Encoder;
        var x = input;
        foreach (var layer in Layers)
        {
            x = layer.Forward(x);
            onLayerOutput?.Invoke(layer, x);
            if (ReferenceEquals(layer, encoder)) x = HeadInput(x, encoder.TokenCount(input.Shape.ToArray()));
        }
        // Starts and ends as two rows, so the softmax of the loss runs over the positions.
        return encoder is not null && Task == LayoutDocumentTask.QuestionAnswering 
            ? Engine.TensorPermute(x, x.Rank == 3 ? new[] { 0, 2, 1 } : new[] { 1, 0 }) : x;
    }

    // Token classification scores the text (or the patches of a page without text), a page its first position, and a
    // question every position.
    private Tensor<T> HeadInput(Tensor<T> hidden, int tokens)
    {
        int batch = hidden.Shape[0], width = hidden.Shape[hidden.Rank - 1];
        if (hidden.Rank == 2)   // One page of token rows.
            return Task == LayoutDocumentTask.PageClassification ? Engine.TensorSlice(hidden, new[] { 0, 0 }, new[] { 1, width }) : hidden;
        return Task switch
        {
            LayoutDocumentTask.TokenClassification when tokens > 0 && tokens < hidden.Shape[1] =>
                Engine.TensorSlice(hidden, new[] { 0, 0, 0 }, new[] { batch, tokens, width }),
            LayoutDocumentTask.PageClassification =>
                Engine.Reshape(Engine.TensorSlice(hidden, new[] { 0, 0, 0 }, new[] { batch, 1, width }), new[] { batch, width }),
            _ => hidden,
        };
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (!RunsLayers) return base.GetNamedLayerActivations(input);
        var activations = new Dictionary<string, Tensor<T>>();
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            Run(Prepare(input), (layer, output) => activations[$"Layer_{activations.Count}_{layer.GetType().Name}"] = output.Clone());
        }
        finally
        {
            SetTrainingMode(training);
        }
        return activations;
    }

    /// <summary>The checkpoint folder of the options, or null without one. It must exist: a name that is no folder would
    /// otherwise be looked up on Hugging Face, and nothing here downloads a model the user has not chosen.</summary>
    private protected static string? CheckpointFolder(LayoutDocumentOptions options)
    {
        if (options.PretrainedModelPath is not { Length: > 0 } folder) return null;
        if (!Directory.Exists(folder))
            throw new DirectoryNotFoundException($"PretrainedModelPath '{folder}' is not a folder. Download the checkpoint you want to use, check its licence, and pass its folder.");
        return folder;
    }

    /// <summary>Loads encoder and, when it fits, head from a checkpoint folder.</summary>
    private protected void LoadPretrained(string directory)
    {
        var encoder = Encoder ?? throw new InvalidOperationException("PretrainedModelPath loads into this model's own encoder; it cannot load into custom layers.");
        using var file = TorchCheckpointFile.OpenDirectory(directory);
        const string word = "embeddings.word_embeddings.weight";
        string prefix = file.Contains(CheckpointPrefix + word) ? CheckpointPrefix : file.Contains(word)
            ? "" : throw new InvalidDataException($"'{directory}' does not hold this model's encoder: it has neither '{CheckpointPrefix}{word}' nor '{word}'.");
        int stored = 0;
        while (file.Names.Any(name => name.StartsWith($"{prefix}encoder.layer.{stored}.", StringComparison.Ordinal))) stored++;
        if (stored != LayoutSettings.NumLayers) throw new InvalidDataException($"The checkpoint has {stored} encoder layers; set NumLayers to {stored}.");
        encoder.LoadTorchWeights(file.WithNames(name => prefix + name));
        LoadHead(file);
    }

    // A checkpoint that was not fine-tuned for this task and class count has no such head: the new one keeps its initial weights.
    private void LoadHead(TorchTensorSource source)
    {
        var (hidden, output) = HeadNames;
        if (source.ShapeOf($"{output}.weight") is not { Length: 2 } shape || shape[0] != Outputs || shape[1] != LayoutSettings.HiddenDim) return;
        var dense = Layers.OfType<DenseLayer<T>>().ToArray();
        if (TwoLayerHead)
            TorchParameters.Linear(Engine, dense[0], LayoutSettings.HiddenDim, LayoutSettings.HiddenDim, source, $"{hidden}.weight", $"{hidden}.bias");
        TorchParameters.Linear(Engine, dense[dense.Length - 1], LayoutSettings.HiddenDim, Outputs, source, $"{output}.weight", $"{output}.bias");
    }

    /// <summary>Names of the head's projections in a fine-tuned checkpoint; the hidden one counts only with
    /// <see cref="TwoLayerHead"/>.</summary>
    private protected virtual (string Hidden, string Output) HeadNames
    {
        get
        {
            string name = Task == LayoutDocumentTask.QuestionAnswering ? "qa_outputs" : "classifier";
            return ($"{name}.dense", TwoLayerHead ? $"{name}.out_proj" : name);
        }
    }

    /// <summary>Loads encoder and head from tensors under Hugging Face's names.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        (Encoder ?? throw new InvalidOperationException("The model has custom layers.")).LoadTorchWeights(source.WithNames(name => CheckpointPrefix + name));
        LoadHead(source);
    }

    /// <summary>The encoder's hidden states for a raw input.</summary>
    private protected Tensor<T> HiddenStates(Tensor<T> input)
    {
        if (Encoder is not LayerBase<T> encoder)
            throw new NotSupportedException("Hidden states come from this library's own encoder, which an ONNX graph or custom layers replace.");
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return encoder.Forward(Prepare(input));
    }

    #endregion

    #region Words

    /// <summary>The model's scores for token rows <c>[1, L, 5]</c> and an optional raw page image.</summary>
    private protected abstract Tensor<T> ScoreRows(Tensor<T> rows, Tensor<T>? documentImage);

    /// <summary>
    /// Turns words and their boxes into the token rows <c>[1, L, 5]</c> this model reads: (id, left, top, right, bottom).
    /// </summary>
    /// <param name="words">The page's words in reading order.</param>
    /// <param name="boxes">Their boxes <c>[words, 4]</c> on the 0 to 1000 grid.</param>
    /// <param name="question">A question to put before the words, or null.</param>
    /// <returns>The rows. Words that no longer fit into <see cref="DocumentNeuralNetworkBase{T}.MaxSequenceLength"/> are left out.</returns>
    public Tensor<T> EncodeWords(IReadOnlyList<string> words, Tensor<T> boxes, string? question = null) =>
        Tokenize(words, boxes, question).Rows;

    /// <summary>
    /// Labels every word of a page. Needs <see cref="LayoutDocumentTask.TokenClassification"/>.
    /// </summary>
    /// <param name="documentImage">The page image, or null to read the text and its layout only.</param>
    /// <param name="words">The page's words in reading order.</param>
    /// <param name="boxes">Their boxes <c>[words, 4]</c> on the 0 to 1000 grid.</param>
    /// <returns>One label per word, taken from the word's first token as in the official evaluation. Words that no longer fit
    /// into the sequence have none.</returns>
    public IReadOnlyList<DocumentWordLabel<T>> LabelWords(Tensor<T>? documentImage, IReadOnlyList<string> words, Tensor<T> boxes)
    {
        RequireTask(LayoutDocumentTask.TokenClassification, nameof(LabelWords));
        var (rows, wordOfToken) = Tokenize(words, boxes, null);
        var scores = ScoreRows(rows, documentImage);
        int classes = scores.Shape[scores.Rank - 1];
        T[] confidences = Engine.Softmax(Engine.Reshape(scores, new[] { scores.Length / classes, classes }), 1).ToArray();
        double[] probabilities = new Tensor<T>(confidences, new[] { confidences.Length }).Cast<double>().ToArray();
        var labels = new List<DocumentWordLabel<T>>();
        for (int token = 0; token < wordOfToken.Length; token++)
        {
            int word = wordOfToken[token];
            if (word < 0 || word == wordOfToken[token - 1]) continue;
            int best = 0;
            for (int c = 1; c < classes; c++)
                if (probabilities[(token * classes) + c] > probabilities[(token * classes) + best]) best = c;
            labels.Add(new DocumentWordLabel<T>
            {
                Word = words[word],
                Index = word,
                Label = best,
                Confidence = confidences[(token * classes) + best],
            });
        }
        return labels;
    }

    /// <summary>
    /// Answers a question with words of the page. Needs <see cref="LayoutDocumentTask.QuestionAnswering"/>.
    /// </summary>
    /// <param name="documentImage">The page image, or null to read the text and its layout only.</param>
    /// <param name="question">The question.</param>
    /// <param name="words">The page's words in reading order.</param>
    /// <param name="boxes">Their boxes <c>[words, 4]</c> on the 0 to 1000 grid.</param>
    /// <param name="maxAnswerTokens">The longest answer, in tokens.</param>
    /// <returns>The words from the best start to the best end, with the product of both probabilities as confidence.</returns>
    public DocumentQAResult<T> AnswerQuestion(Tensor<T>? documentImage, string question, IReadOnlyList<string> words, Tensor<T> boxes,
        int maxAnswerTokens = 15)
    {
        RequireTask(LayoutDocumentTask.QuestionAnswering, nameof(AnswerQuestion));
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("The question is empty.", nameof(question));
        if (maxAnswerTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maxAnswerTokens));
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var (rows, wordOfToken) = Tokenize(words, boxes, question);
        var scores = ScoreRows(rows, documentImage);   // [1, 2, S]: starts, then ends.
        int length = scores.Shape[scores.Rank - 1];
        double[] logits = scores.Cast<double>().ToArray();
        double[] probabilities = Engine.Softmax(Engine.Reshape(scores, new[] { 2, length }), 1).Cast<double>().ToArray();

        int from = -1, to = -1;
        double best = double.NegativeInfinity;
        for (int start = 0; start < wordOfToken.Length; start++)
        {
            if (wordOfToken[start] < 0) continue;
            for (int end = start; end < Math.Min(wordOfToken.Length, start + maxAnswerTokens) && wordOfToken[end] >= 0; end++)
            {
                double score = logits[start] + logits[length + end];
                if (score > best) (best, from, to) = (score, start, end);
            }
        }
        if (from < 0) throw new ArgumentException("The question leaves no room for the page's words.", nameof(question));
        int first = wordOfToken[from], last = wordOfToken[to];
        double confidence = probabilities[from] * probabilities[length + to];
        T[] places = boxes.ToArray();
        var span = Enumerable.Range(first, last - first + 1).ToArray();
        return new DocumentQAResult<T>
        {
            Question = question,
            Answer = string.Join(" ", span.Select(i => words[i])),
            Confidence = NumOps.FromDouble(confidence),
            ConfidenceValue = confidence,
            Evidence = span.Select(i => new EvidenceRegion<T>
            {
                Text = words[i],
                BoundingBox = new Vector<T>(places.Skip(4 * i).Take(4).ToArray()),
                Relevance = NumOps.FromDouble(confidence),
            }).ToArray(),
            ProcessingTimeMs = watch.Elapsed.TotalMilliseconds,
        };
    }

    /// <summary>Why a question cannot be answered from the image alone.</summary>
    private protected static NotSupportedException WordsNeeded(string model) => new(
        $"{model} answers with words of the page, which an OCR engine has to find first: call AnswerQuestion(image, question, words, boxes).");

    private void RequireTask(LayoutDocumentTask needed, string method)
    {
        if (Task != needed)
            throw new InvalidOperationException($"{method} needs a model with Task = {needed}; this one has {Task}.");
    }

    // [CLS] question [SEP] words [SEP], each word split on its own so that its pieces share its box.
    private (Tensor<T> Rows, int[] WordOfToken) Tokenize(IReadOnlyList<string> words, Tensor<T> boxes, string? question)
    {
        if (words is null) throw new ArgumentNullException(nameof(words));
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (words.Count == 0) throw new ArgumentException("The page has no words.", nameof(words));
        if (boxes.Rank != 2 || boxes.Shape[0] != words.Count || boxes.Shape[1] != 4)
            throw new ArgumentException($"Expected one box (left, top, right, bottom) for each of the {words.Count} words; got [{string.Join(", ", boxes.Shape.ToArray())}].", nameof(boxes));
        double[] places = boxes.Cast<double>().ToArray();
        if (Array.Exists(places, v => !(v >= 0 && v <= 1000)))
            throw new ArgumentException("Box coordinates run from 0 to 1000: scale pixels by 1000 / page width and 1000 / page height.", nameof(boxes));
        var tokenizer = TextTokenizer ?? throw new InvalidOperationException(
            "This model has no tokenizer. Pass the one its weights were trained with to the constructor, for example AutoTokenizer.FromPretrained(folder).");
        int start = Special(tokenizer, tokenizer.SpecialTokens.ClsToken, tokenizer.SpecialTokens.BosToken);
        int end = Special(tokenizer, tokenizer.SpecialTokens.SepToken, tokenizer.SpecialTokens.EosToken);

        var rows = new List<double>();
        var owner = new List<int>();
        void Add(int id, double[] box, int word)
        {
            rows.Add(id);
            rows.AddRange(box);
            owner.Add(word);
        }
        var none = new double[4];
        Add(start, none, -1);
        if (question is not null)
        {
            foreach (int id in Pieces(tokenizer, question)) Add(id, none, -1);
            for (int i = 0; i < QuestionSeparators; i++) Add(end, SeparatorBox, -1);
        }
        if (owner.Count + 2 > MaxSequenceLength)
            throw new ArgumentException($"The question alone fills the {MaxSequenceLength} tokens this model reads.", nameof(question));
        for (int word = 0; word < words.Count; word++)
        {
            var box = new[] { Math.Round(places[4 * word]), Math.Round(places[(4 * word) + 1]), Math.Round(places[(4 * word) + 2]), Math.Round(places[(4 * word) + 3]) };
            var pieces = Pieces(tokenizer, words[word]);
            if (owner.Count + pieces.Count + 1 > MaxSequenceLength) break;
            foreach (int id in pieces) Add(id, box, word);
        }
        Add(end, SeparatorBox, -1);
        return (new Tensor<double>(rows.ToArray(), new[] { 1, owner.Count, 5 }).Cast<T>(), owner.ToArray());
    }

    // Byte-level vocabularies mark the start of a word with the space before it, so every word is encoded with one.
    private static List<int> Pieces(ITokenizer tokenizer, string text) =>
        tokenizer.Encode(" " + text.Trim(), new EncodingOptions { AddSpecialTokens = false }).TokenIds;

    private static int Special(ITokenizer tokenizer, params string[] names)
    {
        foreach (string name in names)
            if (!string.IsNullOrEmpty(name) && tokenizer.Vocabulary.ContainsToken(name)) return tokenizer.Vocabulary.GetTokenId(name);
        throw new InvalidOperationException($"The tokenizer's vocabulary has none of the tokens {string.Join(", ", names)}.");
    }

    #endregion
}
