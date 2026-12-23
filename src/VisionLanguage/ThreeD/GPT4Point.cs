using System.Text.RegularExpressions;
using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// GPT4Point (Qi et al. 2024): describes 3D objects given as point clouds and answers questions about them, and in its first stage
/// compares point clouds with text, to classify and retrieve them.
/// </summary>
/// <remarks>
/// <para>
/// A frozen Point-BERT encodes the cloud, 32 learned queries of a BLIP-2 querying transformer read the encoding, and either the
/// queries are compared with text (<see cref="GPT4PointStage.Alignment"/>) or a frozen OPT writes about them
/// (<see cref="GPT4PointStage.Understanding"/>). It follows the released code (MIT) and reads its weights.
/// </para>
/// <para>
/// Three things differ from that code. The first of the points the encoder groups is the cloud's first instead of a random one, so
/// that answers repeat. In training the frozen encoder runs as it does afterwards, while the released loop leaves its batch
/// statistics and stochastic depth active. And the released data pipeline drops, scales, shifts and turns the points of each
/// training sample at random; do that to your samples if you want it. The paper's third branch, which steers Point-E's diffusion
/// with the queries, has no released code and is not part of this class.
/// </para>
/// <para><b>For Beginners:</b> Give it the points of a scanned object, with colors, and it says what the object is.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var model = new GPT4Point&lt;float&gt;(architecture, new GPT4PointOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("alexzyqi/GPT4Point"),
///     TextModel = PretrainedSource.HuggingFace("facebook/opt-2.7b"),
/// });
/// string caption = model.Caption(points);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "GPT4Point: A Unified Framework for Point-Language Understanding and Generation",
    "https://arxiv.org/abs/2312.02980",
    Year = 2024,
    Authors = "Zhangyang Qi et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.05, ReferenceBatchSize = 32,
                WarmupSteps = 2000, MinLearningRate = 1e-5, Epochs = 10, Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Qi et al. 2024, section 5.1: AdamW, a learning rate of 1e-4, a weight decay of 0.05, a batch size of 32 and "
                        + "10 epochs for each stage. The warmup of 2000 steps (5000 in the first stage) and the cosine decay to 1e-5 are "
                        + "the released configurations'.")]
public partial class GPT4Point<T> : VisualChatModelBase<T>, ISampleObjectiveModel<T, PointTextBatch<T>>
{
    private const string BeginText = "</s>", BeginCaption = "[DEC]", CaptionPrompt = "a 3D point cloud of";
    private static readonly Regex Punctuation = new("([.!\"()*#:;~])", RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));
    private static readonly Regex Spaces = new(@"\s{2,}", RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));

    private static readonly IReadOnlyList<string>
        AlignedWeights = new[] { "gpt4point_pretrain_stage1_cap3d.pth", "blip2_pretrained.pth" },
        UnderstandingWeights = new[] { "gpt4point_pretrain_stage2_opt2.7b.pth", "gpt4point_pretrain_stage1_cap3d.pth" },
        EncoderWeights = new[] { "point_encoder_pointbert_wcolor.pth" };

    private readonly GPT4PointOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _random;
    private Gpt4PointNetwork<T>? _network;

    /// <summary>Builds one stage of the model from its options, with the published weights when they name them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published second stage's sizes.</param>
    /// <param name="optimizer">The optimizer; null for the released AdamW.</param>
    public GPT4Point(NeuralNetworkArchitecture<T> architecture, GPT4PointOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, maxGradNorm: (options ??= new GPT4PointOptions()).MaxGradNorm)
    {
        _options = options;
        Options = _options;
        Validate(_options);
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        DrawNegative = Draw;
        base.EmbeddingDim = Aligns ? _options.EmbeddingDim : _options.DecoderDim;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            warmupStepsOverride: _options.WarmupSteps is { } steps ? (steps == 0 ? -1 : steps) : Aligns ? 5000 : 2000, learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay);
        if (_optimizer?.GetOptions() is AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> adamW)
        {
            adamW.IsBias = weights => ReferenceEquals(weights, _network?.HeadBias);
            if (optimizer is null)
            {
                adamW.ExcludeBiasFromWeightDecay = true;
                adamW.EnableGradientClipping = _options.MaxGradNorm > 0;
                if (_options.MaxGradNorm > 0) adamW.MaxGradientNorm = _options.MaxGradNorm;
            }
        }
        InitializeLayers();
    }

    /// <summary>Draws one index from unnormalized weights: which wrong pair the matching loss sees.</summary>
    internal Func<double[], int> DrawNegative { get; set; }

    private bool Aligns => _options.Stage == GPT4PointStage.Alignment;

    private Gpt4PointNetwork<T> Network => _network ?? throw new InvalidOperationException("The network is not built yet.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder =>
        Network.Decoder ?? throw new NotSupportedException(TextUnavailableReason ?? "This model has no language model.");

    private protected override bool HasDecoder => _network?.Decoder is not null;

    private protected override string? TextUnavailableReason => Aligns
        ? "GPT4Point's first stage compares point clouds with text and writes none. Build it with Stage = GPT4PointStage.Understanding for captions and answers."
        : null;

    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.TextModel;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override IReadOnlyList<LayerBase<T>> TrainableLayers => Network.Trained;
    private protected override IReadOnlyList<string> OwnTokens => Aligns ? new[] { BeginCaption } : Array.Empty<string>();
    private protected override string ImageQuestion => CaptionPrompt;
    private protected override bool RepetitionCountsPrompt => false;

    // An answer ends at the end of its line.
    private protected override IReadOnlyCollection<int> EndTokenIds => new[] { Encode("\n")[0] };

    /// <inheritdoc/>
    public override string ModelId => Aligns ? "GPT4Point (alignment)" : "GPT4Point";

    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, MinNewTokens = Math.Min(_options.MinGenerationLength, _options.MaxGenerationLength),
        Sample = false, BeamCount = _options.BeamCount, LengthPenalty = 1.0, RepetitionPenalty = 1.0,
    };

    private protected override int InputRank => 2;

    private int FewestPoints => Math.Max(_options.PointGroups, _options.PointGroupSize);

    private protected override string InputDescription =>
        $"A point cloud must be [points, 6] with at least {FewestPoints} points: the position, then the color from 0 to 1";

    private protected override bool AcceptsInput(Tensor<T> input) => input.Shape[1] == 6 && input.Shape[0] >= FewestPoints;

    private List<int> Encode(string text) => Tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;

    // ---- Writing about a cloud ----

    /// <summary>Describes a point cloud in one line, with the prompt the model was trained around.</summary>
    /// <param name="pointCloud">The cloud <c>[points, 6]</c>: position and color.</param>
    /// <param name="options">How to write it; null for the released evaluation's settings.</param>
    public string Caption(Tensor<T> pointCloud, TextGenerationOptions? options = null) => Answer(new[] { pointCloud }, CaptionPrompt, options);

    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (turns.Count != 1 || turns[0].Role != ChatRole.User)
            throw new NotSupportedException("GPT4Point continues one text about one point cloud, and its authors published no format for conversations. "
                + "Put what was said before into the question.");
        prompt.Features(Read(turns[0])).Text(BeginText + turns[0].Text);
    }

    private Tensor<T> Read(VisualChatTurn<T> turn) => turn.Images.Count == 1 ? Network.ForDecoder(Network.Encode(turn.Images[0]))
        : throw new NotSupportedException($"GPT4Point reads one point cloud at a time; got {turn.Images.Count}.");

    // The released code scores every token of the caption and the one that begins the text; after a question only the answer's.
    private protected override void WriteTrainingPrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (turns.Count != 2) throw new NotSupportedException("GPT4Point trains on one question, which may be empty, and one answer about a point cloud.");
        string question = turns[0].Text.TrimEnd(), start = BeginText + question;
        var ids = Encode(start + (question.Length > 0 ? " " : string.Empty) + CleanCaption(turns[1].Text) + "\n").Take(_options.MaxTextLength).ToList();
        int given = question.Length == 0 ? 0 : Encode(start).Count;
        if (given >= ids.Count) throw new ArgumentException($"Nothing of the answer is left within MaxTextLength ({_options.MaxTextLength} tokens).");
        prompt.Features(Read(turns[0])).Ids(ids.Take(given).ToList()).AnswerIds(ids.Skip(given).ToList());
    }

    /// <summary>A caption as the model was trained on them: lower case, some punctuation taken out, at most 50 words.</summary>
    internal static string CleanCaption(string caption)
    {
        string clean = Spaces.Replace(Punctuation.Replace(caption.ToLowerInvariant(), " "), " ").TrimEnd('\n').Trim(' ');
        var words = clean.Split(' ');
        return words.Length <= 50 ? clean : string.Join(" ", words.Take(50));
    }

    // ---- Comparing clouds with text ----

    /// <summary>A cloud's embeddings in the space shared with text, <c>[NumQueries, EmbeddingDim]</c>, each of length one. A text's
    /// similarity is its best product with one of them. First stage only.</summary>
    /// <param name="pointCloud">The cloud <c>[points, 6]</c>.</param>
    public Tensor<T> EmbedPoints(Tensor<T> pointCloud)
    {
        var embeddings = Comparing(() => Network.PointEmbeddings(Projected(new[] { pointCloud })));
        return Engine.Reshape(embeddings, new[] { _options.NumQueries, _options.EmbeddingDim });
    }

    /// <summary>A text's embedding in the space shared with point clouds, <c>[EmbeddingDim]</c>, of length one. First stage
    /// only.</summary>
    /// <param name="text">The text.</param>
    public Tensor<T> EmbedText(string text) => Engine.Reshape(Comparing(() => TextEmbeddings(new[] { text })), new[] { _options.EmbeddingDim });

    /// <summary>The probability that a text describes a cloud, by the matching head, which reads both together. First stage
    /// only.</summary>
    /// <param name="pointCloud">The cloud <c>[points, 6]</c>.</param>
    /// <param name="text">The text.</param>
    public double MatchProbability(Tensor<T> pointCloud, string text) => Comparing(() => MatchProbabilities(Projected(new[] { pointCloud }), new[] { text }))[0];

    /// <summary>How likely each name is for a cloud's object, by the similarity to "a 3D model of" the name, without training on
    /// these names. First stage only.</summary>
    /// <param name="pointCloud">The cloud <c>[points, 6]</c>.</param>
    /// <param name="names">The names to choose from.</param>
    /// <returns>A probability for each name; they add up to one.</returns>
    public IReadOnlyList<double> Classify(Tensor<T> pointCloud, IReadOnlyList<string> names)
    {
        RequireSome(names, nameof(names));
        var scores = Comparing(() => Similarities(new[] { pointCloud }, names.Select(name => "a 3D model of " + name).ToList()));
        double temperature = Network.TemperatureValue, top = scores.Max();
        var weights = scores.Select(score => Math.Exp((score - top) / temperature)).ToArray();
        return weights.Select(weight => weight / weights.Sum()).ToArray();
    }

    /// <summary>The texts that describe a cloud best: the most similar ones, put in order by the matching head. First stage
    /// only.</summary>
    /// <param name="pointCloud">The cloud <c>[points, 6]</c>.</param>
    /// <param name="texts">The texts to search.</param>
    /// <param name="candidates">How many of the most similar texts the matching head reads; the paper's 128.</param>
    /// <returns>The candidates' places in <paramref name="texts"/>, best first, with their matching probability.</returns>
    public IReadOnlyList<(int Index, double Probability)> RetrieveTexts(Tensor<T> pointCloud, IReadOnlyList<string> texts, int candidates)
    {
        RequireSome(texts, nameof(texts));
        return Comparing(() => Ranked(Similarities(new[] { pointCloud }, texts), candidates,
            index => MatchProbabilities(Projected(new[] { pointCloud }), new[] { texts[index] })[0]));
    }

    /// <summary>The clouds a text describes best: the most similar ones, put in order by the matching head. First stage
    /// only.</summary>
    /// <param name="text">The text.</param>
    /// <param name="pointClouds">The clouds to search, each <c>[points, 6]</c>.</param>
    /// <param name="candidates">How many of the most similar clouds the matching head reads; the paper's 128.</param>
    /// <returns>The candidates' places in <paramref name="pointClouds"/>, best first, with their matching probability.</returns>
    public IReadOnlyList<(int Index, double Probability)> RetrievePoints(string text, IReadOnlyList<Tensor<T>> pointClouds, int candidates)
    {
        RequireSome(pointClouds, nameof(pointClouds));
        return Comparing(() => Ranked(pointClouds.Select(cloud => Similarities(new[] { cloud }, new[] { text })[0]).ToArray(), candidates,
            index => MatchProbabilities(Projected(new[] { pointClouds[index] }), new[] { text })[0]));
    }

    private static void RequireSome<TItem>(IReadOnlyList<TItem> items, string name)
    {
        if (items is null) throw new ArgumentNullException(name);
        if (items.Count == 0) throw new ArgumentException("There is nothing to choose from.", name);
    }

    private static IReadOnlyList<(int, double)> Ranked(double[] similarities, int candidates, Func<int, double> match)
    {
        if (candidates <= 0) throw new ArgumentOutOfRangeException(nameof(candidates), candidates, "At least one candidate is needed.");
        return Enumerable.Range(0, similarities.Length).OrderByDescending(i => similarities[i]).Take(candidates)
            .Select(i => (Index: i, Probability: match(i))).OrderByDescending(found => found.Probability).ToList();
    }

    private TResult Comparing<TResult>(Func<TResult> compare)
    {
        ThrowIfDisposed();
        RequireAlignment();
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        return compare();
    }

    private void RequireAlignment()
    {
        if (!Aligns) throw new NotSupportedException(
            "GPT4Point's second stage has no text encoder, so it compares nothing. Build the model with Stage = GPT4PointStage.Alignment.");
    }

    private Tensor<T> Features(IReadOnlyList<Tensor<T>> clouds)
    {
        foreach (var cloud in clouds) RequireInput(cloud, nameof(clouds));
        var features = clouds.Select(cloud => Network.Encode(cloud)).ToArray();
        return features.Length == 1 ? features[0] : Engine.TensorConcatenate(features, 0);
    }

    private Tensor<T> Projected(IReadOnlyList<Tensor<T>> clouds) => Network.Project(Features(clouds));

    private Tensor<T> TextEmbeddings(IReadOnlyList<string> texts)
    {
        var (ids, mask) = Tokens(texts);
        return Network.TextEmbeddings(ids, mask);
    }

    private double[] Similarities(IReadOnlyList<Tensor<T>> clouds, IReadOnlyList<string> texts) =>
        ConversionsHelper.ToDoubles<T>(Network.Similarities(Network.PointEmbeddings(Projected(clouds)), TextEmbeddings(texts)).ToArray());

    private double[] MatchProbabilities(Tensor<T> projected, IReadOnlyList<string> texts)
    {
        var (ids, mask) = Tokens(texts);
        var probabilities = ConversionsHelper.ToDoubles<T>(Engine.Softmax(Network.Matches(projected, ids, mask), axis: 1).ToArray());
        return Enumerable.Range(0, texts.Count).Select(i => probabilities[2 * i + 1]).ToArray();
    }

    // BERT's [CLS] text [SEP], cut to MaxTextLength and padded to the longest.
    private (int[,] Ids, bool[,] Mask) Tokens(IReadOnlyList<string> texts)
    {
        var rows = texts.Select(text =>
        {
            if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("A text is empty.", nameof(texts));
            return Encode(CleanCaption(text)).Take(_options.MaxTextLength - 2).Prepend(TokenId("[CLS]")).Append(TokenId("[SEP]")).ToArray();
        }).ToArray();
        int length = rows.Max(row => row.Length), padding = TokenId("[PAD]");
        var ids = new int[rows.Length, length];
        var mask = new bool[rows.Length, length];
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < length; j++) (ids[i, j], mask[i, j]) = j < rows[i].Length ? (rows[i][j], true) : (padding, false);
        return (ids, mask);
    }

    // ---- The first stage's training ----

    /// <summary>One training step of the first stage: contrast between the batch's clouds and captions, matching against wrong pairs,
    /// and writing the captions.</summary>
    /// <param name="sample">The batch.</param>
    /// <returns>The sum of the three losses.</returns>
    public T Train(PointTextBatch<T> sample)
    {
        ThrowIfDisposed();
        var (features, ids, mask) = Pairs(sample);
        int start = TokenId(BeginCaption);
        return TrainWithCustomObjective(features, features, (_, _) => Network.AlignmentLoss(features, ids, mask, start, DrawNegative), TrainingOptimizer);
    }

    /// <summary>The first stage's training loss of a batch, without training. The wrong pairs are drawn anew at each call.</summary>
    /// <param name="sample">The batch.</param>
    public T EvaluateTrainingObjective(PointTextBatch<T> sample)
    {
        ThrowIfDisposed();
        var (features, ids, mask) = Pairs(sample);
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        return Network.AlignmentLoss(features, ids, mask, TokenId(BeginCaption), DrawNegative)[0];
    }

    private (Tensor<T> Features, int[,] Ids, bool[,] Mask) Pairs(PointTextBatch<T> sample)
    {
        RequireAlignment();
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        if (sample.PointClouds is not { Count: > 1 } clouds || sample.Captions is null || sample.Captions.Count != clouds.Count)
            throw new ArgumentException("A batch needs at least two point clouds and a caption for each.", nameof(sample));
        var (ids, mask) = Tokens(sample.Captions);
        return (Features(clouds), ids, mask);
    }

    private int Draw(double[] weights)
    {
        double left = _random.NextDouble() * weights.Sum();
        for (int i = 0; i < weights.Length; i++)
            if ((left -= weights[i]) < 0) return i;
        return Array.FindLastIndex(weights, weight => weight > 0);
    }

    /// <summary>Takes over what a model of the first stage learned, to train the second stage from it, as the authors do.</summary>
    /// <param name="aligned">A model built with <see cref="GPT4PointStage.Alignment"/> and the same sizes.</param>
    public void LoadAlignment(GPT4Point<T> aligned)
    {
        ThrowIfDisposed();
        if (aligned is null) throw new ArgumentNullException(nameof(aligned));
        if (Aligns || !aligned.Aligns) throw new NotSupportedException("The second stage takes over from the first, not the other way round.");
        GPT4PointOptions a = aligned._options, o = _options;
        if ((a.PointEncoderDim, a.PointEncoderLayers, a.PointEncoderHeads, a.PointGroups, a.PointGroupSize, a.PointGroupDim, a.EncodeColor)
                != (o.PointEncoderDim, o.PointEncoderLayers, o.PointEncoderHeads, o.PointGroups, o.PointGroupSize, o.PointGroupDim, o.EncodeColor)
            || (a.FeatureDim, a.NumQueries, a.QueryDim, a.QueryLayers, a.QueryHeads, a.QueryFeedForwardDim, a.CrossAttentionFrequency)
                != (o.FeatureDim, o.NumQueries, o.QueryDim, o.QueryLayers, o.QueryHeads, o.QueryFeedForwardDim, o.CrossAttentionFrequency))
            throw new ArgumentException("The two models' point encoders or querying transformers have different options.", nameof(aligned));
        Network.CopyFrom(aligned.Network);
    }

    // ---- Running on tensors ----

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _network?.SetTraining(isTraining);
    }

    /// <summary>The scores of an answer's first token <c>[B, VocabSize]</c>, or in the first stage the clouds' embeddings
    /// <c>[B, NumQueries, EmbeddingDim]</c>.</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!Aligns) return base.PredictCore(input);
        ThrowIfDisposed();
        SetTrainingMode(false);
        return ForwardForTraining(input);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!Aligns) return base.ForwardForTraining(input);
        ThrowIfDisposed();
        if (input is null) throw new ArgumentNullException(nameof(input));
        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        var clouds = Enumerable.Range(0, batch).Select(i => input.Rank != 3 ? input
            : Engine.Reshape(Engine.TensorNarrow(input, 0, i, 1), new[] { input.Shape[1], input.Shape[2] })).ToList();
        return Network.PointEmbeddings(Projected(clouds));
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expected) => Aligns
        ? throw new NotSupportedException("GPT4Point's first stage trains on clouds with captions: use AiModelBuilder.Build(samples) or Train(sample) with PointTextBatch.")
        : base.DefineTrainingObjectives(input, expected);

    // ---- Building and loading ----

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("GPT4Point builds the paper's network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new Gpt4PointNetwork<T>(Engine, layers, _options);
        LoadWeights(network, Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        network.SetTraining(false);
        _network = network;
        Layers.AddRange(layers);
    }

    /// <summary>Loads weights by the released names; the point encoder's follow <c>point_encoder.</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.Load(source, source.WithPrefix("point_encoder."));

    private void LoadWeights(Gpt4PointNetwork<T> network, Random random)
    {
        PretrainedWeights? trained = null, text = null, encoder = null;
        try
        {
            TorchTensorSource? published = null, initialText = null;
            if (_options.Pretrained is { } source)
            {
                trained = new PretrainedFiles(source).OpenWeights(Aligns ? AlignedWeights : UnderstandingWeights,
                    name => name.StartsWith("model.", StringComparison.Ordinal) && Uses(name.Substring("model.".Length)));
                var weights = trained.Weights.WithPrefix("model.");
                // BLIP-2's name for the features' head.
                published = weights.WithNames(name => name.StartsWith("point_proj.", StringComparison.Ordinal) && !weights.Contains(name)
                    ? "vision_proj." + name.Substring("point_proj.".Length) : name);
            }
            bool needsText = published is null || (!Aligns && !published.Contains("opt_model.model.decoder.embed_tokens.weight"));
            if (needsText && _options.TextModel is { } model) (text, initialText) = OpenTextModel(model, random);
            if ((_options.PointEncoder ?? _options.Pretrained) is { } points) encoder = new PretrainedFiles(points).OpenWeights(EncoderWeights, _ => true);

            // What training adds may start untrained; anything else missing from the published files is an error.
            bool noText = text is null && published is null;
            bool MayStartUntrained(string name) => noText || (name.StartsWith("opt_model.", StringComparison.Ordinal) ? false
                : published is null || name is "pc_projection" || name.StartsWith("opt_proj.", StringComparison.Ordinal));
            var initial = Gpt4PointNetwork<T>.InitialWeights(_options, random, MayStartUntrained);
            var all = published is null ? initialText ?? initial : initialText is null ? published : published.Or(initialText);
            if (published is not null && initialText is null && !Aligns && !published.Contains("opt_model.model.decoder.embed_tokens.weight"))
                throw new InvalidOperationException($"{_options.Pretrained} holds only the first stage. Set TextModel to the language model to start the second stage with, such as facebook/opt-2.7b.");
            network.Load(ReferenceEquals(all, initial) ? initial : all.Or(initial), encoder?.Weights ?? PointBertEncoder<T>.InitialWeights(random));
            trained?.RequireAllUsed();
            text?.RequireAllUsed();
            encoder?.RequireAllUsed(name => name.EndsWith("num_batches_tracked", StringComparison.Ordinal));
        }
        finally
        {
            trained?.Dispose();
            text?.Dispose();
            encoder?.Dispose();
        }
    }

    // The names of a released checkpoint this stage reads. The others are buffers, copies of the token table, the other stage's
    // layers, and BLIP-2's image encoder.
    private bool Uses(string name)
    {
        if (name.EndsWith("position_ids", StringComparison.Ordinal) || name.StartsWith("Qformer.cls.predictions.decoder.", StringComparison.Ordinal)
            || name == "opt_model.lm_head.weight") return false;
        if (name is "pc_projection" or "query_tokens") return true;
        if (Aligns) return name == "temp" || new[] { "Qformer.", "text_proj.", "point_proj.", "vision_proj.", "itm_head." }.Any(part => name.StartsWith(part, StringComparison.Ordinal));
        if (name.StartsWith("opt_", StringComparison.Ordinal)) return true;
        return name.StartsWith("Qformer.bert.", StringComparison.Ordinal) && !name.StartsWith("Qformer.bert.embeddings.word", StringComparison.Ordinal)
            && !name.StartsWith("Qformer.bert.embeddings.position", StringComparison.Ordinal)
            && !Regex.IsMatch(name, @"^Qformer\.bert\.encoder\.layer\.\d+\.(intermediate|output)\.", RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));
    }

    // The published OPT or BERT under the released checkpoint's names.
    private (PretrainedWeights Files, TorchTensorSource Weights) OpenTextModel(PretrainedSource source, Random random)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        string expected = Aligns ? "bert" : "opt";
        if ((string?)config["model_type"] is { } type && type != expected)
            throw new NotSupportedException($"{source} is a '{type}' model; GPT4Point's {_options.Stage} stage reads a '{expected}' one.");
        if (!Aligns)
        {
            RequireConfig(config, source,
                ("vocab_size", _options.VocabSize, nameof(GPT4PointOptions.VocabSize)),
                ("num_hidden_layers", _options.NumDecoderLayers, nameof(GPT4PointOptions.NumDecoderLayers)),
                ("num_attention_heads", _options.NumHeads, nameof(GPT4PointOptions.NumHeads)));
            if ((bool?)config["do_layer_norm_before"] == false)
                throw new NotSupportedException($"{source} normalizes after its blocks (OPT-350m), which GPT4Point's language models do not.");
            var opt = files.OpenWeights(PretrainedFiles.TransformersWeights, name => name != "lm_head.weight");
            string prefix = opt.Weights.Contains("model.decoder.embed_tokens.weight") ? string.Empty : "model.";
            return (opt, opt.Weights.WithNames(name => name.StartsWith("opt_model." + prefix, StringComparison.Ordinal) ? name.Substring(("opt_model." + prefix).Length) : name));
        }
        RequireConfig(config, source,
            ("num_hidden_layers", _options.QueryLayers, nameof(GPT4PointOptions.QueryLayers)),
            ("num_attention_heads", _options.QueryHeads, nameof(GPT4PointOptions.QueryHeads)));
        var bert = files.OpenWeights(PretrainedFiles.TransformersWeights, name => !name.EndsWith("position_ids", StringComparison.Ordinal)
            && !name.Contains("token_type_embeddings") && !name.Contains("pooler") && !name.Contains("seq_relationship") && !name.Contains("predictions.decoder"));
        var weights = bert.Weights;
        // The queries' feed-forward blocks start as the text's, and old files call a norm's weight and bias gamma and beta.
        string Published(string name)
        {
            if (!name.StartsWith("Qformer.", StringComparison.Ordinal)) return name;
            name = name.Substring("Qformer.".Length).Replace("_query.", ".");
            return weights.Contains(name) ? name : name.Replace("LayerNorm.weight", "LayerNorm.gamma").Replace("LayerNorm.bias", "LayerNorm.beta");
        }
        return (bert, new ResizedTokenSource(weights.WithNames(Published), Gpt4PointNetwork<T>.InitialWeights(_options, random), (int?)config["vocab_size"] ?? _options.TextVocabSize,
            "Qformer.bert.embeddings.word_embeddings.weight", "Qformer.cls.predictions.bias"));
    }

    private static void Validate(GPT4PointOptions options)
    {
        foreach (var (value, name) in new[]
        {
            (options.MaxPoints, nameof(options.MaxPoints)), (options.PointGroups, nameof(options.PointGroups)), (options.PointGroupSize, nameof(options.PointGroupSize)),
            (options.PointGroupDim, nameof(options.PointGroupDim)), (options.PointEncoderDim, nameof(options.PointEncoderDim)),
            (options.PointEncoderLayers, nameof(options.PointEncoderLayers)), (options.PointEncoderHeads, nameof(options.PointEncoderHeads)),
            (options.FeatureDim, nameof(options.FeatureDim)), (options.NumQueries, nameof(options.NumQueries)), (options.QueryDim, nameof(options.QueryDim)),
            (options.QueryLayers, nameof(options.QueryLayers)), (options.QueryHeads, nameof(options.QueryHeads)), (options.QueryFeedForwardDim, nameof(options.QueryFeedForwardDim)),
            (options.CrossAttentionFrequency, nameof(options.CrossAttentionFrequency)), (options.TextVocabSize, nameof(options.TextVocabSize)),
            (options.EmbeddingDim, nameof(options.EmbeddingDim)), (options.VocabSize, nameof(options.VocabSize)), (options.DecoderDim, nameof(options.DecoderDim)),
            (options.NumDecoderLayers, nameof(options.NumDecoderLayers)), (options.NumHeads, nameof(options.NumHeads)), (options.FeedForwardDim, nameof(options.FeedForwardDim)),
            (options.MaxSequenceLength, nameof(options.MaxSequenceLength)), (options.MaxGenerationLength, nameof(options.MaxGenerationLength)),
            (options.BeamCount, nameof(options.BeamCount)),
        })
            if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        foreach (var (value, name) in new[]
        {
            (options.QueryDropoutRate, nameof(options.QueryDropoutRate)), (options.DropoutRate, nameof(options.DropoutRate)),
        })
            if (!(value is >= 0 and < 1)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 0 and below 1.");
        foreach (var (value, name) in new[]
        {
            (options.WeightDecay, nameof(options.WeightDecay)), (options.MaxGradNorm, nameof(options.MaxGradNorm)),
            (options.WarmupSteps ?? 0, nameof(options.WarmupSteps)), (options.MinGenerationLength, nameof(options.MinGenerationLength)),
        })
            if (!(value >= 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must not be negative.");
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate), options.LearningRate, "LearningRate must be positive.");
        if (options.MaxTextLength < 3) throw new ArgumentOutOfRangeException(nameof(options.MaxTextLength), options.MaxTextLength, "MaxTextLength must be at least 3.");
        if (options.MaxPoints < Math.Max(options.PointGroups, options.PointGroupSize))
            throw new ArgumentOutOfRangeException(nameof(options.MaxPoints), options.MaxPoints, "MaxPoints must be at least the number of groups and of points in one.");
    }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => true;

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => image;

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "GPT4Point",
            Description = "GPT4Point: A Unified Framework for Point-Language Understanding and Generation (Qi et al., 2024)",
            FeatureCount = 6,
            Complexity = _options.PointEncoderLayers + _options.QueryLayers + (Aligns ? 0 : _options.NumDecoderLayers),
        };
        metadata.AdditionalInfo["Architecture"] = "GPT4Point";
        metadata.AdditionalInfo["Stage"] = _options.Stage.ToString();
        return metadata;
    }
}
