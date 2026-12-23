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
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// 3D-LLM (Hong et al. 2023): answers questions and holds dialogues about a scene or an object given as points with features.
/// </summary>
/// <remarks>
/// <para>
/// BLIP-2 read in three dimensions: 32 learned queries of a querying transformer read the points' features, to which an encoding of
/// their places is added, and Flan-T5 reads the queries with the question and writes the answer. It follows the released code (MIT)
/// and reads its weights.
/// </para>
/// <para>
/// The model reads features, as the published one does: they come from pictures of the scene, where EVA-CLIP ViT-g encodes the
/// regions Segment Anything finds, and are carried onto the points by the pictures' depth. Those steps are not part of 3D-LLM.
/// <see cref="Scene"/> puts places and features into the one tensor the model reads.
/// </para>
/// <para><b>For Beginners:</b> Give it a scanned room and ask "What should I do to tidy up this room?".</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var model = new ThreeDLLM&lt;float&gt;(architecture, new ThreeDLLMOptions
/// {
///     Pretrained = PretrainedSource.Safetensors("models/3d-llm"),   // the folder with the authors' .pth file
///     TextModel = PretrainedSource.HuggingFace("google/flan-t5-xl"),
/// });
/// string answer = model.Answer(new[] { model.Scene(places, features) }, "Where is the sofa located?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "3D-LLM: Injecting the 3D World into Large Language Models",
    "https://arxiv.org/abs/2307.12981",
    Year = 2023,
    Authors = "Hong et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, Beta1 = 0.9, Beta2 = 0.999,
                WeightDecay = 0.05, WarmupSteps = 1000, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Hong et al. 2023, Sec. 4: AdamW with beta1 0.9, beta2 0.999 and a weight "
                        + "decay of 0.05, under a linear warmup over the initial 1K steps rising from "
                        + "1e-8 to 1e-5, followed by a cosine decay to a minimum learning rate of 0. The "
                        + "1e-5 warmup endpoint is the peak rate.")]
public partial class ThreeDLLM<T> : EncoderDecoderChatModelBase<T>
{
    private static readonly Regex Punctuation = new("[.!\"()*#:;~]", RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));

    private static readonly IReadOnlyList<string> PublishedFiles = new[]
    {
        "pretrain_blip2_sam_flant5xl_v2.pth", "pretrain_blip2_sam_flant5xl_v1.pth", "blip2_pretrained_flant5xl.pth",
    };

    private readonly ThreeDLLMOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _random;
    private readonly string[] _locations;
    private ThreeDLlmNetwork<T>? _network;

    /// <summary>Builds the model from its options, with the published weights when they name them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published sizes.</param>
    /// <param name="optimizer">The optimizer; null for the paper's AdamW.</param>
    public ThreeDLLM(NeuralNetworkArchitecture<T> architecture, ThreeDLLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, maxGradNorm: (options ??= new ThreeDLLMOptions()).MaxGradNorm)
    {
        _options = options;
        Options = _options;
        Validate(_options);
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        _locations = Enumerable.Range(0, _options.LocationTokens).Select(i => $"<loc{i}>").ToArray();
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            warmupStepsOverride: _options.WarmupSteps == 0 ? -1 : _options.WarmupSteps, learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay);
        if (optimizer is null && _optimizer?.GetOptions() is AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> adamW)
        {
            adamW.ExcludeBiasFromWeightDecay = true;
            adamW.EnableGradientClipping = _options.MaxGradNorm > 0;
            if (_options.MaxGradNorm > 0) adamW.MaxGradientNorm = _options.MaxGradNorm;
        }
        InitializeLayers();
    }

    private ThreeDLlmNetwork<T> Network => _network ?? throw new InvalidOperationException("The network is not built yet.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override T5Seq2Seq<T> TextModel => Network.TextModel;
    private protected override Random DropoutRandom => _random;
    private protected override int MaxTrainingAnswerTokens => _options.MaxAnswerTokens;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.TextModel;
    private protected override IReadOnlyList<LayerBase<T>> TrainableLayers => Network.Trained;
    private protected override IReadOnlyList<string> OwnTokens => _locations;

    /// <inheritdoc/>
    public override string ModelId => "3D-LLM";

    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, Sample = false, BeamCount = _options.BeamCount, RepetitionPenalty = _options.RepetitionPenalty,
    };

    private protected override int InputRank => 2;

    private protected override string InputDescription =>
        $"A scene must be [points, {3 + _options.FeatureDim}]: a point's place along each axis and its features, as Scene builds it";

    private protected override bool AcceptsInput(Tensor<T> input) => input.Shape[1] == 3 + _options.FeatureDim;

    /// <summary>Puts a scene into the one tensor the model reads.</summary>
    /// <param name="places">The points' places <c>[points, 3]</c>, in whole steps from 0 to <see cref="ThreeDLLMOptions.GridSize"/> - 1.</param>
    /// <param name="features">The points' features <c>[points, FeatureDim]</c>.</param>
    /// <returns>The scene <c>[points, 3 + FeatureDim]</c>.</returns>
    public Tensor<T> Scene(Tensor<T> places, Tensor<T> features)
    {
        if (places is null) throw new ArgumentNullException(nameof(places));
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (places.Rank != 2 || places.Shape[1] != 3 || features.Rank != 2 || features.Shape[1] != _options.FeatureDim || features.Shape[0] != places.Shape[0])
            throw new ArgumentException($"A scene needs places [points, 3] and features [points, {_options.FeatureDim}] of the same points.", nameof(features));
        return Engine.TensorConcatenate(new[] { places, features }, 1);
    }

    // ---- The text ----

    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns) => Write(prompt, turns, int.MaxValue);

    private protected override void WriteTrainingPrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns) =>
        Write(prompt, turns, _options.MaxQuestionTokens);

    private void Write(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns, int most)
    {
        if (turns.Any(turn => turn.Role != ChatRole.User && turn.Role != ChatRole.Assistant) || turns[turns.Count - 1].Role != ChatRole.User)
            throw new NotSupportedException("3D-LLM reads what a person and it said, ending with the person. Put instructions into the question.");
        var scenes = turns.SelectMany(turn => turn.Images).ToList();
        if (scenes.Count != 1) throw new NotSupportedException($"3D-LLM talks about one scene; got {scenes.Count}.");
        prompt.Features(Network.Encode(Filled(scenes[0])));
        string text = CleanQuestion(turns.Count == 1 ? turns[0].Text
            : string.Join(" ", turns.Select(turn => (turn.Role == ChatRole.User ? "Human: " : "Robot: ") + turn.Text)), _options.MaxQuestionWords);
        if (HasTokenizer && text.Length > 0)
            prompt.Ids(Tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds.Take(most - 1).ToList());
        prompt.Ids(new[] { ThreeDLlmNetwork<T>.EndToken });
    }

    /// <summary>A question as the model was trained on them: lower case, without some punctuation, and cut.</summary>
    internal static string CleanQuestion(string question, int mostWords)
    {
        string clean = Punctuation.Replace(question.ToLowerInvariant(), string.Empty).TrimEnd(' ');
        var words = clean.Split(' ');
        return words.Length <= mostWords ? clean : string.Join(" ", words.Take(mostWords));
    }

    // The released code gives the queries the empty points of a small scene too.
    private Tensor<T> Filled(Tensor<T> scene)
    {
        int points = scene.Shape[0];
        return points >= _options.MaxPoints ? scene
            : Engine.TensorConcatenate(new[] { scene, new Tensor<T>(new[] { _options.MaxPoints - points, scene.Shape[1] }) }, 0);
    }

    private protected override VisualConversation<T> DrawTrainingSample(VisualConversation<T> sample) =>
        new(sample.Turns.Select(turn => turn with { Inputs = turn.Inputs?.Select(Drawn).ToList() }).ToList());

    private Tensor<T> Drawn(Tensor<T> scene)
    {
        int points = scene.Shape[0], most = _options.MaxPoints;
        if (points <= most) return scene;
        var kept = Enumerable.Range(0, points).Select(i => (i, _random.NextDouble())).OrderBy(e => e.Item2).Take(most).Select(e => e.i).OrderBy(i => i).ToArray();
        return Engine.TensorIndexSelect(scene, new Tensor<int>(kept, new[] { most }), 0);
    }

    // ---- Building and loading ----

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_network is not null) _network.Queries.Training = isTraining;
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("3D-LLM builds the paper's network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new ThreeDLlmNetwork<T>(Engine, layers, _options);
        LoadWeights(network, Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    /// <summary>Loads all weights by the released names.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        Network.LoadQueries(source);
        Network.LoadTextModel(source);
    }

    private void LoadWeights(ThreeDLlmNetwork<T> network, Random random)
    {
        PretrainedWeights? trained = null, text = null;
        try
        {
            TorchTensorSource? published = null, language = null;
            if (_options.Pretrained is { } source)
            {
                trained = new PretrainedFiles(source).OpenWeights(_options.WeightsFile is { } file ? new[] { file } : PublishedFiles,
                    name => name.StartsWith("model.", StringComparison.Ordinal) && Uses(name.Substring("model.".Length)));
                published = trained.Weights.WithPrefix("model.");
            }
            if (_options.TextModel is { } model) (text, language) = OpenTextModel(model, random);
            network.LoadQueries(published ?? ThreeDLlmNetwork<T>.InitialQueries(_options, random));
            if (published is not null && !published.Contains("t5_model.decoder.final_layer_norm.weight") && language is null)
                throw new InvalidOperationException($"{_options.Pretrained} holds only what training changes. Set TextModel to the language model it was trained with, such as google/flan-t5-xl.");
            var all = published is null ? language : language is null ? published : published.Or(language);
            if (all is null) network.TextModel.InitializeLikeHuggingFace(random);
            else network.LoadTextModel(all);
            trained?.RequireAllUsed();
            // The trained file replaces the published token table and head.
            text?.RequireAllUsed(name => published is not null && name is "shared.weight" or "lm_head.weight");
        }
        finally
        {
            trained?.Dispose();
            text?.Dispose();
        }
    }

    // The names of a released checkpoint the model reads. The others are BLIP-2's image encoder and copies of the token table.
    private static bool Uses(string name) =>
        name == "query_tokens" || name.StartsWith("t5_proj.", StringComparison.Ordinal)
        || (name.StartsWith("Qformer.bert.", StringComparison.Ordinal) && !name.EndsWith("position_ids", StringComparison.Ordinal))
        || (name.StartsWith("t5_model.", StringComparison.Ordinal) && !name.EndsWith("embed_tokens.weight", StringComparison.Ordinal));

    private (PretrainedWeights Files, TorchTensorSource Weights) OpenTextModel(PretrainedSource source, Random random)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        if ((string?)config["model_type"] is { } type && type != "t5")
            throw new NotSupportedException($"{source} is a '{type}' model; 3D-LLM reads a 't5' one.");
        if ((string?)config["feed_forward_proj"] is { } gate && gate != "gated-gelu")
            throw new NotSupportedException($"{source} has the feed-forward layers '{gate}'; 3D-LLM reads the 'gated-gelu' ones of Flan-T5.");
        RequireConfig(config, source,
            ("num_layers", _options.NumEncoderLayers, nameof(ThreeDLLMOptions.NumEncoderLayers)),
            ("num_decoder_layers", _options.NumDecoderLayers, nameof(ThreeDLLMOptions.NumDecoderLayers)),
            ("num_heads", _options.NumHeads, nameof(ThreeDLLMOptions.NumHeads)));
        var weights = files.OpenWeights(PretrainedFiles.TransformersWeights, name => !name.EndsWith("embed_tokens.weight", StringComparison.Ordinal));
        const string prefix = "t5_model.";
        return (weights, new ResizedTokenSource(
            weights.Weights.WithNames(name => name.StartsWith(prefix, StringComparison.Ordinal) ? name.Substring(prefix.Length) : name),
            ThreeDLlmNetwork<T>.InitialTokens(_options, random), (int?)config["vocab_size"] ?? 32128, prefix + "shared.weight", prefix + "lm_head.weight"));
    }

    private static void Validate(ThreeDLLMOptions options)
    {
        foreach (var (value, name) in new[]
        {
            (options.MaxPoints, nameof(options.MaxPoints)), (options.GridSize, nameof(options.GridSize)), (options.FeatureDim, nameof(options.FeatureDim)),
            (options.NumQueries, nameof(options.NumQueries)), (options.QueryDim, nameof(options.QueryDim)), (options.QueryLayers, nameof(options.QueryLayers)),
            (options.QueryHeads, nameof(options.QueryHeads)), (options.QueryFeedForwardDim, nameof(options.QueryFeedForwardDim)),
            (options.CrossAttentionFrequency, nameof(options.CrossAttentionFrequency)), (options.LocationTokens + 1, nameof(options.LocationTokens)),
            (options.VocabSize, nameof(options.VocabSize)), (options.DecoderDim, nameof(options.DecoderDim)), (options.KeyValueDim, nameof(options.KeyValueDim)),
            (options.NumHeads, nameof(options.NumHeads)), (options.FeedForwardDim, nameof(options.FeedForwardDim)),
            (options.NumEncoderLayers, nameof(options.NumEncoderLayers)), (options.NumDecoderLayers, nameof(options.NumDecoderLayers)),
            (options.MaxQuestionWords, nameof(options.MaxQuestionWords)), (options.MaxQuestionTokens, nameof(options.MaxQuestionTokens)),
            (options.MaxAnswerTokens, nameof(options.MaxAnswerTokens)), (options.MaxGenerationLength, nameof(options.MaxGenerationLength)),
            (options.BeamCount, nameof(options.BeamCount)),
        })
            if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} is too small.");
        if (options.VocabSize <= options.LocationTokens + ThreeDLlmNetwork<T>.EndToken)
            throw new ArgumentOutOfRangeException(nameof(options.VocabSize), options.VocabSize, "VocabSize must leave room for words besides the location tokens.");
        foreach (var (value, name) in new[]
        {
            (options.QueryDropoutRate, nameof(options.QueryDropoutRate)), (options.DropoutRate, nameof(options.DropoutRate)),
        })
            if (!(value is >= 0 and < 1)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 0 and below 1.");
        foreach (var (value, name) in new[]
        {
            (options.PositionScale, nameof(options.PositionScale)), (options.WeightDecay, nameof(options.WeightDecay)),
            (options.MaxGradNorm, nameof(options.MaxGradNorm)), (options.WarmupSteps, nameof(options.WarmupSteps)),
        })
            if (!(value >= 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must not be negative.");
        foreach (var (value, name) in new[] { (options.LearningRate, nameof(options.LearningRate)), (options.RepetitionPenalty, nameof(options.RepetitionPenalty)) })
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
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
            Name = "3D-LLM",
            Description = "3D-LLM: Injecting the 3D World into Large Language Models (Hong et al., 2023)",
            FeatureCount = 3 + _options.FeatureDim,
            Complexity = _options.QueryLayers + _options.NumEncoderLayers + _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "3D-LLM";
        return metadata;
    }
}
