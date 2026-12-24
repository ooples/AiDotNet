using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.InstructionTuned;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Qwen2-VL against Hugging Face's network and image processor (tools/reference-data/qwen2_vl_reference.py): patches,
/// visual tokens, scores, a training step, and the answer to a conversation with two images.
/// </summary>
public sealed class Qwen2VLPaperTests : IDisposable
{
    private static readonly string[] Pieces = 
    {
        "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "\n",
    };
    private readonly VisualChatReference _reference = new("qwen2_vl_reference.json");

    public void Dispose() => _reference.Dispose();

    private static VisualChatReference.CharacterPieces Characters() => new(Pieces, "<|im_end|>");

    internal static OptionSensitivityOutcome? CheckVisualOption(string option)
    {
        var settings = Small();
        if (option == nameof(settings.MinPixels))
        {
            // A 16 x 16 image is exactly at the 256-pixel minimum. Raising that minimum
            // by one grows each side to the next multiple of patch size times merge size.
            var image = new Tensor<double>(new[] { 3, 16, 16 });
            using var original = Create(settings);
            Assert.Equal(4, original.EncodeImage(image).Shape[0]);
            var larger = new Qwen2VLOptions(settings) { MinPixels = 257 };
            using var resized = Create(larger);
            Assert.Equal(9, resized.EncodeImage(image).Shape[0]);
            return OptionSensitivityOutcome.Sensitive;
        }
        if (option is nameof(settings.DecoderDim) or nameof(settings.DecoderNumHeads))
        {
            // The three rotary sections must cover half a head. Splitting the same width over
            // fewer heads widens K/V; scaling the width instead shrinks the decoder matrices.
            using var original = Create(settings);
            var changed = new Qwen2VLOptions(settings);
            if (option == nameof(settings.DecoderDim)) changed.DecoderDim /= 2;
            else changed.DecoderNumHeads /= 2;
            int section = changed.DecoderDim / changed.DecoderNumHeads / 6;
            changed.RotarySections = new[] { section, section, section };
            using var adjusted = Create(changed);
            int before = original.GetParameters().Length, after = adjusted.GetParameters().Length;
            if (option == nameof(settings.DecoderDim)) Assert.True(after < before);
            else Assert.True(after > before);
            return OptionSensitivityOutcome.Sensitive;
        }
        settings.Tokenizer = Characters();
        return VisualChatReference.CheckChatOption(option, settings, Create);
    }

    private static Qwen2VLOptions Small(PretrainedSource? source = null, ITokenizer? tokenizer = null) => new()
    {
        VisionDim = 16, VisionNumHeads = 2, VisionFfnDim = 32, NumVisionLayers = 2, PatchSize = 4, MinPixels = 256, MaxPixels = 1600,
        DecoderDim = 24, DecoderNumHeads = 2, DecoderNumKeyValueHeads = 1, DecoderFfnDim = 20, NumDecoderLayers = 2,
        RoPETheta = 500, RotarySections = new[] { 2, 2, 2 }, VocabSize = 104, MaxSequenceLength = 1024, MaxGenerationLength = 8,
        Pretrained = source, Tokenizer = tokenizer,
    };

    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Sgd() => new(null,
        new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1, MaxIterations = 1, BatchSize = 2 });

    private static Qwen2VL<double> Create(Qwen2VLOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
            inputHeight: 30, inputWidth: 41, inputDepth: 3, outputSize: 104), options, Sgd());

    private Tensor<double> Batch() => new(_reference.Image(0).ToArray().Concat(_reference.Image(1).ToArray()).ToArray(), new[] { 2, 3, 30, 41 });

    private Tensor<double> Answers() => new(
        VisualChatReference.Get<JArray>(_reference.Fixture, "answers").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 4 });

    [Fact(Timeout = 600000)]
    public async Task PatchesAndVisualTokens_MatchHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        var options = Small();
        for (int i = 0; i < VisualChatReference.Get<JArray>(_reference.Fixture, "images").Count; i++)
        {
            var image = _reference.Image(i);
            var (patches, rows, columns) = model.Network.Patches(image);
            Assert.Equal(new[] { 1.0, rows, columns }, VisualChatReference.Values(_reference.Case(i), "grid"));
            // The fixture has one of a patch's two equal frames: [patches, 3, 16].
            var bytes = VisualChatReference.Values(_reference.Case(i), "patches");
            var expected = Enumerable.Range(0, rows * columns * 96).Select(at =>
            {
                int channel = at / 32 % 3;
                return (bytes[at / 96 * 48 + channel * 16 + at % 16] / 255 - options.ImageMean[channel]) / options.ImageStd[channel];
            }).ToArray();
            VisualChatReference.Same(expected, patches, $"patches of image {i}");
            VisualChatReference.Same(VisualChatReference.Values(_reference.Case(i), "features"), model.EncodeImage(image), $"visual tokens of image {i}");
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Scores_MatchHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "logits"), model.Predict(Batch()), "scores");
        // Without a tokenizer the answer follows the image alone.
        using var bare = Create(Small());
        bare.SetParameters(model.GetParameters());
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "bare_logits"), bare.Predict(_reference.Image(0)), "scores without a prompt");
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingStep_MatchesHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        model.Train(Batch(), Answers());
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss"), model.GetLastLoss(), 10);
        using var expected = Create(Small(_reference.Checkpoint("updated")));
        VisualChatReference.Same(expected.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-9);
        model.Train(Batch(), Answers());
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss_after"), model.GetLastLoss(), 9);
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingUsesTheCurrentImagesWhenTheShapeIsUnchanged()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        model.Train(Batch(), Answers());
        var swapped = new Tensor<double>(_reference.Image(1).ToArray().Concat(_reference.Image(0).ToArray()).ToArray(),
            Batch().Shape.ToArray());
        model.Train(swapped, Answers());

        // The fresh network has the same weights at step two and has never seen the first image order.
        using var fresh = Create(Small(_reference.Checkpoint("updated"), Characters()));
        fresh.Train(swapped, Answers());
        Assert.Equal(fresh.GetLastLoss(), model.GetLastLoss(), 9);
        Assert.Equal(0, model.CustomFusedStepCount);
    }

    [Fact(Timeout = 600000)]
    public async Task Conversation_IsLaidOutAndAnsweredAsHuggingFaceDoes()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(Small(_reference.Checkpoint(), tokenizer));
        var messages = new[]
        {
            ChatMessage.System("Be brief."),
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("What is\nthis? ") }),
            ChatMessage.Assistant("A cat."),
            new ChatMessage(ChatRole.User, new AiContent[] { new TextContent("Both: "), _reference.Bitmap(2), _reference.Bitmap(4), new TextContent("same?") }),
        };
        var response = await model.GetResponseAsync(messages);
        Assert.Equal((string?)_reference.Fixture["answer"], response.Message.Text);
        Assert.Contains((string?)_reference.Fixture["prompt"], tokenizer.Texts);

        // Text that spells the placeholder would shift the images.
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { _reference.Image(0) }, "What does <|image_pad|> mean?"));
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_PredictTheSame()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        var expected = model.Predict(_reference.Image(2)).ToArray();
        using var loaded = Create(Small(tokenizer: Characters()));
        Assert.NotEqual(expected, loaded.Predict(_reference.Image(2)).ToArray());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(_reference.Image(2)).ToArray());
        Assert.Equal(expected, model.Clone().Predict(_reference.Image(2)).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task SavedModel_BringsItsTokenizer()
    {
        await Task.Yield();
        var pieces = Characters().Vocabulary;
        var own = new BpeTokenizer(pieces, new(), Characters().SpecialTokens, "(?s).", specialTokenStrings: Pieces);
        using var model = Create(Small(_reference.Checkpoint(), own));
        string expected = model.Answer(new[] { _reference.Image(0) }, "What is this?");
        Assert.NotEmpty(expected);
        // Neither the options nor the published files are needed to answer.
        using var loaded = Create(Small());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Answer(new[] { _reference.Image(0) }, "What is this?"));
        using var again = Create(Small());
        again.Deserialize(loaded.Serialize());
        Assert.Equal(expected, again.Answer(new[] { _reference.Image(0) }, "What is this?"));

        // A tokenizer of the user's own type is not in the file: loading names the option that supplies it.
        using var custom = Create(Small(_reference.Checkpoint(), Characters()));
        var bytes = custom.Serialize();
        using var without = Create(Small());
        Assert.Contains("Tokenizer in its options", Assert.Throws<InvalidOperationException>(() => without.Deserialize(bytes)).Message);
        using var with = Create(Small(tokenizer: Characters()));
        with.Deserialize(bytes);
        Assert.Equal(custom.Answer(new[] { _reference.Image(0) }, "What is this?"), with.Answer(new[] { _reference.Image(0) }, "What is this?"));
    }

    [Fact(Timeout = 600000)]
    public async Task FileOfAnEarlierRelease_IsRefusedWithTheReason()
    {
        await Task.Yield();
        using var model = Create(Small(tokenizer: Characters()));
        var before = model.GetParameters().ToArray();
        var error = Assert.Throws<NotSupportedException>(() => model.Deserialize(VisualChatReference.SavedByRelease0236("qwen2_vl")));
        Assert.Contains("0.236.1", error.Message);
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_AppliesConfiguredLossOnlyToScoredCaptionTokens()
    {
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        var loss = new OffsetCrossEntropy();
        using var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureLossFunction(loss)
            .ConfigureOptimizer(Sgd())
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (index, _) => Task.FromResult(
                (_reference.Image(index), new Tensor<double>(Answers().ToArray().Skip(index * 4).Take(4).ToArray(), new[] { 4 }))), batchSize: 2))
            .BuildAsync();

        // Streaming shuffles images, never the tokens of either answer. Both -100 pads are omitted.
        Assert.Equal(new[] { 6, 104 }, loss.Shape);
        int[] labels = loss.Target[40] == 1.0 ? new[] { 40, 41, 42, 2, 50, 2 } : new[] { 50, 2, 40, 41, 42, 2 };
        for (int row = 0; row < labels.Length; row++)
            for (int col = 0; col < 104; col++)
                Assert.Equal(labels[row] == col ? 1.0 : 0.0, loss.Target[row * 104 + col]);
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss") + OffsetCrossEntropy.Offset,
            model.GetLastLoss(), 10);
        // The offset changes the value but leaves all gradients equal to the independent reference.
        using var expected = Create(Small(_reference.Checkpoint("updated")));
        VisualChatReference.Same(expected.GetParameters().ToArray(),
            new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-9);
    }

    private sealed class OffsetCrossEntropy : CrossEntropyWithLogitsLoss<double>
    {
        public const double Offset = 2.0;
        public int[] Shape { get; private set; } = Array.Empty<int>();
        public double[] Target { get; private set; } = Array.Empty<double>();

        public override Tensor<double> ComputeTapeLoss(Tensor<double> predicted, Tensor<double> target)
        {
            Shape = predicted.Shape.ToArray();
            Target = target.ToArray();
            return Engine.TensorAddScalar(base.ComputeTapeLoss(predicted, target), Offset);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TakesTheSameStepAndAnswers()
    {
        await Task.Yield();
        using var direct = Create(Small(_reference.Checkpoint(), Characters()));
        direct.Train(Batch(), Answers());
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Sgd())
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (index, _) => Task.FromResult(
                (_reference.Image(index), new Tensor<double>(Answers().ToArray().Skip(index * 4).Take(4).ToArray(), new[] { 4 }))), batchSize: 2))
            .BuildAsync();
        VisualChatReference.Same(direct.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-12);
        string expected = direct.Answer(new[] { _reference.Image(0) }, "What is this?");
        Assert.Equal(expected, result.AnswerQuestion(_reference.Image(0), "What is this?"));
        Assert.Equal(expected, (await result.AsChatClient().GetResponseAsync(new[]
        {
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(0), new TextContent("What is this?") }),
        })).Message.Text);
    }

    [Fact(Timeout = 600000)]
    public async Task OtherFileLayoutsLoad_AndWrongOnesAreRefused()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        // The names of the current Hugging Face classes.
        using var current = Create(Small(_reference.Checkpoint(rename: name =>
            name == "lm_head.weight" ? name
            : name.StartsWith("model.", StringComparison.Ordinal) ? "model.language_model." + name.Substring(6)
            : "model." + name)));
        Assert.Equal(model.GetParameters().ToArray(), current.GetParameters().ToArray());

        Assert.Contains("rope_theta", Assert.Throws<ArgumentException>(
            () => Create(Small(_reference.Checkpoint(config: c => c["rope_theta"] = 1e4)))).Message);
        Assert.Contains("rotary sections", Assert.Throws<ArgumentException>(
            () => Create(Small(_reference.Checkpoint(config: c => c["rope_scaling"] = JObject.Parse("{\"mrope_section\": [1, 2, 3]}"))))).Message);
        Assert.Contains("tie_word_embeddings", Assert.Throws<ArgumentException>(
            () => Create(Small(_reference.Checkpoint(config: c => c["tie_word_embeddings"] = true)))).Message);
        Assert.Contains("qwen2_5_vl", Assert.Throws<NotSupportedException>(
            () => Create(Small(_reference.Checkpoint(config: c => c["model_type"] = "qwen2_5_vl")))).Message);
        Assert.Throws<InvalidDataException>(() => Create(Small(_reference.Checkpoint(rename: name => name == "visual.merger.ln_q.bias" ? null : name))));
    }

    [Fact]
    public void Options_AreUsedOrRefused()
    {
        var few = Small(_reference.Checkpoint());
        few.MaxVisualTokens = 8;
        using var model = Create(few);
        Assert.Equal((16, 32), model.Network.Resolution(20, 40));
        Assert.Throws<ArgumentException>(() => model.Network.Resolution(1, 201));
        Assert.Throws<FileNotFoundException>(() => model.Answer(new[] { _reference.Image(0) }, "What is this?"));

        // The 2B model's layout: the token table scores the tokens, and there is no output layer to load.
        var tied = Small(_reference.Checkpoint(rename: name => name == "lm_head.weight" ? null : name, config: c => c["tie_word_embeddings"] = true), Characters());
        tied.TieWordEmbeddings = true;
        using var small = Create(tied);
        Assert.Equal(new[] { 1, 104 }, small.Predict(_reference.Image(0)).Shape.ToArray());
        // A checkpoint that disagrees with the option is refused, and never loads with an untrained output layer.
        var untied = Small(_reference.Checkpoint(rename: name => name == "lm_head.weight" ? null : name, config: c => c["tie_word_embeddings"] = true));
        Assert.Contains(nameof(Qwen2VLOptions.TieWordEmbeddings), Assert.Throws<ArgumentException>(() => Create(untied)).Message);
        tied.Pretrained = _reference.Checkpoint(config: c => c["tie_word_embeddings"] = false);
        Assert.Contains(nameof(Qwen2VLOptions.TieWordEmbeddings), Assert.Throws<ArgumentException>(() => Create(tied)).Message);
        Assert.Throws<InvalidDataException>(() => Create(Small(_reference.Checkpoint(
            rename: name => name == "lm_head.weight" ? null : name, config: c => c.Remove("tie_word_embeddings")))));

        void Refused(Action<Qwen2VLOptions> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Create(options));
        }
        Refused(o => o.NumHeads = 4);
        Refused(o => o.ImageSize = 448);
        Refused(o => o.MaxPixels = 100);
        Refused(o => o.VisionNumHeads = 3);
        Refused(o => o.RotarySections = new[] { 2, 2, 3 });
        Refused(o => o.DropoutRate = 1);
    }
}
