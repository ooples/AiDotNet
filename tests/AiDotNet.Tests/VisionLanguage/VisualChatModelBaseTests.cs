using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.VisionLanguage;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// The base of the models that talk about images, on a small model: one feature row per image row, a decoder that starts
/// random and is trained to describe two pictures.
/// </summary>
public class VisualChatModelBaseTests
{
    private const int Hidden = 24;

    private static Tensor<double> Picture(double red, double green, double blue, int height = 2, int width = 3) =>
        new(Enumerable.Range(0, 3 * height * width).Select(i => i < height * width ? red : i < 2 * height * width ? green : blue).ToArray(),
            new[] { 3, height, width });

    private static CharacterTokenizer Letters() =>
        CharacterTokenizer.CreateAscii(new SpecialTokens { UnkToken = "[UNK]", PadToken = "", BosToken = "", EosToken = "[EOS]", SepToken = "", ClsToken = "", MaskToken = "" });

    private static Tensor<double> Target(CharacterTokenizer tokenizer, params string[] answers)
    {
        var rows = answers.Select(a => tokenizer.Encode(a, new EncodingOptions { AddSpecialTokens = false }).TokenIds
            .Append(tokenizer.Vocabulary.GetTokenId("[EOS]")).Select(id => (double)id).ToArray()).ToArray();
        int length = rows.Max(r => r.Length);
        return new Tensor<double>(rows.SelectMany(r => r.Concat(Enumerable.Repeat(-100.0, length - r.Length))).ToArray(), new[] { rows.Length, length });
    }

    private static readonly Lazy<(TalkingModel Model, Tensor<double>[] Pictures)> Trained = new(() =>
    {
        var model = new TalkingModel(Letters());
        var pictures = new[] { Picture(1, 0, 0), Picture(0, 0, 1) };
        var batch = AiDotNetEngine.Current.TensorStack(pictures, axis: 0);
        var target = Target(model.Letters, "a red door", "blue sky");
        for (int step = 0; step < 250; step++) model.Train(batch, target);
        return (model, pictures);
    });

    [Fact(Timeout = 300000)]
    public async Task TrainedOnTwoPictures_ItDescribesEach()
    {
        await Task.Yield();
        var (model, pictures) = Trained.Value;
        Assert.Equal("a red door", model.Answer(new[] { pictures[0] }, "?"));
        Assert.Equal("blue sky", model.Answer(new[] { pictures[1] }, "?"));
        Assert.Equal("a red", model.Answer(new[] { pictures[0] }, "?", new TextGenerationOptions { StopSequences = new[] { " do" } }));
        Assert.Equal("a re", model.Answer(new[] { pictures[0] }, "?", new TextGenerationOptions { MaxNewTokens = 4 }));
    }

    [Fact(Timeout = 300000)]
    public async Task Alternatives_ReportTokensThatCoverTheText()
    {
        await Task.Yield();
        var (model, pictures) = Trained.Value;
        var answers = model.AnswerAlternatives(new[] { pictures[0] }, "?", 2, new TextGenerationOptions { BeamCount = 3, AlternativeTokenCount = 2 });
        Assert.Equal(2, answers.Count);
        Assert.Equal("a red door", answers[0].Text);
        foreach (var answer in answers)
        {
            Assert.Equal(answer.Tokens.Count, answer.TokenCount);
            Assert.Equal(answer.Tokens.Sum(t => t.LogProbability), answer.LogProbability, 12);
            int covered = 0;
            foreach (var token in answer.Tokens)
            {
                Assert.Equal(covered, token.TextStart);
                covered += token.TextLength;
                Assert.Equal(2, token.Alternatives.Count);
            }
            Assert.Equal(answer.Text.Length, covered);
        }
        Assert.Equal("d", answers[0].Text.Substring(answers[0].Tokens[4].TextStart, answers[0].Tokens[4].TextLength));
    }

    [Fact(Timeout = 300000)]
    public async Task Chat_ReadsImagesAndStreamsTheSameText()
    {
        await Task.Yield();
        var (model, _) = Trained.Value;
        IChatClient<double> client = model;
        var messages = new[] { new ChatMessage(ChatRole.User, new AiContent[] { ImageContent.FromBytes(RedBitmap(), ImageMediaType.Png), new TextContent("?") }) };
        var response = await client.GetResponseAsync(messages);
        Assert.Equal("a red door", response.Message.Text);
        Assert.Equal(ChatFinishReason.Stop, response.FinishReason);

        var text = new System.Text.StringBuilder();
        ChatFinishReason? finish = null;
        await foreach (var update in client.GetStreamingResponseAsync(messages, new ChatOptions { StopSequences = new[] { "door" } }))
        {
            text.Append(update.TextDelta);
            finish = update.FinishReason ?? finish;
        }
        Assert.Equal("a red", text.ToString());
        Assert.Equal(ChatFinishReason.Stop, finish);

        // A stop sequence at the very start, beginning with the white space that answers leave out.
        var space = new TalkingModel(Letters());
        for (int step = 0; step < 150; step++) space.Train(Picture(1, 0, 0), Target(space.Letters, " a red door"));
        Assert.Equal("a red door", space.Answer(new[] { Picture(1, 0, 0) }, "?"));
        foreach (var (stop, expected) in new[] { (" a", ""), (" ab", "a red door"), (" red", "a") })
        {
            var streamed = new System.Text.StringBuilder();
            await foreach (var update in space.GetStreamingResponseAsync(messages, new ChatOptions { StopSequences = new[] { stop } }))
                streamed.Append(update.TextDelta);
            Assert.Equal(expected, streamed.ToString());
        }

        var limited = await client.GetResponseAsync(messages, new ChatOptions { MaxOutputTokens = 3, Temperature = 0, TopP = 0.5, Seed = 1 });
        Assert.Equal("a r", limited.Message.Text);
        Assert.Equal(ChatFinishReason.Length, limited.FinishReason);
    }

    [Fact(Timeout = 300000)]
    public async Task WhatItCannotDo_IsAnError()
    {
        await Task.Yield();
        var (model, pictures) = Trained.Value;
        var address = new[] { new ChatMessage(ChatRole.User, new AiContent[] { ImageContent.FromUri("https://example.org/a.png") }) };
        await Assert.ThrowsAsync<ArgumentException>(() => model.GetResponseAsync(new ChatMessage[] { null! }));
        await Assert.ThrowsAsync<NotSupportedException>(() => model.GetResponseAsync(address));
        await Assert.ThrowsAsync<NotSupportedException>(() => model.GetResponseAsync(
            new[] { ChatMessage.User("?") }, new ChatOptions { ResponseFormat = ChatResponseFormatKind.Json }));
        Assert.Throws<ArgumentException>(() => model.Answer(pictures, " "));
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { new Tensor<double>(new[] { 1, 2, 3 }) }, "?"));
        Assert.Throws<InvalidOperationException>(() => new TalkingModel(null).Answer(pictures, "?"));
        Assert.Throws<NotSupportedException>(() => new TalkingModel(Letters(), "Its text has not been compared yet.").Answer(pictures, "?"));
    }

    /// <summary>An answer as long as the vocabulary is large is still an answer, not scores of its first token.</summary>
    [Fact(Timeout = 300000)]
    public async Task ATargetAsWideAsTheVocabulary_UsesTheSelectedFormat()
    {
        await Task.Yield();
        var picture = Picture(1, 0, 0);
        (double Loss, double[] Losses) Step(Func<int, double> value, bool firstTokenScores = false)
        {
            using var model = new TalkingModel(Letters(), contextLength: 128) { TrainOnFirstTokenScores = firstTokenScores };
            var scores = model.Predict(picture).ToArray();
            model.Train(picture, new Tensor<double>(Enumerable.Range(0, TalkingModel.Vocabulary).Select(value).ToArray(), new[] { 1, TalkingModel.Vocabulary }));
            double log = Math.Log(scores.Sum(Math.Exp));
            return (model.GetLastLoss(), scores.Select(score => log - score).ToArray());
        }
        var one = Step(i => i == 5 ? 1 : 0, firstTokenScores: true);
        Assert.Equal(one.Losses[5], one.Loss, 8);
        var two = Step(i => i is 5 or 7 ? 0.5 : 0, firstTokenScores: true);
        Assert.Equal((two.Losses[5] + two.Losses[7]) / 2, two.Loss, 8);
        // The mean over all 100 tokens, not a sum weighted by their ids.
        Assert.InRange(Step(i => 5 + i % 20).Loss, 1, 20);
        // The same numbers as the first distribution are a valid sequence of 100 token IDs.
        Assert.NotEqual(one.Loss, Step(i => i == 5 ? 1 : 0).Loss);
        using var scoresOnly = new TalkingModel(Letters()) { TrainOnFirstTokenScores = true };
        Assert.Throws<ArgumentException>(() => scoresOnly.Train(picture, new Tensor<double>(new[] { 1, 3 })));
    }

    [Fact(Timeout = 300000)]
    public async Task FirstTokenScores_UseTheConfiguredLossAndRejectInvalidVocabularyAxes()
    {
        await Task.Yield();
        using var model = new TalkingModel(Letters()) { TrainOnFirstTokenScores = true };
        Assert.IsType<CrossEntropyWithLogitsLoss<double>>(model.DefaultLossFunction);
        var invalid = Assert.Throws<ArgumentException>(() =>
            model.SetLossFunction(new CrossEntropyWithLogitsLoss<double>(classAxis: 0)));
        Assert.Contains("vocabulary", invalid.Message);
        var loss = new MeanSquaredErrorLoss<double>();
        model.SetLossFunction(loss);
        Assert.Same(loss, model.DefaultLossFunction);
        var picture = Picture(1, 0, 0);
        var logits = model.Predict(picture).ToArray();
        var scores = Enumerable.Range(1, logits.Length).Select(i => 2.0 * i / (logits.Length * (logits.Length + 1))).ToArray();
        model.Train(picture, new Tensor<double>(scores, new[] { 1, logits.Length }));
        Assert.Equal(logits.Select((value, i) => Math.Pow(value - scores[i], 2)).Average(), model.GetLastLoss(), 10);
    }

    [Fact(Timeout = 300000)]
    public async Task HiddenStates_BelongToTheWrittenTokens()
    {
        await Task.Yield();
        var (model, pictures) = Trained.Value;
        var (text, states) = model.WithStates(pictures[0]);
        Assert.Equal("a red door", text.Text);
        Assert.Equal(new[] { text.TokenCount, Hidden }, states.Shape.ToArray());
    }

    // A 2 x 2 red bitmap: header, bottom-up BGR rows padded to four bytes.
    private static byte[] RedBitmap()
    {
        var bytes = new byte[54 + 16];
        void Int(int at, int value) => BitConverter.GetBytes(value).CopyTo(bytes, at);
        bytes[0] = (byte)'B'; bytes[1] = (byte)'M';
        Int(2, bytes.Length); Int(10, 54); Int(14, 40); Int(18, 2); Int(22, 2);
        bytes[26] = 1; bytes[28] = 24;
        Int(34, 16);
        foreach (int pixel in new[] { 54, 57, 62, 65 }) bytes[pixel + 2] = 255;
        return bytes;
    }

    private sealed class TalkingModel : VisualChatModelBase<double>
    {
        private readonly CharacterTokenizer? _letters;
        private readonly string? _unavailable;
        private LlamaNetwork<double>? _decoder;
        private DenseLayer<double>? _projector;

        public const int Vocabulary = 100;
        private readonly int _contextLength;

        public TalkingModel(CharacterTokenizer? letters, string? unavailable = null, int contextLength = 64)
            : base(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
                inputHeight: 2, inputWidth: 3, inputDepth: 3, outputSize: 1))
        {
            _letters = letters;
            _unavailable = unavailable;
            _contextLength = contextLength;
            InitializeLayers();
        }

        public CharacterTokenizer Letters => _letters ?? throw new InvalidOperationException();

        public (GeneratedText Text, Tensor<double> States) WithStates(Tensor<double> picture) =>
            AnswerWithHiddenStates(new[] { new VisualChatTurn<double>(ChatRole.User, new[] { new VisualChatPart<double>(null, picture), new VisualChatPart<double>("?", null) }) });

        private protected override LlamaNetwork<double> Decoder => _decoder ?? throw new InvalidOperationException();
        private protected override ITokenizer? ConfiguredTokenizer => _letters;
        private protected override PretrainedSource? PretrainedSource => null;
        private protected override TextGenerationOptions PublishedGeneration => new() { MaxNewTokens = 20 };
        private protected override int ContextLength => _contextLength;
        private protected override string ImageQuestion => "?";
        private protected override string? TextUnavailableReason => _unavailable;

        private protected override void WritePrompt(VisualPrompt<double> prompt, IReadOnlyList<VisualChatTurn<double>> turns)
        {
            foreach (var part in turns.SelectMany(t => t.Parts))
            {
                if (part.Image is { } image)
                {
                    // One feature row per row of the picture: its mean colour, projected.
                    var rows = Engine.TensorPermute(Engine.ReduceMean(image, new[] { 2 }, keepDims: false), new[] { 1, 0 });
                    prompt.Features((_projector ?? throw new InvalidOperationException()).Forward(rows));
                }
                else
                {
                    prompt.Text(part.Text ?? string.Empty);
                }
            }
        }

        protected override void InitializeLayers()
        {
            var layers = new List<LayerBase<double>>();
            _projector = new DenseLayer<double>(Hidden, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>());
            layers.Add(_projector);
            _decoder = new LlamaNetwork<double>(Engine, layers, new LlamaConfiguration
            {
                VocabSize = Vocabulary, Hidden = Hidden, Layers = 1, Heads = 2, KeyValueHeads = 2, Intermediate = 48, RopeTheta = 10000, RmsEpsilon = 1e-5,
            });
            _decoder.InitializeLikeReference(new Random(4));
            Layers.AddRange(layers);
        }

        protected override Tensor<double> PreprocessImage(Tensor<double> image) => image;
        protected override Tensor<double> PostprocessOutput(Tensor<double> modelOutput) => modelOutput;
        public override ModelMetadata<double> GetModelMetadata() => new() { Name = "TalkingModel" };
    }
}
