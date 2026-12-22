using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using AiDotNet.VisionLanguage.VideoLanguage;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

/// <summary>
/// VideoLLaMA2 against the authors' network (tools/reference-data/videollama2_reference.py): the CLIP tower, both connectors, the
/// language model with its head, and one training step.
/// </summary>
public class VideoLLaMA2PaperTests
{
    private const int Side = 14, Width = 12, Vocabulary = 16, Frames = 3;

    private static VideoLLaMA2Options Small(bool stc = true, PretrainedSource? source = null) => new()
    {
        ImageSize = Side, PatchSize = 7, VisionDim = 8, VisionNumHeads = 2, VisionFfnDim = 16, NumVisionLayers = 2, STCStageDepth = 2,
        DecoderDim = Width, DecoderNumHeads = 6, DecoderNumKeyValueHeads = 2, DecoderFfnDim = 20, NumDecoderLayers = 2, RoPETheta = 500,
        MaxSequenceLength = 200, MaxGenerationLength = 6, VocabSize = Vocabulary, MaxFrames = Frames, EnableSpatialTemporalConv = stc,
        Pretrained = source,
    };

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.FourDimensional, taskType: NeuralNetworkTaskType.TextGeneration,
        inputHeight: Side, inputWidth: Side, inputDepth: 3, inputFrames: Frames, outputSize: Vocabulary);

    private static VideoLLaMA2<double> Create(VideoLLaMA2Options options, double learningRate = 0.05) => new(Architecture(), options,
        new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = learningRate, MaxIterations = 1, BatchSize = 2 }));

    private static Tensor<double> Videos(TextEncoderReference reference) => new(
        TextEncoderReference.Values(reference.Case, "frames"), new[] { 2, Frames, 3, Side, Side });

    private static Tensor<double> Captions(TextEncoderReference reference) => new(
        TextEncoderReference.Values(reference.Case, "captions"), new[] { 2, 3 });

    // One video of the two, as separate frames.
    private static List<Tensor<double>> FirstVideo(TextEncoderReference reference)
    {
        var values = TextEncoderReference.Values(reference.Case, "frames");
        int size = 3 * Side * Side;
        return Enumerable.Range(0, Frames).Select(f => new Tensor<double>(values.Skip(f * size).Take(size).ToArray(), new[] { 3, Side, Side })).ToList();
    }

    private static List<double[]> Connector(VideoLLaMA2<double> model) =>
        model.Network.TrainableLayers().SelectMany(layer => AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(new[] { layer }))
            .Select(tensor => tensor.ToArray()).ToList();

    [Theory(Timeout = 600000)]
    [InlineData("stc")]
    [InlineData("mlp")]
    public async Task Network_MatchesTheAuthors(string connector)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("videollama2_" + connector);
        using var model = Create(Small(connector == "stc", reference.Checkpoint()));

        var normalized = Videos(reference);
        for (int i = 0; i < normalized.Length; i++)
        {
            int channel = i / (Side * Side) % 3;
            var defaults = new VideoLLaMA2Options();
            normalized[i] = (normalized[i] - defaults.ImageMean[channel]) / defaults.ImageStd[channel];
        }
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "visual"), model.Network.Encode(normalized), "visual tokens");
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "logits"), model.Predict(Videos(reference)), "scores");
    }

    [Theory(Timeout = 600000)]
    [InlineData("stc")]
    [InlineData("mlp")]
    public async Task TrainingStep_MatchesTheAuthorsAndLeavesTheRestFrozen(string connector)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("videollama2_" + connector);
        using var model = Create(Small(connector == "stc", reference.Checkpoint()));
        var before = model.GetParameters().ToArray();

        model.Train(Videos(reference), Captions(reference));
        Same(reference, "loss", model.GetLastLoss());

        // The expected weights go through the same loader: the published state with the updated connector.
        var state = (JObject)TextEncoderReference.Required<JObject>(reference.Case, "state").DeepClone();
        foreach (var property in TextEncoderReference.Required<JObject>(reference.Case, "updated").Properties()) state[property.Name] = property.Value.DeepClone();
        reference.Case["updated_state"] = state;
        using var expected = Create(Small(connector == "stc", reference.Checkpoint("updated_state")));
        var wanted = expected.GetParameters().ToArray();
        var actual = model.GetParameters().ToArray();
        Assert.Equal(wanted.Length, actual.Length);
        for (int i = 0; i < wanted.Length; i++) Assert.True(Math.Abs(wanted[i] - actual[i]) < 1e-9, $"weight {i}: expected {wanted[i]:R}, got {actual[i]:R}");
        Assert.NotEqual(before, actual);

        model.Train(Videos(reference), Captions(reference));
        Same(reference, "loss_after", model.GetLastLoss());
    }

    private static void Same(TextEncoderReference reference, string name, double actual) =>
        Assert.True(Math.Abs((double)TextEncoderReference.Required<JValue>(reference.Case, name) - actual) < 1e-10, $"{name}: got {actual:R}");

    /// <summary>Encodes the published prompt's two parts to the ids the reference used; token i is spelled "ti".</summary>
    private sealed class PromptTokenizer : AiDotNet.Tokenization.Core.TokenizerBase
    {
        public PromptTokenizer() : base(
            new Vocabulary(Enumerable.Range(0, VideoLLaMA2PaperTests.Vocabulary).ToDictionary(id => "t" + id, id => id), "t2"),
            new SpecialTokens { BosToken = "t1", EosToken = "t15", UnkToken = "t2", PadToken = "", ClsToken = "", SepToken = "", MaskToken = "" })
        {
        }

        public int End { set => SpecialTokens.EosToken = "t" + value; }

        public override List<string> Tokenize(string text) => throw new NotSupportedException();

        protected override string CleanupTokens(List<string> tokens) => string.Join(" ", tokens);

        public List<string> Texts { get; } = new();

        public override TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            Assert.False(options is null || options.AddSpecialTokens);
            Texts.Add(text);
            return new TokenizationResult { TokenIds = Texts.Count % 2 == 1 ? new List<int> { 6, 2 } : new List<int> { 8, 11 } };
        }
    }

    [Theory(Timeout = 600000)]
    [InlineData("stc")]
    [InlineData("mlp")]
    public async Task Answer_IsTheAuthorsGreedyAnswerToTheirPrompt(string connector)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("videollama2_" + connector);
        var tokenizer = new PromptTokenizer();
        var options = Small(connector == "stc", reference.Checkpoint());
        options.Tokenizer = tokenizer;
        options.SystemPrompt = "Be brief.";
        using var model = Create(options);
        var frames = FirstVideo(reference);

        // Six tokens, none of them the end of the sequence.
        var ids = model.GenerateFromVideo(frames, "What happens?");
        Assert.Equal(TextEncoderReference.Values(reference.Case, "answer"), ids.ToArray());
        Assert.Equal(new[] { " [INST] Be brief.\n\n", "\nWhat happens? [/INST]" }, tokenizer.Texts);
        Assert.Equal(tokenizer.Decode(ids.ToArray().Select(id => (int)id).ToList()), model.Answer(frames, "What happens?"));

        // Stopping: make the second token of the answer the end of the sequence.
        int end = (int)ids[1];
        tokenizer.End = end;
        var stopped = model.GenerateFromVideo(frames, "What happens?");
        Assert.Equal(ids.ToArray().TakeWhile(id => (int)id != end).Count() + 1, stopped.Length);
    }

    [Fact(Timeout = 600000)]
    public async Task Answering_WithoutATokenizer_Throws()
    {
        await Task.Yield();
        using var model = Create(Small());
        var image = new Tensor<double>(new[] { 3, Side, Side });
        Assert.Contains("needs a tokenizer", Assert.Throws<InvalidOperationException>(() => model.GenerateFromImage(image, "What is this?")).Message);
        Assert.Contains("needs a tokenizer", Assert.Throws<InvalidOperationException>(() => model.Answer(new[] { image }, "What is this?")).Message);
    }

    [Theory]
    [InlineData(1, new[] { 0, 0, 0, 0, 0, 0, 0, 0 })]
    [InlineData(8, new[] { 0, 1, 2, 3, 4, 5, 6, 7 })]
    [InlineData(100, new[] { 6, 19, 31, 43, 56, 68, 80, 93 })]
    public void Frames_AreSampledAsTheAuthorsDo(int count, int[] expected)
    {
        var options = Small();
        options.MaxFrames = 8;
        using var model = Create(options);
        Assert.Equal(expected, model.FrameIndices(count));
    }

    [Fact(Timeout = 600000)]
    public async Task AnImage_IsAStillVideo()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("videollama2_stc");
        using var model = Create(Small(source: reference.Checkpoint()));
        var frame = FirstVideo(reference)[0];
        var still = new Tensor<double>(Enumerable.Repeat(frame.ToArray(), Frames).SelectMany(v => v).ToArray(), new[] { Frames, 3, Side, Side });
        Assert.Equal(model.Predict(still).ToArray(), model.Predict(frame).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_PredictTheSame()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("videollama2_stc");
        using var model = Create(Small(source: reference.Checkpoint()));
        model.Train(Videos(reference), Captions(reference));
        var expected = model.Predict(Videos(reference)).ToArray();

        using var loaded = Create(Small());
        Assert.NotEqual(expected, loaded.Predict(Videos(reference)).ToArray());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(Videos(reference)).ToArray());

        var clone = model.Clone();
        Assert.Equal(expected, clone.Predict(Videos(reference)).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TakesTheAuthorsStep()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("videollama2_stc");
        using var direct = Create(Small(source: reference.Checkpoint()));
        direct.Train(Videos(reference), Captions(reference));

        using var model = Create(Small(source: reference.Checkpoint()));
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, MaxIterations = 1, BatchSize = 2 }))
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (index, _) =>
            {
                var videos = Videos(reference).ToArray();
                var captions = Captions(reference).ToArray();
                int size = videos.Length / 2;
                return Task.FromResult((new Tensor<double>(videos.Skip(index * size).Take(size).ToArray(), new[] { Frames, 3, Side, Side }),
                    new Tensor<double>(captions.Skip(index * 3).Take(3).ToArray(), new[] { 3 })));
            }, batchSize: 2))
            .BuildAsync();
        var expected = Connector(direct);
        var actual = Connector(model);
        Assert.Equal(expected.Count, actual.Count);
        for (int t = 0; t < expected.Count; t++)
            for (int i = 0; i < expected[t].Length; i++) Assert.True(Math.Abs(expected[t][i] - actual[t][i]) < 1e-12, $"tensor {t}, value {i}");
    }

    [Fact]
    public void ACheckpointTheOptionsDoNotDescribe_IsRefused()
    {
        using var reference = new TextEncoderReference("videollama2_stc");
        Assert.Contains("mlp2x_gelu", Assert.Throws<NotSupportedException>(() => Create(Small(stc: false, reference.Checkpoint()))).Message);
        Assert.Contains("rope_theta", Assert.Throws<ArgumentException>(
            () => Create(Small(source: reference.Checkpoint(config: config => config["rope_theta"] = 10000.0)))).Message);
        Assert.Throws<InvalidDataException>(() => Create(Small(source: reference.Checkpoint(rename: name => name == "lm_head.weight" ? null : name))));
    }

    [Fact]
    public void OptionsWithoutAnEffect_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => Create(Change(options => options.NumHeads = 4)));
        Assert.Throws<ArgumentException>(() => Create(Change(options => options.ProjectionDim = 8)));
        var layers = new NeuralNetworkArchitecture<double>(InputType.FourDimensional, NeuralNetworkTaskType.TextGeneration,
            inputHeight: Side, inputWidth: Side, inputDepth: 3, inputFrames: Frames, outputSize: Vocabulary,
            layers: new List<AiDotNet.Interfaces.ILayer<double>> { new DenseLayer<double>(4) });
        Assert.Throws<NotSupportedException>(() => new VideoLLaMA2<double>(layers, Small()));

        static VideoLLaMA2Options Change(Action<VideoLLaMA2Options> change)
        {
            var options = Small();
            change(options);
            return options;
        }
    }

    [Fact]
    public void Defaults_AreThePublishedConfiguration()
    {
        // huggingface.co/DAMO-NLP-SG/VideoLLaMA2-7B config.json, and max_new_tokens in the authors' mm_infer.
        var options = new VideoLLaMA2Options();
        Assert.Equal((4096, 32, 32, 8, 14336, 32000), (options.DecoderDim, options.NumDecoderLayers, options.DecoderNumHeads,
            options.DecoderNumKeyValueHeads, options.DecoderFfnDim, options.VocabSize));
        Assert.Equal((1000000.0, 0.0, 32768, 2048, 8), (options.RoPETheta, options.DropoutRate, options.MaxSequenceLength,
            options.MaxGenerationLength, options.MaxFrames));
        Assert.StartsWith("<<SYS>>\nYou are a helpful, respectful and honest assistant.", options.SystemPrompt);
        var copy = new VideoLLaMA2Options(new VideoLLaMA2Options { Tokenizer = new PromptTokenizer(), Pretrained = PretrainedSource.HuggingFace("a/b") });
        Assert.True(copy.Tokenizer is not null && copy.Pretrained is not null);
    }
}
