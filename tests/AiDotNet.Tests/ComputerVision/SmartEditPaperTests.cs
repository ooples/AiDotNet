using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Editing;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// SmartEdit's language path against the official code (tools/reference-data/smartedit_reference.py): CLIP features, the
/// language model with LoRA and the added tokens, the answer's cross-entropy, the QFormer and the interaction module.
/// </summary>
public class SmartEditPaperTests
{
    private const int Vocabulary = 20;
    private static readonly int[] Before = { 1, 5, Vocabulary, 7, Vocabulary + 1 };
    private static readonly int[] After = { Vocabulary + 2, 3, 4 };
    private static readonly int[] Answer = { 6, 9, Vocabulary + 3, Vocabulary + 4, Vocabulary + 5, Vocabulary + 6, 2 };

    private static JsonElement Fixture()
    {
        const string name = "smartedit_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    // The weights and the image are single-precision numbers, written with the nine digits that identify each one.
    private static double[] Singles(JsonElement e) => e.EnumerateArray().Select(v => (double)(float)v.GetDouble()).ToArray();

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance, $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    private static SmartEditNetwork<double> Small(int vocabulary = Vocabulary) => new(AiDotNetEngine.Current, new SmartEditConfiguration
    {
        Clip = new ClipVisionConfiguration { ImageSize = 28, PatchSize = 14, Hidden = 16, Layers = 2, Heads = 2, Intermediate = 32 },
        Llm = new LlamaConfiguration
        {
            VocabSize = 0, Hidden = 16, Layers = 2, Heads = 2, KeyValueHeads = 2, Intermediate = 24, RmsEpsilon = 1e-6,
            LoraRank = 2, LoraAlpha = 3, DeferAllocation = true,
        },
        Vocabulary = vocabulary, ImageTokens = 4, Queries = 5, QueryWidth = 8, QueryLayers = 3, QueryHeads = 2, DenoiserWidth = 6,
    });

    [Fact]
    public void FreshModelCachesTheClipEmptyPrompt()
    {
        var network = Small();
        var states = network.NullText;
        Assert.Equal(new[] { 1, 5, 8 }, states.Shape.ToArray());
        Assert.Contains(states.ToArray(), value => Math.Abs(value) > 1e-8);
        Assert.DoesNotContain(states.ToArray(), value => double.IsNaN(value) || double.IsInfinity(value));
        Assert.Equal(states.ToArray(), network.NullText.ToArray());
    }

    [Fact]
    public void CheckpointWithoutNullTextUsesItsFrozenTextEncoder()
    {
        var state = Fixture().GetProperty("state");
        var network = Small();
        var encoder = new Moq.Mock<AiDotNet.Interfaces.IConditioningModule<double>>();
        var expected = new Tensor<double>(Enumerable.Range(1, 40).Select(i => (double)i).ToArray(), new[] { 1, 5, 8 });
        encoder.Setup(e => e.GetUnconditionalEmbedding(1)).Returns(expected);
        var source = AiDotNet.ModelLoading.TorchTensorSource.From(name =>
            name != "null_text_embeddings" && state.TryGetProperty(name, out var item) ? Singles(item) : null);
        network.Load(source, encoder.Object);
        Assert.Equal(expected.ToArray(), network.NullText.ToArray());
        encoder.Verify(e => e.GetUnconditionalEmbedding(1), Moq.Times.Once);
    }

    private static double[] Transposed(double[] values, int rows, int columns)
    {
        var result = new double[values.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++) result[(c * rows) + r] = values[(r * columns) + c];
        return result;
    }

    [Fact(Timeout = 300000)]
    public async Task LanguagePath_MatchesTheOfficialCode_WithItsGradients()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var k = Fixture();
        var state = k.GetProperty("state");
        var network = Small();
        var read = new HashSet<string>();
        network.Load(AiDotNet.ModelLoading.TorchTensorSource.From((name, shape) =>
        {
            read.Add(name);
            return Singles(state.GetProperty(name));
        }));
        // Every published tensor has a place.
        Assert.Empty(state.EnumerateObject().Select(p => p.Name).Where(name => !read.Contains(name)));

        var image = new Tensor<double>(Singles(k.GetProperty("image")), new[] { 1, 3, 28, 28 });
        var features = network.ImageFeatures(image);
        AssertClose(Values(k.GetProperty("features")), features.ToArray(), 1e-8, "image features");

        // Without words of its own: the prompt first, then the image tokens through the cache.
        var silent = network.GenerateImageStates(Before, features, After, endToken: 2, maxNewTokens: 0, temperature: 0, new Random(1));
        AssertClose(Values(k.GetProperty("silent_states")), silent.ToArray(), 1e-8, "states without an answer");

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(network.TrainableLayers);
        using var tape = new GradientTape<double>();
        var (states, loss) = network.ReadAnswer(Before, features, After, Answer);
        var (text, picture) = network.Guide(states, features, 4, 4);
        Tensor<double> Squares(Tensor<double> x) => engine.ReduceSum(engine.TensorMultiply(x, x), null);
        var total = engine.TensorAdd(engine.TensorAdd(engine.Reshape(loss, new[] { 1 }), engine.Reshape(Squares(text), new[] { 1 })),
            engine.Reshape(Squares(picture), new[] { 1 }));
        var gradients = tape.ComputeGradients(total, sources: parameters);

        AssertClose(Values(k.GetProperty("answer_states")), states.ToArray(), 1e-8, "states of an answer");
        Assert.Equal(k.GetProperty("answer_loss").GetDouble(), loss.ToArray().Single(), 7);
        AssertClose(Values(k.GetProperty("text")), text.ToArray(), 1e-8, "denoiser text");
        AssertClose(Values(k.GetProperty("picture")), picture.ToArray(), 1e-8, "denoiser features");

        // The trainable parts in order: the LoRA branches (first layer's query A and B first), the added tokens' table.
        double[] Gradient(int length, double[] weights) => gradients.Single(pair => pair.Key.Length == length
            && pair.Key.ToArray().Zip(weights, (a, b) => Math.Abs(a - b)).All(difference => difference < 1e-7)).Value.ToArray();
        var expected = k.GetProperty("gradients");
        double[] Stored(string name) => Singles(state.GetProperty(name));
        const string query = "model.layers.0.self_attn.q_proj.lora_";
        AssertClose(Transposed(Values(expected.GetProperty("lora_a")), 2, 16), Gradient(32, Transposed(Stored(query + "A.weight"), 2, 16)), 1e-6, "LoRA A");
        AssertClose(Transposed(Values(expected.GetProperty("lora_b")), 16, 2), Gradient(32, Transposed(Stored(query + "B.weight"), 16, 2)), 1e-6, "LoRA B");
        AssertClose(Values(expected.GetProperty("sd_query_tokens")), Gradient(40, Stored("sd_query_tokens")), 1e-6, "queries");
        const int words = Vocabulary * 16;
        AssertClose(Values(expected.GetProperty("embed_tokens")).Skip(words).ToArray(),
            Gradient(7 * 16, Stored("model.embed_tokens.weight").Skip(words).ToArray()), 1e-6, "added tokens");
    }

    [Fact]
    public void Conversation_HasTheOfficialWording()
    {
        var network = Small(vocabulary: 300);
        var conversation = SmartEditConversation.Create("make it red", 0, null, network);
        // The byte tokenizer: id b + 1 is byte b.
        string Text(IEnumerable<int> ids) => Encoding.UTF8.GetString(ids.Where(id => id > 0 && id < 300).Select(id => (byte)(id - 1)).ToArray());

        Assert.Equal("A chat between a curious user and an artificial intelligence assistant. The assistant can generate . The assistant needs to "
            + "conduct the image to image translation task based on given image and text information. The assistant gives helpful, detailed, "
            + "and polite answers to the user's questions. USER: Could you produce an image based on the previous image and text description \"",
            Text(conversation.Before));
        Assert.Equal("make it red\"? ASSISTANT:", Text(conversation.After));
        Assert.Equal("Certainly, I can create the image you requested", Text(conversation.Answer));
        Assert.Equal(network.ImageStart, conversation.Before.Last());
        Assert.Equal(network.ImageEnd, conversation.After[0]);
        Assert.Equal(new[] { 303, 304, 305, 306, conversation.EndToken }, conversation.Answer.Skip(conversation.Answer.Length - 5));
        Assert.Throws<ArgumentException>(() => SmartEditConversation.Create(" ", 0, null, network));
    }

    [Theory]
    [InlineData("ImageMean")]
    [InlineData("ImageStd")]
    public void MissingNormalization_IsNamed(string name)
    {
        var options = new SmartEditOptions<double>();
        typeof(SmartEditOptions<double>).GetProperty(name)?.SetValue(options, null);
        Assert.Throws<ArgumentException>(name, () => new SmartEditOptions<double>(options));
        Assert.Throws<ArgumentException>(name, () => new SmartEdit<double>(options: options));
    }

    [Fact]
    public void LargeModelHeader_OmitsUnrepresentableFlatDimensions()
    {
        Assert.Equal(new[] { int.MaxValue }, AiDotNet.Diffusion.DiffusionModelBase<double>.ParameterHeaderShape(int.MaxValue));
        Assert.Empty(AiDotNet.Diffusion.DiffusionModelBase<double>.ParameterHeaderShape((long)int.MaxValue + 1));
        Assert.Empty(AiDotNet.Diffusion.DiffusionModelBase<double>.ParameterHeaderShape(7_000_000_000L));
    }

    [Fact]
    public void SizesThatCannotWork_AreRefused()
    {
        static void Refuses(Action<SmartEditOptions<double>> change)
        {
            var options = new SmartEditOptions<double>();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => new SmartEdit<double>(options: options));
        }
        Refuses(o => o.ImageSize = 225);
        Refuses(o => o.VisionDim = 40);
        Refuses(o => o.NumHeads = 3);
        Refuses(o => o.ImageStd = new[] { 1.0, 0.0, 1.0 });
        Refuses(o => o.ImageStd = new[] { 1.0, double.PositiveInfinity, 1.0 });
        Refuses(o => o.ImageMean = new[] { 0.0, double.NaN, 0.0 });
        Refuses(o => o.ImageMean = new[] { 0.0, 0.0, double.NegativeInfinity });
        Refuses(o => o.MaxGenerationLength = -1);
        Refuses(o => o.ConditionDropoutProbability = -0.01);
        Refuses(o => o.ConditionDropoutProbability = double.NaN);
        Refuses(o => o.ConditionDropoutProbability = 0.34);
    }
}
