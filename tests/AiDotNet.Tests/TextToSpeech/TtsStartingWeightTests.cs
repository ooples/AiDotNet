using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.Latest;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>The symbol tables start with the spread their references train from.</summary>
public class TtsStartingWeightTests
{
    private static NeuralNetworkArchitecture<float> Architecture(int seed = 5) => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 80) { RandomSeed = seed };

    private static NeuralNetworkBase<float> Create(string model, int seed = 5) => model switch
    {
        "FastSpeech" => new FastSpeech<float>(Architecture(seed), new FastSpeechOptions()),
        "FastSpeech2" => new FastSpeech2<float>(Architecture(seed), new FastSpeech2Options()),
        "AlignTTS" => new AlignTTS<float>(Architecture(seed), new AlignTTSOptions()),
        "ForwardTacotron" => new ForwardTacotron<float>(Architecture(seed), new ForwardTacotronOptions()),
        "SpeedySpeech" => new SpeedySpeech<float>(Architecture(seed), new SpeedySpeechOptions()),
        "TransformerTTS" => new TransformerTTS<float>(Architecture(seed), new TransformerTTSOptions()),
        "DeepVoice3" => new DeepVoice3<float>(Architecture(seed), new DeepVoice3Options()),
        "GlowTTS" => new GlowTTS<float>(Architecture(seed), new GlowTTSOptions()),
        "GradTTS" => new GradTTS<float>(Architecture(seed), new GradTTSOptions()),
        "PortaSpeech" => new PortaSpeech<float>(Architecture(seed), new PortaSpeechOptions()),
        "MatchaTTS" => new MatchaTTS<float>(Architecture(seed), new MatchaTTSOptions()),
        "CoMoSpeech" => new CoMoSpeech<float>(Architecture(seed), new CoMoSpeechOptions()),
        "ProDiff" => new ProDiff<float>(Architecture(seed), new ProDiffOptions()),
        "Tacotron" => new Tacotron<float>(Architecture(seed), new TacotronOptions()),
        "Tacotron2" => new Tacotron2<float>(Architecture(seed), new Tacotron2Options()),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "Unknown model."),
    };

    private static float[] SymbolTable(NeuralNetworkBase<float> model, out int symbols, out int width)
    {
        var layer = model.Layers.OfType<EmbeddingLayer<float>>().First();
        (symbols, width) = (layer.VocabularySize, layer.EmbeddingDimension);
        return layer.GetMaterializedEmbeddingTable().ToArray();
    }

    /// <summary>PyTorch's <c>nn.Embedding</c> is N(0, 1); r9y9's Deep Voice 3 uses 0.1; keithito's Tacotron a normal of 0.5
    /// cut at two deviations (0.88 of its spread).</summary>
    [Theory]
    [InlineData("FastSpeech", 1.0)]
    [InlineData("FastSpeech2", 1.0)]
    [InlineData("AlignTTS", 1.0)]
    [InlineData("ForwardTacotron", 1.0)]
    [InlineData("SpeedySpeech", 1.0)]
    [InlineData("TransformerTTS", 1.0)]
    [InlineData("DeepVoice3", 0.1)]
    [InlineData("Tacotron", 0.43981)]
    public void SymbolTable_HasTheReferencesSpread(string model, double deviation)
        => Assert.InRange(Deviation(SymbolTable(Create(model), out _, out _)) / deviation, 0.95, 1.05);

    /// <summary>These references draw N(0, 1/width) and scale the looked-up rows by √width.</summary>
    [Theory]
    [InlineData("GlowTTS")]
    [InlineData("GradTTS")]
    [InlineData("PortaSpeech")]
    [InlineData("MatchaTTS")]
    [InlineData("CoMoSpeech")]
    [InlineData("ProDiff")]
    public void ScaledSymbolTable_HasTheReferencesSpread(string model)
    {
        var table = SymbolTable(Create(model), out _, out int width);
        Assert.InRange(Deviation(table) * Math.Sqrt(width), 0.95, 1.05);
    }

    [Fact]
    public void Tacotron2SymbolTable_IsUniformInTheReferencesBounds()
    {
        var table = SymbolTable(Create("Tacotron2"), out int symbols, out int width);
        double bound = Math.Sqrt(6.0 / (symbols + width));
        Assert.All(table, value => Assert.InRange(value, -bound * 1.0001, bound * 1.0001));
        Assert.InRange(Deviation(table) / (bound / Math.Sqrt(3)), 0.95, 1.05);
    }

    [Theory]
    [InlineData("FastSpeech")]
    [InlineData("Tacotron")]
    [InlineData("Tacotron2")]
    public void SymbolTable_FollowsTheModelsSeed(string model)
    {
        var first = SymbolTable(Create(model), out _, out _);
        Assert.Equal(first, SymbolTable(Create(model), out _, out _));
        Assert.NotEqual(first, SymbolTable(Create(model, seed: 6), out _, out _));
    }

    /// <summary>MegaTTS 3 trains at t = sigmoid(n), n ~ N(0, 1), so logit(t) is a standard normal.</summary>
    [Fact]
    public void MegaTTS3FlowTimes_AreLogitNormal()
    {
        var random = new Random(4);
        var logits = Enumerable.Range(0, 20000).Select(_ => MegaTTS3<float>.DrawFlowTime(random)).Select(t => Math.Log(t / (1 - t))).ToArray();
        Assert.InRange(logits.Average(), -0.03, 0.03);
        Assert.InRange(Math.Sqrt(logits.Average(v => v * v)), 0.97, 1.03);
    }

    private static double Deviation(float[] values)
    {
        double mean = values.Average(v => (double)v);
        return Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
    }
}
