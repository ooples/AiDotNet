using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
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

    /// <summary>PyTorch's <c>nn.Conv1d</c> and <c>nn.Linear</c> start uniform in ±1/√fan_in, the bias too, whether the layer's
    /// seed is pinned or not.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public void TorchDefault_DrawsTheBiasWithTheWeightsFanIn(int? seed)
    {
        var layer = new DenseLayer<float>(2000, new AiDotNet.ActivationFunctions.IdentityActivation<float>() as AiDotNet.Interfaces.IActivationFunction<float>,
            new AiDotNet.Initialization.TorchDefaultInitializationStrategy<float>()) { RandomSeed = seed };
        layer.Forward(new Tensor<float>([1, 16]));
        foreach (var parameter in new[] { layer.GetWeights(), layer.GetBiases() })
        {
            var values = parameter.ToArray();
            Assert.All(values, value => Assert.InRange(value, -0.25001f, 0.25001f));
            Assert.InRange(Deviation(values) * 4 * Math.Sqrt(3), 0.95, 1.05);
        }
    }

    /// <summary>NATSpeech's FFT block: fairseq's Xavier-uniform attention, PyTorch's convolutions.</summary>
    [Fact]
    public void FftBlock_StartsAsTheReference()
    {
        var block = new FeedForwardTransformerBlock<float>(64, 2, 128, 3, 3);
        block.Forward(new Tensor<float>([1, 5, 64]));
        var layers = block.GetSubLayers();
        var attention = layers.OfType<MultiHeadAttentionLayer<float>>().Single().GetTrainableParameters().Where(p => p.Rank == 2).ToArray();
        Assert.Equal(4, attention.Length);
        var deviations = attention.Select(p => Deviation(p.ToArray())).OrderBy(d => d).ToArray();
        for (int i = 0; i < 3; i++) Assert.InRange(deviations[i] / Math.Sqrt(2.0 / (4 * 64)), 0.95, 1.05);
        Assert.InRange(deviations[3] / Math.Sqrt(2.0 / (2 * 64)), 0.95, 1.05);
        var kernels = layers.OfType<Conv1DLayer<float>>().Select(l => l.GetTrainableParameters()[0]).ToArray();
        Assert.InRange(Deviation(kernels[0].ToArray()) * Math.Sqrt(3 * 3 * 64), 0.95, 1.05);
        Assert.InRange(Deviation(kernels[1].ToArray()) * Math.Sqrt(3 * 3 * 128), 0.95, 1.05);
    }

    /// <summary>PyTorch's recurrent layers start uniform in ±1/√hidden; each gate's bias here stands for PyTorch's two.</summary>
    [Theory]
    [InlineData(RecurrentCellType.Lstm)]
    [InlineData(RecurrentCellType.Gru)]
    public void RecurrentLayers_StartAsPyTorch(RecurrentCellType cell)
    {
        var layer = TorchStart<float>.Recurrent(new BidirectionalRecurrentLayer<float>(100, 400, cell));
        layer.Forward(new Tensor<float>([1, 2, 100]));
        AssertRecurrentStart(layer.GetSubLayers().OfType<LayerBase<float>>(), 1.0 / Math.Sqrt(400));
    }

    [Fact]
    public void ArchitectureClones_DrawFromTheSameStart()
    {
        var table = TorchStart<float>.Embedding(200, 100);
        var tableClone = Assert.IsType<EmbeddingLayer<float>>(table.Clone(AiDotNet.Models.CloneOptions.Architecture));
        Assert.InRange(Deviation(tableClone.GetMaterializedEmbeddingTable().ToArray()), 0.95, 1.05);

        var gru = TorchStart<float>.Recurrent(new GRULayer<float>(400));
        Assert.NotNull(Assert.IsType<GRULayer<float>>(gru.Clone(AiDotNet.Models.CloneOptions.Architecture)).CellStart);
        var attention = new MultiHeadAttentionLayer<float>(2, 8) { StartsAsFairseq = true };
        Assert.True(Assert.IsType<MultiHeadAttentionLayer<float>>(attention.Clone(AiDotNet.Models.CloneOptions.Architecture)).StartsAsFairseq);
    }

    /// <summary>NVIDIA's postnet: Xavier uniform over a kernel of 5, times tanh's gain.</summary>
    [Fact]
    public void Tacotron2Convolutions_CountTheirKernelInTheBound()
    {
        var layer = TorchStart<float>.Redraw(new Conv1DLayer<float>(inputChannels: 80, outputChannels: 512, kernelSize: 5), new AiDotNet.Initialization.XavierTorchBiasInitializationStrategy<float>(5.0 / 3.0));
        double bound = 5.0 / 3.0 * Math.Sqrt(6.0 / ((80 + 512) * 5));
        var kernel = layer.GetTrainableParameters()[0].ToArray();
        Assert.All(kernel, value => Assert.InRange(value, -bound * 1.0001, bound * 1.0001));
        Assert.InRange(Deviation(kernel) / (bound / Math.Sqrt(3)), 0.95, 1.05);
    }

    [Fact]
    public void LstmCell_StartsAsPyTorch()
    {
        var cell = TorchStart<float>.Recurrent(new LSTMCellLayer<float>(100, 400));
        cell.Forward(new Tensor<float>([1, 100]), new Tensor<float>([1, 800]));
        AssertRecurrentStart(cell.GetSubLayers().OfType<LayerBase<float>>(), 1.0 / Math.Sqrt(400));
    }

    private static void AssertRecurrentStart(IEnumerable<LayerBase<float>> layers, double bound)
    {
        foreach (var layer in layers)
        foreach (var parameter in layer.GetTrainableParameters())
        {
            // A GRU's candidate keeps one of PyTorch's biases, which lies outside the reset product; the gates keep the sum.
            bool single = layer is GRULayer<float> && ReferenceEquals(parameter, layer.GetTrainableParameters()[^1]);
            bool bias = parameter.Rank == 1 && !single;
            var values = parameter.ToArray();
            double limit = (bias ? 2 : 1) * bound * 1.0001;
            Assert.All(values, value => Assert.InRange(value, -limit, limit));
            Assert.InRange(Deviation(values) / (bound * Math.Sqrt((bias ? 2 : 1) / 3.0)), parameter.Rank == 1 ? 0.85 : 0.95, parameter.Rank == 1 ? 1.15 : 1.05);
        }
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
