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

    [Theory]
    [InlineData(RecurrentCellType.Lstm, true)]
    [InlineData(RecurrentCellType.Lstm, false)]
    [InlineData(RecurrentCellType.Gru, true)]
    [InlineData(RecurrentCellType.Gru, false)]
    public void BidirectionalClones_KeepBothCellStartsBeforeTheFirstDraw(RecurrentCellType cell, bool architectureOnly)
    {
        var source = TorchStart<float>.Recurrent(new BidirectionalRecurrentLayer<float>(5, 8, cell));
        var options = architectureOnly ? AiDotNet.Models.CloneOptions.Architecture : AiDotNet.Models.CloneOptions.Full;
        var clone = Assert.IsType<BidirectionalRecurrentLayer<float>>(source.Clone(options));
        var original = source.GetSubLayers();
        var copied = clone.GetSubLayers();
        Assert.Equal(2, original.Count);
        Assert.Equal(2, copied.Count);
        for (int i = 0; i < original.Count; i++)
        {
            Assert.NotSame(original[i], copied[i]);
            Assert.NotNull(Start(original[i]));
            Assert.Same(Start(original[i]), Start(copied[i]));
        }

        static object? Start(AiDotNet.Interfaces.ILayer<float> direction) => direction switch
        {
            GRULayer<float> gru => gru.CellStart,
            LSTMLayer<float> lstm => lstm.CellStart,
            _ => null,
        };
    }

    [Fact]
    public void ArchitectureClones_KeepInitializationSettingsBeforeTheFirstDraw()
    {
        var options = AiDotNet.Models.CloneOptions.Architecture;
        var table = TorchStart<float>.Embedding(32, 8, 0.01);
        Assert.Same(table.TableStart, Assert.IsType<EmbeddingLayer<float>>(table.Clone(options)).TableStart);
        var positions = TorchStart<float>.Table(new LearnedPositionalEmbeddingLayer<float>(512, 16), 0.01);
        var cloned = Assert.IsType<LearnedPositionalEmbeddingLayer<float>>(positions.Clone(options));
        Assert.InRange(Deviation(cloned.PositionTable.GetMaterializedEmbeddingTable().ToArray()), 0.009, 0.011);
        var gru = TorchStart<float>.Recurrent(new GRULayer<float>(8));
        var lstm = TorchStart<float>.Recurrent(new LSTMLayer<float>(8));
        Assert.Same(gru.CellStart, Assert.IsType<GRULayer<float>>(gru.Clone(options)).CellStart);
        Assert.Same(lstm.CellStart, Assert.IsType<LSTMLayer<float>>(lstm.Clone(options)).CellStart);
        var attention = new MultiHeadAttentionLayer<float>(2, 8) { StartsAsFairseq = true };
        Assert.True(Assert.IsType<MultiHeadAttentionLayer<float>>(attention.Clone(options)).StartsAsFairseq);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ResetAfterGru_AppliesOnlyTheRecurrentBiasInsideTheResetGate(bool perStep)
    {
        var gru = TorchStart<double>.Recurrent(new GRULayer<double>(1,
            activation: perStep ? new AiDotNet.ActivationFunctions.IdentityActivation<double>() : null, resetAfter: true));
        var input = new Tensor<double>([1, 1, 1]);
        gru.Forward(input);
        var parameters = new Vector<double>(10);
        parameters[8] = 0.25;
        parameters[9] = 0.5;
        gru.UpdateParameters(parameters);
        // The zero gate logits give r = z = 0.5. The candidate sees 0.25 + 0.5 * 0.5.
        double expected = 0.5 * (perStep ? 0.5 : Math.Tanh(0.5));
        Assert.Equal(expected, gru.Forward(input)[0], 10);
        Assert.Equal(parameters.ToArray(), gru.GetParameters().ToArray());
        var copy = Assert.IsType<GRULayer<double>>(gru.Clone());
        Assert.Equal(expected, copy.Forward(input)[0], 10);
    }

    [Fact]
    public void TorchStarts_UseTheActualConvolutionKernelAndExcitationFanIn()
    {
        var conv = new Conv1DLayer<float>(inputChannels: 16, outputChannels: 128, kernelSize: 5) { RandomSeed = 3 };
        TorchStart<float>.Redraw(conv, new AiDotNet.Initialization.TorchDefaultInitializationStrategy<float>());
        var kernel = conv.GetTrainableParameters().Single(x => x.Rank == 4);
        Assert.InRange(Deviation(kernel.ToArray()) * Math.Sqrt(3 * 16 * 5), 0.95, 1.05);
        var se = new SqueezeAndExcitationLayer<float>(1024, 16, firstActivation: null,
            initializationStrategy: new AiDotNet.Initialization.TorchDefaultInitializationStrategy<float>()) { RandomSeed = 7 };
        var first = se.GetTrainableParameters().Single(x => x.Rank == 1 && x.Length == 64).ToArray();
        Assert.All(first, v => Assert.InRange(v, -1f / 32, 1f / 32));
        Assert.Contains(first, v => v != 0);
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

    /// <summary>NATSpeech redraws the weights of its convolution blocks Xavier uniform and keeps PyTorch's biases.</summary>
    [Fact]
    public void MegaTtsConvolutionBlocks_StartAsNatSpeech()
    {
        var blocks = new MegaTtsConvBlocks<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), 64, 80, 5, 1);
        var weight = blocks.Blocks[0][0].Conv.Kernel().ToArray();
        double bound = Math.Sqrt(6.0 / ((64 + 128) * 5));
        Assert.All(weight, value => Assert.InRange(value, -bound, bound));
        Assert.InRange(Math.Sqrt(weight.Average(value => value * value)) / (bound / Math.Sqrt(3)), 0.97, 1.03);
    }
}
