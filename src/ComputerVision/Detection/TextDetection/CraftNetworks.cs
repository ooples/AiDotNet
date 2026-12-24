using System.IO;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>
/// CRAFT's decoder: four stages of a 1x1 and a 3x3 convolution, each with batch normalization and ReLU, that take in one finer
/// feature map of the backbone after the other, and five convolutions that give the character and the link scores.
/// </summary>
internal sealed class CraftDecoderNetwork<T> : CvParameterModule<T>
{
    /// <summary>A weight every checkpoint has, whose first dimension is the decoder's width.</summary>
    internal const string FirstWeight = "upconv1.conv.0.weight";

    private const int Stages = 4;

    private readonly Conv2D<T>[] _reduce = new Conv2D<T>[Stages];
    private readonly BatchNorm2D<T>[] _reduceNorm = new BatchNorm2D<T>[Stages];
    private readonly Conv2D<T>[] _fuse = new Conv2D<T>[Stages];
    private readonly BatchNorm2D<T>[] _fuseNorm = new BatchNorm2D<T>[Stages];
    private readonly Conv2D<T>[] _score;

    /// <summary>Creates the decoder.</summary>
    /// <param name="channels">The channels of the backbone's five feature maps, the finest first.</param>
    /// <param name="width">The channels of the first stage.</param>
    /// <param name="random">Where to draw the weights from, by Xavier's uniform rule.</param>
    public CraftDecoderNetwork(IReadOnlyList<int> channels, int width, Random random)
    {
        int inputs = channels[4];
        for (int i = 0; i < Stages; i++)
        {
            int middle = width >> i, outputs = middle / 2;
            _reduce[i] = new Conv2D<T>(inputs + channels[3 - i], middle, 1, xavier: random);
            _reduceNorm[i] = new BatchNorm2D<T>(middle);
            _fuse[i] = new Conv2D<T>(middle, outputs, 3, padding: 1, xavier: random);
            _fuseNorm[i] = new BatchNorm2D<T>(outputs);
            inputs = outputs;
        }
        FeatureChannels = inputs;
        int half = inputs / 2;
        _score = new[]
        {
            new Conv2D<T>(inputs, inputs, 3, padding: 1, xavier: random), new Conv2D<T>(inputs, inputs, 3, padding: 1, xavier: random),
            new Conv2D<T>(inputs, half, 3, padding: 1, xavier: random), new Conv2D<T>(half, half, 1, xavier: random),
            new Conv2D<T>(half, 2, 1, xavier: random),
        };
    }

    /// <summary>The channels of the features next to the scores.</summary>
    public int FeatureChannels { get; }

    /// <summary>The two score maps, and the last stage's features, which the link refiner reads.</summary>
    /// <param name="features">The backbone's five feature maps, the finest first.</param>
    public (Tensor<T> Scores, Tensor<T> Features) Forward(List<Tensor<T>> features)
    {
        var engine = AiDotNetEngine.Current;
        var x = features[4];
        for (int i = 0; i < Stages; i++)
        {
            var finer = features[3 - i];
            if (i > 0) x = engine.Interpolate(x, new[] { finer.Shape[2], finer.Shape[3] }, InterpolateMode.Bilinear, alignCorners: false);
            x = engine.ReLU(_reduceNorm[i].Forward(_reduce[i].Forward(CvTensorOps<T>.ConcatChannels(x, finer))));
            x = engine.ReLU(_fuseNorm[i].Forward(_fuse[i].Forward(x)));
        }
        var scores = x;
        for (int i = 0; i < _score.Length; i++)
        {
            scores = _score[i].Forward(scores);
            if (i < _score.Length - 1) scores = engine.ReLU(scores);
        }
        return (scores, x);
    }

    public void SetTrainingMode(bool training)
    {
        foreach (var norm in _reduceNorm.Concat(_fuseNorm)) norm.SetTrainingMode(training);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => Enumerable.Range(0, Stages).SelectMany(i => new IParameterSource<T>?[] { _reduce[i], _reduceNorm[i], _fuse[i], _fuseNorm[i] }).Concat(_score);

    public void WriteParameters(BinaryWriter writer)
    {
        for (int i = 0; i < Stages; i++)
        {
            _reduce[i].WriteParameters(writer);
            _reduceNorm[i].WriteParameters(writer);
            _fuse[i].WriteParameters(writer);
            _fuseNorm[i].WriteParameters(writer);
        }
        foreach (var conv in _score) conv.WriteParameters(writer);
    }

    public void ReadParameters(BinaryReader reader)
    {
        for (int i = 0; i < Stages; i++)
        {
            _reduce[i].ReadParameters(reader);
            _reduceNorm[i].ReadParameters(reader);
            _fuse[i].ReadParameters(reader);
            _fuseNorm[i].ReadParameters(reader);
        }
        foreach (var conv in _score) conv.ReadParameters(reader);
    }

    /// <summary>Loads the authors' names: <c>upconv1.conv.0</c> ... <c>upconv4.conv.4</c> and <c>conv_cls.0</c> ... <c>conv_cls.8</c>.</summary>
    public void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        for (int i = 0; i < Stages; i++)
        {
            string prefix = $"upconv{i + 1}.conv.";
            CraftWeights.Conv(source, _reduce[i], prefix + "0");
            TorchParameters.BatchNorm(_reduceNorm[i].Layer, source, prefix + "1.", _reduce[i].Layer.GetFilters().Shape[0]);
            CraftWeights.Conv(source, _fuse[i], prefix + "3");
            TorchParameters.BatchNorm(_fuseNorm[i].Layer, source, prefix + "4.", _fuse[i].Layer.GetFilters().Shape[0]);
        }
        for (int i = 0; i < _score.Length; i++) CraftWeights.Conv(source, _score[i], $"conv_cls.{2 * i}");
    }
}

/// <summary>
/// The authors' link refiner (<c>refinenet.py</c>): three convolutions over the scores and the decoder's features, and the sum of four
/// branches that look at them with growing dilation. It gives new link scores that join the words of a line.
/// </summary>
internal sealed class CraftLinkRefiner<T> : CvParameterModule<T>
{
    /// <summary>A weight every checkpoint has.</summary>
    internal const string FirstWeight = "last_conv.0.weight";

    private const int Width = 64, BranchWidth = 128;

    private readonly Conv2D<T>[] _convs;
    private readonly BatchNorm2D<T>[] _norms;
    private readonly DilatedConvolutionalLayer<T>[] _dilated;
    private readonly BatchNorm2D<T>[] _dilatedNorms;
    private readonly Conv2D<T>[] _mix;
    private readonly BatchNorm2D<T>[] _mixNorms;
    private readonly Conv2D<T>[] _heads;

    /// <summary>Creates the refiner.</summary>
    /// <param name="inputs">The channels of the scores and the features together.</param>
    /// <param name="random">Where to draw the weights from, by Xavier's uniform rule.</param>
    public CraftLinkRefiner(int inputs, Random random)
    {
        _convs = Enumerable.Range(0, 3).Select(i => new Conv2D<T>(i == 0 ? inputs : Width, Width, 3, padding: 1, xavier: random)).ToArray();
        _norms = _convs.Select(_ => new BatchNorm2D<T>(Width)).ToArray();
        _dilated = new[] { 6, 12, 18, 24 }.Select(dilation => new DilatedConvolutionalLayer<T>(BranchWidth, 3, dilation, 1, dilation,
            activation: new ActivationFunctions.IdentityActivation<T>(),
            initializationStrategy: new Initialization.XavierUniformConvolutionStrategy<T>(random))).ToArray();
        _dilatedNorms = _dilated.Select(_ => new BatchNorm2D<T>(BranchWidth)).ToArray();
        _mix = _dilated.Select(_ => new Conv2D<T>(BranchWidth, BranchWidth, 1, xavier: random)).ToArray();
        _mixNorms = _dilated.Select(_ => new BatchNorm2D<T>(BranchWidth)).ToArray();
        _heads = _dilated.Select(_ => new Conv2D<T>(BranchWidth, 1, 1, xavier: random)).ToArray();
    }

    /// <summary>The new link scores <c>[batch, 1, height, width]</c>.</summary>
    /// <param name="scores">The decoder's two score maps.</param>
    /// <param name="features">Its last features.</param>
    public Tensor<T> Forward(Tensor<T> scores, Tensor<T> features)
    {
        var engine = AiDotNetEngine.Current;
        var x = CvTensorOps<T>.ConcatChannels(scores, features);
        for (int i = 0; i < _convs.Length; i++) x = engine.ReLU(_norms[i].Forward(_convs[i].Forward(x)));
        Tensor<T>? sum = null;
        for (int i = 0; i < _dilated.Length; i++)
        {
            var branch = engine.ReLU(_dilatedNorms[i].Forward(_dilated[i].Forward(x)));
            branch = _heads[i].Forward(engine.ReLU(_mixNorms[i].Forward(_mix[i].Forward(branch))));
            sum = sum is null ? branch : engine.TensorAdd(sum, branch);
        }
        return sum ?? throw new InvalidOperationException("The link refiner has no branch.");
    }

    public void SetTrainingMode(bool training)
    {
        foreach (var norm in _norms.Concat(_dilatedNorms).Concat(_mixNorms)) norm.SetTrainingMode(training);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => Enumerable.Range(0, _convs.Length).SelectMany(i => new IParameterSource<T>?[] { _convs[i], _norms[i] })
            .Concat(Enumerable.Range(0, _dilated.Length).SelectMany(i => new IParameterSource<T>?[]
                { _dilated[i], _dilatedNorms[i], _mix[i], _mixNorms[i], _heads[i] }));

    public void WriteParameters(BinaryWriter writer)
    {
        for (int i = 0; i < _convs.Length; i++)
        {
            _convs[i].WriteParameters(writer);
            _norms[i].WriteParameters(writer);
        }
        for (int i = 0; i < _dilated.Length; i++)
        {
            BackboneSerialization.WriteLayerParameters(writer, _dilated[i]);
            _dilatedNorms[i].WriteParameters(writer);
            _mix[i].WriteParameters(writer);
            _mixNorms[i].WriteParameters(writer);
            _heads[i].WriteParameters(writer);
        }
    }

    public void ReadParameters(BinaryReader reader)
    {
        for (int i = 0; i < _convs.Length; i++)
        {
            _convs[i].ReadParameters(reader);
            _norms[i].ReadParameters(reader);
        }
        for (int i = 0; i < _dilated.Length; i++)
        {
            BackboneSerialization.ReadLayerParameters(reader, _dilated[i]);
            _dilatedNorms[i].ReadParameters(reader);
            _mix[i].ReadParameters(reader);
            _mixNorms[i].ReadParameters(reader);
            _heads[i].ReadParameters(reader);
        }
    }

    /// <summary>Loads the authors' names: <c>last_conv.0</c> ... <c>last_conv.7</c> and <c>aspp1.0</c> ... <c>aspp4.6</c>.</summary>
    public void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        for (int i = 0; i < _convs.Length; i++)
        {
            CraftWeights.Conv(source, _convs[i], $"last_conv.{3 * i}");
            TorchParameters.BatchNorm(_norms[i].Layer, source, $"last_conv.{(3 * i) + 1}.", Width);
        }
        for (int i = 0; i < _dilated.Length; i++)
        {
            string prefix = $"aspp{i + 1}.";
            CraftWeights.Conv(source, _dilated[i], prefix + "0");
            TorchParameters.BatchNorm(_dilatedNorms[i].Layer, source, prefix + "1.", BranchWidth);
            CraftWeights.Conv(source, _mix[i], prefix + "3");
            TorchParameters.BatchNorm(_mixNorms[i].Layer, source, prefix + "4.", BranchWidth);
            CraftWeights.Conv(source, _heads[i], prefix + "6");
        }
    }
}

/// <summary>Copies PyTorch convolutions with a bias into this library's.</summary>
internal static class CraftWeights
{
    internal static void Conv<T>(ModelLoading.TorchTensorSource source, Conv2D<T> conv, string name)
        => TorchParameters.Conv2d(conv.Layer, source, name + ".weight", conv.Layer.GetFilters().Shape.ToArray(), name + ".bias");

    /// <summary>Copies a dilated convolution, whose shape a forward pass must have settled.</summary>
    internal static void Conv<T>(ModelLoading.TorchTensorSource source, DilatedConvolutionalLayer<T> conv, string name)
    {
        conv.MaterializeParameters();
        var parameters = conv.GetTrainableParameters();
        source.CopyTo(name + ".weight", parameters[0].Shape.ToArray(), parameters[0]);
        source.CopyTo(name + ".bias", new[] { parameters[1].Length }, parameters[1]);
        AiDotNetEngine.Current.InvalidatePersistentTensor(parameters[0]);
        AiDotNetEngine.Current.InvalidatePersistentTensor(parameters[1]);
    }
}
