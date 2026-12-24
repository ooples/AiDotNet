using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>A 3x3 convolution with a bias and padding 1, whose weights exist at once.</summary>
internal sealed class AbcConvolution<T> : CvParameterModule<T>
{
    private readonly int[] _stride;
    private readonly Tensor<T> _weight;
    private readonly Tensor<T> _bias;

    public AbcConvolution(int inputs, int outputs, int strideHeight = 1, int strideWidth = 1)
    {
        _stride = new[] { strideHeight, strideWidth };
        _weight = new Tensor<T>(new[] { outputs, inputs, 3, 3 });
        _bias = new Tensor<T>(new[] { outputs });
    }

    /// <summary>Draws the weights from N(0, deviation^2) and sets every bias to one value.</summary>
    public AbcConvolution<T> Normal(Random random, double deviation, double bias = 0.0)
    {
        CvTensorOps<T>.FillNormal(_weight, random, deviation);
        _bias.Fill(MathHelper.GetNumericOperations<T>().FromDouble(bias));
        return this;
    }

    /// <summary>Draws the weights uniformly within sqrt(gain / fan-in), with zero biases.</summary>
    public AbcConvolution<T> Uniform(Random random, double gain)
    {
        CvTensorOps<T>.FillUniform(_weight, random, Math.Sqrt(gain / (_weight.Shape[1] * 9.0)));
        return this;
    }

    public Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorChannelBiasAdd(engine.Conv2D(x, _weight, _stride, new[] { 1, 1 }, new[] { 1, 1 }), _bias);
    }

    public void LoadTorchWeights(TorchTensorSource source, string name)
    {
        source.CopyTo(name + ".weight", _weight.Shape.ToArray(), _weight);
        source.CopyTo(name + ".bias", _bias.Shape.ToArray(), _bias);
        AiDotNetEngine.Current.InvalidatePersistentTensor(_weight);
        AiDotNetEngine.Current.InvalidatePersistentTensor(_bias);
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => Array.Empty<IParameterSource<T>?>();

    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        yield return _weight;
        yield return _bias;
    }
}

/// <summary>What the detection heads give, over the locations of every level, the finest level first and each row by row.</summary>
/// <param name="Scores">Text scores before the sigmoid, <c>[batch, locations, 1]</c>.</param>
/// <param name="Boxes">Distances to the box's left, top, right and bottom side in strides, <c>[batch, locations, 4]</c>.</param>
/// <param name="Centerness">Centre-ness before the sigmoid, <c>[batch, locations, 1]</c>.</param>
/// <param name="Curves">
/// The control points of the upper and the lower curve, both from left to right, as x and y from the box's upper left corner in
/// strides, <c>[batch, locations, 16]</c>.
/// </param>
internal readonly record struct AbcDetections<T>(Tensor<T> Scores, Tensor<T> Boxes, Tensor<T> Centerness, Tensor<T> Curves);

/// <summary>
/// ABCNet's detector on top of the feature pyramid: two coarser levels, and FCOS's two towers of four convolutions, whose second one
/// has one convolution more for the 16 coordinates of the curves (Sec. 2.1 of the paper).
/// </summary>
internal sealed class AbcDetector<T> : CvParameterModule<T>
{
    private const int TowerDepth = 4;
    private const int Groups = 32;

    private readonly AbcConvolution<T> _level6;
    private readonly AbcConvolution<T> _level7;
    private readonly AbcConvolution<T>[][] _towers;
    private readonly DinoGroupNorm<T>[][] _norms;
    private readonly AbcConvolution<T> _score;
    private readonly AbcConvolution<T> _box;
    private readonly AbcConvolution<T> _center;
    private readonly AbcConvolution<T> _curve;

    public AbcDetector(int channels, Random random)
    {
        // torchvision's starting values: kaiming_uniform_(a=1) for the two levels, N(0, 0.01) for the heads, and a score of 0.01.
        _level6 = new AbcConvolution<T>(channels, channels, 2, 2).Uniform(random, 3.0);
        _level7 = new AbcConvolution<T>(channels, channels, 2, 2).Uniform(random, 3.0);
        AbcConvolution<T> Head(int outputs, double bias = 0.0) => new AbcConvolution<T>(channels, outputs).Normal(random, 0.01, bias);
        _towers = Enumerable.Range(0, 2).Select(_ => Enumerable.Range(0, TowerDepth).Select(_ => Head(channels)).ToArray()).ToArray();
        _norms = Enumerable.Range(0, 2).Select(_ => Enumerable.Range(0, TowerDepth).Select(_ => new DinoGroupNorm<T>(Groups, channels)).ToArray()).ToArray();
        _score = Head(1, -Math.Log(99.0));
        _box = Head(4);
        _center = Head(1);
        _curve = Head(2 * BezierAlign.ControlPointCount);
    }

    /// <param name="pyramid">The feature maps at an eighth, a sixteenth and a thirty-second of the image's size.</param>
    public AbcDetections<T> Forward(IReadOnlyList<Tensor<T>> pyramid)
    {
        var engine = AiDotNetEngine.Current;
        var sixth = _level6.Forward(pyramid[pyramid.Count - 1]);
        var levels = pyramid.Concat(new[] { sixth, _level7.Forward(engine.ReLU(sixth)) });
        var rows = Enumerable.Range(0, 4).Select(_ => new List<Tensor<T>>()).ToArray();
        foreach (var level in levels)
        {
            rows[0].Add(CvTensorOps<T>.FlattenSpatial(_score.Forward(Tower(0, level))));
            var features = Tower(1, level);
            rows[1].Add(CvTensorOps<T>.FlattenSpatial(engine.ReLU(_box.Forward(features))));
            rows[2].Add(CvTensorOps<T>.FlattenSpatial(_center.Forward(features)));
            rows[3].Add(CvTensorOps<T>.FlattenSpatial(_curve.Forward(features)));
        }
        var all = rows.Select(parts => engine.TensorConcatenate(parts.ToArray(), 1)).ToArray();
        return new AbcDetections<T>(all[0], all[1], all[2], all[3]);
    }

    private Tensor<T> Tower(int tower, Tensor<T> x)
    {
        for (int i = 0; i < TowerDepth; i++)
            x = AiDotNetEngine.Current.ReLU(_norms[tower][i].Forward(_towers[tower][i].Forward(x)));
        return x;
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        yield return _level6;
        yield return _level7;
        for (int tower = 0; tower < 2; tower++)
            for (int i = 0; i < TowerDepth; i++)
            {
                yield return _towers[tower][i];
                yield return _norms[tower][i];
            }
        yield return _score;
        yield return _box;
        yield return _center;
        yield return _curve;
    }

    /// <summary>Loads a state dict with the names of torchvision's FCOS; the curves' convolution is <c>head.regression_head.bezier</c>.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        _level6.LoadTorchWeights(source, "backbone.fpn.extra_blocks.p6");
        _level7.LoadTorchWeights(source, "backbone.fpn.extra_blocks.p7");
        foreach (var (tower, name) in new[] { (0, "head.classification_head."), (1, "head.regression_head.") })
            for (int i = 0; i < TowerDepth; i++)
            {
                _towers[tower][i].LoadTorchWeights(source, $"{name}conv.{3 * i}");
                _norms[tower][i].LoadTorchWeights(source, $"{name}conv.{(3 * i) + 1}");
            }
        _score.LoadTorchWeights(source, "head.classification_head.cls_logits");
        _box.LoadTorchWeights(source, "head.regression_head.bbox_reg");
        _center.LoadTorchWeights(source, "head.regression_head.bbox_ctrness");
        _curve.LoadTorchWeights(source, "head.regression_head.bezier");
    }
}

/// <summary>
/// ABCNet's recognizer (Table 1 of the paper): six convolutions with ReLU, of which the last two halve the height, the mean over the
/// height, one LSTM in each direction and a linear layer per column.
/// </summary>
internal sealed class AbcRecognizer<T> : CvParameterModule<T>
{
    private const int Convolutions = 6;

    private readonly AbcConvolution<T>[] _convolutions;
    private readonly LSTMLayer<T> _forward;
    private readonly LSTMLayer<T> _backward;
    private readonly Tensor<T> _weight;
    private readonly Tensor<T> _bias;

    public AbcRecognizer(int channels, int hidden, int classes, Random random)
    {
        _convolutions = Enumerable.Range(0, Convolutions)
            .Select(i => new AbcConvolution<T>(channels, channels, i < Convolutions - 2 ? 1 : 2, 1).Uniform(random, 6.0)).ToArray();
        LSTMLayer<T> Direction()
        {
            var lstm = new LSTMLayer<T>(hidden, new TanhActivation<T>() as IActivationFunction<T>);
            lstm.ResolveFromShape(new[] { 1, channels });
            lstm.MaterializeParameters();
            foreach (var tensor in Gates(lstm).SelectMany(gate => new[] { gate.Input, gate.Recurrent, gate.Bias }))
                CvTensorOps<T>.FillUniform(tensor, random, 1.0 / Math.Sqrt(hidden));
            return lstm;
        }
        _forward = Direction();
        _backward = Direction();
        _weight = new Tensor<T>(new[] { 2 * hidden, classes });
        _bias = new Tensor<T>(new[] { classes });
        CvTensorOps<T>.FillUniform(_weight, random, 1.0 / Math.Sqrt(2.0 * hidden));
    }

    /// <summary>The class scores of each column before the softmax, <c>[texts, columns, classes]</c>.</summary>
    /// <param name="x">The features sampled along the texts, <c>[texts, channels, height, columns]</c>.</param>
    public Tensor<T> Forward(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        foreach (var convolution in _convolutions) x = engine.ReLU(convolution.Forward(x));
        int texts = x.Shape[0], columns = x.Shape[3];
        var sequence = engine.TensorPermute(engine.ReduceMean(x, new[] { 2 }, keepDims: false), new[] { 0, 2, 1 });
        int[] reversed = Enumerable.Range(0, columns).Reverse().ToArray();
        _forward.ResetState();
        _backward.ResetState();
        var states = engine.TensorConcatenate(new[]
        {
            _forward.Forward(sequence),
            CvTensorOps<T>.Select(_backward.Forward(CvTensorOps<T>.Select(sequence, reversed, 1)), reversed, 1),
        }, 2);
        int width = states.Shape[2], classes = _bias.Length;
        var scores = engine.TensorAdd(engine.TensorMatMul(engine.Reshape(states, new[] { texts * columns, width }), _weight),
            engine.TensorBroadcastTo(engine.Reshape(_bias, new[] { 1, classes }), new[] { texts * columns, classes }));
        return engine.Reshape(scores, new[] { texts, columns, classes });
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => _convolutions.Cast<IParameterSource<T>?>().Concat(new IParameterSource<T>?[] { _forward, _backward });

    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        yield return _weight;
        yield return _bias;
    }

    /// <summary>Loads a state dict of <c>conv.0</c> to <c>conv.5</c>, a bidirectional <c>nn.LSTM</c> <c>lstm</c> and an <c>nn.Linear</c> <c>fc</c>.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        for (int i = 0; i < Convolutions; i++) _convolutions[i].LoadTorchWeights(source, $"conv.{i}");
        LoadDirection(source, _forward, "_l0");
        LoadDirection(source, _backward, "_l0_reverse");
        source.CopyTransposedTo("fc.weight", _bias.Length, _weight.Shape[0], _weight);
        source.CopyTo("fc.bias", new[] { _bias.Length }, _bias);
        AiDotNetEngine.Current.InvalidatePersistentTensor(_weight);
        AiDotNetEngine.Current.InvalidatePersistentTensor(_bias);
    }

    // PyTorch stacks the gates in this order: input, forget, cell, output.
    private static (Tensor<T> Input, Tensor<T> Recurrent, Tensor<T> Bias)[] Gates(LSTMLayer<T> lstm) => new[]
    {
        (lstm.WeightsIi, lstm.WeightsIh, lstm.BiasI), (lstm.WeightsFi, lstm.WeightsFh, lstm.BiasF),
        (lstm.WeightsCi, lstm.WeightsCh, lstm.BiasC), (lstm.WeightsOi, lstm.WeightsOh, lstm.BiasO),
    };

    private static void LoadDirection(TorchTensorSource source, LSTMLayer<T> lstm, string suffix)
    {
        var gates = Gates(lstm);
        int hidden = gates[0].Input.Shape[0], inputs = gates[0].Input.Shape[1];
        var input = new Tensor<double>(new[] { 4 * hidden, inputs });
        var recurrent = new Tensor<double>(new[] { 4 * hidden, hidden });
        var bias = new Tensor<double>(new[] { 4 * hidden });
        var second = new Tensor<double>(new[] { 4 * hidden });
        source.CopyTo("lstm.weight_ih" + suffix, input.Shape.ToArray(), input);
        source.CopyTo("lstm.weight_hh" + suffix, recurrent.Shape.ToArray(), recurrent);
        source.CopyTo("lstm.bias_ih" + suffix, bias.Shape.ToArray(), bias);
        source.CopyTo("lstm.bias_hh" + suffix, second.Shape.ToArray(), second);
        double[] biases = bias.ToArray().Zip(second.ToArray(), (a, b) => a + b).ToArray(); // PyTorch adds two, this layer has one
        void Copy(double[] values, int gate, Tensor<T> target)
        {
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(values.AsSpan(gate * target.Length, target.Length), target.AsWritableSpan());
            AiDotNetEngine.Current.InvalidatePersistentTensor(target);
        }
        for (int gate = 0; gate < gates.Length; gate++)
        {
            Copy(input.ToArray(), gate, gates[gate].Input);
            Copy(recurrent.ToArray(), gate, gates[gate].Recurrent);
            Copy(biases, gate, gates[gate].Bias);
        }
    }
}
