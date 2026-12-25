using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.FlowDiffusion;

namespace AiDotNet.TextToSpeech.Classic;

/// <summary>
/// ProDiff's spectrogram denoiser f_θ(x_t | t, c) (Huang et al. 2022 §4.4, Fig. 1c, Table 4; reference
/// <c>usr/diff/net.py</c> DiffNet, after DiffSpeech): a 1×1 input convolution with ReLU, a sinusoidal step embedding
/// through Linear–Mish–Linear, and N residual blocks — a kernel-3 convolution of <c>x + step</c> plus a 1×1 projection of
/// the condition, the gate <c>σ(a) ⊙ tanh(b)</c>, a 1×1 output convolution split into residual (<c>(x + r)/√2</c>) and
/// skip — whose skips are summed, scaled by <c>1/√N</c>, projected with ReLU and mapped to mel bins by a zero-initialized
/// 1×1 convolution. Convolutions are Kaiming-normal initialized.
/// </summary>
internal sealed class ProDiffDenoiser<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly int _channels;
    private readonly int _melChannels;
    private readonly KaimingConv1DLayer<T> _inputProjection;
    private readonly DenseLayer<T> _stepMlp1;
    private readonly DenseLayer<T> _stepMlp2;
    private readonly List<(KaimingConv1DLayer<T> Dilated, DenseLayer<T> Step, KaimingConv1DLayer<T> Condition, KaimingConv1DLayer<T> Output)> _blocks = new();
    private readonly KaimingConv1DLayer<T> _skipProjection;
    private readonly Conv1DLayer<T> _outputProjection;

    public ProDiffDenoiser(IEngine engine, int melChannels, int conditionChannels, int channels, int layers, int dilationCycle)
    {
        _constructionEngine = engine;
        _channels = channels;
        _melChannels = melChannels;
        IActivationFunction<T> identity = new IdentityActivation<T>();
        // These projections consume the diffusion step, independently of the
        // convolution immediately before them in the flat parameter walk. Resolve
        // their widths before a fresh student imports a trained teacher's vector.
        DenseLayer<T> StepProjection(int inputs, int outputs)
        {
            var projection = Add(new DenseLayer<T>(outputs, identity));
            projection.ResolveShapesOnly(new[] { 1, inputs });
            return projection;
        }

        _inputProjection = Add(new KaimingConv1DLayer<T>(melChannels, channels, 1, 1, 0, false));
        _stepMlp1 = StepProjection(channels, 4 * channels);
        _stepMlp2 = StepProjection(4 * channels, channels);
        for (int i = 0; i < layers; i++)
        {
            int dilation = 1 << (i % Math.Max(1, dilationCycle));
            _blocks.Add((
                Add(new KaimingConv1DLayer<T>(channels, 2 * channels, 3, 1, dilation, false, dilation)),
                StepProjection(channels, channels),
                Add(new KaimingConv1DLayer<T>(conditionChannels, 2 * channels, 1, 1, 0, false)),
                Add(new KaimingConv1DLayer<T>(channels, 2 * channels, 1, 1, 0, false))));
        }
        _skipProjection = Add(new KaimingConv1DLayer<T>(channels, channels, 1, 1, 0, false));
        // nn.init.zeros_(output_projection.weight): the denoiser starts by predicting a constant.
        _outputProjection = Add(new Conv1DLayer<T>(channels, melChannels, 1, 1, 1, 0, null,
            new AiDotNet.Initialization.ZeroInitializationStrategy<T>()));
    }

    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    /// <summary>Predicts the clean spectrogram <c>[frames, mel]</c> from <paramref name="x"/> <c>[frames, mel]</c> at
    /// step <paramref name="step"/> given the condition <c>[frames, hidden]</c>.</summary>
    public Tensor<T> Predict(Tensor<T> x, int step, Tensor<T> condition)
    {
        int frames = x.Shape[0];
        var h = _engine.ReLU(_inputProjection.Forward(ChannelsFirst(x)));
        var c = ChannelsFirst(condition);
        var embedding = _stepMlp2.Forward(_engine.Mish(_stepMlp1.Forward(StepEmbedding(step))));   // [1, channels]

        Tensor<T>? skip = null;
        double residualScale = 1.0 / Math.Sqrt(2.0);
        foreach (var (dilated, stepProjection, conditionProjection, output) in _blocks)
        {
            var shift = _engine.TensorTile(_engine.Reshape(stepProjection.Forward(embedding), new[] { 1, _channels, 1 }), new[] { 1, 1, frames });
            var y = _engine.TensorAdd(dilated.Forward(_engine.TensorAdd(h, shift)), conditionProjection.Forward(c));
            var gate = _engine.TensorSlice(y, new[] { 0, 0, 0 }, new[] { 1, _channels, frames });
            var filter = _engine.TensorSlice(y, new[] { 0, _channels, 0 }, new[] { 1, _channels, frames });
            var z = output.Forward(_engine.TensorMultiply(_engine.Sigmoid(gate), _engine.Tanh(filter)));
            h = _engine.TensorMultiplyScalar(_engine.TensorAdd(h, _engine.TensorSlice(z, new[] { 0, 0, 0 }, new[] { 1, _channels, frames })),
                NumOps.FromDouble(residualScale));
            var s = _engine.TensorSlice(z, new[] { 0, _channels, 0 }, new[] { 1, _channels, frames });
            skip = skip is null ? s : _engine.TensorAdd(skip, s);
        }
        var summed = _engine.TensorMultiplyScalar(skip!, NumOps.FromDouble(1.0 / Math.Sqrt(_blocks.Count)));
        var result = _outputProjection.Forward(_engine.ReLU(_skipProjection.Forward(summed)));      // [1, mel, frames]
        return _engine.TensorTranspose(_engine.Reshape(result, new[] { result.Shape[1], frames }));
    }

    /// <summary>Loads the released denoiser's weights, named as in the reference's <c>DiffNet</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix = "")
    {
        void Convolution(KaimingConv1DLayer<T> layer, string name) => layer.LoadTorch(source, prefix + name + ".weight", prefix + name + ".bias");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, prefix + name + ".weight", prefix + name + ".bias");

        Convolution(_inputProjection, "input_projection");
        Linear(_stepMlp1, "mlp.0", _channels, 4 * _channels);
        Linear(_stepMlp2, "mlp.2", 4 * _channels, _channels);
        for (int i = 0; i < _blocks.Count; i++)
        {
            string name = $"residual_layers.{i}.";
            Convolution(_blocks[i].Dilated, name + "dilated_conv");
            Linear(_blocks[i].Step, name + "diffusion_projection", _channels, _channels);
            Convolution(_blocks[i].Condition, name + "conditioner_projection");
            Convolution(_blocks[i].Output, name + "output_projection");
        }
        Convolution(_skipProjection, "skip_projection");
        _outputProjection.LoadTorchWeights(source, prefix + "output_projection.weight", new[] { _melChannels, _channels, 1 },
            prefix + "output_projection.bias");
    }

    private Tensor<T> ChannelsFirst(Tensor<T> rows)
        => _engine.Reshape(_engine.TensorTranspose(rows), new[] { 1, rows.Shape[1], rows.Shape[0] });

    // SinusoidalPosEmb(channels) of the integer step: [sin, cos] over channels / 2 log-spaced frequencies.
    private Tensor<T> StepEmbedding(int step)
    {
        int half = _channels / 2;
        double scale = Math.Log(10000) / (half - 1);
        var embedding = new double[_channels];
        for (int i = 0; i < half; i++)
        {
            double angle = step * Math.Exp(-scale * i);
            embedding[i] = Math.Sin(angle);
            embedding[half + i] = Math.Cos(angle);
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(embedding), new[] { 1, _channels });
    }
}
