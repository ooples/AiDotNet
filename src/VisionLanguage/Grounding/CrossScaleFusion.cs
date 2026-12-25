using AiDotNet.ComputerVision;
using AiDotNet.Helpers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// The cross-scale feature fusion of RT-DETR (Zhao et al. 2024), which Grounding DINO 1.5 Edge uses to bring the low-level
/// maps back in: a top-down path (1x1 convolution, 2x nearest upsampling, concatenation, CSP block of RepVGG blocks), then
/// a bottom-up one (stride-2 convolution, concatenation, CSP block). Every convolution is followed by batch norm; the
/// activation is SiLU. As Hugging Face's <c>RTDetrHybridEncoder</c> computes it without its attention layer.
/// </summary>
internal sealed class CrossScaleFusion<T>
{
    private const int BlocksPerStage = 3;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers;
    private readonly int _dim;
    private readonly List<ConvNorm> _lateral = new(), _downsample = new();
    private readonly List<Csp> _topDown = new(), _bottomUp = new();
    private readonly List<BatchNormalizationLayer<T>> _norms = new();

    private sealed record ConvNorm(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm, bool Activate);

    private sealed record Csp(ConvNorm Main, ConvNorm Skip, (ConvNorm Three, ConvNorm One)[] Blocks);

    public CrossScaleFusion(IEngine engine, List<LayerBase<T>> layers, int dim, int levels)
    {
        if (levels < 2) throw new ArgumentOutOfRangeException(nameof(levels), "Cross-scale fusion needs at least two feature levels.");
        _constructionEngine = engine;
        _layers = layers;
        _dim = dim;
        for (int i = 0; i < levels - 1; i++)
        {
            _lateral.Add(Convolve(dim, 1, 1, true));
            _topDown.Add(Block());
        }
        for (int i = 0; i < levels - 1; i++)
        {
            _downsample.Add(Convolve(dim, 3, 2, true));
            _bottomUp.Add(Block());
        }
    }

    public bool Training
    {
        set
        {
            foreach (var norm in _norms) norm.SetTrainingMode(value);
        }
    }

    private ConvNorm Convolve(int inputs, int kernel, int stride, bool activate)
    {
        var conv = ConvolutionalLayer<T>.WithInputDepth(inputs, _dim, kernel, stride, padding: kernel / 2, biasMode: BiasMode.Never);
        var norm = new BatchNormalizationLayer<T>(_dim, 1e-5, 0.9);
        _layers.Add(conv);
        _layers.Add(norm);
        _norms.Add(norm);
        return new ConvNorm(conv, norm, activate);
    }

    private Csp Block() => new(Convolve(2 * _dim, 1, 1, true), Convolve(2 * _dim, 1, 1, true),
        Enumerable.Range(0, BlocksPerStage).Select(_ => (Convolve(_dim, 3, 1, false), Convolve(_dim, 1, 1, false))).ToArray());

    private Tensor<T> Run(ConvNorm c, Tensor<T> x)
    {
        x = c.Norm.Forward(c.Conv.Forward(x));
        return c.Activate ? _engine.Swish(x) : x;
    }

    private Tensor<T> Run(Csp c, Tensor<T> x)
    {
        var main = Run(c.Main, x);
        foreach (var (three, one) in c.Blocks) main = _engine.Swish(_engine.TensorAdd(Run(three, main), Run(one, main)));
        return _engine.TensorAdd(main, Run(c.Skip, x));
    }

    /// <summary>Fuses maps <c>[B, Dim, H, W]</c>, finest first; each keeps its size.</summary>
    public List<Tensor<T>> Forward(IReadOnlyList<Tensor<T>> maps)
    {
        int last = maps.Count - 1;
        var laterals = new Tensor<T>[maps.Count];
        var top = maps[last];
        for (int i = 0; i < last; i++)
        {
            var low = maps[last - 1 - i];
            laterals[last - i] = top = Run(_lateral[i], top);
            var up = CvTensorOps<T>.ResizeNearest(top, low.Shape[2], low.Shape[3]);
            top = Run(_topDown[i], _engine.TensorConcatenate(new[] { up, low }, 1));
        }
        laterals[0] = top;
        var outputs = new List<Tensor<T>> { top };
        for (int i = 0; i < last; i++)
            outputs.Add(Run(_bottomUp[i], _engine.TensorConcatenate(new[] { Run(_downsample[i], outputs[i]), laterals[i + 1] }, 1)));
        return outputs;
    }

    /// <summary>Loads Hugging Face's names under <paramref name="prefix"/> (<c>lateral_convs</c>, <c>fpn_blocks</c>,
    /// <c>downsample_convs</c>, <c>pan_blocks</c>).</summary>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        void Load(ConvNorm c, string name)
        {
            TorchParameters.Conv2d(c.Conv, source, $"{prefix}{name}.conv.weight",
                new[] { _dim, c.Conv.InputDepth, c.Conv.KernelSize, c.Conv.KernelSize }, null);
            TorchParameters.BatchNorm(c.Norm, source, $"{prefix}{name}.norm.", _dim);
        }
        void LoadBlock(Csp c, string name)
        {
            Load(c.Main, $"{name}.conv1");
            Load(c.Skip, $"{name}.conv2");
            for (int i = 0; i < c.Blocks.Length; i++)
            {
                Load(c.Blocks[i].Three, $"{name}.bottlenecks.{i}.conv1");
                Load(c.Blocks[i].One, $"{name}.bottlenecks.{i}.conv2");
            }
        }
        for (int i = 0; i < _lateral.Count; i++)
        {
            Load(_lateral[i], $"lateral_convs.{i}");
            LoadBlock(_topDown[i], $"fpn_blocks.{i}");
            Load(_downsample[i], $"downsample_convs.{i}");
            LoadBlock(_bottomUp[i], $"pan_blocks.{i}");
        }
    }
}
