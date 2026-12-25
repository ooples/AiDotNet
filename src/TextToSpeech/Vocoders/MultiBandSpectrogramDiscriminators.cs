using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>
/// Vocos's multi-resolution discriminator (gemelo-ai/vocos <c>MultiResolutionDiscriminator</c>, after the Descript Audio
/// Codec's): per resolution, the waveform without its mean and scaled to a peak of 0.8, its centred STFT's real and
/// imaginary parts as two channels over [frames, bins], split into the bands [0, .1, .25, .5, .75, 1] of the bins. Each band
/// has its own 3×9 convolution, three 3×9 convolutions with frequency stride 2 and a 3×3 convolution, with leaky ReLU (0.1)
/// after each; the bands, joined along frequency, go through one 3×3 convolution to the scores.
/// </summary>
internal sealed class MultiBandSpectrogramDiscriminators<T>
{
    private const double Slope = 0.1;
    private static readonly double[] BandEdges = { 0.0, 0.1, 0.25, 0.5, 0.75, 1.0 };
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly List<(CenteredComplexStft<T> Stft, int[] Edges, List<List<Conv2DLayer<T>>> Stacks, Conv2DLayer<T> Post)> _discriminators = new();

    public MultiBandSpectrogramDiscriminators(IEngine engine, int[] fftSizes, int[] hopSizes, int[] windowSizes, int channels)
    {
        if (fftSizes.Length != hopSizes.Length || fftSizes.Length != windowSizes.Length)
            throw new ArgumentException("Every resolution needs an FFT size, a hop and a window.");
        _constructionEngine = engine;
        Conv2DLayer<T> Conv(int input, int output, int width, int stride)
        {
            var layer = new Conv2DLayer<T>(input, output, 3, width, 1, stride, 1, width / 2, true, ConvolutionNormalization.Weight);
            _layers.Add(layer);
            return layer;
        }
        for (int r = 0; r < fftSizes.Length; r++)
        {
            int bins = fftSizes[r] / 2 + 1;
            var edges = BandEdges.Select(e => (int)(e * bins)).ToArray();
            if (edges[1] == 0)
                throw new ArgumentException($"An FFT of {fftSizes[r]} leaves the lowest of the five bands without a bin; use at least 18.", nameof(fftSizes));
            var stacks = new List<List<Conv2DLayer<T>>>();
            for (int b = 1; b < edges.Length; b++)
                stacks.Add(new List<Conv2DLayer<T>>
                {
                    Conv(2, channels, 9, 1), Conv(channels, channels, 9, 2), Conv(channels, channels, 9, 2),
                    Conv(channels, channels, 9, 2), Conv(channels, channels, 3, 1),
                });
            _discriminators.Add((new CenteredComplexStft<T>(engine, fftSizes[r], hopSizes[r], windowSizes[r]), edges, stacks, Conv(channels, 1, 3, 1)));
        }
    }

    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    /// <summary>Per resolution, the scores and the feature maps (each band's layers after its first, then the scores) for a
    /// waveform <c>[samples]</c>.</summary>
    public List<(Tensor<T> Score, List<Tensor<T>> Features)> Forward(Tensor<T> audio)
    {
        var length = new[] { audio.Length };
        var centred = _engine.TensorSubtract(audio, _engine.TensorTile(_engine.ReduceMean(audio, new[] { 0 }, keepDims: true), length));
        var peak = _engine.TensorAddScalar(_engine.ReduceMax(_engine.TensorAbs(centred), new[] { 0 }, keepDims: true), NumOps.FromDouble(1e-9));
        var normalized = _engine.TensorDivide(_engine.TensorMultiplyScalar(centred, NumOps.FromDouble(0.8)), _engine.TensorTile(peak, length));
        var results = new List<(Tensor<T>, List<Tensor<T>>)>();
        foreach (var (stft, edges, stacks, post) in _discriminators)
        {
            var (re, im) = stft.Forward(normalized);                                     // [1, bins, frames]
            int bins = re.Shape[1], frames = re.Shape[2];
            Tensor<T> Rows(Tensor<T> x) => _engine.TensorTranspose(_engine.Reshape(x, new[] { bins, frames }));
            var spectrum = _engine.Reshape(_engine.TensorConcatenate(new[] { Rows(re), Rows(im) }, 0), new[] { 1, 2, frames, bins });
            var features = new List<Tensor<T>>();
            var outputs = new List<Tensor<T>>();
            for (int b = 0; b < stacks.Count; b++)
            {
                var band = _engine.TensorSlice(spectrum, new[] { 0, 0, 0, edges[b] }, new[] { 1, 2, frames, edges[b + 1] - edges[b] });
                for (int i = 0; i < stacks[b].Count; i++)
                {
                    band = VocoderOps.LeakyRelu(_engine, stacks[b][i].Forward(band), Slope);
                    if (i > 0) features.Add(band);
                }
                outputs.Add(band);
            }
            var scores = post.Forward(_engine.TensorConcatenate(outputs.ToArray(), 3));
            features.Add(scores);
            results.Add((scores, features));
        }
        return results;
    }
}
