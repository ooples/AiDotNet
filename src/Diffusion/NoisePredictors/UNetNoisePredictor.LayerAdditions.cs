using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

// What a second network needs that adds to every layer of this one (BrushNet, Ju et al. 2024, eq. 5).
public partial class UNetNoisePredictor<T>
{
    /// <summary>
    /// What a second network adds to this one: to the input convolution and every encoder layer, to the middle block, and to
    /// every decoder layer. Down- and upsamplers count as layers.
    /// </summary>
    internal sealed class LayerAdditions
    {
        internal LayerAdditions(IReadOnlyList<Tensor<T>> encoder, Tensor<T> middle, IReadOnlyList<Tensor<T>> decoder)
        {
            Encoder = encoder;
            Middle = middle;
            Decoder = decoder;
        }

        internal IReadOnlyList<Tensor<T>> Encoder { get; }
        internal Tensor<T> Middle { get; }
        internal IReadOnlyList<Tensor<T>> Decoder { get; }
    }

    /// <summary>The layers of a second network with this one's layout, but without attention, output layers or text.</summary>
    internal sealed class ConvolutionalCopy
    {
        internal required ConvolutionalLayer<T> InputConv { get; init; }
        internal required DenseLayer<T> TimeMlp1 { get; init; }
        internal required DenseLayer<T> TimeMlp2 { get; init; }
        internal DenseLayer<T>? AddMlp1 { get; init; }
        internal DenseLayer<T>? AddMlp2 { get; init; }
        internal List<UNetBlock> Encoder { get; } = new();
        internal List<UNetBlock> Middle { get; } = new();
        internal List<UNetBlock> Decoder { get; } = new();

        internal IEnumerable<ILayer<T>> Layers()
        {
            yield return InputConv;
            yield return TimeMlp1;
            yield return TimeMlp2;
            if (AddMlp1 is not null) yield return AddMlp1;
            if (AddMlp2 is not null) yield return AddMlp2;
            foreach (var block in Encoder.Concat(Middle).Concat(Decoder))
                foreach (var layer in EnumerateBlockLayers(block))
                    if (layer is not null) yield return layer;
        }
    }

    /// <summary>Builds a second network that reads <paramref name="inputChannels"/> channels, without copying weights.</summary>
    /// <exception cref="NotSupportedException">This U-Net has blocks of the caller's own, or a class or text projection.</exception>
    internal ConvolutionalCopy CreateConvolutionalCopy(int inputChannels)
    {
        EnsureLayersInitialized();
        var encoder = new List<UNetBlock>();
        var middle = new List<UNetBlock>();
        CreateDefaultEncoderBlocks(encoder);
        CreateDefaultMiddleBlocks(middle, _baseChannels * _channelMultipliers[^1]);
        if (_residualBlockSkipsOnly || !SameLayout(encoder, _encoderStack) || !SameLayout(middle, _middleStack)
            || _numClassEmbeds > 0 || _classEmbeddingInputDim > 0)
            throw new NotSupportedException(
                "The second network copies the layout of a standard text-to-image U-Net. This one has blocks of its own or class labels.");

        bool added = _addEmbeddingInputDim > 0;
        var copy = new ConvolutionalCopy
        {
            InputConv = CreateInputConv(inputChannels),
            TimeMlp1 = CreateTimeEmbeddingProjection(first: true),
            TimeMlp2 = CreateTimeEmbeddingProjection(first: false),
            AddMlp1 = added ? LazyDense(_addEmbeddingInputDim, _timeEmbeddingDim, new ActivationFunctions.SiLUActivation<T>()) : null,
            AddMlp2 = added ? LazyDense(_timeEmbeddingDim, _timeEmbeddingDim, new ActivationFunctions.IdentityActivation<T>()) : null
        };
        CreateDefaultEncoderBlocks(copy.Encoder, attention: false);
        CreateDefaultMiddleBlocks(copy.Middle, _baseChannels * _channelMultipliers[^1], attention: false);
        CreateDefaultDecoderBlocks(copy.Decoder, attention: false);
        return copy;
    }

    /// <summary>
    /// Pairs the layers of a second network with this U-Net's, apart from the input convolution, which reads other channels, and
    /// SDXL's projection of the pooled text and sizes, which the official BrushNet does not copy either: it starts untrained.
    /// </summary>
    internal List<(ILayer<T> Source, ILayer<T> Copy)> PairConvolutionalCopy(ConvolutionalCopy copy)
    {
        EnsureLayersInitialized();
        if (_timeEmbedMlp1 is null || _timeEmbedMlp2 is null) throw new InvalidOperationException("The U-Net has no layers.");
        var pairs = new List<(ILayer<T> Source, ILayer<T> Copy)> { (_timeEmbedMlp1, copy.TimeMlp1), (_timeEmbedMlp2, copy.TimeMlp2) };
        foreach (var (held, copied) in new[] { (_encoderStack, copy.Encoder), (_middleStack, copy.Middle), (_decoderStack, copy.Decoder) })
        {
            for (int i = 0; i < held.Count; i++)
            {
                if (held[i].ResBlock is { } block && copied[i].ResBlock is { } blockCopy) pairs.Add((block, blockCopy));
                if (held[i].Downsample is { } down && copied[i].Downsample is { } downCopy) pairs.Add((down, downCopy));
                if (held[i].Upsample is { } up && copied[i].Upsample is { } upCopy) pairs.Add((up, upCopy));
            }
        }

        return pairs;
    }

    /// <summary>The input convolution, whose weights a second network starts from.</summary>
    internal ConvolutionalLayer<T> InputConvolution
    {
        get
        {
            EnsureLayersInitialized();
            return _inputConv;
        }
    }

    /// <summary>Whether the output convolution is still all zeros, as it is before any training.</summary>
    internal bool PredictsZero()
    {
        EnsureLayersInitialized();
        _outputConv.MaterializeParameters();
        return NumOps.Equals(Engine.TensorMaxValue(Engine.TensorAbs(_outputConv.GetFilters())), NumOps.Zero);
    }

    /// <summary>
    /// What a second network computes after its input convolution, every encoder layer, its middle block and every decoder layer.
    /// </summary>
    /// <param name="copy">The second network.</param>
    /// <param name="input">What it reads.</param>
    /// <param name="noisySample">The noisy latent, for the size conditions of an SDXL network.</param>
    /// <param name="sinusoid">The timestep's sinusoids, before the time projection.</param>
    /// <param name="conditioning">The text, for the pooled text of an SDXL network; nothing else reads it.</param>
    internal LayerAdditions ForwardConvolutionalCopy(
        ConvolutionalCopy copy, Tensor<T> input, Tensor<T> noisySample, Tensor<T> sinusoid, Tensor<T>? conditioning)
    {
        var time = copy.TimeMlp2.Forward(copy.TimeMlp1.Forward(sinusoid));
        if (copy.AddMlp1 is not null && copy.AddMlp2 is not null)
            time = AddToTimeEmbedding(time, copy.AddMlp2.Forward(copy.AddMlp1.Forward(
                SdxlAddConditions<T>.Default(noisySample, conditioning, _addEmbeddingInputDim, _timeEmbeddingDim))));

        var x = copy.InputConv.Forward(input);
        var encoder = new List<Tensor<T>> { x };
        foreach (var block in copy.Encoder)
        {
            x = ApplyEncoderBlock(block, x, time, null);
            encoder.Add(x);
        }

        foreach (var block in copy.Middle) x = ApplyBlock(block, x, time, null);
        var middle = x;

        var decoder = new List<Tensor<T>>();
        int skip = encoder.Count - 1;
        foreach (var block in copy.Decoder)
        {
            x = block.Upsample is not null
                ? block.Upsample.Forward(x)
                : ApplyBlock(block, ConcatenateChannels(x, encoder[skip--]), time, null);
            decoder.Add(x);
        }

        return new LayerAdditions(encoder, middle, decoder);
    }

    /// <summary>Every layer, for a caller that switches them between training and prediction.</summary>
    internal IEnumerable<ILayer<T>> AllLayers => EnumerateAllLayers().OfType<ILayer<T>>();

    /// <summary>Predicts noise while a second network, if any, adds to every layer.</summary>
    internal Tensor<T> PredictNoiseWithAdditions(
        Tensor<T> noisySample, Tensor<T> sinusoid, Tensor<T>? conditioning, LayerAdditions? additions)
    {
        RequireInputChannels(noisySample);
        var time = ProjectTimeEmbedding(sinusoid);
        var text = ConditionTimeEmbedding(noisySample, conditioning, null, ref time);
        return ForwardUNetWithSkips(noisySample, time, text, additions: additions).output;
    }
}
