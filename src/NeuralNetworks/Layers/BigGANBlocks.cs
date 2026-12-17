using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The class-conditional BigGAN generator (Brock et al. 2019, section 3 and appendix B): a shared class embedding,
/// conditional batch normalization fed by [z, embedding(y)], spectrally normalized weights and one self-attention
/// block.
/// </summary>
/// <remarks>
/// The input is a latent row [batch, latentSize], or a latent row followed by the one-hot class [batch,
/// latentSize + numClasses] (the layout of <see cref="ACGAN{T}"/>). A bare latent row has no class; its embedding
/// is zero, which leaves each conditional batch norm driven by the noise alone.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal partial class BigGanGeneratorBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _latentSize;
    private readonly int _numClasses;
    private readonly int _classEmbeddingDim;
    private readonly int _imageChannels;
    private readonly int _imageSize;
    private readonly int _featureMaps;
    private readonly bool _spectralNormalization;
    private readonly bool _selfAttention;

    private readonly int _initialChannels;
    private readonly int _initialSize;
    private readonly BiasFreeLinearLayer<T> _classEmbedding;
    private readonly ILayer<T> _projection;
    private readonly ILayer<T>[] _upsamples;
    private readonly ConditionalBatchNormalizationLayer<T>[] _norms;
    private readonly SelfAttention2DLayer<T>? _attention;
    private readonly int _attentionStage;

    public BigGanGeneratorBody(
        [LayerState] int latentSize,
        [LayerState] int numClasses,
        [LayerState] int classEmbeddingDim,
        [LayerState] int imageChannels,
        [LayerState] int imageSize,
        [LayerState] int featureMaps,
        [LayerState] bool spectralNormalization,
        [LayerState] bool selfAttention)
        : base(new[] { latentSize }, new[] { imageChannels, imageSize, imageSize })
    {
        _latentSize = latentSize;
        _numClasses = numClasses;
        _classEmbeddingDim = classEmbeddingDim;
        _imageChannels = imageChannels;
        _imageSize = imageSize;
        _featureMaps = featureMaps;
        _spectralNormalization = spectralNormalization;
        _selfAttention = selfAttention;

        _initialSize = BigGanArchitecture.InitialSpatialSize(imageSize);
        _initialChannels = featureMaps * 8;
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();

        // The shared embedding (section 3): one-hot y times E is nn.Embedding's lookup.
        _classEmbedding = new BiasFreeLinearLayer<T>(numClasses, classEmbeddingDim);
        RegisterSubLayer(_classEmbedding);

        _projection = BigGanArchitecture.Normalized(
            new FullyConnectedLayer<T>(latentSize, _initialChannels * _initialSize * _initialSize, identity),
            spectralNormalization);
        RegisterSubLayer(_projection);

        int conditionSize = latentSize + classEmbeddingDim;
        var upsamples = new List<ILayer<T>>();
        var norms = new List<ConditionalBatchNormalizationLayer<T>>();
        int channels = _initialChannels;
        int size = _initialSize;
        while (size < imageSize)
        {
            bool isFinal = size * 2 >= imageSize;
            int next = isFinal ? imageChannels : Math.Max(1, channels / 2);
            upsamples.Add(BigGanArchitecture.Normalized(
                DeconvolutionalLayer<T>.WithInputDepth(channels, next, kernelSize: 4, stride: 2, padding: 1,
                    activationFunction: isFinal ? new TanhActivation<T>() : identity),
                spectralNormalization));
            if (!isFinal) norms.Add(new ConditionalBatchNormalizationLayer<T>(next, conditionSize));
            channels = isFinal ? channels : next;
            size *= 2;
        }

        _upsamples = upsamples.ToArray();
        _norms = norms.ToArray();
        foreach (var layer in _upsamples) RegisterSubLayer(layer);
        foreach (var norm in _norms) RegisterSubLayer(norm);

        // One attention block on the map the output stage upsamples (64x64 for 128x128 images, appendix B).
        _attentionStage = _upsamples.Length - 1;
        if (selfAttention)
        {
            _attention = new SelfAttention2DLayer<T>(channels);
            RegisterSubLayer(_attention);
        }
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
               new(TensorAxis.Channels, AxisRelation.Fixed(_imageChannels)),
               new(TensorAxis.Height, AxisRelation.Fixed(_imageSize)),
               new(TensorAxis.Width, AxisRelation.Fixed(_imageSize))]
            : null;

    internal SelfAttention2DLayer<T>? Attention => _attention;

    internal BiasFreeLinearLayer<T> ClassEmbedding => _classEmbedding;

    internal IReadOnlyList<ConditionalBatchNormalizationLayer<T>> Norms => _norms;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Length }) : input;
        if (rows.Rank != 2)
            throw new ArgumentException(
                $"BigGAN's generator takes [batch, {_latentSize}] or [batch, {_latentSize + _numClasses}]; got rank {input.Rank}.",
                nameof(input));
        int batch = rows.Shape[0];
        int width = rows.Shape[1];
        Tensor<T> z;
        Tensor<T> embedding;
        if (width == _latentSize)
        {
            z = rows;
            embedding = new Tensor<T>(new[] { batch, _classEmbeddingDim });
        }
        else if (width == _latentSize + _numClasses)
        {
            z = Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { batch, _latentSize });
            var labels = Engine.TensorSlice(rows, new[] { 0, _latentSize }, new[] { batch, _numClasses });
            embedding = _classEmbedding.Forward(labels);
        }
        else
        {
            throw new ArgumentException(
                $"BigGAN's generator takes rows of width {_latentSize} (noise) or {_latentSize + _numClasses} " +
                $"(noise and one-hot class); got {width}.", nameof(input));
        }

        var condition = Engine.TensorConcatenate(new[] { z, embedding }, axis: 1);
        var h = Engine.Reshape(_projection.Forward(z), new[] { batch, _initialChannels, _initialSize, _initialSize });
        for (int stage = 0; stage < _upsamples.Length; stage++)
        {
            if (_attention is not null && stage == _attentionStage) h = _attention.Forward(h);
            h = _upsamples[stage].Forward(h);
            if (stage < _norms.Length) h = Engine.ReLU(_norms[stage].Forward(h, condition));
        }

        return input.Rank == 1 ? Engine.Reshape(h, new[] { h.Shape[1], h.Shape[2], h.Shape[3] }) : h;
    }

    public override void ResetState()
    {
        _classEmbedding.ResetState();
        _projection.ResetState();
        foreach (var layer in _upsamples) layer.ResetState();
        foreach (var norm in _norms) norm.ResetState();
        _attention?.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["LatentSize"] = _latentSize.ToString(inv);
        metadata["NumClasses"] = _numClasses.ToString(inv);
        metadata["ClassEmbeddingDim"] = _classEmbeddingDim.ToString(inv);
        metadata["ImageChannels"] = _imageChannels.ToString(inv);
        metadata["ImageSize"] = _imageSize.ToString(inv);
        metadata["FeatureMaps"] = _featureMaps.ToString(inv);
        metadata["SpectralNormalization"] = _spectralNormalization.ToString(inv);
        metadata["SelfAttention"] = _selfAttention.ToString(inv);
        return metadata;
    }
}

/// <summary>
/// The BigGAN projection discriminator (Miyato and Koyama 2018; Brock et al. 2019): spectrally normalized strided
/// convolutions with a self-attention block, sum-pooled features φ(x), and the score
/// ψ(φ(x)) + ⟨embed(y), φ(x)⟩.
/// </summary>
/// <remarks>
/// A single input (images) gives the unconditional score ψ(φ(x)); the two-input forward (images, one-hot classes)
/// adds the class projection.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal partial class BigGanDiscriminatorBody<T> : LayerBase<T>, IShapeContract
{
    private readonly int _imageChannels;
    private readonly int _imageSize;
    private readonly int _featureMaps;
    private readonly int _numClasses;
    private readonly bool _spectralNormalization;
    private readonly bool _selfAttention;

    private readonly ILayer<T>[] _blocks;
    private readonly SelfAttention2DLayer<T>? _attention;
    private readonly ILayer<T> _score;
    private readonly ILayer<T> _classProjection;

    public BigGanDiscriminatorBody(
        [LayerState] int imageChannels,
        [LayerState] int imageSize,
        [LayerState] int featureMaps,
        [LayerState] int numClasses,
        [LayerState] bool spectralNormalization,
        [LayerState] bool selfAttention)
        : base(new[] { imageChannels, imageSize, imageSize }, new[] { 1 })
    {
        _imageChannels = imageChannels;
        _imageSize = imageSize;
        _featureMaps = featureMaps;
        _numClasses = numClasses;
        _spectralNormalization = spectralNormalization;
        _selfAttention = selfAttention;

        var leaky = (IActivationFunction<T>)new LeakyReLUActivation<T>(0.2);
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        var blocks = new List<ILayer<T>>
        {
            BigGanArchitecture.Normalized(
                ConvolutionalLayer<T>.WithInputDepth(imageChannels, featureMaps, kernelSize: 4, stride: 2, padding: 1,
                    activationFunction: leaky),
                spectralNormalization),
        };
        int channels = featureMaps;
        int size = imageSize / 2;
        while (size > 4)
        {
            blocks.Add(BigGanArchitecture.Normalized(
                ConvolutionalLayer<T>.WithInputDepth(channels, channels * 2, kernelSize: 4, stride: 2, padding: 1,
                    activationFunction: leaky),
                spectralNormalization));
            channels *= 2;
            size /= 2;
        }

        _blocks = blocks.ToArray();
        foreach (var block in _blocks) RegisterSubLayer(block);

        // Attention on the first downsampled map (64x64 for 128x128 images, appendix B).
        if (selfAttention)
        {
            _attention = new SelfAttention2DLayer<T>(featureMaps);
            RegisterSubLayer(_attention);
        }

        _score = BigGanArchitecture.Normalized(new FullyConnectedLayer<T>(channels, 1, identity), spectralNormalization);
        _classProjection = BigGanArchitecture.Normalized(new BiasFreeLinearLayer<T>(numClasses, channels), spectralNormalization);
        RegisterSubLayer(_score);
        RegisterSubLayer(_classProjection);
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 4
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Features, AxisRelation.Fixed(1))]
            : null;

    internal SelfAttention2DLayer<T>? Attention => _attention;

    internal IReadOnlyList<ILayer<T>> Blocks => _blocks;

    internal ILayer<T> ScoreLayer => _score;

    internal ILayer<T> ClassProjection => _classProjection;

    internal int NumClasses => _numClasses;

    /// <summary>The projection score of <paramref name="images"/> for the one-hot <paramref name="classes"/>.</summary>
    public Tensor<T> Forward(Tensor<T> images, Tensor<T> classes) => Forward(new[] { images, classes });

    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Score(input, null);

    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length is < 1 or > 2)
            throw new ArgumentException("Expected the images and, optionally, their one-hot classes.", nameof(inputs));
        return Score(inputs[0], inputs.Length == 2 ? inputs[1] : null);
    }

    private Tensor<T> Score(Tensor<T> input, Tensor<T>? classes)
    {
        var x = input.Rank == 3 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (x.Rank != 4)
            throw new ArgumentException(
                $"BigGAN's discriminator takes [batch, channels, height, width]; got rank {input.Rank}.", nameof(input));
        int batch = x.Shape[0];
        var h = _blocks[0].Forward(x);
        if (_attention is not null) h = _attention.Forward(h);
        for (int i = 1; i < _blocks.Length; i++) h = _blocks[i].Forward(h);

        // φ(x): the sum over positions of the last feature map.
        var features = Engine.ReduceSum(h, new[] { 2, 3 }, keepDims: false);
        var score = _score.Forward(features);
        if (classes is null) return score;

        if (classes.Length != batch * _numClasses)
            throw new ArgumentException(
                $"Expected one-hot classes [batch, {_numClasses}] for {batch} images; got [{string.Join(", ", classes.Shape)}].",
                nameof(classes));
        var embedded = _classProjection.Forward(Engine.Reshape(classes, new[] { batch, _numClasses }));
        var projection = Engine.ReduceSum(Engine.TensorMultiply(embedded, features), new[] { 1 }, keepDims: true);
        return Engine.TensorAdd(score, projection);
    }

    public override void ResetState()
    {
        foreach (var block in _blocks) block.ResetState();
        _attention?.ResetState();
        _score.ResetState();
        _classProjection.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["ImageChannels"] = _imageChannels.ToString(inv);
        metadata["ImageSize"] = _imageSize.ToString(inv);
        metadata["FeatureMaps"] = _featureMaps.ToString(inv);
        metadata["NumClasses"] = _numClasses.ToString(inv);
        metadata["SpectralNormalization"] = _spectralNormalization.ToString(inv);
        metadata["SelfAttention"] = _selfAttention.ToString(inv);
        return metadata;
    }
}

/// <summary>Shared construction rules of the BigGAN and SAGAN networks.</summary>
internal static class BigGanArchitecture
{
    /// <summary>
    /// The generator's first feature-map size: 4 for 4·2^k images, otherwise the 2..8 divisor that leaves a whole
    /// number of doubling stages.
    /// </summary>
    internal static int InitialSpatialSize(int targetSize)
    {
        if (targetSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetSize), targetSize, "Target image size must be positive.");
        if (targetSize >= 4 && targetSize % 4 == 0 && IsPowerOfTwo(targetSize / 4)) return 4;
        for (int stages = 2; stages <= 6; stages++)
        {
            int divisor = 1 << stages;
            if (targetSize % divisor == 0)
            {
                int initial = targetSize / divisor;
                if (initial >= 2 && initial <= 8) return initial;
            }
        }

        return 4;
    }

    /// <summary>The layer, wrapped in <see cref="SpectralNormalizationLayer{T}"/> when requested.</summary>
    internal static ILayer<T> Normalized<T>(ILayer<T> layer, bool spectralNormalization)
        => spectralNormalization ? new SpectralNormalizationLayer<T>(layer) : layer;

    private static bool IsPowerOfTwo(int n) => n > 0 && (n & (n - 1)) == 0;
}
