using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The temporal ResNet block of a video U-Net (diffusers <c>TemporalResnetBlock</c>, used by Stable Video Diffusion's
/// <c>SpatioTemporalResBlock</c>): GroupNorm, SiLU, a (3, 1, 1) convolution over time, the SiLU-projected diffusion
/// timestep embedding added per channel, GroupNorm, SiLU, a second (3, 1, 1) convolution, plus the input.
/// </summary>
/// <remarks>
/// <para>
/// Both convolutions slide a three-frame window along the time axis with one frame of zero padding on each side, so the
/// block takes a clip of any length and returns one of the same length. That is why Stable Video Diffusion generates
/// any number of frames from the same weights (diffusers' pipeline defaults <c>num_frames</c> to the U-Net's training
/// length, 14 or 25, but accepts any value).
/// </para>
/// <para><b>For Beginners:</b> each output frame is a learned mix of itself and its two neighbours, added on top of the
/// spatial features, so motion is smoothed across frames without tying the network to one clip length.</para>
/// </remarks>
[ElementWiseShape(Note = "Residual temporal ResNet block preserves NCFHW shape at every frame count.")]
public sealed partial class TemporalResnetBlock3DLayer<T> : LayerBase<T>
{
    private const double Epsilon = 1e-6;
    private readonly int _channels;
    private readonly int _timeEmbeddingDim;
    private readonly GroupNormalizationLayer<T> _norm1;
    private readonly TemporalConv3DLayer<T> _conv1;
    private readonly DenseLayer<T> _timeProjection;
    private readonly GroupNormalizationLayer<T> _norm2;
    private readonly TemporalConv3DLayer<T> _conv2;

    /// <summary>Gets the temporal kernel depth of both convolutions (3, as in the reference).</summary>
    public int TemporalKernelDepth => _conv1.KernelDepth;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Creates a temporal ResNet block.</summary>
    /// <param name="channels">Feature channels in and out.</param>
    /// <param name="timeEmbeddingDim">Width of the projected diffusion timestep embedding.</param>
    public TemporalResnetBlock3DLayer(int channels, int timeEmbeddingDim)
        : base([channels, -1, -1, -1], [channels, -1, -1, -1])
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (timeEmbeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(timeEmbeddingDim));
        _channels = channels;
        _timeEmbeddingDim = timeEmbeddingDim;

        int groups = ComputeGroups(channels, 32);
        _norm1 = new GroupNormalizationLayer<T>(groups, channels, Epsilon);
        _conv1 = new TemporalConv3DLayer<T>(channels, channels, kernelDepth: 3);
        _timeProjection = new DenseLayer<T>(
            channels,
            (IActivationFunction<T>)new IdentityActivation<T>(),
            InitializationStrategies<T>.Lazy);
        _timeProjection.ResolveShapesOnly([timeEmbeddingDim]);
        _norm2 = new GroupNormalizationLayer<T>(groups, channels, Epsilon);
        _conv2 = new TemporalConv3DLayer<T>(channels, channels, kernelDepth: 3);

        RegisterSubLayer(_norm1);
        RegisterSubLayer(_conv1);
        RegisterSubLayer(_timeProjection);
        RegisterSubLayer(_norm2);
        RegisterSubLayer(_conv2);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => throw new InvalidOperationException(
            "TemporalResnetBlock3DLayer requires an explicit diffusion timestep embedding.");

    /// <summary>Runs the block on a clip with the projected diffusion timestep embedding.</summary>
    /// <param name="input">Video features [batch, channels, frames, height, width], any number of frames.</param>
    /// <param name="timeEmbedding">Projected timestep embedding [D] or [batch, D].</param>
    /// <returns>Features of the input's shape.</returns>
    public Tensor<T> Forward(Tensor<T> input, Tensor<T> timeEmbedding)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (timeEmbedding is null) throw new ArgumentNullException(nameof(timeEmbedding));
        if (input.Rank != 5)
            throw new ArgumentException("TemporalResnetBlock3DLayer requires [B,C,F,H,W].", nameof(input));
        if (input.Shape[1] != _channels)
            throw new ArgumentException($"Expected {_channels} channels, got {input.Shape[1]}.", nameof(input));

        int batch = input.Shape[0];
        var timeBatch = NormalizeTimeEmbedding(timeEmbedding, batch);

        var hidden = _conv1.Forward(Engine.TensorSiLU(NormalizeVideo(_norm1, input)));
        var timeProjection = _timeProjection.Forward(Engine.TensorSiLU(timeBatch));
        hidden = Engine.TensorAdd(hidden, Engine.Reshape(timeProjection, [batch, _channels, 1, 1, 1]));
        hidden = _conv2.Forward(Engine.TensorSiLU(NormalizeVideo(_norm2, hidden)));
        var output = Engine.TensorAdd(input, hidden);
        ResolveShapes(
            [_channels, input.Shape[2], input.Shape[3], input.Shape[4]],
            [_channels, output.Shape[2], output.Shape[3], output.Shape[4]]);
        return output;
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in ParameterLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in ParameterLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in ParameterLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["TimeEmbeddingDim"] = _timeEmbeddingDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    // GroupNorm over (C/g, F, H, W) of [B, C, F, H, W], run as [B, C, F·H, W].
    private Tensor<T> NormalizeVideo(GroupNormalizationLayer<T> norm, Tensor<T> video)
    {
        int batch = video.Shape[0];
        int frames = video.Shape[2];
        int height = video.Shape[3];
        int width = video.Shape[4];
        var folded = Engine.Reshape(video, [batch, _channels, frames * height, width]);
        return Engine.Reshape(norm.Forward(folded), [batch, _channels, frames, height, width]);
    }

    private Tensor<T> NormalizeTimeEmbedding(Tensor<T> timeEmbedding, int batch)
    {
        Tensor<T> timeBatch = timeEmbedding.Rank switch
        {
            1 => Engine.Reshape(timeEmbedding, [1, timeEmbedding.Shape[0]]),
            2 => timeEmbedding,
            _ => throw new ArgumentException("Time embedding must be [D] or [B,D].", nameof(timeEmbedding))
        };
        if (timeBatch.Shape[1] != _timeEmbeddingDim)
            throw new ArgumentException(
                $"Expected time embedding width {_timeEmbeddingDim}, got {timeBatch.Shape[1]}.",
                nameof(timeEmbedding));
        if (timeBatch.Shape[0] == batch) return timeBatch;
        if (timeBatch.Shape[0] != 1)
            throw new ArgumentException(
                $"Expected one shared time embedding or batch {batch}, got {timeBatch.Shape[0]}.",
                nameof(timeEmbedding));
        return Engine.TensorBroadcastTo(timeBatch, [batch, _timeEmbeddingDim]);
    }

    private IEnumerable<ILayer<T>> ParameterLayers()
    {
        yield return _norm1;
        yield return _conv1;
        yield return _timeProjection;
        yield return _norm2;
        yield return _conv2;
    }

    private static int ComputeGroups(int channels, int target)
    {
        for (int groups = System.Math.Min(channels, target); groups >= 1; groups--)
            if (channels % groups == 0) return groups;
        return 1;
    }
}
