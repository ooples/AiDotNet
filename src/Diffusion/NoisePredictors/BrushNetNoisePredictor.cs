using AiDotNet.Attributes;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// BrushNet's denoiser: a text-to-image U-Net and the second network that adds the masked image to each of its layers. It reads
/// what an inpainting U-Net reads: the noisy latent, the mask and the latent of the image without the masked area.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Denoising)]
[ModelTask(ModelTask.Inpainting)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("BrushNet: A Plug-and-Play Image Inpainting Model with Decomposed Dual-Branch Diffusion", "https://arxiv.org/abs/2403.06976", Year = 2024, Authors = "Ju et al.")]
internal sealed partial class BrushNetNoisePredictor<T> : NoisePredictorBase<T>
{
    private readonly UNetNoisePredictor<T> _unet;
    private readonly BrushNetBranch<T> _branch;
    private readonly BrushNetOptions<T> _options;

    internal BrushNetNoisePredictor(UNetNoisePredictor<T> unet, BrushNetBranch<T> branch, BrushNetOptions<T> options)
        : base(null, null)
    {
        _unet = unet ?? throw new ArgumentNullException(nameof(unet));
        _branch = branch ?? throw new ArgumentNullException(nameof(branch));
        _options = options ?? throw new ArgumentNullException(nameof(options));
    }

    /// <summary>The text-to-image network, which training leaves as it is unless the options say otherwise.</summary>
    internal UNetNoisePredictor<T> GetTextToImageNetwork() => _unet;

    /// <summary>After a copy of <paramref name="source"/>'s weights: the second network has them exactly when the source's had.</summary>
    internal void TakeInitialization(BrushNetNoisePredictor<T> source) => _branch.IsInitialized = source._branch.IsInitialized;

    /// <inheritdoc />
    public override int InputChannels => 2 * _unet.InputChannels + 1;

    /// <inheritdoc />
    public override int OutputChannels => _unet.OutputChannels;

    /// <inheritdoc />
    public override int BaseChannels => _unet.BaseChannels;

    /// <inheritdoc />
    public override int TimeEmbeddingDim => _unet.TimeEmbeddingDim;

    /// <inheritdoc />
    public override bool SupportsCFG => _unet.SupportsCFG;

    /// <inheritdoc />
    public override bool SupportsCrossAttention => _unet.SupportsCrossAttention;

    /// <inheritdoc />
    public override int ContextDimension => _unet.ContextDimension;

    /// <inheritdoc />
    public override bool SupportsBatchedTimeEmbedding => true;

    internal override int TimestepSinusoidDim => _unet.TimestepSinusoidDim;

    internal override bool TimestepCosineFirst => _unet.TimestepCosineFirst;

    internal override double TimestepFrequencyShift => _unet.TimestepFrequencyShift;

    /// <inheritdoc />
    /// <remarks>The masked area is black, the lowest value of an image between -1 and 1.</remarks>
    internal override double MaskedPixelValue => -1.0;

    /// <inheritdoc />
    internal override IEnumerable<object> FrozenParts => _options.TrainBaseNetwork ? Array.Empty<object>() : new object[] { _unet };

    /// <inheritdoc />
    internal override void PrepareForTraining()
    {
        if (!_options.TrainBaseNetwork && _unet.PredictsZero())
            throw new InvalidOperationException(
                "Only BrushNet's second network is trained, and it learns through the text-to-image U-Net. That U-Net is untrained: its "
                + "last layer is all zeros, so nothing could be learned. Give the model a trained U-Net, or set "
                + $"{nameof(BrushNetOptions<T>)}.{nameof(BrushNetOptions<T>.TrainBaseNetwork)} to train both.");
        _branch.EnsureInitialized();
    }

    /// <inheritdoc />
    public override Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T>? conditioning = null) =>
        Predict(noisySample, GetTimestepEmbedding(timestep), conditioning,
            AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>() ? 1.0 : _options.ConditioningScale, _options.GuessMode);

    /// <inheritdoc />
    /// <remarks>The training step's prediction: the second network acts fully, whatever the options say about generating.</remarks>
    public override Tensor<T> PredictNoiseWithEmbedding(Tensor<T> noisySample, Tensor<T> timeEmbedding, Tensor<T>? conditioning = null) =>
        Predict(noisySample, timeEmbedding, conditioning, 1.0, guessMode: false);

    /// <inheritdoc />
    internal override Tensor<T> PredictSamplingStep(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, int step, int steps, bool textless)
    {
        bool acts = (double)step / steps >= _options.ConditioningStart && (double)(step + 1) / steps <= _options.ConditioningEnd
            && !(textless && _options.GuessMode);
        return Predict(noisySample, GetTimestepEmbedding(timestep), conditioning, acts ? _options.ConditioningScale : 0.0, _options.GuessMode);
    }

    private Tensor<T> Predict(Tensor<T> input, Tensor<T> sinusoid, Tensor<T>? conditioning, double scale, bool guessMode)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int channelAxis = input.Rank == 3 ? 0 : 1;
        if (input.Rank is not (3 or 4) || input.Shape[channelAxis] != InputChannels)
            throw new ArgumentException(
                $"BrushNet reads [batch, {InputChannels}, height, width]: the noisy latent, the mask and the latent of the image without "
                + $"the masked area. Got [{string.Join(", ", input._shape)}].", nameof(input));
        if (input.Rank == 3)
        {
            var single = Predict(Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }), sinusoid, conditioning, scale, guessMode);
            return Engine.Reshape(single, new[] { single.Shape[1], single.Shape[2], single.Shape[3] });
        }

        using var streaming = LayerBase<T>.IsInferringShapes ? null : BeginWeightStreamingForward();
        var output = ControlResiduals.InInferenceMode(_unet.AllLayers.Concat(_branch.AllLayers), () =>
        {
            int latent = _unet.InputChannels;
            var noisy = Channels(input, 0, latent);
            // A second network without weight changes nothing, so it does not run.
            var additions = scale == 0.0 ? null
                : _branch.Forward(noisy, Channels(input, latent, 1), Channels(input, latent + 1, latent), sinusoid, conditioning, scale, guessMode);
            return _unet.PredictNoiseWithAdditions(noisy, sinusoid, conditioning, additions);
        });

        // The last layer reuses its output between predictions.
        if (!AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>()) output = output.Clone();
        return streaming is null ? output : streaming.Complete(output);
    }

    private Tensor<T> Channels(Tensor<T> input, int start, int count) => Engine.TensorSlice(
        input, new[] { 0, start, 0, 0 }, new[] { input.Shape[0], count, input.Shape[2], input.Shape[3] });

    /// <inheritdoc />
    public override IEnumerable<Tensor<T>> GetParameterChunks()
    {
        _branch.EnsureInitialized();
        return base.GetParameterChunks();
    }

    /// <inheritdoc />
    public override void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        base.SetParameterChunks(chunks);
        _branch.IsInitialized = true;
    }

    /// <inheritdoc />
    public override Vector<T> GetParameters()
    {
        _branch.EnsureInitialized();
        return base.GetParameters();
    }

    /// <inheritdoc />
    public override void SetParameters(Vector<T> parameters)
    {
        base.SetParameters(parameters);
        _branch.IsInitialized = true;
    }

    /// <inheritdoc />
    public override IFullModel<T, Tensor<T>, Tensor<T>> DeepCopy()
    {
        var unet = (UNetNoisePredictor<T>)_unet.DeepCopy();
        var branch = new BrushNetBranch<T>(unet);
        branch.SetParameterChunks(_branch.GetParameterChunks());
        return new BrushNetNoisePredictor<T>(unet, branch, new BrushNetOptions<T>(_options));
    }
}
