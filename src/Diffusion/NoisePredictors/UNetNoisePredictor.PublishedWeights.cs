using System.IO;
using AiDotNet.Diffusion.Attention;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

public partial class UNetNoisePredictor<T>
{
    /// <summary>
    /// Whether this is a latent diffusion U-Net, which reads a context. The unconditional U-Net is DDPM's, whose timestep
    /// embedding has the sines first and another spacing.
    /// </summary>
    private bool IsLatentDiffusionNetwork => _contextDim > 0 || _attentionContextDims is not null;

    /// <inheritdoc />
    /// <remarks>Latent diffusion's <c>timestep_embedding</c> and Stable Diffusion's <c>flip_sin_to_cos: true</c>.</remarks>
    internal override bool TimestepCosineFirst => IsLatentDiffusionNetwork;

    /// <inheritdoc />
    /// <remarks>Latent diffusion's <c>timestep_embedding</c> and Stable Diffusion's <c>freq_shift: 0</c>.</remarks>
    internal override double TimestepFrequencyShift => IsLatentDiffusionNetwork ? 0 : 1;

    /// <summary>Loads the state dict of a diffusers <c>UNet2DConditionModel</c> with the sizes of this network.</summary>
    /// <exception cref="NotSupportedException">This network has blocks of the caller's own or adapters around its attention.</exception>
    /// <exception cref="InvalidDataException">A tensor is missing or has another shape.</exception>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        EnsureLayersInitialized();
        if (_encoderBlocks is not null || _middleBlocks is not null || _decoderBlocks is not null || _architecture?.Layers is { Count: > 0 }
            || !IsLatentDiffusionNetwork || _attentionContextDims is not null || _numClassEmbeds > 0 || _classEmbeddingInputDim > 0
            || _encoderHidDim > 0)
            throw new NotSupportedException("Only the standard text-conditioned U-Net has published weights to load.");
        if (_inputConv is null || _outputConv is null || _outputNorm is null || _timeEmbedMlp1 is null || _timeEmbedMlp2 is null)
            throw new InvalidOperationException("The U-Net has no layers.");

        Load(_inputConv, _inputChannels, _baseChannels, 3, source, "conv_in");
        if (_timeConditionProjection is not null)
            Load(_timeConditionProjection, _timeConditionDim, _baseChannels, source, "time_embedding.cond_proj");
        Load(_timeEmbedMlp1, _baseChannels, _timeEmbeddingDim, source, "time_embedding.linear_1");
        Load(_timeEmbedMlp2, _timeEmbeddingDim, _timeEmbeddingDim, source, "time_embedding.linear_2");
        if (_addEmbedMlp1 is not null && _addEmbedMlp2 is not null)
        {
            Load(_addEmbedMlp1, _addEmbeddingInputDim, _timeEmbeddingDim, source, "add_embedding.linear_1");
            Load(_addEmbedMlp2, _timeEmbeddingDim, _timeEmbeddingDim, source, "add_embedding.linear_2");
        }

        LoadLevels(_encoderStack, "down_blocks", source);
        LoadLevels(_decoderStack, "up_blocks", source);
        for (int i = 0; i < _middleStack.Count; i++)
            LoadSite(_middleStack[i], source, $"mid_block.resnets.{i}", $"mid_block.attentions.{i}");

        int outputWidth = _baseChannels * _channelMultipliers[0];
        LoadNorm(_outputNorm, outputWidth, source, "conv_norm_out");
        Load(_outputConv, outputWidth, _outputChannels, 3, source, "conv_out");
        _preserveMaterializedParameters = true;
        InvalidateCompiledPlans();
    }

    /// <summary>Loads the parts of a state dict that a network without attention or output layers has.</summary>
    internal void LoadConvolutionalCopy(ConvolutionalCopy copy, int inputChannels, TorchTensorSource source)
    {
        Load(copy.InputConv, inputChannels, _baseChannels, 3, source, "conv_in_condition");
        Load(copy.TimeMlp1, _baseChannels, _timeEmbeddingDim, source, "time_embedding.linear_1");
        Load(copy.TimeMlp2, _timeEmbeddingDim, _timeEmbeddingDim, source, "time_embedding.linear_2");
        if (copy.AddMlp1 is not null && copy.AddMlp2 is not null)
        {
            Load(copy.AddMlp1, _addEmbeddingInputDim, _timeEmbeddingDim, source, "add_embedding.linear_1");
            Load(copy.AddMlp2, _timeEmbeddingDim, _timeEmbeddingDim, source, "add_embedding.linear_2");
        }

        LoadLevels(copy.Encoder, "down_blocks", source);
        LoadLevels(copy.Decoder, "up_blocks", source);
        for (int i = 0; i < copy.Middle.Count; i++)
            LoadSite(copy.Middle[i], source, $"mid_block.resnets.{i}", $"mid_block.attentions.{i}");
    }

    // A level is a run of residual blocks that a resampler ends; the last level has none.
    private static void LoadLevels(List<UNetBlock> stack, string name, TorchTensorSource source)
    {
        int level = 0, block = 0;
        foreach (var site in stack)
        {
            if (site.Downsample is ConvolutionalLayer<T> down)
            {
                Load(down, down.InputDepth, down.OutputDepth, 3, source, $"{name}.{level}.downsamplers.0.conv");
            }
            else if (site.Upsample is UNetUpsample2DLayer<T> up)
            {
                Load(up.Convolution, up.Convolution.InputDepth, up.Convolution.OutputDepth, 3, source, $"{name}.{level}.upsamplers.0.conv");
            }
            else
            {
                LoadSite(site, source, $"{name}.{level}.resnets.{block}", $"{name}.{level}.attentions.{block}");
                block++;
                continue;
            }
            level++;
            block = 0;
        }
    }

    private static void LoadSite(UNetBlock site, TorchTensorSource source, string residual, string attention)
    {
        if (site.ResBlock is not DiffusionResBlock<T> block)
            throw new NotSupportedException($"The block of '{residual}' is not a published residual block.");
        block.LoadTorchWeights(source, residual);
        if (site.AttentionBlock is null) return;
        if (site.AttentionBlock is not UNetTransformer2DLayer<T> transformer)
            throw new NotSupportedException($"The attention of '{attention}' is adapted; load the weights before adding adapters.");
        transformer.LoadTorchWeights(source, attention);
    }

    internal static void Load(ConvolutionalLayer<T> layer, int inputs, int outputs, int kernel, TorchTensorSource source, string name)
    {
        layer.MaterializeParameters();
        Copy(layer.GetFilters(), new[] { outputs, inputs, kernel, kernel }, source, $"{name}.weight");
        Copy(layer.GetBiases() ?? throw new InvalidOperationException($"The convolution for '{name}' has no bias."),
            new[] { outputs }, source, $"{name}.bias");
    }

    internal static void Load(DenseLayer<T> layer, int inputs, int outputs, TorchTensorSource source, string name) =>
        TextEncoderMath<T>.LoadLinear(AiDotNetEngine.Current, layer, inputs, outputs, source, name);

    internal static void LoadNorm(GroupNormalizationLayer<T> layer, int channels, TorchTensorSource source, string name)
    {
        layer.MaterializeParameters();
        Copy(layer.GetGammaTensor(), new[] { channels }, source, $"{name}.weight");
        Copy(layer.GetBetaTensor(), new[] { channels }, source, $"{name}.bias");
    }

    internal static void LoadNorm(LayerNormalizationLayer<T> layer, int width, TorchTensorSource source, string name)
    {
        layer.MaterializeParameters();
        Copy(layer.GetGammaTensor(), new[] { width }, source, $"{name}.weight");
        Copy(layer.GetBetaTensor(), new[] { width }, source, $"{name}.bias");
    }

    private static void Copy(Tensor<T> destination, int[] shape, TorchTensorSource source, string name)
    {
        source.CopyTo(name, shape, destination);
        AiDotNetEngine.Current.InvalidatePersistentTensor(destination);
    }
}
