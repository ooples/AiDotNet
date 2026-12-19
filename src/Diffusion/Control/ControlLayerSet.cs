using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// A control module made of layers: its parameters are its layers' parameters in a fixed order, so a model that
/// registers it saves, loads, counts and clones its weights with the model's own.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal abstract class ControlLayerSet<T> : IStreamingParameterSource<T>, AiDotNet.Models.Parameters.IParameterLayoutSource
{
    /// <summary>Every layer of the module, in parameter order.</summary>
    protected abstract IEnumerable<ILayer<T>> Layers();

    /// <summary>Called before the module's weights are read; a module that copies its start from a base does it here.</summary>
    protected virtual void EnsureReady()
    {
    }

    /// <summary>Called after weights were given to the module.</summary>
    protected virtual void OnParametersSet()
    {
    }

    /// <inheritdoc />
    public long ParameterCount
    {
        get
        {
            long count = 0;
            foreach (var layer in Layers()) count += layer.ParameterCount;
            return count;
        }
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        EnsureReady();
        var parts = new List<Vector<T>>();
        foreach (var layer in Layers())
        {
            if (layer is LayerBase<T> lazy) lazy.MaterializeParameters();
            parts.Add(layer.GetParameters());
        }
        return Vector<T>.Concatenate(parts.ToArray());
    }

    /// <inheritdoc />
    /// <remarks>
    /// One chunk per layer: a module copying a foundation-scale transformer's blocks (FLUX's ControlNet) holds more
    /// than <see cref="int.MaxValue"/> parameters, which no flat <see cref="Vector{T}"/> can carry.
    /// </remarks>
    public IEnumerable<Tensor<T>> GetParameterChunks()
    {
        EnsureReady();
        foreach (var layer in Layers())
        {
            if (layer is LayerBase<T> lazy) lazy.MaterializeParameters();
            var values = layer.GetParameters();
            if (values.Length > 0) yield return new Tensor<T>(new[] { values.Length }, values);
        }
    }

    /// <inheritdoc />
    public void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));
        using var e = chunks.GetEnumerator();
        foreach (var layer in Layers())
        {
            long count = layer.ParameterCount;
            if (count == 0) continue;
            if (!e.MoveNext() || e.Current is null)
                throw new ArgumentException("Too few control parameter chunks for the module's layers.", nameof(chunks));
            if (e.Current.Length != count)
                throw new ArgumentException(
                    $"A control parameter chunk holds {e.Current.Length} values; its layer has {count}.", nameof(chunks));
            if (layer is LayerBase<T> lazy) lazy.MaterializeParameters();
            layer.SetParameters(e.Current.ToVector());
        }

        if (e.MoveNext())
            throw new ArgumentException("More control parameter chunks than the module's layers take.", nameof(chunks));

        OnParametersSet();
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException(
                $"Expected {ParameterCount} control parameters, got {parameters.Length}.", nameof(parameters));

        int offset = 0;
        foreach (var layer in Layers())
        {
            int count = checked((int)layer.ParameterCount);
            if (count == 0) continue;
            if (layer is LayerBase<T> lazy) lazy.MaterializeParameters();
            layer.SetParameters(parameters.GetSubVector(offset, count));
            offset += count;
        }

        OnParametersSet();
    }

    /// <summary>
    /// Describes the module as the one slot its flat GetParameters/SetParameters carry, with the readiness its layers
    /// actually have.
    /// </summary>
    IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> AiDotNet.Models.Parameters.IParameterLayoutSource.GetParameterLayout()
    {
        long total = ParameterCount;
        long materialized = 0;
        foreach (var layer in Layers())
        {
            if (layer is not LayerBase<T> layerBase) continue;
            foreach (var slot in layerBase.GetParameterLayout()) materialized += slot.MaterializedParameterCount;
        }

        var readiness = total == 0
            ? AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
            : materialized >= total
                ? AiDotNet.Models.Parameters.ParameterReadiness.Materialized
                : AiDotNet.Models.Parameters.ParameterReadiness.ShapeResolvedUnmaterialized;
        return new[]
        {
            new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                "$", AiDotNet.Models.Parameters.ParameterSlotRole.Trainable, readiness, total,
                materializedParameterCount: System.Math.Min(materialized, total))
        };
    }
}

/// <summary>Helpers the control modules share.</summary>
internal static class ControlResiduals
{
    /// <summary>
    /// The control-image encoder of the ControlNet reference implementation (cldm.py <c>input_hint_block</c>): 3x3
    /// convolutions of these widths with SiLU, three of them stride 2, so a control image eight times the latent's
    /// size lands on the latent grid.
    /// </summary>
    internal static readonly (int Width, int Stride)[] HintStages =
    {
        (16, 1), (16, 1), (32, 2), (32, 1), (96, 2), (96, 1), (256, 2),
    };

    /// <summary>
    /// The control image as the hint encoder reads it: [batch, hintChannels, height, width]. A single-channel map (an
    /// edge, depth or scribble map) given to a 3-channel encoder is repeated over the three channels, as diffusers'
    /// image processor converts a grayscale control image to RGB.
    /// </summary>
    internal static Tensor<T> AsHintImage<T>(Tensor<T> controlImage, int hintChannels)
    {
        if (controlImage is null) throw new ArgumentNullException(nameof(controlImage));
        if (controlImage.Shape.Length == 4 && controlImage.Shape[1] == hintChannels) return controlImage;
        if (controlImage.Shape.Length == 4 && controlImage.Shape[1] == 1 && hintChannels > 1)
        {
            var s = controlImage.Shape;
            return AiDotNetEngine.Current.TensorBroadcastTo(controlImage, new[] { s[0], hintChannels, s[2], s[3] });
        }
        throw new ArgumentException(
            $"The control image must be [batch, {hintChannels}, height, width] (or single-channel); got [{string.Join(", ", controlImage.Shape)}].",
            nameof(controlImage));
    }

    /// <summary>Builds the hint stages for a control image of <paramref name="hintChannels"/> channels.</summary>
    /// <returns>The convolutions and the width of the last one.</returns>
    internal static (List<ConvolutionalLayer<T>> Layers, int Width) HintEncoder<T>(int hintChannels)
    {
        var layers = new List<ConvolutionalLayer<T>>();
        int channels = hintChannels;
        foreach (var (width, stride) in HintStages)
        {
            layers.Add(Convolution<T>(channels, width, 3, stride, silu: true));
            channels = width;
        }
        return (layers, channels);
    }

    /// <summary>A lazily initialized convolution with "same" padding.</summary>
    internal static ConvolutionalLayer<T> Convolution<T>(int inputChannels, int outputChannels, int kernelSize, int stride, bool silu) =>
        ConvolutionalLayer<T>.WithInputDepth(
            inputChannels, outputChannels, kernelSize, stride: stride, padding: kernelSize / 2,
            activationFunction: silu ? new SiLUActivation<T>() : new IdentityActivation<T>(),
            initializationStrategy: InitializationStrategies<T>.Lazy);

    /// <summary>A convolution whose weights and bias start at zero (a ControlNet "zero convolution").</summary>
    internal static ConvolutionalLayer<T> ZeroConvolution<T>(int inputChannels, int outputChannels, int kernelSize) =>
        ConvolutionalLayer<T>.WithInputDepth(
            inputChannels, outputChannels, kernelSize, stride: 1, padding: kernelSize / 2,
            activationFunction: new IdentityActivation<T>(),
            initializationStrategy: InitializationStrategies<T>.Zero);

    /// <summary>
    /// A linear layer whose weights and bias start at zero, allocated on first use (so a foundation-scale ControlNet
    /// does not allocate its zero layers at construction).
    /// </summary>
    internal static DenseLayer<T> ZeroLinear<T>(int inputSize, int outputSize)
    {
        var layer = new DenseLayer<T>(outputSize, (IActivationFunction<T>?)null, InitializationStrategies<T>.Zero);
        layer.ResolveShapesOnly(new[] { inputSize });
        return layer;
    }

    /// <summary>Applies a linear layer to every token of [batch, tokens, features].</summary>
    internal static Tensor<T> PerToken<T>(DenseLayer<T> layer, Tensor<T> tokens)
    {
        var engine = AiDotNetEngine.Current;
        int batch = tokens.Shape[0], count = tokens.Shape[1], features = tokens.Shape[2];
        var rows = engine.Reshape(tokens, new[] { batch * count, features });
        var output = layer.Forward(rows);
        return engine.Reshape(output, new[] { batch, count, output.Shape[1] });
    }

    /// <summary>Scales a residual by a conditioning strength (unchanged at strength 1).</summary>
    internal static Tensor<T> Scale<T>(Tensor<T> residual, double strength)
    {
        if (Math.Abs(strength - 1.0) <= 1e-12) return residual;
        return AiDotNetEngine.Current.TensorMultiplyScalar(residual, MathHelper.GetNumericOperations<T>().FromDouble(strength));
    }

    /// <summary>Scales every residual by a conditioning strength.</summary>
    internal static List<Tensor<T>> Scale<T>(List<Tensor<T>> residuals, double strength)
    {
        for (int i = 0; i < residuals.Count; i++) residuals[i] = Scale(residuals[i], strength);
        return residuals;
    }

    /// <summary>
    /// Runs <paramref name="forward"/> with <paramref name="layers"/> in eval mode, as the U-Net's own
    /// <c>PredictNoise</c> runs its layers for inference, and restores training mode after. Under a gradient tape
    /// (training) or shape inference the layers keep their mode.
    /// </summary>
    internal static TResult InInferenceMode<T, TResult>(IEnumerable<ILayer<T>> layers, Func<TResult> forward)
    {
        bool eval = !LayerBase<T>.IsInferringShapes
            && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>();
        if (!eval) return forward();

        var held = layers.ToList();
        foreach (var layer in held) layer.SetTrainingMode(false);
        try
        {
            return forward();
        }
        finally
        {
            foreach (var layer in held) layer.SetTrainingMode(true);
        }
    }

    /// <summary>Copies the source layers' weights into the copies, materializing both.</summary>
    internal static void CopyLayers<T>(IEnumerable<(ILayer<T> Source, ILayer<T> Copy)> pairs)
    {
        foreach (var (source, copy) in pairs)
        {
            if (copy is LayerBase<T> target) target.MaterializeParameters();
            if (source is LayerBase<T> from) from.MaterializeParameters();
            AiDotNet.Models.Parameters.ParameterTransfer.CopyLayer(source, copy);
        }
    }
}
