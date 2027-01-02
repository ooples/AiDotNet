using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Denoising;

/// <summary>
/// BSVD bidirectional streaming video denoising with real-time buffers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "BSVD: Bidirectional Streaming Video Denoising" (Qi et al., ACM MM 2022)</item>
/// </list></para>
/// <para><b>For Beginners:</b> BSVD (Blind Spot Video Denoising) removes noise from video without needing clean reference frames. It uses a blind-spot network that learns denoising patterns directly from noisy video data.</para>
/// <para>
/// BSVD enables real-time video denoising through bidirectional streaming with efficient
/// buffer management. It processes video in forward and backward passes, maintaining compact
/// latent buffers for constant-memory operation regardless of video length.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a BSVD model for real-time bidirectional video denoising
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new BSVDOptions();
/// var bsvd = new BSVD&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var bsvdOnnx = new BSVD&lt;double&gt;(architecture, "bsvd_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Real-time Streaming Video Denoising with Bidirectional Buffers",
    "https://arxiv.org/abs/2207.06937",
    Year = 2022,
    Authors = "Chenyang Qi, Junming Chen, Xin Yang, Qifeng Chen")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 16,
                Source = "Qi et al. 2022, Appendix A.5: Adam at an initial learning rate of 1e-3, "
                        + "optimized for 700,000 iterations with clips at a batch size of 16.")]
public partial class BSVD<T> : VideoDenoisingBase<T>
{
    private readonly BSVDOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a BSVD model for ONNX inference.
    /// </summary>
    public BSVD(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        BSVDOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new BSVDOptions();
        Options = _options;
        _useNativeMode = false;
        IsBlindDenoising = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a BSVD model for native training and inference.
    /// </summary>
    public BSVD(
        NeuralNetworkArchitecture<T> architecture,
        BSVDOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new BSVDOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    // Optimizer settings taken from the reference implementation's training config
                    // (ChenyangQiQi/BSVD, options/train/bsvd_c64_unblind.yml), not guessed:
                    //   optim_g: Adam, lr 1e-3, betas [0.9, 0.99], weight_decay 0
                    //   use_grad_clip: 5
                    // beta2 = 0.99 rather than the 0.999 default adapts the second moment about ten
                    // times faster, which materially shortens Adam's early-step overshoot; combined
                    // with the grad-norm bound it is what keeps the first iterations well-behaved.
                    Beta1 = _options.AdamBeta1,
                    Beta2 = _options.AdamBeta2,
                    Epsilon = 1e-8,
                    UseAdaptiveLearningRate = false,
                    UseAdaptiveBetas = false,
                    UseAMSGrad = false,
                    EnableGradientClipping = true,
                    MaxGradientNorm = _options.GradientClipNorm
                }));
        IsBlindDenoising = true;
        InitializeLayers();
    }

    /// <inheritdoc/>
    public override Tensor<T> Denoise(Tensor<T> noisyFrames)
    {
        ThrowIfDisposed();
        if (noisyFrames.Rank == 5)
        {
            int batch = noisyFrames.Shape[0];
            int t = noisyFrames.Shape[1], c = noisyFrames.Shape[2], h = noisyFrames.Shape[3], w = noisyFrames.Shape[4];
            var clips = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
            {
                var clip = Engine.Reshape(
                    Engine.TensorSlice(noisyFrames, new[] { b, 0, 0, 0, 0 }, new[] { 1, t, c, h, w }),
                    new[] { t, c, h, w });
                var clipOut = PostprocessOutput(IsOnnxMode ? RunOnnxInference(PreprocessFrames(clip)) : Forward(PreprocessFrames(clip)));
                clips[b] = Engine.Reshape(clipOut, new[] { 1, clipOut.Shape[0], clipOut.Shape[1], clipOut.Shape[2], clipOut.Shape[3] });
            }
            return Engine.TensorConcatenate(clips, 0);
        }

        var preprocessed = PreprocessFrames(noisyFrames);
        var output = IsOnnxMode ? RunOnnxInference(preprocessed) : Forward(preprocessed);
        return PostprocessOutput(output);
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            int ch = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            int h = Architecture.InputHeight > 0 ? Architecture.InputHeight : 128;
            int w = Architecture.InputWidth > 0 ? Architecture.InputWidth : 128;
            int features = ScaleFeaturesForVariant(_options.NumFeatures, _options.Variant);
            int bottleneckChannels = MathHelper.Clamp(Math.Max(8, _options.BufferDim) + Math.Max(1, _options.NumLevels) * 2, 8, 256);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateDefaultBSVDLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w,
                    numFeatures: features,
                    numUNetStages: _options.NumUNetStages,
                    shiftedChannelRatio: _options.ShiftedChannelRatio),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: Math.Max(1, _options.NumRecurrentBlocks)));
        }
    }

    /// <summary>
    /// Route the generic inspection path (used by
    /// <see cref="AiDotNet.NeuralNetworks.NeuralNetworkBase{T}.GetNamedLayerActivations"/>
    /// and test harnesses) through the same preprocessing that
    /// <see cref="Denoise"/> applies, so the inspected activations are the ones
    /// a prediction computes from normalized frames.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var preprocessed = PreprocessFrames(input);
        return base.GetNamedLayerActivations(preprocessed);
    }

    /// <summary>
    /// Normalizes the frames as <see cref="Denoise"/> does, then runs the layers on the tape.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var preprocessed = PreprocessFrames(FlattenClipBatchIfRank5(input));
        var modelOutput = ForwardPreprocessedForTraining(preprocessed);

        // Keep the public output contract during tape-based training as well
        // as inference. Engine.Interpolate participates in the active
        // computation tape, unlike a manually populated output tensor, so
        // gradients still flow through the decoder when its native output is
        // a few pixels short of the requested frame size.
        var restored = RestoreSpatialResolution(modelOutput);

        // A batch of clips [B, T, C, H, W] ran as B*T frames; hand it back as clips, the shape Denoise returns and the
        // training target has. Returned flat, the loss compared [B*T, C, H, W] with [B, T, C, H, W] and refused.
        return input.Rank == 5 && restored.Rank == 4 && restored.Shape[0] == input.Shape[0] * input.Shape[1]
            ? Engine.Reshape(restored, new[] { input.Shape[0], input.Shape[1], restored.Shape[1], restored.Shape[2], restored.Shape[3] })
            : restored;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames)
    {
        // The frames stay on their own axis: the convolutions run per frame, the temporal shifts mix neighboring frames,
        // and each input frame comes back denoised. Folding them into channels left the shifts one frame to work on and
        // returned a single frame for the whole clip.
        return NormalizeFrames(rawFrames);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        var denormalized = DenormalizeFrames(modelOutput);
        return RestoreSpatialResolution(denormalized);
    }

    /// <inheritdoc/>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _optimizer ?? base.GetOrCreateBaseOptimizer();

    private Tensor<T> RestoreSpatialResolution(Tensor<T> output)
    {
        int targetHeight = Architecture.InputHeight;
        int targetWidth = Architecture.InputWidth;

        // The shared native video-denoising decoder can be a few pixels short
        // after its stride-2 convolution/deconvolution path (for example,
        // 32x32 becomes 29x29). BSVD's public contract returns a denoised
        // frame at the source resolution, so restore that resolution here.
        if (output.Shape.Length != 4
            || targetHeight <= 0
            || targetWidth <= 0
            || (output.Shape[2] == targetHeight && output.Shape[3] == targetWidth))
        {
            return output;
        }

        return Engine.Interpolate(
            output,
            [targetHeight, targetWidth],
            InterpolateMode.Bilinear,
            alignCorners: false);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "BSVD" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumRecurrentBlocks", _options.NumRecurrentBlocks },
                { "BufferDim", _options.BufferDim },
                { "NumLevels", _options.NumLevels }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(BSVD<T>));
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
