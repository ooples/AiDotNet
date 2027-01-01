using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Video;

/// <summary>
/// Base class for video-focused neural networks that can operate in both ONNX inference and native training modes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This class extends <see cref="NeuralNetworkBase{T}"/> to provide video-specific functionality
/// while maintaining full integration with the AiDotNet neural network infrastructure.
/// </para>
/// <para>
/// <b>For Beginners:</b> Video neural networks process sequences of image frames to perform
/// tasks like super-resolution, frame interpolation, optical flow estimation, denoising,
/// stabilization, and inpainting. This base class provides:
///
/// - Support for pre-trained ONNX models (fast inference with existing models)
/// - Full training capability from scratch (like other neural networks)
/// - Frame preprocessing utilities (normalization, patch extraction)
/// - Temporal context handling (multi-frame processing)
///
/// You can use derived classes in two ways:
/// 1. Load a pre-trained ONNX model for quick inference
/// 2. Build and train a new model from scratch
/// </para>
/// </remarks>
public abstract partial class VideoNeuralNetworkBase<T> : NeuralNetworkBase<T>
{
    /// <summary>
    /// Gets or sets the expected frame height for this model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Input frames should be resized to match this height if different.
    /// Common values: 64, 128, 256, 480, 720.
    /// </para>
    /// </remarks>
    public int FrameHeight { get; protected set; } = 256;

    /// <summary>
    /// Gets or sets the expected frame width for this model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Input frames should be resized to match this width if different.
    /// Common values: 64, 128, 256, 640, 1280.
    /// </para>
    /// </remarks>
    public int FrameWidth { get; protected set; } = 256;

    /// <summary>
    /// Gets or sets the number of color channels expected by this model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Common values: 3 (RGB), 1 (grayscale), 4 (RGBA).
    /// </para>
    /// </remarks>
    public int NumChannels { get; protected set; } = 3;

    /// <summary>
    /// Gets or sets the number of frames this model processes at once.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Models process this many frames as temporal context.
    /// Common values: 2 (pair-based), 5-7 (local window), 16+ (full sequence).
    /// </para>
    /// </remarks>
    public int NumFrames { get; protected set; } = 16;

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        IsOnnxMode ? OnnxTrainingUnavailableReason : base.TrainingUnavailableReason;

    /// <inheritdoc/>
    private protected override double OwnMaxGradNorm =>
        GetOptions() is ModelHyperparameterOptions { MaxGradNormWasSet: true, MaxGradNorm: var configured }
            ? configured
            : base.OwnMaxGradNorm;

    /// <summary>
    /// Gets whether this model is running in ONNX inference mode.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When true, the model uses pre-trained ONNX weights for inference.
    /// When false, the model uses native layers and can be trained.
    /// </para>
    /// </remarks>
    public bool IsOnnxMode => OnnxEncoder is not null || OnnxDecoder is not null || OnnxModel is not null;

    /// <summary>
    /// Gets or sets the ONNX encoder model (for encoder-decoder architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxEncoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX decoder model (for encoder-decoder architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxDecoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX model (for single-model architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxModel { get; set; }

    /// <summary>
    /// Initializes a new instance of the VideoNeuralNetworkBase class with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="lossFunction">The loss function to use. If null, a default MSE loss is used.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for gradient clipping.</param>
    protected VideoNeuralNetworkBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm)
    {
    }

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// In ONNX mode, training is not supported - the model is inference-only.
    /// In native mode, training is fully supported.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => !IsOnnxMode;

    /// <summary>
    /// Preprocesses raw video frames for model input.
    /// </summary>
    /// <param name="rawFrames">Raw video frames tensor [numFrames, channels, height, width].</param>
    /// <returns>Preprocessed frames suitable for model input.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Raw video frames have pixel values from 0-255.
    /// Neural networks typically work better with normalized values (e.g., 0-1 or -1 to 1).
    /// This method converts raw frames into the format the model expects.
    /// </para>
    /// </remarks>
    protected abstract Tensor<T> PreprocessFrames(Tensor<T> rawFrames);

    /// <summary>
    /// Postprocesses model output into the final result format.
    /// </summary>
    /// <param name="modelOutput">Raw output from the model.</param>
    /// <returns>Postprocessed output in the expected format.</returns>
    protected abstract Tensor<T> PostprocessOutput(Tensor<T> modelOutput);

    /// <summary>
    /// Puts the caller's training target on the scale <c>ForwardForTraining</c> predicts on. A model that divides its
    /// frames by 255 for the network must divide the target too: a bounded output never reaches a 0-255 target, so its
    /// loss stays flat.
    /// </summary>
    private protected virtual Tensor<T> PrepareTrainingTarget(Tensor<T> target) => target;

    /// <inheritdoc />
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        var pair = base.PrepareTrainingPair(input, target, draw);
        return pair.Target is null ? pair : PrepareTrainingFrames(pair.Input, pair.Target);
    }

    /// <summary>
    /// Puts the frames and the target of one training step on their scales. Override it when both must share a pixel
    /// scale that is read from the data.
    /// </summary>
    private protected virtual (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingFrames(Tensor<T> input, Tensor<T> target)
        => (input, PrepareTrainingTarget(target));

    /// <summary>
    /// Flattens a batched clip tensor <c>[B, T, C, H, W]</c> (rank 5) into a 4D frame batch
    /// <c>[B * T, C, H, W]</c> for 4D frame-level video base classes (inpainting, denoising, stabilization).
    /// </summary>
    private protected Tensor<T> FlattenClipBatchIfRank5(Tensor<T> frames)
        => frames.Rank == 5
            ? Engine.Reshape(frames, new[] { frames.Shape[0] * frames.Shape[1], frames.Shape[2], frames.Shape[3], frames.Shape[4] })
            : frames;

    /// <summary>
    /// Runs inference using ONNX model(s).
    /// </summary>
    /// <param name="input">Preprocessed input tensor.</param>
    /// <returns>Model output tensor.</returns>
    /// <remarks>
    /// <para>
    /// Override this method to implement ONNX-specific inference logic
    /// for models with complex encoder-decoder or multi-model architectures.
    /// </para>
    /// </remarks>
    protected virtual Tensor<T> RunOnnxInference(Tensor<T> input)
    {
        if (OnnxModel is not null)
        {
            return OnnxModel.Run(input);
        }

        if (OnnxEncoder is not null)
        {
            var encoded = OnnxEncoder.Run(input);
            if (OnnxDecoder is not null)
            {
                return OnnxDecoder.Run(encoded);
            }
            return encoded;
        }

        throw new InvalidOperationException("No ONNX model is loaded.");
    }

    private Tensor<T> PostProcessBatchedClips(Tensor<T> flatInput, Tensor<T> flatOutput, int batch, int frames)
    {
        if (batch <= 1)
            return PostProcessForward(flatInput, flatOutput);

        var clipOutputs = new Tensor<T>[batch];
        for (int i = 0; i < batch; i++)
        {
            var clipIn = Engine.TensorNarrow(flatInput, 0, i * frames, frames);
            var clipOut = Engine.TensorNarrow(flatOutput, 0, i * frames, frames);
            clipOutputs[i] = PostProcessForward(clipIn, clipOut);
        }
        return Engine.TensorConcatenate(clipOutputs, 0);
    }

    /// <summary>
    /// Performs a forward pass through the native neural network layers.
    /// </summary>
    /// <param name="input">Preprocessed input tensor.</param>
    /// <returns>Model output tensor.</returns>
    /// <summary>
    /// When true, rank-5 batched clip tensors <c>[B, T, C, H, W]</c> are folded to <c>[B * T, C, H, W]</c>
    /// before running 2D convolutional layers and reshaped back to <c>[B, T, outC, outH, outW]</c>.
    /// </summary>
    private protected virtual bool FoldsFiveDimClipsToFourDim => false;

    /// <inheritdoc />
    protected virtual Tensor<T> Forward(Tensor<T> input)
    {
        bool isConvFiveDim = input.Rank == 5 && Layers.Count > 0 && Layers[0] is AiDotNet.NeuralNetworks.Layers.ConvolutionalLayer<T>;
        bool folded = (FoldsFiveDimClipsToFourDim || isConvFiveDim) && input.Rank == 5;
        if (folded)
        {
            int b = input.Shape[0];
            int t = input.Shape[1];
            var flat = Engine.Reshape(input, new[] { b * t, input.Shape[2], input.Shape[3], input.Shape[4] });
            Tensor<T> flatOut = flat;
            foreach (var layer in Layers)
            {
                flatOut = layer.Forward(flatOut);
            }
            if (isConvFiveDim)
            {
                flatOut = PostProcessBatchedClips(flat, flatOut, b, t);
            }
            Tensor<T> unflattened = flatOut.Rank == 4 && flatOut.Shape[0] == b * t
                ? Engine.Reshape(flatOut, new[] { b, t, flatOut.Shape[1], flatOut.Shape[2], flatOut.Shape[3] })
                : flatOut;
            return isConvFiveDim ? unflattened : PostProcessForward(input, unflattened);
        }

        Tensor<T> output = input;
        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }
        return PostProcessForward(input, output);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        bool isConvFiveDim = input.Rank == 5 && Layers.Count > 0 && Layers[0] is AiDotNet.NeuralNetworks.Layers.ConvolutionalLayer<T>;
        bool folded = (FoldsFiveDimClipsToFourDim || isConvFiveDim) && input.Rank == 5;
        if (folded)
        {
            int b = input.Shape[0];
            int t = input.Shape[1];
            var flat = Engine.Reshape(input, new[] { b * t, input.Shape[2], input.Shape[3], input.Shape[4] });
            var flatOut = base.ForwardForTraining(flat);
            if (isConvFiveDim)
            {
                flatOut = PostProcessBatchedClips(flat, flatOut, b, t);
            }
            var unflattened = flatOut.Rank == 4 && flatOut.Shape[0] == b * t
                ? Engine.Reshape(flatOut, new[] { b, t, flatOut.Shape[1], flatOut.Shape[2], flatOut.Shape[3] })
                : flatOut;
            return isConvFiveDim ? unflattened : PostProcessForward(input, unflattened);
        }

        var output = base.ForwardForTraining(input);
        return PostProcessForward(input, output);
    }

    /// <summary>
    /// Internal hook for derived video models to apply option-driven post-forward refinement
    /// (such as temporal window smoothing or classifier-free guidance)
    /// without altering the public API surface.
    /// </summary>
    private protected virtual Tensor<T> PostProcessForward(Tensor<T> input, Tensor<T> output) => output;

    /// <summary>
    /// Runs deterministic DDIM reverse-diffusion denoising steps over a linear beta schedule
    /// using the model's own layer stack, with optional momentum accumulation across steps.
    /// </summary>
    private protected Tensor<T> ApplyDiffusionStepSchedule(
        Tensor<T> input,
        Tensor<T> output,
        int numDiffusionSteps,
        double momentumCoefficient = 0.0)
    {
        int steps = Math.Max(1, numDiffusionSteps);
        if (output.Rank < 2 || (steps == 1 && Math.Abs(momentumCoefficient) < 1e-12))
            return output;

        // Deterministic DDIM reverse schedule (linear beta in [1e-4, 0.02], Song et al. 2020 Eq. 12).
        // Step 0 uses the already-evaluated network prediction 'output'; subsequent steps re-evaluate
        // the denoiser on the updated latent when input/output shapes match.
        const double betaStart = 1e-4;
        const double betaEnd = 0.02;
        var alphasCumprod = new double[steps];
        double cumprod = 1.0;
        for (int s = 0; s < steps; s++)
        {
            double frac = steps > 1 ? (double)s / (steps - 1) : 0.0;
            double beta = betaStart + frac * (betaEnd - betaStart);
            cumprod *= (1.0 - beta);
            alphasCumprod[s] = cumprod;
        }

        // Precompute scalar schedule coefficients outside the loop (avoids per-step NumOps conversions).
        var coeffDoubles = new double[steps * 4];
        for (int step = 0; step < steps; step++)
        {
            int tIdx = steps - 1 - step;
            double alphaT = alphasCumprod[tIdx];
            double alphaPrev = tIdx > 0 ? alphasCumprod[tIdx - 1] : 1.0;
            int offset = step * 4;
            coeffDoubles[offset] = Math.Sqrt(Math.Max(1e-12, 1.0 - alphaT));
            coeffDoubles[offset + 1] = 1.0 / Math.Max(1e-6, Math.Sqrt(alphaT));
            coeffDoubles[offset + 2] = Math.Sqrt(alphaPrev);
            coeffDoubles[offset + 3] = Math.Sqrt(Math.Max(0.0, 1.0 - alphaPrev));
        }
        T[] coeffs = ConversionsHelper.FromDoubles<T>(coeffDoubles);

        bool canIterateDenoiser = input._shape.SequenceEqual(output._shape);
        double clampedMomentum = MathHelper.Clamp(momentumCoefficient, -0.95, 0.95);
        bool useMomentum = Math.Abs(clampedMomentum) >= 1e-12;
        T momentumT = NumOps.FromDouble(clampedMomentum);
        T oneMinusMomentumT = NumOps.FromDouble(1.0 - clampedMomentum);
        Tensor<T> xt = canIterateDenoiser ? input : output;
        Tensor<T>? velocity = null;

        for (int step = 0; step < steps; step++)
        {
            int tIdx = steps - 1 - step;
            int offset = step * 4;

            Tensor<T> eps = step == 0
                ? output
                : (canIterateDenoiser ? ForwardLayersOnly(xt) : output);

            if (useMomentum)
            {
                velocity = velocity is null
                    ? eps
                    : Engine.TensorAdd(
                        Engine.TensorMultiplyScalar(velocity, momentumT),
                        Engine.TensorMultiplyScalar(eps, oneMinusMomentumT));
                eps = velocity;
            }

            // x0_pred = (x_t - sqrt(1 - alpha_t) * eps) / sqrt(alpha_t)
            var x0Pred = Engine.TensorMultiplyScalar(
                Engine.TensorSubtract(xt, Engine.TensorMultiplyScalar(eps, coeffs[offset])),
                coeffs[offset + 1]);

            // x_{t-1} = sqrt(alpha_{t-1}) * x0_pred + sqrt(1 - alpha_{t-1}) * eps
            xt = tIdx > 0
                ? Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(x0Pred, coeffs[offset + 2]),
                    Engine.TensorMultiplyScalar(eps, coeffs[offset + 3]))
                : x0Pred;
        }

        return xt;
    }

    /// <summary>
    /// Runs the base layer stack without invoking <see cref="PostProcessForward"/>.
    /// </summary>
    private protected Tensor<T> ForwardLayersOnly(Tensor<T> input)
    {
        Tensor<T> output = input;
        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }
        return output;
    }

    /// <summary>
    /// Gets the default loss function for this model.
    /// </summary>
    public override ILossFunction<T> DefaultLossFunction => LossFunction;

    /// <summary>
    /// Normalizes frame pixel values from [0, 255] to [0, 1].
    /// </summary>
    /// <param name="frames">Raw frames tensor.</param>
    /// <returns>Normalized frames tensor.</returns>
    protected Tensor<T> NormalizeFrames(Tensor<T> frames)
    {
        return Engine.TensorDivideScalar(frames, NumOps.FromDouble(255.0));
    }

    /// <summary>[0, 255] pixels on the [-1, 1] scale of the Stable Diffusion networks.</summary>
    private protected Tensor<T> ToSignedFrames(Tensor<T> frames)
        => Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(frames, NumOps.FromDouble(2.0 / 255.0)), NumOps.FromDouble(-1.0));

    /// <summary>The inverse of <see cref="ToSignedFrames"/>, clamped to [0, 255].</summary>
    private protected Tensor<T> FromSignedFrames(Tensor<T> frames)
        => Engine.TensorClamp(
            Engine.TensorMultiplyScalar(Engine.TensorAddScalar(frames, NumOps.One), NumOps.FromDouble(127.5)),
            NumOps.Zero, NumOps.FromDouble(255.0));

    /// <summary>
    /// Denormalizes frame values from [0, 1] back to [0, 255].
    /// </summary>
    /// <param name="frames">Normalized frames tensor.</param>
    /// <returns>Denormalized frames tensor with values clipped to [0, 255].</returns>
    protected Tensor<T> DenormalizeFrames(Tensor<T> frames)
    {
        var scaled = Engine.TensorMultiplyScalar(frames, NumOps.FromDouble(255.0));
        return Engine.TensorClamp(scaled, NumOps.Zero, NumOps.FromDouble(255.0));
    }

    /// <summary>
    /// Extracts a single frame from a multi-frame tensor.
    /// </summary>
    /// <param name="frames">Multi-frame tensor [numFrames, channels, height, width].</param>
    /// <param name="frameIndex">Index of the frame to extract.</param>
    /// <returns>Single frame tensor [channels, height, width].</returns>
    protected Tensor<T> ExtractFrame(Tensor<T> frames, int frameIndex)
    {
        if (frameIndex < 0 || frameIndex >= frames.Shape[0])
            throw new ArgumentOutOfRangeException(nameof(frameIndex), $"Frame index {frameIndex} is out of range [0, {frames.Shape[0]}).");

        int channels = frames.Shape[1];
        int height = frames.Shape[2];
        int width = frames.Shape[3];

        return Engine.Reshape(Engine.TensorNarrow(frames, 0, frameIndex, 1), [channels, height, width]);
    }

    /// <summary>
    /// Stores a single frame into a multi-frame tensor.
    /// </summary>
    /// <param name="output">Target multi-frame tensor [numFrames, channels, height, width].</param>
    /// <param name="frame">Single frame tensor [channels, height, width].</param>
    /// <param name="frameIndex">Index where the frame should be stored.</param>
    protected void StoreFrame(Tensor<T> output, Tensor<T> frame, int frameIndex)
    {
        if (frameIndex < 0 || frameIndex >= output.Shape[0])
            throw new ArgumentOutOfRangeException(nameof(frameIndex), $"Frame index {frameIndex} is out of range [0, {output.Shape[0]}).");

        int channels = output.Shape[1];
        int height = output.Shape[2];
        int width = output.Shape[3];
        int frameSize = channels * height * width;
        int dstOffset = frameIndex * frameSize;

        frame.Data.Span.Slice(0, frameSize).CopyTo(output.Data.Span.Slice(dstOffset, frameSize));
    }

    /// <summary>
    /// Warps a feature map using optical flow via bilinear interpolation.
    /// </summary>
    /// <param name="feature">Feature tensor [channels, height, width] or [batch, channels, height, width].</param>
    /// <param name="flow">Optical flow tensor [2, height, width] (dx, dy).</param>
    /// <returns>Warped feature tensor with the same shape as input.</returns>
    protected Tensor<T> WarpFeature(Tensor<T> feature, Tensor<T> flow)
        => WarpByFlow(feature, flow, GridSamplePadding.Border);

    /// <summary>
    /// Backward-warps a feature map by a pixel-unit flow with bilinear sampling at <c>(w + dx, h + dy)</c>,
    /// grid_sample(align_corners=True) with the given out-of-image <paramref name="padding"/>.
    /// </summary>
    /// <param name="feature">Feature tensor [channels, height, width] or [batch, channels, height, width].</param>
    /// <param name="flow">Flow whose first batch x 2 planes are dx then dy.</param>
    /// <param name="padding">Border clamps samples to the edge pixels; Zeros treats outside pixels as zero.</param>
    private protected Tensor<T> WarpByFlow(Tensor<T> feature, Tensor<T> flow, GridSamplePadding padding)
    {
        bool hasBatch = feature.Rank == 4;
        int batch = hasBatch ? feature.Shape[0] : 1;
        int channels = hasBatch ? feature.Shape[1] : feature.Shape[0];
        int height = hasBatch ? feature.Shape[2] : feature.Shape[1];
        int width = hasBatch ? feature.Shape[3] : feature.Shape[2];

        int pixels = height * width;

        // Check the layout before it is flattened: an element count alone let a [1,2,3,2] flow warp a [1,1,2,3]
        // feature by reading its values in the wrong spatial order.
        int flowRank = flow.Rank;
        if (flowRank < 3 || flowRank > 4
            || flow.Shape[flowRank - 3] != 2
            || flow.Shape[flowRank - 2] != height || flow.Shape[flowRank - 1] != width
            || (flowRank == 4 ? flow.Shape[0] : 1) < batch)
        {
            throw new ArgumentException(
                $"A flow shaped [{string.Join(", ", flow.Shape.ToArray())}] does not warp a feature with {batch} " +
                $"sample(s) of {height}x{width}; expected [{batch}, 2, {height}, {width}] (or [2, {height}, {width}]).",
                nameof(flow));
        }

        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && feature is not SparseTensor<T> && feature.IsContiguous && !feature.HasPendingGpuData
            && flow is not SparseTensor<T> && flow.IsContiguous && !flow.HasPendingGpuData
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            && (padding == GridSamplePadding.Border || padding == GridSamplePadding.Zeros))
        {
            var outShape = hasBatch
                ? new[] { batch, channels, height, width }
                : new[] { channels, height, width };
            var result = new Tensor<T>(outShape);
            if (batch == 0 || channels == 0 || height == 0 || width == 0)
                return result;

            bool borderPad = padding == GridSamplePadding.Border;
            int maxX = width - 1;
            int maxY = height - 1;

            if (typeof(T) == typeof(float))
            {
                ref float featRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(feature.AsSpan()));
                ref float flowRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(flow.AsSpan()));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int b = 0; b < batch; b++)
                {
                    int flowDxBase = b * 2 * pixels;
                    int flowDyBase = flowDxBase + pixels;
                    int featBatchBase = b * channels * pixels;

                    for (int y = 0; y < height; y++)
                    {
                        int rowOff = y * width;
                        for (int x = 0; x < width; x++)
                        {
                            int pix = rowOff + x;
                            float sx = width > 1 ? x + Unsafe.Add(ref flowRef, flowDxBase + pix) : 0f;
                            float sy = height > 1 ? y + Unsafe.Add(ref flowRef, flowDyBase + pix) : 0f;

                            if (borderPad)
                            {
                                if (!(sx >= 0f)) sx = 0f;
                                else if (sx > maxX) sx = maxX;
                                if (!(sy >= 0f)) sy = 0f;
                                else if (sy > maxY) sy = maxY;

                                int x0 = (int)Math.Floor(sx);
                                int y0 = (int)Math.Floor(sy);
                                int x1 = x0 < maxX ? x0 + 1 : maxX;
                                int y1 = y0 < maxY ? y0 + 1 : maxY;
                                float wx = sx - x0;
                                float wy = sy - y0;
                                float w00 = (1f - wy) * (1f - wx);
                                float w01 = (1f - wy) * wx;
                                float w10 = wy * (1f - wx);
                                float w11 = wy * wx;

                                int r0 = y0 * width;
                                int r1 = y1 * width;
                                int idx00 = r0 + x0;
                                int idx01 = r0 + x1;
                                int idx10 = r1 + x0;
                                int idx11 = r1 + x1;

                                for (int c = 0; c < channels; c++)
                                {
                                    int cBase = featBatchBase + c * pixels;
                                    Unsafe.Add(ref dstRef, cBase + pix) =
                                        w00 * Unsafe.Add(ref featRef, cBase + idx00) +
                                        w01 * Unsafe.Add(ref featRef, cBase + idx01) +
                                        w10 * Unsafe.Add(ref featRef, cBase + idx10) +
                                        w11 * Unsafe.Add(ref featRef, cBase + idx11);
                                }
                            }
                            else
                            {
                                int x0 = (int)Math.Floor(sx);
                                int y0 = (int)Math.Floor(sy);
                                int x1 = x0 + 1;
                                int y1 = y0 + 1;
                                float wx = sx - x0;
                                float wy = sy - y0;
                                float w00 = (1f - wy) * (1f - wx);
                                float w01 = (1f - wy) * wx;
                                float w10 = wy * (1f - wx);
                                float w11 = wy * wx;

                                bool inX0 = (uint)x0 < (uint)width;
                                bool inX1 = (uint)x1 < (uint)width;
                                bool inY0 = (uint)y0 < (uint)height;
                                bool inY1 = (uint)y1 < (uint)height;

                                int r0 = y0 * width;
                                int r1 = y1 * width;

                                for (int c = 0; c < channels; c++)
                                {
                                    int cBase = featBatchBase + c * pixels;
                                    float acc = 0f;
                                    if (inY0 && inX0) acc += w00 * Unsafe.Add(ref featRef, cBase + r0 + x0);
                                    if (inY0 && inX1) acc += w01 * Unsafe.Add(ref featRef, cBase + r0 + x1);
                                    if (inY1 && inX0) acc += w10 * Unsafe.Add(ref featRef, cBase + r1 + x0);
                                    if (inY1 && inX1) acc += w11 * Unsafe.Add(ref featRef, cBase + r1 + x1);
                                    Unsafe.Add(ref dstRef, cBase + pix) = acc;
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                ref double featRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(feature.AsSpan()));
                ref double flowRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(flow.AsSpan()));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int b = 0; b < batch; b++)
                {
                    int flowDxBase = b * 2 * pixels;
                    int flowDyBase = flowDxBase + pixels;
                    int featBatchBase = b * channels * pixels;

                    for (int y = 0; y < height; y++)
                    {
                        int rowOff = y * width;
                        for (int x = 0; x < width; x++)
                        {
                            int pix = rowOff + x;
                            double sx = width > 1 ? x + Unsafe.Add(ref flowRef, flowDxBase + pix) : 0.0;
                            double sy = height > 1 ? y + Unsafe.Add(ref flowRef, flowDyBase + pix) : 0.0;

                            if (borderPad)
                            {
                                if (!(sx >= 0.0)) sx = 0.0;
                                else if (sx > maxX) sx = maxX;
                                if (!(sy >= 0.0)) sy = 0.0;
                                else if (sy > maxY) sy = maxY;

                                int x0 = (int)Math.Floor(sx);
                                int y0 = (int)Math.Floor(sy);
                                int x1 = x0 < maxX ? x0 + 1 : maxX;
                                int y1 = y0 < maxY ? y0 + 1 : maxY;
                                double wx = sx - x0;
                                double wy = sy - y0;
                                double w00 = (1.0 - wy) * (1.0 - wx);
                                double w01 = (1.0 - wy) * wx;
                                double w10 = wy * (1.0 - wx);
                                double w11 = wy * wx;

                                int r0 = y0 * width;
                                int r1 = y1 * width;
                                int idx00 = r0 + x0;
                                int idx01 = r0 + x1;
                                int idx10 = r1 + x0;
                                int idx11 = r1 + x1;

                                for (int c = 0; c < channels; c++)
                                {
                                    int cBase = featBatchBase + c * pixels;
                                    Unsafe.Add(ref dstRef, cBase + pix) =
                                        w00 * Unsafe.Add(ref featRef, cBase + idx00) +
                                        w01 * Unsafe.Add(ref featRef, cBase + idx01) +
                                        w10 * Unsafe.Add(ref featRef, cBase + idx10) +
                                        w11 * Unsafe.Add(ref featRef, cBase + idx11);
                                }
                            }
                            else
                            {
                                int x0 = (int)Math.Floor(sx);
                                int y0 = (int)Math.Floor(sy);
                                int x1 = x0 + 1;
                                int y1 = y0 + 1;
                                double wx = sx - x0;
                                double wy = sy - y0;
                                double w00 = (1.0 - wy) * (1.0 - wx);
                                double w01 = (1.0 - wy) * wx;
                                double w10 = wy * (1.0 - wx);
                                double w11 = wy * wx;

                                bool inX0 = (uint)x0 < (uint)width;
                                bool inX1 = (uint)x1 < (uint)width;
                                bool inY0 = (uint)y0 < (uint)height;
                                bool inY1 = (uint)y1 < (uint)height;

                                int r0 = y0 * width;
                                int r1 = y1 * width;

                                for (int c = 0; c < channels; c++)
                                {
                                    int cBase = featBatchBase + c * pixels;
                                    double acc = 0.0;
                                    if (inY0 && inX0) acc += w00 * Unsafe.Add(ref featRef, cBase + r0 + x0);
                                    if (inY0 && inX1) acc += w01 * Unsafe.Add(ref featRef, cBase + r0 + x1);
                                    if (inY1 && inX0) acc += w10 * Unsafe.Add(ref featRef, cBase + r1 + x0);
                                    if (inY1 && inX1) acc += w11 * Unsafe.Add(ref featRef, cBase + r1 + x1);
                                    Unsafe.Add(ref dstRef, cBase + pix) = acc;
                                }
                            }
                        }
                    }
                }
            }

            return result;
        }

        // The flow is read as its first batch x 2 planes, dx then dy.
        var flowPlanes = Engine.Reshape(
            Engine.TensorNarrow(Engine.Reshape(flow, [flow.Length]), 0, 0, batch * 2 * pixels),
            [batch, 2, height, width]);
        var (gridX, gridY) = Engine.TensorMeshgrid(
            Engine.TensorArange<T>(0, width, 1), Engine.TensorArange<T>(0, height, 1));
        var srcX = Engine.TensorAdd(Engine.Reshape(Engine.TensorNarrow(flowPlanes, 1, 0, 1), [batch, height, width]),
            Engine.TensorBroadcastTo(gridX, [batch, height, width]));
        var srcY = Engine.TensorAdd(Engine.Reshape(Engine.TensorNarrow(flowPlanes, 1, 1, 1), [batch, height, width]),
            Engine.TensorBroadcastTo(gridY, [batch, height, width]));

        var grid = Engine.TensorStack([AlignedCornerCoordinate(srcX, width), AlignedCornerCoordinate(srcY, height)], 3);
        var input = hasBatch ? feature : Engine.Reshape(feature, [1, channels, height, width]);
        var warped = Engine.GridSample(input, grid, GridSampleMode.Bilinear, padding, true);

        return hasBatch ? warped : Engine.Reshape(warped, [channels, height, width]);
    }

    /// <summary>
    /// Maps pixel coordinates to GridSample's [-1, 1] range with the align_corners=True convention,
    /// <c>2p / (extent - 1) - 1</c>; a single-pixel axis maps everything to its one pixel.
    /// </summary>
    private Tensor<T> AlignedCornerCoordinate(Tensor<T> pixels, int extent)
    {
        if (extent <= 1)
        {
            return Engine.TensorMultiplyScalar(pixels, NumOps.Zero);
        }

        return Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(pixels, NumOps.FromDouble(2.0 / (extent - 1))), NumOps.FromDouble(-1.0));
    }

    /// <summary>
    /// Performs bilinear sampling from a feature tensor.
    /// </summary>
    protected T BilinearSample(Tensor<T> tensor, int b, int c, double h, double w, bool hasBatch, int height, int width, int channels)
    {
        int h0 = (int)Math.Floor(h);
        int w0 = (int)Math.Floor(w);
        int h1 = h0 + 1;
        int w1 = w0 + 1;

        h0 = Math.Max(0, Math.Min(h0, height - 1));
        h1 = Math.Max(0, Math.Min(h1, height - 1));
        w0 = Math.Max(0, Math.Min(w0, width - 1));
        w1 = Math.Max(0, Math.Min(w1, width - 1));

        double hWeight = h - Math.Floor(h);
        double wWeight = w - Math.Floor(w);

        T v00 = GetFeatureValue(tensor, b, c, h0, w0, hasBatch, height, width, channels);
        T v01 = GetFeatureValue(tensor, b, c, h0, w1, hasBatch, height, width, channels);
        T v10 = GetFeatureValue(tensor, b, c, h1, w0, hasBatch, height, width, channels);
        T v11 = GetFeatureValue(tensor, b, c, h1, w1, hasBatch, height, width, channels);

        T top = NumOps.Add(
            NumOps.Multiply(v00, NumOps.FromDouble(1 - wWeight)),
            NumOps.Multiply(v01, NumOps.FromDouble(wWeight)));
        T bottom = NumOps.Add(
            NumOps.Multiply(v10, NumOps.FromDouble(1 - wWeight)),
            NumOps.Multiply(v11, NumOps.FromDouble(wWeight)));

        return NumOps.Add(
            NumOps.Multiply(top, NumOps.FromDouble(1 - hWeight)),
            NumOps.Multiply(bottom, NumOps.FromDouble(hWeight)));
    }

    /// <summary>
    /// Gets a value from a feature tensor at the specified position.
    /// </summary>
    protected T GetFeatureValue(Tensor<T> tensor, int b, int c, int h, int w, bool hasBatch, int height, int width, int channels)
    {
        int idx = hasBatch
            ? b * channels * height * width + c * height * width + h * width + w
            : c * height * width + h * width + w;
        return tensor.Data.Span[idx];
    }

    /// <summary>
    /// Concatenates two feature tensors along the channel dimension.
    /// </summary>
    /// <param name="feat1">First feature tensor.</param>
    /// <param name="feat2">Second feature tensor.</param>
    /// <returns>Concatenated tensor with combined channels.</returns>
    protected Tensor<T> ConcatenateFeatures(Tensor<T> feat1, Tensor<T> feat2)
    {
        if (feat1.Rank < 1 || feat2.Rank < 1)
        {
            throw new ArgumentException("Feature tensors must have at least 1 dimension for concatenation.");
        }

        if (feat1.Rank != feat2.Rank)
        {
            throw new ArgumentException(
                $"Feature tensors must have the same rank for concatenation (got {feat1.Rank} and {feat2.Rank}).");
        }

        // Concatenate along the channel dimension (axis 1 for 4D, axis 0 for 3D)
        int channelAxis = feat1.Rank == 4 ? 1 : 0;
        return Engine.TensorConcatenate([feat1, feat2], channelAxis);
    }

    /// <summary>
    /// Disposes of resources used by this model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxEncoder?.Dispose();
            OnnxDecoder?.Dispose();
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }

    /// <summary>
    /// Builds a network that only takes part in training (a discriminator or a teacher), with first weights from the
    /// model's seed. It is built in the first training step, long after the layers used up the seeds of the construction.
    /// </summary>
    private protected TNetwork CreateTrainingNetwork<TNetwork>(string name, Func<TNetwork> create)
    {
        TNetwork network = default!;
        BuildFromConstructionSequence(name, () => network = create());
        return network;
    }

    /// <summary>
    /// Declares the weights of a network that only takes part in training. A file without them, whether it holds none or
    /// predates them, drops the network this model trained with before, so training goes on as in a new model with that file.
    /// </summary>
    /// <param name="state">The registry of the model's state.</param>
    /// <param name="name">The stable name of the entry.</param>
    /// <param name="get">The network's weights, or null while it doesn't exist.</param>
    /// <param name="restore">Builds the network from saved weights.</param>
    /// <param name="clear">Drops the network and whatever belongs to it, such as its optimizer.</param>
    private protected void DeclareTrainingNetwork(
        AiDotNet.Models.ModelStateRegistry<T> state, string name, Func<Vector<T>?> get, Action<Vector<T>> restore, Action clear)
    {
        void Reset()
        {
            clear();
            // A compiled training step still holds the dropped network's weights.
            InvalidateParameterCountCache();
        }

        state.Declare(name, get, saved =>
        {
            Reset();
            if (saved is not null) restore(saved);
        });
        state.ResetWhenAbsent(name, Reset);
    }

    #region Pretrained perceptual loss

    private bool _perceptualWeightsLoaded;
    private bool _reportedMissingPerceptualWeights;

    /// <summary>Whether this configuration has a perceptual loss network to load weights into.</summary>
    internal virtual bool HasPerceptualNetwork => false;

    /// <summary>Copies released weights into the network of the model's perceptual loss.</summary>
    private protected virtual void CopyPerceptualWeights(ModelLoading.TorchTensorSource weights)
        => throw new NotSupportedException($"{GetType().Name} has no perceptual loss.");

    /// <summary>
    /// Loads the released weights of the network that the model's perceptual loss compares with. Training adds that term
    /// from then on.
    /// </summary>
    internal void LoadPerceptualNetwork(ModelLoading.TorchTensorSource weights)
    {
        if (!HasPerceptualNetwork)
            throw new InvalidOperationException($"{GetType().Name} is configured without a perceptual loss, so there is nothing to load.");
        BuildFromConstructionSequence(() =>
        {
            ResolveLazyLayerShapes();
            CopyPerceptualWeights(weights);
        });
        _perceptualWeightsLoaded = true;
        // A compiled training step still leaves the term out.
        InvalidateParameterCountCache();
    }

    /// <summary>
    /// Loads the weights from the path in the model's options, if there is one and they are not loaded yet. Called before a
    /// loss is put together, so no compiled step can exist without the term.
    /// </summary>
    private protected void LoadPerceptualNetworkFrom(string? path)
    {
        if (path is not { Length: > 0 } given || _perceptualWeightsLoaded || !HasPerceptualNetwork) return;
        BuildFromConstructionSequence(() => CopyPerceptualWeights(Enhancement.PerceptualWeights.Open(given)));
        _perceptualWeightsLoaded = true;
    }

    /// <summary>
    /// Whether the perceptual term belongs in the loss: only with released weights. The features of an untrained network
    /// mean nothing, so the term would pull the frames in an arbitrary direction. Says once when it is left out.
    /// </summary>
    /// <param name="term">The term and its network, for the notice.</param>
    /// <param name="weight">The term's weight.</param>
    /// <param name="option">The option that takes the weights' path, for the notice; null when there is none.</param>
    private protected bool UsesPerceptualTerm(string term, double weight, string? option = null)
    {
        if (weight <= 0) return false;
        if (_perceptualWeightsLoaded) return true;
        if (!_reportedMissingPerceptualWeights)
        {
            _reportedMissingPerceptualWeights = true;
            System.Diagnostics.Trace.TraceWarning($"[AiDotNet] {GetType().Name} trains without the {term} term of its method "
                + $"(weight {weight.ToString(System.Globalization.CultureInfo.InvariantCulture)}): the term needs the network's "
                + "released weights, and none are loaded." + (option is null ? "" : $" Set {option} to add it."));
        }
        return false;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareBoolean("VideoNetwork.PerceptualWeightsLoaded", () => _perceptualWeightsLoaded, SetPerceptualWeightsLoaded);
        // A file from before the flag holds the untrained network of its time.
        state.DeclareLayoutVersion("VideoNetwork.$perceptualWeights", 1, saved =>
        {
            if (saved == 0) SetPerceptualWeightsLoaded(false);
        });
    }

    private void SetPerceptualWeightsLoaded(bool loaded)
    {
        if (_perceptualWeightsLoaded == loaded) return;
        _perceptualWeightsLoaded = loaded;
        InvalidateParameterCountCache();
    }

    #region Configurable Architecture & Runtime Helpers

    /// <summary>
    /// Scales a base channel width according to the selected <see cref="VideoModelVariant"/>.
    /// </summary>
    private protected static int ScaleFeaturesForVariant(int baseFeatures, VideoModelVariant variant)
    {
        int clampedBase = Math.Max(4, baseFeatures);
        double scale = variant switch
        {
            VideoModelVariant.Tiny => 0.5,
            VideoModelVariant.Small => 0.75,
            VideoModelVariant.Base => 1.0,
            VideoModelVariant.Large => 1.25,
            VideoModelVariant.XLarge => 1.5,
            VideoModelVariant.Pro => 1.75,
            _ => 1.0
        };
        int scaled = Math.Max(4, (int)Math.Round(clampedBase * scale));
        int variantOffset = variant switch
        {
            VideoModelVariant.Tiny => 0,
            VideoModelVariant.Small => 1,
            VideoModelVariant.Base => 0,
            VideoModelVariant.Large => 3,
            VideoModelVariant.XLarge => 4,
            VideoModelVariant.Pro => 5,
            _ => 0
        };
        int result = Math.Min(256, Math.Max(4, scaled + variantOffset));
        if (variant != VideoModelVariant.Base && result == clampedBase)
        {
            result = Math.Min(256, clampedBase + 1);
        }
        return result;
    }

    /// <summary>
    /// Inserts configurable bottleneck refinement layers into a base encoder-decoder stack.
    /// </summary>
    private protected static List<ILayer<T>> CreateConfigurableVideoLayers(
        IEnumerable<ILayer<T>> baseLayers,
        int bottleneckChannels,
        int extraBottleneckLayers,
        int kernelSize = 3,
        double leakyReluSlope = 0.0)
    {
        var list = new List<ILayer<T>>(baseLayers);
        int extra = MathHelper.Clamp(extraBottleneckLayers, 0, 12);
        if (extra <= 0 && kernelSize == 3 && leakyReluSlope <= 0.0)
        {
            return list;
        }

        int insertAt = list.Count > 1 ? list.Count - 1 : list.Count;
        for (int i = 0; i < list.Count; i++)
        {
            if (list[i] is UpsamplingLayer<T> or DeconvolutionalLayer<T>)
            {
                insertAt = Math.Max(0, i - 1);
                break;
            }
        }

        int ks = kernelSize is >= 1 and <= 7 ? (kernelSize % 2 == 1 ? kernelSize : kernelSize + 1) : 3;
        int pad = ks / 2;
        int ch = MathHelper.Clamp(bottleneckChannels, 4, 512);
        int layersToInsert = Math.Max(1, extra);
        for (int i = 0; i < layersToInsert; i++)
        {
            IActivationFunction<T> activation = leakyReluSlope > 0.0
                ? new LeakyReLUActivation<T>(leakyReluSlope)
                : new LeakyReLUActivation<T>(0.1);
            ILayer<T> conv = new ConvolutionalLayer<T>(ch, ks, 1, pad, activation);
            // Keep the first inserted layer as a channel-adapting convolution and wrap subsequent
            // same-channel bottleneck convolutions in residual skips so deep stacks preserve signal
            // and gradient flow instead of collapsing through 10+ plain sequential convolutions.
            list.Insert(insertAt + i, i == 0 ? conv : new ResidualLayer<T>(conv));
        }

        return list;
    }

    /// <summary>
    /// Applies temporal window smoothing along the frame axis of a 4D [F, C, H, W] video tensor,
    /// or blends with a mild temporal damping factor when given a single 3D [C, H, W] frame.
    /// </summary>
    private protected Tensor<T> ApplyTemporalWindowSmoothing(Tensor<T> frames, int windowSize)
    {
        int effectiveWindow = Math.Max(1, windowSize);
        if (frames.Rank == 4 && frames.Shape[0] > 1)
        {
            int numFrames = frames.Shape[0];
            int half = Math.Min(numFrames - 1, effectiveWindow / 2);
            double centerWeight = 1.0 / (1.0 + 0.1 * effectiveWindow);
            double neighborTotal = 1.0 - centerWeight;

            if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
                && !GraphMode.IsActive
                && GradientTape<T>.Current is null
                && frames is not SparseTensor<T> && frames.IsContiguous && !frames.HasPendingGpuData
                && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
            {
                int frameSize = frames.Shape[1] * frames.Shape[2] * frames.Shape[3];
                var result = new Tensor<T>(frames.Shape.ToArray());
                if (frameSize == 0) return result;

                if (typeof(T) == typeof(float))
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(frames.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                    for (int f = 0; f < numFrames; f++)
                    {
                        int start = Math.Max(0, f - half);
                        int end = Math.Min(numFrames - 1, f + half);
                        int neighborCount = end - start;
                        float wCenter = neighborCount > 0 ? (float)centerWeight : 1f;
                        int fOff = f * frameSize;

                        for (int i = 0; i < frameSize; i++)
                        {
                            Unsafe.Add(ref dst, fOff + i) = Unsafe.Add(ref src, fOff + i) * wCenter;
                        }

                        if (neighborCount > 0)
                        {
                            float wNeighbor = (float)(neighborTotal / neighborCount);
                            for (int n = start; n <= end; n++)
                            {
                                if (n == f) continue;
                                int nOff = n * frameSize;
                                for (int i = 0; i < frameSize; i++)
                                {
                                    Unsafe.Add(ref dst, fOff + i) += Unsafe.Add(ref src, nOff + i) * wNeighbor;
                                }
                            }
                        }
                    }
                }
                else
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(frames.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                    for (int f = 0; f < numFrames; f++)
                    {
                        int start = Math.Max(0, f - half);
                        int end = Math.Min(numFrames - 1, f + half);
                        int neighborCount = end - start;
                        double wCenter = neighborCount > 0 ? centerWeight : 1.0;
                        int fOff = f * frameSize;

                        for (int i = 0; i < frameSize; i++)
                        {
                            Unsafe.Add(ref dst, fOff + i) = Unsafe.Add(ref src, fOff + i) * wCenter;
                        }

                        if (neighborCount > 0)
                        {
                            double wNeighbor = neighborTotal / neighborCount;
                            for (int n = start; n <= end; n++)
                            {
                                if (n == f) continue;
                                int nOff = n * frameSize;
                                for (int i = 0; i < frameSize; i++)
                                {
                                    Unsafe.Add(ref dst, fOff + i) += Unsafe.Add(ref src, nOff + i) * wNeighbor;
                                }
                            }
                        }
                    }
                }

                return result;
            }

            var slices = new Tensor<T>[numFrames];
            for (int f = 0; f < numFrames; f++)
            {
                int start = Math.Max(0, f - half);
                int end = Math.Min(numFrames - 1, f + half);
                int neighborCount = end - start;
                double wCenter = neighborCount > 0 ? centerWeight : 1.0;
                var acc = Engine.TensorMultiplyScalar(
                    Engine.TensorNarrow(frames, 0, f, 1),
                    NumOps.FromDouble(wCenter));
                if (neighborCount > 0)
                {
                    double wNeighbor = neighborTotal / neighborCount;
                    var wNeighborT = NumOps.FromDouble(wNeighbor);
                    for (int n = start; n <= end; n++)
                    {
                        if (n == f) continue;
                        var neighbor = Engine.TensorMultiplyScalar(
                            Engine.TensorNarrow(frames, 0, n, 1),
                            wNeighborT);
                        acc = Engine.TensorAdd(acc, neighbor);
                    }
                }
                slices[f] = acc;
            }

            return Engine.TensorConcatenate(slices, 0);
        }

        // Single-frame inputs have no temporal neighbors to smooth across.
        return frames;
    }

    /// <summary>
    /// Applies classifier-free guidance between conditional and unconditional predictions.
    /// </summary>
    private protected Tensor<T> ApplyClassifierFreeGuidance(
        Tensor<T> conditionalOutput,
        Tensor<T> unconditionalOutput,
        double guidanceScale)
    {
        var diff = Engine.TensorSubtract(conditionalOutput, unconditionalOutput);
        var scaledDiff = Engine.TensorMultiplyScalar(diff, NumOps.FromDouble(guidanceScale));
        return Engine.TensorAdd(unconditionalOutput, scaledDiff);
    }

    #endregion

    #endregion
}
