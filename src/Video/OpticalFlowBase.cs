using AiDotNet.Interfaces;
using System;
using System.Collections.Generic;
// AiDotNet.Attributes is REQUIRED for [TensorLayout] to bind to the right type: two other Tensors
// namespaces declare a TensorLayout, and without this using the attribute silently resolves to one
// of those and the contract is never seen.
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Training;
using System.IO;

namespace AiDotNet.Video;

/// <summary>
/// Base class for optical flow estimation models that compute dense pixel-wise motion between frames.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Optical flow estimation computes per-pixel motion vectors between two consecutive frames.
/// This base class provides:
///
/// - Flow field output (dense 2D displacement vectors)
/// - Multi-scale iterative refinement support
/// - Forward-backward consistency checking
/// - Flow visualization utilities
///
/// Derived classes implement specific architectures like RAFT, FlowFormer, SEA-RAFT, etc.
/// </para>
/// <para>
/// <b>For Beginners:</b> Optical flow tells you how each pixel moved between two frames.
/// It's like tracking every single point in the image. The output is a "flow field" where
/// each position stores (dx, dy) - how far that pixel moved horizontally and vertically.
/// This is useful for video stabilization, frame interpolation, action recognition, and more.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true,
    Note = "A frame PAIR stacked on the channel axis, so this axis is 2*channels. PredictCore "
         + "rejects an odd channel count for exactly that reason. An unbatched pair [2*C, H, W] is "
         + "promoted to a batch of one.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true,
    Note = "A flow field: two channels, dx and dy, at the input resolution. Unbatched in, unbatched out.")]
public abstract partial class OpticalFlowBase<T> : VideoNeuralNetworkBase<T>, IShapeContract
{
    /// <summary>
    /// The optical-flow family's law: <c>[Batch, 2, Height, Width]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Read from <see cref="PredictCore"/> rather than probed. It takes rank 4
    /// <c>[batch, 2*channels, height, width]</c> - two frames stacked on the channel axis, which is
    /// why it rejects an odd channel count - and returns one flow field per sample at the input
    /// resolution. A rank-3 <c>[2*channels, height, width]</c> pair is the same contract without the
    /// batch axis, and returns <c>[2, height, width]</c>.
    /// </para>
    /// <para>
    /// The channel axis is <c>Fixed(2)</c> and NOT derived from the input's, which is the whole point
    /// of stating it: the input channel axis is <c>2*channels</c> for an arbitrary channel count, and
    /// the output is always exactly two - dx and dy. A relation that carried the input channel axis
    /// through would be wrong for every input except a stacked pair of single-channel frames.
    /// </para>
    /// <para>
    /// The spatial axes are <c>Same</c>: flow is estimated per pixel, so a model that downsampled
    /// internally still returns the field at the resolution it was given.
    /// </para>
    /// </remarks>
    public virtual IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank == 3)
        {
            return
            [
                new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(2)),
                new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
                new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
            ];
        }

        if (inputRank != 4) return null;
        return
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(2)),
            new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];
    }

    /// <summary>
    /// Gets the number of iterative refinement steps.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Many modern flow models (RAFT, FlowFormer) use iterative refinement where
    /// the flow estimate is progressively improved. More iterations generally
    /// improve quality but increase computation.
    /// Common values: 6, 12, 24, 32.
    /// </para>
    /// </remarks>
    public int NumIterations { get; protected set; } = 12;

    /// <summary>
    /// Gets whether this model supports multi-scale processing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Multi-scale models build an image pyramid and estimate flow at multiple resolutions,
    /// propagating coarse estimates to finer levels. This helps capture large motions.
    /// </para>
    /// </remarks>
    public bool SupportsMultiScale { get; protected set; }

    /// <summary>
    /// Initializes a new instance of the OpticalFlowBase class.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="lossFunction">The loss function to use. If null, MSE loss is used.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for gradient clipping.</param>
    protected OpticalFlowBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm)
    {
    }

    /// <summary>
    /// Number of linear warm-up steps before the optimizer reaches its full learning rate.
    /// </summary>
    /// <remarks>
    /// RAFT (Teed and Deng 2020) and everything built on its recipe — SEA-RAFT, NeuFlowV2, RoMa —
    /// train with <c>OneCycleLR(..., pct_start=0.05, anneal_strategy='linear')</c>, so the first
    /// 5% of training is a linear ramp INTO the peak rate rather than the peak applied from step
    /// zero. Override per model where a paper specifies a different fraction.
    /// </remarks>
    protected virtual int WarmupSteps => 5;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Applies the ramp described on <see cref="WarmupSteps"/>. Without it these models take the
    /// peak learning rate on step one, and the first two updates overshoot violently before the
    /// trajectory recovers — measured evaluation loss for SEA-RAFT on a fixed pair went 0.404
    /// untrained, then 38.6 and 100.2, before damping to 0.111 by step 15. Gradient clipping was
    /// already at RAFT's <c>clip_grad_norm_(1.0)</c> and does not prevent it, because the issue is
    /// step SIZE and not gradient magnitude.
    /// </para>
    /// <para>
    /// Decay is held constant after the ramp rather than following OneCycle's cosine tail: the
    /// tail is defined against a total step count a library model does not know, and every horizon
    /// exercised here ends long before it would matter. This mirrors the same reasoning already
    /// applied to SAM's warm-up.
    /// </para>
    /// <para>
    /// This deliberately bypasses the base optimizer's 8-bit / BF16 moment-compression ladder.
    /// That ladder trades update fidelity for resident memory and only engages for models large
    /// enough to need it; optical flow models in this library are far below that threshold, and
    /// pinning a paper-faithful schedule matters more here than moment-buffer width.
    /// </para>
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        if (_flowOptimizer is not null) return _flowOptimizer;

        double peakLearningRate = 1e-4;
        int warmupSteps = Math.Max(1, WarmupSteps);

        return _flowOptimizer = new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = peakLearningRate,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                LearningRateScheduler = new LinearWarmupScheduler(
                    baseLearningRate: peakLearningRate,
                    warmupSteps: warmupSteps,
                    totalSteps: 0,
                    // Start at one step's worth of the peak, not 0: a 0 start makes the first
                    // update a no-op and leaves parameters bit-identical after one Train call,
                    // which reads as "no gradient flow". Equivalent to PyTorch's LinearLR with
                    // start_factor = 1/warmup_steps.
                    warmupInitLr: peakLearningRate / warmupSteps,
                    decayMode: LinearWarmupScheduler.DecayMode.Constant),
                // The ramp is defined per optimizer step, so the schedule must advance per batch.
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            });
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _flowOptimizer;

    /// <summary>
    /// Estimates optical flow between two frames.
    /// </summary>
    /// <param name="frame0">First (reference) frame [channels, height, width].</param>
    /// <param name="frame1">Second (target) frame [channels, height, width].</param>
    /// <returns>Flow field [2, height, width] where channel 0 is horizontal (dx) and channel 1 is vertical (dy).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes how each pixel in frame0 moved to reach frame1.
    /// The output has 2 channels: dx (horizontal movement) and dy (vertical movement).
    /// Positive dx means the pixel moved right, positive dy means it moved down.
    /// </para>
    /// </remarks>
    public abstract Tensor<T> EstimateFlow(Tensor<T> frame0, Tensor<T> frame1);

    /// <summary>
    /// The reference InputPadder around a flow network whose feature maps need sides divisible by
    /// <paramref name="divisor"/>: both frames are padded by edge replication, centered, to the next multiple, the flow is
    /// estimated, and the field is cropped back to the input's height and width. Divisible sizes pass through unchanged.
    /// </summary>
    /// <param name="frame0">The first frame, <c>[C, H, W]</c> or <c>[B, C, H, W]</c>.</param>
    /// <param name="frame1">The second frame, the same shape.</param>
    /// <param name="divisor">The multiple the network's sides must be.</param>
    /// <param name="estimate">The network on batched, divisible frames, returning <c>[B, 2, H', W']</c>.</param>
    private protected Tensor<T> EstimatePaddedFlow(Tensor<T> frame0, Tensor<T> frame1, int divisor,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> estimate)
    {
        if (frame0 is null) throw new ArgumentNullException(nameof(frame0));
        if (frame1 is null) throw new ArgumentNullException(nameof(frame1));
        if (estimate is null) throw new ArgumentNullException(nameof(estimate));
        if (frame0.Rank != frame1.Rank)
            throw new ArgumentException("Frames must have the same rank.", nameof(frame1));
        for (int axis = 0; axis < frame0.Rank; axis++)
            if (frame0.Shape[axis] != frame1.Shape[axis])
                throw new ArgumentException("Frames must have identical shapes, including batch size.", nameof(frame1));
        bool unbatched = frame0.Rank == 3;
        if (unbatched)
        {
            frame0 = Engine.Reshape(frame0, [1, frame0.Shape[0], frame0.Shape[1], frame0.Shape[2]]);
            frame1 = Engine.Reshape(frame1, [1, frame1.Shape[0], frame1.Shape[1], frame1.Shape[2]]);
        }

        if (frame0.Rank != 4 || frame1.Rank != 4)
            throw new ArgumentException($"Frames must be [C, H, W] or [B, C, H, W]; got rank {frame0.Rank} and {frame1.Rank}.", nameof(frame0));

        int height = frame0.Shape[2], width = frame0.Shape[3];
        int padH = (divisor - (height % divisor)) % divisor;
        int padW = (divisor - (width % divisor)) % divisor;
        Tensor<T> flow;
        if (padH == 0 && padW == 0)
        {
            flow = estimate(frame0, frame1);
        }
        else
        {
            int left = padW / 2, top = padH / 2;
            var pad = new[] { left, padW - left, top, padH - top };
            var padded = estimate(
                Engine.PadNd(frame0, pad, AiDotNet.Tensors.Engines.PadMode.Replicate, NumOps.Zero),
                Engine.PadNd(frame1, pad, AiDotNet.Tensors.Engines.PadMode.Replicate, NumOps.Zero));
            flow = Engine.TensorSlice(padded, [0, 0, top, left], [padded.Shape[0], padded.Shape[1], height, width]);
        }

        return unbatched ? Engine.Reshape(flow, [flow.Shape[1], flow.Shape[2], flow.Shape[3]]) : flow;
    }

    /// <summary>
    /// Gets whether <see cref="EstimateFlow"/> accepts a BATCHED frame pair
    /// (<c>[batch, channels, height, width]</c>) and returns <c>[batch, 2, height, width]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Defaults to <c>false</c>, matching the documented rank-3 contract above. When a derived model
    /// genuinely handles a batch dimension, overriding this to <c>true</c> lets
    /// <see cref="PredictCore"/> estimate the whole batch in ONE forward pass instead of looping over
    /// samples — the loop runs the entire flow network once per sample, which dominates the cost of a
    /// batched prediction.
    /// </para>
    /// <para>
    /// Only override this after confirming the implementation really is batch-correct. Claiming batch
    /// support that does not exist produces silently wrong flow rather than an error, because a
    /// rank-3-only implementation will happily interpret the batch axis as channels.
    /// </para>
    /// </remarks>
    protected virtual bool SupportsBatchedEstimateFlow => false;

    /// <summary>
    /// Estimates optical flow at multiple scales for handling large motions.
    /// Override this in derived classes to provide actual multi-scale pyramid estimation.
    /// The default implementation returns only the full-scale flow as a single-element list.
    /// </summary>
    /// <param name="frame0">First frame [channels, height, width].</param>
    /// <param name="frame1">Second frame [channels, height, width].</param>
    /// <param name="numLevels">Number of pyramid levels.</param>
    /// <returns>List of flow fields from coarsest to finest resolution.</returns>
    public virtual List<Tensor<T>> EstimateFlowMultiScale(Tensor<T> frame0, Tensor<T> frame1, int numLevels = 4)
    {
        // Default: single-scale only. Derived classes should override for proper pyramid.
        return [EstimateFlow(frame0, frame1)];
    }

    /// <summary>
    /// Computes forward-backward consistency between two flow fields.
    /// </summary>
    /// <param name="forwardFlow">Forward flow from frame0 to frame1 [2, height, width].</param>
    /// <param name="backwardFlow">Backward flow from frame1 to frame0 [2, height, width].</param>
    /// <returns>Consistency map [height, width] where low values indicate consistent flow and high values indicate occlusion.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If we track a pixel from frame0 to frame1 (forward flow) and then
    /// back from frame1 to frame0 (backward flow), it should end up at the same position.
    /// The consistency check measures how far off this round-trip is. Large errors indicate
    /// that the pixel is occluded (hidden) in one of the frames.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> ComputeForwardBackwardConsistency(Tensor<T> forwardFlow, Tensor<T> backwardFlow)
    {
        if (forwardFlow.Rank < 3 || forwardFlow.Shape[0] < 2)
            throw new ArgumentException("Forward flow must have shape [2, height, width].", nameof(forwardFlow));
        if (backwardFlow.Rank < 3 || backwardFlow.Shape[0] < 2)
            throw new ArgumentException("Backward flow must have shape [2, height, width].", nameof(backwardFlow));
        int height = forwardFlow.Shape[1];
        int width = forwardFlow.Shape[2];

        int pixels = height * width;

        // dx and dy planes of each flow, as [H, W]
        var (fwdDx, fwdDy) = FlowPlanes(forwardFlow, height, width);
        var (bwdDxAll, bwdDyAll) = FlowPlanes(backwardFlow, height, width);

        // Target position in frame1, rounded to the nearest pixel and clamped to the image
        var (gridX, gridY) = Engine.TensorMeshgrid(
            Engine.TensorArange<T>(0, width, 1), Engine.TensorArange<T>(0, height, 1));
        var tgtX = Engine.TensorClamp(Engine.TensorRound(Engine.TensorAdd(gridX, fwdDx)),
            NumOps.Zero, NumOps.FromDouble(width - 1));
        var tgtY = Engine.TensorClamp(Engine.TensorRound(Engine.TensorAdd(gridY, fwdDy)),
            NumOps.Zero, NumOps.FromDouble(height - 1));
        // The flat index y * width + x is built in int: the clamped coordinates are exact in T, but their product
        // and sum are not (a float rounds 23,040,001 to 23,040,000 and picks the neighbouring pixel).
        var target = Engine.Reshape(
            Engine.TensorAdd(Engine.TensorMultiplyScalar(TensorCopyHelper.CastLogical<T, int>(tgtY), width), TensorCopyHelper.CastLogical<T, int>(tgtX)),
            [pixels]);

        // Backward flow at target position
        var bwdDx = Engine.Reshape(
            Engine.TensorIndexSelect(Engine.Reshape(bwdDxAll, [pixels]), target, 0), [height, width]);
        var bwdDy = Engine.Reshape(
            Engine.TensorIndexSelect(Engine.Reshape(bwdDyAll, [pixels]), target, 0), [height, width]);

        // Round-trip error
        return Engine.TensorHypot(Engine.TensorAdd(fwdDx, bwdDx), Engine.TensorAdd(fwdDy, bwdDy));
    }

    /// <summary>
    /// The dx and dy planes of a flow field: the first two <c>height x width</c> blocks of its data.
    /// </summary>
    private (Tensor<T> Dx, Tensor<T> Dy) FlowPlanes(Tensor<T> flow, int height, int width)
    {
        int pixels = height * width;
        var flat = Engine.Reshape(flow, [flow.Length]);
        return (Engine.Reshape(Engine.TensorNarrow(flat, 0, 0, pixels), [height, width]),
            Engine.Reshape(Engine.TensorNarrow(flat, 0, pixels, pixels), [height, width]));
    }

    /// <summary>
    /// Computes the endpoint error (EPE) between estimated and ground truth flow.
    /// </summary>
    /// <param name="estimatedFlow">Estimated flow [2, height, width].</param>
    /// <param name="groundTruthFlow">Ground truth flow [2, height, width].</param>
    /// <returns>Mean endpoint error (scalar).</returns>
    public T ComputeEndpointError(Tensor<T> estimatedFlow, Tensor<T> groundTruthFlow)
    {
        if (estimatedFlow.Rank < 3 || estimatedFlow.Shape[0] < 2)
            throw new ArgumentException("Estimated flow must have shape [2, height, width].", nameof(estimatedFlow));
        if (groundTruthFlow.Rank < 3 || groundTruthFlow.Shape[0] < 2)
            throw new ArgumentException("Ground truth flow must have shape [2, height, width].", nameof(groundTruthFlow));
        if (estimatedFlow.Shape[1] != groundTruthFlow.Shape[1] || estimatedFlow.Shape[2] != groundTruthFlow.Shape[2])
            throw new ArgumentException("Estimated and ground truth flows must have the same spatial dimensions.");
        int height = estimatedFlow.Shape[1];
        int width = estimatedFlow.Shape[2];
        var (estDx, estDy) = FlowPlanes(estimatedFlow, height, width);
        var (gtDx, gtDy) = FlowPlanes(groundTruthFlow, height, width);

        return Engine.TensorMean(Engine.TensorHypot(
            Engine.TensorSubtract(estDx, gtDx), Engine.TensorSubtract(estDy, gtDy)));
    }

    /// <summary>
    /// Computes the differentiable unsupervised photometric warping + edge-aware spatial smoothness loss
    /// for a predicted optical flow field without requiring ground-truth flow labels.
    /// </summary>
    /// <param name="frame0">Reference frame <c>[C, H, W]</c> or <c>[B, C, H, W]</c>.</param>
    /// <param name="frame1">Target frame <c>[C, H, W]</c> or <c>[B, C, H, W]</c>, same shape as <paramref name="frame0"/>.</param>
    /// <param name="predictedFlow">Predicted flow from <paramref name="frame0"/> to <paramref name="frame1"/>,
    /// shaped <c>[2, H, W]</c> or <c>[B, 2, H, W]</c>.</param>
    /// <param name="smoothnessWeight">Weight of the edge-aware spatial smoothness regularization term. Default: 0.1.</param>
    /// <param name="edgeWeight">Exponential edge-weighting factor for image gradients in the smoothness term. Default: 10.0.</param>
    /// <param name="charbonnierEpsilon">Stabilization epsilon for the Charbonnier penalty <c>sqrt(x^2 + eps^2)</c>. Default: 1e-3.</param>
    /// <returns>A 1-element scalar loss tensor <c>[1]</c> recorded on the active gradient tape.</returns>
    public virtual Tensor<T> ComputePhotometricFlowLoss(
        Tensor<T> frame0,
        Tensor<T> frame1,
        Tensor<T> predictedFlow,
        double smoothnessWeight = 0.1,
        double edgeWeight = 10.0,
        double charbonnierEpsilon = 1e-3)
    {
        if (frame0 is null) throw new ArgumentNullException(nameof(frame0));
        if (frame1 is null) throw new ArgumentNullException(nameof(frame1));
        if (predictedFlow is null) throw new ArgumentNullException(nameof(predictedFlow));
        if (smoothnessWeight < 0.0 || double.IsNaN(smoothnessWeight) || double.IsInfinity(smoothnessWeight))
            throw new ArgumentOutOfRangeException(nameof(smoothnessWeight), "Smoothness weight must be a finite non-negative value.");
        if (edgeWeight < 0.0 || double.IsNaN(edgeWeight) || double.IsInfinity(edgeWeight))
            throw new ArgumentOutOfRangeException(nameof(edgeWeight), "Edge weight must be a finite non-negative value.");
        if (charbonnierEpsilon <= 0.0 || double.IsNaN(charbonnierEpsilon) || double.IsInfinity(charbonnierEpsilon))
            throw new ArgumentOutOfRangeException(nameof(charbonnierEpsilon), "Charbonnier epsilon must be a finite positive value.");

        if (frame0.Rank is not (3 or 4))
            throw new ArgumentException($"Frame0 must be [C, H, W] or [B, C, H, W]; got rank {frame0.Rank}.", nameof(frame0));
        if (frame1.Rank != frame0.Rank)
            throw new ArgumentException("Frame0 and Frame1 must have the same rank.", nameof(frame1));
        for (int axis = 0; axis < frame0.Rank; axis++)
        {
            if (frame0.Shape[axis] != frame1.Shape[axis])
                throw new ArgumentException("Frame0 and Frame1 must have identical shapes.", nameof(frame1));
        }

        if (predictedFlow.Rank is not (3 or 4))
            throw new ArgumentException($"Predicted flow must be [2, H, W] or [B, 2, H, W]; got rank {predictedFlow.Rank}.", nameof(predictedFlow));

        var f0 = frame0.Rank == 3
            ? Engine.Reshape(frame0, [1, frame0.Shape[0], frame0.Shape[1], frame0.Shape[2]])
            : frame0;
        var f1 = frame1.Rank == 3
            ? Engine.Reshape(frame1, [1, frame1.Shape[0], frame1.Shape[1], frame1.Shape[2]])
            : frame1;
        var flow = predictedFlow.Rank == 3
            ? Engine.Reshape(predictedFlow, [1, predictedFlow.Shape[0], predictedFlow.Shape[1], predictedFlow.Shape[2]])
            : predictedFlow;

        int batch = f0.Shape[0];
        int height = f0.Shape[2];
        int width = f0.Shape[3];

        if (flow.Shape[0] != batch || flow.Shape[1] < 2 || flow.Shape[2] != height || flow.Shape[3] != width)
            throw new ArgumentException(
                $"Predicted flow shape [{string.Join(", ", flow.Shape.ToArray())}] is incompatible with frame shape [{string.Join(", ", f0.Shape.ToArray())}].",
                nameof(predictedFlow));

        // 1. Differentiable backward warp of frame1 back to frame0 via predictedFlow.
        var warpedFrame1 = FlowWarpHelper.Warp(Engine, f1, flow);

        // 2. Charbonnier photometric reconstruction loss: mean(sqrt((warpedFrame1 - frame0)^2 + eps^2)).
        T epsSq = NumOps.FromDouble(charbonnierEpsilon * charbonnierEpsilon);
        var photoDiff = Engine.TensorSubtract(warpedFrame1, f0);
        var photoCharb = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorMultiply(photoDiff, photoDiff), epsSq));
        var totalLoss = Engine.ReduceMean(photoCharb, [0, 1, 2, 3], keepDims: false);

        // 3. Edge-aware first-order spatial smoothness regularization.
        if (smoothnessWeight > 0.0 && (width > 1 || height > 1))
        {
            Tensor<T>? smoothTerm = null;
            int directionalTerms = 0;

            if (width > 1)
            {
                var flowRight = Engine.TensorNarrow(flow, 3, 1, width - 1);
                var flowLeft = Engine.TensorNarrow(flow, 3, 0, width - 1);
                var flowDx = Engine.TensorSubtract(flowRight, flowLeft);

                var imgRight = Engine.TensorNarrow(f0, 3, 1, width - 1);
                var imgLeft = Engine.TensorNarrow(f0, 3, 0, width - 1);
                var imgGradX = Engine.ReduceMean(Engine.TensorAbs(Engine.TensorSubtract(imgRight, imgLeft)), [1], keepDims: true);
                var weightX = Engine.TensorExp(Engine.TensorMultiplyScalar(imgGradX, NumOps.FromDouble(-edgeWeight)));

                var flowDxCharb = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorMultiply(flowDx, flowDx), epsSq));
                var weightedX = Engine.TensorMultiply(flowDxCharb, weightX);
                var smoothX = Engine.ReduceMean(weightedX, [0, 1, 2, 3], keepDims: false);
                smoothTerm = smoothX;
                directionalTerms++;
            }

            if (height > 1)
            {
                var flowDown = Engine.TensorNarrow(flow, 2, 1, height - 1);
                var flowUp = Engine.TensorNarrow(flow, 2, 0, height - 1);
                var flowDy = Engine.TensorSubtract(flowDown, flowUp);

                var imgDown = Engine.TensorNarrow(f0, 2, 1, height - 1);
                var imgUp = Engine.TensorNarrow(f0, 2, 0, height - 1);
                var imgGradY = Engine.ReduceMean(Engine.TensorAbs(Engine.TensorSubtract(imgDown, imgUp)), [1], keepDims: true);
                var weightY = Engine.TensorExp(Engine.TensorMultiplyScalar(imgGradY, NumOps.FromDouble(-edgeWeight)));

                var flowDyCharb = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorMultiply(flowDy, flowDy), epsSq));
                var weightedY = Engine.TensorMultiply(flowDyCharb, weightY);
                var smoothY = Engine.ReduceMean(weightedY, [0, 1, 2, 3], keepDims: false);
                smoothTerm = smoothTerm is null ? smoothY : Engine.TensorAdd(smoothTerm, smoothY);
                directionalTerms++;
            }

            if (smoothTerm is not null && directionalTerms > 0)
            {
                var scaledSmooth = Engine.TensorMultiplyScalar(
                    smoothTerm, NumOps.FromDouble(smoothnessWeight / directionalTerms));
                totalLoss = Engine.TensorAdd(totalLoss, scaledSmooth);
            }
        }

        return Engine.Reshape(totalLoss, [1]);
    }

    /// <summary>
    /// Performs one unsupervised training step on an unlabeled stacked frame pair using the
    /// differentiable photometric warping + edge-aware smoothness loss.
    /// </summary>
    /// <param name="framePair">Stacked frame pair <c>[2*C, H, W]</c> or <c>[B, 2*C, H, W]</c>.</param>
    /// <param name="smoothnessWeight">Weight of the edge-aware smoothness term. Default: 0.1.</param>
    /// <param name="edgeWeight">Exponential edge-weighting factor for image gradients. Default: 10.0.</param>
    /// <param name="charbonnierEpsilon">Stabilization epsilon for the Charbonnier penalty. Default: 1e-3.</param>
    /// <returns>The scalar unsupervised loss value for this step.</returns>
    public virtual T TrainUnsupervised(
        Tensor<T> framePair,
        double smoothnessWeight = 0.1,
        double edgeWeight = 10.0,
        double charbonnierEpsilon = 1e-3)
    {
        if (framePair is null) throw new ArgumentNullException(nameof(framePair));
        if (framePair.Rank is not (3 or 4))
            throw new ArgumentException($"Frame pair must be [2*C, H, W] or [B, 2*C, H, W]; got rank {framePair.Rank}.", nameof(framePair));

        int channelAxis = framePair.Rank == 4 ? 1 : 0;
        if (framePair.Shape[channelAxis] % 2 != 0)
            throw new ArgumentException($"Frame pair channel dimension must be even, got {framePair.Shape[channelAxis]}.", nameof(framePair));

        int channels = framePair.Shape[channelAxis] / 2;
        var frame0 = Engine.TensorNarrow(framePair, channelAxis, 0, channels);
        var frame1 = Engine.TensorNarrow(framePair, channelAxis, channels, channels);

        return TrainUnsupervisedCore(framePair, frame0, frame1, smoothnessWeight, edgeWeight, charbonnierEpsilon);
    }

    /// <summary>
    /// Performs one unsupervised training step on an unlabeled pair of frames using the
    /// differentiable photometric warping + edge-aware smoothness loss.
    /// </summary>
    /// <param name="frame0">Reference frame <c>[C, H, W]</c> or <c>[B, C, H, W]</c>.</param>
    /// <param name="frame1">Target frame <c>[C, H, W]</c> or <c>[B, C, H, W]</c>.</param>
    /// <param name="smoothnessWeight">Weight of the edge-aware smoothness term. Default: 0.1.</param>
    /// <param name="edgeWeight">Exponential edge-weighting factor for image gradients. Default: 10.0.</param>
    /// <param name="charbonnierEpsilon">Stabilization epsilon for the Charbonnier penalty. Default: 1e-3.</param>
    /// <returns>The scalar unsupervised loss value for this step.</returns>
    public virtual T TrainUnsupervisedPair(
        Tensor<T> frame0,
        Tensor<T> frame1,
        double smoothnessWeight = 0.1,
        double edgeWeight = 10.0,
        double charbonnierEpsilon = 1e-3)
    {
        if (frame0 is null) throw new ArgumentNullException(nameof(frame0));
        if (frame1 is null) throw new ArgumentNullException(nameof(frame1));
        if (frame0.Rank is not (3 or 4))
            throw new ArgumentException($"Frame0 must be [C, H, W] or [B, C, H, W]; got rank {frame0.Rank}.", nameof(frame0));
        if (frame1.Rank != frame0.Rank)
            throw new ArgumentException("Frame0 and Frame1 must have the same rank.", nameof(frame1));

        int channelAxis = frame0.Rank == 4 ? 1 : 0;
        var stacked = Engine.Concat([frame0, frame1], channelAxis);
        return TrainUnsupervisedCore(stacked, frame0, frame1, smoothnessWeight, edgeWeight, charbonnierEpsilon);
    }

    /// <summary>
    /// Performs unsupervised training across all consecutive frame pairs of an unlabeled video clip.
    /// </summary>
    /// <param name="frames">Ordered sequence of at least 2 frames, each <c>[C, H, W]</c> or <c>[B, C, H, W]</c>.</param>
    /// <param name="smoothnessWeight">Weight of the edge-aware smoothness term. Default: 0.1.</param>
    /// <param name="edgeWeight">Exponential edge-weighting factor for image gradients. Default: 10.0.</param>
    /// <param name="charbonnierEpsilon">Stabilization epsilon for the Charbonnier penalty. Default: 1e-3.</param>
    /// <returns>The mean scalar unsupervised loss across all consecutive frame pairs.</returns>
    public virtual T TrainUnsupervisedClip(
        IReadOnlyList<Tensor<T>> frames,
        double smoothnessWeight = 0.1,
        double edgeWeight = 10.0,
        double charbonnierEpsilon = 1e-3)
    {
        if (frames is null) throw new ArgumentNullException(nameof(frames));
        if (frames.Count < 2)
            throw new ArgumentException("An unlabeled clip must contain at least 2 frames.", nameof(frames));

        double totalLoss = 0.0;
        int pairCount = frames.Count - 1;
        for (int t = 0; t < pairCount; t++)
        {
            var stepLoss = TrainUnsupervisedPair(frames[t], frames[t + 1], smoothnessWeight, edgeWeight, charbonnierEpsilon);
            totalLoss += NumOps.ToDouble(stepLoss);
        }

        LastLoss = NumOps.FromDouble(totalLoss / pairCount);
        return LastLoss;
    }

    private T TrainUnsupervisedCore(
        Tensor<T> stackedPair,
        Tensor<T> frame0,
        Tensor<T> frame1,
        double smoothnessWeight,
        double edgeWeight,
        double charbonnierEpsilon)
    {
        SetTrainingMode(true);
        var optimizer = TrainingOptimizer ?? GetOrCreateBaseOptimizer();

        var lossValue = TapeTrainingStepper<T>.EagerObjectiveStep(
            parameters: CollectModelTrainableTensors,
            objective: () =>
            {
                var predictedFlow = PredictCore(stackedPair);
                return ComputePhotometricFlowLoss(
                    frame0, frame1, predictedFlow, smoothnessWeight, edgeWeight, charbonnierEpsilon);
            },
            optimizer: optimizer,
            modelGradientClip: NumOps.ToDouble(MaxGradNorm));

        LastLoss = lossValue;
        return lossValue;
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Accepts a stacked frame pair either batched, <c>[batch, 2*channels, height, width]</c>, or as a
    /// single unbatched sample, <c>[2*channels, height, width]</c>. The unbatched form is what most of the
    /// family's architectures declare (<c>InputType.ThreeDimensional</c> with <c>InputDepth</c> equal to
    /// the stacked pair's channel count, so <c>GetInputShape()</c> is <c>[2*channels, H, W]</c>). It is
    /// promoted to a batch of one with the shared <see cref="NeuralNetworkBase{T}.PromoteToBatchedTensor"/>
    /// helper and the unit batch axis is removed from the result - unbatched in, unbatched out, the same
    /// rule the base <c>PredictCore</c> applies to every model that inherits it.
    /// </para>
    /// <para>
    /// This used to reject every rank-3 input with "Input must be rank 4", so every pair-declaring model
    /// that relies on this method failed <c>Predict</c> on a tensor of its own declared input shape.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (input.Rank == 3)
        {
            var flow = PredictBatchedPair(PromoteToBatchedTensor(input));
            if (flow.Rank != 4 || flow.Shape[0] != 1)
                return flow;

            // Engine.Reshape (not a raw copy) so the squeeze stays on the tape: PredictCore is
            // deliberately differentiable with respect to the frames (see the narrow below).
            return Engine.Reshape(flow, [flow.Shape[1], flow.Shape[2], flow.Shape[3]]);
        }

        return PredictBatchedPair(input);
    }

    /// <summary>
    /// Estimates flow for a batched stacked pair <c>[batch, 2*channels, height, width]</c>.
    /// </summary>
    private Tensor<T> PredictBatchedPair(Tensor<T> input)
    {
        // For optical flow, input should contain two frames stacked [batch, 2*channels, height, width]
        if (input.Rank != 4)
            throw new ArgumentException(
                "Input must be rank 3 [2*channels, height, width] or rank 4 [batch, 2*channels, height, width], "
                + $"got rank {input.Rank}.", nameof(input));
        if (input.Shape[1] % 2 != 0)
            throw new ArgumentException($"Input channel dimension must be even (two frames stacked), got {input.Shape[1]}.", nameof(input));
        int batch = input.Shape[0];
        int channels = input.Shape[1] / 2;
        int height = input.Shape[2];
        int width = input.Shape[3];

        // Split the stacked pair along the CHANNEL axis with recorded narrows.
        //
        // This previously allocated two fresh tensors and copied element-by-element through
        // Data.Span, which had three defects. (1) A raw buffer write is not a recorded operation, so
        // the frames arrived as tape leaves and no gradient could reach the caller's input — which is
        // precisely what an optical-flow term in a loss needs, since it differentiates the flow with
        // respect to the frames. (2) It indexed the flat buffer as [0, halfSize) and
        // [halfSize, 2*halfSize), which is only the correct channel split when batch == 1; for any
        // larger batch it silently mixed sample 0's channels with sample 1's data. (3) It allocated
        // per call and looped per element where one narrow suffices.
        var frames0 = Engine.TensorNarrow(input, 1, 0, channels);        // [B, C, H, W]
        var frames1 = Engine.TensorNarrow(input, 1, channels, channels); // [B, C, H, W]

        if (batch > 1 && SupportsBatchedEstimateFlow)
        {
            // One forward pass for the whole batch. Estimating per sample would run the entire flow
            // network `batch` times, which is the dominant cost of this method — enough to push
            // training tests over their time budget under parallel load.
            var batchedFlow = EstimateFlow(frames0, frames1);
            return batchedFlow.Rank == 3
                ? Engine.Reshape(
                    batchedFlow,
                    [1, batchedFlow.Shape[0], batchedFlow.Shape[1], batchedFlow.Shape[2]])
                : batchedFlow;
        }

        if (batch > 1)
        {
            // EstimateFlow is defined for a single frame pair, so estimate per sample and stack the
            // results rather than conflating samples. Correct but `batch` times the work; models that
            // accept a batched pair should opt into the fast path above.
            var perSample = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
            {
                var f0 = Engine.Reshape(
                    Engine.TensorNarrow(frames0, 0, b, 1), [channels, height, width]);
                var f1 = Engine.Reshape(
                    Engine.TensorNarrow(frames1, 0, b, 1), [channels, height, width]);
                var sampleFlow = EstimateFlow(f0, f1);
                perSample[b] = sampleFlow.Rank == 3
                    ? Engine.Reshape(
                        sampleFlow,
                        [1, sampleFlow.Shape[0], sampleFlow.Shape[1], sampleFlow.Shape[2]])
                    : sampleFlow;
            }

            return Engine.Concat(perSample, 0);
        }

        var frame0 = Engine.Reshape(frames0, [channels, height, width]);
        var frame1 = Engine.Reshape(frames1, [channels, height, width]);

        // EstimateFlow returns rank-3 [2, H, W] (single frame-pair flow field
        // per the public API contract). Promote to rank-4 [B, 2, H, W] so
        // the Predict output matches the model's training-time forward shape
        // — the test scaffold's CreateRandomTargetTensor (sized via
        // EffectiveOutputShape inferred from Predict) needs to align with
        // what the base class's TrainWithTape feeds into the loss function,
        // and the framework convention is batched tensors everywhere.
        // Without this, Predict reports [2, H, W] while ForwardForTraining
        // emits [B, 2, H, W]; MSE then computes a degenerate flat-span loss
        // whose gradient direction stays constant across iterations and the
        // memorization invariant flags the model as "loss not decreasing".
        var flow = EstimateFlow(frame0, frame1);
        if (flow.Rank == 3 && batch == 1)
        {
            return Engine.Reshape(flow, [1, flow.Shape[0], flow.Shape[1], flow.Shape[2]]);
        }
        return flow;
    }

    /// <summary>
    /// Training forward for flow models whose graph is not a sequential chain of <c>Layers</c>: splits the stacked
    /// pair ([2C, H, W] or [B, 2C, H, W]) and runs <see cref="EstimateFlow"/> on it, so training differentiates the
    /// same graph inference runs.
    /// </summary>
    protected Tensor<T> EstimateFlowFromStackedPair(Tensor<T> input)
    {
        bool unbatched = input.Rank == 3;
        if (unbatched)
            input = Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]]);
        if (input.Rank != 4 || input.Shape[1] % 2 != 0)
            throw new ArgumentException(
                "Expected a stacked frame pair [2*channels, height, width] or [batch, 2*channels, height, width].",
                nameof(input));
        int channels = input.Shape[1] / 2;
        var flow = EstimateFlow(Engine.TensorNarrow(input, 1, 0, channels), Engine.TensorNarrow(input, 1, channels, channels));
        if (flow.Rank == 3)
            flow = Engine.Reshape(flow, [1, flow.Shape[0], flow.Shape[1], flow.Shape[2]]);
        return unbatched ? Engine.Reshape(flow, [flow.Shape[1], flow.Shape[2], flow.Shape[3]]) : flow;
    }

    /// <summary>
    /// Re-links the typed optical-flow role layers to the layers the base already deserialized
    /// (trained, shape-resolved) instead of re-running InitializeLayers, which would allocate fresh
    /// random-init convolutions and leave the trained weights unused in <c>Layers</c> (the #1221-class
    /// "clone/load predicts from random init" bug). Shared by the flow models whose serialized layout
    /// is identical: <c>[featureExtract, ...processingBlocks (numLayers), outputConv]</c>.
    /// </summary>
    /// <param name="numLayers">Deserialized processing-block count (untrusted — validated here).</param>
    /// <param name="modelName">Model name, used only in diagnostic messages.</param>
    /// <param name="featureExtract">Receives the resolved feature-extractor convolution.</param>
    /// <param name="processingBlocks">Caller-owned list; cleared and refilled with the resolved blocks.</param>
    /// <param name="outputConv">Receives the resolved output convolution.</param>
    protected void RelinkOpticalFlowLayers(
        int numLayers,
        string modelName,
        out ConvolutionalLayer<T> featureExtract,
        List<ConvolutionalLayer<T>> processingBlocks,
        out ConvolutionalLayer<T> outputConv)
    {
        // Validate the untrusted deserialized count first: a negative value would slip past the size
        // check below (Layers.Count < negative is false) and then throw a raw IndexOutOfRangeException
        // at Layers[numLayers + 1]. The ctor already enforces numLayers > 0.
        if (numLayers < 0)
            throw new InvalidDataException($"{modelName} serialized layer count {numLayers} is invalid.");
        // Compare in long space: numLayers + 2 as unchecked int wraps negative for numLayers near
        // int.MaxValue, bypassing this guard and throwing a raw IndexOutOfRangeException at
        // Layers[numLayers + 1] below. (long)numLayers + 2 cannot overflow for any int input.
        if (Layers.Count < (long)numLayers + 2)
            throw new InvalidDataException(
                $"{modelName} serialized layer count {Layers.Count} is too small for {numLayers} processing blocks.");
        featureExtract = Layers[0] as ConvolutionalLayer<T>
            ?? throw new InvalidDataException($"{modelName} feature extractor layer is missing or has the wrong type.");
        processingBlocks.Clear();
        for (int i = 0; i < numLayers; i++)
        {
            processingBlocks.Add(Layers[i + 1] as ConvolutionalLayer<T>
                ?? throw new InvalidDataException($"{modelName} processing block {i} is missing or has the wrong type."));
        }
        outputConv = Layers[numLayers + 1] as ConvolutionalLayer<T>
            ?? throw new InvalidDataException($"{modelName} output layer is missing or has the wrong type.");
    }
}
