using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Abstract base class for video segmentation models that track and segment objects across frames.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Video segmentation extends image segmentation to temporal sequences.
/// The key challenge is maintaining consistent object identity across frames — tracking objects
/// as they move, get occluded, or change appearance.
///
/// Models extending this base class: SAM 2, Cutie, XMem, DEVA, EfficientTAM, UniVS.
/// </para>
/// </remarks>
public abstract partial class VideoSegmentationBase<T> : SegmentationModelBase<T>, IVideoSegmentation<T>, IVideoMaskPropagation<T>
{
    // protected and mutable so a derived model can read it and restore it on deserialization - see
    // PanopticSegmentationBase._numStuffClasses for why private/readonly makes a base unadoptable.
    protected int _maxTrackedObjects;

    /// <summary>
    /// Current frame index in the video sequence.
    /// </summary>
    protected int _currentFrameIndex;

    /// <summary>
    /// Whether tracking has been initialized with first-frame masks.
    /// </summary>
    protected bool _trackingInitialized;

    /// <summary>
    /// Object IDs currently being tracked.
    /// </summary>
    protected List<int> _trackedObjectIds = [];

    /// <inheritdoc/>
    public int MaxTrackedObjects => _maxTrackedObjects;

    /// <inheritdoc/>
    public virtual bool SupportsStreaming => true;

    /// <summary>
    /// Initializes the base in native (trainable) mode.
    /// </summary>
    protected VideoSegmentationBase(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        int numClasses,
        int maxTrackedObjects = 32)
        : base(architecture, optimizer, lossFunction, numClasses)
    {
        _maxTrackedObjects = maxTrackedObjects;
    }

    /// <summary>
    /// Initializes the base in ONNX (inference-only) mode.
    /// </summary>
    protected VideoSegmentationBase(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        int numClasses,
        int maxTrackedObjects = 32)
        : base(architecture, onnxModelPath, numClasses)
    {
        _maxTrackedObjects = maxTrackedObjects;
    }

    /// <inheritdoc/>
    public virtual void InitializeTracking(Tensor<T> frame, Tensor<T> masks, int[]? objectIds = null)
    {
        if (frame is null) throw new ArgumentNullException(nameof(frame));
        if (masks is null) throw new ArgumentNullException(nameof(masks));

        int numObjects = masks.Shape[0];
        if (numObjects > _maxTrackedObjects)
        {
            throw new ArgumentException(
                $"Number of objects ({numObjects}) exceeds maximum tracked objects ({_maxTrackedObjects}).",
                nameof(masks));
        }

        if (objectIds != null && objectIds.Length != numObjects)
        {
            throw new ArgumentException(
                $"Object IDs count ({objectIds.Length}) must match number of masks ({numObjects}).",
                nameof(objectIds));
        }

        _currentFrameIndex = 0;
        _trackingInitialized = true;

        if (objectIds != null)
        {
            _trackedObjectIds = [.. objectIds];
        }
        else
        {
            // Assign sequential IDs
            _trackedObjectIds = Enumerable.Range(1, numObjects).ToList();
        }

        InitializeTrackingInternal(frame, masks, [.. _trackedObjectIds]);
    }

    /// <summary>
    /// Model-specific tracking initialization with first-frame features and masks.
    /// </summary>
    protected abstract void InitializeTrackingInternal(Tensor<T> frame, Tensor<T> masks, int[] objectIds);

    /// <inheritdoc/>
    public virtual VideoSegmentationResult<T> PropagateToFrame(Tensor<T> frame)
    {
        if (!_trackingInitialized)
        {
            throw new InvalidOperationException(
                "Tracking has not been initialized. Call InitializeTracking() with a first-frame mask before propagating.");
        }

        int nextFrameIndex = _currentFrameIndex + 1;
        var result = PropagateToFrameInternal(frame, nextFrameIndex);
        _currentFrameIndex = nextFrameIndex;
        return result;
    }

    /// <summary>
    /// Model-specific mask propagation to the next frame.
    /// </summary>
    protected abstract VideoSegmentationResult<T> PropagateToFrameInternal(Tensor<T> frame, int frameIndex);

    /// <inheritdoc/>
    Tensor<T> IVideoMaskPropagation<T>.PropagateMask(Tensor<T> frames, Tensor<T> mask, int maskFrame) =>
        VideoMaskOps.Run(frames, mask, maskFrame, FollowsFromAnyFrame, GetType().Name.Split('`')[0],
            (video, regions) => FollowRegions(video, regions, maskFrame));

    /// <summary>Whether a region can be marked in any frame instead of only the first.</summary>
    private protected virtual bool FollowsFromAnyFrame => false;

    /// <summary>
    /// Follows regions <c>[objects, H, W]</c> through the frames <c>[1, C, H, W]</c>: each frame's probabilities
    /// <c>[objects, H, W]</c>. By default the model tracks frame by frame from the first one.
    /// </summary>
    private protected virtual IReadOnlyList<Tensor<T>> FollowRegions(List<Tensor<T>> frames, Tensor<T> regions, int maskFrame)
    {
        if (_trackingInitialized)
            throw new InvalidOperationException("The model is tracking another video. Call ResetTracking() first.");
        int objects = regions.Shape[0], height = regions.Shape[1], width = regions.Shape[2];
        Tensor<T> Frame(int i) => Engine.Reshape(frames[i], new[] { frames[i].Shape[1], height, width });
        bool training = IsTrainingMode;
        try
        {
            SetTrainingMode(false);
            InitializeTracking(Frame(0), regions);
            int[] ids = _trackedObjectIds.ToArray();
            var followed = new Tensor<T>[frames.Count];
            followed[0] = regions;
            for (int i = 1; i < frames.Count; i++)
            {
                // A model may find new objects or lose one, so the masks are found by their object's id.
                var result = PropagateToFrame(Frame(i));
                followed[i] = Engine.TensorConcatenate(ids.Select(id =>
                {
                    int row = Array.IndexOf(result.ObjectIds, id);
                    return row < 0
                        ? new Tensor<T>(new[] { 1, height, width })
                        : Engine.Reshape(Engine.TensorNarrow(result.Masks, 0, row, 1), new[] { 1, height, width });
                }).ToArray(), 0);
            }

            return followed;
        }
        finally
        {
            try
            {
                ResetTracking();
            }
            finally
            {
                SetTrainingMode(training);
            }
        }
    }

    /// <inheritdoc/>
    public abstract void AddCorrection(int objectId, Tensor<T> correctionMask);

    /// <inheritdoc/>
    public virtual void ResetTracking()
    {
        _currentFrameIndex = 0;
        _trackingInitialized = false;
        _trackedObjectIds.Clear();
        ResetTrackingInternal();
    }

    /// <summary>
    /// Model-specific cleanup of tracking memory and state.
    /// </summary>
    protected abstract void ResetTrackingInternal();
}
