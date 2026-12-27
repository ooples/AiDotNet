using AiDotNet.Helpers;
// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.PointCloud.Layers;

/// <summary>
/// Implements a Transformation Network (T-Net) for learning spatial transformations of point clouds.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> T-Net learns to align and normalize point clouds before processing.
///
/// What T-Net does:
/// - Learns a transformation matrix to apply to input points
/// - Aligns point clouds to a canonical orientation
/// - Makes the network more robust to rotations and translations
/// - Helps the network focus on shape rather than orientation
///
/// How it works:
/// 1. Takes point cloud as input
/// 2. Processes it through small neural network
/// 3. Outputs a transformation matrix (e.g., 3x3 for spatial, KxK for feature)
/// 4. Applies this matrix to transform the input
///
/// Two types of T-Net in PointNet:
/// - Input T-Net: 3x3 matrix to align XYZ coordinates
/// - Feature T-Net: KxK matrix to align high-dimensional features
///
/// Benefits:
/// - Achieves invariance to rigid transformations
/// - Normalizes point cloud orientation
/// - Improves classification and segmentation accuracy
///
/// Example:
/// - Input: Point cloud that might be rotated randomly
/// - T-Net learns: "Rotate this cloud 45 degrees to align it"
/// - Output: Aligned point cloud in standard orientation
/// </remarks>
// One cloud as [points, features] - the form the constructor declares, base([0, numFeatures], [0, numFeatures]) - or a batch
// of them as [clouds, points, features]. Every cloud of a batch gets its own transform.
//
// The point axis is Length rather than Time: the ordering of points in a cloud carries no temporal
// meaning, and nothing here masks or recurs over it.
//
// SHAPE-PRESERVING despite the name "transformation network". The predicted matrix is
// _transformDim x _transformDim and is applied to the LEADING _transformDim features only; the
// remaining features (numFeatures > transformDim) are concatenated back unchanged. So
// ApplyTransformation returns the input's own dimensions. _transformDim sizes an internal matrix, not the output, which is why it does not appear
// in this contract. Matching layouts let the generator derive Same(role) for both axes.
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features, Direction = TensorLayoutDirection.Input, BatchOptional = true,
    Note = "Point clouds as [clouds, numPoints, numFeatures], or one as [numPoints, numFeatures]; the first _transformDim features are the transformed coordinates.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features, Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[AutoParameters]
public partial class TNetLayer<T> : LayerBase<T>, ILayerSerializationExtras<T>, IShapeContract
{
    private readonly int _transformDim; // Dimension of transformation (e.g., 3 for XYZ, 64 for features)
    private readonly int _numFeatures;
    private readonly int[] _mlpChannels;
    private readonly int[] _fcChannels;
    private readonly List<ILayer<T>> _mlpLayers;
    private readonly List<ILayer<T>> _fcLayers;
    private readonly MaxPoolingLayer<T> _maxPooling;
    private Tensor<T>? _transformMatrix;
    private Tensor<T>? _pendingOrthogonalityLoss;

    /// <summary>
    /// Initializes a new instance of the TNetLayer class.
    /// </summary>
    /// <param name="transformDim">Dimension of the transformation matrix (3 for spatial, higher for features).</param>
    /// <param name="numFeatures">Number of feature channels in the input.</param>
    /// <param name="mlpChannels">Per-point MLP channels used before global pooling.</param>
    /// <param name="fcChannels">Fully connected channels used to predict the transformation.</param>
    /// <remarks>
    /// <b>For Beginners:</b> Creates a T-Net that learns transformations for point clouds.
    ///
    /// Parameters:
    /// - transformDim: Size of transformation matrix
    ///   - Use 3 for spatial transformation of XYZ coordinates (learns 3x3 matrix)
    ///   - Use 64, 128, etc. for feature transformation (learns KxK matrix)
    /// - numFeatures: How many features each point has
    ///
    /// The T-Net internally uses:
    /// - Convolution layers to process point features
    /// - Max pooling to get global information
    /// - Fully connected layers to predict transformation matrix
    ///
    /// Example:
    /// - TNetLayer(3, 3): Spatial transformer for XYZ coordinates
    /// - TNetLayer(64, 64): Feature transformer for 64-dimensional features
    /// </remarks>
    public TNetLayer(int transformDim, int numFeatures, int[]? mlpChannels = null, int[]? fcChannels = null)
        : base([0, numFeatures], [0, numFeatures])
    {
        if (transformDim <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(transformDim), "Transform dimension must be positive.");
        }
        if (numFeatures <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numFeatures), "Number of features must be positive.");
        }
        if (transformDim > numFeatures)
        {
            throw new ArgumentOutOfRangeException(nameof(transformDim), "Transform dimension must be <= number of features.");
        }

        _transformDim = transformDim;
        _numFeatures = numFeatures;
        _mlpLayers = [];
        _fcLayers = [];

        _mlpChannels = ValidateChannelArray(
            mlpChannels ?? new[] { 64, 128, 1024 }, nameof(mlpChannels));
        _fcChannels = ValidateChannelArray(
            fcChannels ?? new[] { 512, 256 }, nameof(fcChannels));

        int inputChannels = numFeatures;
        foreach (var outChannels in _mlpChannels)
        {
            _mlpLayers.Add(new PointConvolutionLayer<T>(inputChannels, outChannels, new IdentityActivation<T>()));
            _mlpLayers.Add(PointNormalization.Create<T>(outChannels));
            _mlpLayers.Add(new ActivationLayer<T>((IActivationFunction<T>)new ReLUActivation<T>()));
            inputChannels = outChannels;
        }

        _maxPooling = new MaxPoolingLayer<T>(inputChannels);

        int fcInput = inputChannels;
        foreach (var hidden in _fcChannels)
        {
            _fcLayers.Add(new DenseLayer<T>(hidden, activationFunction: new IdentityActivation<T>()));
            _fcLayers.Add(PointNormalization.Create<T>(hidden));
            _fcLayers.Add(new ActivationLayer<T>((IActivationFunction<T>)new ReLUActivation<T>()));
            fcInput = hidden;
        }

        // The reference PointNet (transform_nets.py) initialises the transform regressor with zero
        // weights and a zero output, so the predicted matrix starts EXACTLY at the identity that
        // BuildTransformMatrix adds: the T-Net begins as a no-op and learns away from it. A randomly
        // initialised regressor instead started the 3x3 input transform near
        // [[2.39, 2.23, 0.10], [3.20, 0.87, 0.70], [-0.17, 0.78, 1.46]] - a random shear of the cloud.
        int outputDim = _transformDim * _transformDim;
        _fcLayers.Add(new DenseLayer<T>(outputDim, (IActivationFunction<T>)new IdentityActivation<T>(),
            new AiDotNet.Initialization.ZeroInitializationStrategy<T>()));

        Parameters = GetParameters();
    }

    // Sub-layer registration was hand-written here because this class was not partial, so
    // TrainableParameterGenerator emitted no EnsureSubLayersRegistered() for it. It is partial now
    // and the generator supplies that method, which collided with this copy (CS0102). The
    // generated version registers the same children -- the _mlpLayers and _fcLayers collections and
    // _maxPooling -- from EnsureInitialized, exactly as this did.
    //
    // The timing note this comment carried is preserved and still respected: registration must NOT
    // happen in the constructor, because that puts the children in front of the pre-step
    // buffer-view save/restore walk alongside the parent that already handles them, which silently
    // breaks training. The generator registers lazily, never from a constructor.

    /// <summary>
    /// The orthogonality regularizer <c>||I - A A^T||_F^2</c> of the transform the most recent
    /// training forward predicted, as a tape-connected one-element tensor; null outside training.
    /// Reading it clears it, so a later step can never re-add a term from an earlier graph.
    /// </summary>
    /// <remarks>
    /// PointNet (Qi et al. 2017, Sec. 4.2) adds this term, weighted by 0.001, for the feature
    /// transform so that the high-dimensional alignment stays close to orthogonal and loses no
    /// information. The owning model decides which T-Nets it applies to and with what weight.
    /// </remarks>
    internal Tensor<T>? TakeOrthogonalityRegularizer()
    {
        var term = _pendingOrthogonalityLoss;
        _pendingOrthogonalityLoss = null;
        return term;
    }

    /// <summary>
    /// The transform matrix the most recent forward applied: <c>[transformDim, transformDim]</c> for one cloud,
    /// <c>[clouds, transformDim, transformDim]</c> for a batch.
    /// </summary>
    internal Tensor<T>? LastTransform => _transformMatrix;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);

        Tensor<T> features = input;
        foreach (var layer in _mlpLayers)
        {
            features = layer.Forward(features);
        }

        features = _maxPooling.Forward(features);

        Tensor<T> transformVector = features;
        foreach (var layer in _fcLayers)
        {
            transformVector = layer.Forward(transformVector);
        }

        var transform = BuildTransformMatrix(transformVector, isBatch: input.Rank == 3);
        _transformMatrix = transform;
        _pendingOrthogonalityLoss = IsTrainingMode ? OrthogonalityRegularizer(transform) : null;

        // Apply transformation to input
        return ApplyTransformation(input, transform);
    }

    /// <summary>
    /// <c>A = reshape(fc_out, [K, K]) + I</c>, built from engine operations so the gradient reaches the
    /// T-Net's own MLP and FC weights.
    /// </summary>
    /// <remarks>
    /// The previous version copied the FC output element by element into a <c>Matrix&lt;T&gt;</c> and
    /// multiplied in scalar loops into a fresh array. Neither step was recorded on the tape, so after a
    /// training step both T-Nets AND every layer in front of the feature T-Net moved by exactly 0.
    /// </remarks>
    private Tensor<T> BuildTransformMatrix(Tensor<T> transformVector, bool isBatch)
    {
        int expected = _transformDim * _transformDim;
        int clouds = isBatch ? transformVector.Shape[0] : 1;
        if (transformVector.Length != clouds * expected)
        {
            throw new InvalidOperationException("Transform vector has unexpected length.");
        }

        return isBatch
            ? Engine.TensorAdd(Engine.Reshape(transformVector, [clouds, _transformDim, _transformDim]), CreateIdentities(clouds))
            : Engine.TensorAdd(Engine.Reshape(transformVector, [_transformDim, _transformDim]), CreateIdentity(_transformDim));
    }

    /// <summary>
    /// <c>||I - A A^T||_F^2</c> on the tape, as a one-element tensor. A batch gives the average over its clouds, as the
    /// classification loss does, so the weight of the term does not depend on the batch size.
    /// </summary>
    private Tensor<T> OrthogonalityRegularizer(Tensor<T> transform)
    {
        if (transform.Rank == 3)
        {
            int clouds = transform.Shape[0];
            var grams = Engine.BatchMatMul(transform, Engine.TensorPermute(transform, [0, 2, 1]));
            var deviations = Engine.TensorSubtract(CreateIdentities(clouds), grams);
            var sum = Engine.ReduceSum(Engine.TensorMultiply(deviations, deviations), [0, 1, 2], keepDims: false);
            return Engine.TensorMultiplyScalar(Engine.Reshape(sum, [1]), NumOps.FromDouble(1.0 / clouds));
        }

        var gram = Engine.TensorMatMul(transform, Engine.TensorTranspose(transform));
        var deviation = Engine.TensorSubtract(CreateIdentity(_transformDim), gram);
        var squared = Engine.TensorMultiply(deviation, deviation);
        return Engine.Reshape(Engine.ReduceSum(squared, [0, 1], keepDims: false), [1]);
    }

    /// <summary>One identity matrix per cloud, <c>[clouds, transformDim, transformDim]</c>.</summary>
    private Tensor<T> CreateIdentities(int clouds) => Engine.TensorBroadcastTo(
        Engine.Reshape(CreateIdentity(_transformDim), [1, _transformDim, _transformDim]), [clouds, _transformDim, _transformDim]);

    private static Tensor<T> CreateIdentity(int size)
    {
        var identity = new Tensor<T>([size, size]);
        var span = identity.AsWritableSpan();
        var one = MathHelper.GetNumericOperations<T>().One;
        for (int i = 0; i < size; i++)
        {
            span[i * size + i] = one;
        }

        return identity;
    }

    /// <summary>
    /// <c>out[:, :K] = x[:, :K] A</c> (each point's leading K features times the transform) with the
    /// remaining features passed through, all on the tape.
    /// </summary>
    private Tensor<T> ApplyTransformation(Tensor<T> input, Tensor<T> transform)
    {
        if (input.Rank == 3)
        {
            var (clouds, points, width) = (input.Shape[0], input.Shape[1], input.Shape[2]);
            if (width == _transformDim) return Engine.BatchMatMul(input, transform);

            var moved = Engine.TensorSlice(input, [0, 0, 0], [clouds, points, _transformDim]);
            var kept = Engine.TensorSlice(input, [0, 0, _transformDim], [clouds, points, width - _transformDim]);
            return Engine.Concat([Engine.BatchMatMul(moved, transform), kept], 2);
        }

        int numPoints = input.Shape[0];
        int numFeatures = input.Shape[1];
        if (numFeatures == _transformDim)
        {
            return Engine.TensorMatMul(input, transform);
        }

        var leading = Engine.TensorSlice(input, [0, 0], [numPoints, _transformDim]);
        var remaining = Engine.TensorSlice(input, [0, _transformDim], [numPoints, numFeatures - _transformDim]);
        return Engine.Concat([Engine.TensorMatMul(leading, transform), remaining], 1);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in _mlpLayers)
        {
            layer.UpdateParameters(learningRate);
        }
        foreach (var layer in _fcLayers)
        {
            layer.UpdateParameters(learningRate);
        }
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        foreach (var layer in _mlpLayers)
        {
            layer.ClearGradients();
        }
        foreach (var layer in _fcLayers)
        {
            layer.ClearGradients();
        }
    }

    /// <inheritdoc />
    public override void UpdateParameters(Vector<T> parameters)
    {
        int offset = 0;
        foreach (var layer in _mlpLayers)
        {
            int layerParameterCount = checked((int)layer.ParameterCount);
            if (layerParameterCount > 0)
            {
                var layerParameters = parameters.SubVector(offset, layerParameterCount);
                layer.UpdateParameters(layerParameters);
                offset += layerParameterCount;
            }
        }

        foreach (var layer in _fcLayers)
        {
            int layerParameterCount = checked((int)layer.ParameterCount);
            if (layerParameterCount > 0)
            {
                var layerParameters = parameters.SubVector(offset, layerParameterCount);
                layer.UpdateParameters(layerParameters);
                offset += layerParameterCount;
            }
        }

        Parameters = parameters;
    }
    /// <inheritdoc />
    public override void ResetState()
    {
        _transformMatrix = null;
        _pendingOrthogonalityLoss = null;

        foreach (var layer in _mlpLayers)
        {
            layer.ResetState();
        }
        foreach (var layer in _fcLayers)
        {
            layer.ResetState();
        }

        _maxPooling.ResetState();
    }

    /// <summary>
    /// The metadata key that says the MLP and fully connected layers are normalized. A T-Net saved before they were has
    /// another set of layers, so its values would land in the wrong ones; reading one without this key is refused.
    /// </summary>
    internal const string NormalizedKey = "TNet_BatchNormalization";

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata[NormalizedKey] = bool.TrueString;
        return metadata;
    }

    // The running statistics of the batch normalizations are not trainable, so the parameter vector does not carry them.
    // Without them a saved or copied T-Net would answer differently from the trained one.
    int ILayerSerializationExtras<T>.ExtraParameterCount => Statistics().Sum(s => s.ExtraParameterCount);

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters() =>
        new(Statistics().SelectMany(s => s.GetExtraParameters().ToArray()).ToArray());

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        int expected = Statistics().Sum(s => s.ExtraParameterCount);
        if (extraParameters.Length != expected)
        {
            throw new ArgumentException($"A T-Net of this size has {expected} running statistics, but {extraParameters.Length} were given.", nameof(extraParameters));
        }

        int offset = 0;
        foreach (var layer in Statistics())
        {
            int count = layer.ExtraParameterCount;
            layer.SetExtraParameters(extraParameters.SubVector(offset, count));
            offset += count;
        }
    }

    private IEnumerable<ILayerSerializationExtras<T>> Statistics() =>
        _mlpLayers.Concat(_fcLayers).OfType<BatchNormalizationLayer<T>>();

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    private static int[] ValidateChannelArray(int[] values, string paramName)
    {
        if (values.Length == 0)
        {
            throw new ArgumentException("Channel array must not be empty.", paramName);
        }
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] <= 0)
            {
                throw new ArgumentOutOfRangeException(paramName, "Channel sizes must be positive.");
            }
        }

        return (int[])values.Clone();
    }
}
