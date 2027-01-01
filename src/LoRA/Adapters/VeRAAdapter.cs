using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// VeRA (Vector-based Random Matrix Adaptation) adapter - an extreme parameter-efficient variant of LoRA.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// VeRA achieves 10x fewer trainable parameters than standard LoRA by:
/// - Using a single pair of random low-rank matrices (A and B) shared across ALL layers
/// - Freezing these shared matrices (they are never trained)
/// - Training only small scaling vectors (d and b) that are specific to each layer
/// </para>
/// <para>
/// The forward computation is: output = base_layer(input) + d * (B * A * input) * b
/// where d and b are trainable vectors, and A and B are frozen shared matrices.
/// </para>
/// <para><b>For Beginners:</b> VeRA is an ultra-efficient version of LoRA for extreme memory constraints.
///
/// Think of the difference this way:
/// - Standard LoRA: Each layer has its own pair of small matrices (A and B) that are trained
/// - VeRA: ALL layers share the same random matrices (A and B) which are frozen. Only tiny
///   scaling vectors are trained per layer.
///
/// Example parameter comparison for a 1000x1000 layer with rank=8:
/// - Full fine-tuning: 1,000,000 parameters
/// - Standard LoRA (rank=8): 16,000 parameters (98.4% reduction)
/// - VeRA (rank=8): ~1,600 parameters (99.84% reduction) - 10x fewer than LoRA!
///
/// Trade-offs:
/// - ✅ Extreme parameter efficiency (10x fewer than LoRA)
/// - ✅ Very low memory footprint
/// - ✅ Shared matrices reduce storage when adapting many layers
/// - ⚠️ Slightly less flexible than standard LoRA (shared random projection)
/// - ⚠️ Performance may be marginally lower than LoRA in some cases
///
/// When to use VeRA:
/// - Extreme memory constraints (mobile, edge devices)
/// - Fine-tuning many layers with limited resources
/// - Rapid prototyping with minimal parameter overhead
/// - When LoRA is still too expensive
/// </para>
/// </remarks>
[AutoParameters]
public partial class VeRAAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Seed of the shared projections when <see cref="InitializeSharedMatrices"/> was not called (PEFT's
    /// <c>projection_prng_key</c> default).
    /// </summary>
    private const int DefaultProjectionSeed = 0;

    private static readonly object _initLock = new object();

    private static int? _sharedSeed;

    // The frozen random matrices in use, held weakly so they go away with the last adapter that reads them. Each matrix is
    // drawn line by line along its layer-sized axis, so the matrix for a small layer is the start of the one for a large
    // layer: layers of every size share one pair, as in PEFT, without the largest size being known in advance.
    private static readonly Dictionary<(int Seed, int Rank, int Size, bool IsB), WeakReference<Tensor<T>>> _projections = new();

    /// <summary>Seed this adapter's frozen matrices are drawn from. Saved with the adapter, unlike the matrices.</summary>
    private int _projectionSeed;

    [Scratch]
    private Tensor<T>? _projectionA;

    [Scratch]
    private Tensor<T>? _projectionB;

    /// <summary>Frozen random matrix A [inputSize, rank].</summary>
    private Tensor<T> ProjectionA => _projectionA ??= SharedProjection(_projectionSeed, _scalingVectorB.Length, GetInputShape()[0], isB: false);

    /// <summary>Frozen random matrix B [rank, outputSize].</summary>
    private Tensor<T> ProjectionB => _projectionB ??= SharedProjection(_projectionSeed, _scalingVectorB.Length, _scalingVectorD.Length, isB: true);

    private static Tensor<T> SharedProjection(int seed, int rank, int size, bool isB)
    {
        lock (_initLock)
        {
            var key = (seed, rank, size, isB);
            if (_projections.TryGetValue(key, out var held) && held.TryGetTarget(out var existing)) return existing;

            var rng = RandomHelper.CreateSeededRandom(isB ? unchecked(seed + 0x5bd1e995) : seed);
            double stddev = Math.Sqrt(1.0 / rank);
            var values = new double[size * rank];
            for (int line = 0; line < size; line++)
            {
                for (int r = 0; r < rank; r++)
                    values[isB ? r * size + line : line * rank + r] = rng.NextGaussian() * stddev;
            }

            var matrix = new Tensor<double>(isB ? [rank, size] : [size, rank], new Vector<double>(values)).Cast<T>();
            // Drawn by the first forward, which may be inside a training step that frees what it created.
            TensorScope.Detach(matrix);
            _projections[key] = new WeakReference<Tensor<T>>(matrix);
            return matrix;
        }
    }

    /// <summary>The seed this adapter's frozen matrices come from.</summary>
    internal int ProjectionSeed => _projectionSeed;

    /// <summary>Redraws this adapter's frozen matrices from the seed it was saved with.</summary>
    internal void UseProjectionSeed(int seed)
    {
        _projectionSeed = seed;
        _projectionA = null;
        _projectionB = null;
    }

    /// <inheritdoc/>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ProjectionSeed"] = _projectionSeed.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    /// <summary>
    /// Initial value of the rank-sized scaling vector (the paper's and PEFT's d_initial).
    /// </summary>
    private const double InitialRankScaling = 0.1;

    /// <summary>
    /// Scaling vector d (outputSize) - trainable per-layer parameter.
    /// </summary>
    /// <remarks>
    /// This vector scales the output of the shared matrices on a per-dimension basis (the paper's b).
    /// It is initialized to zero, as in Kopiczko et al. (2024) and PEFT, so VeRA has no effect initially.
    /// Reassigned with correct size in CreateLoRALayer() which is called by the base constructor.
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _scalingVectorD = new Tensor<T>([0]);

    /// <summary>
    /// Scaling vector b (rank) - trainable per-layer parameter.
    /// </summary>
    /// <remarks>
    /// This vector scales the intermediate rank-dimensional representation (the paper's d).
    /// It is initialized to d_initial = 0.1, as in Kopiczko et al. (2024) and PEFT.
    /// Reassigned with correct size in CreateLoRALayer() which is called by the base constructor.
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _scalingVectorB = new Tensor<T>([0]);

    /// <summary>
    /// Gradient for scaling vector d computed during backpropagation.
    /// </summary>
    [Scratch]
    private Vector<T>? _scalingVectorDGradient;

    /// <summary>
    /// Gradient for scaling vector b computed during backpropagation.
    /// </summary>
    [Scratch]
    private Vector<T>? _scalingVectorBGradient;

    /// <summary>
    /// Initializes a new VeRA adapter wrapping an existing layer.
    /// </summary>
    /// <param name="baseLayer">The layer to adapt with VeRA.</param>
    /// <param name="rank">The rank of the low-rank decomposition (shared across all VeRA layers).</param>
    /// <param name="alpha">The scaling factor (defaults to rank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training.</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when rank is invalid.</exception>
    /// <remarks>
    /// <para>
    /// All VeRA adapters of one rank read the same frozen random matrices, whatever the size of their layers.
    /// Call <see cref="InitializeSharedMatrices"/> first to draw them from a seed of your own.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a VeRA adapter for a layer.
    ///
    /// Parameters:
    /// - baseLayer: The layer you want to adapt
    /// - rank: How much compression (lower = fewer parameters)
    /// - alpha: How strong the VeRA adaptation is
    /// - freezeBaseLayer: Whether to lock the original layer's weights (usually true)
    /// </para>
    /// </remarks>
    public VeRAAdapter(ILayer<T> baseLayer, int rank, double alpha = -1, bool freezeBaseLayer = true)
        : base(baseLayer, rank, alpha, freezeBaseLayer)
    {
        if (baseLayer == null)
        {
            throw new ArgumentNullException(nameof(baseLayer));
        }

        lock (_initLock) _projectionSeed = _sharedSeed ?? DefaultProjectionSeed;
        // Only the two vectors are trained; the standard factors the base class made are not part of VeRA.
        FreezeSubLayerParameters(_loraLayer);

        // Note: Scaling vectors are already initialized in CreateLoRALayer() which runs before this point.
        // This is necessary because the base constructor accesses ParameterCount which uses the scaling vectors.

    }

    /// <summary>
    /// Initializes the shared random matrices used by all VeRA adapters.
    /// </summary>
    /// <param name="inputSize">The input dimension for the layers.</param>
    /// <param name="outputSize">The output dimension for the layers.</param>
    /// <param name="rank">The rank of the low-rank decomposition.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// Chooses the seed of the shared matrices A and B, which are frozen (never trained), for the adapters created
    /// after this call. The sizes do not limit which layers can be adapted.
    /// </para>
    /// <para>
    /// The shared matrices are initialized with Gaussian random values similar to Kaiming initialization.
    /// An adapter saves the seed, so a reloaded model draws the same matrices.
    /// </para>
    /// <para><b>For Beginners:</b> Call this once at the start before creating any VeRA layers:
    ///
    /// // Initialize shared random matrices (do this once)
    /// VeRAAdapter&lt;double&gt;.InitializeSharedMatrices(inputSize: 784, outputSize: 128, rank: 8);
    ///
    /// // Now create VeRA adapters (they will use the shared matrices)
    /// var adapter1 = new VeRAAdapter&lt;double&gt;(layer1, rank: 8);
    /// var adapter2 = new VeRAAdapter&lt;double&gt;(layer2, rank: 8);
    ///
    /// All adapters share the same random A and B matrices, saving memory!
    /// </para>
    /// </remarks>
    public static void InitializeSharedMatrices(int inputSize, int outputSize, int rank, int? seed = null)
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));
        if (rank <= 0) throw new ArgumentOutOfRangeException(nameof(rank));
        lock (_initLock) _sharedSeed = seed ?? RandomHelper.CreateSecureRandom().Next();
    }

    /// <summary>
    /// Resets the shared matrices (useful for testing or reinitializing).
    /// </summary>
    public static void ResetSharedMatrices()
    {
        lock (_initLock)
        {
            _sharedSeed = null;
            _projections.Clear();
        }
    }

    /// <summary>
    /// Gets whether the shared matrices have been initialized.
    /// </summary>
    public static bool AreSharedMatricesInitialized => _sharedSeed.HasValue;

    /// <summary>
    /// Creates a VeRA-specific layer (not used since VeRA doesn't use LoRALayer).
    /// </summary>
    /// <remarks>
    /// VeRA doesn't use the standard LoRALayer, so this creates a dummy layer.
    /// The actual VeRA computation is handled in Forward() and Backward() methods.
    /// This method also initializes the scaling vectors (must happen before ParameterCount is accessed).
    /// </remarks>
    protected override LoRALayer<T> CreateLoRALayer(int rank, double alpha)
    {
        // VeRA doesn't use a standard LoRA layer, but we need to satisfy the base class
        // Create a minimal LoRA layer that won't be used
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // IMPORTANT: Initialize scaling vectors here because this is called from the base constructor
        // BEFORE ParameterCount is accessed. If we wait until the VeRAAdapter constructor body,
        // the base constructor will try to access ParameterCount which uses these vectors, causing NullReferenceException.
        // The output-sized vector starts at zero so the adapter starts as the base layer; the
        // rank-sized vector starts at d_initial so the output-sized vector receives a gradient.
        _scalingVectorD = new Tensor<T>([outputSize]);
        _scalingVectorB = Tensor<T>.CreateDefault([rank], NumOps.FromDouble(InitialRankScaling));

        return new LoRALayer<T>(inputSize, outputSize, rank, alpha);
    }

    /// <summary>
    /// Performs the forward pass through the VeRA adapter.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Sum of base layer output and VeRA output.</returns>
    /// <remarks>
    /// <para>
    /// The VeRA forward pass computes: output = base_layer(input) + d * (B * A * input) * b * scaling
    /// where d and b are trainable scaling vectors, A and B are frozen shared matrices,
    /// and scaling = alpha/rank.
    /// </para>
    /// <para><b>For Beginners:</b> This processes input through both the original layer and the VeRA adaptation:
    /// 1. Base layer processes the input (original behavior)
    /// 2. VeRA computes: input → A (shared) → b (scale) → B (shared) → d (scale)
    /// 3. The outputs are added together
    ///
    /// The key difference from standard LoRA: A and B are shared and frozen, only d and b are trained!
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Forward through base layer
        Tensor<T> baseOutput = _baseLayer.Forward(input);

        // VeRA forward: d * (B * A * input) * b * scaling
        int inputSize = input.Shape[input.Shape.Length - 1];
        int batchSize = input.Length / inputSize; // every row of a batch, and every step of a sequence
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Compute: input * A (shared, frozen) → [batchSize, rank]
        Tensor<T> afterA = Engine.TensorMatMul(
            Engine.Reshape(AdapterInput(input), [batchSize, inputSize]),
            ProjectionA);

        // Apply scaling vector b element-wise: afterA * diag(b) → [batchSize, rank]
        Tensor<T> afterB = Engine.TensorMultiply(afterA, Engine.Reshape(_scalingVectorB, [1, _scalingVectorB.Length]));

        // Compute: afterB * B (shared, frozen) → [batchSize, outputSize]
        Tensor<T> afterSharedB = Engine.TensorMatMul(
            afterB,
            ProjectionB);

        // Apply scaling vector d element-wise: afterSharedB * diag(d) → [batchSize, outputSize]
        Tensor<T> afterD = Engine.TensorMultiply(afterSharedB, Engine.Reshape(_scalingVectorD, [1, outputSize]));

        // Apply alpha/rank scaling
        T scaling = NumOps.Divide(NumOps.FromDouble(Alpha), NumOps.FromDouble(Rank));
        Tensor<T> veraOutput = Engine.TensorMultiplyScalar(afterD, scaling);

        // Sum base output and VeRA output
        Tensor<T> result = Engine.TensorAdd(baseOutput, Engine.Reshape(veraOutput, baseOutput._shape));

        return result;
    }

    /// <summary>
    /// Updates parameters using the specified learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    /// <remarks>
    /// VeRA only updates the scaling vectors d and b. The shared matrices A and B remain frozen.
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        if (_scalingVectorDGradient == null || _scalingVectorBGradient == null)
        {
            return;
        }

        // Update scaling vectors d and b: v -= learningRate * dv
        Engine.TensorSubtractInPlace(_scalingVectorD, Tensor<T>.FromVector(Engine.Multiply(_scalingVectorDGradient, learningRate)));
        Engine.TensorSubtractInPlace(_scalingVectorB, Tensor<T>.FromVector(Engine.Multiply(_scalingVectorBGradient, learningRate)));

        // Update base layer if not frozen
        if (!_freezeBaseLayer)
        {
            _baseLayer.UpdateParameters(learningRate);
        }

    }

    /// <summary>
    /// Merges the VeRA adaptation into the base layer and returns the merged layer.
    /// </summary>
    /// <returns>A new layer with VeRA weights merged into the base layer's weights.</returns>
    /// <remarks>
    /// <para>
    /// This computes the full weight contribution from VeRA: W_vera = d * B * A * b * scaling,
    /// and adds it to the base layer's weights.
    /// </para>
    /// <para><b>For Beginners:</b> This "bakes in" the VeRA adaptation for deployment.
    /// After training, you can merge the adaptation into the original weights for faster inference.
    /// The merged layer will behave identically but without the VeRA overhead.
    /// </para>
    /// </remarks>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // Support DenseLayer and FullyConnectedLayer
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException("VeRAAdapter currently only supports DenseLayer or FullyConnectedLayer base layers");
        }

        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];
        int rank = _scalingVectorB.Length;

        // Compute VeRA weight contribution: d * B * A * b * scaling
        T scaling = NumOps.Divide(NumOps.FromDouble(Alpha), NumOps.FromDouble(Rank));

        // First apply b scaling to A: A_scaled = A * diag(b)
        Tensor<T> aScaled = Engine.TensorMultiply(
            ProjectionA, Engine.Reshape(_scalingVectorB, [1, rank]));

        // Multiply by B: intermediate = A_scaled * B
        Tensor<T> intermediate = Engine.TensorMatMul(aScaled, ProjectionB);

        // Apply d scaling: W_vera = intermediate * diag(d) * scaling ([inputSize, outputSize])
        Matrix<T> veraWeights = Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(intermediate, Engine.Reshape(_scalingVectorD, [1, outputSize])), scaling).ToMatrix();

        // Get base layer parameters
        Vector<T> baseParams = _baseLayer.GetParameters();
        int weightCount = inputSize * outputSize;

        // Merge weights. DenseLayer stores its weights input-major and FullyConnectedLayer
        // output-major ([outputSize, inputSize]), so the latter uses the transpose.
        // Biases are kept unchanged.
        bool isOutputMajor = _baseLayer is FullyConnectedLayer<T>;
        Vector<T> mergedParams = AddFlatWeightsToParameters(
            baseParams, isOutputMajor ? veraWeights.Transpose() : veraWeights, weightCount);

        // Use helper method to clone base layer and preserve activation function
        return CreateMergedLayerWithClone(mergedParams);
    }

    /// <summary>
    /// Resets the internal state of the VeRA adapter.
    /// </summary>
    public override void ResetState()
    {
        _baseLayer.ResetState();
        _scalingVectorDGradient = null;
        _scalingVectorBGradient = null;
    }
}
