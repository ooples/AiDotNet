using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// Tied-LoRA adapter - LoRA with weight tying for extreme parameter efficiency across deep networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Tied-LoRA achieves even greater parameter efficiency than standard LoRA by:
/// - Sharing the same LoRA matrices (A and B) across multiple layers
/// - Training only layer-specific scaling factors
/// - Particularly effective for very deep networks with many similar layers
/// </para>
/// <para>
/// The forward computation is: output = base_layer(input) + layerScaling * (B_shared * A_shared * input)
/// where layerScaling is a trainable scalar unique to each layer, and A and B are shared trainable matrices.
/// </para>
/// <para><b>For Beginners:</b> Tied-LoRA is an ultra-efficient variant of LoRA for deep networks.
///
/// Think of the difference this way:
/// - Standard LoRA: Each layer has its own pair of small matrices (A and B) that are trained
/// - VeRA: ALL layers share the same random matrices (A and B) which are frozen. Only tiny
///   scaling vectors are trained per layer.
/// - Tied-LoRA: ALL layers share the same matrices (A and B) which ARE trained. Only a single
///   scaling factor is trained per layer.
///
/// Example parameter comparison for 10 layers of 1000x1000 with rank=8:
/// - Full fine-tuning: 10,000,000 parameters
/// - Standard LoRA (rank=8): 160,000 parameters (10 layers × 16,000 params each)
/// - Tied-LoRA (rank=8): ~16,010 parameters (shared 16,000 + 10 scaling factors)
///
/// Benefits of Tied-LoRA:
/// - ✅ Extreme parameter efficiency for deep networks (scales with depth)
/// - ✅ Shared matrices enforce consistency across layers
/// - ✅ Still trainable (unlike VeRA's frozen matrices)
/// - ✅ Very low memory footprint
/// - ✅ Faster training (fewer parameters to update)
///
/// Trade-offs:
/// - ⚠️ Less flexible than standard LoRA (shared adaptation across layers)
/// - ⚠️ Assumes layers benefit from similar adaptations
/// - ⚠️ May underperform standard LoRA on heterogeneous architectures
///
/// When to use Tied-LoRA:
/// - Very deep networks (transformers with many similar layers)
/// - Extreme memory constraints
/// - When layers have similar structure and function
/// - Rapid prototyping with minimal parameter overhead
/// - Fine-tuning massive models (GPT, BERT-style architectures)
///
/// Research insight: Tied-LoRA works well because in deep networks, many layers learn similar
/// transformations. By sharing the LoRA matrices and only varying the strength per layer,
/// we capture most of the adaptation capability with minimal parameters.
/// </para>
/// </remarks>
[AutoParameters]
public partial class TiedLoRAAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Shared trainable matrix A (inputSize × rank) used by all Tied-LoRA adapters.
    /// </summary>
    /// <remarks>
    /// This matrix is shared across all Tied-LoRA layers and IS trained during fine-tuning.
    /// Unlike VeRA, this matrix is not frozen - it learns the common adaptation pattern.
    /// </remarks>
    private static Tensor<T>? _sharedMatrixA;

    /// <summary>
    /// Shared trainable matrix B (rank × outputSize) used by all Tied-LoRA adapters.
    /// </summary>
    /// <remarks>
    /// This matrix is shared across all Tied-LoRA layers and IS trained during fine-tuning.
    /// Unlike VeRA, this matrix is not frozen - it learns the common adaptation pattern.
    /// </remarks>
    private static Tensor<T>? _sharedMatrixB;

    /// <summary>
    /// This adapter's reference to the shared matrix A. Every adapter created after the same
    /// <see cref="InitializeSharedMatrices"/> call holds the SAME tensor object, so registering it as a
    /// trainable parameter puts the tied factor on the gradient tape: gradients from every layer that
    /// uses it accumulate into one tensor, and optimizers (which de-duplicate parameters by reference)
    /// update it once per step.
    /// </summary>
    [TrainableParameter]
    private Tensor<T> _tiedA;

    /// <summary>
    /// This adapter's reference to the shared matrix B (see <see cref="_tiedA"/>).
    /// </summary>
    [TrainableParameter]
    private Tensor<T> _tiedB;

    /// <summary>
    /// Gradients for shared matrix A accumulated from all layers.
    /// </summary>
    [Scratch]
    private static Matrix<T>? _sharedMatrixAGradient;

    /// <summary>
    /// Gradients for shared matrix B accumulated from all layers.
    /// </summary>
    [Scratch]
    private static Matrix<T>? _sharedMatrixBGradient;

    /// <summary>
    /// Lock object for thread-safe shared matrix access and updates.
    /// </summary>
    private static readonly object _sharedLock = new object();

    /// <summary>
    /// Layer-specific scaling factor - the only trainable parameter unique to this layer.
    /// </summary>
    /// <remarks>
    /// This single scalar value controls how strongly this layer's output is affected by
    /// the shared LoRA adaptation. Different layers can have different scaling factors,
    /// allowing the network to modulate the shared adaptation per layer.
    /// </remarks>
    [TrainableParameter]
    private Tensor<T> _layerScaling;

    /// <summary>
    /// Gradient for the layer-specific scaling factor.
    /// </summary>
    [Scratch]
    private T _layerScalingGradient;

    /// <summary>
    /// Layer index identifying this adapter's position in the network.
    /// </summary>
    /// <remarks>
    /// This helps track which layer this adapter belongs to, useful for debugging and
    /// analysis of how different layers utilize the shared adaptation.
    /// </remarks>
    private readonly int _layerIndex;

    /// <summary>
    /// Gets the layer-specific scaling factor.
    /// </summary>
    public double LayerScaling => Convert.ToDouble(_layerScaling[0]);

    /// <summary>
    /// Gets the layer index.
    /// </summary>
    public int LayerIndex => _layerIndex;

    /// <summary>
    /// Initializes a new Tied-LoRA adapter wrapping an existing layer.
    /// </summary>
    /// <param name="baseLayer">The layer to adapt with Tied-LoRA.</param>
    /// <param name="rank">The rank of the low-rank decomposition (shared across all Tied-LoRA layers).</param>
    /// <param name="layerIndex">The index of this layer in the network (for tracking and debugging).</param>
    /// <param name="alpha">The scaling factor (defaults to rank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training.</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when rank is invalid or shared matrices are not initialized.</exception>
    /// <remarks>
    /// <para>
    /// Before creating any Tied-LoRA adapters, you must call InitializeSharedMatrices() once to set up
    /// the shared trainable matrices that all Tied-LoRA layers will use.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a Tied-LoRA adapter for a layer. You must initialize
    /// the shared matrices first by calling:
    ///
    /// TiedLoRAAdapter&lt;T&gt;.InitializeSharedMatrices(inputSize, outputSize, rank);
    ///
    /// This needs to be done once before creating any Tied-LoRA adapters.
    ///
    /// Parameters:
    /// - baseLayer: The layer you want to adapt
    /// - rank: How much compression (lower = fewer parameters)
    /// - layerIndex: Which layer this is (0, 1, 2, etc.) for tracking
    /// - alpha: How strong the Tied-LoRA adaptation is
    /// - freezeBaseLayer: Whether to lock the original layer's weights (usually true)
    ///
    /// The layerIndex helps identify which layer this adapter belongs to, which is useful
    /// for debugging and understanding how different layers use the shared adaptation.
    /// </para>
    /// </remarks>
    public TiedLoRAAdapter(ILayer<T> baseLayer, int rank, int layerIndex = 0, double alpha = -1, bool freezeBaseLayer = true)
        : base(baseLayer, rank, alpha, freezeBaseLayer)
    {
        if (baseLayer == null)
        {
            throw new ArgumentNullException(nameof(baseLayer));
        }

        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        _layerIndex = layerIndex;

        // Ensure shared matrices are initialized
        lock (_sharedLock)
        {
            if (_sharedMatrixA == null || _sharedMatrixB == null)
            {
                throw new InvalidOperationException(
                    "Shared matrices must be initialized before creating Tied-LoRA adapters. " +
                    "Call TiedLoRAAdapter<T>.InitializeSharedMatrices(inputSize, outputSize, rank) first.");
            }

            // Validate shared matrix dimensions match this layer
            if (_sharedMatrixA.Shape[0] != inputSize || _sharedMatrixA.Shape[1] != rank)
            {
                throw new ArgumentException(
                    $"Shared matrix A dimensions ({_sharedMatrixA.Shape[0]}×{_sharedMatrixA.Shape[1]}) " +
                    $"do not match required dimensions ({inputSize}×{rank})", nameof(baseLayer));
            }

            if (_sharedMatrixB.Shape[0] != rank || _sharedMatrixB.Shape[1] != outputSize)
            {
                throw new ArgumentException(
                    $"Shared matrix B dimensions ({_sharedMatrixB.Shape[0]}×{_sharedMatrixB.Shape[1]}) " +
                    $"do not match required dimensions ({rank}×{outputSize})", nameof(baseLayer));
            }

            // Tie this adapter to the shared tensors by reference.
            _tiedA = _sharedMatrixA;
            _tiedB = _sharedMatrixB;

            // Initialize shared gradient matrices if not already done
            if (_sharedMatrixAGradient == null)
            {
                _sharedMatrixAGradient = new Matrix<T>(inputSize, rank);
            }
            if (_sharedMatrixBGradient == null)
            {
                _sharedMatrixBGradient = new Matrix<T>(rank, outputSize);
            }
        }

        // Initialize layer-specific scaling factor to 1.0 (no initial effect)
        _layerScaling = new Tensor<T>([1]);
        _layerScaling[0] = NumOps.One;
        _layerScalingGradient = NumOps.Zero;

        // Shared factors replace the per-layer standard LoRA factors. The generated manifest owns
        // the tied A/B references and the layer-specific scaling tensor (plus the base layer when
        // it is unfrozen).
        FreezeSubLayerParameters(_loraLayer);
    }

    /// <summary>
    /// Initializes the shared trainable matrices used by all Tied-LoRA adapters.
    /// </summary>
    /// <param name="inputSize">The input dimension for the layers.</param>
    /// <param name="outputSize">The output dimension for the layers.</param>
    /// <param name="rank">The rank of the low-rank decomposition.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// This method must be called once before creating any Tied-LoRA adapters. It initializes the
    /// shared matrices A and B with random values that will be trained during fine-tuning.
    /// </para>
    /// <para>
    /// The shared matrices are initialized with Gaussian random values similar to Kaiming initialization
    /// for matrix A, and zeros for matrix B (so Tied-LoRA starts with no effect).
    /// </para>
    /// <para><b>For Beginners:</b> Call this once at the start before creating any Tied-LoRA layers:
    ///
    /// // Initialize shared trainable matrices (do this once)
    /// TiedLoRAAdapter&lt;double&gt;.InitializeSharedMatrices(inputSize: 784, outputSize: 128, rank: 8);
    ///
    /// // Now create Tied-LoRA adapters (they will use the shared matrices)
    /// var adapter1 = new TiedLoRAAdapter&lt;double&gt;(layer1, rank: 8, layerIndex: 0);
    /// var adapter2 = new TiedLoRAAdapter&lt;double&gt;(layer2, rank: 8, layerIndex: 1);
    ///
    /// All adapters share the same A and B matrices, but each has its own scaling factor!
    /// During training, the shared matrices learn the common adaptation pattern, while
    /// each layer's scaling factor controls how much to use that pattern.
    /// </para>
    /// </remarks>
    public static void InitializeSharedMatrices(int inputSize, int outputSize, int rank, int? seed = null)
    {
        lock (_sharedLock)
        {
            Random rng = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();

            // Initialize matrix A (inputSize × rank) with Gaussian random values, std 1/sqrt(rank)
            double stddevA = Math.Sqrt(1.0 / rank);
            var aValues = new double[inputSize * rank];
            for (int i = 0; i < aValues.Length; i++)
            {
                aValues[i] = rng.NextGaussian() * stddevA;
            }

            _sharedMatrixA = new Tensor<T>([inputSize, rank]);
            new Tensor<double>(new[] { inputSize, rank }, new Vector<double>(aValues)).Cast<T>()
                .AsSpan().CopyTo(_sharedMatrixA.AsWritableSpan());

            // Initialize matrix B (rank × outputSize) with zeros (no initial effect)
            _sharedMatrixB = new Tensor<T>([rank, outputSize]); // zero-filled


            // Initialize gradient matrices
            _sharedMatrixAGradient = new Matrix<T>(inputSize, rank);
            _sharedMatrixBGradient = new Matrix<T>(rank, outputSize);
        }
    }

    /// <summary>
    /// Resets the shared matrices and gradients (useful for testing or reinitializing).
    /// </summary>
    public static void ResetSharedMatrices()
    {
        lock (_sharedLock)
        {
            _sharedMatrixA = null;
            _sharedMatrixB = null;
            _sharedMatrixAGradient = null;
            _sharedMatrixBGradient = null;
        }
    }

    /// <summary>
    /// Resets the accumulated gradients for the shared matrices.
    /// Should be called after each optimization step.
    /// </summary>
    public static void ResetSharedGradients()
    {
        lock (_sharedLock)
        {
            if (_sharedMatrixAGradient != null)
            {
                _sharedMatrixAGradient = new Matrix<T>(_sharedMatrixAGradient.Rows, _sharedMatrixAGradient.Columns);
            }

            if (_sharedMatrixBGradient != null)
            {
                _sharedMatrixBGradient = new Matrix<T>(_sharedMatrixBGradient.Rows, _sharedMatrixBGradient.Columns);
            }
        }
    }

    /// <summary>
    /// Updates the shared matrices using accumulated gradients.
    /// Should be called once after all layers have performed backward pass.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    public static void UpdateSharedMatrices(T learningRate)
    {
        lock (_sharedLock)
        {
            if (_sharedMatrixA == null || _sharedMatrixB == null ||
                _sharedMatrixAGradient == null || _sharedMatrixBGradient == null)
            {
                return;
            }

            // W -= learningRate * dW for both shared matrices, in place so every tied adapter sees it
            var engine = AiDotNetEngine.Current;
            engine.TensorSubtractInPlace(
                _sharedMatrixA, Tensor<T>.FromMatrix(engine.MatrixMultiplyScalar(_sharedMatrixAGradient, learningRate)));
            engine.TensorSubtractInPlace(
                _sharedMatrixB, Tensor<T>.FromMatrix(engine.MatrixMultiplyScalar(_sharedMatrixBGradient, learningRate)));
        }
    }

    /// <summary>
    /// Gets whether the shared matrices have been initialized.
    /// </summary>
    public static bool AreSharedMatricesInitialized => _sharedMatrixA != null && _sharedMatrixB != null;

    /// <summary>
    /// Creates a Tied-LoRA-specific layer (not used since Tied-LoRA doesn't use standard LoRALayer).
    /// </summary>
    protected override LoRALayer<T> CreateLoRALayer(int rank, double alpha)
    {
        // Tied-LoRA doesn't use a standard LoRA layer, but we need to satisfy the base class
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];
        return new LoRALayer<T>(inputSize, outputSize, rank, alpha);
    }

    /// <summary>
    /// Performs the forward pass through the Tied-LoRA adapter.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Sum of base layer output and Tied-LoRA output.</returns>
    /// <remarks>
    /// <para>
    /// The Tied-LoRA forward pass computes:
    /// output = base_layer(input) + layerScaling * (B_shared * A_shared * input) * (alpha/rank)
    /// </para>
    /// <para><b>For Beginners:</b> This processes input through both the original layer and the
    /// Tied-LoRA adaptation:
    /// 1. Base layer processes the input (original behavior)
    /// 2. Tied-LoRA computes: input → A_shared (trainable) → B_shared (trainable) → layerScaling
    /// 3. The outputs are added together
    ///
    /// The key difference from standard LoRA: A and B are shared across all layers and ARE trained,
    /// but each layer only has one trainable parameter (layerScaling) to control the strength!
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Forward through base layer
        Tensor<T> baseOutput = _baseLayer.Forward(input);

        // Tied-LoRA forward: layerScaling * (input * A_shared * B_shared) * (alpha/rank). The tied
        // tensors are used directly (not copied), so the tape differentiates them.
        int batchSize = input.Shape[0];
        int inputSize = input.Shape.Length > 1 ? input.Shape[1] : input.Length;

        // Compute: input * A_shared → [batchSize, rank], then * B_shared → [batchSize, outputSize]
        Tensor<T> afterA = Engine.TensorMatMul(Engine.Reshape(input, [batchSize, inputSize]), _tiedA);
        Tensor<T> afterB = Engine.TensorMatMul(afterA, _tiedB);

        // Apply layer-specific scaling and alpha/rank scaling
        T scaling = NumOps.Divide(NumOps.FromDouble(Alpha), NumOps.FromDouble(Rank));
        Tensor<T> tiedLoraOutput = Engine.TensorMultiply(
            Engine.TensorMultiplyScalar(afterB, scaling), Engine.Reshape(_layerScaling, [1, 1]));

        // Sum base output and Tied-LoRA output
        return Engine.TensorAdd(baseOutput, tiedLoraOutput);
    }

    /// <summary>
    /// Updates parameters using the specified learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    /// <remarks>
    /// <para>
    /// Tied-LoRA updates the layer-specific scaling factor locally, but shared matrices
    /// must be updated separately using UpdateSharedMatrices() after all layers have
    /// performed their backward pass.
    /// </para>
    /// <para><b>For Beginners:</b> This updates only the layer-specific scaling factor.
    /// The shared matrices A and B need to be updated separately after all layers finish
    /// their backward pass, because they accumulate gradients from all layers.
    /// </para>
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        // Update layer-specific scaling factor
        T update = NumOps.Multiply(_layerScalingGradient, learningRate);
        _layerScaling[0] = NumOps.Subtract(_layerScaling[0], update);

        // Update base layer if not frozen
        if (!_freezeBaseLayer)
        {
            _baseLayer.UpdateParameters(learningRate);
        }

    }

    /// <summary>
    /// Merges the Tied-LoRA adaptation into the base layer and returns the merged layer.
    /// </summary>
    /// <returns>A new layer with Tied-LoRA weights merged into the base layer's weights.</returns>
    /// <remarks>
    /// <para>
    /// This computes the full weight contribution from Tied-LoRA:
    /// W_tied = layerScaling * (B_shared * A_shared) * (alpha/rank)
    /// and adds it to the base layer's weights.
    /// </para>
    /// <para><b>For Beginners:</b> This "bakes in" the Tied-LoRA adaptation for deployment.
    /// After training, you can merge the adaptation into the original weights for faster inference.
    /// The merged layer will behave identically but without the Tied-LoRA overhead.
    ///
    /// Each layer gets a different merged result because the layer-specific scaling factor
    /// modulates how much of the shared adaptation is applied to that layer.
    /// </para>
    /// </remarks>
    public override ILayer<T> MergeToOriginalLayer()
    {
        lock (_sharedLock)
        {
            // Support DenseLayer and FullyConnectedLayer
            DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
            FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

            if (denseBase == null && fcBase == null)
            {
                throw new InvalidOperationException("TiedLoRAAdapter currently only supports DenseLayer or FullyConnectedLayer base layers");
            }

            int inputSize = GetInputShape()[0];
            int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

            // Compute Tied-LoRA weight contribution: layerScaling * (B_shared * A_shared) * (alpha/rank)
            T scaling = NumOps.Divide(NumOps.FromDouble(Alpha), NumOps.FromDouble(Rank));
            T totalScaling = NumOps.Multiply(_layerScaling[0], scaling);

            // Multiply: intermediate = A_shared * B_shared
            Matrix<T> intermediate = Engine.TensorMatMul(_tiedA, _tiedB).ToMatrix();

            // Apply total scaling: W_tied = intermediate * totalScaling
            Matrix<T> tiedWeights = Engine.MatrixMultiplyScalar(intermediate, totalScaling);

            // Get base layer parameters
            Vector<T> baseParams = _baseLayer.GetParameters();
            int weightCount = inputSize * outputSize;

            // Merge weights. tiedWeights is [inputSize, outputSize]; DenseLayer stores its weights
            // input-major and FullyConnectedLayer output-major ([outputSize, inputSize]), so the
            // latter uses the transpose. Biases are kept unchanged.
            bool isOutputMajor = _baseLayer is FullyConnectedLayer<T>;
            Vector<T> mergedParams = AddFlatWeightsToParameters(
                baseParams, isOutputMajor ? tiedWeights.Transpose() : tiedWeights, weightCount);

            // Use helper method to clone base layer and preserve activation function
            return CreateMergedLayerWithClone(mergedParams);
        }
    }

    /// <summary>
    /// Resets the internal state of the Tied-LoRA adapter.
    /// </summary>
    public override void ResetState()
    {
        _baseLayer.ResetState();
        _layerScalingGradient = NumOps.Zero;
    }
}
