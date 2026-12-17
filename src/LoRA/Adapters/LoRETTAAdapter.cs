using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// LoRETTA (Low-Rank Economic Tensor-Train Adaptation) adapter for parameter-efficient fine-tuning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// LoRETTA extends LoRA by using tensor-train decomposition instead of simple matrix factorization.
/// Instead of representing weight updates as W = A × B, LoRETTA uses a tensor-train decomposition
/// that captures higher-order correlations with even fewer parameters.
/// </para>
/// <para>
/// Tensor-train decomposition represents a high-dimensional tensor as a sequence of lower-dimensional
/// "cores" that are contracted together. For a weight matrix W of size (m × n), the tensor-train
/// representation is:
///
/// W[i,j] = G1[i] × G2 × G3 × ... × Gd[j]
///
/// where each core Gk has dimensions (r_{k-1} × n_k × r_k), and r_k are the TT-ranks.
/// The boundary ranks are r_0 = r_d = 1.
/// </para>
/// <para><b>For Beginners:</b> LoRETTA is an advanced version of LoRA that uses "tensor-train decomposition"!
///
/// Standard LoRA uses two matrices (A and B) to approximate weight changes:
/// - Matrix A: Compresses input to rank dimensions
/// - Matrix B: Expands back to output dimensions
/// - Parameters: inputSize × rank + rank × outputSize
///
/// LoRETTA uses multiple small "cores" chained together:
/// - Instead of 2 large matrices, use many small tensors
/// - Each core captures local correlations
/// - The cores are "contracted" (multiplied in sequence)
/// - Can express more complex patterns with fewer parameters
///
/// Why tensor-train decomposition?
/// 1. More expressive: Can capture higher-order correlations
/// 2. More efficient: Fewer parameters than matrix factorization
/// 3. Better compression: Exploits structure in weight updates
/// 4. Scalable: Grows logarithmically with dimensions
///
/// Example parameter counts for 1000×1000 layer:
/// - Full update: 1,000,000 parameters
/// - Standard LoRA (rank=8): 16,000 parameters (98.4% reduction)
/// - LoRETTA (rank=4, 3 cores): ~6,000 parameters (99.4% reduction, even better!)
///
/// Key parameters:
/// - ttRank: Controls compression (like LoRA's rank but more powerful)
/// - numCores: How many tensor cores in the chain (typically 3-5)
/// - alpha: Scaling factor for the adaptation strength
///
/// When to use LoRETTA:
/// - Maximum parameter efficiency needed
/// - Weight updates have higher-order structure
/// - You have very large layers to adapt
/// - Standard LoRA isn't expressive enough at low ranks
///
/// Reference:
/// Tensor-train decomposition: I. V. Oseledets, "Tensor-train decomposition,"
/// SIAM J. Scientific Computing, 2011.
/// </para>
/// </remarks>
[AutoParameters]
public partial class LoRETTAAdapter<T> : LoRAAdapterBase<T>
{
    /// <summary>
    /// Tensor-train cores representing the weight decomposition.
    /// Core k has shape (ttRanks[k-1], coreShape[k], ttRanks[k]).
    /// </summary>
    [TrainableParameter]
    private readonly List<Tensor<T>> _ttCores;

    /// <summary>
    /// The ranks of the tensor-train decomposition.
    /// Length is numCores + 1, with ttRanks[0] = ttRanks[numCores] = 1.
    /// </summary>
    private readonly int[] _ttRanks;

    /// <summary>
    /// The shape of each core in the tensor-train.
    /// </summary>
    private readonly int[] _coreShapes;

    /// <summary>
    /// Number of cores in the tensor-train.
    /// </summary>
    private readonly int _numCores;

    /// <summary>
    /// Gradients for each TT core computed during backpropagation.
    /// </summary>
    [Scratch]
    private List<Tensor<T>>? _ttCoreGradients;


    /// <summary>
    /// Gets the tensor-train rank.
    /// </summary>
    /// <remarks>
    /// This is the maximum rank in the tensor-train decomposition. Lower rank means
    /// more compression but less expressiveness.
    /// </remarks>
    public int TTRank => _ttRanks.Max();

    /// <summary>
    /// Gets the number of cores in the tensor-train.
    /// </summary>
    public int NumCores => _numCores;

    /// <summary>Construction state: the 'ttRank' the layer was built with.</summary>
    private readonly int _ttRank;

    /// <summary>
    /// Initializes a new LoRETTA adapter wrapping an existing layer.
    /// </summary>
    /// <param name="baseLayer">The layer to adapt with LoRETTA.</param>
    /// <param name="ttRank">The rank of the tensor-train decomposition.</param>
    /// <param name="numCores">Number of cores in the tensor-train (default: 3).</param>
    /// <param name="alpha">The LoRA scaling factor (defaults to ttRank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training.</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <exception cref="ArgumentException">Thrown when ttRank or numCores are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a LoRETTA adapter that wraps any layer.
    ///
    /// Parameters:
    /// - baseLayer: The layer you want to adapt efficiently
    /// - ttRank: Controls compression (lower = fewer parameters, less flexibility)
    /// - numCores: How many tensor cores to use (more cores = more expressive but more params)
    /// - alpha: How strong the adaptation is
    /// - freezeBaseLayer: Whether to lock the original layer's weights (usually true)
    ///
    /// The cores are initialized carefully:
    /// - First and last cores connect to input/output dimensions
    /// - Middle cores have uniform shapes
    /// - All cores start with small random values (Gaussian initialization)
    /// - Designed so initial LoRETTA has minimal effect
    ///
    /// Recommended settings:
    /// - ttRank=4 to 8: Good balance of efficiency and expressiveness
    /// - numCores=3: Standard choice (input core, middle core, output core)
    /// - numCores=4-5: For very large layers or complex adaptations
    /// </para>
    /// </remarks>
    public LoRETTAAdapter(
        ILayer<T> baseLayer,
        int ttRank,
        int numCores = 3,
        double alpha = -1,
        bool freezeBaseLayer = true)
        : base(baseLayer, ttRank, alpha, freezeBaseLayer)
    {
        _ttRank = ttRank;
        if (ttRank <= 0)
        {
            throw new ArgumentException("TT-rank must be positive", nameof(ttRank));
        }

        if (numCores < 2)
        {
            throw new ArgumentException("Number of cores must be at least 2", nameof(numCores));
        }

        _numCores = numCores;

        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        // Initialize TT-ranks: [1, ttRank, ttRank, ..., ttRank, 1]
        _ttRanks = new int[numCores + 1];
        _ttRanks[0] = 1;
        _ttRanks[numCores] = 1;
        for (int k = 1; k < numCores; k++)
        {
            _ttRanks[k] = ttRank;
        }

        // Compute core shapes by factorizing input and output dimensions
        _coreShapes = ComputeCoreShapes(inputSize, outputSize, numCores);

        // Initialize TT cores
        _ttCores = new List<Tensor<T>>(numCores);
        InitializeTTCores();

        // Tensor-train cores replace the standard LoRA factors and are emitted as one ordered
        // trainable collection by the generator.
        FreezeSubLayerParameters(_loraLayer);
    }

    /// <summary>
    /// Mode sizes of the tensor-train cores. The first <c>numCores / 2</c> cores factor the input dimension and the
    /// rest factor the output dimension, so the full contraction, read row-major, is a
    /// [prod(input modes), prod(output modes)] matrix whose leading [inputSize, outputSize] block is the weight delta.
    /// The tensor-train bond between the last input core and the first output core carries the low-rank coupling
    /// (with two cores this is exactly a rank-r LoRA factorization).
    /// </summary>
    private static int[] ComputeCoreShapes(int inputSize, int outputSize, int numCores)
    {
        int inputCores = numCores / 2;
        int outputCores = numCores - inputCores;
        int[] shapes = new int[numCores];
        FactorDimension(inputSize, shapes, 0, inputCores);
        FactorDimension(outputSize, shapes, inputCores, outputCores);
        return shapes;
    }

    /// <summary>
    /// Writes <paramref name="count"/> balanced mode sizes whose product is at least <paramref name="dimension"/>.
    /// </summary>
    private static void FactorDimension(int dimension, int[] shapes, int offset, int count)
    {
        int remaining = Math.Max(1, dimension);
        for (int j = 0; j < count; j++)
        {
            int size = Math.Max(1, (int)Math.Ceiling(Math.Pow(remaining, 1.0 / (count - j)) - 1e-9));
            shapes[offset + j] = size;
            remaining = (remaining + size - 1) / size;
        }
    }

    /// <summary>
    /// Initializes the TT cores: small Gaussian values everywhere except the last core, which starts at zero, so
    /// the weight delta - and therefore the adapter's contribution - is exactly zero at initialization (the
    /// adapted layer starts as the pretrained layer, the same convention as LoRA's B = 0).
    /// </summary>
    private void InitializeTTCores()
    {
        Random random = RandomHelper.CreateSeededRandom(42);

        for (int k = 0; k < _numCores; k++)
        {
            int leftRank = _ttRanks[k];
            int coreShape = _coreShapes[k];
            int rightRank = _ttRanks[k + 1];

            // Core has shape [leftRank, coreShape, rightRank]
            Tensor<T> core = new Tensor<T>(new[] { leftRank, coreShape, rightRank });

            if (k < _numCores - 1)
            {
                double scale = 1.0 / Math.Sqrt(leftRank * coreShape * rightRank);
                var values = new double[core.Length];
                for (int i = 0; i < values.Length; i++)
                    values[i] = random.NextGaussian() * scale;
                new Tensor<double>(values, new[] { values.Length }).Cast<T>().AsSpan().CopyTo(core.AsWritableSpan());
            }

            _ttCores.Add(core);
        }
    }

    /// <summary>
    /// Performs the forward pass: base output plus <c>input · ΔW</c>, where ΔW is the contracted tensor train.
    /// </summary>
    /// <param name="input">Input tensor; features on the last axis.</param>
    /// <returns>The base layer's output plus the LoRETTA adaptation.</returns>
    /// <remarks>
    /// The weight delta is built from the cores with engine ops, so autodiff gives every core its gradient, and it
    /// is the same delta <see cref="MergeToOriginalLayer"/> folds into the base weights, so the merged layer
    /// reproduces this forward.
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        Tensor<T> baseOutput = _baseLayer.Forward(input);

        // ΔW = U · V · scale, kept factorized: (x · U) · V never materializes the [inputSize, outputSize] delta.
        var (inputFactor, outputFactor) = ContractFactors();
        int inputSize = inputFactor.Shape[0];
        var inputRows = Engine.Reshape(input, [input.Length / inputSize, inputSize]);
        var projected = Engine.TensorMatMul(Engine.TensorMatMul(inputRows, inputFactor), outputFactor);
        var ttOutput = Engine.Reshape(Engine.TensorMultiplyScalar(projected, Scaling), baseOutput._shape);

        return Engine.TensorAdd(baseOutput, ttOutput);
    }

    /// <summary>The LoRETTA scale, alpha / rank.</summary>
    private T Scaling => NumOps.Divide(NumOps.FromDouble(Alpha), NumOps.FromDouble(TTRank));

    /// <summary>
    /// Contracts the input cores into U [inputSize, bond] and the output cores into V [bond, outputSize], as engine
    /// ops over the live core tensors, where bond is the tensor-train rank between the last input core and the first
    /// output core. The full contraction, read row-major, is U · V, so ΔW = U · V · scale ([inputSize, outputSize],
    /// the <see cref="LoRALayer{T}"/> convention).
    /// </summary>
    private (Tensor<T> InputFactor, Tensor<T> OutputFactor) ContractFactors()
    {
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];
        ValidateCoreLayout();

        int inputCores = _numCores / 2;

        // U: [prod(input modes), bond]; the first core has leftRank 1.
        Tensor<T> u = Engine.Reshape(_ttCores[0], [_coreShapes[0], _ttRanks[1]]);
        for (int k = 1; k < inputCores; k++)
            u = ChainCore(u, k);

        // V: [bond * prod(output modes), 1] -> [bond, prod(output modes)]; the last core has rightRank 1.
        int bond = _ttRanks[inputCores];
        Tensor<T> v = Engine.Reshape(_ttCores[inputCores], [bond * _coreShapes[inputCores], _ttRanks[inputCores + 1]]);
        for (int k = inputCores + 1; k < _numCores; k++)
            v = ChainCore(v, k);
        v = Engine.Reshape(v, [bond, v.Length / bond]);

        if (u.Shape[0] != inputSize) u = Engine.TensorNarrow(u, 0, 0, inputSize);
        if (v.Shape[1] != outputSize) v = Engine.TensorNarrow(v, 1, 0, outputSize);
        return (u, v);
    }

    /// <summary>contracted [p, leftRank] · core k [leftRank, c, r] -> [p * c, r].</summary>
    private Tensor<T> ChainCore(Tensor<T> contracted, int k)
    {
        int leftRank = _ttRanks[k];
        int coreShape = _coreShapes[k];
        int rightRank = _ttRanks[k + 1];
        return Engine.Reshape(
            Engine.TensorMatMul(contracted, Engine.Reshape(_ttCores[k], [leftRank, coreShape * rightRank])),
            [contracted.Shape[0] * coreShape, rightRank]);
    }

    /// <summary>
    /// Rejects cores whose shapes differ from this adapter's layout (for example cores restored from a checkpoint
    /// written before the tensor-train layout split the cores into input and output modes), instead of contracting
    /// incompatible shapes.
    /// </summary>
    private void ValidateCoreLayout()
    {
        if (_ttCores.Count != _numCores)
            throw new InvalidOperationException(
                $"LoRETTAAdapter expects {_numCores} tensor-train cores but holds {_ttCores.Count}.");
        for (int k = 0; k < _numCores; k++)
        {
            var shape = _ttCores[k].Shape;
            if (shape.Length != 3 || shape[0] != _ttRanks[k] || shape[1] != _coreShapes[k] || shape[2] != _ttRanks[k + 1])
                throw new InvalidOperationException(
                    $"LoRETTAAdapter core {k} has shape [{string.Join(", ", shape.ToArray())}] but this adapter's layout is " +
                    $"[{_ttRanks[k]}, {_coreShapes[k]}, {_ttRanks[k + 1]}]. The cores were restored from an incompatible " +
                    "(older) LoRETTA layout; recreate the adapter and fine-tune it again.");
        }
    }


    /// <summary>
    /// Updates parameters using the specified learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This applies the gradients to update the TT cores.
    ///
    /// For each core:
    /// 1. Get the gradient computed during backpropagation
    /// 2. Update: core_new = core_old - learningRate × gradient
    /// 3. Update base layer if not frozen
    ///
    /// This is conceptually the same as standard gradient descent, but applied to
    /// the tensor-train cores instead of weight matrices.
    /// </para>
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        if (_ttCoreGradients == null)
        {
            return;
        }

        // Update each TT core: core -= learningRate * dcore
        for (int k = 0; k < _numCores; k++)
        {
            Engine.TensorSubtractInPlace(_ttCores[k], Engine.TensorMultiplyScalar(_ttCoreGradients[k], learningRate));
        }

        // Update base layer if not frozen
        if (!_freezeBaseLayer)
        {
            _baseLayer.UpdateParameters(learningRate);
        }

    }

    /// <summary>
    /// Merges the LoRETTA adaptation into the base layer: W + ΔW, with ΔW the contracted tensor train the forward
    /// uses, so the merged layer reproduces the adapter's forward.
    /// </summary>
    /// <returns>A new layer with the adaptation merged into its weights.</returns>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // Check base layer type
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException(
                "LoRETTAAdapter merging only supports DenseLayer or FullyConnectedLayer base layers");
        }

        Matrix<T> ttWeights;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var (inputFactor, outputFactor) = ContractFactors();
            ttWeights = Engine.TensorMultiplyScalar(Engine.TensorMatMul(inputFactor, outputFactor), Scaling).ToMatrix();
        }

        Vector<T> baseParams = _baseLayer.GetParameters();
        int weightCount = ttWeights.Rows * ttWeights.Columns;

        // ΔW is [inputSize, outputSize]; DenseLayer stores its weights input-major and FullyConnectedLayer
        // output-major, so the helper transposes it for FullyConnectedLayer. Biases are kept unchanged.
        Vector<T> mergedParams = AddInputMajorDeltaToParameters(baseParams, ttWeights, weightCount);

        // Clone the base layer (keeping its type, activation and bias settings) with the merged parameters
        return CreateMergedLayerWithClone(mergedParams);
    }


    /// <summary>
    /// Resets the internal state of the adapter.
    /// </summary>
    public override void ResetState()
    {
        _baseLayer.ResetState();
        _ttCoreGradients = null;
    }

    /// <summary>
    /// Gets parameter efficiency metrics for this LoRETTA adapter.
    /// </summary>
    /// <returns>A formatted string with parameter efficiency statistics.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This shows how efficient LoRETTA is compared to alternatives.
    ///
    /// The metrics include:
    /// - Total parameters in base layer (what full fine-tuning would require)
    /// - LoRETTA parameters (what you actually train)
    /// - Equivalent LoRA parameters (for comparison)
    /// - Parameter reduction percentage
    /// - Compression ratio
    ///
    /// These numbers help you understand the efficiency gains from using LoRETTA!
    /// </para>
    /// </remarks>
    public string GetParameterEfficiencyMetrics()
    {
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];

        int fullParams = inputSize * outputSize;
        int ttParams = (int)(ParameterCount - (_freezeBaseLayer ? 0 : _baseLayer.ParameterCount));
        int equivalentLoRAParams = (inputSize + outputSize) * TTRank;

        double reductionVsFull = 100.0 * (1.0 - (double)ttParams / fullParams);
        double reductionVsLoRA = 100.0 * (1.0 - (double)ttParams / equivalentLoRAParams);
        double compressionRatio = (double)fullParams / ttParams;

        return $"LoRETTA Parameter Efficiency:\n" +
               $"  Full parameters: {fullParams:N0}\n" +
               $"  LoRETTA parameters: {ttParams:N0}\n" +
               $"  Equivalent LoRA (rank={TTRank}): {equivalentLoRAParams:N0}\n" +
               $"  Reduction vs full: {reductionVsFull:F2}%\n" +
               $"  Reduction vs LoRA: {reductionVsLoRA:F2}%\n" +
               $"  Compression ratio: {compressionRatio:F1}x\n" +
               $"  TT-rank: {TTRank}\n" +
               $"  Number of cores: {NumCores}";
    }
}
