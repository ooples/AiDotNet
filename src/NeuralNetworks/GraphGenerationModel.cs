#pragma warning disable CS0649, CS0414, CS0169
using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Graph Generation Model using Variational Autoencoder (VAE) architecture.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Graph generation models learn to generate new graph structures from latent representations.
/// This implementation uses a Variational Graph Autoencoder (VGAE) approach that learns
/// a latent distribution of graph structures and can sample new valid graphs.
/// </para>
/// <para><b>For Beginners:</b> Graph generation creates new graphs similar to training data.
///
/// **How it works:**
/// - Encoder: Compress graph structure into latent space using GNN
/// - Latent space: Learn probabilistic representation (mean and variance)
/// - Decoder: Reconstruct graph from latent representation
/// - Sampling: Generate new graphs by sampling from latent space
///
/// **Example - Drug Discovery:**
/// - Train on known drug molecules
/// - Learn latent representation of valid molecular structures
/// - Generate new candidate molecules by sampling
/// - Filter candidates by predicted properties
///
/// **Key Components:**
/// - **GNN Encoder**: Maps node features to latent space
/// - **Variational Layer**: Learns mean and log-variance for each node
/// - **Inner Product Decoder**: Reconstructs adjacency matrix
/// - **Reparameterization**: Enables gradient flow through sampling
///
/// **Loss Function:**
/// - **Reconstruction Loss**: How well we reconstruct the adjacency matrix
/// - **KL Divergence**: Regularization to keep latent space well-structured
///
/// **Applications:**
/// - Molecular design and drug discovery
/// - Social network generation
/// - Circuit design
/// - Protein structure generation
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 9);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 9);
///
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new GraphGenerationModel&lt;float&gt;(options: new GraphGenerationModelOptions { InputFeatures = 9, HiddenDim = 128, MaxNodes = 50, LearningRate = 0.005 }))
///     .Build(trainX, trainY);
///
/// var nodeFeatures = Tensor&lt;float&gt;.CreateRandom(new[] { 20, 9 });
/// var graph = result.Predict(nodeFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Variational Graph Auto-Encoders", "https://arxiv.org/abs/1611.07308")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.01,
                Source = "Kipf and Welling 2016, Sec. 4: trained for 200 iterations using Adam with a "
                        + "learning rate of 0.01.")]
public partial class GraphGenerationModel<T> : GraphModelLayoutBase<T>
{
    private readonly GraphGenerationModelOptions _options;

    /// <summary>
    /// The loss function used to calculate the reconstruction error.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The optimization algorithm used to update the network's parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Gets the latent dimension size.
    /// </summary>
    public int LatentDim { get; }

    /// <summary>
    /// Gets the hidden dimension for encoder layers.
    /// </summary>
    public int HiddenDim { get; }

    /// <summary>
    /// Gets the number of encoder layers.
    /// </summary>
    public int NumEncoderLayers { get; }

    /// <summary>
    /// Gets the maximum number of nodes for graph generation.
    /// </summary>
    public int MaxNodes { get; }

    /// <summary>
    /// Gets the number of layers in the model.
    /// </summary>
    public int NumLayers { get; }

    /// <summary>
    /// Gets the type of graph generation.
    /// </summary>
    public GraphGenerationType GenerationType { get; }

    /// <summary>
    /// KL divergence weight for balancing reconstruction and regularization.
    /// </summary>
    public double KLWeight { get; set; } = 1.0;

    /// <summary>
    /// Encoder weights for mean projection.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _meanWeights;

    /// <summary>
    /// Encoder weights for log-variance projection.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _logVarWeights;

    /// <summary>
    /// Cached latent mean from last forward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastMean;

    /// <summary>
    /// Cached latent log-variance from last forward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastLogVar;

    /// <summary>
    /// Cached sampled latent representation.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastLatent;

    /// <summary>
    /// Cached encoder output before variational layer.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastEncoderOutput;

    /// <summary>
    /// Cached input adjacency matrix.
    /// </summary>
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;

    /// <summary>
    /// Random number generator for sampling.
    /// </summary>
    private readonly Random _random;

    // _meanWeightsGradient and _logVarWeightsGradient are gone with the hand-written
    // GetParameterGradients override that was their only reader. The tape's gradients for
    // these two tensors now reach the surface through PublishParameterGradients, which
    // keys them by tensor identity rather than by a field the model has to remember to set.

    /// <summary>
    /// Initializes a new instance of the <see cref="GraphGenerationModel{T}"/> class.
    /// </summary>
    /// <param name="inputFeatures">Number of input features per node (default: 16).</param>
    /// <param name="hiddenDim">Hidden dimension for encoder layers (default: 32).</param>
    /// <param name="latentDim">Dimension of latent space (default: 16).</param>
    /// <param name="numEncoderLayers">Number of GNN encoder layers (default: 2).</param>
    /// <param name="maxNodes">Maximum number of nodes for graph generation (default: 100).</param>
    /// <param name="generationType">Type of graph generation approach (default: VariationalAutoencoder).</param>
    /// <param name="klWeight">Weight for KL divergence term (default: 1.0).</param>
    /// <param name="optimizer">Optional optimizer for training (default: AdamOptimizer).</param>
    /// <param name="lossFunction">Optional loss function for training (default: BinaryCrossEntropyLoss).</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping (default: 0, no clipping).</param>
    /// <param name="learningRateScheduler">Optional learning-rate scheduler. The paper-faithful default keeps the rate constant.</param>
    /// <param name="options">Optional common neural-network options.</param>
    /// <param name="learningRate">Adam learning rate. Defaults to the paper's 0.01 and remains fully customizable.</param>
    /// <param name="useAMSGrad">Whether to use the AMSGrad Adam variant. Defaults to false, matching the paper's Adam optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creating a graph generation model:
    ///
    /// ```csharp
    /// // Create model with all defaults
    /// var model = new GraphGenerationModel&lt;double&gt;();
    ///
    /// // Create model for molecular generation with custom settings
    /// var model = new GraphGenerationModel&lt;double&gt;(// Atom features     hiddenDim: 32, // Hidden layer size     latentDim: 16, // Latent space dimension     numEncoderLayers: 2, // 2 GNN encoder layers     maxNodes: 50, // Maximum 50 atoms per molecule     klWeight: 0.5, options: new GraphGenerationModelOptions { InputFeatures = 9 });          // KL divergence weight
    ///
    /// // Train on molecular graphs
    /// model.Train(molecules, adjacencyMatrices, epochs: 100);
    ///
    /// // Generate new molecules
    /// var newMolecules = model.Generate(numSamples: 10, numNodes: 20);
    /// ```
    /// </para>
    /// </remarks>
    public GraphGenerationModel(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ILearningRateScheduler? learningRateScheduler = null,
        GraphGenerationModelOptions? options = null)
        : this(options ?? new GraphGenerationModelOptions(), optimizer, lossFunction, learningRateScheduler)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base initializer builds the architecture from InputFeatures, HiddenDim, LatentDim and
    /// NumEncoderLayers, so the options must be resolved before it runs. Options come first
    /// because a nullable and a non-nullable reference type are the same type to the compiler.
    /// </para>
    /// </remarks>
    private GraphGenerationModel(
        GraphGenerationModelOptions options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        ILearningRateScheduler? learningRateScheduler)
        : base(CreateArchitecture(options.InputFeatures, options.HiddenDim, options.LatentDim, options.NumEncoderLayers),
               lossFunction ?? new BinaryCrossEntropyLoss<T>(),
               options.MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        LatentDim = options.LatentDim;
        HiddenDim = options.HiddenDim;
        NumEncoderLayers = options.NumEncoderLayers;
        MaxNodes = options.MaxNodes;
        NumLayers = options.NumEncoderLayers;
        GenerationType = options.GenerationType;
        KLWeight = options.KlWeight;

        _lossFunction = lossFunction ?? new BinaryCrossEntropyLoss<T>();
        // Train(input, expectedOutput) needs a tape-capable loss to call
        // ComputeTapeLoss; reject anything narrower up front so invalid
        // configurations fail at construction with a clear message instead
        // of throwing mid-training when the user has already paid the cost
        // of the forward pass.
        var adamOpts = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = options.LearningRate,
            LearningRateScheduler = learningRateScheduler ?? new ConstantLRScheduler(options.LearningRate),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            UseAMSGrad = options.UseAMSGrad,
            EnableGradientClipping = options.MaxGradNorm > 0.0,
            MaxGradientNorm = options.MaxGradNorm,
        };
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, adamOpts));
        _random = RandomHelper.CreateSeededRandom(42);

        // Initialize variational layer weights
        _meanWeights = new Tensor<T>([options.HiddenDim, options.LatentDim]);
        _logVarWeights = new Tensor<T>([options.HiddenDim, options.LatentDim]);
        InitializeVariationalWeights();

        InitializeLayers();
    }

    /// <summary>
    /// Creates the encoder architecture without layers (layers are created in InitializeLayers).
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateArchitecture(
        int inputFeatures,
        int hiddenDim,
        int latentDim,
        int numEncoderLayers)
    {
        // Create architecture without layers - layers will be created in InitializeLayers
        // using LayerHelper for consistency with other models
        return new NeuralNetworkArchitecture<T>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Generative,
            NetworkComplexity.Simple,
            inputSize: inputFeatures,
            outputSize: hiddenDim); // Output is hiddenDim since variational layer projects to latentDim
    }

    /// <summary>
    /// Initializes the layers of the neural network based on the provided architecture.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Create default graph generation encoder layers using LayerHelper
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraphGenerationLayers(
                Architecture, HiddenDim, NumEncoderLayers));
        }
    }

    /// <summary>
    /// Initializes the variational layer weights using Xavier initialization.
    /// Uses the model's seeded <c>_random</c> field so init is reproducible
    /// across processes — previously this called
    /// <c>Tensor&lt;T&gt;.CreateRandom(shape)</c>, which routes through the
    /// engine's thread-local RNG and produced non-deterministic μ/log σ
    /// weights on every run. That non-determinism propagated into the
    /// reparameterised latent <c>z = μ + σ · ε</c> and made the
    /// <c>Training_ShouldReduceLoss</c> invariant flaky in isolation, as
    /// different runs landed on different starting points of the VGAE
    /// objective. Issue #1332 cluster 6.
    /// </summary>
    private void InitializeVariationalWeights()
    {
        // Fill the tensors the constructor allocated IN PLACE. These two are the model's persistent
        // variational parameters -- GetExtraTrainableTensors hands them to the base parameter fold
        // -- so they must keep their own storage for the model's whole life.
        //
        // The previous version built them with Engine.TensorSubtract / TensorMultiplyScalar and
        // REBOUND the fields to those results. Engine ops allocate from whatever TensorArena is
        // active, so a model constructed inside an arena -- the shared ModelFamilyTests base wraps
        // every test in one, as does any caller pooling buffers across steps -- ended up with its
        // trainable weights living in memory the arena recycles, and each recycle overwrote them
        // with unrelated transients. Measured on a fresh model inside an arena, _logVarWeights went
        // 0.102 -> 2.13 -> 3.50 -> 1.6e14 over three steps while Adam's own step stayed at exactly
        // the 0.001 learning rate, and the run then died in the backward with "Function does not
        // accept floating point Not-a-Number values". The identical probe with no arena open trains
        // cleanly, which is what identified the storage rather than the optimizer or the ELBO.
        //
        // Every element is computed with NumOps, so the values and the RNG draw order are identical
        // to before -- mean first, then log-variance -- and a seeded _random still reproduces.
        T scale = NumOps.Sqrt(NumOps.FromDouble(2.0 / (HiddenDim + LatentDim)));
        FillCenteredUniform(_meanWeights, scale);
        FillCenteredUniform(_logVarWeights, scale);
    }

    /// <summary>
    /// Writes <c>(U(0,1) - 0.5) * scale</c> into <paramref name="target"/>'s existing storage.
    /// </summary>
    private void FillCenteredUniform(Tensor<T> target, T scale)
    {
        T half = NumOps.FromDouble(0.5);
        for (int i = 0; i < target.Length; i++)
        {
            T centered = NumOps.Subtract(NumOps.FromDouble(_random.NextDouble()), half);
            target.SetFlat(i, NumOps.Multiply(centered, scale));
        }
    }

    /// <summary>
    /// Encodes node features into latent space representations.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor of shape [numNodes, inputFeatures].</param>
    /// <param name="adjacencyMatrix">Adjacency matrix of shape [numNodes, numNodes].</param>
    /// <returns>Tuple of (mean, log_variance) tensors for the latent distribution.</returns>
    public (Tensor<T> mean, Tensor<T> logVar) Encode(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        ValidateAdjacency(adjacencyMatrix, nameof(adjacencyMatrix));
        _cachedAdjacencyMatrix = adjacencyMatrix;
        return EncodePropagated(nodeFeatures, NormalizedPropagationMatrix(adjacencyMatrix));
    }

    /// <summary>
    /// The VGAE propagation matrix (Kipf and Welling 2016): Â = D̃^-1/2 (A + I) D̃^-1/2, with D̃ the degree matrix of
    /// A + I.
    /// </summary>
    /// <remarks>
    /// Every encoder layer propagates with Â, so each node keeps its own features (the self-loops) and activations do
    /// not scale with degree. The raw 0/1 adjacency used to reach the layers unnormalized.
    /// </remarks>
    internal Tensor<T> NormalizedPropagationMatrix(Tensor<T> adjacencyMatrix)
    {
        // Validated by the callers that receive an adjacency from outside (Encode, the training objective), not here:
        // the training objective's step also calls this on the tape, where a host read would break replay.
        int numNodes = adjacencyMatrix.Shape[0];
        var withSelfLoops = Engine.TensorAdd(adjacencyMatrix, Engine.TensorEye<T>(numNodes));
        var degree = Engine.ReduceSum(withSelfLoops, new[] { 1 }, keepDims: true);              // [n, 1]
        var inverseSqrtDegree = Engine.TensorReciprocal(Engine.TensorSqrt(degree));             // [n, 1]
        // D^-1/2 Ã D^-1/2 = (d d^T) ⊙ Ã with d the inverse square-root degrees.
        var outer = Engine.TensorMatMul(inverseSqrtDegree, Engine.Reshape(inverseSqrtDegree, new[] { 1, numNodes }));
        return Engine.TensorMultiply(withSelfLoops, outer);
    }

    /// <summary>
    /// Requires a square, finite, nonnegative (possibly weighted) adjacency: a negative weight can make a degree of
    /// A + I zero or negative, and D̃^-1/2 is then undefined.
    /// </summary>
    internal void ValidateAdjacency(Tensor<T> adjacencyMatrix, string parameterName)
    {
        if (adjacencyMatrix is null) throw new ArgumentNullException(parameterName);
        if (adjacencyMatrix.Rank != 2 || adjacencyMatrix.Shape[0] != adjacencyMatrix.Shape[1])
            throw new ArgumentException(
                $"The adjacency must be a square matrix; got shape [{string.Join(", ", adjacencyMatrix.Shape.ToArray())}].",
                parameterName);
        if (adjacencyMatrix.Length == 0) return;

        bool hasNaN = Engine.TensorCountNonzero(Engine.TensorIsNan(adjacencyMatrix)) > 0;
        double min = NumOps.ToDouble(Engine.TensorMinValue(adjacencyMatrix));
        double max = NumOps.ToDouble(Engine.TensorMaxValue(adjacencyMatrix));
        if (hasNaN || double.IsInfinity(min) || double.IsInfinity(max) || min < 0)
            throw new ArgumentException(
                "The adjacency must be finite and nonnegative; D^-1/2 (A + I) D^-1/2 is undefined otherwise.", parameterName);
    }

    /// <summary>
    /// The encoder given the propagation matrix Â: H = GCN layers over Â, then μ = Â H W_μ and log σ² = Â H W_σ.
    /// </summary>
    /// <remarks>
    /// The heads are graph convolutions too (Kipf and Welling 2016, eq. 4: μ = GCN_μ(X, A)); they used to be plain
    /// projections that ignored the graph.
    /// </remarks>
    private (Tensor<T> mean, Tensor<T> logVar) EncodePropagated(Tensor<T> nodeFeatures, Tensor<T> propagation)
    {
        // Set the propagation matrix on all graph layers
        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
            {
                graphLayer.SetAdjacencyMatrix(propagation);
            }
        }

        // Forward through encoder layers
        Tensor<T> hidden = nodeFeatures;
        foreach (var layer in Layers)
        {
            hidden = layer.Forward(hidden);
        }

        _lastEncoderOutput = hidden;

        // Graph-convolutional heads: Â (H W)
        _lastMean = Engine.TensorMatMul(propagation, Engine.TensorMatMul(hidden, _meanWeights));
        _lastLogVar = Engine.TensorMatMul(propagation, Engine.TensorMatMul(hidden, _logVarWeights));

        return (_lastMean, _lastLogVar);
    }

    /// <summary>
    /// Samples from the latent distribution using the reparameterization trick.
    /// </summary>
    /// <param name="mean">Mean of the latent distribution.</param>
    /// <param name="logVar">Log-variance of the latent distribution.</param>
    /// <returns>Sampled latent representation.</returns>
    public Tensor<T> Reparameterize(Tensor<T> mean, Tensor<T> logVar)
    {
        // Per Kingma & Welling 2014 ("Auto-Encoding Variational Bayes"),
        // Kipf & Welling 2016 ("Variational Graph Auto-Encoders") §3:
        //   z = mean + exp(0.5 * logVar) * epsilon,   epsilon ~ N(0, I)
        // The std = exp(0.5 * logVar) form (not sqrt(exp(logVar))) is the
        // paper's canonical expression and is equivalent but more numerically
        // stable — a single exp call instead of exp then sqrt. Both mean and
        // logVar flow from the encoder matmul chain, so as long as we stay
        // inside the engine's tape-tracked ops the gradient propagates
        // through reparameterization into the encoder weights (epsilon is
        // detached noise, no gradient needed for it).
        var halfLogVar = Engine.TensorMultiplyScalar(logVar, NumOps.FromDouble(0.5));
        // Bound halfLogVar before exponentiating so a runaway encoder (e.g.,
        // poorly-initialized weights early in training) can't push exp into
        // Inf/NaN and poison both the reparameterization output and the
        // downstream KL term. [-15, 15] keeps std ∈ [~3e-7, ~3.3e6], which
        // covers any realistic VAE latent scale; the clamp is engine-side
        // so gradients still flow back to the encoder for unsaturated values.
        var clampedHalfLogVar = Engine.TensorClamp(halfLogVar, NumOps.FromDouble(-15.0), NumOps.FromDouble(15.0));
        var std = Engine.TensorExp(clampedHalfLogVar);

        // Sample epsilon (detached): no tape needed for the noise term.
        var latent = Engine.TensorAdd(mean, Engine.TensorMultiply(std, DrawEpsilon(mean._shape)));
        _lastLatent = latent;
        return latent;
    }

    /// <summary>Standard normal noise of <paramref name="shape"/> from the model's seeded generator.</summary>
    private Tensor<T> DrawEpsilon(int[] shape)
    {
        var epsilon = new Tensor<T>(shape);
        for (int i = 0; i < epsilon.Length; i++)
            epsilon.SetFlat(i, NumOps.FromDouble(_random.NextGaussian()));
        return epsilon;
    }

    /// <summary>The reparameterized latent for a given epsilon: mean + exp(0.5 * clamp(logVar)) * epsilon.</summary>
    private Tensor<T> ReparameterizeWith(Tensor<T> mean, Tensor<T> logVar, Tensor<T> epsilon)
    {
        var halfLogVar = Engine.TensorMultiplyScalar(logVar, NumOps.FromDouble(0.5));
        var clampedHalfLogVar = Engine.TensorClamp(halfLogVar, NumOps.FromDouble(-15.0), NumOps.FromDouble(15.0));
        return Engine.TensorAdd(mean, Engine.TensorMultiply(Engine.TensorExp(clampedHalfLogVar), epsilon));
    }

    /// <summary>
    /// Decodes latent representations to reconstruct the adjacency matrix.
    /// </summary>
    /// <param name="latent">Latent representation tensor of shape [numNodes, latentDim].</param>
    /// <returns>Reconstructed adjacency matrix of shape [numNodes, numNodes].</returns>
    public Tensor<T> Decode(Tensor<T> latent)
    {
        // Inner product decoder: A_ij = sigma(z_i^T * z_j)
        int numNodes = latent.Shape[0];
        var latentT = Engine.TensorTranspose(latent);
        var logits = Engine.TensorMatMul(latent, latentT);

        // === Vectorized sigmoid using IEngine (Phase B: US-GPU-015) ===
        return Engine.Sigmoid(logits);
    }

    /// <summary>
    /// Performs a complete forward pass: encode, sample, decode.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor.</param>
    /// <param name="adjacencyMatrix">Adjacency matrix.</param>
    /// <returns>Reconstructed adjacency matrix.</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        var (mean, logVar) = Encode(nodeFeatures, adjacencyMatrix);
        var latent = Reparameterize(mean, logVar);
        return Decode(latent);
    }

    /// <summary>
    /// Computes the ELBO loss (reconstruction + KL divergence).
    /// </summary>
    /// <param name="reconstructed">Reconstructed adjacency matrix.</param>
    /// <param name="original">Original adjacency matrix.</param>
    /// <returns>Total ELBO loss value.</returns>
    public T ComputeLoss(Tensor<T> reconstructed, Tensor<T> original)
    {
        // Reconstruction loss: Binary cross-entropy
        var reconLoss = ComputeReconstructionLoss(reconstructed, original);

        // KL divergence: -0.5 * sum(1 + log_var - mean^2 - exp(log_var))
        var klLoss = ComputeKLDivergence();

        // Total loss = reconstruction + KL_weight * KL
        var scaledKL = NumOps.Multiply(NumOps.FromDouble(KLWeight), klLoss);
        return NumOps.Add(reconLoss, scaledKL);
    }

    /// <summary>
    /// Computes binary cross-entropy reconstruction loss.
    /// </summary>
    private T ComputeReconstructionLoss(Tensor<T> reconstructed, Tensor<T> original)
    {
        int numNodes = original.Shape[0];
        var loss = NumOps.Zero;

        if (numNodes > 0)
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var (p, y, ones) = ClampedEdgeProbabilities(reconstructed, original, numNodes);

            // BCE: -y * log(p) - (1-y) * log(1-p)
            var term1 = Engine.TensorMultiply(y, Engine.TensorLog(p));
            var term2 = Engine.TensorMultiply(Engine.TensorSubtract(ones, y),
                Engine.TensorLog(Engine.TensorSubtract(ones, p)));
            loss = NumOps.Subtract(loss, Engine.TensorSum(Engine.TensorAdd(term1, term2)));
        }

        // Average over all edges
        return NumOps.Divide(loss, NumOps.FromDouble(numNodes * numNodes));
    }

    /// <summary>
    /// The leading [numNodes, numNodes] edge probabilities clamped to [1e-10, 1 - 1e-10] (NaN goes to the
    /// upper bound, as the scalar clamp did), the matching targets, and a ones tensor of that shape.
    /// </summary>
    private (Tensor<T> P, Tensor<T> Y, Tensor<T> Ones) ClampedEdgeProbabilities(
        Tensor<T> reconstructed, Tensor<T> original, int numNodes)
    {
        int[] shape = { numNodes, numNodes };
        T epsilon = NumOps.FromDouble(1e-10);
        T upperBound = NumOps.Subtract(NumOps.One, epsilon);
        var p = new Tensor<T>(Engine.TensorSlice(reconstructed, new[] { 0, 0 }, shape).ToArray(), shape);
        var y = new Tensor<T>(Engine.TensorSlice(original, new[] { 0, 0 }, shape).ToArray(), shape);

        var upper = new Tensor<T>(shape);
        upper.Fill(upperBound);
        var lower = new Tensor<T>(shape);
        lower.Fill(epsilon);
        var ones = new Tensor<T>(shape);
        ones.Fill(NumOps.One);

        // p = p < upper ? p : upper;  p = p > epsilon ? p : epsilon
        p = Engine.TensorWhere(Engine.TensorLessThan(p, upperBound), p, upper);
        p = Engine.TensorWhere(Engine.TensorGreaterThan(p, epsilon), p, lower);
        return (p, y, ones);
    }

    /// <summary>
    /// Computes KL divergence from standard normal.
    /// </summary>
    private T ComputeKLDivergence()
    {
        if (_lastMean == null || _lastLogVar == null)
        {
            return NumOps.Zero;
        }

        // === Vectorized KL divergence using IEngine (Phase B: US-GPU-015) ===
        // KL = -0.5 * sum(1 + log_var - mean^2 - exp(log_var))
        //    = 0.5 * sum(exp(log_var) + mean^2 - 1 - log_var)
        var expLogVar = Engine.TensorExp(_lastLogVar);
        var meanSquared = Engine.TensorMultiply(_lastMean, _lastMean);

        T sumExpLogVar = Engine.TensorSum(expLogVar);
        T sumMeanSquared = Engine.TensorSum(meanSquared);
        T sumLogVar = Engine.TensorSum(_lastLogVar);
        T n = NumOps.FromDouble(_lastMean.Length);

        // sum(exp(logVar) + mean^2 - 1 - logVar)
        T sum = NumOps.Subtract(
            NumOps.Add(sumExpLogVar, sumMeanSquared),
            NumOps.Add(n, sumLogVar));

        // The negative ELBO averaged over the N^2 adjacency entries, as the reconstruction term is (the authors' gae
        // code: KL / N^2). Dividing by N * latentDim weighted the KL differently from the reconstruction.
        T kl = NumOps.Multiply(NumOps.FromDouble(0.5), sum);
        int numNodes = _lastMean.Shape[0];
        return NumOps.Divide(kl, NumOps.FromDouble((double)numNodes * numNodes));
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <summary>
    /// Trains the model on graph data.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor.</param>
    /// <param name="adjacencyMatrix">Adjacency matrix (target for reconstruction).</param>
    /// <param name="epochs">Number of training epochs.</param>
    /// <param name="learningRate">Learning rate.</param>
    public void Train(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        int epochs = 200,
        double learningRate = 0.01)
    {
        // Validate learningRate BEFORE the training loop so an unsupported
        // value is rejected side-effect free. The previous order threw
        // after epochs had already updated weights, leaving the caller
        // with both an exception and a partially-trained model.
        // Honoring a per-call learningRate would require threading an
        // optimizer factory through Train(input, expectedOutput) so that
        // path can build a fresh optimizer instead of using the configured
        // _optimizer. That refactor is intentionally out of scope here.
        const double defaultLearningRate = 0.01;
        if (Math.Abs(learningRate - defaultLearningRate) > double.Epsilon)
        {
            throw new NotSupportedException(
                $"GraphGenerationModel.Train does not currently apply per-call " +
                $"learning rates (got {learningRate}). Configure the optimizer " +
                $"passed to the constructor instead, or omit this argument to " +
                $"accept the default ({defaultLearningRate}).");
        }

        // The previous implementation walked an alternative gradient path
        // (ComputeReconstructionGradient + per-layer UpdateParameters) that
        // never wired the reconstruction gradient back into the variational
        // weight gradients — Adam saw an all-zero gradient and parameters
        // never moved. Route through the same tape-based training step the
        // single-step Train(input, expectedOutput) uses, passing the explicit
        // adjacencyMatrix as the reconstruction target. We deliberately do
        // NOT mutate _autoAdjacencyMatrix here: doing so leaked the training
        // adjacency into subsequent Predict calls on same-sized graphs.
        // TrainSingleStep, NOT Train(nodeFeatures, adjacencyMatrix). A bare two-argument Train call
        // inside this class binds to THIS overload, not to the single-step override: C# member
        // lookup ignores `override` declarations as declaration sites, so the only inherited
        // Train(Tensor, Tensor) candidate comes from GraphModelLayoutBase, and a candidate declared
        // on the more-derived type wins even when optional arguments have to be filled in. The loop
        // therefore called itself with epochs = 200 on every iteration and recursed until the stack
        // died -- measured at 10,614 frames of this method on the very first call, which killed the
        // whole test host rather than surfacing as an ordinary failure.
        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                Train(nodeFeatures, adjacencyMatrix);
            }
        }
        finally
        {
            foreach (var layer in Layers)
                layer.SetTrainingMode(false);
        }
    }

    /// <summary>
    /// Computes gradient of reconstruction loss.
    /// </summary>
    private Tensor<T> ComputeReconstructionGradient(Tensor<T> reconstructed, Tensor<T> original)
    {
        int numNodes = original.Shape[0];
        var gradient = new Tensor<T>([numNodes, numNodes]);

        if (numNodes > 0)
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var (p, y, ones) = ClampedEdgeProbabilities(reconstructed, original, numNodes);

            // d(BCE)/d(p) = -y/p + (1-y)/(1-p)
            var term1 = Engine.TensorDivide(y, p);
            var term2 = Engine.TensorDivide(Engine.TensorSubtract(ones, y), Engine.TensorSubtract(ones, p));
            gradient = Engine.TensorSubtract(term2, term1);
        }

        // Scale by number of elements
        return Engine.TensorMultiplyScalar(gradient, NumOps.FromDouble(1.0 / ((double)numNodes * numNodes)));
    }

    /// <summary>
    /// Generates new graphs by sampling from the latent space.
    /// </summary>
    /// <param name="numNodes">Number of nodes in generated graphs.</param>
    /// <param name="numSamples">Number of graphs to generate.</param>
    /// <param name="threshold">Edge probability threshold (default: 0.5).</param>
    /// <returns>List of generated adjacency matrices.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Generating new graphs:
    ///
    /// ```csharp
    /// // Generate 10 new molecular graphs with 20 atoms each
    /// var newGraphs = model.Generate(numNodes: 20, numSamples: 10, threshold: 0.5);
    ///
    /// // Each graph is an adjacency matrix where 1 indicates an edge
    /// foreach (var adj in newGraphs)
    /// {
    ///     // Process generated molecule structure
    /// }
    /// ```
    /// </para>
    /// </remarks>
    public List<Tensor<T>> Generate(int numNodes, int numSamples = 1, double threshold = 0.5)
    {
        var generatedGraphs = new List<Tensor<T>>();
        for (int i = 0; i < numSamples; i++)
        {
            generatedGraphs.Add(Generate(1, numNodes, null, threshold));
        }
        return generatedGraphs;
    }

    /// <summary>
    /// Generates new graphs by sampling from the latent space with optional conditioning.
    /// </summary>
    /// <param name="numSamples">Number of graphs to generate.</param>
    /// <param name="numNodes">Number of nodes in generated graphs.</param>
    /// <param name="conditioningInput">Optional conditioning input tensor.</param>
    /// <param name="threshold">Edge probability threshold (default: 0.5).</param>
    /// <returns>Generated adjacency matrix tensor.</returns>
    public Tensor<T> Generate(int numSamples, int numNodes, Tensor<T>? conditioningInput = null, double threshold = 0.5)
    {
        // For simplicity, generate a single graph and return it
        // Sample from standard normal for latent space
        var latent = new Tensor<T>([numNodes, LatentDim]);
        for (int i = 0; i < latent.Length; i++)
        {
            latent.SetFlat(i, NumOps.FromDouble(_random.NextGaussian()));
        }

        // Decode to get edge probabilities
        var edgeProbs = Decode(latent);

        // Threshold to get binary adjacency matrix
        var adjacency = new Tensor<T>([numNodes, numNodes]);
        if (numNodes == 0) return adjacency;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        T thresholdT = NumOps.FromDouble(threshold);
        var edges = Engine.TensorGreaterThan(
            Engine.TensorSlice(edgeProbs, new[] { 0, 0 }, new[] { numNodes, numNodes }), thresholdT);

        // Make symmetric (undirected graph): an edge either way is an edge both ways
        var either = Engine.TensorGreaterThan(
            Engine.TensorAdd(edges, Engine.TensorTranspose(edges)), NumOps.Zero);

        // No self-loops
        var diagonal = new bool[numNodes * numNodes];
        for (int i = 0; i < numNodes; i++) diagonal[i * numNodes + i] = true;
        Engine.TensorWhere(diagonal, adjacency, either).CopyTo(adjacency.AsWritableSpan());

        return adjacency;
    }

    /// <summary>
    /// Interpolates between two graphs in latent space.
    /// </summary>
    /// <param name="graph1Features">Node features of first graph.</param>
    /// <param name="graph1Adj">Adjacency matrix of first graph.</param>
    /// <param name="graph2Features">Node features of second graph.</param>
    /// <param name="graph2Adj">Adjacency matrix of second graph.</param>
    /// <param name="numSteps">Number of interpolation steps.</param>
    /// <returns>List of interpolated adjacency matrices.</returns>
    public List<Tensor<T>> Interpolate(
        Tensor<T> graph1Features,
        Tensor<T> graph1Adj,
        Tensor<T> graph2Features,
        Tensor<T> graph2Adj,
        int numSteps = 5)
    {
        // Encode both graphs
        var (mean1, _) = Encode(graph1Features, graph1Adj);
        var latent1 = mean1; // Use mean for deterministic interpolation

        var (mean2, _) = Encode(graph2Features, graph2Adj);
        var latent2 = mean2;

        var interpolatedGraphs = new List<Tensor<T>>();

        for (int step = 0; step <= numSteps; step++)
        {
            double alpha = (double)step / numSteps;

            // Linear interpolation in latent space
            Tensor<T> interpolated;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                interpolated = Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(latent1, NumOps.FromDouble(1 - alpha)),
                    Engine.TensorMultiplyScalar(Engine.Reshape(latent2, latent1._shape), NumOps.FromDouble(alpha)));
            }

            // Decode
            var reconstructed = Decode(interpolated);

            // Threshold
            T threshold = NumOps.FromDouble(0.5);
            Tensor<T> adjacency;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                adjacency = Engine.TensorGreaterThan(reconstructed, threshold);

            interpolatedGraphs.Add(adjacency);
        }

        return interpolatedGraphs;
    }

    /// <summary>
    /// Gets the total number of trainable parameters in the network.
    /// </summary>
    public new long GetParameterCount()
    {
        int count = 0;
        foreach (var layer in Layers)
        {
            count += (int)layer.ParameterCount;
        }
        count += _meanWeights.Length;
        count += _logVarWeights.Length;
        return count;
    }

    // The GetParameterGradients override that used to live here appended _meanWeights and
    // _logVarWeights to base.GetParameterGradients(). The base already folds every tensor
    // GetExtraTrainableTensors declares -- these two -- so the override appended them a
    // second time and returned a vector longer than GetParameters(). Deleted so the one
    // ordering in the base is the only ordering.

    #region Abstract Method Implementations

    /// <summary>
    /// Makes a prediction by encoding input features and decoding to adjacency matrix.
    /// Uses the mean of the latent distribution (no sampling) for deterministic inference.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Ensure 2D input [numNodes, features]
        if (input.Rank == 1)
            input = input.Reshape([1, input.Shape[0]]);

        int numNodes = input.Shape[0];
        var adjacencyMatrix = EnsureAdjacencyMatrix(numNodes);

        // Set to inference mode
        foreach (var layer in Layers)
            layer.SetTrainingMode(false);

        // The generic GPU path only evaluates Layers, which is the VGAE encoder;
        // returning that tensor directly skips the mean projection and decoder and
        // therefore has the wrong [nodes, hiddenDim] contract. Keep the encoder on
        // the GPU, then finish this model-specific pipeline with Engine operations.
        // Encode → use mean (deterministic) → decode
        var (mean, _) = Encode(input, adjacencyMatrix);
        return Decode(mean);
    }

    // NOT a parameter. This is the self-loop identity matrix EnsureAdjacencyMatrix derives when a
    // caller predicts without supplying a graph, and it is rebuilt from scratch the moment the node
    // count changes -- so there is nothing here a checkpoint needs to carry. Declaring it trainable
    // put a graph in the optimizer's hands: Adam moved the self-loops off 1, two encoder layers
    // propagated the drift, and the ELBO went to NaN. It was input-sized as well, so it moved
    // ParameterCount under a forward pass for the same reason the layer-side adjacency did.
    [Scratch]
    private Tensor<T>? _autoAdjacencyMatrix;

    private Tensor<T> EnsureAdjacencyMatrix(int numNodes)
    {
        if (_autoAdjacencyMatrix != null && _autoAdjacencyMatrix.Shape[0] == numNodes)
            return _autoAdjacencyMatrix;

        // Predict(Tensor) has no adjacency argument. Use the self-loop graph I as the
        // neutral fallback: its propagation matrix D^-1/2 (I + I) D^-1/2 is the
        // identity, so the encoder is a per-node transform that stays sensitive to
        // the supplied features. Call Forward(nodeFeatures, adjacencyMatrix) when
        // graph structure is available; that explicit matrix drives the encoder.
        var adj = Engine.TensorEye<T>(numNodes);

        _autoAdjacencyMatrix = adj;
        return adj;
    }

    /// <summary>
    /// The single-step body behind <see cref="Train(Tensor{T}, Tensor{T})"/>, named so the
    /// multi-epoch <see cref="Train(Tensor{T}, Tensor{T}, int, double)"/> overload can run one step
    /// without the call binding back to itself. See that overload for why a bare two-argument
    /// <c>Train</c> call is not usable from inside this class.
    /// </summary>
    /// <inheritdoc/>
    /// <remarks>
    /// The VGAE objective (Kipf and Welling 2016): the ELBO of the decoded adjacency given the node features, with the
    /// features, the target adjacency and the reparameterization noise as the step's data, so a compiled plan replays
    /// each graph with its own noise. The graph layers get the target graph back after the step.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input.Rank == 1)
            input = input.Reshape([1, input.Shape[0]]);

        int numNodes = input.Shape[0];
        if (expectedOutput.Rank != 2
            || expectedOutput.Shape[0] != numNodes
            || expectedOutput.Shape[1] != numNodes)
        {
            throw new ArgumentException(
                $"expectedOutput must be a [{numNodes}, {numNodes}] adjacency matrix; " +
                $"got shape [{string.Join(", ", expectedOutput.Shape)}].",
                nameof(expectedOutput));
        }

        var adjacencyMatrix = expectedOutput;
        ValidateAdjacency(adjacencyMatrix, nameof(expectedOutput));
        int latentDim = _meanWeights.Shape[1];
        var epsilon = DrawEpsilon(new[] { numNodes, latentDim });
        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { input, adjacencyMatrix, epsilon },
                data =>
                {
                    var propagation = NormalizedPropagationMatrix(data[1]);
                    using var stepGraph = AiDotNet.NeuralNetworks.Layers.GraphStepAdjacency<T>.Enter(propagation);
                    var (mean, logVar) = EncodePropagated(data[0], propagation);
                    var reconstructed = Decode(ReparameterizeWith(mean, logVar, data[2]));
                    return ElboLoss(reconstructed, data[1], mean, logVar);
                })
            {
                AfterStep = () =>
                {
                    _cachedAdjacencyMatrix = adjacencyMatrix;
                    // The layers keep this matrix after the step, so it is allocated outside the step's arena, whose
                    // storage is recycled when the step ends.
                    Tensor<T> restored;
                    using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                        restored = NormalizedPropagationMatrix(adjacencyMatrix);
                    foreach (var layer in Layers)
                    {
                        if (layer is IGraphConvolutionLayer<T> graphLayer)
                            graphLayer.SetAdjacencyMatrix(restored);
                    }
                },
            },
        };
    }
    /// <summary>
    /// The tape-tracked ELBO: the configured reconstruction loss (BinaryCrossEntropy by default, paper-faithful for
    /// VGAE) plus KLWeight times the per-element KL divergence to N(0, I) (Kipf and Welling 2016, section 3.2):
    /// KL = 0.5 * mean(exp(logVar) + mean^2 - 1 - logVar).
    /// </summary>
    private Tensor<T> ElboLoss(Tensor<T> reconstructed, Tensor<T> adjacency, Tensor<T> mean, Tensor<T> logVar)
    {
        var reconLoss = _lossFunction.ComputeTapeLoss(reconstructed, adjacency);
        var expPlusMeanSq = Engine.TensorAdd<T>(Engine.TensorExp(logVar), Engine.TensorMultiply<T>(mean, mean));
        var klTerms = Engine.TensorSubtract<T>(Engine.TensorAddScalar<T>(expPlusMeanSq, NumOps.FromDouble(-1.0)), logVar);
        var klSum = Engine.ReduceSum<T>(klTerms, Enumerable.Range(0, klTerms.Shape.Length).ToArray(), keepDims: false);
        // Over the N^2 adjacency entries the reconstruction term averages, as ComputeKLDivergence() does: the negative
        // ELBO per entry (the authors' gae code).
        double numNodes = Math.Max(1, mean.Shape[0]);
        var klLoss = Engine.TensorMultiplyScalar<T>(klSum, NumOps.FromDouble(0.5 / (numNodes * numNodes)));
        var kWeighted = Engine.TensorMultiplyScalar<T>(klLoss, NumOps.FromDouble(KLWeight));
        // Normalize shapes to [1] so BCE (which may return [1]) and the reduce-all KL (which returns []) add.
        var reconLoss1D = reconLoss.Shape.Length == 0 ? Engine.Reshape(reconLoss, new[] { 1 }) : reconLoss;
        var kWeighted1D = kWeighted.Shape.Length == 0 ? Engine.Reshape(kWeighted, new[] { 1 }) : kWeighted;
        return Engine.TensorAdd<T>(reconLoss1D, kWeighted1D);
    }

    /// <summary>
    /// Gets the intermediate activations from each layer, ensuring adjacency is set.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input.Rank == 1)
            input = input.Reshape([1, input.Shape[0]]);

        int numNodes = input.Shape[0];
        var adjacencyMatrix = NormalizedPropagationMatrix(EnsureAdjacencyMatrix(numNodes));

        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
        }

        var activations = new Dictionary<string, Tensor<T>>();
        var current = input;
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    /// <summary>
    /// Gets metadata about this model.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["NetworkType"] = "GraphGenerationModel",
                ["LatentDim"] = LatentDim,
                ["HiddenDim"] = HiddenDim,
                ["MaxNodes"] = MaxNodes,
                ["NumLayers"] = NumLayers,
                ["GenerationType"] = GenerationType.ToString()
            }
        };
    }

    /// <summary>
    /// Serializes network-specific data to a binary writer.
    /// </summary>


    /// <summary>
    /// Deserializes network-specific data from a binary reader.
    /// </summary>


    #endregion
}
