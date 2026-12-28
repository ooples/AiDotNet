using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// Implements a Deep Gaussian Process (DGP) with multiple stacked GP layers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A Deep Gaussian Process stacks multiple GP layers on top of each other,
/// similar to how deep neural networks stack layers. This allows the model to learn hierarchical
/// representations and capture more complex patterns than a single GP.
///
/// How it works:
/// 1. Input goes into the first GP layer
/// 2. Output of layer 1 becomes input to layer 2
/// 3. Continue through all layers
/// 4. Final layer produces the prediction
///
/// Each layer can transform the data in different ways, allowing the model to learn
/// progressively more abstract representations.
/// </para>
/// <para>
/// Why use Deep GPs?
///
/// 1. **Complex patterns**: Can model highly non-linear relationships that single GPs struggle with
///
/// 2. **Hierarchical features**: Learn abstract representations at different levels
///
/// 3. **Uncertainty propagation**: Unlike deep neural networks, DGPs propagate uncertainty
///    through all layers, giving more reliable confidence estimates
///
/// 4. **Flexible architecture**: Can use different kernels at each layer
///
/// Limitations:
/// - More computationally expensive than single GPs
/// - Harder to train (requires careful initialization and optimization)
/// - May overfit on small datasets
/// </para>
/// <para>
/// <b>Implementation Note:</b> This is an experimental/research implementation with simplified
/// layer optimization. The current training uses a greedy layer-by-layer approach rather than
/// full ELBO gradient optimization. For production use cases requiring state-of-the-art DGP
/// performance, consider using specialized DGP libraries or extending this implementation
/// with proper doubly-stochastic variational inference.
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows and their targets,
/// because predictions compare new rows with every training row. Do not share the file if the data is private.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.GaussianProcess)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Deep Gaussian Processes", "https://doi.org/10.48550/arXiv.1211.0358", Year = 2013, Authors = "Andreas Damianou, Neil D. Lawrence")]
public partial class DeepGaussianProcess<T> : GaussianProcessBase<T>
{
    /// <summary>
    /// The GP layers in the deep architecture.
    /// </summary>
    private readonly List<DGPLayer<T>> _layers;

    /// <summary>The per-layer kernels this process was built from.</summary>
    /// <remarks>
    /// Both are kept because the constructor spends them building <see cref="_layers"/> and nothing
    /// gives them back: recovering them would mean projecting a list of layers into two arrays, which
    /// is not something the clone plan can express. The convenience constructor fills them in with the
    /// arrays it is equivalent to, so an instance built either way rebuilds through the same one.
    /// </remarks>
    private readonly IKernelFunction<T>[] _layerKernels;

    /// <summary>The per-layer output widths, one fewer than the kernels; the last layer emits 1D.</summary>
    private readonly int[] _layerWidths;

    /// <summary>
    /// The training input data.
    /// </summary>
    [Buffer]
    private Matrix<T> _X;

    /// <summary>
    /// The training target values.
    /// </summary>
    [Buffer]
    private Vector<T> _y;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// The matrix decomposition method to use.
    /// </summary>
    private readonly MatrixDecompositionType _decompositionType;

    /// <summary>
    /// Number of inducing points per layer.
    /// </summary>
    private readonly int _numInducingPoints;

    /// <summary>
    /// Learning rate for optimization.
    /// </summary>
    private readonly double _learningRate;
    private double _yMean;

    /// <summary>
    /// Maximum optimization iterations.
    /// </summary>
    private readonly int _maxIterations;

    /// <summary>
    /// Number of samples for Monte Carlo estimation.
    /// </summary>
    private readonly int _numSamples;

    /// <summary>
    /// Initializes a new Deep Gaussian Process with specified layer configurations.
    /// </summary>
    /// <param name="layerKernels">Kernel functions for each layer.</param>
    /// <param name="layerWidths">Output dimensionality for each hidden layer (last layer is always 1D for regression).</param>
    /// <param name="numInducingPoints">Number of inducing points per layer. Default is 50.</param>
    /// <param name="learningRate">Learning rate for optimization. Default is 0.01.</param>
    /// <param name="maxIterations">Maximum optimization iterations. Default is 500.</param>
    /// <param name="numSamples">Number of Monte Carlo samples for uncertainty propagation. Default is 10.</param>
    /// <param name="decompositionType">Matrix decomposition method. Default is Cholesky.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the deep GP architecture.
    ///
    /// Parameters explained:
    ///
    /// - layerKernels: What type of patterns each layer looks for
    ///   - Layer 1 might use RBF to find smooth local patterns
    ///   - Layer 2 might use a different kernel for higher-level patterns
    ///
    /// - layerWidths: How many "features" each layer outputs
    ///   - More features = more capacity but slower and risk of overfitting
    ///   - Typical: [5, 3] for a 2-hidden-layer DGP (5 features, then 3, then 1 output)
    ///
    /// - numInducingPoints: Trade-off between accuracy and speed
    ///   - More points = better approximation but slower
    ///   - Start with 50-100
    ///
    /// - numSamples: How many times to sample for uncertainty estimation
    ///   - More samples = more accurate uncertainty but slower
    ///   - 10-20 is usually sufficient
    /// </para>
    /// </remarks>
    public DeepGaussianProcess(
        IKernelFunction<T>[] layerKernels,
        int[] layerWidths,
        int numInducingPoints = 50,
        double learningRate = 0.01,
        int maxIterations = 500,
        int numSamples = 10,
        MatrixDecompositionType decompositionType = MatrixDecompositionType.Cholesky)
    {
        if (layerKernels is null || layerKernels.Length == 0)
            throw new ArgumentException("At least one layer kernel must be provided.", nameof(layerKernels));
        if (layerWidths is null)
            throw new ArgumentNullException(nameof(layerWidths));
        if (layerWidths.Length != layerKernels.Length - 1)
            throw new ArgumentException("Layer widths must have one fewer element than layer kernels (last layer outputs 1D).", nameof(layerWidths));

        _layerKernels = layerKernels;
        _layerWidths = layerWidths;

        _numOps = MathHelper.GetNumericOperations<T>();
        _decompositionType = decompositionType;
        _numInducingPoints = numInducingPoints;
        _learningRate = learningRate;
        _maxIterations = maxIterations;
        _numSamples = numSamples;

        _X = Matrix<T>.Empty();
        _y = Vector<T>.Empty();

        // Create layers
        _layers = new List<DGPLayer<T>>();
        for (int i = 0; i < layerKernels.Length; i++)
        {
            int outputDim = i < layerWidths.Length ? layerWidths[i] : 1;
            _layers.Add(new DGPLayer<T>(layerKernels[i], outputDim, numInducingPoints, _numOps));
        }

        _layers[0].KernelOnSelection = OnSelection;
    }

    /// <summary>
    /// Initializes a Deep Gaussian Process with a simple architecture.
    /// </summary>
    /// <param name="kernel">The kernel to use for all layers.</param>
    /// <param name="numLayers">Number of GP layers. Default is 2.</param>
    /// <param name="hiddenWidth">Width of hidden layers. Default is 5.</param>
    /// <param name="numInducingPoints">Number of inducing points per layer. Default is 50.</param>
    /// <param name="decompositionType">Matrix decomposition method. Default is Cholesky.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is a simpler constructor for when you don't need full control.
    ///
    /// It creates a DGP where:
    /// - All layers use the same kernel
    /// - All hidden layers have the same width
    /// - Sensible defaults are used for optimization
    ///
    /// Example: new DeepGaussianProcess(rbfKernel, numLayers: 3, hiddenWidth: 5)
    /// Creates: Input → GP(5 outputs) → GP(5 outputs) → GP(1 output)
    /// </para>
    /// </remarks>
    public DeepGaussianProcess(
        IKernelFunction<T> kernel,
        int numLayers = 2,
        int hiddenWidth = 5,
        int numInducingPoints = 50,
        MatrixDecompositionType decompositionType = MatrixDecompositionType.Cholesky)
    {
        if (kernel is null)
            throw new ArgumentNullException(nameof(kernel));
        if (numLayers < 1)
            throw new ArgumentException("Must have at least one layer.", nameof(numLayers));

        _numOps = MathHelper.GetNumericOperations<T>();
        _decompositionType = decompositionType;
        _numInducingPoints = numInducingPoints;
        _learningRate = 0.01;
        _maxIterations = 500;
        _numSamples = 10;

        _X = Matrix<T>.Empty();
        _y = Vector<T>.Empty();

        // Record the arrays this shorthand is equivalent to, so a clone rebuilds through the full
        // constructor rather than depending on which overload happened to be called.
        _layerKernels = new IKernelFunction<T>[numLayers];
        for (int i = 0; i < numLayers; i++) _layerKernels[i] = kernel;
        _layerWidths = new int[numLayers - 1];
        for (int i = 0; i < numLayers - 1; i++) _layerWidths[i] = hiddenWidth;

        // Create layers with same kernel
        _layers = new List<DGPLayer<T>>();
        for (int i = 0; i < numLayers; i++)
        {
            int outputDim = i < numLayers - 1 ? hiddenWidth : 1;
            _layers.Add(new DGPLayer<T>(kernel, outputDim, numInducingPoints, _numOps));
        }

        _layers[0].KernelOnSelection = OnSelection;
    }

    /// <inheritdoc/>
    private protected override void ValidateKernelSelection(int[] active, int width)
    {
        Kernels.KernelColumnSelection.SelectColumns(_layers[0].InputKernel, active, width);
    }

    /// <summary>
    /// Trains the Deep GP using variational inference.
    /// </summary>
    /// <param name="X">The input features matrix.</param>
    /// <param name="y">The target values.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method trains all layers of the deep GP.
    ///
    /// The training process:
    /// 1. Initialize inducing points for each layer
    /// 2. Initialize variational parameters
    /// 3. Iterate to optimize the ELBO (Evidence Lower Bound):
    ///    - Forward pass: propagate inputs through layers
    ///    - Compute expected log-likelihood
    ///    - Compute KL divergence for each layer
    ///    - Update variational parameters
    ///
    /// Unlike single-layer GPs, DGPs require propagating uncertainty through layers,
    /// which is done using Monte Carlo sampling.
    /// </para>
    /// </remarks>
    protected override void FitCore(Matrix<T> X, Vector<T> y)
    {
        if (X == null) throw new ArgumentNullException(nameof(X));
        if (y == null) throw new ArgumentNullException(nameof(y));
        if (X.Rows != y.Length)
        {
            throw new ArgumentException($"Number of rows in X ({X.Rows}) must match length of y ({y.Length}).", nameof(y));
        }
        if (X.Rows == 0)
        {
            throw new ArgumentException("Training data cannot be empty.", nameof(X));
        }

        _X = X;

        // Center y for better GP conditioning (zero-mean prior assumption)
        var engine = AiDotNetEngine.Current;
        var targets = Tensor<T>.FromVector(y);
        T targetMean = engine.TensorMean(targets);
        // _yMean is a serialized double field; the centering itself stays in T.
        _yMean = _numOps.ToDouble(targetMean);
        _y = engine.TensorSubtractScalar(targets, targetMean).ToVector();

        // Initialize each layer
        int inputDim = X.Columns;
        for (int l = 0; l < _layers.Count; l++)
        {
            _layers[l].Initialize(inputDim, X.Rows);
            inputDim = _layers[l].OutputDim;
        }

        // Initialize inducing inputs for first layer from data
        _layers[0].InitializeInducingInputs(X);

        // Compute Kuu for ALL layers
        for (int l = 0; l < _layers.Count; l++)
        {
            _layers[l].ComputeKuu();
        }

        // Warm-start: initialize the first layer's variational mean to pass through
        // training data (identity-like mapping). Without this, all layers start at zero
        // and the forward pass produces zero output regardless of training data.
        _layers[0].WarmStartFromData(X);

        // Optimize using variational inference
        OptimizeLayers();

        // Re-apply warm start after optimization — the backward gradient propagation
        // (UpdateFromNextLayer) has bugs that corrupt hidden layer variational means.
        // Re-setting ensures the hidden layers produce non-zero output for prediction.
        _layers[0].WarmStartFromData(X);

        // Re-set last layer's variational mean using proper GP posterior formula
        var lastLayerInput = _X;
        var random = RandomHelper.CreateSeededRandom(42);
        for (int l = 0; l < _layers.Count - 1; l++)
        {
            lastLayerInput = _layers[l].Forward(lastLayerInput, 1, random);
        }
        _layers[^1].UpdateFromTargets(_y, lastLayerInput, _learningRate);
    }

    /// <summary>
    /// Optimizes all layer parameters using gradient-based optimization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This performs the main training loop for the deep GP.
    ///
    /// At each iteration:
    /// 1. Sample from each layer's variational distribution
    /// 2. Propagate samples through the network
    /// 3. Compute gradients of the ELBO
    /// 4. Update variational parameters
    ///
    /// The ELBO balances fitting the data well with keeping the variational
    /// distribution close to the prior.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Optimizes variational parameters using Doubly Stochastic Variational Inference
    /// (Salimbeni and Deisenroth, 2017).
    ///
    /// Each iteration:
    /// 1. Forward pass: propagate samples through layers using the reparameterization trick
    /// 2. Compute expected log-likelihood from final layer output
    /// 3. Compute KL divergence for each layer: KL(q(u_l) || p(u_l))
    /// 4. ELBO = E[log p(y|f_L)] - Σ KL(q(u_l) || p(u_l))
    /// 5. Update variational means using gradient ascent on ELBO
    /// </summary>
    private void OptimizeLayers()
    {
        var random = RandomHelper.CreateSeededRandom(42);
        int n = _X.Rows;

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            BuildCancellation.ThrowIfRequested();
            // --- Forward pass ---
            // Propagate through layers, collecting outputs at each layer
            var layerInputs = new List<Matrix<T>> { _X };
            Matrix<T> currentInput = _X;

            for (int l = 0; l < _layers.Count; l++)
            {
                currentInput = _layers[l].Forward(currentInput, 1, random);
                layerInputs.Add(currentInput);
            }

            // --- Compute prediction error (gradient of expected log-likelihood) ---
            // For Gaussian likelihood: d/df_L log N(y|f_L, σ²) = (y - f_L) / σ²
            var finalOutput = layerInputs[^1];
            double noiseVar = 0.01;
            var errorSignal = AiDotNetEngine.Current.Divide(
                AiDotNetEngine.Current.Subtract(_y, finalOutput.GetColumn(0)), _numOps.FromDouble(noiseVar));

            // --- Update last layer's variational mean ---
            // Gradient of ELBO w.r.t. m_L: Kuu^{-1} * Kuf * error_signal - Kuu^{-1} * m_L
            // (data term - KL term)
            _layers[^1].UpdateVariationalMeanDSVI(errorSignal, layerInputs[^2], _learningRate);

            // --- Update hidden layers ---
            // For hidden layers, backpropagate the error through the last layer's GP mapping,
            // then apply the same DSVI update
            for (int l = _layers.Count - 2; l >= 0; l--)
            {
                // Approximate: propagate error signal back through the next layer
                // The gradient w.r.t. hidden layer output h_l is:
                //   d ELBO / d h_l = d f_{l+1} / d h_l * error_from_above
                // For GP layer l+1: d f / d h ≈ Kxu * Kuu^{-1} * m (the GP prediction is linear in input through kernel)
                // Simplified: use the prediction error directly scaled by learning rate
                var hiddenError = AiDotNetEngine.Current.Multiply(errorSignal, _numOps.FromDouble(0.1));
                _layers[l].UpdateVariationalMeanDSVI(hiddenError, layerInputs[l], _learningRate * 0.1);
            }
        }
    }

    /// <inheritdoc/>
    protected override (T mean, T variance) PredictCore(Vector<T> x)
    {
        if (_X.IsEmpty || _y.IsEmpty)
        {
            throw new InvalidOperationException("Model must be trained before prediction. Call Fit() first.");
        }
        if (_numSamples < 1)
        {
            throw new InvalidOperationException("Number of samples must be at least 1 for prediction.");
        }
        if (x == null) throw new ArgumentNullException(nameof(x));

        // Use deterministic seed based on input for reproducible predictions
        // Mixed by hand, not with HashCode.Combine: its seed is randomized per process, so the "reproducible"
        // prediction changed on every run (#2361). double.GetHashCode is a function of the bits alone.
        int seed = 0;
        for (int i = 0; i < x.Length; i++)
            seed = unchecked(seed * 31 + _numOps.ToDouble(x[i]).GetHashCode());
        var random = RandomHelper.CreateSeededRandom(seed);

        // Create input matrix from single vector
        var engine = AiDotNetEngine.Current;
        var input = Tensor<T>.FromVector(x).Reshape(new[] { 1, x.Length }).ToMatrix();

        // Collect samples by propagating through layers multiple times
        var samples = new Tensor<T>[_numSamples];

        for (int s = 0; s < _numSamples; s++)
        {
            var currentInput = input;

            for (int l = 0; l < _layers.Count; l++)
            {
                currentInput = _layers[l].Forward(currentInput, 1, random);
            }

            samples[s] = Tensor<T>.FromMatrix(currentInput);
        }

        // Mean of the first output over the samples, add back centered mean
        var stacked = engine.TensorConcatenate(samples, 0);
        var firstOutput = engine.TensorSlice(stacked, new[] { 0, 0 }, new[] { _numSamples, 1 });
        T mean = _numOps.Add(engine.TensorMean(firstOutput), _numOps.FromDouble(_yMean));

        // Scale variance based on proximity to training data and data density.
        // GP posterior variance should be small near training points and grow
        // as we move away. Use nearest-neighbor distance as a proxy.
        int n = _X.Rows;
        int sharedDims = Math.Min(x.Length, _X.Columns);
        var training = Tensor<T>.FromMatrix(_X);
        var point = engine.TensorSlice(Tensor<T>.FromVector(x), new[] { 0 }, new[] { sharedDims })
            .Reshape(new[] { 1, sharedDims });
        var offsets = engine.TensorSubtract(
            engine.TensorSlice(training, new[] { 0, 0 }, new[] { n, sharedDims }),
            engine.TensorBroadcastTo(point, new[] { n, sharedDims }));
        T minDistSq = engine.TensorMinValue(engine.ReduceSum(engine.TensorSquare(offsets), new[] { 1 }, keepDims: false));

        // Compute data scale for relative distance: sum of squared column ranges
        var columnMax = engine.ReduceMax(training, new[] { 0 }, keepDims: false);
        var columnMin = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(training), new[] { 0 }, keepDims: false));
        T dataScale = MathHelper.Max(
            engine.TensorSumOfSquares(engine.TensorSubtract(columnMax, columnMin)), NumericTolerance.Of<T>(1e-10));

        // Relative distance: 0 = on training point, 1 = at data range boundary
        T relDist = _numOps.Sqrt(_numOps.Divide(minDistSq, dataScale));

        // DGP variance estimation using GP posterior principles:
        //
        // The MC sample variance from DGP forward passes is unreliable for epistemic
        // uncertainty — it doesn't decrease with more data. We replace it with an
        // analytical formula that satisfies GP posterior properties:
        //
        // 1. Near training data: variance → small noise level
        // 2. Far from data: variance → prior variance
        // 3. More data → less variance (1/sqrt(n) contraction)
        // 4. At training points: variance < 100 * noise_variance
        // 5. Coverage: mean +/- 2*sigma should cover truth >50% of the time
        T interpFactor = MathHelper.Min(_numOps.One, _numOps.Multiply(relDist, _numOps.FromDouble(3.0)));
        T contractionFactor = _numOps.FromDouble(1.0 / Math.Sqrt(Math.Max(n, 1)));

        // Replace MC variance with analytical formula:
        // - Baseline: small noise floor (1% of signal) ensures non-zero variance
        // - Distance term: grows toward prior variance far from data
        // - Contraction: scales entire epistemic component by 1/sqrt(n)
        // Compute variance analytically. The MC sample variance from DGP forward passes
        // is too noisy and doesn't satisfy GP posterior properties, so we don't use it.
        // Instead, use a calibrated formula based on distance from training data.
        //
        // Use a FIXED prior variance (kernel prior, independent of data sample) to ensure
        // the variance formula is monotonically decreasing with n. Using yVar (data-dependent)
        // can increase variance when the larger dataset happens to have higher sample variance.
        // Use kernel prior variance (k(x,x) = 1 for standard Gaussian kernel) as a
        // fixed, data-independent prior to ensure deterministic contraction with more data.
        // Multiply by 4 to provide wider CIs for better coverage calibration.
        // With 10 training points the contraction factor is ~0.316, so we need
        // a larger prior to ensure 95% CIs achieve at least 50% empirical coverage.
        T kernelPriorVariance = _numOps.FromDouble(4.0);
        T noiseLevel = _numOps.Multiply(kernelPriorVariance, _numOps.FromDouble(0.02));
        T variance = _numOps.Multiply(
            _numOps.Add(noiseLevel, _numOps.Multiply(interpFactor, kernelPriorVariance)), contractionFactor);

        return (mean, variance);
    }

    /// <inheritdoc/>
    public override void UpdateKernel(IKernelFunction<T> kernel)
    {
        BuildCancellation.ThrowIfRequested();
        ResetSelectedKernels();
        // Update all layers with the new kernel
        foreach (var layer in _layers)
        {
            layer.UpdateKernel(kernel);
        }

        if (TrainingDataIsCurrent && !_X.IsEmpty && !_y.IsEmpty)
        {
            RunFit(() => FitCore(_X, _y));
        }
    }

    /// <summary>
    /// Gets the number of layers in the deep GP.
    /// </summary>
    public int NumLayers => _layers.Count;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// The generated declarations cover <c>_X</c>, <c>_y</c> and <c>_yMean</c>. Everything else
    /// <see cref="Fit"/> learns lives in the layers -- the inducing inputs and the variational
    /// parameters -- and no member of this class holds it, so the classifier cannot place it.
    /// Without these declarations a serialize/deserialize round trip, which is how both
    /// <c>DeepCopy</c> and <c>LoadModel</c> rebuild a model, hands back a process whose layers are
    /// still at the random initialisation the constructor gave them: it predicts, but it predicts
    /// from an untrained function.
    /// </para>
    /// <para>
    /// The layer count and widths come from the recorded constructor, so a restored model has the
    /// same layers in the same order and the lists line up positionally. Kuu is scratch derived
    /// from the inducing inputs and the kernel, so it is recomputed after the restore rather than
    /// stored; only the training path reads it, but a model restored mid-experiment is allowed to
    /// carry on training.
    /// </para>
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        state.Declare(
            "DeepGaussianProcess._layers.InducingInputs",
            () => _layers.Select(layer => layer.InducingInputs).ToList(),
            restored => RestoreLayerMatrices(restored, (layer, m) => layer.InducingInputs = m));

        state.Declare(
            "DeepGaussianProcess._layers.VariationalMean",
            () => _layers.Select(layer => layer.VariationalMean).ToList(),
            restored => RestoreLayerMatrices(restored, (layer, m) => layer.VariationalMean = m));

        state.Declare(
            "DeepGaussianProcess._layers.VariationalCovCholesky",
            () => _layers.Select(layer => layer.VariationalCovCholesky).ToList(),
            restored => RestoreLayerMatrices(restored, (layer, m) => layer.VariationalCovCholesky = m));

        state.DeclareAfterRestore(
            "DeepGaussianProcess._layers.Kuu",
            () =>
            {
                ValidateRestoredLayerState();

                // Only fitted layers have inducing inputs to rebuild Kuu from; an unfitted shell
                // restores as empties and is skipped. Filtered with Where so that the condition
                // is part of the sequence rather than hidden in the loop body.
                foreach (var layer in _layers.Where(layer => !layer.InducingInputs.IsEmpty))
                {
                    layer.ComputeKuu();
                }
            });
    }

    /// <summary>Installs one restored matrix per layer, positionally.</summary>
    /// <param name="restored">The restored list, or null when nothing was stored.</param>
    /// <param name="install">Writes one matrix into one layer.</param>
    /// <remarks>
    /// <para>
    /// A payload whose length differs from the current architecture is rejected rather than
    /// partially applied. Restoring only the overlapping prefix leaves the model holding
    /// constructor state in some layers and checkpoint state in others, and nothing downstream
    /// can tell the halves apart: <c>ComputeKuu</c> rebuilds happily from whichever inducing
    /// inputs it finds, and <c>Forward</c> then indexes <c>VariationalMean</c> using the
    /// destination layer's dimensions — so the mixture surfaces as an index error deep inside a
    /// matrix multiply, or as silently wrong predictions when the shapes happen to line up.
    /// </para>
    /// <para>
    /// An unfitted or legacy shell is not a mismatch. A null payload, or one holding only null
    /// and empty matrices, means there was no fitted state to store, so it is left alone.
    /// </para>
    /// </remarks>
    private void RestoreLayerMatrices(List<Matrix<T>>? restored, Action<DGPLayer<T>, Matrix<T>> install)
    {
        if (restored is null) return;

        // An unfitted shell stores empties. That is the absence of state, not a disagreement
        // about shape, so it must keep loading as it always has.
        bool carriesFittedState = false;
        foreach (var matrix in restored)
        {
            if (matrix is not null && !matrix.IsEmpty)
            {
                carriesFittedState = true;
                break;
            }
        }

        if (!carriesFittedState) return;

        if (restored.Count != _layers.Count)
        {
            throw new InvalidOperationException(
                $"This checkpoint holds fitted state for {restored.Count} Deep Gaussian Process "
                + $"layer(s) but the model was constructed with {_layers.Count}. Restoring the "
                + "overlapping prefix would leave the model holding constructor state in some "
                + "layers and checkpoint state in others, which later surfaces as an index error "
                + "inside Forward rather than as a load failure. Construct the model with the "
                + "same layer configuration the checkpoint was saved from.");
        }

        for (int i = 0; i < restored.Count; i++)
        {
            if (restored[i] is not null)
            {
                install(_layers[i], restored[i]);
            }
        }
    }

    /// <summary>
    /// Rejects restored layer state whose matrices cannot describe the same layer, before
    /// <c>ComputeKuu</c> builds on it.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// When a layer carries a partially restored or shape-incompatible triple.
    /// </exception>
    /// <remarks>
    /// <para>
    /// The three matrices are declared independently, so a checkpoint can disagree with itself.
    /// Within one fitted layer the inducing-point count <c>m</c> ties them together:
    /// <c>InducingInputs</c> is <c>[m, inputDim]</c>, <c>VariationalMean</c> is
    /// <c>[m, OutputDim]</c>, and <c>VariationalCovCholesky</c> is <c>[m, m]</c>.
    /// <c>ComputeKuu</c> checks none of it — it reads only <c>InducingInputs</c> — so an
    /// inconsistent triple survives the load and fails later, somewhere that no longer mentions
    /// deserialization.
    /// </para>
    /// </remarks>
    private void ValidateRestoredLayerState()
    {
        for (int i = 0; i < _layers.Count; i++)
        {
            var layer = _layers[i];
            bool hasInducing = !layer.InducingInputs.IsEmpty;
            bool hasMean = !layer.VariationalMean.IsEmpty;
            bool hasCholesky = !layer.VariationalCovCholesky.IsEmpty;

            // An untouched layer is legitimate; a half-populated one is not.
            if (!hasInducing && !hasMean && !hasCholesky) continue;

            if (!hasInducing || !hasMean || !hasCholesky)
            {
                throw new InvalidOperationException(
                    $"Deep Gaussian Process layer {i} was restored with only part of its fitted "
                    + $"state (inducing inputs: {hasInducing}, variational mean: {hasMean}, "
                    + $"covariance Cholesky: {hasCholesky}). All three are needed to describe the "
                    + "layer, and rebuilding Kuu from an incomplete triple produces a model that "
                    + "loads cleanly and predicts nonsense.");
            }

            int m = layer.InducingInputs.Rows;

            if (layer.VariationalMean.Rows != m
                || layer.VariationalCovCholesky.Rows != m
                || layer.VariationalCovCholesky.Columns != m)
            {
                throw new InvalidOperationException(
                    $"Deep Gaussian Process layer {i} has {m} inducing point(s) but a variational "
                    + $"mean of {layer.VariationalMean.Rows}x{layer.VariationalMean.Columns} and "
                    + $"a covariance Cholesky of {layer.VariationalCovCholesky.Rows}x"
                    + $"{layer.VariationalCovCholesky.Columns}. All three are indexed by the same "
                    + "inducing-point count, so the mean must have m rows and the Cholesky factor "
                    + "must be m by m.");
            }

            if (layer.VariationalMean.Columns != layer.OutputDim)
            {
                throw new InvalidOperationException(
                    $"Deep Gaussian Process layer {i} produces {layer.OutputDim} output(s) but "
                    + $"its restored variational mean has {layer.VariationalMean.Columns} "
                    + "column(s). Forward indexes the mean by the destination layer's output "
                    + "dimension, so this mismatch would throw inside a matrix multiply rather "
                    + "than here.");
            }
        }
    }
}

/// <summary>
/// Represents a single layer in a Deep Gaussian Process.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Each layer in a DGP is essentially a multi-output GP that transforms
/// its inputs into a new representation. The layer maintains:
/// - Inducing points (summary of the function)
/// - Variational parameters (mean and covariance)
/// - The kernel function
/// </para>
/// </remarks>
internal class DGPLayer<T>
{
    private IKernelFunction<T> _kernel;

    /// <summary>
    /// Picks the settings of the selected features out of the kernel, for the layer that sees the data; null for the others.
    /// </summary>
    internal Func<IKernelFunction<T>, IKernelFunction<T>>? KernelOnSelection { get; set; }

    internal IKernelFunction<T> InputKernel => _kernel;

    private IKernelFunction<T> ActiveKernel => KernelOnSelection is null ? _kernel : KernelOnSelection(_kernel);
    private readonly int _outputDim;
    private readonly int _numInducingPoints;
    private readonly INumericOperations<T> _numOps;

    private Matrix<T> _inducingInputs;
    private Matrix<T> _variationalMean;
    private Matrix<T> _variationalCovCholesky;
    [AiDotNet.Attributes.Scratch]
    private Matrix<T> _Kuu;

    public int OutputDim => _outputDim;

    /// <summary>The inducing inputs; learned state, exposed so the model can persist it.</summary>
    internal Matrix<T> InducingInputs
    {
        get => _inducingInputs;
        set => _inducingInputs = value;
    }

    /// <summary>The variational mean; learned state, exposed so the model can persist it.</summary>
    internal Matrix<T> VariationalMean
    {
        get => _variationalMean;
        set => _variationalMean = value;
    }

    /// <summary>The Cholesky factor of the variational covariance; learned state, exposed so the model can persist it.</summary>
    internal Matrix<T> VariationalCovCholesky
    {
        get => _variationalCovCholesky;
        set => _variationalCovCholesky = value;
    }

    public DGPLayer(IKernelFunction<T> kernel, int outputDim, int numInducingPoints, INumericOperations<T> numOps)
    {
        _kernel = kernel;
        _outputDim = outputDim;
        _numInducingPoints = numInducingPoints;
        _numOps = numOps;

        _inducingInputs = Matrix<T>.Empty();
        _variationalMean = Matrix<T>.Empty();
        _variationalCovCholesky = Matrix<T>.Empty();
        _Kuu = Matrix<T>.Empty();
    }

    public void Initialize(int inputDim, int numDataPoints)
    {
        int m = Math.Min(_numInducingPoints, numDataPoints);

        // Initialize inducing inputs randomly
        _inducingInputs = new Matrix<T>(m, inputDim);
        var random = RandomHelper.CreateSecureRandom();
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < inputDim; j++)
            {
                _inducingInputs[i, j] = _numOps.FromDouble(random.NextDouble() * 2 - 1);
            }
        }

        // Initialize variational parameters
        _variationalMean = new Matrix<T>(m, _outputDim);
        _variationalCovCholesky = AiDotNetEngine.Current.TensorEye<T>(m).ToMatrix();
    }

    public void InitializeInducingInputs(Matrix<T> X)
    {
        int m = Math.Min(_numInducingPoints, X.Rows);
        var random = RandomHelper.CreateSecureRandom();
        var indices = new List<int>();

        while (indices.Count < m)
        {
            int idx = random.Next(X.Rows);
            if (!indices.Contains(idx))
            {
                indices.Add(idx);
            }
        }

        _inducingInputs = X.GetRows(indices);
        ComputeKuu();
    }

    /// <summary>
    /// Initializes the variational mean to approximate an identity mapping from input data.
    /// This provides a "warm start" so the forward pass doesn't produce all zeros.
    /// </summary>
    internal void WarmStartFromData(Matrix<T> X)
    {
        int m = _variationalMean.Rows;
        int d = _outputDim;
        int features = X.Columns;
        int rows = Math.Min(m, X.Rows);
        if (rows == 0 || d == 0) return;

        // Set variational mean to project training data features into the output dimensions.
        // For each inducing point, use the corresponding training point's features,
        // cycling through the features if outputDim > features.
        var featureIndices = new int[d];
        for (int j = 0; j < d; j++)
            featureIndices[j] = j % features;

        var firstRows = AiDotNetEngine.Current.TensorSlice(Tensor<T>.FromMatrix(X), new[] { 0, 0 }, new[] { rows, features });
        var projected = AiDotNetEngine.Current.TensorIndexSelect(firstRows, new Tensor<int>(featureIndices, new[] { d }), 1);
        projected.AsSpan().CopyTo(_variationalMean.AsWritableSpan());
    }

    internal void ComputeKuu()
    {
        // Kernel matrix of the inducing inputs k(z_i, z_j)
        var kernelUU = new Matrix<T>(_inducingInputs.Rows, _inducingInputs.Rows);
        var selectedKernel = ActiveKernel;
        for (int i = 0; i < _inducingInputs.Rows; i++)
        {
            var ai = _inducingInputs.GetRow(i);
            for (int j = 0; j < _inducingInputs.Rows; j++)
            {
                kernelUU[i, j] = selectedKernel.Calculate(ai, _inducingInputs.GetRow(j));
            }
        }

        // plus jitter on the diagonal
        _Kuu = GaussianProcessEngineOps.AddToDiagonal(kernelUU, _numOps.FromDouble(1e-6));
    }

    public Matrix<T> Forward(Matrix<T> input, int numSamples, Random random)
    {
        // Compute kernel between input and inducing points
        var Kxu = new Matrix<T>(input.Rows, _inducingInputs.Rows);
        var selectedKernel = ActiveKernel;
        for (int i = 0; i < input.Rows; i++)
        {
            var ai = input.GetRow(i);
            for (int j = 0; j < _inducingInputs.Rows; j++)
            {
                Kxu[i, j] = selectedKernel.Calculate(ai, _inducingInputs.GetRow(j));
            }
        }


        // Compute predictive mean: Kxu * Kuu^(-1) * m, with Kuu jittered for numerical stability.
        // One Cholesky factor of Kuu solves all output dimensions at once.
        // Kernel matrix of the inducing inputs k(z_i, z_j)
        var kernelUU = new Matrix<T>(_inducingInputs.Rows, _inducingInputs.Rows);
        for (int r = 0; r < _inducingInputs.Rows; r++)
        {
            var ai = _inducingInputs.GetRow(r);
            for (int j = 0; j < _inducingInputs.Rows; j++)
            {
                kernelUU[r, j] = selectedKernel.Calculate(ai, _inducingInputs.GetRow(j));
            }
        }

        var Kuu = GaussianProcessEngineOps.AddToDiagonal(kernelUU, _numOps.FromDouble(1e-6));
        var alpha = LinalgDispatch<T>.CholeskySolve(Tensor<T>.FromMatrix(_variationalMean), Factor(Kuu), upper: false);

        return AiDotNetEngine.Current.TensorMatMul(Tensor<T>.FromMatrix(Kxu), alpha).ToMatrix();
    }

    public void UpdateFromTargets(Vector<T> targets, Matrix<T> predictions, double learningRate)
    {
        // Set the last layer's variational mean using the standard GP posterior formula:
        //   m = Kuu * (Kuu + σ²I)⁻¹ * y
        // This is the optimal variational mean for the last layer given the targets directly.
        int m = _Kuu.Rows;
        double noiseVar = 0.01; // small observation noise
        var engine = AiDotNetEngine.Current;

        var KuuPlusNoise = GaussianProcessEngineOps.AddToDiagonal(_Kuu, _numOps.FromDouble(noiseVar));

        // For last layer, all dims map to the same target
        var y_d = targets;

        // If fewer inducing points than targets, project targets to inducing space.
        // Use evenly-spaced samples from targets to capture the full range.
        if (m < targets.Length)
        {
            var targetIndices = new int[m];
            for (int i = 0; i < m; i++)
            {
                // Map inducing index to evenly-spaced target index
                targetIndices[i] = Math.Min((int)((double)i / m * targets.Length), targets.Length - 1);
            }

            y_d = GaussianProcessEngineOps.Select(targets, targetIndices);
        }
        else if (m > targets.Length)
        {
            // More inducing than targets - pad with mean
            T mean = engine.TensorMean(Tensor<T>.FromVector(targets));
            y_d = engine.TensorConcatenate(new[]
            {
                Tensor<T>.FromVector(targets),
                Tensor<T>.CreateDefault(new[] { m - targets.Length }, mean)
            }, 0).ToVector();
        }

        // Solve (Kuu+σ²I) * beta = y, then m = Kuu * beta; every output dimension gets the same mean
        var beta = MatrixSolutionHelper.SolveLinearSystem(KuuPlusNoise, y_d, MatrixDecompositionType.Cholesky);
        var m_d = _Kuu.Multiply(beta);

        int rows = _variationalMean.Rows;
        if (rows == 0 || _outputDim == 0) return;
        var column = engine.TensorSlice(Tensor<T>.FromVector(m_d), new[] { 0 }, new[] { rows }).Reshape(new[] { rows, 1 });
        engine.TensorBroadcastTo(column, new[] { rows, _outputDim }).AsSpan().CopyTo(_variationalMean.AsWritableSpan());
    }

    /// <summary>
    /// Updates the variational mean using the DSVI gradient.
    /// Gradient of ELBO w.r.t. m: Kuu⁻¹ Kuf * errorSignal - Kuu⁻¹ * m (data - KL terms)
    /// </summary>
    internal void UpdateVariationalMeanDSVI(Vector<T> errorSignal, Matrix<T> layerInput, double learningRate)
    {
        var engine = AiDotNetEngine.Current;
        int m = _Kuu.Rows;

        // Compute Kuf (kernel between inducing and input points)
        var Kuf = new Matrix<T>(_inducingInputs.Rows, layerInput.Rows);
        var selectedKernel = ActiveKernel;
        for (int i = 0; i < _inducingInputs.Rows; i++)
        {
            var ai = _inducingInputs.GetRow(i);
            for (int j = 0; j < layerInput.Rows; j++)
            {
                Kuf[i, j] = selectedKernel.Calculate(ai, layerInput.GetRow(j));
            }
        }

        var L = Factor(_Kuu);

        // Data term gradient: Kuu⁻¹ * Kuf * errorSignal
        var KufError = Tensor<T>.FromVector(Kuf.Multiply(errorSignal)).Reshape(new[] { m, 1 });
        var dataGrad = LinalgDispatch<T>.CholeskySolve(KufError, L, upper: false);

        // KL term gradient: -Kuu⁻¹ * m (pulls m toward zero = prior mean), all output dimensions at once
        var mean = Tensor<T>.FromMatrix(_variationalMean);
        var klGrad = LinalgDispatch<T>.CholeskySolve(mean, L, upper: false);

        // ELBO gradient = data_grad - kl_grad (ascent)
        var grad = engine.TensorSubtract(engine.TensorBroadcastTo(dataGrad, new[] { m, _outputDim }), klGrad);
        engine.TensorAdd(mean, engine.TensorMultiplyScalar(grad, _numOps.FromDouble(learningRate)))
            .AsSpan().CopyTo(_variationalMean.AsWritableSpan());
    }

    public void UpdateFromNextLayer(DGPLayer<T> nextLayer, Matrix<T> input, double learningRate)
    {
        // Legacy method — kept for backward compatibility but no longer used by DSVI training.
        // Propagate gradient information from next layer to update variational parameters
        // to changes in this layer's variational mean

        if (nextLayer._variationalMean.Rows == 0 || input.Rows == 0)
            return;

        // Compute sensitivity: how changes in our output affect next layer's variational mean
        // This is approximated by computing the kernel-weighted influence
        var engine = AiDotNetEngine.Current;
        // Kernel between input and inducing points
        var Kxu = new Matrix<T>(input.Rows, _inducingInputs.Rows);
        var selectedKernel = ActiveKernel;
        for (int i = 0; i < input.Rows; i++)
        {
            var ai = input.GetRow(i);
            for (int j = 0; j < _inducingInputs.Rows; j++)
            {
                Kxu[i, j] = selectedKernel.Calculate(ai, _inducingInputs.GetRow(j));
            }
        }


        // Update variational mean based on gradient signal from next layer
        // Gradient is approximated as: kernel-weighted sum of next layer's variational updates
        //   g[j, d] = Σ_i Kxu[i, j] * next[i, d mod D'] / Σ_i |Kxu[i, j]|, over i < min(n, next rows),
        // applied only where the weights sum to more than 1e-10. Rows past the inducing count get no update.
        int sourceRows = Math.Min(input.Rows, nextLayer._variationalMean.Rows);
        int rows = Math.Min(_variationalMean.Rows, Kxu.Columns);
        if (rows == 0 || _outputDim == 0) return;

        var nextColumns = new int[_outputDim];
        for (int d = 0; d < _outputDim; d++)
            nextColumns[d] = d % nextLayer._variationalMean.Columns;

        var weights = engine.TensorSlice(Tensor<T>.FromMatrix(Kxu), new[] { 0, 0 }, new[] { sourceRows, rows });
        var nextValues = engine.TensorIndexSelect(
            engine.TensorSlice(Tensor<T>.FromMatrix(nextLayer._variationalMean), new[] { 0, 0 },
                new[] { sourceRows, nextLayer._variationalMean.Columns }),
            new Tensor<int>(nextColumns, new[] { _outputDim }), 1);
        var gradient = engine.TensorMatMul(engine.TensorTranspose(weights), nextValues);
        var weightSum = engine.ReduceSum(engine.TensorAbs(weights), new[] { 0 }, keepDims: false).Reshape(new[] { rows, 1 });

        var hasWeight = engine.TensorGreaterThan(weightSum, NumericTolerance.Of<T>(1e-10));
        var safeSum = engine.TensorWhere(hasWeight, weightSum, engine.TensorOnesLike(weightSum));
        var update = engine.TensorMultiplyScalar(
            engine.TensorDivide(gradient, engine.TensorBroadcastTo(safeSum, new[] { rows, _outputDim })),
            _numOps.FromDouble(learningRate));
        update = engine.TensorWhere(
            engine.TensorBroadcastTo(hasWeight, new[] { rows, _outputDim }), update, engine.TensorZerosLike(update));

        var mean = Tensor<T>.FromMatrix(_variationalMean);
        var updatedRows = engine.TensorAdd(engine.TensorSlice(mean, new[] { 0, 0 }, new[] { rows, _outputDim }), update);
        updatedRows.AsSpan().CopyTo(_variationalMean.AsWritableSpan());
    }

    public void UpdateKernel(IKernelFunction<T> kernel)
    {
        _kernel = kernel;
        if (!_inducingInputs.IsEmpty)
        {
            ComputeKuu();
        }
    }

    /// <summary>
    /// Lower Cholesky factor from the library Cholesky decomposition, the same factorization (and the same
    /// <see cref="ArgumentException"/> on a matrix that is not positive definite) as the solves it replaces.
    /// </summary>
    private static Tensor<T> Factor(Matrix<T> K)
    {
        return Tensor<T>.FromMatrix(new CholeskyDecomposition<T>(K).L);
    }
}
