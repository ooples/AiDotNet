using AiDotNet.Attributes;
using AiDotNet.Enums;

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
/// <b>Training:</b> doubly stochastic variational inference (Salimbeni and Deisenroth 2017, arXiv:1705.08933). A hidden
/// layer is a linear map of its input plus a Gaussian process on inducing points, and every step draws the hidden values
/// of a batch of rows once. The means of the hidden layers follow the gradient of the evidence lower bound through all
/// later layers; the last layer takes its optimal distribution. The hidden layers' variational covariance stays at the
/// small value the authors start from, and the noise variance is 0.01.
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

    // The variance of the observation noise, on the scale of the kernels' prior variance of 1.
    private const double NoiseVariance = 0.01;

    // Rows per training step, and per block where all rows are read.
    private const int BatchRows = 128;

    // Step size of the last layer's natural gradient (Salimbeni, Eleftheriadis and Hensman 2018).
    private const double NaturalStep = 0.1;

    [Scratch]
    private readonly object _restoreLock = new();

    // The layers of a file from before the hidden layers were trained mean something else. The file has the training rows,
    // so the first prediction fits the process again.
    [Scratch]
    private bool _hasOutdatedLayers;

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
            _layers.Add(new DGPLayer<T>(layerKernels[i], outputDim));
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
            _layers.Add(new DGPLayer<T>(kernel, outputDim));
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

        // Every layer starts with the same training rows as inducing points, moved through the hidden layers' linear maps.
        var random = StartFitRandom();
        int[] rows = DrawRows(X.Rows, Math.Min(_numInducingPoints, X.Rows), random);
        SetMeanMaps();
        var inducing = engine.TensorIndexSelect(Tensor<T>.FromMatrix(X).Cast<double>(), new Tensor<int>(rows, new[] { rows.Length }), 0);
        foreach (var layer in _layers)
        {
            layer.Start(inducing);
            if (layer.MeanMap is { } map) inducing = engine.TensorMatMul(inducing, map);
        }

        if (_layers.Count > 1) TrainHiddenLayers(random);
        FitLastLayer(random);
        _hasOutdatedLayers = false;
    }

    // Draws distinct row numbers.
    private static int[] DrawRows(int available, int count, Random random)
    {
        var rows = Enumerable.Range(0, available).ToArray();
        for (int i = 0; i < count; i++)
        {
            int other = random.Next(i, available);
            (rows[i], rows[other]) = (rows[other], rows[i]);
        }

        return rows.Take(count).ToArray();
    }

    // The linear part of every hidden layer: the input itself, filled up with zeros when the layer is wider, or its principal
    // directions when it is narrower (Salimbeni and Deisenroth 2017, section 3). It follows from the training rows.
    private void SetMeanMaps()
    {
        var engine = AiDotNetEngine.Current;
        var values = Tensor<T>.FromMatrix(_X).Cast<double>();
        foreach (var layer in _layers.Take(_layers.Count - 1))
        {
            int inputs = values.Shape[1], outputs = layer.OutputDim;
            Tensor<double> map;
            if (outputs >= inputs)
            {
                map = engine.TensorEye<double>(inputs);
                if (outputs > inputs)
                    map = engine.TensorConcatenate(new[] { map, new Tensor<double>(new[] { inputs, outputs - inputs }) }, 1);
            }
            else
            {
                var centered = engine.TensorSubtract(values, engine.ReduceMean(values, new[] { 0 }, true));
                var (_, directions) = LinalgDispatch<double>.Eigh(engine.TensorMatMul(engine.TensorTranspose(centered), centered));
                map = engine.TensorNarrow(directions, 1, inputs - outputs, outputs);
            }

            layer.MeanMap = NeuralNetworks.Tabular.TabularMetrics.KeptCopy(map);
            values = engine.TensorMatMul(values, map);
        }
    }

    private Tensor<double> Rows(int[] rows)
        => AiDotNetEngine.Current.TensorIndexSelect(Tensor<T>.FromMatrix(_X).Cast<double>(), new Tensor<int>(rows, new[] { rows.Length }), 0);

    private Tensor<double> Targets(int[] rows)
        => AiDotNetEngine.Current.TensorIndexSelect(Tensor<T>.FromVector(_y).Cast<double>(), new Tensor<int>(rows, new[] { rows.Length }), 0)
            .Reshape(rows.Length, 1);

    private static Tensor<double> Normal(int rows, int columns, Random random)
    {
        var draws = new Tensor<double>(new[] { rows, columns });
        SeededNoiseTensors.WriteStandardNormal(draws.AsWritableSpan(), random, 1.0);
        return draws;
    }

    /// <summary>
    /// Optimizes the means of the hidden layers by the gradient of the evidence lower bound
    /// E[log N(y | f, noise)] - sum of KL(q(u) || p(u)), estimated from a batch of rows and one draw of the hidden values.
    /// </summary>
    private void TrainHiddenLayers(Random random)
    {
        var engine = AiDotNetEngine.Current;
        int n = _X.Rows, last = _layers.Count - 1;
        int batch = Math.Min(BatchRows, n);
        double scale = (double)n / batch;
        for (int step = 0; step < _maxIterations; step++)
        {
            int[] rows = DrawRows(n, batch, random);
            var target = Targets(rows);
            var passes = new DGPLayer<T>.Pass[_layers.Count];
            var draws = new Tensor<double>[last];
            var values = Rows(rows);
            for (int l = 0; l < last; l++)
            {
                passes[l] = _layers[l].Run(values);
                draws[l] = Normal(batch, _layers[l].OutputDim, random);
                values = Sample(passes[l], draws[l]);
            }

            // The first step takes the last layer's optimum for this batch, the later ones move towards it.
            passes[last] = _layers[last].Run(values);
            _layers[last].MoveTowardsOptimum(passes[last].Projection, target, scale / NoiseVariance, step == 0 ? 1.0 : NaturalStep);
            passes[last] = _layers[last].Moments(passes[last]);

            // d/dmean and d/dvariance of the expected log-likelihood -((y - mean)^2 + variance) / (2 noise).
            var meanGradient = engine.TensorMultiplyScalar(engine.TensorSubtract(target, passes[last].Mean), scale / NoiseVariance);
            var varianceGradient = new Tensor<double>(
                Enumerable.Repeat(-scale / (2 * NoiseVariance), batch).ToArray(), new[] { batch, 1 });
            for (int l = last; l > 0; l--)
            {
                // The value h = mean + sqrt(variance) draw hands its gradient on to both.
                var gradient = _layers[l].InputGradient(passes[l], meanGradient, varianceGradient);
                meanGradient = gradient;
                varianceGradient = engine.TensorDivide(
                    engine.TensorMultiply(gradient, draws[l - 1]),
                    engine.TensorMultiplyScalar(engine.TensorSqrt(passes[l - 1].Variance), 2.0));
                _layers[l - 1].StepMean(passes[l - 1], meanGradient, _learningRate);
            }
        }
    }

    // The optimal q(u) of the last layer for the final hidden layers, over all rows and the mean of several draws.
    private void FitLastLayer(Random random)
    {
        var last = _layers[^1];
        int draws = _layers.Count > 1 ? Math.Max(1, _numSamples) : 1;
        last.BeginOptimum();
        for (int start = 0; start < _X.Rows; start += BatchRows)
        {
            int[] rows = Enumerable.Range(start, Math.Min(BatchRows, _X.Rows - start)).ToArray();
            var target = Targets(rows);
            for (int draw = 0; draw < draws; draw++)
            {
                var values = Rows(rows);
                foreach (var layer in _layers.Take(_layers.Count - 1))
                    values = Sample(layer.Run(values), Normal(rows.Length, layer.OutputDim, random));
                last.AddToOptimum(last.Run(values).Projection, target, 1.0 / (NoiseVariance * draws));
            }
        }

        last.TakeOptimum();
    }

    private static Tensor<double> Sample(DGPLayer<T>.Pass pass, Tensor<double> draws)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorAdd(pass.Mean, engine.TensorMultiply(engine.TensorSqrt(pass.Variance), draws));
    }

    // Fits again on the kept rows, whose targets are stored without their mean.
    private void FitAgain()
        => FitCore(_X, AiDotNetEngine.Current.TensorAddScalar(Tensor<T>.FromVector(_y), _numOps.FromDouble(_yMean)).ToVector());

    // A loaded process has the layers' state, but not what follows from it and the training rows.
    private void EnsureReady()
    {
        lock (_restoreLock)
        {
            if (_hasOutdatedLayers) FitAgain();
            else if (_layers.Take(_layers.Count - 1).Any(layer => layer.MeanMap is null)) SetMeanMaps();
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

        EnsureReady();

        // The same draws for every row keep the prediction a smooth function of the row; each draw comes with its mirror image.
        var engine = AiDotNetEngine.Current;
        var random = RandomHelper.CreateSeededRandom(42);
        var values = Tensor<T>.FromVector(x).Cast<double>().Reshape(1, x.Length);
        foreach (var layer in _layers.Take(_layers.Count - 1))
        {
            var half = Normal((_numSamples + 1) / 2, layer.OutputDim, random);
            var draws = engine.TensorNarrow(engine.TensorConcatenate(new[] { half, engine.TensorNegate(half) }, 0), 0, 0, _numSamples);
            values = Sample(layer.Run(values), draws);
        }

        // The mean and variance of the mixture of the last layer's Gaussians, with the observation noise.
        var output = _layers[^1].Run(values);
        double center = engine.TensorMean(output.Mean);
        double spread = engine.TensorMean(engine.TensorAdd(output.Variance, engine.TensorMultiply(output.Mean, output.Mean))) - center * center;
        T mean = _numOps.FromDouble(center + _yMean);
        T variance = _numOps.FromDouble(Math.Max(spread, 0) + NoiseVariance);

        return (mean, variance);
    }

    /// <inheritdoc/>
    public override void UpdateKernel(IKernelFunction<T> kernel)
    {
        ResetSelectedKernels();
        // Update all layers with the new kernel
        foreach (var layer in _layers)
        {
            layer.UpdateKernel(kernel);
        }

        if (TrainingDataIsCurrent && !_X.IsEmpty && !_y.IsEmpty)
        {
            FitAgain();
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

                // Rebuilt from the restored state at the first prediction.
                foreach (var layer in _layers) layer.ForgetDerivedState();

                // Earlier versions never changed the covariance factor of a layer from the identity; a fit always does.
                _hasOutdatedLayers = !_layers[^1].InducingInputs.IsEmpty && _layers[^1].HasUntouchedCovariance;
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
    /// can tell the halves apart: the kernel matrix is rebuilt happily from whichever inducing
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
    /// anything builds on it.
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
    /// Rebuilding the kernel matrix checks none of it — it reads only <c>InducingInputs</c> — so an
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
    // The hidden layers' q(u) starts almost certain (Salimbeni and Deisenroth 2017, section 3), so that the first draws carry
    // the input through instead of noise.
    private const double InitialVariance = 1e-5;

    /// <summary>What one pass over [rows, inputs] computed; <see cref="Projection"/> is L^-1 Kzx, [inducing, rows].</summary>
    internal sealed record Pass(Tensor<double> Input, Tensor<double> Kernel, Tensor<double> Prior, Tensor<double> Projection,
        Tensor<double> Mean, Tensor<double> Variance);

    private IKernelFunction<T> _kernel;

    /// <summary>
    /// Kernel actually used when set: the first layer reads the input, so the process hands it its kernel on the
    /// selected input columns. Deeper layers read outputs of the previous layer and leave this unset.
    /// </summary>
    internal Func<IKernelFunction<T>, IKernelFunction<T>>? KernelOnSelection { get; set; }

    internal IKernelFunction<T> InputKernel => _kernel;

    private IKernelFunction<T> ActiveKernel => KernelOnSelection is null ? _kernel : KernelOnSelection(_kernel);

    public DGPLayer(IKernelFunction<T> kernel, int outputDim)
    {
        _kernel = kernel;
        OutputDim = outputDim;
    }

    /// <summary>Gets the output dimension of this layer.</summary>
    public int OutputDim { get; }

    /// <summary>The inducing inputs Z; learned state, exposed so the model can persist it.</summary>
    internal Matrix<T> InducingInputs { get; set; } = Matrix<T>.Empty();

    /// <summary>
    /// The mean of q(v), one column per output, where the inducing values are u = L v with L the Cholesky factor of Kzz.
    /// </summary>
    internal Matrix<T> VariationalMean { get; set; } = Matrix<T>.Empty();

    /// <summary>A factor C of the covariance C C^T of q(v), which all outputs share.</summary>
    internal Matrix<T> VariationalCovCholesky { get; set; } = Matrix<T>.Empty();

    /// <summary>The linear part [inputs, outputs] of a hidden layer; null for the last layer.</summary>
    [AiDotNet.Attributes.Scratch]
    internal Tensor<double>? MeanMap { get; set; }

    [AiDotNet.Attributes.Scratch]
    private Tensor<double>? _factor;

    // The last layer's q(v) in its natural parameters: the inverse covariance, and that times the mean.
    [AiDotNet.Attributes.Scratch]
    private Tensor<double>? _precision;

    [AiDotNet.Attributes.Scratch]
    private Tensor<double>? _precisionMean;

    // Adam's moments of the hidden layers' means.
    [AiDotNet.Attributes.Scratch]
    private Tensor<double>? _firstMoment;

    [AiDotNet.Attributes.Scratch]
    private Tensor<double>? _secondMoment;

    [AiDotNet.Attributes.Scratch]
    private int _steps;

    private static IEngine Engine => AiDotNetEngine.Current;

    internal bool HasUntouchedCovariance
    {
        get
        {
            var identity = Engine.TensorEye<double>(VariationalCovCholesky.Rows);
            return Engine.TensorSumOfSquares(Engine.TensorSubtract(Tensor<T>.FromMatrix(VariationalCovCholesky).Cast<double>(), identity)) == 0;
        }
    }

    internal void ForgetDerivedState()
    {
        _factor = null;
        MeanMap = null;
    }

    /// <summary>Places the inducing points and starts q(v) at mean 0.</summary>
    internal void Start(Tensor<double> inducing)
    {
        int m = inducing.Shape[0];
        InducingInputs = Stored(inducing);
        VariationalMean = new Matrix<T>(m, OutputDim);
        VariationalCovCholesky = Stored(Engine.TensorMultiplyScalar(Engine.TensorEye<double>(m), Math.Sqrt(InitialVariance)));
        _factor = _firstMoment = _secondMoment = null;
        _steps = 0;
        BeginOptimum();
    }

    // Values kept past the call are copied: an engine result can live in an arena that is used again.
    private static Tensor<double> Kept(Tensor<double> values) => NeuralNetworks.Tabular.TabularMetrics.KeptCopy(values);

    private static Matrix<T> Stored(Tensor<double> values) => Kept(values).Cast<T>().ToMatrix();

    private static Tensor<double> Lower(Tensor<double> matrix)
        => Tensor<double>.FromMatrix(new CholeskyDecomposition<double>(matrix.ToMatrix()).L);

    private Tensor<double> Factor()
        => _factor ??= Kept(Lower(Engine.TensorAdd(
            KernelTo(Tensor<T>.FromMatrix(InducingInputs).Cast<double>()),
            Engine.TensorMultiplyScalar(Engine.TensorEye<double>(InducingInputs.Rows), 1e-6))));

    private static Vector<T>[] RowsOf(Matrix<T> points) => Enumerable.Range(0, points.Rows).Select(points.GetRow).ToArray();

    // k(z, x) for every inducing input z and row x: [inducing, rows].
    private Tensor<double> KernelTo(Tensor<double> points)
    {
        var kernel = ActiveKernel;
        Vector<T>[] inducing = RowsOf(InducingInputs), rows = RowsOf(points.Cast<T>().ToMatrix());
        var values = new T[inducing.Length * rows.Length];
        for (int i = 0; i < inducing.Length; i++)
        {
            for (int j = 0; j < rows.Length; j++) values[i * rows.Length + j] = kernel.Calculate(inducing[i], rows[j]);
        }

        return new Tensor<double>(ConversionsHelper.ToDoubles<T>(values), new[] { inducing.Length, rows.Length });
    }

    // k(x, x) for every row: [rows, 1].
    private Tensor<double> Prior(Tensor<double> points)
    {
        var kernel = ActiveKernel;
        var values = RowsOf(points.Cast<T>().ToMatrix()).Select(row => kernel.Calculate(row, row)).ToArray();
        return new Tensor<double>(ConversionsHelper.ToDoubles<T>(values), new[] { values.Length, 1 });
    }

    /// <summary>The mean and variance of the layer's outputs for [rows, inputs].</summary>
    internal Pass Run(Tensor<double> input)
    {
        var kernel = KernelTo(input);
        var projection = LinalgDispatch<double>.SolveTriangular(Factor(), kernel, upper: false);
        return Moments(new Pass(input, kernel, Prior(input), projection, input, input));
    }

    /// <summary>
    /// The pass with the moments of the current q(v): with a = L^-1 k(Z, x), the mean is a^T m plus the linear part and the
    /// variance k(x, x) - a^T a + a^T C C^T a.
    /// </summary>
    internal Pass Moments(Pass pass)
    {
        var a = pass.Projection;
        var mean = Engine.TensorMatMul(Engine.TensorTranspose(a), Tensor<T>.FromMatrix(VariationalMean).Cast<double>());
        if (MeanMap is { } map) mean = Engine.TensorAdd(mean, Engine.TensorMatMul(pass.Input, map));
        var spread = Engine.TensorMatMul(Engine.TensorTranspose(Tensor<T>.FromMatrix(VariationalCovCholesky).Cast<double>()), a);
        var change = Engine.ReduceSum(
            Engine.TensorSubtract(Engine.TensorMultiply(spread, spread), Engine.TensorMultiply(a, a)), new[] { 0 }, false);
        var variance = Engine.TensorAdd(pass.Prior, Engine.Reshape(change, new[] { a.Shape[1], 1 }));

        // Rounding can take the variance at an inducing point below zero.
        var floor = Engine.TensorFullLike(variance, 1e-10);
        return pass with { Mean = mean, Variance = Engine.TensorMax(variance, floor) };
    }

    /// <summary>
    /// The gradient with respect to the rows [rows, inputs], from the gradients with respect to the mean [rows, outputs] and
    /// the variance ([rows, outputs], or one column).
    /// </summary>
    /// <remarks>
    /// Exact up to the kernel's own derivative, which is a difference quotient: a kernel only gives its value.
    /// </remarks>
    internal Tensor<double> InputGradient(Pass pass, Tensor<double> meanGradient, Tensor<double> varianceGradient)
    {
        const double step = 1e-3;
        int rows = pass.Input.Shape[0], inputs = pass.Input.Shape[1], m = pass.Kernel.Shape[0];
        var priorGradient = Engine.ReduceSum(varianceGradient, new[] { 1 }, true);

        // d/dk(Z, x) = L^-T (m g_mean^T - 2 g_variance (I - C C^T) a).
        var c = Tensor<T>.FromMatrix(VariationalCovCholesky).Cast<double>();
        var removed = Engine.TensorSubtract(
            pass.Projection, Engine.TensorMatMul(c, Engine.TensorMatMul(Engine.TensorTranspose(c), pass.Projection)));
        var kernelGradient = LinalgDispatch<double>.SolveTriangular(
            Engine.TensorTranspose(Factor()),
            Engine.TensorSubtract(
                Engine.TensorMatMul(Tensor<T>.FromMatrix(VariationalMean).Cast<double>(), Engine.TensorTranspose(meanGradient)),
                Engine.TensorMultiply(removed, Engine.TensorMultiplyScalar(Engine.TensorTranspose(priorGradient), 2.0))),
            upper: true);

        // Every row once per input, with that input moved.
        double[] values = pass.Input.ToArray();
        var moved = new double[rows * inputs * inputs];
        for (int row = 0; row < rows; row++)
        {
            for (int input = 0; input < inputs; input++)
            {
                int to = (row * inputs + input) * inputs;
                Array.Copy(values, row * inputs, moved, to, inputs);
                moved[to + input] += step;
            }
        }

        var shifted = new Tensor<double>(moved, new[] { rows * inputs, inputs });
        var kernelChange = Engine.TensorSubtract(
            Engine.Reshape(KernelTo(shifted), new[] { m, rows, inputs }), Engine.Reshape(pass.Kernel, new[] { m, rows, 1 }));
        var priorChange = Engine.TensorSubtract(Engine.Reshape(Prior(shifted), new[] { rows, inputs }), pass.Prior);
        var gradient = Engine.TensorMultiplyScalar(
            Engine.TensorAdd(
                Engine.ReduceSum(
                    Engine.TensorMultiply(kernelChange, Engine.Reshape(kernelGradient, new[] { m, rows, 1 })), new[] { 0 }, false),
                Engine.TensorMultiply(priorChange, priorGradient)),
            1.0 / step);
        return MeanMap is { } map
            ? Engine.TensorAdd(gradient, Engine.TensorMatMul(meanGradient, Engine.TensorTranspose(map)))
            : gradient;
    }

    /// <summary>One Adam step on the mean of q(v): the data term, less the mean itself from KL(q(v) || N(0, I)).</summary>
    internal void StepMean(Pass pass, Tensor<double> meanGradient, double learningRate)
    {
        const double beta1 = 0.9, beta2 = 0.999;
        var mean = Tensor<T>.FromMatrix(VariationalMean).Cast<double>();
        var gradient = Engine.TensorSubtract(Engine.TensorMatMul(pass.Projection, meanGradient), mean);
        var first = Engine.TensorMultiplyScalar(gradient, 1 - beta1);
        var second = Engine.TensorMultiplyScalar(Engine.TensorMultiply(gradient, gradient), 1 - beta2);
        if (_firstMoment is { } oldFirst && _secondMoment is { } oldSecond)
        {
            first = Engine.TensorAdd(first, Engine.TensorMultiplyScalar(oldFirst, beta1));
            second = Engine.TensorAdd(second, Engine.TensorMultiplyScalar(oldSecond, beta2));
        }

        _firstMoment = Kept(first);
        _secondMoment = Kept(second);
        _steps++;
        double rate = learningRate * Math.Sqrt(1 - Math.Pow(beta2, _steps)) / (1 - Math.Pow(beta1, _steps));
        VariationalMean = Stored(Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(
            Engine.TensorDivide(_firstMoment, Engine.TensorAddScalar(Engine.TensorSqrt(_secondMoment), 1e-8)), rate)));
    }

    /// <summary>Resets q(v) to the prior, to which <see cref="AddToOptimum"/> adds rows.</summary>
    internal void BeginOptimum()
    {
        int m = InducingInputs.Rows;
        _precision = Kept(Engine.TensorEye<double>(m));
        _precisionMean = new Tensor<double>(new[] { m, OutputDim });
    }

    /// <summary>Adds the evidence of [rows, outputs] targets with noise variance 1 / <paramref name="weight"/>.</summary>
    internal void AddToOptimum(Tensor<double> projection, Tensor<double> targets, double weight)
    {
        if (_precision is not { } precision || _precisionMean is not { } precisionMean)
            throw new InvalidOperationException("The layer has not been started.");
        _precision = Kept(Engine.TensorAdd(precision, Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(projection, Engine.TensorTranspose(projection)), weight)));
        _precisionMean = Kept(Engine.TensorAdd(precisionMean, Engine.TensorMultiplyScalar(Engine.TensorMatMul(projection, targets), weight)));
    }

    /// <summary>A natural-gradient step: moves q(v) towards its optimum for these rows by the fraction <paramref name="step"/>.</summary>
    internal void MoveTowardsOptimum(Tensor<double> projection, Tensor<double> targets, double weight, double step)
    {
        if (_precision is not { } precision || _precisionMean is not { } precisionMean)
            throw new InvalidOperationException("The layer has not been started.");
        BeginOptimum();
        AddToOptimum(projection, targets, weight);
        _precision = Kept(Mixed(precision, _precision));
        _precisionMean = Kept(Mixed(precisionMean, _precisionMean));
        TakeOptimum();

        Tensor<double> Mixed(Tensor<double> old, Tensor<double> optimum) => Engine.TensorAdd(
            Engine.TensorMultiplyScalar(old, 1 - step), Engine.TensorMultiplyScalar(optimum, step));
    }

    /// <summary>Turns the natural parameters into the mean and the covariance factor that predictions read.</summary>
    internal void TakeOptimum()
    {
        if (_precision is not { } precision || _precisionMean is not { } precisionMean)
            throw new InvalidOperationException("The layer has not been started.");
        // With the precision P P^T, the covariance is P^-T P^-1.
        var factor = Lower(precision);
        var upper = Engine.TensorTranspose(factor);
        VariationalMean = Stored(LinalgDispatch<double>.SolveTriangular(
            upper, LinalgDispatch<double>.SolveTriangular(factor, precisionMean, upper: false), upper: true));
        VariationalCovCholesky = Stored(LinalgDispatch<double>.SolveTriangular(
            upper, Engine.TensorEye<double>(precision.Shape[0]), upper: true));
    }

    public void UpdateKernel(IKernelFunction<T> kernel)
    {
        _kernel = kernel;
        _factor = null;
    }
}
