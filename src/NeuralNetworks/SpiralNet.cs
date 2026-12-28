using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the SpiralNet++ architecture for mesh-based deep learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// SpiralNet++ processes 3D meshes by applying convolutions along spiral sequences
/// of vertex neighbors. This creates translation-equivariant operations on
/// irregular mesh structures without requiring mesh registration.
/// </para>
/// <para><b>For Beginners:</b> SpiralNet++ is designed for learning from 3D mesh data.
/// 
/// Key concepts:
/// - Mesh: A 3D surface made of vertices connected by edges/triangles
/// - Spiral ordering: A consistent way to visit vertex neighbors (like a clock hand)
/// - Spiral convolution: Apply weights to neighbors in spiral order
/// 
/// How it works:
/// 1. For each vertex, define a spiral ordering of its neighbors
/// 2. Gather neighbor features in spiral order
/// 3. Apply learned weights to the gathered features
/// 4. Pool vertices to create hierarchical representations
/// 5. Classify or segment the mesh
/// 
/// Applications:
/// - 3D face reconstruction and expression recognition
/// - Human body shape analysis
/// - Medical surface analysis (organs, bones)
/// - CAD model classification
/// </para>
/// <para>
/// Reference: "SpiralNet++: A Fast and Highly Efficient Mesh Convolution Operator" by Gong et al.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new SpiralNetOptions { InputFeatures = 3, SpiralLength = 9 };
/// var vertexFeatures = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 500, 3 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new SpiralNet&lt;float&gt;(options))
///     .Build(trainX, trainY);
/// var output = result.Predict(vertexFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.ThreeD)]
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SpiralNet++: A Fast and Highly Efficient Mesh Convolution Operator", "https://arxiv.org/abs/1911.05856", Year = 2019, Authors = "Shunwang Gong, Lei Chen, Michael Bronstein, Stefanos Zafeiriou")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, ReferenceBatchSize = 32,
                DecayRate = 0.99, Schedule = LearningRateSchedulerType.Exponential,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Gong et al. 2019, Sec. 4: Adam for 300 epochs with a learning rate of 0.001 "
                        + "and a learning rate decay of 0.99 per epoch, at a batch size of 32.")]
public partial class SpiralNet<T> : GraphModelLayoutBase<T>
{
    /// <summary>
    /// The loss function used to compute training loss.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// The optimizer used to update network parameters.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The configuration options for this SpiralNet instance.
    /// </summary>
    private SpiralNetOptions _options;

    /// <summary>
    /// Cached spiral indices for each resolution level.
    /// </summary>
    private readonly List<int[,]> _spiralIndicesPerLevel;

    /// <summary>
    /// The mesh hierarchy derived from the spiral indices and <see cref="SpiralNetOptions.PoolRatios"/>:
    /// <c>_poolKeptVertices[p]</c> lists the vertices of level p kept by pool p (the rows of SpiralNet++'s
    /// selection down-transform), and <c>_levelSpirals[l]</c> the spiral indices used at level l.
    /// </summary>
    private readonly List<int[]> _poolKeptVertices = new();

    private readonly List<int[,]> _levelSpirals = new();

    /// <summary>The spiral-index list the hierarchy was last built from (rebuilt when it changes).</summary>
    private int[,]? _hierarchySource;

    /// <summary>
    /// The pool schedule this network was built with, snapshotted at construction so later writes to the caller's
    /// <see cref="SpiralNetOptions.PoolRatios"/> array cannot desynchronize the cached hierarchy from the layers.
    /// </summary>
    private double[] _poolRatios = [];

    /// <summary>
    /// Gets the number of output classes for classification.
    /// </summary>
    public int NumClasses => _options.NumClasses;

    /// <summary>
    /// Gets the number of input features per vertex.
    /// </summary>
    public int InputFeatures => _options.InputFeatures;

    /// <summary>
    /// Gets the spiral sequence length.
    /// </summary>
    public int SpiralLength => _options.SpiralLength;

    /// <summary>
    /// Gets the channel configuration for spiral convolution layers.
    /// </summary>
    public int[] ConvChannels => _options.ConvChannels;

    /// <summary>
    /// Initializes a new instance of the <see cref="SpiralNet{T}"/> class with default options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Creates a SpiralNet with default configuration suitable for common mesh tasks.
    /// </para>
    /// </remarks>
    public SpiralNet()
        : this(new SpiralNetOptions(), null, null)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SpiralNet{T}"/> class with specified options.
    /// </summary>
    /// <param name="options">Configuration options for the SpiralNet.</param>
    /// <param name="optimizer">The optimizer for training. Defaults to Adam if null.</param>
    /// <param name="lossFunction">The loss function. Defaults based on task type if null.</param>
    /// <exception cref="ArgumentNullException">Thrown when options is null.</exception>
    public SpiralNet(
        SpiralNetOptions options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            CreateArchitecture(options),
            lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            1.0)
    {
        if (options == null)
            throw new ArgumentNullException(nameof(options));

        var poolRatios = ResolvePoolRatios(options);
        ValidateOptions(options, poolRatios);

        _options = options;
        _poolRatios = poolRatios;
        Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification);
        // Default Adam at learning rate 5e-3 (vs the 1e-3 library default). The
        // mesh-convolution stack learns slowly at 1e-3, so a short fixed-pair
        // training run only nudges the loss by less than the parallel-reduction
        // noise floor — under load the loss could end fractionally above its
        // start and trip Training_ShouldReduceLoss even though training works.
        // The larger step produces a clear, noise-robust decrease while staying
        // well within the single-step stability bound.
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 5e-3 });
        _spiralIndicesPerLevel = [];

        InitializeLayers();

        // Generate default spiral indices if none provided (facade pattern).
        // Creates a simple sequential neighbor pattern for spiral_length vertices.
        // NumVertices is a separate option from InputFeatures — the latter is the
        // per-vertex feature channel count (e.g., 3 for x/y/z) and would produce an
        // indices matrix with an incorrect first dimension if used here.
        if (_spiralIndicesPerLevel.Count == 0)
        {
            int spiralLen = options.SpiralLength;
            int numVertices = options.NumVertices > 0 ? options.NumVertices : 64;
            var defaultIndices = new int[numVertices, spiralLen];
            for (int v = 0; v < numVertices; v++)
                for (int s = 0; s < spiralLen; s++)
                    defaultIndices[v, s] = (v + s) % numVertices;
            SetSpiralIndices(defaultIndices);
        }

        // NOTE: SpiralNet's layers stay LAZY until the first real
        // Forward/Predict — by design. SpiralNet accepts both rank-2
        // [V, C] and rank-3 [B, V, C] inputs, and rank-sensitive layers
        // (BatchNormalization picks its channel axis from input rank,
        // GlobalPooling requires rank-3+) must bind to the rank the
        // caller actually uses. Any ctor-time materialization — dummy
        // Forward or per-layer ResolveFromShape walk — has to guess a
        // rank, and a wrong guess silently mis-sizes BatchNorm's
        // gamma/runningStats so later real Predicts collapse to
        // input-independent output (broke ScaledInput / DifferentInputs
        // on CI). Callers that need ParameterCount before training run a
        // warm-up Predict first — the documented pattern in
        // SpiralNetTests.Parameters_ShouldBeNonEmpty.
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SpiralNet{T}"/> class with simple parameters.
    /// </summary>
    /// <param name="numClasses">Number of output classes for classification.</param>
    /// <param name="lossFunction">The loss function. Defaults based on task type if null.</param>
    public SpiralNet(
        int numClasses,
        ILossFunction<T>? lossFunction = null)
        : this(
            new SpiralNetOptions
            {
                NumClasses = numClasses
            },
            null,
            lossFunction)
    {
    }

    /// <summary>
    /// Creates the neural network architecture for SpiralNet.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <returns>The architecture specification.</returns>
    private static NeuralNetworkArchitecture<T> CreateArchitecture(SpiralNetOptions options)
    {
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputHeight: 1,
            inputWidth: 1,
            inputDepth: options.InputFeatures,
            outputSize: options.NumClasses);
    }

    /// <summary>
    /// Validates configuration options.
    /// </summary>
    /// <param name="options">Options to validate.</param>
    /// <exception cref="ArgumentException">Thrown when options are invalid.</exception>
    private static void ValidateOptions(SpiralNetOptions options, double[] poolRatios)
    {
        if (options.NumClasses <= 0)
            throw new ArgumentException("NumClasses must be positive.", nameof(options));
        if (options.InputFeatures <= 0)
            throw new ArgumentException("InputFeatures must be positive.", nameof(options));
        if (options.SpiralLength <= 0)
            throw new ArgumentException("SpiralLength must be positive.", nameof(options));
        if (options.ConvChannels == null || options.ConvChannels.Length == 0)
            throw new ArgumentException("ConvChannels must not be empty.", nameof(options));
        if (poolRatios.Length > options.ConvChannels.Length)
            throw new ArgumentException(
                "PoolRatios must have at most ConvChannels.Length elements: pool p follows spiral block p.",
                nameof(options));
        foreach (double ratio in poolRatios)
        {
            if (!(ratio > 0.0 && ratio <= 1.0))
                throw new ArgumentException("Every PoolRatios entry must be in (0, 1].", nameof(options));
        }
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            throw new ArgumentException("DropoutRate must be in [0, 1).", nameof(options));
    }

    /// <summary>
    /// Copies the pool schedule. The unchanged default schedule (<c>[0.5, 0.5]</c>, two pools) is cut to the number
    /// of spiral blocks, so a network with fewer blocks than the default pool count does not have to restate it;
    /// any other schedule with more entries than blocks is still rejected by validation.
    /// </summary>
    private static double[] ResolvePoolRatios(SpiralNetOptions options)
    {
        if (options.PoolRatios == null)
            throw new ArgumentException("PoolRatios must not be null.", nameof(options));

        var ratios = (double[])options.PoolRatios.Clone();
        int blocks = options.ConvChannels?.Length ?? 0;
        if (blocks > 0 && ratios.Length > blocks
            && System.Linq.Enumerable.SequenceEqual(ratios, new SpiralNetOptions().PoolRatios))
        {
            Array.Resize(ref ratios, blocks);
        }

        return ratios;
    }

    /// <summary>
    /// Initializes the layers of the SpiralNet network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// If the architecture provides custom layers, those are used. Otherwise,
    /// default layers are created using <see cref="LayerHelper{T}.CreateDefaultSpiralNetLayers"/>.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultSpiralNetLayers(
                Architecture,
                _options.InputFeatures,
                _options.SpiralLength,
                _options.ConvChannels,
                _poolRatios,
                _options.FullyConnectedSizes,
                _options.UseBatchNorm,
                _options.DropoutRate,
                _options.UseGlobalAveragePooling));
        }
    }

    /// <summary>
    /// Validates custom layers for compatibility with SpiralNet architecture.
    /// </summary>
    /// <param name="layers">Layers to validate.</param>
    /// <exception cref="ArgumentException">Thrown when layers are invalid.</exception>
    private void ValidateCustomLayers(IList<ILayer<T>> layers)
    {
        if (layers.Count == 0)
            throw new ArgumentException("Layer list cannot be empty.", nameof(layers));

        var lastLayer = layers[^1];
        var outputShape = lastLayer.GetOutputShape();
        if (outputShape == null || outputShape.Length == 0)
            throw new ArgumentException("Last layer must have defined output shape.", nameof(layers));
    }

    /// <summary>
    /// Sets the spiral indices for the current mesh being processed.
    /// </summary>
    /// <param name="spiralIndices">
    /// A 2D array of shape [numVertices, SpiralLength] containing neighbor vertex indices
    /// in spiral order for each vertex.
    /// </param>
    /// <exception cref="ArgumentNullException">Thrown when spiralIndices is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Before processing a mesh, you must define how
    /// vertices are connected in spiral order. This method sets that connectivity.</para>
    /// </remarks>
    public void SetSpiralIndices(int[,] spiralIndices)
    {
        if (spiralIndices == null)
            throw new ArgumentNullException(nameof(spiralIndices));

        _spiralIndicesPerLevel.Clear();
        _spiralIndicesPerLevel.Add(spiralIndices);
        // New topology: the cached pooling hierarchy no longer applies, even when level 0 is the same array.
        _hierarchySource = null;

        PropagateSpiralIndicesToLayers();
        // The gather indices are host-side state the accelerated-inference memo and compiled plans do not see;
        // advancing the layer-structure version makes them miss instead of replaying the previous topology.
        InvalidateParameterCountCache();
    }

    /// <summary>
    /// Sets spiral indices for multiple resolution levels (for hierarchical processing).
    /// </summary>
    /// <param name="spiralIndicesPerLevel">List of spiral indices for each resolution level.</param>
    /// <exception cref="ArgumentNullException">Thrown when list is null.</exception>
    /// <exception cref="ArgumentException">Thrown when list is empty.</exception>
    public void SetMultiResolutionSpiralIndices(List<int[,]> spiralIndicesPerLevel)
    {
        if (spiralIndicesPerLevel == null)
            throw new ArgumentNullException(nameof(spiralIndicesPerLevel));
        if (spiralIndicesPerLevel.Count == 0)
            throw new ArgumentException("Must provide at least one level of spiral indices.", nameof(spiralIndicesPerLevel));

        _spiralIndicesPerLevel.Clear();
        _spiralIndicesPerLevel.AddRange(spiralIndicesPerLevel);
        // New topology: the cached pooling hierarchy no longer applies, even when level 0 is the same array.
        _hierarchySource = null;

        PropagateSpiralIndicesToLayers();
        // The gather indices are host-side state the accelerated-inference memo and compiled plans do not see;
        // advancing the layer-structure version makes them miss instead of replaying the previous topology.
        InvalidateParameterCountCache();
    }

    /// <summary>
    /// Propagates spiral indices to all SpiralConv layers.
    /// </summary>
    private void PropagateSpiralIndicesToLayers()
    {
        if (_spiralIndicesPerLevel.Count == 0) return;

        EnsureMeshHierarchy();

        // Spiral block k runs after min(k, pool count) pools, so it convolves on that level's mesh.
        int convIndex = 0;
        foreach (var layer in Layers)
        {
            if (layer is SpiralConvLayer<T> convLayer)
            {
                int level = Math.Min(convIndex, _poolKeptVertices.Count);
                convLayer.SetSpiralIndices(_levelSpirals[level]);
                convIndex++;
            }
        }
    }

    /// <summary>
    /// Builds the down-sampling hierarchy from the level-0 spiral indices and the pool ratios.
    /// </summary>
    /// <remarks>
    /// <para>
    /// SpiralNet++ (Gong et al. 2019) and CoMA (Ranjan et al. 2018) pool with a precomputed sparse
    /// down-transform <c>D</c>: <c>Pool(x, D) = D x</c>, where <c>D</c> selects the vertices the mesh
    /// simplification keeps. The spirals carry the connectivity here but no vertex positions, so the kept set
    /// is chosen on the spiral graph: a greedy maximal independent set over each vertex's spiral
    /// neighborhood (the standard graph-coarsening choice, so kept vertices are spread over the surface),
    /// trimmed or filled evenly to exactly <c>ceil(ratio * V)</c> vertices. The coarse spirals are the fine
    /// spirals with every vertex mapped to the kept vertex that represents it. When the caller supplied
    /// multi-resolution spirals through <see cref="SetMultiResolutionSpiralIndices"/> with the matching
    /// vertex count for a level, those are used for that level (coarse vertex i is the i-th kept vertex in
    /// ascending fine order).
    /// </para>
    /// </remarks>
    private void EnsureMeshHierarchy()
    {
        var level0 = _spiralIndicesPerLevel[0];
        int numPools = Math.Min(_poolRatios.Length, CountSpiralConvLayers());
        if (ReferenceEquals(level0, _hierarchySource) && _poolKeptVertices.Count == numPools
            && _levelSpirals.Count == numPools + 1)
        {
            return;
        }

        _poolKeptVertices.Clear();
        _levelSpirals.Clear();
        _levelSpirals.Add(level0);
        var current = level0;
        for (int p = 0; p < numPools; p++)
        {
            int numVertices = current.GetLength(0);
            int keep = Math.Max(1, Math.Min(numVertices, (int)Math.Ceiling(_poolRatios[p] * numVertices)));
            var kept = SelectKeptVertices(current, keep);
            // A supplied next-level table with the kept vertex count wins. Otherwise a pool that keeps every vertex
            // (kept is then 0..V-1 in order) leaves the mesh unchanged, so the table is reused as is: coarsening
            // would drop repeated entries such as the wrap-around in [0, 1, 0] and pad them with -1 (a zero).
            var coarse = p + 1 < _spiralIndicesPerLevel.Count && _spiralIndicesPerLevel[p + 1].GetLength(0) == kept.Length
                ? _spiralIndicesPerLevel[p + 1]
                : kept.Length == numVertices ? current : CoarsenSpirals(current, kept);
            _poolKeptVertices.Add(kept);
            _levelSpirals.Add(coarse);
            current = coarse;
        }

        _hierarchySource = level0;
    }

    private int CountSpiralConvLayers()
    {
        int count = 0;
        foreach (var layer in Layers)
        {
            if (layer is SpiralConvLayer<T>) count++;
        }

        return count;
    }

    /// <summary>Greedy maximal independent set over the spiral neighborhoods, resized evenly to <paramref name="keep"/>.</summary>
    private static int[] SelectKeptVertices(int[,] spirals, int keep)
    {
        int numVertices = spirals.GetLength(0);
        int length = spirals.GetLength(1);
        var blocked = new bool[numVertices];
        var independent = new List<int>();
        for (int v = 0; v < numVertices; v++)
        {
            if (blocked[v]) continue;
            independent.Add(v);
            blocked[v] = true;
            for (int s = 0; s < length; s++)
            {
                int w = spirals[v, s];
                if (w >= 0 && w < numVertices) blocked[w] = true;
            }
        }

        var chosen = new SortedSet<int>();
        if (independent.Count >= keep)
        {
            // Evenly spaced picks keep the coverage of the independent set.
            for (int i = 0; i < keep; i++)
            {
                chosen.Add(independent[(int)((long)i * independent.Count / keep)]);
            }
        }
        else
        {
            foreach (int v in independent) chosen.Add(v);
            var rest = new List<int>();
            for (int v = 0; v < numVertices; v++)
            {
                if (!chosen.Contains(v)) rest.Add(v);
            }

            int missing = keep - chosen.Count;
            for (int i = 0; i < missing; i++)
            {
                chosen.Add(rest[(int)((long)i * rest.Count / missing)]);
            }
        }

        var kept = new int[chosen.Count];
        chosen.CopyTo(kept);
        return kept;
    }

    /// <summary>
    /// Spirals of the coarse mesh: each kept vertex's fine spiral with every vertex replaced by its
    /// representative kept vertex (itself if kept, otherwise the first kept vertex on its own spiral),
    /// duplicates dropped, extended through the neighbors' spirals and padded with -1 (a zero neighbor).
    /// </summary>
    private static int[,] CoarsenSpirals(int[,] spirals, int[] kept)
    {
        int numVertices = spirals.GetLength(0);
        int length = spirals.GetLength(1);
        var coarseIndex = new int[numVertices];
        for (int v = 0; v < numVertices; v++) coarseIndex[v] = -1;
        for (int i = 0; i < kept.Length; i++) coarseIndex[kept[i]] = i;

        var representative = new int[numVertices];
        for (int v = 0; v < numVertices; v++)
        {
            representative[v] = coarseIndex[v];
            for (int s = 0; s < length && representative[v] < 0; s++)
            {
                int w = spirals[v, s];
                if (w >= 0 && w < numVertices && coarseIndex[w] >= 0) representative[v] = coarseIndex[w];
            }
        }

        var coarse = new int[kept.Length, length];
        for (int i = 0; i < kept.Length; i++)
        {
            var sequence = new List<int> { i };
            var seen = new HashSet<int> { i };
            for (int cursor = 0; cursor < sequence.Count && sequence.Count < length; cursor++)
            {
                int fine = kept[sequence[cursor]];
                for (int s = 0; s < length && sequence.Count < length; s++)
                {
                    int w = spirals[fine, s];
                    if (w < 0 || w >= numVertices) continue;
                    int r = representative[w];
                    if (r >= 0 && seen.Add(r)) sequence.Add(r);
                }
            }

            for (int s = 0; s < length; s++)
            {
                coarse[i, s] = s < sequence.Count ? sequence[s] : -1;
            }
        }

        return coarse;
    }

    /// <summary>
    /// SpiralNet++ <c>Pool(x, down_transform)</c> with a selection transform: gathers the kept vertices along
    /// the vertex axis (axis 0 of [V, C], axis 1 of [B, V, C]). The gather is recorded on the gradient tape.
    /// </summary>
    private Tensor<T> PoolVertices(Tensor<T> x, int pool)
    {
        var kept = _poolKeptVertices[pool];
        int vertexAxis = x.Rank >= 3 ? x.Rank - 2 : 0;
        return Engine.TensorGather(x, new Tensor<int>((int[])kept.Clone(), [kept.Length]), vertexAxis);
    }

    /// <summary>
    /// Runs the layers with the mesh pooling between spiral blocks: pool p is applied after spiral block p
    /// (its convolution and normalization), before the next spiral convolution or the global pooling.
    /// </summary>
    private Tensor<T> WalkLayersWithPooling(Tensor<T> input, Dictionary<string, Tensor<T>>? activations)
    {
        int numPools = _poolKeptVertices.Count;
        int poolsDone = 0;
        int convsSeen = 0;
        Tensor<T> output = input;
        for (int i = 0; i < Layers.Count; i++)
        {
            var layer = Layers[i];
            if ((layer is SpiralConvLayer<T> || layer is GlobalPoolingLayer<T>)
                && poolsDone < numPools && convsSeen > poolsDone)
            {
                output = PoolVertices(output, poolsDone);
                poolsDone++;
            }

            if (layer is SpiralConvLayer<T>) convsSeen++;
            output = layer.Forward(output);
            if (activations is not null)
                activations[$"Layer_{i}_{layer.GetType().Name}"] = output.Clone();
        }

        return output;
    }

    /// <inheritdoc />
    /// <remarks>Training takes the same pooled path as inference.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();
        if (_spiralIndicesPerLevel.Count > 0)
        {
            // Record what Predict computes: run in inference mode (as PredictCore does) so BatchNorm
            // uses its running statistics without updating them and Dropout is inactive.
            bool wasTraining = IsTrainingMode;
            if (wasTraining) SetTrainingMode(false);
            try
            {
                PropagateSpiralIndicesToLayers();
                WalkLayersWithPooling(input, activations);
            }
            finally
            {
                if (wasTraining) SetTrainingMode(true);
            }
        }

        return activations;
    }

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    /// <param name="input">
    /// Vertex features tensor with shape [numVertices, InputFeatures].
    /// </param>
    /// <returns>Classification logits with shape [NumClasses].</returns>
    /// <exception cref="InvalidOperationException">Thrown when spiral indices are not set.</exception>
    public Tensor<T> Forward(Tensor<T> input)
    {

        if (_spiralIndicesPerLevel.Count == 0)
        {
            // Auto-generate default spiral indices: each vertex references itself
            // and neighbors in a cyclic pattern. Per Bouritsas et al. 2019, spiral
            // indices define the local neighborhood ordering on the mesh surface.
            // Default identity indexing allows operation without mesh preprocessing.
            int numVertices = input.Shape[0];
            int spiralLen = _options.SpiralLength;
            var defaultIndices = new int[numVertices, spiralLen];
            for (int v = 0; v < numVertices; v++)
                for (int s = 0; s < spiralLen; s++)
                    defaultIndices[v, s] = (v + s) % numVertices;
            SetSpiralIndices(defaultIndices);
        }

        PropagateSpiralIndicesToLayers();

        return WalkLayersWithPooling(input, activations: null);
    }

    /// <summary>
    /// Updates network parameters using the optimizer.
    /// </summary>
    /// <param name="learningRate">Learning rate for parameter updates.</param>
    public void UpdateParameters(T learningRate)
    {
        foreach (var layer in Layers)
        {
            if (layer.SupportsTraining)
            {
                layer.UpdateParameters(learningRate);
            }
        }
    }

    /// <summary>
    /// Trains the network on mesh data.
    /// </summary>
    /// <param name="meshFeatures">List of vertex feature tensors for training meshes.</param>
    /// <param name="spiralIndices">List of spiral indices for each training mesh.</param>
    /// <param name="labels">List of class labels for each mesh.</param>
    /// <param name="epochs">Number of training epochs.</param>
    /// <param name="learningRate">Learning rate for optimization.</param>
    /// <returns>Training loss history.</returns>
    /// <exception cref="ArgumentException">Thrown when input lists have mismatched lengths.</exception>
    public List<T> Train(
        List<Tensor<T>> meshFeatures,
        List<int[,]> spiralIndices,
        List<int> labels,
        int epochs,
        T learningRate)
    {
        if (meshFeatures.Count != spiralIndices.Count || meshFeatures.Count != labels.Count)
        {
            throw new ArgumentException("Input lists must have the same length.");
        }

        var lossHistory = new List<T>();
        // An empty training set averages to 0/0 = NaN, as the double average did.
        T emptyEpochLoss = meshFeatures.Count == 0 ? NumOps.Divide(NumOps.Zero, NumOps.Zero) : NumOps.Zero;

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            BuildCancellation.ThrowIfRequested();
            var sampleLosses = new T[meshFeatures.Count];

            for (int i = 0; i < meshFeatures.Count; i++)
            {
                SetSpiralIndices(spiralIndices[i]);

                var output = Forward(meshFeatures[i]);

                var target = CreateOneHotTarget(labels[i], NumClasses);
                var loss = _lossFunction.CalculateLoss(output.ToVector(), target);
                sampleLosses[i] = loss;

                UpdateParameters(learningRate);
            }

            // Mean sample loss of the epoch (0/0 = NaN for an empty set, as before).
            lossHistory.Add(sampleLosses.Length == 0
                ? emptyEpochLoss
                : Engine.TensorMean(new Tensor<T>(sampleLosses, new[] { sampleLosses.Length })));
        }

        return lossHistory;
    }

    /// <summary>
    /// Creates a one-hot encoded target vector.
    /// </summary>
    /// <param name="classIndex">The class index.</param>
    /// <param name="numClasses">Total number of classes.</param>
    /// <returns>One-hot encoded vector.</returns>
    private Vector<T> CreateOneHotTarget(int classIndex, int numClasses)
    {
        var target = new T[numClasses];
        for (int i = 0; i < numClasses; i++)
        {
            target[i] = i == classIndex ? NumOps.One : NumOps.Zero;
        }
        return new Vector<T>(target);
    }

    /// <summary>
    /// Predicts the class for a single mesh.
    /// </summary>
    /// <param name="meshFeatures">Vertex features tensor.</param>
    /// <param name="meshSpiralIndices">Spiral indices for the mesh.</param>
    /// <returns>Predicted class index.</returns>
    public int PredictClass(Tensor<T> meshFeatures, int[,] meshSpiralIndices)
    {
        SetSpiralIndices(meshSpiralIndices);
        // Route through Predict so BatchNorm/Dropout run in evaluation mode.
        // Forward() would leave them in training mode, producing input-independent
        // outputs at inference time (same bug the Predict override already fixes).
        var output = Predict(meshFeatures);

        // First maximum wins, as before (TensorArgMax keeps the earliest index on ties).
        var flat = Engine.Reshape(output, new[] { output.Length });
        return Engine.TensorArgMax(flat, 0)[0];
    }

    /// <summary>
    /// Generates predictions for the given input.
    /// </summary>
    /// <param name="input">Vertex features tensor.</param>
    /// <returns>Classification logits.</returns>
    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (_spiralIndicesPerLevel.Count == 0)
        {
            throw new InvalidOperationException(
                "Spiral indices must be set via SetSpiralIndices before calling Predict.");
        }

        // The VERTEX COUNT is fixed by the mesh the spiral indices were computed from, and this is the
        // one place that can say so. Each level's index table is [numVertices, spiralLength] and the
        // convolution gathers neighbours through it, so a mesh with more vertices than the table has
        // rows walks straight off the end - the failure was IndexOutOfRangeException raised from inside
        // the gather, naming no constraint and reading as an engine defect rather than as a model
        // stating what it needs.
        //
        // Unlike a convolution's spatial extent this genuinely CANNOT be relaxed: spiral ordering is a
        // property of one specific mesh topology, so a different vertex count is a different mesh and
        // needs its own indices. Saying so is the fix; accepting it would be wrong.
        int expectedVertices = _spiralIndicesPerLevel[0].GetLength(0);
        int vertexAxis = input.Rank >= 3 ? input.Rank - 2 : 0;
        if (input.Rank >= 2 && input.Shape[vertexAxis] != expectedVertices)
        {
            throw new ArgumentException(
                $"SpiralNet was given a mesh with {input.Shape[vertexAxis]} vertices, but its spiral "
                + $"indices describe a mesh of {expectedVertices}. Spiral ordering is a property of one "
                + "specific mesh topology, so a different vertex count is a different mesh: recompute "
                + $"the indices for it and pass them to {nameof(SetSpiralIndices)}.",
                nameof(input));
        }

        // Inference MUST run BatchNorm in eval mode (running stats), NOT training
        // mode (per-forward batch stats). The default IsTrainingMode is true on
        // construction, and this override bypasses the base PredictCore's
        // SetTrainingMode(false) toggle — so without this, Predict computes batch
        // statistics over the vertex axis. For a spatially-uniform mesh (every
        // vertex identical, the ModelFamily invariant inputs), the per-channel
        // batch variance is ~0, so (x - batchMean)/sqrt(var+eps) collapses every
        // feature to 0 and the network emits a constant output independent of the
        // input — breaking DifferentInputs_ShouldProduceDifferentOutputs and
        // driving the BatchNorm backward's 1/var^1.5 term toward NaN. Eval mode
        // divides by the running variance (initialized to 1), which passes the
        // signal through.
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try
        {
            return Accelerate(input, () => Forward(input));
        }
        finally
        {
            if (wasTraining) SetTrainingMode(true);
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Gets metadata about this model.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumClasses", _options.NumClasses },
                { "InputFeatures", _options.InputFeatures },
                { "SpiralLength", _options.SpiralLength },
                { "ConvChannels", _options.ConvChannels },
                { "PoolRatios", (double[])_poolRatios.Clone() },
                { "UseBatchNorm", _options.UseBatchNorm },
                { "DropoutRate", _options.DropoutRate },
                { "LayerCount", Layers.Count }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Serializes network-specific data.
    /// </summary>
    /// <param name="writer">Binary writer.</param>
    /// <inheritdoc />


    /// <summary>
    /// Deserializes network-specific data.
    /// </summary>
    /// <param name="reader">Binary reader.</param>
    /// <inheritdoc />


    /// <summary>
    /// Computes class probabilities for a single mesh using softmax.
    /// </summary>
    /// <param name="meshFeatures">Vertex features tensor.</param>
    /// <param name="meshSpiralIndices">Spiral indices for the mesh.</param>
    /// <returns>Probability distribution over classes.</returns>
    public Vector<T> PredictProbabilities(Tensor<T> meshFeatures, int[,] meshSpiralIndices)
    {
        SetSpiralIndices(meshSpiralIndices);
        // Route through Predict so BatchNorm/Dropout run in evaluation mode.
        var output = Predict(meshFeatures);

        var softmax = new SoftmaxActivation<T>();
        return softmax.Activate(output.ToVector());
    }
}
