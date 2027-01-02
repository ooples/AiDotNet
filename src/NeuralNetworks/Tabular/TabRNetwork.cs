using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabR (Retrieval-Augmented) neural network for tabular data.
/// </summary>
/// <remarks>
/// <para>
/// TabR combines neural networks with instance-based learning by retrieving similar
/// training examples and using their information to help make predictions. It encodes
/// both the query sample and retrieved neighbors, then aggregates the information
/// using attention.
/// The rows and targets a training step reads become the candidates, so after one pass over the training data the
/// candidates are the training set, as in the paper. They are saved with the model. A row never retrieves itself while it
/// is trained on. Before the first training step there are no candidates and the encoding goes to the predictor alone.
/// </para>
/// <para>
/// <b>For Beginners:</b> TabR is like a student who looks at similar past problems:
///
/// Architecture:
/// 1. **Feature Encoder**: Convert features to learned embeddings
/// 2. **Retrieval**: Find K most similar training samples
/// 3. **Context Encoder**: Aggregate neighbor information with attention
/// 4. **Prediction Head**: Combine query and context for prediction
///
/// Key insight: Tabular data often has local structure - similar inputs tend to
/// have similar outputs. TabR explicitly uses this by retrieving neighbors and
/// letting the model see both the query and similar training examples.
///
/// This combines the strengths of neural networks (learning features) with
/// k-nearest-neighbors (using local structure), often achieving SOTA results.
/// </para>
/// <para>
/// <see cref="TabROptions{T}.NumericEmbedding"/> and its settings are read by <see cref="TabRClassifier{T}"/> and
/// <see cref="TabRRegression{T}"/> only. A network with its own layers in the architecture runs them one after the other,
/// without retrieval, and so does a network from a file saved before this class had the retrieval.
/// </para>
/// <para>
/// Reference: "TabR: Tabular Deep Learning Meets Nearest Neighbors" (2023)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var options = new TabROptions&lt;double&gt; { NumFeatures = 20, NumNeighbors = 96 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 20 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new TabRNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabR: Tabular Deep Learning Meets Nearest Neighbors",
    "https://arxiv.org/abs/2307.14338",
    Year = 2024,
    Authors = "Yury Gorishniy, Ivan Rubachev, Nikolay Kartashev, Daniil Shlenskii, Akim Kotelnikov, Artem Babenko")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0003121273641315169,
                WeightDecay = 1.2260352006404615e-06,
                Provenance = RecipeProvenance.Searched,
                Source = "Gorishniy et al. 2024, Sec. 4: the AdamW optimizer, with TabR-S default "
                        + "values of learning rate 0.0003121273641315169 and weight decay "
                        + "0.0000012260352006404615. Their sixteen significant figures mark them as the "
                        + "output of a hyperparameter search rather than chosen values, which is what "
                        + "the searched provenance records.")]
public partial class TabRNetwork<T> : TabularNeuralNetworkBase<T>
{
    private readonly TabROptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the TabR-specific options.
    /// </summary>
    public new TabROptions<T> Options => _options;

    /// <summary>
    /// Gets the number of neighbors to retrieve.
    /// </summary>
    public int NumNeighbors => _options.NumNeighbors;

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <summary>
    /// Gets the number of MLP layers.
    /// </summary>
    public int NumLayers => _options.NumLayers;

    /// <summary>
    /// Initializes a new TabR network with the specified architecture.
    /// </summary>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabRNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public TabRNetwork(NeuralNetworkArchitecture<T> architecture,
        TabROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabROptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        // WeightDecay is a published knob on TabROptions; a bare AdamOptimizer
        // ignored it entirely. AdamW applies it as decoupled decay, and its learning-rate
        // default matches plain Adam's, so nothing else about training changes. A declared
        // paper recipe still takes precedence over this default.
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    WeightDecay = _options.WeightDecay,
                });

        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabRLayers(Architecture, _options));
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // The candidates grow while the network trains, so a compiled forward would answer with the ones it was traced with.
        if (Retrieves) return RunWithCandidates(input, training: false);

        return Accelerate(input, () =>
        {
            Tensor<T> currentOutput = input;
            foreach (var layer in Layers)
            {
                currentOutput = layer.Forward(currentOutput);
            }

            return currentOutput;
        });
    }

    // Rows beyond this number are trained on but not kept: every step encodes all candidates.
    private const int MaxCandidates = 100_000;

    // Predictions gather neighbours for this many rows at a time: 96 neighbours of width 265 per row add up.
    private const int PredictionRows = 256;

    // The candidates of the retrieval, row after row: the training rows and their targets. Files and copies carry them, but
    // they are data and not weights: as [Buffer] tensors they stood in the parameter vector, which then grew with every
    // training row and handed the rows to whoever sets that vector. The arrays are replaced and never written to.
    private T[]? _candidateFeatureValues;
    private T[]? _candidateTargetValues;

    // The same values as tables [rows, features] and [rows, outputs], and the array they were made from.
    [Scratch]
    private Tensor<T>? _candidateFeatures;

    [Scratch]
    private Tensor<T>? _candidateTargets;

    [Scratch]
    private T[]? _tabulatedFeatures;

    // Where each training row stands among the candidates, by its features alone and with its target. Built from the
    // candidates they belong to, so a loaded or cloned network builds its own.
    [Scratch]
    private Dictionary<string, List<int>>? _positionsByFeatures;

    [Scratch]
    private Dictionary<string, int>? _positionByRow;

    [Scratch]
    private T[]? _indexedCandidates;

    // The batch of the current step and the position of each of its rows.
    [Scratch]
    private Tensor<T>? _stepInput;

    [Scratch]
    private int[]? _stepPositions;

    // The feature key of each row of the current step, to find where a part of the step sits in it.
    [Scratch]
    private string[]? _stepFeatureKeys;

    // Caller-supplied layers are a chain, and so are the layers of a file from before the retrieval, which had no
    // activation layer in front of the head.
    private bool Retrieves => Architecture.Layers is not { Count: > 0 } && Layers.Any(layer => layer is ActivationLayer<T>);

    // The neighbours are chosen by the distances of keys computed for each input, in ordinary code: a compiled plan
    // would repeat the first input's neighbours for every other one.
    internal override bool ChoosesNextStepWhilePredicting => Retrieves;

    /// <inheritdoc/>
    private protected override bool PreparesWholeBatch => true;

    /// <inheritdoc/>
    /// <remarks>The candidates and the neighbours change from step to step, which a compiled step can't follow.</remarks>
    protected override bool SupportsFusedCompiledTraining => !Retrieves;

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        AddCandidates(input, target);
    }

    /// <inheritdoc/>
    public override Vector<T> ComputeGradients(Tensor<T> input, Tensor<T> target, ILossFunction<T>? lossFunction = null)
    {
        // An optimizer that asks for the gradient instead of calling Train starts no training step.
        AddCandidates(input, target);
        return base.ComputeGradients(input, target, lossFunction);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!Retrieves) return base.ForwardForTraining(input);
        MarkTrainingForwardOutsideOwnStep();
        EnsureLayerRandomSeedsWired();
        return RunWithCandidates(input, training: true);
    }

    private void AddCandidates(Tensor<T> input, Tensor<T> target)
    {
        if (!Retrieves || input is null || target is null || input.Length == 0) return;
        int width = Architecture.CalculatedInputSize, outputs = Architecture.OutputSize, rows = input.Length / width;

        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var features = Engine.Reshape(input, new[] { rows, width });
        Tensor<T> targets;
        if (target.Length == rows * outputs)
            targets = Engine.Reshape(target, new[] { rows, outputs });
        else if (target.Length == rows)
            targets = Engine.Reshape(Engine.TensorOneHot<T>(Tensor<int>.FromVector(TabularMetrics.ClassIndices(target, rows)), outputs), new[] { rows, outputs });
        else
            throw new ArgumentException($"TabRNetwork needs {outputs} target values or one class index for each of the {rows} rows, but got {target.Length} values.", nameof(target));

        var (byFeatures, byRow) = CandidatePositions();
        string[] featureKeys = RowKeys(features), targetKeys = RowKeys(targets);
        int count = _candidateFeatureValues is null ? 0 : _candidateFeatureValues.Length / width;
        var positions = new int[rows];
        var added = new List<int>();
        for (int row = 0; row < rows; row++)
        {
            string key = featureKeys[row] + targetKeys[row];
            if (!byRow.TryGetValue(key, out int position))
            {
                position = -1;
                if (count + added.Count < MaxCandidates)
                {
                    position = count + added.Count;
                    added.Add(row);
                    byRow[key] = position;
                    AddPosition(byFeatures, featureKeys[row], position);
                }
            }

            positions[row] = position;
        }

        if (added.Count > 0)
        {
            var chosen = Tensor<int>.FromVector(new Vector<int>(added.ToArray()));
            var kept = Candidates();
            _candidateFeatureValues = Appended(kept?.Features, Engine.TensorIndexSelect(features, chosen, 0));
            _candidateTargetValues = Appended(kept?.Targets, Engine.TensorIndexSelect(targets, chosen, 0));
            _indexedCandidates = _candidateFeatureValues;
        }

        _stepInput = input;
        _stepPositions = positions;
        _stepFeatureKeys = featureKeys;

        T[] Appended(Tensor<T>? before, Tensor<T> rowsToAdd)
            => (before is null ? rowsToAdd : Engine.TensorConcatenate(new[] { before, rowsToAdd }, 0)).ToArray();
    }

    // The candidates as tables, or null before the first training row.
    private (Tensor<T> Features, Tensor<T> Targets)? Candidates()
    {
        if (_candidateFeatureValues is not { Length: > 0 } features || _candidateTargetValues is not { Length: > 0 } targets) return null;
        if (_candidateFeatures is { } knownFeatures && _candidateTargets is { } knownTargets && ReferenceEquals(_tabulatedFeatures, features))
            return (knownFeatures, knownTargets);

        int width = Architecture.CalculatedInputSize, outputs = Architecture.OutputSize;
        // The tables are kept for later forwards, so neither a micro-batch's scope nor an inference arena may own them.
        using var noScope = AiDotNet.Tensors.Engines.TensorScope.Suspend();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var featureTable = new Tensor<T>(features, new[] { features.Length / width, width });
        var targetTable = new Tensor<T>(targets, new[] { targets.Length / outputs, outputs });
        _candidateFeatures = featureTable;
        _candidateTargets = targetTable;
        _tabulatedFeatures = features;
        return (featureTable, targetTable);
    }

    private (Dictionary<string, List<int>> ByFeatures, Dictionary<string, int> ByRow) CandidatePositions()
    {
        if (_positionsByFeatures is { } known && _positionByRow is { } knownRows && ReferenceEquals(_indexedCandidates, _candidateFeatureValues))
            return (known, knownRows);

        var byFeatures = new Dictionary<string, List<int>>();
        var byRow = new Dictionary<string, int>();
        if (Candidates() is { } candidates)
        {
            string[] featureKeys = RowKeys(candidates.Features), targetKeys = RowKeys(candidates.Targets);
            for (int row = 0; row < featureKeys.Length; row++)
            {
                byRow[featureKeys[row] + targetKeys[row]] = row;
                AddPosition(byFeatures, featureKeys[row], row);
            }
        }

        _indexedCandidates = _candidateFeatureValues;
        _positionsByFeatures = byFeatures;
        _positionByRow = byRow;
        return (byFeatures, byRow);
    }

    private static void AddPosition(Dictionary<string, List<int>> positions, string key, int position)
    {
        if (!positions.TryGetValue(key, out var list)) positions[key] = list = new List<int>();
        list.Add(position);
    }

    // One key per row of a [rows, width] table: a hash of the row's values.
    private static string[] RowKeys(Tensor<T> table)
    {
        double[] values = ConversionsHelper.ToDoubles<T>(table.ToArray());
        int rows = table.Shape[0], size = table.Shape[1] * sizeof(double);
        var bytes = new byte[size];
        var keys = new string[rows];
        using var hash = System.Security.Cryptography.SHA256.Create();
        for (int row = 0; row < rows; row++)
        {
            System.Buffer.BlockCopy(values, row * size, bytes, 0, size);
            keys[row] = Convert.ToBase64String(hash.ComputeHash(bytes));
        }

        return keys;
    }

    // The candidates each row must not retrieve: itself. The rows of a step are known by position, and so are those of a
    // part of the step (a micro-batch of gradient accumulation), found by where its rows sit in the step. For any other
    // batch a candidate with the same features may be the row itself, so all of those are left out.
    private List<int>[] OwnCandidates(Tensor<T> input, Tensor<T> rows)
    {
        if (ReferenceEquals(input, _stepInput) && _stepPositions is { } positions && positions.Length == rows.Shape[0])
            return Own(positions, 0, positions.Length);

        string[] keys = RowKeys(rows);
        if (_stepPositions is { } stepPositions && _stepFeatureKeys is { } stepKeys && stepKeys.Length == stepPositions.Length
            && PartOffset(stepKeys, keys) is int offset)
        {
            return Own(stepPositions, offset, keys.Length);
        }

        var byFeatures = CandidatePositions().ByFeatures;
        return keys.Select(key => byFeatures.TryGetValue(key, out var own) ? own : new List<int>()).ToArray();

        static List<int>[] Own(int[] at, int start, int count)
            => Enumerable.Range(start, count).Select(i => at[i] < 0 ? new List<int>() : new List<int> { at[i] }).ToArray();
    }

    // Where the rows of a part start in the step, or null when they are not one contiguous run of it or sit at more than
    // one place whose rows are different candidates.
    private int? PartOffset(string[] stepKeys, string[] partKeys)
    {
        if (partKeys.Length == 0 || partKeys.Length > stepKeys.Length || _stepPositions is not { } positions) return null;
        int? found = null;
        for (int start = 0; start + partKeys.Length <= stepKeys.Length; start++)
        {
            bool match = true;
            for (int i = 0; i < partKeys.Length && match; i++) match = string.Equals(stepKeys[start + i], partKeys[i], StringComparison.Ordinal);
            if (!match) continue;
            if (found is int earlier)
            {
                // Two places with the same features: fine only when they are the same candidates.
                for (int i = 0; i < partKeys.Length; i++)
                    if (positions[earlier + i] != positions[start + i]) return null;
                continue;
            }

            found = start;
        }

        return found;
    }

    /// <summary>
    /// The paper's model: x = E(row), k = K(x), the m nearest candidates by key, x + sum of softmax(-|k - k_i|^2) (T(k - k_i) +
    /// W_Y(y_i)), and the predictor.
    /// </summary>
    private Tensor<T> RunWithCandidates(Tensor<T> input, bool training)
    {
        int width = Architecture.CalculatedInputSize;
        int rows = input.Length / width;
        var features = Engine.Reshape(input, new[] { rows, width });
        var encoded = Encode(features, out int keyLayer);

        Tensor<T>? candidateKeys = null;
        List<int>[]? own = null;
        int neighbours = 0;
        var known = Candidates();
        if (known is { } table)
        {
            var candidates = table.Features;
            own = training ? OwnCandidates(input, features) : null;
            neighbours = Math.Min(_options.NumNeighbors, candidates.Shape[0] - (own is null ? 0 : own.Max(list => list.Count)));
            if (neighbours > 0) candidateKeys = Keys(Encode(candidates, out _), keyLayer, out _);
        }

        // The search for neighbours and the context are built PredictionRows rows at a time, so their distance and
        // exclusion tables are [PredictionRows, candidates] whatever the batch. In training the predictor then runs once
        // over the whole batch, so a normalization in it sees the batch's statistics; a prediction runs it per part too.
        int predictorLayer = 0;
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < rows; start += PredictionRows)
        {
            int count = Math.Min(PredictionRows, rows - start);
            var x = count == rows ? encoded : Engine.TensorNarrow(encoded, 0, start, count);
            var keys = Keys(x, keyLayer, out int valueLayer);
            predictorLayer = valueLayer + (_options.IncludeNeighborTargets ? 5 : 4);
            var ownPart = own is null ? null : count == rows ? own : own.Skip(start).Take(count).ToArray();
            var context = candidateKeys is null ? null : Context(keys, candidateKeys, neighbours, ownPart, valueLayer, known?.Targets);
            var withContext = context is null ? x : Engine.TensorAdd(x, context);
            parts.Add(training ? withContext : Answer(withContext, predictorLayer));
        }

        var joined = parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 0);
        var answer = training ? Answer(joined, predictorLayer) : joined;
        var shape = input.Shape.ToArray();
        shape[shape.Length - 1] = Architecture.OutputSize;
        return Engine.Reshape(answer, shape);
    }

    private Tensor<T> Encode(Tensor<T> features, out int next)
    {
        next = 0;
        var x = features;
        for (int i = 0; i <= _options.NumLayers; i++) x = Layers[next++].Forward(x);
        for (int i = 0; i < _options.EncoderNumBlocks; i++) x = Block(x, ref next, normalized: i > 0);
        if (!_options.NormalizeEmbeddings) return x;

        var squares = Engine.ReduceSum(Engine.TensorMultiply(x, x), new[] { 1 }, true);
        return Engine.TensorDivide(x, Engine.TensorSqrt(Engine.TensorAddScalar(squares, NumOps.FromDouble(1e-12))));
    }

    private Tensor<T> Block(Tensor<T> x, ref int next, bool normalized)
    {
        var y = x;
        int layers = normalized && _options.Normalization != TabRNormalization.Identity ? 5 : 4;
        for (int i = 0; i < layers; i++) y = Layers[next++].Forward(y);
        return Engine.TensorAdd(x, y);
    }

    private Tensor<T> Keys(Tensor<T> encoded, int first, out int next)
    {
        next = first;
        bool mixer = (_options.MixerNormalization ?? _options.EncoderNumBlocks > 0) && _options.Normalization != TabRNormalization.Identity;
        if (mixer) encoded = Layers[next++].Forward(encoded);
        return Layers[next++].Forward(encoded);
    }

    private Tensor<T> Context(Tensor<T> keys, Tensor<T> candidateKeys, int neighbours, List<int>[]? own, int first, Tensor<T>? targets)
    {
        int rows = keys.Shape[0], width = keys.Shape[1];
        var chosen = Nearest(keys, candidateKeys, neighbours, own).Reshape(rows * neighbours);
        var difference = Engine.TensorSubtract(
            Engine.Reshape(keys, new[] { rows, 1, width }),
            Engine.Reshape(Engine.TensorIndexSelect(candidateKeys, chosen, 0), new[] { rows, neighbours, width }));
        var similarity = Engine.TensorMultiplyScalar(
            Engine.ReduceSum(Engine.TensorMultiply(difference, difference), new[] { 2 }, false),
            NumOps.FromDouble(-1.0 / _options.RetrievalTemperature));
        var weights = Layers[first].Forward(Engine.Softmax(similarity, -1));

        var values = Engine.Reshape(difference, new[] { rows * neighbours, width });
        for (int i = 1; i <= 3; i++) values = Layers[first + i].Forward(values);
        if (_options.IncludeNeighborTargets && targets is not null)
            values = Engine.TensorAdd(values, Layers[first + 4].Forward(Engine.TensorIndexSelect(targets, chosen, 0)));

        return Engine.ReduceSum(
            Engine.TensorMultiply(
                Engine.Reshape(weights, new[] { rows, neighbours, 1 }), Engine.Reshape(values, new[] { rows, neighbours, width })),
            new[] { 1 }, false);
    }

    // The choice of neighbours has no gradient. In double and around the candidates' mean, |q|^2 + |c|^2 - 2 q.c keeps the
    // order of keys that are close to each other, and costs one matrix product.
    private Tensor<int> Nearest(Tensor<T> keys, Tensor<T> candidateKeys, int neighbours, List<int>[]? own)
    {
        using var noGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noDoubleGradient = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var candidates = candidateKeys.Cast<double>();
        var center = Engine.ReduceMean(candidates, new[] { 0 }, true);
        candidates = Engine.TensorSubtract(candidates, center);
        var queries = Engine.TensorSubtract(keys.Cast<double>(), center);
        int rows = queries.Shape[0], count = candidates.Shape[0];
        var distances = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(Engine.TensorMatMul(queries, Engine.TensorTranspose(candidates)), -2.0),
            Engine.TensorAdd(
                Engine.ReduceSum(Engine.TensorMultiply(queries, queries), new[] { 1 }, true),
                Engine.Reshape(Engine.ReduceSum(Engine.TensorMultiply(candidates, candidates), new[] { 1 }, false), new[] { 1, count })));
        if (own is not null)
        {
            var excluded = new double[rows * count];
            for (int row = 0; row < rows; row++)
            {
                foreach (int position in own[row]) excluded[row * count + position] = double.MaxValue;
            }

            distances = Engine.TensorAdd(distances, new Tensor<double>(excluded, new[] { rows, count }));
        }

        return TieBreakArgMax.StableSmallestK(distances, neighbours);
    }

    private Tensor<T> Answer(Tensor<T> x, int next)
    {
        for (int i = 0; i < _options.PredictorNumBlocks; i++) x = Block(x, ref next, normalized: true);
        for (; next < Layers.Count; next++) x = Layers[next].Forward(x);
        return x;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        int numFeatures = Architecture.CalculatedInputSize;

        var uniformValue = NumOps.FromDouble(1.0 / numFeatures);
        for (int f = 0; f < numFeatures; f++)
        {
            importance[$"feature_{f}"] = uniformValue;
        }

        return importance;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "TabR" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumNeighbors", _options.NumNeighbors },
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "NumLayers", _options.NumLayers },
                { "IncludeNeighborTargets", _options.IncludeNeighborTargets },
                { "NormalizeEmbeddings", _options.NormalizeEmbeddings },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>

}
