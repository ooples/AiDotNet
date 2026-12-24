using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabR: a network for tables that looks up the most similar training rows, and their targets, for every row it predicts.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Gorishniy, Rubachev, Kartashev, Shlenskii, Kotelnikov and Babenko 2024, "TabR: Tabular Deep Learning Meets Nearest
/// Neighbors". The network, its start and the default settings (TabR-S) are those of the authors' code.
/// </para>
/// <para>
/// The network keeps the rows it looks at, and saves them with its weights, so its size grows with the training set. Training through
/// <c>AiModelBuilder</c> hands it the whole training set. When training streams batch after batch, it keeps every row it is
/// trained on, so it knows all of them after the first epoch. Use <see cref="SetCandidates"/> to choose the rows yourself. A
/// training row never looks at itself. Before the network knows any rows, it predicts from the row alone.
/// </para>
/// <para>
/// <b>For Beginners:</b> A doctor who remembers past patients compares a new one with the most similar of them. TabR does the same
/// with rows of a table, and learns during training what makes two rows similar. Give it columns of a similar scale; the authors turn
/// every number column into a normal distribution first (<c>QuantileTransformer</c>), and scale a regression target to mean 0 and
/// deviation 1.
/// </para>
/// <para>
/// The architecture's task decides the output and the loss: probabilities for binary, multi-class and multi-label
/// classification, plain numbers for regression.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // A table with columns age, city (50 cities), job (12 jobs) and income, and a yes/no answer.
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, inputSize: 4, outputSize: 1);
/// var network = new TabRNetwork&lt;float&gt;(architecture, new TabROptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1, 2 },
///     CategoricalCardinalities = new[] { 50, 12 }
/// });
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(network)
///     .ConfigureDataLoader(DataLoaders.FromTensors(trainX, trainY))
///     .BuildAsync();
/// var probabilities = result.Predict(testX);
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
    // The most rows predicted at once: each brings the vectors of all its neighbours.
    private const int RowsAtOnce = 1024;

    private TabROptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // The known rows and their targets. They are saved with the network.
    private Tensor<T>? _candidateRows;
    private Tensor<T>? _candidateTargets;
    private bool _candidatesAreChosen;

    // Finds rows among the candidates; built when training needs it.
    [Scratch]
    private TabRRowIndex<T>? _index;
    [Scratch]
    private Tensor<T>? _indexedRows;
    [Scratch]
    private Tensor<T>? _versionedRows;
    [Scratch]
    private long _candidateVersion;

    // The training set the candidates came from.
    [Scratch]
    private WeakReference<object>? _trainingSet;

    // The batch of the current training step.
    [Scratch]
    private long[]? _stepRows;
    [Scratch]
    private int[]? _stepPlaces;
    [Scratch]
    private Tensor<T>? _stepTargets;

    /// <summary>Gets the settings of the network.</summary>
    public new TabROptions<T> Options => _options;

    /// <summary>Gets how many similar rows are looked up for each row.</summary>
    public int NumNeighbors => _options.NumNeighbors;

    /// <summary>Gets the width of the network.</summary>
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <summary>Gets how many rows the network can look at.</summary>
    public int CandidateCount => _candidateRows?.Shape[0] ?? 0;

    /// <summary>Creates a network for ten number columns and ten regression targets with the paper's settings.</summary>
    public TabRNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    /// <summary>Creates a network.</summary>
    /// <param name="architecture">The number of columns, the number of outputs and the task.</param>
    /// <param name="options">The settings, or null for the paper's.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's AdamW.</param>
    /// <param name="lossFunction">The loss, or null for the one that fits the task.</param>
    public TabRNetwork(NeuralNetworkArchitecture<T> architecture,
        TabROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options ??= new TabROptions<T>())
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                EnableGradientClipping = false,
            }));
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

    private protected override bool HasOutdatedLayers
        => Architecture.Layers is not { Count: > 0 } && Layers.Count > 0 && Layers[0] is not TabREncoderLayer<T>;

    /// <summary>The neighbours differ from step to step, which a recorded step can't replay.</summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <summary>Gets the blocks of known rows that the last training step encoded.</summary>
    internal IReadOnlyList<(int Rows, bool WithGradients)> TrainingBlocks
        => Encoder?.TrainingBlocks ?? Array.Empty<(int Rows, bool WithGradients)>();

    private TabREncoderLayer<T>? Encoder => Layers.OfType<TabREncoderLayer<T>>().FirstOrDefault();

    /// <summary>
    /// Sets the rows the network looks at, instead of those it is trained on.
    /// </summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>.</param>
    /// <param name="targets">The target of each row, in the form training takes. Class numbers work too for several classes.</param>
    /// <remarks>
    /// The rows stay as they are when training continues. Training rows that are not among them still learn from the other rows
    /// of their batch. Call this after training to add newer rows without training again.
    /// </remarks>
    public void SetCandidates(Tensor<T> rows, Tensor<T> targets)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (Encoder is null) throw new InvalidOperationException("The known rows need the network's own layers, not custom ones.");
        Keep(rows, targets);
        _candidatesAreChosen = true;
    }

    /// <summary>Finds the rows the network looks at when it predicts.</summary>
    /// <param name="rows">The table to predict, <c>[rows, columns]</c>.</param>
    /// <returns>
    /// Two tables of <c>[rows, neighbours]</c>, the most similar neighbour first: the number of each neighbour among the known rows,
    /// and its weight. The weights of a row sum to 1.
    /// </returns>
    public (Tensor<int> Neighbors, Tensor<T> Weights) GetNeighbors(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        var encoder = Encoder ?? throw new InvalidOperationException("The neighbours need the network's own layers, not custom ones.");
        var lookup = PredictionLookup() ?? throw new InvalidOperationException("The network knows no rows yet. Train it or call SetCandidates first.");
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var (neighbors, weights) = encoder.FindNeighbors(AsTable(rows), lookup);
            return (new Tensor<int>(weights._shape, new Vector<int>(neighbors)), weights);
        }
        finally
        {
            SetTrainingMode(training);
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Not through Accelerate: a recorded pass would keep the neighbours of the first rows.
        var rows = AsTable(input);
        Encoder?.Use(PredictionLookup());
        int count = rows.Shape[0];
        if (count <= RowsAtOnce) return Run(rows);
        var parts = new List<Tensor<T>>();
        for (int start = 0; start < count; start += RowsAtOnce)
            parts.Add(Run(Engine.TensorNarrow(rows, 0, start, Math.Min(RowsAtOnce, count - start)).Contiguous()));
        return Engine.TensorConcatenate(parts.ToArray(), axis: 0);
    }

    private Tensor<T> Run(Tensor<T> rows)
    {
        foreach (var layer in Layers) rows = layer.Forward(rows);
        return rows;
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        Encoder?.Use(TrainingLookup(AsTable(input)));
        return base.ForwardForTraining(input);
    }

    /// <inheritdoc/>
    private protected override bool PreparesWholeBatch => true;

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        if (Encoder is null) return;
        bool complete = _candidatesAreChosen;
        if (!complete && TrainingSetInput is Tensor<T> { Rank: 2 } all && TrainingSetTarget is Tensor<T> allTargets)
        {
            if (_trainingSet is null || !_trainingSet.TryGetTarget(out var current) || !ReferenceEquals(current, all))
            {
                Keep(all, allTargets);
                _trainingSet = new WeakReference<object>(all);
            }
            complete = true;
        }

        using var noGrad = new NoGradScope<T>();
        var rows = AsTable(input);
        _stepTargets = TabularMetrics.KeptCopy(AsTargets(target, rows.Shape[0]));
        _stepRows = TabRRowIndex<T>.Hashes(rows);
        var targets = TabRRowIndex<T>.Hashes(_stepTargets);
        _stepPlaces = Index()?.Find(_stepRows, targets) ?? Enumerable.Repeat(-1, _stepRows.Length).ToArray();
        if (complete || !_stepPlaces.Contains(-1)) return;

        // Rows streaming in: remember the new ones, each once.
        var added = Enumerable.Range(0, _stepRows.Length).Where(i => _stepPlaces[i] < 0)
            .GroupBy(i => (_stepRows[i], targets[i])).Select(same => same.First()).ToArray();
        var index = Index();
        var newRows = Select(rows, added);
        var newTargets = Select(_stepTargets, added);
        _candidateRows = TabularMetrics.KeptCopy(_candidateRows is null ? newRows : Engine.TensorConcatenate(new[] { _candidateRows, newRows }, axis: 0));
        _candidateTargets = TabularMetrics.KeptCopy(
            _candidateTargets is null ? newTargets : Engine.TensorConcatenate(new[] { _candidateTargets, newTargets }, axis: 0));
        if (index is not null)
        {
            index.Add(added.Select(i => _stepRows[i]).ToArray(), added.Select(i => targets[i]).ToArray());
            _indexedRows = _candidateRows;
        }
        _stepPlaces = Index()?.Find(_stepRows, targets);
    }

    private void Keep(Tensor<T> rows, Tensor<T> targets)
    {
        if (rows.Rank != 2 || rows.Shape[0] == 0 || rows.Shape[1] != Architecture.CalculatedInputSize)
            throw new ArgumentException(
                $"Expected a table of [rows, {Architecture.CalculatedInputSize}]; got [{string.Join(", ", rows.Shape.ToArray())}].", nameof(rows));
        using var noGrad = new NoGradScope<T>();
        _candidateTargets = TabularMetrics.KeptCopy(AsTargets(targets, rows.Shape[0]));
        _candidateRows = TabularMetrics.KeptCopy(rows);
    }

    private TabRRowIndex<T>? Index()
    {
        if (_candidateRows is null || _candidateTargets is null) return null;
        if (_index is null || !ReferenceEquals(_indexedRows, _candidateRows) || _index.Count != CandidateCount)
        {
            _index = new TabRRowIndex<T>(_candidateRows, _candidateTargets);
            _indexedRows = _candidateRows;
        }
        return _index;
    }

    private TabRLookup<T>? PredictionLookup()
    {
        if (_candidateRows is null || _candidateTargets is null) return null;
        if (!ReferenceEquals(_versionedRows, _candidateRows))
        {
            _versionedRows = _candidateRows;
            _candidateVersion++;
        }
        return new TabRLookup<T> { Known = _candidateRows, Targets = _candidateTargets, Version = _candidateVersion };
    }

    /// <summary>
    /// Splits the known rows into those of the batch and the others. The rows may be a part of the step's batch, when its gradient
    /// is computed in parts.
    /// </summary>
    private TabRLookup<T>? TrainingLookup(Tensor<T> rows)
    {
        if (Encoder is null) return null;
        using var noGrad = new NoGradScope<T>();
        int count = rows.Shape[0];
        var hashes = TabRRowIndex<T>.Hashes(rows);
        int start = -1;
        for (int i = 0; _stepRows is not null && start < 0 && i + count <= _stepRows.Length; i++)
            if (hashes.SequenceEqual(_stepRows.Skip(i).Take(count))) start = i;
        var targets = start >= 0 && _stepTargets is not null ? Engine.TensorNarrow(_stepTargets, 0, start, count) : null;
        var places = targets is not null && _stepPlaces is not null
            ? _stepPlaces.Skip(start).Take(count).ToArray()
            : Index()?.Find(hashes, null) ?? Enumerable.Repeat(-1, count).ToArray();

        // A row that is in the batch twice is one known row, so neither copy sees the target of the other.
        var batchRows = new List<int>();
        var columns = new Dictionary<int, int>();
        var self = new int[count];
        for (int i = 0; i < count; i++)
        {
            self[i] = -1;
            if (places[i] >= 0 && columns.TryGetValue(places[i], out int column))
            {
                self[i] = column;
            }
            else if (places[i] >= 0 || targets is not null)
            {
                if (places[i] >= 0) columns[places[i]] = batchRows.Count;
                self[i] = batchRows.Count;
                batchRows.Add(i);
            }
        }
        var others = Enumerable.Range(0, CandidateCount).Where(place => !columns.ContainsKey(place)).ToArray();
        var batchTargets = batchRows.Count == 0 ? null
            : targets is not null ? Select(targets, batchRows.ToArray())
            : _candidateTargets is null ? null : Select(_candidateTargets, batchRows.Select(i => places[i]).ToArray());
        return new TabRLookup<T>
        {
            IsTraining = true,
            BatchRows = batchRows.ToArray(),
            BatchTargets = batchTargets,
            Self = self,
            Known = others.Length == 0 || _candidateRows is null ? null : Select(_candidateRows, others),
            Targets = others.Length == 0 || _candidateTargets is null ? null : Select(_candidateTargets, others),
        };
    }

    private Tensor<T> Select(Tensor<T> table, int[] rows)
        => rows.Length == table.Shape[0] && rows.Select((row, i) => row == i).All(same => same)
            ? table
            : Engine.TensorIndexSelect(table, new Tensor<int>(new[] { rows.Length }, new Vector<int>(rows)), 0);

    private Tensor<T> AsTable(Tensor<T> input) => input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;

    /// <summary>Brings targets into the form the lookup reads: numbers as they are, classes as one share per class.</summary>
    private Tensor<T> AsTargets(Tensor<T> targets, int rows)
    {
        int outputs = Architecture.OutputSize;
        if (Architecture.TaskType is NeuralNetworkTaskType.MultiClassClassification or NeuralNetworkTaskType.SequenceClassification
            && outputs > 1 && targets.Length == rows)
            return Engine.Reshape(Engine.TensorOneHot<T>(Engine.Reshape(targets, new[] { rows }).Cast<int>(), outputs), new[] { rows, outputs });
        if (targets.Length != (long)rows * outputs)
            throw new ArgumentException(
                $"{rows} rows with {outputs} outputs need {(long)rows * outputs} target values, but there are {targets.Length}.", nameof(targets));
        var table = Engine.Reshape(targets.Contiguous(), new[] { rows, outputs });
        return Architecture.TaskType is NeuralNetworkTaskType.BinaryClassification or NeuralNetworkTaskType.MultiLabelClassification
            ? Engine.TensorConcatenate(new[] { Engine.ScalarMinusTensor(NumOps.One, table), table }, axis: 1)
            : table;
    }

    /// <summary>Not available: TabR has no measure of its own for the importance of columns.</summary>
    /// <returns>Nothing; it always throws.</returns>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "TabR doesn't measure the importance of columns. Use PermutationFeatureImportance on held-out rows, or GetNeighbors(rows) "
            + "to see which rows a prediction is based on.");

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
                { "EncoderNumBlocks", _options.EncoderNumBlocks },
                { "PredictorNumBlocks", _options.PredictorNumBlocks },
                { "NumericEmbedding", _options.NumericEmbedding.ToString() },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "CandidateCount", CandidateCount },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
