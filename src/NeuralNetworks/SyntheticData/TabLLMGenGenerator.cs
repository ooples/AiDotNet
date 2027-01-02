using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TabLLM-Gen generator that uses LLM-style schema-aware tokenization and autoregressive
/// transformers to generate realistic tabular data.
/// </summary>
/// <remarks>
/// <para>
/// TabLLM-Gen processes a row as a sequence of (schema_token, value_token) pairs:
///
/// <code>
///  [COL:Age] [TYPE:num] [VAL:35] -> [COL:Income] [TYPE:num] [VAL:75000] -> ...
///    Schema tokens provide         Value tokens are
///    context about what to          generated autoregressively
///    generate next                  conditioned on schema + previous values
/// </code>
///
/// The model learns to generate value tokens conditioned on:
/// 1. The column's schema tokens (name, type)
/// 2. All previously generated column values
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> TabLLM-Gen works like an AI that fills in a form:
///
/// - It reads the form labels (column names and types)
/// - Fills in each field one by one, using previous answers to inform the next
/// - For example: after filling in "Age: 25", it knows to generate a realistic
///   income for a 25-year-old
///
/// If you provide custom layers in the architecture, those will be used directly
/// for the FFN blocks. Otherwise, the network creates standard layers based on
/// the original research paper specifications.
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 128, outputSize: 128);
/// var options = new TabLLMGenOptions&lt;double&gt; { NumLayers = 4, NumHeads = 4 };
/// var gen = new TabLLMGenGenerator&lt;double&gt;(architecture, options);
/// gen.Fit(data, columns, epochs: 100);
/// var synthetic = gen.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "LLM-based Tabular Data Generation" (2024)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Language Models are Realistic Tabular Data Generators",
    "https://arxiv.org/abs/2210.06280",
    Year = 2023,
    Authors = "Vadim Borisov, Kathrin Seßler, Tobias Leemann, Martin Pawelczyk, Gjergji Kasneci")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5,
                Source = "Borisov et al. 2023, Sec. 4: the AdamW optimizer, named by its Loshchilov and "
                        + "Hutter citation, with a learning rate of 5e-5.")]
public partial class TabLLMGenGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    private readonly TabLLMGenOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;
    private Random _random;

    // ISyntheticTabularGenerator state
    private List<ColumnMetadata> _columns = new();

    // Tokenization
    private int _vocabSize;
    private int _seqLength;
    private readonly List<double[]> _binEdges = new();
    // Sorted distinct training values of each categorical column (empty for a binned numerical column): one value
    // token per observed category, decoded back to that category. Sized from the data, not from the metadata's
    // Categories list, which a caller may leave empty.
    private readonly List<double[]> _categoryLevels = new();
    private readonly List<int> _colVocabSizes = new();
    private int _specialTokenOffset;

    // Transformer auxiliary layers (Q, K, V projections + output projections per layer)
    private readonly List<FullyConnectedLayer<T>> _queryLayers = new();
    private readonly List<FullyConnectedLayer<T>> _keyLayers = new();
    private readonly List<FullyConnectedLayer<T>> _valueLayers = new();
    private readonly List<FullyConnectedLayer<T>> _outProjLayers = new();

    // Residual dropout, one per transformer layer, driven by TabLLMGenOptions.DropoutRate.
    private readonly List<DropoutLayer<T>> _ffnDropouts = new();

    // Token embedding and output head (auxiliary)
    private FullyConnectedLayer<T>? _tokenEmbedding;
    private FullyConnectedLayer<T>? _outputHead;

    // Whether custom layers are being used
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the TabLLM-Gen-specific options.
    /// </summary>
    public new TabLLMGenOptions<T> Options => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new TabLLM-Gen generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">TabLLM-Gen-specific options for generation configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabLLMGenGenerator()
        // PredictCore feeds its input straight into the transformer's FFN layers, which read EmbeddingDimension-wide
        // hidden states, so the NN-Predict width is the embedding width: 128 at the paper defaults (as for
        // REaLTabFormer). A narrower inputSize used to size those FFN layers lazily from the architecture, and
        // the transformer then fed them 128-wide states.
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 128))
    {
    }

    public TabLLMGenGenerator(NeuralNetworkArchitecture<T> architecture,
        TabLLMGenOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabLLMGenOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate
                }));
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        InitializeLayers();
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the layers of the TabLLM-Gen network based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the transformer FFN blocks:
    /// - If you provided custom layers, those are used for the FFN blocks
    /// - Otherwise, standard FFN blocks are created based on options
    ///
    /// The attention layers (Q, K, V projections), token embedding, and output head
    /// are always created internally and are not user-overridable.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _usingCustomLayers = true;
        }
        else
        {
            // Create default FFN layers (2 per transformer layer: ffn1 + ffn2)
            int embDim = _options.EmbeddingDimension;
            int ffnDim = _options.FeedForwardDimension;
            var gelu = new GELUActivation<T>() as IActivationFunction<T>;
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;

            // The FFN pairs read embDim-wide hidden states, not the architecture's input: built with their input
            // widths (nn.Linear(in, out)), so the base's sequential shape walk -- which starts from the architecture
            // input -- cannot size them to the raw column count instead.
            _ffnDropouts.Clear();
            _usingCustomLayers = false;
            AddPredictInputProjection(embDim, identity);
            for (int layer = 0; layer < _options.NumLayers; layer++)
            {
                Layers.Add(new FullyConnectedLayer<T>(embDim, ffnDim, gelu));
                Layers.Add(new FullyConnectedLayer<T>(ffnDim, embDim, identity));
                _ffnDropouts.Add(new DropoutLayer<T>(_options.DropoutRate));
            }
        }
    }

    /// <summary>
    /// Rebuilds the auxiliary transformer layers with actual vocabulary dimensions discovered during Fit().
    /// </summary>
    /// <summary>
    /// The index in <see cref="NeuralNetworkBase{T}.Layers"/> of the first FFN layer: 1 when the default stack starts
    /// with the NN-Predict input projection, else 0.
    /// </summary>
    private int FfnStart => !_usingCustomLayers && NeedsPredictInputProjection ? 1 : 0;

    private bool NeedsPredictInputProjection
        => Architecture.InputSize > 0 && Architecture.InputSize != _options.EmbeddingDimension;

    /// <summary>
    /// Adds the architecture-width-to-embedding projection the NN Predict/Train path needs when the architecture's
    /// input is not embedding-wide. The FFN layers read EmbeddingDimension-wide hidden states, so an architecture of
    /// any other input width reaches them through this projection first; the transformer's hidden states skip it.
    /// </summary>
    private void AddPredictInputProjection(int embDim, IActivationFunction<T> identity)
    {
        if (NeedsPredictInputProjection)
            Layers.Add(new FullyConnectedLayer<T>(Architecture.InputSize, embDim, identity));
    }

    private void RebuildAuxiliaryLayers()
    {
        _queryLayers.Clear();
        _keyLayers.Clear();
        _valueLayers.Clear();
        _outProjLayers.Clear();

        int embDim = _options.EmbeddingDimension;
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;

        // Every layer gets its input width: the token embedding reads a _vocabSize one-hot, the attention projections
        // and the head read embDim-wide states. Lazy, the base's shape walk sized them from the architecture input.
        _tokenEmbedding = new FullyConnectedLayer<T>(_vocabSize, embDim, identity);

        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            _queryLayers.Add(new FullyConnectedLayer<T>(embDim, embDim, identity));
            _keyLayers.Add(new FullyConnectedLayer<T>(embDim, embDim, identity));
            _valueLayers.Add(new FullyConnectedLayer<T>(embDim, embDim, identity));
            _outProjLayers.Add(new FullyConnectedLayer<T>(embDim, embDim, identity));
        }

        _outputHead = new FullyConnectedLayer<T>(embDim, _vocabSize, identity);

        // Rebuild default FFN layers if not using custom layers
        if (!_usingCustomLayers)
        {
            Layers.Clear();
            int ffnDim = _options.FeedForwardDimension;
            var gelu = new GELUActivation<T>() as IActivationFunction<T>;
            AddPredictInputProjection(embDim, identity);

            for (int layer = 0; layer < _options.NumLayers; layer++)
            {
                Layers.Add(new FullyConnectedLayer<T>(embDim, ffnDim, gelu));
                Layers.Add(new FullyConnectedLayer<T>(ffnDim, embDim, identity));
            }
        }
    }

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    /// <remarks>
    /// Trains the causal transformer as a language model over the serialized rows, as GReaT (Borisov et al. 2023)
    /// fine-tunes its LM: each row is the token sequence [START, schema(col 0), value(col 0), schema(col 1), ...],
    /// and the loss is the teacher-forced next-token cross entropy of every value token given everything before it.
    /// Schema tokens are fixed by the column order, so they carry nothing to learn and are not scored.
    /// </remarks>
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (columns is null) throw new ArgumentNullException(nameof(columns));
        int epochCount = epochs ?? _options.Epochs;
        if (epochCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(epochs), "Epochs must be positive.");
        if (data.Rows == 0 || data.Columns == 0)
            throw new ArgumentException("Data matrix must not be empty.", nameof(data));
        if (columns.Count != data.Columns)
            throw new ArgumentException(
                $"Column metadata count ({columns.Count}) must match data column count ({data.Columns}).", nameof(columns));

        // Cloned with the fitted statistics (Min/Max decode Discrete columns).
        _columns = SyntheticTabularGeneratorBase<T>.PrepareColumns(data, columns);

        // A fixed Seed restarts the sampling stream, so every Fit with the same Seed trains and samples identically.
        if (_options.Seed.HasValue)
        {
            _random = RandomHelper.CreateSeededRandom(_options.Seed.Value);
        }

        // Build vocabulary and tokenization, then the transformer for this vocabulary. Both read the prepared
        // columns: a categorical column given without its categories gets them from the data there, and the
        // caller's metadata would size it at two tokens and fold every later category into the last one.
        BuildTokenization(data, _columns);
        BuildSeeded("TabLLMGen.Network", RebuildAuxiliaryLayers);
        var tokenized = TokenizeData(data, _columns);

        int rows = data.Rows;
        int length = _seqLength + 1;
        var layers = TrainableLayers();

        // Size lazily shaped layers (including custom FFN layers) before their parameters are collected.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            HiddenStates(SequenceIds(tokenized, new[] { 0 }, length), 1, length);
        }

        _optimizer.Reset();

        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, rows));
        var order = Enumerable.Range(0, rows).ToArray();
        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochCount; epoch++)
            {
                if (!BeginFitEpoch(epoch, epochCount)) break;
                for (int i = rows - 1; i > 0; i--)
                {
                    int j = _random.Next(i + 1);
                    (order[i], order[j]) = (order[j], order[i]);
                }

                for (int start = 0; start < rows; start += batchSize)
                {
                    int count = Math.Min(batchSize, rows - start);
                    var batchRows = new int[count];
                    Array.Copy(order, start, batchRows, 0, count);
                    TrainBatch(tokenized, batchRows, layers);
                }
                EndFitEpoch();
            }
        }
        finally
        {
            SetTrainingMode(false);
        }

        IsFitted = true;
    }

    /// <inheritdoc />
    public Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null,
        CancellationToken cancellationToken = default)
    {
        int epochCount = epochs ?? _options.Epochs;
        return Task.Run(() =>
        {
            using var cancellation = AiDotNet.Helpers.BuildCancellation.Enter(cancellationToken);
            Fit(data, columns, epochCount);
        }, cancellationToken);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Autoregressive sampling: the schema tokens of column c are appended, and the value of column c is drawn from
    /// the output distribution at the last schema token (restricted to column c's value tokens), with the configured
    /// temperature, conditioned on every value already sampled for that row.
    /// </remarks>
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _outputHead is null || _tokenEmbedding is null)
        {
            throw new InvalidOperationException("Generator is not fitted. Call Fit() before Generate().");
        }

        if (numSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");

        int columnCount = _columns.Count;
        int schemaTokens = _options.SchemaTokensPerColumn;
        int d = _options.EmbeddingDimension;

        // Every row starts as the schema skeleton; the value slots are filled in column order.
        var template = new int[_seqLength];
        for (int c = 0; c < columnCount; c++)
        {
            int schemaBase = _specialTokenOffset + c * schemaTokens;
            for (int s = 0; s < schemaTokens; s++) template[c * (schemaTokens + 1) + s] = schemaBase + s;
        }

        var sequences = new List<int[]>(numSamples);
        for (int i = 0; i < numSamples; i++) sequences.Add((int[])template.Clone());
        var values = new double[columnCount][];
        for (int c = 0; c < columnCount; c++) values[c] = new double[numSamples];

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            for (int start = 0; start < numSamples; start += SyntheticTensorOps<T>.GenerationBlockRows)
            {
                int n = Math.Min(SyntheticTensorOps<T>.GenerationBlockRows, numSamples - start);
                var blockRows = Enumerable.Range(start, n).ToArray();
                int valueTokenBase = _specialTokenOffset + columnCount * schemaTokens;
                for (int c = 0; c < columnCount; c++)
                {
                    // ids = START + the sequence up to and including column c's last schema token.
                    int valuePosition = c * (schemaTokens + 1) + schemaTokens;
                    int length = valuePosition + 1;
                    var ids = SequenceIds(sequences, blockRows, length);
                    var hidden = Engine.Reshape(HiddenStates(ids, n, length), new[] { n, length, d });
                    var state = Engine.Reshape(
                        Engine.TensorSlice(hidden, new[] { 0, length - 1, 0 }, new[] { n, 1, d }), new[] { n, d });
                    var logits = _outputHead.Forward(state);
                    var columnLogits = Engine.TensorSlice(logits, new[] { 0, valueTokenBase }, new[] { n, _colVocabSizes[c] });
                    int[] sampled = SampleTokens(columnLogits);
                    for (int r = 0; r < n; r++)
                    {
                        sequences[start + r][valuePosition] = valueTokenBase + sampled[r];
                        values[c][start + r] = DetokenizeValue(sampled[r], c);
                    }

                    valueTokenBase += _colVocabSizes[c];
                }
            }
        }

        var columnTensors = new Tensor<T>[columnCount];
        for (int c = 0; c < columnCount; c++)
        {
            columnTensors[c] = new Tensor<double>(values[c], new[] { numSamples, 1 }).Cast<T>();
        }

        var result = (columnTensors.Length == 1 ? columnTensors[0] : Engine.TensorConcatenate(columnTensors, 1)).ToMatrix();

        // Discrete columns: integers inside the training range.
        return SyntheticTensorOps<T>.RoundAndClipDiscreteColumns(result, _columns);
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // The FFN layers process a single embedding position, after the projection from the architecture's input
        // width when the default stack has one.
        int start = FfnStart;
        var current = start == 1 ? Layers[0].Forward(input) : input;
        for (int i = start; i + 1 < Layers.Count; i += 2)
        {
            var ffn1Out = Layers[i].Forward(current);
            current = Layers[i + 1].Forward(ffn1Out);
        }
        return current;
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
    /// <inheritdoc />


    /// <inheritdoc />


    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        return new Dictionary<string, T>();
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["GeneratorType"] = "TabLLMGen",
                ["VocabSize"] = _vocabSize,
                ["SequenceLength"] = _seqLength,
                ["NumLayers"] = _options.NumLayers,
                ["EmbeddingDimension"] = _options.EmbeddingDimension,
                ["NumHeads"] = _options.NumHeads,
                ["IsFitted"] = IsFitted
            }
        };
    }

    #endregion

    #region Tokenization

    private void BuildTokenization(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        _binEdges.Clear();
        _categoryLevels.Clear();
        _colVocabSizes.Clear();

        int numBins = _options.NumBins;
        int schemaTokens = _options.SchemaTokensPerColumn;

        _specialTokenOffset = 3; // START, END, MASK tokens
        int currentVocab = _specialTokenOffset;

        // Add schema token IDs (one set per column)
        currentVocab += columns.Count * schemaTokens;

        for (int c = 0; c < columns.Count; c++)
        {
            double[] column = Tensor<T>.FromVector(data.GetColumn(c)).Cast<double>().ToArray();
            if (columns[c].IsNumerical)
            {
                // Compute bin edges for continuous columns
                var values = new List<double>(column);
                values.Sort();

                var edges = new double[numBins + 1];
                for (int b = 0; b <= numBins; b++)
                {
                    int idx = (int)((long)b * (values.Count - 1) / numBins);
                    edges[b] = values[Math.Min(idx, values.Count - 1)];
                }
                _binEdges.Add(edges);
                _categoryLevels.Add(Array.Empty<double>());
                _colVocabSizes.Add(numBins);
                currentVocab += numBins;
            }
            else
            {
                // One token per observed category. The metadata's Categories count used to size this, and an empty
                // list gave every categorical column two tokens: a third category was folded into the second.
                var levels = column.Where(v => !double.IsNaN(v)).Distinct().OrderBy(v => v).ToArray();
                if (levels.Length == 0) levels = new[] { 0.0 };
                _binEdges.Add(Array.Empty<double>());
                _categoryLevels.Add(levels);
                _colVocabSizes.Add(levels.Length);
                currentVocab += levels.Length;
            }
        }

        _vocabSize = currentVocab;
        _seqLength = columns.Count * (schemaTokens + 1);
    }

    private List<int[]> TokenizeData(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        var tokenized = new List<int[]>(data.Rows);
        if (data.Rows == 0)
        {
            return tokenized;
        }

        int schemaTokens = _options.SchemaTokensPerColumn;
        int numCols = data.Columns;
        var flatValues = ConversionsHelper.ToDoubles<T>(data.AsSpan());

        for (int r = 0; r < data.Rows; r++)
        {
            var tokens = new int[_seqLength];
            int pos = 0;
            int valueTokenBase = _specialTokenOffset + columns.Count * schemaTokens;
            int rowOffset = r * numCols;

            for (int c = 0; c < columns.Count; c++)
            {
                int schemaBase = _specialTokenOffset + c * schemaTokens;
                for (int s = 0; s < schemaTokens && pos < _seqLength; s++)
                {
                    tokens[pos++] = schemaBase + s;
                }

                if (pos < _seqLength)
                {
                    double val = flatValues[rowOffset + c];

                    if (columns[c].IsNumerical && c < _binEdges.Count && _binEdges[c].Length > 0)
                    {
                        int bin = FindBin(val, _binEdges[c]);
                        tokens[pos++] = valueTokenBase + bin;
                    }
                    else
                    {
                        tokens[pos++] = valueTokenBase + CategoryToken(c, val);
                    }
                }

                valueTokenBase += _colVocabSizes[c];
            }

            tokenized.Add(tokens);
        }

        return tokenized;
    }

    private static int FindBin(double value, double[] edges)
    {
        for (int b = 0; b < edges.Length - 1; b++)
        {
            if (value <= edges[b + 1]) return b;
        }
        return Math.Max(0, edges.Length - 2);
    }

    /// <summary>The token of a categorical value: its level's index, or the nearest level's for an unseen value.</summary>
    private int CategoryToken(int col, double value)
    {
        var levels = _categoryLevels[col];
        if (double.IsNaN(value) || levels.Length == 0) return 0;
        int index = Array.BinarySearch(levels, value);
        if (index >= 0) return index;
        int above = ~index;
        if (above == 0) return 0;
        if (above >= levels.Length) return levels.Length - 1;
        return value - levels[above - 1] <= levels[above] - value ? above - 1 : above;
    }

    private double DetokenizeValue(int token, int colIdx)
    {
        if (colIdx < _binEdges.Count && _binEdges[colIdx].Length > 0)
        {
            int numBins = _colVocabSizes[colIdx];
            int bin = Math.Min(Math.Max(token, 0), numBins - 1);
            if (bin < _binEdges[colIdx].Length - 1)
            {
                double lo = _binEdges[colIdx][bin];
                double hi = _binEdges[colIdx][bin + 1];
                return lo + _random.NextDouble() * (hi - lo);
            }
            return _binEdges[colIdx][^1];
        }

        var categoryLevels = _categoryLevels[colIdx];
        return categoryLevels[Math.Min(Math.Max(token, 0), categoryLevels.Length - 1)];
    }

    #endregion

    #region Training

    /// <summary>
    /// Runs <paramref name="build"/> with a layer-seed sequence derived from the options' Seed (when set), so two
    /// generators with the same Seed build identical weights; otherwise with the model's own construction sequence.
    /// </summary>
    private void BuildSeeded(string component, Action build)
    {
        if (!_options.Seed.HasValue)
        {
            BuildFromConstructionSequence(component, build);
            return;
        }

        var enclosing = LayerInitializationSeedScope.CaptureScope();
        LayerInitializationSeedScope.ResumeSequence(LayerInitializationSeedScope.ComponentSequence(_options.Seed.Value, component));
        try
        {
            build();
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }
    }

    /// <summary>The embedding, the attention projections, the FFN layers and the output head.</summary>
    private List<ILayer<T>> TrainableLayers()
    {
        var layers = new List<ILayer<T>>();
        if (_tokenEmbedding is not null) layers.Add(_tokenEmbedding);
        for (int l = 0; l < _queryLayers.Count; l++)
        {
            layers.Add(_queryLayers[l]);
            layers.Add(_keyLayers[l]);
            layers.Add(_valueLayers[l]);
            layers.Add(_outProjLayers[l]);
        }

        layers.AddRange(Layers);
        if (_outputHead is not null) layers.Add(_outputHead);
        return layers;
    }

    /// <summary>One optimizer step on the mean value-token cross entropy of the given rows.</summary>
    private void TrainBatch(List<int[]> tokenized, int[] batchRows, List<ILayer<T>> layers)
    {
        int count = batchRows.Length;
        int length = _seqLength + 1;
        int schemaTokens = _options.SchemaTokensPerColumn;
        var ids = SequenceIds(tokenized, batchRows, length);

        var targets = new Tensor<T>[_columns.Count];
        for (int c = 0; c < _columns.Count; c++)
        {
            var target = new int[count];
            for (int r = 0; r < count; r++) target[r] = tokenized[batchRows[r]][c * (schemaTokens + 1) + schemaTokens];
            targets[c] = Engine.TensorOneHot<T>(new Tensor<int>(target, new[] { count }), _vocabSize);
        }

        LastLoss = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
            () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(layers),
            () => ValueTokenCrossEntropy(ids, targets, count, length),
            _optimizer,
            modelGradientClip: _options.MaxGradNorm);
        RecordFitLoss(GetLastLoss(), count);
    }

    /// <summary>
    /// Mean over rows and columns of -log p(value_c | START, schema and values before it): the output head on the
    /// state at column c's last schema token, scored against column c's value token.
    /// </summary>
    private Tensor<T> ValueTokenCrossEntropy(Tensor<int> ids, Tensor<T>[] targets, int count, int length)
    {
        int d = _options.EmbeddingDimension;
        int schemaTokens = _options.SchemaTokensPerColumn;
        var outputHead = _outputHead ?? throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");
        var hidden = Engine.Reshape(HiddenStates(ids, count, length), new[] { count, length, d });
        Tensor<T>? total = null;
        for (int c = 0; c < targets.Length; c++)
        {
            // ids position p holds sequence token p - 1, so the state that predicts the value token at sequence
            // position c * (S + 1) + S is the one at ids position c * (S + 1) + S.
            int predictor = c * (schemaTokens + 1) + schemaTokens;
            var state = Engine.Reshape(
                Engine.TensorSlice(hidden, new[] { 0, predictor, 0 }, new[] { count, 1, d }), new[] { count, d });
            var logProbabilities = Engine.TensorLogSoftmax(outputHead.Forward(state), 1);
            var logLikelihood = Engine.ReduceSum(Engine.TensorMultiply(targets[c], logProbabilities), new[] { 0, 1 }, keepDims: false);
            total = total is null ? logLikelihood : Engine.TensorAdd(total, logLikelihood);
        }

        var sum = total ?? throw new InvalidOperationException("TabLLMGen has no columns to train.");
        return Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(-1.0 / ((double)count * targets.Length)));
    }

    #endregion

    #region Transformer

    private int NumHeads
        => _options.NumHeads > 0 && _options.EmbeddingDimension % _options.NumHeads == 0 ? _options.NumHeads : 1;

    /// <summary>
    /// The [n, length] input ids of the given rows: START (token 0) at position 0, then sequence token p - 1 at
    /// position p, so position p has seen only the tokens before sequence position p.
    /// </summary>
    private static Tensor<int> SequenceIds(List<int[]> sequences, int[] rowIndices, int length)
    {
        int n = rowIndices.Length;
        var ids = new int[n * length];
        for (int r = 0; r < n; r++)
        {
            var sequence = sequences[rowIndices[r]];
            for (int p = 1; p < length; p++) ids[r * length + p] = sequence[p - 1];
        }

        return new Tensor<int>(ids, new[] { n, length });
    }

    /// <summary>
    /// The causal transformer over [n, length] ids: token embedding, then per block x += Attn(x) and
    /// x += Dropout(FFN(x)). Returns the [n * length, d] states, row r * length + p for position p.
    /// </summary>
    private Tensor<T> HiddenStates(Tensor<int> ids, int n, int length)
    {
        int d = _options.EmbeddingDimension;
        var tokenEmbedding = _tokenEmbedding ?? throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");
        // Flattened by copying the host ids, not by a Reshape: under a traced training step a Reshape is a lazy node
        // that the one-hot then read back on the host, which the compiled-step guard cannot replay.
        var x = Engine.Reshape(
            tokenEmbedding.Forward(Engine.TensorOneHot<T>(new Tensor<int>(ids.ToArray(), new[] { n * length }), _vocabSize)),
            new[] { n * length, d });

        // Additive causal mask: position i never attends to a later position j.
        int heads = NumHeads;
        var mask = SyntheticTensorOps<T>.CausalAttentionMask(n * heads, length);

        for (int l = 0; l < _queryLayers.Count; l++)
        {
            x = Engine.TensorAdd(x, CausalSelfAttention(x, n, length, l, mask));
            if (FfnStart + l * 2 + 1 < Layers.Count)
            {
                x = Engine.TensorAdd(x, FeedForward(x, l));
            }
        }

        return x;
    }

    /// <summary>Multi-head causal self-attention of [n * length, d] states, returning the projected update.</summary>
    private Tensor<T> CausalSelfAttention(Tensor<T> x, int n, int length, int layerIdx, Tensor<T> mask)
    {
        int d = _options.EmbeddingDimension;
        int heads = NumHeads;
        int headDim = d / heads;

        Tensor<T> SplitHeads(Tensor<T> t) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(t, new[] { n, length, heads, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { n * heads, length, headDim });

        var query = SplitHeads(_queryLayers[layerIdx].Forward(x));
        var key = SplitHeads(_keyLayers[layerIdx].Forward(x));
        var value = SplitHeads(_valueLayers[layerIdx].Forward(x));

        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(headDim)));
        var weights = Engine.TensorSoftmax(Engine.TensorAdd(scores, mask), 2);
        var attended = Engine.BatchMatMul(weights, value);
        var merged = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { n, heads, length, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { n * length, d });
        return Engine.Reshape(_outProjLayers[layerIdx].Forward(merged), new[] { n * length, d });
    }

    /// <summary>Position-wise FFN (the two layers of block <paramref name="layerIdx"/> in Layers) with residual dropout.</summary>
    private Tensor<T> FeedForward(Tensor<T> x, int layerIdx)
    {
        int first = FfnStart + layerIdx * 2;
        var ffnOut = Layers[first + 1].Forward(Layers[first].Forward(x));
        if (layerIdx < _ffnDropouts.Count)
        {
            _ffnDropouts[layerIdx].SetTrainingMode(IsTrainingMode);
            ffnOut = _ffnDropouts[layerIdx].Forward(ffnOut);
        }

        return Engine.Reshape(ffnOut, x.Shape.ToArray());
    }

    #endregion

    #region Sampling

    /// <summary>
    /// One token per row of [n, k] logits, drawn from softmax(logits / temperature) by the Gumbel-max trick.
    /// </summary>
    private int[] SampleTokens(Tensor<T> logits)
    {
        // Drawn in double: in a narrow T (Half, BFloat16) the uniform draws round to 0 or 1 and the Gumbel noise
        // becomes infinite.
        var scaled = Engine.TensorDivideScalar(logits.Cast<double>(), Math.Max(_options.Temperature, 0.01));
        var perturbed = Engine.TensorAdd(scaled, SyntheticTensorOps<double>.GumbelNoise(logits.Shape.ToArray(), _random));
        return Engine.TensorArgMax(perturbed, 1).ToArray();
    }

    #endregion

}
