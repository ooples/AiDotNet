using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// REaLTabFormer generator using GPT-2 style autoregressive transformer for synthetic
/// tabular data generation by treating columns as a sequence of tokens.
/// </summary>
/// <remarks>
/// <para>
/// REaLTabFormer architecture:
/// - <b>Tokenization</b>: Continuous values are binned; categoricals are integer-encoded
/// - <b>Embedding</b>: Token embeddings + positional encodings for each column position
/// - <b>Transformer</b>: Causal self-attention (each column can only see previous columns)
/// - <b>Output</b>: Per-column classification heads predict the token for each column
/// - <b>Training</b>: Cross-entropy loss on next-column prediction (teacher forcing)
/// - <b>Generation</b>: Autoregressive sampling left-to-right with temperature
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> REaLTabFormer generates data like writing a sentence word by word:
///
/// <code>
/// Training: [Col1=A, Col2=B, Col3=C] -> learn P(Col2|Col1), P(Col3|Col1,Col2)
/// Generate: Sample Col1 -> Sample Col2|Col1 -> Sample Col3|Col1,Col2 -> done!
/// </code>
///
/// If you provide custom layers in the architecture, those will be used directly
/// for the FFN blocks. If not, the network creates the standard REaLTabFormer
/// architecture based on the original research paper specifications.
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 128,
///     outputSize: 128
/// );
/// var options = new REaLTabFormerOptions&lt;double&gt;
/// {
///     NumLayers = 4,
///     NumHeads = 4,
///     EmbeddingDimension = 128,
///     Epochs = 100
/// };
/// var generator = new REaLTabFormerGenerator&lt;double&gt;(architecture, options);
/// generator.Fit(data, columns, epochs: 100);
/// var synthetic = generator.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "REaLTabFormer" (Solatorio and Dupriez, 2023)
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
[ResearchPaper("REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers",
    "https://arxiv.org/abs/2302.02041",
    Year = 2023,
    Authors = "Aivin V. Solatorio, Olivier Dupriez")]
public partial class REaLTabFormerGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    private readonly REaLTabFormerOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private List<ColumnMetadata> _columns = new();
    private Random _random;

    // Transformer layers (auxiliary, Q/K/V/Out projections + FFN per layer)
    private readonly List<FullyConnectedLayer<T>> _attentionQueryLayers = new();
    private readonly List<FullyConnectedLayer<T>> _attentionKeyLayers = new();
    private readonly List<FullyConnectedLayer<T>> _attentionValueLayers = new();
    private readonly List<FullyConnectedLayer<T>> _attentionOutputLayers = new();
    private readonly List<FullyConnectedLayer<T>> _ffnLayer1s = new();
    private readonly List<FullyConnectedLayer<T>> _ffnLayer2s = new();

    // Residual dropout, one per transformer block, driven by REaLTabFormerOptions.DropoutRate.
    // Parameterless, so it stays out of the Layers list that the FFN pairs are indexed from.
    private readonly List<DropoutLayer<T>> _ffnDropouts = new();

    // Per-column output heads (auxiliary, depend on data columns)
    private readonly List<FullyConnectedLayer<T>> _outputHeads = new();
    private readonly List<int> _vocabSizes = new();

    // Column tokenization. A column with at most NumBins distinct training values (every categorical column, and
    // numerical ones such as small integer counts) gets one token per observed value (_tokenValues, decoded exactly,
    // as REaLTabFormer reproduces observed values); a wider numerical column gets NumBins quantile bins (_binEdges,
    // decoded to the bin centre). Exactly one of the two arrays of a column is non-empty.
    private readonly List<double[]> _binEdges = new();
    private readonly List<double[]> _tokenValues = new();
    private int _seqLength; // Number of columns
    private int _embDim;

    // Token ids are global: 0 is the beginning-of-row token and token k of column c is 1 + _vocabOffsets[c] + k.
    private readonly List<int> _vocabOffsets = new();
    private int _totalVocab;

    // Learned token and position embeddings (GPT-2's wte / wpe), applied to one-hot ids.
    private EmbeddingLayer<T>? _tokenEmbedding;
    private EmbeddingLayer<T>? _positionEmbedding;

    // Whether custom layers are being used
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the REaLTabFormer-specific options.
    /// </summary>
    public new REaLTabFormerOptions<T> Options => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get; private set; }

    /// <summary>
    /// Initializes a new REaLTabFormer generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">REaLTabFormer-specific options.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    public REaLTabFormerGenerator()
        : this(new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, inputSize: 128, outputSize: 128))
    {
    }

    public REaLTabFormerGenerator(NeuralNetworkArchitecture<T> architecture,
        REaLTabFormerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new REaLTabFormerOptions<T>()).MaxGradNorm)
    {
        _options = options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate
            });
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
        _embDim = _options.EmbeddingDimension;

        InitializeLayers();
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the layers of the REaLTabFormer network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the transformer network:
    /// - If you provided custom layers in the architecture, those are used for the FFN blocks
    /// - Otherwise, it creates the standard causal transformer architecture
    ///
    /// The attention layers and per-column output heads are always created internally.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _usingCustomLayers = true;
        }
        else
        {
            // Create default FFN layers for the transformer (stored in Layers)
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;
            var relu = new ReLUActivation<T>() as IActivationFunction<T>;
            int d = _embDim;

            for (int l = 0; l < _options.NumLayers; l++)
            {
                Layers.Add(new FullyConnectedLayer<T>(_options.FeedForwardDimension, relu));
                Layers.Add(new FullyConnectedLayer<T>(d, identity));
            }
            _usingCustomLayers = false;
        }
    }

    /// <summary>
    /// Builds the transformer attention layers (auxiliary, not user-overridable).
    /// </summary>
    private void BuildTransformerAttention()
    {
        _attentionQueryLayers.Clear();
        _attentionKeyLayers.Clear();
        _attentionValueLayers.Clear();
        _attentionOutputLayers.Clear();
        _ffnLayer1s.Clear();
        _ffnLayer2s.Clear();
        _ffnDropouts.Clear();

        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        var relu = new ReLUActivation<T>() as IActivationFunction<T>;
        int d = _embDim;

        for (int l = 0; l < _options.NumLayers; l++)
        {
            _attentionQueryLayers.Add(new FullyConnectedLayer<T>(d, identity));
            _attentionKeyLayers.Add(new FullyConnectedLayer<T>(d, identity));
            _attentionValueLayers.Add(new FullyConnectedLayer<T>(d, identity));
            _attentionOutputLayers.Add(new FullyConnectedLayer<T>(d, identity));

            // FFN layers reference the Layers list for user-overridable layers
            if (!_usingCustomLayers && Layers.Count >= (l + 1) * 2)
            {
                _ffnLayer1s.Add((FullyConnectedLayer<T>)Layers[l * 2]);
                _ffnLayer2s.Add((FullyConnectedLayer<T>)Layers[l * 2 + 1]);
            }
            else
            {
                _ffnLayer1s.Add(new FullyConnectedLayer<T>(_options.FeedForwardDimension, relu));
                _ffnLayer2s.Add(new FullyConnectedLayer<T>(d, identity));
            }

            _ffnDropouts.Add(new DropoutLayer<T>(_options.DropoutRate));
        }
    }

    /// <summary>
    /// Builds per-column output heads (auxiliary, depend on data columns and vocab sizes).
    /// </summary>
    private void BuildOutputHeads()
    {
        _outputHeads.Clear();
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;

        for (int col = 0; col < _seqLength; col++)
        {
            _outputHeads.Add(new FullyConnectedLayer<T>(_vocabSizes[col], identity));
        }
    }

    /// <summary>
    /// Builds the learned token and position embeddings (GPT-2's wte / wpe): tables looked up by id, so no
    /// vocabulary-wide one-hot input is ever materialized.
    /// </summary>
    private void BuildEmbeddings()
    {
        _tokenEmbedding = new EmbeddingLayer<T>(_totalVocab, _embDim);
        _positionEmbedding = new EmbeddingLayer<T>(_seqLength, _embDim);
    }

    /// <summary>
    /// The trainable layers this generator owns outside <see cref="NeuralNetworkBase{T}.Layers"/>: embeddings,
    /// attention projections, feed-forward pairs not held in Layers, and the per-column heads.
    /// </summary>
    private IEnumerable<LayerBase<T>> AuxiliaryParameterLayers()
    {
        // A list, not an iterator: these layers are independent owners of parameters, not a sequential stack, and the
        // port-contract analyzer reads consecutive yields as one.
        var layers = new List<LayerBase<T>>();
        if (_tokenEmbedding is not null) layers.Add(_tokenEmbedding);
        if (_positionEmbedding is not null) layers.Add(_positionEmbedding);
        for (int l = 0; l < _attentionQueryLayers.Count; l++)
        {
            layers.Add(_attentionQueryLayers[l]);
            layers.Add(_attentionKeyLayers[l]);
            layers.Add(_attentionValueLayers[l]);
            layers.Add(_attentionOutputLayers[l]);
            if (l < _ffnLayer1s.Count && !ContainsReference(Layers, _ffnLayer1s[l])) layers.Add(_ffnLayer1s[l]);
            if (l < _ffnLayer2s.Count && !ContainsReference(Layers, _ffnLayer2s[l])) layers.Add(_ffnLayer2s[l]);
        }

        layers.AddRange(_outputHeads);
        return layers;
    }

    private static bool ContainsReference(IEnumerable<ILayer<T>> layers, ILayer<T> candidate)
    {
        foreach (var layer in layers)
        {
            if (ReferenceEquals(layer, candidate)) return true;
        }

        return false;
    }

    /// <summary>Folds the fitted embeddings, attention projections and heads into the flat parameter API.</summary>
    protected override IEnumerable<LayerBase<T>?> GetExtraTrainableLayers()
    {
        foreach (var layer in base.GetExtraTrainableLayers()) yield return layer;
        foreach (var layer in AuxiliaryParameterLayers()) yield return layer;
    }

    /// <summary>Disposes and forgets every auxiliary layer (and dropout block) this generator owns.</summary>
    private void ReleaseAuxiliaryLayers()
    {
        foreach (var layer in AuxiliaryParameterLayers().ToList())
        {
            if (layer is IDisposable disposable) AiDotNet.Helpers.DisposeOnceGuard.TryDispose(disposable);
        }

        foreach (var dropout in _ffnDropouts)
        {
            if (dropout is IDisposable disposable) AiDotNet.Helpers.DisposeOnceGuard.TryDispose(disposable);
        }

        _tokenEmbedding = null;
        _positionEmbedding = null;
        _attentionQueryLayers.Clear();
        _attentionKeyLayers.Clear();
        _attentionValueLayers.Clear();
        _attentionOutputLayers.Clear();
        _ffnLayer1s.Clear();
        _ffnLayer2s.Clear();
        _ffnDropouts.Clear();
        _outputHeads.Clear();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (disposing) ReleaseAuxiliaryLayers();
        base.Dispose(disposing);
    }

    /// <summary>Rebuilds the default feed-forward pairs held in <see cref="NeuralNetworkBase{T}.Layers"/>.</summary>
    private void RebuildFeedForwardLayers()
    {
        // The previous fit's pairs register their weights with the engine; release them before replacing them.
        foreach (var layer in Layers)
        {
            if (layer is IDisposable disposable) AiDotNet.Helpers.DisposeOnceGuard.TryDispose(disposable);
        }

        Layers.Clear();
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        var relu = new ReLUActivation<T>() as IActivationFunction<T>;
        for (int l = 0; l < _options.NumLayers; l++)
        {
            Layers.Add(new FullyConnectedLayer<T>(_options.FeedForwardDimension, relu));
            Layers.Add(new FullyConnectedLayer<T>(_embDim, identity));
        }
    }

    /// <summary>
    /// Runs <paramref name="build"/> with a layer-seed sequence derived from <see cref="REaLTabFormerOptions{T}"/>'s
    /// Seed (when set), so two generators with the same Seed build identical weights; otherwise with the model's own
    /// construction sequence.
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

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    /// <remarks>
    /// Trains the causal transformer by teacher forcing, as REaLTabFormer trains its GPT-2 model: each row is the
    /// token sequence [BOS, x_0, ..., x_{C-1}], the state at position c (which has seen BOS and columns 0..c-1 only)
    /// predicts column c through that column's head, and the loss is the mean next-token cross entropy over every
    /// column of every row in the batch.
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

        // From here on the previous model is being replaced: a refit that fails part-way must not leave Generate
        // sampling an untrained or half-trained network.
        IsFitted = false;

        // Cloned with the fitted statistics (Min/Max decode Discrete columns).
        _columns = SyntheticTabularGeneratorBase<T>.PrepareColumns(data, columns);
        _seqLength = columns.Count;

        // A fixed Seed restarts the sampling stream, so every Fit with the same Seed trains and samples identically.
        if (_options.Seed.HasValue)
        {
            _random = RandomHelper.CreateSeededRandom(_options.Seed.Value);
        }

        // Step 1: Tokenize data
        PrepareTokenization(data);
        int[] tokens = TokenizeData(data);

        // Step 2: Build the embeddings, transformer blocks and output heads for this table.
        ReleaseAuxiliaryLayers();
        BuildSeeded("REaLTabFormer.Network", () =>
        {
            if (!_usingCustomLayers) RebuildFeedForwardLayers();
            BuildTransformerAttention();
            BuildEmbeddings();
            BuildOutputHeads();
        });
        InvalidateParameterCountCache();
        _optimizer.Reset();

        // Step 3: Teacher-forced next-token training over shuffled mini-batches.
        int rows = data.Rows;
        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, rows));
        var order = Enumerable.Range(0, rows).ToArray();
        var layers = TrainableLayers();

        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochCount; epoch++)
            {
                for (int i = rows - 1; i > 0; i--)
                {
                    int j = _random.Next(i + 1);
                    (order[i], order[j]) = (order[j], order[i]);
                }

                for (int start = 0; start < rows; start += batchSize)
                {
                    int count = Math.Min(batchSize, rows - start);
                    var batch = new int[count * _seqLength];
                    for (int r = 0; r < count; r++)
                    {
                        Array.Copy(tokens, order[start + r] * _seqLength, batch, r * _seqLength, _seqLength);
                    }

                    TrainBatch(batch, count, layers);
                }
            }
        }
        finally
        {
            SetTrainingMode(false);
        }

        IsFitted = true;
    }

    /// <inheritdoc />
    public async Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null,
        CancellationToken cancellationToken = default)
    {
        int epochCount = epochs ?? _options.Epochs;
        await Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            Fit(data, columns, epochCount);
        }, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Autoregressive sampling: column c is drawn from its head applied to the state at position c, which has seen
    /// BOS and the columns already sampled for that row, with the configured temperature.
    /// </remarks>
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _outputHeads.Count == 0 || _tokenEmbedding is null)
        {
            throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");
        }

        if (numSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");

        int columnCount = _seqLength;
        int d = _embDim;
        var tokens = new int[numSamples * columnCount];
        int blockRows = GenerationBlockRows();
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            for (int start = 0; start < numSamples; start += blockRows)
            {
                int n = Math.Min(blockRows, numSamples - start);
                for (int col = 0; col < columnCount; col++)
                {
                    int length = col + 1;
                    var ids = InputIds(tokens, start, n, length);
                    var hidden = Engine.Reshape(HiddenStates(ids, n, length), new[] { n, length, d });
                    var state = Engine.Reshape(Engine.TensorSlice(hidden, new[] { 0, col, 0 }, new[] { n, 1, d }), new[] { n, d });
                    int[] sampled = SampleTokens(_outputHeads[col].Forward(state));
                    for (int r = 0; r < n; r++)
                    {
                        tokens[(start + r) * columnCount + col] = sampled[r];
                    }
                }
            }
        }

        // Discrete columns: integers inside the training range.
        return SyntheticTensorOps<T>.RoundAndClipDiscreteColumns(Detokenize(tokens, numSamples), _columns);
    }

    /// <summary>
    /// Rows sampled per block, bounded by the per-row workspace of the longest prefix (the [heads, C, C] attention
    /// scores, the [C, max(d, ffn)] hidden states and the widest head's logits), not by row count alone.
    /// </summary>
    private int GenerationBlockRows()
    {
        const long elementBudget = 1L << 24;
        long perRow = Math.Max((long)NumHeads * _seqLength * _seqLength,
            (long)_seqLength * Math.Max(_embDim, _options.FeedForwardDimension));
        foreach (int vocab in _vocabSizes) perRow = Math.Max(perRow, vocab);
        long rows = elementBudget / Math.Max(1L, perRow);
        return (int)Math.Max(1L, Math.Min(SyntheticTensorOps<T>.GenerationBlockRows, rows));
    }

    #endregion

    #region Tokenization

    private void PrepareTokenization(Matrix<T> data)
    {
        _binEdges.Clear();
        _tokenValues.Clear();
        _vocabSizes.Clear();
        _vocabOffsets.Clear();
        int offset = 0;
        int numBins = Math.Max(1, _options.NumBins);

        for (int col = 0; col < _seqLength; col++)
        {
            double[] values = ColumnValues(data, col).Where(v => !double.IsNaN(v)).ToArray();
            Array.Sort(values);
            double[] distinct = values.Distinct().ToArray();

            if (_columns[col].IsCategorical || distinct.Length <= numBins)
            {
                // One token per observed value (a column with no finite value gets the single token 0).
                var levels = distinct.Length > 0 ? distinct : new[] { 0.0 };
                _tokenValues.Add(levels);
                _binEdges.Add(Array.Empty<double>());
                _vocabSizes.Add(levels.Length);
            }
            else
            {
                // Quantile bins.
                var edges = new double[numBins + 1];
                edges[0] = values[0] - 1e-6;
                edges[numBins] = values[^1] + 1e-6;
                for (int b = 1; b < numBins; b++)
                {
                    int idx = (int)((long)b * values.Length / numBins);
                    edges[b] = values[Math.Min(idx, values.Length - 1)];
                }

                _tokenValues.Add(Array.Empty<double>());
                _binEdges.Add(edges);
                _vocabSizes.Add(numBins);
            }

            _vocabOffsets.Add(offset);
            offset += _vocabSizes[col];
        }

        _totalVocab = 1 + offset;
    }

    private static double[] ColumnValues(Matrix<T> data, int col)
        => Tensor<T>.FromVector(data.GetColumn(col)).Cast<double>().ToArray();

    /// <summary>The per-column token of every cell, row-major [rows, columns].</summary>
    private int[] TokenizeData(Matrix<T> data)
    {
        int rows = data.Rows;
        var tokens = new int[rows * _seqLength];
        for (int col = 0; col < _seqLength; col++)
        {
            double[] values = ColumnValues(data, col);
            for (int i = 0; i < rows; i++)
            {
                tokens[i * _seqLength + col] = Tokenize(col, values[i]);
            }
        }

        return tokens;
    }

    private int Tokenize(int col, double value)
    {
        if (double.IsNaN(value)) return 0;
        var levels = _tokenValues[col];
        if (levels.Length > 0)
        {
            // The observed value's own token; an unseen value takes the nearest one.
            int index = Array.BinarySearch(levels, value);
            if (index >= 0) return index;
            int above = ~index;
            if (above == 0) return 0;
            if (above >= levels.Length) return levels.Length - 1;
            return value - levels[above - 1] <= levels[above] - value ? above - 1 : above;
        }

        var edges = _binEdges[col];
        int token = 0;
        for (int b = 1; b < edges.Length; b++)
        {
            if (value >= edges[b]) token = b;
            else break;
        }

        return Math.Min(token, _vocabSizes[col] - 1);
    }

    private double DetokenizeValue(int col, int token)
    {
        token = Math.Max(0, Math.Min(token, _vocabSizes[col] - 1));
        var levels = _tokenValues[col];
        if (levels.Length > 0) return levels[token];

        // Bin centre
        var edges = _binEdges[col];
        return token + 1 < edges.Length ? (edges[token] + edges[token + 1]) / 2.0 : edges[^1];
    }

    private Matrix<T> Detokenize(int[] tokens, int rows)
    {
        var columns = new Tensor<T>[_seqLength];
        for (int col = 0; col < _seqLength; col++)
        {
            var values = new double[rows];
            for (int r = 0; r < rows; r++)
            {
                values[r] = DetokenizeValue(col, tokens[r * _seqLength + col]);
            }

            columns[col] = new Tensor<double>(values, new[] { rows, 1 }).Cast<T>();
        }

        return (columns.Length == 1 ? columns[0] : Engine.TensorConcatenate(columns, 1)).ToMatrix();
    }

    /// <summary>
    /// The [n, length] global input ids of rows start..start+n-1: BOS at position 0 and, at position p, the token of
    /// column p - 1. Position c therefore carries only the columns before c.
    /// </summary>
    private Tensor<int> InputIds(int[] tokens, int start, int n, int length)
    {
        var ids = new int[n * length];
        for (int r = 0; r < n; r++)
        {
            int row = (start + r) * _seqLength;
            for (int p = 1; p < length; p++)
            {
                ids[r * length + p] = 1 + _vocabOffsets[p - 1] + tokens[row + p - 1];
            }
        }

        return new Tensor<int>(ids, new[] { n, length });
    }

    #endregion

    #region Forward Pass

    private int NumHeads => _options.NumHeads > 0 && _embDim % _options.NumHeads == 0 ? _options.NumHeads : 1;

    /// <summary>
    /// The causal transformer over [n, length] input ids: learned token + position embeddings, then per block
    /// x += Attn(x) and x += Dropout(FFN(x)). Returns the [n * length, d] states, row r * length + p for position p.
    /// </summary>
    private Tensor<T> HiddenStates(Tensor<int> ids, int n, int length)
    {
        int d = _embDim;
        var tokenEmbedding = _tokenEmbedding ?? throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");
        var positionEmbedding = _positionEmbedding ?? throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");

        // Row gathers from the embedding tables (tape-tracked: the gradient scatters back into the looked-up rows).
        var tokenRows = Engine.TensorEmbeddingLookup<T, int>(
            tokenEmbedding.GetMaterializedEmbeddingTable(), ids.Reshape(new[] { n * length }));
        var positionRows = Engine.TensorEmbeddingLookup<T, int>(
            positionEmbedding.GetMaterializedEmbeddingTable(),
            new Tensor<int>(Enumerable.Range(0, length).ToArray(), new[] { length }));
        var x = Engine.TensorAdd(
            Engine.Reshape(tokenRows, new[] { n * length, d }),
            Engine.TensorTile(Engine.Reshape(positionRows, new[] { length, d }), new[] { n, 1 }));

        // Additive causal mask: position i never attends to a later position j.
        int heads = NumHeads;
        var future = Engine.TensorGreaterThan(
            Engine.TensorSubtract(
                Engine.Reshape(Engine.TensorArange<int>(0, length, 1), new[] { 1, length }),
                Engine.Reshape(Engine.TensorArange<int>(0, length, 1), new[] { length, 1 })),
            0).Cast<T>();
        // Selected, not multiplied: in Half the blocked value is -infinity and 0 * -infinity would be NaN.
        var additive = Engine.TensorWhere(
            future, Engine.TensorFullLike(future, NumOps.FromDouble(-1e9)), Engine.TensorZerosLike(future));
        var mask = Engine.TensorBroadcastTo(
            Engine.Reshape(additive, new[] { 1, length, length }),
            new[] { n * heads, length, length }).Contiguous();

        for (int l = 0; l < _options.NumLayers; l++)
        {
            x = Engine.TensorAdd(x, CausalSelfAttention(x, n, length, l, mask));
            x = Engine.TensorAdd(x, FeedForward(x, l));
        }

        return x;
    }

    /// <summary>Multi-head causal self-attention of [n * length, d] states, returning the projected [n * length, d] update.</summary>
    private Tensor<T> CausalSelfAttention(Tensor<T> x, int n, int length, int layerIdx, Tensor<T> mask)
    {
        int d = _embDim;
        int heads = NumHeads;
        int headDim = d / heads;

        Tensor<T> SplitHeads(Tensor<T> t) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(t, new[] { n, length, heads, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { n * heads, length, headDim });

        var query = SplitHeads(_attentionQueryLayers[layerIdx].Forward(x));
        var key = SplitHeads(_attentionKeyLayers[layerIdx].Forward(x));
        var value = SplitHeads(_attentionValueLayers[layerIdx].Forward(x));

        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(headDim)));
        var weights = Engine.TensorSoftmax(Engine.TensorAdd(scores, mask), 2);
        var attended = Engine.BatchMatMul(weights, value);   // [n * heads, length, headDim]
        var merged = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { n, heads, length, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { n * length, d });
        return Engine.Reshape(_attentionOutputLayers[layerIdx].Forward(merged), new[] { n * length, d });
    }

    /// <summary>Position-wise feed-forward of [n * length, d] states, with the block's residual dropout.</summary>
    private Tensor<T> FeedForward(Tensor<T> x, int layerIdx)
    {
        var ffnOut = _ffnLayer2s[layerIdx].Forward(_ffnLayer1s[layerIdx].Forward(x));
        if (layerIdx < _ffnDropouts.Count)
        {
            _ffnDropouts[layerIdx].SetTrainingMode(IsTrainingMode);
            ffnOut = _ffnDropouts[layerIdx].Forward(ffnOut);
        }

        return Engine.Reshape(ffnOut, x.Shape.ToArray());
    }

    #endregion

    #region Training

    private List<ILayer<T>> TrainableLayers()
    {
        var layers = new List<ILayer<T>>();
        if (_tokenEmbedding is not null) layers.Add(_tokenEmbedding);
        if (_positionEmbedding is not null) layers.Add(_positionEmbedding);
        for (int l = 0; l < _attentionQueryLayers.Count; l++)
        {
            layers.Add(_attentionQueryLayers[l]);
            layers.Add(_attentionKeyLayers[l]);
            layers.Add(_attentionValueLayers[l]);
            layers.Add(_attentionOutputLayers[l]);
            layers.Add(_ffnLayer1s[l]);
            layers.Add(_ffnLayer2s[l]);
        }

        layers.AddRange(_outputHeads);
        return layers;
    }

    /// <summary>One optimizer step on the mean next-token cross entropy of a [count, columns] batch of tokens.</summary>
    private void TrainBatch(int[] batch, int count, List<ILayer<T>> layers)
    {
        int columnCount = _seqLength;
        var ids = InputIds(batch, 0, count, columnCount);
        var targets = new Tensor<T>[columnCount];
        for (int col = 0; col < columnCount; col++)
        {
            var target = new int[count];
            for (int r = 0; r < count; r++) target[r] = batch[r * columnCount + col];
            targets[col] = Engine.TensorOneHot<T>(new Tensor<int>(target, new[] { count }), _vocabSizes[col]);
        }

        LastLoss = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
            () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(layers),
            () => NextTokenCrossEntropy(ids, targets, count),
            _optimizer,
            modelGradientClip: _options.MaxGradNorm);
    }

    /// <summary>
    /// Mean over rows and columns of -log p(x_c | BOS, x_0..x_{c-1}): column c's head on the state at position c.
    /// </summary>
    private Tensor<T> NextTokenCrossEntropy(Tensor<int> ids, Tensor<T>[] targets, int count)
    {
        int columnCount = _seqLength;
        int d = _embDim;
        var hidden = Engine.Reshape(HiddenStates(ids, count, columnCount), new[] { count, columnCount, d });
        Tensor<T>? total = null;
        for (int col = 0; col < columnCount; col++)
        {
            var state = Engine.Reshape(Engine.TensorSlice(hidden, new[] { 0, col, 0 }, new[] { count, 1, d }), new[] { count, d });
            var logProbabilities = Engine.TensorLogSoftmax(_outputHeads[col].Forward(state), 1);
            var logLikelihood = Engine.ReduceSum(Engine.TensorMultiply(targets[col], logProbabilities), new[] { 0, 1 }, keepDims: false);
            total = total is null ? logLikelihood : Engine.TensorAdd(total, logLikelihood);
        }

        var sum = total ?? throw new InvalidOperationException("REaLTabFormer has no columns to train.");
        return Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(-1.0 / ((double)count * columnCount)));
    }

    #endregion

    #region Sampling

    /// <summary>
    /// One token per row of [n, vocab] logits, drawn from softmax(logits / temperature) by the Gumbel-max trick
    /// (argmax of logits / temperature + Gumbel noise is an exact categorical draw).
    /// </summary>
    private int[] SampleTokens(Tensor<T> logits)
    {
        // Drawn in double: in a narrow T (Half, BFloat16) the uniform draws round to 0 or 1 and the Gumbel noise
        // becomes infinite.
        var scaled = Engine.TensorDivideScalar(logits.Cast<double>(), Math.Max(_options.Temperature, 1e-10));
        var perturbed = Engine.TensorAdd(scaled, SyntheticTensorOps<double>.GumbelNoise(logits.Shape.ToArray(), _random));
        return Engine.TensorArgMax(perturbed, 1).ToArray();
    }

    #endregion

    #region NeuralNetworkBase Required Overrides

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // For standard NN prediction, run through transformer layers
        var current = input;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        return current;
    }

    // UpdateParameters redistributed the vector across Layers, which the base already folds -- and
    // did it less safely: the length guard silently left the remaining layers untouched on a short
    // vector instead of failing. Removed under AIDN082.
    /// <inheritdoc />


    /// <inheritdoc />


    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        for (int i = 0; i < _columns.Count; i++)
        {
            importance[$"feature_{i}"] = NumOps.One;
        }
        return importance;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["generator_type"] = "REaLTabFormer",
                ["num_layers"] = _options.NumLayers,
                ["num_heads"] = _options.NumHeads,
                ["embedding_dimension"] = _embDim,
                ["feed_forward_dimension"] = _options.FeedForwardDimension,
                ["num_bins"] = _options.NumBins,
                ["temperature"] = _options.Temperature,
                ["is_fitted"] = IsFitted,
                ["sequence_length"] = _seqLength,
                ["using_custom_layers"] = _usingCustomLayers
            }
        };
    }

    #endregion


}
