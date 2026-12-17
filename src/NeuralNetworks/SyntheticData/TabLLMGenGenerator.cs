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
    public bool IsFitted { get; private set; }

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
        // inputSize/outputSize declare the raw tabular feature width the NN-Predict path operates on.
        // The FFN's first FullyConnectedLayer resolves its input dim from this at construction
        // (ResolveLazyLayerShapes), so PredictCore — which feeds the input straight into that FFN —
        // requires the fed width to equal inputSize. The prior default of 10 disagreed with the
        // standard 16-wide synthetic-tabular sample the generators are exercised with, so the first
        // FFN layer was sized [.,10] and threw "Matrix dimensions incompatible [1,16] x [10,256]" on
        // Predict/Clone/BatchConsistency. 16 matches that canonical width; callers that pass their own
        // architecture are unaffected.
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 16,
            outputSize: 16))
    {
    }

    public TabLLMGenGenerator(NeuralNetworkArchitecture<T> architecture,
        TabLLMGenOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabLLMGenOptions<T>()).MaxGradNorm)
    {
        _options = options;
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

            _ffnDropouts.Clear();
            for (int layer = 0; layer < _options.NumLayers; layer++)
            {
                Layers.Add(new FullyConnectedLayer<T>(ffnDim, gelu));
                Layers.Add(new FullyConnectedLayer<T>(embDim, identity));
                _ffnDropouts.Add(new DropoutLayer<T>(_options.DropoutRate));
            }
            _usingCustomLayers = false;
        }
    }

    /// <summary>
    /// Rebuilds the auxiliary transformer layers with actual vocabulary dimensions discovered during Fit().
    /// </summary>
    private void RebuildAuxiliaryLayers()
    {
        _queryLayers.Clear();
        _keyLayers.Clear();
        _valueLayers.Clear();
        _outProjLayers.Clear();

        int embDim = _options.EmbeddingDimension;
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;

        _tokenEmbedding = new FullyConnectedLayer<T>(embDim, identity);

        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            _queryLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
            _keyLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
            _valueLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
            _outProjLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
        }

        _outputHead = new FullyConnectedLayer<T>(_vocabSize, identity);

        // Rebuild default FFN layers if not using custom layers
        if (!_usingCustomLayers)
        {
            Layers.Clear();
            int ffnDim = _options.FeedForwardDimension;
            var gelu = new GELUActivation<T>() as IActivationFunction<T>;

            for (int layer = 0; layer < _options.NumLayers; layer++)
            {
                Layers.Add(new FullyConnectedLayer<T>(ffnDim, gelu));
                Layers.Add(new FullyConnectedLayer<T>(embDim, identity));
            }
        }
    }

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        _columns = new List<ColumnMetadata>(columns);

        // Build vocabulary and tokenization
        BuildTokenization(data, columns);

        // Build transformer layers with actual vocab dimensions
        BuildFromConstructionSequence(() => RebuildAuxiliaryLayers());

        // Tokenize all data
        var tokenizedData = TokenizeData(data, columns);

        // Next-token cross-entropy over the tokenized rows (TabLLM / GReaT: a causal language model of the row
        // serialization). The batch loop used to have an empty body, so Generate sampled from the initial weights.
        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, data.Rows));
        var layers = TrainableLayers();
        SetTrainingMode(false);
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            ForwardSequences(OneHot(tokenizedData, 0, Math.Min(batchSize, tokenizedData.Count), 0, _seqLength - 1));

        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochCount; epoch++)
            {
                for (int b = 0; b < tokenizedData.Count; b += batchSize)
                {
                    int count = Math.Min(batchSize, tokenizedData.Count - b);
                    TrainStep(layers, tokenizedData, b, count);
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
    public Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null,
        CancellationToken cancellationToken = default)
    {
        int epochCount = epochs ?? _options.Epochs;
        return Task.Run(() => Fit(data, columns, epochCount), cancellationToken);
    }

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (_outputHead is null)
        {
            throw new InvalidOperationException("Generator is not fitted. Call Fit() before Generate().");
        }

        var result = new Matrix<T>(numSamples, _columns.Count);

        for (int i = 0; i < numSamples; i++)
        {
            var row = GenerateRow();
            for (int j = 0; j < _columns.Count && j < row.Length; j++)
            {
                result[i, j] = row[j];
            }
        }

        return result;
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // The FFN layers process a single embedding position
        var current = input;
        for (int i = 0; i < Layers.Count; i += 2)
        {
            if (i + 1 < Layers.Count)
            {
                var ffn1Out = Layers[i].Forward(current);
                current = Layers[i + 1].Forward(ffn1Out);
            }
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
        _colVocabSizes.Clear();

        int numBins = _options.NumBins;
        int schemaTokens = _options.SchemaTokensPerColumn;

        _specialTokenOffset = 3; // START, END, MASK tokens
        int currentVocab = _specialTokenOffset;

        // Add schema token IDs (one set per column)
        currentVocab += columns.Count * schemaTokens;

        for (int c = 0; c < columns.Count; c++)
        {
            if (columns[c].IsNumerical)
            {
                // Compute bin edges for continuous columns
                var values = new List<double>();
                for (int r = 0; r < data.Rows; r++)
                {
                    values.Add(NumOps.ToDouble(data[r, c]));
                }
                values.Sort();

                var edges = new double[numBins + 1];
                for (int b = 0; b <= numBins; b++)
                {
                    int idx = (int)((long)b * (values.Count - 1) / numBins);
                    edges[b] = values[Math.Min(idx, values.Count - 1)];
                }
                _binEdges.Add(edges);
                _colVocabSizes.Add(numBins);
                currentVocab += numBins;
            }
            else
            {
                int numCats = Math.Max(2, columns[c].Categories.Count);
                _binEdges.Add(Array.Empty<double>());
                _colVocabSizes.Add(numCats);
                currentVocab += numCats;
            }
        }

        _vocabSize = currentVocab;
        _seqLength = columns.Count * (schemaTokens + 1);
    }

    private List<int[]> TokenizeData(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        var tokenized = new List<int[]>();
        int schemaTokens = _options.SchemaTokensPerColumn;

        for (int r = 0; r < data.Rows; r++)
        {
            var tokens = new int[_seqLength];
            int pos = 0;
            int valueTokenBase = _specialTokenOffset + columns.Count * schemaTokens;

            for (int c = 0; c < columns.Count; c++)
            {
                int schemaBase = _specialTokenOffset + c * schemaTokens;
                for (int s = 0; s < schemaTokens && pos < _seqLength; s++)
                {
                    tokens[pos++] = schemaBase + s;
                }

                if (pos < _seqLength)
                {
                    double val = NumOps.ToDouble(data[r, c]);

                    if (columns[c].IsNumerical && c < _binEdges.Count && _binEdges[c].Length > 0)
                    {
                        int bin = FindBin(val, _binEdges[c]);
                        tokens[pos++] = valueTokenBase + bin;
                    }
                    else
                    {
                        int catIdx = Math.Min(Math.Max((int)Math.Round(val), 0), _colVocabSizes[c] - 1);
                        tokens[pos++] = valueTokenBase + catIdx;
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

    private double DetokenizeValue(int token, int colIdx)
    {
        if (colIdx < _binEdges.Count && _binEdges[colIdx].Length > 0)
        {
            int numBins = _colVocabSizes[colIdx];
            int bin = Math.Min(Math.Max(token, 0), numBins - 1);
            if (bin < _binEdges[colIdx].Length - 1)
            {
                return (_binEdges[colIdx][bin] + _binEdges[colIdx][bin + 1]) / 2.0;
            }
            return _binEdges[colIdx][^1];
        }

        return Math.Min(Math.Max(token, 0), _colVocabSizes[colIdx] - 1);
    }

    #endregion

    #region Training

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

    /// <summary>
    /// One optimizer step on rows [first, first + count): the inputs are tokens 0 .. L-2 and the targets tokens
    /// 1 .. L-1, and the loss is the mean cross-entropy -log p(next token) over every position.
    /// </summary>
    private void TrainStep(IReadOnlyList<ILayer<T>> layers, List<int[]> tokenized, int first, int count)
    {
        int positions = _seqLength - 1;
        if (positions < 1) return;
        var engine = Engine;
        var packed = engine.TensorConcatenate(new[]
        {
            OneHot(tokenized, first, count, 0, positions),
            OneHot(tokenized, first, count, 1, positions),
        }, 2);
        var trainable = Training.TapeTrainingStep<T>.CollectParameters(layers);
        if (trainable.Count == 0) return;
        int vocab = _vocabSize;
        LastLoss = Training.FusedTrainingStep<T>.Step(
            this, layers.OfType<ITrainableLayer<T>>().ToList(), packed, packed,
            forward: step =>
            {
                var logits = ForwardSequences(engine.TensorNarrow(step, 2, 0, vocab));
                var targets = engine.TensorNarrow(step, 2, vocab, vocab);
                var logProbabilities = engine.TensorLogSoftmax(logits, axis: -1);
                return engine.TensorDivideScalar(
                    engine.TensorNegate(engine.TensorSum(engine.TensorMultiply(targets, logProbabilities))),
                    NumOps.FromDouble((double)count * positions));
            },
            computeLoss: (loss, _) => loss,
            optimizer: _optimizer,
            maxGradNorm: _options.MaxGradNorm,
            extraTensors: trainable);
    }

    /// <summary>One-hot tokens [count, length, vocab] of positions start .. start + length - 1 of the rows.</summary>
    private Tensor<T> OneHot(List<int[]> tokenized, int first, int count, int start, int length)
    {
        var values = new double[count * length * _vocabSize];
        for (int r = 0; r < count; r++)
        {
            var row = tokenized[first + r];
            for (int p = 0; p < length; p++)
            {
                int token = row[start + p];
                if (token >= 0 && token < _vocabSize) values[(r * length + p) * _vocabSize + token] = 1.0;
            }
        }

        return new Tensor<T>(new[] { count, length, _vocabSize }, new Vector<T>(ConversionsHelper.FromDoubles<T>(values)));
    }

    #endregion

    #region Generation

    private Vector<T> GenerateRow()
    {
        int schemaTokens = _options.SchemaTokensPerColumn;
        var values = new double[_columns.Count];
        var tokens = new List<int>();
        int valueTokenBase = _specialTokenOffset + _columns.Count * schemaTokens;

        for (int c = 0; c < _columns.Count; c++)
        {
            // The column's schema tokens, then its value sampled from the next-token distribution after them.
            int schemaBase = _specialTokenOffset + c * schemaTokens;
            for (int s = 0; s < schemaTokens; s++) tokens.Add(schemaBase + s);

            var logits = ForwardSequences(OneHot(new List<int[]> { tokens.ToArray() }, 0, 1, 0, tokens.Count));
            var lastLogits = Engine.Reshape(
                Engine.TensorNarrow(logits, 1, tokens.Count - 1, 1).Contiguous(), new[] { _vocabSize }).ToVector();
            int valueToken = SampleFromLogits(lastLogits, valueTokenBase, _colVocabSizes[c]);
            tokens.Add(valueToken);
            values[c] = DetokenizeValue(valueToken - valueTokenBase, c);

            valueTokenBase += _colVocabSizes[c];
        }

        return new Vector<T>(ConversionsHelper.FromDoubles<T>(values));
    }

    private int SampleFromLogits(Vector<T> logits, int tokenStart, int numTokens)
    {
        double temperature = Math.Max(0.01, _options.Temperature);

        double maxLogit = double.MinValue;
        for (int i = 0; i < numTokens && (tokenStart + i) < logits.Length; i++)
        {
            double v = NumOps.ToDouble(logits[tokenStart + i]) / temperature;
            if (v > maxLogit) maxLogit = v;
        }

        var probs = new double[numTokens];
        double sumExp = 0;
        for (int i = 0; i < numTokens && (tokenStart + i) < logits.Length; i++)
        {
            probs[i] = Math.Exp(NumOps.ToDouble(logits[tokenStart + i]) / temperature - maxLogit);
            sumExp += probs[i];
        }

        double u = _random.NextDouble() * sumExp;
        double cumSum = 0;
        for (int i = 0; i < numTokens; i++)
        {
            cumSum += probs[i];
            if (u <= cumSum) return tokenStart + i;
        }

        return tokenStart + numTokens - 1;
    }

    #endregion

    #region Transformer

    /// <summary>
    /// The causal transformer over one-hot token sequences [batch, length, vocab], returning next-token logits
    /// [batch, length, vocab]: token embedding, then per layer causal multi-head (NumHeads) self-attention with an
    /// output projection and residual, and the feed-forward block with dropout and residual; then the output head.
    /// All tensor operations, so the training step differentiates it.
    /// </summary>
    private Tensor<T> ForwardSequences(Tensor<T> oneHot)
    {
        if (_tokenEmbedding is null || _outputHead is null)
            throw new InvalidOperationException("Generator is not fitted. Call Fit() before Generate().");
        var engine = Engine;
        int batch = oneHot.Shape[0], length = oneHot.Shape[1];
        int embDim = _options.EmbeddingDimension;
        int rows = batch * length;
        var x = _tokenEmbedding.Forward(engine.Reshape(oneHot, new[] { rows, _vocabSize }));
        int heads = _options.NumHeads;
        if (heads < 1 || embDim % heads != 0)
            throw new InvalidOperationException(
                $"EmbeddingDimension ({embDim}) must be a positive multiple of NumHeads ({heads}).");
        int headDim = embDim / heads;
        var causalMask = engine.TensorBroadcastTo(CausalMask(length), new[] { batch * heads, length, length });
        T scale = NumOps.FromDouble(1.0 / Math.Sqrt(headDim));

        // [rows, D] -> [batch * heads, length, headDim]
        Tensor<T> SplitHeads(Tensor<T> t) => engine.Reshape(
            engine.TensorSwapAxes(engine.Reshape(t, new[] { batch, length, heads, headDim }), 1, 2).Contiguous(),
            new[] { batch * heads, length, headDim });

        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            var q = SplitHeads(_queryLayers[layer].Forward(x));
            var k = SplitHeads(_keyLayers[layer].Forward(x));
            var v = SplitHeads(_valueLayers[layer].Forward(x));
            var scores = engine.TensorAdd(
                engine.TensorMultiplyScalar(engine.TensorBatchMatMul(q, engine.TensorSwapAxes(k, 1, 2)), scale), causalMask);
            var perHead = engine.TensorBatchMatMul(engine.Softmax(scores, 2), v);       // [batch * heads, length, headDim]
            var context = engine.Reshape(
                engine.TensorSwapAxes(engine.Reshape(perHead, new[] { batch, heads, length, headDim }), 1, 2).Contiguous(),
                new[] { rows, embDim });
            var attended = engine.TensorAdd(_outProjLayers[layer].Forward(context), x);

            int ffn1 = layer * 2, ffn2 = layer * 2 + 1;
            if (ffn2 < Layers.Count)
            {
                var h = Layers[ffn2].Forward(Layers[ffn1].Forward(attended));
                if (layer < _ffnDropouts.Count)
                {
                    _ffnDropouts[layer].SetTrainingMode(IsTrainingMode);
                    h = _ffnDropouts[layer].Forward(h);
                }
                x = engine.TensorAdd(h, attended);
            }
            else
            {
                x = attended;
            }
        }

        return engine.Reshape(_outputHead.Forward(x), new[] { batch, length, _vocabSize });
    }

    /// <summary>[length, length] additive causal mask: 0 where key ≤ query, -1e9 above the diagonal.</summary>
    private static Tensor<T> CausalMask(int length)
    {
        var values = new double[length * length];
        for (int i = 0; i < length; i++)
            for (int j = i + 1; j < length; j++)
                values[i * length + j] = -1e9;
        return new Tensor<T>(new[] { length, length }, new Vector<T>(ConversionsHelper.FromDoubles<T>(values)));
    }

    #endregion

    #region Helpers

    private Vector<T> ComputeSoftmax(Vector<T> logits)
    {
        double maxVal = double.MinValue;
        for (int i = 0; i < logits.Length; i++)
        {
            double v = NumOps.ToDouble(logits[i]);
            if (v > maxVal) maxVal = v;
        }

        var result = new Vector<T>(logits.Length);
        double sumExp = 0;
        for (int i = 0; i < logits.Length; i++)
            sumExp += Math.Exp(NumOps.ToDouble(logits[i]) - maxVal);
        for (int i = 0; i < logits.Length; i++)
            result[i] = NumOps.FromDouble(Math.Exp(NumOps.ToDouble(logits[i]) - maxVal) / Math.Max(sumExp, 1e-10));

        return result;
    }

    /// <summary>
    /// Creates a vector of standard normal random values using Box-Muller transform.
    /// </summary>
    private Vector<T> CreateStandardNormalVector(int size)
        => SeededNoiseTensors.StandardNormalVector<T>(size, _random, guard: BoxMullerGuard.Floored);

    /// <summary>
    /// Sanitizes a gradient tensor by replacing NaN/Inf values with zero and applying gradient clipping.
    /// </summary>
    private static Tensor<T> SanitizeAndClipGradient(Tensor<T> grad, double maxNorm)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        double normSq = 0;
        for (int i = 0; i < grad.Length; i++)
        {
            double v = ops.ToDouble(grad[i]);
            if (double.IsNaN(v) || double.IsInfinity(v))
            {
                grad[i] = ops.Zero;
            }
            else
            {
                normSq += v * v;
            }
        }

        double norm = Math.Sqrt(normSq);
        if (norm > maxNorm)
        {
            double scale = maxNorm / norm;
            for (int i = 0; i < grad.Length; i++)
            {
                grad[i] = ops.FromDouble(ops.ToDouble(grad[i]) * scale);
            }
        }

        return grad;
    }

    private static Tensor<T> VectorToTensor(Vector<T> v) => Tensor<T>.FromVector(v);

    /// <summary>The first min(length, t.Length) values of <paramref name="t"/>, zero-padded to <paramref name="length"/>.</summary>
    private static Vector<T> TensorToVector(Tensor<T> t, int length)
    {
        int copyLen = Math.Min(length, t.Length);
        if (copyLen == 0)
            return new Vector<T>(length);
        var engine = AiDotNetEngine.Current;
        var flat = engine.Reshape(t, new[] { t.Length });
        var head = copyLen == t.Length ? flat : engine.TensorSlice(flat, new[] { 0 }, new[] { copyLen });
        if (copyLen < length)
            head = engine.TensorConcatenate(new[] { head, new Tensor<T>(new[] { length - copyLen }) }, 0);
        return head.ToVector();
    }

    /// <summary>
    /// Gets the current parameter vector from all layers.
    /// </summary>
    private Vector<T> GetParameterVector()
    {
        int totalParams = 0;
        foreach (var layer in Layers)
            totalParams += (int)layer.ParameterCount;

        var parameters = new Vector<T>(totalParams);
        int offset = 0;
        foreach (var layer in Layers)
        {
            var layerParams = layer.GetParameters();
            for (int i = 0; i < layerParams.Length; i++)
                parameters[offset + i] = layerParams[i];
            offset += (int)layer.ParameterCount;
        }
        return parameters;
    }

    #endregion

}
