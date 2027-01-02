using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TabTransformer-Gen generator that uses column-wise contextual embeddings and masked
/// prediction to generate realistic tabular data.
/// </summary>
/// <remarks>
/// <para>
/// TabTransformer-Gen treats each column as a "token" in a sequence:
///
/// <code>
///  Col1_embed ──┐
///  Col2_embed ──┼──► Multi-Head Self-Attention ──► Contextual Embeddings ──► Column Decoders
///  Col3_embed ──┤        (columns attend to         (each column embedding     (reconstruct
///  Col4_embed ──┘         each other)                is enriched by context)     column values)
/// </code>
///
/// <b>Training</b>: Mask random columns, predict their values from the unmasked context.
/// <b>Generation</b>: Start with all columns masked, then draw one column after another, in a random order, from what the
/// network predicts for it given the columns drawn before.
///
/// TabTransformer itself makes no rows. Masking and generation follow TabMT (Gulati and Roysdon 2023, arXiv 2312.06089,
/// Sec. 3): a different share of the columns is hidden in every row, so the network has learned each number of known
/// columns it meets while a row is filled in.
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Full forward/backward/update lifecycle
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of this like a crossword puzzle:
/// - Each column is a clue that helps fill in other columns
/// - During training, we hide some columns and learn to fill them in
/// - During generation, we start with an empty puzzle and fill in one column at a time,
///   using already-filled columns as context for the remaining ones
///
/// If you provide custom layers in the architecture, those will be used for the
/// feed-forward network blocks. If not, the network creates standard TabTransformer
/// layers based on the original paper specifications.
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 10,
///     outputSize: 10
/// );
/// var options = new TabTransformerGenOptions&lt;double&gt;
/// {
///     NumLayers = 6,
///     NumHeads = 8,
///     EmbeddingDimension = 32,
///     Epochs = 100
/// };
/// var gen = new TabTransformerGenGenerator&lt;double&gt;(architecture, options);
/// gen.Fit(data, columns, epochs: 100);
/// var synthetic = gen.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "TabTransformer: Tabular Data Modeling Using Contextual Embeddings"
/// (Huang et al., 2020) — adapted for generation with masked prediction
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
[ResearchPaper("TabTransformer: Tabular Data Modeling Using Contextual Embeddings",
    "https://arxiv.org/abs/2012.06678",
    Year = 2020,
    Authors = "Xin Huang, Ashish Khetan, Milan Cvitkovic, Zohar Karnin")]
[PaperOptimizer(OptimizerKind.AdamW, Provenance = RecipeProvenance.PerDataset,
                Source = "Huang et al. 2020, Experiments: AdamW with a constant learning rate throughout each training job. No rate is declared because the paper tunes it per dataset by hyperparameter search rather than stating one.")]
public partial class TabTransformerGenGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    private readonly TabTransformerGenOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private TabularDataTransformer<T>? _transformer;
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;
    private int _numColumns;
    private readonly List<int> _colWidths = new();
    // Per column, the standard deviation of a hidden number around its prediction, measured after training.
    private double[] _valueSpread = Array.Empty<double>();
    // Per column c, numColumns + 1 weights at c * (numColumns + 1): the squared error of c's prediction as a constant
    // plus one term for each column that is known. Empty for a table wider than MostConditionedColumns and in files
    // saved before it was measured; _valueSpread is used then.
    private double[] _spreadWeights = Array.Empty<double>();
    private Random _random;

    // Column embeddings: one projection per column to embed each column's value(s)
    // into the shared embedding space [colWidth -> embDim].
    private readonly List<FullyConnectedLayer<T>> _colEmbeddings = new();

    // Per-transformer-layer attention projections (Q, K, V): [embDim -> embDim].
    private readonly List<FullyConnectedLayer<T>> _queryLayers = new();
    private readonly List<FullyConnectedLayer<T>> _keyLayers = new();
    private readonly List<FullyConnectedLayer<T>> _valueLayers = new();

    // Per-transformer-layer feed-forward blocks: FFN1 [embDim -> ffnDim] (GELU),
    // FFN2 [ffnDim -> embDim] (identity).
    private readonly List<FullyConnectedLayer<T>> _ffn1 = new();
    private readonly List<FullyConnectedLayer<T>> _ffn2 = new();

    // Per-transformer-layer pre-residual LayerNorms (one after attention, one after FFN).
    private readonly List<LayerNormalizationLayer<T>> _attnNorms = new();
    private readonly List<LayerNormalizationLayer<T>> _ffnNorms = new();

    // Residual dropout, one per transformer block, driven by
    // TabTransformerGenOptions.DropoutRate. Parameterless, so unlike every list above it
    // is not registered into Layers -- Layers exists to collect trainable parameters --
    // which is also why the rehydration path has to recreate these rather than cast them
    // back out of Layers.
    private readonly List<DropoutLayer<T>> _ffnDropouts = new();

    // Column decoders: one decoder head per column [embDim -> colWidth].
    private readonly List<FullyConnectedLayer<T>> _colDecoders = new();

    /// <summary>
    /// Gets the TabTransformerGen-specific options.
    /// </summary>
    public TabTransformerGenOptions<T> TransformerOptions => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new TabTransformer-Gen generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">TabTransformerGen-specific options for transformer configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a TabTransformer-Gen network.
    ///
    /// If you provide custom layers in the architecture, those will be used for the
    /// feed-forward network blocks (one per transformer layer). If not, the network
    /// creates standard FFN layers based on the paper specifications.
    ///
    /// The attention Q/K/V projections, column embeddings, and decoders are always
    /// created internally and are not user-overridable.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabTransformerGenGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public TabTransformerGenGenerator(NeuralNetworkArchitecture<T> architecture,
        TabTransformerGenOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabTransformerGenOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);

        InitializeLayers();
    }

    // 1: trained with every number of hidden columns, and rows drawn column by column. 0: always the same number hidden.
    private const int MaskingVersion = 1;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("TabTransformerGenGenerator.$masking", MaskingVersion, _ => { });
        state.RefuseLayoutsBelow("TabTransformerGenGenerator.$masking", MaskingVersion, _ =>
            "This TabTransformerGen generator was saved by an older version, which always hid the "
            + "same number of columns while it learned, and made rows in another way. The same weights would make other rows. Train the model again.");
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the FFN layers of the TabTransformer-Gen network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Layers</b> = feed-forward network blocks (user-overridable via Architecture).
    /// Auxiliary networks (Q/K/V projections, column embeddings, decoders) are always
    /// created internally during Fit() when actual data dimensions are known.
    /// </para>
    /// </remarks>
    /// <summary>
    /// TabTransformerGen's <see cref="LayerBase{T}"/> chain is composed of
    /// per-column embeddings + per-block Q/K/V projections + per-column
    /// decoders — none of which take <c>Architecture.InputWidth</c> as
    /// their first axis. Skip the base class's architecture-driven shape
    /// pre-walk so each layer resolves from its real first input.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape() => null;

    protected override void InitializeLayers()
    {
        // Before Fit() supplies real column metadata, derive a self-consistent
        // default column layout from the architecture so the model is a valid,
        // trainable network on its own (the generated ModelFamily tests call
        // Train()/Predict() directly without ever calling Fit()). Each of the
        // InputSize features is treated as a width-1 column "token"; Fit() later
        // rebuilds the layout with the real per-column widths from the
        // TabularDataTransformer.
        _numColumns = Math.Max(1, Architecture.InputSize);
        _colWidths.Clear();
        for (int c = 0; c < _numColumns; c++) _colWidths.Add(1);
        _dataWidth = _numColumns;

        BuildLayers();
    }

    /// <inheritdoc />
    /// <remarks>Every column has its own embedding and decoder, and a block's projections read the same tokens.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        // While a file is loaded, its column widths are there before its layers.
        if (_colEmbeddings.Count != _colWidths.Count) return;
        int token = _options.EmbeddingDimension;
        for (int c = 0; c < _colEmbeddings.Count; c++) ResolveChain(new ILayer<T>[] { _colEmbeddings[c] }, _colWidths[c]);
        foreach (var layer in _queryLayers.Concat<ILayer<T>>(_keyLayers).Concat(_valueLayers).Concat(_colDecoders))
            ResolveChain(new[] { layer }, token);
        for (int b = 0; b < _ffn1.Count; b++) ResolveChain(new ILayer<T>[] { _ffn1[b], _ffn2[b] }, token);
    }

    /// <summary>
    /// (Re)builds every trainable layer (column embeddings, per-layer Q/K/V
    /// projections, feed-forward blocks, LayerNorms, and column decoders) from
    /// the current <see cref="_numColumns"/> / <see cref="_colWidths"/> layout
    /// and registers them all in <see cref="NeuralNetworkBase{T}.Layers"/> so the
    /// tape-based training path collects their parameters. Called once from
    /// <see cref="InitializeLayers"/> (default layout) and again from
    /// <see cref="Fit"/> once the real column widths are known.
    /// </summary>
    private void BuildLayers()
    {
        int embDim = _options.EmbeddingDimension;
        int ffnDim = _options.FeedForwardDimension;
        var gelu = new GELUActivation<T>() as IActivationFunction<T>;
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;

        _colEmbeddings.Clear();
        _queryLayers.Clear();
        _keyLayers.Clear();
        _valueLayers.Clear();
        _ffn1.Clear();
        _ffn2.Clear();
        _attnNorms.Clear();
        _ffnNorms.Clear();
        _ffnDropouts.Clear();
        _colDecoders.Clear();
        Layers.Clear();

        // Column embeddings: [colWidth -> embDim] (input width resolved lazily).
        for (int c = 0; c < _numColumns; c++)
        {
            _colEmbeddings.Add(new FullyConnectedLayer<T>(embDim, identity));
        }

        // Transformer blocks.
        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            _queryLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
            _keyLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
            _valueLayers.Add(new FullyConnectedLayer<T>(embDim, identity));
            _ffn1.Add(new FullyConnectedLayer<T>(ffnDim, gelu));
            _ffn2.Add(new FullyConnectedLayer<T>(embDim, identity));
            _attnNorms.Add(new LayerNormalizationLayer<T>(embDim));
            _ffnNorms.Add(new LayerNormalizationLayer<T>(embDim));
            _ffnDropouts.Add(new DropoutLayer<T>(_options.DropoutRate));
        }

        // Column decoders: [embDim -> colWidth].
        for (int c = 0; c < _numColumns; c++)
        {
            _colDecoders.Add(new FullyConnectedLayer<T>(_colWidths[c], identity));
        }

        // Register every layer in the shared Layers collection (in a stable
        // order) so GetParameters / GetParameterGradients / UpdateParameters and
        // the tape-training parameter collection all see the full parameter set.
        Layers.AddRange(_colEmbeddings);
        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            Layers.Add(_queryLayers[layer]);
            Layers.Add(_keyLayers[layer]);
            Layers.Add(_valueLayers[layer]);
            Layers.Add(_ffn1[layer]);
            Layers.Add(_ffn2[layer]);
            Layers.Add(_attnNorms[layer]);
            Layers.Add(_ffnNorms[layer]);
        }
        Layers.AddRange(_colDecoders);
    }

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        _columns = new List<ColumnMetadata>(columns);
        _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
        _transformer.Fit(data, columns);
        _dataWidth = _transformer.TransformedWidth;
        _numColumns = columns.Count;
        var transformedData = _transformer.Transform(data);

        // Compute column widths from transformer
        _colWidths.Clear();
        for (int c = 0; c < _numColumns; c++)
        {
            var info = _transformer.GetTransformInfo(c);
            _colWidths.Add(info.Width);
        }

        // Rebuild all layers with the actual per-column widths.
        BuildFromConstructionSequence(() => BuildLayers());

        // Masked-prediction training (the TabTransformer-Gen objective): for each
        // row, randomly mask some columns (zero their values) and train
        // the network to reconstruct the FULL row from the unmasked context. The
        // tape-based base.Train computes the gradient through the column-token
        // transformer and updates every registered layer via the optimizer.
        // Every number of masked columns up to all of them is equally likely, because Generate starts with all columns
        // masked and unmasks them step by step. TabMT, Sec. 3: "if we sample our masking probability p_m for each row"
        // from U(0, 1) "we will train uniformly across subset sizes".
        int mostMasked = Math.Min(_numColumns, Math.Max(1, (int)Math.Round(_options.MaskRatio * _numColumns)));

        // BatchSize bounds how many rows one batch covers, as it does in every other
        // generator in this folder. The last batch is smaller when the rows do not divide evenly.
        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, data.Rows));

        for (int epoch = 0; epoch < epochCount; epoch++)
        {
            if (!BeginFitEpoch(epoch, epochCount)) break;
            var rowOrder = MixedOrder(data.Rows, _random);
            for (int start = 0; start < rowOrder.Length; start += batchSize)
            {
                // One step on the mean loss of the batch. A step per row, with its gradient clipped, follows the direction of
                // each row and not its size: that leads to a median, and between equally frequent categories every
                // probability is one. A column drawn first then had shares far from those in the data.
                int end = Math.Min(start + batchSize, rowOrder.Length);
                var full = new List<Vector<T>>(end - start);
                var masked = new List<Vector<T>>(end - start);
                for (int oi = start; oi < end; oi++)
                {
                    var row = GetRow(transformedData, rowOrder[oi]);
                    full.Add(row);
                    masked.Add(ApplyColumnMask(row, _random.Next(1, mostMasked + 1)));
                }

                Train(SyntheticTensorOps<T>.StackRows(masked, _dataWidth), SyntheticTensorOps<T>.StackRows(full, _dataWidth));
                RecordFitLoss(GetLastLoss(), end - start);
            }
            EndFitEpoch();
        }

        MeasureValueSpread(transformedData, mostMasked);
        IsFitted = true;
    }

    /// <summary>
    /// How far the predictions of hidden numbers are from the training values, per column. The network answers with the
    /// average number the known columns allow; without this spread every made-up number would sit on that average.
    /// </summary>
    private void MeasureValueSpread(Matrix<T> transformedData, int mostMasked)
    {
        // This many rows give a standard deviation within a few percent.
        const int mostRows = 1000;
        _valueSpread = new double[_numColumns];
        _spreadWeights = Array.Empty<double>();
        // Only numbers get a spread; a table of categories alone needs none of these forwards.
        bool anyContinuous = false;
        for (int c = 0; c < _numColumns && !anyContinuous; c++)
            anyContinuous = _transformer is not null && _transformer.GetTransformInfo(c).IsContinuous;
        if (!anyContinuous) return;

        var squares = new double[_numColumns];
        var counts = new int[_numColumns];
        // The squared errors with the columns that were known, to fit how each known column narrows a prediction.
        bool conditioned = _numColumns <= MostConditionedColumns;
        var samples = conditioned ? new List<(bool[] Known, double Square)>[_numColumns] : null;
        SetTrainingMode(false);
        var order = MixedOrder(transformedData.Rows, _random);
        for (int i = 0; i < Math.Min(mostRows, order.Length); i++)
        {
            BuildCancellation.ThrowIfRequested();
            var row = GetRow(transformedData, order[i]);
            var hidden = ChooseColumns(_random.Next(1, mostMasked + 1));
            var predicted = TensorToVector(RunForward(VectorToTensor(Mask(row, hidden))), _dataWidth);
            var actualValues = ConversionsHelper.ToDoubles<T>(row.AsSpan());
            var predictedValues = ConversionsHelper.ToDoubles<T>(predicted.AsSpan());
            bool[]? known = null;
            if (samples is not null)
            {
                known = Enumerable.Repeat(true, _numColumns).ToArray();
                foreach (int c in hidden) known[c] = false;
            }

            foreach (int c in hidden)
            {
                if (_transformer is null || !_transformer.GetTransformInfo(c).IsContinuous) continue;
                int offset = GetColumnOffset(c);
                double error = actualValues[offset] - predictedValues[offset];
                if (double.IsNaN(error) || double.IsInfinity(error)) continue;
                squares[c] += error * error;
                counts[c]++;
                if (samples is not null && known is not null) (samples[c] ??= new List<(bool[], double)>()).Add((known, error * error));
            }
        }

        _valueSpread = new double[_numColumns];
        for (int c = 0; c < _numColumns; c++)
            _valueSpread[c] = counts[c] == 0 ? 0 : Math.Sqrt(squares[c] / counts[c]);
        if (samples is not null) _spreadWeights = FitSpreadWeights(samples);
    }

    // Wider tables keep one spread per column: the fit below needs a (columns + 1)-square system per column.
    private const int MostConditionedColumns = 64;

    /// <summary>
    /// Per column, a least-squares fit of the squared error of its prediction on which other columns were known. A
    /// column that another one determines gets almost no spread once that one is drawn, and the full spread before.
    /// </summary>
    /// <remarks>
    /// A small ridge term toward zero keeps the system solvable when a column was never, or always, known with another
    /// in the measured rows; with few samples the fit then stays close to the pooled spread's constant.
    /// </remarks>
    private double[] FitSpreadWeights(List<(bool[] Known, double Square)>?[] samples)
    {
        int n = _numColumns, size = n + 1;
        var weights = new double[n * size];
        for (int c = 0; c < n; c++)
        {
            if (samples[c] is not { Count: > 0 } measured)
            {
                continue;
            }

            var gram = new double[size, size];
            var moment = new double[size];
            var features = new double[size];
            foreach (var (known, square) in measured)
            {
                features[0] = 1;
                for (int j = 0; j < n; j++) features[j + 1] = known[j] ? 1 : 0;
                for (int a = 0; a < size; a++)
                {
                    if (features[a] == 0) continue;
                    moment[a] += features[a] * square;
                    for (int b = 0; b < size; b++) gram[a, b] += features[a] * features[b];
                }
            }

            double ridge = 1e-3 * measured.Count;
            for (int a = 1; a < size; a++) gram[a, a] += ridge;
            // The constant alone when the rest cannot be solved for.
            gram[0, 0] += 1e-12;
            var solved = SolveSymmetric(gram, moment);
            if (solved is null)
            {
                weights[c * size] = _valueSpread[c] * _valueSpread[c];
                continue;
            }

            Array.Copy(solved, 0, weights, c * size, size);
        }

        return weights;
    }

    // Gaussian elimination with partial pivoting; null when the system is singular.
    private static double[]? SolveSymmetric(double[,] matrix, double[] right)
    {
        int n = right.Length;
        var a = (double[,])matrix.Clone();
        var b = (double[])right.Clone();
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < n; r++) if (Math.Abs(a[r, col]) > Math.Abs(a[pivot, col])) pivot = r;
            if (Math.Abs(a[pivot, col]) < 1e-15) return null;
            if (pivot != col)
            {
                for (int k = 0; k < n; k++) (a[col, k], a[pivot, k]) = (a[pivot, k], a[col, k]);
                (b[col], b[pivot]) = (b[pivot], b[col]);
            }

            for (int r = col + 1; r < n; r++)
            {
                double factor = a[r, col] / a[col, col];
                if (factor == 0) continue;
                for (int k = col; k < n; k++) a[r, k] -= factor * a[col, k];
                b[r] -= factor * b[col];
            }
        }

        var x = new double[n];
        for (int r = n - 1; r >= 0; r--)
        {
            double sum = b[r];
            for (int k = r + 1; k < n; k++) sum -= a[r, k] * x[k];
            x[r] = sum / a[r, r];
        }

        return x;
    }

    /// <summary>The spread of column <paramref name="c"/>'s prediction given the columns already drawn.</summary>
    private double SpreadGiven(int c, bool[] known)
    {
        int size = _numColumns + 1;
        if (_spreadWeights.Length != _numColumns * size)
            return c < _valueSpread.Length ? _valueSpread[c] : 0;

        double square = _spreadWeights[c * size];
        for (int j = 0; j < _numColumns; j++)
            if (known[j]) square += _spreadWeights[c * size + j + 1];
        // A fit can dip below zero where the error is close to it.
        return Math.Sqrt(Math.Max(0, square));
    }

    /// <summary>
    /// Returns a copy of <paramref name="row"/> with <paramref name="numMasked"/>
    /// randomly chosen columns zeroed out (the masked-prediction corruption).
    /// </summary>
    private Vector<T> ApplyColumnMask(Vector<T> row, int numMasked) => Mask(row, ChooseColumns(numMasked));

    /// <summary>Chooses <paramref name="count"/> different columns at random.</summary>
    private int[] ChooseColumns(int count)
        => MixedOrder(_numColumns, _random).Take(count).ToArray();

    private Vector<T> Mask(Vector<T> row, int[] columns)
    {
        var masked = row.Clone();
        foreach (int c in columns)
        {
            int offset = GetColumnOffset(c);
            int width = Math.Min(_colWidths[c], masked.Length - offset);
            if (width > 0) masked.AsWritableSpan().Slice(offset, width).Fill(NumOps.Zero);
        }

        return masked;
    }

    /// <inheritdoc />
    public Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null, CancellationToken ct = default)
    {
        int epochCount = epochs ?? _options.Epochs;
        return Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            using var cancellation = AiDotNet.Helpers.BuildCancellation.Enter(ct);
            Fit(data, columns, epochCount);
        }, ct);
    }

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (_transformer is null || !IsFitted)
        {
            throw new InvalidOperationException("Generator must be fitted before generating data.");
        }

        var result = new Matrix<T>(numSamples, _dataWidth);
        // Passes over one row: one per column, or fewer that each fill in several columns.
        int steps = _options.GenerationSteps > 0 ? Math.Min(_options.GenerationSteps, _numColumns) : _numColumns;

        for (int i = 0; i < numSamples; i++)
        {
            // Every column starts out hidden, which training showed the network as zeros, and is drawn in a random order
            // from the prediction given the columns drawn before it (TabMT, Sec. 3: "predict masked values in a random
            // order during generation"). Zeros never stand for a known column: each one has a 1 among its indicators.
            var row = new Vector<T>(_dataWidth);
            var order = MixedOrder(_numColumns, _random);
            // The columns drawn in earlier passes: those the prediction of this pass could read.
            var known = new bool[_numColumns];
            for (int step = 0; step < steps; step++)
            {
                var predicted = TensorToVector(RunForward(VectorToTensor(row)), _dataWidth);
                int begin = (int)((long)step * _numColumns / steps), end = (int)((long)(step + 1) * _numColumns / steps);
                for (int k = begin; k < end; k++)
                {
                    DrawColumn(_transformer.GetTransformInfo(order[k]), order[k], predicted, row, known);
                }

                for (int k = begin; k < end; k++) known[order[k]] = true;
            }

            result.SetRow(i, row);
        }

        return _transformer.InverseTransform(result);
    }

    /// <summary>
    /// Draws column <paramref name="c"/> from its prediction and writes it into <paramref name="row"/> as the encoder
    /// writes a real value: a 1 at the drawn category or mode, and for a number its place within that mode.
    /// </summary>
    private void DrawColumn(ColumnTransformInfo info, int c, Vector<T> predicted, Vector<T> row, bool[] known)
    {
        int offset = GetColumnOffset(c);
        int indicators = info.IsContinuous ? offset + 1 : offset;
        int count = info.IsContinuous ? info.Width - 1 : info.Width;
        if (count > 0) row[indicators + DrawIndicator(predicted, indicators, count)] = NumOps.One;
        if (!info.IsContinuous) return;

        double value = NumOps.ToDouble(predicted[offset]);
        if (double.IsNaN(value) || double.IsInfinity(value)) value = 0;
        // As far from the prediction as values were, given the columns this prediction could read. A file saved before
        // the spread was measured has none.
        if (c < _valueSpread.Length) value += SpreadGiven(c, known) * NumOps.ToDouble(CreateStandardNormalVector(1)[0]);
        // The encoder's own range.
        row[offset] = NumOps.FromDouble(Math.Min(0.99, Math.Max(-0.99, value)));
    }

    /// <summary>
    /// Draws one of <paramref name="count"/> indicators with the predicted probabilities. Trained on the squared error of
    /// zeros and ones, the network's answer is the probability itself, apart from what it misses below zero.
    /// </summary>
    private int DrawIndicator(Vector<T> predicted, int offset, int count)
    {
        var weights = ConversionsHelper.ToDoubles<T>(predicted.AsSpan().Slice(offset, count));
        double total = 0;
        for (int j = 0; j < count; j++)
        {
            double weight = weights[j];
            weights[j] = double.IsNaN(weight) || double.IsInfinity(weight) ? 0 : Math.Max(0, weight);
            total += weights[j];
        }

        if (!(total > 0)) return _random.Next(count);
        double draw = _random.NextDouble() * total;
        int last = 0;
        for (int j = 0; j < count; j++)
        {
            if (weights[j] <= 0) continue;
            last = j;
            draw -= weights[j];
            if (draw < 0) break;
        }

        return last;
    }

    #endregion

    #region Training

    #endregion

    #region Transformer Forward

    /// <summary>
    /// Tape-connected forward pass: embeds each column as a token, runs the
    /// column-token transformer (multi-head self-attention + feed-forward, each
    /// wrapped in a residual + LayerNorm), and decodes every column back to its
    /// value space. ALL operations stay on <see cref="Tensor{T}"/> via
    /// <see cref="NeuralNetworkBase{T}.Engine"/> ops so, when invoked inside a
    /// training <c>GradientTape</c>, gradients flow to every layer's parameters.
    /// The previous implementation round-tripped through <c>Vector&lt;T&gt;</c> +
    /// scalar <c>NumOps</c> math, which detached the tape and left every
    /// parameter without a gradient (no training ever happened).
    /// </summary>
    private Tensor<T> RunForward(Tensor<T> input)
    {
        // Before Fit() supplies real column metadata, adapt the default
        // (width-1-per-feature) column layout to the actual input length so the
        // model works as a generic network for any 1-D input — the generated
        // ModelFamily tests construct the model from an architecture whose
        // InputSize need not equal the test's feature count. Only triggers when
        // not fitted and the width genuinely differs; within a single test the
        // input length is constant, so this rebuilds at most once (on the first
        // forward) and stays stable through training.
        // Sized from the feature (last) axis: a [batch, width] input is batch rows of width features.
        int features = SyntheticTensorOps<T>.FeatureCount(input);
        if (MustBuildForWidth(_dataWidth, features))
        {
            _numColumns = Math.Max(1, features);
            _colWidths.Clear();
            for (int c = 0; c < _numColumns; c++) _colWidths.Add(1);
            _dataWidth = _numColumns;
            BuildFromConstructionSequence(() => BuildLayers());
        }

        if (input.Rank <= 1)
        {
            return Engine.Reshape(RunRows(Engine.Reshape(input, new[] { 1, _dataWidth })), new[] { _dataWidth });
        }

        // [batch, width] in, [batch, width] out: every row runs the column-token transformer on its own.
        var rows = SyntheticTensorOps<T>.AsRows(input, _dataWidth);
        int count = rows.Shape[0];
        if (count == 0)
        {
            return SyntheticTensorOps<T>.RestoreRows(new Tensor<T>(new[] { 0, _dataWidth }), input);
        }

        return SyntheticTensorOps<T>.RestoreRows(RunRows(rows), input);
    }

    /// <summary>
    /// The column-token transformer over [count, dataWidth] rows, returning the reconstructed rows. A row attends to its own
    /// columns only.
    /// </summary>
    private Tensor<T> RunRows(Tensor<T> rows)
    {
        int embDim = _options.EmbeddingDimension;
        int count = rows.Shape[0];

        // 1) Embed each column into the shared embedding space: one token per column of every row, [count * numColumns, embDim].
        var embRows = new List<Tensor<T>>(_numColumns);
        int offset = 0;
        for (int c = 0; c < _numColumns; c++)
        {
            int width = _colWidths[c];
            var column = Engine.TensorSlice(rows, new[] { 0, offset }, new[] { count, width }); // [count, width]
            offset += width;
            embRows.Add(Engine.Reshape(_colEmbeddings[c].Forward(column), new[] { count, 1, embDim }));
        }
        var seq = Engine.Reshape(
            Engine.TensorConcatenate(embRows.ToArray(), axis: 1), new[] { count * _numColumns, embDim });

        // 2) Transformer blocks.
        for (int layer = 0; layer < _options.NumLayers; layer++)
        {
            // Multi-head self-attention across columns.
            var attn = MultiHeadAttention(seq, count, layer, embDim); // [count * numColumns, embDim]
            seq = Engine.TensorAdd(seq, attn);                        // residual
            seq = _attnNorms[layer].Forward(seq);                     // LayerNorm

            // Position-wise feed-forward.
            var ff = _ffn1[layer].Forward(seq);                       // [count * numColumns, ffnDim]
            ff = _ffn2[layer].Forward(ff);                            // [count * numColumns, embDim]
            if (layer < _ffnDropouts.Count)
            {
                _ffnDropouts[layer].SetTrainingMode(IsTrainingMode);
                ff = _ffnDropouts[layer].Forward(ff);
            }
            seq = Engine.TensorAdd(seq, ff);                          // residual
            seq = _ffnNorms[layer].Forward(seq);                      // LayerNorm
        }

        // 3) Decode each column back to its value space and concatenate.
        var tokens = Engine.Reshape(seq, new[] { count, _numColumns, embDim });
        var decoded = new List<Tensor<T>>(_numColumns);
        for (int c = 0; c < _numColumns; c++)
        {
            int width = _colWidths[c];
            var token = Engine.Reshape(Engine.TensorSliceAxis(tokens, axis: 1, index: c), new[] { count, embDim });
            decoded.Add(Engine.Reshape(_colDecoders[c].Forward(token), new[] { count, width }));
        }
        return Engine.TensorConcatenate(decoded.ToArray(), axis: 1); // [count, dataWidth]
    }

    /// <summary>
    /// Multi-head scaled-dot-product self-attention over the columns of each row, computed entirely with tape-connected
    /// <see cref="Engine"/> ops. <paramref name="seq"/> holds [rows * numColumns, embDim] tokens, as does the result.
    /// </summary>
    private Tensor<T> MultiHeadAttention(Tensor<T> seq, int rows, int layer, int embDim)
    {
        // Heads must evenly divide the embedding dim for the per-head reshape;
        // fall back to single-head full-dim attention otherwise.
        int heads = _options.NumHeads > 0 && embDim % _options.NumHeads == 0
            ? _options.NumHeads
            : 1;
        int headDim = embDim / heads;

        // [rows * numColumns, embDim] -> [rows * heads, numColumns, headDim]
        Tensor<T> SplitHeads(Tensor<T> t) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(t, new[] { rows, _numColumns, heads, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { rows * heads, _numColumns, headDim });

        var query = SplitHeads(_queryLayers[layer].Forward(seq));
        var key = SplitHeads(_keyLayers[layer].Forward(seq));
        var value = SplitHeads(_valueLayers[layer].Forward(seq));

        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(headDim)));
        var attended = Engine.BatchMatMul(Engine.TensorSoftmax(scores, 2), value);
        return Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { rows, heads, _numColumns, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { rows * _numColumns, embDim });
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // The column-token transformer reconstructs the full row from its input.
        // A default column layout is always built in InitializeLayers, so the
        // network is usable before Fit() (the generated ModelFamily tests call
        // Predict()/Train() directly). The same tape-connected forward is used
        // for both inference and training.
        return RunForward(input);
    }

    /// <summary>
    /// The training forward — identical to <see cref="Predict"/> — overridden so
    /// the tape-based training path runs the column-token transformer rather than
    /// the default sequential walk over <see cref="NeuralNetworkBase{T}.Layers"/>
    /// (which would feed each layer's output to the next, ignoring the column /
    /// attention structure). Keeping it on tape-connected <see cref="Engine"/>
    /// ops lets the optimizer compute real gradients for every parameter.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        return RunForward(input);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc />


    /// <inheritdoc />


    /// <inheritdoc />
    /// <remarks>
    /// The column count is adapted to the data (or set by <see cref="Fit"/>), so a fresh instance's constructor graph
    /// can differ from the saved one: ten default columns against the four a trained model used. Rebinding the typed
    /// lists by canonical slot then handed a feed-forward layer to the attention query ("Cannot reshape tensor with
    /// 512 elements to shape [4, 8, 4]"). Once the restored column layout is in place, the lists are re-derived from
    /// the restored Layers in build order.
    /// </remarks>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        ExtractLayerReferences();
    }

    /// <summary>
    /// Re-binds the typed layer-reference lists (embeddings, per-block Q/K/V +
    /// FFN + norms, decoders) from the shared <see cref="NeuralNetworkBase{T}.Layers"/>
    /// collection, using the known build order and the current
    /// <see cref="_numColumns"/> / <see cref="_options"/> layout. Idempotent and
    /// safe to call after deserialization (where Layers is repopulated with new
    /// layer instances). No-ops if the Layers count doesn't match the expected
    /// structure (e.g. a custom external layer chain).
    /// </summary>
    private void ExtractLayerReferences()
    {
        int numLayers = _options.NumLayers;
        int expected = _numColumns * 2 + numLayers * 7;
        if (Layers.Count != expected)
        {
            // Fail fast rather than silently leaving the typed-layer lists empty — RunForward
            // indexes into _colEmbeddings / _queryLayers / etc. and would otherwise throw a
            // confusing ArgumentOutOfRangeException at the first lookup with no hint as to
            // why. Hitting this means either deserialization saw a layer chain that doesn't
            // match the current TabTransformerGenOptions (NumLayers / numColumns drift between
            // save and load) or someone replaced Layers with an external chain — neither of
            // which the default forward path can handle.
            throw new InvalidOperationException(
                $"TabTransformerGenGenerator: Layers.Count = {Layers.Count} does not match the " +
                $"expected structure {expected} (= {_numColumns} columns × 2 + {numLayers} layers × 7). " +
                $"Confirm the model was serialized with the same TabTransformerGenOptions, or " +
                $"override the forward path if you intend to plug in a custom layer chain.");
        }

        _colEmbeddings.Clear();
        _queryLayers.Clear();
        _keyLayers.Clear();
        _valueLayers.Clear();
        _ffn1.Clear();
        _ffn2.Clear();
        _attnNorms.Clear();
        _ffnNorms.Clear();
        _ffnDropouts.Clear();
        _colDecoders.Clear();

        int idx = 0;
        for (int c = 0; c < _numColumns; c++)
            _colEmbeddings.Add((FullyConnectedLayer<T>)Layers[idx++]);
        for (int l = 0; l < numLayers; l++)
        {
            _queryLayers.Add((FullyConnectedLayer<T>)Layers[idx++]);
            _keyLayers.Add((FullyConnectedLayer<T>)Layers[idx++]);
            _valueLayers.Add((FullyConnectedLayer<T>)Layers[idx++]);
            _ffn1.Add((FullyConnectedLayer<T>)Layers[idx++]);
            _ffn2.Add((FullyConnectedLayer<T>)Layers[idx++]);
            _attnNorms.Add((LayerNormalizationLayer<T>)Layers[idx++]);
            _ffnNorms.Add((LayerNormalizationLayer<T>)Layers[idx++]);
            _ffnDropouts.Add(new DropoutLayer<T>(_options.DropoutRate));
        }
        for (int c = 0; c < _numColumns; c++)
            _colDecoders.Add((FullyConnectedLayer<T>)Layers[idx++]);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        var uniformValue = NumOps.FromDouble(1.0 / Math.Max(_numColumns, 1));
        for (int i = 0; i < _numColumns; i++)
        {
            string colName = i < _columns.Count ? _columns[i].Name : $"Column_{i}";
            importance[colName] = uniformValue;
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
                ["GeneratorType"] = "TabTransformerGen",
                ["NumLayers"] = _options.NumLayers,
                ["NumHeads"] = _options.NumHeads,
                ["EmbeddingDimension"] = _options.EmbeddingDimension,
                ["FeedForwardDimension"] = _options.FeedForwardDimension,
                ["NumColumns"] = _numColumns,
                ["IsFitted"] = IsFitted
            }
        };
    }

    #endregion

    #region Helpers

    private int GetColumnOffset(int colIdx)
    {
        int offset = 0;
        for (int c = 0; c < colIdx && c < _colWidths.Count; c++)
        {
            offset += _colWidths[c];
        }
        return offset;
    }

    private Vector<T> CreateStandardNormalVector(int length)
        => SeededNoiseTensors.StandardNormalVector<T>(length, _random, guard: BoxMullerGuard.FlooredComplement);

    private static Vector<T> GetRow(Matrix<T> matrix, int row)
        => matrix.GetRow(row);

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

    #endregion

}
