using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// GOGGLE: a variational autoencoder for tables whose decoder passes messages over a learned graph of the columns.
/// </summary>
/// <remarks>
/// <para>
/// Follows the authors' release (github.com/vanderschaarlab/GOGGLE, src/goggle) with its default "gcn" decoder:
/// <list type="bullet">
/// <item><description>an MLP encodes a row into a mean and a log-variance per latent value, one latent value per column;</description></item>
/// <item><description>the graph is the sigmoid of a trained matrix with ones on its diagonal; from the 52nd epoch on, and
/// when sampling, edges of 0.1 or less are cut;</description></item>
/// <item><description>every column is a node with an input layer of its own, and graph convolutions decode the nodes into the row;</description></item>
/// <item><description>the loss is the summed squared error, plus 0.1 times the KL divergence, plus 0.1 times the mean edge weight;</description></item>
/// <item><description>two Adam optimizers take turns: even batches train the autoencoder (weight decay 1e-3), odd batches the graph;</description></item>
/// <item><description>a fifth of the rows is held out, and training stops after 50 epochs without a better reconstruction of them.</description></item>
/// </list>
/// The nodes' input layers are trained here. In the release they sit in a plain Python list, which hides them from the
/// optimizer, so they keep their first draw there.
/// </para>
/// <para>
/// The release counts its batches from zero in every epoch, so a table that fills only one batch (up to 40 rows with the
/// default batch size, as a fifth is held out) never trains its graph there. Here such a table keeps taking turns from one
/// epoch to the next. With two or more batches an epoch, the order is the release's.
/// </para>
/// <para>
/// <b>For Beginners:</b> GOGGLE works out which columns of a table depend on each other ("income depends on age"), and
/// uses those links when it makes up new rows, so the columns of a new row fit together.
/// </para>
/// <para>
/// Layers given in the architecture replace the encoder's hidden layer.
/// </para>
/// <para>
/// Example:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 10, outputSize: 10);
/// var goggle = new GOGGLEGenerator&lt;double&gt;(architecture, new GOGGLEOptions&lt;double&gt; { Seed = 42 });
/// goggle.Fit(data, columns);
/// var synthetic = goggle.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "GOGGLE: Generative Modelling for Tabular Data by Learning Relational Structure" (Liu et al., ICLR 2023)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("GOGGLE: Generative Modelling for Tabular Data by Learning Relational Structure",
    "https://openreview.net/forum?id=fPVRcJqspu",
    Year = 2023,
    Authors = "Tennison Liu, Zhaozhi Qian, Jeroen Berrevoets, Mihaela van der Schaar")]
public partial class GOGGLEGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    // The release's fixed settings: weight_decay, patience, the epoch LearnedGraph starts to cut edges after, and the
    // share of the rows get_dataloader holds out.
    private const double AutoencoderWeightDecay = 1e-3;
    private const int Patience = 50;
    private const int LastEpochWithAllEdges = 50;
    private const double HeldOutShare = 0.2;

    private readonly GOGGLEOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // The graph's own Adam; null when the caller gave an optimizer, which then takes both kinds of step.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _graphOptimizer;

    // One of the two is fitted: the scaler (one node per column), or with VGMModes the mode-specific encoding.
    private StandardTableScaler<T>? _scaler;
    private TabularDataTransformer<T>? _transformer;
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;
    private Random _random;

    // Whether the next step trains the graph, and whether weak edges are cut.
    private bool _graphStepIsNext;
    private bool _cutsWeakEdges;

    /// <summary>
    /// Gets the GOGGLE-specific options.
    /// </summary>
    public GOGGLEOptions<T> GoggleOptions => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public GOGGLEGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    /// <summary>
    /// Initializes a new GOGGLE generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The number of columns, and optionally the encoder's hidden layers.</param>
    /// <param name="options">GOGGLE's settings; the release's defaults when null.</param>
    /// <param name="optimizer">An optimizer for both the autoencoder's and the graph's steps, instead of the release's two Adams.</param>
    /// <param name="lossFunction">The loss reported for predictions; training uses GOGGLE's own loss.</param>
    public GOGGLEGenerator(NeuralNetworkArchitecture<T> architecture,
        GOGGLEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new GOGGLEOptions<T>()).MaxGradNorm)
    {
        if (options.LatentDimension <= 0) throw new ArgumentOutOfRangeException(nameof(options), "LatentDimension must be positive.");
        if (options.HiddenDimension <= 0) throw new ArgumentOutOfRangeException(nameof(options), "HiddenDimension must be positive.");
        if (options.NumGNNLayers <= 0) throw new ArgumentOutOfRangeException(nameof(options), "NumGNNLayers must be positive.");
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer ?? CreateAdam(AutoencoderWeightDecay);
        _graphOptimizer = optimizer is null ? CreateAdam(0.0) : null;
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);

        InitializeLayers();
    }

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreateAdam(double weightDecay)
        => new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
            Regularization = weightDecay > 0
                ? new AiDotNet.Regularization.L2Regularization<T, Tensor<T>, Tensor<T>>(
                    new RegularizationOptions { Type = RegularizationType.L2, Strength = weightDecay })
                : new AiDotNet.Regularization.NoRegularization<T, Tensor<T>, Tensor<T>>(),
        });

    #region Layers

    /// <summary>Builds the encoder and the decoder for the architecture's number of columns.</summary>
    protected override void InitializeLayers()
    {
        if (Architecture.CalculatedInputSize > 0) BuildLayers(Architecture.CalculatedInputSize);
    }

    // In this order, which the properties below read: the encoder's hidden layers, the mean, the log-variance, the decoder.
    private void BuildLayers(int width)
    {
        _dataWidth = width;
        int latent = width * _options.LatentDimension;
        Layers.Clear();
        var encoder = LayerHelper<T>.CreateDefaultGOGGLEEncoderLayers(width, latent, _options.HiddenDimension).ToList();
        Layers.AddRange(Architecture.Layers is { Count: > 0 } given ? given.Concat(encoder.Skip(1)) : encoder);
        var hidden = Layers.Take(Layers.Count - 2).ToList();
        var widths = new int[_options.NumGNNLayers];
        for (int i = 0; i < widths.Length; i++) widths[i] = i == 0 ? _options.HiddenDimension : Math.Max(1, widths[i - 1] / 2);
        Layers.AddRange(LayerHelper<T>.CreateDefaultGOGGLEDecoderLayers(latent, width, widths));

        int encoded = ResolveChain(hidden, width);
        ResolveChain([MeanHead], encoded);
        ResolveChain([LogVarianceHead], encoded);
    }

    private ILayer<T> MeanHead => Layers[Layers.Count - 3];

    private ILayer<T> LogVarianceHead => Layers[Layers.Count - 2];

    private GoggleGraphDecoderLayer<T> Decoder => (GoggleGraphDecoderLayer<T>)Layers[Layers.Count - 1];

    /// <summary>
    /// None: <see cref="NeuralNetworkBase{T}.Layers"/> is not one chain. Both heads read the encoder, and the decoder reads
    /// a draw from them. The layers get their sizes where they are built.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape() => null;

    /// <summary>Builds the networks again when an input has another number of columns than they were built for.</summary>
    private void EnsureSizedForInput(Tensor<T> input)
    {
        int width = SyntheticTensorOps<T>.FeatureCount(input);
        if (Layers.Count > 0 && !MustBuildForWidth(_dataWidth, width)) return;
        BuildFromConstructionSequence(() => BuildLayers(width));
        _columns = new List<ColumnMetadata>();
    }

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        var rows = Tensor<T>.FromMatrix(FitEncoding(data, columns));
        int width = rows.Shape[1];
        bool again = NextFitStartsOver;
        // A second fit starts over, also after one that was cancelled. Before the first one, weights that fit the encoded table are trained on: the encoding
        // sets the width, so it need not be the one the networks were built for.
        if (again || _dataWidth != width)
            BuildFromConstructionSequence(() => BuildLayers(width));
        if (again && _graphOptimizer is not null)
        {
            _optimizer = CreateAdam(AutoencoderWeightDecay);
            _graphOptimizer = CreateAdam(0.0);
        }

        _columns = new List<ColumnMetadata>(columns);
        IsFitted = false;
        _cutsWeakEdges = false;

        var order = Enumerable.Range(0, rows.Shape[0]).ToArray();
        Shuffle(order);
        // sklearn rounds the held-out rows up. A table of one row has none to spare.
        int heldOutCount = order.Length < 2 ? 0 : (int)Math.Ceiling(order.Length * HeldOutShare);
        var training = order.Skip(heldOutCount).ToArray();
        var heldOut = SyntheticTensorOps<T>.GatherRows(rows, heldOutCount == 0 ? order : order.Take(heldOutCount).ToArray(), width);
        int batchSize = Math.Max(1, _options.BatchSize);

        double best = double.PositiveInfinity;
        Vector<T>? bestWeights = null;
        int waited = 0;
        _graphStepIsNext = false;
        for (int epoch = 0; epoch < epochCount; epoch++)
        {
            if (!BeginFitEpoch(epoch, epochCount)) break;
            _cutsWeakEdges = epoch > LastEpochWithAllEdges;
            // The release (GoggleModel.fit, i % 2) starts each epoch with an autoencoder step. With one batch an epoch, it
            // never trains the graph; here, the turns then go on from epoch to epoch.
            if (training.Length > batchSize) _graphStepIsNext = false;
            Shuffle(training);
            for (int start = 0; start < training.Length; start += batchSize)
            {
                var indices = training.Skip(start).Take(batchSize).ToArray();
                var batch = SyntheticTensorOps<T>.GatherRows(rows, indices, width);
                Train(batch, batch);
            }

            EndFitEpoch();
            double error = ReconstructionError(heldOut);
            if (error < best)
            {
                best = error;
                bestWeights = GetParameters();
                waited = 0;
            }
            else if (++waited == Patience)
            {
                if (bestWeights is not null) SetParameters(bestWeights);
                break;
            }
        }

        _cutsWeakEdges = true;
        _graphStepIsNext = false;
        IsFitted = true;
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
        if (!IsFitted)
            throw new InvalidOperationException("Generator must be fitted before generating data.");

        return SyntheticTensorOps<T>.GenerateInBlocks(numSamples, count =>
        {
            using var noGradient = new NoGradScope<T>();
            var latent = SeededNoiseTensors.StandardNormal<T>(new[] { count, _dataWidth * _options.LatentDimension }, _random);
            var rows = Decoder.Forward(latent).ToMatrix();
            return _scaler is not null
                ? _scaler.InverseTransform(rows)
                : (_transformer ?? throw new InvalidOperationException("The fitted table's encoding is missing.")).InverseTransform(rows);
        });
    }

    private Matrix<T> FitEncoding(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        // The fields change last: a table that is refused leaves a fitted generator as it was.
        TabularDataTransformer<T>? transformer = null;
        StandardTableScaler<T>? scaler = null;
        Matrix<T> encoded;
        if (_options.VGMModes > 0)
        {
            transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
            transformer.Fit(data, columns);
            encoded = transformer.Transform(data);
        }
        else
        {
            scaler = new StandardTableScaler<T>();
            scaler.Fit(data, columns);
            encoded = scaler.Transform(data);
        }

        (_transformer, _scaler) = (transformer, scaler);
        return encoded;
    }

    // The summed squared error of a row, with a drawn latent row as in training.
    private double ReconstructionError(Tensor<T> rows)
    {
        using var noGradient = new NoGradScope<T>();
        SetTrainingMode(false);
        var (mean, logVariance) = Encode(rows);
        var (kept, factor) = Decoder.Edges(_cutsWeakEdges);
        var decoded = Decoder.Decode(Draw(mean, logVariance, Noise(rows.Shape[0])), Decoder.Adjacency(kept), factor);
        return NumOps.ToDouble(Sum(Engine.TensorSquare(Engine.TensorSubtract(decoded, rows))).ToArray()[0]) / rows.Shape[0];
    }

    private void Shuffle(int[] order)
    {
        for (int i = order.Length - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }
    }

    #endregion

    #region Networks and training

    private (Tensor<T> Mean, Tensor<T> LogVariance) Encode(Tensor<T> rows)
    {
        var hidden = rows;
        for (int i = 0; i < Layers.Count - 3; i++) hidden = Layers[i].Forward(hidden);
        return (MeanHead.Forward(hidden), LogVarianceHead.Forward(hidden));
    }

    private Tensor<T> Draw(Tensor<T> mean, Tensor<T> logVariance, Tensor<T> noise)
        => Engine.TensorAdd(mean, Engine.TensorMultiply(
            Engine.TensorExp(Engine.TensorMultiplyScalar(logVariance, NumOps.FromDouble(0.5))), noise));

    private Tensor<T> Noise(int rows)
        => SeededNoiseTensors.StandardNormal<T>(new[] { rows, _dataWidth * _options.LatentDimension }, _random);

    private Tensor<T> Sum(Tensor<T> values)
        => Engine.ReduceSum(values, Enumerable.Range(0, values.Rank).ToArray(), keepDims: false);

    /// <summary>Encodes each row to its latent mean and decodes that.</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        EnsureSizedForInput(input);
        var (mean, _) = Encode(SyntheticTensorOps<T>.AsRows(input, _dataWidth));
        var (kept, factor) = Decoder.Edges(_cutsWeakEdges);
        return SyntheticTensorOps<T>.RestoreRows(Decoder.Decode(mean, Decoder.Adjacency(kept), factor), input);
    }

    /// <summary>One step on the rows: the autoencoder's and the graph's take turns.</summary>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        EnsureSizedForInput(input);
        bool graphStep = _graphStepIsNext;
        double klWeight = _options.KLWeight, sparsityWeight = _options.SparsityWeight, structureWeight = _options.StructureWeight;
        return new[]
        {
            new TrainingObjective<T>(
                () =>
                {
                    var rows = SyntheticTensorOps<T>.AsRows(input, _dataWidth);
                    var (kept, factor) = Decoder.Edges(_cutsWeakEdges);
                    return new[] { rows, SyntheticTensorOps<T>.AsRows(target, _dataWidth), Noise(rows.Shape[0]), kept, factor };
                },
                data => Loss(data, klWeight, sparsityWeight, structureWeight))
            {
                Optimizer = graphStep ? _graphOptimizer ?? _optimizer : _optimizer,
                Parameters = () => graphStep
                    ? new[] { Decoder.Graph }
                    : CollectModelTrainableTensors().Where(tensor => !ReferenceEquals(tensor, Decoder.Graph)).ToArray(),
                Settings = FormattableString.Invariant($"{graphStep},{klWeight:R},{sparsityWeight:R},{structureWeight:R}"),
                OnLoss = loss =>
                {
                    _graphStepIsNext = !graphStep;
                    RecordFitLoss(loss);
                },
            },
        };
    }

    // GoggleLoss: the summed squared error + alpha * KL + beta * the graph's mean entry.
    private Tensor<T> Loss(IReadOnlyList<Tensor<T>> data, double klWeight, double sparsityWeight, double structureWeight)
    {
        var (mean, logVariance) = Encode(data[0]);
        var adjacency = Decoder.Adjacency(data[3]);
        var decoded = Decoder.Decode(Draw(mean, logVariance, data[2]), adjacency, data[4]);
        var loss = Sum(Engine.TensorSquare(Engine.TensorSubtract(decoded, data[1])));

        var divergence = Sum(Engine.TensorSubtract(
            Engine.TensorSubtract(Engine.TensorAddScalar(logVariance, NumOps.One), Engine.TensorSquare(mean)),
            Engine.TensorExp(logVariance)));
        loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(divergence, NumOps.FromDouble(-0.5 * klWeight)));
        // Edges are never negative, so their sum is the L1 norm.
        loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Sum(adjacency), NumOps.FromDouble(sparsityWeight / adjacency.Length)));
        return structureWeight == 0.0
            ? loss
            : Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Cycles(adjacency), NumOps.FromDouble(structureWeight)));
    }

    // NOTEARS' measure of cycles, tr(exp(A∘A)) - n (Zheng et al. 2018), up to cycles of three columns: tr(M²)/2 + tr(M³)/6
    // with M the squared edges without the diagonal.
    private Tensor<T> Cycles(Tensor<T> adjacency)
    {
        int n = _dataWidth;
        var others = new T[n * n];
        for (int i = 0; i < others.Length; i++) others[i] = i % (n + 1) == 0 ? NumOps.Zero : NumOps.One;
        var squared = Engine.TensorSquare(Engine.TensorMultiply(adjacency, new Tensor<T>(new[] { n, n }, new Vector<T>(others))));
        var transposed = Engine.TensorTranspose(squared);
        var pairs = Sum(Engine.TensorMultiply(squared, transposed));
        var triples = Sum(Engine.TensorMultiply(Engine.TensorMatMul(squared, squared), transposed));
        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(pairs, NumOps.FromDouble(1.0 / 2.0)),
            Engine.TensorMultiplyScalar(triples, NumOps.FromDouble(1.0 / 6.0)));
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        T share = NumOps.FromDouble(1.0 / Math.Max(_columns.Count, 1));
        foreach (var column in _columns) importance[column.Name] = share;
        return importance;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["GeneratorType"] = "GOGGLE",
                ["LatentDimension"] = _options.LatentDimension,
                ["NumGNNLayers"] = _options.NumGNNLayers,
                ["HiddenDimension"] = _options.HiddenDimension,
                ["DataWidth"] = _dataWidth,
                ["IsFitted"] = IsFitted
            }
        };
    }

    #endregion
}
