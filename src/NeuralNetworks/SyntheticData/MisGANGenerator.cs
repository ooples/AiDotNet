using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// MisGAN: learns to generate complete rows, and the pattern of missing values, from a table with missing values.
/// </summary>
/// <remarks>
/// <para>
/// Two GANs share the work. The mask generator learns which values tend to be missing, and the data generator makes
/// complete rows; its rows are judged only after a generated mask has hidden some of their values, as the real rows'
/// missing values are hidden.
/// </para>
/// <para>
/// The networks and the training follow the authors' code (github.com/steveli/misgan, misgan.py with the fully connected
/// networks of mnist_generator.py and mnist_critic.py): generators of 256 and 512 units, critics of 512, 256 and 128, all
/// with ReLU; the Wasserstein loss with a gradient penalty of 10; four Adam optimizers (1e-4, betas 0.5 and 0.9); one
/// step of both generators after every five batches of critic steps; and a mask generator that also follows the data
/// critic, at a weight of 0.2. The authors generate images, whose pixels end in a sigmoid; a table's columns are encoded
/// as in CTGAN here, so the data generator ends in the tanh and softmax of that encoding.
/// </para>
/// <para>
/// <b>For Beginners:</b> Real tables have gaps, such as patients who skipped a test. MisGAN learns what the table would
/// look like without gaps, and which values tend to be missing. Mark missing values as NaN in the data.
/// </para>
/// <para>
/// Layers given in the architecture replace the data generator's.
/// </para>
/// <para>
/// Example:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 10, outputSize: 10);
/// var misgan = new MisGANGenerator&lt;double&gt;(architecture, new MisGANOptions&lt;double&gt; { Seed = 42 });
/// misgan.Fit(dataWithNaNs, columns);
/// var complete = misgan.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "MisGAN: Learning from Incomplete Data with Generative Adversarial Networks" (Li et al., ICLR 2019)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MisGAN: Learning from Incomplete Data with Generative Adversarial Networks",
    "https://arxiv.org/abs/1902.09599",
    Year = 2019,
    Authors = "Steven Cheng-Xian Li, Bo Jiang, Benjamin Marlin")]
public partial class MisGANGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    private readonly MisGANOptions<T> _options;
    // One dedicated optimizer per sub-network (Li et al. 2019 MisGAN trains four:
    // data discriminator, mask discriminator, data generator, mask generator).
    // See CTGANGenerator for why one shared AdamOptimizer corrupts moments across
    // networks of different parameter counts. StepOver takes the optimizer so
    // each network keeps its own moment state.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _dataGenOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _maskGenOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _dataDiscOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _maskDiscOptimizer;
    private readonly bool _dataGenOptimizerIsGiven;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private TabularDataTransformer<T>? _transformer;
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;
    private Random _random;

    // The networks beside the data generator, which is Layers. A critic's dropout layers are there only when it has dropout.
    private readonly List<DenseLayer<T>> _maskGenLayers = new();
    private readonly List<DenseLayer<T>> _dataDiscLayers = new();
    private readonly List<DropoutLayer<T>> _dataDiscDropoutLayers = new();
    private readonly List<DenseLayer<T>> _maskDiscLayers = new();
    private readonly List<DropoutLayer<T>> _maskDiscDropoutLayers = new();

    // misgan.py's temperature of the mask generator's sigmoid and its weight of the data critic, alpha.
    private const double MaskTemperature = 0.66;
    private const double DataCriticWeight = 0.2;

    // Whether custom layers are being used for the data generator
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the MisGAN-specific options.
    /// </summary>
    public new MisGANOptions<T> Options => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new MisGAN generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">MisGAN-specific options for generator and discriminator configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a MisGAN network.
    ///
    /// If you provide custom layers in the architecture, those will be used directly
    /// for the data generator network. If not, the network will create industry-standard
    /// MisGAN data generator layers based on the original research paper specifications.
    ///
    /// The data discriminator, mask generator, and mask discriminator are always created
    /// internally and are not user-overridable.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public MisGANGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public MisGANGenerator(NeuralNetworkArchitecture<T> architecture,
        MisGANOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new MisGANOptions<T>()).MaxGradNorm)
    {
        _options = options;
        // Through the base's Options: that is what seeds the layer-initialization scope from Options.Seed, so the four
        // sub-networks InitializeLayers builds get reproducible weights.
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _dataGenOptimizer = optimizer ?? CreateAdam();
        _dataGenOptimizerIsGiven = optimizer is not null;
        _maskGenOptimizer = CreateAdam();
        _dataDiscOptimizer = CreateAdam();
        _maskDiscOptimizer = CreateAdam();
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        InitializeLayers();
    }

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreateAdam()
        => new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            Beta1 = 0.5,
            Beta2 = 0.9,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });

    #region Layer Initialization

    /// <summary>Builds the four networks for the architecture's number of outputs.</summary>
    protected override void InitializeLayers() => BuildNetworks(Architecture.OutputSize);

    private void BuildNetworks(int width)
    {
        _dataWidth = width;
        int noise = _options.EmbeddingDimension;
        int[] generator = _options.HiddenDimensions;
        // The authors' critics (512, 256, 128) go through the generators' widths (256, 512) backwards and halve the last.
        int[] critic = generator.Length == 0
            ? []
            : Enumerable.Reverse(generator).Concat(new[] { Math.Max(1, generator[0] / 2) }).ToArray();

        Layers.Clear();
        _usingCustomLayers = Architecture.Layers is { Count: > 0 };
        if (_usingCustomLayers) Layers.AddRange(Architecture.Layers!);
        else Layers.AddRange(Stack(noise, generator, width));
        Replace(_maskGenLayers, Stack(noise, generator, width));
        Replace(_dataDiscLayers, Stack(width, critic, 1));
        Replace(_maskDiscLayers, Stack(width, critic, 1));
        Replace(_dataDiscDropoutLayers, Dropouts(critic.Length));
        Replace(_maskDiscDropoutLayers, Dropouts(critic.Length));

        static void Replace<TLayer>(List<TLayer> list, IEnumerable<TLayer> layers)
        {
            list.Clear();
            list.AddRange(layers);
        }
    }

    // Linear layers with torch's default initialization, with a ReLU after all but the last (fcnet.py).
    private static List<DenseLayer<T>> Stack(int inputs, int[] hidden, int outputs)
    {
        var layers = hidden.Select(size => Linear(size, new ReLUActivation<T>())).ToList();
        layers.Add(Linear(outputs, new IdentityActivation<T>()));
        ResolveChain(layers, inputs);
        return layers;
    }

    private static DenseLayer<T> Linear(int size, IActivationFunction<T> activation)
        => new(size, activation, new TorchDefaultInitializationStrategy<T>());

    private IEnumerable<DropoutLayer<T>> Dropouts(int count)
        => _options.DiscriminatorDropout > 0
            ? Enumerable.Range(0, count).Select(_ => new DropoutLayer<T>(_options.DiscriminatorDropout))
            : [];

    /// <summary>
    /// None for the default generator, whose first layer reads noise and not the architecture's input; its layers have their
    /// sizes already. Given layers follow the architecture.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape()
        => _usingCustomLayers ? base.TryGetArchitectureInputShape() : null;

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        // The authors drop a last batch that is not full.
        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, data.Rows));
        int criticSteps = Math.Max(1, _options.DiscriminatorSteps);
        long criticBatches = (long)epochCount * (data.Rows / batchSize);
        RequireRowMakerEpochs((int)Math.Min(int.MaxValue, criticBatches / criticSteps),
            $"The fit has {criticBatches} batches, and the generators step once after {criticSteps}. Use more epochs, a smaller "
            + $"{nameof(_options.BatchSize)} or a smaller {nameof(_options.DiscriminatorSteps)}.");
        // Li et al. 2019: the missing entries of the data are the mask, m = 1 - isnan(x), and the data networks
        // see only the observed part x ⊙ m. The mask was a fresh Bernoulli(1 - MissingRate) draw per row, unrelated
        // to the data, and the data's NaNs flowed into the transformer and the networks.
        var (filled, observedColumns) = FillMissingForEncoding(data);
        var transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
        transformer.Fit(filled, columns);
        var observedMask = ExpandMask(transformer, observedColumns, columns.Count);
        var transformedData = Engine.TensorMultiply(
            Tensor<T>.FromMatrix(transformer.Transform(filled)), Tensor<T>.FromMatrix(observedMask)).ToMatrix();
        // The fields change last: a table that is refused leaves a fitted generator as it was.
        _columns = columns.ToList();
        _transformer = transformer;

        // A second fit starts over, also after one that was cancelled; weights given before the first one are trained on when
        // they fit the encoded table.
        bool again = NextFitStartsOver;
        if (again || _dataWidth != transformedData.Columns)
            BuildFromConstructionSequence(() => BuildNetworks(transformedData.Columns));
        if (again)
        {
            if (!_dataGenOptimizerIsGiven) _dataGenOptimizer = CreateAdam();
            _maskGenOptimizer = CreateAdam();
            _dataDiscOptimizer = CreateAdam();
            _maskDiscOptimizer = CreateAdam();
        }

        var rows = Tensor<T>.FromMatrix(transformedData);
        var masks = Tensor<T>.FromMatrix(observedMask);
        int criticUpdates = 0;
        var order = Enumerable.Range(0, data.Rows).ToArray();
        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochCount; epoch++)
            {
                if (!BeginFitEpoch(epoch, epochCount)) break;
                bool generatorsStepped = false;
                for (int i = order.Length - 1; i > 0; i--)
                {
                    int j = _random.Next(i + 1);
                    (order[i], order[j]) = (order[j], order[i]);
                }

                for (int start = 0; start + batchSize <= order.Length; start += batchSize)
                {
                    var indices = order.Skip(start).Take(batchSize).ToArray();
                    TrainCritics(SyntheticTensorOps<T>.GatherRows(rows, indices, _dataWidth), SyntheticTensorOps<T>.GatherRows(masks, indices, _dataWidth));
                    if (++criticUpdates < criticSteps) continue;
                    criticUpdates = 0;
                    TrainGenerators(batchSize);
                    generatorsStepped = true;
                }

                EndFitEpoch(trainsRowMaker: generatorsStepped);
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
            using var cancellation = AiDotNet.Helpers.BuildCancellation.Enter(cancellationToken);
            Fit(data, columns, epochCount);
        }, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _transformer is null)
        {
            throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");
        }

        var transformer = _transformer;
        return SyntheticTensorOps<T>.GenerateInBlocks(numSamples, count =>
        {
            using var noGradient = new NoGradScope<T>();
            return transformer.InverseTransform(DataGeneratorForward(Noise(count)).ToMatrix());
        });
    }

    #endregion

    #region Networks and training

    private Tensor<T> Noise(int rows)
        => SeededNoiseTensors.StandardNormal<T>(new[] { rows, _options.EmbeddingDimension }, _random);

    private Tensor<T> DataGeneratorForward(Tensor<T> noise)
    {
        var rows = noise;
        foreach (var layer in Layers) rows = layer.Forward(rows);
        return _usingCustomLayers ? rows : ApplyOutputActivations(rows);
    }

    private Tensor<T> MaskGeneratorForward(Tensor<T> noise)
    {
        var mask = noise;
        foreach (var layer in _maskGenLayers) mask = layer.Forward(mask);
        return Engine.TensorSigmoid(Engine.TensorMultiplyScalar(mask, NumOps.FromDouble(1.0 / MaskTemperature)));
    }

    private static Tensor<T> CriticForward(List<DenseLayer<T>> layers, List<DropoutLayer<T>> dropouts, Tensor<T> rows)
    {
        for (int i = 0; i < layers.Count; i++)
        {
            rows = layers[i].Forward(rows);
            if (i < dropouts.Count) rows = dropouts[i].Forward(rows);
        }
        return rows;
    }

    private Tensor<T> DataCritic(Tensor<T> rows) => CriticForward(_dataDiscLayers, _dataDiscDropoutLayers, rows);

    private Tensor<T> MaskCritic(Tensor<T> masks) => CriticForward(_maskDiscLayers, _maskDiscDropoutLayers, masks);

    /// <summary>
    /// One step of both critics: the data critic on the rows with their missing values at zero against generated rows under
    /// generated masks, the mask critic on the rows' masks against the same generated masks.
    /// </summary>
    private void TrainCritics(Tensor<T> maskedRows, Tensor<T> masks)
    {
        int count = maskedRows.Shape[0];
        Tensor<T> madeMasks, madeRows;
        using (new NoGradScope<T>())
        {
            madeMasks = MaskGeneratorForward(Noise(count));
            madeRows = Engine.TensorMultiply(DataGeneratorForward(Noise(count)), madeMasks);
        }

        CriticStep(_dataDiscLayers, maskedRows, madeRows, DataCritic, _dataDiscOptimizer);
        CriticStep(_maskDiscLayers, masks, madeMasks, MaskCritic, _maskDiscOptimizer);
    }

    // CriticUpdater (utils.py): the made rows' mean score minus the real ones', plus the gradient penalty.
    private void CriticStep(IReadOnlyList<ILayer<T>> layers, Tensor<T> real, Tensor<T> made,
        Func<Tensor<T>, Tensor<T>> critic, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        int[] shape = real.Shape.ToArray(), mixShape = [shape[0], 1];
        int length = real.Length;
        double weight = _options.GradientPenaltyWeight;
        var mix = new Tensor<T>(mixShape);
        ConversionsHelper.FillFromSamples(mix.AsWritableSpan(), _random.NextDouble);
        StepOver(layers, StepInputPacking<T>.Pack(real, made, mix), step =>
        {
            var realRows = StepInputPacking<T>.Slice(step, 0, shape);
            var madeRows = StepInputPacking<T>.Slice(step, length, shape);
            var distance = Engine.TensorSubtract(Mean(critic(madeRows)), Mean(critic(realRows)));
            if (weight == 0.0) return distance;
            var penalty = WassersteinCriticStep<T>.GradientPenalty(
                Engine, realRows, madeRows, critic, StepInputPacking<T>.Slice(step, 2 * length, mixShape));
            return Engine.TensorAdd(distance, Engine.TensorMultiplyScalar(penalty, NumOps.FromDouble(weight)));
        }, optimizer);
    }

    /// <summary>
    /// One step of the data generator against the data critic, then, on new noise, one of the mask generator against the mask
    /// critic and, at a weight of 0.2, the data critic.
    /// </summary>
    private void TrainGenerators(int count)
    {
        StepOver(Layers, StepInputPacking<T>.Pack(Noise(count), Noise(count)), noise =>
        {
            var (dataNoise, maskNoise) = Parts(noise);
            return Engine.TensorNegate(Mean(DataCritic(
                Engine.TensorMultiply(DataGeneratorForward(dataNoise), MaskGeneratorForward(maskNoise)))));
        }, _dataGenOptimizer);

        StepOver(_maskGenLayers, StepInputPacking<T>.Pack(Noise(count), Noise(count)), noise =>
        {
            var (dataNoise, maskNoise) = Parts(noise);
            var made = MaskGeneratorForward(maskNoise);
            var rowScore = Mean(DataCritic(Engine.TensorMultiply(DataGeneratorForward(dataNoise), made)));
            return Engine.TensorNegate(Engine.TensorAdd(
                Mean(MaskCritic(made)), Engine.TensorMultiplyScalar(rowScore, NumOps.FromDouble(DataCriticWeight))));
        }, _maskGenOptimizer);

        (Tensor<T> Data, Tensor<T> Mask) Parts(Tensor<T> packed)
        {
            int[] shape = [count, _options.EmbeddingDimension];
            return (StepInputPacking<T>.Slice(packed, 0, shape), StepInputPacking<T>.Slice(packed, shape[0] * shape[1], shape));
        }
    }

    // One step on the tensors of the given layers; whatever changes from step to step comes in through the data.
    private void StepOver(IReadOnlyList<ILayer<T>> layers, Tensor<T> data, Func<Tensor<T>, Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        var trainable = TapeTrainingStep<T>.CollectParameters(layers);
        if (trainable.Count == 0) return;
        LastLoss = FusedTrainingStep<T>.Step(
            this, layers.OfType<ITrainableLayer<T>>().ToList(), data, data,
            forward: objective,
            computeLoss: (loss, _) => loss,
            optimizer: optimizer,
            maxGradNorm: _options.MaxGradNorm,
            extraTensors: trainable);
    }

    private Tensor<T> Sum(Tensor<T> values)
        => Engine.ReduceSum(values, Enumerable.Range(0, values.Rank).ToArray(), keepDims: false);

    private Tensor<T> Mean(Tensor<T> values)
        => Engine.ReduceMean(values, Enumerable.Range(0, values.Rank).ToArray(), keepDims: false);

    #endregion

    #region NeuralNetworkBase Required Overrides

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return DataGeneratorForward(input);
    }

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // The full adversarial training (data + mask GANs) runs in Fit. This
        // single-step entry point trains the data generator (the Layers chain,
        // i.e. what Predict runs) to reconstruct the target via a tape-connected
        // step, satisfying the NeuralNetworkBase training contract. The previous
        // body was a no-op, so the generated training invariants saw no change.
        SetTrainingMode(true);
        try
        {
            // Honor the ctor-supplied / task-default loss function (tape-connected) rather than hardcoding squared
            // error; fall back to the squared error only if the configured loss does not expose a tape implementation.
            var packed = StepInputPacking<T>.Pack(input, expectedOutput);
            int[] inputShape = input._shape;
            int inputLength = input.Length;
            int targetLength = expectedOutput.Length;
            StepOver(Layers, packed, step =>
            {
                var output = DataGeneratorForward(StepInputPacking<T>.Slice(step, 0, inputShape));
                var flatOut = output.Rank == 1 ? output : Engine.Reshape(output, new[] { output.Length });
                var target = StepInputPacking<T>.Slice(step, inputLength, new[] { targetLength });
                return LossFunction is LossFunctions.LossFunctionBase<T> tapeLoss
                    ? tapeLoss.ComputeTapeLoss(flatOut, target)
                    : Sum(Engine.TensorSquare(Engine.TensorSubtract(flatOut, target)));
            }, ResolveCustomStepOptimizer(_dataGenOptimizer));
        }
        finally
        {
            SetTrainingMode(false);
        }

        return true;
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        // The critics are outside Layers, so the base does not reach their dropout.
        foreach (var drop in _dataDiscDropoutLayers) drop.SetTrainingMode(isTraining);
        foreach (var drop in _maskDiscDropoutLayers) drop.SetTrainingMode(isTraining);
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
                ["generator_type"] = "MisGAN",
                ["embedding_dimension"] = _options.EmbeddingDimension,
                ["hidden_dimensions"] = _options.HiddenDimensions,
                ["gradient_penalty_weight"] = _options.GradientPenaltyWeight,
                ["is_fitted"] = IsFitted,
                ["data_width"] = _dataWidth,
                ["using_custom_layers"] = _usingCustomLayers
            }
        };
    }

    #endregion

    #region Activation Functions

    private Tensor<T> ApplyOutputActivations(Tensor<T> output)
    {
        if (_transformer is null) return output;

        // Every row of a [rows, width] output on its own; a vector is one row.
        int width = SyntheticTensorOps<T>.FeatureCount(output);
        int rowCount = width == 0 ? 0 : output.Length / width;
        var rows = Engine.Reshape(output, new[] { rowCount, width });
        var blocks = new List<Tensor<T>>();
        int idx = 0;
        for (int col = 0; col < _columns.Count && idx < width; col++)
        {
            var transform = _transformer.GetTransformInfo(col);
            if (transform.IsContinuous)
            {
                // tanh on the normalized value scalar.
                blocks.Add(Engine.TensorTanh(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, 1 })));
                idx++;
                int numModes = transform.Width - 1;
                if (numModes > 0)
                {
                    blocks.Add(Engine.TensorSoftmax(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, numModes }), axis: 1));
                    idx += numModes;
                }
            }
            else
            {
                blocks.Add(Engine.TensorSoftmax(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, transform.Width }), axis: 1));
                idx += transform.Width;
            }
        }

        if (blocks.Count == 0) return output;
        if (idx < width) blocks.Add(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, width - idx }));
        return SyntheticTensorOps<T>.RestoreRows(Engine.TensorConcatenate(blocks.ToArray(), axis: 1), output);
    }


    #endregion

    #region Helpers

    /// <summary>
    /// The data with each missing (NaN) entry replaced by a value drawn uniformly from the observed entries of its
    /// column, and the [rows, columns] observed mask m = 1 - isnan(x). The replacements only let the transformer fit
    /// and encode complete rows; the mask zeroes their encodings before any network sees them, and drawing them from
    /// the observed values keeps each column's fitted marginal that of its observed entries.
    /// </summary>
    /// <exception cref="ArgumentException">A column has no observed value.</exception>
    private (Matrix<T> Filled, Tensor<T> Observed) FillMissingForEncoding(Matrix<T> data)
    {
        var engine = Engine;
        int rows = data.Rows;
        var x = Tensor<T>.FromMatrix(data);
        var missing = engine.TensorWhere(engine.TensorIsNan(x),
            Tensor<T>.CreateDefault(x.Shape.ToArray(), NumOps.One), Tensor<T>.CreateDefault(x.Shape.ToArray(), NumOps.Zero));
        var filledColumns = new Tensor<T>[data.Columns];
        for (int col = 0; col < data.Columns; col++)
        {
            var column = engine.Reshape(engine.TensorNarrow(x, 1, col, 1).Contiguous(), new[] { rows });
            var columnMissing = engine.Reshape(engine.TensorNarrow(missing, 1, col, 1).Contiguous(), new[] { rows });
            int[] missingRows = engine.TensorNonzero(columnMissing).ToArray();
            int[] observedRows = engine.TensorNonzero(SafeNot(columnMissing)).ToArray();
            if (observedRows.Length == 0)
                throw new ArgumentException($"Column {col} has no observed value, so MisGAN cannot learn it.", nameof(data));

            var source = new int[rows];
            for (int r = 0; r < rows; r++) source[r] = r;
            foreach (int r in missingRows) source[r] = observedRows[_random.Next(observedRows.Length)];
            filledColumns[col] = engine.Reshape(
                engine.TensorIndexSelect(column, new Tensor<int>(new[] { rows }, new Vector<int>(source)), 0), new[] { rows, 1 });
        }

        var filled = data.Columns == 1 ? filledColumns[0] : engine.TensorConcatenate(filledColumns, 1);
        return (filled.ToMatrix(), SafeNot(missing));
    }

    private Tensor<T> SafeNot(Tensor<T> mask) => Engine.ScalarMinusTensor(NumOps.One, mask);

    /// <summary>
    /// Spreads the [rows, columns] observed mask over the transformed layout: every encoded slot of a column (its
    /// normalized value and mode indicators, or its one-hot) carries the column's mask.
    /// </summary>
    private Matrix<T> ExpandMask(TabularDataTransformer<T> transformer, Tensor<T> observedColumns, int columnCount)
    {
        var engine = Engine;
        int rows = observedColumns.Shape[0];
        var parts = new Tensor<T>[columnCount];
        for (int col = 0; col < columnCount; col++)
        {
            var info = transformer.GetTransformInfo(col);
            parts[col] = engine.TensorBroadcastTo(
                engine.TensorNarrow(observedColumns, 1, col, 1).Contiguous(), new[] { rows, info.Width });
        }

        var expanded = columnCount == 1 ? parts[0] : engine.TensorConcatenate(parts, 1);
        return expanded.Contiguous().ToMatrix();
    }

    #endregion

}
