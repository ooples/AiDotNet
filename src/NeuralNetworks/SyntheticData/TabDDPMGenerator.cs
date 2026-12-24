using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing.PowerTransforms;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TabDDPM: writes new rows of a table by starting from noise and removing it step by step.
/// </summary>
/// <remarks>
/// <para>
/// Kotelnikov et al. 2023, "TabDDPM: Modelling Tabular Data with Diffusion Models", as in the authors' code. Numeric columns are
/// mapped to a normal distribution by their quantiles and get Gaussian noise; categorical columns are redrawn at random. One
/// network of plain linear layers learns to undo both, on whole batches of rows.
/// </para>
/// <para>
/// <b>Real values are repeated in short columns:</b> a numeric column with at most 32 different values, all whole numbers, counts
/// as a list of those values, as in the authors' code. A new cell there gets the nearest value of the table, never one in between.
/// So the new rows show real values of the table, and a rare one (the age of a single person, say) can come up too. Remove or
/// group such values first if they must not be seen. The category labels of a column are real values as well.
/// </para>
/// <para>
/// <see cref="TabDDPMOptions{T}.Process"/> switches to variational flow matching (TabbyFlow, Guzman-Cordero et al. 2025), which
/// writes rows in far fewer passes through the network. <see cref="TabDDPMOptions{T}.TargetColumn"/> names a class that steers
/// the other columns; <c>Generate</c> can then write rows of a chosen class.
/// </para>
/// <para>
/// A table too large for memory can come from a streaming data loader through <c>AiModelBuilder</c>: each sample is one row and
/// its own target. The generator first reads the columns, a few at a time if they don't all fit, and then trains on batches.
/// </para>
/// <para>
/// Your own layers in the architecture replace the hidden layers. They take rows of the noisy values, a code of the time
/// (<see cref="TabDDPMOptions{T}.TimestepEmbeddingDimension"/> values) and, with a target column, the one-hot code of the class;
/// one linear layer is added after them. <c>Predict</c> answers with the network's output for noisy rows: the values of a
/// row (numeric ones first, then a one-hot code per category), optionally followed by the time and the class code. Without
/// these the time is 0.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of a photo that gets grainier until only static is left. The network practises the way back, and
/// then turns fresh static into a new photo. Here the photo is a row of your table.
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 3, outputSize: 3);
/// var generator = new TabDDPMGenerator&lt;double&gt;(architecture, new TabDDPMOptions&lt;double&gt; { TrainingSteps = 5000 });
/// generator.Fit(table, columns);
/// var rows = generator.Generate(1000);
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabDDPM: Modelling Tabular Data with Diffusion Models",
    "https://arxiv.org/abs/2209.15421",
    Year = 2023,
    Authors = "Akim Kotelnikov, Dmitry Baranchuk, Ivan Rubachev, Artem Babenko")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, WeightDecay = 1e-5, ReferenceBatchSize = 4096,
    Source = "The authors' starting configuration, exp/*/config.toml of yandex-research/tab-ddpm: AdamW, learning rate 0.001, weight "
        + "decay 0.00001, batches of 4096. The paper searches all three for each table.")]
public partial class TabDDPMGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>
{
    // The most different whole values of a numeric column that new rows copy instead of filling the gaps between them.
    private const int FewValues = 32;

    private readonly TabDDPMOptions<T> _options;
    private readonly bool _ownsOptimizer;
    private Random _random;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // Kept across the steps of a fit: its plan holds the optimizer's state.
    [Scratch]
    private MultiSlotFusedStep<T>? _fusedMultiSlotStep;

    [Scratch]
    private TabularNoiseProcess<T>? _process;

    // The quantiles of each numeric column, [columns, quantiles].
    [FittedParameter(InputSized = true)]
    private Tensor<T> _quantiles = new(new[] { 0, 0 });

    // How many values a numeric column has when new rows copy them, otherwise 0, [1, columns]; and those values, [columns, 32].
    [FittedParameter(InputSized = true)]
    private Tensor<T> _valueCounts = new(new[] { 1, 0 });
    [FittedParameter(InputSized = true)]
    private Tensor<T> _values = new(new[] { 0, FewValues });

    // The share of each class in the table, [1, classes].
    [FittedParameter(InputSized = true)]
    private Tensor<T> _classShares = new(new[] { 1, 0 });

    /// <summary>The settings of the generator.</summary>
    public new TabDDPMOptions<T> Options => _options;

    /// <summary>Creates a generator with the authors' starting configuration.</summary>
    public TabDDPMGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    /// <summary>Creates a generator.</summary>
    /// <param name="architecture">The number of columns, and your own hidden layers if you want any.</param>
    /// <param name="options">The settings, or null for the authors' starting configuration.</param>
    /// <param name="optimizer">The optimizer, or null for the authors' AdamW with a learning rate that falls to 0.</param>
    /// <param name="lossFunction">Not used by the training, whose loss belongs to the method.</param>
    /// <exception cref="ArgumentException">A setting has a value the generator can't work with.</exception>
    public TabDDPMGenerator(NeuralNetworkArchitecture<T> architecture,
        TabDDPMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabDDPMOptions<T>()).MaxGradNorm)
    {
        options.Validate();
        _options = options;
        base.Options = _options;
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);
        InitializeLayers();
        _ownsOptimizer = optimizer is null;
        _optimizer = optimizer ?? CreateOptimizer(_options.TrainingSteps);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _fusedMultiSlotStep?.Dispose();
            _fusedMultiSlotStep = null;
        }

        base.Dispose(disposing);
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(int steps)
    {
        bool clips = _options.MaxGradNorm > 0;
        var settings = new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            WeightDecay = _options.WeightDecay,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = clips,
            // The authors lower the rate after each step by the number of steps before it, so the first two steps share a rate.
            LearningRateScheduler = new SequentialLRScheduler(
                new ILearningRateScheduler[]
                {
                    new ConstantLRScheduler(_options.LearningRate),
                    new PolynomialLRScheduler(_options.LearningRate, steps),
                },
                new[] { 1 }),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        };
        if (clips) settings.MaxGradientNorm = _options.MaxGradNorm;
        return PaperOptimizerFactory.VerifyHandBuilt(this, new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, settings));
    }

    /// <inheritdoc/>
    protected override void InitializeLayers() => BuildLayers(Architecture.CalculatedInputSize, 0);

    private bool HasCustomLayers => Architecture.Layers is { Count: > 0 };

    private void BuildLayers(int rowWidth, int classCount)
    {
        Layers.Clear();
        if (Architecture.Layers is { Count: > 0 } custom)
        {
            Layers.AddRange(custom);
            Layers.Add(new DenseLayer<T>(rowWidth, new IdentityActivation<T>() as IActivationFunction<T>));
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabDDPMLayers(rowWidth, classCount, _options));
        }
    }

    /// <inheritdoc/>
    protected override int DefaultEpochs => 0;

    /// <inheritdoc/>
    protected override SyntheticDataGeneratorOptions<T> GeneratorOptions => _options;

    /// <inheritdoc/>
    protected override bool SupportsConditions => _options.TargetColumn is not null;

    private int ClassCount => Columns.Count > 0 && _options.TargetColumn is { } target ? Columns[target].NumCategories : 0;

    /// <summary>The way from noise to rows of the fitted table.</summary>
    internal TabularNoiseProcess<T> Process => _process ??= CreateProcess(
        Columns.Count(column => column.IsNumerical), CategoricalColumns().Select(column => Columns[column].NumCategories).ToArray());

    private TabularNoiseProcess<T> CreateProcess(int numbers, int[] cardinalities)
        => _options.Process == TabularGenerationProcess.VariationalFlowMatching
            ? new TabularFlowMatching<T>(numbers, cardinalities)
            : new TabularDiffusion<T>(numbers, cardinalities, _options.NumTimesteps, _options.BetaSchedule, _options.BetaStart, _options.BetaEnd);

    private int[] NumericColumns() => Enumerable.Range(0, Columns.Count).Where(column => Columns[column].IsNumerical).ToArray();

    // Without the class, which the network is told and doesn't write.
    private int[] CategoricalColumns() => Enumerable.Range(0, Columns.Count)
        .Where(column => Columns[column].IsCategorical && column != _options.TargetColumn).ToArray();

    /// <inheritdoc/>
    protected override void CheckFit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs)
    {
        CheckTarget(columns);
    }

    private void CheckTarget(IReadOnlyList<ColumnMetadata> columns)
    {
        if (_options.TargetColumn is not { } target) return;
        if (target >= columns.Count)
            throw new ArgumentException(
                $"{nameof(TabDDPMOptions<T>.TargetColumn)} is {target}, but the table has {columns.Count} columns, counted from 0.", nameof(columns));
        if (!columns[target].IsCategorical)
            throw new ArgumentException(
                $"{nameof(TabDDPMOptions<T>.TargetColumn)} names column '{columns[target].Name}', which is numeric. Only a categorical "
                + "column can steer the others; leave the setting out and the column is learned with them.", nameof(columns));
        if (columns.Count == 1)
            throw new ArgumentException("The table needs another column besides the target column.", nameof(columns));
    }

    /// <inheritdoc/>
    protected override void FitInternal(
        Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs, CancellationToken cancellationToken)
    {
        LearnColumns(0, data, columns);
        var table = WithMappedNumbers(Tensor<T>.FromMatrix(data));
        Train(data.Rows, epochs, Batches, cancellationToken);

        IEnumerable<(Tensor<T>, int)> Batches(int size)
        {
            var order = Enumerable.Range(0, data.Rows).OrderBy(_ => _random.Next()).ToArray();
            for (int first = 0; first < order.Length; first += size)
            {
                int count = Math.Min(size, order.Length - first);
                var rows = new int[size];
                Array.Copy(order, first, rows, 0, count);
                yield return (Engine.TensorIndexSelect(table, new Tensor<int>(rows, new[] { size }), 0).Contiguous(), count);
            }
        }
    }

    /// <inheritdoc/>
    private protected override bool ReadsStreams => true;

    /// <inheritdoc/>
    private protected override void LearnColumns(int first, Matrix<T> cells, IReadOnlyList<ColumnMetadata> columns)
    {
        if (first == 0)
        {
            _quantiles = new Tensor<T>(new[] { 0, 0 });
            _valueCounts = new Tensor<T>(new[] { 1, 0 });
            _values = new Tensor<T>(new[] { 0, FewValues });
            _classShares = new Tensor<T>(new[] { 1, 0 });
        }

        var numeric = Enumerable.Range(0, columns.Count).Where(column => columns[column].IsNumerical).ToArray();
        if (numeric.Length > 0) LearnNumbers(Pick(Tensor<T>.FromMatrix(cells), numeric).ToMatrix());
        int target = (_options.TargetColumn ?? -1) - first;
        if (target < 0 || target >= columns.Count || !columns[target].IsCategorical) return;
        var classes = Codes(Tensor<T>.FromMatrix(cells), target, columns[target].NumCategories);
        _classShares = Engine.Reshape(Engine.ReduceMean(classes, new[] { 0 }, keepDims: true), new[] { 1, classes.Shape[1] }).Contiguous();
    }

    /// <inheritdoc/>
    private protected override void FitStreamInternal(StreamedTable<T> table, CancellationToken cancellationToken)
    {
        CheckTarget(Columns);
        Train(table.Rows, 0, Batches, cancellationToken);

        IEnumerable<(Tensor<T>, int)> Batches(int size)
        {
            foreach (var block in table.Batches(size, _random.Next()))
            {
                var rows = Tensor<T>.FromMatrix(GeneratorTable<T>.Encode(block, Columns, allowMissing: false));
                if (block.Rows < size)
                    rows = Engine.TensorIndexSelect(rows, new Tensor<int>(
                        Enumerable.Range(0, size).Select(row => row < block.Rows ? row : 0).ToArray(), new[] { size }), 0).Contiguous();
                yield return (WithMappedNumbers(rows), block.Rows);
            }
        }
    }

    // Trains on batches of rows with mapped numbers and category numbers. A pass hands out every row once. Every batch has the
    // same size, so one compiled plan serves them all: the last one of a pass is filled up with rows that don't count.
    private void Train(int rowCount, int epochs, Func<int, IEnumerable<(Tensor<T> Rows, int Count)>> pass, CancellationToken cancellationToken)
    {
        var numericColumns = NumericColumns();
        var categoricalColumns = CategoricalColumns();
        _process = CreateProcess(numericColumns.Length, categoricalColumns.Select(column => Columns[column].NumCategories).ToArray());
        BuildFromConstructionSequence(() => BuildLayers(_process.NumberCount + _process.CategoryWidth, ClassCount));

        int batchSize = Math.Min(_options.BatchSize, rowCount);
        int batches = (rowCount + batchSize - 1) / batchSize;
        int steps = epochs == 0 ? _options.TrainingSteps : checked(epochs * batches);
        int passes = (steps + batches - 1) / batches;
        StartTraining(steps);

        SetTrainingMode(true);
        try
        {
            int step = 0;
            for (int passed = 0; passed < passes; passed++)
            {
                foreach (var (rows, count) in pass(batchSize))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var weights = Enumerable.Range(0, batchSize).Select(row => row < count ? 1.0 / count : 0.0).ToArray();
                    var numbers = numericColumns.Length == 0 ? new Tensor<T>(new[] { batchSize, 0 }) : Pick(rows, numericColumns);
                    var drawn = _process.Draw(numbers, CategoryCodes(rows, categoricalColumns), weights, (double)passed / passes, _random);
                    TrainStep(drawn, _options.TargetColumn is { } target ? Codes(rows, target, ClassCount) : null);
                    if (++step == steps) break;
                }
            }
        }
        finally
        {
            SetTrainingMode(false);
        }
    }

    private Tensor<T> Pick(Tensor<T> table, int[] columns)
        => Engine.TensorIndexSelect(table, new Tensor<int>(columns, new[] { columns.Length }), 1).Contiguous();

    private Tensor<T> WithMappedNumbers(Tensor<T> table)
    {
        var numericColumns = NumericColumns();
        if (numericColumns.Length == 0) return table;
        var parts = Enumerable.Range(0, Columns.Count).Select(column => Engine.TensorNarrow(table, 1, column, 1)).ToArray();
        var mapped = MapNumbers(Pick(table, numericColumns));
        for (int i = 0; i < numericColumns.Length; i++) parts[numericColumns[i]] = Engine.TensorNarrow(mapped, 1, i, 1);
        return Engine.TensorConcatenate(parts, axis: 1);
    }

    /// <summary>Starts the optimizer afresh for a number of steps.</summary>
    internal void StartTraining(int steps)
    {
        _fusedMultiSlotStep?.Dispose();
        _fusedMultiSlotStep = null;
        if (_ownsOptimizer) _optimizer = CreateOptimizer(steps);
    }

    /// <summary>One step of the optimizer on the loss of the network's answer.</summary>
    internal void TrainStep(TabularNoiseProcess<T>.TrainingBatch batch, Tensor<T>? classes)
    {
        var input = NetworkInput(batch.Rows, batch.Times, classes);
        var process = Process;
        if (DistributedCoordinator is null && TryMapToFusedOptimizerConfig(_optimizer, out _))
        {
            var slots = new List<Tensor<T>>(batch.Targets.Length + 1) { input };
            slots.AddRange(batch.Targets);
            _fusedMultiSlotStep ??= new MultiSlotFusedStep<T>(this);
            if (_fusedMultiSlotStep.TryStep(CollectModelTrainableTensors, null, slots, tensors => Run(tensors[0]),
                    (output, tensors) => process.Loss(output, tensors.Skip(1).ToArray()), _optimizer, out _))
                return;
        }

        DistributedCoordinator?.EnsureInitialParametersSynchronized(CollectModelTrainableTensors(), InvalidateLayerWeightCaches);
        using var tape = new GradientTape<T>();
        BackwardAndStepOnPrecomputedLoss(tape, process.Loss(Run(input), batch.Targets), _optimizer);
    }

    private Tensor<T> Run(Tensor<T> input)
    {
        foreach (var layer in Layers) input = layer.Forward(input);
        return input;
    }

    // What the layers take: the row, the time and the class code; own layers get the time as its code.
    private Tensor<T> NetworkInput(Tensor<T> rows, Tensor<T> times, Tensor<T>? classes)
    {
        int width = _options.TimestepEmbeddingDimension;
        var time = HasCustomLayers
            ? TabularDenoiserLayer<T>.TimeCode(Engine, times, TabularDenoiserLayer<T>.TimeFrequencies(Engine, width), width)
            : times;
        return Engine.TensorConcatenate(classes is null ? new[] { rows, time } : new[] { rows, time, classes }, axis: 1);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        int rowWidth = Columns.Count == 0 ? Architecture.CalculatedInputSize : Process.NumberCount + Process.CategoryWidth;
        int classCount = ClassCount, width = rows.Shape[rows.Rank - 1], count = rows.Shape[0];
        if (rows.Rank != 2 || (width != rowWidth && width != rowWidth + 1 + classCount))
            throw new ArgumentException(
                $"Expected rows of {rowWidth} values, or of {rowWidth + 1 + classCount} with the time"
                + (classCount > 0 ? " and the class code" : "") + $"; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var times = width == rowWidth ? new Tensor<T>(new[] { count, 1 }) : Engine.TensorNarrow(rows, 1, rowWidth, 1);
        var classes = classCount == 0 ? null
            : width == rowWidth ? new Tensor<T>(new[] { count, classCount })
            : Engine.TensorNarrow(rows, 1, rowWidth + 1, classCount);
        var output = Run(NetworkInput(Engine.TensorNarrow(rows, 1, 0, rowWidth), times, classes));
        return input.Rank == 1 ? Engine.Reshape(output, new[] { output.Length }) : output;
    }

    /// <inheritdoc/>
    protected override Matrix<T> GenerateInternal(int numSamples, Vector<T>? conditionColumn, Vector<T>? conditionValue)
    {
        var chosenClasses = ChosenClasses(numSamples, conditionColumn, conditionValue);
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var blocks = new List<Tensor<T>>();
            for (int start = 0; start < numSamples; start += _options.BatchSize)
            {
                int count = Math.Min(_options.BatchSize, numSamples - start);
                var classNumbers = chosenClasses is null
                    ? null
                    : new Tensor<int>(chosenClasses.AsSpan(start, count).ToArray(), new[] { count });
                var classes = classNumbers is null ? null : Engine.TensorOneHot<T>(classNumbers, ClassCount);
                var (numbers, categories) = Process.Sample(count, (rows, times) => Run(NetworkInput(rows, times, classes)), _random);
                blocks.Add(Assemble(Tensor<T>.FromMatrix(RestoreNumbers(numbers)), categories, classNumbers));
            }

            return (blocks.Count == 1 ? blocks[0] : Engine.TensorConcatenate(blocks.ToArray(), axis: 0)).ToMatrix();
        }
        finally
        {
            SetTrainingMode(training);
        }
    }

    // The class of each new row: the asked one, or one drawn as often as the table holds it.
    private int[]? ChosenClasses(int count, Vector<T>? conditionColumn, Vector<T>? conditionValue)
    {
        if (_options.TargetColumn is not { } target) return null;
        if (conditionColumn is not null && conditionValue is not null)
        {
            int position = Enumerable.Range(0, target).Count(column => Columns[column].IsCategorical);
            for (int row = 0; row < count; row++)
            {
                if (NumOps.ToInt32(conditionColumn[row]) != position)
                    throw new NotSupportedException(
                        $"conditionColumn[{row}] asks for a category of another column than '{Columns[target].Name}'. This generator only "
                        + $"writes rows for a chosen category of its {nameof(TabDDPMOptions<T>.TargetColumn)}, categorical column {position}.");
            }

            return Enumerable.Range(0, count).Select(row => NumOps.ToInt32(conditionValue[row])).ToArray();
        }

        var shares = _classShares.Cast<double>().ToArray();
        double total = shares.Sum();
        int last = Array.FindLastIndex(shares, share => share > 0);
        return Enumerable.Range(0, count).Select(_ =>
        {
            double draw = _random.NextDouble() * total;
            int number = 0;
            while (number < last && (draw -= shares[number]) >= 0) number++;
            return number;
        }).ToArray();
    }

    // The parts of the new rows in the order of the table's columns.
    private Tensor<T> Assemble(Tensor<T> numbers, Tensor<int>[] categories, Tensor<int>? classes)
    {
        int numeric = 0, categorical = 0;
        var parts = new Tensor<T>[Columns.Count];
        for (int column = 0; column < parts.Length; column++)
        {
            if (Columns[column].IsNumerical)
            {
                parts[column] = Engine.TensorNarrow(numbers, 1, numeric++, 1);
                continue;
            }

            var chosen = column == _options.TargetColumn && classes is not null ? classes : categories[categorical++];
            parts[column] = Engine.Reshape(chosen.Cast<T>(), new[] { chosen.Length, 1 });
        }

        return Engine.TensorConcatenate(parts, axis: 1);
    }

    private Tensor<T> CategoryCodes(Tensor<T> table, int[] columns)
    {
        if (columns.Length == 0) return new Tensor<T>(new[] { table.Shape[0], 0 });
        var codes = columns.Select(column => Codes(table, column, Columns[column].NumCategories)).ToArray();
        return codes.Length == 1 ? codes[0] : Engine.TensorConcatenate(codes, axis: 1);
    }

    private Tensor<T> Codes(Tensor<T> table, int column, int categories) => Engine.TensorOneHot<T>(
        Engine.Reshape(Engine.TensorNarrow(table, 1, column, 1), new[] { table.Shape[0] }).Contiguous().Cast<int>(), categories);

    /// <summary>
    /// Adds numeric columns to the known ones: as many quantiles as the authors take, and the values of a column with few of them.
    /// </summary>
    internal void LearnNumbers(Matrix<T> numbers)
    {
        int count = numbers.Columns;
        var transformer = new QuantileTransformer<T>(OutputDistributionType.Normal, Math.Max(Math.Min(numbers.Rows / 30, 1000), 10));
        transformer.Fit(numbers);
        var quantiles = transformer.Quantiles ?? new List<T[]>();
        var learned = new Tensor<T>(quantiles.SelectMany(column => column).ToArray(), new[] { count, quantiles[0].Length });

        var counts = new double[count];
        var values = new List<double>(count * FewValues);
        for (int column = 0; column < count; column++)
        {
            var distinct = Tensor<T>.FromVector(numbers.GetColumn(column)).Cast<double>().ToArray().Distinct().OrderBy(value => value).ToArray();
            bool copies = distinct.Length <= FewValues && Array.TrueForAll(distinct, value => Math.Floor(value) == value);
            counts[column] = copies ? distinct.Length : 0;
            // A row of the table is filled up with its last value.
            values.AddRange(Enumerable.Range(0, FewValues).Select(i => copies ? distinct[Math.Min(i, distinct.Length - 1)] : 0.0));
        }

        var learnedCounts = new Tensor<double>(counts, new[] { 1, count }).Cast<T>();
        var learnedValues = new Tensor<double>(values.ToArray(), new[] { count, FewValues }).Cast<T>();
        bool first = _quantiles.Shape[0] == 0;
        _quantiles = first ? learned : Engine.TensorConcatenate(new[] { _quantiles, learned }, axis: 0);
        _valueCounts = first ? learnedCounts : Engine.TensorConcatenate(new[] { _valueCounts, learnedCounts }, axis: 1);
        _values = first ? learnedValues : Engine.TensorConcatenate(new[] { _values, learnedValues }, axis: 0);
    }

    /// <summary>Maps the numeric columns to a normal distribution.</summary>
    internal Tensor<T> MapNumbers(Tensor<T> numbers) => Tensor<T>.FromMatrix(Transformer().Transform(numbers.ToMatrix()));

    private QuantileTransformer<T> Transformer()
    {
        int count = _quantiles.Shape[0], quantiles = _quantiles.Shape[1];
        var table = _quantiles.ToArray();
        return QuantileTransformer<T>.FromQuantiles(OutputDistributionType.Normal,
            Enumerable.Range(0, count).Select(column => table.AsSpan(column * quantiles, quantiles).ToArray()));
    }

    private Matrix<T> RestoreNumbers(Tensor<T> numbers)
    {
        int count = numbers.Shape[1];
        if (count == 0) return new Matrix<T>(numbers.Shape[0], 0);
        var restored = Transformer().InverseTransform(numbers.ToMatrix());

        var columns = NumericColumns();
        for (int column = 0; column < count; column++)
        {
            int valueCount = NumOps.ToInt32(_valueCounts[0, column]);
            var generated = Tensor<T>.FromVector(restored.GetColumn(column));
            if (valueCount > 0)
            {
                // The nearest value of the table, the smaller one of two that are as near.
                var known = Engine.TensorNarrow(_values, 0, column, 1);
                var wide = new[] { generated.Length, FewValues };
                var distances = Engine.TensorAbs(Engine.TensorSubtract(
                    Engine.TensorBroadcastTo(Engine.Reshape(generated, new[] { generated.Length, 1 }), wide), Engine.TensorBroadcastTo(known, wide)));
                var nearest = Engine.TensorArgMax(Engine.TensorNegate(distances), 1);
                restored.SetColumn(column, Engine.TensorIndexSelect(Engine.Reshape(known, new[] { FewValues }).Contiguous(), nearest, 0).ToVector());
            }
            else if (Columns[columns[column]].DataType == ColumnDataType.Discrete)
            {
                restored.SetColumn(column, Engine.TensorRound(generated).ToVector());
            }
        }

        return restored;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Both were made for the table of the last fit.
        state.DeclareAfterRestore("TabDDPMGenerator.$process", () =>
        {
            _process = null;
            _fusedMultiSlotStep?.Dispose();
            _fusedMultiSlotStep = null;
        });
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Process", _options.Process.ToString() },
                { "NumTimesteps", _options.NumTimesteps },
                { "MLPDimensions", _options.MLPDimensions },
                { "TimestepEmbeddingDimension", _options.TimestepEmbeddingDimension },
                { "BatchSize", _options.BatchSize },
                { "TrainingSteps", _options.TrainingSteps },
            },
            ModelDataProvider = () => SerializeForMetadata(),
        };
    }
}
