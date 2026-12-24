using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Lets one optimizer run train on several processes: each process walks the same batches, computes the gradient of its
/// share of the rows, and all of them apply the same row-weighted average.
/// </summary>
/// <remarks>
/// <para>
/// The optimizer keeps its own training loop, so epochs, shuffling, clipping, schedules, early stopping and the choice of
/// the best epoch work as in one process. A batch holds <c>BatchSize</c> rows per process. Apart from rounding, N
/// processes therefore take the steps one process takes with a batch N times as large.
/// </para>
/// <para>
/// A network whose optimizer may run the network's own step uses the step of streaming training, in which ZeRO and FSDP
/// divide the optimizer state between the processes. Every other model exchanges its whole gradient, and each process
/// holds the whole optimizer state.
/// </para>
/// <para>
/// Unless <c>SyncBatchNorm</c> is on, batch normalization takes its statistics from each process's own rows, so such a
/// network differs from one trained in one process. Every evaluation uses process 0's running statistics.
/// </para>
/// <para><b>For Beginners:</b> Several processes read the same book, each takes some of the pages, and they agree on a
/// summary before anyone turns to the next chapter.</para>
/// </remarks>
internal sealed class DataParallelRun<T, TInput, TOutput> : IDisposable
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly DistributedStrategy _strategy;
    private readonly IShardingConfiguration<T>? _configuration;
    private DistributedTapeCoordinator<T> _coordinator;
    private NeuralNetworkBase<T>? _attachedNetwork;
    private NeuralNetworkBase<T>? _checkedNetwork;
    private readonly List<OptimizerBase<T, TInput, TOutput>> _optimizers = new();
    private int _shuffleSeed;
    private int _trainingRows;
    private object _fit = new();

    /// <summary>Joins the processes of <paramref name="backend"/> for one or more optimizer runs.</summary>
    public DataParallelRun(
        ICommunicationBackend<T> backend,
        DistributedStrategy strategy,
        IShardingConfiguration<T>? configuration)
    {
        _strategy = strategy;
        _configuration = configuration;
        _coordinator = new DistributedTapeCoordinator<T>(backend, strategy, configuration);
        Backend = backend;
    }

    /// <summary>The connection between the processes.</summary>
    public ICommunicationBackend<T> Backend { get; }

    /// <summary>The number of processes.</summary>
    public int WorldSize => Backend.WorldSize;

    /// <summary>Lets <paramref name="optimizer"/> train with the other processes until this run is disposed.</summary>
    public void Connect(OptimizerBase<T, TInput, TOutput> optimizer)
    {
        optimizer.DataParallel = this;
        _optimizers.Add(optimizer);
    }

    /// <summary>Releases a completed trial without retaining its optimizer for the rest of the search.</summary>
    public void Disconnect(OptimizerBase<T, TInput, TOutput> optimizer)
    {
        if (!_optimizers.Remove(optimizer) || !ReferenceEquals(optimizer.DataParallel, this)) return;
        optimizer.DataParallel = null;
        Detach();
        _checkedNetwork = null;
    }

    /// <summary>The rows one step covers over all processes when each process takes <paramref name="batchSize"/>.</summary>
    public int GlobalBatchSize(int batchSize, int trainingRows, bool dropLast = false)
        // A capped batch would make an incomplete last step look full.
        => dropLast ? checked(batchSize * WorldSize)
            : (int)Math.Min((long)batchSize * WorldSize, Math.Max(batchSize, trainingRows));

    /// <summary>
    /// Starts one training run: process 0's weights and shuffle seed go to every process.
    /// </summary>
    /// <param name="model">The model the run trains.</param>
    /// <param name="trainingInput">The training rows, which every process holds in the same order.</param>
    /// <param name="configuredSeed">The seed the optimizer was given, or <c>null</c> to draw one.</param>
    public void Begin(IFullModel<T, TInput, TOutput> model, TInput trainingInput, int? configuredSeed)
    {
        int rows = InputHelper<T, TInput>.GetBatchSize(trainingInput);
        if (rows < WorldSize)
        {
            throw new InvalidOperationException(
                $"There are {rows} training rows for {WorldSize} processes; every process needs at least one.");
        }

        // A run starts without the gradients and optimizer shards of an earlier one, which may have stopped halfway.
        Detach();
        _coordinator.Dispose();
        _coordinator = new DistributedTapeCoordinator<T>(Backend, _strategy, _configuration);
        _trainingRows = rows;
        _fit = new object();
        _shuffleSeed = CollectiveValues<T>.BroadcastInt(
            Backend, Backend.Rank == 0 ? configuredSeed ?? RandomHelper.CreateSecureRandom().Next() : 0);

        if (model is NeuralNetworkBase<T> network)
        {
            SizeLazyLayers(model, network, trainingInput);
            RequireSameCount(network.CollectTrainableParameters().Sum(parameter => (long)parameter.Length), model);
            _coordinator.EnsureInitialParametersSynchronized(
                network.CollectTrainableParameters(), network.InvalidateLayerWeightCaches);
            SynchronizeBuffers(network);
        }

        // Also covers the weights a network holds but does not train, such as the frozen layers under an adapter.
        var parameterizable = InterfaceGuard.Parameterizable(model);
        Vector<T> parameters = parameterizable.GetParameters();
        RequireSameCount(parameters.Length, model);
        if (parameters.Length == 0 || CollectiveValues<T>.AllEqual(Backend, CollectiveValues<T>.Fingerprint(parameters.AsSpan())))
        {
            return;
        }

        Vector<T> first = Backend.Broadcast(parameters, root: 0);
        if (Backend.Rank != 0) parameterizable.SetParameters(first);
    }

    /// <summary>The seed every process shuffles with; the batcher adds the epoch to it.</summary>
    public int ShuffleSeed => _shuffleSeed;

    /// <summary>Makes every process follow the order process 0 draws from <paramref name="sampler"/>.</summary>
    public IDataSampler? ShareOrder(IDataSampler? sampler)
        => sampler is null ? null : new FirstProcessSampler(sampler, Backend);

    /// <summary>
    /// Takes the network's own step on this process's share of the batch, with the gradients averaged over all processes.
    /// </summary>
    /// <exception cref="NotSupportedException">The network has a training step of its own.</exception>
    public void NetworkStep(
        NeuralNetworkBase<T> network,
        Tensor<T> batchInput,
        Tensor<T> batchTarget,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        RequireStandardStep(network, batchInput, batchTarget);

        if (!ReferenceEquals(_attachedNetwork, network))
        {
            Detach();
            network.DistributedCoordinator = _coordinator;
            _attachedNetwork = network;
        }

        int[] share = ShareOf(InputHelper<T, Tensor<T>>.GetBatchSize(batchInput));
        var microBatches = share.Length == 0
            ? Array.Empty<(Tensor<T> Input, Tensor<T> Target)>()
            : new[] { (InputHelper<T, Tensor<T>>.GetBatch(batchInput, share), InputHelper<T, Tensor<T>>.GetBatch(batchTarget, share)) };

        // The network adds up the training rows of all processes, so each one reports its share.
        using var trainingSet = NeuralNetworkBase<T>.ScopeTrainingSetExamples(
            ShareOf(_trainingRows).Length, _fit, NeuralNetworkBase<T>.TrainingSetInput);
        network.TrainWithTapeAccumulated(microBatches, optimizer: optimizer);
    }

    // A learning rule without a gradient, or an objective the exchanged gradient does not come from, would silently be
    // replaced by the plain loss. Every process looks at the whole batch, so all of them reach the same answer.
    private void RequireStandardStep(NeuralNetworkBase<T> network, Tensor<T> batchInput, Tensor<T> batchTarget)
    {
        if (ReferenceEquals(_checkedNetwork, network)) return;
        // Distributed accumulation bypasses Train, including overrides that declare no separate objective.
        var train = network.GetType().GetMethod(nameof(network.Train), new[] { typeof(Tensor<T>), typeof(Tensor<T>) });
        var own = train?.DeclaringType == typeof(NeuralNetworkBase<T>) || train?.DeclaringType == typeof(NeuralNetwork<T>)
            ? network.DescribeOwnTrainingStep(batchInput, batchTarget)
            : "overrides Train with its own training logic";
        if (own is not null)
        {
            throw new NotSupportedException(
                $"{network.GetType().Name} {own}, which cannot be divided between processes yet. " +
                "Train it in one process.");
        }

        _checkedNetwork = network;
    }

    /// <summary>
    /// The mean gradient of the whole batch, of which this process computes its own rows with
    /// <paramref name="meanGradient"/>.
    /// </summary>
    /// <param name="model">The model being trained.</param>
    /// <param name="batchInput">The whole batch.</param>
    /// <param name="batchTarget">The targets of the whole batch.</param>
    /// <param name="loss">The loss, which says how many targets count when some are ignored.</param>
    /// <param name="meanGradient">Computes the mean gradient of the rows it is given.</param>
    public Vector<T> AverageGradient(
        IFullModel<T, TInput, TOutput> model,
        TInput batchInput,
        TOutput batchTarget,
        ILossFunction<T> loss,
        Func<TInput, TOutput, Vector<T>> meanGradient)
    {
        if (WorldSize > 1 && loss is LossFunctions.LossFunctionBase<T> { CouplesRows: true })
            throw new NotSupportedException($"{loss.GetType().Name} couples rows across processes. Use one process.");
        int rows = InputHelper<T, TInput>.GetBatchSize(batchInput);
        int[] share = ShareOf(rows);
        var network = model as NeuralNetworkBase<T>;
        if (network is not null && WorldSize > 1 && _coordinator.SyncBatchNorm)
        {
            throw new NotSupportedException(
                "SyncBatchNorm on several processes needs the network's own training step, and this training computes the " +
                "gradient outside it, because of the optimizer, its regularization, clipping by value or its loss. Turn " +
                "SyncBatchNorm off, or change that setting.");
        }

        if (network is not null && batchInput is Tensor<T> wholeInput && batchTarget is Tensor<T> wholeTarget)
            RequireStandardStep(network, wholeInput, wholeTarget);
        double weight = 0.0;
        Vector<T>? local = null;
        if (share.Length > 0)
        {
            var target = InputHelper<T, TOutput>.GetBatch(batchTarget, share);
            weight = ShareWeight(target, batchTarget, share.Length, rows, loss);
            if (weight > 0.0) local = meanGradient(InputHelper<T, TInput>.GetBatch(batchInput, share), target);
        }

        int length = local?.Length ?? InterfaceGuard.Parameterizable(model).GetParameters().Length;

        // The last element carries the loss the network recorded for its rows.
        var exchanged = new Vector<T>(length + 1);
        if (local is not null)
        {
            T scale = NumOps.FromDouble(weight);
            Span<T> destination = exchanged.AsWritableSpan();
            NumOps.MultiplyScalar(local.AsSpan(), scale, destination.Slice(0, length));
            if (network is not null) destination[length] = NumOps.Multiply(network.GetLastLoss(), scale);
        }

        Backend.AllReduce(exchanged, ReductionOperation.Sum);
        network?.SetLastLossFromStepper(exchanged[length]);
        return exchanged.GetSubVector(0, length);
    }

    /// <summary>Gives every process process 0's running statistics, so that all of them evaluate the same network.</summary>
    public void SynchronizeBuffers(IFullModel<T, TInput, TOutput> model)
    {
        if (model is NeuralNetworkBase<T> network) SynchronizeBuffers(network);
    }

    /// <summary>Process 0's fitness, so that every process draws the same conclusions from it.</summary>
    public T ShareFitness(T fitness) => Backend.Broadcast(new Vector<T>(new[] { fitness }), root: 0)[0];

    /// <summary>Process 0's choice of rows or features.</summary>
    public List<int> ShareIndices(IReadOnlyCollection<int> indices)
        => CollectiveValues<T>.BroadcastInts(Backend, Backend.Rank == 0 ? indices.ToArray() : null).ToList();

    /// <summary>Whether any process says yes.</summary>
    public bool Any(bool local) => CollectiveValues<T>.Any(Backend, local);

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var optimizer in _optimizers)
        {
            if (ReferenceEquals(optimizer.DataParallel, this)) optimizer.DataParallel = null;
        }

        _optimizers.Clear();
        Detach();
        _coordinator.Dispose();
    }

    private void Detach()
    {
        if (_attachedNetwork is { } network && ReferenceEquals(network.DistributedCoordinator, _coordinator))
        {
            network.DistributedCoordinator = null;
        }

        _attachedNetwork = null;
    }

    private void SynchronizeBuffers(NeuralNetworkBase<T> network)
        => _coordinator.BroadcastBuffers(network.CollectRegisteredBuffers(), network.InvalidateLayerWeightCaches);

    private void SizeLazyLayers(IFullModel<T, TInput, TOutput> model, NeuralNetworkBase<T> network, TInput trainingInput)
    {
        if (!Any(network.HasLazyUninitializedLayers())) return;

        bool wasTraining = network.IsTrainingMode;
        try
        {
            network.SetTrainingMode(false);
            model.Predict(InputHelper<T, TInput>.GetBatch(trainingInput, new[] { 0 }));
        }
        finally
        {
            network.SetTrainingMode(wasTraining);
        }
    }

    private void RequireSameCount(long count, IFullModel<T, TInput, TOutput> model)
    {
        if (CollectiveValues<T>.AllEqual(Backend, count)) return;
        throw new InvalidOperationException(
            $"The processes hold different models: this one, process {Backend.Rank}, has a {model.GetType().Name} with " +
            $"{count} parameters. Configure the same model on every process.");
    }

    // The rows of a batch are divided in order, and the first processes take one more when they do not divide evenly.
    private int[] ShareOf(int rows)
    {
        int each = rows / WorldSize, extra = rows % WorldSize, rank = Backend.Rank;
        int start = (rank * each) + Math.Min(rank, extra);
        return Enumerable.Range(start, each + (rank < extra ? 1 : 0)).ToArray();
    }

    // A loss that leaves targets out of its mean averages over the rest, so the shares are weighted by what they count.
    private static double ShareWeight(TOutput share, TOutput batch, int shareRows, int batchRows, ILossFunction<T> loss)
    {
        if (share is not Tensor<T> shareTargets || batch is not Tensor<T> batchTargets) return (double)shareRows / batchRows;
        long counted = DistributedTapeCoordinator<T>.CountValidElements(batchTargets, loss);
        return counted == 0 ? 0.0 : (double)DistributedTapeCoordinator<T>.CountValidElements(shareTargets, loss) / counted;
    }

    private sealed class FirstProcessSampler : IDataSampler
    {
        private readonly IDataSampler _sampler;
        private readonly ICommunicationBackend<T> _backend;

        public FirstProcessSampler(IDataSampler sampler, ICommunicationBackend<T> backend)
        {
            _sampler = sampler;
            _backend = backend;
        }

        public int Length => _sampler.Length;

        public IEnumerable<int> GetIndices()
            => CollectiveValues<T>.BroadcastInts(_backend, _backend.Rank == 0 ? _sampler.GetIndices().ToArray() : null);

        public void SetSeed(int seed) => _sampler.SetSeed(seed);

        public void OnEpochStart(int epoch) => _sampler.OnEpochStart(epoch);
    }
}
