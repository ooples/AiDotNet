using AiDotNet.Attributes;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Evaluation;
using AiDotNet.Validation;
using Newtonsoft.Json;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Runs self-supervised pretraining: the epochs, the order of the samples, evaluations, checkpoints and several workers.</summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Give it a method and your unlabelled data and call <see cref="Train(Tensor{T}, SelfSupervisedLearningEvaluationData{T})"/>.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Framework for Contrastive Learning of Visual Representations", "https://arxiv.org/abs/2002.05709", Year = 2020, Authors = "Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton")]
public class SelfSupervisedLearningSession<T>
{
    private const int CheckpointMagic = 0x4C535341;
    private const int CheckpointVersion = 2;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly ISelfSupervisedLearningMethod<T> _method;
    private readonly SelfSupervisedLearningConfig<T> _config;
    private readonly SelfSupervisedLearningMetrics<T> _metrics = new();
    private readonly ICommunicationBackend<T>? _workers;
    private readonly int _orderSeed;
    private FailureSharingBackend<T>? _connection;

    private SelfSupervisedLearningTrainingHistory<T> _history = new();
    private LinearEvalResult<T>? _linearEvaluation;
    private int _currentEpoch;
    private int _globalStep;
    private bool _isTraining;
    private bool _stopRequested;

    /// <summary>Raised when an epoch starts, with its number from 0.</summary>
    public event Action<int>? OnEpochStart;

    /// <summary>Raised when an epoch ends, with its number and its mean loss.</summary>
    public event Action<int, T>? OnEpochEnd;

    /// <summary>Raised after every step, with the number of finished steps and the report.</summary>
    public event Action<int, SelfSupervisedLearningStepResult<T>>? OnStepComplete;

    /// <summary>Raised at the end of an epoch when the encoder gives nearly the same output for every sample.</summary>
    public event Action<int>? OnCollapseDetected;

    /// <summary>Gets the number of finished epochs, or the current epoch during training.</summary>
    public int CurrentEpoch => _currentEpoch;

    /// <summary>Gets the number of finished steps.</summary>
    public int GlobalStep => _globalStep;

    /// <summary>Gets whether training is running.</summary>
    public bool IsTraining => _isTraining;

    /// <summary>Gets the method.</summary>
    public ISelfSupervisedLearningMethod<T> Method => _method;

    /// <summary>Gets whether several workers train together.</summary>
    public bool IsDistributed => _workers is not null;

    /// <summary>Gets the number of workers.</summary>
    public int WorldSize => _workers?.WorldSize ?? 1;

    /// <summary>Gets the number of this worker.</summary>
    public int Rank => _workers?.Rank ?? 0;

    /// <summary>Creates the session.</summary>
    /// <param name="method">The method.</param>
    /// <param name="config">The settings, or null for the published ones. Give the method the same.</param>
    public SelfSupervisedLearningSession(ISelfSupervisedLearningMethod<T> method, SelfSupervisedLearningConfig<T>? config = null)
    {
        Guard.NotNull(method);
        _method = method;
        _config = config?.Clone() ?? new SelfSupervisedLearningConfig<T>();
        _config.Validate();
        _orderSeed = _config.Seed ?? RandomHelper.CreateSecureRandom().Next();
        if (_config.Distributed is not { Enabled: true } distributed) return;
        if (method is not SelfSupervisedLearningMethodBase<T>)
            throw new NotSupportedException($"{method.Name} cannot combine gradients of several workers; derive it from SelfSupervisedLearningMethodBase.");
        _workers = distributed.Backend switch
        {
            SelfSupervisedLearningCommunicationBackend.InMemory => new InMemoryCommunicationBackend<T>(distributed.Rank, distributed.WorldSize),
            SelfSupervisedLearningCommunicationBackend.NCCL => new NCCLCommunicationBackend<T>(distributed.Rank, distributed.WorldSize),
            SelfSupervisedLearningCommunicationBackend.MPI => new MPICommunicationBackend<T>(distributed.Rank, distributed.WorldSize),
            SelfSupervisedLearningCommunicationBackend.Gloo => new GlooCommunicationBackend<T>(distributed.Rank, distributed.WorldSize),
            _ => throw new ArgumentOutOfRangeException(nameof(config), distributed.Backend, "Unknown backend."),
        };
    }

    private int Epochs => _config.PretrainingEpochs ?? (_method as SelfSupervisedLearningMethodBase<T>)?.PlannedEpochs ?? 100;

    private int BatchSize => _config.BatchSize ?? (_method as SelfSupervisedLearningMethodBase<T>)?.BatchSize ?? 256;

    /// <summary>Pretrains on samples held in one tensor.</summary>
    /// <param name="data">The samples, <c>[samples, ...]</c>. With several workers, the part of this worker.</param>
    /// <param name="evaluation">Labelled data for the evaluations, or null.</param>
    public SelfSupervisedLearningResult<T> Train(Tensor<T> data, SelfSupervisedLearningEvaluationData<T>? evaluation = null)
    {
        Guard.NotNull(data);
        if (data.Rank < 2 || data.Length == 0)
            throw new ArgumentException("The data needs at least one sample and the shape [samples, ...].", nameof(data));
        int samples = data.Shape[0], batchSize = Math.Min(BatchSize, samples);
        int steps = _config.DropIncompleteBatches ? samples / batchSize : (samples + batchSize - 1) / batchSize;
        Plan(batchSize, steps);
        return Run(epoch => Batches(data, epoch, batchSize, steps), evaluation);
    }

    private IEnumerable<Tensor<T>> Batches(Tensor<T> data, int epoch, int batchSize, int steps)
    {
        int samples = data.Shape[0];
        var order = Enumerable.Range(0, samples).ToArray();
        if (_config.ShuffleData)
        {
            var random = RandomHelper.CreateSeededRandom(SelfSupervisedLearningMethodBase<T>.Mix(_orderSeed, epoch));
            for (int i = samples - 1; i > 0; i--)
            {
                int other = random.Next(i + 1);
                (order[i], order[other]) = (order[other], order[i]);
            }
        }

        for (int step = 0; step < steps; step++)
            yield return SampleRows.Take(data, order.Skip(step * batchSize).Take(batchSize).ToArray());
    }

    /// <summary>Pretrains on batches a loader makes. Order and size of the batches are up to the loader.</summary>
    /// <param name="dataLoader">Returns the batches of an epoch. When it returns a collection, the schedules know the number of steps
    /// from the start; otherwise they change only between the epochs.</param>
    /// <param name="evaluation">Labelled data for the evaluations, or null.</param>
    public SelfSupervisedLearningResult<T> Train(Func<IEnumerable<Tensor<T>>> dataLoader, SelfSupervisedLearningEvaluationData<T>? evaluation = null)
    {
        Guard.NotNull(dataLoader);
        return Run(epoch =>
        {
            var batches = dataLoader();
            if (epoch == _currentEpoch && batches is ICollection<Tensor<T>> { Count: > 0 } known) Plan(known.First().Shape[0], known.Count);
            return batches;
        }, evaluation);
    }

    private void Plan(int batchSize, int steps)
        => (_method as SelfSupervisedLearningMethodBase<T>)?.PlanTraining(Epochs, batchSize, steps);

    private SelfSupervisedLearningResult<T> Run(Func<int, IEnumerable<Tensor<T>>> batchesOf, SelfSupervisedLearningEvaluationData<T>? evaluation)
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        if (_config.ResumeFromCheckpoint && _config.CheckpointPath is { } path && File.Exists(path)) LoadCheckpoint(path);
        _isTraining = true;
        _stopRequested = false;
        try
        {
            StartWorkers();
            for (; _currentEpoch < Epochs && !AnyWorker(_stopRequested); _currentEpoch++)
            {
                if (!TrainEpoch(batchesOf(_currentEpoch), evaluation)) break;
                bool last = _currentEpoch + 1 == Epochs;
                if (_config.CheckpointPath is { } target && Rank == 0 && (last || (_config.CheckpointFrequency > 0 && (_currentEpoch + 1) % _config.CheckpointFrequency == 0)))
                    WriteCheckpoint(target, _currentEpoch + 1);
            }

            _connection?.Barrier();
        }
        catch (Exception failure)
        {
            // The other workers end with the same error instead of waiting for this one.
            _connection?.ReportFailure(failure);
            throw;
        }
        finally
        {
            _isTraining = false;
            StopWorkers();
        }

        var result = SelfSupervisedLearningResult<T>.Success(_method.GetEncoder(), _method.Name, _config, _history);
        result.TrainingTimeSeconds = clock.Elapsed.TotalSeconds;
        result.EpochsTrained = _currentEpoch;
        result.LinearEvaluation = _linearEvaluation;
        result.CheckpointPath = _config.CheckpointPath;
        var measured = _history.KNNHistory.Select((accuracy, epoch) => (accuracy, epoch)).Where(entry => !double.IsNaN(entry.accuracy)).ToList();
        if (measured.Count > 0)
        {
            var best = measured.OrderByDescending(entry => entry.accuracy).First();
            result.KNNAccuracy = measured[^1].accuracy;
            result.BestValidationMetric = NumOps.FromDouble(best.accuracy);
            result.BestEpoch = best.epoch;
        }

        return result;
    }

    // All workers start with the weights of the first.
    private void StartWorkers()
    {
        if (_workers is null || _method is not SelfSupervisedLearningMethodBase<T> method) return;
        if (!_workers.IsInitialized) _workers.Initialize();
        _connection = new FailureSharingBackend<T>(_workers);
        var parameters = method.GetParameters();
        if (!CollectiveValues<T>.AllEqual(_connection, parameters.Length))
            throw new InvalidOperationException("The workers have models with different numbers of parameters. Create the same model on each of them.");
        method.Workers = _connection;
        if (_config.Distributed?.SyncBatchNorm ?? method.PublishedSyncBatchNorm)
        {
            method.BatchNormWorkers = new DistributedTapeCoordinator<T>(_connection, DistributedStrategy.DDP,
                new ShardingConfiguration<T>(_connection) { SyncBatchNorm = true });
        }

        method.SetParameters(_connection.Broadcast(parameters, 0));
    }

    private bool AnyWorker(bool local) => _connection is null ? local : CollectiveValues<T>.Any(_connection, local);

    private void StopWorkers()
    {
        if (_workers is null) return;
        if (_method is SelfSupervisedLearningMethodBase<T> method)
        {
            method.Workers = null;
            method.BatchNormWorkers?.Dispose();
            method.BatchNormWorkers = null;
        }

        _connection = null;

        // MPI cannot be started twice in one program, so it stays open.
        if (_workers is not MPICommunicationBackend<T>) _workers.Shutdown();
    }

    // False when Stop ended the epoch early.
    private bool TrainEpoch(IEnumerable<Tensor<T>> batches, SelfSupervisedLearningEvaluationData<T>? evaluation)
    {
        OnEpochStart?.Invoke(_currentEpoch);
        _method.OnEpochStart(_currentEpoch);
        double loss = 0;
        int steps = 0;
        Tensor<T>? sample = null;
        SelfSupervisedLearningStepResult<T>? report = null;
        using var remaining = batches.GetEnumerator();

        // A step needs all workers, so an epoch ends for all when one of them has no batch left.
        while (!AnyWorker(!remaining.MoveNext()))
        {
            if (AnyWorker(_stopRequested)) return false;
            var batch = remaining.Current;
            report = _method.TrainStep(batch);
            sample = batch;
            loss += NumOps.ToDouble(report.Loss);
            steps++;
            _globalStep++;
            OnStepComplete?.Invoke(_globalStep, report);
        }

        if (sample is null || report is null) throw new InvalidOperationException($"Epoch {_currentEpoch} has no batches.");

        T spread = NumOps.Zero;
        if (sample.Shape[0] > 1)
        {
            var output = SampleRows.Encode(_method.Encode, sample);
            spread = _metrics.ComputeRepresentationStd(output);
            if (Rank == 0 && _metrics.DetectCollapse(output)) OnCollapseDetected?.Invoke(_currentEpoch);
        }

        double accuracy = double.NaN;
        bool last = _currentEpoch + 1 == Epochs;
        if (evaluation is not null && (last || (_currentEpoch + 1) % _config.EvaluationFrequency == 0)) accuracy = Measure(evaluation);
        T mean = NumOps.FromDouble(loss / steps);
        _history.AddEpochMetrics(mean, spread, accuracy, report.CurrentLearningRate ?? 0,
            (_method as TeacherStudentSSL<T>)?.TeacherMomentum ?? 0);
        _method.OnEpochEnd(_currentEpoch);
        OnEpochEnd?.Invoke(_currentEpoch, mean);
        return true;
    }

    // The accuracy of the nearest neighbours, or NaN when it is turned off.
    private double Measure(SelfSupervisedLearningEvaluationData<T> data)
    {
        var training = SampleRows.Encode(_method.Encode, data.TrainingData);
        var validation = SampleRows.Encode(_method.Encode, data.ValidationData);
        if (_config.EnableLinearEvaluation)
        {
            _linearEvaluation = LinearEvaluator<T>.TrainOnFeatures(_method.GetEncoder(), training, data.TrainingLabels, validation,
                data.ValidationLabels, data.Classes, _config.LinearEvaluationEpochs);
            _history.AddCustomMetric("linearAccuracy", NumOps.FromDouble(_linearEvaluation.FinalValidAccuracy));
        }

        return _config.EnableKNNEvaluation
            ? KNNEvaluator<T>.EvaluateFeatures(_method.GetEncoder(), training, data.TrainingLabels, validation, data.ValidationLabels, _config.KNNNeighbors)
            : double.NaN;
    }

    /// <summary>Ends training before the next step.</summary>
    public void Stop() => _stopRequested = true;

    /// <summary>Forgets the progress of training. The weights stay.</summary>
    public void Reset()
    {
        _currentEpoch = 0;
        _globalStep = 0;
        _history = new SelfSupervisedLearningTrainingHistory<T>();
        _linearEvaluation = null;
        _method.Reset();
    }

    /// <summary>Gets the losses and measurements of all epochs.</summary>
    public SelfSupervisedLearningTrainingHistory<T> GetHistory() => _history;

    /// <summary>Measures how well two views of the same samples agree and how evenly the outputs spread.</summary>
    /// <param name="view1">One view of every sample.</param>
    /// <param name="view2">Another view of the same samples.</param>
    public SelfSupervisedLearningMetricReport<T> Evaluate(Tensor<T> view1, Tensor<T> view2)
        => _metrics.ComputeFullReport(SampleRows.Encode(_method.Encode, view1), SampleRows.Encode(_method.Encode, view2));

    /// <summary>Writes the weights and the whole state of training to a file.</summary>
    /// <param name="checkpointPath">The file.</param>
    public void SaveCheckpoint(string checkpointPath) => WriteCheckpoint(checkpointPath, _currentEpoch);

    private IModelSerializer Saved => _method as IModelSerializer
        ?? throw new NotSupportedException($"{_method.Name} cannot be saved; it does not implement IModelSerializer.");

    private void WriteCheckpoint(string path, int finishedEpochs)
    {
        Guard.NotNullOrWhiteSpace(path);
        string full = Path.GetFullPath(path);
        if (Path.GetDirectoryName(full) is { Length: > 0 } folder) Directory.CreateDirectory(folder);
        string partial = full + ".partial";
        using (var writer = new BinaryWriter(File.Create(partial)))
        {
            byte[] state;
            using (ModelPersistenceGuard.InternalOperation()) state = Saved.Serialize();
            writer.Write(CheckpointMagic);
            writer.Write(CheckpointVersion);
            writer.Write(_method.Name);
            writer.Write(finishedEpochs);
            writer.Write(_globalStep);
            writer.Write(JsonConvert.SerializeObject(_history));
            writer.Write(state.Length);
            writer.Write(state);
        }

        // A run that ends while writing leaves the previous checkpoint whole.
        if (File.Exists(full)) File.Replace(partial, full, null);
        else File.Move(partial, full);
    }

    /// <summary>
    /// Reads a checkpoint into this session, whose method must have been created with the same networks and settings. Training goes on
    /// after the last finished epoch.
    /// </summary>
    /// <param name="checkpointPath">The file.</param>
    public void LoadCheckpoint(string checkpointPath)
    {
        Guard.NotNullOrWhiteSpace(checkpointPath);
        using var reader = new BinaryReader(File.OpenRead(checkpointPath));
        if (reader.BaseStream.Length < 8 || reader.ReadInt32() != CheckpointMagic || reader.ReadInt32() != CheckpointVersion)
            throw new InvalidDataException($"'{checkpointPath}' is not a checkpoint this version can read. Checkpoints of earlier versions held only the encoder's weights.");
        string name = reader.ReadString();
        if (name != _method.Name) throw new InvalidDataException($"The checkpoint belongs to {name}, not to {_method.Name}.");
        int epoch = reader.ReadInt32(), step = reader.ReadInt32();
        var history = JsonConvert.DeserializeObject<SelfSupervisedLearningTrainingHistory<T>>(reader.ReadString())
            ?? throw new InvalidDataException("The checkpoint has no history.");
        int length = reader.ReadInt32();
        byte[] state = reader.ReadBytes(length);
        if (state.Length != length) throw new InvalidDataException("The checkpoint ends too early.");
        using (ModelPersistenceGuard.InternalOperation()) Saved.Deserialize(state);
        _currentEpoch = epoch;
        _globalStep = step;
        _history = history;
    }
}
