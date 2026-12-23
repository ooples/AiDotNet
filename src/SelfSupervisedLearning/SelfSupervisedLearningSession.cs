using AiDotNet.Attributes;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.SelfSupervisedLearning.Evaluation;
using AiDotNet.Tensors.Engines;
using AiDotNet.Validation;
using JsonSerializer = System.Text.Json.JsonSerializer;

namespace AiDotNet.SelfSupervisedLearning;

#pragma warning disable CS8600, CS8601, CS8604, CS8618 // Generic T defaults use default(T) - always used with value types

/// <summary>
/// Manages a self-supervised learning training session.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> An SSL session manages the entire training lifecycle:
/// initialization, training loop, evaluation, and checkpointing. It provides
/// callbacks for monitoring progress and supports resuming from checkpoints.</para>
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
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly ISelfSupervisedLearningMethod<T> _method;
    private readonly SelfSupervisedLearningConfig<T> _config;
    private readonly SelfSupervisedLearningMetrics<T> _metrics;
    private SelfSupervisedLearningTrainingHistory<T> _history;

    private int _currentEpoch;
    private int _globalStep;
    private bool _isTraining;
    private DateTime _startTime;

    // Storage for k-NN evaluation
    [Scratch]
    private Tensor<T>? _cachedTrainingFeatures;
    private int[]? _cachedTrainingLabels;

    // Distributed training support
    private ICommunicationBackend<T>? _communicationBackend;
    private DistributedTapeCoordinator<T>? _coordinator;
    private readonly bool _isDistributed;
    private readonly int _worldSize;
    private readonly int _rank;

    /// <summary>
    /// Event raised at the start of each epoch.
    /// </summary>
    public event Action<int>? OnEpochStart;

    /// <summary>
    /// Event raised at the end of each epoch.
    /// </summary>
    public event Action<int, T>? OnEpochEnd;

    /// <summary>
    /// Event raised after each training step.
    /// </summary>
    public event Action<int, SelfSupervisedLearningStepResult<T>>? OnStepComplete;

    /// <summary>
    /// Event raised when collapse is detected.
    /// </summary>
    public event Action<int>? OnCollapseDetected;

    /// <summary>
    /// Gets the current epoch number.
    /// </summary>
    public int CurrentEpoch => _currentEpoch;

    /// <summary>
    /// Gets the global step counter.
    /// </summary>
    public int GlobalStep => _globalStep;

    /// <summary>
    /// Gets whether training is in progress.
    /// </summary>
    public bool IsTraining => _isTraining;

    /// <summary>
    /// Gets the SSL method being used.
    /// </summary>
    public ISelfSupervisedLearningMethod<T> Method => _method;

    /// <summary>
    /// Initializes a new SSL training session.
    /// </summary>
    /// <param name="method">The SSL method to use.</param>
    /// <param name="config">Training configuration.</param>
    public SelfSupervisedLearningSession(ISelfSupervisedLearningMethod<T> method, SelfSupervisedLearningConfig<T>? config = null)
    {
        Guard.NotNull(method);
        _method = method;
        _config = config ?? new SelfSupervisedLearningConfig<T>();
        _metrics = new SelfSupervisedLearningMetrics<T>();
        _history = new SelfSupervisedLearningTrainingHistory<T>();

        // Initialize distributed training if configured
        var distConfig = _config.Distributed;
        if (distConfig is not null && distConfig.Enabled)
        {
            _isDistributed = true;
            _worldSize = distConfig.WorldSize;
            _rank = distConfig.Rank;
            _communicationBackend = CreateCommunicationBackend(distConfig);
        }
        else
        {
            _isDistributed = false;
            _worldSize = 1;
            _rank = 0;
        }
    }

    /// <summary>
    /// Creates the communication backend based on configuration.
    /// </summary>
    private ICommunicationBackend<T> CreateCommunicationBackend(SelfSupervisedLearningDistributedConfig distConfig)
    {
        return distConfig.Backend switch
        {
            SelfSupervisedLearningCommunicationBackend.InMemory => new InMemoryCommunicationBackend<T>(distConfig.Rank, distConfig.WorldSize),
            SelfSupervisedLearningCommunicationBackend.NCCL => new NCCLCommunicationBackend<T>(distConfig.Rank, distConfig.WorldSize),
            SelfSupervisedLearningCommunicationBackend.MPI => new MPICommunicationBackend<T>(distConfig.Rank, distConfig.WorldSize),
            SelfSupervisedLearningCommunicationBackend.Gloo => new GlooCommunicationBackend<T>(distConfig.Rank, distConfig.WorldSize),
            _ => new InMemoryCommunicationBackend<T>(distConfig.Rank, distConfig.WorldSize)
        };
    }

    /// <summary>
    /// Gets whether this session is using distributed training.
    /// </summary>
    public bool IsDistributed => _isDistributed;

    /// <summary>
    /// Gets the world size (number of workers) for distributed training.
    /// </summary>
    public int WorldSize => _worldSize;

    /// <summary>
    /// Gets the rank of this worker in distributed training.
    /// </summary>
    public int Rank => _rank;

    /// <summary>
    /// Trains the SSL method for the specified number of epochs.
    /// </summary>
    /// <param name="dataLoader">Function that yields batches of data.</param>
    /// <param name="validationData">Optional validation data for k-NN evaluation.</param>
    /// <param name="validationLabels">Optional validation labels.</param>
    /// <returns>Training result.</returns>
    public SelfSupervisedLearningResult<T> Train(
        Func<IEnumerable<Tensor<T>>> dataLoader,
        Tensor<T>? validationData = null,
        int[]? validationLabels = null)
    {
        var totalEpochs = _config.PretrainingEpochs ?? 100;
        _startTime = DateTime.Now;
        _isTraining = true;

        FailureSharingBackend<T>? processes = null;
        NeuralNetworks.NeuralNetworkBase<T>? connected = null;
        try
        {
            if (_isDistributed && _communicationBackend is not null)
            {
                if (!_communicationBackend.IsInitialized) _communicationBackend.Initialize();
                processes = new FailureSharingBackend<T>(_communicationBackend);
                connected = ConnectProcesses(processes);
            }

            for (_currentEpoch = 0; _currentEpoch < totalEpochs && AllProcesses(_isTraining); _currentEpoch++)
            {
                TrainEpoch(dataLoader, validationData, validationLabels);
            }

            // Distributed: final barrier before returning result
            processes?.Barrier();
            return CreateResult();
        }
        catch (Exception ex)
        {
            processes?.ReportFailure(ex);
            return SelfSupervisedLearningResult<T>.Failure(ex.Message);
        }
        finally
        {
            if (connected is not null) connected.DistributedCoordinator = null;
            _coordinator?.Dispose();
            _coordinator = null;

            // The next training opens the connection again. MPI cannot be started twice in one program, so it stays open.
            if (_communicationBackend is not null and not MPICommunicationBackend<T>) _communicationBackend.Shutdown();
            _isTraining = false;
        }
    }

    /// <summary>
    /// Starts every process from process 0's weights and makes the encoder's training steps average their gradients.
    /// </summary>
    private NeuralNetworks.NeuralNetworkBase<T> ConnectProcesses(FailureSharingBackend<T> processes)
    {
        if (_config.Distributed is { GradientSyncFrequency: not 1 } settings)
        {
            throw new NotSupportedException(
                $"GradientSyncFrequency {settings.GradientSyncFrequency} is not supported: every step averages the gradients " +
                "of all processes. Use 1.");
        }

        if (_method.GetEncoder() is not NeuralNetworks.NeuralNetworkBase<T> encoder)
        {
            throw new NotSupportedException(
                $"A {_method.GetEncoder().GetType().Name} encoder cannot be trained on several processes; it needs to derive " +
                "from NeuralNetworkBase.");
        }

        _coordinator = new DistributedTapeCoordinator<T>(processes, DistributedStrategy.DDP,
            new ShardingConfiguration<T>(processes) { SyncBatchNorm = _config.Distributed?.SyncBatchNorm ?? true });
        SynchronizeParameters();
        _coordinator.BroadcastBuffers(encoder.CollectRegisteredBuffers(), encoder.InvalidateLayerWeightCaches);
        encoder.DistributedCoordinator = _coordinator;
        return encoder;
    }

    // Whether every process says yes. One process alone answers for itself.
    private bool AllProcesses(bool local) => _coordinator?.AllRanks(local) ?? local;

    /// <summary>
    /// Trains for a single epoch.
    /// </summary>
    private void TrainEpoch(
        Func<IEnumerable<Tensor<T>>> dataLoader,
        Tensor<T>? validationData,
        int[]? validationLabels)
    {
        OnEpochStart?.Invoke(_currentEpoch);
        _method.OnEpochStart(_currentEpoch);

        T epochLoss = default;
        int stepCount = 0;

        // An epoch ends for every process when one of them has no batch left: a step needs all of them.
        using var batches = dataLoader().GetEnumerator();
        while (AllProcesses(batches.MoveNext()))
        {
            var batch = batches.Current;

            // On several processes this averages their gradients before it changes the weights.
            var result = _method.TrainStep(batch);
            epochLoss = result.Loss;
            stepCount++;
            _globalStep++;

            OnStepComplete?.Invoke(_globalStep, result);

            // Check for collapse periodically (only on rank 0 to avoid duplicate warnings)
            if (_globalStep % 100 == 0 && _rank == 0)
            {
                // Get representations for collapse detection
                var representations = _method.Encode(batch);
                if (_metrics.DetectCollapse(representations))
                {
                    OnCollapseDetected?.Invoke(_currentEpoch);
                }
            }
        }

        // Epoch-end k-NN evaluation
        double knnAcc = 0;
        if (validationData is not null && validationLabels is not null &&
            _cachedTrainingFeatures is not null && _cachedTrainingLabels is not null)
        {
            knnAcc = ComputeKNNAccuracy(validationData, validationLabels);
        }

        // Record history
        var std = _metrics.ComputeRepresentationStd(
            _method.Encode(dataLoader().First()));

        _history.AddEpochMetrics(
            epochLoss, std, knnAcc,
            _method is SelfSupervisedLearningMethodBase<T> baseMethod ? baseMethod.GetEffectiveLearningRate() : 0,
            0);

        // Without synchronized batch normalization each process has its own running averages; all go on with process 0's.
        if (_coordinator is { } coordinator && _method.GetEncoder() is NeuralNetworks.NeuralNetworkBase<T> encoder)
        {
            coordinator.BroadcastBuffers(encoder.CollectRegisteredBuffers(), encoder.InvalidateLayerWeightCaches);
        }

        _method.OnEpochEnd(_currentEpoch);
        OnEpochEnd?.Invoke(_currentEpoch, epochLoss);
    }

    /// <summary>
    /// Synchronizes model parameters across all distributed workers.
    /// </summary>
    /// <remarks>
    /// <para>Call this method to ensure all workers have identical parameters.
    /// This is useful at initialization or after loading checkpoints.</para>
    /// </remarks>
    public void SynchronizeParameters()
    {
        if (!_isDistributed || _communicationBackend is null) return;

        // The method's own parameters include the projector and, where it has one, the momentum copy of the encoder.
        ICommunicationBackend<T> backend = _coordinator?.Backend ?? _communicationBackend;
        if (!backend.IsInitialized) backend.Initialize();
        if (_method is IParameterizable<T, Tensor<T>, Tensor<T>> method)
        {
            method.SetParameters(ShareParameters(backend, method.GetParameters()));
            return;
        }

        var encoder = _method.GetEncoder();
        encoder.UpdateParameters(ShareParameters(backend, encoder.GetParameters()));
    }

    private static Vector<T> ShareParameters(ICommunicationBackend<T> backend, Vector<T> parameters)
    {
        if (!CollectiveValues<T>.AllEqual(backend, parameters.Length))
        {
            throw new InvalidOperationException(
                "The processes have models with different numbers of parameters. Create the same model on each of them.");
        }

        // Broadcast from rank 0 to ensure all workers start with identical parameters
        return backend.Broadcast(parameters, root: 0);
    }

    /// <summary>
    /// Gets the effective batch size considering distributed training.
    /// </summary>
    /// <remarks>
    /// <para>For DDP, the effective batch size is local_batch_size * world_size.
    /// This is important for correctly scaling the learning rate.</para>
    /// </remarks>
    public int GetEffectiveBatchSize()
    {
        var localBatchSize = _config.BatchSize ?? 256;
        return localBatchSize * _worldSize;
    }

    /// <summary>
    /// Stops training gracefully.
    /// </summary>
    public void Stop()
    {
        _isTraining = false;
    }

    /// <summary>
    /// Resets the session for a new training run.
    /// </summary>
    public void Reset()
    {
        _currentEpoch = 0;
        _globalStep = 0;
        _history = new SelfSupervisedLearningTrainingHistory<T>();
        _method.Reset();
    }

    /// <summary>
    /// Gets the current training history.
    /// </summary>
    public SelfSupervisedLearningTrainingHistory<T> GetHistory() => _history;

    /// <summary>
    /// Runs evaluation on the current encoder.
    /// </summary>
    public SelfSupervisedLearningMetricReport<T> Evaluate(Tensor<T> data)
    {
        var z1 = _method.Encode(data);
        var z2 = _method.Encode(data); // Same data, different augmentation would be used in practice

        return _metrics.ComputeFullReport(z1, z2);
    }

    private SelfSupervisedLearningResult<T> CreateResult()
    {
        var elapsed = DateTime.Now - _startTime;

        // Report the method that actually ran, not the one the config names — the session is handed a
        // constructed method and the two can differ.
        var result = SelfSupervisedLearningResult<T>.Success(
            _method.GetEncoder(),
            _method.Name,
            _config,
            _history);

        result.TrainingTimeSeconds = elapsed.TotalSeconds;
        result.EpochsTrained = _currentEpoch;

        return result;
    }

    /// <summary>
    /// Caches training data for k-NN evaluation.
    /// </summary>
    /// <param name="trainingData">Training data batches.</param>
    /// <param name="trainingLabels">Corresponding labels.</param>
    public void CacheTrainingFeaturesForKNN(IEnumerable<Tensor<T>> trainingData, int[] trainingLabels)
    {
        // Encode all training data, keeping each batch's [batchSize, dim] feature rows
        var allFeatures = new List<Tensor<T>>();
        foreach (var batch in trainingData)
        {
            var encoded = _method.Encode(batch);
            var batchSize = encoded.Shape[0];
            var dim = encoded.Shape[1];

            if (batchSize > 0)
            {
                // A detached copy of the rows, as master's fresh feature arrays were
                using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                allFeatures.Add(Engine.TensorSlice(encoded, new[] { 0, 0 }, new[] { batchSize, dim }));
            }
        }

        if (allFeatures.Count == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(trainingData), "No training features were encoded.");
        }

        // Stack the rows into one [numSamples, featureDim] tensor
        using var stackNoGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        _cachedTrainingFeatures = Engine.TensorConcatenate(allFeatures.ToArray(), 0);
        _cachedTrainingLabels = trainingLabels;
    }

    /// <summary>
    /// Computes k-NN accuracy on validation data using cached training features.
    /// </summary>
    private double ComputeKNNAccuracy(Tensor<T> validationData, int[] validationLabels, int k = 20)
    {
        if (_cachedTrainingFeatures is null || _cachedTrainingLabels is null)
        {
            return 0;
        }

        var validationFeatures = _method.Encode(validationData);
        var numVal = validationFeatures.Shape[0];
        var numTrain = _cachedTrainingFeatures.Shape[0];
        var dim = validationFeatures.Shape[1];

        int correctCount = 0;

        for (int v = 0; v < numVal; v++)
        {
            // Compute distances to all training samples
            var distances = new (double distance, int label)[numTrain];

            for (int t = 0; t < numTrain; t++)
            {
                double dist = 0;
                for (int d = 0; d < dim; d++)
                {
                    var diff = NumOps.ToDouble(validationFeatures[v, d]) -
                               NumOps.ToDouble(_cachedTrainingFeatures[t, d]);
                    dist += diff * diff;
                }
                distances[t] = (dist, _cachedTrainingLabels[t]);
            }

            // Find k nearest neighbors
            Array.Sort(distances, (a, b) => a.distance.CompareTo(b.distance));

            // Majority vote among k nearest
            var labelCounts = new Dictionary<int, int>();
            for (int i = 0; i < Math.Min(k, numTrain); i++)
            {
                var label = distances[i].label;
                labelCounts[label] = labelCounts.GetValueOrDefault(label, 0) + 1;
            }

            // Find label with maximum count (manual implementation for .NET 4.7.1 compatibility)
            var predictedLabel = 0;
            var maxCount = -1;
            foreach (var kv in labelCounts)
            {
                if (kv.Value > maxCount)
                {
                    maxCount = kv.Value;
                    predictedLabel = kv.Key;
                }
            }

            if (predictedLabel == validationLabels[v])
            {
                correctCount++;
            }
        }

        return (double)correctCount / numVal;
    }

    /// <summary>
    /// Saves a checkpoint to disk.
    /// </summary>
    /// <param name="checkpointPath">Path to save the checkpoint.</param>
    public void SaveCheckpoint(string checkpointPath)
    {
        var checkpointData = new SelfSupervisedLearningCheckpointData
        {
            CurrentEpoch = _currentEpoch,
            GlobalStep = _globalStep,
            MethodType = _method.Name,
            ConfigJson = JsonSerializer.Serialize(_config),
            HistoryJson = JsonSerializer.Serialize(_history)
        };

        // Save checkpoint metadata
        var metadataPath = checkpointPath + ".meta";
        File.WriteAllText(metadataPath, JsonSerializer.Serialize(checkpointData));

        // Save encoder parameters
        var encoderParams = _method.GetEncoder().GetParameters();
        var paramsPath = checkpointPath + ".params";
        SaveParameters(paramsPath, encoderParams);
    }

    private static void SaveParameters(string path, Vector<T> parameters)
    {
        var doubleParams = new double[parameters.Length];
        for (int i = 0; i < parameters.Length; i++)
        {
            doubleParams[i] = NumOps.ToDouble(parameters[i]);
        }
        File.WriteAllBytes(path, DoubleArrayToBytes(doubleParams));
    }

    private static byte[] DoubleArrayToBytes(double[] data)
    {
        var bytes = new byte[data.Length * sizeof(double)];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static double[] BytesToDoubleArray(byte[] bytes)
    {
        var data = new double[bytes.Length / sizeof(double)];
        Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
        return data;
    }

    /// <summary>
    /// Creates a session from a pretrained checkpoint.
    /// </summary>
    /// <param name="checkpointPath">Path to the checkpoint file.</param>
    /// <param name="encoder">The encoder network to load weights into.</param>
    /// <param name="methodFactory">Factory to create the SSL method from the encoder.</param>
    /// <returns>A session restored from the checkpoint.</returns>
    public static SelfSupervisedLearningSession<T> FromCheckpoint(
        string checkpointPath,
        INeuralNetwork<T> encoder,
        Func<INeuralNetwork<T>, ISelfSupervisedLearningMethod<T>> methodFactory)
    {
        // Load checkpoint metadata
        var metadataPath = checkpointPath + ".meta";
        if (!File.Exists(metadataPath))
        {
            throw new FileNotFoundException($"Checkpoint metadata not found: {metadataPath}");
        }

        var metadataJson = File.ReadAllText(metadataPath);
        var checkpointData = JsonSerializer.Deserialize<SelfSupervisedLearningCheckpointData>(metadataJson)
            ?? throw new InvalidDataException("Failed to deserialize checkpoint metadata");

        // Load encoder parameters
        var paramsPath = checkpointPath + ".params";
        if (!File.Exists(paramsPath))
        {
            throw new FileNotFoundException($"Checkpoint parameters not found: {paramsPath}");
        }

        var paramBytes = File.ReadAllBytes(paramsPath);
        var doubleParams = BytesToDoubleArray(paramBytes);
        var parameters = new T[doubleParams.Length];
        for (int i = 0; i < doubleParams.Length; i++)
        {
            parameters[i] = NumOps.FromDouble(doubleParams[i]);
        }
        encoder.UpdateParameters(new Vector<T>(parameters));

        // Deserialize config
        var config = JsonSerializer.Deserialize<SelfSupervisedLearningConfig<T>>(checkpointData.ConfigJson)
            ?? new SelfSupervisedLearningConfig<T>();

        // Create method and session
        var method = methodFactory(encoder);
        var session = new SelfSupervisedLearningSession<T>(method, config)
        {
            _currentEpoch = checkpointData.CurrentEpoch,
            _globalStep = checkpointData.GlobalStep
        };

        // Restore history if available
        if (!string.IsNullOrEmpty(checkpointData.HistoryJson))
        {
            var history = JsonSerializer.Deserialize<SelfSupervisedLearningTrainingHistory<T>>(checkpointData.HistoryJson);
            if (history is not null)
            {
                session._history = history;
            }
        }

        return session;
    }
}

/// <summary>
/// Data structure for SSL checkpoint serialization.
/// </summary>
internal class SelfSupervisedLearningCheckpointData
{
    public int CurrentEpoch { get; set; }
    public int GlobalStep { get; set; }
    public string MethodType { get; set; } = string.Empty;
    public string ConfigJson { get; set; } = string.Empty;
    public string HistoryJson { get; set; } = string.Empty;
}
