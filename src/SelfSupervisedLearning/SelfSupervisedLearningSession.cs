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
    private readonly bool _isDistributed;
    private readonly int _worldSize;
    private readonly int _rank;
    private int _localStepCounter;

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
            SelfSupervisedLearningCommunicationBackend.InMemory => new InMemoryCommunicationBackend<T>(distConfig.WorldSize, distConfig.Rank),
            SelfSupervisedLearningCommunicationBackend.NCCL => new NCCLCommunicationBackend<T>(distConfig.WorldSize, distConfig.Rank),
            SelfSupervisedLearningCommunicationBackend.MPI => new MPICommunicationBackend<T>(distConfig.WorldSize, distConfig.Rank),
            SelfSupervisedLearningCommunicationBackend.Gloo => new GlooCommunicationBackend<T>(distConfig.WorldSize, distConfig.Rank),
            _ => new InMemoryCommunicationBackend<T>(distConfig.WorldSize, distConfig.Rank)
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
        _localStepCounter = 0;

        // Distributed: barrier to ensure all workers start together
        if (_isDistributed && _communicationBackend is not null)
        {
            _communicationBackend.Barrier();
        }

        try
        {
            for (_currentEpoch = 0; _currentEpoch < totalEpochs && _isTraining; _currentEpoch++)
            {
                TrainEpoch(dataLoader, validationData, validationLabels);
            }

            // Distributed: final barrier before returning result
            if (_isDistributed && _communicationBackend is not null)
            {
                _communicationBackend.Barrier();
            }

            return CreateResult();
        }
        catch (Exception ex)
        {
            return SelfSupervisedLearningResult<T>.Failure(ex.Message);
        }
        finally
        {
            _isTraining = false;
        }
    }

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

        // Get gradient sync frequency for DDP
        var gradientSyncFreq = _config.Distributed?.GradientSyncFrequency ?? 1;

        foreach (var batch in dataLoader())
        {
            var result = _method.TrainStep(batch);
            epochLoss = result.Loss;
            stepCount++;
            _globalStep++;
            _localStepCounter++;

            // DDP: Synchronize gradients across workers
            if (_isDistributed && _communicationBackend is not null)
            {
                if (_localStepCounter % gradientSyncFreq == 0)
                {
                    SynchronizeGradients();
                }
            }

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

        // DDP: Epoch-end barrier to synchronize all workers
        if (_isDistributed && _communicationBackend is not null)
        {
            _communicationBackend.Barrier();
        }

        _method.OnEpochEnd(_currentEpoch);
        OnEpochEnd?.Invoke(_currentEpoch, epochLoss);
    }

    /// <summary>
    /// Synchronizes gradients across all distributed workers using AllReduce.
    /// </summary>
    /// <remarks>
    /// <para>This is the core of DDP: after each worker computes local gradients,
    /// they are averaged across all workers using AllReduce. All workers then
    /// have identical gradients and will apply the same parameter update.</para>
    /// </remarks>
    private void SynchronizeGradients()
    {
        if (_communicationBackend is null) return;

        // Get encoder parameters and their gradients
        var encoder = _method.GetEncoder();
        var gradients = encoder.GetParameterGradients();

        if (gradients.Length == 0) return;

        // AllReduce to average gradients across all workers
        _communicationBackend.AllReduce(gradients, ReductionOperation.Average);

        // The encoder will use these averaged gradients in its next update
        // Note: This requires the SelfSupervisedLearningMethod to properly apply gradients after this sync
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

        var encoder = _method.GetEncoder();
        var parameters = encoder.GetParameters();

        // Broadcast from rank 0 to ensure all workers start with identical parameters
        var syncedParameters = _communicationBackend.Broadcast(parameters, root: 0);

        encoder.UpdateParameters(syncedParameters);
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

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGradDouble = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var validationFeatures = _method.Encode(validationData);
        var numVal = validationFeatures.Shape[0];
        var numTrain = _cachedTrainingFeatures.Shape[0];
        var dim = validationFeatures.Shape[1];

        // Cap per-chunk workspace to ~2 MiB of doubles (256K elements) so validation over large
        // cached feature banks stays memory-bounded instead of materializing full [numTrain, dim] buffers.
        const int MaxChunkElements = 256 * 1024;
        int chunkRows = Math.Max(1, Math.Min(numTrain, MaxChunkElements / Math.Max(1, dim)));

        int correctCount = 0;
        var distances = new (double distance, int label)[numTrain];
        int topK = Math.Max(0, Math.Min(k, numTrain));

        for (int v = 0; v < numVal; v++)
        {
            var vRow = Engine.TensorSlice(validationFeatures, new[] { v, 0 }, new[] { 1, dim }).Cast<double>();

            // Compute squared Euclidean distances to training samples in bounded row chunks
            for (int start = 0; start < numTrain; start += chunkRows)
            {
                int count = Math.Min(chunkRows, numTrain - start);
                var trainChunk = Engine.TensorSlice(_cachedTrainingFeatures, new[] { start, 0 }, new[] { count, dim }).Cast<double>();
                var vRowBroadcast = count == 1 ? vRow : Engine.TensorBroadcastTo(vRow, new[] { count, dim });
                var diff = Engine.TensorSubtract(vRowBroadcast, trainChunk);
                var distTensor = Engine.ReduceSum(Engine.TensorMultiply(diff, diff), new[] { 1 }, keepDims: false);
                var distChunk = (distTensor.IsContiguous ? distTensor : distTensor.Contiguous()).AsSpan();

                for (int t = 0; t < count; t++)
                {
                    int trainIdx = start + t;
                    distances[trainIdx] = (distChunk[t], _cachedTrainingLabels[trainIdx]);
                }
            }

            // Find k nearest neighbors
            Array.Sort(distances, (a, b) => a.distance.CompareTo(b.distance));

            // Majority vote among k nearest
            var labelCounts = new Dictionary<int, int>();
            for (int i = 0; i < topK; i++)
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
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var doubleParams = parameters.Length > 0
            ? Tensor<T>.FromVector(parameters).Cast<double>().ToArray()
            : Array.Empty<double>();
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
        Vector<T> loadedParameters;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            loadedParameters = doubleParams.Length > 0
                ? Tensor<double>.FromVector(new Vector<double>(doubleParams)).Cast<T>().ToVector()
                : new Vector<T>(0);
        }
        encoder.UpdateParameters(loadedParameters);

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
