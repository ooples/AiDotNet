using System.Text;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;
using Newtonsoft.Json;

namespace AiDotNet.FineTuning;

/// <summary>
/// Base class for all fine-tuning methods.
/// </summary>
/// <remarks>
/// <para>
/// It scores answers with the model's own log-probabilities, puts them into batches, and updates a copy of the model with AdamW.
/// A method says which answers it compares and what its loss is. The model must be a neural network with tensor inputs and
/// outputs: a language model, whose questions and answers are lists of token ids, or a classifier, whose answer is a class.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation that all specific fine-tuning methods
/// (like DPO, RLHF, SimPO) build upon. It provides common functionality so each method
/// only needs to implement its unique training logic.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public abstract partial class FineTuningBase<T, TInput, TOutput> : IRecordsUsedSeed, IFineTuning<T, TInput, TOutput>, IModelShape
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    // --- declared state (ModelStateRegistry) ---
    // Identical in every model base because these bases are siblings over the same interfaces rather
    // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

    /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
    private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declare state here that the parameter vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
    /// by the declaration, so they cannot drift.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
    }
    /// <summary>Generated state declarations for fields declared across this model's hierarchy.</summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// Emitted by ModelStateGenerator into the partial model, so a model author declares nothing. The
    /// hand-written <c>RegisterState</c> beside it exists only for state the classifier genuinely
    /// cannot place; anything it CAN place belongs here, where it cannot be forgotten.
    /// </remarks>
    protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        RegisterGeneratedStateCore(state);
    }

    /// <summary>The declared state, registered once and lazily so it runs after the constructor.</summary>
    protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
    {
        get
        {
            if (!_declaredStateRegistered)
            {
                _declaredStateRegistered = true;
                RegisterGeneratedState(_declaredState);
                RegisterState(_declaredState);
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// The numeric operations helper for type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The configuration options for this fine-tuning method.
    /// </summary>
    protected FineTuningOptions<T> Options;

    /// <summary>
    /// Random number generator for training.
    /// </summary>
    protected Random Random;

    /// <summary>
    /// Metrics collected during training.
    /// </summary>
    protected FineTuningMetrics<T> CurrentMetrics;

    // The model the last run started from.
    private AnswerModel<T>? _reference;

    /// <summary>
    /// Initializes a new instance of the fine-tuning base class.
    /// </summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    protected FineTuningBase(FineTuningOptions<T> options)
    {
        Guard.NotNull(options);
        Options = options;
        Random = AiDotNet.Helpers.FitSeed.Start(options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        CurrentMetrics = new FineTuningMetrics<T>();
    }

    /// <inheritdoc/>
    public abstract string MethodName { get; }

    /// <inheritdoc/>
    public abstract FineTuningCategory Category { get; }

    /// <inheritdoc/>
    public abstract bool RequiresRewardModel { get; }

    /// <inheritdoc/>
    public abstract bool RequiresReferenceModel { get; }

    /// <inheritdoc/>
    public virtual bool SupportsPEFT => true;

    /// <summary>What scores an answer, for methods that learn from a reward.</summary>
    internal Func<TInput, TOutput, double>? RewardFunction { get; set; }

    /// <summary>What turns text into tokens, for methods that write their own prompts.</summary>
    internal ITokenizer? Tokenizer { get; set; }

    /// <summary>Called after each update with the network, its optimizer, the epoch, the update and the loss.</summary>
    internal Action<NeuralNetworkBase<T>, object, int, int, double>? AfterUpdate { get; set; }

    private protected static IEngine Engine => AiDotNetEngine.Current;

    private protected double LearningRate => Options.LearningRate ?? MethodDefaults(Options.MethodType).LearningRate;

    private protected int Epochs => Options.Epochs ?? MethodDefaults(Options.MethodType).Epochs;

    private protected double Beta => Options.Beta ?? MethodDefaults(Options.MethodType).Beta;

    /// <summary>Gets whether dropout stays on: by default only for methods that TRL 0.23.1 trains with it, or that learn from one good answer.</summary>
    private protected bool UsesDropout => Options.UseDropout
        ?? Options.MethodType is FineTuningMethodType.SFT or FineTuningMethodType.ConstitutionalAI or FineTuningMethodType.GRPO;

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">The model gives no probabilities for answers.</exception>
    public virtual Task<IFullModel<T, TInput, TOutput>> FineTuneAsync(
        IFullModel<T, TInput, TOutput> baseModel,
        FineTuningData<T, TInput, TOutput> trainingData,
        CancellationToken cancellationToken = default)
    {
        var (reference, policy) = Start(baseModel, trainingData);
        var examples = Examples(trainingData, reference);
        if (RequiresReferenceModel) ScoreReference(reference, examples);
        Train(policy, examples, 0, cancellationToken);
        return Task.FromResult(Finish(policy));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Gives the method's loss on the data as <see cref="FineTuningMetrics{T}.ValidationLoss"/> and, where answers are compared, how
    /// often the better one is more likely. A method that measures the distance to a reference model compares with the model
    /// that its last fine-tuning started from, or with <paramref name="model"/> itself when there was none.
    /// </remarks>
    public virtual Task<FineTuningMetrics<T>> EvaluateAsync(
        IFullModel<T, TInput, TOutput> model,
        FineTuningData<T, TInput, TOutput> evaluationData,
        CancellationToken cancellationToken = default)
    {
        Guard.NotNull(model);
        ValidateTrainingData(evaluationData);
        var answers = AnswerModel<T>.Create(model, evaluationData.Inputs[0], MethodName, Options.MaxSequenceLength);
        var examples = Examples(evaluationData, _reference ?? answers);
        if (RequiresReferenceModel) ScoreReference(_reference ?? answers, examples);

        double loss = 0, better = 0, worse = 0;
        int pairs = 0, won = 0;
        foreach (var batch in Blocks(examples))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var scored = new ExampleScores<T>(answers.Evaluate(Prepare(answers, batch)), batch);
            using (new NoGradScope<T>()) loss += NumOps.ToDouble(Loss(scored).ToArray()[0]) * batch.Count;
            var sums = scored.Scores.Sum.ToArray().Select(NumOps.ToDouble).ToArray();
            for (int i = 0; ComparesAnswers && i < batch.Count; i++)
            {
                var rows = scored.RowsOf(i);
                for (int k = 0; k + 1 < rows.Length; k++, pairs++)
                {
                    if (sums[rows[k]] > sums[rows[k + 1]]) won++;
                    better += sums[rows[k]];
                    worse += sums[rows[k + 1]];
                }
            }
        }

        var metrics = new FineTuningMetrics<T> { MethodName = MethodName, ValidationLoss = loss / examples.Count };
        if (pairs > 0)
        {
            metrics.PreferenceAccuracy = metrics.WinRate = (double)won / pairs;
            (metrics.ChosenLogProb, metrics.RejectedLogProb) = (better / pairs, worse / pairs);
            metrics.LogProbMargin = metrics.ChosenLogProb - metrics.RejectedLogProb;
        }

        return Task.FromResult(metrics);
    }

    /// <summary>Gets whether the answers of an example are ordered from better to worse.</summary>
    private protected virtual bool ComparesAnswers => true;

    /// <summary>Turns the data into questions with the answers that this method compares, some of them written by <paramref name="reference"/>.</summary>
    private protected virtual IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) =>
        throw new NotSupportedException($"{GetType().Name} has to override FineTuneAsync and EvaluateAsync.");

    /// <summary>The method's loss for a batch of scored answers, as one scalar on the gradient tape.</summary>
    private protected virtual Tensor<T> Loss(ExampleScores<T> answers) =>
        throw new NotSupportedException($"{GetType().Name} has to override FineTuneAsync and EvaluateAsync.");

    /// <summary>Checks the arguments, starts the metrics, and returns the untouched model and the copy to train.</summary>
    private protected (AnswerModel<T> Reference, AnswerModel<T> Policy) Start(
        IFullModel<T, TInput, TOutput> baseModel, FineTuningData<T, TInput, TOutput> trainingData)
    {
        Guard.NotNull(baseModel);
        ValidateTrainingData(trainingData);
        _reference = AnswerModel<T>.Create(baseModel, trainingData.Inputs[0], MethodName, Options.MaxSequenceLength);
        CurrentMetrics = new FineTuningMetrics<T> { MethodName = MethodName, TrainingStartTime = DateTime.UtcNow };
        return (_reference, _reference.With(CopyToTrain(_reference.Network)));
    }

    /// <summary>Copies a network with its mixed-precision setting, which a clone alone doesn't carry.</summary>
    private protected static NeuralNetworkBase<T> CopyToTrain(NeuralNetworkBase<T> network)
    {
        var copy = (NeuralNetworkBase<T>)network.Clone();
        if (network.ActiveMixedPrecisionContext is { } precision && !copy.IsMixedPrecisionEnabled)
            copy.EnableMixedPrecision(precision.Config);
        return copy;
    }

    private protected IFullModel<T, TInput, TOutput> Finish(AnswerModel<T> policy) => Finish((IFullModel<T, TInput, TOutput>)(object)policy.Network);

    private protected IFullModel<T, TInput, TOutput> Finish(IFullModel<T, TInput, TOutput> trained)
    {
        CurrentMetrics.TrainingEndTime = DateTime.UtcNow;
        CurrentMetrics.TrainingTimeSeconds = (CurrentMetrics.TrainingEndTime - CurrentMetrics.TrainingStartTime).TotalSeconds;
        return trained;
    }

    /// <summary>Writes down how likely the reference model finds each answer.</summary>
    private protected void ScoreReference(AnswerModel<T> reference, IReadOnlyList<AnswerExample<T>> examples)
    {
        foreach (var batch in Blocks(examples))
        {
            var sums = reference.Evaluate(Prepare(reference, batch)).Sum.ToArray();
            int next = 0;
            foreach (var example in batch) example.Reference = example.Answers.Select(_ => NumOps.ToDouble(sums[next++])).ToArray();
        }
    }

    /// <summary>Trains on the examples for all epochs, after <paramref name="updatesBefore"/> earlier updates of the same run.</summary>
    /// <returns>The number of updates so far.</returns>
    private protected int Train(AnswerModel<T> policy, IReadOnlyList<AnswerExample<T>> examples, int updatesBefore, CancellationToken cancellationToken) =>
        Train(policy.Network, examples, batch =>
        {
            var prepared = Prepare(policy, batch);
            return (prepared.Input, output => Loss(new ExampleScores<T>(policy.Score(output, prepared), batch)));
        }, updatesBefore, cancellationToken);

    /// <summary>Trains on batches of any kind of item.</summary>
    private protected int Train<TItem>(NeuralNetworkBase<T> network, IReadOnlyList<TItem> items,
        Func<IReadOnlyList<TItem>, (Tensor<T> Input, Func<Tensor<T>, Tensor<T>> Loss)> prepare, int updatesBefore, CancellationToken cancellationToken)
    {
        int accumulate = Math.Max(1, Options.GradientAccumulationSteps);
        int batches = (items.Count + Options.BatchSize - 1) / Options.BatchSize;
        int updates = Epochs * ((batches + accumulate - 1) / accumulate), update = updatesBefore;
        var trainer = new AnswerTrainer<T>(network, Options, LearningRate, updates, UsesDropout);
        for (int epoch = 0; epoch < Epochs; epoch++)
        {
            var parts = Blocks(Shuffled(items)).ToArray();
            for (int first = 0; first < parts.Length; first += accumulate)
            {
                cancellationToken.ThrowIfCancellationRequested();
                double loss = trainer.Update(parts.Skip(first).Take(accumulate).Select(prepare).ToArray());
                Record(trainer, epoch, ++update, updatesBefore + updates, loss);
            }
        }

        return update;
    }

    private protected void Record(AnswerTrainer<T> trainer, int epoch, int update, int updates, double loss)
    {
        UpdateMetrics(loss, update);
        LogProgress(update, updates, loss, $"epoch {epoch + 1}/{Epochs}");
        AfterUpdate?.Invoke(trainer.Network, trainer.Optimizer, epoch, update, loss);
    }

    /// <summary>Cuts a list into batches.</summary>
    private protected IEnumerable<IReadOnlyList<TItem>> Blocks<TItem>(IReadOnlyList<TItem> items)
    {
        for (int start = 0; start < items.Count; start += Options.BatchSize)
            yield return items.Skip(start).Take(Options.BatchSize).ToArray();
    }

    private protected TItem[] Shuffled<TItem>(IReadOnlyList<TItem> items)
    {
        var shuffled = items.ToArray();
        for (int i = shuffled.Length - 1; i > 0; i--)
        {
            int j = Random.Next(i + 1);
            (shuffled[i], shuffled[j]) = (shuffled[j], shuffled[i]);
        }

        return shuffled;
    }

    private protected static AnswerBatch<T> Prepare(AnswerModel<T> model, IReadOnlyList<AnswerExample<T>> examples) => model.Prepare(
        examples.SelectMany(example => example.Answers.Select(_ => example.Question)).ToArray(),
        examples.SelectMany(example => example.Answers).ToArray());

    private protected Tensor<T> AsTensor(object? value) => value as Tensor<T>
        ?? throw new NotSupportedException($"{MethodName} needs questions and answers as tensors, not {value?.GetType().Name ?? "null"}.");

    /// <summary>One example for each question, with its chosen and its rejected answer.</summary>
    private protected IReadOnlyList<AnswerExample<T>> Pairs(FineTuningData<T, TInput, TOutput> data) => data.HasPairwisePreferenceData
        ? data.Inputs.Select((question, i) => new AnswerExample<T>(AsTensor(question), AsTensor(data.ChosenOutputs[i]), AsTensor(data.RejectedOutputs[i]))).ToArray()
        : throw new ArgumentException($"{MethodName} needs ChosenOutputs and RejectedOutputs, one of each for every input.", nameof(data));

    /// <summary>One example for each question, with its answers from best to worst.</summary>
    private protected IReadOnlyList<AnswerExample<T>> Rankings(FineTuningData<T, TInput, TOutput> data)
    {
        if (!data.HasRankingData) return Pairs(data);
        if (data.RankedOutputs.Any(answers => answers.Length < 2))
            throw new ArgumentException($"{MethodName} needs at least two RankedOutputs for every input.", nameof(data));
        return data.Inputs.Select((question, i) => new AnswerExample<T>(AsTensor(question), data.RankedOutputs[i].Select(answer => AsTensor(answer)).ToArray())).ToArray();
    }

    /// <summary>Asks the reward function about an answer.</summary>
    private protected double Reward(TInput question, Tensor<T> answer) => (RewardFunction ?? throw new InvalidOperationException(
        $"{MethodName} scores answers that the model writes during training, so it needs FineTuningConfiguration.RewardFunction."))(question, (TOutput)(object)answer);

    /// <summary>Lets the model answer each question once and gives the mean and the spread of the rewards.</summary>
    private protected Task<FineTuningMetrics<T>> EvaluateRewards(IFullModel<T, TInput, TOutput> model, FineTuningData<T, TInput, TOutput> data,
        double temperature, CancellationToken cancellationToken)
    {
        Guard.NotNull(model);
        ValidateTrainingData(data);
        var answers = AnswerModel<T>.Create(model, data.Inputs[0], MethodName, Options.MaxSequenceLength);
        var rewards = new List<double>();
        foreach (var input in data.Inputs)
        {
            cancellationToken.ThrowIfCancellationRequested();
            rewards.Add(Reward(input, answers.Sample(AsTensor(input), 1, Sampling(temperature), Options.MaxNewTokens, Options.EndOfTextToken, Random)[0]));
        }

        double mean = rewards.Average();
        return Task.FromResult(new FineTuningMetrics<T>
        {
            MethodName = MethodName,
            AverageReward = mean,
            RewardStd = rewards.Count > 1 ? Math.Sqrt(rewards.Sum(reward => (reward - mean) * (reward - mean)) / (rewards.Count - 1)) : 0,
        });
    }

    private protected static SamplingOptions Sampling(double temperature, int topK = 0) => new() { Temperature = temperature, TopK = topK };

    /// <summary>
    /// The values a method uses when an option is null: from its paper (KTO, RRHF, RSO, GRPO) or its authors' code (DPO, SimPO,
    /// SPIN, PRO), else from Hugging Face's TRL 0.23.1.
    /// </summary>
    private static (double LearningRate, int Epochs, double Beta) MethodDefaults(FineTuningMethodType method) => method switch
    {
        FineTuningMethodType.DPO or FineTuningMethodType.RDPO => (5e-7, 1, 0.1),
        FineTuningMethodType.SimPO => (1e-6, 1, 0),
        FineTuningMethodType.KTO => (5e-6, 3, 0.1),
        FineTuningMethodType.RRHF => (2e-5, 3, 0),
        FineTuningMethodType.PRO => (5e-6, 2, 0),
        FineTuningMethodType.SPIN => (5e-7, 3, 0.1),
        FineTuningMethodType.RSO => (1e-5, 3, 0.05),
        FineTuningMethodType.RLHF or FineTuningMethodType.PPO => (3e-6, 1, 0),
        FineTuningMethodType.SFT or FineTuningMethodType.ConstitutionalAI => (2e-5, 3, 0),
        _ => (1e-6, 3, 0.1),
    };

    /// <inheritdoc/>
    public FineTuningOptions<T> GetOptions() => Options;

    /// <inheritdoc/>
    public virtual void Reset()
    {
        CurrentMetrics = new FineTuningMetrics<T>();
        Random = AiDotNet.Helpers.FitSeed.Start(Options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
    }

    /// <inheritdoc/>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        var json = JsonConvert.SerializeObject(Options, Formatting.None);
        return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, Encoding.UTF8.GetBytes(json));
    }

    /// <inheritdoc/>
    public virtual void Deserialize(byte[] data)
    {
        // Strips and applies any declared-state trailer, so the body below reads the payload
        // exactly as it did before this existed.
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        data = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, data);
        if (data == null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        var json = Encoding.UTF8.GetString(data);
        Options = ReadOptions(json);
    }

    // The methods that 0.238.0 removed because they had no implementation, by their numbers in saved files.
    private static readonly Dictionary<int, string> RemovedMethods = new()
    {
        [4] = "RLAIF", [5] = "RLVR", [6] = "REINFORCE", [13] = "CalDPO", [14] = "TPO", [15] = "APO", [16] = "LCPO", [20] = "SLiCHF",
        [21] = "NCA", [22] = "SafeNCA", [25] = "SafeEXO", [27] = "KnowledgeDistillation", [28] = "GAPO",
    };

    private static FineTuningOptions<T> ReadOptions(string json)
    {
        string? saved = Newtonsoft.Json.Linq.JObject.Parse(json)[nameof(FineTuningOptions<T>.MethodType)]?.ToString();
        if (saved is not null)
        {
            string? removed = int.TryParse(saved, out int number)
                ? RemovedMethods.TryGetValue(number, out var name) ? name : null
                : RemovedMethods.Values.FirstOrDefault(method => method == saved);
            if (removed is not null)
                throw new NotSupportedException($"This file was saved with the fine-tuning method {removed}, which no longer exists because it "
                    + "never had an implementation. Create new FineTuningOptions with one of the methods in FineTuningMethodType.");
            if (!Enum.TryParse(saved, out FineTuningMethodType known) || !Enum.IsDefined(typeof(FineTuningMethodType), known))
                throw new NotSupportedException($"This file names an unknown fine-tuning method: {saved}.");
        }

        return JsonConvert.DeserializeObject<FineTuningOptions<T>>(json) ?? new FineTuningOptions<T>();
    }

    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        return Array.Empty<int>();
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        return Array.Empty<int>();
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc/>
    public virtual void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        var fullPath = Path.GetFullPath(filePath);
        var directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }

        byte[] data = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            data, this, GetInputShape(), GetOutputShape(), SerializationFormat.Json);
        File.WriteAllBytes(fullPath, envelopedData);
    }

    /// <inheritdoc/>
    public virtual void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        var fullPath = Path.GetFullPath(filePath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException("Fine-tuning configuration file not found.", fullPath);
        }

        byte[] data = File.ReadAllBytes(fullPath);

        // Extract payload from AIMF envelope
        data = ModelFileHeader.ExtractPayload(data);

        Deserialize(data);
    }

    /// <summary>
    /// Validates that the training data is appropriate for this fine-tuning method.
    /// </summary>
    /// <param name="data">The training data to validate.</param>
    /// <exception cref="ArgumentException">Thrown if the data is invalid for this method.</exception>
    protected virtual void ValidateTrainingData(FineTuningData<T, TInput, TOutput> data)
    {
        if (data == null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        if (data.Count == 0)
        {
            throw new ArgumentException("Training data cannot be empty.", nameof(data));
        }
    }

    /// <summary>
    /// Updates training metrics with batch results.
    /// </summary>
    /// <param name="batchLoss">The loss for the current batch.</param>
    /// <param name="step">The current training step.</param>
    protected virtual void UpdateMetrics(double batchLoss, int step)
    {
        CurrentMetrics.LossHistory.Add(batchLoss);
        CurrentMetrics.TrainingLoss += (batchLoss - CurrentMetrics.TrainingLoss) / CurrentMetrics.LossHistory.Count;
        CurrentMetrics.TrainingSteps = step;
    }

    /// <summary>
    /// Logs training progress.
    /// </summary>
    /// <param name="step">The current step.</param>
    /// <param name="totalSteps">The total number of steps.</param>
    /// <param name="loss">The current loss.</param>
    /// <param name="additionalInfo">Optional additional information to log.</param>
    protected virtual void LogProgress(int step, int totalSteps, double loss, string? additionalInfo = null)
    {
        if (Options.LoggingSteps > 0 && step % Options.LoggingSteps == 0)
        {
            var message = $"[{MethodName}] Step {step}/{totalSteps} - Loss: {loss:F4}";
            if (!string.IsNullOrEmpty(additionalInfo))
            {
                message += $" - {additionalInfo}";
            }

            Console.WriteLine(message);
        }
    }
}
