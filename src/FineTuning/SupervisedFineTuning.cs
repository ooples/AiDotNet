using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Validation;

namespace AiDotNet.FineTuning;

/// <summary>
/// Supervised Fine-Tuning (SFT): trains on questions with the answers they should get.
/// </summary>
/// <remarks>
/// <para>A language model or classifier minimises the negative log-likelihood of the answers, averaged over all their tokens; the question's own
/// tokens don't count. If the outputs are targets of another kind, or a loss function is given, a neural network minimises that loss, by
/// default its own. Other models that compute gradients take one plain gradient step for each example.</para>
/// <para><b>For Beginners:</b> SFT is teaching by example: many questions with good answers. It is usually the first stage, before a method that
/// learns from comparisons.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class SupervisedFineTuning<T, TInput, TOutput> : FineTuningBase<T, TInput, TOutput>
{
    private readonly ILossFunction<T>? _customLossFunction;

    /// <summary>
    /// Initializes a new instance of SFT with default loss function.
    /// </summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    public SupervisedFineTuning(FineTuningOptions<T> options)
        : this(options, null)
    {
    }

    /// <summary>
    /// Initializes a new instance of SFT with a custom loss function.
    /// </summary>
    /// <param name="options">The fine-tuning configuration options.</param>
    /// <param name="lossFunction">Custom loss function, or null for the likelihood of the answers or the model's own loss.</param>
    public SupervisedFineTuning(FineTuningOptions<T> options, ILossFunction<T>? lossFunction)
        : base(options)
    {
        options.MethodType = FineTuningMethodType.SFT;
        _customLossFunction = lossFunction;
    }

    /// <inheritdoc/>
    public override string MethodName => "SFT";

    /// <inheritdoc/>
    public override FineTuningCategory Category => FineTuningCategory.SupervisedFineTuning;

    /// <inheritdoc/>
    public override bool RequiresRewardModel => false;

    /// <inheritdoc/>
    public override bool RequiresReferenceModel => false;

    /// <inheritdoc/>
    protected override void ValidateTrainingData(FineTuningData<T, TInput, TOutput> data)
    {
        base.ValidateTrainingData(data);
        if (!data.HasSFTData)
        {
            throw new ArgumentException("SFT requires Inputs and Outputs arrays with matching lengths.", nameof(data));
        }
    }

    /// <inheritdoc/>
    public override Task<IFullModel<T, TInput, TOutput>> FineTuneAsync(
        IFullModel<T, TInput, TOutput> baseModel,
        FineTuningData<T, TInput, TOutput> trainingData,
        CancellationToken cancellationToken = default)
    {
        Guard.NotNull(baseModel);
        ValidateTrainingData(trainingData);
        if (LearnsAnswers(baseModel, trainingData)) return base.FineTuneAsync(baseModel, trainingData, cancellationToken);

        CurrentMetrics = new FineTuningMetrics<T> { MethodName = MethodName, TrainingStartTime = DateTime.UtcNow };
        var items = trainingData.Inputs.Zip(trainingData.Outputs, (input, output) => (Input: input, Output: output)).ToArray();
        if (baseModel is NeuralNetworkBase<T> network && typeof(TInput) == typeof(Tensor<T>) && typeof(TOutput) == typeof(Tensor<T>))
        {
            var copy = CopyToTrain(network);
            var loss = _customLossFunction ?? copy.DefaultLossFunction;
            Train(copy, items, batch =>
            {
                var targets = AnswerModel<T>.Stack(batch.Select(item => AsTensor(item.Output)).ToArray());
                return (AnswerModel<T>.Stack(batch.Select(item => AsTensor(item.Input)).ToArray()), output => loss.ComputeTapeLoss(output, targets));
            }, 0, cancellationToken);
            return Task.FromResult(Finish((IFullModel<T, TInput, TOutput>)(object)copy));
        }

        var model = baseModel.DeepCopy();
        var lossFunction = _customLossFunction ?? model.DefaultLossFunction;
        var gradientModel = InterfaceGuard.GradientComputable(model);
        int update = 0, updates = Epochs * ((items.Length + Options.BatchSize - 1) / Options.BatchSize);
        for (int epoch = 0; epoch < Epochs; epoch++)
        {
            foreach (var batch in Blocks(Shuffled(items)))
            {
                cancellationToken.ThrowIfCancellationRequested();
                double loss = 0;
                foreach (var (input, output) in batch)
                {
                    loss += LossOf(model, input, output, lossFunction) / batch.Count;
                    gradientModel.ApplyGradients(gradientModel.ComputeGradients(input, output, lossFunction), NumOps.FromDouble(LearningRate));
                }

                UpdateMetrics(loss, ++update);
                LogProgress(update, updates, loss, $"epoch {epoch + 1}/{Epochs}");
            }
        }

        return Task.FromResult(Finish(model));
    }

    /// <inheritdoc/>
    /// <remarks>The custom metric "accuracy" is the share of outputs whose largest value is where the target's is.</remarks>
    public override async Task<FineTuningMetrics<T>> EvaluateAsync(
        IFullModel<T, TInput, TOutput> model,
        FineTuningData<T, TInput, TOutput> evaluationData,
        CancellationToken cancellationToken = default)
    {
        Guard.NotNull(model);
        ValidateTrainingData(evaluationData);
        if (LearnsAnswers(model, evaluationData))
            return await base.EvaluateAsync(model, evaluationData, cancellationToken).ConfigureAwait(false);

        var lossFunction = _customLossFunction ?? model.DefaultLossFunction;
        double loss = 0;
        int correct = 0;
        for (int i = 0; i < evaluationData.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var prediction = ConversionsHelper.ConvertToVector<T, TOutput>(model.Predict(evaluationData.Inputs[i]));
            var target = ConversionsHelper.ConvertToVector<T, TOutput>(evaluationData.Outputs[i]);
            loss += NumOps.ToDouble(lossFunction.CalculateLoss(prediction, target));
            if (Largest(prediction) == Largest(target)) correct++;
        }

        var metrics = new FineTuningMetrics<T> { MethodName = MethodName, ValidationLoss = loss / evaluationData.Count };
        metrics.CustomMetrics["accuracy"] = (double)correct / evaluationData.Count;
        return metrics;
    }

    private protected override bool ComparesAnswers => false;

    private protected override IReadOnlyList<AnswerExample<T>> Examples(FineTuningData<T, TInput, TOutput> data, AnswerModel<T> reference) =>
        data.Inputs.Select((question, i) => new AnswerExample<T>(AsTensor(question), AsTensor(data.Outputs[i]))).ToArray();

    private protected override Tensor<T> Loss(ExampleScores<T> answers) => answers.Scores.NegativeLogLikelihood(answers.Rows(0));

    private bool LearnsAnswers(object model, FineTuningData<T, TInput, TOutput> data) => _customLossFunction is null
        && AnswerModel<T>.TryCreate(model, data.Inputs[0], MethodName, Options.MaxSequenceLength, out _) is { } answers
        && data.Outputs.All(output => output is Tensor<T> answer && answers.CanScore(answer));

    private static double LossOf(IFullModel<T, TInput, TOutput> model, TInput input, TOutput output, ILossFunction<T> loss) => NumOps.ToDouble(loss.CalculateLoss(
        ConversionsHelper.ConvertToVector<T, TOutput>(model.Predict(input)), ConversionsHelper.ConvertToVector<T, TOutput>(output)));

    private static int Largest(Vector<T> values)
    {
        var numbers = values.ToArray().Select(NumOps.ToDouble).ToArray();
        return Array.IndexOf(numbers, numbers.Max());
    }
}
