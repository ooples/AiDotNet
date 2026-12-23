using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Trains a linear classifier on a pretrained encoder, alone or together with the encoder.</summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> After pretraining, a few labelled samples are often enough to teach the encoder your classes.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Framework for Contrastive Learning of Visual Representations", "https://arxiv.org/abs/2002.05709", Year = 2020, Authors = "Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton")]
public class SelfSupervisedLearningFineTuningPipeline<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly INeuralNetwork<T> _encoder;
    private readonly int _encoderOutputDim;
    private readonly int _numClasses;
    private readonly FineTuningConfig _config = new();
    private readonly LinearProjector<T> _classifier;

    /// <summary>Raised after every epoch, with its number, the number of all epochs and its mean loss.</summary>
    public event Action<int, int, double>? OnProgress;

    /// <summary>Creates the pipeline.</summary>
    /// <param name="encoder">The pretrained encoder.</param>
    /// <param name="encoderOutputDim">The width of its output.</param>
    /// <param name="numClasses">The number of classes.</param>
    public SelfSupervisedLearningFineTuningPipeline(INeuralNetwork<T> encoder, int encoderOutputDim, int numClasses)
    {
        Guard.NotNull(encoder);
        Guard.Positive(encoderOutputDim);
        Guard.Positive(numClasses);
        _encoder = encoder;
        _encoderOutputDim = encoderOutputDim;
        _numClasses = numClasses;
        _classifier = new LinearProjector<T>(encoderOutputDim, numClasses);
    }

    /// <summary>Changes the settings.</summary>
    /// <param name="configure">Receives the settings.</param>
    public SelfSupervisedLearningFineTuningPipeline<T> WithConfig(Action<FineTuningConfig> configure)
    {
        Guard.NotNull(configure);
        configure(_config);
        return this;
    }

    /// <summary>Chooses which weights change.</summary>
    /// <param name="strategy">The strategy.</param>
    public SelfSupervisedLearningFineTuningPipeline<T> WithStrategy(FineTuningStrategy strategy)
    {
        _config.Strategy = strategy;
        return this;
    }

    /// <summary>Trains with stochastic gradient descent, momentum 0.9 and a cosine schedule.</summary>
    /// <param name="data">The samples, <c>[samples, ...]</c>.</param>
    /// <param name="labels">Their classes, from 0.</param>
    /// <param name="validationData">Samples to test on after every epoch, or null.</param>
    /// <param name="validationLabels">Their classes.</param>
    public FineTuningResult<T> Train(Tensor<T> data, int[] labels, Tensor<T>? validationData = null, int[]? validationLabels = null)
    {
        Check(data, labels);
        if (_encoder is not NeuralNetworkBase<T> && _config.Strategy != FineTuningStrategy.LinearProbing)
            throw new NotSupportedException($"A {_encoder.GetType().Name} exposes no trainable tensors; use {nameof(FineTuningStrategy.LinearProbing)}.");
        int epochs = _config.Epochs ?? 100, samples = labels.Length, batchSize = Math.Min(_config.BatchSize ?? 256, samples);
        Guard.Positive(epochs);
        Guard.Positive(batchSize);
        var random = _config.Seed is { } seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        var updater = new SelfSupervisedLearningUpdater<T>();
        var settings = new SelfSupervisedLearningUpdater<T>.Settings(
            SelfSupervisedLearningOptimizerType.SGD, _config.WeightDecay, false, 0.9, false, 0.9, 0.999, 0, false);
        var result = new FineTuningResult<T>();
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            double rate = SelfSupervisedLearningRecipe.Cosine(_config.LearningRate ?? 0.01, 0, (double)epoch / epochs);
            var trained = EncoderTensors(epoch, epochs);
            var order = Enumerable.Range(0, samples).OrderBy(_ => random.Next()).ToArray();
            double loss = 0;
            for (int start = 0; start < samples; start += batchSize)
            {
                var batch = order.Skip(start).Take(batchSize).ToArray();
                loss += batch.Length * Step(SampleRows.Take(data, batch), batch.Select(sample => labels[sample]).ToArray(), trained, rate, updater, settings);
            }

            result.TrainAccuracies.Add(Evaluate(data, labels));
            if (validationData is not null && validationLabels is not null)
            {
                double accuracy = Evaluate(validationData, validationLabels);
                if (result.ValidAccuracies.Count == 0 || accuracy > result.BestValidAccuracy)
                {
                    result.BestValidAccuracy = accuracy;
                    result.BestEpoch = epoch;
                }

                result.ValidAccuracies.Add(accuracy);
                result.FinalValidAccuracy = accuracy;
            }

            OnProgress?.Invoke(epoch, epochs, loss / samples);
        }

        result.FinalTrainAccuracy = result.TrainAccuracies[^1];
        return result;
    }

    // Gradual unfreezing starts with the classifier alone and adds the encoder's tensors from its output to its input.
    private IReadOnlyList<Tensor<T>> EncoderTensors(int epoch, int epochs)
    {
        if (_config.Strategy == FineTuningStrategy.LinearProbing || _encoder is not NeuralNetworkBase<T> network) return [];
        var all = network.CollectModelTrainableTensors();
        if (_config.Strategy == FineTuningStrategy.FullFineTuning) return all;
        int count = (int)Math.Ceiling(all.Count * Math.Min(1, 2.0 * epoch / epochs));
        return all.Skip(all.Count - count).ToList();
    }

    private double Step(Tensor<T> batch, int[] labels, IReadOnlyList<Tensor<T>> encoderTensors, double rate,
        SelfSupervisedLearningUpdater<T> updater, SelfSupervisedLearningUpdater<T>.Settings settings)
    {
        bool learns = encoderTensors.Count > 0;
        _encoder.SetTrainingMode(learns);
        var fixedFeatures = learns ? null : _encoder.Predict(batch);
        var targets = Engine.TensorOneHot<T>(new Tensor<int>(labels, new[] { labels.Length }), _numClasses);
        var classifier = _classifier.GetTrainableTensors();
        var loss = TapeTrainingStepper<T>.EagerTapeStep(
            () =>
            {
                var features = fixedFeatures ?? ((NeuralNetworkBase<T>)_encoder).ForwardForTraining(batch);
                var logs = ObjectiveOps.LogSoftmax(Logits(features), axis: 1);
                return Engine.TensorMultiplyScalar(
                    Engine.ReduceSum(Engine.TensorMultiply(logs, targets), null, keepDims: false), NumOps.FromDouble(-1.0 / labels.Length));
            },
            () => encoderTensors.Concat(classifier).ToList(),
            context =>
            {
                var updates = encoderTensors.Select(tensor => (tensor, rate * _config.EncoderLRMultiplier))
                    .Concat(classifier.Select(tensor => (tensor, rate)))
                    .Where(entry => context.Gradients.ContainsKey(entry.tensor))
                    .Select(entry => (entry.tensor, context.Gradients[entry.tensor], entry.Item2)).ToList();
                updater.Step(updates, settings);
                (_encoder as NeuralNetworkBase<T>)?.InvalidateLayerWeightCaches();
            },
            batch, targets,
            (_, _) => throw new NotSupportedException("Fine-tuning evaluates a step once."),
            (_, _) => throw new NotSupportedException("Fine-tuning evaluates a step once."));
        _encoder.SetTrainingMode(false);
        return NumOps.ToDouble(loss);
    }

    private Tensor<T> Logits(Tensor<T> features)
        => _classifier.Project(features.Rank == 2 ? features : Engine.Reshape(features, new[] { features.Shape[0], _encoderOutputDim }));

    /// <summary>Predicts the class of every sample.</summary>
    /// <param name="data">The samples.</param>
    public int[] PredictClasses(Tensor<T> data)
    {
        Guard.NotNull(data);
        _encoder.SetTrainingMode(false);
        using var noGrad = new NoGradScope<T>();
        return Engine.TensorArgMax(Logits(SampleRows.Encode(_encoder.Predict, data)), 1).ToArray();
    }

    /// <summary>Gets the share of samples whose class is predicted correctly.</summary>
    /// <param name="testData">The samples.</param>
    /// <param name="testLabels">Their classes.</param>
    public double Evaluate(Tensor<T> testData, int[] testLabels)
    {
        Check(testData, testLabels);
        return PredictClasses(testData).Zip(testLabels, (predicted, label) => predicted == label ? 1.0 : 0.0).Average();
    }

    private void Check(Tensor<T> data, int[] labels)
    {
        Guard.NotNull(data);
        Guard.NotNull(labels);
        if (labels.Length == 0 || data.Shape[0] != labels.Length)
            throw new ArgumentException($"{data.Shape[0]} samples need as many labels; got {labels.Length}.", nameof(labels));
        if (labels.Any(label => label < 0 || label >= _numClasses))
            throw new ArgumentException($"The labels must be from 0 to {_numClasses - 1}.", nameof(labels));
    }
}
