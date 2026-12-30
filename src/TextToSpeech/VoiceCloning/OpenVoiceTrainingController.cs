using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.TextToSpeech.VoiceCloning;

/// <summary>Separate discriminator/generator optimizer steps over the actual paper graph.</summary>
internal sealed class OpenVoiceTrainingController<T>
{
    internal delegate T TrainingStep(Tensor<T> input, Tensor<T> target, Func<Tensor<T>, Tensor<T>, Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer);
    private readonly NeuralNetworkBase<T> _owner;
    private readonly OpenVoiceTrainingOptions _options;
    private readonly OpenVoiceTrainingOptions _optimizerSettings;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _supplied;
    private readonly Dictionary<string, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>> _optimizers = new();
    private IReadOnlyList<LayerBase<T>>? _selected;
    internal OpenVoiceTrainingGraph<T> Graph { get; }
    internal Action<string>? AfterStepForAudit { get; set; }

    internal OpenVoiceTrainingController(NeuralNetworkBase<T> owner, OpenVoiceTrainingGraph<T> graph,
        OpenVoiceTrainingOptions options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? supplied,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? generator = null,
        OpenVoiceTrainingOptions? optimizerSettings = null)
    {
        _owner = owner;
        Graph = graph;
        _options = options;
        _optimizerSettings = optimizerSettings ?? options;
        _supplied = supplied;
        if (generator is not null) _optimizers.Add("generator", generator);
    }

    internal IReadOnlyList<Tensor<T>> SelectParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_selected is null) return parameters;
        var selected = new HashSet<Tensor<T>>(TapeTrainingStep<T>.CollectParameters(_selected.Cast<ILayer<T>>().ToList()),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(selected.Contains).ToArray();
    }

    internal T Train(TtsTrainingSample<T> sample, TrainingStep step)
    {
        // The sample preparation and the no-grad generator forward run outside both step arenas. Under a caller's
        // TensorArena (the model builder, the test harness) nothing rewinds that arena between calls, so each call's
        // vocoder forward stayed allocated: about 650 MB per call on the generated fixture, out of memory within 80 s.
        // The steps still run in their own arenas (TrainWithCustomObjective).
        using var noCallerArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var data = Graph.Prepare(sample); var draw = Graph.Sample(data);
        _owner.SetTrainingMode(true);
        Tensor<T> generated;
        using (new NoGradScope<T>())
        {
            var value = Graph.Generate(data, draw);
            generated = new Tensor<T>(value.Shape.ToArray(), value.ToVector());
        }
        T Run(IReadOnlyList<LayerBase<T>> layers, string group, Func<Tensor<T>> objective)
        {
            _selected = layers;
            try { return step(data.Tokens, data.Audio, (_, _) => objective(), Optimizer(group)); }
            finally { _selected = null; }
        }
        Run(Graph.DiscriminatorLayers, "discriminator", () => Graph.DiscriminatorLoss(Graph.RealSegment(data, draw), generated));
        AfterStepForAudit?.Invoke("discriminator");
        var loss = Run(Graph.GeneratorLayers, "generator", () => Graph.GeneratorLoss(data, draw, adversarial: true, training: true));
        AfterStepForAudit?.Invoke("generator");
        _options.TrainingSteps++;
        return loss;
    }

    internal T Evaluate(TtsTrainingSample<T> sample)
    {
        using var noCallerArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var data = Graph.Prepare(sample); var draw = Graph.Sample(data);
        using var noGrad = new NoGradScope<T>();
        return Graph.GeneratorLoss(data, draw, adversarial: false, training: false)[0];
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Optimizer(string group)
    {
        if (_supplied is not null) return _supplied;
        if (_optimizers.TryGetValue(group, out var existing)) return existing;
        var optimizer = CreateOptimizer(_owner, _optimizerSettings, progress: _options);
        _optimizers.Add(group, optimizer);
        return optimizer;
    }

    internal static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(
        NeuralNetworkBase<T> owner, OpenVoiceTrainingOptions training, OpenVoiceV2Options? generator = null,
        OpenVoiceTrainingOptions? progress = null)
    {
        // The nested settings govern both steps. Explicit V2 generator settings can differ
        // from the discriminator recipe without changing the user's training options.
        var settings = training;
        if (generator is not null)
        {
            var defaults = new OpenVoiceV2Options();
            settings = new OpenVoiceTrainingOptions(training);
            if (generator.LearningRate != defaults.LearningRate) settings.LearningRate = generator.LearningRate;
            if (generator.Beta1 != defaults.Beta1) settings.Beta1 = generator.Beta1;
            if (generator.Beta2 != defaults.Beta2) settings.Beta2 = generator.Beta2;
            if (generator.Epsilon != defaults.Epsilon) settings.Epsilon = generator.Epsilon;
            if (generator.WeightDecay != defaults.WeightDecay) settings.WeightDecay = generator.WeightDecay;
        }

        // The counter belongs to the live training recipe, including after restoring a checkpoint.
        var schedule = new LambdaLRScheduler(settings.LearningRate, _ =>
        {
            var live = progress ?? generator?.Training ?? training;
            return Math.Pow(live.LearningRateDecay, Math.Truncate(live.TrainingSteps / (double)Math.Max(1, live.UpdatesPerEpoch)));
        });
        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(owner, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = settings.LearningRate,
            Beta1 = settings.Beta1, Beta2 = settings.Beta2,
            Epsilon = settings.Epsilon, WeightDecay = settings.WeightDecay,
            EnableGradientClipping = false, LearningRateScheduler = schedule,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch
        });
    }
}
