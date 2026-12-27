using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.SelfSupervisedLearning;

/// <content>What a training run driven by the model builder sets on the method, for the length of that run.</content>
public abstract partial class SelfSupervisedLearningMethodBase<T>
{
    // The builder's input preparation (scaling). The augmentations work on pixel values, so it runs on their result.
    [Scratch]
    private Func<Tensor<T>, Tensor<T>>? _inputPreparation;

    /// <summary>The settings the method was made with.</summary>
    internal SelfSupervisedLearningConfig<T> Settings => _config;

    /// <summary>
    /// Trains with the given run's settings until the returned scope is disposed, then gives the method its own back.
    /// The rate, warm-up and momentum schedules read them on every step, so they must describe the run that is made.
    /// </summary>
    /// <param name="run">The settings of the run. Only the ones a step reads are taken over.</param>
    /// <param name="inputPreparation">Applied to every view before the encoder sees it, or null.</param>
    internal IDisposable EnterRun(SelfSupervisedLearningConfig<T> run, Func<Tensor<T>, Tensor<T>>? inputPreparation)
    {
        var scope = new RunScope(this);
        CopyRunSettings(run, _config);
        _inputPreparation = inputPreparation;
        RestartRun();
        return scope;
    }

    private static void CopyRunSettings(SelfSupervisedLearningConfig<T> from, SelfSupervisedLearningConfig<T> to)
    {
        to.PretrainingEpochs = from.PretrainingEpochs;
        to.BatchSize = from.BatchSize;
        to.LearningRate = from.LearningRate;
        to.UseCosineDecay = from.UseCosineDecay;
        to.WarmupEpochs = from.WarmupEpochs;
        to.WeightDecay = from.WeightDecay;
        to.OptimizerType = from.OptimizerType;
        to.Seed = from.Seed;
    }

    // The papers tuned rate and weight decay for their optimizer. BYOL's 0.2 is a LARS rate, and AdamW's decoupled decay
    // of 0.1 is no L2 penalty for Adam, so neither is a default for another optimizer.
    private bool UsesPaperOptimizer => _config.OptimizerType is null || _config.OptimizerType == DefaultOptimizerType;

    private double EffectiveWeightDecay => _config.WeightDecay ?? (UsesPaperOptimizer ? DefaultWeightDecay : 0.0);

    /// <summary>The weight decay when the configuration sets neither one nor another optimizer: the paper's.</summary>
    private protected virtual double DefaultWeightDecay => 0.0;

    /// <summary>The warm-up epochs when the configuration sets none: the paper's.</summary>
    private protected virtual int DefaultWarmupEpochs => 10;

    /// <summary>The loss temperature when the configuration sets none: the paper's.</summary>
    private protected virtual double DefaultTemperature => 0.07;

    /// <summary>AdamW's second beta in the paper's recipe.</summary>
    private protected virtual double DefaultAdamWBeta2 => 0.999;

    /// <summary>Whether the paper's AdamW recipe leaves biases and normalization weights out of the weight decay.</summary>
    private protected virtual bool ExcludesBiasAndNormFromWeightDecay => false;

    /// <summary>What a stepped schedule multiplies the rate by in an epoch, or null when the method decays by cosine.</summary>
    private protected virtual double? StepDecayFactor(int epoch) => null;

    /// <summary>The epochs the learning rate warms up for, unless the run is too short for them.</summary>
    internal int PlannedWarmupEpochs => _config.WarmupEpochs ?? DefaultWarmupEpochs;

    /// <summary>Drops what a former run left behind: its optimizer and its random draws.</summary>
    private protected virtual void RestartRun()
    {
        _viewPolicies = null;
        _trainingOptimizer = null;
        ForgetStepTargets();
    }

    /// <summary>The views as the encoder gets them.</summary>
    private protected virtual (Tensor<T> View1, Tensor<T> View2) PrepareViews(Tensor<T> view1, Tensor<T> view2)
    {
        if (_inputPreparation is null) return (view1, view2);
        var first = PrepareView(view1);
        return (first, ReferenceEquals(view1, view2) ? first : PrepareView(view2));
    }

    private protected Tensor<T> PrepareView(Tensor<T> view) => _inputPreparation is null ? view : _inputPreparation(view);

    /// <summary>The momentum copy of the encoder, when the method has one.</summary>
    private protected virtual IMomentumEncoder<T>? GetTargetEncoder() => null;

    // The target network's outputs for the views of the step in flight.
    [Scratch]
    private List<(Tensor<T> View, Tensor<T> Output)>? _stepTargets;

    private void ForgetStepTargets() => _stepTargets = null;

    /// <summary>What the target network (momentum encoder and its head) makes of a view.</summary>
    private protected virtual Tensor<T> ForwardTarget(Tensor<T> view) =>
        throw new NotSupportedException($"{Name} has no target network.");

    /// <summary>Whether the objective compares with the target's output for the first view too.</summary>
    private protected virtual bool TargetSeesFirstView => true;

    /// <summary>
    /// The target's output for a view, without a gradient. A training step computes it once, before its objective is
    /// recorded: the objective may run more than once, and the target's batch normalization must see each view once.
    /// </summary>
    private protected Tensor<T> TargetOf(Tensor<T> view)
    {
        if (_stepTargets is { } targets)
        {
            foreach (var (seen, output) in targets)
                if (ReferenceEquals(seen, view)) return output;
        }

        return ComputeTarget(view);
    }

    private Tensor<T> ComputeTarget(Tensor<T> view)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.StopGradient(ForwardTarget(view));
    }

    /// <summary>
    /// The momentum encoder's output in a training step. As in the authors' code, its batch normalization uses the
    /// statistics of the batch; see <see cref="MomentumEncoder{T}.EncodeForTrainingStep"/>.
    /// </summary>
    private protected static Tensor<T> EncodeTarget(IMomentumEncoder<T> target, Tensor<T> view) =>
        target is MomentumEncoder<T> own ? own.EncodeForTrainingStep(view) : target.Encode(view);

    /// <summary>Runs before the step's objective is recorded.</summary>
    private protected virtual void PrepareStep(Tensor<T> view1, Tensor<T> view2)
    {
        ForgetStepTargets();
        if (GetTargetEncoder() is not { } target) return;
        StartTargetEqual(target, view1);

        var targets = new List<(Tensor<T> View, Tensor<T> Output)>();
        if (TargetSeesFirstView) targets.Add((view1, ComputeTarget(view1)));
        targets.Add((view2, ComputeTarget(view2)));
        _stepTargets = targets;
    }

    // An encoder that sizes its layers on the first input had no weights yet when its momentum copy was made, so the two
    // would start apart; the papers start them equal.
    private void StartTargetEqual(IMomentumEncoder<T> target, Tensor<T> view1)
    {
        if ( _encoder is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> online
            || !online.HasLazyUninitializedLayers())
        {
            return;
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        online.SetTrainingMode(false);
        _ = online.Predict(view1);
        _ = target.Encode(view1);
        target.CopyFromMainEncoder(online);
        online.SetTrainingMode(true);
    }

    /// <summary>What <see cref="Encode"/> hands to the encoder for an input.</summary>
    private protected virtual Tensor<T> ToEncoderInput(Tensor<T> input) => input;

    /// <summary>The seed for a head made next to an encoder, so a seeded encoder gets reproducible heads.</summary>
    private protected static int? HeadSeed(INeuralNetwork<T> encoder) =>
        (encoder as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>)?.Architecture.RandomSeed;

    private sealed class RunScope : IDisposable
    {
        private readonly SelfSupervisedLearningMethodBase<T> _method;
        private readonly SelfSupervisedLearningConfig<T> _own = new();

        public RunScope(SelfSupervisedLearningMethodBase<T> method)
        {
            _method = method;
            CopyRunSettings(method._config, _own);
        }

        public void Dispose()
        {
            CopyRunSettings(_own, _method._config);
            _method._inputPreparation = null;
        }
    }
}
