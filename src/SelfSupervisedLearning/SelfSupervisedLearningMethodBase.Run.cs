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

    /// <summary>Drops what a former run left behind: its optimizer and its random draws.</summary>
    private protected virtual void RestartRun()
    {
        _viewPolicies = null;
        _trainingOptimizer = null;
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

    /// <summary>
    /// Runs before the step's objective is recorded. An encoder that sizes its layers on the first input had no weights
    /// yet when its momentum copy was made, so the two would start apart; the papers start them equal.
    /// </summary>
    private protected virtual void PrepareStep(Tensor<T> view1, Tensor<T> view2)
    {
        if (GetTargetEncoder() is not { } target
            || _encoder is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> online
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
