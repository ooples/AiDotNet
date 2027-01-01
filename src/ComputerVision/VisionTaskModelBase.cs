using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.ComputerVision;

/// <summary>
/// The training and state plumbing the vision task families share: object detectors, text detectors and text
/// recognisers (<c>ObjectDetectorBase</c>, <c>TextDetectorBase</c>, <c>OCRBase</c>).
/// </summary>
/// <remarks>
/// <para>
/// Each family used to carry its own copy of the following:
/// <list type="bullet">
/// <item>The raw-output training step.</item>
/// <item>The typed-target step: annotations, the model's target assignment and the model's loss.</item>
/// <item>The last-loss record.</item>
/// <item>The training-mode flag.</item>
/// <item>The input-shape memory that lets a rebuilt copy size its lazy layers before its state is
/// restored.</item>
/// </list>
/// Only the object detectors had the typed step, so text detection and recognition could not train on
/// annotations at all.
/// </para>
/// <para>
/// A family supplies two hooks. <see cref="TrainingForward"/> is the forward a raw step regresses; it
/// defaults to <see cref="ModelBase{T, TInput, TOutput}.Predict"/>, and recognisers use their logits.
/// <see cref="DeferredParameterProbeShape"/> is the zero input that resolves shape-deferred layers.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class VisionTaskModelBase<T> : ModelBase<T, Tensor<T>, Tensor<T>>
{
    /// <summary>Initializes the shared training and parameter handling for a derived vision task model.</summary>
    protected VisionTaskModelBase()
    {
    }

    /// <summary>Whether the model is in training mode (dropout and batch statistics active).</summary>
    protected bool IsTrainingMode;

    /// <summary>
    /// The shape of the first input this model's forward pass ran on. Its lazily-shaped layers sized their
    /// weights from it, so replaying it on a rebuilt copy reproduces the same parameter topology. Scratch:
    /// never persisted, and rebuilt copies record their own.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private int[]? _resolvedInputShape;

    /// <summary>The loss of the most recent training step, measured before its update.</summary>
    [AiDotNet.Attributes.Scratch]
    private T _lastTrainingLoss = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>Switches training mode. Families override this to propagate the mode to their sub-networks.</summary>
    /// <param name="training">True for training mode, false for inference.</param>
    public virtual void SetTrainingMode(bool training)
    {
        IsTrainingMode = training;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Files from before the running statistics of every batch norm were saved hold fewer values. Opening one would answer
    /// with statistics the model never learned, so it is refused.
    /// </remarks>
    private protected override void RestoreCheckpointParameters(Vector<T> parameters)
    {
        try
        {
            base.RestoreCheckpointParameters(parameters);
        }
        catch (ArgumentException mismatch)
        {
            throw new System.IO.InvalidDataException(
                $"This file's {parameters.Length} values do not fit {GetType().Name}. It was saved with other options, or by a version that did "
                + "not save the running statistics of the model's batch normalization. Train the model again and save it.", mismatch);
        }
    }

    /// <summary>The trainable tensors a training step leaves as they are. None by default.</summary>
    internal virtual IEnumerable<Tensor<T>> FrozenTensors() => Array.Empty<Tensor<T>>();

    /// <summary>The step size of the plain-SGD update used when <see cref="CreateTrainingOptimizer"/> returns null. Defaults to 0.001.</summary>
    protected virtual double TrainingLearningRate => 0.001;

    /// <summary>
    /// The optimizer the training steps apply, created on first use and kept for the life of the model, so its
    /// state (momentum, Adam moments) carries from step to step. Scratch: a rebuilt copy starts fresh.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainingOptimizer;

    /// <summary>
    /// The model's training optimizer, which should be its paper's. Null means plain SGD at
    /// <see cref="TrainingLearningRate"/>. Use <see cref="PaperAdam"/>, <see cref="PaperAdamW"/>,
    /// <see cref="PaperSgdMomentum"/> or <see cref="PaperAdadelta"/>: they build the optimizer as the paper
    /// states it, with no adaptive learning rate, adaptive betas or gradient clipping, none of which the
    /// papers use.
    /// </summary>
    protected virtual IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer() => null;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _trainingOptimizer ??= CreateTrainingOptimizer();

    /// <summary>
    /// Trains with Adam at <paramref name="learningRate"/> instead of the model's own optimizer, for a run from random
    /// weights of a model whose published rate fine-tunes pretrained ones.
    /// </summary>
    internal void UseAdamForTraining(double learningRate) => _trainingOptimizer = PaperAdam(learningRate);

    /// <summary>Adam (Kingma and Ba 2015) with betas (0.9, 0.999) and epsilon 1e-8.</summary>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PaperAdam(double learningRate)
        => PaperAdam(learningRate, null);

    /// <summary>Adam (Kingma and Ba 2015) with betas (0.9, 0.999) and epsilon 1e-8, and the paper's learning-rate
    /// schedule when it states one (advanced once per minibatch, the unit papers count decay steps in).</summary>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PaperAdam(double learningRate,
        AiDotNet.LearningRateSchedulers.ILearningRateScheduler? schedule)
        => new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = learningRate,
                UseAMSGrad = false,
                UseAdaptiveBetas = false,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
                LearningRateScheduler = schedule,
                SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
            });

    /// <summary>AdamW (Loshchilov and Hutter 2019) with betas (0.9, 0.999), epsilon 1e-8 and decoupled weight decay.</summary>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PaperAdamW(double learningRate, double weightDecay)
        => new AiDotNet.Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = learningRate,
                WeightDecay = weightDecay,
                UseAMSGrad = false,
                UseAdaptiveBetas = false,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });

    /// <summary>SGD with heavy-ball momentum at a fixed coefficient.</summary>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PaperSgdMomentum(double learningRate, double momentum)
        => new AiDotNet.Optimizers.MomentumOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = learningRate,
                InitialMomentum = momentum,
                UseAdaptiveMomentum = false,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });

    /// <summary>
    /// SGD with heavy-ball momentum whose global gradient norm is clipped at 10, as the Ultralytics-derived YOLO
    /// trainers step it (<c>clip_grad_norm_(self.model.parameters(), max_norm=10.0)</c> in <c>optimizer_step</c>).
    /// </summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> YoloSgdMomentum(double learningRate, double momentum)
        => new AiDotNet.Optimizers.MomentumOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.MomentumOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = learningRate,
                InitialMomentum = momentum,
                UseAdaptiveMomentum = false,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = true,
                MaxGradientNorm = 10.0,
            });

    /// <summary>ADADELTA (Zeiler 2012) at a fixed decay <paramref name="rho"/>. It has no learning rate (1.0).</summary>
    protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PaperAdadelta(double rho, double epsilon)
        => new AiDotNet.Optimizers.AdaDeltaOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdaDeltaOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 1.0,
                Rho = rho,
                Epsilon = epsilon,
                UseAdaptiveRho = false,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });

    /// <summary>Gets the number of channels in the images this model reads. RGB unless a model overrides it.</summary>
    protected virtual int InputChannels => 3;

    /// <summary>The forward a raw-output <see cref="Train"/> step regresses. Defaults to <c>Predict</c>.</summary>
    protected virtual Tensor<T> TrainingForward(Tensor<T> input) => Predict(input);

    /// <summary>
    /// The target of the raw-output <see cref="Train"/> step in progress, or null outside one. A
    /// <see cref="TrainingForward"/> that emits data outputs reads it to take them out of the loss.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    protected Tensor<T>? RawStepTarget { get; private set; }

    /// <summary>
    /// The zero input, <c>[1, channels, height, width]</c>, whose forward pass resolves this model's
    /// shape-deferred layers exactly as its first real input would.
    /// </summary>
    protected abstract int[] DeferredParameterProbeShape { get; }

    /// <summary>
    /// Runs one training step against the raw output of <see cref="TrainingForward"/>.
    /// </summary>
    /// <param name="input">The training image.</param>
    /// <param name="expectedOutput">The desired output, shaped like the training forward's output.</param>
    /// <remarks>
    /// The step records the forward pass on a gradient tape, takes mean squared error against
    /// <paramref name="expectedOutput"/>, and applies a stochastic-gradient update to every trainable
    /// tensor reachable from this model. This is raw-output regression, not task training. A family's
    /// typed API (annotations, the model's target assignment and its paper's loss) uses
    /// <see cref="TrainWithTargets{TPrediction, TTarget}"/>.
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(true);
        RawStepTarget = expectedOutput;
        try
        {
            RecordTrainingLoss(TensorModelTrainer<T>.Step(
                this, input, expectedOutput, NumOps.FromDouble(TrainingLearningRate), TrainingForward, RawStepLoss,
                TrainingOptimizer));
        }
        finally
        {
            RawStepTarget = null;
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// The objective of the raw-output <see cref="Train"/> step: mean squared error between <see cref="TrainingForward"/>'s
    /// output and the target. A model whose training forward carries positions that are not predictions overrides it to
    /// average over its predictions only.
    /// </summary>
    private protected virtual Tensor<T> RawStepLoss(Tensor<T> predicted, Tensor<T> target)
        => TensorModelTrainer<T>.MeanSquaredError(predicted, target);

    /// <summary>
    /// One training step on typed targets. <paramref name="forward"/> produces the heads the loss reads, and
    /// <paramref name="loss"/> scores them against <paramref name="targets"/>. The step uses the same single
    /// tape-and-update path as <see cref="Train"/>.
    /// </summary>
    /// <remarks>The derived model validates its task targets before calling this method.</remarks>
    protected void TrainWithTargets<TPrediction, TTarget>(Tensor<T> input, TTarget targets,
        Func<Tensor<T>, TPrediction> forward, Func<TPrediction, TTarget, Tensor<T>> loss) where TTarget : class
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        NoteResolvedInput(input);
        bool wasTraining = IsTrainingMode;
        bool evaluates = EvaluationRandom is not null;
        SetTrainingMode(!evaluates);
        try
        {
            RecordTrainingLoss(evaluates
                ? PictureSampleObjective<T>.Evaluate(input, targets, forward, loss)
                : TensorModelTrainer<T>.StepWithTargets(
                this, input, targets, NumOps.FromDouble(TrainingLearningRate), forward, loss, TrainingOptimizer));
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// The random draws of a loss that is evaluated without updating the model, or null while the model trains. When it is
    /// set, <see cref="TrainWithTargets{TPrediction, TTarget}"/> only measures the loss, in inference mode.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private protected Random? EvaluationRandom { get; private set; }

    /// <summary>How many pictures <c>AiModelBuilder.Build(samples)</c> gives one training step.</summary>
    private protected virtual int SampleBatchSize => 1;

    /// <summary>
    /// Trains on, or only evaluates, a batch of pictures with the model's own typed step and returns the mean loss per
    /// picture. The training mode is left as it was; an evaluation also leaves <see cref="GetLastLoss"/> as it was.
    /// </summary>
    private protected T RunPictureSamples<TTarget>(IReadOnlyList<(Tensor<T> Image, TTarget Target)> pictures, bool update,
        Action<Tensor<T>, IReadOnlyList<TTarget>> step)
    {
        bool wasTraining = IsTrainingMode;
        T previousLoss = _lastTrainingLoss;
        EvaluationRandom = update ? null : PictureSampleObjective<T>.CreateEvaluationRandom();
        try
        {
            return PictureSampleObjective<T>.Mean(pictures, step, GetLastLoss);
        }
        finally
        {
            EvaluationRandom = null;
            if (!update) RecordTrainingLoss(previousLoss);
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    /// <remarks>
    /// Builds the copy without carrying this model's own parameter values through <see cref="Serialize"/> only to
    /// overwrite them, unless a derived model adds to Serialize or Deserialize.
    /// </remarks>
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (!PersistsOnlyTheBaseState)
        {
            var copy = DeepCopy();
            InterfaceGuard.Parameterizable(copy).SetParameters(parameters);
            return copy;
        }

        // The same topology resolution Serialize performs before a copy is taken.
        if (_resolvedInputShape is null)
            Predict(new Tensor<T>(DeferredParameterProbeShape));
        return CopyWithParameters(parameters);
    }

    /// <summary>Whether Serialize and Deserialize are this base's, so the parameters and declared state are all they carry.</summary>
    private bool PersistsOnlyTheBaseState => PersistsOnlyTheBaseStateByType.GetOrAdd(GetType(), static type =>
    {
        var serialize = type.GetMethod(nameof(Serialize), Type.EmptyTypes);
        var deserialize = type.GetMethod(nameof(Deserialize), new[] { typeof(byte[]) });
        return serialize?.DeclaringType == typeof(VisionTaskModelBase<T>)
            && deserialize?.DeclaringType == typeof(VisionTaskModelBase<T>);
    });

    // Which method a type inherits never changes, and WithParameters sits inside some trainers' optimizer loops.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> PersistsOnlyTheBaseStateByType = new();

    // DeepCopy is deliberately NOT overridden. MemberwiseClone gave a shallow copy that shared every layer with
    // the original, so fine-tuning a clone rewrote the source's weights. ModelBase rebuilds the model from its
    // recorded constructor and reloads state, which is correct.

    /// <summary>
    /// Resolves shape-deferred layers on <see cref="DeferredParameterProbeShape"/> unless an input has already done so:
    /// the step <see cref="Serialize"/>, <see cref="Deserialize(byte[])"/> and every weight loader take before reading
    /// or writing parameters, so values are never poured into placeholders that the first prediction replaces.
    /// </summary>
    private protected void EnsureDeferredShapesResolved()
    {
        if (_resolvedInputShape is null)
            Predict(new Tensor<T>(DeferredParameterProbeShape));
    }

    /// <summary>Records the input shape on the first forward pass.</summary>
    protected void NoteResolvedInput(Tensor<T> input)
    {
        if (_resolvedInputShape is not null || input is null)
        {
            return;
        }

        var shape = new int[input.Shape.Length];
        for (int i = 0; i < shape.Length; i++)
        {
            shape[i] = input.Shape[i];
        }

        _resolvedInputShape = shape;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Runs the copy once on a zero input of the shape this model has already processed, so its lazily-shaped
    /// layers size their weights exactly as this model's did before its state is loaded into them.
    /// </remarks>
    protected override void PrepareCopyForStateRestore(ModelBase<T, Tensor<T>, Tensor<T>> copy)
    {
        if (_resolvedInputShape is not null && copy is VisionTaskModelBase<T> rebuilt)
        {
            var shape = (int[])_resolvedInputShape.Clone();
            shape[0] = 1;
            rebuilt.Predict(new Tensor<T>(shape));
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// Several layers size their weights on their first forward pass. Until then the model reports its
    /// parameters as shape-deferred, which made <see cref="Serialize"/> (and therefore <c>Clone</c>) throw on a
    /// freshly constructed model. Running the network once on <see cref="DeferredParameterProbeShape"/>
    /// resolves exactly the shapes the first real input would.
    /// </remarks>
    public override byte[] Serialize()
    {
        EnsureDeferredShapesResolved();
        return base.Serialize();
    }

    /// <inheritdoc />
    /// <remarks>
    /// The restoring half of <see cref="Serialize"/>: a saved model's shape-deferred layers were resolved before
    /// it was written, so a freshly constructed instance resolves them the same way, on
    /// <see cref="DeferredParameterProbeShape"/>, before the saved values are poured in. Without this, loading
    /// into a new detector threw <c>ParameterLayoutNotReadyException</c> unless it had already run a
    /// <c>Predict</c> (#2988).
    /// </remarks>
    public override void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        EnsureDeferredShapesResolved();
        base.Deserialize(data);
    }

    /// <summary>
    /// Gets the loss of the most recent training step, measured on that step's input before its update (zero
    /// before the first step).
    /// </summary>
    /// <returns>The training objective's value: mean squared error, or the model's own loss where it has one.</returns>
    /// <remarks>Same contract as <c>INeuralNetwork&lt;T&gt;.GetLastLoss</c>.</remarks>
    public T GetLastLoss() => _lastTrainingLoss;

    /// <summary>Records the loss a training step reported.</summary>
    /// <param name="loss">The step's loss.</param>
    protected void RecordTrainingLoss(T loss) => _lastTrainingLoss = loss;
}
