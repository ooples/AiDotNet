using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;

namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// The gradients a domain-alignment criterion contributes to one mini-batch's activations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// Each entry is the derivative of the weighted alignment term with respect to the named activation, already
/// carrying the adaptation weight and its sign (a gradient reversal layer, for example, contributes a negated
/// gradient). A <c>null</c> entry contributes nothing.
/// </remarks>
public sealed class DomainAlignmentGradients<T>
{
    /// <summary>Creates the gradient set.</summary>
    /// <param name="sourceHidden">Gradient with respect to the source hidden features.</param>
    /// <param name="sourceOutput">Gradient with respect to the source logits.</param>
    /// <param name="targetHidden">Gradient with respect to the target hidden features.</param>
    /// <param name="targetOutput">Gradient with respect to the target logits.</param>
    public DomainAlignmentGradients(Tensor<T>? sourceHidden, Tensor<T>? sourceOutput, Tensor<T>? targetHidden, Tensor<T>? targetOutput)
    {
        SourceHidden = sourceHidden;
        SourceOutput = sourceOutput;
        TargetHidden = targetHidden;
        TargetOutput = targetOutput;
    }

    /// <summary>Gets the gradient with respect to the source hidden features.</summary>
    public Tensor<T>? SourceHidden { get; }

    /// <summary>Gets the gradient with respect to the source logits.</summary>
    public Tensor<T>? SourceOutput { get; }

    /// <summary>Gets the gradient with respect to the target hidden features.</summary>
    public Tensor<T>? TargetHidden { get; }

    /// <summary>Gets the gradient with respect to the target logits.</summary>
    public Tensor<T>? TargetOutput { get; }
}

/// <summary>
/// Base class for classifiers trained by unsupervised domain adaptation: a one-hidden-layer feature extractor and a
/// softmax label predictor, trained on labeled source samples while a derived class's alignment criterion pulls the
/// target-domain representation toward the source representation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Each training step draws a mini-batch of labeled source samples and an equally sized mini-batch of unlabeled
/// target samples, runs both through the network, and descends the gradient of
/// <c>cross-entropy(source) + alignment(source, target)</c>. The alignment criterion is what distinguishes the
/// algorithms: a gradient-reversed domain classifier (DANN), the CORAL second-order statistics loss (Deep CORAL), or
/// the multi-kernel maximum mean discrepancy (DAN).
/// </para>
/// <para>
/// Unlabeled target samples are supplied through <see cref="TrainWithTargetDomain"/>, or attached with
/// <see cref="SetTargetDomainData"/> so that the standard <see cref="Train"/> adapts. Without them the same network
/// is trained on the source domain only.
/// </para>
/// <para><b>For Beginners:</b> This is a small neural network with one extra rule during training: besides getting
/// the labeled source examples right, it must produce features that do not reveal which domain an example came
/// from. The derived classes implement different ways of measuring "reveals the domain".</para>
/// </remarks>
public abstract partial class DomainAdaptationClassifierBase<T> : ProbabilisticClassifierBase<T>, IDomainAdaptiveClassifier<T>
{
    [FittedParameter]
    private Tensor<T>? _hiddenWeights;

    [FittedParameter]
    private Tensor<T>? _hiddenBias;

    [FittedParameter]
    private Tensor<T>? _outputWeights;

    [FittedParameter]
    private Tensor<T>? _outputBias;

    [ExternalState]
    private Matrix<T>? _targetDomainInputs;

    private bool _isDomainAdapted;

    /// <summary>Creates the classifier.</summary>
    /// <param name="options">The shared domain adaptation options.</param>
    protected DomainAdaptationClassifierBase(DomainAdaptationClassifierOptions<T> options)
        : base(options ?? throw new ArgumentNullException(nameof(options)))
    {
        // Rejected here as well as in Fit: a configuration no training run could accept fails where it is made,
        // instead of on the first call to Train. Fit re-checks because the options object stays mutable.
        options.Validate();
        if (options.TaskType is ClassificationTaskType.MultiLabel or ClassificationTaskType.Ordinal)
            throw new NotSupportedException(
                $"{options.TaskType} classification is not supported: these classifiers predict one class per row " +
                "with a softmax output, as in the papers they implement.");
    }

    /// <summary>Gets the domain adaptation options.</summary>
    protected DomainAdaptationClassifierOptions<T> AdaptationOptions => (DomainAdaptationClassifierOptions<T>)Options;

    /// <inheritdoc/>
    public bool IsDomainAdapted => _isDomainAdapted;

    /// <inheritdoc/>
    public abstract string AdaptationMethod { get; }

    /// <inheritdoc/>
    public void SetTargetDomainData(Matrix<T> targetInputs)
    {
        if (targetInputs is null) throw new ArgumentNullException(nameof(targetInputs));
        if (targetInputs.Rows == 0)
            throw new ArgumentException("Target-domain data must contain at least one sample.", nameof(targetInputs));
        _targetDomainInputs = targetInputs;
    }

    /// <inheritdoc/>
    public void ClearTargetDomainData() => _targetDomainInputs = null;

    /// <summary>
    /// Trains on the labeled source samples, adapting to the target samples attached by
    /// <see cref="SetTargetDomainData"/> when there are any and fitting on the source domain alone otherwise.
    /// </summary>
    /// <param name="x">Labeled source-domain features.</param>
    /// <param name="y">Class labels for <paramref name="x"/>.</param>
    public override void Train(Matrix<T> x, Vector<T> y) => Fit(x, y, _targetDomainInputs);

    /// <inheritdoc/>
    public void TrainWithTargetDomain(Matrix<T> sourceInputs, Vector<T> sourceLabels, Matrix<T> targetInputs)
    {
        if (targetInputs is null) throw new ArgumentNullException(nameof(targetInputs));
        if (targetInputs.Rows == 0)
            throw new ArgumentException("Target-domain data must contain at least one sample.", nameof(targetInputs));
        Fit(sourceInputs, sourceLabels, targetInputs);
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        var (_, _, output) = Forward(ToInputTensor(input));
        return Engine.Softmax(output, 1).ToMatrix();
    }

    /// <inheritdoc/>
    public Matrix<T> ExtractFeatures(Matrix<T> inputs)
    {
        var (_, hidden, _) = Forward(ToInputTensor(inputs));
        return hidden.ToMatrix();
    }

    /// <summary>Computes the trained network's logits (last-layer activations before the softmax).</summary>
    /// <param name="inputs">Samples, one per row.</param>
    /// <returns>A [rows, classes] tensor of logits.</returns>
    protected Tensor<T> ComputeLogits(Matrix<T> inputs)
    {
        var (_, _, output) = Forward(ToInputTensor(inputs));
        return output;
    }

    /// <inheritdoc/>
    /// <remarks>Carries the attached target-domain samples, which are training input rather than saved state.</remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        var copy = base.DeepCopy();
        if (copy is DomainAdaptationClassifierBase<T> adaptive) adaptive._targetDomainInputs = _targetDomainInputs;
        return copy;
    }

    /// <inheritdoc/>
    /// <remarks>Carries the attached target-domain samples, which are training input rather than saved state.</remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> Clone()
    {
        var copy = base.Clone();
        if (copy is DomainAdaptationClassifierBase<T> adaptive) adaptive._targetDomainInputs = _targetDomainInputs;
        return copy;
    }

    /// <summary>Applies the feature extractor's nonlinearity.</summary>
    /// <param name="preActivation">The hidden pre-activations.</param>
    /// <returns>The hidden features.</returns>
    protected abstract Tensor<T> ActivateHidden(Tensor<T> preActivation);

    /// <summary>The derivative of <see cref="ActivateHidden"/> at the given point.</summary>
    /// <param name="preActivation">The hidden pre-activations.</param>
    /// <param name="activation">The hidden features computed from them.</param>
    /// <returns>The element-wise derivative.</returns>
    protected abstract Tensor<T> ActivateHiddenDerivative(Tensor<T> preActivation, Tensor<T> activation);

    /// <summary>
    /// Computes the alignment criterion's gradients for one mini-batch, updating any parameters the criterion owns.
    /// </summary>
    /// <param name="sourceHidden">Source hidden features.</param>
    /// <param name="sourceOutput">Source logits.</param>
    /// <param name="targetHidden">Target hidden features.</param>
    /// <param name="targetOutput">Target logits.</param>
    /// <param name="progress">The training progress p in [0, 1).</param>
    /// <param name="learningRate">The step size used for this mini-batch.</param>
    /// <returns>The gradients the criterion contributes to the four activations.</returns>
    protected abstract DomainAlignmentGradients<T> ComputeAlignmentGradients(
        Tensor<T> sourceHidden, Tensor<T> sourceOutput, Tensor<T> targetHidden, Tensor<T> targetOutput,
        double progress, double learningRate);

    /// <summary>Creates the alignment criterion's own trainable parameters, on every training run.</summary>
    /// <param name="hiddenUnits">The width of the hidden representation.</param>
    /// <param name="outputUnits">The number of logits.</param>
    /// <param name="random">The training random number generator.</param>
    /// <remarks>
    /// Runs whether or not target-domain data was supplied, so a model's fitted parameter layout is the same after
    /// source-only training as after adaptation. DANN's domain regressor lives here: allocated only on adapted runs,
    /// it left two parameter slots unresolved after a source-only fit, and <c>GetParameters</c> then failed.
    /// </remarks>
    protected virtual void InitializeAuxiliaryParameters(int hiddenUnits, int outputUnits, Random random)
    {
    }

    /// <summary>Prepares the alignment statistic's state at the start of an adapted training run.</summary>
    /// <param name="hiddenUnits">The hidden-layer width.</param>
    /// <param name="outputUnits">The number of output logits (classes).</param>
    /// <param name="random">The run's random source.</param>
    protected virtual void InitializeAlignment(int hiddenUnits, int outputUnits, Random random)
    {
    }

    /// <summary>Runs after each epoch of an adapting run.</summary>
    /// <param name="epoch">The zero-based epoch that completed.</param>
    protected virtual void OnAdaptationEpochCompleted(int epoch)
    {
    }

    /// <summary>The step size at training progress <paramref name="progress"/>.</summary>
    /// <param name="progress">The training progress p in [0, 1).</param>
    /// <returns>The learning rate. The default is the constant <see cref="DomainAdaptationClassifierOptions{T}.LearningRate"/>.</returns>
    protected virtual double LearningRateAt(double progress) => AdaptationOptions.LearningRate;

    /// <summary>
    /// The fewest rows a batch must hold for this method's alignment statistic to be computed.
    /// </summary>
    /// <remarks>
    /// A covariance (Deep CORAL) or an unbiased MMD estimate (DAN) needs at least two rows; an adversarial
    /// discriminator needs one. Training with adaptation refuses a configuration whose batches fall short.
    /// </remarks>
    protected virtual int MinimumAlignmentSamples => 1;

    /// <summary>Creates a Glorot-uniform initialized weight tensor.</summary>
    /// <param name="fanIn">Input width.</param>
    /// <param name="fanOut">Output width.</param>
    /// <param name="random">The random number generator.</param>
    /// <returns>A [fanIn, fanOut] tensor.</returns>
    protected static Tensor<T> GlorotUniform(int fanIn, int fanOut, Random random)
    {
        double limit = Math.Sqrt(6.0 / (fanIn + fanOut));
        var values = new double[fanIn * fanOut];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (2.0 * random.NextDouble() - 1.0) * limit;
        }
        return new Tensor<double>(new[] { fanIn, fanOut }, new Vector<double>(values)).Cast<T>();
    }

    /// <summary>A layer's starting weights: normal with the given standard deviation, or Glorot's uniform ones.</summary>
    private static Tensor<T> InitialWeights(int fanIn, int fanOut, double? deviation, Random random)
    {
        if (deviation is not { } scale) return GlorotUniform(fanIn, fanOut, random);
        var values = new double[fanIn * fanOut];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextGaussian(0.0, scale);
        return new Tensor<double>(new[] { fanIn, fanOut }, new Vector<double>(values)).Cast<T>();
    }

    /// <summary>Dropout's factors for one batch: 0 for a dropped feature, 1 / (1 - rate) for a kept one.</summary>
    private static Tensor<T>? DropoutMask(int rows, int features, double rate, Random random)
    {
        if (rate == 0) return null;
        double kept = 1.0 / (1.0 - rate);
        var values = new double[rows * features];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextDouble() < rate ? 0.0 : kept;
        return new Tensor<double>(new[] { rows, features }, new Vector<double>(values)).Cast<T>();
    }

    private Tensor<T> ToInputTensor(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_hiddenWeights is null) throw new InvalidOperationException("Model has not been trained.");
        if (input.Columns != NumFeatures)
            throw new ArgumentException($"Expected {NumFeatures} features, got {input.Columns}.", nameof(input));
        return Tensor<T>.FromMatrix(input);
    }

    private (Tensor<T> PreActivation, Tensor<T> Hidden, Tensor<T> Output) Forward(Tensor<T> input)
    {
        var (pre, _, hidden, output) = Forward(input, null);
        return (pre, hidden, output);
    }

    // Activation is the nonlinearity's result and Hidden what the last layer reads: the same unless features are dropped.
    private (Tensor<T> PreActivation, Tensor<T> Activation, Tensor<T> Hidden, Tensor<T> Output) Forward(Tensor<T> input, Tensor<T>? dropout)
    {
        var hiddenWeights = _hiddenWeights ?? throw new InvalidOperationException("Model has not been trained.");
        var hiddenBias = _hiddenBias ?? throw new InvalidOperationException("Model has not been trained.");
        var outputWeights = _outputWeights ?? throw new InvalidOperationException("Model has not been trained.");
        var outputBias = _outputBias ?? throw new InvalidOperationException("Model has not been trained.");
        var engine = Engine;
        int rows = input.Shape[0];
        var pre = engine.TensorAdd(engine.TensorMatMul(input, hiddenWeights), AnomalyTensorOps.BroadcastRow(hiddenBias, rows));
        var activation = ActivateHidden(pre);
        var hidden = dropout is null ? activation : engine.TensorMultiply(activation, dropout);
        var output = engine.TensorAdd(engine.TensorMatMul(hidden, outputWeights), AnomalyTensorOps.BroadcastRow(outputBias, rows));
        return (pre, activation, hidden, output);
    }

    private void Fit(Matrix<T> x, Vector<T> y, Matrix<T>? target)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows == 0) throw new ArgumentException("Source data must contain at least one sample.", nameof(x));
        if (x.Rows != y.Length)
            throw new ArgumentException($"Number of source samples ({x.Rows}) must match number of labels ({y.Length}).", nameof(y));
        if (target is not null && target.Columns != x.Columns)
            throw new ArgumentException(
                $"Source data has {x.Columns} features but target-domain data has {target.Columns}. They must match.",
                nameof(target));

        var options = AdaptationOptions;
        if (options.Problem() is { } problem) throw new InvalidOperationException(problem);

        // Fitting is not a step of the caller's training loop: the fitted classifier outlives the call, and an engine
        // result rented from the caller's TensorArena would be reissued after Reset/Dispose (as AnomalyDetectorBase
        // and CausalDiscoveryBase do).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        var random = options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        int hiddenUnits = options.HiddenUnits;
        _hiddenWeights = InitialWeights(NumFeatures, hiddenUnits, options.HiddenInitialDeviation, random);
        _hiddenBias = new Tensor<T>(new[] { hiddenUnits });
        _outputWeights = InitialWeights(hiddenUnits, NumClasses, options.OutputInitialDeviation, random);
        _outputBias = new Tensor<T>(new[] { NumClasses });

        bool adapt = target is not null && target.Rows > 0 && options.AdaptationWeight > 0;
        if (adapt && target is not null)
        {
            // An alignment statistic that needs more rows than a batch holds is skipped on every batch, and the run
            // would still report itself adapted. Refuse that configuration up front.
            int minimum = MinimumAlignmentSamples;
            int sourceBatch = Math.Min(options.BatchSize, x.Rows);
            if (sourceBatch < minimum || target.Rows < minimum)
                throw new ArgumentException(
                    $"{AdaptationMethod} aligns batches of at least {minimum} rows, but the source batches hold " +
                    $"{sourceBatch} and the target domain has {target.Rows}. Increase BatchSize or supply more rows.",
                    target.Rows < minimum ? nameof(target) : nameof(x));
        }

        if (options.ClassWeights is not null && options.ClassWeights.Length != NumClasses)
            throw new ArgumentException(
                $"ClassWeights has {options.ClassWeights.Length} entries but the labels hold {NumClasses} classes; " +
                "give one weight per class, in the order of the sorted class labels.", nameof(y));

        // Per-row source weights from ClassWeights / UseClassWeights. Null when every weight is 1, so an
        // unweighted run performs exactly the update it always did.
        var classWeights = ComputeClassWeights(y);
        double[]? rowWeights = null;
        if (classWeights.Any(w => w != 1.0))
        {
            var classIndex = GetClassIndexTensor(y).ToArray();
            rowWeights = new double[classIndex.Length];
            for (int i = 0; i < classIndex.Length; i++) rowWeights[i] = classIndex[i] >= 0 ? classWeights[classIndex[i]] : 0.0;
        }
        InitializeAuxiliaryParameters(hiddenUnits, NumClasses, random);
        if (adapt) InitializeAlignment(hiddenUnits, NumClasses, random);

        var engine = Engine;
        var sourceData = Tensor<T>.FromMatrix(x);
        var targetData = adapt && target is not null ? Tensor<T>.FromMatrix(target) : null;
        var oneHot = engine.TensorOneHot<T>(GetClassIndexTensor(y), NumClasses);

        var hiddenWeightsVelocity = new Tensor<T>(_hiddenWeights.Shape.ToArray());
        var hiddenBiasVelocity = new Tensor<T>(new[] { hiddenUnits });
        var outputWeightsVelocity = new Tensor<T>(_outputWeights.Shape.ToArray());
        var outputBiasVelocity = new Tensor<T>(new[] { NumClasses });

        int sourceCount = x.Rows;
        int batchSize = Math.Min(options.BatchSize, sourceCount);
        int batchesPerEpoch = (sourceCount + batchSize - 1) / batchSize;
        long totalSteps = (long)batchesPerEpoch * options.Epochs;
        if (options.MaxIterations is { } limit) totalSteps = Math.Min(totalSteps, limit);
        long step = 0;
        int[] targetOrder = targetData is not null ? Shuffle(targetData.Shape[0], random) : Array.Empty<int>();
        int targetCursor = 0;

        for (int epoch = 0; epoch < options.Epochs && step < totalSteps; epoch++)
        {
            var order = Shuffle(sourceCount, random);
            for (int start = 0; start < sourceCount && step < totalSteps; start += batchSize)
            {
                int count = Math.Min(batchSize, sourceCount - start);
                var rows = new int[count];
                Array.Copy(order, start, rows, 0, count);
                double progress = (double)step / totalSteps;
                double learningRate = LearningRateAt(progress);
                if (options.LearningRateDecayInterval is { } interval)
                    learningRate *= Math.Pow(options.LearningRateDecayFactor, step / interval);

                var sourceInput = AnomalyTensorOps.SelectRows(sourceData, rows);
                var sourceTargets = AnomalyTensorOps.SelectRows(oneHot, rows);
                var sourceDropout = DropoutMask(count, hiddenUnits, options.HiddenDropoutRate, random);
                var (sourcePre, sourceActivation, sourceHidden, sourceOutput) = Forward(sourceInput, sourceDropout);

                // Softmax cross-entropy averaged over the source batch: d/dlogits = (p - y) / n.
                var sourceOutputGrad = engine.TensorDivideScalar(
                    engine.TensorSubtract(engine.Softmax(sourceOutput, 1), sourceTargets), NumOps.FromDouble(count));
                if (rowWeights is not null)
                {
                    // Weighted cross-entropy: each source row's classification gradient scales by its class weight.
                    // Alignment gradients are added afterwards and stay unweighted.
                    sourceOutputGrad = ScaleRows(sourceOutputGrad, SelectWeights(rowWeights, rows));
                }
                Tensor<T>? sourceHiddenExtra = null;
                Tensor<T>? targetInput = null, targetPre = null, targetActivation = null, targetHidden = null, targetDropout = null;
                Tensor<T>? targetOutputGrad = null, targetHiddenGrad = null;

                if (targetData is not null)
                {
                    var targetRows = NextTargetRows(ref targetOrder, ref targetCursor, count, random);
                    targetInput = AnomalyTensorOps.SelectRows(targetData, targetRows);
                    Tensor<T> targetOutput;
                    targetDropout = DropoutMask(count, hiddenUnits, options.HiddenDropoutRate, random);
                    (targetPre, targetActivation, targetHidden, targetOutput) = Forward(targetInput, targetDropout);
                    var alignment = ComputeAlignmentGradients(sourceHidden, sourceOutput, targetHidden, targetOutput, progress, learningRate);
                    if (alignment.SourceOutput is not null) sourceOutputGrad = engine.TensorAdd(sourceOutputGrad, alignment.SourceOutput);
                    sourceHiddenExtra = alignment.SourceHidden;
                    targetOutputGrad = alignment.TargetOutput;
                    targetHiddenGrad = alignment.TargetHidden;
                }

                var outputWeights = _outputWeights ?? throw new InvalidOperationException("Weights not initialized.");
                var outputWeightsT = engine.TensorTranspose(outputWeights);
                var outputWeightsGrad = engine.TensorMatMul(engine.TensorTranspose(sourceHidden), sourceOutputGrad);
                var outputBiasGrad = engine.ReduceSum(sourceOutputGrad, new[] { 0 }, false);

                var sourceHiddenGrad = engine.TensorMatMul(sourceOutputGrad, outputWeightsT);
                if (sourceHiddenExtra is not null) sourceHiddenGrad = engine.TensorAdd(sourceHiddenGrad, sourceHiddenExtra);
                if (sourceDropout is not null) sourceHiddenGrad = engine.TensorMultiply(sourceHiddenGrad, sourceDropout);
                var sourcePreGrad = engine.TensorMultiply(sourceHiddenGrad, ActivateHiddenDerivative(sourcePre, sourceActivation));
                var hiddenWeightsGrad = engine.TensorMatMul(engine.TensorTranspose(sourceInput), sourcePreGrad);
                var hiddenBiasGrad = engine.ReduceSum(sourcePreGrad, new[] { 0 }, false);

                if (targetInput is not null && targetPre is not null && targetActivation is not null && targetHidden is not null)
                {
                    Tensor<T>? targetHiddenTotal = targetHiddenGrad;
                    if (targetOutputGrad is not null)
                    {
                        outputWeightsGrad = engine.TensorAdd(outputWeightsGrad,
                            engine.TensorMatMul(engine.TensorTranspose(targetHidden), targetOutputGrad));
                        outputBiasGrad = engine.TensorAdd(outputBiasGrad, engine.ReduceSum(targetOutputGrad, new[] { 0 }, false));
                        var fromOutput = engine.TensorMatMul(targetOutputGrad, outputWeightsT);
                        targetHiddenTotal = targetHiddenTotal is null ? fromOutput : engine.TensorAdd(targetHiddenTotal, fromOutput);
                    }

                    if (targetHiddenTotal is not null)
                    {
                        if (targetDropout is not null) targetHiddenTotal = engine.TensorMultiply(targetHiddenTotal, targetDropout);
                        var targetPreGrad = engine.TensorMultiply(targetHiddenTotal, ActivateHiddenDerivative(targetPre, targetActivation));
                        hiddenWeightsGrad = engine.TensorAdd(hiddenWeightsGrad,
                            engine.TensorMatMul(engine.TensorTranspose(targetInput), targetPreGrad));
                        hiddenBiasGrad = engine.TensorAdd(hiddenBiasGrad, engine.ReduceSum(targetPreGrad, new[] { 0 }, false));
                    }
                }

                T weightDecay = NumOps.FromDouble(options.WeightDecay);
                var hiddenWeights = _hiddenWeights ?? throw new InvalidOperationException("Weights not initialized.");
                hiddenWeightsGrad = engine.TensorAdd(hiddenWeightsGrad, engine.TensorMultiplyScalar(hiddenWeights, weightDecay));
                outputWeightsGrad = engine.TensorAdd(outputWeightsGrad, engine.TensorMultiplyScalar(outputWeights, weightDecay));

                T momentum = NumOps.FromDouble(options.Momentum);
                double outputLearningRate = learningRate * options.OutputLearningRateMultiplier;
                T rate = NumOps.FromDouble(learningRate);
                T biasRate = NumOps.FromDouble(learningRate * options.BiasLearningRateMultiplier);
                T outputRate = NumOps.FromDouble(outputLearningRate);
                T outputBiasRate = NumOps.FromDouble(outputLearningRate * options.BiasLearningRateMultiplier);
                _hiddenWeights = Step(hiddenWeights, hiddenWeightsGrad, ref hiddenWeightsVelocity, momentum, rate);
                _hiddenBias = Step(_hiddenBias ?? throw new InvalidOperationException("Weights not initialized."),
                    hiddenBiasGrad, ref hiddenBiasVelocity, momentum, biasRate);
                _outputWeights = Step(outputWeights, outputWeightsGrad, ref outputWeightsVelocity, momentum, outputRate);
                _outputBias = Step(_outputBias ?? throw new InvalidOperationException("Weights not initialized."),
                    outputBiasGrad, ref outputBiasVelocity, momentum, outputBiasRate);
                step++;
            }

            if (targetData is not null) OnAdaptationEpochCompleted(epoch);
        }

        _isDomainAdapted = targetData is not null;
    }

    private static double[] SelectWeights(double[] rowWeights, int[] rows)
    {
        var selected = new double[rows.Length];
        for (int r = 0; r < rows.Length; r++) selected[r] = rowWeights[rows[r]];
        return selected;
    }

    // Multiplies row r of a [rows, columns] gradient by weights[r].
    private Tensor<T> ScaleRows(Tensor<T> gradient, double[] weights)
    {
        var column = new Tensor<double>(new[] { weights.Length, 1 }, new Vector<double>(weights)).Cast<T>();
        return Engine.TensorMultiply(gradient, Engine.TensorBroadcastTo(column, gradient.Shape.ToArray()));
    }

    // Heavy-ball momentum: v = momentum * v - rate * grad; w = w + v. With momentum 0 this is plain SGD.
    private Tensor<T> Step(Tensor<T> weights, Tensor<T> gradient, ref Tensor<T> velocity, T momentum, T rate)
    {
        var engine = Engine;
        velocity = engine.TensorSubtract(engine.TensorMultiplyScalar(velocity, momentum), engine.TensorMultiplyScalar(gradient, rate));
        return engine.TensorAdd(weights, velocity);
    }

    private static int[] NextTargetRows(ref int[] order, ref int cursor, int count, Random random)
    {
        var rows = new int[count];
        int filled = 0;
        while (filled < count)
        {
            if (cursor == order.Length)
            {
                order = Shuffle(order.Length, random);
                cursor = 0;
            }
            int take = Math.Min(count - filled, order.Length - cursor);
            Array.Copy(order, cursor, rows, filled, take);
            filled += take;
            cursor += take;
        }
        return rows;
    }

    private static int[] Shuffle(int count, Random random)
    {
        var order = Enumerable.Range(0, count).ToArray();
        for (int i = count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }
        return order;
    }
}
