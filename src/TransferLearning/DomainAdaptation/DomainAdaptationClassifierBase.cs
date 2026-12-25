using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.Classification;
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
/// <para>
/// The network works on standardized columns: each column less its mean, divided by its standard deviation, both taken
/// over all training rows (source and target together). The same two numbers are kept with the model and applied to
/// every later input. The starting weights and the step size assume inputs of about unit size. On raw columns with
/// values in the hundreds the first steps switch off every ReLU unit, or saturate every sigmoid unit, for all rows; the
/// hidden layer then says nothing about a row and only the output bias still learns, which predicts the most common
/// class for everything.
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

    /// <summary>Per-column mean of the training rows; null until training.</summary>
    private Vector<T>? _featureMean;

    /// <summary>Per-column standard deviation of the training rows, one for a constant column; null until training.</summary>
    private Vector<T>? _featureScale;

    /// <summary>Creates the classifier.</summary>
    /// <param name="options">The shared domain adaptation options.</param>
    protected DomainAdaptationClassifierBase(DomainAdaptationClassifierOptions<T> options)
        : base(options ?? throw new ArgumentNullException(nameof(options)))
    {
        // Rejected here as well as in Fit: a configuration no training run could accept fails where it is made,
        // instead of on the first call to Train. Fit re-checks because the options object stays mutable.
        if (options.HiddenUnits <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "HiddenUnits must be positive.");
        if (options.Epochs <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "Epochs must be positive.");
        if (options.BatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "BatchSize must be positive.");
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options), "LearningRate must be a positive, finite number.");
        if (!(options.WeightDecay >= 0) || double.IsInfinity(options.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(options), "WeightDecay must be a non-negative, finite number.");
        if (!(options.Momentum >= 0 && options.Momentum < 1))
            throw new ArgumentOutOfRangeException(nameof(options), "Momentum must be in [0, 1).");
        if (!(options.AdaptationWeight >= 0) || double.IsInfinity(options.AdaptationWeight))
            throw new ArgumentOutOfRangeException(nameof(options), "AdaptationWeight must be a non-negative, finite number.");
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

    private Tensor<T> ToInputTensor(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_hiddenWeights is null) throw new InvalidOperationException("Model has not been trained.");
        if (input.Columns != NumFeatures)
            throw new ArgumentException($"Expected {NumFeatures} features, got {input.Columns}.", nameof(input));
        return Standardize(Tensor<T>.FromMatrix(input));
    }

    private Tensor<T> Standardize(Tensor<T> rows)
    {
        // A model saved before the columns were standardized holds weights for raw columns and no mean or deviation.
        if (_featureMean is null || _featureScale is null) return rows;
        return AnomalyTensorOps.DivideRow(
            AnomalyTensorOps.SubtractRow(rows, Tensor<T>.FromVector(_featureMean)), Tensor<T>.FromVector(_featureScale));
    }

    // Both domains share one mean and one deviation per column. Taken from the source alone, a column that hardly varies
    // there would put target rows hundreds of deviations out; taken per domain, the shift that the alignment has to learn
    // would be removed before the network sees it, and a new row would need to say which domain it is from.
    private void LearnStandardization(Tensor<T> source, Tensor<T>? target)
    {
        var engine = Engine;
        var rows = target is null ? source : engine.TensorConcatenate(new[] { source, target }, 0);
        var mean = engine.ReduceMean(rows, new[] { 0 }, false);
        var variance = engine.ReduceMean(engine.TensorSquare(AnomalyTensorOps.SubtractRow(rows, mean)), new[] { 0 }, false);
        // A constant column is only centered. Its computed deviation can be a rounding error instead of 0, and dividing by
        // that would blow up any later row with another value, so its range decides.
        var range = engine.TensorAdd(engine.ReduceMax(rows, new[] { 0 }, false, out _),
            engine.ReduceMax(engine.TensorNegate(rows), new[] { 0 }, false, out _));
        var scale = engine.TensorMultiply(engine.TensorSqrt(variance), engine.TensorGreaterThan(range, NumOps.Zero));
        scale = engine.TensorAdd(scale, engine.TensorEquals(scale, NumOps.Zero));
        _featureMean = mean.ToVector();
        _featureScale = scale.ToVector();
    }

    private (Tensor<T> PreActivation, Tensor<T> Hidden, Tensor<T> Output) Forward(Tensor<T> input)
    {
        var hiddenWeights = _hiddenWeights ?? throw new InvalidOperationException("Model has not been trained.");
        var hiddenBias = _hiddenBias ?? throw new InvalidOperationException("Model has not been trained.");
        var outputWeights = _outputWeights ?? throw new InvalidOperationException("Model has not been trained.");
        var outputBias = _outputBias ?? throw new InvalidOperationException("Model has not been trained.");
        var engine = Engine;
        int rows = input.Shape[0];
        var pre = engine.TensorAdd(engine.TensorMatMul(input, hiddenWeights), AnomalyTensorOps.BroadcastRow(hiddenBias, rows));
        var hidden = ActivateHidden(pre);
        var output = engine.TensorAdd(engine.TensorMatMul(hidden, outputWeights), AnomalyTensorOps.BroadcastRow(outputBias, rows));
        return (pre, hidden, output);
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
        if (options.HiddenUnits <= 0) throw new InvalidOperationException("HiddenUnits must be positive.");
        if (options.Epochs <= 0) throw new InvalidOperationException("Epochs must be positive.");
        if (options.BatchSize <= 0) throw new InvalidOperationException("BatchSize must be positive.");
        // Written as negated comparisons so NaN fails them too: a NaN rate or decay would otherwise flow into every
        // parameter update and replace the learned state with NaN.
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            throw new InvalidOperationException("LearningRate must be a positive, finite number.");
        if (!(options.WeightDecay >= 0) || double.IsInfinity(options.WeightDecay))
            throw new InvalidOperationException("WeightDecay must be a non-negative, finite number.");
        if (!(options.Momentum >= 0 && options.Momentum < 1))
            throw new InvalidOperationException("Momentum must be in [0, 1).");
        if (!(options.AdaptationWeight >= 0) || double.IsInfinity(options.AdaptationWeight))
            throw new InvalidOperationException("AdaptationWeight must be a non-negative, finite number.");

        // Fitting is not a step of the caller's training loop: the fitted classifier outlives the call, and an engine
        // result rented from the caller's TensorArena would be reissued after Reset/Dispose (as AnomalyDetectorBase
        // and CausalDiscoveryBase do).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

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

        // A fitted model stays as it is when anything here is refused, so nothing is stored before this point.
        var classLabels = ExtractClassLabels(y);

        // Per-row source weights from the class weights. Null when every weight is 1, so an unweighted run performs
        // exactly the update it always did.
        var classIndex = GetClassIndexTensor(y, classLabels).ToArray();
        var classWeights = TrainingWeights.ForClasses(
            options, classLabels.Select(NumOps.ToDouble).ToArray(), classIndex, countingWeights: null);
        double[]? rowWeights = TrainingWeights.ForRows(null, classWeights, classIndex, allowNegative: false);

        NumFeatures = x.Columns;
        ClassLabels = classLabels;
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        var random = options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        int hiddenUnits = options.HiddenUnits;
        _hiddenWeights = GlorotUniform(NumFeatures, hiddenUnits, random);
        _hiddenBias = new Tensor<T>(new[] { hiddenUnits });
        _outputWeights = GlorotUniform(hiddenUnits, NumClasses, random);
        _outputBias = new Tensor<T>(new[] { NumClasses });

        InitializeAuxiliaryParameters(hiddenUnits, NumClasses, random);
        var engine = Engine;
        var rawSource = Tensor<T>.FromMatrix(x);
        var rawTarget = adapt && target is not null ? Tensor<T>.FromMatrix(target) : null;
        LearnStandardization(rawSource, rawTarget);
        var sourceData = Standardize(rawSource);
        var targetData = rawTarget is null ? null : Standardize(rawTarget);
        if (adapt) InitializeAlignment(hiddenUnits, NumClasses, random);

        var oneHot = engine.TensorOneHot<T>(GetClassIndexTensor(y), NumClasses);

        var hiddenWeightsVelocity = new Tensor<T>(_hiddenWeights.Shape.ToArray());
        var hiddenBiasVelocity = new Tensor<T>(new[] { hiddenUnits });
        var outputWeightsVelocity = new Tensor<T>(_outputWeights.Shape.ToArray());
        var outputBiasVelocity = new Tensor<T>(new[] { NumClasses });

        int sourceCount = x.Rows;
        int batchSize = Math.Min(options.BatchSize, sourceCount);
        int batchesPerEpoch = (sourceCount + batchSize - 1) / batchSize;
        long totalSteps = (long)batchesPerEpoch * options.Epochs;
        long step = 0;
        int[] targetOrder = targetData is not null ? Shuffle(targetData.Shape[0], random) : Array.Empty<int>();
        int targetCursor = 0;

        for (int epoch = 0; epoch < options.Epochs; epoch++)
        {
            var order = Shuffle(sourceCount, random);
            for (int start = 0; start < sourceCount; start += batchSize)
            {
                int count = Math.Min(batchSize, sourceCount - start);
                var rows = new int[count];
                Array.Copy(order, start, rows, 0, count);
                double progress = (double)step / totalSteps;
                double learningRate = LearningRateAt(progress);

                var sourceInput = AnomalyTensorOps.SelectRows(sourceData, rows);
                var sourceTargets = AnomalyTensorOps.SelectRows(oneHot, rows);
                var (sourcePre, sourceHidden, sourceOutput) = Forward(sourceInput);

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
                Tensor<T>? targetInput = null, targetPre = null, targetHidden = null;
                Tensor<T>? targetOutputGrad = null, targetHiddenGrad = null;

                if (targetData is not null)
                {
                    var targetRows = NextTargetRows(ref targetOrder, ref targetCursor, count, random);
                    targetInput = AnomalyTensorOps.SelectRows(targetData, targetRows);
                    Tensor<T> targetOutput;
                    (targetPre, targetHidden, targetOutput) = Forward(targetInput);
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
                var sourcePreGrad = engine.TensorMultiply(sourceHiddenGrad, ActivateHiddenDerivative(sourcePre, sourceHidden));
                var hiddenWeightsGrad = engine.TensorMatMul(engine.TensorTranspose(sourceInput), sourcePreGrad);
                var hiddenBiasGrad = engine.ReduceSum(sourcePreGrad, new[] { 0 }, false);

                if (targetInput is not null && targetPre is not null && targetHidden is not null)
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
                        var targetPreGrad = engine.TensorMultiply(targetHiddenTotal, ActivateHiddenDerivative(targetPre, targetHidden));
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
                T rate = NumOps.FromDouble(learningRate);
                _hiddenWeights = Step(hiddenWeights, hiddenWeightsGrad, ref hiddenWeightsVelocity, momentum, rate);
                _hiddenBias = Step(_hiddenBias ?? throw new InvalidOperationException("Weights not initialized."),
                    hiddenBiasGrad, ref hiddenBiasVelocity, momentum, rate);
                _outputWeights = Step(outputWeights, outputWeightsGrad, ref outputWeightsVelocity, momentum, rate);
                _outputBias = Step(_outputBias ?? throw new InvalidOperationException("Weights not initialized."),
                    outputBiasGrad, ref outputBiasVelocity, momentum, rate);
                step++;
            }

            ThrowIfDiverged(epoch);
            if (targetData is not null) OnAdaptationEpochCompleted(epoch);
        }

        _isDomainAdapted = targetData is not null;
    }

    // Predicting with weights that are not finite would return the first class for every row without any sign of trouble.
    // The model is left untrained instead.
    private void ThrowIfDiverged(int epoch)
    {
        if (IsFinite(_hiddenWeights) && IsFinite(_hiddenBias) && IsFinite(_outputWeights) && IsFinite(_outputBias)) return;

        _featureMean = null;
        _featureScale = null;
        _hiddenWeights = null;
        _hiddenBias = null;
        _outputWeights = null;
        _outputBias = null;
        _isDomainAdapted = false;
        throw new InvalidOperationException(
            $"{AdaptationMethod}: training diverged in epoch {epoch + 1}, the weights are no longer finite numbers. " +
            "Check the rows of both domains for values that are not finite or are extreme, or lower LearningRate or AdaptationWeight.");
    }

    private bool IsFinite(Tensor<T>? values)
    {
        if (values is null) return false;
        // x - x is 0 for a finite x and NaN for NaN and the infinities.
        double sum = NumOps.ToDouble(Engine.TensorSum(Engine.TensorSubtract(values, values)));
        return sum == 0.0;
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
