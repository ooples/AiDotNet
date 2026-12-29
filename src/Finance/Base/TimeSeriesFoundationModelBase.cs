using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Abstract base class for time series foundation models that support multiple downstream tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This base class extends <see cref="ForecastingModelBase{T}"/> with multi-task capabilities
/// defined by <see cref="ITimeSeriesFoundationModel{T}"/>. It provides default implementations
/// that throw <see cref="NotSupportedException"/> for optional tasks, allowing single-task models
/// (e.g., forecasting-only) to inherit without implementing every method.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation that all time series foundation models build upon.
/// It provides:
/// <list type="bullet">
/// <item>Common infrastructure for both ONNX and native mode operation</item>
/// <item>Default "not supported" implementations for optional tasks</item>
/// <item>A <c>ValidateTaskSupported</c> helper to check task compatibility</item>
/// <item>Standard properties for model size, parameter count, and context limits</item>
/// </list>
///
/// Models that support only forecasting (like TimesFM) can inherit this class and only
/// override the forecasting-related methods. Multi-task models (like MOMENT) override
/// the additional task methods they support.
/// </para>
/// </remarks>
public abstract class TimeSeriesFoundationModelBase<T> : ForecastingModelBase<T>, ITimeSeriesFoundationModel<T>
{
    #region Constructors

    /// <summary>
    /// Initializes a new foundation model with deferred configuration.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="lossFunction">Optional loss function override.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor keeps the classic Finance model pattern
    /// where derived classes fill in sequence length and other settings afterward.
    /// </para>
    /// </remarks>
    protected TimeSeriesFoundationModelBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    /// <summary>
    /// Initializes a new foundation model in native mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">Input sequence length.</param>
    /// <param name="predictionHorizon">Prediction horizon (future steps to forecast).</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="lossFunction">Optional loss function override.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when training a foundation model from scratch
    /// or fine-tuning with native C# layers.
    /// </para>
    /// </remarks>
    protected TimeSeriesFoundationModelBase(
        NeuralNetworkArchitecture<T> architecture,
        int sequenceLength,
        int predictionHorizon,
        int numFeatures,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, sequenceLength, predictionHorizon, numFeatures, lossFunction)
    {
    }

    /// <summary>
    /// Initializes a new foundation model in ONNX inference mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="sequenceLength">Input sequence length expected by the ONNX model.</param>
    /// <param name="predictionHorizon">Prediction horizon expected by the ONNX model.</param>
    /// <param name="numFeatures">Number of input features expected by the ONNX model.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when you have a pretrained ONNX model
    /// and only need fast inference.
    /// </para>
    /// </remarks>
    protected TimeSeriesFoundationModelBase(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        int sequenceLength,
        int predictionHorizon,
        int numFeatures)
        : base(architecture, onnxModelPath, sequenceLength, predictionHorizon, numFeatures)
    {
    }

    #endregion

    #region ITimeSeriesFoundationModel Properties

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Override this in derived classes to list all tasks the model supports.
    /// The default implementation returns only <see cref="TimeSeriesFoundationModelTask.Forecasting"/>.
    /// </para>
    /// </remarks>
    public virtual IReadOnlyList<TimeSeriesFoundationModelTask> SupportedTasks { get; } =
        new[] { TimeSeriesFoundationModelTask.Forecasting };

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Override this in derived classes if the model supports switching
    /// between tasks at runtime.
    /// </para>
    /// </remarks>
    public virtual TimeSeriesFoundationModelTask CurrentTask { get; } = TimeSeriesFoundationModelTask.Forecasting;


    /// <inheritdoc/>
    public abstract int MaxContextLength { get; }

    /// <inheritdoc/>
    public abstract int MaxPredictionHorizon { get; }

    #endregion

    #region Multi-Task Methods (Default NotSupportedException)

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Default implementation throws <see cref="NotSupportedException"/>.
    /// Override in derived classes that support anomaly detection.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> DetectAnomalies(Tensor<T> series, double? threshold = null)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.AnomalyDetection);
        throw new NotSupportedException($"Override {nameof(DetectAnomalies)} in a derived class to provide an implementation.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Default implementation throws <see cref="NotSupportedException"/>.
    /// Override in derived classes that support classification.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> Classify(Tensor<T> series, int numClasses)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Classification);
        throw new NotSupportedException($"Override {nameof(Classify)} in a derived class to provide an implementation.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Default implementation throws <see cref="NotSupportedException"/>.
    /// Override in derived classes that support imputation.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> Impute(Tensor<T> series, Tensor<T> mask)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Imputation);
        throw new NotSupportedException($"Override {nameof(Impute)} in a derived class to provide an implementation.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Default implementation throws <see cref="NotSupportedException"/>.
    /// Override in derived classes that support embedding generation.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> Embed(Tensor<T> series)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Embedding);
        throw new NotSupportedException($"Override {nameof(Embed)} in a derived class to provide an implementation.");
    }

    #endregion

    #region Helpers

    /// <summary>
    /// Validates that the specified task is supported by this model.
    /// </summary>
    /// <param name="task">The task to validate.</param>
    /// <exception cref="NotSupportedException">
    /// Thrown when the task is not in <see cref="SupportedTasks"/>.
    /// </exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this at the start of any task-specific method to give
    /// users a clear error message if they try to use an unsupported task.
    /// </para>
    /// </remarks>
    protected void ValidateTaskSupported(TimeSeriesFoundationModelTask task)
    {
        if (!SupportedTasks.Contains(task))
        {
            throw new NotSupportedException(
                $"{GetType().Name} does not support the '{task}' task. " +
                $"Supported tasks: {string.Join(", ", SupportedTasks)}.");
        }
    }

    /// <summary>
    /// Width of the diffusion-timestep embedding a denoiser packs into its input row. Kollovieh
    /// et al. 2023 encode "the diffusion timesteps into 128-dimensional positional embeddings";
    /// Ho et al. 2020 likewise size the embedding at the backbone's channel width.
    /// </summary>
    protected const int DiffusionTimestepEmbeddingDim = 128;

    /// <summary>
    /// Writes the sinusoidal embedding of a diffusion timestep into <paramref name="destination"/>.
    /// </summary>
    /// <param name="destination">The slots to fill; its length is the embedding width.</param>
    /// <param name="timestep">The diffusion timestep being embedded.</param>
    /// <remarks>
    /// <para>
    /// Ho et al. 2020 Section B specify the diffusion time as "the Transformer sinusoidal position
    /// embedding", and the reference implementations reproduce it the same way
    /// (openai/guided-diffusion timestep_embedding, HuggingFace diffusers
    /// get_timestep_embedding): half the slots hold cos(t*w_i), half hold sin(t*w_i), with
    /// w_i = exp(-ln(10000) * i / half). An odd width leaves its final slot at zero, matching the
    /// zero-padding those implementations apply.
    /// </para>
    /// <para>
    /// A single scalar such as sin(2*pi*t/(T-1)) is NOT a substitute: it is periodic over the
    /// schedule, so two different timesteps collide on one value and the denoiser cannot tell the
    /// two noise levels apart. It then learns the average of the two conditional expectations,
    /// which is a biased estimate of epsilon at both, and the bias compounds across the reverse
    /// chain - training reduces the epsilon loss while the sampled path moves AWAY from the target.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This tells the denoising network HOW NOISY its input currently is.
    /// Writing that number as a single sine wave makes two different noise levels look identical,
    /// the way a clock hand alone cannot tell morning from evening. The sinusoidal embedding writes
    /// the number at many frequencies at once, so every step is distinguishable.
    /// </para>
    /// </remarks>
    protected void WriteDiffusionTimestepEmbedding(Span<T> destination, int timestep)
    {
        int dim = destination.Length;
        if (dim <= 0) return;

        // A single slot gets the cosine written and then the odd-width zero, so it is always zero.
        if (dim == 1)
        {
            destination.Clear();
            return;
        }

        // [cos(t * w_i) | sin(t * w_i) | 0 when dim is odd], w_i = exp(-ln(10000) * i / half), i in [0, half).
        int half = dim / 2;
        double logMaxPeriod = Math.Log(10000.0);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var index = Engine.TensorArange<T>(0, half, 1);
        var frequencies = Engine.TensorExp(Engine.TensorMultiplyScalar(index, NumOps.FromDouble(-logMaxPeriod / half)));
        var arguments = Engine.TensorMultiplyScalar(frequencies, NumOps.FromDouble(timestep));
        Engine.TensorCos(arguments).Data.Span.Slice(0, half).CopyTo(destination.Slice(0, half));
        Engine.TensorSin(arguments).Data.Span.Slice(0, half).CopyTo(destination.Slice(half, half));
        if ((dim % 2) != 0) destination.Slice(dim - 1).Clear();
    }

    /// <summary>
    /// The embeddings of <see cref="WriteDiffusionTimestepEmbedding"/> for several timesteps, one row each:
    /// <c>[timesteps, DiffusionTimestepEmbeddingDim]</c>.
    /// </summary>
    private protected Tensor<T> DiffusionTimestepEmbeddings(IReadOnlyList<int> timesteps)
    {
        var rows = new Tensor<T>(new[] { timesteps.Count, DiffusionTimestepEmbeddingDim });
        var destination = rows.Data.Span;
        for (int row = 0; row < timesteps.Count; row++)
            WriteDiffusionTimestepEmbedding(destination.Slice(row * DiffusionTimestepEmbeddingDim, DiffusionTimestepEmbeddingDim), timesteps[row]);
        return rows;
    }


    /// <summary>
    /// Number of (timestep, noise) rows the deterministic denoising objective averages over.
    /// </summary>
    /// <remarks>
    /// Ho et al. 2020 optimize L_simple = E_{t,eps}[||eps - eps_theta(x_t, t)||^2], an expectation
    /// over BOTH the diffusion step and the noise draw. A single draw is a one-sample estimate of
    /// that expectation, so two such draws differ by far more than a few optimizer steps move the
    /// model. Thirty-two rows match the minibatch the training step itself averages over.
    /// </remarks>
    protected const int DeterministicDenoisingObjectiveRows = 32;

    /// <summary>
    /// Builds the fixed (timestep, noise) quadrature used to evaluate a denoising diffusion
    /// model's own training objective without drawing new randomness.
    /// </summary>
    /// <param name="target">The clean signal x_0 the denoiser is trained to recover.</param>
    /// <param name="outputLength">Width of one row of x_0.</param>
    /// <param name="diffusionSteps">The schedule length T.</param>
    /// <param name="sqrtAlphasCumprod">sqrt(alpha_bar_t) for every t in the schedule.</param>
    /// <param name="sqrtOneMinusAlphasCumprod">sqrt(1 - alpha_bar_t) for every t.</param>
    /// <remarks>
    /// <para>
    /// The timesteps are an even grid over the whole schedule and the noise comes from a fixed
    /// seed, so the returned batch is identical on every call. That is what lets a loss-trajectory
    /// probe compare the objective before and after training: the only thing that changed between
    /// two measurements is the model.
    /// </para>
    /// <para><b>For Beginners:</b> a diffusion model is never asked to predict the answer in one
    /// go - it is asked "given this partially noised signal, which noise was added?". Scoring it
    /// therefore means posing that question at a fixed set of noise levels, always with the same
    /// noise, and averaging how far off it was.</para>
    /// </remarks>
    protected (Tensor<T> NoisyTargets, Tensor<T> Noise, int[] Timesteps) BuildDeterministicDenoisingBatch(
        Tensor<T> target,
        int outputLength,
        int diffusionSteps,
        Vector<T> sqrtAlphasCumprod,
        Vector<T> sqrtOneMinusAlphasCumprod)
    {
        if (outputLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputLength), outputLength, "Output length must be positive.");
        if (diffusionSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(diffusionSteps), diffusionSteps, "Diffusion steps must be positive.");

        int rows = DeterministicDenoisingObjectiveRows;
        var timesteps = new int[rows];
        var alphaIndex = new int[rows];
        var oneMinusIndex = new int[rows];
        var noise = new Tensor<T>(new[] { rows, outputLength });
        var random = RandomHelper.CreateSeededRandom(DeterministicDenoisingObjectiveSeed);

        // The draws keep their original row-major order, so the fixed seed reproduces the same noise.
        var noiseValues = noise.Data.Span;
        for (int row = 0; row < rows; row++)
        {
            int step = (int)((long)row * diffusionSteps / rows);
            if (step >= diffusionSteps) step = diffusionSteps - 1;
            timesteps[row] = step;

            // A step past the end of a schedule reads the fallback slot appended to each table below
            // (one for sqrt(alpha_bar), zero for sqrt(1 - alpha_bar)).
            alphaIndex[row] = Math.Min(step, sqrtAlphasCumprod.Length);
            oneMinusIndex[row] = Math.Min(step, sqrtOneMinusAlphasCumprod.Length);

            for (int i = 0; i < outputLength; i++)
            {
                noiseValues[row * outputLength + i] = NextStandardNormal(random);
            }
        }

        // noisy[row, i] = sqrt(alpha_bar_step) * clean[i] + sqrt(1 - alpha_bar_step) * noise[row, i], detached
        // like the noise itself.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var alphaTable = Engine.TensorConcatenate(
            new[] { Tensor<T>.FromVector(sqrtAlphasCumprod), Tensor<T>.FromVector(new Vector<T>(new[] { NumOps.One })) }, 0);
        var oneMinusTable = Engine.TensorConcatenate(
            new[] { Tensor<T>.FromVector(sqrtOneMinusAlphasCumprod), Tensor<T>.FromVector(new Vector<T>(new[] { NumOps.Zero })) }, 0);
        var rowAlpha = Engine.Reshape(
            Engine.TensorIndexSelect(alphaTable, new Tensor<int>(new[] { rows }, new Vector<int>(alphaIndex)), 0),
            new[] { rows, 1 });
        var rowOneMinus = Engine.Reshape(
            Engine.TensorIndexSelect(oneMinusTable, new Tensor<int>(new[] { rows }, new Vector<int>(oneMinusIndex)), 0),
            new[] { rows, 1 });

        // The clean signal is the target's first outputLength values, zero-padded when the target is shorter.
        int cleanCount = Math.Min(outputLength, target.Length);
        Tensor<T> clean;
        if (cleanCount <= 0)
        {
            clean = new Tensor<T>(new[] { 1, outputLength });
        }
        else
        {
            var flatTarget = Engine.Reshape(target.IsContiguous ? target : target.Contiguous(), new[] { target.Length });
            var sliced = cleanCount == target.Length ? flatTarget : Engine.TensorNarrow(flatTarget, 0, 0, cleanCount);
            if (cleanCount < outputLength)
                sliced = Engine.TensorConcatenate(new[] { sliced, new Tensor<T>(new[] { outputLength - cleanCount }) }, 0);
            clean = Engine.Reshape(sliced, new[] { 1, outputLength });
        }

        var noisy = Engine.TensorAdd(
            Engine.TensorMultiply(rowAlpha, clean),
            Engine.TensorMultiply(rowOneMinus, noise));

        return (noisy, noise, timesteps);
    }

    /// <summary>Fixed seed behind <see cref="BuildDeterministicDenoisingBatch"/>.</summary>
    private const int DeterministicDenoisingObjectiveSeed = 20200619;

    /// <summary>Box-Muller standard normal draw from a caller-owned generator.</summary>
    private T NextStandardNormal(Random random)
    {
        return NumOps.FromDouble(SeededNoiseTensors.NextStandardNormal(random));
    }

    /// <summary>The loss a task trains with when the caller gives none: cross-entropy on logits for classification,
    /// mean squared error for the tasks that predict values.</summary>
    private protected static ILossFunction<T> DefaultTaskLoss(TimeSeriesFoundationModelTask task)
        => task == TimeSeriesFoundationModelTask.Classification
            ? new CrossEntropyWithLogitsLoss<T>()
            : new MeanSquaredErrorLoss<T>();

    /// <summary>
    /// Bind the two-dimensional form of univariate window batches for models that explicitly
    /// support it. The denoiser expands this layout only after the graph validates the input.
    /// The default contract still publishes the full sequence and feature axes.
    /// </summary>
    private protected InputContractManifest WindowBatchContract(int[]? inputShape, bool native)
    {
        var contract = base.GetInputContract(inputShape);
        if (!native || NumFeatures != 1 || SequenceLength < 1 || inputShape is not { Length: 2 })
            return contract;

        var windows = contract.ShapeConstraint with
        {
            ExactRank = 2,
            ExactAxisSizes = new[] { 0, SequenceLength }
        };
        return new InputContractManifest(contract.OwnerName, contract.InputPorts, contract.OutputPorts, windows);
    }

    /// <summary>
    /// Views a series as [batch, steps, features]. Accepts [batch, steps, features], one window as [steps, features],
    /// a flat window, and [batch, steps] when there is one feature.
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when the input does not hold whole windows of that size.</exception>
    private protected Tensor<T> AsSeriesBatch(Tensor<T> input, int steps, int features)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps));
        if (features <= 0) throw new ArgumentOutOfRangeException(nameof(features));

        // Only a flat buffer may pack whole windows. A batch axis must never be folded into time.
        long window = (long)steps * features;
        bool shapeMatches = input.Rank switch
        {
            1 => input.Length % window == 0,
            2 => (features == 1 && input.Shape[1] == steps)
                || (input.Shape[0] == steps && input.Shape[1] == features),
            3 => input.Shape[1] == steps && input.Shape[2] == features,
            _ => false,
        };
        if (!shapeMatches || input.Length == 0)
            throw new ArgumentException(
                $"{GetType().Name} reads [batch, {steps} steps, {features} features] but got [{string.Join(", ", input._shape)}].",
                nameof(input));
        return Engine.Reshape(input.Contiguous(), new[] { (int)(input.Length / window), steps, features });
    }

    /// <summary>Splits [batch, steps, features] into one row per feature: [batch * features, steps].</summary>
    private protected Tensor<T> SeriesToRows(Tensor<T> series)
    {
        int batch = series.Shape[0], steps = series.Shape[1], features = series.Shape[2];
        var channelsFirst = features == 1 ? series : Engine.TensorPermute(series, new[] { 0, 2, 1 }).Contiguous();
        return Engine.Reshape(channelsFirst, new[] { batch * features, steps });
    }

    /// <summary>Undoes <see cref="SeriesToRows"/>: [batch * features, steps] back to [batch, steps, features].</summary>
    private protected Tensor<T> RowsToSeries(Tensor<T> rows, int features)
    {
        int batch = rows.Shape[0] / features;
        int steps = rows.Length / rows.Shape[0];
        if (features == 1) return Engine.Reshape(rows, new[] { batch, steps, 1 });
        return Engine.TensorPermute(Engine.Reshape(rows, new[] { batch, features, steps }), new[] { 0, 2, 1 }).Contiguous();
    }

    /// <summary>
    /// RevIN over each [rows, steps] row using its observed values only (<paramref name="observed"/> is 1 where a value
    /// was seen and 0 where it is missing). Missing positions come out as zero, the row's mean.
    /// </summary>
    /// <remarks>The statistics are constants for the gradient, as in the published imputation code. A row with nothing
    /// observed has mean 0.</remarks>
    private protected Tensor<T> NormalizeObservedRows(
        Tensor<T> rows, Tensor<T>? observed, out Tensor<T> mean, out Tensor<T> std)
    {
        if (observed is null) return NormalizeInstanceReversibly(rows, out mean, out std);

        var axis = new[] { 1 };
        Tensor<T> meanT, stdT;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var seen = Engine.ReduceSum(observed, axis, keepDims: true);
            seen = Engine.TensorWhere(Engine.TensorGreaterThan(seen, NumOps.Zero), seen, Engine.TensorFullLike(seen, NumOps.One));
            meanT = Engine.TensorDivide(Engine.ReduceSum(Engine.TensorMultiply(rows, observed), axis, keepDims: true), seen);
            var centered = Engine.TensorMultiply(Engine.TensorSubtract(rows, meanT), observed);
            var variance = Engine.TensorDivide(
                Engine.ReduceSum(Engine.TensorMultiply(centered, centered), axis, keepDims: true), seen);
            stdT = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(DefaultRevInEpsilon)));
        }

        mean = meanT;
        std = stdT;
        return Engine.TensorDivide(Engine.TensorMultiply(Engine.TensorSubtract(rows, meanT), observed), stdT);
    }

    /// <summary>
    /// Reads NaN entries as missing: returns the series with them set to zero, and in <paramref name="observed"/> a 1/0
    /// mask of the same shape, or null when nothing is missing.
    /// </summary>
    private protected Tensor<T> SeparateMissing(Tensor<T> series, out Tensor<T>? observed)
    {
        observed = null;
        var values = ConversionsHelper.ToDoubles<T>(series.ToArray());
        if (!Array.Exists(values, double.IsNaN)) return series;

        var seen = Array.ConvertAll(values, value => double.IsNaN(value) ? 0.0 : 1.0);
        var filled = Array.ConvertAll(values, value => double.IsNaN(value) ? 0.0 : value);
        observed = new Tensor<T>((int[])series._shape.Clone(), new Vector<T>(ConversionsHelper.FromDoubles<T>(seen)));
        return new Tensor<T>((int[])series._shape.Clone(), new Vector<T>(ConversionsHelper.FromDoubles<T>(filled)));
    }

    /// <summary>
    /// Fills the missing values of a series: those the mask marks 0 (at most 0.5) or that are NaN come from
    /// <paramref name="reconstruct"/>, which receives [batch, steps, features] values and their 1/0 mask; the observed
    /// ones are returned unchanged, in the shape of <paramref name="series"/>.
    /// </summary>
    private protected Tensor<T> FillMissing(Tensor<T> series, Tensor<T> mask, int steps, int features,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> reconstruct)
    {
        if (series is null) throw new ArgumentNullException(nameof(series));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (mask.Length != series.Length)
            throw new ArgumentException($"The mask has {mask.Length} values but the series has {series.Length}.", nameof(mask));

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var values = SeparateMissing(AsSeriesBatch(series, steps, features), out var finite);
        var marks = Engine.Reshape(mask.Contiguous(), (int[])values._shape.Clone());
        if (finite is not null) marks = Engine.TensorMultiply(marks, finite);
        var keep = Engine.TensorGreaterThan(marks, NumOps.FromDouble(0.5));
        var zeros = Engine.TensorFullLike(values, NumOps.Zero);
        var observed = Engine.TensorWhere(keep, Engine.TensorFullLike(values, NumOps.One), zeros);
        values = Engine.TensorWhere(keep, values, zeros);
        var filled = Engine.TensorWhere(keep, values, reconstruct(values, observed));
        return Engine.Reshape(filled.Contiguous(), (int[])series._shape.Clone());
    }

    /// <summary>The squared error of each time step, averaged over its features: [batch, steps, 1].</summary>
    private protected Tensor<T> StepErrors(Tensor<T> series, Tensor<T> reconstruction)
    {
        var difference = Engine.TensorSubtract(series, reconstruction);
        return Engine.ReduceMean(Engine.TensorMultiply(difference, difference), new[] { 2 }, keepDims: true);
    }
    #endregion
}
