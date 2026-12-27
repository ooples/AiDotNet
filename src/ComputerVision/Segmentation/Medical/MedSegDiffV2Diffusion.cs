using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// MedSegDiff-V2's diffusion over the mask channels, as the official repository's <c>GaussianDiffusion</c> runs it with
/// the README's settings: a linear beta schedule, noise prediction, a learned-range variance (<c>--learn_sigma True</c>)
/// and the plain MSE loss type.
/// </summary>
/// <remarks>
/// <para>
/// <b>Training</b> (<c>training_losses_segmentation</c> and <c>TrainLoop.forward_backward</c>): the mask is binarized, one
/// timestep per sample is drawn uniformly, the mask channels are noised with <c>q_sample</c>, and the loss is the noise
/// MSE plus the variational bound of the variance (the KL to the true posterior, the discretized decoder likelihood at
/// t = 0, both in bits, with the mean frozen) plus ten times the MSE of the highway's calibration map against the mask.
/// </para>
/// <para>
/// <b>Sampling</b> (<c>p_sample_loop_known</c>): the mask channels start as Gaussian noise beside the image and run every
/// reverse step with <c>x_0</c> clipped to [-1, 1]; the last step adds no noise. The ensemble's samples are fused as the
/// repository's <c>staple</c> does (the square of their mean, one refinement round) and read as an image in [0, 1].
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class MedSegDiffV2Diffusion<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints the network at them; a saved model of
    /// another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "MedSegDiff-V2");

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private const int CoefficientCount = 7;

    /// <summary>
    /// The fewest steps the linear schedule allows: <c>get_named_beta_schedule("linear", n)</c> ends at beta = 20 / n, and
    /// a final beta of 1 empties <c>alphas_cumprod</c>, so the x0 prediction divides by zero: the last beta must stay below 1.
    /// </summary>
    internal const int MinimumSteps = 21;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly double[] _sqrtAlphasCumprod, _sqrtOneMinusAlphasCumprod, _sqrtRecip, _sqrtRecipMinusOne;
    private readonly double[] _posteriorCoef1, _posteriorCoef2, _posteriorLogVarianceClipped, _logBetas;

    /// <summary>Creates the diffusion over <paramref name="network"/>.</summary>
    internal MedSegDiffV2Diffusion(IEngine engine, MedSegDiffV2Network<T> network, int steps)
    {
        if (steps < MinimumSteps)
            throw new ArgumentOutOfRangeException(nameof(steps), $"The linear schedule needs at least {MinimumSteps} steps (its last beta is 20 / steps).");
        _constructionEngine = engine;
        Network = network ?? throw new ArgumentNullException(nameof(network));
        Steps = steps;
        // get_named_beta_schedule("linear", steps): the 1000-step range scaled to the step count.
        double scale = 1000.0 / steps, start = scale * 0.0001, end = scale * 0.02;
        var betas = new double[steps];
        for (int i = 0; i < steps; i++) betas[i] = start + (end - start) * i / (steps - 1);
        var cumprod = new double[steps];
        double running = 1.0;
        for (int i = 0; i < steps; i++) cumprod[i] = running *= 1.0 - betas[i];
        _sqrtAlphasCumprod = new double[steps];
        _sqrtOneMinusAlphasCumprod = new double[steps];
        _sqrtRecip = new double[steps];
        _sqrtRecipMinusOne = new double[steps];
        _posteriorCoef1 = new double[steps];
        _posteriorCoef2 = new double[steps];
        _logBetas = new double[steps];
        var posteriorVariance = new double[steps];
        for (int i = 0; i < steps; i++)
        {
            double previous = i == 0 ? 1.0 : cumprod[i - 1];
            _sqrtAlphasCumprod[i] = Math.Sqrt(cumprod[i]);
            _sqrtOneMinusAlphasCumprod[i] = Math.Sqrt(1.0 - cumprod[i]);
            _sqrtRecip[i] = Math.Sqrt(1.0 / cumprod[i]);
            _sqrtRecipMinusOne[i] = Math.Sqrt(1.0 / cumprod[i] - 1.0);
            posteriorVariance[i] = betas[i] * (1.0 - previous) / (1.0 - cumprod[i]);
            _posteriorCoef1[i] = betas[i] * Math.Sqrt(previous) / (1.0 - cumprod[i]);
            _posteriorCoef2[i] = (1.0 - previous) * Math.Sqrt(1.0 - betas[i]) / (1.0 - cumprod[i]);
            _logBetas[i] = Math.Log(betas[i]);
        }
        _posteriorLogVarianceClipped = new double[steps];
        for (int i = 0; i < steps; i++) _posteriorLogVarianceClipped[i] = Math.Log(posteriorVariance[i == 0 ? 1 : i]);
    }

    /// <summary>The denoiser and highway.</summary>
    internal MedSegDiffV2Network<T> Network { get; }

    /// <summary>The number of diffusion steps.</summary>
    internal int Steps { get; }

    private int ImageChannels => Network.Configuration.ImageChannels;

    private int MaskChannels => Network.Configuration.MaskChannels;

    /// <summary><c>timestep_embedding(t, model_channels)</c>: cosines then sines of t times 10000^(-i / half).</summary>
    internal Tensor<T> Embedding(int[] timesteps)
    {
        int dim = Network.Configuration.ModelChannels, half = dim / 2;
        var values = new double[timesteps.Length * dim];
        for (int b = 0; b < timesteps.Length; b++)
            for (int i = 0; i < half; i++)
            {
                double argument = timesteps[b] * Math.Exp(-Math.Log(10000.0) * i / half);
                values[b * dim + i] = Math.Cos(argument);
                values[b * dim + half + i] = Math.Sin(argument);
            }
        return new Tensor<double>(values, new[] { timesteps.Length, dim }).Cast<T>();
    }

    /// <summary>
    /// The posterior <c>p(x_{t-1} | x_t)</c> of the mask channels (<c>p_mean_variance</c> with <c>clip_denoised=True</c>):
    /// its mean and log-variance <c>[B, mask channels, H, W]</c>.
    /// </summary>
    /// <param name="input">[image, mask at step t] <c>[B, image + mask channels, H, W]</c>.</param>
    /// <param name="timestep">The step t, the same for every sample.</param>
    /// <param name="anchor">The highway's anchor of the image, computed once per reverse diffusion, or null.</param>
    internal (Tensor<T> Mean, Tensor<T> LogVariance) Posterior(Tensor<T> input, int timestep, Tensor<T>? anchor = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (timestep < 0 || timestep >= Steps) throw new ArgumentOutOfRangeException(nameof(timestep));
        int batch = input.Shape[0];
        var (output, _) = Network.Forward(input, Embedding(Enumerable.Repeat(timestep, batch).ToArray()), anchor);
        var (eps, interpolation) = Split(output);
        var mask = MaskOf(input);
        var start = _engine.TensorClamp(
            _engine.TensorSubtract(Scale(mask, _sqrtRecip[timestep]), Scale(eps, _sqrtRecipMinusOne[timestep])),
            NumOps.FromDouble(-1.0), NumOps.One);
        var mean = _engine.TensorAdd(Scale(start, _posteriorCoef1[timestep]), Scale(mask, _posteriorCoef2[timestep]));
        // model_var_values in [-1, 1] interpolates log(beta_t) and the clipped posterior log-variance.
        var fraction = _engine.TensorMultiplyScalar(_engine.TensorAddScalar(interpolation, NumOps.One), NumOps.FromDouble(0.5));
        var logVariance = _engine.TensorAddScalar(
            Scale(fraction, _logBetas[timestep] - _posteriorLogVarianceClipped[timestep]),
            NumOps.FromDouble(_posteriorLogVarianceClipped[timestep]));
        return (mean, logVariance);
    }

    /// <summary>
    /// The segmentation of <paramref name="image"/> <c>[B, image channels, H, W]</c>: <paramref name="ensemble"/> reverse
    /// runs from independent noise, fused as the repository's <c>staple</c> does and clamped to [0, 1].
    /// </summary>
    internal Tensor<T> Segment(Tensor<T> image, int ensemble, Random random)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (ensemble <= 0) throw new ArgumentOutOfRangeException(nameof(ensemble));
        if (random is null) throw new ArgumentNullException(nameof(random));
        var shape = new[] { image.Shape[0], MaskChannels, image.Shape[2], image.Shape[3] };
        // The highway reads only the image, which every step and ensemble member shares.
        var anchor = Network.Anchor(image);
        Tensor<T>? sum = null;
        for (int e = 0; e < ensemble; e++)
        {
            BuildCancellation.ThrowIfRequested();
            var mask = Gaussian(shape, random);
            for (int t = Steps - 1; t >= 0; t--)
            {
                BuildCancellation.ThrowIfRequested();
                var (mean, logVariance) = Posterior(_engine.TensorConcatenate(new[] { image, mask }, 1), t, anchor);
                mask = t == 0
                    ? mean
                    : _engine.TensorAdd(mean, _engine.TensorMultiply(
                        _engine.TensorExp(_engine.TensorMultiplyScalar(logVariance, NumOps.FromDouble(0.5))), Gaussian(shape, random)));
            }
            sum = sum is null ? mask : _engine.TensorAdd(sum, mask);
        }
        var average = _engine.TensorMultiplyScalar(sum ?? new Tensor<T>(shape), NumOps.FromDouble(1.0 / ensemble));
        return _engine.TensorClamp(_engine.TensorMultiply(average, average), NumOps.Zero, NumOps.One);
    }

    /// <summary>
    /// One training step's data: [image, noised mask] <c>x_t</c>, the timestep embedding, the noise, the binary mask
    /// and the per-sample schedule coefficients, in the order <see cref="Loss"/> reads them.
    /// </summary>
    /// <param name="image">The images <c>[B, image channels, H, W]</c>.</param>
    /// <param name="mask">The binary masks <c>[B, mask channels, H, W]</c>.</param>
    /// <param name="timesteps">One timestep per sample.</param>
    /// <param name="noise">The Gaussian noise of the mask channels.</param>
    internal IReadOnlyList<Tensor<T>> TrainingData(Tensor<T> image, Tensor<T> mask, int[] timesteps, Tensor<T> noise)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (timesteps is null) throw new ArgumentNullException(nameof(timesteps));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        int batch = image.Shape[0];
        if (timesteps.Length != batch || timesteps.Any(t => t < 0 || t >= Steps))
            throw new ArgumentException($"Expected {batch} timesteps in [0, {Steps}).", nameof(timesteps));
        var shape = mask.Shape.ToArray();
        var noised = _engine.TensorAdd(
            _engine.TensorMultiply(mask, PerSample(timesteps.Select(t => _sqrtAlphasCumprod[t]).ToArray(), shape)),
            _engine.TensorMultiply(noise, PerSample(timesteps.Select(t => _sqrtOneMinusAlphasCumprod[t]).ToArray(), shape)));
        var coefficients = new double[batch * CoefficientCount];
        for (int b = 0; b < batch; b++)
        {
            int t = timesteps[b];
            var row = new[] { _sqrtRecip[t], _sqrtRecipMinusOne[t], _posteriorCoef1[t], _posteriorCoef2[t],
                _posteriorLogVarianceClipped[t], _logBetas[t], t == 0 ? 1.0 : 0.0 };
            Array.Copy(row, 0, coefficients, b * CoefficientCount, CoefficientCount);
        }
        return new[]
        {
            _engine.TensorConcatenate(new[] { image, noised }, 1),
            Embedding(timesteps),
            noise,
            mask,
            new Tensor<double>(coefficients, new[] { batch, CoefficientCount }).Cast<T>(),
        };
    }

    /// <summary>
    /// The training loss of one step's <see cref="TrainingData"/>: <paramref name="noiseLoss"/> of the predicted noise
    /// (the paper's MSE by default) plus the mean variational bound plus ten times the calibration MSE.
    /// </summary>
    internal Tensor<T> Loss(IReadOnlyList<Tensor<T>> data, ILossFunction<T> noiseLoss)
    {
        if (data is null || data.Count != 5) throw new ArgumentException("Expected the five tensors of TrainingData.", nameof(data));
        if (noiseLoss is null) throw new ArgumentNullException(nameof(noiseLoss));
        var (noise, mask, coefficients) = (data[2], data[3], data[4]);
        var (output, ranHighway) = Network.Forward(data[0], data[1]);
        var calibration = ranHighway ?? throw new InvalidOperationException("The training forward runs the highway, which gives the calibration map.");
        var (eps, interpolation) = Split(output);
        var noisyMask = MaskOf(data[0]);
        var shape = mask.Shape.ToArray();
        int batch = shape[0];
        Tensor<T> Column(int index) => _engine.TensorBroadcastTo(
            _engine.Reshape(_engine.TensorSlice(coefficients, new[] { 0, index }, new[] { batch, 1 }), new[] { batch, 1, 1, 1 }), shape);

        var diffusionLoss = noiseLoss.ComputeTapeLoss(eps, noise);

        // _vb_terms_bpd with the mean frozen: the variance learns from the bound, the mean only from the noise loss.
        var start = _engine.TensorSubtract(_engine.TensorMultiply(Column(0), noisyMask),
            _engine.TensorMultiply(Column(1), _engine.StopGradient(eps)));
        var modelMean = _engine.TensorAdd(_engine.TensorMultiply(Column(2), start), _engine.TensorMultiply(Column(3), noisyMask));
        var trueMean = _engine.TensorAdd(_engine.TensorMultiply(Column(2), mask), _engine.TensorMultiply(Column(3), noisyMask));
        var minLog = Column(4);
        var fraction = _engine.TensorMultiplyScalar(_engine.TensorAddScalar(interpolation, NumOps.One), NumOps.FromDouble(0.5));
        var modelLogVariance = _engine.TensorAdd(_engine.TensorMultiply(fraction, _engine.TensorSubtract(Column(5), minLog)), minLog);

        // normal_kl(true_mean, true_log_variance, model_mean, model_log_variance), in bits per element.
        var meanGap = _engine.TensorSubtract(trueMean, modelMean);
        var kl = _engine.TensorAdd(_engine.TensorSubtract(modelLogVariance, minLog),
            _engine.TensorExp(_engine.TensorSubtract(minLog, modelLogVariance)));
        kl = _engine.TensorAdd(kl, _engine.TensorMultiply(_engine.TensorMultiply(meanGap, meanGap),
            _engine.TensorExp(_engine.TensorNegate(modelLogVariance))));
        kl = _engine.TensorMultiplyScalar(_engine.TensorAddScalar(kl, NumOps.FromDouble(-1.0)), NumOps.FromDouble(0.5 / Math.Log(2.0)));

        // -discretized_gaussian_log_likelihood(mask, model_mean, 0.5 · model_log_variance): the mask is 0 or 1, so a
        // 1 takes the upper tail and a 0 the bin of width 2 / 255.
        var inverseScale = _engine.TensorExp(_engine.TensorMultiplyScalar(modelLogVariance, NumOps.FromDouble(-0.5)));
        var centered = _engine.TensorSubtract(mask, modelMean);
        var cdfPlus = ApproximateNormalCdf(_engine.TensorMultiply(inverseScale, _engine.TensorAddScalar(centered, NumOps.FromDouble(1.0 / 255.0))));
        var cdfMinus = ApproximateNormalCdf(_engine.TensorMultiply(inverseScale, _engine.TensorAddScalar(centered, NumOps.FromDouble(-1.0 / 255.0))));
        var floor = NumOps.FromDouble(1e-12);
        var upperTail = _engine.TensorLog(_engine.TensorClamp(
            _engine.TensorAddScalar(_engine.TensorNegate(cdfMinus), NumOps.One), floor, NumOps.FromDouble(2.0)));
        var bin = _engine.TensorLog(_engine.TensorClamp(_engine.TensorSubtract(cdfPlus, cdfMinus), floor, NumOps.FromDouble(2.0)));
        var logProbability = _engine.TensorAdd(_engine.TensorMultiply(mask, upperTail),
            _engine.TensorMultiply(_engine.TensorAddScalar(_engine.TensorNegate(mask), NumOps.One), bin));
        var decoderNll = _engine.TensorMultiplyScalar(logProbability, NumOps.FromDouble(-1.0 / Math.Log(2.0)));

        // th.where(t == 0, decoder_nll, kl), averaged per sample and then over the batch.
        var atZero = Column(6);
        var bound = _engine.TensorAdd(_engine.TensorMultiply(atZero, decoderNll),
            _engine.TensorMultiply(_engine.TensorAddScalar(_engine.TensorNegate(atZero), NumOps.One), kl));
        var variationalBound = _engine.ReduceMean(bound, new[] { 0, 1, 2, 3 }, keepDims: false);

        var calibrationGap = _engine.TensorSubtract(mask, calibration);
        var calibrationLoss = _engine.ReduceMean(_engine.TensorMultiply(calibrationGap, calibrationGap), new[] { 0, 1, 2, 3 }, keepDims: false);

        var total = _engine.TensorAdd(_engine.Reshape(diffusionLoss, new[] { 1 }), _engine.Reshape(variationalBound, new[] { 1 }));
        return _engine.TensorAdd(total, _engine.Reshape(_engine.TensorMultiplyScalar(calibrationLoss, NumOps.FromDouble(10.0)), new[] { 1 }));
    }

    /// <summary>
    /// The training objective over a fixed quadrature: <paramref name="points"/> evenly spaced timesteps, each with noise
    /// drawn from a fixed seed, averaged. Two calls with the same parameters return the same value.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One scalar loss read per sampled timestep (eight by default), not per element.")]
    internal double DeterministicObjective(Tensor<T> image, Tensor<T> mask, ILossFunction<T> noiseLoss, int points = 8)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        var random = new Random(20240211);
        double total = 0;
        int batch = image.Shape[0];
        for (int k = 0; k < points; k++)
        {
            int t = (int)((k + 0.5) * Steps / points);
            var data = TrainingData(image, mask, Enumerable.Repeat(t, batch).ToArray(), Gaussian(mask.Shape.ToArray(), random));
            total += NumOps.ToDouble(Loss(data, noiseLoss).ToArray()[0]);
        }
        return total / points;
    }

    /// <summary>Standard normal noise of the given shape.</summary>
    internal static Tensor<T> Gaussian(int[] shape, Random random)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++)
        {
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            values[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
        return new Tensor<double>(values, shape).Cast<T>();
    }

    // approx_standard_normal_cdf: 0.5 (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))). The official MedSegDiff code (MIT) trains
    // with this approximation, so the exact distribution would give a different loss.
    private Tensor<T> ApproximateNormalCdf(Tensor<T> x)
    {
        var cubic = _engine.TensorMultiply(_engine.TensorMultiply(x, x), x);
        var inner = _engine.TensorAdd(x, _engine.TensorMultiplyScalar(cubic, NumOps.FromDouble(0.044715)));
        var tanh = _engine.TensorTanh(_engine.TensorMultiplyScalar(inner, NumOps.FromDouble(Math.Sqrt(2.0 / Math.PI))));
        return _engine.TensorMultiplyScalar(_engine.TensorAddScalar(tanh, NumOps.One), NumOps.FromDouble(0.5));
    }

    private (Tensor<T> Noise, Tensor<T> Interpolation) Split(Tensor<T> output)
    {
        int batch = output.Shape[0], k = MaskChannels, h = output.Shape[2], w = output.Shape[3];
        return (_engine.TensorSlice(output, new[] { 0, 0, 0, 0 }, new[] { batch, k, h, w }),
            _engine.TensorSlice(output, new[] { 0, k, 0, 0 }, new[] { batch, k, h, w }));
    }

    private Tensor<T> MaskOf(Tensor<T> input)
        => _engine.TensorSlice(input, new[] { 0, ImageChannels, 0, 0 }, new[] { input.Shape[0], MaskChannels, input.Shape[2], input.Shape[3] });

    private Tensor<T> Scale(Tensor<T> x, double factor) => _engine.TensorMultiplyScalar(x, NumOps.FromDouble(factor));

    private Tensor<T> PerSample(double[] values, int[] shape)
        => _engine.TensorBroadcastTo(new Tensor<double>(values, new[] { values.Length, 1, 1, 1 }).Cast<T>(), shape);
}

/// <summary>The MedSegDiff-V2 settings both option classes carry.</summary>
internal interface IMedSegDiffV2Settings
{
    int ModelChannels { get; }

    int[]? ChannelMultipliers { get; }

    int ResBlocksPerLevel { get; }

    int[] AttentionResolutions { get; }

    int AttentionHeads { get; }

    bool UseScaleShiftNorm { get; }

    int DiffusionSteps { get; }

    int EnsembleSize { get; }
}

/// <summary>Validation and network configuration from <see cref="IMedSegDiffV2Settings"/>.</summary>
internal static class MedSegDiffV2Settings
{
    /// <summary>Throws when a setting cannot build the network or run the diffusion.</summary>
    internal static void Validate(IMedSegDiffV2Settings settings, string owner)
    {
        if (settings is null) throw new ArgumentNullException(nameof(settings));
        if (settings.ModelChannels <= 0 || settings.ModelChannels % 32 != 0)
            throw new ArgumentException($"{owner}.ModelChannels must be a positive multiple of 32 (GroupNorm's 32 groups); got {settings.ModelChannels}.", "options");
        if (settings.ChannelMultipliers is { } multipliers && (multipliers.Length == 0 || multipliers[0] != 1 || multipliers.Any(m => m <= 0)))
            throw new ArgumentException($"{owner}.ChannelMultipliers must be positive and start at 1.", "options");
        if (settings.ResBlocksPerLevel <= 0)
            throw new ArgumentException($"{owner}.ResBlocksPerLevel must be positive; got {settings.ResBlocksPerLevel}.", "options");
        if (settings.AttentionResolutions is null || settings.AttentionResolutions.Any(r => r <= 0))
            throw new ArgumentException($"{owner}.AttentionResolutions must be a list of positive sides.", "options");
        if (settings.AttentionHeads <= 0)
            throw new ArgumentException($"{owner}.AttentionHeads must be positive; got {settings.AttentionHeads}.", "options");
        if (settings.DiffusionSteps < MedSegDiffV2Diffusion<double>.MinimumSteps)
            throw new ArgumentException($"{owner}.DiffusionSteps must be at least {MedSegDiffV2Diffusion<double>.MinimumSteps} (the linear schedule's last beta is 20 / steps, which must stay below 1); got {settings.DiffusionSteps}.", "options");
        if (settings.EnsembleSize <= 0)
            throw new ArgumentException($"{owner}.EnsembleSize must be positive; got {settings.EnsembleSize}.", "options");
    }

    /// <summary>The repository's <c>create_model</c> choices for an input of height <paramref name="height"/>.</summary>
    internal static MedSegDiffV2Configuration Configuration(IMedSegDiffV2Settings settings, int imageChannels, int maskChannels,
        int height, double dropout)
    {
        if (settings is null) throw new ArgumentNullException(nameof(settings));
        var multipliers = settings.ChannelMultipliers ?? (height >= 256 ? new[] { 1, 1, 2, 2, 4, 4 }
            : height >= 128 ? new[] { 1, 1, 2, 3, 4 } : new[] { 1, 2, 3, 4 });
        var configuration = new MedSegDiffV2Configuration
        {
            ImageChannels = imageChannels,
            MaskChannels = maskChannels,
            ModelChannels = settings.ModelChannels,
            ChannelMultipliers = (int[])multipliers.Clone(),
            ResBlocks = settings.ResBlocksPerLevel,
            Heads = settings.AttentionHeads,
            UseScaleShiftNorm = settings.UseScaleShiftNorm,
            Dropout = dropout,
        };
        // attention_ds = image_size // res, on the side the network sees: inputs are zero-padded to the divisor.
        int divisor = configuration.Divisor, side = (Math.Max(height, 1) + divisor - 1) / divisor * divisor;
        return configuration with { AttentionRates = settings.AttentionResolutions.Where(r => r <= side).Select(r => side / r).ToArray() };
    }
}

/// <summary>What <c>MedSegDiffV2</c> and <c>MedSegDiffV2Segmentation</c> share: input handling, sampling and training data.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class MedSegDiffV2Runtime<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The fused segmentation <c>[(B,) mask channels, H, W]</c> of images <c>[(B,) C, H, W]</c>: sides zero-padded at the
    /// end to the network's divisor, the diffusion sampled under no gradient with a generator seeded by
    /// <paramref name="seed"/>, the padding cropped.
    /// </summary>
    internal static Tensor<T> Segment(IEngine engine, MedSegDiffV2Diffusion<T> diffusion, Tensor<T> input, int ensemble, int seed)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return MedicalUNetIO<T>.RunBatched(input, 2, batch =>
        {
            int height = batch.Shape[2], width = batch.Shape[3];
            var padded = PadEnd(engine, batch, diffusion.Network.Configuration.Divisor);
            Tensor<T> output;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                output = diffusion.Segment(padded, ensemble, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
            return ReferenceEquals(padded, batch)
                ? output
                : engine.TensorSlice(output, new int[4], new[] { output.Shape[0], output.Shape[1], height, width });
        });
    }

    /// <summary>
    /// The images and binary masks of a training pair, batched and zero-padded: a one-channel model reads every
    /// non-zero target pixel as foreground (the repository's <c>mask &gt; 0</c>); a multi-channel model takes one-hot or
    /// probability masks (foreground above 0.5) or class-index maps.
    /// </summary>
    internal static (Tensor<T> Image, Tensor<T> Mask) TrainingPair(IEngine engine, MedSegDiffV2Configuration configuration,
        Tensor<T> input, Tensor<T> target)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (input.Rank == 3)
        {
            input = engine.Reshape(input, new[] { 1 }.Concat(input.Shape.ToArray()).ToArray());
            target = engine.Reshape(target, new[] { 1 }.Concat(target.Shape.ToArray()).ToArray());
        }
        if (input.Rank != 4 || input.Shape[1] != configuration.ImageChannels)
            throw new ArgumentException($"Expected images [(B,) {configuration.ImageChannels}, H, W], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0], height = input.Shape[2], width = input.Shape[3], k = configuration.MaskChannels;
        var shape = target.Shape.ToArray();
        bool channels = shape.Length == 4 && shape[0] == batch && shape[1] == k && shape[2] == height && shape[3] == width;
        bool labels = (shape.Length == 3 && shape[0] == batch && shape[1] == height && shape[2] == width)
            || (shape.Length == 4 && shape[0] == batch && shape[1] == 1 && shape[2] == height && shape[3] == width);
        if (!channels && !labels)
            throw new ArgumentException(
                $"Expected masks [B, {k}, {height}, {width}] or class maps [B, ({1},) {height}, {width}], got [{string.Join(", ", shape)}].", nameof(target));

        var values = target.Contiguous().Cast<double>().ToArray();
        int plane = height * width;
        var mask = new double[batch * k * plane];
        if (channels)
        {
            double threshold = k == 1 ? 0.0 : 0.5;
            for (int i = 0; i < mask.Length; i++) mask[i] = values[i] > threshold ? 1.0 : 0.0;
        }
        else
        {
            for (int b = 0; b < batch; b++)
                for (int p = 0; p < plane; p++)
                {
                    double v = values[b * plane + p];
                    if (k == 1)
                    {
                        mask[b * plane + p] = v > 0 ? 1.0 : 0.0;
                        continue;
                    }
                    // A class-index map names one of the k classes at every pixel; anything else is not a label.
                    if (double.IsNaN(v) || v != Math.Floor(v) || v < 0 || v >= k)
                        throw new ArgumentException(
                            $"Class-index masks must hold integer labels in [0, {k}); found {v.ToString(System.Globalization.CultureInfo.InvariantCulture)}.", nameof(target));
                    mask[(b * k + (int)v) * plane + p] = 1.0;
                }
        }
        var maskTensor = new Tensor<double>(mask, new[] { batch, k, height, width }).Cast<T>();
        return (PadEnd(engine, input, configuration.Divisor), PadEnd(engine, maskTensor, configuration.Divisor));
    }

    /// <summary>A slice's result: one channel is the foreground probability (foreground where it exceeds 0.5); several
    /// are per-class maps labelled by their largest. The native sampler already returns probabilities; an ONNX export
    /// returns logits (<paramref name="logits"/>), which take the sigmoid (one channel) or the softmax over classes.</summary>
    internal static MedicalSegmentationResult<T> SliceResult(IEngine engine, Tensor<T> output, bool logits)
    {
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (output.Rank == 4 && output.Shape[0] == 1)
            output = engine.Reshape(output, output.Shape.ToArray().Skip(1).ToArray());
        int classes = output.Shape[0];
        if (logits)
            output = classes == 1 ? engine.Sigmoid(output) : engine.Softmax(output, 0);
        var spatial = output.Shape.ToArray().Skip(1).ToArray();
        // One channel is the foreground probability p; the result lists background (1 - p) and foreground.
        var probabilities = classes == 1
            ? engine.TensorConcatenate(new[] { engine.TensorAddScalar(engine.TensorNegate(output), NumOps.One), output }, 0)
            : output;
        var labels = engine.Reshape(CvTensorOps<T>.IndicesAsValues(engine.TensorArgMax(probabilities, 0), probabilities.Shape[0]), spatial);
        return new MedicalSegmentationResult<T>
        {
            Labels = labels,
            Probabilities = probabilities,
            Structures = Common.SegmentationStructureStatistics.Summarize(labels, probabilities),
        };
    }

    // Zero-pads [B, C, H, W] at the end of both sides to multiples of `divisor`.
    private static Tensor<T> PadEnd(IEngine engine, Tensor<T> x, int divisor)
    {
        for (int axis = 2; axis < 4; axis++)
        {
            int have = x.Shape[axis], target = (have + divisor - 1) / divisor * divisor;
            if (have == target) continue;
            var zeros = x.Shape.ToArray();
            zeros[axis] = target - have;
            x = engine.TensorConcatenate(new[] { x, new Tensor<T>(zeros) }, axis);
        }
        return x;
    }
}
