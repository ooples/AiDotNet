using System;
using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>An adapted model that predicts a Gaussian for every target: its mean and standard deviation.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input type.</typeparam>
internal interface IPredictiveDistributionModel<T, TInput>
{
    /// <summary>The predictive mean and standard deviation for each input row, each <c>[rows, targetWidth]</c>.</summary>
    (Tensor<T> Mean, Tensor<T> Std) PredictDistribution(TInput input);
}

/// <summary>How a neural process turns the context set into each target's representation.</summary>
internal enum NeuralProcessPath
{
    /// <summary>One representation per context pair, averaged or read by cross-attention (CNP, NP, ANP, TE-TNP).</summary>
    PerExample,

    /// <summary>A transformer over context and target tokens, in which every token attends to the context only (TNP-D).</summary>
    Transformer,

    /// <summary>A few learned latent vectors read the context, and the targets read those vectors (LBANP).</summary>
    LatentBottleneck,

    /// <summary>The context is encoded relative to each target, by the differences of their inputs (RCNP).</summary>
    Relational
}

/// <summary>The architecture of a neural process head: which of the family's branches it has and how it is trained.</summary>
internal readonly struct NeuralProcessSpec
{
    /// <summary>Creates a specification.</summary>
    /// <param name="representation">The width R of the deterministic path and of every hidden layer.</param>
    /// <param name="latent">The width L of the global latent variable; 0 for a deterministic (conditional) process.</param>
    /// <param name="attentionHeads">
    /// Heads of the deterministic path's cross-attention, 0 for mean pooling; for a transformer or a latent bottleneck
    /// the heads of every layer, at least 1.
    /// </param>
    /// <param name="relativeBands">Frequency bands of the relative-position self-attention over the context; 0 for none.</param>
    /// <param name="relativeHeads">Heads of the relative-position self-attention.</param>
    /// <param name="klWeight">The weight of the KL term of the latent ELBO.</param>
    /// <param name="trainingSamples">Posterior draws per task in the training objective.</param>
    /// <param name="predictiveSamples">Prior draws the predictive distribution is averaged over.</param>
    /// <param name="equivarianceWeight">The weight of the norm-spread penalty on the refined context representations.</param>
    /// <param name="path">How the context set becomes each target's representation.</param>
    /// <param name="layers">Transformer layers of <see cref="NeuralProcessPath.Transformer"/>, or blocks of <see cref="NeuralProcessPath.LatentBottleneck"/>.</param>
    /// <param name="bottleneck">The number of latent vectors of <see cref="NeuralProcessPath.LatentBottleneck"/>.</param>
    internal NeuralProcessSpec(
        int representation,
        int latent = 0,
        int attentionHeads = 0,
        int relativeBands = 0,
        int relativeHeads = 1,
        double klWeight = 1.0,
        int trainingSamples = 1,
        int predictiveSamples = 1,
        double equivarianceWeight = 0.0,
        NeuralProcessPath path = NeuralProcessPath.PerExample,
        int layers = 0,
        int bottleneck = 0)
    {
        if (representation <= 0) throw new ArgumentOutOfRangeException(nameof(representation), "The representation width must be positive.");
        if (latent < 0) throw new ArgumentOutOfRangeException(nameof(latent), "The latent width must not be negative.");
        if (double.IsNaN(klWeight) || double.IsInfinity(klWeight) || klWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(klWeight), "The KL weight must be finite and not negative.");
        if (double.IsNaN(equivarianceWeight) || double.IsInfinity(equivarianceWeight) || equivarianceWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(equivarianceWeight), "The regularizer weight must be finite and not negative.");
        bool layered = path is NeuralProcessPath.Transformer or NeuralProcessPath.LatentBottleneck;
        if (layered && (attentionHeads <= 0 || layers <= 0))
            throw new ArgumentOutOfRangeException(nameof(layers), "A transformer neural process needs at least one layer and one head.");
        if (path == NeuralProcessPath.LatentBottleneck && bottleneck <= 0)
            throw new ArgumentOutOfRangeException(nameof(bottleneck), "A latent bottleneck needs at least one latent vector.");
        if (path != NeuralProcessPath.PerExample && relativeBands > 0)
            throw new ArgumentException("Relative positions refine per-example representations only.", nameof(relativeBands));
        Representation = representation;
        Latent = latent;
        AttentionHeads = Math.Max(0, attentionHeads);
        RelativeBands = Math.Max(0, relativeBands);
        RelativeHeads = Math.Max(1, relativeHeads);
        KLWeight = klWeight;
        TrainingSamples = Math.Max(1, trainingSamples);
        PredictiveSamples = Math.Max(1, predictiveSamples);
        EquivarianceWeight = equivarianceWeight;
        Path = path;
        Layers = Math.Max(0, layers);
        Bottleneck = Math.Max(0, bottleneck);
    }

    internal int Representation { get; }

    internal int Latent { get; }

    internal int AttentionHeads { get; }

    internal int RelativeBands { get; }

    internal int RelativeHeads { get; }

    internal double KLWeight { get; }

    internal int TrainingSamples { get; }

    internal int PredictiveSamples { get; }

    internal double EquivarianceWeight { get; }

    internal NeuralProcessPath Path { get; }

    internal int Layers { get; }

    internal int Bottleneck { get; }
}

/// <summary>
/// The neural process family's head over embeddings (Garnelo et al. 2018a, 2018b; Kim et al. 2019; Ashman et al.
/// 2024), shared by meta-training and the adapted model. Context pairs <c>[z_i, y_i]</c> are encoded by an MLP into
/// <c>r_i</c>; optionally refined by relative-position self-attention; turned into a per-target representation by
/// mean pooling or by cross-attention from the target embeddings; and, with a latent path, joined by a global latent
/// <c>z ~ N(mu(s), sigma(s)^2)</c> of the pooled latent encoding <c>s</c>. A nonlinear decoder maps
/// <c>[z_t, r_t, latent]</c> to a Gaussian mean and standard deviation for every target. The other
/// <see cref="NeuralProcessPath"/>s replace the path from the context to <c>r_t</c>, and their decoder reads <c>r_t</c>
/// without <c>z_t</c>, which <c>r_t</c> holds already.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// Encoder-side parameters (encoder MLP, attention projections, relative-position weights, latent encoder) form one
/// flat vector and the decoder MLP another; both are cut into blocks with tape-recorded slices, so gradients reach
/// every block.
/// </remarks>
internal sealed class NeuralProcessHead<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly HeadLayout _encoderLayout = new HeadLayout();
    private readonly HeadLayout _decoderLayout = new HeadLayout();
    private readonly int _crossQuery = -1;
    private readonly int _relative = -1;
    private readonly int _latentEncoder = -1;
    private readonly int _latentOut = -1;
    private readonly int[] _layers = Array.Empty<int>();
    private readonly int _bottleneck = -1;
    private readonly int _queryEncoder = -1;
    private readonly int _bottleneckNorm = -1;

    /// <summary>
    /// Builds the head for embedding width <paramref name="inputWidth"/> and target width <paramref name="outputWidth"/>.
    /// With a <paramref name="classLoss"/> the targets are one-hot labels of <paramref name="outputWidth"/> classes and
    /// the decoder emits one logit per class (Garnelo et al. 2018a, classification), trained with that loss.
    /// </summary>
    internal NeuralProcessHead(int inputWidth, int outputWidth, NeuralProcessSpec spec, ILossFunction<T>? classLoss = null)
    {
        if (inputWidth <= 0) throw new ArgumentOutOfRangeException(nameof(inputWidth), "The embedding width must be positive.");
        if (outputWidth <= 0) throw new ArgumentOutOfRangeException(nameof(outputWidth), "The target width must be positive.");
        InputWidth = inputWidth;
        OutputWidth = outputWidth;
        Spec = spec;
        ClassLoss = classLoss;
        int r = spec.Representation;
        HeadOps<T>.AddMlp(_encoderLayout, inputWidth + outputWidth, r, r, hiddenLayers: 1);
        if (spec.Path == NeuralProcessPath.Transformer)
        {
            _layers = new int[spec.Layers];
            for (int l = 0; l < _layers.Length; l++) _layers[l] = HeadOps<T>.AddTransformerLayer(_encoderLayout, r, spec.AttentionHeads);
        }
        else if (spec.Path == NeuralProcessPath.LatentBottleneck)
        {
            _bottleneck = _encoderLayout.Add(spec.Bottleneck, r, HeadInit.Normal);
            _queryEncoder = HeadOps<T>.AddMlp(_encoderLayout, inputWidth, r, r, hiddenLayers: 1);
            _layers = new int[spec.Layers * LayersPerBottleneckBlock];
            for (int l = 0; l < _layers.Length; l++)
                _layers[l] = HeadOps<T>.AddTransformerLayer(_encoderLayout, r, spec.AttentionHeads, contextNorm: l % LayersPerBottleneckBlock != 1);
            _bottleneckNorm = _encoderLayout.LayerNorm(r);
        }
        else if (spec.Path == NeuralProcessPath.PerExample && spec.AttentionHeads > 0)
        {
            _crossQuery = _encoderLayout.Add(inputWidth, r);
            _encoderLayout.Add(inputWidth, r);
        }

        if (spec.RelativeBands > 0)
            _relative = _encoderLayout.Add(1 + 2 * spec.RelativeBands, Math.Min(spec.RelativeHeads, r));

        if (spec.Latent > 0)
        {
            _latentEncoder = HeadOps<T>.AddMlp(_encoderLayout, inputWidth + outputWidth, r, r, hiddenLayers: 1);
            _latentOut = _encoderLayout.Linear(r, 2 * spec.Latent);
        }

        HeadOps<T>.AddMlp(_decoderLayout, (DecodesTarget ? inputWidth : 0) + r + spec.Latent, r, classLoss is null ? 2 * outputWidth : outputWidth, hiddenLayers: 1);
    }

    /// <summary>The latents read the context, attend to each other, and the targets read the latents: three layers a block.</summary>
    private const int LayersPerBottleneckBlock = 3;

    /// <summary>Whether the decoder reads the target's embedding next to its representation.</summary>
    private bool DecodesTarget => Spec.Path == NeuralProcessPath.PerExample;

    /// <summary>The loss of the class logits, or null for a regression head (a Gaussian per target).</summary>
    internal ILossFunction<T>? ClassLoss { get; }

    /// <summary>The number of classes, or 0 for a regression head.</summary>
    internal int Classes => ClassLoss is null ? 0 : OutputWidth;

    /// <summary>The embedding width.</summary>
    internal int InputWidth { get; }

    /// <summary>The target width.</summary>
    internal int OutputWidth { get; }

    /// <summary>The architecture.</summary>
    internal NeuralProcessSpec Spec { get; }

    /// <summary>
    /// Where the relative-position weights <c>[1 + 2 bands, heads]</c> sit in the encoder-side vector, or null when
    /// the head has no relative-position attention.
    /// </summary>
    internal (int Offset, int Length)? RelativeWeights => _relative < 0 ? null : _encoderLayout.Range(_relative);

    /// <summary>The number of encoder-side parameters.</summary>
    internal int EncoderLength => _encoderLayout.Length;

    /// <summary>The number of decoder parameters.</summary>
    internal int DecoderLength => _decoderLayout.Length;

    /// <summary>Fresh encoder-side parameters (Glorot weights, zero biases).</summary>
    internal Vector<T> InitializeEncoder(Random random) => _encoderLayout.Initialize<T>(random);

    /// <summary>Fresh decoder parameters (Glorot weights, zero biases).</summary>
    internal Vector<T> InitializeDecoder(Random random) => _decoderLayout.Initialize<T>(random);

    /// <summary>
    /// The training objective of one task, a one-element tensor: the targets' Gaussian negative log-likelihood summed
    /// over target dimensions and averaged over targets. With a latent path it is the negative ELBO
    /// <c>mean_k NLL(y_T | z_k) + KLWeight KL(q(z | C, T) || q(z | C)) / |T|</c> with
    /// <c>z_k = mu_q + sigma_q eps_k</c> for the rows of <paramref name="epsilons"/>. A positive
    /// <see cref="NeuralProcessSpec.EquivarianceWeight"/> adds that multiple of the norm-spread penalty.
    /// </summary>
    internal Tensor<T> Loss(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T> targetY,
        Tensor<T>? epsilons, Tensor<T>? positions)
    {
        var engine = Engine;
        var e = _encoderLayout.Split(encoder);
        var dp = _decoderLayout.Split(decoder);
        int m = targetZ.Shape[0];
        var (perTarget, encoded) = Represent(e, contextZ, contextY, targetZ, positions);
        Tensor<T> loss;
        if (Spec.Latent == 0)
        {
            var (mean, std) = Decode(dp, targetZ, perTarget, null);
            loss = TargetLoss(mean, std, targetY);
        }
        else
        {
            var eps = epsilons ?? throw new ArgumentNullException(nameof(epsilons), "A latent neural process needs posterior noise.");
            var (priorMean, priorStd) = Latent(e, contextZ, contextY);
            var (postMean, postStd) = Latent(e,
                engine.TensorConcatenate(new[] { contextZ, targetZ }, 0), engine.TensorConcatenate(new[] { contextY, targetY }, 0));
            int samples = eps.Shape[0];
            Tensor<T>? total = null;
            for (int k = 0; k < samples; k++)
            {
                var noise = engine.TensorSlice(eps, new[] { k, 0 }, new[] { 1, Spec.Latent });
                var z = engine.TensorAdd(postMean, engine.TensorMultiply(postStd, noise));
                var (mean, std) = Decode(dp, targetZ, perTarget, z);
                var nll = TargetLoss(mean, std, targetY);
                total = total is null ? nll : engine.TensorAdd(total, nll);
            }

            var reconstruction = engine.TensorMultiplyScalar(
                total ?? throw new ArgumentException("At least one posterior draw is needed.", nameof(epsilons)),
                Ops.FromDouble(1.0 / samples));
            var kl = GaussianKL(postMean, postStd, priorMean, priorStd);
            loss = engine.TensorAdd(reconstruction, engine.TensorMultiplyScalar(kl, Ops.FromDouble(Spec.KLWeight / m)));
        }

        if (Spec.EquivarianceWeight > 0 && _relative >= 0)
            loss = engine.TensorAdd(loss, engine.TensorMultiplyScalar(NormSpread(encoded), Ops.FromDouble(Spec.EquivarianceWeight)));
        return loss;
    }

    /// <summary>
    /// The predictive mean and standard deviation for the targets, each <c>[m, dy]</c>. With a latent path the
    /// predictive is the mixture over the prior draws <c>z_k = mu_p + sigma_p eps_k</c>: its mean is the average of
    /// the draws' means and its variance the average of their variances plus the (centered) variance of their means.
    /// </summary>
    internal (Tensor<T> Mean, Tensor<T> Std) Predict(
        Tensor<T> encoder, Tensor<T> decoder, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ,
        Tensor<T>? epsilons, Tensor<T>? positions)
    {
        var engine = Engine;
        var e = _encoderLayout.Split(encoder);
        var dp = _decoderLayout.Split(decoder);
        var (perTarget, _) = Represent(e, contextZ, contextY, targetZ, positions);
        if (Spec.Latent == 0)
        {
            var (logitsOrMean, std) = Decode(dp, targetZ, perTarget, null);
            return (logitsOrMean, std ?? NeuralProcessClasses<T>.NoSpread(logitsOrMean));
        }

        var eps = epsilons ?? throw new ArgumentNullException(nameof(epsilons), "A latent neural process needs prior noise.");
        var (priorMean, priorStd) = Latent(e, contextZ, contextY);
        int samples = eps.Shape[0];
        var means = new Tensor<T>[samples];
        var variances = new Tensor<T>[samples];
        for (int k = 0; k < samples; k++)
        {
            var noise = engine.TensorSlice(eps, new[] { k, 0 }, new[] { 1, Spec.Latent });
            var (mean, std) = Decode(dp, targetZ, perTarget, engine.TensorAdd(priorMean, engine.TensorMultiply(priorStd, noise)));
            means[k] = mean;
            variances[k] = std is null ? NeuralProcessClasses<T>.NoSpread(mean) : engine.TensorMultiply(std, std);
        }

        if (samples == 0) throw new ArgumentException("At least one prior draw is needed.", nameof(epsilons));
        if (ClassLoss is not null) return NeuralProcessClasses<T>.Mixture(means);
        var scale = Ops.FromDouble(1.0 / samples);
        var predictiveMean = engine.TensorMultiplyScalar(Sum(means), scale);
        var spread = new Tensor<T>[samples];
        for (int k = 0; k < samples; k++)
        {
            var gap = engine.TensorSubtract(means[k], predictiveMean);
            spread[k] = engine.TensorMultiply(gap, gap);
        }

        var variance = engine.TensorMultiplyScalar(engine.TensorAdd(Sum(variances), Sum(spread)), scale);
        return (predictiveMean, engine.TensorSqrt(engine.TensorClampMin(variance, Ops.FromDouble(1e-30))));
    }

    /// <summary>Each target's representation <c>[m, R]</c> and the context representations it was read from.</summary>
    private (Tensor<T> PerTarget, Tensor<T> Encoded) Represent(
        Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ, Tensor<T>? positions)
    {
        switch (Spec.Path)
        {
            case NeuralProcessPath.PerExample:
                var encoded = Encode(e, contextZ, contextY, positions);
                return (TargetRepresentation(e, contextZ, encoded, targetZ), encoded);
            case NeuralProcessPath.Transformer:
                return Transform(e, contextZ, contextY, targetZ);
            case NeuralProcessPath.LatentBottleneck:
                return ReadThroughLatents(e, contextZ, contextY, targetZ);
            case NeuralProcessPath.Relational:
                var relations = Relations(e, contextZ, contextY, targetZ);
                return (relations, relations);
            default:
                throw new InvalidOperationException($"Unknown neural process path '{Spec.Path}'.");
        }
    }

    /// <summary>
    /// The transformer neural process with a diagonal predictive (Nguyen and Grover 2022, section 4.2): in every layer all
    /// tokens attend to the context tokens, so a target reads the context and never another target, and nothing depends
    /// on the order of the context. Tokens are <c>MLP([z_i, y_i])</c> and, by the same MLP, <c>MLP([z_t, 0])</c>.
    /// </summary>
    private (Tensor<T> PerTarget, Tensor<T> Encoded) Transform(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        var context = Encode(e, contextZ, contextY, null);
        var targets = Encode(e, targetZ, new Tensor<T>(new[] { targetZ.Shape[0], OutputWidth }), null);
        foreach (int first in _layers)
        {
            targets = HeadOps<T>.TransformerLayer(targets, context, e, first, Spec.AttentionHeads);
            context = HeadOps<T>.TransformerLayer(context, null, e, first, Spec.AttentionHeads);
        }

        return (targets, context);
    }

    /// <summary>
    /// The latent bottleneck (Feng et al. 2023, section 3.2): <c>LEMB_i = SelfAttention(CrossAttention(LEMB_{i-1},
    /// CONTEXT))</c> from learned <c>LEMB_0</c>, and <c>QEMB_i = CrossAttention(QEMB_{i-1}, LEMB_i)</c> from
    /// <c>QEMB_0 = MLP(z_t)</c> for the targets. The norms stand in front of every layer, as in the authors' code.
    /// </summary>
    private (Tensor<T> PerTarget, Tensor<T> Encoded) ReadThroughLatents(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        var context = Encode(e, contextZ, contextY, null);
        var targets = HeadOps<T>.Mlp(targetZ, e, _queryEncoder, hiddenLayers: 1);
        var latents = e[_bottleneck];
        for (int l = 0; l < _layers.Length; l += LayersPerBottleneckBlock)
        {
            latents = HeadOps<T>.PreNormTransformerLayer(latents, context, e, _layers[l], Spec.AttentionHeads);
            latents = HeadOps<T>.PreNormTransformerLayer(latents, null, e, _layers[l + 1], Spec.AttentionHeads);
            targets = HeadOps<T>.PreNormTransformerLayer(targets, latents, e, _layers[l + 2], Spec.AttentionHeads);
        }

        return (HeadOps<T>.LayerNorm(targets, e[_bottleneckNorm], e[_bottleneckNorm + 1]), latents);
    }

    /// <summary>
    /// The simple relational encoding (Huang et al. 2023, the diagonal one): <c>rho_t = sum_i MLP([z_t - z_i, y_i])</c>. It reads the
    /// embeddings through their differences only, so moving all of them by one step changes nothing.
    /// </summary>
    private Tensor<T> Relations(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T> targetZ)
    {
        var engine = Engine;
        int n = contextZ.Shape[0], m = targetZ.Shape[0], d = InputWidth, dy = OutputWidth;
        var pairs = new[] { m, n, d };
        var gaps = engine.TensorSubtract(
            engine.TensorBroadcastTo(engine.Reshape(targetZ, new[] { m, 1, d }), pairs),
            engine.TensorBroadcastTo(engine.Reshape(contextZ, new[] { 1, n, d }), pairs));
        var answers = engine.TensorBroadcastTo(engine.Reshape(contextY, new[] { 1, n, dy }), new[] { m, n, dy });
        var encoded = Encode(e, engine.Reshape(gaps, new[] { m * n, d }), engine.Reshape(answers, new[] { m * n, dy }), null);
        var summed = engine.ReduceSum(engine.Reshape(encoded, new[] { m, n, Spec.Representation }), new[] { 1 }, keepDims: true);
        return engine.Reshape(summed, new[] { m, Spec.Representation });
    }

    /// <summary>
    /// The per-context representations <c>r_i = MLP([z_i, y_i])</c>, refined by relative-position self-attention when
    /// the head has it and <paramref name="positions"/> are known.
    /// </summary>
    private Tensor<T> Encode(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> contextY, Tensor<T>? positions)
    {
        var encoded = HeadOps<T>.Mlp(Engine.TensorConcatenate(new[] { contextZ, contextY }, 1), e, 0, hiddenLayers: 1);
        if (_relative >= 0 && positions is not null)
            encoded = RelativeSelfAttention(encoded, positions, e[_relative], Spec.RelativeBands);
        return encoded;
    }

    /// <summary>
    /// Each target's deterministic representation <c>[m, R]</c>: the mean of the context representations, or - with
    /// cross-attention - multi-head attention from <c>z_t W_q</c> to the keys <c>z_i W_k</c> over the values <c>r_i</c>.
    /// </summary>
    private Tensor<T> TargetRepresentation(Tensor<T>[] e, Tensor<T> contextZ, Tensor<T> encoded, Tensor<T> targetZ)
    {
        var engine = Engine;
        int m = targetZ.Shape[0];
        int r = Spec.Representation;
        if (_crossQuery < 0)
            return engine.TensorBroadcastTo(engine.ReduceMean(encoded, new[] { 0 }, keepDims: true), new[] { m, r });

        var queries = engine.TensorMatMul(targetZ, e[_crossQuery]);
        var keys = engine.TensorMatMul(contextZ, e[_crossQuery + 1]);
        int heads = Math.Min(Spec.AttentionHeads, r);
        if (heads == 1) return HeadOps<T>.Attention(queries, keys, encoded);
        int n = contextZ.Shape[0];
        var parts = new Tensor<T>[heads];
        for (int h = 0; h < heads; h++)
        {
            int start = h * r / heads;
            int width = (h + 1) * r / heads - start;
            parts[h] = HeadOps<T>.Attention(
                engine.TensorSlice(queries, new[] { 0, start }, new[] { m, width }),
                engine.TensorSlice(keys, new[] { 0, start }, new[] { n, width }),
                engine.TensorSlice(encoded, new[] { 0, start }, new[] { n, width }));
        }

        return engine.TensorConcatenate(parts, 1);
    }

    /// <summary>
    /// The global latent distribution of a set: <c>s = mean_i MLP([z_i, y_i])</c>, then <c>[mu, rho] = s W + b</c> and
    /// <c>sigma = 0.1 + 0.9 sigmoid(rho)</c> (Le et al. 2018), each <c>[1, L]</c>.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> Std) Latent(Tensor<T>[] e, Tensor<T> z, Tensor<T> y)
    {
        var engine = Engine;
        var perExample = HeadOps<T>.Mlp(engine.TensorConcatenate(new[] { z, y }, 1), e, _latentEncoder, hiddenLayers: 1);
        var summary = engine.ReduceMean(perExample, new[] { 0 }, keepDims: true);
        var output = HeadOps<T>.Linear(summary, e[_latentOut], e[_latentOut + 1]);
        int l = Spec.Latent;
        var mean = engine.TensorSlice(output, new[] { 0, 0 }, new[] { 1, l });
        var std = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(HeadOps<T>.Sigmoid(engine.TensorSlice(output, new[] { 0, l }, new[] { 1, l })), Ops.FromDouble(0.9)),
            Ops.FromDouble(0.1));
        return (mean, std);
    }

    /// <summary>
    /// The decoder: <c>[mean, rho] = MLP([z_t, r_t, latent])</c> with one ReLU hidden layer, so the context changes how
    /// predictions vary across targets and not only their offset; <c>sigma = 0.1 + 0.9 softplus(rho)</c>.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T>? Std) Decode(Tensor<T>[] dp, Tensor<T> targetZ, Tensor<T> perTarget, Tensor<T>? latent)
    {
        var engine = Engine;
        int m = targetZ.Shape[0];
        int dy = OutputWidth;
        var input = DecodesTarget ? engine.TensorConcatenate(new[] { targetZ, perTarget }, 1) : perTarget;
        if (latent is not null)
            input = engine.TensorConcatenate(new[] { input, engine.TensorBroadcastTo(latent, new[] { m, latent.Shape[1] }) }, 1);
        var output = HeadOps<T>.Mlp(input, dp, 0, hiddenLayers: 1);

        // A classification head's output is the class logits; it has no spread.
        if (ClassLoss is not null) return (output, null);
        var mean = engine.TensorSlice(output, new[] { 0, 0 }, new[] { m, dy });
        var raw = engine.TensorClamp(engine.TensorSlice(output, new[] { 0, dy }, new[] { m, dy }), Ops.FromDouble(-20), Ops.FromDouble(20));
        var softplus = engine.TensorLog(engine.TensorAddScalar(engine.TensorExp(raw), Ops.One));
        var std = engine.TensorAddScalar(engine.TensorMultiplyScalar(softplus, Ops.FromDouble(0.9)), Ops.FromDouble(0.1));
        return (mean, std);
    }

    /// <summary>
    /// The loss of one decoder output: the class loss of the logits for a classification head, otherwise the Gaussian
    /// negative log-likelihood.
    /// </summary>
    private Tensor<T> TargetLoss(Tensor<T> mean, Tensor<T>? std, Tensor<T> targetY)
    {
        if (ClassLoss is not null) return NeuralProcessClasses<T>.Loss(ClassLoss, mean, targetY);
        return NegativeLogLikelihood(
            mean, std ?? throw new InvalidOperationException("A regression head decodes a standard deviation."), targetY);
    }

    /// <summary><c>sum(log sigma + (y - mu)^2 / (2 sigma^2) + log(2 pi) / 2) / m</c>, a one-element tensor.</summary>
    internal static Tensor<T> NegativeLogLikelihood(Tensor<T> mean, Tensor<T> std, Tensor<T> targetY)
    {
        var engine = Engine;
        int m = targetY.Shape[0];
        var error = engine.TensorSubtract(targetY, mean);
        var squared = engine.TensorDivide(engine.TensorMultiply(error, error),
            engine.TensorMultiplyScalar(engine.TensorMultiply(std, std), Ops.FromDouble(2.0)));
        var terms = engine.TensorAddScalar(engine.TensorAdd(engine.TensorLog(std), squared), Ops.FromDouble(0.5 * Math.Log(2.0 * Math.PI)));
        var total = engine.Reshape(engine.ReduceSum(terms, new[] { 0, 1 }, keepDims: true), new[] { 1 });
        return engine.TensorMultiplyScalar(total, Ops.FromDouble(1.0 / Math.Max(m, 1)));
    }

    /// <summary><c>KL(N(mu_q, s_q^2) || N(mu_p, s_p^2)) = sum log(s_p / s_q) + (s_q^2 + (mu_q - mu_p)^2) / (2 s_p^2) - 1/2</c>, one element.</summary>
    internal static Tensor<T> GaussianKL(Tensor<T> meanQ, Tensor<T> stdQ, Tensor<T> meanP, Tensor<T> stdP)
    {
        var engine = Engine;
        var gap = engine.TensorSubtract(meanQ, meanP);
        var terms = engine.TensorAddScalar(engine.TensorAdd(
            engine.TensorSubtract(engine.TensorLog(stdP), engine.TensorLog(stdQ)),
            engine.TensorDivide(engine.TensorAdd(engine.TensorMultiply(stdQ, stdQ), engine.TensorMultiply(gap, gap)),
                engine.TensorMultiplyScalar(engine.TensorMultiply(stdP, stdP), Ops.FromDouble(2.0)))), Ops.FromDouble(-0.5));
        return engine.Reshape(engine.ReduceSum(terms, new[] { 0, 1 }, keepDims: true), new[] { 1 });
    }

    /// <summary>
    /// Relative-position self-attention over the context (Ashman et al. 2024): head <c>h</c> scores
    /// <c>(r_i^h . r_j^h + w_h . [d, sin(2^b pi d), cos(2^b pi d)]_b) / sqrt(width_h + relDim)</c> with
    /// <c>d = x_i - x_j</c>, and <c>out = r + 0.5 concat_h(softmax_j(score_h) r^h)</c>. It depends on the inputs only
    /// through their displacements, so translating every input leaves it unchanged.
    /// </summary>
    internal static Tensor<T> RelativeSelfAttention(Tensor<T> encoded, Tensor<T> positions, Tensor<T> weights, int bands)
    {
        var engine = Engine;
        int n = encoded.Shape[0];
        if (n <= 1) return encoded;
        int dim = encoded.Shape[1];
        int relDim = 1 + 2 * bands;
        int heads = weights.Shape[1];
        var column = engine.TensorBroadcastTo(engine.Reshape(positions, new[] { n, 1 }), new[] { n, n });
        var row = engine.TensorBroadcastTo(engine.Reshape(positions, new[] { 1, n }), new[] { n, n });
        var delta = engine.TensorSubtract(column, row);
        var frequencies = new double[bands];
        for (int b = 0; b < bands; b++) frequencies[b] = Math.PI * Math.Pow(2.0, b);
        var scaled = engine.TensorMultiply(
            engine.TensorBroadcastTo(engine.Reshape(delta, new[] { n, n, 1 }), new[] { n, n, bands }),
            engine.TensorBroadcastTo(new Tensor<double>(frequencies, new[] { 1, 1, bands }).Cast<T>(), new[] { n, n, bands }));
        var waves = engine.Reshape(engine.TensorStack(new[] { engine.TensorSin(scaled), engine.TensorCos(scaled) }, 3), new[] { n, n, 2 * bands });
        var encoding = engine.Reshape(engine.TensorConcatenate(new[] { engine.Reshape(delta, new[] { n, n, 1 }), waves }, 2), new[] { n * n, relDim });
        var relative = engine.TensorMatMul(encoding, weights);
        var headOutputs = new Tensor<T>[heads];
        var inverseRoots = new double[heads];
        for (int h = 0; h < heads; h++)
            inverseRoots[h] = 1.0 / Math.Sqrt((h + 1) * dim / heads - h * dim / heads + relDim);
        var scales = new Tensor<double>(inverseRoots, new[] { heads }).Cast<T>().ToVector().ToArray();
        for (int h = 0; h < heads; h++)
        {
            int start = h * dim / heads;
            int width = (h + 1) * dim / heads - start;
            var scale = scales[h];
            var rh = engine.TensorSlice(encoded, new[] { 0, start }, new[] { n, width });
            var content = engine.TensorMatMul(rh, engine.TensorTranspose(rh));
            var rel = engine.Reshape(engine.TensorSlice(relative, new[] { 0, h }, new[] { n * n, 1 }), new[] { n, n });
            var attention = engine.Softmax(engine.TensorMultiplyScalar(engine.TensorAdd(content, rel), scale), axis: 1);
            headOutputs[h] = engine.TensorMatMul(attention, rh);
        }

        var attended = heads == 1 ? headOutputs[0] : engine.TensorConcatenate(headOutputs, 1);
        return engine.TensorAdd(encoded, engine.TensorMultiplyScalar(attended, Ops.FromDouble(0.5)));
    }

    /// <summary>The variance across the context of each representation's RMS norm, one element.</summary>
    internal static Tensor<T> NormSpread(Tensor<T> encoded)
    {
        var engine = Engine;
        var norms = engine.TensorSqrt(engine.TensorAddScalar(
            engine.ReduceMean(engine.TensorMultiply(encoded, encoded), new[] { 1 }, keepDims: true), Ops.FromDouble(1e-12)));
        var centered = engine.TensorSubtract(norms, engine.TensorBroadcastTo(engine.ReduceMean(norms, new[] { 0 }, keepDims: true), norms.Shape.ToArray()));
        return engine.Reshape(engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 0, 1 }, keepDims: true), new[] { 1 });
    }

    private static Tensor<T> Sum(Tensor<T>[] terms)
    {
        var engine = Engine;
        var total = terms[0];
        for (int i = 1; i < terms.Length; i++) total = engine.TensorAdd(total, terms[i]);
        return total;
    }

    /// <summary>
    /// The position of each of <paramref name="rows"/> examples for relative-position attention: the mean of its input
    /// features. Null when the input is not a matrix or tensor of that many rows.
    /// </summary>
    internal static Tensor<T>? Positions(object? input, int rows)
    {
        Tensor<T> x;
        switch (input)
        {
            case Matrix<T> matrix:
                x = Tensor<T>.FromMatrix(matrix);
                break;
            case Tensor<T> tensor:
                x = tensor;
                break;
            default:
                return null;
        }

        if (x.Shape.Length == 0 || x.Shape[0] != rows || rows == 0) return null;
        var engine = Engine;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var flat = engine.Reshape(x, new[] { rows, x.Length / rows });
            var mean = engine.ReduceMean(flat, new[] { 1 }, keepDims: false);
            return Tensor<T>.FromVector(mean.ToVector().Clone(), new[] { rows });
        }
    }

    /// <summary>
    /// <paramref name="samples"/> rows of <paramref name="latent"/> standard normal draws from <paramref name="seed"/>
    /// (Box-Muller), or null for a deterministic process.
    /// </summary>
    internal static Tensor<T>? Noise(int samples, int latent, int seed)
    {
        if (latent <= 0) return null;
        var random = RandomHelper.CreateSeededRandom(seed);
        var draws = new double[samples * latent];
        for (int i = 0; i < draws.Length; i++)
        {
            double u1 = 1.0 - random.NextDouble();
            double u2 = random.NextDouble();
            draws[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        return new Tensor<double>(draws, new[] { samples, latent }).Cast<T>();
    }

    /// <summary>A value copy of a learner input or target, so later changes by the caller do not reach a model.</summary>
    internal static TData Copy<TData>(TData value)
    {
        object? copy = value switch
        {
            Matrix<T> matrix => matrix.Clone(),
            Vector<T> vector => vector.Clone(),
            Tensor<T> tensor => Tensor<T>.FromVector(tensor.ToVector().Clone(), tensor.Shape.ToArray()),
            T[] array => array.Clone(),
            _ => value,
        };
        return copy is TData typed ? typed : value;
    }

    /// <summary>
    /// Targets as rows, a value copy: a vector or an array of n values is <c>[n, 1]</c>; a matrix or a 2-D tensor keeps
    /// its shape; a higher-rank tensor becomes <c>[n, rest]</c>.
    /// </summary>
    internal static Tensor<T> Rows(object? output)
    {
        switch (output)
        {
            case Vector<T> vector:
                return Tensor<T>.FromVector(vector.Clone(), new[] { vector.Length, 1 });
            case T[] array:
                return Tensor<T>.FromVector(new Vector<T>((T[])array.Clone()), new[] { array.Length, 1 });
            case Matrix<T> matrix:
                return Tensor<T>.FromMatrix(matrix.Clone());
            case Tensor<T> tensor when tensor.Shape.Length >= 1:
                int rows = tensor.Shape[0];
                return Tensor<T>.FromVector(tensor.ToVector().Clone(), new[] { rows, rows == 0 ? 0 : tensor.Length / rows });
            default:
                throw new NotSupportedException(
                    $"Neural processes need Vector, T[], Matrix or Tensor targets, not '{output?.GetType().Name ?? "null"}'.");
        }
    }

    /// <summary>The shape of a target object, as the adapted model returns its predictions in.</summary>
    internal static int[] TargetShape(object? output) => output switch
    {
        Vector<T> vector => new[] { vector.Length },
        T[] array => new[] { array.Length },
        Matrix<T> matrix => new[] { matrix.Rows, matrix.Columns },
        Tensor<T> tensor => tensor.Shape.ToArray(),
        _ => throw new NotSupportedException(
            $"Neural processes need Vector, T[], Matrix or Tensor targets, not '{output?.GetType().Name ?? "null"}'.")
    };

    /// <summary>
    /// <paramref name="mean"/> <c>[m, dy]</c> as the output type, shaped like targets of shape
    /// <paramref name="targetShape"/> with <c>m</c> rows: a rank-1 target gives a rank-1 prediction and a
    /// <c>[n, a, b]</c> target a <c>[m, a, b]</c> one.
    /// </summary>
    internal static TOutput ToOutput<TOutput>(Tensor<T> mean, int[] targetShape)
    {
        int m = mean.Shape[0];
        if (typeof(TOutput) == typeof(Vector<T>)) return (TOutput)(object)mean.ToVector();
        if (typeof(TOutput) == typeof(T[])) return (TOutput)(object)mean.ToVector().ToArray();
        if (typeof(TOutput) == typeof(Matrix<T>)) return (TOutput)(object)PrototypeMetric<T>.ToMatrix(mean);
        if (typeof(TOutput) == typeof(Tensor<T>))
        {
            if (targetShape.Length <= 1) return (TOutput)(object)mean.Reshape(m);
            var shape = (int[])targetShape.Clone();
            shape[0] = m;
            return (TOutput)(object)mean.Reshape(shape);
        }

        throw new NotSupportedException($"Neural process predictions cannot be returned as '{typeof(TOutput).Name}'.");
    }
}

/// <summary>
/// Classification with a neural process (Garnelo et al. 2018a, section 4.2): the support labels, one-hot, are the
/// context targets; the decoder emits one logit per class for each query, trained with softmax cross-entropy. Shared by
/// every learner on <see cref="NeuralProcessBase{T, TInput, TOutput}"/>, so the detection and label encoding are one
/// implementation.
/// </summary>
internal static class NeuralProcessClasses<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The number of classes of a task, or 0 for regression: a task with <paramref name="numWays"/> of at least 2
    /// whose support labels (and query labels, when the task has any) are all one-hot rows of that width, or all whole
    /// class indices in <c>[0, numWays)</c>, is classification. Anything else keeps the Gaussian (regression) output.
    /// </summary>
    internal static int Detect(object? supportOutput, object? queryOutput, int numWays)
    {
        if (numWays < 2 || supportOutput is null) return 0;
        var support = NeuralProcessHead<T>.Rows(supportOutput);
        if (support.Shape[0] == 0 || !IsLabels(support, numWays)) return 0;
        if (queryOutput is null) return numWays;
        var query = NeuralProcessHead<T>.Rows(queryOutput);
        return query.Shape[0] == 0 || IsLabels(query, numWays) ? numWays : 0;
    }

    [AiDotNet.Attributes.ScalarKernel("Checks a few labels once per episode; each is compared to 0 and 1 or to a whole class index.")]
    private static bool IsLabels(Tensor<T> rows, int classes)
    {
        int n = rows.Shape[0];
        int width = rows.Shape[1];
        var values = rows.ToVector();
        if (width == classes)
        {
            for (int i = 0; i < n; i++)
            {
                int ones = 0;
                for (int c = 0; c < classes; c++)
                {
                    double v = Ops.ToDouble(values[i * classes + c]);
                    if (v == 1.0) ones++;
                    else if (v != 0.0) return false;
                }

                if (ones != 1) return false;
            }

            return true;
        }

        if (width != 1) return false;
        for (int i = 0; i < n; i++)
        {
            double v = Ops.ToDouble(values[i]);
            if (!(v >= 0 && v < classes) || v != Math.Floor(v)) return false;
        }

        return true;
    }

    /// <summary>
    /// The targets as rows: for regression (<paramref name="classes"/> 0) as <see cref="NeuralProcessHead{T}.Rows"/>
    /// gives them; for classification one-hot <c>[n, classes]</c>, from one-hot rows or a column of class indices.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Writes one 1 per label row into a one-hot tensor, once per episode.")]
    internal static Tensor<T> Targets(object? output, int classes)
    {
        var rows = NeuralProcessHead<T>.Rows(output);
        if (classes == 0 || rows.Shape[1] == classes) return rows;
        int n = rows.Shape[0];
        var oneHot = new Tensor<T>(new[] { n, classes });
        for (int i = 0; i < n; i++)
        {
            oneHot[i, (int)Ops.ToDouble(rows[i, 0])] = Ops.One;
        }

        return oneHot;
    }

    /// <summary>
    /// The shape of the predictions for targets shaped like <paramref name="output"/>: the targets' own shape for
    /// regression, <c>[rows, classes]</c> logits for classification.
    /// </summary>
    internal static int[] PredictionShape(object? output, int classes)
        => classes == 0 ? NeuralProcessHead<T>.TargetShape(output) : new[] { NeuralProcessHead<T>.Rows(output).Shape[0], classes };

    /// <summary>The class loss of <c>[m, classes]</c> logits against one-hot targets, a one-element tensor.</summary>
    internal static Tensor<T> Loss(ILossFunction<T> loss, Tensor<T> logits, Tensor<T> oneHot)
        => AiDotNetEngine.Current.Reshape(loss.ComputeTapeLoss(logits, oneHot), new[] { 1 });

    /// <summary>A zero spread shaped like <paramref name="logits"/>: class logits have no Gaussian spread.</summary>
    internal static Tensor<T> NoSpread(Tensor<T> logits) => new Tensor<T>(logits.Shape.ToArray());

    /// <summary>
    /// The predictive of a latent process over its draws: the logarithm of the draws' averaged class probabilities, so
    /// the softmax of the result is the mixture distribution, and the standard deviation of each class probability
    /// across the draws.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A per-row softmax and average over a handful of draws of a few class logits at prediction time.")]
    internal static (Tensor<T> Logits, Tensor<T> Spread) Mixture(Tensor<T>[] draws)
    {
        if (draws.Length == 0) throw new ArgumentException("At least one draw is needed.", nameof(draws));
        int m = draws[0].Shape[0];
        int classes = draws[0].Shape[1];
        var mean = new double[m * classes];
        var square = new double[m * classes];
        foreach (var draw in draws)
        {
            for (int i = 0; i < m; i++)
            {
                double max = double.NegativeInfinity;
                for (int c = 0; c < classes; c++) max = Math.Max(max, Ops.ToDouble(draw[i, c]));
                double total = 0.0;
                for (int c = 0; c < classes; c++) total += Math.Exp(Ops.ToDouble(draw[i, c]) - max);
                for (int c = 0; c < classes; c++)
                {
                    double p = Math.Exp(Ops.ToDouble(draw[i, c]) - max) / total;
                    mean[i * classes + c] += p / draws.Length;
                    square[i * classes + c] += p * p / draws.Length;
                }
            }
        }

        var logits = new Tensor<T>(new[] { m, classes });
        var spread = new Tensor<T>(new[] { m, classes });
        for (int i = 0; i < m; i++)
        {
            for (int c = 0; c < classes; c++)
            {
                double p = mean[i * classes + c];
                logits[i, c] = Ops.FromDouble(Math.Log(Math.Max(p, 1e-300)));
                spread[i, c] = Ops.FromDouble(Math.Sqrt(Math.Max(square[i * classes + c] - p * p, 0.0)));
            }
        }

        return (logits, spread);
    }
}
