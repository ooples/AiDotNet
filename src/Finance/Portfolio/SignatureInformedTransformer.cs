using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Finance.Portfolio;

/// <summary>
/// SIT: a decision-focused asset allocator that reads path signatures and outputs portfolio weights
/// directly, trained on portfolio CVaR (Hwang and Zohren, arXiv:2510.03129).
/// </summary>
/// <remarks>
/// <para>
/// The paper's central claim is that predict-then-optimize is the wrong decomposition. Minimizing a
/// forecasting error is not a proxy for allocation quality: a downstream optimizer amplifies small
/// prediction inaccuracies into fragile portfolios, which is why the paper's forecasting baselines
/// show high variance across runs and often fail to beat an equally weighted portfolio. SIT collapses
/// feature extraction and decision-making into ONE policy trained on the financial objective itself.
/// </para>
/// <para>
/// Three pieces, each independently testable:
/// <see cref="Signatures"/> (truncated path signatures and the pairwise signed area that measures
/// lead-lag), <see cref="Attention"/> (a query-conditioned, softplus-gated bias that injects that
/// lead-lag evidence INSIDE attention rather than as an input feature), and
/// <see cref="Objective"/> (CVaR over realized portfolio losses, with long-only fully-invested
/// weights from a tempered softmax).
/// </para>
/// <para>
/// <b>CVaR is the only training signal.</b> The paper states explicitly that no auxiliary prediction
/// losses are used. Adding an MSE or expected-return term would reintroduce precisely the objective
/// mismatch this architecture exists to remove, so none is present and none should be added.
/// </para>
/// <para><b>For Beginners:</b> Give it recent price history for a basket of assets and it returns the
/// fraction of your money to put in each. It is trained to keep the worst outcomes shallow, rather
/// than to predict prices well and hope good predictions imply a good portfolio.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
/// <example>
/// <code>
/// var priceWindow = Tensor&lt;double&gt;.CreateRandom(2, 4);
/// var model = new SignatureInformedTransformer&lt;double&gt;(
///     new SignatureInformedTransformerOptions&lt;double&gt; { NumAssets = 30 });
/// Vector&lt;double&gt; weights = model.OptimizePortfolio(priceWindow);   // long-only, sums to 1
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Signature-Informed Transformer for Asset Allocation",
    "https://arxiv.org/abs/2510.03129",
    Year = 2025,
    Authors = "Yoontae Hwang, Stefan Zohren")]
public partial class SignatureInformedTransformer<T> : PortfolioOptimizerBase<T>
{
    private readonly SignatureInformedTransformerOptions<T> _options;

    /// <summary>Gets the path-signature transform, including the pairwise signed-area (lead-lag) measure.</summary>
    public PathSignatureTransform<T> Signatures { get; }

    /// <summary>Gets the signature-augmented attention bias.</summary>
    public SignatureAugmentedAttention<T> Attention { get; }

    // MLP_q and MLP_beta of the signature-augmented attention bias, and its pre-softplus gate gammaHat
    // (Hwang and Zohren 2025): b_{h,j,l} = <MLP_q(x_j)_h, MLP_beta(c_{j,l})_h>, logits += softplus(gammaHat) * b.
    private readonly List<ILayer<T>> _dynamicQueryProjector = new List<ILayer<T>>();
    private readonly List<ILayer<T>> _relationalProjector = new List<ILayer<T>>();

    [TrainableParameter]
    private Tensor<T>? _gammaLogit;

    // The learnable per-asset embedding e_asset^j of the token x_{k,j} = W_proj[e_sig ⊕ e_date ⊕ e_asset^j]
    // (Hwang and Zohren 2025, Eq. 4): one ModelDimension-wide row per asset of the NumAssets universe, appended to
    // the asset's signature token. It starts at zero, so a fresh model carries no asset identity and its scores
    // permute with the assets; training learns each asset's row.
    [TrainableParameter]
    private Tensor<T>? _assetEmbedding;

    /// <summary>Gets the CVaR objective and the weight parameterization.</summary>
    public CVaRPortfolioObjective<T> Objective { get; }

    /// <summary>Creates a SIT allocator with the paper's defaults.</summary>
    public SignatureInformedTransformer()
        : this(new SignatureInformedTransformerOptions<T>())
    {
    }

    /// <summary>Creates a SIT allocator.</summary>
    /// <param name="options">Configuration; defaults are the paper's.</param>
    /// <param name="architecture">Optional custom architecture.</param>
    /// <param name="lossFunction">
    /// Optional loss for the inherited training surface. Note that SIT's actual objective is
    /// <see cref="Objective"/>'s CVaR, not a pointwise loss — see the class remarks.
    /// </param>
    public SignatureInformedTransformer(
        SignatureInformedTransformerOptions<T> options,
        NeuralNetworkArchitecture<T>? architecture = null,
        ILossFunction<T>? lossFunction = null)
        : this(ResolveArchitecture(options, architecture), options, lossFunction)
    {
    }

    // Private chaining constructor so the resolved architecture can be passed to the base TWICE — once
    // as the architecture and once for its CalculatedInputSize — without building it twice.
    private SignatureInformedTransformer(
        NeuralNetworkArchitecture<T> resolvedArchitecture,
        SignatureInformedTransformerOptions<T> options,
        ILossFunction<T>? lossFunction)
        : base(resolvedArchitecture, options.NumAssets, resolvedArchitecture.CalculatedInputSize, lossFunction)
    {
        _options = options;

        Signatures = new PathSignatureTransform<T>(options.SignatureLevel);
        Attention = new SignatureAugmentedAttention<T>();
        Objective = new CVaRPortfolioObjective<T>(options.CVaRAlpha);

        // Assigning Options applies Options.Seed (#2290). It must come right before the layers are built:
        // constructing the helpers above can start another model construction, which resets the
        // thread's initialisation seed scope.
        Options = options;
        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> ResolveArchitecture(
        SignatureInformedTransformerOptions<T> options, NeuralNetworkArchitecture<T>? architecture)
    {
        Guard.NotNull(options);
        options.Validate();
        return architecture ?? CreateDefaultArchitecture(options);
    }

    private static NeuralNetworkArchitecture<T> CreateDefaultArchitecture(
        SignatureInformedTransformerOptions<T> options)
    {
        Guard.NotNull(options);

        // Validate() is NOT repeated here. ResolveArchitecture, the only caller, has already run it,
        // and GraphAttentionPortfolio validates once at the same point. One convention across both.

        // The network reads a [lookback, assets] price window and scores each asset, so the input is
        // two-dimensional and the output is one score per asset. The softmax in Objective.Weights then
        // turns those scores into a long-only, fully-invested allocation.
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: options.LookbackWindow,
            inputWidth: options.NumAssets,
            outputSize: options.NumAssets);
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultSignatureInformedTransformerLayers(
                NumFeatures,
                _options.ModelDimension,
                _options.NumHeads,
                _options.NumAssets,
                _options.LookbackWindow,
                _options.DropoutRate));
            ResolveTokenStack();
        }

        // A stack without attention (custom stacks may have none) has nowhere to put the bias.
        _dynamicQueryProjector.Clear();
        _relationalProjector.Clear();
        _gammaLogit = null;
        _assetEmbedding = new Tensor<T>(new[] { _options.NumAssets, _options.ModelDimension });
        var attentionLayers = Layers.OfType<MultiHeadAttentionLayer<T>>().ToList();
        if (attentionLayers.Count == 0)
            return;
        if (attentionLayers.Any(layer => layer.HeadCount != _options.NumHeads))
            throw new ArgumentException(
                $"The signature-augmented bias is built for {_options.NumHeads} heads (NumHeads); every attention layer " +
                "of the stack must use that head count.");

        // The signature-augmented bias of the trunk's attention: MLP_q reads each asset's token, MLP_beta each pair's
        // signed area, both into heads x dBeta; the gate starts at Attention.GammaLogit (softplus(0) = ln 2).
        // They are sized here, from the widths they always read, rather than on the first forward: a projector that
        // materialized its weights inside the first training step changed the model's parameter set between steps.
        int heads = _options.NumHeads;
        int dBeta = Math.Max(1, _options.ModelDimension / heads);
        int assets = _options.NumAssets;
        var queryProjector = new DenseLayer<T>(outputSize: heads * dBeta, activationFunction: (IActivationFunction<T>?)null);
        queryProjector.ResolveFromShape(new[] { assets, EmbeddedTokenWidth });
        _dynamicQueryProjector.Add(queryProjector);
        var relationalHidden = new DenseLayer<T>(outputSize: _options.RelationalHiddenDimension,
            activationFunction: new AiDotNet.ActivationFunctions.ReLUActivation<T>());
        relationalHidden.ResolveFromShape(new[] { assets * assets, 1 });
        var relationalOut = new DenseLayer<T>(outputSize: heads * dBeta, activationFunction: (IActivationFunction<T>?)null);
        relationalOut.ResolveFromShape(new[] { assets * assets, _options.RelationalHiddenDimension });
        _relationalProjector.Add(relationalHidden);
        _relationalProjector.Add(relationalOut);
        _gammaLogit = new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { NumOps.FromDouble(Attention.GammaLogit) }));
    }

    /// <summary>
    /// Sizes the default stack from the token shape it always reads. <see cref="PortfolioOptimizerBase{T}.ScoreAssetTokens"/>
    /// runs the layers in order, so each layer's width follows from the one before. Without this, a model that had not
    /// run yet left its normalization and feed-forward layers out of GetParameters and SetParameters, and the first
    /// forward then drew new weights for them.
    /// </summary>
    private void ResolveTokenStack()
    {
        int[] shape = { _options.NumAssets, EmbeddedTokenWidth };
        foreach (var layer in Layers.OfType<LayerBase<T>>())
        {
            layer.ResolveFromShape(shape);
            var output = layer.GetOutputShape();
            // Dropout declares no width: it keeps the one it reads.
            if (output.Length > 0 && output[output.Length - 1] > 0) shape = new[] { shape[0], output[output.Length - 1] };
        }
    }

    /// <summary>The width of a token the layer stack reads: the signature token plus the asset embedding.</summary>
    private int EmbeddedTokenWidth => Signatures.FeatureCount(2) + 2 + _options.ModelDimension;

    /// <summary>
    /// The layer stack reads <c>[assets, token]</c> tokens, not the <c>[lookback, assets]</c> price window the
    /// architecture declares, so its lazy layers are sized from the token shape.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape()
        => _options is null || Signatures is null ? null : new[] { _options.NumAssets, EmbeddedTokenWidth };

    /// <summary>
    /// Scores each asset from its own signature token (see <see cref="AssetTokens"/>).
    /// </summary>
    /// <remarks>
    /// The default stack used to embed each time row of the window, so it scored the assets from the oldest row, a
    /// shock to any price moved the weights by about 1e-13, the signatures and lead-lag areas never reached the
    /// network, and permuting the assets did not permute the weights (#3004). Custom layers receive the same
    /// <c>[assets, features]</c> tokens.
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        var normalized = NormalizeInputShape(input);
        var attentionLayers = Layers.OfType<MultiHeadAttentionLayer<T>>().ToList();
        try
        {
            return ScoreAssetTokens(normalized, window =>
            {
                var tokens = EmbedAssets(AssetTokens(window));
                ApplySignatureBias(window, tokens, attentionLayers);
                return tokens;
            });
        }
        finally
        {
            foreach (var attention in attentionLayers)
                attention.AdditiveLogitBias = null;
        }
    }

    // Unflattens [batch, LookbackWindow * NumAssets] tabular batches (and [batch, NumAssets] when LookbackWindow == 1)
    // into [batch, LookbackWindow, NumAssets] so Predict(batch) returns [batch, NumAssets], while preserving the
    // standard [lookback, assets] -> [assets] single-window contract.
    private Tensor<T> NormalizeInputShape(Tensor<T> input)
    {
        Guard.NotNull(input);
        if (input.Rank == 2)
        {
            if (_options.LookbackWindow > 1 && input.Shape[1] == _options.LookbackWindow * _options.NumAssets)
            {
                return Engine.Reshape(input.Contiguous(), new[] { input.Shape[0], _options.LookbackWindow, _options.NumAssets });
            }

            if (_options.LookbackWindow == 1 && input.Shape[1] == _options.NumAssets && input.Shape[0] > 1)
            {
                return Engine.Reshape(input.Contiguous(), new[] { input.Shape[0], 1, _options.NumAssets });
            }
        }

        return input;
    }

    /// <summary>
    /// Appends each asset's learnable embedding <c>e_asset^j</c> to its token (Eq. 4 of the paper), on the tape so
    /// the embedding trains. The universe is the <c>NumAssets</c> assets the embedding was built for.
    /// </summary>
    private Tensor<T> EmbedAssets(Tensor<T> tokens)
    {
        if (_assetEmbedding is null)
            return tokens;
        if (tokens.Shape[0] != _options.NumAssets)
            throw new ArgumentException(
                $"The window holds {tokens.Shape[0]} assets, but the model's per-asset embeddings are built for " +
                $"NumAssets = {_options.NumAssets}.", nameof(tokens));
        return Engine.TensorConcatenate(new[] { tokens, _assetEmbedding }, 1);
    }

    /// <summary>
    /// Puts the signature-augmented bias inside every attention layer of the trunk for this window:
    /// <c>Logits = QK^T / sqrt(d_k) + gamma * B</c> with <c>B</c> from <see cref="SignatureAugmentedAttention{T}.ComputeBias"/>.
    /// </summary>
    /// <remarks>
    /// The dynamic queries are <c>MLP_q</c> of each asset's token and the relational embeddings <c>MLP_beta</c> of each
    /// ordered pair's signed area (the lead-lag evidence, antisymmetric, so the bias is directional), with
    /// <c>gamma = softplus(gammaHat)</c> learned. Shared weights over assets and pairs keep the scores permutation
    /// equivariant. The bias used to be computed by <see cref="Attention"/> only when a caller asked for it, never
    /// inside the network (#3004).
    /// </remarks>
    private void ApplySignatureBias(Tensor<T> window, Tensor<T> tokens, List<MultiHeadAttentionLayer<T>> attentionLayers)
    {
        if (attentionLayers.Count == 0 || _gammaLogit is null
            || _dynamicQueryProjector.Count == 0 || _relationalProjector.Count == 0)
            return;

        int assets = window.Shape[1];
        int heads = _options.NumHeads;
        var queries = _dynamicQueryProjector[0].Forward(tokens);                                   // [assets, heads * dBeta]
        int dBeta = queries.Shape[1] / heads;

        int level = Signatures.Level;
        var pairs = AiDotNet.Training.CompiledStepHostValue<T>.Compute("SignaturePairAreas", new[] { window }, new[] { assets * assets, 1 },
            (inputs, output) => new PathSignatureTransform<T>(level).CrossSignedAreas(NormalizedPath(inputs[0]).Cast<T>())
                .AsSpan().CopyTo(output.AsWritableSpan()));

        var relational = pairs;
        foreach (var layer in _relationalProjector)
            relational = layer.Forward(relational);                                                // [assets^2, heads * dBeta]

        var bias = Attention.ComputeBias(
            Engine.Reshape(queries, new[] { assets, heads, dBeta }),
            Engine.Reshape(relational, new[] { assets, assets, heads, dBeta }));                   // [heads, assets, assets]
        var gamma = Engine.Softplus(_gammaLogit);                                                  // stable softplus, [1]
        var gated = Engine.TensorMultiply(bias, Engine.TensorBroadcastTo(Engine.Reshape(gamma, new[] { 1, 1, 1 }), bias._shape));
        var batched = Engine.Reshape(gated, new[] { 1, heads, assets, assets });
        foreach (var attention in attentionLayers)
            attention.AdditiveLogitBias = batched;
    }

    // Each asset's prices relative to the window's first price, over its mean absolute price: [steps, assets].
    private static Tensor<double> NormalizedPath(Tensor<T> window)
    {
        var engine = AiDotNetEngine.Current;
        var wide = window.Cast<double>();
        var scale = engine.TensorMax(engine.ReduceMean(engine.TensorAbs(wide), new[] { 0 }, true), 1e-12);   // [1, assets]
        return engine.TensorDivide(engine.TensorSubtract(wide, engine.TensorNarrow(wide, 0, 0, 1)), scale);
    }

    /// <summary>
    /// The per-asset tokens the network reads, <c>[assets, features]</c>, for a <c>[lookback, assets]</c> price window.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each asset's path is its prices relative to the window's first price, divided by the asset's mean absolute
    /// price, with time in [0, 1] as a second channel (the time-augmented path of the paper). Its token is the
    /// truncated signature of that path at <see cref="SignatureInformedTransformerOptions{T}.SignatureLevel"/>
    /// (<see cref="PathSignatureTransform{T}.Signature"/>), the asset's mean signed area against every other asset
    /// (its row of <see cref="PathSignatureTransform{T}.CrossSignedAreas"/>: positive when it tends to lead), and its
    /// latest increment.
    /// </para>
    /// <para>
    /// Every feature is computed per asset with the same rule, so the tokens permute with the assets.
    /// </para>
    /// <para>
    /// They are data, not a differentiable function of the window, so a compiled plan computes them again from each
    /// step's window (<see cref="AiDotNet.Training.CompiledStepHostValue{T}"/>).
    /// </para>
    /// </remarks>
    internal Tensor<T> AssetTokens(Tensor<T> window)
    {
        Guard.NotNull(window);
        if (window.Rank != 2)
            throw new ArgumentException($"Expected a [lookback, assets] window; got rank {window.Rank}.", nameof(window));
        int steps = window.Shape[0];
        int assets = window.Shape[1];
        if (steps < 1)
            throw new ArgumentException("A window needs at least 1 step.", nameof(window));

        int level = Signatures.Level;
        return AiDotNet.Training.CompiledStepHostValue<T>.Compute("SignatureAssetTokens", new[] { window },
            new[] { assets, Signatures.FeatureCount(2) + 2 },
            (inputs, output) => HostTokens(new PathSignatureTransform<T>(level), inputs[0]).AsSpan().CopyTo(output.AsWritableSpan()));
    }

    private static Tensor<T> HostTokens(PathSignatureTransform<T> signatures, Tensor<T> window)
    {
        int steps = window.Shape[0];
        int assets = window.Shape[1];
        var engine = AiDotNetEngine.Current;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var path = NormalizedPath(window);                                                                   // [steps, assets]

        var clock = new double[steps];
        if (steps > 1)
        {
            for (int k = 0; k < steps; k++) clock[k] = (double)k / (steps - 1);
        }
        var time = new Tensor<double>(new[] { steps, 1 }, new Vector<double>(clock));

        int signatureWidth = signatures.FeatureCount(2);
        var signatureRows = new Tensor<double>[assets];
        for (int j = 0; j < assets; j++)
        {
            var assetPath = engine.TensorConcatenate(new[] { time, engine.TensorNarrow(path, 1, j, 1).Contiguous() }, 1);
            var signature = Tensor<T>.FromVector(signatures.Signature(assetPath.Cast<T>())).Cast<double>();
            signatureRows[j] = engine.Reshape(signature, new[] { 1, signatureWidth });
        }

        var areas = signatures.CrossSignedAreas(path.Cast<T>()).Cast<double>();                                   // [assets, assets]
        var leadScore = engine.TensorDivideScalar(engine.ReduceSum(areas, new[] { 1 }, true), (double)Math.Max(1, assets - 1));
        var latest = steps >= 2
            ? engine.TensorTranspose(engine.TensorSubtract(
                engine.TensorNarrow(path, 0, steps - 1, 1), engine.TensorNarrow(path, 0, steps - 2, 1))).Contiguous() // [assets, 1]
            : new Tensor<double>(new[] { assets, 1 });

        var tokens = engine.TensorConcatenate(new[]
        {
            engine.TensorConcatenate(signatureRows, 0), leadScore.Contiguous(), latest,
        }, 1);
        return tokens.Cast<T>();
    }

    /// <summary>
    /// Produces long-only, fully invested portfolio weights for a price window.
    /// </summary>
    /// <param name="marketData">Price history, shaped <c>[lookback, assets]</c>.</param>
    /// <returns>Weights over assets: strictly positive and summing to one.</returns>
    /// <remarks>
    /// The network emits unconstrained SCORES; the tempered softmax in
    /// <see cref="CVaRPortfolioObjective{T}.Weights"/> is what turns them into a valid allocation. That
    /// separation is deliberate — the constraint is enforced by the parameterization rather than by a
    /// penalty, so it holds exactly at every point in training rather than approximately at
    /// convergence.
    /// </remarks>
    public override Vector<T> OptimizePortfolio(Tensor<T> marketData)
    {
        Guard.NotNull(marketData);

        // This API accepts one history, even when the configured lookback is one.
        var window = marketData.Rank == 2 && marketData.Shape[1] == _options.NumAssets
            ? Engine.Reshape(marketData.Contiguous(), new[] { 1, marketData.Shape[0], _options.NumAssets })
            : marketData;
        var scores = Predict(window).ToVector();

        // Predict can emit more values than there are assets when a custom architecture widens the
        // head; score the first NumAssets so the allocation length always matches the universe rather
        // than silently taking whatever shape came back.
        if (scores.Length > _options.NumAssets)
            scores = scores.Slice(0, _options.NumAssets);

        // A SHORT vector was previously passed through unchanged, producing weights for fewer assets
        // than the universe holds. Callers index weights by asset, so every entry from the first
        // missing one onward referred to the wrong asset.
        if (scores.Length < _options.NumAssets)
        {
            throw new InvalidOperationException(
                $"The network produced {scores.Length} scores for a universe of "
                + $"{_options.NumAssets} assets. Weights cannot be built from fewer scores than "
                + "assets; check that the architecture's output head matches NumAssets.");
        }

        return Objective.Weights(scores, _options.Temperature);
    }

    /// <summary>
    /// Pairwise signed areas over the price window: entry (j, l) is positive when asset j tends to
    /// lead asset l.
    /// </summary>
    /// <remarks>
    /// Exposed because this is the quantity the paper's inductive bias rests on, and it is meaningful
    /// on its own as a lead-lag diagnostic — unlike a correlation matrix it is antisymmetric, so it
    /// says which asset moves first rather than merely how strongly they co-move.
    /// </remarks>
    public Tensor<T> LeadLagMatrix(Tensor<T> marketData)
    {
        Guard.NotNull(marketData);
        return Signatures.CrossSignedAreas(marketData);
    }

    /// <summary>
    /// The CVaR of realized per-step losses for a fixed allocation over a horizon: the quantity
    /// training minimizes.
    /// </summary>
    /// <param name="weights">The allocation held over the horizon.</param>
    /// <param name="realizedReturns">Realized returns, shaped <c>[steps, assets]</c>.</param>
    public T PortfolioCVaR(Vector<T> weights, Tensor<T> realizedReturns)
    {
        Guard.NotNull(weights);
        Guard.NotNull(realizedReturns);

        if (realizedReturns.Shape.Length != 2)
            throw new ArgumentException(
                $"realizedReturns must be [steps, assets]; got rank {realizedReturns.Shape.Length}.",
                nameof(realizedReturns));

        int steps = realizedReturns.Shape[0];
        int assets = realizedReturns.Shape[1];
        if (assets != weights.Length)
            throw new ArgumentException(
                $"realizedReturns has {assets} assets but weights has {weights.Length}.",
                nameof(realizedReturns));

        // Loss per step is -(w^T r_k): the negated panel-times-weights product.
        var engine = AiDotNetEngine.Current;
        var column = engine.Reshape(Tensor<T>.FromVector(weights), new[] { assets, 1 });
        var losses = engine.TensorNegate(engine.Reshape(engine.TensorMatMul(realizedReturns, column), new[] { steps }));

        return Objective.ConditionalValueAtRisk(losses.ToVector());
    }
}
