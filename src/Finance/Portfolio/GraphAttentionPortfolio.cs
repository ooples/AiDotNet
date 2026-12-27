using System;
using System.Collections.Generic;
using System.Linq;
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
/// A time-varying portfolio optimiser over a filtered asset graph, trained directly on the Sharpe
/// ratio (Korangi, Mues and Bravo, arXiv:2407.15532).
/// </summary>
/// <remarks>
/// <para>
/// The pipeline is: return-volatility series → distance correlation → TMFG planar filtering → graph
/// attention → two feed-forward blocks → sum-normalising allocation layer, trained on
/// <c>-ln(mu_p) + ln(sigma_p)</c>. Like SIT it is decision-focused — it emits weights rather than
/// return forecasts — but the two differ in every mechanism: this one uses a filtered graph and a
/// Sharpe objective where SIT uses path signatures and CVaR.
/// </para>
/// <para>
/// The paper's own framing of its contribution is that it keeps every firm, including those that later
/// default or leave the mid-cap universe. Studies that drop such firms introduce selection bias, and
/// distance correlation is what makes keeping them practical: it tolerates the short, irregular and
/// partly missing histories those firms have.
/// </para>
/// <para>
/// Three components, each independently testable: <see cref="Graph"/> (volatility series, distance
/// correlation, TMFG), <see cref="Attention"/> (masked graph attention with concatenated heads), and
/// <see cref="Objective"/> (the Sharpe loss and the sum-normalising allocation layer that replaces a
/// softmax).
/// </para>
/// <para><b>For Beginners:</b> It works out which companies genuinely move together, keeps only the
/// most informative connections, learns over that network which companies to hold, and is trained to
/// maximize return per unit of risk.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
/// <example>
/// <code>
/// var returnPanel = Tensor&lt;double&gt;.CreateRandom(2, 4);
/// var model = new GraphAttentionPortfolio&lt;double&gt;(
///     new GraphAttentionPortfolioOptions&lt;double&gt; { NumAssets = 30 });
/// Vector&lt;double&gt; weights = model.OptimizePortfolio(returnPanel);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Large-scale Time-Varying Portfolio Optimisation using Graph Attention Networks",
    "https://arxiv.org/abs/2407.15532",
    Year = 2025,
    Authors = "Kamesh Korangi, Christophe Mues, Cristian Bravo")]
public partial class GraphAttentionPortfolio<T> : PortfolioOptimizerBase<T>
{
    private readonly GraphAttentionPortfolioOptions<T> _options;

    /// <summary>Gets the graph builder: volatility series, distance correlation and TMFG filtering.</summary>
    public AssetGraphBuilder<T> Graph { get; }

    /// <summary>Gets the masked graph-attention core.</summary>
    public GraphAttentionLayerCore<T> Attention { get; }

    /// <summary>Gets the Sharpe objective and the sum-normalising allocation layer.</summary>
    public SharpeRatioPortfolioObjective<T> Objective { get; }

    /// <summary>Creates the model with the paper's defaults.</summary>
    public GraphAttentionPortfolio()
        : this(new GraphAttentionPortfolioOptions<T>())
    {
    }

    /// <summary>Creates the model.</summary>
    /// <param name="options">Configuration; defaults are the paper's where it states them.</param>
    /// <param name="architecture">Optional custom architecture.</param>
    /// <param name="lossFunction">
    /// Optional loss for the inherited training surface. The model's actual objective is
    /// <see cref="Objective"/>'s negative log Sharpe ratio, which is a property of the whole return
    /// series rather than a pointwise loss.
    /// </param>
    public GraphAttentionPortfolio(
        GraphAttentionPortfolioOptions<T> options,
        NeuralNetworkArchitecture<T>? architecture = null,
        ILossFunction<T>? lossFunction = null)
        : this(ResolveArchitecture(options, architecture), options, lossFunction)
    {
    }

    // Private chaining constructor so the resolved architecture reaches the base both as the
    // architecture and for its CalculatedInputSize without being constructed twice.
    private GraphAttentionPortfolio(
        NeuralNetworkArchitecture<T> resolvedArchitecture,
        GraphAttentionPortfolioOptions<T> options,
        ILossFunction<T>? lossFunction)
        : base(resolvedArchitecture, options.NumAssets, resolvedArchitecture.CalculatedInputSize, lossFunction)
    {
        _options = options;

        Graph = new AssetGraphBuilder<T>(options.VolatilityLookback);
        Attention = new GraphAttentionLayerCore<T>(options.LeakyReLUSlope);
        Objective = new SharpeRatioPortfolioObjective<T>();

        // Assigning Options applies Options.Seed (#2290). It must come right before the layers are built:
        // constructing the helpers above can start another model construction, which resets the
        // thread's initialisation seed scope.
        Options = options;
        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> ResolveArchitecture(
        GraphAttentionPortfolioOptions<T> options, NeuralNetworkArchitecture<T>? architecture)
    {
        Guard.NotNull(options);
        options.Validate();
        return architecture ?? CreateDefaultArchitecture(options);
    }

    private static NeuralNetworkArchitecture<T> CreateDefaultArchitecture(
        GraphAttentionPortfolioOptions<T> options)
    {
        // Input is a [window, assets] return panel; output is one score per asset, which the
        // allocation layer turns into weights.
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: options.CorrelationWindow,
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
            return;
        }

        // The paper's graph attention over the TMFG graph: each firm attends to its neighbours with learned edge
        // coefficients alpha_uv = softmax_v(LeakyReLU(a^T [W x_u || W x_v])) and aggregates F(sum_v alpha_uv W x_v),
        // F = ReLU, with heads concatenated. The adjacency of each window is set on it before every forward
        // (AssetTokens). It used to be the non-trainable GraphAttentionLayerCore helper that nothing called.
        Layers.Add(new GraphAttentionLayer<T>(
            _options.CorrelationWindow,
            _options.AttentionFeatureDimension,
            _options.NumHeads,
            _options.LeakyReLUSlope,
            _options.DropoutRate,
            new AiDotNet.ActivationFunctions.ReLUActivation<T>(),
            concatenateHeads: true));
        Layers.AddRange(LayerHelper<T>.CreateDefaultGraphAttentionPortfolioLayers(
            NumFeatures,
            _options.AttentionFeatureDimension * _options.NumHeads,
            _options.NumHeads,
            _options.NumAssets,
            _options.CorrelationWindow,
            _options.DropoutRate));
        ResolveTokenStack();

        // Initialize the final linear scoring head with a positive bias so untrained scores start in the
        // active positive region (avoiding all-zero ReLU outputs on small universes), while Sharpe + L1
        // training drives losing firms below zero for exact-zero sparse allocations.
        if (Layers.Count > 0 && Layers[Layers.Count - 1] is AiDotNet.NeuralNetworks.Layers.DenseLayer<T> head)
        {
            var biases = head.GetBiases();
            if (biases.Length > 0)
            {
                biases[0] = NumOps.FromDouble(1.0);
            }
        }
    }

    /// <summary>
    /// Sizes the default stack from the <c>[assets, window]</c> token shape so lazy layers are
    /// materialized before the first forward pass and included in parameter snapshots and serialization.
    /// </summary>
    private void ResolveTokenStack()
    {
        int[] shape = { _options.NumAssets, _options.CorrelationWindow };
        foreach (var layer in Layers.OfType<AiDotNet.NeuralNetworks.Layers.LayerBase<T>>())
        {
            layer.ResolveFromShape(shape);
            var output = layer.GetOutputShape();
            if (output.Length > 0 && output[output.Length - 1] > 0)
                shape = new[] { shape[0], output[output.Length - 1] };
        }
    }

    /// <summary>
    /// Builds the filtered asset graph for a return panel.
    /// </summary>
    /// <param name="returnPanel">Daily returns, shaped <c>[steps, assets]</c>.</param>
    /// <returns>The retained TMFG edges — at most <c>3(assets - 2)</c> of them.</returns>
    /// <remarks>
    /// Rebuilt per window rather than once, which is what makes the model time-varying: the set of
    /// active firms and their relationships both drift, and a graph fixed at the start of a 30-year
    /// sample would describe a market that no longer exists.
    /// </remarks>
    public IReadOnlyList<AssetGraphBuilder<T>.GraphEdge> BuildGraph(Tensor<T> returnPanel)
    {
        Guard.NotNull(returnPanel);

        var volatility = Graph.VolatilitySeries(returnPanel);
        var dependencies = Graph.DistanceCorrelationMatrix(volatility);
        // Ties between equal dependencies break on each asset's own returns, so the graph permutes with the assets.
        return Graph.FilterTmfg(dependencies, returnPanel);
    }

    /// <summary>
    /// The graph adjacency (with self-loops) that the attention is masked by.
    /// </summary>
    public Tensor<T> BuildAdjacency(Tensor<T> returnPanel)
    {
        Guard.NotNull(returnPanel);

        // Rank is validated once, here. The old form fell back to _options.NumAssets for a
        // non-rank-2 panel, but BuildGraph -> Graph.VolatilitySeries throws ArgumentException for
        // exactly that input, so the fallback could never be reached and documented a contract the
        // method does not support.
        if (returnPanel.Shape.Length != 2)
        {
            throw new ArgumentException(
                $"Expected a rank-2 [steps, assets] return panel; got rank {returnPanel.Shape.Length}.",
                nameof(returnPanel));
        }

        int assets = returnPanel.Shape[1];
        return Graph.AdjacencyMask(BuildGraph(returnPanel), assets);
    }

    /// <summary>
    /// Scores each asset from its own graph token (see <see cref="AssetTokens"/>).
    /// </summary>
    /// <remarks>
    /// The default stack used to embed each time row of the window, so it scored the assets from the oldest row,
    /// never built the asset graph, and did not permute its weights with the assets (#3004). Custom layers receive
    /// the same <c>[assets, features]</c> tokens.
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
        => Engine.TensorReLU(ScoreAssetTokens(NormalizeInputShape(input), AssetTokens));

    // Unflattens [batch, CorrelationWindow * NumAssets] tabular batches into [batch, CorrelationWindow, NumAssets]
    // while leaving standard [steps, assets] panels and [batch, steps, assets] batches untouched.
    private Tensor<T> NormalizeInputShape(Tensor<T> input)
    {
        Guard.NotNull(input);
        if (input.Rank == 2
            && _options.CorrelationWindow > 1
            && input.Shape[1] == _options.CorrelationWindow * _options.NumAssets)
        {
            return Engine.Reshape(input.Contiguous(), new[] { input.Shape[0], _options.CorrelationWindow, _options.NumAssets });
        }

        return input;
    }

    /// <summary>
    /// The per-asset node features the network reads, <c>[assets, window]</c>, for a <c>[window, assets]</c> return
    /// panel; the window's TMFG graph is set on the network's graph-attention layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A node's features are its own return history (oldest to most recent, divided by the panel's root mean square
    /// so the network sees a stable scale), as the paper's nodes carry their return series. The graph of
    /// <see cref="BuildAdjacency"/> (TMFG, self-loops included) is set on every graph layer, which aggregates each
    /// node's neighbourhood with learned edge attention. A custom stack with no graph layer gets the neighbourhood's
    /// mean history appended to each node's features instead, <c>[assets, 2 x window]</c>.
    /// </para>
    /// <para>
    /// Every feature is computed per asset with the same rule, so the tokens permute with the assets. A panel of
    /// fewer than 3 assets has no TMFG; each node is then its own only neighbour.
    /// </para>
    /// </remarks>
    internal Tensor<T> AssetTokens(Tensor<T> window)
    {
        Guard.NotNull(window);
        if (window.Rank != 2)
            throw new ArgumentException($"Expected a [window, assets] return panel; got rank {window.Rank}.", nameof(window));
        int assets = window.Shape[1];
        // The universe is NumAssets firms: OptimizePortfolio returns one weight per firm and refuses fewer scores. The
        // graph-attention weights are shared across nodes, so a panel of another width used to run and score a
        // different universe without complaint, and NumAssets changed nothing the model computed.
        if (assets != _options.NumAssets)
            throw new ArgumentException(
                $"Expected a return panel over the {_options.NumAssets} assets of the universe (NumAssets); got {assets}.",
                nameof(window));

        int steps = window.Shape[0];
        var engine = AiDotNetEngine.Current;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var wide = window.Cast<double>();
        if (steps > _options.CorrelationWindow)
        {
            wide = engine.TensorNarrow(wide, 0, steps - _options.CorrelationWindow, _options.CorrelationWindow).Contiguous();
            steps = _options.CorrelationWindow;
        }

        double meanSquare = wide.Length > 0 ? engine.TensorSum(engine.TensorMultiply(wide, wide)) / wide.Length : 0.0;
        double scale = meanSquare > 1e-24 && !double.IsInfinity(meanSquare) ? Math.Sqrt(meanSquare) : 1.0;
        var own = engine.TensorTranspose(engine.TensorDivideScalar(wide, scale)).Contiguous();          // [assets, steps]

        // Align node feature width to CorrelationWindow by left-padding shorter windows with zeros so
        // the most recent returns occupy the trailing columns and the GAT projection never hits a reshape mismatch.
        if (steps < _options.CorrelationWindow)
        {
            var pad = new Tensor<double>(new[] { assets, _options.CorrelationWindow - steps });
            own = engine.TensorConcatenate(new[] { pad, own }, 1).Contiguous();
        }

        Tensor<double> adjacency;
        if (assets >= 3 && steps > _options.VolatilityLookback)
        {
            adjacency = BuildAdjacency(wide.Cast<T>()).Cast<double>();
        }
        else if (assets >= 3 && steps >= 3)
        {
            var shortBuilder = new AssetGraphBuilder<T>(Math.Max(2, steps - 1));
            var panel = wide.Cast<T>();
            var volatility = shortBuilder.VolatilitySeries(panel);
            var dependencies = shortBuilder.DistanceCorrelationMatrix(volatility);
            adjacency = shortBuilder.AdjacencyMask(shortBuilder.FilterTmfg(dependencies, panel), assets).Cast<double>();
        }
        else
        {
            adjacency = engine.TensorEye<double>(assets);
        }

        // The graph layers aggregate over this window's graph with learned attention; a stack without one gets the
        // neighbourhood mean as extra features instead, so the graph still reaches it.
        var graphLayers = Layers.OfType<IGraphConvolutionLayer<T>>().ToList();
        if (graphLayers.Count > 0)
        {
            var mask = adjacency.Cast<T>();
            foreach (var graphLayer in graphLayers)
                graphLayer.SetAdjacencyMatrix(mask);
            return own.Cast<T>();
        }

        var degree = engine.TensorMax(engine.ReduceSum(adjacency, new[] { 1 }, true), 1.0);              // [assets, 1]
        var neighbours = engine.TensorDivide(engine.TensorMatMul(adjacency, own), degree);              // [assets, window]
        return engine.TensorConcatenate(new[] { own, neighbours.Contiguous() }, 1).Cast<T>();
    }

    // Smoothing scale of the positive part of the mean portfolio return in the log-Sharpe loss (daily-return units).
    private const double MeanReturnSmoothing = 1e-4;
    // Keeps the volatility and the score total away from zero inside the logarithm and the normalisation.
    private const double LossEpsilon = 1e-12;

    /// <summary>
    /// Declares the paper's training step for <see cref="NeuralNetworkBase{T}.Train(Tensor{T}, Tensor{T})"/>: the
    /// negative log Sharpe ratio of the allocation over the returns that follow the window, plus the L1 (LASSO)
    /// penalty on the final scoring layer's output.
    /// </summary>
    /// <param name="input">The return window the allocation is made on, shaped <c>[lookback, assets]</c>.</param>
    /// <param name="target">The asset returns realised over the holding period after the window, shaped
    /// <c>[horizon, assets]</c> with <c>horizon &gt;= 2</c>.</param>
    /// <returns>One objective over the window's asset tokens, its graph and the holding-period returns; for a single
    /// window with one score target per asset, the configured loss on the scores plus the same L1 penalty; otherwise
    /// null (the standard supervised step).</returns>
    /// <remarks>
    /// <para>
    /// Korangi, Mues and Bravo (2024), Sec. 3: the loss is <c>LF = -ln(mu_p) + ln(sigma_p)</c> over the portfolio
    /// returns <c>r_pt = sum_u w_u r_ut</c>, where <c>w_u = s_u / sum_v s_v</c> sum-normalises the ReLU scores, and the
    /// second feed-forward network carries an L1 penalty "to further shrink and eliminate unnecessary weights". The
    /// paper's sparse allocations come from this training. The architecture only guarantees non-negative weights
    /// that sum to one, so an untrained network may hold every firm.
    /// </para>
    /// <para>
    /// The L1 term is <see cref="GraphAttentionPortfolioOptions{T}.L1Regularization"/> times <c>sum_u s_u</c>, the same
    /// quantity as <see cref="SharpeRatioPortfolioObjective{T}.L1Penalty"/>: the scores are non-negative, so it is
    /// their L1 norm. The Sharpe term does not change when every score is scaled together, so the penalty decides
    /// how the scores shrink, and a firm whose score reaches zero leaves the portfolio.
    /// </para>
    /// <para>
    /// <c>ln(mu_p)</c> is undefined for a losing allocation, a case the paper does not address. Here
    /// <c>mu_p</c> is replaced by its smooth positive part <c>tau * softplus(mu_p / tau)</c> with
    /// <c>tau = 1e-4</c>. That equals <c>mu_p</c> for any profitable allocation, and for a losing one it still
    /// gives a gradient that raises the mean. A host-side branch would instead be frozen into the compiled plan.
    /// </para>
    /// </remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(
        Tensor<T> input, Tensor<T> target)
    {
        Guard.NotNull(input);
        Guard.NotNull(target);
        var normalized = NormalizeInputShape(input);
        double l1 = _options.L1Regularization;
        var graphLayers = Layers.OfType<IGraphConvolutionLayer<T>>().ToList();

        if (normalized.Rank == 2)
        {
            int assets = normalized.Shape[1];
            bool holdingPeriod = target.Rank == 2 && target.Shape[1] == assets;
            bool supervised = !holdingPeriod && target.Length == assets;
            if (!holdingPeriod && !supervised)
                return null;
            if (holdingPeriod && target.Shape[0] < 2)
                throw new ArgumentException(
                    "The holding period needs at least two return steps: the Sharpe ratio divides by their volatility.",
                    nameof(target));

            var (tokens, adjacency) = PrepareWindowStep(normalized, graphLayers);
            var data = adjacency is null ? new[] { tokens, target } : new[] { tokens, target, adjacency };
            return new[]
            {
                new AiDotNet.Training.TrainingObjective<T>(data, views =>
                {
                    Tensor<T>? stepAdjacency = views.Count > 2 ? views[2] : null;
                    if (stepAdjacency is not null)
                    {
                        using var stepGraph = AiDotNet.NeuralNetworks.Layers.GraphStepAdjacency<T>.Enter(stepAdjacency);
                        foreach (var graphLayer in graphLayers) graphLayer.SetAdjacencyMatrix(stepAdjacency);
                        return supervised
                            ? SupervisedTrainingLoss(views[0], views[1], assets, l1)
                            : SharpeTrainingLoss(views[0], views[1], assets, l1);
                    }

                    return supervised
                        ? SupervisedTrainingLoss(views[0], views[1], assets, l1)
                        : SharpeTrainingLoss(views[0], views[1], assets, l1);
                })
                {
                    Parameters = () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                    AfterStep = () =>
                    {
                        if (adjacency is not null)
                            foreach (var graphLayer in graphLayers) graphLayer.SetAdjacencyMatrix(adjacency);
                    },
                },
            };
        }

        if (normalized.Rank != 3)
            throw new ArgumentException(
                $"GraphAttentionPortfolio expects a [lookback, assets] window or [batch, lookback, assets] batch; got rank {normalized.Rank}.",
                nameof(input));

        int batch = normalized.Shape[0];
        int batchSteps = normalized.Shape[1];
        int batchAssets = normalized.Shape[2];
        bool batchHolding = target.Rank == 3 && target.Shape[0] == batch && target.Shape[2] == batchAssets;
        bool batchSupervised = !batchHolding
            && ((target.Rank == 2 && target.Shape[0] == batch && target.Shape[1] == batchAssets)
                || (target.Rank == 3 && target.Shape[0] == batch && target.Shape[1] == 1 && target.Shape[2] == batchAssets));
        if (!batchHolding && !batchSupervised)
            return null;
        if (batchHolding && target.Shape[1] < 2)
            throw new ArgumentException(
                "The holding period needs at least two return steps: the Sharpe ratio divides by their volatility.",
                nameof(target));

        var batchData = new List<Tensor<T>>(batch * (graphLayers.Count > 0 ? 2 : 1) + 1);
        Tensor<T>? lastAdjacency = null;
        for (int b = 0; b < batch; b++)
        {
            var window = Engine.Reshape(
                Engine.TensorNarrow(normalized, 0, b, 1).Contiguous(),
                new[] { batchSteps, batchAssets });
            var (tokens, adjacency) = PrepareWindowStep(window, graphLayers);
            batchData.Add(tokens);
            if (graphLayers.Count > 0 && adjacency is not null)
            {
                batchData.Add(adjacency);
                lastAdjacency = adjacency;
            }
        }
        batchData.Add(target);
        bool hasAdjacency = graphLayers.Count > 0;
        int stride = hasAdjacency ? 2 : 1;

        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(batchData.ToArray(), views =>
            {
                var batchTarget = views[views.Count - 1];
                Tensor<T>? totalLoss = null;
                for (int b = 0; b < batch; b++)
                {
                    var tokens = views[b * stride];
                    Tensor<T>? stepAdjacency = hasAdjacency ? views[(b * stride) + 1] : null;
                    var targetSlice = batchHolding
                        ? Engine.Reshape(Engine.TensorNarrow(batchTarget, 0, b, 1).Contiguous(),
                            new[] { batchTarget.Shape[1], batchAssets })
                        : Engine.Reshape(Engine.TensorNarrow(batchTarget, 0, b, 1).Contiguous(),
                            new[] { batchAssets });

                    Tensor<T> windowLoss;
                    if (stepAdjacency is not null)
                    {
                        using var stepGraph = AiDotNet.NeuralNetworks.Layers.GraphStepAdjacency<T>.Enter(stepAdjacency);
                        foreach (var graphLayer in graphLayers) graphLayer.SetAdjacencyMatrix(stepAdjacency);
                        windowLoss = batchSupervised
                            ? SupervisedTrainingLoss(tokens, targetSlice, batchAssets, l1)
                            : SharpeTrainingLoss(tokens, targetSlice, batchAssets, l1);
                    }
                    else
                    {
                        windowLoss = batchSupervised
                            ? SupervisedTrainingLoss(tokens, targetSlice, batchAssets, l1)
                            : SharpeTrainingLoss(tokens, targetSlice, batchAssets, l1);
                    }

                    totalLoss = totalLoss is null ? windowLoss : Engine.TensorAdd(totalLoss, windowLoss);
                }

                return batch > 1 && totalLoss is not null
                    ? Engine.TensorMultiplyScalar(totalLoss, NumOps.FromDouble(1.0 / batch))
                    : totalLoss ?? new Tensor<T>(Array.Empty<int>());
            })
            {
                Parameters = () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                AfterStep = () =>
                {
                    if (lastAdjacency is not null)
                        foreach (var graphLayer in graphLayers) graphLayer.SetAdjacencyMatrix(lastAdjacency);
                },
            },
        };
    }

    private (Tensor<T> Tokens, Tensor<T>? Adjacency) PrepareWindowStep(
        Tensor<T> window, List<IGraphConvolutionLayer<T>> graphLayers)
    {
        var tokens = AssetTokens(window);
        Tensor<T>? adjacency = graphLayers.Count > 0
            && graphLayers[0] is AiDotNet.NeuralNetworks.Layers.GraphAttentionLayer<T> gat
            ? gat.GetAdjacencyMatrix()
            : null;
        if (graphLayers.Count > 0 && adjacency is null)
        {
            int assets = window.Shape[1];
            adjacency = Engine.TensorEye<double>(assets).Cast<T>();
        }

        return (tokens, adjacency);
    }

    // The configured loss of the scores against per-asset targets, plus l1 * sum_u s_u.
    private Tensor<T> SupervisedTrainingLoss(Tensor<T> tokens, Tensor<T> scoreTargets, int assets, double l1)
    {
        var current = tokens;
        foreach (var layer in Layers) current = layer.Forward(current);
        if (current.Length != assets)
            throw new InvalidOperationException(
                $"The layer stack must map {assets} asset tokens to one score per asset; got " +
                $"[{string.Join(", ", current.Shape.ToArray())}].");

        var dataLoss = LossFunction.ComputeTapeLoss(Engine.Reshape(current, scoreTargets.Shape.ToArray()), scoreTargets);
        if (l1 <= 0.0)
            return Engine.Reshape(dataLoss, Array.Empty<int>());
        var scores = Engine.TensorReLU(Engine.Reshape(current, new[] { assets }));
        var penalty = Engine.TensorMultiplyScalar(Engine.ReduceSum(scores, new[] { 0 }, true), NumOps.FromDouble(l1));
        return Engine.ReduceSum(Engine.TensorAdd(Engine.Reshape(dataLoss, new[] { 1 }), penalty), new[] { 0 }, false);
    }

    // -ln(mu_p) + ln(sigma_p) + l1 * sum_u s_u, built from engine operations so the tape differentiates it.
    private Tensor<T> SharpeTrainingLoss(Tensor<T> tokens, Tensor<T> holdingReturns, int assets, double l1)
    {
        var current = tokens;
        foreach (var layer in Layers) current = layer.Forward(current);
        if (current.Length != assets)
            throw new InvalidOperationException(
                $"The layer stack must map {assets} asset tokens to one score per asset; got " +
                $"[{string.Join(", ", current.Shape.ToArray())}].");

        // Smooth softplus surrogate (1/beta)*softplus(beta*z) closely tracks ReLU(z) for positive scores
        // while keeping strictly positive gradient sigmoid(beta*z) > 0 everywhere so small asset universes
        // never hit dead-ReLU collapse; losing firms are driven to z < 0 where inference ReLU emits exact 0.
        const double sharpness = 4.0;
        var raw = Engine.Reshape(current, new[] { assets, 1 });                                        // [assets, 1]
        var scores = Engine.TensorMultiplyScalar(
            Engine.Softplus(Engine.TensorMultiplyScalar(raw, NumOps.FromDouble(sharpness))),
            NumOps.FromDouble(1.0 / sharpness));                                                       // [assets, 1]
        // w_u = (s_u + eps / A) / (sum_v s_v + eps): s_u / sum_v s_v once any score is positive, and the equal
        // weighting SharpeRatioPortfolioObjective.Allocate falls back to when every score is zero. Normalising by
        // sum_v s_v + eps alone gave the all-zero allocation a zero portfolio return with zero volatility, whose
        // ln(sigma_p) made "hold nothing" the loss's minimum.
        var total = Engine.TensorAddScalar(Engine.ReduceSum(scores, new[] { 0 }, true), NumOps.FromDouble(LossEpsilon));
        var shares = Engine.TensorAddScalar(scores, NumOps.FromDouble(LossEpsilon / assets));
        var weights = Engine.TensorDivide(shares, Engine.TensorBroadcastTo(total, new[] { assets, 1 }));
        int horizon = holdingReturns.Shape[0];
        var portfolio = Engine.TensorMatMul(holdingReturns, weights);                                    // [horizon, 1]

        var mean = Engine.ReduceMean(portfolio, new[] { 0 }, true);                                     // [1, 1]
        var centered = Engine.TensorSubtract(portfolio, Engine.TensorBroadcastTo(mean, new[] { horizon, 1 }));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), new[] { 0 }, true);
        var volatility = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(LossEpsilon)));

        var tau = NumOps.FromDouble(MeanReturnSmoothing);
        var positiveMean = Engine.TensorMultiplyScalar(
            Engine.Softplus(Engine.TensorMultiplyScalar(mean, NumOps.FromDouble(1.0 / MeanReturnSmoothing))), tau);
        var logSharpeLoss = Engine.TensorSubtract(
            Engine.TensorLog(volatility),
            Engine.TensorLog(Engine.TensorAddScalar(positiveMean, NumOps.FromDouble(LossEpsilon))));

        var loss = l1 > 0.0
            ? Engine.TensorAdd(logSharpeLoss,
                Engine.TensorMultiplyScalar(Engine.ReduceSum(scores, new[] { 0 }, true), NumOps.FromDouble(l1)))
            : logSharpeLoss;
        return Engine.ReduceSum(loss, new[] { 0, 1 }, false);
    }

    /// <summary>
    /// Produces long-only, fully invested portfolio weights; sparse once trained (see DefineTrainingObjectives).
    /// </summary>
    /// <param name="marketData">Daily returns, shaped <c>[steps, assets]</c>.</param>
    /// <remarks>
    /// The network emits SCORES; <see cref="SharpeRatioPortfolioObjective{T}.Allocate"/> sum-normalises
    /// them. That is the paper's "Importance Layer" and it is deliberately not a softmax — a score of
    /// zero yields a weight of exactly zero, so the asset leaves the portfolio rather than receiving a
    /// sliver of capital that costs more to trade than it contributes.
    /// </remarks>
    public override Vector<T> OptimizePortfolio(Tensor<T> marketData)
    {
        Guard.NotNull(marketData);

        var scores = Predict(marketData).ToVector();

        // A custom architecture may widen the head; score the first NumAssets so the allocation length
        // always matches the universe rather than whatever shape came back.
        if (scores.Length > _options.NumAssets)
            scores = scores.Slice(0, _options.NumAssets);

        // A SHORT vector was previously passed through unchanged, producing an allocation with fewer
        // entries than the asset universe. Callers index weights by asset, so those weights silently
        // referred to the wrong assets from the first missing entry onward.
        if (scores.Length < _options.NumAssets)
        {
            throw new InvalidOperationException(
                $"The network produced {scores.Length} scores for a universe of "
                + $"{_options.NumAssets} assets. An allocation cannot be built from fewer scores than "
                + "assets; check that the architecture's output head matches NumAssets.");
        }

        return Objective.Allocate(scores);
    }

    /// <summary>
    /// The Sharpe ratio realized by an allocation over a return panel.
    /// </summary>
    public T RealizedSharpe(Vector<T> weights, Tensor<T> assetReturns)
    {
        Guard.NotNull(weights);
        Guard.NotNull(assetReturns);

        return Objective.SharpeRatio(Objective.PortfolioReturns(weights, assetReturns));
    }

    /// <summary>
    /// The training loss <c>-ln(mu_p) + ln(sigma_p)</c> for an allocation over a return panel.
    /// </summary>
    public T PortfolioLoss(Vector<T> weights, Tensor<T> assetReturns)
    {
        Guard.NotNull(weights);
        Guard.NotNull(assetReturns);

        return Objective.Loss(Objective.PortfolioReturns(weights, assetReturns));
    }
}
