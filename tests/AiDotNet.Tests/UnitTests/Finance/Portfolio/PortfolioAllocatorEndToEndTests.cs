using System;
using AiDotNet.Finance.Portfolio;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance.Portfolio;

/// <summary>
/// End-to-end checks that the two portfolio allocators' NETWORK HEADS agree with their allocation
/// layers.
/// </summary>
/// <remarks>
/// <para>
/// These exist because component-level tests could not catch the mismatch they cover. Both models
/// originally shared a layer factory whose output head ended in a softmax, and both allocation layers
/// were verified in isolation by calling them with hand-built scores. The assembled models were
/// nonetheless wrong:
/// </para>
/// <list type="bullet">
/// <item>SIT applied a tempered softmax on top of a softmax head, so its temperature acted on values
/// already squashed into (0, 1) and summing to 1.</item>
/// <item>GAT's sum-normalizing allocation could never emit an exact zero, because a softmax head
/// cannot produce one — losing the sparsity the paper rejected softmax to obtain.</item>
/// </list>
/// <para>
/// The lesson these encode: a component test that supplies its own inputs cannot verify what the
/// network actually hands the component.
/// </para>
/// </remarks>
public class PortfolioAllocatorEndToEndTests
{
    private const int Assets = 12;

    private static Tensor<double> Panel(int steps, int assets, int seed)
    {
        var t = new Tensor<double>(new[] { steps, assets });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < t.Length; i++) t[i] = (rng.NextDouble() * 0.04) - 0.02;
        return t;
    }

    private static double Sum(Vector<double> v)
    {
        double s = 0.0;
        for (int i = 0; i < v.Length; i++) s += v[i];
        return s;
    }

    // ------------------------------------------------------------ SIT

    [Fact]
    public void SitNetworkHeadEmitsRawScoresNotADistribution()
    {
        // The head must be LINEAR: SIT's objective applies softmax(scores / tau) itself. If the head
        // also softmaxed, its output would already sum to 1 and tau would be operating on a
        // distribution — making the paper's reported optimum near tau = 1.3 meaningless.
        var options = new SignatureInformedTransformerOptions<double> { NumAssets = Assets, LookbackWindow = 30 };
        var model = new SignatureInformedTransformer<double>(options);

        var scores = model.Predict(Panel(30, Assets, 3)).ToVector();

        double sum = 0.0;
        bool anyNegative = false;
        for (int i = 0; i < Math.Min(scores.Length, Assets); i++)
        {
            sum += scores[i];
            if (scores[i] < 0.0) anyNegative = true;
        }

        // A softmax head would give exactly 1.0 here and no negative entries. Either signal alone is
        // enough to prove the head is not normalizing.
        bool looksLikeADistribution = Math.Abs(sum - 1.0) < 1e-6 && !anyNegative;
        Assert.False(looksLikeADistribution,
            $"SIT's head appears to already normalize (sum={sum:R}, anyNegative={anyNegative}); " +
            "the tempered softmax in the objective would then be applied twice.");
    }

    [Fact]
    public void SitProducesAValidLongOnlyFullyInvestedAllocation()
    {
        var options = new SignatureInformedTransformerOptions<double> { NumAssets = Assets, LookbackWindow = 30 };
        var model = new SignatureInformedTransformer<double>(options);

        var w = model.OptimizePortfolio(Panel(30, Assets, 5));

        Assert.Equal(Assets, w.Length);
        for (int i = 0; i < w.Length; i++)
        {
            Assert.False(double.IsNaN(w[i]) || double.IsInfinity(w[i]), $"weight {i} is non-finite.");
            Assert.True(w[i] > 0.0, $"weight {i} = {w[i]} is not long-only.");
        }
        Assert.Equal(1.0, Sum(w), 8);
    }

    [Fact]
    public void SitTemperatureChangesTheRealizedConcentration()
    {
        // With a linear head the temperature has its intended effect end to end: a small tau
        // concentrates the allocation. Under a double softmax the scores would already be flattened
        // into a distribution and this spread would shrink dramatically.
        var input = Panel(30, Assets, 11);

        var concentrated = new SignatureInformedTransformer<double>(
            new SignatureInformedTransformerOptions<double>
            { NumAssets = Assets, LookbackWindow = 30, Temperature = 0.05 });
        var diffuse = new SignatureInformedTransformer<double>(
            new SignatureInformedTransformerOptions<double>
            { NumAssets = Assets, LookbackWindow = 30, Temperature = 50.0 });
        diffuse.UpdateParameters(concentrated.GetParameters());   // same weights, only tau differs

        var wc = concentrated.OptimizePortfolio(input);
        var wd = diffuse.OptimizePortfolio(input);

        double spreadC = Max(wc) - Min(wc);
        double spreadD = Max(wd) - Min(wd);

        Assert.True(spreadC > spreadD,
            $"A lower temperature must concentrate the allocation; got spread {spreadC:R} vs {spreadD:R}.");
    }

    // ------------------------------------------------------------ GAT

    private const int GatTrainingSteps = 80;
    private static readonly int[] GatSeeds = { 1, 2, 3, 4, 5 };

    // A return panel whose firms keep their own drift: the first three earn +0.2% a day, the rest lose 0.1%, with
    // 1% daily noise. The holding period follows the window, so a model can learn from a window which firms to hold.
    private static Tensor<double> DriftPanel(int steps, int seed)
    {
        var t = new Tensor<double>(new[] { steps, Assets });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int s = 0; s < steps; s++)
            for (int a = 0; a < Assets; a++)
                t[s, a] = (a < 3 ? 0.002 : -0.001) + ((rng.NextDouble() - 0.5) * 0.02);
        return t;
    }

    private static Tensor<double> Rows(Tensor<double> panel, int start, int count)
    {
        var rows = new Tensor<double>(new[] { count, Assets });
        for (int s = 0; s < count; s++)
            for (int a = 0; a < Assets; a++)
                rows[s, a] = panel[start + s, a];
        return rows;
    }

    // Trains a small seeded GAT with the paper's objective (negative log Sharpe plus L1 on the scores) on one window
    // and the holding period after it, then returns how many firms the trained allocation holds.
    private static int TrainedActivePositions(int seed, double l1)
    {
        var (model, window) = TrainedGat(seed, l1);
        return model.Objective.ActivePositions(model.OptimizePortfolio(window));
    }

    // The L1 norm of the trained network's scores, the quantity the L1 penalty acts on.
    private static double TrainedScoreL1Norm(int seed, double l1)
    {
        var (model, window) = TrainedGat(seed, l1);
        var scores = model.Predict(window).ToVector();
        double norm = 0.0;
        for (int i = 0; i < scores.Length; i++) norm += Math.Abs(scores[i]);
        return norm;
    }

    private static (GraphAttentionPortfolio<double> Model, Tensor<double> Window) TrainedGat(int seed, double l1)
    {
        var options = new GraphAttentionPortfolioOptions<double>
        {
            NumAssets = Assets, CorrelationWindow = 40, Seed = seed, L1Regularization = l1, DropoutRate = 0.0,
        };
        var model = new GraphAttentionPortfolio<double>(options);
        var panel = DriftPanel(60, seed);
        var window = Rows(panel, 0, 40);
        var holding = Rows(panel, 40, 20);
        for (int step = 0; step < GatTrainingSteps; step++) model.Train(window, holding);
        return (model, window);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GatProducesASparseAllocationOnceTrained()
    {
        await System.Threading.Tasks.Task.Yield();
        // THE property the paper chose its allocation layer for. The head is ReLU, so scores contain exact zeros, and
        // sum-normalisation turns those into exact zero weights, dropping firms entirely. A softmax head cannot emit
        // a zero, so every firm would be held: the "many tiny holdings" the paper rejected softmax to avoid. In the
        // paper the zeros come from training (the L1 penalty on the scoring layer under the Sharpe loss), not from
        // the untrained architecture, so every seed is trained before it is judged.
        foreach (int seed in GatSeeds)
        {
            int active = TrainedActivePositions(seed, l1: 1e-3);
            Assert.True(active < Assets,
                $"Seed {seed}: the trained GAT held all {Assets} firms. Training under the Sharpe loss with L1 on the " +
                "scores must be able to exclude firms; a softmax output head would produce exactly this symptom.");
            Assert.True(active >= 1, $"Seed {seed}: at least one position must be held.");
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task GatL1RegularizationShrinksTheTrainedScores()
    {
        await System.Threading.Tasks.Task.Yield();
        // L1Regularization is read by training: the LASSO term on the scoring layer must shrink the trained scores'
        // L1 norm against the same seeds trained without it. (On this panel the Sharpe loss through the ReLU head
        // already zeroes the losing firms with L1 = 0, so the count of held firms is not what the penalty changes
        // here; the magnitude it penalises is.)
        foreach (int seed in GatSeeds)
        {
            double withoutL1 = TrainedScoreL1Norm(seed, l1: 0.0);
            double withL1 = TrainedScoreL1Norm(seed, l1: 1e-2);
            Assert.True(withL1 < 0.5 * withoutL1,
                $"Seed {seed}: the trained scores' L1 norm was {withL1:G4} with L1 = 1e-2 against {withoutL1:G4} with " +
                "L1 = 0; the penalty does not reach the scoring layer.");
        }
    }

    [Fact]
    public void GatRejectsABatchOfWindowsInsteadOfTrainingOnRawPanels()
    {
        // The stack reads per-window asset tokens and that window's graph; a [batch, lookback, assets] tensor fed to
        // the standard step would reach the graph-attention layer as raw node features (or train on a stale graph).
        var options = new GraphAttentionPortfolioOptions<double> { NumAssets = Assets, CorrelationWindow = 40, Seed = 11 };
        var model = new GraphAttentionPortfolio<double>(options);
        var batch = new Tensor<double>(new[] { 2, 40, Assets });
        var holding = new Tensor<double>(new[] { 2, 20, Assets });

        Assert.ThrowsAny<ArgumentException>(() => model.Train(batch, holding));
    }

    [Fact]
    public void GatAllocationIsStillLongOnlyAndFullyInvested()
    {
        var options = new GraphAttentionPortfolioOptions<double> { NumAssets = Assets, CorrelationWindow = 40, Seed = 11 };
        var model = new GraphAttentionPortfolio<double>(options);

        var w = model.OptimizePortfolio(Panel(40, Assets, 9));

        for (int i = 0; i < w.Length; i++)
        {
            Assert.False(double.IsNaN(w[i]) || double.IsInfinity(w[i]), $"weight {i} is non-finite.");
            Assert.True(w[i] >= 0.0, $"weight {i} = {w[i]} is short.");
        }
        Assert.Equal(1.0, Sum(w), 8);
    }

    [Fact]
    public void GatBuildsAPlanarGraphFromRealReturns()
    {
        // The graph pipeline end to end: returns -> volatility -> distance correlation -> TMFG.
        var options = new GraphAttentionPortfolioOptions<double>
        { NumAssets = Assets, CorrelationWindow = 60, VolatilityLookback = 10, Seed = 11 };
        var model = new GraphAttentionPortfolio<double>(options);

        var edges = model.BuildGraph(Panel(60, Assets, 13));
        Assert.Equal(3 * (Assets - 2), edges.Count);

        var adjacency = model.BuildAdjacency(Panel(60, Assets, 13));
        Assert.Equal(new[] { Assets, Assets }, adjacency.Shape.ToArray());
        for (int i = 0; i < Assets; i++)
            Assert.Equal(1.0, adjacency[(i * Assets) + i], 10);   // self-loops present
    }

    [Fact]
    public void GatRealizedSharpeAndLossAreConsistent()
    {
        var options = new GraphAttentionPortfolioOptions<double> { NumAssets = Assets, CorrelationWindow = 40, Seed = 11 };
        var model = new GraphAttentionPortfolio<double>(options);

        var returns = Panel(40, Assets, 21);
        var w = model.OptimizePortfolio(returns);

        double sharpe = model.RealizedSharpe(w, returns);
        double loss = model.PortfolioLoss(w, returns);

        Assert.False(double.IsNaN(sharpe) || double.IsInfinity(sharpe), $"Sharpe is non-finite: {sharpe}");
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"Loss is non-finite: {loss}");

        // loss = -ln(Sharpe) whenever the Sharpe ratio is positive.
        if (sharpe > 0.0) Assert.Equal(-Math.Log(sharpe), loss, 6);
    }

    private static double Max(Vector<double> v)
    {
        double m = double.NegativeInfinity;
        for (int i = 0; i < v.Length; i++) m = Math.Max(m, v[i]);
        return m;
    }

    private static double Min(Vector<double> v)
    {
        double m = double.PositiveInfinity;
        for (int i = 0; i < v.Length; i++) m = Math.Min(m, v[i]);
        return m;
    }
}
