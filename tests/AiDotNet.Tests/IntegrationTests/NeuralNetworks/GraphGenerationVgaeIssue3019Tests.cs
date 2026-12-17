using System;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Issue #3019 item 7: GraphGenerationModel is the VGAE of Kipf and Welling 2016. Every encoder layer and both heads
/// propagate with Â = D̃^-1/2 (A + I) D̃^-1/2 (μ = Â ReLU(Â X W0 + b0) W_μ), and the KL is averaged over the N²
/// adjacency entries like the reconstruction term. Expected values from numpy with
/// w(k, a) = a·sin(0.7548776662466927k + 0.3).
/// </summary>
public class GraphGenerationVgaeIssue3019Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    private static void Fill(GraphGenerationModel<double> model, string field, int offset)
    {
        var tensor = typeof(GraphGenerationModel<double>).GetField(field, BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(model)
            as Tensor<double> ?? throw new InvalidOperationException(field + " not found.");
        for (int i = 0; i < tensor.Length; i++) tensor[i] = W(offset + i, 1.0);
    }

    private static (GraphGenerationModel<double> Model, Tensor<double> X, Tensor<double> A) Build()
    {
        var model = new GraphGenerationModel<double>(options: new GraphGenerationModelOptions
        {
            InputFeatures = 3, HiddenDim = 4, LatentDim = 2, NumEncoderLayers = 1,
        });
        var gcn = new double[16];
        for (int k = 0; k < gcn.Length; k++) gcn[k] = W(k, 1.0);
        model.Layers[0].SetParameters(new Vector<double>(gcn));
        Fill(model, "_meanWeights", 200);
        Fill(model, "_logVarWeights", 300);

        var x = new Tensor<double>(new[] { 5, 3 });
        for (int i = 0; i < x.Length; i++) x[i] = W(5000 + i, 1.0);
        var a = new Tensor<double>(new[] { 5, 5 });
        foreach (var (i, j) in new[] { (0, 1), (1, 2), (2, 3), (1, 3), (3, 4) }) { a[i, j] = 1.0; a[j, i] = 1.0; }
        return (model, x, a);
    }

    [Fact(Timeout = 120000)]
    public async Task Encode_PropagatesWithTheNormalizedAdjacency_InEveryLayerAndBothHeads()
    {
        await Task.Yield();
        var (model, x, a) = Build();

        var (mean, logVar) = model.Encode(x, a);

        double[] expectedMean =
        {
            0.0012057168464332667, 0.0024686368522100002, 0.02240015650480021, 0.04586304985834992, 0.025155897350519617,
            0.05150527292839128, 0.033942728002623386, 0.06949581028057246, 0.03578305258200132, 0.07326377046966623,
        };
        double[] expectedLogVar =
        {
            0.0014084507681474201, 0.002536049722865861, 0.02616660597314999, 0.04711546567852874, 0.02938570780659488,
            0.052911765057400896, 0.03964999035199251, 0.07139358316092723, 0.041799754266408286, 0.07526443779261038,
        };
        for (int i = 0; i < expectedMean.Length; i++)
        {
            Assert.Equal(expectedMean[i], mean[i], 12);
            Assert.Equal(expectedLogVar[i], logVar[i], 12);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ComputeLoss_AveragesTheKlOverTheAdjacencyEntries()
    {
        await Task.Yield();
        var (model, x, a) = Build();
        var (mean, _) = model.Encode(x, a);

        var identity = new Tensor<double>(new[] { 5, 5 });
        for (int i = 0; i < 5; i++) identity[i, i] = 1.0;
        double loss = model.ComputeLoss(model.Decode(mean), identity);

        // numpy: mean BCE over the 25 entries + 0.5·sum(exp(lv) + mu² - 1 - lv) / N².
        Assert.Equal(0.6944468924225111, loss, 10);
    }
}
