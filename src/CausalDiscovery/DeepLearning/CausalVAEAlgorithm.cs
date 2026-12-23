using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.DeepLearning;

/// <summary>
/// CausalVAE — a variational autoencoder whose latent concepts cause each other through a learned graph.
/// </summary>
/// <remarks>
/// <para>
/// CausalVAE was made for images with labelled concepts. Here the columns of the table are both the observations and the
/// labels, so the graph between the concepts is the graph between the columns. An encoder gives each concept its own noise, a
/// linear structural model turns the noise into the concepts, a small network per concept rebuilds it from its causes, and a
/// decoder per concept rebuilds the row. The loss also predicts each label from the labels of its causes and penalizes cycles.
/// The columns are standardized first.
/// </para>
/// <para>
/// The graph matrix starts at zero, while the authors' program starts it from the known order of the concepts. The data alone
/// then have to give the direction. They do when an effect has several causes that are not linked to each other. In a chain or a
/// fork every direction fits equally well, so such links come back without a direction and with a notice. A method from the
/// NOTEARS family is the better choice when only a graph is needed.
/// </para>
/// <para>
/// A run can end without any edge. That is right for independent variables, but with the authors' start it also happened in 6
/// percent of the runs on data with edges, so such a graph comes with a notice.
/// <see cref="CausalDiscoveryOptions.RisingConceptStart"/> avoids it. Correct runs of the authors' own model on 1,000 rows, for
/// chain and fork without regard to directions, which the data cannot tell:
/// </para>
/// <list type="table">
/// <listheader><term>Data</term><description>Authors' start; rising start</description></listheader>
/// <item><term>Three variables with two edges (test data)</term><description>180 of 192; 192 of 192</description></item>
/// <item><term>Independent variables, no edge expected</term><description>64 of 64; 64 of 64</description></item>
/// <item><term>Two causes of one variable</term><description>not run; 64 of 64</description></item>
/// <item><term>Chain</term><description>not run; the right links in 51 of 64, one link too many in 13</description></item>
/// <item><term>Fork</term><description>not run; the right links in 64 of 64</description></item>
/// </list>
/// <para>
/// This implementation, with the rising start: 20 of 20 on the first row of the table (seeds 42 to 61) and 25 of 25 on two causes
/// of one variable.
/// </para>
/// <para>
/// An edge needs an entry of the graph matrix of at least the threshold. The authors give no threshold; the default, 0.3, is
/// that of the other methods here. The entries only rank the edges, so the weight of an edge is the slope of a linear
/// regression of the variable on its causes, in the units of the data. A link without a direction has one slope each way.
/// </para>
/// <para>
/// <b>For Beginners:</b> An autoencoder learns to squeeze data into a few hidden numbers and to rebuild the data from them.
/// This one also learns which of the hidden numbers influence each other, and that is the causal graph.
/// </para>
/// <para>
/// Reference: Yang et al. (2021), "CausalVAE: Disentangled Representation Learning via Neural Structural Causal Models", CVPR.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("CausalVAE: Disentangled Representation Learning via Neural Structural Causal Models", "https://openaccess.thecvf.com/content/CVPR2021/papers/Yang_CausalVAE_Disentangled_Representation_Learning_via_Neural_Structural_Causal_Models_CVPR_2021_paper.pdf", Year = 2021, Authors = "Mengyue Yang, Furui Liu, Zuozhu Liu, Xiaojian Ma, Zongqing Lu, Jun Zhu")]
public class CausalVAEAlgorithm<T> : DeepCausalBase<T>
{
    private const int BatchSize = 64;

    private readonly int _seed;
    private readonly bool _risingStart;

    /// <inheritdoc/>
    public override string Name => "CausalVAE";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    /// <inheritdoc/>
    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.RisingConceptStart;

    /// <summary>
    /// Initializes CausalVAE with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.HiddenUnits"/> (default 64), the units of the two hidden layers of the encoder
    /// and the decoders, <see cref="CausalDiscoveryOptions.MaxEpochs"/> or
    /// <see cref="CausalDiscoveryOptions.MaxIterations"/> (101), <see cref="CausalDiscoveryOptions.LearningRate"/> (0.001),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3), <see cref="CausalDiscoveryOptions.RisingConceptStart"/> (false)
    /// and <see cref="CausalDiscoveryOptions.Seed"/>.
    /// </param>
    public CausalVAEAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxEpochs = 101;
        EdgeThreshold = 0.3;
        ApplyDeepOptions(options);
        if (MaxEpochs < 1) throw new ArgumentException("MaxEpochs must be at least 1.", nameof(options));
        _seed = options?.Seed ?? 42;
        _risingStart = options?.RisingConceptStart ?? false;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows, d = data.Columns;
        var table = Tensor<T>.FromMatrix(data);
        var rows = CausalTensorHelpers.ToDoubles(table);
        for (int j = 0; j < d; j++)
        {
            double mean = 0, variance = 0;
            for (int k = j; k < rows.Length; k += d) mean += rows[k] / n;
            for (int k = j; k < rows.Length; k += d) variance += (rows[k] - mean) * (rows[k] - mean) / n;
            double scale = variance > 0 ? Math.Sqrt(variance) : 1;
            for (int k = j; k < rows.Length; k += d) rows[k] = (rows[k] - mean) / scale;
        }

        var random = RandomHelper.CreateSeededRandom(_seed);
        var model = new CausalVaeModel(d, HiddenUnits, random, _risingStart);
        model.Train(rows, MaxEpochs, BatchSize, LearningRate, random);

        var graph = model.Graph;
        for (int k = 0; k < graph.Length; k++)
            if (!(Math.Abs(graph[k]) >= EdgeThreshold)) graph[k] = 0;
        var edges = ProjectToAcyclic(new Tensor<T>(ConversionsHelper.FromDoubles<T>(graph), new[] { d, d }).ToMatrix());

        // A linear model with normal noise fits every direction of an edge equally well unless a collider settles it.
        var dag = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                dag[i, j] = !NumOps.Equals(edges[i, j], NumOps.Zero);
        var settled = EquivalenceClassOf(dag);
        var marks = new EdgeEndpoint[d, d];
        int open = 0;
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (!settled[i, j]) continue;
                marks[i, j] = settled[j, i] ? EdgeEndpoint.Tail : EdgeEndpoint.Arrow;
                if (!settled[j, i]) marks[j, i] = EdgeEndpoint.Tail;
                else if (i < j) open++;
            }
        }

        if (edges.ToArray().All(entry => NumOps.Equals(entry, NumOps.Zero)))
        {
            AddNotice($"{Name} found no edge. That is right when the variables do not influence each other."
                + (_risingStart ? "" : " But about 6 percent of the runs miss a graph that is there; "
                    + $"{nameof(CausalDiscoveryOptions.RisingConceptStart)} = true avoided that in every test run."));
        }

        if (open > 0)
        {
            AddNotice($"{Name} left {open} of its links without a direction, because the data fit both directions equally well. "
                + "Only a variable with several causes that are not linked to each other settles directions.");
        }

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(ComputeStatistics(data), marks);
    }
}
