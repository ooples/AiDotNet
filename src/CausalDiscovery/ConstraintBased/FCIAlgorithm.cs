using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ConstraintBased;

/// <summary>
/// FCI (Fast Causal Inference) — constraint-based discovery with latent confounders.
/// </summary>
/// <remarks>
/// <para>
/// FCI extends the PC algorithm to handle latent (unmeasured) variables. It outputs a
/// Partial Ancestral Graph (PAG) which uses different edge marks (→, ←→, o→) to indicate
/// whether edges are definitely directed, bidirected (due to a latent common cause), or uncertain.
/// </para>
/// <para>
/// <b>For Beginners:</b> Sometimes two variables appear related not because one causes the other,
/// but because a hidden third variable causes both. FCI can detect this pattern.
/// </para>
/// <para>
/// Reference: Spirtes, Glymour, and Scheines (2000), "Causation, Prediction, and Search".
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Causation, Prediction, and Search", "https://doi.org/10.7551/mitpress/1754.001.0001", Year = 2000, Authors = "Peter Spirtes, Clark Glymour, Richard Scheines")]
public class FCIAlgorithm<T> : ConstraintBasedBase<T>
{
    /// <inheritdoc/>
    public override string Name => "FCI";

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => true;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    public FCIAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyConstraintOptions(options);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;

        // Phase 1: Skeleton discovery (same as PC)
        var adj = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                adj[i, j] = (i != j);

        var sepSets = new Dictionary<(int, int), List<int>>();

        for (int condSize = 0; condSize <= MaxConditioningSetSize; condSize++)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = i + 1; j < d; j++)
                {
                    if (!adj[i, j]) continue;

                    var neighbors = GetAllNeighbors(adj, i, d).Where(k => k != j).ToList();
                    if (neighbors.Count < condSize) continue;

                    foreach (var condSet in GetCombinations(neighbors, condSize))
                    {
                        if (TestCI(data, i, j, condSet, Alpha))
                        {
                            adj[i, j] = false;
                            adj[j, i] = false;
                            sepSets[(i, j)] = condSet;
                            sepSets[(j, i)] = condSet;
                            break;
                        }
                    }
                }
            }
        }

        // Phase 2: Orient v-structures
        // PAG edge types: 0=no edge, 1=tail (—), 2=arrowhead (→), 3=circle (o)
        var edgeMark = new int[d, d]; // edgeMark[i,j] = mark at j end of edge i—j
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (adj[i, j]) edgeMark[i, j] = 3; // circle by default

        // Orient unshielded colliders: i *→ k ←* j
        for (int k = 0; k < d; k++)
        {
            for (int i = 0; i < d; i++)
            {
                if (i == k || !adj[i, k]) continue;
                for (int j = i + 1; j < d; j++)
                {
                    if (j == k || !adj[j, k] || adj[i, j]) continue;
                    if (sepSets.TryGetValue((i, j), out var sepSet) && sepSet.Contains(k))
                        continue;

                    edgeMark[i, k] = 2;
                    edgeMark[k, i] = 1;
                    edgeMark[j, k] = 2;
                    edgeMark[k, j] = 1;
                }
            }
        }

        // Phase 3: FCI orientation rules (R1-R4)
        bool changed = true;
        while (changed)
        {
            changed = false;

            // R1: If i *→ j o—* k, and i and k not adjacent, orient j *→ k
            for (int j = 0; j < d; j++)
            {
                for (int i = 0; i < d; i++)
                {
                    if (!adj[i, j] || edgeMark[i, j] != 2) continue;
                    for (int k = 0; k < d; k++)
                    {
                        if (k == i || k == j || !adj[j, k]) continue;
                        if (adj[i, k]) continue;
                        if (edgeMark[j, k] == 3)
                        {
                            edgeMark[j, k] = 2;
                            changed = true;
                        }
                    }
                }
            }

            // R2: If i → j *→ k or i *→ j → k, and i *—o k, orient i *→ k
            for (int i = 0; i < d; i++)
            {
                for (int k = 0; k < d; k++)
                {
                    if (!adj[i, k] || edgeMark[i, k] != 3) continue;
                    for (int j = 0; j < d; j++)
                    {
                        if (j == i || j == k || !adj[i, j] || !adj[j, k]) continue;
                        bool case1 = edgeMark[i, j] == 2 && edgeMark[j, i] == 1 && edgeMark[j, k] == 2;
                        bool case2 = edgeMark[i, j] == 2 && edgeMark[j, k] == 2 && edgeMark[k, j] == 1;
                        if (case1 || case2)
                        {
                            edgeMark[i, k] = 2;
                            edgeMark[k, i] = 1;
                            changed = true;
                        }
                    }
                }
            }

            // R3: If i *→ j ←* k, i *—o l o—* k, i and k not adjacent, l *—o j, orient l *→ j
            for (int j = 0; j < d; j++)
            {
                for (int i = 0; i < d; i++)
                {
                    if (!adj[i, j] || edgeMark[i, j] != 2) continue;
                    for (int k = 0; k < d; k++)
                    {
                        if (k <= i || !adj[k, j] || edgeMark[k, j] != 2 || adj[i, k]) continue;
                        for (int l = 0; l < d; l++)
                        {
                            if (l == i || l == j || l == k) continue;
                            if (!adj[i, l] || !adj[k, l] || !adj[l, j]) continue;
                            if (edgeMark[l, j] != 3) continue;
                            edgeMark[l, j] = 2;
                            edgeMark[j, l] = 1;
                            changed = true;
                        }
                    }
                }
            }

            // R4 (simplified discriminating path approximation)
            for (int j = 0; j < d; j++)
            {
                for (int k = 0; k < d; k++)
                {
                    if (!adj[j, k] || edgeMark[j, k] != 3) continue;
                    for (int i = 0; i < d; i++)
                    {
                        if (i == j || i == k) continue;
                        if (!adj[i, j] || edgeMark[i, j] != 2 || edgeMark[j, i] != 1) continue;
                        if (!adj[i, k]) continue;
                        if (edgeMark[j, k] == 3)
                        {
                            edgeMark[j, k] = 2;
                            edgeMark[k, j] = 1;
                            changed = true;
                        }
                    }
                }
            }
        }

        // Build weighted adjacency from PAG using Matrix<T>
        // i → j (arrowhead at j) keeps |corr|; an uncertain mark keeps half of it.
        var arrowMask = new bool[d * d];
        var uncertainMask = new bool[d * d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                // A tail at j carries no weight from i to j, except on an undirected (tail-tail) edge,
                // which keeps |corr| in both directions.
                arrowMask[i * d + j] = adj[i, j] && (edgeMark[i, j] == 2 || (edgeMark[i, j] == 1 && edgeMark[j, i] == 1));
                uncertainMask[i * d + j] = adj[i, j] && edgeMark[i, j] == 3;
            }
        }

        var absCorrelation = ComputeAbsoluteCorrelationMatrix(data);
        var halfCorrelation = Engine.TensorMultiplyScalar(
            Tensor<T>.FromMatrix(absCorrelation), NumOps.FromDouble(0.5)).ToMatrix();
        var W = Engine.TensorAdd(
            Tensor<T>.FromMatrix(ApplyEdgeMask(arrowMask, absCorrelation)),
            Tensor<T>.FromMatrix(ApplyEdgeMask(uncertainMask, halfCorrelation))).ToMatrix();

        // The PAG's endpoint marks: edgeMark[i, j] is the mark at the j end (1 tail, 2 arrowhead, 3 circle).
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (i != j && adj[i, j])
                    marks[i, j] = edgeMark[i, j] switch
                    {
                        1 => EdgeEndpoint.Tail,
                        2 => EdgeEndpoint.Arrow,
                        _ => EdgeEndpoint.Circle
                    };
        DiscoveredEdgeMarks = marks;

        return W;
    }

    private static List<int> GetAllNeighbors(bool[,] adj, int node, int d)
    {
        var neighbors = new List<int>();
        for (int k = 0; k < d; k++)
            if (k != node && adj[node, k])
                neighbors.Add(k);
        return neighbors;
    }

}
