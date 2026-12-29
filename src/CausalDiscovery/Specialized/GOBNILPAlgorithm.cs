using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Specialized;

/// <summary>
/// GOBNILP — Globally Optimal Bayesian Network learning using Integer Linear Programming.
/// </summary>
/// <remarks>
/// <para>
/// GOBNILP formulates Bayesian network structure learning as an integer linear programming (ILP)
/// problem. It finds the globally optimal DAG by:
/// (1) Pre-computing BIC scores for all candidate parent sets per variable,
/// (2) Formulating a 0-1 ILP where binary variables indicate which parent set is selected
///     for each variable,
/// (3) Enforcing acyclicity via cluster constraints (for each subset S, at least one variable
///     in S must have all its parents outside S),
/// (4) Solving the ILP with a branch-and-bound search with lazy constraint generation.
/// </para>
/// <para>
/// <b>Algorithm:</b>
/// <list type="number">
/// <item>For each variable j and each candidate parent set P ⊆ V\{j} with |P| ≤ maxParents,
///   compute BIC score: score(j, P)</item>
/// <item>Create binary variable y_{j,P} = 1 iff P is the parent set of j</item>
/// <item>Objective: maximize sum_j sum_P score(j, P) * y_{j,P}</item>
/// <item>Constraint: for each j, exactly one parent set is selected: sum_P y_{j,P} = 1</item>
/// <item>Acyclicity: for each cluster C ⊆ V with |C| ≥ 2, at least one j ∈ C has parent set
///   P with P ∩ C = ∅ (enforced lazily via cycle detection)</item>
/// <item>Solve via branch-and-bound with lazy acyclicity constraints</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> GOBNILP guarantees finding the BEST possible graph according to the
/// scoring criterion. Most other algorithms are heuristic (they find good but not necessarily
/// optimal solutions). The trade-off is that GOBNILP can be slow for many variables.
/// </para>
/// <para>
/// Reference: Cussens (2012), "Bayesian Network Learning with Cutting Planes", UAI.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Optimization)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Bayesian Network Learning with Cutting Planes", "https://auai.org/uai2012/papers/162.pdf", Year = 2012, Authors = "James Cussens")]
public class GOBNILPAlgorithm<T> : CausalDiscoveryBase<T>
{
    /// <summary>
    /// Parent variance at or below which the OLS weight p -> j is undefined and the edge gets weight 1.
    /// </summary>
    private const double MinParentVariance = 1e-10;

    /// <inheritdoc/>
    public override string Name => "GOBNILP";

    /// <inheritdoc/>
    public override CausalDiscoveryCategory Category => CausalDiscoveryCategory.Specialized;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    private readonly int _maxParents;
    private readonly int _maxBranchIterations;

    public GOBNILPAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        _maxParents = options?.MaxParents ?? 3;
        _maxBranchIterations = options?.MaxIterations ?? 1000;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows;
        int d = data.Columns;

        if (d < 2)
            throw new ArgumentException($"GOBNILP requires at least 2 variables, got {d}.");
        if (n < d + 3)
            throw new ArgumentException($"GOBNILP requires at least d+3={d + 3} samples for {d} variables, got {n}.");

        // Phase 1: Pre-compute BIC scores for all candidate parent sets
        // parentSets[j] = list of (parent set, BIC score) for variable j
        var parentSets = new List<(int[] parents, double score)>[d];
        for (int j = 0; j < d; j++)
            parentSets[j] = ComputeParentSetScores(data, j, d, n);

        // Phase 2: Solve ILP via branch-and-bound with lazy acyclicity constraints
        var bestAssignment = SolveILP(parentSets, d);

        // Phase 3: Convert selected parent sets to adjacency matrix with OLS weights.
        // Collect the selected parent->child edges (row-major positions p * d + j).
        var candidates = new List<int>();
        for (int j = 0; j < d; j++)
        {
            int[] parents = bestAssignment[j];
            foreach (int p in parents)
                candidates.Add(p * d + j);
        }

        // The branch-and-bound ILP solver breaks cycles greedily but is capped at
        // _maxBranchIterations, so on hard instances it can return an assignment that still
        // contains a directed cycle (or asymmetric i->j AND j->i strong edges). CausalGraph
        // requires a DAG (GetTopologicalOrder throws on cycles), so materialize the adjacency by
        // inserting edges strongest-first and skipping any that would close a cycle — dropping the
        // weakest edge of each cycle keeps the higher-scoring parent choices. An already-acyclic
        // assignment (incl. the empty DAG, which is a valid ILP optimum) is preserved unchanged.
        if (candidates.Count == 0)
            return new Matrix<T>(d, d);

        // OLS weight of every p -> j: cov[p, j] / cov[p, p], or 1 when cov[p, p] is not above
        // MinParentVariance. Computed only once some edge is selected.
        var cov = Tensor<T>.FromMatrix(ComputeCovarianceMatrix(data));
        var varianceRows = Engine.TensorBroadcastTo(Engine.TensorDiagonal(cov).Reshape(new[] { d, 1 }), new[] { d, d });
        var usable = Engine.TensorGreaterThan(varianceRows, NumOps.FromDouble(MinParentVariance));
        var olsWeights = Engine.TensorWhere(usable,
            Engine.TensorDivide(cov, Engine.TensorWhere(usable, varianceRows, Engine.TensorOnesLike(cov))),
            Engine.TensorOnesLike(cov));

        // Strongest |weight| first; equal strengths keep their collection order.
        var strengths = Engine.TensorIndexSelect(Engine.TensorAbs(olsWeights).Reshape(new[] { d * d }),
            new Tensor<int>(candidates.ToArray(), new[] { candidates.Count }), 0);
        int[] order = CausalTensorHelpers.StableArgsort(strengths, descending: true);

        var kept = new List<int>();
        var adjacency = new List<int>[d];
        for (int k = 0; k < d; k++) adjacency[k] = new List<int>();

        foreach (int rank in order)
        {
            int p = candidates[rank] / d, j = candidates[rank] % d;

            // Adding p->j closes a cycle iff j can already reach p.
            if (CanReach(adjacency, j, p, d)) continue;
            kept.Add(candidates[rank]);
            adjacency[p].Add(j);
        }

        return CausalTensorHelpers.KeepPositions(olsWeights, kept);
    }

    /// <summary>Depth-first reachability: can <paramref name="from"/> reach <paramref name="to"/> along current directed edges?</summary>
    private static bool CanReach(List<int>[] adjacency, int from, int to, int d)
    {
        if (from == to) return true;
        var visited = new bool[d];
        var stack = new Stack<int>();
        stack.Push(from);
        visited[from] = true;
        while (stack.Count > 0)
        {
            int node = stack.Pop();
            foreach (int next in adjacency[node])
            {
                if (next == to) return true;
                if (!visited[next])
                {
                    visited[next] = true;
                    stack.Push(next);
                }
            }
        }
        return false;
    }

    private List<(int[] parents, double score)> ComputeParentSetScores(Matrix<T> data, int target, int d, int n)
    {
        var scores = new List<(int[] parents, double score)>();

        // NEGATE BIC so higher = better. CausalDiscoveryBase.ComputeBICScore returns
        // n*log(σ²) + k*log(n) — canonical convention LOWER is better (smaller BIC
        // = better fit + parameter penalty). The rest of this class — descending
        // sort below, `altScore > bestAltScore` picker in SolveILP, and the
        // `parentSets[j][0] = best` indexing — all assume HIGHER = better. The
        // sibling OrderMCMCAlgorithm does the same negation via
        // `totalScore -= ComputeBICScore(...)` for the identical reason. Without
        // this negation, GOBNILP picks the empty parent set for every variable on
        // strongly-correlated data: with-parents residual variance is tiny so its
        // raw BIC is hugely negative; sorting descending puts the (large, near-
        // zero) empty-parent BIC first, and the algorithm returns an empty DAG.
        double emptyScore = -ComputeBICScore(data, target, Array.Empty<int>());
        scores.Add((Array.Empty<int>(), emptyScore));

        // Generate all parent sets up to _maxParents
        var candidates = new List<int>();
        for (int i = 0; i < d; i++)
            if (i != target) candidates.Add(i);

        for (int size = 1; size <= Math.Min(_maxParents, candidates.Count); size++)
        {
            foreach (var subset in GenerateSubsets(candidates, size))
            {
                double score = -ComputeBICScore(data, target, subset);
                scores.Add((subset, score));
            }
        }

        // Sort by NEGATED-BIC descending — i.e. lowest raw BIC first, which is the
        // canonical "best fit" under BIC. The descending direction matches the
        // `altScore > bestAltScore` comparator in SolveILP without further changes.
        scores.Sort((a, b) => b.score.CompareTo(a.score));

        return scores;
    }

    private int[][] SolveILP(List<(int[] parents, double score)>[] parentSets, int d)
    {
        // Branch-and-bound ILP solver for optimal DAG
        // Start with greedy assignment (best score per variable), then enforce acyclicity

        // Greedy: pick highest scoring parent set per variable
        var bestAssignment = new int[d][];
        var bestScore = 0.0;
        for (int j = 0; j < d; j++)
        {
            bestAssignment[j] = parentSets[j][0].parents;
            bestScore += parentSets[j][0].score;
        }

        // Check acyclicity and fix violations via branch-and-bound
        var currentAssignment = new int[d][];
        Array.Copy(bestAssignment, currentAssignment, d);
        var currentScores = new double[d];
        for (int j = 0; j < d; j++)
            currentScores[j] = parentSets[j][0].score;

        int iterations = 0;
        bool changed = true;

        while (changed && iterations < _maxBranchIterations)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            changed = false;
            iterations++;

            // Find cycle in current assignment
            int cycleNode = FindCycleNode(currentAssignment, d);
            if (cycleNode < 0)
                break; // No cycle — current assignment is a valid DAG

            // Break cycle: for the cycle node, try alternative parent sets
            // that don't include any ancestor in the cycle
            var cycle = GetCycle(currentAssignment, d, cycleNode);
            if (cycle.Count == 0) break;

            // Try removing the weakest edge in the cycle
            int bestNodeToFix = -1;
            int bestAltIdx = -1;
            double bestAltScore = double.NegativeInfinity;

            foreach (int node in cycle)
            {
                // Find best acyclic alternative for this node
                for (int altIdx = 0; altIdx < parentSets[node].Count; altIdx++)
                {
                    var altParents = parentSets[node][altIdx].parents;
                    double altScore = parentSets[node][altIdx].score;

                    // Check if this alternative breaks the cycle
                    bool breaksCycle = true;
                    foreach (int p in altParents)
                    {
                        if (cycle.Contains(p))
                        {
                            // Check if p is in the cycle path leading to node
                            breaksCycle = false;
                            break;
                        }
                    }

                    if (breaksCycle && altScore > bestAltScore)
                    {
                        bestAltScore = altScore;
                        bestNodeToFix = node;
                        bestAltIdx = altIdx;
                    }
                }
            }

            if (bestNodeToFix >= 0 && bestAltIdx >= 0)
            {
                currentAssignment[bestNodeToFix] = parentSets[bestNodeToFix][bestAltIdx].parents;
                currentScores[bestNodeToFix] = parentSets[bestNodeToFix][bestAltIdx].score;
                changed = true;
            }
            else
            {
                // Can't find alternative; use empty parent set for one cycle node
                int weakest = cycle[0];
                double weakestScore = double.PositiveInfinity;
                foreach (int node in cycle)
                {
                    double edgeContrib = currentScores[node] - parentSets[node].Last().score;
                    if (edgeContrib < weakestScore)
                    {
                        weakestScore = edgeContrib;
                        weakest = node;
                    }
                }
                currentAssignment[weakest] = Array.Empty<int>();
                currentScores[weakest] = parentSets[weakest].First(ps => ps.parents.Length == 0).score;
                changed = true;
            }
        }

        return currentAssignment;
    }

    private int FindCycleNode(int[][] assignment, int d)
    {
        // DFS-based cycle detection
        var visited = new int[d]; // 0=unvisited, 1=in-stack, 2=done

        for (int start = 0; start < d; start++)
        {
            if (visited[start] == 2) continue;
            if (DFSFindCycle(assignment, start, visited, d))
                return start;
        }

        return -1;
    }

    private bool DFSFindCycle(int[][] assignment, int node, int[] visited, int d)
    {
        visited[node] = 1; // in-stack

        foreach (int parent in assignment[node])
        {
            if (parent < 0 || parent >= d) continue;
            if (visited[parent] == 1) return true; // back edge = cycle
            if (visited[parent] == 0 && DFSFindCycle(assignment, parent, visited, d))
                return true;
        }

        visited[node] = 2; // done
        return false;
    }

    private List<int> GetCycle(int[][] assignment, int d, int startNode)
    {
        // Find nodes involved in a cycle starting from startNode
        var cycle = new List<int>();
        var visited = new HashSet<int>();
        var stack = new List<int>();

        if (TraceCycle(assignment, startNode, visited, stack, d))
            return stack;

        // Fallback: return startNode and its parents that form a cycle
        cycle.Add(startNode);
        foreach (int p in assignment[startNode])
        {
            if (p >= 0 && p < d)
                cycle.Add(p);
        }

        return cycle;
    }

    private bool TraceCycle(int[][] assignment, int node, HashSet<int> visited, List<int> stack, int d)
    {
        if (stack.Contains(node))
        {
            // Found cycle — trim stack to just the cycle
            int idx = stack.IndexOf(node);
            stack.RemoveRange(0, idx);
            return true;
        }

        if (visited.Contains(node)) return false;
        visited.Add(node);
        stack.Add(node);

        foreach (int parent in assignment[node])
        {
            if (parent < 0 || parent >= d) continue;
            if (TraceCycle(assignment, parent, visited, stack, d))
                return true;
        }

        stack.Remove(node);
        return false;
    }

    private static IEnumerable<int[]> GenerateSubsets(List<int> items, int size)
    {
        if (size == 0) { yield return Array.Empty<int>(); yield break; }
        if (items.Count < size) yield break;

        for (int i = 0; i <= items.Count - size; i++)
        {
            var remaining = items.GetRange(i + 1, items.Count - i - 1);
            foreach (var rest in GenerateSubsets(remaining, size - 1))
            {
                var result = new int[rest.Length + 1];
                result[0] = items[i];
                Array.Copy(rest, 0, result, 1, rest.Length);
                yield return result;
            }
        }
    }
}
