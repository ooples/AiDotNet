using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Solvers.Assignment;

/// <summary>
/// Solves the linear assignment problem: pair every row with a distinct column so that the total
/// cost is as small as possible.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Implements the Hungarian algorithm (Kuhn, 1955; Munkres, 1957) in its O(n³) shortest-augmenting-
/// path form, generalized to rectangular cost matrices. The result is the <b>globally optimal</b>
/// assignment, not a good one.
/// </para>
/// <para>
/// The assignment problem is a linear program whose constraint matrix is totally unimodular, which
/// is why its linear relaxation always has an integral optimum and why a specialized combinatorial
/// algorithm can solve it exactly in polynomial time. The greedy alternative — repeatedly taking
/// the cheapest remaining pair — is not optimal, and the gap is not a rounding detail: committing
/// early to a locally cheap pair can force an arbitrarily expensive one later.
/// </para>
/// <para><b>For Beginners:</b> You have workers and jobs, and a table of what each worker costs on
/// each job. Every worker takes exactly one job and every job goes to exactly one worker. Picking
/// the cheapest pair, then the cheapest of what remains, and so on feels sensible but is provably
/// not the best plan — the cheap pair you grabbed first may have been the only affordable option
/// for a job that now costs a fortune. This finds the genuinely cheapest overall plan.
/// </para>
/// <example>
/// <code>
/// var costMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var solver = new LinearAssignmentSolver&lt;double&gt;();
/// var assignment = solver.Solve(costMatrix);
/// // assignment[i] is the column matched to row i, or -1 when the row is unmatched
/// // (possible only when there are more rows than columns).
/// </code>
/// </example>
/// </remarks>
public sealed class LinearAssignmentSolver<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Finds the minimum-cost assignment of rows to columns.
    /// </summary>
    /// <param name="cost">
    /// The cost matrix; <c>cost[i, j]</c> is the cost of pairing row <c>i</c> with column <c>j</c>.
    /// The matrix need not be square.
    /// </param>
    /// <returns>
    /// An array with one entry per row giving the column assigned to it, or <c>-1</c> when that row
    /// is left unmatched (which happens only when there are more rows than columns).
    /// </returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="cost"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the cost matrix has no rows or no columns.</exception>
    public Vector<int> Solve(Matrix<T> cost)
    {
        if (cost is null) throw new ArgumentNullException(nameof(cost));
        if (cost.Rows == 0 || cost.Columns == 0)
        {
            throw new ArgumentException(
                "The cost matrix must have at least one row and one column.", nameof(cost));
        }

        var nonFinite = SolverTensorOps<T>.First(SolverTensorOps<T>.NonFinite(SolverTensorOps<T>.AsTensor(cost)));
        if (nonFinite is not null)
        {
            int i = nonFinite[0], j = nonFinite[1];
            double value = NumOps.ToDouble(cost[i, j]);
            throw new ArgumentException(
                $"Cost at ({i}, {j}) must be finite, but was {value}.", nameof(cost));
        }

        int rowCount = cost.Rows;
        int columnCount = cost.Columns;

        // The algorithm below assigns every ROW, so it needs at least as many columns as rows. When
        // rows outnumber columns the problem is transposed and the answer mapped back, which leaves
        // the surplus rows unmatched — the correct outcome, since a column cannot take two rows.
        bool transposed = rowCount > columnCount;
        int n = transposed ? columnCount : rowCount;   // rows in the working orientation
        int m = transposed ? rowCount : columnCount;   // columns in the working orientation

        var engine = SolverTensorOps<T>.Engine;
        var costTensor = SolverTensorOps<T>.AsTensor(cost);
        var workingTensor = transposed ? engine.TensorTranspose(costTensor).Contiguous() : costTensor;

        int[] matchedRowOfColumn;
        if (typeof(T) == typeof(long))
        {
            matchedRowOfColumn = SolveHungarianLong(workingTensor.Contiguous().AsSpan(), n, m);
        }
        else if (typeof(T) == typeof(decimal))
        {
            matchedRowOfColumn = SolveHungarianDecimal(workingTensor.Contiguous().AsSpan(), n, m);
        }
        else
        {
            var workCost = workingTensor.Cast<double>().ToArray();
            matchedRowOfColumn = SolveHungarianDouble(workCost, n, m);
        }

        var assignment = new int[rowCount];
        for (int i = 0; i < rowCount; i++) assignment[i] = -1;

        for (int j = 1; j <= m; j++)
        {
            int matchedRow = matchedRowOfColumn[j];
            if (matchedRow <= 0 || matchedRow > n) continue;

            if (transposed)
            {
                // Working orientation had rows and columns swapped: working row (matchedRow-1) is an
                // original COLUMN, and working column (j-1) is an original ROW.
                assignment[j - 1] = matchedRow - 1;
            }
            else
            {
                assignment[matchedRow - 1] = j - 1;
            }
        }

        return new Vector<int>(assignment);
    }

    private static int[] SolveHungarianDouble(double[] workCost, int n, int m)
    {
        // Potentials (dual variables) for rows and columns, and the row currently matched to each
        // column. Index 0 of each array is a sentinel used by the augmenting-path search.
        var rowPotential = new double[n + 1];
        var columnPotential = new double[m + 1];
        var matchedRowOfColumn = new int[m + 1];
        var previousColumn = new int[m + 1];

        for (int row = 1; row <= n; row++)
        {
            matchedRowOfColumn[0] = row;
            int currentColumn = 0;

            var minimumSlack = new double[m + 1];
            var slackInitialized = new bool[m + 1];
            var visited = new bool[m + 1];
            for (int j = 0; j <= m; j++)
            {
                minimumSlack[j] = double.MaxValue;
                previousColumn[j] = -1;
            }

            bool foundAugmentingPath = true;
            do
            {
                visited[currentColumn] = true;
                int currentRow = matchedRowOfColumn[currentColumn];
                int rowOffset = (currentRow - 1) * m;
                double currentRowPotential = rowPotential[currentRow];
                double delta = double.MaxValue;
                bool deltaInitialized = false;
                int nextColumn = -1;

                for (int j = 1; j <= m; j++)
                {
                    if (visited[j]) continue;

                    double reducedCost = workCost[rowOffset + (j - 1)] - currentRowPotential - columnPotential[j];

                    if (!slackInitialized[j] || reducedCost < minimumSlack[j])
                    {
                        minimumSlack[j] = reducedCost;
                        slackInitialized[j] = true;
                        previousColumn[j] = currentColumn;
                    }

                    if (slackInitialized[j] && (!deltaInitialized || minimumSlack[j] < delta))
                    {
                        delta = minimumSlack[j];
                        deltaInitialized = true;
                        nextColumn = j;
                    }
                }

                if (nextColumn < 0)
                {
                    foundAugmentingPath = false;
                    break;
                }

                for (int j = 0; j <= m; j++)
                {
                    if (visited[j])
                    {
                        rowPotential[matchedRowOfColumn[j]] += delta;
                        if (j > 0) columnPotential[j] -= delta;
                    }
                    else if (slackInitialized[j])
                    {
                        minimumSlack[j] -= delta;
                    }
                }

                currentColumn = nextColumn;
            }
            while (matchedRowOfColumn[currentColumn] != 0);

            if (!foundAugmentingPath)
            {
                continue;
            }

            while (currentColumn != 0)
            {
                int predecessor = previousColumn[currentColumn];
                if (predecessor < 0) break;
                matchedRowOfColumn[currentColumn] = matchedRowOfColumn[predecessor];
                currentColumn = predecessor;
            }
        }

        return matchedRowOfColumn;
    }

    private static int[] SolveHungarianLong(ReadOnlySpan<T> workCost, int n, int m)
    {
        ref long workRef = ref Unsafe.As<T, long>(ref MemoryMarshal.GetReference(workCost));
        var rowPotential = new long[n + 1];
        var columnPotential = new long[m + 1];
        var matchedRowOfColumn = new int[m + 1];
        var previousColumn = new int[m + 1];

        for (int row = 1; row <= n; row++)
        {
            matchedRowOfColumn[0] = row;
            int currentColumn = 0;

            var minimumSlack = new long[m + 1];
            var slackInitialized = new bool[m + 1];
            var visited = new bool[m + 1];
            for (int j = 0; j <= m; j++)
            {
                minimumSlack[j] = long.MaxValue;
                previousColumn[j] = -1;
            }

            bool foundAugmentingPath = true;
            do
            {
                visited[currentColumn] = true;
                int currentRow = matchedRowOfColumn[currentColumn];
                int rowOffset = (currentRow - 1) * m;
                long currentRowPotential = rowPotential[currentRow];
                long delta = long.MaxValue;
                bool deltaInitialized = false;
                int nextColumn = -1;

                for (int j = 1; j <= m; j++)
                {
                    if (visited[j]) continue;

                    long reducedCost = Unsafe.Add(ref workRef, rowOffset + (j - 1)) - currentRowPotential - columnPotential[j];

                    if (!slackInitialized[j] || reducedCost < minimumSlack[j])
                    {
                        minimumSlack[j] = reducedCost;
                        slackInitialized[j] = true;
                        previousColumn[j] = currentColumn;
                    }

                    if (slackInitialized[j] && (!deltaInitialized || minimumSlack[j] < delta))
                    {
                        delta = minimumSlack[j];
                        deltaInitialized = true;
                        nextColumn = j;
                    }
                }

                if (nextColumn < 0)
                {
                    foundAugmentingPath = false;
                    break;
                }

                for (int j = 0; j <= m; j++)
                {
                    if (visited[j])
                    {
                        rowPotential[matchedRowOfColumn[j]] += delta;
                        if (j > 0) columnPotential[j] -= delta;
                    }
                    else if (slackInitialized[j])
                    {
                        minimumSlack[j] -= delta;
                    }
                }

                currentColumn = nextColumn;
            }
            while (matchedRowOfColumn[currentColumn] != 0);

            if (!foundAugmentingPath)
            {
                continue;
            }

            while (currentColumn != 0)
            {
                int predecessor = previousColumn[currentColumn];
                if (predecessor < 0) break;
                matchedRowOfColumn[currentColumn] = matchedRowOfColumn[predecessor];
                currentColumn = predecessor;
            }
        }

        return matchedRowOfColumn;
    }

    private static int[] SolveHungarianDecimal(ReadOnlySpan<T> workCost, int n, int m)
    {
        ref decimal workRef = ref Unsafe.As<T, decimal>(ref MemoryMarshal.GetReference(workCost));
        var rowPotential = new decimal[n + 1];
        var columnPotential = new decimal[m + 1];
        var matchedRowOfColumn = new int[m + 1];
        var previousColumn = new int[m + 1];

        for (int row = 1; row <= n; row++)
        {
            matchedRowOfColumn[0] = row;
            int currentColumn = 0;

            var minimumSlack = new decimal[m + 1];
            var slackInitialized = new bool[m + 1];
            var visited = new bool[m + 1];
            for (int j = 0; j <= m; j++)
            {
                minimumSlack[j] = decimal.MaxValue;
                previousColumn[j] = -1;
            }

            bool foundAugmentingPath = true;
            do
            {
                visited[currentColumn] = true;
                int currentRow = matchedRowOfColumn[currentColumn];
                int rowOffset = (currentRow - 1) * m;
                decimal currentRowPotential = rowPotential[currentRow];
                decimal delta = decimal.MaxValue;
                bool deltaInitialized = false;
                int nextColumn = -1;

                for (int j = 1; j <= m; j++)
                {
                    if (visited[j]) continue;

                    decimal reducedCost = Unsafe.Add(ref workRef, rowOffset + (j - 1)) - currentRowPotential - columnPotential[j];

                    if (!slackInitialized[j] || reducedCost < minimumSlack[j])
                    {
                        minimumSlack[j] = reducedCost;
                        slackInitialized[j] = true;
                        previousColumn[j] = currentColumn;
                    }

                    if (slackInitialized[j] && (!deltaInitialized || minimumSlack[j] < delta))
                    {
                        delta = minimumSlack[j];
                        deltaInitialized = true;
                        nextColumn = j;
                    }
                }

                if (nextColumn < 0)
                {
                    foundAugmentingPath = false;
                    break;
                }

                for (int j = 0; j <= m; j++)
                {
                    if (visited[j])
                    {
                        rowPotential[matchedRowOfColumn[j]] += delta;
                        if (j > 0) columnPotential[j] -= delta;
                    }
                    else if (slackInitialized[j])
                    {
                        minimumSlack[j] -= delta;
                    }
                }

                currentColumn = nextColumn;
            }
            while (matchedRowOfColumn[currentColumn] != 0);

            if (!foundAugmentingPath)
            {
                continue;
            }

            while (currentColumn != 0)
            {
                int predecessor = previousColumn[currentColumn];
                if (predecessor < 0) break;
                matchedRowOfColumn[currentColumn] = matchedRowOfColumn[predecessor];
                currentColumn = predecessor;
            }
        }

        return matchedRowOfColumn;
    }

    /// <summary>
    /// Returns the total cost of an assignment produced by <see cref="Solve"/>.
    /// </summary>
    /// <param name="cost">The cost matrix the assignment was computed from.</param>
    /// <param name="assignment">The column assigned to each row, with -1 for unmatched rows.</param>
    /// <returns>The sum of the costs of the matched pairs.</returns>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="cost"/> or <paramref name="assignment"/> is null.
    /// </exception>
    public T TotalCost(Matrix<T> cost, Vector<int> assignment)
    {
        if (cost is null) throw new ArgumentNullException(nameof(cost));
        if (assignment is null) throw new ArgumentNullException(nameof(assignment));

        // Only the matched costs are gathered (copying the whole matrix to a tensor would cost rows * columns); an
        // index outside the matrix fails exactly as the matrix indexer does.
        var columns = assignment.ToArray();
        var data = cost.AsSpan();
        var matched = new List<T>(columns.Length);
        for (int i = 0; i < columns.Length; i++)
        {
            int column = columns[i];
            if (column < 0) continue;
            if (i >= cost.Rows || column >= cost.Columns) throw new IndexOutOfRangeException("Invalid matrix indices.");
            matched.Add(data[i * cost.Columns + column]);
        }

        if (matched.Count == 0) return NumOps.Zero;
        return SolverTensorOps<T>.Engine.TensorSum(new Tensor<T>(matched.ToArray(), new[] { matched.Count }));
    }
}
