using System.Buffers;
using System.Threading.Tasks;
using Simd = System.Numerics.Vector;
using SimdDouble = System.Numerics.Vector<double>;

namespace AiDotNet.Regression;

/// <summary>
/// The genetic programming search behind <see cref="SymbolicRegression{T}"/>: Koza (1992) with Keijzer's (2003) linear
/// scaling and interval arithmetic.
/// </summary>
/// <remarks>
/// A program is an array of nodes in prefix order, as in gplearn, not a tree of objects: a subtree is a contiguous
/// slice, so crossover and mutation are array copies. A program is evaluated a block of rows at a time with vector
/// instructions, on buffers that are reused, and a program that is an unchanged copy of its parent keeps the parent's
/// error. All random draws are made on one thread and only the errors are computed in parallel, so the result depends
/// on the seed and not on the number of threads.
/// </remarks>
internal static class SymbolicExpressionSearch
{
    /// <summary>Koza's (1992) tournament size for selecting parents.</summary>
    private const int TournamentSize = 7;

    /// <summary>Depth range of the ramped half-and-half initial population (Koza 1992: 2 to 6).</summary>
    private const int MinInitialDepth = 2, MaxInitialDepth = 6;

    /// <summary>Koza's (1992) depth limit on offspring; a deeper child is replaced by a copy of its parent.</summary>
    private const int MaxTreeDepth = 17;

    /// <summary>Largest depth of the random subtree a mutation grafts in.</summary>
    private const int MutationSubtreeDepth = 4;

    /// <summary>Rows evaluated at a time, so that the buffers of one evaluation stay in the first-level cache.</summary>
    private const int BlockRows = 256;

    /// <summary>What a node computes. The first four are the function set.</summary>
    internal enum Operation : byte { Add, Subtract, Multiply, Divide, Constant, Variable }

    private const int FunctionCount = 4;

    /// <summary>One node: the value is the constant, or the column index of a variable.</summary>
    internal readonly struct Node
    {
        public Node(Operation operation, double value = 0.0)
        {
            Operation = operation;
            Value = value;
        }

        public Operation Operation { get; }

        public double Value { get; }
    }

    /// <summary>A program's mean squared error after scaling, and the scaling itself.</summary>
    internal readonly struct ScaledFit
    {
        public ScaledFit(double mse, double intercept, double slope, double mean)
        {
            Mse = mse;
            Intercept = intercept;
            Slope = slope;
            Mean = mean;
        }

        public double Mse { get; }

        public double Intercept { get; }

        public double Slope { get; }

        /// <summary>The unscaled program's mean over the rows.</summary>
        public double Mean { get; }
    }

    /// <summary>Evolves a population and returns the fittest program.</summary>
    /// <param name="columns">The features, one array per column.</param>
    /// <param name="y">The targets.</param>
    /// <param name="random">The source of every random draw.</param>
    /// <param name="populationSize">Programs per generation.</param>
    /// <param name="generations">The largest number of generations after the initial one.</param>
    /// <param name="crossoverRate">The probability that a child comes from crossover.</param>
    /// <param name="mutationRate">The probability that a child comes from subtree mutation.</param>
    /// <param name="stopAtMse">The search ends once the best error is at most this.</param>
    /// <param name="protectedThreshold">A division by a value of at most this magnitude gives 1.</param>
    internal static (Node[] Program, ScaledFit Fit) Run(
        double[][] columns, double[] y, Random random, int populationSize, int generations,
        double crossoverRate, double mutationRate, double stopAtMse, double protectedThreshold)
    {
        var evaluator = new Evaluator(columns, y, protectedThreshold);
        var population = new Node[populationSize][];
        var scratch = new List<Node>();
        for (int i = 0; i < populationSize; i++)
        {
            int depth = MinInitialDepth + i % (MaxInitialDepth - MinInitialDepth + 1);
            scratch.Clear();
            AppendRandomTree(scratch, random, columns.Length, depth, full: i % 2 == 0);
            population[i] = scratch.ToArray();
        }

        var fitness = new double[populationSize];
        var pending = new List<int>(populationSize);
        for (int i = 0; i < populationSize; i++) pending.Add(i);
        evaluator.Score(population, fitness, pending);

        for (int generation = 0; generation < generations; generation++)
        {
            int elite = ArgMin(fitness);
            if (fitness[elite] <= stopAtMse) break;

            var next = new Node[populationSize][];
            var nextFitness = new double[populationSize];
            pending.Clear();
            next[0] = population[elite];
            nextFitness[0] = fitness[elite];
            for (int i = 1; i < populationSize; i++)
            {
                int parentIndex = Tournament(random, fitness);
                var parent = population[parentIndex];
                var child = parent;
                double draw = random.NextDouble();
                if (draw < crossoverRate)
                {
                    var donor = population[Tournament(random, fitness)];
                    int at = random.Next(parent.Length);
                    int from = random.Next(donor.Length);
                    child = Splice(parent, at, new ReadOnlySpan<Node>(donor, from, SubtreeEnd(donor, from) - from));
                }
                else if (draw < crossoverRate + mutationRate)
                {
                    int at = random.Next(parent.Length);
                    scratch.Clear();
                    AppendRandomTree(scratch, random, columns.Length, 1 + random.Next(MutationSubtreeDepth), full: false);
                    child = Splice(parent, at, scratch.ToArray());
                }

                if (!ReferenceEquals(child, parent) && Depth(child) > MaxTreeDepth) child = parent;
                next[i] = child;
                if (ReferenceEquals(child, parent)) nextFitness[i] = fitness[parentIndex];
                else pending.Add(i);
            }

            evaluator.Score(next, nextFitness, pending);
            population = next;
            fitness = nextFitness;
        }

        var best = population[ArgMin(fitness)];
        return (best, evaluator.Fit(best));
    }

    private static int ArgMin(double[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] < values[best]) best = i;
        }

        return best;
    }

    /// <summary>The index of the fittest of <see cref="TournamentSize"/> uniformly drawn programs (the first drawn on ties).</summary>
    private static int Tournament(Random random, double[] fitness)
    {
        int best = random.Next(fitness.Length);
        for (int k = 1; k < TournamentSize; k++)
        {
            int candidate = random.Next(fitness.Length);
            if (fitness[candidate] < fitness[best]) best = candidate;
        }

        return best;
    }

    /// <summary>A random tree of the given depth: "full" fills every branch to it, "grow" may stop early.</summary>
    private static void AppendRandomTree(List<Node> program, Random random, int features, int depth, bool full)
    {
        bool terminal = depth <= 1 || (!full && random.NextDouble() < features / (double)(features + FunctionCount));
        if (terminal)
        {
            program.Add(random.NextDouble() < 0.5
                ? new Node(Operation.Variable, random.Next(features))
                : new Node(Operation.Constant, random.NextDouble() * 2.0 - 1.0));
            return;
        }

        program.Add(new Node((Operation)random.Next(FunctionCount)));
        AppendRandomTree(program, random, features, depth - 1, full);
        AppendRandomTree(program, random, features, depth - 1, full);
    }

    /// <summary>The index just after the subtree that starts at <paramref name="start"/>.</summary>
    internal static int SubtreeEnd(Node[] program, int start)
    {
        int open = 1, position = start;
        while (open > 0)
        {
            open += program[position].Operation < Operation.Constant ? 1 : -1;
            position++;
        }

        return position;
    }

    private static Node[] Splice(Node[] parent, int at, ReadOnlySpan<Node> replacement)
    {
        int end = SubtreeEnd(parent, at);
        var child = new Node[parent.Length - (end - at) + replacement.Length];
        Array.Copy(parent, child, at);
        replacement.CopyTo(child.AsSpan(at));
        Array.Copy(parent, end, child, at + replacement.Length, parent.Length - end);
        return child;
    }

    /// <summary>The number of levels, or a value above <see cref="MaxTreeDepth"/> as soon as that is passed.</summary>
    private static int Depth(Node[] program)
    {
        // Children still to come on every open level.
        Span<byte> open = stackalloc byte[MaxTreeDepth + 2];
        int level = 1, deepest = 1;
        foreach (var node in program)
        {
            if (level > deepest)
            {
                deepest = level;
                if (deepest > MaxTreeDepth) return deepest;
            }

            if (node.Operation < Operation.Constant)
            {
                open[level] = 2;
                level++;
                continue;
            }

            while (level > 1 && --open[level - 1] == 0) level--;
        }

        return deepest;
    }

    /// <summary>Computes programs on the training rows. One instance is used by several threads; each has its own buffers.</summary>
    internal sealed class Evaluator
    {
        // An operand while a program is evaluated: a constant, a column, or one of the buffers.
        private const int ConstantOperand = -1;

        private readonly double[][] _columns;
        private readonly double[] _y;
        private readonly double _meanY;
        private readonly double _threshold;
        private readonly double[] _lows, _highs;

        public Evaluator(double[][] columns, double[] y, double protectedThreshold)
        {
            _columns = columns;
            _y = y;
            _threshold = protectedThreshold;
            double sum = 0.0;
            foreach (double value in y) sum += value;
            _meanY = sum / y.Length;
            _lows = Array.ConvertAll(columns, column => column.Min());
            _highs = Array.ConvertAll(columns, column => column.Max());
        }

        /// <summary>Stores the error of every program named in <paramref name="pending"/>.</summary>
        public void Score(Node[][] programs, double[] fitness, List<int> pending)
        {
            Parallel.For(
                0, pending.Count,
                () => new Workspace(_y.Length),
                (k, _, workspace) =>
                {
                    int index = pending[k];
                    fitness[index] = Fit(programs[index], workspace).Mse;
                    return workspace;
                },
                workspace => workspace.Dispose());
        }

        public ScaledFit Fit(Node[] program)
        {
            using var workspace = new Workspace(_y.Length);
            return Fit(program, workspace);
        }

        /// <summary>The program's unscaled value on every row.</summary>
        public double[] Values(Node[] program)
        {
            using var workspace = new Workspace(_y.Length);
            for (int start = 0; start < _y.Length; start += BlockRows)
            {
                EvaluateBlock(program, start, Math.Min(BlockRows, _y.Length - start), workspace);
            }

            return workspace.Output.AsSpan(0, _y.Length).ToArray();
        }

        /// <summary>
        /// The mean squared error of <c>a + b f(x)</c> for the least-squares a and b, or +infinity when the program is
        /// not finite on every row or can divide by zero between the rows.
        /// </summary>
        private ScaledFit Fit(Node[] program, Workspace workspace)
        {
            var y = _y;
            int n = y.Length;
            if (!DivisorsStayAwayFromZero(program, workspace)) return new ScaledFit(double.PositiveInfinity, _meanY, 0.0, 0.0);
            var f = workspace.Output;
            double sum = 0.0;
            for (int start = 0; start < n; start += BlockRows)
            {
                int count = Math.Min(BlockRows, n - start);
                EvaluateBlock(program, start, count, workspace);
                for (int i = start; i < start + count; i++) sum += f[i];

                // A value that is not finite makes the sum so. A sum of finite values can overflow, hence the look at each.
                if ((double.IsNaN(sum) || double.IsInfinity(sum)) && !AllFinite(f, start, count))
                {
                    return new ScaledFit(double.PositiveInfinity, _meanY, 0.0, 0.0);
                }
            }

            double meanF = sum / n, meanY = _meanY;
            double covariance = 0.0, variance = 0.0;
            for (int i = 0; i < n; i++)
            {
                double centred = f[i] - meanF;
                covariance += centred * (y[i] - meanY);
                variance += centred * centred;
            }

            double slope = variance > 0.0 && !double.IsInfinity(variance) ? covariance / variance : 0.0;
            double intercept = meanY - slope * meanF;
            double mse = 0.0;
            for (int i = 0; i < n; i++)
            {
                double r = y[i] - intercept - slope * f[i];
                mse += r * r;
            }

            mse /= n;
            return new ScaledFit(double.IsNaN(mse) || double.IsInfinity(mse) ? double.PositiveInfinity : mse, intercept, slope, meanF);
        }

        /// <summary>
        /// Keijzer's (2003) interval arithmetic: whether every divisor keeps away from zero for all inputs within the
        /// ranges of the training columns. A program that fails has a pole between the training rows.
        /// </summary>
        private bool DivisorsStayAwayFromZero(Node[] program, Workspace workspace)
        {
            var lows = workspace.Lows;
            var highs = workspace.Highs;
            int top = 0;
            for (int position = program.Length - 1; position >= 0; position--)
            {
                var node = program[position];
                if (node.Operation >= Operation.Constant)
                {
                    bool variable = node.Operation == Operation.Variable;
                    lows[top] = variable ? _lows[(int)node.Value] : node.Value;
                    highs[top++] = variable ? _highs[(int)node.Value] : node.Value;
                    continue;
                }

                double a = lows[--top], b = highs[top];
                double c = lows[top - 1], d = highs[top - 1];
                switch (node.Operation)
                {
                    case Operation.Add:
                        lows[top - 1] = a + c;
                        highs[top - 1] = b + d;
                        continue;
                    case Operation.Subtract:
                        lows[top - 1] = a - d;
                        highs[top - 1] = b - c;
                        continue;
                    case Operation.Divide:
                        // Also false when a bound is not a number.
                        if (!(c > _threshold || d < -_threshold)) return false;
                        (c, d) = (1.0 / d, 1.0 / c);
                        break;
                }

                double ac = a * c, ad = a * d, bc = b * c, bd = b * d;
                lows[top - 1] = Math.Min(Math.Min(ac, ad), Math.Min(bc, bd));
                highs[top - 1] = Math.Max(Math.Max(ac, ad), Math.Max(bc, bd));
            }

            return true;
        }

        private static bool AllFinite(double[] values, int start, int count)
        {
            for (int i = start; i < start + count; i++)
            {
                if (double.IsNaN(values[i]) || double.IsInfinity(values[i])) return false;
            }

            return true;
        }

        /// <summary>
        /// Writes the program's value on <paramref name="count"/> rows to the workspace's output. Read backwards, a
        /// prefix program is a stack machine: both operands of a function are on the stack when it is reached, the left on top.
        /// </summary>
        private void EvaluateBlock(Node[] program, int start, int count, Workspace workspace)
        {
            var sources = workspace.Sources;
            var constants = workspace.Constants;
            var buffers = workspace.Buffers;
            int top = 0;
            for (int position = program.Length - 1; position >= 0; position--)
            {
                var node = program[position];
                if (node.Operation == Operation.Constant)
                {
                    sources[top] = ConstantOperand;
                    constants[top++] = node.Value;
                    continue;
                }

                if (node.Operation == Operation.Variable)
                {
                    sources[top++] = (int)node.Value;
                    continue;
                }

                int left = top - 1, right = top - 2;
                int leftSource = sources[left], rightSource = sources[right];
                top--;
                if (leftSource == ConstantOperand && rightSource == ConstantOperand)
                {
                    constants[right] = Apply(node.Operation, constants[left], constants[right]);
                    continue;
                }

                // Slot s of the stack owns buffer s, so the result replaces the right operand's buffer.
                var target = new Span<double>(buffers[right], 0, count);
                var leftValues = Operand(leftSource, left, start, count, buffers);
                var rightValues = Operand(rightSource, right, start, count, buffers);
                if (leftSource == ConstantOperand) Apply(node.Operation, constants[left], rightValues, target);
                else if (rightSource == ConstantOperand) Apply(node.Operation, leftValues, constants[right], target);
                else Apply(node.Operation, leftValues, rightValues, target);
                sources[right] = _columns.Length;
            }

            var output = new Span<double>(workspace.Output, start, count);
            if (sources[0] == ConstantOperand) output.Fill(constants[0]);
            else Operand(sources[0], 0, start, count, buffers).CopyTo(output);
        }

        private ReadOnlySpan<double> Operand(int source, int slot, int start, int count, double[][] buffers)
        {
            if (source == ConstantOperand) return default;
            return source < _columns.Length
                ? new ReadOnlySpan<double>(_columns[source], start, count)
                : new ReadOnlySpan<double>(buffers[slot], 0, count);
        }

        private double Apply(Operation operation, double left, double right) => operation switch
        {
            Operation.Add => left + right,
            Operation.Subtract => left - right,
            Operation.Multiply => left * right,
            _ => Math.Abs(right) > _threshold ? left / right : 1.0
        };

        private void Apply(Operation operation, ReadOnlySpan<double> left, ReadOnlySpan<double> right, Span<double> target)
        {
            var l = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(left);
            var r = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(right);
            var t = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(target);
            switch (operation)
            {
                case Operation.Add:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] + r[i];
                    break;
                case Operation.Subtract:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] - r[i];
                    break;
                case Operation.Multiply:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] * r[i];
                    break;
                default:
                    var threshold = new SimdDouble(_threshold);
                    for (int i = 0; i < t.Length; i++)
                    {
                        t[i] = Simd.ConditionalSelect(Simd.GreaterThan(Simd.Abs(r[i]), threshold), l[i] / r[i], SimdDouble.One);
                    }

                    break;
            }

            for (int i = t.Length * SimdDouble.Count; i < target.Length; i++) target[i] = Apply(operation, left[i], right[i]);
        }

        private void Apply(Operation operation, double left, ReadOnlySpan<double> right, Span<double> target)
        {
            var l = new SimdDouble(left);
            var r = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(right);
            var t = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(target);
            switch (operation)
            {
                case Operation.Add:
                    for (int i = 0; i < t.Length; i++) t[i] = l + r[i];
                    break;
                case Operation.Subtract:
                    for (int i = 0; i < t.Length; i++) t[i] = l - r[i];
                    break;
                case Operation.Multiply:
                    for (int i = 0; i < t.Length; i++) t[i] = l * r[i];
                    break;
                default:
                    var threshold = new SimdDouble(_threshold);
                    for (int i = 0; i < t.Length; i++)
                    {
                        t[i] = Simd.ConditionalSelect(Simd.GreaterThan(Simd.Abs(r[i]), threshold), l / r[i], SimdDouble.One);
                    }

                    break;
            }

            for (int i = t.Length * SimdDouble.Count; i < target.Length; i++) target[i] = Apply(operation, left, right[i]);
        }

        private void Apply(Operation operation, ReadOnlySpan<double> left, double right, Span<double> target)
        {
            if (operation == Operation.Divide && !(Math.Abs(right) > _threshold))
            {
                target.Fill(1.0);
                return;
            }

            var l = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(left);
            var r = new SimdDouble(right);
            var t = System.Runtime.InteropServices.MemoryMarshal.Cast<double, SimdDouble>(target);
            switch (operation)
            {
                case Operation.Add:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] + r;
                    break;
                case Operation.Subtract:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] - r;
                    break;
                case Operation.Multiply:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] * r;
                    break;
                default:
                    for (int i = 0; i < t.Length; i++) t[i] = l[i] / r;
                    break;
            }

            for (int i = t.Length * SimdDouble.Count; i < target.Length; i++) target[i] = Apply(operation, left[i], right);
        }
    }

    /// <summary>The buffers of one thread.</summary>
    private sealed class Workspace : IDisposable
    {
        public Workspace(int rows)
        {
            Output = ArrayPool<double>.Shared.Rent(rows);
            // The stack of a program of depth d holds at most d operands.
            Sources = new int[MaxTreeDepth + 1];
            Constants = new double[MaxTreeDepth + 1];
            Lows = new double[MaxTreeDepth + 1];
            Highs = new double[MaxTreeDepth + 1];
            Buffers = new double[MaxTreeDepth + 1][];
            for (int i = 0; i < Buffers.Length; i++) Buffers[i] = ArrayPool<double>.Shared.Rent(BlockRows);
        }

        public double[] Output { get; }

        public int[] Sources { get; }

        public double[] Constants { get; }

        public double[] Lows { get; }

        public double[] Highs { get; }

        public double[][] Buffers { get; }

        public void Dispose()
        {
            ArrayPool<double>.Shared.Return(Output);
            foreach (var buffer in Buffers) ArrayPool<double>.Shared.Return(buffer);
        }
    }
}
