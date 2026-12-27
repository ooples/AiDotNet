using System.Runtime.CompilerServices;

namespace AiDotNet.ReinforcementLearning;

/// <summary>
/// The averages of the growing lists of returns that Monte Carlo agents keep per state and action.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// It remembers the sum of each list, so an average after one more return adds one value instead of the whole list
/// (Sutton &amp; Barto 2018, Sec. 2.4). The lists stay the agents' saved state: a loaded list is summed once, in the same
/// order, so an agent that is saved and loaded goes on with the same numbers.
/// </remarks>
internal sealed class ReturnAverages<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    // By the identity of the list, and gone with it: loading an agent replaces its lists.
    private readonly ConditionalWeakTable<List<T>, Running> _sums = new();

    /// <summary>The average of <paramref name="returns"/>, to which values were only added since the last call.</summary>
    [AiDotNet.Attributes.ScalarKernel("Usually adds the one new return; a whole list is summed only after loading, in the order the running sum had.")]
    internal T Of(List<T> returns)
    {
        if (returns.Count == 0) return NumOps.Zero;

        var running = _sums.GetValue(returns, _ => new Running());
        for (; running.Count < returns.Count; running.Count++)
        {
            running.Sum = NumOps.Add(running.Sum, returns[running.Count]);
        }

        return NumOps.Divide(running.Sum, NumOps.FromDouble(returns.Count));
    }

    private sealed class Running
    {
        public T Sum { get; set; } = NumOps.Zero;

        public int Count { get; set; }
    }
}
