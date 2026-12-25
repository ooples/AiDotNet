namespace AiDotNet.SurvivalAnalysis;

/// <summary>Running sums over positions 0 to n-1 whose terms can change (a Fenwick tree): O(log n) per change and query.</summary>
internal sealed class PrefixSums
{
    private readonly double[] _tree;

    internal PrefixSums(int length)
    {
        _tree = new double[length + 1];
    }

    /// <summary>Adds an amount at a position.</summary>
    internal void Add(int position, double amount)
    {
        for (int node = position + 1; node < _tree.Length; node += node & -node)
        {
            _tree[node] += amount;
        }
    }

    /// <summary>The sum over the first <paramref name="count"/> positions.</summary>
    internal double SumOfFirst(int count)
    {
        double sum = 0;
        for (int node = count; node > 0; node -= node & -node)
        {
            sum += _tree[node];
        }

        return sum;
    }
}
