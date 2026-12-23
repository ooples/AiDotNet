namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// The medoids of a search and, for each row, its nearest and second nearest one. This makes the effect of a swap
/// cheap to calculate (Schubert and Rousseeuw 2021, "Fast and eager k-medoids clustering").
/// </summary>
internal sealed class MedoidSwaps
{
    private readonly Func<int, int, double> _distance;
    private readonly int[] _nearest;
    private readonly int[] _second;
    private readonly double[] _nearestDistance;
    private readonly double[] _secondDistance;
    private readonly double[] _removal;

    /// <param name="medoids">The rows to start with.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="distance">The distance between two rows.</param>
    public MedoidSwaps(int[] medoids, int n, Func<int, int, double> distance)
    {
        Medoids = medoids;
        _distance = distance;
        _nearest = new int[n];
        _second = new int[n];
        _nearestDistance = new double[n];
        _secondDistance = new double[n];
        _removal = new double[medoids.Length];
        for (int row = 0; row < n; row++) Rank(row);
        Total();
    }

    public int[] Medoids { get; }

    /// <summary>The sum of the distances of all rows to their medoids.</summary>
    public double Loss { get; private set; }

    /// <summary>The number of the medoid nearest to each row.</summary>
    public int[] Nearest => _nearest;

    public bool IsMedoid(int row) => Medoids[_nearest[row]] == row || Array.IndexOf(Medoids, row) >= 0;

    /// <summary>
    /// The medoid that <paramref name="candidate"/> replaces best, and how much the loss changes then.
    /// </summary>
    /// <param name="candidate">The distances from the candidate to every row, from <paramref name="offset"/> on.</param>
    /// <param name="offset">Where the distances start.</param>
    public (double Change, int Medoid) BestFor(double[] candidate, int offset)
    {
        if (Medoids.Length == 1) return (ChangeOf(0, candidate, offset), 0); // nothing takes over its rows

        // What every medoid loses when it goes, corrected for the rows that the candidate takes over.
        var change = (double[])_removal.Clone();
        double gain = 0;
        for (int row = 0; row < _nearest.Length; row++)
        {
            double distance = candidate[offset + row];
            if (distance < _nearestDistance[row])
            {
                gain += distance - _nearestDistance[row];
                change[_nearest[row]] += _nearestDistance[row] - _secondDistance[row];
            }
            else if (distance < _secondDistance[row])
            {
                change[_nearest[row]] += distance - _secondDistance[row];
            }
        }

        int best = 0;
        for (int m = 1; m < change.Length; m++)
        {
            if (change[m] < change[best]) best = m;
        }

        return (change[best] + gain, best);
    }

    /// <summary>How much the loss changes when a candidate replaces <paramref name="medoid"/>.</summary>
    public double ChangeOf(int medoid, double[] candidate, int offset)
    {
        double change = 0;
        for (int row = 0; row < _nearest.Length; row++)
        {
            double kept = _nearest[row] == medoid ? _secondDistance[row] : _nearestDistance[row];
            change += Math.Min(kept, candidate[offset + row]) - _nearestDistance[row];
        }

        return change;
    }

    /// <summary>Replaces a medoid.</summary>
    public void Swap(int medoid, int row, double[] candidate, int offset)
    {
        Medoids[medoid] = row;
        for (int i = 0; i < _nearest.Length; i++)
        {
            if (_nearest[i] == medoid || _second[i] == medoid)
            {
                Rank(i);
                continue;
            }

            double distance = candidate[offset + i];
            if (distance < _nearestDistance[i])
            {
                _second[i] = _nearest[i];
                _secondDistance[i] = _nearestDistance[i];
                _nearest[i] = medoid;
                _nearestDistance[i] = distance;
            }
            else if (distance < _secondDistance[i])
            {
                _second[i] = medoid;
                _secondDistance[i] = distance;
            }
        }

        Total();
    }

    private void Rank(int row)
    {
        int nearest = -1, second = -1;
        double nearestDistance = double.PositiveInfinity, secondDistance = double.PositiveInfinity;
        for (int m = 0; m < Medoids.Length; m++)
        {
            double distance = _distance(row, Medoids[m]);
            if (nearest < 0 || distance < nearestDistance)
            {
                second = nearest;
                secondDistance = nearestDistance;
                nearest = m;
                nearestDistance = distance;
            }
            else if (second < 0 || distance < secondDistance)
            {
                second = m;
                secondDistance = distance;
            }
        }

        _nearest[row] = nearest;
        _second[row] = second;
        _nearestDistance[row] = nearestDistance;
        _secondDistance[row] = secondDistance;
    }

    private void Total()
    {
        Array.Clear(_removal, 0, _removal.Length);
        double loss = 0;
        for (int row = 0; row < _nearest.Length; row++)
        {
            loss += _nearestDistance[row];
            _removal[_nearest[row]] += _secondDistance[row] - _nearestDistance[row];
        }

        Loss = loss;
    }
}
