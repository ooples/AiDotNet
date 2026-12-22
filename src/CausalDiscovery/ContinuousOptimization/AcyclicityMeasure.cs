namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// h(A) = tr(exp(A)) - d of a d x d matrix without negative entries, which is zero exactly when A is the weight matrix of a
/// graph without cycles (Zheng et al. 2018).
/// </summary>
internal sealed class AcyclicityMeasure
{
    private const int MaxOrder = 20;

    private readonly int _size;
    private readonly double[] _scaled;
    private readonly double[] _exponential;
    private readonly double[] _term;
    private readonly double[] _product;

    public AcyclicityMeasure(int size)
    {
        _size = size;
        _scaled = new double[size * size];
        _exponential = new double[_scaled.Length];
        _term = new double[_scaled.Length];
        _product = new double[_scaled.Length];
    }

    /// <summary>
    /// Returns h. It is summed without the identity, so that a small value keeps its digits; nothing else cancels, because A
    /// has no negative entries.
    /// </summary>
    public double Compute(double[] matrix)
    {
        double norm = 0;
        for (int i = 0; i < _size; i++)
        {
            double sum = 0;
            for (int j = 0; j < _size; j++) sum += matrix[(i * _size) + j];
            if (double.IsNaN(sum)) return sum;
            norm = Math.Max(norm, sum);
        }

        if (double.IsInfinity(norm)) return norm;
        int halvings = 0;
        for (; norm > 1; norm /= 2) halvings++;
        double scale = Math.Pow(2, -halvings);
        for (int k = 0; k < _scaled.Length; k++) _scaled[k] = _term[k] = _exponential[k] = matrix[k] * scale;
        for (int order = 2; order <= MaxOrder; order++)
        {
            Multiply(_term, _scaled);
            bool changes = false;
            for (int k = 0; k < _term.Length; k++)
            {
                _term[k] = _product[k] / order;
                double sum = _exponential[k] + _term[k];
                changes |= sum != _exponential[k];
                _exponential[k] = sum;
            }

            if (!changes) break;
        }

        // exp(2A) - I = 2 (exp(A) - I) + (exp(A) - I)^2.
        for (int step = 0; step < halvings; step++)
        {
            Multiply(_exponential, _exponential);
            for (int k = 0; k < _product.Length; k++) _exponential[k] = (2 * _exponential[k]) + _product[k];
        }

        double trace = 0;
        for (int i = 0; i < _size; i++) trace += _exponential[(i * _size) + i];
        return trace;
    }

    /// <summary>The derivative of h by A[row, column], exp(A)[column, row], at the matrix of the last call.</summary>
    public double Slope(int row, int column) => _exponential[(column * _size) + row] + (row == column ? 1 : 0);

    private void Multiply(double[] a, double[] b)
    {
        Array.Clear(_product, 0, _product.Length);
        for (int i = 0; i < _size; i++)
        {
            for (int k = 0; k < _size; k++)
            {
                double value = a[(i * _size) + k];
                if (value == 0) continue;
                for (int j = 0; j < _size; j++) _product[(i * _size) + j] += value * b[(k * _size) + j];
            }
        }
    }
}
