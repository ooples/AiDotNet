using AiDotNet.AnomalyDetection;

namespace AiDotNet.Classification.DiscriminantAnalysis;

/// <summary>
/// The covariance of rows around their class means, inverted as scikit-learn's discriminant analysis does with its default
/// solver "svd": every column is divided by its standard deviation, and directions without spread are left out.
/// </summary>
/// <remarks>
/// The squared singular values of the scaled rows are the eigenvalues of their covariance, so the rule "singular value above
/// tol = 1e-4" (sklearn.discriminant_analysis, <c>tol</c>) is "eigenvalue above 1e-8" here. Everything is done in double,
/// because float can't tell such an eigenvalue from rounding.
/// </remarks>
internal sealed class WithinClassCovariance
{
    private const double SmallestEigenvalue = 1e-8;

    private readonly double[] _spread;
    private readonly double[] _values;
    private readonly double[] _vectors;

    /// <param name="deviations">The rows minus their class means, one row of <paramref name="columns"/> values after another.</param>
    /// <param name="largest">The largest magnitude in each column before the means were subtracted, which sets the size of rounding.</param>
    /// <param name="columns">The number of columns.</param>
    internal WithinClassCovariance(double[] deviations, double[] largest, int columns)
    {
        int rows = columns == 0 ? 0 : deviations.Length / columns;
        Columns = columns;
        _spread = new double[columns];
        for (int c = 0; c < columns; c++)
        {
            double squares = 0.0;
            for (int r = 0; r < rows; r++) squares += deviations[r * columns + c] * deviations[r * columns + c];
            double spread = Math.Sqrt(squares / Math.Max(1, rows));

            // A constant column leaves only the rounding of its mean, which must not be scaled up to a spread of one.
            _spread[c] = spread > 1e-14 * largest[c] ? spread : 0.0;
        }

        var scaled = new double[checked(columns * columns)];
        for (int r = 0; r < rows; r++)
        {
            int at = r * columns;
            for (int i = 0; i < columns; i++)
            {
                if (_spread[i] == 0.0) continue;
                double value = deviations[at + i] / _spread[i] / rows;
                for (int j = 0; j <= i; j++)
                {
                    if (_spread[j] != 0.0) scaled[i * columns + j] += value * (deviations[at + j] / _spread[j]);
                }
            }
        }

        for (int i = 0; i < columns; i++)
        {
            for (int j = 0; j < i; j++) scaled[j * columns + i] = scaled[i * columns + j];
        }

        var solver = new SymmetricEigenSolver(scaled, columns);
        _values = solver.Values;
        Rank = _values.Count(value => value > SmallestEigenvalue);
        _vectors = solver.Vectors(Rank);
    }

    internal int Columns { get; }

    /// <summary>The number of directions in which the rows spread.</summary>
    internal int Rank { get; }

    /// <summary>The logarithm of the determinant. Only a covariance of full rank has a finite one.</summary>
    internal double LogDeterminant
    {
        get
        {
            double sum = 0.0;
            for (int i = 0; i < Columns; i++) sum += Math.Log(_values[i]) + 2.0 * Math.Log(_spread[i]);
            return sum;
        }
    }

    /// <summary>The inverse on the directions in which the rows spread, row by row; zero on the others.</summary>
    internal double[] Inverse()
    {
        var inverse = new double[Columns * Columns];
        for (int k = 0; k < Rank; k++)
        {
            int at = k * Columns;
            for (int i = 0; i < Columns; i++)
            {
                if (_spread[i] == 0.0) continue;
                double value = _vectors[at + i] / _spread[i] / _values[k];
                for (int j = 0; j < Columns; j++)
                {
                    if (_spread[j] != 0.0) inverse[i * Columns + j] += value * (_vectors[at + j] / _spread[j]);
                }
            }
        }

        return inverse;
    }
}
