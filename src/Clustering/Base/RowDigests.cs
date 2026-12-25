using System.Security.Cryptography;

namespace AiDotNet.Clustering.Base;

/// <summary>
/// Recognizes rows without storing them: 64 bits of the SHA-256 hash of each row's exact values.
/// Whoever has a file can test whether a row they know or guess is among them, but cannot read the rows from it.
/// </summary>
internal static class RowDigests
{
    public static (int High, int Low)[] Of<T>(Matrix<T> rows)
    {
        var values = HostDoubles.Of(rows);
        var cells = new byte[rows.Columns * sizeof(double)];
        using var sha = SHA256.Create();
        return Enumerable.Range(0, rows.Rows).Select(row =>
        {
            for (int column = 0; column < rows.Columns; column++)
            {
                // Adding 0.0 turns -0.0 into 0.0, which it equals.
                BitConverter.GetBytes(values[row * rows.Columns + column] + 0.0).CopyTo(cells, column * sizeof(double));
            }

            byte[] hash = sha.ComputeHash(cells);
            return (BitConverter.ToInt32(hash, 0), BitConverter.ToInt32(hash, 4));
        }).ToArray();
    }
}
