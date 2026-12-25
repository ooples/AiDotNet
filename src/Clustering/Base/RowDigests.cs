using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace AiDotNet.Clustering.Base;

/// <summary>
/// Recognizes rows without storing them: 64 bits of the SHA-256 hash of each row's values, rounded to ten significant digits.
/// Whoever has a file can test whether a row they know or guess is among them, but cannot read the rows from it.
/// </summary>
internal static class RowDigests
{
    public static (int High, int Low)[] Of<T>(Matrix<T> rows)
    {
        var values = HostDoubles.Of(rows);
        using var sha = SHA256.Create();
        return Enumerable.Range(0, rows.Rows).Select(row =>
        {
            // Adding 0.0 turns -0.0 into 0.0, which it equals.
            var text = string.Join(";", Enumerable.Range(row * rows.Columns, rows.Columns)
                .Select(at => (values[at] + 0.0).ToString("E9", CultureInfo.InvariantCulture)));
            byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(text));
            return (BitConverter.ToInt32(hash, 0), BitConverter.ToInt32(hash, 4));
        }).ToArray();
    }
}
