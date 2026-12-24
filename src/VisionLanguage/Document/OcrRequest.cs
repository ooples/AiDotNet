namespace AiDotNet.VisionLanguage.Document;

/// <summary>What <see cref="GOTOCR2{T}"/> reads in an image, and how it writes it down.</summary>
/// <remarks><b>For Beginners:</b> Leave everything as it is to get the plain text of the whole image. Ask for formatted output
/// to get tables and formulas as markup, or name a region or a colour to read only that part.</remarks>
public sealed class OcrRequest
{
    /// <summary>Whether tables, formulas and scores are written as markup (Markdown, LaTeX, kern) instead of plain text; null
    /// for <see cref="GOTOCR2Options.FormatOutput"/>.</summary>
    public bool? FormatOutput { get; set; }

    /// <summary>The part to read, in pixels of the image: a box <c>left, top, right, bottom</c> or a point <c>x, y</c>. Null
    /// for the whole image.</summary>
    public IReadOnlyList<double>? Region { get; set; }

    /// <summary>The colour of the frame drawn around the part to read: red, green or blue. Null for the whole image.</summary>
    public string? Color { get; set; }

    /// <summary>Whether a large image is read in several squares at full resolution, together with the whole image. Fine print
    /// becomes readable; every square costs as much as an image. Defaults to false.</summary>
    public bool CutIntoSquares { get; set; }

    /// <summary>The fewest squares. Defaults to 1.</summary>
    public int MinSquares { get; set; } = 1;

    /// <summary>The most squares. Defaults to 6, as in the authors' code.</summary>
    public int MaxSquares { get; set; } = 6;

    /// <summary>Your own words to the model in place of the ones it was trained with. They cannot be combined with
    /// <see cref="FormatOutput"/>, <see cref="Region"/> or <see cref="Color"/>.</summary>
    public string? Prompt { get; set; }

    // The colours the model was trained with.
    private static readonly string[] Colors = { "red", "green", "blue" };

    /// <summary>The words the authors' code sends for this request.</summary>
    internal string Query(bool formatByDefault, int height, int width, bool pages)
    {
        if (pages && (Region is not null || CutIntoSquares))
            throw new ArgumentException("A region, or cutting into squares, works on one image, not on several pages.", nameof(Region));
        if (MinSquares < 1 || MaxSquares < MinSquares)
            throw new ArgumentException($"MinSquares ({MinSquares}) must be at least 1 and at most MaxSquares ({MaxSquares}).", nameof(MinSquares));
        if (Prompt is not null)
        {
            if (string.IsNullOrWhiteSpace(Prompt)) throw new ArgumentException("The prompt must not be empty.", nameof(Prompt));
            if (FormatOutput is not null || Region is not null || Color is not null)
                throw new ArgumentException("A prompt of your own replaces FormatOutput, Region and Color; set one or the other.", nameof(Prompt));
            return Prompt;
        }
        string query = string.Empty;
        if (Color is not null)
        {
            if (!Colors.Contains(Color)) throw new ArgumentException($"The colour must be {string.Join(", ", Colors)}; got '{Color}'.", nameof(Color));
            query += $"[{Color}] ";
        }
        if (Region is { } region)
        {
            bool Inside(int i) => region[i] >= 0 && region[i] <= (i % 2 == 0 ? width : height);
            if (region.Count is not (2 or 4) || !Enumerable.Range(0, region.Count).All(Inside)
                || (region.Count == 4 && (region[2] <= region[0] || region[3] <= region[1])))
                throw new ArgumentException($"A region is left, top, right, bottom or x, y within the {width} x {height} image; got "
                    + $"{string.Join(", ", region)}.", nameof(Region));
            // Thousandths of the image, cut off as Python's int() does.
            query += $"[{string.Join(", ", region.Select((v, i) => (int)(v / (i % 2 == 0 ? width : height) * 1000)))}] ";
        }
        return query + "OCR" + (FormatOutput ?? formatByDefault ? " with format" : string.Empty)
            + (pages ? " across multi pages" : string.Empty) + (CutIntoSquares ? " upon the patch reference" : string.Empty) + ": ";
    }
}
