namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>One annotated text region: a polygon in source-image pixels and, optionally, its transcription.</summary>
/// <remarks>
/// Word-level polygons are the standard annotation (ICDAR, Total-Text); a word's four corners go clockwise from the one where
/// reading starts. CRAFT also learns from the boxes of the single characters. Where they are missing it finds them itself, checked
/// against the length of the transcription (Baek et al. 2019, Section 3.2).
/// </remarks>
public sealed class TextPolygonTarget
{
    /// <summary>Creates a target.</summary>
    /// <param name="points">At least three polygon vertices, in order around the region.</param>
    /// <param name="transcription">The region's text, or null when unknown.</param>
    /// <param name="ignore">Whether the detectors must neither learn to find this region nor to avoid it, as for unreadable text.</param>
    /// <param name="characters">
    /// The boxes of the characters in reading order, each with four corners clockwise from its top left one, or null when unknown.
    /// Only CRAFT reads them.
    /// </param>
    public TextPolygonTarget(IEnumerable<(double X, double Y)> points, string? transcription = null, bool ignore = false,
        IEnumerable<IEnumerable<(double X, double Y)>>? characters = null)
    {
        if (points is null) throw new ArgumentNullException(nameof(points));
        var owned = points.ToArray();
        if (owned.Length < 3) throw new ArgumentException("A text polygon needs at least three vertices.", nameof(points));
        if (owned.Any(p => double.IsNaN(p.X) || double.IsNaN(p.Y) || double.IsInfinity(p.X) || double.IsInfinity(p.Y)))
            throw new ArgumentException("Polygon vertices must be finite.", nameof(points));
        Points = Array.AsReadOnly(owned);
        Transcription = transcription;
        Ignore = ignore;
        if (characters is null) return;
        var boxes = characters.Select(box => (box ?? throw new ArgumentException("A character has no box.", nameof(characters))).ToArray()).ToArray();
        if (boxes.Any(box => box.Length != 4)) throw new ArgumentException("A character's box needs four corners.", nameof(characters));
        if (boxes.Any(box => box.Any(p => double.IsNaN(p.X) || double.IsNaN(p.Y) || double.IsInfinity(p.X) || double.IsInfinity(p.Y))))
            throw new ArgumentException("Character corners must be finite.", nameof(characters));
        Characters = Array.AsReadOnly(boxes.Select(box => (IReadOnlyList<(double X, double Y)>)Array.AsReadOnly(box)).ToArray());
    }

    /// <summary>The vertices, in source-image pixels.</summary>
    public IReadOnlyList<(double X, double Y)> Points { get; }

    /// <summary>The region's text, when known.</summary>
    public string? Transcription { get; }

    /// <summary>Whether the region is left out of the training.</summary>
    public bool Ignore { get; }

    /// <summary>The boxes of the region's characters in reading order, when known.</summary>
    public IReadOnlyList<IReadOnlyList<(double X, double Y)>>? Characters { get; }

    /// <summary>How far CRAFT trusts the characters' boxes: 1 for annotated ones, less for those it found itself.</summary>
    internal double CharacterConfidence { get; init; } = 1.0;

    /// <summary>An axis-aligned box <c>(x0, y0)</c>..<c>(x1, y1)</c> as a four-vertex polygon.</summary>
    public static TextPolygonTarget FromBox(double x0, double y0, double x1, double y1, string? transcription = null)
        => new(new[] { (x0, y0), (x1, y0), (x1, y1), (x0, y1) }, transcription);
}

/// <summary>The text polygons of every image in a training batch.</summary>
public sealed class TextDetectionTrainingBatch
{
    private readonly IReadOnlyList<TextPolygonTarget>[] _images;

    /// <summary>Creates a batch from one target list per image. An image with no text has an empty list.</summary>
    public TextDetectionTrainingBatch(IEnumerable<IEnumerable<TextPolygonTarget>> images)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        var owned = new List<IReadOnlyList<TextPolygonTarget>>();
        foreach (var image in images)
        {
            if (image is null) throw new ArgumentException("Each image must have a target list, even when empty.", nameof(images));
            var targets = image.ToArray();
            if (targets.Any(target => target is null))
                throw new ArgumentException("Target lists cannot contain null entries.", nameof(images));
            owned.Add(Array.AsReadOnly(targets));
        }
        if (owned.Count == 0) throw new ArgumentException("A training batch must contain at least one image.", nameof(images));
        _images = owned.ToArray();
    }

    /// <summary>Number of images.</summary>
    public int ImageCount => _images.Length;

    /// <summary>The polygons of image <paramref name="imageIndex"/>.</summary>
    public IReadOnlyList<TextPolygonTarget> this[int imageIndex] => _images[imageIndex];
}
