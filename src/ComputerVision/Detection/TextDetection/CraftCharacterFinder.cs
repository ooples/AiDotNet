namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>The characters found in one word.</summary>
/// <param name="Boxes">Their boxes in reading order, in pixels of the image.</param>
/// <param name="Confidence">How far their number agrees with the word's length, from 0 to 1.</param>
internal sealed record CraftCharacters(IReadOnlyList<(double X, double Y)[]> Boxes, double Confidence);

/// <summary>
/// CRAFT's weak supervision (Baek et al. 2019, Sec. 3.2.2), as in the training code its authors published with EasyOCR (Apache-2.0):
/// the network under training looks at one word, a watershed separates the characters in its scores, and the word's known length
/// says how far to trust them.
/// </summary>
internal static class CraftCharacterFinder
{
    /// <summary>The height a word is resized to before the network sees it.</summary>
    internal const int WordHeight = 128;

    /// <summary>The narrowest word the network can look at.</summary>
    private const int MinimumWidth = 16;

    /// <summary>Scores an image of a word, given as three planes of 128 rows, and returns the character scores at half its size.</summary>
    /// <param name="planes">The pixels, plane by plane and row by row.</param>
    /// <param name="width">The word's columns.</param>
    internal delegate double[] WordScorer(double[] planes, int width);

    /// <summary>Finds the characters of one word.</summary>
    /// <param name="image">The image's planes, of values from 0 to 255.</param>
    /// <param name="word">The word's corners, clockwise from the one where reading starts.</param>
    /// <param name="text">What the word says, not empty.</param>
    /// <param name="score">The network, or null to divide the word evenly.</param>
    /// <param name="foreground">The score above which a pixel starts a character.</param>
    /// <param name="background">The score below which a pixel lies between characters.</param>
    /// <param name="fallback">The confidence of a word divided evenly, which happens when its characters earn no more than this.</param>
    /// <returns>The characters, or null for a word without an area.</returns>
    public static CraftCharacters? Find(double[][,] image, IReadOnlyList<(double X, double Y)> word, string text, WordScorer? score,
        double foreground, double background, double fallback)
    {
        double Edge(int a, int b) => Math.Sqrt(Math.Pow(word[a].X - word[b].X, 2) + Math.Pow(word[a].Y - word[b].Y, 2));
        int width = Math.Max((int)Edge(0, 1), (int)Edge(2, 3)), height = Math.Max((int)Edge(0, 3), (int)Edge(1, 2));
        if (width < 1 || height < 1) return null;

        // A word that is much higher than wide is read along its height.
        double slenderness = (double)height / width, characterRatio = Math.Min(height, width) / ((double)Math.Max(height, width) / text.Length);
        bool vertical = slenderness > 2 || (slenderness > 1.6 && characterRatio > 2.4);
        var (length, thickness) = vertical ? (height, width) : (width, height);
        var corners = Enumerable.Range(0, 4).Select(i => word[vertical ? (i + 3) % 4 : i]).ToArray();
        if (TextTargetGeometry.QuadMapping(corners) is not { } toImage) return null;

        double scale = (double)WordHeight / thickness;
        int columns = (int)Math.Round(length * scale);
        var boxes = score is null || columns < MinimumWidth
            ? new List<(double Left, double Top, double Right, double Bottom)>()
            : Characters(score(Crop(image, toImage, length, thickness, columns, scale), columns), WordHeight / 2, columns / 2, foreground, background)
                .Select(b => (Math.Min(b.Left, columns), Math.Min(b.Top, WordHeight), Math.Min(b.Right, columns), Math.Min(b.Bottom, WordHeight))).ToList();

        int expected = text.Count(c => !char.IsWhiteSpace(c));
        double confidence = boxes.Count == 0 ? 0.0 : (double)(expected - Math.Min(expected, Math.Abs(expected - boxes.Count))) / expected;
        if (confidence <= fallback)
        {
            confidence = fallback;
            double each = (double)columns / text.Length;
            boxes = Enumerable.Range(0, text.Length).Where(i => !char.IsWhiteSpace(text[i]))
                .Select(i => (i * each, 0.0, (i + 1) * each, (double)WordHeight)).ToList();
        }

        int imageHeight = image[0].GetLength(0), imageWidth = image[0].GetLength(1);
        (double X, double Y) ToImage(double x, double y)
        {
            var (u, v) = toImage(x / scale / length, y / scale / thickness);
            return (Math.Min(Math.Max(u, 0), imageWidth), Math.Min(Math.Max(v, 0), imageHeight));
        }
        return new CraftCharacters(boxes.OrderBy(b => b.Left)
            .Select(b => new[] { ToImage(b.Left, b.Top), ToImage(b.Right, b.Top), ToImage(b.Right, b.Bottom), ToImage(b.Left, b.Bottom) }).ToList(), confidence);
    }

    /// <summary>Straightens the word into a rectangle and resizes it, both rounding to whole pixel values as OpenCV does.</summary>
    private static double[] Crop(double[][,] image, Func<double, double, (double X, double Y)> toImage, int length, int thickness, int columns, double scale)
    {
        var straight = new double[image.Length * thickness * length];
        for (int plane = 0; plane < image.Length; plane++)
            for (int y = 0; y < thickness; y++)
                for (int x = 0; x < length; x++)
                {
                    var (u, v) = toImage((double)x / length, (double)y / thickness);
                    straight[(((plane * thickness) + y) * length) + x] = Math.Round(CraftTargets.Sample(image[plane], u, v));
                }
        return CvTensorOps<double>.ResizePixels(new Tensor<double>(straight, new[] { 1, image.Length, thickness, length }), WordHeight, columns, scale).ToArray();
    }

    /// <summary>
    /// The bounds of each character, at twice the scores' size: the eight-connected groups above <paramref name="foreground"/>, each
    /// grown down the scores until it meets another or the background.
    /// </summary>
    internal static List<(double Left, double Top, double Right, double Bottom)> Characters(double[] scores, int height, int width,
        double foreground, double background)
    {
        // The published code passes the scores on in 8 bits.
        var levels = scores.Select(s => (float)((byte)(Math.Min(Math.Max(s, 0.0), 1.0) * 255) / 255.0)).ToArray();
        var labels = new int[levels.Length]; // 0 for unknown, 1 for the background, then the characters
        int count = 1;
        var queue = new Queue<int>();
        for (int start = 0; start < levels.Length; start++)
        {
            if (labels[start] != 0 || !(levels[start] > foreground)) continue;
            labels[start] = ++count;
            queue.Enqueue(start);
            while (queue.Count > 0)
            {
                int at = queue.Dequeue(), x = at % width, y = at / width;
                for (int row = Math.Max(y - 1, 0); row <= Math.Min(y + 1, height - 1); row++)
                    for (int column = Math.Max(x - 1, 0); column <= Math.Min(x + 1, width - 1); column++)
                    {
                        int near = (row * width) + column;
                        if (labels[near] != 0 || !(levels[near] > foreground)) continue;
                        labels[near] = count;
                        queue.Enqueue(near);
                    }
            }
        }
        for (int i = 0; i < levels.Length; i++) if (labels[i] == 0 && levels[i] < background) labels[i] = 1;
        Flood(levels, labels, height, width);

        var bounds = Enumerable.Range(0, count + 1).Select(_ => (Left: int.MaxValue, Top: int.MaxValue, Right: -1, Bottom: -1)).ToArray();
        for (int i = 0; i < labels.Length; i++)
        {
            var b = bounds[labels[i]];
            bounds[labels[i]] = (Math.Min(b.Left, i % width), Math.Min(b.Top, i / width), Math.Max(b.Right, i % width), Math.Max(b.Bottom, i / width));
        }
        return bounds.Skip(2).Select(b => (2.0 * b.Left, 2.0 * b.Top, 2.0 * b.Right, 2.0 * b.Bottom)).ToList();
    }

    /// <summary>
    /// Gives every pixel without a label that of the region that reaches it first when the regions grow from high scores to low ones:
    /// the watershed of scikit-image (BSD-3-Clause), in its order for equal scores as well.
    /// </summary>
    private static void Flood(float[] levels, int[] labels, int height, int width)
    {
        var heap = new List<(float Level, int Age, int Index)>();
        static bool Before((float Level, int Age, int Index) a, (float Level, int Age, int Index) b)
            => a.Level != b.Level ? a.Level > b.Level : a.Age < b.Age;
        void Push(float level, int age, int index)
        {
            heap.Add((level, age, index));
            for (int child = heap.Count - 1; child > 0;)
            {
                int parent = (child - 1) / 2;
                if (!Before(heap[child], heap[parent])) break;
                (heap[child], heap[parent]) = (heap[parent], heap[child]);
                child = parent;
            }
        }
        (float Level, int Age, int Index) Pop()
        {
            var first = heap[0];
            heap[0] = heap[heap.Count - 1];
            heap.RemoveAt(heap.Count - 1);
            for (int i = 0; ;)
            {
                int smallest = i, left = (2 * i) + 1;
                if (left < heap.Count && Before(heap[left], heap[smallest])) smallest = left;
                if (left + 1 < heap.Count && Before(heap[left + 1], heap[smallest])) smallest = left + 1;
                if (smallest == i) return first;
                (heap[i], heap[smallest]) = (heap[smallest], heap[i]);
                i = smallest;
            }
        }

        for (int i = 0; i < labels.Length; i++) if (labels[i] != 0) Push(levels[i], 0, i);
        int age = 1;
        while (heap.Count > 0)
        {
            var (level, _, at) = Pop();
            void Reach(int next)
            {
                if (labels[next] != 0) return;
                labels[next] = labels[at];
                Push(Math.Min(levels[next], level), ++age, next);
            }
            if (at >= width) Reach(at - width);
            if (at % width > 0) Reach(at - 1);
            if (at % width < width - 1) Reach(at + 1);
            if (at < labels.Length - width) Reach(at + width);
        }
    }
}
