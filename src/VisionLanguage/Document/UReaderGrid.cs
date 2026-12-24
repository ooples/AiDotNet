namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// UReader evaluation grids. The release configuration passes the extended anchor list
/// to DocNewMultiScaleSFTProcessor (X-PLUG/mPLUG-DocOwl f91a7685, UReader/configs/sft/release.yaml).
/// Its order also determines the winner for tied scores.
/// </summary>
internal static class UReaderGrid
{
    internal const int Positions = 15;
    internal const int Overview = 11; // Maximum coordinate in the configured anchors, reserved for the whole page.
    internal const string RowWeight = "abstractor.cut_patch_embedding_h.weight";
    internal const string ColumnWeight = "abstractor.cut_patch_embedding_w.weight";

    private static readonly (int Rows, int Columns)[] Anchors =
    {
        (1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (2, 2), (4, 1),
        (1, 5), (5, 1), (1, 6), (2, 3), (3, 2), (6, 1), (1, 7), (7, 1),
        (1, 8), (2, 4), (4, 2), (8, 1), (1, 9), (3, 3), (9, 1), (1, 10),
        (2, 5), (5, 2), (10, 1), (1, 11), (11, 1), (2, 6), (3, 4), (4, 3),
        (6, 2), (2, 7), (7, 2), (3, 5), (5, 3), (2, 8), (4, 4), (8, 2),
        (2, 9), (3, 6), (6, 3), (9, 2), (2, 10), (4, 5), (5, 4), (10, 2),
    };

    // Matches anchor_rank in UReader/pipeline/data_utils/processors/doc_processor.py.
    // Both rectangles start at the origin. Aspect similarity is weighted 100 times
    // more than the overlap with the original pixel dimensions.
    internal static (int Rows, int Columns) Select(int height, int width, int side)
    {
        static float Overlap(long h, long w, long otherHeight, long otherWidth)
        {
            long intersection = Math.Min(h, otherHeight) * Math.Min(w, otherWidth);
            long union = h * w + otherHeight * otherWidth - intersection;
            return intersection / (union + 1e-5f);
        }

        float best = -1;
        var selected = Anchors[0];
        foreach (var anchor in Anchors)
        {
            int h = checked(side * anchor.Rows);
            int w = checked(side * anchor.Columns);
            // The reference writes a float32 ratio into the integer anchor tensor.
            long scaledHeight = (long)((float)height / width * w);
            float score = 100 * Overlap(h, w, scaledHeight, w) + Overlap(h, w, height, width);
            if (score > best)
            {
                selected = anchor;
                best = score;
            }
        }
        return selected;
    }
}
