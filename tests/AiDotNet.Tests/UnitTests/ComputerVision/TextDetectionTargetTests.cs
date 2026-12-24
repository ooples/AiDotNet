using AiDotNet.ComputerVision.Detection.TextDetection;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// The text detectors' paper target encoders, checked against values worked out by hand from each paper's
/// definition. Each map is one pixel per image pixel, so map coordinates equal image coordinates.
/// </summary>
public class TextDetectionTargetTests
{
    private static readonly DBNetSettings DbnetDefaults = DBNetSettings.Create(new TextDetectionOptions<double>());

    private static TextPolygonTarget[] One(TextPolygonTarget target) => new[] { target };

    [Fact]
    public void Geometry_OutlineMovesEveryEdgeByTheDistance()
    {
        var square = new[] { (0, 0), (10, 0), (10, 10), (0, 10) };
        var shrunk = TextContourGeometry.Outline(square, -2);
        var grown = TextContourGeometry.Outline(square, 5);
        Assert.NotNull(shrunk);
        Assert.NotNull(grown);
        Assert.Equal(36.0, TextContourGeometry.Area(shrunk), 9);
        Assert.Equal((-5, 15, -5, 15), (grown.Min(p => p.X), grown.Max(p => p.X), grown.Min(p => p.Y), grown.Max(p => p.Y)));
        // The corners are round: on whole pixels, less than the square of 20 and more than without its corners.
        Assert.InRange(TextContourGeometry.Area(grown), 351.0, 399.0);
        Assert.Null(TextContourGeometry.Outline(square, -6));
    }

    [Fact]
    public void Geometry_MinAreaRectangleOfADiamondIsTheDiamond()
    {
        var diamond = new[] { (5.0, 0.0), (10.0, 5.0), (5.0, 10.0), (0.0, 5.0) };
        Assert.Equal(50.0, TextTargetGeometry.Area(TextTargetGeometry.MinAreaRectangle(diamond)), 9);
    }

    [Fact]
    public void Geometry_InverseQuadMappingSendsTheCornersToTheUnitSquare()
    {
        var quad = new[] { (1.0, 2.0), (9.0, 1.0), (10.0, 7.0), (2.0, 8.0) };
        var inverse = TextTargetGeometry.InverseQuadMapping(quad);
        Assert.NotNull(inverse);
        var expected = new[] { (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0) };
        for (int i = 0; i < 4; i++)
        {
            var (u, v) = inverse(quad[i].Item1, quad[i].Item2);
            Assert.Equal(expected[i].Item1, u, 9);
            Assert.Equal(expected[i].Item2, v, 9);
        }
    }

    [Fact]
    public void DBNet_KernelIsShrunkByTheVattiDistance_AndBorderIsOneMinusDistanceOverD()
    {
        // A = 800 and L = 120, so D = A (1 - 0.4^2) / L = 5.6. The kernel shrinks by that rounded, 6, to (6, 6)..(34, 14).
        var (kernel, mask, border, borderMask) = DBNet<double>.BuildTargets(
            new[] { TextPolygonTarget.FromBox(0, 0, 40, 20).Points.ToArray() }, 40, 40, DbnetDefaults);
        Assert.Equal(1.0, kernel[6, 6]);
        Assert.Equal(0.0, kernel[5, 6]);
        Assert.Equal(0.0, kernel[6, 5]);
        Assert.Equal(1.0, kernel[14, 34]);
        Assert.Equal(0.0, kernel[14, 35]);
        Assert.Equal(0.0, kernel[15, 34]);
        Assert.Equal(1.0, mask[0, 0]);

        // The pixel (20, 1) is 1 from the top edge: 1 - 1 / 5.6, mapped into [0.3, 0.7].
        Assert.Equal(((1.0 - (1.0 / 5.6)) * 0.4) + 0.3, border[1, 20], 9);
        Assert.Equal(0.7, border[0, 20], 9);
        Assert.Equal(1.0, borderMask[0, 20]);
        // The middle is farther than D from every edge, so it gets the band's floor and is still supervised.
        Assert.Equal(0.3, border[10, 20], 9);
        Assert.Equal(1.0, borderMask[10, 20]);
        // Outside the dilated polygon: unsupervised.
        Assert.Equal(0.0, borderMask[30, 20]);
    }

    [Fact]
    public void DBNet_TextTooSmallToTrainOnIsMaskedOut()
    {
        // Texts need a shorter side of 8 pixels.
        var (kernel, mask, _, borderMask) = DBNet<double>.BuildTargets(
            new[] { TextPolygonTarget.FromBox(10, 10, 30, 17.5).Points.ToArray() }, 40, 40, DbnetDefaults);
        Assert.All(kernel.Cast<double>(), value => Assert.Equal(0.0, value));
        Assert.All(borderMask.Cast<double>(), value => Assert.Equal(0.0, value));
        Assert.Equal(1.0, mask[9, 10]);
        Assert.Equal(0.0, mask[10, 10]);
        Assert.Equal(0.0, mask[17, 30]);
        Assert.Equal(1.0, mask[18, 30]);
    }

    [Fact]
    public void EAST_RboxGeometryIsTheDistanceToEachEdge_InsideTheShrunkQuad()
    {
        // Shortest edge 60, so the score region is the box moved in by 0.3 * 60 = 18 pixels: (18, 18)..(110, 42).
        var (score, geometry, norm) = EAST<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 128, 60)), 128, 128, 32, 32, rotatedBoxes: true, shrinkRatio: 0.3);
        Assert.Equal(1.0, score[8, 10]);
        Assert.Equal(0.0, score[8, 2]);
        Assert.Equal(0.0, score[2, 10]);
        // Either side of the inset: cell 4 is the pixel 16, cell 5 the pixel 20.
        Assert.Equal(0.0, score[8, 4]);
        Assert.Equal(1.0, score[8, 5]);

        // Cell (10, 8) is the pixel (40, 32): top, right, bottom, left, angle, in pixels.
        Assert.Equal(32.0, geometry[0][8, 10], 9);
        Assert.Equal(88.0, geometry[1][8, 10], 9);
        Assert.Equal(28.0, geometry[2][8, 10], 9);
        Assert.Equal(40.0, geometry[3][8, 10], 9);
        Assert.Equal(0.0, geometry[4][8, 10], 9);
        Assert.Equal(1.0 / (8.0 * 60.0), norm[8, 10], 12);
        Assert.Equal(0.0, geometry[1][8, 2]);
    }

    [Fact]
    public void EAST_ShrinksEachCornerByItsOwnShorterEdge()
    {
        // Edges: top 100, right 20, bottom 100, left 60 (a trapezoid with a vertical left side). The longer pair, top and bottom, moves first.
        var quad = new[] { (0.0, 0.0), (100.0, 0.0), (100.0, 20.0), (0.0, 60.0) };
        double bottom = Math.Sqrt((100.0 * 100.0) + (40.0 * 40.0));

        var shrunk = EAST<double>.Shrink(quad, 0.3);

        // Along the top edge the left corner moves 0.3 * 60 and the right one 0.3 * 20; along the bottom one the same.
        double leftX = 18.0, rightX = 94.0, bottomLeftX = 18.0 * 100 / bottom, bottomLeftY = 60 - (18.0 * 40 / bottom);
        double bottomRightX = 100 - (6.0 * 100 / bottom), bottomRightY = 20 + (6.0 * 40 / bottom);
        // Then the left and right edges between the moved corners are shortened at both ends.
        double left = Math.Sqrt(Math.Pow(bottomLeftX - leftX, 2) + Math.Pow(bottomLeftY, 2));
        double right = Math.Sqrt(Math.Pow(bottomRightX - rightX, 2) + Math.Pow(bottomRightY, 2));
        Assert.Equal(leftX + (18.0 * (bottomLeftX - leftX) / left), shrunk[0].X, 9);
        Assert.Equal(18.0 * bottomLeftY / left, shrunk[0].Y, 9);
        Assert.Equal(rightX + (6.0 * (bottomRightX - rightX) / right), shrunk[1].X, 9);
        Assert.Equal(6.0 * bottomRightY / right, shrunk[1].Y, 9);
        Assert.Equal(bottomRightY - (6.0 * bottomRightY / right), shrunk[2].Y, 9);
        Assert.Equal(bottomLeftY - (18.0 * bottomLeftY / left), shrunk[3].Y, 9);
    }

    [Fact]
    public void EAST_QuadGeometryIsTheOffsetToEachVertex_FromTheTopLeftOne()
    {
        var (_, geometry, _) = EAST<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 128, 60)), 128, 128, 32, 32, rotatedBoxes: false, shrinkRatio: 0.3);
        Assert.Equal(8, geometry.Length);
        var expected = new[] { -40.0, -32, 88, -32, 88, 28, -40, 28 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], geometry[i][8, 10], 9);
    }

    [Fact]
    public void DBNet_AnIgnoredTextIsNeitherLearnedNorBackground()
    {
        var (kernel, mask, _, borderMask) = DBNet<double>.BuildTargets(
            new[] { TextPolygonTarget.FromBox(0, 0, 40, 20).Points.ToArray() }, 40, 40, DbnetDefaults, new[] { true });
        Assert.All(kernel.Cast<double>(), value => Assert.Equal(0.0, value));
        Assert.All(borderMask.Cast<double>(), value => Assert.Equal(0.0, value));
        Assert.Equal(0.0, mask[10, 20]);
        Assert.Equal(1.0, mask[30, 20]);
    }

    private static readonly double[][,] Blank = Enumerable.Range(0, 3).Select(_ => new double[32, 64]).ToArray();

    [Theory]
    [InlineData("HI", 2)]
    [InlineData("H I", 3)]
    public void CRAFT_DividesAWordEvenly_WithoutBoxesForSpaces(string text, int slots)
    {
        var found = CraftCharacterFinder.Find(Blank, new[] { (4.0, 4.0), (52.0, 4.0), (52.0, 28.0), (4.0, 28.0) }, text, null, 0.75, 0.05, 0.5);

        Assert.NotNull(found);
        Assert.Equal(0.5, found.Confidence);
        Assert.Equal(2, found.Boxes.Count);
        double width = 48.0 / slots;
        foreach (var (box, slot) in new[] { (found.Boxes[0], 0), (found.Boxes[1], slots - 1) })
        {
            var expected = new[] { (4 + (slot * width), 4.0), (4 + ((slot + 1) * width), 4.0), (4 + ((slot + 1) * width), 28.0), (4 + (slot * width), 28.0) };
            for (int i = 0; i < 4; i++)
            {
                Assert.Equal(expected[i].Item1, box[i].X, 9);
                Assert.Equal(expected[i].Item2, box[i].Y, 9);
            }
        }
    }

    [Fact]
    public void CRAFT_DrawsCharactersAndTheLinkBetweenThem()
    {
        var characters = new[] { TextPolygonTarget.FromBox(8, 8, 20, 20).Points, TextPolygonTarget.FromBox(20, 8, 32, 20).Points };
        var word = new TextPolygonTarget(TextPolygonTarget.FromBox(8, 8, 32, 20).Points, "HI", ignore: false, characters) { CharacterConfidence = 0.6 };
        var unread = new TextPolygonTarget(TextPolygonTarget.FromBox(40, 8, 56, 24).Points, null, ignore: true);

        var (region, affinity, confidence) = CRAFT<double>.BuildTargets(new[] { word, unread }, 1, 1, 64, 32, CraftTargets.Gaussian(0.2),
            CRAFTSettings.Create(new TextDetectionOptions<double>()));

        // The maps have half the size: the characters' middles (14, 14) and (26, 14) lie at (7, 7) and (13, 7), the link's at (10, 7).
        Assert.InRange(region[7, 7], 0.95, 1.0);
        Assert.InRange(region[7, 13], 0.95, 1.0);
        Assert.InRange(affinity[7, 10], 0.95, 1.0);
        Assert.True(region[7, 10] < region[7, 7]);
        Assert.Equal(0.0, region[7, 24]);
        Assert.Equal((0.6, 0.0, 1.0), (confidence[7, 7], confidence[7, 24], confidence[14, 7]));
    }

    [Fact]
    public void CRAFT_ASingleCharacterHasNoLink()
    {
        var box = TextPolygonTarget.FromBox(4, 4, 20, 20).Points;
        var (region, affinity, _) = CRAFT<double>.BuildTargets(new[] { new TextPolygonTarget(box, "H", ignore: false, new[] { box }) }, 1, 1, 32, 32,
            CraftTargets.Gaussian(0.2), CRAFTSettings.Create(new TextDetectionOptions<double>()));
        Assert.True(region[6, 6] > 0.95);
        Assert.All(affinity.Cast<double>(), value => Assert.Equal(0.0, value));
    }

    [Fact]
    public void ATargetsCharacters_AreChecked()
    {
        var box = TextPolygonTarget.FromBox(4, 4, 20, 20).Points;
        Assert.Throws<ArgumentException>(() => new TextPolygonTarget(box, null, ignore: false, new[] { box.Take(3) }));
        Assert.Throws<ArgumentException>(() => new TextPolygonTarget(box, null, ignore: false, new[] { box.Select(p => (double.NaN, p.Y)) }));
        Assert.False(new TextPolygonTarget(box).Ignore);
        Assert.Null(new TextPolygonTarget(box).Characters);
    }
}
