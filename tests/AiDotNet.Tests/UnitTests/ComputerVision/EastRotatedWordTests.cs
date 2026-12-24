using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// EAST's post-processing measures overlap between the words' quadrilaterals. Measured between their axis-aligned boxes,
/// neighbouring rotated words would merge or suppress each other.
/// </summary>
public class EastRotatedWordTests
{
    private sealed class Probe : EAST<double>
    {
        public Probe() : base(new EASTOptions<double> { UseRotatedBoxes = false })
        {
        }

        public List<AiDotNet.ComputerVision.Detection.TextDetection.TextRegion<double>> Run(
            Tensor<double> score, Tensor<double> geometry, int width, int height, double threshold)
            => PostProcess(new List<Tensor<double>> { score, geometry }, width, height, threshold);
    }

    // Two parallel 45-degree word strips, four pixels thick. Their boxes overlap (IoU 0.25, above the 0.2 NMS
    // threshold) while the strips themselves are disjoint.
    private static readonly (double X, double Y)[] WordA = { (2, 0), (40, 38), (38, 40), (0, 2) };
    private static readonly (double X, double Y)[] WordB = { (22, 0), (40, 18), (38, 20), (20, 2) };

    private static bool Inside((double X, double Y)[] polygon, double x, double y)
    {
        bool inside = false;
        for (int i = 0, j = polygon.Length - 1; i < polygon.Length; j = i++)
        {
            if ((polygon[i].Y > y) != (polygon[j].Y > y)
                && x < ((polygon[j].X - polygon[i].X) * (y - polygon[i].Y) / (polygon[j].Y - polygon[i].Y)) + polygon[i].X)
                inside = !inside;
        }
        return inside;
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Neighbouring_rotated_words_stay_separate_and_score_by_their_own_pixels()
    {
        await System.Threading.Tasks.Task.Yield();
        const int cells = 10, size = 40;
        const int stride = size / cells;
        var score = new Tensor<double>(new[] { 1, 1, cells, cells });
        var geometry = new Tensor<double>(new[] { 1, 8, cells, cells });
        int pixelsA = 0, pixelsB = 0;
        for (int h = 0; h < cells; h++)
            for (int w = 0; w < cells; w++)
            {
                double x = w * stride, y = h * stride;
                var word = Inside(WordA, x, y) ? WordA : Inside(WordB, x, y) ? WordB : null;
                if (word is null) continue;
                if (word == WordA) pixelsA++; else pixelsB++;
                score[0, 0, h, w] = 1.0;
                for (int k = 0; k < 4; k++)
                {
                    geometry[0, 2 * k, h, w] = word[k].X - x;
                    geometry[0, (2 * k) + 1, h, w] = word[k].Y - y;
                }
            }
        Assert.True(pixelsA > 1 && pixelsB > 1, $"the fixture lit {pixelsA} and {pixelsB} pixels; each word needs several");

        using var east = new Probe();
        var regions = east.Run(score, geometry, size, size, threshold: 0.5);

        Assert.Equal(2, regions.Count);
        foreach (var region in regions)
            Assert.True(Math.Abs(region.Confidence - 1.0) < 1e-9,
                $"a word scored {region.Confidence} though each of its pixels scores 1");
    }
}
