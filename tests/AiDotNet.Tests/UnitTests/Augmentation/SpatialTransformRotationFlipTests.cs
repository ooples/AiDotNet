using AiDotNet.Augmentation;
using AiDotNet.Augmentation.Image;
using AiDotNet.Augmentation.Video;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Augmentation;

/// <summary>
/// Regression test for issue #2939 item 2: rotation by 90/270 combined with a flip on a non-square frame must be
/// an exact permutation of the pixels (flip(rot90(frame))), not a clamped copy with duplicates.
/// </summary>
public class SpatialTransformRotationFlipTests
{
    [Theory(Timeout = 60000)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task RotationPlusFlip_OnNonSquareFrames_IsAPermutation(bool horizontal, bool vertical)
    {
        await Task.Yield();
        const int h = 2, w = 4;
        var frames = new ImageTensor<double>[3];
        for (int f = 0; f < frames.Length; f++)
        {
            frames[f] = new ImageTensor<double>(h, w, 1, ChannelOrder.CHW);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    frames[f].SetPixel(y, x, 0, y * 10 + x);
        }

        var expected = Enumerable.Range(0, h).SelectMany(y => Enumerable.Range(0, w).Select(x => (double)(y * 10 + x)))
            .OrderBy(v => v).ToArray();

        var st = new SpatialTransform<double>(horizontal ? 1.0 : 0.0, vertical ? 1.0 : 0.0, 1.0)
        {
            EnableRotation90 = true,
            EnableHorizontalFlip = horizontal,
            EnableVerticalFlip = vertical,
        };

        for (int seed = 0; seed < 40; seed++)
        {
            var output = st.Apply(frames, new AugmentationContext<double>(true, seed));
            foreach (var frame in output)
            {
                var values = new List<double>();
                for (int y = 0; y < frame.Height; y++)
                    for (int x = 0; x < frame.Width; x++)
                        values.Add(frame.GetPixel(y, x, 0));
                Assert.Equal(expected, values.OrderBy(v => v).ToArray());

                // The corners of the transformed frame are corners of the source frame (a dihedral transform).
                var corners = new[] { 0.0, 3.0, 10.0, 13.0 };
                Assert.Contains(frame.GetPixel(0, 0, 0), corners);
                Assert.Contains(frame.GetPixel(frame.Height - 1, frame.Width - 1, 0), corners);
            }
        }
    }
}
